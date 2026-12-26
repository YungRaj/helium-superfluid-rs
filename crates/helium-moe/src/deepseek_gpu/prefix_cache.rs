use super::*;

pub(super) const DEFAULT_PREFIX_CACHE_ENTRIES: usize = 64;
pub(super) const DEFAULT_PREFIX_CACHE_MB: usize = 256;

// ----------------------------------------------------------------------------------------------- Prefix KV Cache

/// Cached KV-state payload for either DeepSeek-V3 MLA (`MlaKvCache`) or DeepSeek-V4 CSA + Engram (`CsaKvCache`).
#[derive(Clone, Debug)]
pub enum DeepSeekPrefixState {
    V3(MlaKvCache),
    V4(CsaKvCache),
}

impl DeepSeekPrefixState {
    /// Logical cached prefix length in tokens.
    pub fn seq_len(&self) -> usize {
        match self {
            Self::V3(c) => c.seq_len,
            Self::V4(c) => c.seq_len,
        }
    }

    /// Estimated memory footprint in bytes.
    pub fn bytes(&self) -> usize {
        match self {
            Self::V3(c) => c.bytes_f32(),
            Self::V4(c) => {
                let kv_bytes: usize = c.bytes_bf16() * 2;
                let engram_bytes = if c.engram_state.is_some() { 4096 } else { 0 };
                kv_bytes + engram_bytes
            }
        }
    }

    /// Whether this cached state can be safely truncated to a shorter prefix length `k < seq_len`.
    pub fn can_truncate(&self) -> bool {
        match self {
            Self::V3(_) => true,
            Self::V4(c) => c.engram_state.is_none() && !c.has_compression && c.seq_len <= c.window_size,
        }
    }

    /// Clone this state truncated to `new_len` tokens (or `None` if `new_len > seq_len` or non-truncatable).
    pub fn truncate_clone(&self, new_len: usize) -> Option<Self> {
        let cur = self.seq_len();
        if new_len == cur {
            return Some(self.clone());
        }
        if new_len > cur || !self.can_truncate() {
            return None;
        }
        match self {
            Self::V3(c) => {
                let mut out = c.clone();
                let d = out.entry_dim();
                for layer in &mut out.layers {
                    layer.truncate(new_len * d);
                }
                out.seq_len = new_len;
                Some(Self::V3(out))
            }
            Self::V4(c) => {
                let mut out = c.clone();
                let hd = out.head_dim;
                for layer in &mut out.layers {
                    for v in &mut layer.win_kv[new_len * hd..] {
                        *v = 0.0;
                    }
                }
                out.seq_len = new_len;
                Some(Self::V4(out))
            }
        }
    }
}

/// Statistics for [`DeepSeekPrefixCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeepSeekPrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub saved_prefill_tokens: u64,
    pub entries: usize,
    pub bytes: usize,
    pub max_bytes: usize,
    pub max_entries: usize,
}

#[derive(Clone, Debug)]
struct PrefixCacheEntry {
    adapter_id: u64,
    tokens: Vec<u32>,
    state: DeepSeekPrefixState,
    last_logits: Vec<f32>,
    bytes: usize,
    last_used: u64,
}

/// LRU prefix KV-cache for DeepSeek-V3 MLA (`MlaKvCache`) and DeepSeek-V4 CSA + Engram (`CsaKvCache`).
///
/// Stores snapshots of `(prompt_tokens, kv_state, last_logits)` under a configurable entry count and
/// byte budget, evicting the least-recently-used entries when full.
#[derive(Clone, Debug)]
pub struct DeepSeekPrefixCache {
    entries: Vec<PrefixCacheEntry>,
    max_entries: usize,
    max_bytes: usize,
    cur_bytes: usize,
    tick: u64,
    hits: u64,
    misses: u64,
    saved_prefill_tokens: u64,
}

impl DeepSeekPrefixCache {
    /// Create a prefix cache with explicit `max_entries` and `max_bytes` limits.
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries,
            max_bytes,
            cur_bytes: 0,
            tick: 0,
            hits: 0,
            misses: 0,
            saved_prefill_tokens: 0,
        }
    }

    /// Create a prefix cache with a memory budget specified in MiB.
    pub fn with_budget_mb(max_entries: usize, max_mb: usize) -> Self {
        Self::new(max_entries, max_mb.saturating_mul(1024 * 1024))
    }

    /// Update the memory budget in MiB, evicting LRU entries if needed (`0` disables caching).
    pub fn set_budget_mb(&mut self, max_mb: usize) {
        self.max_bytes = max_mb.saturating_mul(1024 * 1024);
        self.evict_if_needed();
    }

    /// Update the maximum number of cached entries, evicting LRU entries if needed.
    pub fn set_max_entries(&mut self, max_entries: usize) {
        self.max_entries = max_entries;
        self.evict_if_needed();
    }

    /// Clear all cached KV entries (preserving cumulative stats).
    pub fn clear(&mut self) {
        self.entries.clear();
        self.cur_bytes = 0;
    }

    /// Snapshot current cache statistics.
    pub fn stats(&self) -> DeepSeekPrefixCacheStats {
        DeepSeekPrefixCacheStats {
            hits: self.hits,
            misses: self.misses,
            saved_prefill_tokens: self.saved_prefill_tokens,
            entries: self.entries.len(),
            bytes: self.cur_bytes,
            max_bytes: self.max_bytes,
            max_entries: self.max_entries,
        }
    }

    fn evict_if_needed(&mut self) {
        if self.max_bytes == 0 || self.max_entries == 0 {
            self.entries.clear();
            self.cur_bytes = 0;
            return;
        }
        while self.entries.len() > self.max_entries || self.cur_bytes > self.max_bytes {
            let Some((lru_idx, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.last_used) else {
                break;
            };
            let removed = self.entries.swap_remove(lru_idx);
            self.cur_bytes = self.cur_bytes.saturating_sub(removed.bytes);
        }
    }

    /// Find the longest usable cached prefix for `prompt` (adapter_id = 0 / base).
    ///
    /// Returns `Some((matched_len, restored_state, exact_last_logits))` on a hit (updating LRU recency
    /// and `hits` / `saved_prefill_tokens`), or `None` on a miss (incrementing `misses`).
    pub fn longest_prefix_match(
        &mut self,
        prompt: &[u32],
    ) -> Option<(usize, DeepSeekPrefixState, Option<Vec<f32>>)> {
        self.longest_prefix_match_for(0, prompt)
    }

    /// Find the longest usable cached prefix for `prompt` scoped to `adapter_id` so KV states never
    /// cross-contaminate across LoRA adapters.
    pub fn longest_prefix_match_for(
        &mut self,
        adapter_id: u64,
        prompt: &[u32],
    ) -> Option<(usize, DeepSeekPrefixState, Option<Vec<f32>>)> {
        if self.max_bytes == 0 || self.max_entries == 0 || prompt.is_empty() {
            self.misses += 1;
            return None;
        }

        let mut best: Option<(usize, usize, bool, u64)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.adapter_id != adapter_id {
                continue;
            }
            let lcp = e
                .tokens
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if lcp == 0 {
                continue;
            }
            let (usable_len, exact_logits) = if lcp == e.tokens.len() {
                (lcp, lcp == prompt.len() && !e.last_logits.is_empty())
            } else {
                if !e.state.can_truncate() {
                    continue;
                }
                if lcp == prompt.len() {
                    if lcp <= 1 {
                        continue;
                    }
                    (lcp - 1, false)
                } else {
                    (lcp, false)
                }
            };
            let cand = (idx, usable_len, exact_logits, e.last_used);
            let better = match best {
                None => true,
                Some((_, b_len, b_exact, b_used)) => {
                    usable_len > b_len
                        || (usable_len == b_len && exact_logits && !b_exact)
                        || (usable_len == b_len && exact_logits == b_exact && e.last_used > b_used)
                }
            };
            if better {
                best = Some(cand);
            }
        }

        if let Some((best_idx, usable_len, exact_logits, _)) = best {
            self.tick += 1;
            self.entries[best_idx].last_used = self.tick;
            let state = self.entries[best_idx].state.truncate_clone(usable_len)?;
            let logits = if exact_logits {
                Some(self.entries[best_idx].last_logits.clone())
            } else {
                None
            };
            self.hits += 1;
            self.saved_prefill_tokens += usable_len as u64;
            Some((usable_len, state, logits))
        } else {
            self.misses += 1;
            None
        }
    }

    /// Insert (or refresh) a cached prefix snapshot under the configured LRU budget (adapter_id = 0 / base).
    pub fn insert(&mut self, tokens: Vec<u32>, state: DeepSeekPrefixState, last_logits: Vec<f32>) {
        self.insert_for(0, tokens, state, last_logits);
    }

    /// Insert (or refresh) a cached prefix snapshot tagged with `adapter_id` under the configured LRU budget.
    pub fn insert_for(
        &mut self,
        adapter_id: u64,
        tokens: Vec<u32>,
        state: DeepSeekPrefixState,
        last_logits: Vec<f32>,
    ) {
        if self.max_bytes == 0 || self.max_entries == 0 || tokens.is_empty() {
            return;
        }
        debug_assert_eq!(tokens.len(), state.seq_len());
        let bytes = state.bytes() + last_logits.len() * 4 + tokens.len() * 4;
        if bytes > self.max_bytes {
            return;
        }
        self.tick += 1;
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.adapter_id == adapter_id && e.tokens == tokens)
        {
            self.cur_bytes = self.cur_bytes.saturating_sub(existing.bytes);
            existing.state = state;
            existing.last_logits = last_logits;
            existing.bytes = bytes;
            existing.last_used = self.tick;
            self.cur_bytes += bytes;
        } else {
            self.entries.push(PrefixCacheEntry {
                adapter_id,
                tokens,
                state,
                last_logits,
                bytes,
                last_used: self.tick,
            });
            self.cur_bytes += bytes;
        }
        self.evict_if_needed();
    }
}

// ----------------------------------------------------------------------------------------------- Multi-LoRA Registry

/// In-memory Multi-LoRA registry for DeepSeek-V3 and DeepSeek-V4 runners.
///
/// Assigns each registered adapter a unique non-zero `adapter_id: u64` (`0` is reserved for the
/// frozen base model / LoRA disabled) so prefix KV-cache entries stay isolated per adapter while
/// hot-swapping adapters in memory with zero base-weight reload.
#[derive(Clone, Debug)]
pub struct DsLoraRegistry<T> {
    adapters: BTreeMap<String, (u64, T)>,
    next_id: u64,
    active_id: u64,
    active_name: Option<String>,
}

impl<T> Default for DsLoraRegistry<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> DsLoraRegistry<T> {
    pub fn new() -> Self {
        Self {
            adapters: BTreeMap::new(),
            next_id: 1,
            active_id: 0,
            active_name: None,
        }
    }

    pub fn register(&mut self, name: &str, adapter: T) -> Result<u64, String> {
        let name = name.trim();
        if name.is_empty() {
            return Err("register_lora_adapter: empty adapter name".into());
        }
        if name == "base" {
            return Err("register_lora_adapter: 'base' is reserved for the frozen base model".into());
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.adapters.insert(name.to_string(), (id, adapter));
        Ok(id)
    }

    pub fn get(&self, name: &str) -> Option<(u64, &T)> {
        self.adapters.get(name).map(|(id, a)| (*id, a))
    }

    pub fn registered_names(&self) -> Vec<String> {
        self.adapters.keys().cloned().collect()
    }

    pub fn active_id(&self) -> u64 {
        self.active_id
    }

    pub fn active_name(&self) -> Option<&str> {
        self.active_name.as_deref()
    }

    pub fn set_active(&mut self, id: u64, name: Option<String>) {
        self.active_id = id;
        self.active_name = name;
    }

    pub fn allocate_ephemeral_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }
}

pub(super) fn resolve_lora_safetensors_path(path: &Path) -> std::path::PathBuf {
    if path.is_dir() {
        let peft = path.join("adapter_model.safetensors");
        if peft.is_file() {
            return peft;
        }
    }
    path.to_path_buf()
}

pub(crate) fn mean_pool_l2_normalize(x_norm: &[f32], n_tok: usize, h: usize) -> Vec<f32> {
    let mut pooled = vec![0.0f32; h];
    let inv_n = 1.0 / (n_tok.max(1) as f32);
    for t in 0..n_tok {
        let row = &x_norm[t * h..(t + 1) * h];
        for d in 0..h {
            pooled[d] += row[d] * inv_n;
        }
    }
    let norm = pooled
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt() as f32;
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for v in &mut pooled {
            *v *= inv;
        }
    }
    pooled
}
