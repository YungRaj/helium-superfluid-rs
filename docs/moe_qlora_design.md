# Helium MoE QLoRA — shared design spec (v0)

Goal: QLoRA fine-tuning (SFT / DPO / GRPO), GPU inference and serving of large HuggingFace
**Qwen3-MoE** models (dev: tiny random configs + Qwen3-30B-A3B; target: Qwen3-235B-A22B) in Helium,
split across up to 2 GPUs. Everything must be verifiable locally (macOS, no GPU, no torch in the system
Python) before any RunPod time is spent. RunPod budget for the whole project is capped; do NOT launch pods.

## Architecture (Qwen3-MoE) — verify every detail against `transformers` source (modeling_qwen3_moe.py)
- Token embedding `model.embed_tokens.weight [vocab, hidden]`, final `model.norm.weight`, `lm_head.weight`
  (untied unless `tie_word_embeddings`).
- Per layer i (`model.layers.{i}.`): `input_layernorm.weight`, `post_attention_layernorm.weight` (RMSNorm,
  `rms_norm_eps`), attention `self_attn.{q,k,v,o}_proj.weight` (no bias unless `attention_bias`),
  per-head RMSNorm `self_attn.q_norm.weight`, `self_attn.k_norm.weight` [head_dim] applied BEFORE RoPE,
  GQA (`num_attention_heads`, `num_key_value_heads`, explicit `head_dim`), RoPE (`rope_theta`,
  rotate-half convention, check `rope_scaling`).
- MLP: sparse MoE block on layers where `(i+1) % decoder_sparse_step == 0` and `i not in mlp_only_layers`,
  else dense SwiGLU with `intermediate_size`. MoE: router `mlp.gate.weight [num_experts, hidden]`,
  softmax over ALL experts in fp32, top-k (`num_experts_per_tok`), renormalize if `norm_topk_prob`,
  experts `mlp.experts.{e}.{gate,up,down}_proj.weight` with `moe_intermediate_size`, SwiGLU (silu(gate)*up).
  Aux load-balancing loss (`router_aux_loss_coef`) optional in training (router frozen by default anyway).

### Verified details / spec corrections (checked against transformers 5.25 `modeling_qwen3_moe.py`)
- Router: `router_logits = F.linear(x, W_router)` in the model dtype, then `softmax(dtype=float32)` over all
  experts, `topk` on the **probabilities** (descending), divide by the top-k sum iff `norm_topk_prob`, cast
  back to the model dtype. Each expert output is multiplied by its routing weight and index-added. Helium:
  f32 hidden x bf16 router with f32 accumulation (HF real models compute logits bf16 x bf16 — tiny diff).
  Gradients DO flow through the routing weights into x (router weight itself frozen).
- Aux loss is only added when `output_router_logits=True` (default False) — not part of the default loss.
- q/k norm: `q_norm(q_proj(x).view(..., head_dim))` per head (weight `[head_dim]`), then RoPE; v has no norm.
- RoPE: `inv_freq = 1/theta^(arange(0,d,2)/d)` in f32, `emb = cat(freqs, freqs)`, rotate-half
  (`x*cos + rotate_half(x)*sin`, `rotate_half = cat(-x2, x1)`). Attention scale `head_dim^-0.5`, causal.
- Sparse-layer rule exactly as stated above (`mlp_only_layers` checked first, `num_experts > 0` required).
- Config field names: transformers v5 serializes `num_experts` as `num_local_experts` and RoPE as
  `rope_parameters {rope_type, rope_theta}`; v4 / Qwen release configs use `num_experts`, `rope_theta`,
  `rope_scaling`. Both accepted. Rejected loudly: `use_sliding_window=true` (v5 would apply it to ALL
  layers), any non-default `rope_scaling`/`rope_type` (YaRN etc.), `hidden_act != silu`,
  `quantization_config` (pre-quantized checkpoints), nested `text_config`, unknown extra tensors.
- transformers v5 in-memory experts are fused (`gate_up_proj [E, 2I, H]` = gate rows then up rows,
  `down_proj [E, H, I]`); `save_pretrained` converts back to per-expert names. The Helium loader accepts both.
- RMSNorm: `w * (x * rsqrt(mean(x^2) + eps))` with the variance in f32.

## Storage / quantization
- Frozen base linear weights (attention q/k/v/o, expert gate/up/down, dense MLP) stored as **NF4**:
  row-major `[out, in]` as in HF, quantized along `in` in blocks of 64 consecutive elements;
  two 4-bit codes per byte (low nibble = even element), per-block absmax scale stored as f32
  (`scales[out * in / 64]`). Codebook = the standard 16-value QLoRA NF4 table. `in % 64 == 0` required
  (fallback to bf16 storage otherwise).
- Embeddings, lm_head, router weights: **bf16**, frozen. Norm weights: f32, frozen.
- Loader streams safetensors shards (mmap / chunked reads, handle `model.safetensors.index.json`),
  converts bf16/fp16/f32 → NF4 per tensor; peak extra RAM ≈ one tensor. Never materialize the full model in f32.
- Helium on-disk quantized format: `.hsfq` directory or single file — implementer's choice, documented.

## LoRA
- Trainable adapters (f32 master + AdamW state): `A [r, in]`, `B [out, r]`, `y += (alpha/r) * x A^T B^T`,
  B zero-init, A Kaiming-uniform. Default targets: q,k,v,o. Optional: expert gate/up/down (per-expert,
  flag), dense MLP. Save/load as Helium adapter file AND export to PEFT-compatible safetensors names
  (`base_model.model.<module>.lora_A.weight` / `lora_B.weight` + adapter_config.json).

## Compute precision
- Activations f32 in memory; GEMMs use BF16 tensor cores (mma.sync m16n8k16, f32 accumulate) on GPU,
  NF4 dequantized to bf16 in shared memory/registers inside the GEMM (never a full bf16 copy of a weight).
- Backward only needs dX through frozen weights (no dW for base), plus LoRA grads.
- Activation recomputation per layer (store only layer inputs).

## Interfaces (ownership to avoid edit conflicts)
- `crates/helium-moe/` (new crate): config, NF4 quant/dequant (CPU), streaming loader, CPU reference
  forward/backward (LoRA grads) + KV-cache generation, adapter save/load/PEFT export, tests + fixtures.
- `crates/helium-kernels/cpp/helium_qlora.cuh` (+ FFI in `helium-kernels/src/lib.rs`, append-only):
  CUDA NF4 GEMMs (fwd `Y = X W^T`, bwd `dX = dY W`), LoRA fused paths, MoE router top-k,
  token permute/unpermute, grouped expert GEMMs, their backward.
- GPU trainer/inference assembly, multi-GPU layer split, CLI wiring: later phase.

## Verification ladder (all local, zero Python — Rust + C++ only)
1. Rust fixture generator (`helium_moe::fixture`, also `cargo run -p helium-moe --example qwen3moe -- tiny
   <dir>`) writes tiny random Qwen3-MoE checkpoints in real HF layout: `config.json`, sharded
   `model-0000k-of-0000n.safetensors` + `model.safetensors.index.json`, BF16/F16/F32, per-expert or
   transformers-v5 fused expert tensors. Generated in temp dirs at test time; nothing committed.
2. Optimized f32 CPU path (`helium_moe::model`) vs an independent, deliberately naive **f64 scalar-tape
   autodiff reference** (`helium_moe::reference`): logits, per-layer hidden states, loss, every LoRA grad
   (per module), dX w.r.t. embeddings — tight tolerance (~2e-4 rel logits, ~2e-3 rel grads) on F32, and on
   NF4 against the reference evaluated on the same dequantized weights. BF16 storage of a BF16 checkpoint is
   bit-identical to F32. NF4 vs unquantized: loose (relative logit RMS < 0.35 on the tiny random model).
3. Finite differences: f64 FD validates the reference tape; f32 FD validates LoRA grads and dX of the
   optimized path directly. Known-answer unit tests: RoPE, q/k head-norm (+FD), router softmax/top-k/renorm
   and tie rule, cross-entropy, NF4 layout, and bit-exact agreement with the shared CUDA NF4 vectors.
4. CUDA kernels: `scripts/check_cuda.sh` (clang) + CPU warp simulator comparing against the CPU reference.
5. Real weights (later, on a GPU pod / large-RAM box): load an actual Qwen3-MoE checkpoint
   (`Qwen3MoeWeights::load_hf_dir` or `convert_hf_to_hsfq` + `load_hsfq`) and check perplexity + greedy
   generation (`--example qwen3moe -- eval <model> --text f.txt --prompt ...`).
   HF-produced golden fixtures were generated once early on but were deleted (not regenerable in-repo).

## NF4 quantization rule (normative) + shared test vectors
- Per 64-element block along `in`: `absmax = max |w|` (f32), stored as the block scale.
  `q = w / absmax` (f32 division); `code = argmin_i |q - NF4[i]|` computed in f32, **ties -> lower i**
  (equivalent to midpoint thresholds). `absmax == 0` -> scale 0 and all codes 7 (0.0).
- Byte `j` of a row = `code(2j) | code(2j+1) << 4`. Dequant = `NF4[code] * scale` in f32 (GPU then rounds
  to bf16 for the tensor-core MMA; the small-M GEMV path stays f32).
- Codebook (f32): -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
  -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534,
  0.16093020141124725, 0.24611230194568634, 0.33791524171829224, 0.44070982933044434,
  0.5626170039176941, 0.7229568362236023, 1.0.
- Test vectors: `crates/helium-kernels/cuda_check/nf4_vectors.txt` (4x128 matrix incl. zero block, exact
  codebook multiples, negative absmax, tiny/large/constant/ramp blocks; codes, scales, dequant, plus
  `y = x·Wᵀ` and `dx = dy·W` in f64→f32). Format: `# comments`, then sections `<name> <rows> <cols>`
  followed by one whitespace-separated line per row (`codes_hex`: 2 hex digits per byte, row order).
  Generated + checked by `scripts/sim_qlora.sh` (C++); a Rust test in helium-kernels
  (`nf4_fixture_matches_documented_rule`) re-derives every code/scale/dequant from this rule.
  The helium-moe CPU NF4 implementation should assert bit-exact codes/scales/dequant on this file.
  -> done: `helium_moe::nf4::tests::shared_cuda_vectors_bit_exact` (codes, scales, dequant bit-exact; y/dx
  through `Linear` within 1e-5). The argmin rule is the normative one (it can differ from f32 midpoint
  thresholds for q within an ulp of a midpoint); helium-moe implements argmin with f32 division.

## CUDA kernels (`cpp/helium_qlora.cu` + `.cuh`, C ABI `cpp/helium_qlora_api.h`)
- `hsf_nf4_linear_fwd/bwd`: `Y (+)= X Wᵀ`, `dX (+)= dY W` (device pointers, M tails ok, in/out % 64).
- `hsf_lora_fwd/bwd`: `tmp = x Aᵀ` (saved), `y += s·tmp Bᵀ`; `dB += s·dyᵀtmp`, `dA += dtmpᵀx`, `dx += dtmp A`.
- `hsf_moe_forward/backward` on `HsfMoeWeights` (bf16 router, NF4 experts contiguous per layer) and an
  `HsfMoeWorkspace` (`hsf_moe_workspace_bytes/carve`). Routing semantics: fp32 softmax over all experts,
  top-k descending with ties -> lower expert id, optional renorm. Backward gives dx through the experts
  AND through the routing weights (`dw -> renorm -> softmax -> dlogits -> dx += dlogits · W_router`).
  Router logits are computed from the f32 hidden state with fp32 accumulation (HF does bf16 x bf16).
- Verification: `scripts/check_cuda.sh` (clang sm_80 + sm_75), `scripts/sim_qlora.sh` (CPU warp
  simulator running the real kernels/orchestration/self-test vs fp64), `hsf_qlora_selftest` /
  `helium_kernels::qlora_selftest` + `qlora_bench` for pod runs.


## helium-moe crate (`crates/helium-moe`) — API + on-disk formats
- `Qwen3MoeConfig::from_file / from_json_str` (+ `is_sparse_layer(i)`, `q_dim()`, `kv_dim()`, `raw_json`).
- `nf4::{Nf4Tensor::quantize(w, out, in), dequant_rows, quantize_into, dequant_range, nf4_encode, NF4_CODEBOOK}`.
- `st::{StFile, StCollection, StWriter}`: positioned-read safetensors reader (one tensor or a byte sub-range at a
  time), sharded-dir resolver (`model.safetensors.index.json`), streaming writer with a pre-planned header.
- `weights::Qwen3MoeWeights::{load_hf_dir(dir, LinearFormat::{Nf4,Bf16,F32}), load_hsfq(path), nbytes()}`;
  `convert_hf_to_hsfq(src_dir, out, fmt)`; `canonical_tensors(cfg)` (canonical HF names + kinds, on-disk order);
  `Linear { out_dim, in_dim, w: WeightStore::{Nf4,Bf16,F32}, bias }` with `forward` (`y = x Wᵀ + b`),
  `backward_dx` (`dx += dy W`), `rows_f32` (chunked dequant). Peak extra RAM during load/convert: one source
  tensor in f32 + its quantized copy (fused experts are read per-expert slice).
- `.hsfq` = ONE safetensors file: metadata `format=helium-qwen3moe-hsfq, version=1, linear_format, config_json`;
  NF4 linear `X.weight` -> `X.weight.nf4` (U8 `[out, in/2]`) + `X.weight.absmax` (F32 `[out, in/64]`); linears
  with `in % 64 != 0` and bf16 mode -> BF16 `X.weight`; biases/norms F32; embed / lm_head (absent if tied) /
  router BF16; experts always per-expert names; tensors in canonical order (embed, layer 0..L-1, norm,
  lm_head); data section 64-byte aligned. A GPU loader can `StFile::open` it and stream `read_bytes(name)`.
- `lora::{LoraSet::new(cfg, LoraConfig{r, alpha, targets: LoraTargets{q,k,v,o,dense_mlp,experts}}, seed), zeros_like,
  for_each(_mut) (HF module names), get(_mut), flatten, save(path, Option<&LoraAdamW>), load, export_peft(dir,
  base), import_peft}`, `LoraAdamW::{new, step}`. Helium adapter = F32 safetensors `<module>.lora_A [r,in]`,
  `<module>.lora_B [out,r]` (+ `.adam_m/.adam_v`), metadata `format=helium-moe-lora, r, alpha, targets,
  adam_step`. PEFT: `adapter_model.safetensors` (`base_model.model.<module>.lora_{A,B}.weight`, F32) +
  `adapter_config.json` (`target_modules` = suffix list for attention-only, else an exact `re.fullmatch` regex).
  Expert adapters use per-expert module names `model.layers.L.mlp.experts.E.{gate,up,down}_proj`.
- `model::Qwen3MoeModel::new(&weights, Option<&LoraSet>)`: `embed`, `forward(tokens, b, t, want_hidden)`,
  `forward_embeds`, `forward_backward_embeds(x0, b, t, &mut |logits| (loss, dlogits))` (any loss: SFT/DPO/GRPO),
  `lm_loss_and_grads(tokens, targets, b, t)` (targets pre-shifted, -100 ignored, mean), `lm_loss`,
  `forward_step(tokens, &mut KvCache)`, `generate(prompt, max_new, &SamplerConfig, seed, stop)`.
  `TrainOut { loss, logits, grads: Option<LoraSet>, d_embeds }`. Free functions: `route` (router semantics),
  `rmsnorm_rows(_bwd)`, `rope_inv_freq`, `rope_apply(_bwd)`, `cross_entropy`.
- `reference::RefModel::run(...)` naive f64 tape reference; `fixture::{tiny_config_json, write_tiny_checkpoint}`.
- Known gaps: CPU path is a reference (single-threaded attention, stores all activations, no recompute); no
  aux load-balancing loss in backward; no YaRN / sliding window; KV cache single-sequence; padding masks not
  supported (equal-length batches; use -100 targets for padding positions at the end).

## GPU QLoRA training runtime (`helium_moe::gpu`, `cpp/helium_moe_ops.*`)
- API: `GpuQwen3Moe::load(&weights, &lora, &GpuOptions)` / `load_hsfq(path, ..)` (feature `cuda`; the
  generic `with_backend` / `with_feed` work with any `gpu::Backend`), `forward_backward(Input, targets, b, t,
  TokenLoss, want_d_embeds)` with `TokenLoss::{CrossEntropy, CrossEntropyDenom(n), Logprob(hook), Logits(hook)}`,
  `train_step(&[Batch], &AdamWConfig)` (grad accumulation over micro-batches, global-mean CE, clip, AdamW),
  `zero_grad / grad_norm / optimizer_step`, `lm_loss`, `forward_logprobs`, `forward_logits`, `hidden_states`,
  `set_lora_enabled(false)` (frozen reference model for DPO/GRPO), `lora / lora_grads / adam_state / set_lora /
  set_adam_state / save_adapter / export_peft`.
- Device memory: NF4 linears as codes + f32 absmax (experts contiguous per projection, the `HsfMoeWeights`
  layout), bf16 embedding / lm_head / routers, f32 norms / biases; nothing is expanded to f32. Per partition:
  LoRA arena (params, grads, AdamW m, v; f32, adapters padded to 64 floats; one AdamW / sum-of-squares launch
  per device), stored layer inputs (`(layers+1) x tokens x hidden` f32), one per-layer working set (attention
  activations, MoE workspace or dense SwiGLU buffers, LoRA `x A^T` tmps, backward buffers). Last partition:
  final norm, lm_head, chunked logits `[lm_chunk, vocab]` f32 + bf16 scratch, per-token targets / weights /
  lse / logp. Tied lm_head shares the embedding when first and last partitions share a device.
- Schedule: forward stores only layer inputs; backward walks layers in reverse, recomputing each layer's forward
  from its stored input (skipped for the last layer of each partition, whose state is still resident) and then
  running its backward. LoRA grads accumulate across calls. Router frozen; gradients flow through the routing weights into x (kernel semantics).
- Loss head: rmsnorm -> per chunk: logits = hn W^T (cuBLAS GemmEx bf16 x bf16 -> f32, SIMT fallback) ->
  `ce_rows` (lse, logp[t], in-place dlogits = w_row (onehot - softmax)) -> dhn = dlogits W. Mean CE uses
  w_row = -1/n_valid (single pass); `Logprob` hooks run a logp pass, call the hook on the host (n floats), then
  a gradient pass with w_row = dL/dlogp.
- Multi-GPU: contiguous layer partitions on `GpuOptions.devices` (`[0, 0]` = forced 2-way split on one GPU),
  explicit `cudaSetDevice` before every partition's work, activations / grads handed over with
  `cudaMemcpyPeer` (peer access enabled when available, host staging fallback); per-device cuBLAS handles and
  attention shared-memory attributes. Automatic split (`gpu::plan::auto_split`) minimizes the max fill ratio;
  `gpu::plan::estimate` gives exact per-device bytes (+1 GiB runtime overhead), callable without CUDA.
- Verification: `scripts/check_cuda.sh` (sm_80/sm_75), `scripts/sim_moe_ops.sh` (warp simulator: every new
  kernel + chunked lm_head/CE pipeline vs fp64), `cargo test -p helium-moe gpu::` runs the whole trainer on
  `HostBackend` (CPU emulation with virtual devices that rejects pointers from the wrong device) against the CPU
  reference model on GPU-shaped tiny models (logits/hidden/loss/LoRA grads/d_embeds ~1e-6 rel, 1-3 partitions,
  same-device split, hsfq streaming, estimator == actual allocations). On a pod: `qwen3moe_gpu kernels` and
  `qwen3moe_gpu selftest [--devices 0,0 --split 2,2]` (CUDA vs CPU reference, bf16 tolerances).
- Expert LoRA (`LoraTargets.experts`): per-expert A/B for gate/up/down stored per projection as contiguous
  `[E][pad64(r*in)]` / `[E][pad64(out*r)]` blocks in the partition arena. CUDA path (`hsf_mo_moe_lora_forward /
  backward`, `helium_moe_ops.cuh`) composes the grouped NF4 kernels with FP32 grouped-LoRA kernels over the
  expert-contiguous permuted rows: g|u += s (x A^T) B^T after the fused gate/up GEMM, h recomputed, yp += LoRA-down;
  backward saves g|u, runs the fused dSwiGLU, adds the LoRA-down dh through dSwiGLU, then LoRA gate/up dx and
  per-expert dA/dB reductions (deterministic, no atomics). Extra workspace `P x (4r + 3I)` f32 per partition.
  Simulator: grouped kernels vs fp64 ~1e-7; B = 0 reproduces the plain MoE kernels bit-exactly; full path vs fp64
  ~2-3e-3 (bf16 GEMMs).
- Generation (`gpu/generate.rs`): `generate_batch(prompts, max_new, &SamplerConfig, seed, stop) -> Vec<GenOut {
  tokens, logprobs, finished }>` and `generate_n(prompt, n, ..)` (GRPO group: prompt prefilled once, KV pages shared
  via `KvPageTable::fork`, partial last page copied with `kv_copy_pages` on every layer). Paged KV pools per layer
  on the layer's device (`GenOptions { page_size, kv_f32, max_seqs, max_len }`, bf16 default), chunked prefill
  (`attn_prefill`, chunks <= max_batch*max_seq rows), batched decode (`attn_decode`, split-K workspace) with
  per-sequence retirement on stop / max_new, GPU sampling (`hsf_sample`, Philox stream = sequence index / completion
  index, step = tokens generated) returning `log softmax(logits/T)[tok]`. Reuses the training work buffers and NF4
  GEMMs (GEMV path for <= 8 rows), respects `set_lora_enabled` and expert LoRA. Host emulation reproduces the CPU
  `generate` greedy tokens exactly (f32 KV) incl. 2-partition placements, chunked prefill and forks.
