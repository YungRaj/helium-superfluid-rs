//! HuggingFace Hub downloads with curl subprocesses (no Python, no huggingface-cli, no HTTP crate).
//!
//! [`HfHub`] implements [`crate::convert::Fetcher`]: `https://huggingface.co/<repo>/resolve/<rev>/<file>`
//! (`HF_ENDPOINT` overrides the host), written to `<dest>.part` with resume (`-C -`), curl-level retries and
//! an outer retry loop, then renamed into place. `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) is sent as a bearer
//! header through curl's stdin config (`-K -`) so it never appears in the process list. Safetensors files are
//! validated (header + every tensor inside the file) before the rename.

use crate::convert::Fetcher;
use crate::st::StFile;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct HfHub {
    pub repo: String,
    pub revision: String,
    pub endpoint: String,
    pub token: Option<String>,
    /// Outer attempts per file (each runs curl with its own `--retry`).
    pub attempts: u32,
    /// Abort a transfer slower than 1 MB/s for this many seconds (stalled connection).
    pub stall_secs: u32,
}

impl HfHub {
    pub fn new(repo: &str, revision: &str) -> Result<Self, String> {
        if repo.is_empty() || repo.contains("..") || repo.starts_with('/') || repo.split('/').count() != 2 {
            return Err(format!("--hf-repo must look like <org>/<name>, got '{repo}'"));
        }
        let token = std::env::var("HF_TOKEN").ok().or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok()).filter(|t| !t.trim().is_empty());
        Ok(Self {
            repo: repo.to_string(),
            revision: if revision.is_empty() { "main".into() } else { revision.to_string() },
            endpoint: std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into()).trim_end_matches('/').to_string(),
            token,
            attempts: 4,
            stall_secs: 60,
        })
    }

    pub fn url(&self, file: &str) -> String {
        format!("{}/{}/resolve/{}/{}", self.endpoint, self.repo, self.revision, file)
    }

    fn curl_once(&self, file: &str, part: &Path) -> Result<(), String> {
        let mut child = Command::new("curl")
            .args([
                "-sS",
                "-L",
                "--fail",
                "--retry",
                "8",
                "--retry-delay",
                "5",
                "--connect-timeout",
                "30",
                "--speed-limit",
                "1000000",
                "--speed-time",
                &self.stall_secs.to_string(),
                "-C",
                "-",
                "-K",
                "-",
                "-o",
            ])
            .arg(part)
            .arg(self.url(file))
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot run curl: {e}"))?;
        {
            let mut sin = child.stdin.take().ok_or("curl stdin")?;
            if let Some(t) = &self.token {
                let _ = writeln!(sin, "header = \"Authorization: Bearer {}\"", t.trim().replace('"', ""));
            }
        }
        let out = child.wait_with_output().map_err(|e| e.to_string())?;
        if out.status.success() {
            Ok(())
        } else {
            Err(format!("curl {} failed ({}): {}", self.url(file), out.status, String::from_utf8_lossy(&out.stderr).trim()))
        }
    }
}

fn valid(file: &str, p: &Path) -> bool {
    if file.ends_with(".safetensors") {
        StFile::open(p).is_ok()
    } else {
        p.is_file()
    }
}

impl Fetcher for HfHub {
    fn fetch(&self, file: &str, dest: &Path) -> Result<(), String> {
        if file.contains("..") || file.starts_with('/') {
            return Err(format!("refusing suspicious file name '{file}'"));
        }
        let part = dest.with_file_name(format!("{}.part", dest.file_name().and_then(|s| s.to_str()).unwrap_or("download")));
        let mut last = String::new();
        for attempt in 1..=self.attempts.max(1) {
            match self.curl_once(file, &part) {
                Ok(()) if valid(file, &part) => {
                    std::fs::rename(&part, dest).map_err(|e| e.to_string())?;
                    return Ok(());
                }
                Ok(()) => {
                    last = format!("{file}: downloaded file is not a valid safetensors file");
                    let _ = std::fs::remove_file(&part);
                }
                Err(e) => {
                    // `-C -` on an already complete .part returns HTTP 416: accept it if it validates
                    if file.ends_with(".safetensors") && valid(file, &part) {
                        std::fs::rename(&part, dest).map_err(|e| e.to_string())?;
                        return Ok(());
                    }
                    last = e;
                    if last.contains(" 404") || last.contains(" 401") || last.contains(" 403") {
                        break; // not found: do not retry
                    }
                }
            }
            if attempt < self.attempts {
                std::thread::sleep(Duration::from_secs(5 * attempt as u64));
            }
        }
        Err(last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_validation_and_urls() {
        assert!(HfHub::new("Qwen", "main").is_err());
        assert!(HfHub::new("../x/y", "main").is_err());
        let h = HfHub::new("Qwen/Qwen3-235B-A22B", "").unwrap();
        assert_eq!(h.revision, "main");
        assert!(h.url("config.json").ends_with("/Qwen/Qwen3-235B-A22B/resolve/main/config.json"));
        assert!(h.fetch("../etc/passwd", Path::new("/tmp/x")).is_err());
    }
}
