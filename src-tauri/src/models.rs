//! Finding GGUF models on disk and downloading new ones.
//!
//! Sources scanned: the app's own models folder, folders the user added, and the stores of
//! other local runners that keep plain GGUF files (Ollama blobs, LM Studio, Hugging Face cache),
//! so models already downloaded elsewhere can be used without copying.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct ModelEntry {
    pub name: String,
    pub path: PathBuf,
    pub size: u64,
    /// "local" | "ollama" | "lmstudio" | "huggingface"
    pub source: &'static str,
    /// llama.cpp cannot open it (checked for Ollama models only, see `AppState::check_models`).
    pub incompatible: bool,
}

pub fn scan(app_models: &Path, extra_dirs: &[PathBuf]) -> Vec<ModelEntry> {
    let mut out = Vec::new();
    scan_dir(app_models, "local", 4, &mut out);
    // Image model files (`models/image/`) are not chat models.
    let image_dir = crate::images::image_models_dir(app_models);
    let music_dir = crate::music::music_models_dir(app_models);
    out.retain(|m| !m.path.starts_with(&image_dir) && !m.path.starts_with(&music_dir));
    for d in extra_dirs {
        scan_dir(d, "local", 4, &mut out);
    }
    scan_ollama(&mut out);
    if let Some(home) = dirs::home_dir() {
        scan_dir(&home.join(".lmstudio").join("models"), "lmstudio", 4, &mut out);
        scan_dir(&home.join(".cache").join("lm-studio").join("models"), "lmstudio", 4, &mut out);
    }
    if let Some(hf) = hf_cache_dir() {
        scan_dir(&hf, "huggingface", 5, &mut out);
    }
    // Same file reachable twice (symlinks, overlapping folders): keep the first.
    let mut seen = std::collections::HashSet::new();
    out.retain(|m| seen.insert(std::fs::canonicalize(&m.path).unwrap_or_else(|_| m.path.clone())));
    out.sort_by(|a, b| a.source.cmp(b.source).then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())));
    out
}

fn hf_cache_dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("HF_HUB_CACHE") {
        return Some(PathBuf::from(p));
    }
    if let Some(p) = std::env::var_os("HF_HOME") {
        return Some(PathBuf::from(p).join("hub"));
    }
    dirs::home_dir().map(|h| h.join(".cache").join("huggingface").join("hub"))
}

fn is_model_file(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if !lower.ends_with(".gguf") || lower.contains("mmproj") {
        return false;
    }
    // Split models: llama.cpp loads the rest from the first part.
    if let Some(idx) = lower.rfind("-of-") {
        let before = &lower[..idx];
        return before.ends_with("-00001");
    }
    true
}

fn scan_dir(dir: &Path, source: &'static str, depth: u32, out: &mut Vec<ModelEntry>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let path = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        // metadata() follows symlinks (the HF cache links snapshots to blobs).
        let Ok(md) = std::fs::metadata(&path) else { continue };
        if md.is_dir() {
            if depth > 0 {
                scan_dir(&path, source, depth - 1, out);
            }
        } else if is_model_file(&name) {
            let display = if source == "huggingface" { hf_display_name(&path) } else { None };
            out.push(ModelEntry {
                name: display.unwrap_or_else(|| name.trim_end_matches(".gguf").to_string()),
                path,
                size: md.len(),
                source,
                incompatible: false,
            });
        }
    }
}

/// `.../models--Qwen--Qwen3-GGUF/snapshots/<rev>/Qwen3-Q4_K_M.gguf` -> `Qwen/Qwen3-GGUF · Qwen3-Q4_K_M`
fn hf_display_name(path: &Path) -> Option<String> {
    let repo = path.ancestors().find_map(|a| {
        let n = a.file_name()?.to_str()?;
        n.strip_prefix("models--").map(|r| r.replacen("--", "/", 1))
    })?;
    let file = path.file_stem()?.to_string_lossy();
    Some(format!("{repo} · {file}"))
}

fn ollama_dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("OLLAMA_MODELS") {
        return Some(PathBuf::from(p));
    }
    dirs::home_dir().map(|h| h.join(".ollama").join("models"))
}

/// Ollama keeps `manifests/<host>/<namespace>/<model>/<tag>` (JSON) pointing at `blobs/sha256-...`.
/// The layer with media type `application/vnd.ollama.image.model` is a plain GGUF file.
fn scan_ollama(out: &mut Vec<ModelEntry>) {
    let Some(root) = ollama_dir() else { return };
    let manifests = root.join("manifests");
    let mut files = Vec::new();
    collect_files(&manifests, 4, &mut files);
    for f in files {
        let Ok(rel) = f.strip_prefix(&manifests) else { continue };
        let parts: Vec<String> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        if parts.len() != 4 {
            continue;
        }
        let (host, ns, model, tag) = (&parts[0], &parts[1], &parts[2], &parts[3]);
        let name = if host == "registry.ollama.ai" && ns == "library" {
            format!("{model}:{tag}")
        } else if host == "registry.ollama.ai" {
            format!("{ns}/{model}:{tag}")
        } else {
            format!("{host}/{ns}/{model}:{tag}")
        };
        let Ok(text) = std::fs::read_to_string(&f) else { continue };
        let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else { continue };
        let Some(layers) = json.get("layers").and_then(|l| l.as_array()) else { continue };
        for layer in layers {
            if layer.get("mediaType").and_then(|m| m.as_str()) != Some("application/vnd.ollama.image.model") {
                continue;
            }
            let Some(digest) = layer.get("digest").and_then(|d| d.as_str()) else { continue };
            let blob = root.join("blobs").join(digest.replace(':', "-"));
            if let Ok(md) = std::fs::metadata(&blob) {
                out.push(ModelEntry { name: name.clone(), path: blob, size: md.len(), source: "ollama", incompatible: false });
            }
        }
    }
}

fn collect_files(dir: &Path, depth: u32, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if e.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        match e.file_type() {
            Ok(t) if t.is_dir() && depth > 0 => collect_files(&p, depth - 1, out),
            Ok(t) if t.is_file() => out.push(p),
            _ => {}
        }
    }
}

/// `owner/repo/file.gguf` or `hf.co/owner/repo/file.gguf` -> Hugging Face download URL.
/// Full `http(s)://` URLs are used as given.
pub fn resolve_url(spec: &str) -> Result<String, String> {
    let s = spec.trim();
    if s.starts_with("https://") || s.starts_with("http://") {
        // A `/blob/` page link downloads HTML: use the raw file instead.
        return Ok(if s.contains("huggingface.co/") { s.replacen("/blob/", "/resolve/", 1) } else { s.to_string() });
    }
    let s = s.trim_start_matches("hf.co/").trim_start_matches("huggingface.co/");
    let parts: Vec<&str> = s.splitn(3, '/').collect();
    if parts.len() == 3 && parts[2].to_ascii_lowercase().ends_with(".gguf") {
        return Ok(format!("https://huggingface.co/{}/{}/resolve/main/{}", parts[0], parts[1], parts[2]));
    }
    Err("주소 형식: https://... .gguf 또는 owner/repo/파일명.gguf".into())
}

#[derive(Debug, Clone, Serialize)]
pub struct DownloadProgress {
    pub received: u64,
    pub total: u64,
}

/// Downloads to `<dest>.part` (resuming a previous partial download) and renames when complete.
pub async fn download(
    url: &str,
    dest_dir: &Path,
    cancel: Arc<AtomicBool>,
    mut progress: impl FnMut(DownloadProgress),
) -> Result<PathBuf, String> {
    let file_name = url
        .split(['?', '#'])
        .next()
        .and_then(|u| u.rsplit('/').next())
        .filter(|n| !n.is_empty())
        .ok_or("파일 이름을 알 수 없는 주소입니다")?
        .to_string();
    if !file_name.to_ascii_lowercase().ends_with(".gguf") {
        return Err("GGUF 파일(.gguf) 주소만 받을 수 있습니다".into());
    }
    if dest_dir.join(&file_name).exists() {
        return Err(format!("이미 있는 파일입니다: {file_name}"));
    }
    download_to(url, dest_dir, &file_name, cancel, &mut progress).await
}

/// Downloads `url` to `dest_dir/file_name` (via `.part`, resuming).
pub async fn download_to(
    url: &str,
    dest_dir: &Path,
    file_name: &str,
    cancel: Arc<AtomicBool>,
    progress: &mut impl FnMut(DownloadProgress),
) -> Result<PathBuf, String> {
    use futures_util::StreamExt;
    use tokio::io::AsyncWriteExt;

    tokio::fs::create_dir_all(dest_dir).await.map_err(|e| format!("폴더를 만들 수 없습니다: {e}"))?;
    let dest = dest_dir.join(file_name);
    let part = dest_dir.join(format!("{file_name}.part"));
    let have = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);

    let client = reqwest::Client::builder()
        .user_agent(concat!("rust-llm/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| e.to_string())?;
    let mut req = client.get(url);
    if have > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
    }
    let resp = req.send().await.map_err(|e| format!("다운로드 연결 실패: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(format!("다운로드 실패: HTTP {status}"));
    }
    let resumed = status == reqwest::StatusCode::PARTIAL_CONTENT;
    let mut received = if resumed { have } else { 0 };
    let total = resp.content_length().map(|l| l + received).unwrap_or(0);
    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(resumed)
        .truncate(!resumed)
        .open(&part)
        .await
        .map_err(|e| format!("파일을 쓸 수 없습니다: {e}"))?;
    let mut stream = resp.bytes_stream();
    let mut last = std::time::Instant::now();
    while let Some(chunk) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            let _ = file.flush().await;
            return Err("다운로드를 취소했습니다 (다시 시작하면 이어받습니다)".into());
        }
        let chunk = chunk.map_err(|e| format!("다운로드 중 오류: {e} (다시 시작하면 이어받습니다)"))?;
        file.write_all(&chunk).await.map_err(|e| format!("파일 쓰기 실패: {e}"))?;
        received += chunk.len() as u64;
        if last.elapsed().as_millis() >= 200 {
            last = std::time::Instant::now();
            progress(DownloadProgress { received, total });
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    progress(DownloadProgress { received, total });
    tokio::fs::rename(&part, &dest).await.map_err(|e| format!("파일 이름 변경 실패: {e}"))?;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_file_filter() {
        assert!(is_model_file("Qwen3-8B-Q4_K_M.gguf"));
        assert!(!is_model_file("mmproj-F16.gguf"));
        assert!(is_model_file("big-00001-of-00003.gguf"));
        assert!(!is_model_file("big-00002-of-00003.gguf"));
        assert!(!is_model_file("README.md"));
    }

    #[test]
    fn url_shorthand() {
        assert_eq!(
            resolve_url("Qwen/Qwen3-GGUF/q4.gguf").unwrap(),
            "https://huggingface.co/Qwen/Qwen3-GGUF/resolve/main/q4.gguf"
        );
        assert_eq!(
            resolve_url("https://huggingface.co/a/b/blob/main/x.gguf").unwrap(),
            "https://huggingface.co/a/b/resolve/main/x.gguf"
        );
        assert!(resolve_url("nonsense").is_err());
    }

    #[test]
    fn hf_names() {
        let p = Path::new("/c/hub/models--Qwen--Qwen3-GGUF/snapshots/abc/Qwen3-Q4_K_M.gguf");
        assert_eq!(hf_display_name(p).unwrap(), "Qwen/Qwen3-GGUF · Qwen3-Q4_K_M");
    }
}
