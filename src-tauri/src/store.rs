//! Settings and conversations, stored as JSON in the app's config/data folders.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::engine::{GenOptions, LoadOptions};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Extra folders scanned for .gguf files (besides the app's own models folder).
    pub model_dirs: Vec<PathBuf>,
    pub load: LoadOptions,
    pub generation: GenOptions,
    pub system_prompt: String,
    /// Local HTTP API (Ollama / OpenAI compatible) on 127.0.0.1.
    pub api_enabled: bool,
    pub api_port: u16,
    /// Load the last used model at start-up.
    pub auto_load: bool,
    pub last_model: Option<PathBuf>,
    pub image: ImageSettings,
    pub music: MusicSettings,
}

/// Music generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MusicSettings {
    /// Preset id (`music::PRESETS`).
    pub model: Option<String>,
    /// Seconds; 0 = the model decides.
    pub duration: f32,
    /// Lyrics language ("ko", "en", ...); empty = detect.
    pub language: String,
    pub instrumental: bool,
    /// Negative = random.
    pub seed: i64,
}

impl Default for MusicSettings {
    fn default() -> Self {
        Self { model: None, duration: 0.0, language: String::new(), instrumental: false, seed: -1 }
    }
}

/// Image generation. 0 values mean the model's default.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ImageSettings {
    /// Preset id (`images::PRESETS`) or a path to a single-file checkpoint.
    pub model: Option<String>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f32,
    /// Negative = random.
    pub seed: i64,
    pub negative: String,
}

impl Default for ImageSettings {
    fn default() -> Self {
        Self { model: None, width: 0, height: 0, steps: 0, cfg: 0.0, seed: -1, negative: String::new() }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model_dirs: Vec::new(),
            load: LoadOptions::default(),
            generation: GenOptions::default(),
            system_prompt: String::new(),
            api_enabled: false,
            api_port: 11435,
            auto_load: true,
            last_model: None,
            image: ImageSettings::default(),
            music: MusicSettings::default(),
        }
    }
}

impl Settings {
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        write_atomic(path, &serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<serde_json::Value>,
    /// Other fields the UI stores (e.g. `image` for generated images), kept as they are.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chat {
    pub id: String,
    pub title: String,
    pub created: u64,
    pub updated: u64,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub messages: Vec<StoredMessage>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatSummary {
    pub id: String,
    pub title: String,
    pub updated: u64,
}

pub struct ChatStore {
    dir: PathBuf,
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

impl ChatStore {
    pub fn new(dir: PathBuf) -> Self {
        let _ = std::fs::create_dir_all(&dir);
        Self { dir }
    }

    fn path(&self, id: &str) -> Result<PathBuf, String> {
        if !valid_id(id) {
            return Err("잘못된 대화 ID".into());
        }
        Ok(self.dir.join(format!("{id}.json")))
    }

    pub fn list(&self) -> Vec<ChatSummary> {
        let mut out = Vec::new();
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return out };
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) != Some("json") {
                continue;
            }
            if let Some(c) = std::fs::read(&p).ok().and_then(|b| serde_json::from_slice::<Chat>(&b).ok()) {
                out.push(ChatSummary { id: c.id, title: c.title, updated: c.updated });
            }
        }
        out.sort_by_key(|c| std::cmp::Reverse(c.updated));
        out
    }

    pub fn get(&self, id: &str) -> Result<Chat, String> {
        let b = std::fs::read(self.path(id)?).map_err(|_| "대화를 찾을 수 없습니다".to_string())?;
        serde_json::from_slice(&b).map_err(|e| format!("대화 파일이 손상되었습니다: {e}"))
    }

    pub fn save(&self, chat: &Chat) -> Result<(), String> {
        let p = self.path(&chat.id)?;
        write_atomic(&p, &serde_json::to_vec(chat).map_err(|e| e.to_string())?)
    }

    pub fn delete(&self, id: &str) -> Result<(), String> {
        let p = self.path(id)?;
        match std::fs::remove_file(p) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(format!("삭제 실패: {e}")),
        }
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).map_err(|e| format!("저장 실패: {e}"))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("저장 실패: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_roundtrip_and_ids() {
        let dir = std::env::temp_dir().join(format!("rust-llm-test-{}", std::process::id()));
        let store = ChatStore::new(dir.clone());
        let chat = Chat {
            id: "abc-1".into(),
            title: "t".into(),
            created: 1,
            updated: 2,
            model: None,
            messages: vec![StoredMessage { role: "user".into(), content: "hi".into(), thinking: None, stats: None, extra: Default::default() }],
        };
        store.save(&chat).unwrap();
        assert_eq!(store.get("abc-1").unwrap().messages.len(), 1);
        assert_eq!(store.list().len(), 1);
        assert!(store.get("../etc/passwd").is_err());
        store.delete("abc-1").unwrap();
        assert!(store.list().is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn settings_tolerate_missing_fields() {
        let s: Settings = serde_json::from_str(r#"{"api_port": 9999, "generation": {"temperature": 0.2}}"#).unwrap();
        assert_eq!(s.api_port, 9999);
        assert_eq!(s.generation.temperature, 0.2);
        assert_eq!(s.generation.top_k, 40);
    }
}
