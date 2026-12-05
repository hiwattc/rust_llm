//! State shared by the Tauri commands and the HTTP API.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::Serialize;
use tauri::{AppHandle, Emitter};

use crate::engine::{Engine, GenOptions, ModelInfo};
use crate::models::{self, ModelEntry};
use crate::store::{ChatStore, Settings};
use crate::template::ChatMessage;

pub struct ApiHandle {
    pub port: u16,
    pub shutdown: tokio::sync::oneshot::Sender<()>,
}

pub struct AppState {
    pub app: AppHandle,
    pub engine: Engine,
    pub settings: Mutex<Settings>,
    pub settings_path: PathBuf,
    /// The app's own models folder (downloads go here).
    pub models_dir: PathBuf,
    pub chats: ChatStore,
    /// Generated images (served by the `rimg` scheme).
    pub images_dir: PathBuf,
    pub images: crate::images::ImageGen,
    /// Generated songs.
    pub music_dir: PathBuf,
    pub music: crate::music::MusicGen,
    /// Running generations / downloads by id, for stop buttons.
    pub cancels: Mutex<HashMap<u64, Arc<AtomicBool>>>,
    next_id: AtomicU64,
    pub api: Mutex<Option<ApiHandle>>,
    /// Serialises model switches so two requests cannot load at the same time.
    load_lock: tokio::sync::Mutex<()>,
    /// `check_models` results: path → (file size, opens in llama.cpp).
    probes: Mutex<HashMap<PathBuf, (u64, bool)>>,
}

#[derive(Clone, Serialize)]
struct LoadProgress {
    path: PathBuf,
    progress: f32,
}

impl AppState {
    pub fn new(app: AppHandle, engine: Engine, config_dir: PathBuf, data_dir: PathBuf) -> Self {
        let settings_path = config_dir.join("settings.json");
        let settings = Settings::load(&settings_path);
        Self {
            app,
            engine,
            settings: Mutex::new(settings),
            settings_path,
            models_dir: data_dir.join("models"),
            chats: ChatStore::new(data_dir.join("chats")),
            images_dir: data_dir.join("images"),
            images: crate::images::ImageGen::new(),
            music_dir: data_dir.join("music"),
            music: crate::music::MusicGen::new(),
            cancels: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            api: Mutex::new(None),
            load_lock: tokio::sync::Mutex::new(()),
            probes: Mutex::new(HashMap::new()),
        }
    }

    pub fn settings(&self) -> Settings {
        self.settings.lock().unwrap().clone()
    }

    pub fn update_settings(&self, f: impl FnOnce(&mut Settings)) -> Result<Settings, String> {
        let mut s = self.settings.lock().unwrap();
        f(&mut s);
        s.save(&self.settings_path)?;
        Ok(s.clone())
    }

    pub fn new_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn register_cancel(&self, id: u64, flag: Arc<AtomicBool>) {
        self.cancels.lock().unwrap().insert(id, flag);
    }

    pub fn finish(&self, id: u64) {
        self.cancels.lock().unwrap().remove(&id);
    }

    pub fn cancel(&self, id: u64) {
        if let Some(f) = self.cancels.lock().unwrap().get(&id) {
            f.store(true, Ordering::Relaxed);
        }
    }

    pub fn scan_models(&self) -> Vec<ModelEntry> {
        let dirs = self.settings.lock().unwrap().model_dirs.clone();
        models::scan(&self.models_dir, &dirs)
    }

    /// Marks Ollama models llama.cpp cannot open (Ollama-only GGUF variants of newer models such
    /// as gemma4 / qwen3.5). Other sources ship standard GGUF and are not checked. Each file is
    /// checked once (a dry-run load, ~tens of ms) and cached by size.
    pub async fn check_models(&self, list: &mut [ModelEntry]) {
        for m in list.iter_mut().filter(|m| m.source == "ollama") {
            let cached = self.probes.lock().unwrap().get(&m.path).filter(|(size, _)| *size == m.size).map(|(_, ok)| *ok);
            let ok = match cached {
                Some(ok) => Some(ok),
                None => {
                    let r = self.engine.probe(m.path.clone()).await;
                    if let Some(ok) = r {
                        self.probes.lock().unwrap().insert(m.path.clone(), (m.size, ok));
                    }
                    r
                }
            };
            m.incompatible = ok == Some(false);
        }
    }

    /// A model name as shown in the list (`qwen2.5:7b`, file name without `.gguf`), or a path.
    pub fn resolve_model(&self, name: &str) -> Option<PathBuf> {
        let name = name.trim();
        if name.is_empty() {
            return None;
        }
        let p = PathBuf::from(name);
        if p.is_absolute() && p.is_file() {
            return Some(p);
        }
        let list = self.scan_models();
        let lower = name.to_lowercase();
        let found = list
            .iter()
            .find(|m| m.name == name)
            .or_else(|| list.iter().find(|m| m.name.to_lowercase() == lower))
            // Ollama clients send `name` and `name:latest` interchangeably.
            .or_else(|| {
                let base = lower.trim_end_matches(":latest");
                list.iter().find(|m| m.name.to_lowercase().trim_end_matches(":latest") == base)
            });
        found.map(|m| m.path.clone())
    }

    /// Loads `path` unless it is already the loaded model. Emits progress and change events.
    pub async fn ensure_loaded(&self, path: PathBuf) -> Result<ModelInfo, String> {
        let _guard = self.load_lock.lock().await;
        if let Some(cur) = self.engine.current()
            && cur.path == path
        {
            return Ok(cur);
        }
        let opts = self.settings.lock().unwrap().load.clone();
        let app = self.app.clone();
        let p2 = path.clone();
        self.emit_changed();
        let progress = Box::new(move |progress: f32| {
            let _ = app.emit("model-progress", LoadProgress { path: p2.clone(), progress });
        });
        let res = self.engine.load(path.clone(), opts, progress).await;
        if res.is_ok() {
            let _ = self.update_settings(|s| s.last_model = Some(path));
        }
        self.emit_changed();
        res
    }

    pub async fn unload(&self) {
        let _guard = self.load_lock.lock().await;
        self.engine.unload().await;
        self.emit_changed();
    }

    pub fn emit_changed(&self) {
        let _ = self.app.emit("engine-changed", self.engine.status());
    }

    /// Settings' system prompt in front of a conversation that has none.
    pub fn with_system_prompt(&self, mut messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
        let sp = self.settings.lock().unwrap().system_prompt.clone();
        if !sp.trim().is_empty() && messages.first().is_none_or(|m| m.role != "system") {
            messages.insert(0, ChatMessage::new("system", sp));
        }
        messages
    }

    pub fn gen_defaults(&self) -> GenOptions {
        self.settings.lock().unwrap().generation.clone()
    }
}
