//! Terminal chat against the engine (no GUI), for smoke tests and benchmarks.
//!
//!   cargo run --release --example chat -- <model.gguf | ollama-name> [--ctx N] [--prompt "..."] [--no-think]
//!   cargo run --release --example chat -- --list

use std::io::{BufRead, Write};

use rust_llm_lib::engine::{Engine, GenEvent, GenOptions, LoadOptions};
use rust_llm_lib::template::ChatMessage;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--download") {
        let url = rust_llm_lib::models::resolve_url(&args[1]).unwrap();
        let dir = std::path::PathBuf::from(args.get(2).cloned().unwrap_or_else(|| "models".into()));
        let rt = tokio::runtime::Runtime::new().unwrap();
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let r = rt.block_on(rust_llm_lib::models::download(&url, &dir, cancel, |p| eprint!("\r{} / {}", p.received, p.total)));
        eprintln!("\n{r:?}");
        return;
    }
    let models = rust_llm_lib::models::scan(std::path::Path::new("models"), &[]);
    if args.is_empty() || args[0] == "--list" {
        // Ollama models are dry-run loaded, like the app's model list does.
        let engine = Engine::spawn();
        let rt = tokio::runtime::Runtime::new().unwrap();
        for m in &models {
            let mut note = String::new();
            if m.source == "ollama" {
                let t = std::time::Instant::now();
                let ok = rt.block_on(engine.probe(m.path.clone()));
                note = format!("  [{} {}ms]", if ok == Some(false) { "열 수 없음" } else { "OK" }, t.elapsed().as_millis());
            }
            println!("{:<12} {:>8.2} GB  {}{note}", m.source, m.size as f64 / 1e9, m.name);
        }
        engine.shutdown_blocking();
        return;
    }
    let target = &args[0];
    let path = models
        .iter()
        .find(|m| &m.name == target)
        .map(|m| m.path.clone())
        .unwrap_or_else(|| target.into());
    let mut lo = LoadOptions::default();
    let mut go = GenOptions::default();
    let mut once: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ctx" => { lo.n_ctx = args[i + 1].parse().unwrap(); i += 1; }
            "--prompt" => { once = Some(args[i + 1].clone()); i += 1; }
            "--no-think" => go.think = false,
            "--cpu" => lo.n_gpu_layers = 0,
            "--max" => { go.max_tokens = args[i + 1].parse().unwrap(); i += 1; }
            "--rp" => { go.repeat_penalty = args[i + 1].parse().unwrap(); i += 1; }
            "--temp" => { go.temperature = args[i + 1].parse().unwrap(); i += 1; }
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let engine = Engine::spawn();
    eprintln!("GPU: {}", engine.status().gpu);
    let info = rt
        .block_on(engine.load(path, lo, Box::new(|p| eprint!("\rloading {:3.0}%", p * 100.0))))
        .unwrap_or_else(|e| panic!("{e}"));
    let gpu = if info.n_gpu_layers < 0 { "all".to_string() } else { format!("{}/{}", info.n_gpu_layers, info.n_layer + 1) };
    eprintln!("\r{} ({}) ctx={} gpu_layers={gpu} template={} load={}ms", info.name, info.arch, info.n_ctx, info.template, info.load_ms);

    let mut history: Vec<ChatMessage> = Vec::new();
    let stdin = std::io::stdin();
    loop {
        let line = match &once {
            Some(p) => p.clone(),
            None => {
                eprint!("\n>>> ");
                let mut l = String::new();
                if stdin.lock().read_line(&mut l).unwrap() == 0 { break; }
                l.trim().to_string()
            }
        };
        if line.is_empty() { continue; }
        history.push(ChatMessage::new("user", line));
        let (tx, rx) = std::sync::mpsc::channel();
        engine.generate(history.clone(), go.clone(), Box::new(move |e| { let _ = tx.send(e); }));
        let mut answer = String::new();
        let mut was_thinking = false;
        for ev in rx {
            match ev {
                GenEvent::Text { text, thinking } => {
                    if thinking != was_thinking { print!("{}", if thinking { "\x1b[2m" } else { "\x1b[0m" }); was_thinking = thinking; }
                    if !thinking { answer.push_str(&text); }
                    print!("{text}");
                    std::io::stdout().flush().ok();
                }
                GenEvent::Done(r) => {
                    print!("\x1b[0m");
                    match r {
                        Ok(s) => eprintln!(
                            "\n[prompt {} tok ({} cached) {:.0} ms | gen {} tok {:.1} tok/s | {}]",
                            s.prompt_tokens, s.cached_tokens, s.prompt_ms, s.gen_tokens, s.tokens_per_sec(), s.finish
                        ),
                        Err(e) => eprintln!("\nerror: {e}"),
                    }
                }
            }
        }
        history.push(ChatMessage::new("assistant", answer.trim().to_string()));
        if once.is_some() { break; }
    }
    engine.shutdown_blocking();
}
