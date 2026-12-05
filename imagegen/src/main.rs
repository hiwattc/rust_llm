//! rustllm-imagegen: stable-diffusion.cpp in its own process, driven by RustLLM.
//!
//! Protocol: one JSON request per line on stdin; replies are stdout lines starting with `@@ `
//! (anything else on stdout is library noise and is ignored). The loaded model stays in memory
//! between requests. To cancel, the app kills the process.
//!
//!   {"cmd":"load", "model":..., "diffusion":..., "llm":..., "vae":..., "flash_attn":true}
//!     -> {"type":"loaded","ms":1234}
//!   {"cmd":"gen", "prompt":"...", "width":512, "height":512, "steps":4, "cfg":1.0, "seed":42, "out":"/x.png"}
//!     -> {"type":"progress","step":1,"steps":4} ... {"type":"done","ms":5678,"seed":42}
//!   errors -> {"type":"error","message":"..."}

use std::ffi::{CStr, CString, c_char, c_void};
use std::io::{BufRead, Write};
use std::ptr::null;
use std::sync::Mutex;
use std::time::Instant;

use diffusion_rs_sys as sd;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum Request {
    Load(Load),
    Gen(Gen),
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Load {
    /// Single-file checkpoint (SD1.x/2.x/SDXL, all parts in one file).
    model: Option<String>,
    /// Split models (Z-Image, FLUX, ...): the diffusion network and its text encoder / VAE.
    diffusion: Option<String>,
    llm: Option<String>,
    vae: Option<String>,
    clip_l: Option<String>,
    clip_g: Option<String>,
    t5xxl: Option<String>,
    flash_attn: bool,
}

#[derive(Deserialize)]
struct Gen {
    prompt: String,
    #[serde(default)]
    negative: String,
    width: i32,
    height: i32,
    steps: i32,
    cfg: f32,
    /// Negative = random.
    seed: i64,
    #[serde(default)]
    sampler: Option<String>,
    #[serde(default)]
    scheduler: Option<String>,
    /// Flow-shift for flow models; 0 = model default.
    #[serde(default)]
    flow_shift: f32,
    out: String,
    /// Stored in the PNG as a `parameters` text chunk.
    #[serde(default)]
    meta: String,
}

fn reply(v: serde_json::Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "@@ {v}");
    let _ = out.flush();
}

fn error(message: impl Into<String>) {
    reply(json!({"type": "error", "message": message.into()}));
}

/// The last error line stable-diffusion.cpp logged: the reason behind a failed load.
static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

unsafe extern "C" fn on_log(level: sd::sd_log_level_t, text: *const c_char, _: *mut c_void) {
    if text.is_null() {
        return;
    }
    let s = unsafe { CStr::from_ptr(text) }.to_string_lossy();
    let s = s.trim_end();
    if level == sd::sd_log_level_t::SD_LOG_ERROR {
        *LAST_ERROR.lock().unwrap() = s.to_string();
    }
    if level != sd::sd_log_level_t::SD_LOG_DEBUG || std::env::var_os("RUST_LLM_VERBOSE").is_some() {
        eprintln!("{s}");
    }
}

unsafe extern "C" fn on_progress(step: i32, steps: i32, _time: f32, _: *mut c_void) {
    reply(json!({"type": "progress", "step": step, "steps": steps}));
}

fn last_error() -> String {
    std::mem::take(&mut *LAST_ERROR.lock().unwrap())
}

struct Ctx(*mut sd::sd_ctx_t);

impl Drop for Ctx {
    fn drop(&mut self) {
        unsafe { sd::free_sd_ctx(self.0) }
    }
}

fn cstr(s: &Option<String>) -> Option<CString> {
    s.as_deref().filter(|s| !s.is_empty()).map(|s| CString::new(s).unwrap_or_default())
}

fn load(req: &Load) -> Result<Ctx, String> {
    let model = cstr(&req.model);
    let diffusion = cstr(&req.diffusion);
    let llm = cstr(&req.llm);
    let vae = cstr(&req.vae);
    let clip_l = cstr(&req.clip_l);
    let clip_g = cstr(&req.clip_g);
    let t5xxl = cstr(&req.t5xxl);
    if model.is_none() && diffusion.is_none() {
        return Err("모델 파일이 지정되지 않았습니다".into());
    }
    let p = |c: &Option<CString>| c.as_ref().map_or(null(), |c| c.as_ptr());
    unsafe {
        let mut params = std::mem::zeroed::<sd::sd_ctx_params_t>();
        sd::sd_ctx_params_init(&mut params);
        params.model_path = p(&model);
        params.diffusion_model_path = p(&diffusion);
        params.llm_path = p(&llm);
        params.vae_path = p(&vae);
        params.clip_l_path = p(&clip_l);
        params.clip_g_path = p(&clip_g);
        params.t5xxl_path = p(&t5xxl);
        params.n_threads = sd::sd_get_num_physical_cores();
        params.enable_mmap = std::env::var_os("RUSTLLM_SD_MMAP").is_some();
        params.diffusion_flash_attn = req.flash_attn;
        let ctx = sd::new_sd_ctx(&params);
        if ctx.is_null() {
            let why = last_error();
            return Err(if why.is_empty() { "모델을 불러오지 못했습니다".into() } else { format!("모델을 불러오지 못했습니다: {why}") });
        }
        Ok(Ctx(ctx))
    }
}

fn generate(ctx: &Ctx, req: &Gen) -> Result<i64, String> {
    let prompt = CString::new(req.prompt.as_str()).map_err(|_| "프롬프트에 사용할 수 없는 문자가 있습니다")?;
    let negative = CString::new(req.negative.as_str()).unwrap_or_default();
    let seed = if req.seed < 0 {
        // Random, but reported back so the user can reproduce the image.
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        (t.as_nanos() as u64 ^ (std::process::id() as u64).rotate_left(32)) as i64 & 0x7fff_ffff
    } else {
        req.seed
    };
    unsafe {
        let mut g = std::mem::zeroed::<sd::sd_img_gen_params_t>();
        sd::sd_img_gen_params_init(&mut g);
        g.prompt = prompt.as_ptr();
        g.negative_prompt = negative.as_ptr();
        g.width = req.width;
        g.height = req.height;
        g.seed = seed;
        g.batch_count = 1;
        g.sample_params.sample_steps = req.steps;
        g.sample_params.guidance.txt_cfg = req.cfg;
        if req.flow_shift > 0.0 {
            g.sample_params.flow_shift = req.flow_shift;
        }
        if let Some(name) = cstr(&req.sampler) {
            g.sample_params.sample_method = sd::str_to_sample_method(name.as_ptr());
        } else {
            g.sample_params.sample_method = sd::sd_get_default_sample_method(ctx.0);
        }
        if let Some(name) = cstr(&req.scheduler) {
            g.sample_params.scheduler = sd::str_to_scheduler(name.as_ptr());
        } else {
            g.sample_params.scheduler = sd::sd_get_default_scheduler(ctx.0, g.sample_params.sample_method);
        }
        let images = sd::generate_image(ctx.0, &g);
        if images.is_null() {
            let why = last_error();
            return Err(if why.is_empty() { "이미지를 만들지 못했습니다".into() } else { format!("이미지를 만들지 못했습니다: {why}") });
        }
        let img = &*images;
        let result = if img.data.is_null() {
            Err("이미지를 만들지 못했습니다 (빈 결과)".to_string())
        } else {
            let len = (img.width * img.height * img.channel) as usize;
            let data = std::slice::from_raw_parts(img.data, len);
            let meta = if req.meta.is_empty() { String::new() } else { format!("{}, Seed: {seed}", req.meta) };
            write_png(&req.out, img.width, img.height, img.channel, data, &meta)
        };
        sd::free_sd_images(images, 1);
        result.map(|()| seed)
    }
}

fn write_png(path: &str, w: u32, h: u32, channels: u32, data: &[u8], meta: &str) -> Result<(), String> {
    let color = match channels {
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        1 => png::ColorType::Grayscale,
        n => return Err(format!("지원하지 않는 이미지 형식 (채널 {n})")),
    };
    let tmp = format!("{path}.part");
    let file = std::fs::File::create(&tmp).map_err(|e| format!("이미지 파일을 쓸 수 없습니다: {e}"))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(color);
    enc.set_depth(png::BitDepth::Eight);
    if !meta.is_empty() {
        let _ = enc.add_itxt_chunk("parameters".into(), meta.into());
    }
    let mut writer = enc.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(data).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| format!("이미지 파일을 쓸 수 없습니다: {e}"))
}

fn main() {
    if std::env::args().any(|a| a == "--version") {
        let v = unsafe { CStr::from_ptr(sd::sd_version()) }.to_string_lossy().into_owned();
        println!("rustllm-imagegen {} (stable-diffusion.cpp {v})", env!("CARGO_PKG_VERSION"));
        return;
    }
    unsafe {
        sd::sd_set_log_callback(Some(on_log), std::ptr::null_mut());
        sd::sd_set_progress_callback(Some(on_progress), std::ptr::null_mut());
    }
    reply(json!({"type": "ready"}));
    let mut ctx: Option<Ctx> = None;
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Request>(&line) {
            Err(e) => error(format!("잘못된 요청: {e}")),
            Ok(Request::Load(req)) => {
                ctx = None; // free the previous model first
                let t = Instant::now();
                match load(&req) {
                    Ok(c) => {
                        ctx = Some(c);
                        reply(json!({"type": "loaded", "ms": t.elapsed().as_millis() as u64}));
                    }
                    Err(e) => error(e),
                }
            }
            Ok(Request::Gen(req)) => {
                let Some(c) = &ctx else {
                    error("모델이 로드되지 않았습니다");
                    continue;
                };
                let t = Instant::now();
                match generate(c, &req) {
                    Ok(seed) => reply(json!({"type": "done", "ms": t.elapsed().as_millis() as u64, "seed": seed})),
                    Err(e) => error(e),
                }
            }
        }
    }
}
