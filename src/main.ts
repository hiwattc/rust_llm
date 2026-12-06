import { Channel, convertFileSrc, invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { openUrl } from "@tauri-apps/plugin-opener";
import { linkCitations, escapeHtml, renderMarkdown } from "./markdown";
import { previewDocument } from "./preview";
import { parseSongInput } from "./song";

// ---------- types (mirror the Rust side) ----------
interface Stats {
  prompt_tokens: number;
  cached_tokens: number;
  gen_tokens: number;
  prompt_ms: number;
  gen_ms: number;
  finish: string;
  dropped_messages: number;
}
interface ImageMeta {
  file: string;
  prompt: string;
  negative: string;
  model: string;
  width: number;
  height: number;
  steps: number;
  cfg: number;
  seed: number;
  ms: number;
}
interface Msg {
  role: "user" | "assistant" | "system";
  content: string;
  thinking?: string;
  stats?: Stats;
  error?: string;
  /// Generated image (assistant) / prompt for an image (user). Neither goes to the chat model.
  image?: ImageMeta;
  for_image?: boolean;
  /// Generated song (assistant) / description for a song (user).
  music?: SongMeta;
  for_music?: boolean;
  /// Web search behind this answer: the pages given to the model, numbered like its [1] citations.
  sources?: Source[];
  web_query?: string;
  web_engine?: string;
  web_error?: string;
  /// The research steps: the model's plan and decisions.
  web_steps?: string[];
  /// While searching (not saved).
  web_status?: string;
}
interface Source {
  title: string;
  url: string;
  snippet: string;
}
interface SongMeta {
  file: string;
  prompt: string;
  caption: string;
  lyrics: string;
  model: string;
  duration: number;
  bpm: number;
  keyscale: string;
  language: string;
  seed: number;
  ms: number;
}
interface MusicSettings {
  model: string | null;
  duration: number;
  language: string;
  instrumental: boolean;
  seed: number;
}
interface MusicPreset {
  id: string;
  name: string;
  desc: string;
  size_gb: number;
  installed: boolean;
}
interface MusicStatus {
  presets: MusicPreset[];
  model: string | null;
  model_name: string | null;
  engine: boolean;
}
type MusicEvent =
  | { type: "starting" }
  | { type: "composing" }
  | { type: "rendering" }
  | { type: "done"; song: SongMeta }
  | { type: "error"; message: string };
interface ImageSettings {
  model: string | null;
  width: number;
  height: number;
  steps: number;
  cfg: number;
  seed: number;
  negative: string;
}
interface ImagePreset {
  id: string;
  name: string;
  desc: string;
  size_gb: number;
  installed: boolean;
  missing: string[];
  width: number;
  height: number;
  steps: number;
}
interface ImageStatus {
  presets: ImagePreset[];
  model: string | null;
  model_name: string | null;
  engine: boolean;
}
type ImageEvent =
  | { type: "loading" }
  | { type: "progress"; step: number; steps: number }
  | { type: "done"; image: ImageMeta }
  | { type: "error"; message: string };
type ImageDownloadEvent =
  | { type: "progress"; file: string; index: number; count: number; received: number; total: number }
  | { type: "done" }
  | { type: "error"; message: string };
interface Chat {
  id: string;
  title: string;
  created: number;
  updated: number;
  model?: string | null;
  messages: Msg[];
}
interface ChatSummary {
  id: string;
  title: string;
  updated: number;
}
interface ModelInfo {
  path: string;
  name: string;
  arch: string;
  n_params: number;
  size: number;
  n_ctx: number;
  n_ctx_train: number;
  n_gpu_layers: number;
  n_layer: number;
  template: string;
  load_ms: number;
}
interface EngineStatus {
  model: ModelInfo | null;
  loading: string | null;
  busy: boolean;
  gpu: string;
}
interface Status {
  engine: EngineStatus;
  models_dir: string;
  api_port: number | null;
  version: string;
}
interface ModelEntry {
  name: string;
  path: string;
  size: number;
  source: "local" | "ollama" | "lmstudio" | "huggingface";
  /// llama.cpp cannot open it (Ollama-only GGUF of a newer model).
  incompatible: boolean;
}
interface LoadOptions {
  n_ctx: number;
  n_gpu_layers: number;
  n_threads: number;
  flash_attn: boolean;
  kv_q8: boolean;
}
interface GenOptions {
  temperature: number;
  top_k: number;
  top_p: number;
  min_p: number;
  repeat_penalty: number;
  repeat_last_n: number;
  max_tokens: number;
  seed: number | null;
  stop: string[];
  think: boolean;
}
interface Settings {
  model_dirs: string[];
  load: LoadOptions;
  generation: GenOptions;
  system_prompt: string;
  api_enabled: boolean;
  api_port: number;
  auto_load: boolean;
  last_model: string | null;
  image: ImageSettings;
  music: MusicSettings;
}
type StreamEvent =
  | { type: "text"; text: string; thinking: boolean }
  | { type: "done"; stats: Stats }
  | { type: "error"; message: string }
  | { type: "search"; status: string }
  | { type: "sources"; query: string; engine: string; sources: Source[] }
  | { type: "searchstep"; text: string }
  | { type: "searchfailed"; message: string };
type DownloadEvent =
  | { type: "progress"; received: number; total: number }
  | { type: "done"; path: string }
  | { type: "error"; message: string };

// ---------- state ----------
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const els = {
  chatList: $("chat-list"),
  messages: $("messages"),
  input: $<HTMLTextAreaElement>("input"),
  send: $<HTMLButtonElement>("send"),
  hint: $("hint"),
  modelName: $("model-name"),
  modelDot: $("model-dot"),
  modelMeta: $("model-meta"),
  think: $<HTMLInputElement>("think-toggle"),
  apiBadge: $("api-badge"),
  overlay: $("overlay"),
  modal: $("modal"),
  browser: $("browser"),
  brBody: $("br-body"),
  brTitle: $("br-title"),
  brWide: $<HTMLButtonElement>("br-wide"),
  toast: $("toast"),
  app: $("app"),
  preview: $("preview"),
  previewBody: $("preview-body"),
  previewTitle: document.querySelector(".preview-title") as HTMLElement,
  previewWide: $("preview-wide"),
  modeImage: $<HTMLButtonElement>("mode-image"),
  modeMusic: $<HTMLButtonElement>("mode-music"),
  web: $<HTMLButtonElement>("web-toggle"),
  deep: $<HTMLButtonElement>("deep-toggle"),
};

let status: Status | null = null;
let chats: ChatSummary[] = [];
let chat: Chat = newChat();
let generating: { id: number; index: number; kind?: "image" | "music" } | null = null;
/// Image generation progress of the running image job (shown in its message).
let imageJob: { phase: "start" | "loading" | "run"; step: number; steps: number; started: number } | null = null;
let imageStatus: ImageStatus | null = null;
let musicJob: { phase: "start" | "starting" | "composing" | "rendering"; started: number } | null = null;
let musicStatus: MusicStatus | null = null;
type Mode = "chat" | "image" | "music";
/// Web search before chat answers.
let webOn = localStorage.getItem("web") === "1";
/// Deep search: go into the found site and read its boards and posts (needs web search).
let deepOn = webOn && localStorage.getItem("deep") === "1";
let mode: Mode = ((m) => (m === "image" || m === "music" ? m : "chat"))(localStorage.getItem("mode"));
/// blob: URLs of loaded songs, by file name.
const songUrls = new Map<string, string>();
let loadProgress: { path: string; progress: number } | null = null;
let modalRefresh: (() => void) | null = null;

function newChat(): Chat {
  const now = Date.now();
  return { id: now.toString(36) + Math.random().toString(36).slice(2, 8), title: "새 대화", created: now, updated: now, messages: [] };
}

// ---------- helpers ----------
function fmtSize(b: number): string {
  if (b >= 1e9) return (b / 1e9).toFixed(2) + " GB";
  if (b >= 1e6) return (b / 1e6).toFixed(0) + " MB";
  return (b / 1e3).toFixed(0) + " KB";
}
function fmtParams(n: number): string {
  if (n >= 1e9) return (n / 1e9).toFixed(n >= 1e10 ? 0 : 1) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(0) + "M";
  return String(n);
}
let toastTimer = 0;
function toast(msg: string, error = false) {
  els.toast.textContent = msg;
  els.toast.className = "toast" + (error ? " error" : "");
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => els.toast.classList.add("hidden"), error ? 6000 : 2500);
}
function errText(e: unknown): string {
  return typeof e === "string" ? e : e instanceof Error ? e.message : JSON.stringify(e);
}
function h(html: string): HTMLElement {
  const t = document.createElement("template");
  t.innerHTML = html.trim();
  return t.content.firstElementChild as HTMLElement;
}

// ---------- status / top bar ----------
async function refreshStatus() {
  try {
    status = await invoke<Status>("status");
  } catch (e) {
    console.error(e);
    return;
  }
  renderStatus();
}

function renderStatus() {
  const eng = status?.engine;
  const m = eng?.model;
  els.modelDot.className = "dot" + (eng?.loading ? " busy" : m ? " ok" : "");
  if (eng?.loading) {
    const name = eng.loading.split(/[\\/]/).pop() ?? "";
    const pct = loadProgress ? ` ${Math.round(loadProgress.progress * 100)}%` : "";
    els.modelName.textContent = `불러오는 중${pct}`;
    els.modelMeta.textContent = name;
  } else if (m) {
    els.modelName.textContent = m.name;
    // n_gpu_layers: -1 = everything on the GPU, otherwise layers on the GPU out of n_layer + 1 (output).
    const dev = !eng?.gpu || m.n_gpu_layers === 0 ? "CPU" : m.n_gpu_layers < 0 ? eng.gpu : `${eng.gpu} (GPU ${m.n_gpu_layers}/${m.n_layer + 1}층, 나머지 CPU)`;
    const parts = [m.arch, m.n_params ? fmtParams(m.n_params) : "", `컨텍스트 ${m.n_ctx.toLocaleString()}`, dev];
    els.modelMeta.textContent = parts.filter(Boolean).join(" · ");
  } else {
    els.modelName.textContent = "모델 선택";
    els.modelMeta.textContent = eng?.gpu ? `GPU: ${eng.gpu}` : "CPU 모드";
  }
  if (status?.api_port) {
    els.apiBadge.textContent = `API :${status.api_port}`;
    els.apiBadge.title = `http://127.0.0.1:${status.api_port} (Ollama/OpenAI 호환) — 클릭하면 주소 복사`;
    els.apiBadge.classList.remove("hidden");
  } else {
    els.apiBadge.classList.add("hidden");
  }
  updateComposer();
  if (chat.messages.length === 0) renderMessages();
}

function updateComposer() {
  const loaded = mode === "image" ? !!imageStatus?.model : mode === "music" ? !!musicStatus?.model : !!status?.engine.model;
  els.modeImage.classList.toggle("on", mode === "image");
  els.modeMusic.classList.toggle("on", mode === "music");
  els.web.classList.toggle("on", webOn);
  els.web.classList.toggle("dim", mode !== "chat");
  els.deep.classList.toggle("on", deepOn);
  els.deep.classList.toggle("dim", mode !== "chat");
  els.input.placeholder =
    mode === "image"
      ? "만들 이미지를 설명하세요 (영어로 쓰면 더 정확합니다, Enter 생성)"
      : mode === "music"
        ? "만들 노래를 설명하세요 (예: 비 오는 밤 감성 발라드, 피아노와 여성 보컬). 가사를 직접 쓰려면 '가사:' 줄 아래에"
        : "메시지를 입력하세요 (Enter 전송, Shift+Enter 줄바꿈)";
  if (generating) {
    els.send.textContent = "■";
    els.send.classList.add("stop");
    els.send.title = "중지 (Esc)";
    els.send.disabled = false;
  } else {
    els.send.textContent = "↑";
    els.send.classList.remove("stop");
    els.send.title = "전송";
    els.send.disabled = !loaded || !els.input.value.trim();
  }
  if (mode === "music") {
    els.hint.textContent = !musicStatus?.engine
      ? "음악 생성 엔진이 없습니다 (rustllm-music)"
      : musicStatus.model
        ? `음악 생성 모드 · ${musicStatus.model_name}${musicJob ? "" : " · 🎵 버튼으로 끄기"}`
        : "음악 생성 모델을 먼저 고르세요 (모델 창 → 음악 생성 모델)";
    return;
  }
  if (mode === "image") {
    els.hint.textContent = !imageStatus?.engine
      ? "이미지 생성 엔진이 없습니다 (rustllm-imagegen)"
      : imageStatus.model
        ? `이미지 생성 모드 · ${imageStatus.model_name}${imageJob ? "" : " · 🖼 버튼으로 끄기"}`
        : "이미지 생성 모델을 먼저 고르세요 (모델 창 → 이미지 생성 모델)";
    return;
  }
  els.hint.textContent = loaded
    ? deepOn
      ? "🧭 깊이 탐색 켜짐 · 항상 사이트에 들어가 게시판·글까지 읽고 답합니다 (20~40초)"
      : webOn
        ? "🌐 웹 검색 켜짐 · 모델이 검색을 계획하고, 부족하면 더 검색하거나 사이트에 들어가 확인합니다"
        : "" : status?.engine.loading ? "모델을 불러오는 중입니다…" : "먼저 모델을 불러오세요 (상단 모델 선택 또는 .gguf 파일을 창에 끌어다 놓기)";
}

async function refreshImageStatus() {
  try {
    imageStatus = await invoke<ImageStatus>("image_status");
  } catch (e) {
    console.error(e);
  }
  updateComposer();
}

async function refreshMusicStatus() {
  try {
    musicStatus = await invoke<MusicStatus>("music_status");
  } catch (e) {
    console.error(e);
  }
  updateComposer();
}

function setMode(next: Mode) {
  mode = mode === next ? "chat" : next;
  localStorage.setItem("mode", mode);
  updateComposer();
  if ((mode === "image" && imageStatus && !imageStatus.model) || (mode === "music" && musicStatus && !musicStatus.model)) openModels();
  els.input.focus();
}
els.modeImage.addEventListener("click", () => setMode("image"));
els.modeMusic.addEventListener("click", () => setMode("music"));
els.web.addEventListener("click", () => {
  if (mode !== "chat") setMode(mode); // back to chat: web search is for chat answers
  webOn = !webOn;
  if (!webOn) deepOn = false;
  localStorage.setItem("web", webOn ? "1" : "0");
  localStorage.setItem("deep", deepOn ? "1" : "0");
  updateComposer();
  els.input.focus();
});
els.deep.addEventListener("click", () => {
  if (mode !== "chat") setMode(mode);
  deepOn = !deepOn;
  if (deepOn) webOn = true; // deep search is a kind of web search
  localStorage.setItem("web", webOn ? "1" : "0");
  localStorage.setItem("deep", deepOn ? "1" : "0");
  updateComposer();
  els.input.focus();
});

async function loadModel(path: string) {
  loadProgress = { path, progress: 0 };
  if (status) status.engine.loading = path;
  renderStatus();
  try {
    const info = await invoke<ModelInfo>("model_load", { path });
    toast(`${info.name} 불러옴 (${(info.load_ms / 1000).toFixed(1)}초)`);
  } catch (e) {
    toast(errText(e), true);
  } finally {
    loadProgress = null;
    await refreshStatus();
    modalRefresh?.();
  }
}

// ---------- chats ----------
async function refreshChats() {
  chats = await invoke<ChatSummary[]>("chats_list");
  renderChatList();
}

function renderChatList() {
  els.chatList.innerHTML = "";
  for (const c of chats) {
    const item = h(`<div class="chat-item${c.id === chat.id ? " active" : ""}"><span class="title"></span><button class="del" title="삭제">✕</button></div>`);
    item.querySelector(".title")!.textContent = c.title;
    item.addEventListener("click", () => openChat(c.id));
    item.querySelector(".del")!.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      if (!confirm(`'${c.title}' 대화를 삭제할까요?`)) return;
      await invoke("chat_delete", { id: c.id });
      if (c.id === chat.id) startNewChat();
      await refreshChats();
    });
    els.chatList.appendChild(item);
  }
}

async function openChat(id: string) {
  if (generating) stopGeneration();
  try {
    chat = await invoke<Chat>("chat_get", { id });
  } catch (e) {
    toast(errText(e), true);
    return;
  }
  renderChatList();
  renderMessages();
  els.input.focus();
}

function startNewChat() {
  if (generating) stopGeneration();
  chat = newChat();
  renderChatList();
  renderMessages();
  els.input.focus();
}

async function saveChat() {
  if (chat.messages.length === 0) return;
  chat.updated = Date.now();
  chat.model = status?.engine.model?.name ?? chat.model ?? null;
  const toSave: Chat = { ...chat, messages: chat.messages.filter((m) => !m.error || m.content) };
  try {
    await invoke("chat_save", { chat: toSave });
    await refreshChats();
  } catch (e) {
    toast(errText(e), true);
  }
}

// ---------- messages ----------
function statsText(s: Stats): string {
  const tps = s.gen_ms > 0 ? (s.gen_tokens * 1000) / s.gen_ms : 0;
  const parts = [`${tps.toFixed(1)} tok/s`, `${s.gen_tokens} 토큰`];
  const evaluated = s.prompt_tokens - s.cached_tokens;
  parts.push(`프롬프트 ${evaluated}${s.cached_tokens ? ` (+캐시 ${s.cached_tokens})` : ""} · ${(s.prompt_ms / 1000).toFixed(2)}초`);
  if (s.finish === "cancelled") parts.push("중지됨");
  if (s.finish === "length") parts.push("길이 제한");
  if (s.dropped_messages) parts.push(`오래된 메시지 ${s.dropped_messages}개 제외`);
  return parts.join(" · ");
}

function renderMessages() {
  els.messages.innerHTML = "";
  if (chat.messages.length === 0) {
    const loaded = status?.engine.model;
    const empty = h(`<div class="empty"><h2></h2><div class="sub"></div></div>`);
    empty.querySelector("h2")!.textContent = loaded ? loaded.name : "RustLLM";
    const sub = empty.querySelector(".sub")!;
    if (loaded) {
      sub.textContent = "무엇이든 물어보세요.";
    } else {
      sub.innerHTML = `로컬 GGUF 모델을 불러와 바로 대화합니다.<br><span class="muted">Ollama · LM Studio · Hugging Face 캐시의 모델도 자동으로 찾습니다.</span>`;
      const btn = h(`<button class="btn primary">모델 선택</button>`);
      btn.addEventListener("click", openModels);
      empty.appendChild(btn);
    }
    els.messages.appendChild(empty);
    return;
  }
  chat.messages.forEach((_, i) => els.messages.appendChild(messageEl(i)));
  els.messages.scrollTop = els.messages.scrollHeight;
}

function messageEl(i: number): HTMLElement {
  const m = chat.messages[i];
  if (m.role === "user") {
    const el = h(`<div class="msg user${m.for_image ? " for-image" : ""}" data-i="${i}"><div class="bubble"></div></div>`);
    el.querySelector(".bubble")!.textContent = m.content;
    if (m.for_image) el.querySelector(".bubble")!.prepend(h(`<span class="bubble-tag">🖼 이미지</span>`));
    if (m.for_music) el.querySelector(".bubble")!.prepend(h(`<span class="bubble-tag">🎵 음악</span>`));
    return el;
  }
  const el = h(
    `<div class="msg assistant" data-i="${i}">` +
      `<div class="web"></div>` +
      `<details class="think hidden"><summary>생각 과정</summary><div class="think-body"></div></details>` +
      `<div class="content"></div>` +
      `<div class="msg-foot"><span class="stats"></span><div class="actions">` +
      `<button class="copy media-act" data-act="media-open">크게 보기</button><button class="copy media-act" data-act="media-reveal">폴더에서 보기</button>` +
      `<button class="copy" data-act="copy">복사</button><button class="copy" data-act="regen">다시 생성</button>` +
      `</div></div></div>`,
  );
  updateMessageEl(el, i);
  return el;
}

function updateMessageEl(el: HTMLElement, i: number) {
  const m = chat.messages[i];
  const streaming = generating?.index === i;
  const think = el.querySelector("details.think") as HTMLDetailsElement;
  if (m.thinking && m.thinking.trim()) {
    think.classList.remove("hidden");
    (think.querySelector(".think-body") as HTMLElement).textContent = m.thinking.trim();
    const summary = think.querySelector("summary")!;
    summary.textContent = streaming && !m.content ? "생각하는 중…" : `생각 과정 (${m.thinking.trim().length.toLocaleString()}자)`;
    // Open while the model is thinking, folded once the answer starts (unless the user opened it).
    if (streaming && !m.content) think.open = true;
    else if (streaming && think.dataset.user !== "1") think.open = false;
  }
  const content = el.querySelector(".content") as HTMLElement;
  const isImage = !!m.image || (streaming && generating?.kind === "image");
  const isMusic = !!m.music || (streaming && generating?.kind === "music");
  el.classList.toggle("image-msg", isImage);
  el.querySelectorAll<HTMLElement>(".media-act").forEach((b) => b.classList.toggle("hidden", !m.image && !m.music));
  if (isMusic) {
    updateMusicMessage(el, m, streaming);
    return;
  }
  if (isImage) {
    updateImageMessage(el, m, streaming);
    return;
  }
  updateWebBlock(el.querySelector(".web") as HTMLElement, m, streaming);
  let html = renderMarkdown(m.content);
  if (m.sources?.length) html = linkCitations(html, m.sources);
  if (m.error) html += `<p class="error">⚠ ${escapeHtml(m.error)}</p>`;
  content.innerHTML = html;
  content.classList.toggle("cursor", streaming && !m.web_status);
  const stats = el.querySelector(".stats") as HTMLElement;
  stats.textContent = m.stats ? statsText(m.stats) : streaming ? (m.content || m.thinking || m.web_status ? "" : "응답 준비 중…") : "";
  const actions = el.querySelector(".actions") as HTMLElement;
  actions.classList.toggle("hidden", streaming);
  const isLast = i === chat.messages.length - 1;
  (actions.querySelector('[data-act="regen"]') as HTMLElement).classList.toggle("hidden", !isLast);
}

function rimgUrl(file: string): string {
  return convertFileSrc(file, "rimg");
}

function imageStatsText(im: ImageMeta): string {
  return [im.model, `${im.width}×${im.height}`, `${im.steps}단계`, `시드 ${im.seed}`, `${(im.ms / 1000).toFixed(1)}초`].join(" · ");
}

function updateImageMessage(el: HTMLElement, m: Msg, streaming: boolean) {
  const content = el.querySelector(".content") as HTMLElement;
  const stats = el.querySelector(".stats") as HTMLElement;
  content.classList.remove("cursor");
  if (m.image) {
    const im = m.image;
    // Shown at most 512px wide; the click opens the full image.
    content.innerHTML = `<button class="gen-image" data-act="media-open" title="크게 보기"><img alt="" width="${im.width}" height="${im.height}"></button>`;
    const img = content.querySelector("img")!;
    img.src = rimgUrl(im.file);
    img.alt = im.prompt;
    img.dataset.act = "media-open";
    img.addEventListener("error", () => (content.innerHTML = `<p class="error">⚠ 이미지 파일을 찾을 수 없습니다 (${escapeHtml(im.file)})</p>`), { once: true });
    stats.textContent = imageStatsText(im);
  } else if (streaming && imageJob) {
    const j = imageJob;
    const pct = j.phase === "run" && j.steps ? (j.step / j.steps) * 100 : 0;
    const elapsed = ((Date.now() - j.started) / 1000).toFixed(0);
    const label =
      j.phase === "loading" ? "이미지 모델 불러오는 중…" : j.phase === "run" ? `그리는 중 · ${j.step}/${j.steps}단계` : "준비 중…";
    content.innerHTML =
      `<div class="gen-progress"><div class="gen-label"></div><div class="progress"><div style="width:${pct.toFixed(1)}%"></div></div></div>`;
    (content.querySelector(".gen-label") as HTMLElement).textContent = `${label} · ${elapsed}초`;
    stats.textContent = "";
  } else {
    content.innerHTML = !m.error ? "" : m.error === "취소했습니다" ? `<p class="muted">이미지 생성을 중지했습니다</p>` : `<p class="error">⚠ ${escapeHtml(m.error)}</p>`;
    stats.textContent = "";
  }
  if (m.error && m.image) content.insertAdjacentHTML("beforeend", `<p class="error">⚠ ${escapeHtml(m.error)}</p>`);
  const actions = el.querySelector(".actions") as HTMLElement;
  actions.classList.toggle("hidden", streaming);
  const isLast = Number(el.dataset.i) === chat.messages.length - 1;
  (actions.querySelector('[data-act="regen"]') as HTMLElement).classList.toggle("hidden", !isLast);
  (actions.querySelector('[data-act="copy"]') as HTMLElement).textContent = "프롬프트 복사";
  (actions.querySelector('[data-act="media-open"]') as HTMLElement).textContent = "크게 보기";
}

/// Search progress while working; afterwards the folded list of sources.
function updateWebBlock(box: HTMLElement, m: Msg, streaming: boolean) {
  const steps = m.web_steps ?? [];
  const key = (m.web_status && streaming ? "s:" + m.web_status : m.sources?.length ? "r:" + m.sources.length : m.web_error ? "e" : "") + "|" + steps.length;
  if (box.dataset.key === key) return; // keep the user's open/closed state
  box.dataset.key = key;
  const stepList = steps.length ? `<ul class="web-steps">${steps.map((t) => `<li>${escapeHtml(t)}</li>`).join("")}</ul>` : "";
  if (key.startsWith("s:")) {
    box.innerHTML = `<div class="web-status"><span class="spinner"></span>🌐 ${escapeHtml(m.web_status!)}…</div>${stepList}`;
  } else if (key.startsWith("r:")) {
    const items = m.sources!
      .map((s, i) => {
        let host = "";
        try {
          host = new URL(s.url).hostname.replace(/^www\./, "");
        } catch {
          /* shown without host */
        }
        return `<li value="${i + 1}"><a href="${escapeHtml(s.url)}" data-ext="1" title="${escapeHtml(s.snippet)}">${escapeHtml(s.title || s.url)}</a> <span class="muted">${escapeHtml(host)}</span></li>`;
      })
      .join("");
    const q = m.web_query ? ` · “${escapeHtml(m.web_query)}”` : "";
    const how = stepList ? `<div class="web-steps-title">검색 과정</div>${stepList}` : "";
    box.innerHTML = `<details class="web-sources"><summary>🌐 웹 검색 출처 ${m.sources!.length}개${q}${m.web_engine ? ` · ${escapeHtml(m.web_engine)}` : ""}</summary>${how}<ol>${items}</ol></details>`;
  } else if (key.startsWith("e")) {
    box.innerHTML = `<div class="web-status warn">⚠ ${escapeHtml(m.web_error!)}</div>${stepList}`;
  } else box.innerHTML = "";
}

function fmtDuration(sec: number): string {
  const s = Math.round(sec);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function songStatsText(song: SongMeta): string {
  const parts = [song.model, fmtDuration(song.duration)];
  if (song.bpm) parts.push(`${song.bpm} BPM`);
  if (song.keyscale) parts.push(song.keyscale);
  parts.push(`시드 ${song.seed}`, `생성 ${(song.ms / 1000).toFixed(0)}초`);
  return parts.join(" · ");
}

async function songUrl(file: string): Promise<string> {
  let u = songUrls.get(file);
  if (!u) {
    const bytes = await invoke<ArrayBuffer>("music_read", { file });
    u = URL.createObjectURL(new Blob([bytes], { type: "audio/mpeg" }));
    songUrls.set(file, u);
  }
  return u;
}

const MUSIC_PHASE: Record<string, string> = {
  start: "준비 중…",
  starting: "음악 엔진을 시작하는 중…",
  composing: "가사와 곡 구성을 쓰는 중…",
  rendering: "소리를 만드는 중…",
};

function updateMusicMessage(el: HTMLElement, m: Msg, streaming: boolean) {
  const content = el.querySelector(".content") as HTMLElement;
  const stats = el.querySelector(".stats") as HTMLElement;
  content.classList.remove("cursor");
  if (m.music) {
    const song = m.music;
    if (content.dataset.file !== song.file) {
      content.dataset.file = song.file;
      content.innerHTML =
        `<div class="gen-music"><div class="music-title"></div><audio controls preload="metadata"></audio>` +
        `<details class="lyrics"><summary>가사 · 곡 설명</summary><div class="lyrics-body"></div><div class="muted music-caption"></div></details></div>`;
      (content.querySelector(".music-title") as HTMLElement).textContent = "🎵 " + song.prompt;
      // The model prefixes lyric lines with a language tag ("[ko] ..."): not for reading.
      (content.querySelector(".lyrics-body") as HTMLElement).textContent =
        song.lyrics.replace(/^\[[a-z]{2}(-[A-Za-z]+)?\]\s*/gm, "").trim() || "(연주곡)";
      (content.querySelector(".music-caption") as HTMLElement).textContent = song.caption;
      const audio = content.querySelector("audio")!;
      songUrl(song.file)
        .then((u) => (audio.src = u))
        .catch((e) => content.insertAdjacentHTML("beforeend", `<p class="error">⚠ ${escapeHtml(errText(e))}</p>`));
    }
    stats.textContent = songStatsText(song);
  } else if (streaming && musicJob) {
    const elapsed = ((Date.now() - musicJob.started) / 1000).toFixed(0);
    content.dataset.file = "";
    content.innerHTML = `<div class="gen-progress music"><div class="gen-label"></div><div class="progress indeterminate"><div></div></div></div>`;
    (content.querySelector(".gen-label") as HTMLElement).textContent = `${MUSIC_PHASE[musicJob.phase]} · ${elapsed}초`;
    stats.textContent = "";
  } else {
    content.dataset.file = "";
    content.innerHTML = !m.error ? "" : m.error === "취소했습니다" ? `<p class="muted">음악 생성을 중지했습니다</p>` : `<p class="error">⚠ ${escapeHtml(m.error)}</p>`;
    stats.textContent = "";
  }
  const actions = el.querySelector(".actions") as HTMLElement;
  actions.classList.toggle("hidden", streaming);
  const isLast = Number(el.dataset.i) === chat.messages.length - 1;
  (actions.querySelector('[data-act="regen"]') as HTMLElement).classList.toggle("hidden", !isLast);
  (actions.querySelector('[data-act="copy"]') as HTMLElement).textContent = "가사 복사";
  (actions.querySelector('[data-act="media-open"]') as HTMLElement).textContent = "열기";
}



let renderPending = false;
function scheduleStreamRender() {
  if (renderPending) return;
  renderPending = true;
  requestAnimationFrame(() => {
    renderPending = false;
    if (!generating) return;
    const i = generating.index;
    const el = els.messages.querySelector(`.msg[data-i="${i}"]`) as HTMLElement | null;
    if (!el) return;
    const nearBottom = els.messages.scrollHeight - els.messages.scrollTop - els.messages.clientHeight < 120;
    updateMessageEl(el, i);
    if (nearBottom) els.messages.scrollTop = els.messages.scrollHeight;
  });
}

function history(upTo: number): { role: string; content: string }[] {
  return chat.messages
    .slice(0, upTo)
    .filter((m) => m.content.trim() && !(m.error && !m.content) && !m.image && !m.for_image && !m.music && !m.for_music)
    .map((m) => ({ role: m.role, content: m.content }));
}

async function send() {
  if (generating) return stopGeneration();
  const text = els.input.value.trim();
  if (!text) return;
  if (mode === "image" ? !imageStatus?.model : mode === "music" ? !musicStatus?.model : !status?.engine.model) return;
  els.input.value = "";
  autosize();
  const icon = mode === "image" ? "🖼 " : mode === "music" ? "🎵 " : "";
  if (chat.messages.length === 0) chat.title = icon + text.replace(/\s+/g, " ").slice(0, 40);
  if (mode === "image") {
    chat.messages.push({ role: "user", content: text, for_image: true });
    await imageReply();
  } else if (mode === "music") {
    chat.messages.push({ role: "user", content: text, for_music: true });
    await musicReply();
  } else {
    chat.messages.push({ role: "user", content: text });
    await reply();
  }
}

/// Generates an image for the user message just before the new assistant message.
async function imageReply() {
  const prompt = chat.messages[chat.messages.length - 1].content;
  chat.messages.push({ role: "assistant", content: "" });
  const index = chat.messages.length - 1;
  const m = chat.messages[index];
  const chatId = chat.id;
  imageJob = { phase: "start", step: 0, steps: 0, started: Date.now() };
  generating = { id: -1, index, kind: "image" };
  renderMessages();
  updateComposer();
  const ticker = window.setInterval(scheduleStreamRender, 1000);
  let finished = false;
  const finish = () => {
    finished = true;
    clearInterval(ticker);
    imageJob = null;
    generating = null;
    if (chat.id !== chatId) return;
    const el = els.messages.querySelector(`.msg[data-i="${index}"]`) as HTMLElement | null;
    if (el) updateMessageEl(el, index);
    updateComposer();
    saveChat();
  };
  const ch = new Channel<ImageEvent>();
  ch.onmessage = (ev) => {
    if (ev.type === "loading") {
      if (imageJob) imageJob.phase = "loading";
    } else if (ev.type === "progress") {
      if (imageJob) Object.assign(imageJob, { phase: "run", step: ev.step, steps: ev.steps });
    } else {
      if (ev.type === "done") {
        m.image = ev.image;
        // Scroll so the finished image is visible.
        requestAnimationFrame(() => (els.messages.scrollTop = els.messages.scrollHeight));
      } else m.error = ev.message;
      finish();
      return;
    }
    scheduleStreamRender();
  };
  const s = await invoke<Settings>("settings_get");
  const req = { prompt, negative: s.image.negative, width: s.image.width, height: s.image.height, steps: s.image.steps, cfg: s.image.cfg, seed: s.image.seed };
  try {
    const id = await invoke<number>("image_generate", { req, onEvent: ch });
    if (!finished && generating) generating.id = id;
  } catch (e) {
    m.error = errText(e);
    finish();
  }
}

async function reply() {
  chat.messages.push({ role: "assistant", content: "", thinking: "" });
  const index = chat.messages.length - 1;
  const msgs = history(index);
  renderMessages();
  const ch = new Channel<StreamEvent>();
  const m = chat.messages[index];
  const chatId = chat.id;
  ch.onmessage = (ev) => {
    if (chat.id !== chatId) return;
    if (ev.type === "text") {
      if (ev.thinking) m.thinking = (m.thinking ?? "") + ev.text;
      else m.content += m.content ? ev.text : ev.text.replace(/^\s+/, "");
      scheduleStreamRender();
    } else if (ev.type === "search") {
      m.web_status = ev.status;
      scheduleStreamRender();
    } else if (ev.type === "searchstep") {
      (m.web_steps ??= []).push(ev.text);
      scheduleStreamRender();
    } else if (ev.type === "sources") {
      delete m.web_status;
      Object.assign(m, { sources: ev.sources, web_query: ev.query, web_engine: ev.engine });
      scheduleStreamRender();
    } else if (ev.type === "searchfailed") {
      delete m.web_status;
      m.web_error = ev.message;
      scheduleStreamRender();
    } else {
      delete m.web_status;
      if (ev.type === "done") m.stats = ev.stats;
      else m.error = ev.message;
      m.content = m.content.trimEnd();
      if (!m.thinking) delete m.thinking;
      generating = null;
      const el = els.messages.querySelector(`.msg[data-i="${index}"]`) as HTMLElement | null;
      if (el) updateMessageEl(el, index);
      updateComposer();
      saveChat();
    }
  };
  try {
    const today = new Date().toLocaleDateString("ko-KR", { year: "numeric", month: "long", day: "numeric", weekday: "long" });
    const web = webOn ? { today, deep: deepOn } : null;
    const id = await invoke<number>("chat_send", { messages: msgs, think: els.think.checked, web, onEvent: ch });
    // `done` may already have arrived for a very short answer.
    if (m.stats === undefined && m.error === undefined) generating = { id, index };
  } catch (e) {
    m.error = errText(e);
    generating = null;
  }
  updateComposer();
  scheduleStreamRender();
  const el = els.messages.querySelector(`.msg[data-i="${index}"]`) as HTMLElement | null;
  if (el) updateMessageEl(el, index);
}

/// Generates a song for the user message just before the new assistant message.
async function musicReply() {
  const { caption, lyrics } = parseSongInput(chat.messages[chat.messages.length - 1].content);
  chat.messages.push({ role: "assistant", content: "" });
  const index = chat.messages.length - 1;
  const m = chat.messages[index];
  const chatId = chat.id;
  musicJob = { phase: "start", started: Date.now() };
  generating = { id: -1, index, kind: "music" };
  renderMessages();
  updateComposer();
  const ticker = window.setInterval(scheduleStreamRender, 1000);
  let finished = false;
  const finish = () => {
    finished = true;
    clearInterval(ticker);
    musicJob = null;
    generating = null;
    if (chat.id !== chatId) return;
    const el = els.messages.querySelector(`.msg[data-i="${index}"]`) as HTMLElement | null;
    if (el) updateMessageEl(el, index);
    updateComposer();
    saveChat();
  };
  const ch = new Channel<MusicEvent>();
  ch.onmessage = (ev) => {
    if (ev.type === "done") {
      m.music = ev.song;
      requestAnimationFrame(() => (els.messages.scrollTop = els.messages.scrollHeight));
      finish();
    } else if (ev.type === "error") {
      m.error = ev.message;
      finish();
    } else {
      if (musicJob) musicJob.phase = ev.type;
      scheduleStreamRender();
    }
  };
  const s = await invoke<Settings>("settings_get");
  // Korean description and no language set: Korean lyrics.
  const language = s.music.language || (/[가-힣]/.test(caption + lyrics) ? "ko" : "");
  const req = {
    caption,
    lyrics: lyrics || (s.music.instrumental ? "[Instrumental]" : ""),
    duration: s.music.duration,
    language,
    seed: s.music.seed,
  };
  try {
    const id = await invoke<number>("music_generate", { req, onEvent: ch });
    if (!finished && generating) generating.id = id;
  } catch (e) {
    m.error = errText(e);
    finish();
  }
}

function stopGeneration() {
  if (!generating) return;
  if (generating.kind) {
    if (generating.id >= 0) invoke("cancel", { id: generating.id });
  } else invoke("chat_stop", { id: generating.id });
}

// Clicks inside messages: code copy, links, message actions.
els.messages.addEventListener("click", async (ev) => {
  const t = ev.target as HTMLElement;
  const a = t.closest("a[data-ext]") as HTMLAnchorElement | null;
  if (a) {
    ev.preventDefault();
    // Web search sources open in the browser pane; other links in the default browser.
    if (a.classList.contains("cite") || a.closest(".web-sources")) invoke("browser_open", { url: a.href }).catch((e) => toast(errText(e), true));
    else openUrl(a.href).catch((e) => toast(errText(e), true));
    return;
  }
  if (t.dataset.run) {
    const block = t.closest(".code") as HTMLElement | null;
    const doc = block && previewDocument(block.dataset.lang ?? "", block.querySelector("code")?.textContent ?? "");
    if (doc) runPreview(doc, block.dataset.lang || "html");
    return;
  }
  if (t.dataset.copy) {
    const code = t.closest(".code")?.querySelector("code")?.textContent ?? "";
    await navigator.clipboard.writeText(code);
    t.textContent = "복사됨";
    setTimeout(() => (t.textContent = "복사"), 1200);
    return;
  }
  const act = t.dataset.act;
  const msgEl = t.closest(".msg") as HTMLElement | null;
  if (!act || !msgEl) return;
  const i = Number(msgEl.dataset.i);
  const m = chat.messages[i];
  if (act === "copy") {
    const label = t.textContent;
    await navigator.clipboard.writeText(m.image ? m.image.prompt : m.music ? m.music.lyrics || m.music.prompt : m.content);
    t.textContent = "복사됨";
    setTimeout(() => (t.textContent = label), 1200);
  } else if ((act === "media-open" || act === "media-reveal") && (m.image || m.music)) {
    const [kind, file] = m.image ? ["image", m.image.file] : ["music", m.music!.file];
    invoke(act === "media-open" ? "media_open" : "media_reveal", { kind, file }).catch((e) => toast(errText(e), true));
  } else if (act === "regen" && !generating) {
    const forImage = chat.messages[i - 1]?.for_image;
    if (chat.messages[i - 1]?.for_music) {
      if (!musicStatus?.model) return toast("음악 생성 모델을 먼저 고르세요", true);
      chat.messages.splice(i);
      await musicReply();
    } else if (forImage) {
      if (!imageStatus?.model) return toast("이미지 생성 모델을 먼저 고르세요", true);
      chat.messages.splice(i);
      await imageReply();
    } else if (status?.engine.model) {
      chat.messages.splice(i);
      await reply();
    }
  }
});
els.messages.addEventListener(
  "toggle",
  (ev) => {
    const d = ev.target as HTMLElement;
    if (d.matches?.("details.think") && generating) d.dataset.user = (d as HTMLDetailsElement).open ? "1" : "0";
  },
  true,
);

// ---------- preview (run model-written HTML) ----------
// The page runs in a sandboxed iframe without allow-same-origin: an opaque origin that cannot touch
// this document or call the backend. See src-tauri/src/preview.rs.
let previewId: number | null = null;

async function runPreview(doc: string, lang: string) {
  try {
    previewId = await invoke<number>("preview_put", { html: doc });
  } catch (e) {
    toast(errText(e), true);
    return;
  }
  const m = doc.match(/<title[^>]*>([^<]*)<\/title>/i);
  els.previewTitle.textContent = m?.[1].trim() || `미리보기 · ${lang}`;
  closeBrowser();
  els.preview.classList.remove("hidden");
  els.app.classList.add("with-preview");
  loadPreview();
}

function loadPreview() {
  if (previewId === null) return;
  const frame = document.createElement("iframe");
  frame.setAttribute("sandbox", "allow-scripts allow-forms allow-modals allow-pointer-lock allow-downloads");
  frame.setAttribute("allow", "fullscreen");
  frame.src = convertFileSrc(String(previewId), "preview");
  els.previewBody.replaceChildren(frame);
}

function closePreview() {
  els.preview.classList.add("hidden");
  if (els.browser.classList.contains("hidden")) els.app.classList.remove("with-preview", "preview-wide");
  els.previewBody.replaceChildren();
}

$("preview-reload").addEventListener("click", loadPreview);
$("preview-close").addEventListener("click", closePreview);
els.previewWide.addEventListener("click", () => {
  const wide = els.app.classList.toggle("preview-wide");
  els.previewWide.textContent = wide ? "좁게" : "넓게";
});
$("preview-browser").addEventListener("click", () => {
  if (previewId !== null) invoke("preview_open_browser", { id: previewId }).catch((e) => toast(errText(e), true));
});

// ---------- browser pane (web search) ----------
// A second native webview in this window (src-tauri/src/web.rs), laid over #br-body. Native views
// draw above the page, so it is hidden while a modal is open.
function browserOpen(): boolean {
  return !els.browser.classList.contains("hidden");
}

function placeBrowser() {
  const hide = !browserOpen() || !els.overlay.classList.contains("hidden");
  const r = els.brBody.getBoundingClientRect();
  invoke("browser_bounds", { rect: hide ? null : [r.left, r.top, r.width, r.height], viewportHeight: window.innerHeight }).catch(() => {});
}

function showBrowser() {
  if (!els.preview.classList.contains("hidden")) closePreview();
  els.browser.classList.remove("hidden");
  els.app.classList.add("with-preview");
  requestAnimationFrame(placeBrowser);
}

function closeBrowser() {
  if (!browserOpen()) return;
  els.browser.classList.add("hidden");
  els.app.classList.remove("with-preview", "preview-wide");
  els.brWide.textContent = "넓게";
  placeBrowser();
}

new ResizeObserver(() => browserOpen() && placeBrowser()).observe(els.brBody);
window.addEventListener("resize", () => browserOpen() && placeBrowser());
listen("browser-open", showBrowser);
listen<string>("browser-page", (e) => {
  try {
    const u = new URL(e.payload);
    els.brTitle.textContent = u.hostname.replace(/^www\./, "") + (u.pathname === "/" ? "" : decodeURI(u.pathname));
  } catch {
    els.brTitle.textContent = e.payload;
  }
  els.brTitle.title = e.payload;
});
for (const [id, action] of [["br-back", "back"], ["br-forward", "forward"], ["br-reload", "reload"]]) {
  $(id).addEventListener("click", () => invoke("browser_nav", { action }).catch((e) => toast(errText(e), true)));
}
$("br-close").addEventListener("click", closeBrowser);
els.brWide.addEventListener("click", () => {
  const wide = els.app.classList.toggle("preview-wide");
  els.brWide.textContent = wide ? "좁게" : "넓게";
});
$("br-external").addEventListener("click", async () => {
  const u = await invoke<string | null>("browser_url");
  if (u) openUrl(u).catch((e) => toast(errText(e), true));
});

// ---------- composer ----------
function autosize() {
  els.input.style.height = "auto";
  els.input.style.height = Math.min(els.input.scrollHeight, 220) + "px";
  updateComposer();
}
els.input.addEventListener("input", autosize);
els.input.addEventListener("keydown", (e) => {
  // isComposing: Enter that finishes a Korean/Japanese IME syllable must not send.
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    send();
  }
});
els.send.addEventListener("click", send);

// ---------- modal ----------
function showModal(title: string, body: HTMLElement, foot?: HTMLElement) {
  els.modal.innerHTML = "";
  const head = h(`<div class="modal-head"><h3></h3><button class="close" title="닫기 (Esc)">✕</button></div>`);
  head.querySelector("h3")!.textContent = title;
  head.querySelector(".close")!.addEventListener("click", closeModal);
  body.classList.add("modal-body");
  els.modal.append(head, body);
  if (foot) {
    foot.classList.add("modal-foot");
    els.modal.appendChild(foot);
  }
  els.overlay.classList.remove("hidden");
  if (browserOpen()) placeBrowser(); // hide the native view under the modal
}
function closeModal() {
  els.overlay.classList.add("hidden");
  if (browserOpen()) placeBrowser();
  els.modal.innerHTML = "";
  modalRefresh = null;
}
els.overlay.addEventListener("mousedown", (e) => {
  if (e.target === els.overlay) closeModal();
});

// ---------- models modal ----------
const SOURCE_LABEL: Record<string, string> = {
  local: "내 모델 폴더",
  ollama: "Ollama",
  lmstudio: "LM Studio",
  huggingface: "Hugging Face 캐시",
};
const SUGGESTED = [
  { label: "Qwen3.5 2B (1.3GB)", spec: "unsloth/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf" },
  { label: "Gemma 4 E2B (3.1GB)", spec: "unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M.gguf" },
];
let download: { id: number; received: number; total: number; spec: string } | null = null;

async function openModels() {
  const body = h(`<div></div>`);
  const foot = h(
    `<div><button class="btn" data-a="file">GGUF 파일 열기…</button><button class="btn" data-a="dir">폴더 추가…</button>` +
      `<button class="btn ghost" data-a="open">모델 폴더 열기</button><div class="spacer"></div>` +
      `<button class="btn danger" data-a="unload">모델 내리기</button></div>`,
  );
  foot.style.alignItems = "center";
  foot.querySelector('[data-a="file"]')!.addEventListener("click", async () => {
    const p = await openDialog({ multiple: false, filters: [{ name: "GGUF", extensions: ["gguf"] }] });
    if (typeof p === "string") loadModel(p);
  });
  foot.querySelector('[data-a="dir"]')!.addEventListener("click", async () => {
    const p = await openDialog({ directory: true, multiple: false });
    if (typeof p !== "string") return;
    const s = await invoke<Settings>("settings_get");
    if (!s.model_dirs.includes(p)) s.model_dirs.push(p);
    await invoke("settings_set", { settings: s });
    render();
  });
  foot.querySelector('[data-a="open"]')!.addEventListener("click", () => invoke("open_models_dir").catch((e) => toast(errText(e), true)));
  foot.querySelector('[data-a="unload"]')!.addEventListener("click", async () => {
    await invoke("model_unload");
    await refreshStatus();
    render();
  });

  async function render() {
    const [list] = await Promise.all([invoke<ModelEntry[]>("models_list"), refreshStatus()]);
    const cur = status?.engine.model?.path;
    const loading = status?.engine.loading;
    (foot.querySelector('[data-a="unload"]') as HTMLButtonElement).disabled = !cur;
    body.innerHTML = "";

    // Download
    body.appendChild(h(`<div class="section-title">모델 받기 (Hugging Face GGUF)</div>`));
    const dl = h(
      `<div><div class="row"><input type="text" id="dl-spec" placeholder="https://huggingface.co/…/model.gguf 또는 owner/repo/파일.gguf" style="flex:1;min-width:240px">` +
        `<button class="btn primary" id="dl-go">받기</button></div>` +
        `<div class="row" id="dl-sug" style="margin-top:6px"></div>` +
        `<div class="row hidden" id="dl-prog" style="margin-top:8px"><div class="progress"><div></div></div><span class="muted" id="dl-text"></span><button class="btn small" id="dl-cancel">취소</button></div></div>`,
    );
    const specInput = dl.querySelector("#dl-spec") as HTMLInputElement;
    for (const s of SUGGESTED) {
      const b = h(`<button class="btn small ghost"></button>`);
      b.textContent = s.label;
      b.title = s.spec;
      b.addEventListener("click", () => (specInput.value = s.spec));
      dl.querySelector("#dl-sug")!.appendChild(b);
    }
    const updateDl = () => {
      const prog = dl.querySelector("#dl-prog") as HTMLElement;
      (dl.querySelector("#dl-go") as HTMLButtonElement).disabled = !!download;
      if (!download) return prog.classList.add("hidden");
      prog.classList.remove("hidden");
      const pct = download.total ? (download.received / download.total) * 100 : 0;
      (prog.querySelector(".progress > div") as HTMLElement).style.width = pct.toFixed(1) + "%";
      (prog.querySelector("#dl-text") as HTMLElement).textContent = download.total
        ? `${fmtSize(download.received)} / ${fmtSize(download.total)} (${pct.toFixed(0)}%)`
        : fmtSize(download.received);
    };
    dl.querySelector("#dl-go")!.addEventListener("click", () => startDownload(specInput.value, updateDl));
    dl.querySelector("#dl-cancel")!.addEventListener("click", () => download && invoke("cancel", { id: download.id }));
    if (download) specInput.value = download.spec;
    updateDl();
    body.appendChild(dl);

    body.appendChild(await imageModelsSection(render));
    body.appendChild(await musicModelsSection(render));

    // Lists by source
    if (list.length === 0) {
      body.appendChild(h(`<div class="section-title">모델</div>`));
      body.appendChild(h(`<p class="muted">찾은 모델이 없습니다. 위에서 받거나, GGUF 파일을 열거나, 창에 끌어다 놓으세요.</p>`));
    }
    let lastSource = "";
    for (const m of list) {
      if (m.source !== lastSource) {
        lastSource = m.source;
        body.appendChild(h(`<div class="section-title">${SOURCE_LABEL[m.source] ?? m.source}</div>`));
      }
      const isCur = m.path === cur;
      const isLoading = m.path === loading;
      const row = h(
        `<div class="model-row${isCur ? " current" : ""}${m.incompatible ? " incompatible" : ""}"><span class="name"></span><span class="size">${fmtSize(m.size)}</span><button class="btn small"></button></div>`,
      );
      const nameEl = row.querySelector(".name") as HTMLElement;
      nameEl.textContent = m.name;
      nameEl.title = m.path;
      const btn = row.querySelector("button") as HTMLButtonElement;
      if (m.incompatible) {
        nameEl.appendChild(h(`<span class="tag warn">열 수 없음</span>`));
        row.title = INCOMPATIBLE_MSG;
        btn.textContent = "이유";
        btn.addEventListener("click", () => toast(INCOMPATIBLE_MSG, true));
      } else if (isCur) {
        btn.textContent = "사용 중";
        btn.disabled = true;
      } else if (isLoading) {
        btn.textContent = loadProgress ? `${Math.round(loadProgress.progress * 100)}%` : "…";
        btn.disabled = true;
      } else {
        btn.textContent = "불러오기";
        btn.disabled = !!loading;
        btn.addEventListener("click", () => {
          loadModel(m.path);
          render();
        });
      }
      body.appendChild(row);
    }
    if (status) {
      body.appendChild(h(`<p class="muted" style="margin-top:14px">내 모델 폴더: <span class="code-inline">${escapeHtml(status.models_dir)}</span></p>`));
    }
  }
  modalRefresh = render;
  showModal("모델", body, foot);
  await render();
}

// Image generation models (presets downloaded into models/image, or a single-file checkpoint).
let imageDownload: { id: number; preset: string; text: string; pct: number } | null = null;

async function imageModelsSection(rerender: () => void): Promise<HTMLElement> {
  await refreshImageStatus();
  const box = h(`<div><div class="section-title">이미지 생성 모델</div></div>`);
  const st = imageStatus;
  if (!st) return box;
  if (!st.engine) {
    box.appendChild(h(`<p class="muted">이미지 생성 엔진(rustllm-imagegen)이 이 설치본에 없습니다.</p>`));
    return box;
  }
  const custom = st.model && !st.presets.some((p) => p.id === st.model);
  for (const p of st.presets) {
    const isCur = st.model === p.id;
    const row = h(
      `<div class="model-row img-preset${isCur ? " current" : ""}"><div class="name"><div class="pname"></div><div class="muted pdesc"></div></div>` +
        `<span class="size">${p.size_gb.toFixed(1)} GB</span><button class="btn small"></button></div>`,
    );
    row.querySelector(".pname")!.textContent = p.name;
    row.querySelector(".pdesc")!.textContent = p.desc;
    const btn = row.querySelector("button") as HTMLButtonElement;
    if (imageDownload?.preset === p.id) {
      btn.textContent = "취소";
      btn.addEventListener("click", () => imageDownload && invoke("cancel", { id: imageDownload.id }));
      const prog = h(`<div class="row img-dl"><div class="progress"><div></div></div><span class="muted"></span></div>`);
      (prog.querySelector(".progress > div") as HTMLElement).style.width = imageDownload.pct.toFixed(1) + "%";
      prog.querySelector("span")!.textContent = imageDownload.text;
      row.querySelector(".name")!.appendChild(prog);
    } else if (!p.installed) {
      btn.textContent = "받기";
      btn.disabled = !!imageDownload;
      btn.addEventListener("click", () => startImageDownload(p.id, rerender));
    } else if (isCur) {
      btn.textContent = "사용 중";
      btn.disabled = true;
    } else {
      btn.textContent = "사용";
      btn.addEventListener("click", async () => {
        await invoke("image_set_model", { model: p.id });
        rerender();
      });
    }
    box.appendChild(row);
  }
  const tools = h(
    `<div class="row" style="margin-top:6px"><button class="btn small ghost" data-a="ckpt">체크포인트 파일 사용…</button>` +
      `<button class="btn small ghost" data-a="img-unload">이미지 모델 메모리에서 내리기</button><span class="muted cur"></span></div>`,
  );
  if (custom) tools.querySelector(".cur")!.textContent = `사용 중: ${st.model_name}`;
  tools.querySelector('[data-a="ckpt"]')!.addEventListener("click", async () => {
    const f = await openDialog({ multiple: false, filters: [{ name: "Stable Diffusion", extensions: ["safetensors", "gguf", "ckpt"] }] });
    if (typeof f !== "string") return;
    await invoke("image_set_model", { model: f });
    rerender();
  });
  tools.querySelector('[data-a="img-unload"]')!.addEventListener("click", async () => {
    await invoke("image_unload");
    toast("이미지 모델을 메모리에서 내렸습니다");
  });
  tools.title = "SD 1.x / 2.x / SDXL 단일 파일 체크포인트(.safetensors, .gguf)";
  box.appendChild(tools);
  return box;
}

async function musicModelsSection(rerender: () => void): Promise<HTMLElement> {
  await refreshMusicStatus();
  const box = h(`<div><div class="section-title">음악 생성 모델</div></div>`);
  const st = musicStatus;
  if (!st) return box;
  if (!st.engine) {
    box.appendChild(h(`<p class="muted">음악 생성 엔진(rustllm-music)이 이 설치본에 없습니다.</p>`));
    return box;
  }
  for (const p of st.presets) {
    const isCur = st.model === p.id;
    const row = h(
      `<div class="model-row img-preset${isCur ? " current" : ""}"><div class="name"><div class="pname"></div><div class="muted pdesc"></div></div>` +
        `<span class="size">${p.size_gb.toFixed(1)} GB</span><button class="btn small"></button></div>`,
    );
    row.querySelector(".pname")!.textContent = p.name;
    row.querySelector(".pdesc")!.textContent = p.desc;
    const btn = row.querySelector("button") as HTMLButtonElement;
    const key = "music:" + p.id;
    if (imageDownload?.preset === key) {
      btn.textContent = "취소";
      btn.addEventListener("click", () => imageDownload && invoke("cancel", { id: imageDownload.id }));
      const prog = h(`<div class="row img-dl"><div class="progress"><div></div></div><span class="muted"></span></div>`);
      (prog.querySelector(".progress > div") as HTMLElement).style.width = imageDownload.pct.toFixed(1) + "%";
      prog.querySelector("span")!.textContent = imageDownload.text;
      row.querySelector(".name")!.appendChild(prog);
    } else if (!p.installed) {
      btn.textContent = "받기";
      btn.disabled = !!imageDownload;
      btn.addEventListener("click", () => startImageDownload(key, rerender));
    } else if (isCur) {
      btn.textContent = "사용 중";
      btn.disabled = true;
    } else {
      btn.textContent = "사용";
      btn.addEventListener("click", async () => {
        await invoke("music_set_model", { model: p.id });
        rerender();
      });
    }
    box.appendChild(row);
  }
  const tools = h(`<div class="row" style="margin-top:6px"><button class="btn small ghost">음악 엔진 메모리에서 내리기</button></div>`);
  tools.querySelector("button")!.addEventListener("click", async () => {
    await invoke("music_unload");
    toast("음악 엔진을 종료했습니다");
  });
  box.appendChild(tools);
  return box;
}

/// `preset`: an image preset id, or "music:<id>" for a music preset.
async function startImageDownload(preset: string, rerender: () => void) {
  if (imageDownload) return;
  const ch = new Channel<ImageDownloadEvent>();
  ch.onmessage = (ev) => {
    if (!imageDownload) return;
    if (ev.type === "progress") {
      const pct = ev.total ? (ev.received / ev.total) * 100 : 0;
      imageDownload.pct = pct;
      imageDownload.text = `${ev.count > 1 ? `파일 ${ev.index + 1}/${ev.count} · ` : ""}${ev.file} · ${fmtSize(ev.received)}${ev.total ? ` / ${fmtSize(ev.total)}` : ""}`;
      const row = document.querySelector(".img-dl");
      if (row) {
        (row.querySelector(".progress > div") as HTMLElement).style.width = pct.toFixed(1) + "%";
        row.querySelector("span")!.textContent = imageDownload.text;
      }
      return;
    }
    imageDownload = null;
    if (ev.type === "done") {
      if (preset.startsWith("music:")) {
        toast("음악 모델 받기 완료");
        invoke("music_set_model", { model: preset.slice(6) }).then(() => refreshMusicStatus());
      } else {
        toast("이미지 모델 받기 완료");
        invoke("image_set_model", { model: preset }).then(() => refreshImageStatus());
      }
    } else toast(ev.message, true);
    if (modalRefresh === rerender) rerender();
  };
  try {
    const id = preset.startsWith("music:")
      ? await invoke<number>("music_download", { preset: preset.slice(6), onEvent: ch })
      : await invoke<number>("image_download", { preset, onEvent: ch });
    imageDownload = { id, preset, text: "시작하는 중…", pct: 0 };
    rerender();
  } catch (e) {
    toast(errText(e), true);
  }
}

const INCOMPATIBLE_MSG =
  "Ollama 전용 형식으로 받아진 모델이라 열 수 없습니다 (Ollama 자체 엔진용). 같은 모델의 Hugging Face GGUF를 위 '모델 받기'에서 받아 사용하세요.";

async function startDownload(spec: string, update: () => void) {
  spec = spec.trim();
  if (!spec || download) return;
  const ch = new Channel<DownloadEvent>();
  ch.onmessage = (ev) => {
    if (!download) return;
    if (ev.type === "progress") {
      download.received = ev.received;
      download.total = ev.total;
      update();
    } else {
      download = null;
      if (ev.type === "done") {
        const name = ev.path.split(/[\\/]/).pop();
        toast(`받기 완료: ${name}`);
        if (!status?.engine.model && !status?.engine.loading) loadModel(ev.path);
      } else toast(ev.message, true);
      modalRefresh?.();
    }
  };
  try {
    const id = await invoke<number>("download_start", { spec, onEvent: ch });
    download = { id, received: 0, total: 0, spec };
    update();
  } catch (e) {
    toast(errText(e), true);
  }
}

// ---------- settings modal ----------
async function openSettings() {
  const s = await invoke<Settings>("settings_get");
  const g = s.generation;
  const l = s.load;
  const num = (id: string, label: string, v: number, step: string, help = "") =>
    `<div class="field"><label for="${id}">${label}</label><input type="number" id="${id}" value="${v}" step="${step}">${help ? `<small>${help}</small>` : ""}</div>`;
  const body = h(
    `<div>` +
      `<div class="section-title">시스템 프롬프트</div>` +
      `<div class="field"><textarea class="input" id="s-system" placeholder="예: 너는 친절한 한국어 비서야. 답은 간결하게."></textarea></div>` +
      `<div class="section-title">생성</div><div class="grid">` +
      num("s-temp", "temperature", g.temperature, "0.05", "0 = 항상 같은 답") +
      num("s-topp", "top_p", g.top_p, "0.05") +
      num("s-topk", "top_k", g.top_k, "1") +
      num("s-minp", "min_p", g.min_p, "0.01") +
      num("s-rep", "repeat_penalty", g.repeat_penalty, "0.05", "1 = 끔 (켜면 조금 느려짐)") +
      num("s-max", "최대 토큰", g.max_tokens, "64", "0 = 제한 없음") +
      `</div>` +
      `<div class="section-title">모델 로딩 <span class="muted" style="text-transform:none;letter-spacing:0">— 다음 로드부터 적용</span></div><div class="grid">` +
      num("s-ctx", "컨텍스트 길이", l.n_ctx, "1024", "0 = 자동 (8192)") +
      num("s-gpu", "GPU 레이어", l.n_gpu_layers, "1", "-1 = 자동 (VRAM에 맞게), 0 = CPU만") +
      num("s-thr", "CPU 스레드", l.n_threads, "1", "0 = 자동") +
      `</div>` +
      `<label class="check"><input type="checkbox" id="s-fa"> Flash Attention (빠르고 메모리 절약)</label>` +
      `<label class="check"><input type="checkbox" id="s-kv"> KV 캐시 8비트 양자화 (긴 컨텍스트 메모리 절반)</label>` +
      `<label class="check"><input type="checkbox" id="s-auto"> 시작할 때 마지막 모델 자동 로드</label>` +
      `<div class="section-title">이미지 생성 <span class="muted" style="text-transform:none;letter-spacing:0">— 0 = 모델 기본값</span></div><div class="grid">` +
      num("s-iw", "너비", s.image.width, "64", "64의 배수") +
      num("s-ih", "높이", s.image.height, "64") +
      num("s-isteps", "단계", s.image.steps, "1", "많을수록 느리고 정교") +
      num("s-icfg", "CFG", s.image.cfg, "0.5", "터보 모델은 1") +
      num("s-iseed", "시드", s.image.seed, "1", "-1 = 매번 무작위") +
      `</div>` +
      `<div class="field"><label for="s-ineg">네거티브 프롬프트 (CFG가 1보다 클 때만 적용)</label><input type="text" id="s-ineg" placeholder="예: blurry, low quality, text"></div>` +
      `<div class="section-title">음악 생성</div><div class="grid">` +
      num("s-mdur", "길이 (초)", s.music.duration, "10", "0 = 모델이 정함 (10~600)") +
      `<div class="field"><label for="s-mlang">가사 언어</label><select id="s-mlang">` +
      [["", "자동 (한글이면 한국어)"], ["ko", "한국어"], ["en", "영어"], ["ja", "일본어"], ["zh", "중국어"], ["es", "스페인어"], ["fr", "프랑스어"]]
        .map(([v, l]) => `<option value="${v}">${l}</option>`)
        .join("") +
      `</select></div>` +
      num("s-mseed", "시드", s.music.seed, "1", "-1 = 매번 무작위") +
      `</div>` +
      `<label class="check"><input type="checkbox" id="s-minst"> 연주곡 (보컬 없이, 직접 쓴 가사가 없을 때)</label>` +
      `<div class="section-title">로컬 API 서버</div>` +
      `<label class="check"><input type="checkbox" id="s-api"> Ollama / OpenAI 호환 API 켜기 (127.0.0.1 전용)</label>` +
      `<div class="row"><div class="field" style="width:140px"><label for="s-port">포트</label><input type="number" id="s-port" value="${s.api_port}"></div>` +
      `<small class="muted" id="s-api-help"></small></div>` +
      `<div class="section-title">추가 모델 폴더</div><div id="s-dirs"></div>` +
      `</div>`,
  );
  (body.querySelector("#s-system") as HTMLTextAreaElement).value = s.system_prompt;
  (body.querySelector("#s-ineg") as HTMLInputElement).value = s.image.negative;
  (body.querySelector("#s-mlang") as HTMLSelectElement).value = s.music.language;
  (body.querySelector("#s-minst") as HTMLInputElement).checked = s.music.instrumental;
  (body.querySelector("#s-fa") as HTMLInputElement).checked = l.flash_attn;
  (body.querySelector("#s-kv") as HTMLInputElement).checked = l.kv_q8;
  (body.querySelector("#s-auto") as HTMLInputElement).checked = s.auto_load;
  (body.querySelector("#s-api") as HTMLInputElement).checked = s.api_enabled;
  const port = () => Number((body.querySelector("#s-port") as HTMLInputElement).value) || 11435;
  const apiHelp = () => {
    (body.querySelector("#s-api-help") as HTMLElement).innerHTML =
      `Ollama: <span class="code-inline">http://127.0.0.1:${port()}</span> · OpenAI: <span class="code-inline">http://127.0.0.1:${port()}/v1</span>`;
  };
  body.querySelector("#s-port")!.addEventListener("input", apiHelp);
  apiHelp();
  const dirs = [...s.model_dirs];
  const renderDirs = () => {
    const box = body.querySelector("#s-dirs") as HTMLElement;
    box.innerHTML = dirs.length ? "" : `<p class="muted">없음 — 모델 창의 ‘폴더 추가…’로 넣을 수 있습니다.</p>`;
    dirs.forEach((d, i) => {
      const r = h(`<div class="dir-row"><span></span><button class="btn small danger">제거</button></div>`);
      r.querySelector("span")!.textContent = d;
      r.querySelector("button")!.addEventListener("click", () => {
        dirs.splice(i, 1);
        renderDirs();
      });
      box.appendChild(r);
    });
  };
  renderDirs();

  const foot = h(`<div><button class="btn ghost" data-a="reset">기본값</button><div class="spacer"></div><button class="btn" data-a="cancel">취소</button><button class="btn primary" data-a="save">저장</button></div>`);
  foot.style.alignItems = "center";
  foot.querySelector('[data-a="cancel"]')!.addEventListener("click", closeModal);
  foot.querySelector('[data-a="reset"]')!.addEventListener("click", () => {
    const set = (id: string, v: number) => ((body.querySelector(id) as HTMLInputElement).value = String(v));
    set("#s-temp", 0.7); set("#s-topp", 0.9); set("#s-topk", 40); set("#s-minp", 0.05); set("#s-rep", 1); set("#s-max", 0);
    set("#s-ctx", 0); set("#s-gpu", -1); set("#s-thr", 0);
    set("#s-iw", 0); set("#s-ih", 0); set("#s-isteps", 0); set("#s-icfg", 0); set("#s-iseed", -1);
    set("#s-mdur", 0); set("#s-mseed", -1);
    (body.querySelector("#s-fa") as HTMLInputElement).checked = true;
    (body.querySelector("#s-kv") as HTMLInputElement).checked = false;
  });
  foot.querySelector('[data-a="save"]')!.addEventListener("click", async () => {
    const v = (id: string) => Number((body.querySelector(id) as HTMLInputElement).value);
    const c = (id: string) => (body.querySelector(id) as HTMLInputElement).checked;
    const next: Settings = {
      ...s,
      model_dirs: dirs,
      system_prompt: (body.querySelector("#s-system") as HTMLTextAreaElement).value,
      generation: { ...g, temperature: v("#s-temp"), top_p: v("#s-topp"), top_k: Math.round(v("#s-topk")), min_p: v("#s-minp"), repeat_penalty: v("#s-rep"), max_tokens: Math.max(0, Math.round(v("#s-max"))) },
      load: { n_ctx: Math.max(0, Math.round(v("#s-ctx"))), n_gpu_layers: Math.round(v("#s-gpu")), n_threads: Math.max(0, Math.round(v("#s-thr"))), flash_attn: c("#s-fa"), kv_q8: c("#s-kv") },
      auto_load: c("#s-auto"),
      image: {
        ...s.image,
        width: Math.max(0, Math.round(v("#s-iw"))),
        height: Math.max(0, Math.round(v("#s-ih"))),
        steps: Math.max(0, Math.round(v("#s-isteps"))),
        cfg: Math.max(0, v("#s-icfg")),
        seed: Math.round(v("#s-iseed")),
        negative: (body.querySelector("#s-ineg") as HTMLInputElement).value,
      },
      music: {
        ...s.music,
        duration: Math.min(600, Math.max(0, v("#s-mdur"))),
        language: (body.querySelector("#s-mlang") as HTMLSelectElement).value,
        instrumental: c("#s-minst"),
        seed: Math.round(v("#s-mseed")),
      },
      api_enabled: c("#s-api"),
      api_port: port(),
    };
    try {
      await invoke("settings_set", { settings: next });
      closeModal();
      toast("설정을 저장했습니다");
      refreshStatus();
    } catch (e) {
      toast(errText(e), true);
    }
  });
  showModal("설정", body, foot);
}

// ---------- wiring ----------
$("new-chat").addEventListener("click", startNewChat);
$("open-models").addEventListener("click", openModels);
$("model-button").addEventListener("click", openModels);
$("open-settings").addEventListener("click", openSettings);
els.apiBadge.addEventListener("click", async () => {
  if (!status?.api_port) return;
  await navigator.clipboard.writeText(`http://127.0.0.1:${status.api_port}`);
  toast("API 주소를 복사했습니다");
});
els.think.addEventListener("change", () => localStorage.setItem("think", els.think.checked ? "1" : "0"));
els.think.checked = localStorage.getItem("think") !== "0";

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (!els.overlay.classList.contains("hidden")) closeModal();
    else if (generating) stopGeneration();
    else if (!els.preview.classList.contains("hidden")) closePreview();
  }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "n") {
    e.preventDefault();
    startNewChat();
  }
});

listen<EngineStatus>("engine-changed", (ev) => {
  if (status) status.engine = ev.payload;
  refreshStatus();
  modalRefresh?.();
});
listen<{ path: string; progress: number }>("model-progress", (ev) => {
  loadProgress = ev.payload;
  if (status) status.engine.loading = ev.payload.path;
  renderStatus();
  // Update only the progress button in the models list, not the whole list.
  const btn = Array.from(els.modal.querySelectorAll(".model-row")).find((r) => (r.querySelector(".name") as HTMLElement)?.title === ev.payload.path)?.querySelector("button");
  if (btn) btn.textContent = `${Math.round(ev.payload.progress * 100)}%`;
});

// Drop a .gguf file on the window to load it.
getCurrentWebview().onDragDropEvent((ev) => {
  const p = ev.payload;
  if (p.type === "over" || p.type === "enter") document.body.classList.add("drop");
  else document.body.classList.remove("drop");
  if (p.type === "drop") {
    const file = p.paths.find((x) => x.toLowerCase().endsWith(".gguf"));
    if (file) loadModel(file);
    else toast(".gguf 파일만 불러올 수 있습니다", true);
  }
});

(async () => {
  await Promise.all([refreshStatus(), refreshImageStatus(), refreshMusicStatus()]);
  await refreshChats();
  renderMessages();
  els.input.focus();
  // Auto-load at start-up runs in the backend; keep the top bar current while it does.
  const poll = setInterval(async () => {
    await refreshStatus();
    if (!status?.engine.loading) clearInterval(poll);
  }, 500);
})();

