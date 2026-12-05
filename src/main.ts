import { Channel, convertFileSrc, invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { openUrl } from "@tauri-apps/plugin-opener";
import { escapeHtml, renderMarkdown } from "./markdown";
import { previewDocument } from "./preview";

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
interface Msg {
  role: "user" | "assistant" | "system";
  content: string;
  thinking?: string;
  stats?: Stats;
  error?: string;
}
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
}
type StreamEvent =
  | { type: "text"; text: string; thinking: boolean }
  | { type: "done"; stats: Stats }
  | { type: "error"; message: string };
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
  toast: $("toast"),
  app: $("app"),
  preview: $("preview"),
  previewBody: $("preview-body"),
  previewTitle: document.querySelector(".preview-title") as HTMLElement,
  previewWide: $("preview-wide"),
};

let status: Status | null = null;
let chats: ChatSummary[] = [];
let chat: Chat = newChat();
let generating: { id: number; index: number } | null = null;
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
  const loaded = !!status?.engine.model;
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
  els.hint.textContent = loaded ? "" : status?.engine.loading ? "모델을 불러오는 중입니다…" : "먼저 모델을 불러오세요 (상단 모델 선택 또는 .gguf 파일을 창에 끌어다 놓기)";
}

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
    const el = h(`<div class="msg user" data-i="${i}"><div class="bubble"></div></div>`);
    el.querySelector(".bubble")!.textContent = m.content;
    return el;
  }
  const el = h(
    `<div class="msg assistant" data-i="${i}">` +
      `<details class="think hidden"><summary>생각 과정</summary><div class="think-body"></div></details>` +
      `<div class="content"></div>` +
      `<div class="msg-foot"><span class="stats"></span><div class="actions">` +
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
  let html = renderMarkdown(m.content);
  if (m.error) html += `<p class="error">⚠ ${escapeHtml(m.error)}</p>`;
  content.innerHTML = html;
  content.classList.toggle("cursor", streaming);
  const stats = el.querySelector(".stats") as HTMLElement;
  stats.textContent = m.stats ? statsText(m.stats) : streaming ? (m.content || m.thinking ? "" : "응답 준비 중…") : "";
  const actions = el.querySelector(".actions") as HTMLElement;
  actions.classList.toggle("hidden", streaming);
  const isLast = i === chat.messages.length - 1;
  (actions.querySelector('[data-act="regen"]') as HTMLElement).classList.toggle("hidden", !isLast);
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
    .filter((m) => m.content.trim() && !(m.error && !m.content))
    .map((m) => ({ role: m.role, content: m.content }));
}

async function send() {
  if (generating) return stopGeneration();
  const text = els.input.value.trim();
  if (!text || !status?.engine.model) return;
  els.input.value = "";
  autosize();
  if (chat.messages.length === 0) chat.title = text.replace(/\s+/g, " ").slice(0, 40);
  chat.messages.push({ role: "user", content: text });
  await reply();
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
    } else {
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
    const id = await invoke<number>("chat_send", { messages: msgs, think: els.think.checked, onEvent: ch });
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

function stopGeneration() {
  if (generating) invoke("chat_stop", { id: generating.id });
}

// Clicks inside messages: code copy, links, message actions.
els.messages.addEventListener("click", async (ev) => {
  const t = ev.target as HTMLElement;
  const a = t.closest("a[data-ext]") as HTMLAnchorElement | null;
  if (a) {
    ev.preventDefault();
    openUrl(a.href).catch((e) => toast(errText(e), true));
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
  if (act === "copy") {
    await navigator.clipboard.writeText(chat.messages[i].content);
    t.textContent = "복사됨";
    setTimeout(() => (t.textContent = "복사"), 1200);
  } else if (act === "regen" && !generating && status?.engine.model) {
    chat.messages.splice(i);
    await reply();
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
  els.app.classList.remove("with-preview", "preview-wide");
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
}
function closeModal() {
  els.overlay.classList.add("hidden");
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
      `<div class="section-title">로컬 API 서버</div>` +
      `<label class="check"><input type="checkbox" id="s-api"> Ollama / OpenAI 호환 API 켜기 (127.0.0.1 전용)</label>` +
      `<div class="row"><div class="field" style="width:140px"><label for="s-port">포트</label><input type="number" id="s-port" value="${s.api_port}"></div>` +
      `<small class="muted" id="s-api-help"></small></div>` +
      `<div class="section-title">추가 모델 폴더</div><div id="s-dirs"></div>` +
      `</div>`,
  );
  (body.querySelector("#s-system") as HTMLTextAreaElement).value = s.system_prompt;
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
  await refreshStatus();
  await refreshChats();
  renderMessages();
  els.input.focus();
  // Auto-load at start-up runs in the backend; keep the top bar current while it does.
  const poll = setInterval(async () => {
    await refreshStatus();
    if (!status?.engine.loading) clearInterval(poll);
  }, 500);
})();
