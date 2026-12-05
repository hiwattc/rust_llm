# RustLLM

GGUF 모델을 앱 안에서 직접 불러와 채팅하는 가볍고 빠른 로컬 LLM 실행기 (Windows / macOS).
Ollama처럼 별도 서버 프로세스를 띄우지 않고, **llama.cpp를 Rust 앱에 정적으로 넣어** 한 프로세스에서 추론합니다.

- 스택: Tauri v2 + Rust(`llama-cpp-2`, llama.cpp 정적 링크) + Vite/TypeScript(vanilla) — `rust_ssh_term`(termtree)과 같은 구조
- 앱 크기: 프런트엔드 JS 44KB, 외부 런타임·DLL 없음 (Metal 셰이더도 바이너리에 내장)

## 기능

- **모델 불러오기**: 모델 창에서 선택, `GGUF 파일 열기…`, 또는 `.gguf` 파일을 창에 끌어다 놓기
- **자동 모델 탐색**: 앱 모델 폴더, 추가한 폴더, **Ollama**(`~/.ollama/models`), **LM Studio**, **Hugging Face 캐시**
- **모델 받기**: Hugging Face 주소나 `owner/repo/파일.gguf` 입력 → 앱 모델 폴더로 다운로드 (끊기면 이어받기)
- **스트리밍 채팅**: 마크다운(코드 블록 복사, 표, 목록), 중지, 다시 생성, 대화 자동 저장
- **HTML 실행 (아티팩트처럼)**: 답변의 ` ```html ` / ` ```svg ` 코드 블록에 `▶ 실행` 버튼 → 오른쪽 미리보기 창에서 바로 실행. `다시 실행`, `넓게`, `브라우저`(기본 브라우저로 열기). 페이지는 앱과 분리된 샌드박스(불투명 origin, 앱 API 접근 불가)에서 돌고, CDN 스크립트는 불러올 수 있습니다.
- **생각(추론) 모델**: Qwen3 계열 `<think>` 과정을 접이식으로 분리 표시, 상단 `생각` 토글로 켜고 끔
- **모델 고유 채팅 템플릿**: GGUF 안의 Jinja 템플릿(`tokenizer.chat_template`)을 그대로 렌더 → 신형 모델도 정확한 프롬프트
- **로컬 API (선택)**: 설정에서 켜면 `127.0.0.1:11435`에 **Ollama 호환** + **OpenAI 호환** API
- 응답마다 속도 표시: `tok/s · 토큰 수 · 프롬프트 처리 (+캐시)`

## 속도를 위한 설계

| 항목 | 내용 |
|---|---|
| GPU 오프로드 | macOS Metal, Windows Vulkan/CUDA. 남은 VRAM에 맞춰 올릴 레이어 수 자동 결정 (다 들어가면 전부 GPU) |
| KV 캐시 재사용 | 직전 요청과 공통인 앞부분 토큰은 다시 계산하지 않음 → 대화가 길어져도 다음 턴 프롬프트 처리 ~0초 |
| 샘플러 순서 | top-k를 먼저 적용해 이후 단계가 15만+ 어휘 대신 ~40개만 처리 |
| 워밍업 | 로드 직후 1토큰 디코드로 GPU 커널 컴파일·가중치 페이지인 → 첫 답변 지연 제거 |
| mmap | 가중치를 메모리 매핑으로 읽어 로드가 빠르고 메모리 중복 없음 |
| IPC 묶음 | 토큰을 ~30ms 단위로 묶어 UI로 전달 |

측정 (Apple M4, qwen2.5-coder 7B Q4_K_M, 같은 GGUF 파일):

| | 생성 속도 |
|---|---|
| Ollama 0.40 | 18.3 tok/s |
| RustLLM | **19.0~20.0 tok/s** |

## 개발 / 빌드

필요: Rust (stable), Node 18+, **CMake** (llama.cpp 빌드용), C/C++ 컴파일러.

```bash
npm install
npm run tauri dev      # 개발 실행
npm run tauri build    # 배포 빌드 (macOS: .app/.dmg, Windows: NSIS 설치파일)
```

확인 명령:

```bash
cd src-tauri && cargo clippy --all-targets && cargo test --lib   # Rust
npx tsc --noEmit && npx vitest run                               # 프런트
```

터미널에서 엔진만 테스트/벤치마크 (GUI 없이):

```bash
cd src-tauri
cargo run --release --example chat -- --list                     # 찾은 모델 목록
cargo run --release --example chat -- qwen2.5-coder:7b           # 대화형
cargo run --release --example chat -- ../models/x.gguf --prompt "안녕" --max 200
```

llama.cpp 내부 로그를 보려면 `RUST_LLM_VERBOSE=1`.

### Windows 빌드 (NVIDIA RTX 30·40·50 등)

설치 파일 종류:

| 종류 | 대상 | 설치 파일 | 필요한 것 |
|---|---|---|---|
| `vulkan` (권장) | NVIDIA·AMD·Intel GPU 모두, GPU 없으면 CPU | 작음 | 그래픽 드라이버만 |
| `cuda` | NVIDIA 전용 (RTX 30=sm_86, 40=sm_89, 50=sm_120) | 수백 MB (CUDA DLL 동봉) | NVIDIA 드라이버 570 이상 |

- **GitHub Actions**: Actions 탭 → `windows` → Run workflow (또는 `v*` 태그 push). 두 설치 파일이 Artifacts로 나옵니다. 빌드한 설치 파일을 깨끗한 Windows에 설치해 DLL 누락 여부와 앱 실행, CPU 추론까지 자동 확인합니다.
- **직접 빌드**: Visual Studio 2022 Build Tools(C++), CMake, Rust(msvc), Node 설치 후
  ```powershell
  .\scripts\build-windows.ps1 -Backend vulkan   # Vulkan SDK 필요
  .\scripts\build-windows.ps1 -Backend cuda     # CUDA Toolkit 12.8+ 필요
  ```
  결과는 `dist-win\`. MSVC 런타임, Vulkan 로더, CUDA DLL은 설치 파일에 같이 들어갑니다.
- `src-tauri/.cargo/config.toml`이 x86-64-v3(AVX2/FMA)로 빌드합니다. 2015년 이전 CPU까지 지원해야 하면 그 줄을 지우세요.
- **VRAM 자동 맞춤**: GPU 레이어 `-1`(기본)이면 llama.cpp가 남은 VRAM에 맞춰 올릴 레이어 수를 정합니다 (1GB 여유). 8GB 카드에서 큰 모델은 일부만 GPU에 올리고 나머지는 CPU로 돌리며, 상단에 `GPU 24/29층`처럼 표시합니다. 여유를 바꾸려면 `RUST_LLM_VRAM_MARGIN_MB`.

## 로컬 API

설정 → `Ollama / OpenAI 호환 API 켜기`. 127.0.0.1에만 열립니다.

```bash
# Ollama 방식
curl http://127.0.0.1:11435/api/chat -d '{"model":"qwen2.5-coder:7b","messages":[{"role":"user","content":"안녕"}]}'
curl http://127.0.0.1:11435/api/tags

# OpenAI 방식 (base_url = http://127.0.0.1:11435/v1)
curl http://127.0.0.1:11435/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qwen2.5-coder:7b","messages":[{"role":"user","content":"안녕"}],"stream":true}'
```

지원: `GET /api/tags /api/ps /api/version /v1/models`, `POST /api/chat /api/generate /v1/chat/completions` (스트림/비스트림).
요청의 `model`이 다른 모델이면 Ollama처럼 그 모델로 바꿔 불러옵니다. 모델은 한 번에 하나만 올라가며 요청은 순서대로 처리됩니다.

## 알아둘 점

- **Ollama가 받은 최신 모델**(gemma4, qwen3.5 등)은 Ollama 전용으로 변형된 GGUF라 llama.cpp에서 열리지 않습니다. 같은 모델의 Hugging Face GGUF(예: `unsloth/…-GGUF`)를 받으세요. 구형 구조(qwen2.5, llama3 등)는 Ollama 파일을 그대로 씁니다.
- 이미지 입력(멀티모달), 도구 호출(tool calling)은 아직 지원하지 않습니다.
- 데이터 위치: 설정·대화 `~/Library/Application Support/com.rustllm.app/` (Windows `%APPDATA%\com.rustllm.app\`), 받은 모델은 그 아래 `models/`.

## 구조

```
src-tauri/src/
  engine.rs    llama.cpp 추론 스레드 (로드·생성·KV 캐시 재사용·샘플링·<think>/정지어 처리)
  template.rs  GGUF Jinja 채팅 템플릿 렌더 (minijinja) → llama.cpp 내장 → ChatML 순 폴백
  models.rs    GGUF 탐색 (앱 폴더·Ollama·LM Studio·HF 캐시), 다운로드(이어받기)
  preview.rs   HTML 미리보기 페이지 제공 (preview:// 스킴, 샌드박스 iframe용)
  server.rs    Ollama/OpenAI 호환 HTTP API (axum)
  state.rs     명령·API 공유 상태, 모델 전환 직렬화
  store.rs     설정·대화 JSON 저장
  commands.rs  Tauri 명령
  examples/chat.rs  터미널 채팅/벤치마크
src/
  main.ts      UI (채팅·모델·설정)
  markdown.ts  HTML 이스케이프 기반 마크다운 렌더러
  preview.ts   실행 가능한 코드 블록(html/svg) 판별, 미리보기 페이지 생성
```
