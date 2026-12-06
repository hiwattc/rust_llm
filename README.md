# RustLLM

GGUF 모델을 앱 안에서 직접 불러와 채팅하는 가볍고 빠른 로컬 LLM 실행기 (Windows / macOS).
Ollama처럼 별도 서버 프로세스를 띄우지 않고, **llama.cpp를 Rust 앱에 정적으로 넣어** 한 프로세스에서 추론합니다.

- 스택: Tauri v2 + Rust(`llama-cpp-2`, llama.cpp 정적 링크) + Vite/TypeScript(vanilla) — `rust_ssh_term`(termtree)과 같은 구조
- 앱 크기: 본체 18MB + 이미지 생성 엔진 54MB + 음악 생성 엔진 10MB, 외부 런타임·DLL 없음 (Metal 셰이더도 바이너리에 내장)

## 기능

- **모델 불러오기**: 모델 창에서 선택, `GGUF 파일 열기…`, 또는 `.gguf` 파일을 창에 끌어다 놓기
- **자동 모델 탐색**: 앱 모델 폴더, 추가한 폴더, **Ollama**(`~/.ollama/models`), **LM Studio**, **Hugging Face 캐시**
- **모델 받기**: Hugging Face 주소나 `owner/repo/파일.gguf` 입력 → 앱 모델 폴더로 다운로드 (끊기면 이어받기)
- **스트리밍 채팅**: 마크다운(코드 블록 복사, 표, 목록), 중지, 다시 생성, 대화 자동 저장
- **이미지 생성**: 입력창 왼쪽 🖼 버튼으로 이미지 모드를 켜고 설명을 입력하면 그 자리에서 이미지를 만들어 대화에 넣습니다 (stable-diffusion.cpp). 모델 창 → `이미지 생성 모델`에서 받기 한 번이면 끝:
  | 모델 | 받는 크기 | 특징 | 속도 (Apple M4) |
  |---|---|---|---|
  | SD-Turbo | 2.0 GB | 가장 가벼움, 512×512, 2단계 | 약 6초 |
  | Z-Image-Turbo | 6.7 GB | 고품질·사실적, 간판 글자도 정확, 8단계 | 768px 약 2분 20초 (1024px 4분) |

  RTX 30/40/50 같은 NVIDIA GPU에서는 훨씬 빠릅니다. SD 1.x/2.x/SDXL 단일 파일 체크포인트(.safetensors/.gguf)도 `체크포인트 파일 사용…`으로 쓸 수 있습니다. 크기·단계·시드·네거티브 프롬프트는 설정 → 이미지 생성. 결과는 `크게 보기`, `폴더에서 보기`, `다시 생성`(새 시드).
- **웹 검색**: 입력창 왼쪽 🌐 버튼을 켜고 질문하면, 화면 오른쪽 브라우저 패널에서 Google로 검색하고 상위 페이지 본문을 읽어 답변에 넣습니다. 답변의 `[1]` 같은 출처 번호와 답변 위의 출처 목록을 누르면 그 페이지가 같은 패널에서 열립니다(외부 버튼으로 기본 브라우저). Google이 로봇 확인을 띄우면 패널에서 확인을 마치면 이어서 진행되고, Google에서 쓸 수 있는 결과가 적으면 Bing 결과로 채웁니다.
  - **모델이 검색을 이끕니다**: 불러온 모델이 먼저 무엇을 찾을지 계획하고 검색어(1~2개, 이어지는 질문이면 앞 대화의 대상을 채워서)를 정합니다. 검색 뒤에는 찾은 자료를 보고 *충분 / 추가 검색 / 사이트 탐색* 중 하나를 스스로 판단합니다(최대 2번). 공지·게시판·최신 글처럼 사이트 안을 봐야 하는 질문이면 🧭를 켜지 않아도 사이트에 들어갑니다. 계획과 판단은 답변 위 출처 목록의 "검색 과정"에 남습니다. 브라우저 패널의 웹 페이지는 앱 기능에 접근할 수 없습니다.
- **항상 깊이 탐색 (🧭)**: 모델 판단과 관계없이 매번, 찾은 사이트에 직접 들어가 메뉴를 따라 게시판까지 가서 최신(또는 질문과 맞는) 글 3개의 상세 페이지를 읽고 답합니다. 예: "KISA 보호나라 보안공지 검색해줘" → 보호나라 → 보안공지 목록 → 최근 글 3개. 링크는 질문 단어와 링크 글자를 비교해 고르고(사이트 이름 같은 공통 단어는 제외), 맞는 링크가 없을 때만 모델에게 묻습니다. 링크 열기·클릭만 하고(양식 제출 없음) 처음 사이트 안에서 최대 8쪽까지. 과정은 오른쪽 패널에서 보입니다. 20~40초 걸립니다.
- **음악 생성 (ACE-Step 1.5)**: 입력창 왼쪽 🎵 버튼으로 음악 모드를 켜고 만들 노래를 설명하면 가사·곡 구성을 쓰고 보컬이 있는 노래(MP3)를 만들어 대화 안에서 바로 재생합니다. 가사를 직접 쓰려면 설명 아래에 `가사:` 줄을 두고 그 아래에 씁니다 (`[Verse]`, `[Chorus]` 같은 구간 표시 가능). 한글로 쓰면 한국어 가사. 길이·언어·연주곡·시드는 설정 → 음악 생성. 모델은 모델 창 → `음악 생성 모델`에서 받기 (5.7GB, 가사 4B 모델은 8.1GB). 엔진: [acestep.cpp](https://github.com/ServeurpersoCom/acestep.cpp) (MIT), 모델 가중치는 ACE Studio · StepFun (MIT).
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
git submodule update --init --recursive   # 음악 엔진 소스 (music/acestep.cpp)
npm run build:imagegen # 이미지 생성 엔진 (처음 한 번, imagegen/ 를 고쳤을 때)
npm run build:music    # 음악 생성 엔진 (처음 한 번)
npm run tauri dev      # 개발 실행 (엔진은 imagegen/target/release 에서 찾음)
npm run build:app      # 배포 빌드: 이미지 엔진 빌드 + 앱에 사이드카로 넣기 (macOS .app/.dmg)
```

이미지 생성 엔진(`imagegen/`, stable-diffusion.cpp)과 음악 생성 엔진(`music/acestep.cpp`의 `ace-server`)은 **별도 프로세스**입니다. stable-diffusion.cpp가 자체 ggml을 갖고 있어 llama.cpp의 ggml과 한 바이너리에 넣으면 심볼이 겹치기 때문입니다. 앱은 엔진을 띄워 stdin/stdout JSON 줄로 제어하고, 중지하면 프로세스를 끝냅니다(모델은 다음 요청에 다시 로드). `npm run tauri build`만 하면 엔진이 빠진 앱이 나옵니다.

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
- 이미지 생성 모델과 채팅 모델은 각각 메모리를 씁니다 (Z-Image 약 7.4GB). 메모리가 빠듯하면 모델 창의 `이미지 모델 메모리에서 내리기`.
- 이미지 생성 모델은 `models/image/`에 받으며 채팅 모델 목록에는 나오지 않습니다. 생성한 이미지는 데이터 폴더의 `images/`, 대화를 지우면 그 대화의 이미지도 지웁니다.
- 데이터 위치: 설정·대화 `~/Library/Application Support/com.rustllm.app/` (Windows `%APPDATA%\com.rustllm.app\`), 받은 모델은 그 아래 `models/`.

## 구조

```
src-tauri/src/
  engine.rs    llama.cpp 추론 스레드 (로드·생성·KV 캐시 재사용·샘플링·<think>/정지어 처리)
  template.rs  GGUF Jinja 채팅 템플릿 렌더 (minijinja) → llama.cpp 내장 → ChatML 순 폴백
  models.rs    GGUF 탐색 (앱 폴더·Ollama·LM Studio·HF 캐시), 다운로드(이어받기)
  images.rs    이미지 생성: 모델 프리셋, 엔진 프로세스 관리, 결과 이미지 제공 (rimg:// 스킴)
  music.rs     음악 생성: ACE-Step 프리셋, 엔진(ace-server) 실행·작업 요청·결과 MP3 저장
  explore.rs   깊이 탐색: 사이트 안 링크 고르기, 게시판 글 찾기, 글 읽기
  web.rs       웹 검색: 모델의 검색 계획·판단(plan/judge), 브라우저 패널(메인 창 안의 두 번째 웹뷰)에서 Google 결과 읽기, Bing 보충, 페이지 본문 추출, 출처 붙인 프롬프트
  preview.rs   HTML 미리보기 페이지 제공 (preview:// 스킴, 샌드박스 iframe용)
  server.rs    Ollama/OpenAI 호환 HTTP API (axum)
  state.rs     명령·API 공유 상태, 모델 전환 직렬화
  store.rs     설정·대화 JSON 저장
  commands.rs  Tauri 명령
  examples/chat.rs  터미널 채팅/벤치마크
imagegen/src/main.rs  이미지 생성 엔진 (stable-diffusion.cpp, 앱과 별도 프로세스)
music/acestep.cpp/    음악 생성 엔진 소스 (git 서브모듈, ace-server를 사이드카로 빌드)
src/
  main.ts      UI (채팅·모델·설정)
  markdown.ts  HTML 이스케이프 기반 마크다운 렌더러
  preview.ts   실행 가능한 코드 블록(html/svg) 판별, 미리보기 페이지 생성
```
