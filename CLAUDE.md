# RustLLM

GGUF 모델을 앱 안에서 직접 로드해 채팅하는 로컬 LLM 실행기. Tauri v2 + Rust(`llama-cpp-2`, llama.cpp 정적 링크) + Vite/TypeScript(vanilla).
대상: Windows / macOS. 구조·사용법은 `README.md`.

## 규칙
- 이미지 생성은 `imagegen/` 별도 프로세스(stable-diffusion.cpp). 앱 바이너리에 stable-diffusion.cpp를 링크하지 말 것 (ggml 심볼 충돌). 앱 쪽 제어는 `images.rs`. 음악은 `music/acestep.cpp` 서브모듈의 ace-server(사이드카), 앱 쪽은 `music.rs`.
- 추론은 `engine.rs`의 전용 스레드 하나가 모델·컨텍스트를 소유한다. 다른 곳에서 llama.cpp 객체를 만들지 말고 `Engine` 명령으로 보낸다.
- 모델 출력은 항상 HTML 이스케이프 후 렌더(`src/markdown.ts`). `innerHTML`에 모델 텍스트를 그대로 넣지 않는다.
- 사용자 메시지(에러 포함)는 한국어. 외부 CDN·원격 리소스 사용 금지 (다운로드 기능 제외).
- 프로세스 종료 전 `Engine::shutdown_blocking()` (Metal은 GPU 버퍼가 남은 채 종료하면 assert).
- 속도 관련 변경은 `cargo run --release --example chat -- <모델> --prompt ... --max 200`의 tok/s로 전후 비교.

## 확인 명령
- 이미지·음악 엔진: `npm run build:imagegen`, `npm run build:music` (dev 실행 전 한 번). 배포 빌드는 `npm run build:app`
- Rust: `cd src-tauri && cargo clippy --all-targets && cargo test --lib`
- 프론트: `npx tsc --noEmit && npx vitest run`
