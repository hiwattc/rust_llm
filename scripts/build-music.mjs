// Builds the music generation sidecar (acestep.cpp's ace-server, ACE-Step 1.5) and copies it to
// src-tauri/binaries/ with the target-triple suffix Tauri's `externalBin` expects.
//
//   node scripts/build-music.mjs            # macOS: Metal, others: CPU
//   node scripts/build-music.mjs vulkan     # or cuda
import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(root, "music", "acestep.cpp");
const backend = process.argv[2] ?? (process.platform === "darwin" ? "metal" : "cpu");
const triple = execFileSync("rustc", ["-vV"], { encoding: "utf8" }).match(/^host: (\S+)/m)[1];
const exe = process.platform === "win32" ? ".exe" : "";
const build = process.env.RUSTLLM_MUSIC_BUILD ?? join(root, "music", `build-${backend}`);

if (!existsSync(join(src, "ggml", "CMakeLists.txt"))) {
  execFileSync("git", ["submodule", "update", "--init", "--recursive", "music/acestep.cpp"], { cwd: root, stdio: "inherit" });
}

// Portable CPU code (the build machine's CPU may have instructions users' CPUs lack):
// x86-64 → AVX2/FMA like the app (x86-64-v3); ARM → baseline.
const flags = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DGGML_BACKEND_DL=OFF", "-DBUILD_SHARED_LIBS=OFF"];
if (process.arch === "x64") flags.push("-DGGML_AVX=ON", "-DGGML_AVX2=ON", "-DGGML_FMA=ON", "-DGGML_F16C=ON");
if (backend === "vulkan") flags.push("-DGGML_VULKAN=ON");
if (backend === "cuda") {
  // ggml's default list includes architectures newer than CUDA 12.8 knows (compute_121a):
  // use the same list as the app (build-windows.ps1 sets CMAKE_CUDA_ARCHITECTURES).
  flags.push("-DGGML_CUDA=ON", `-DCMAKE_CUDA_ARCHITECTURES=${process.env.CMAKE_CUDA_ARCHITECTURES || "86-real;89-real;120-real"}`);
}
if (backend === "metal") flags.push("-DGGML_METAL=ON", "-DGGML_METAL_EMBED_LIBRARY=ON");
if (backend === "cpu" && process.platform === "darwin") flags.push("-DGGML_METAL=OFF");

console.log(`music: cmake ${flags.join(" ")}`);
execFileSync("cmake", ["-S", src, "-B", build, ...flags], { stdio: "inherit" });
execFileSync("cmake", ["--build", build, "--config", "Release", "--target", "ace-server", "--parallel"], { stdio: "inherit" });

const built = [join(build, `ace-server${exe}`), join(build, "Release", `ace-server${exe}`)].find(existsSync);
if (!built) throw new Error("ace-server 실행 파일을 찾지 못했습니다");
const out = join(root, "src-tauri", "binaries", `rustllm-music-${triple}${exe}`);
mkdirSync(dirname(out), { recursive: true });
copyFileSync(built, out);
console.log(`music: ${out}`);
