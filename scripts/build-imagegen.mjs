// Builds the image generation sidecar (imagegen/) and copies it to src-tauri/binaries/ with the
// target-triple suffix Tauri's `externalBin` expects.
//
//   node scripts/build-imagegen.mjs            # macOS: Metal, others: CPU
//   node scripts/build-imagegen.mjs vulkan     # or cuda
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const backend = process.argv[2] ?? (process.platform === "darwin" ? "metal" : "cpu");
const triple = execFileSync("rustc", ["-vV"], { encoding: "utf8" }).match(/^host: (\S+)/m)[1];
const exe = process.platform === "win32" ? ".exe" : "";

const args = ["build", "--release", "--manifest-path", join(root, "imagegen", "Cargo.toml")];
if (backend !== "cpu") args.push("--features", backend);
console.log(`imagegen: cargo ${args.join(" ")}`);
execFileSync("cargo", args, { stdio: "inherit" });

const targetDir = process.env.CARGO_TARGET_DIR ?? join(root, "imagegen", "target");
const out = join(root, "src-tauri", "binaries", `rustllm-imagegen-${triple}${exe}`);
mkdirSync(dirname(out), { recursive: true });
copyFileSync(join(targetDir, "release", `rustllm-imagegen${exe}`), out);
console.log(`imagegen: ${out}`);
