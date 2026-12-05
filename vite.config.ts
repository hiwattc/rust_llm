import { defineConfig } from "vite";

// Tauri expects a fixed port; src-tauri is not watched by Vite.
export default defineConfig({
  clearScreen: false,
  server: { port: 5199, strictPort: true, watch: { ignored: ["**/src-tauri/**"] } },
  build: { target: "es2022" },
});
