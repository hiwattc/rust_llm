fn main() {
    // llama.cpp's Metal code uses `@available(...)`; built for an older macOS than the SDK (the
    // bundle's minimumSystemVersion) that becomes a call to `__isPlatformVersionAtLeast`, which
    // lives in clang's runtime library. rustc links with -nodefaultlibs, so add it explicitly.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && let Ok(out) = std::process::Command::new("clang").arg("--print-resource-dir").output()
    {
        let dir = std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join("lib/darwin");
        if dir.join("libclang_rt.osx.a").is_file() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
    }
    // For finding the dev copy of sidecars (`binaries/<name>-<triple>`).
    println!("cargo:rustc-env=TARGET_TRIPLE={}", std::env::var("TARGET").unwrap());
    tauri_build::build()
}
