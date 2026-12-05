fn main() {
    // ggml-cpu reads CPU info from the registry on Windows (RegOpenKeyExA etc.); diffusion-rs-sys
    // does not link the library that provides those.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rustc-link-lib=advapi32");
    }
}
