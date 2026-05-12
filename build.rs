//! build.rs — compile c_src/montarith.c for both native (host tests)
//! and the Solana SBF target.
//!
//! Required flags:  -O3  -fno-builtin  -ffreestanding  -mcpu=sbfv2
//! Target triple:   sbf-solana-solana

use std::env;

fn main() {
    println!("cargo:rerun-if-changed=c_src/montarith.c");
    println!("cargo:rerun-if-changed=build.rs");

    let target = env::var("TARGET").unwrap_or_default();
    let is_sbf = target.contains("sbf") || target.contains("bpf");

    let mut build = cc::Build::new();
    build
        .file("c_src/montarith.c")
        .include("c_src")
        .flag("-O3")
        .flag("-fno-builtin")
        .flag("-ffreestanding")
        .flag("-fomit-frame-pointer")
        .flag("-ffunction-sections")
        .flag("-fdata-sections")
        .flag("-Wno-unused-function")
        .flag("-Wno-unused-parameter");

    if is_sbf {
        build
            .compiler("clang")
            .no_default_flags(true)
            .flag("--target=sbf-solana-solana")
            .flag("-mcpu=sbfv2")
            .flag("-fPIC")
            .flag("-mno-soft-float")
            .flag("-fno-builtin")
            .flag("-ffreestanding")
            .flag("-O3")
            .flag("-ffunction-sections")
            .flag("-fdata-sections")
            .define("MONTARITH_FREESTANDING", None);
    } else {
        build.flag_if_supported("-march=native");
    }

    build.compile("montarith");

    println!("cargo:rustc-link-lib=static=montarith");
}