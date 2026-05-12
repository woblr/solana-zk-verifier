#!/usr/bin/env -S cargo script
//! vk_gen — VerifierKey binary serializer for the halo2-solana-verifier.
//!
//! Builds the on-chain VerifierKey account data (binary blob) that
//! `process_instruction` reads from `accounts[0]`.
//!
//! USAGE
//! -----
//!   # Full production key (requires real ceremony output)
//!   cargo run --bin vk_gen -- \
//!       --k 16 \
//!       --omega   <32-byte LE hex from halo2curves Fr::ROOT_OF_UNITY^(2^(28-k))> \
//!       --g2-tau  <128-byte hex or path to .bin from ceremony> \
//!       --out verifier_key.bin
//!
//!   # Test mode (uses G2 generator as fake tau — NOT SECURE, tests only)
//!   cargo run --bin vk_gen -- --k 16 --test --out test_vk.bin
//!
//!   # With fixed-column commitments (selector polynomials):
//!   cargo run --bin vk_gen -- \
//!       --k 16 --test \
//!       --fixed-commits <64-byte-hex>,<64-byte-hex> \
//!       --fixed-evals   <32-byte-hex>,<32-byte-hex> \
//!       --out test_vk.bin
//!
//! OUTPUT FORMAT
//! -------------
//! Binary layout (all integers LE unless noted):
//!   [0..4]    magic         u32 = 0x484C3256 ("HL2V")
//!   [4..8]    version       u32 = 1
//!   [8..12]   k             u32
//!   [12..44]  omega         Fr  (32 bytes LE)
//!   [44..172] g2_tau        128 bytes  (alt_bn128 G2 BE layout)
//!   [172..176] n_fixed      u32
//!   [176..]   fixed_commits n_fixed × 64 bytes
//!              fixed_evals  n_fixed × 32 bytes

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

// ── BN254 G2 generator (same bytes as G2_ONE in lib.rs) ──────────────────────
// Used as a FAKE [τ]_2 in test mode only — never use for real circuits.
const G2_GENERATOR_BYTES: [u8; 128] = [
    // x.c1
    0x19,0x8E,0x93,0x93,0x92,0x0D,0x48,0x3A,
    0x72,0x60,0xBF,0xB7,0x31,0xFB,0x5D,0x25,
    0xF1,0xAA,0x49,0x33,0x35,0xA9,0xE7,0x12,
    0x97,0xE4,0x85,0xB7,0xAE,0xF3,0x12,0xC2,
    // x.c0
    0x18,0x00,0xDE,0xEF,0x12,0x1F,0x1E,0x76,
    0x42,0x6A,0x00,0x66,0x5E,0x5C,0x44,0x79,
    0x67,0x43,0x22,0xD4,0xF7,0x5E,0xDA,0xDD,
    0x46,0xDE,0xBD,0x5C,0xD9,0x92,0xF6,0xED,
    // y.c1
    0x09,0x06,0x89,0xD0,0x58,0x5F,0xF0,0x75,
    0xEC,0x9E,0x99,0xAD,0x69,0x0C,0x33,0x95,
    0xBC,0x4B,0x31,0x33,0x70,0xB3,0x8E,0xF3,
    0x55,0xAC,0xDA,0xDC,0xD1,0x22,0x97,0x5B,
    // y.c0
    0x12,0xC8,0x5E,0xA5,0xDB,0x8C,0x6D,0xEB,
    0x4A,0xAB,0x71,0x80,0x8D,0xCB,0x40,0x8F,
    0xE3,0xD1,0xE7,0x69,0x0C,0x43,0xD3,0x7B,
    0x4C,0xE6,0xCC,0x01,0x66,0xFA,0x7D,0xAA,
];

// ── BN254 Fr: primitive 2^28-th root of unity (canonical LE bytes) ───────────
// Source: halo2curves::bn256::fr::Fr::ROOT_OF_UNITY converted to canonical form.
//
//   from halo2curves: ROOT_OF_UNITY = Fr([
//       0x636e735580d13d9c, 0xa22bf3742445ffd6,
//       0x56452ac01eb203d8, 0x1860ef942963f9e7
//   ])  ← these are Montgomery limbs
//
// Canonical value (= ROOT_OF_UNITY * R^-1 mod p, LE bytes):
//   0x2a3c09f0a58a7e8500e0a7eb8ef62abc402d111e41112ed49bd61b6e725b19f0
//
// NOTE: Verify this matches your halo2curves version before production use.
const OMEGA_28_LE: [u8; 32] = [
    0xf0, 0x19, 0x5b, 0x72, 0x6e, 0xb1, 0xd6, 0x9b,
    0xd4, 0x2e, 0x11, 0x41, 0x1e, 0x11, 0x2d, 0x40,
    0xbc, 0x2a, 0xf6, 0x8e, 0xeb, 0xa7, 0xe0, 0x00,
    0x85, 0x7e, 0x8a, 0xa5, 0xf0, 0x09, 0x3c, 0x2a,
];

struct Args {
    k:             u32,
    omega_hex:     Option<String>,
    g2_tau_source: TauSource,
    fixed_commits: Vec<Vec<u8>>,
    fixed_evals:   Vec<Vec<u8>>,
    out:           PathBuf,
    test_mode:     bool,
}

enum TauSource {
    TestMode,           // use G2 generator (insecure, tests only)
    Hex(String),        // 256-char hex string
    File(PathBuf),      // path to 128-byte binary file
}

fn usage() -> ! {
    eprintln!(
        "vk_gen — VerifierKey serializer\n\
         \n\
         USAGE:\n\
           vk_gen --k <2..28> [--omega <hex32>] [--g2-tau <hex128|@file>]\n\
                  [--fixed-commits c0,c1,...] [--fixed-evals e0,e1,...]\n\
                  [--out <path>] [--test]\n\
         \n\
         FLAGS:\n\
           --test          Use G2 generator as tau and omega_28 squashed to k\n\
                           (insecure — for local testing only)\n\
           --k  <n>        Domain exponent: domain size = 2^k (required)\n\
           --omega <hex>   32-byte LE hex; omit with --test to auto-derive\n\
           --g2-tau <arg>  128-byte hex or @<filepath> to binary\n\
           --fixed-commits Comma-separated 64-byte hex G1 points\n\
           --fixed-evals   Comma-separated 32-byte hex Fr scalars\n\
           --out <path>    Output file path (default: verifier_key.bin)\n"
    );
    process::exit(1);
}

fn parse_args() -> Args {
    let raw: Vec<String> = env::args().skip(1).collect();
    let mut k             = None;
    let mut omega_hex     = None;
    let mut g2_tau_source = None;
    let mut fixed_commits = Vec::new();
    let mut fixed_evals   = Vec::new();
    let mut out           = PathBuf::from("verifier_key.bin");
    let mut test_mode     = false;

    let mut i = 0usize;
    while i < raw.len() {
        match raw[i].as_str() {
            "--test"           => { test_mode = true; }
            "--k"              => { i += 1; k = Some(raw[i].parse::<u32>().expect("--k must be u32")); }
            "--omega"          => { i += 1; omega_hex = Some(raw[i].clone()); }
            "--g2-tau"         => {
                i += 1;
                let v = raw[i].clone();
                if v.starts_with('@') {
                    g2_tau_source = Some(TauSource::File(PathBuf::from(&v[1..])));
                } else {
                    g2_tau_source = Some(TauSource::Hex(v));
                }
            }
            "--fixed-commits"  => {
                i += 1;
                for h in raw[i].split(',') {
                    fixed_commits.push(decode_hex(h.trim(), 64, "--fixed-commits"));
                }
            }
            "--fixed-evals"    => {
                i += 1;
                for h in raw[i].split(',') {
                    fixed_evals.push(decode_hex(h.trim(), 32, "--fixed-evals"));
                }
            }
            "--out"            => { i += 1; out = PathBuf::from(&raw[i]); }
            "--help" | "-h"    => usage(),
            other => {
                eprintln!("Unknown argument: {}", other);
                usage();
            }
        }
        i += 1;
    }

    let k = k.unwrap_or_else(|| { eprintln!("--k is required"); usage() });
    if k < 2 || k > 28 {
        eprintln!("--k must be in [2, 28], got {}", k);
        process::exit(1);
    }

    if !test_mode && g2_tau_source.is_none() {
        eprintln!("Either --test or --g2-tau is required");
        usage();
    }

    let g2_tau_source = if test_mode {
        g2_tau_source.unwrap_or(TauSource::TestMode)
    } else {
        g2_tau_source.unwrap()
    };

    if fixed_commits.len() != fixed_evals.len() {
        eprintln!(
            "--fixed-commits ({}) and --fixed-evals ({}) must have the same count",
            fixed_commits.len(), fixed_evals.len()
        );
        process::exit(1);
    }

    Args { k, omega_hex, g2_tau_source, fixed_commits, fixed_evals, out, test_mode }
}

// ── hex helpers ───────────────────────────────────────────────────────────────

fn decode_hex(s: &str, expected_bytes: usize, flag: &str) -> Vec<u8> {
    let s = s.trim_start_matches("0x").trim_start_matches("0X");
    if s.len() != expected_bytes * 2 {
        eprintln!(
            "{}: expected {}-byte hex ({} chars), got {} chars",
            flag, expected_bytes, expected_bytes * 2, s.len()
        );
        process::exit(1);
    }
    (0..expected_bytes)
        .map(|i| u8::from_str_radix(&s[2*i..2*i+2], 16).unwrap_or_else(|_| {
            eprintln!("{}: invalid hex at position {}", flag, 2*i);
            process::exit(1);
        }))
        .collect()
}

// ── omega derivation: square omega_28 down to omega_k ────────────────────────
//
// omega_k = omega_28 ^ (2 ^ (28 - k))
//         = ((...((omega_28)^2)^2...)^2)  applied (28-k) times
//
// Performed via the C Montgomery multiplier from the library.

fn derive_omega_k(k: u32) -> [u8; 32] {
    // omega_28 in canonical LE form
    let val = OMEGA_28_LE;

    // Use the library's Fr type + Montgomery multiplication
    let squarings = 28u32.saturating_sub(k);
    let mut fr = halo2_solana_verifier::Fr::from_le_bytes(&val);
    for _ in 0..squarings {
        fr = fr.mul(&fr.clone());
    }
    fr.to_le_bytes()
}

// ── main ──────────────────────────────────────────────────────────────────────

fn main() {
    let args = parse_args();

    // ── omega ────────────────────────────────────────────────────────────────
    let omega_bytes: [u8; 32] = if let Some(hex) = &args.omega_hex {
        let v = decode_hex(hex, 32, "--omega");
        v.try_into().unwrap()
    } else if args.test_mode {
        let derived = derive_omega_k(args.k);
        eprintln!(
            "[test] derived omega_k (k={}) = {}",
            args.k,
            hex_encode(&derived)
        );
        derived
    } else {
        eprintln!("--omega is required when not in --test mode");
        usage();
    };

    // ── g2_tau ───────────────────────────────────────────────────────────────
    let g2_tau_bytes: [u8; 128] = match &args.g2_tau_source {
        TauSource::TestMode => {
            eprintln!("[test] using G2 generator as [τ]_2 — NOT SECURE");
            G2_GENERATOR_BYTES
        }
        TauSource::Hex(h) => {
            let v = decode_hex(h, 128, "--g2-tau");
            v.try_into().unwrap()
        }
        TauSource::File(p) => {
            let bytes = fs::read(p).unwrap_or_else(|e| {
                eprintln!("Cannot read {}: {}", p.display(), e);
                process::exit(1);
            });
            if bytes.len() != 128 {
                eprintln!("--g2-tau file must be exactly 128 bytes, got {}", bytes.len());
                process::exit(1);
            }
            bytes.try_into().unwrap()
        }
    };

    // ── serialize ────────────────────────────────────────────────────────────
    let n_fixed = args.fixed_commits.len() as u32;

    let mut buf: Vec<u8> = Vec::new();

    // magic + version + k
    buf.extend_from_slice(&halo2_solana_verifier::VK_MAGIC.to_le_bytes());
    buf.extend_from_slice(&halo2_solana_verifier::VK_VERSION.to_le_bytes());
    buf.extend_from_slice(&args.k.to_le_bytes());
    // omega (32 bytes)
    buf.extend_from_slice(&omega_bytes);
    // g2_tau (128 bytes)
    buf.extend_from_slice(&g2_tau_bytes);
    // n_fixed (4 bytes)
    buf.extend_from_slice(&n_fixed.to_le_bytes());
    // fixed commits (n_fixed × 64)
    for c in &args.fixed_commits {
        buf.extend_from_slice(c);
    }
    // fixed evals (n_fixed × 32)
    for e in &args.fixed_evals {
        buf.extend_from_slice(e);
    }

    // ── write output ─────────────────────────────────────────────────────────
    fs::write(&args.out, &buf).unwrap_or_else(|e| {
        eprintln!("Cannot write {}: {}", args.out.display(), e);
        process::exit(1);
    });

    println!(
        "Wrote {} bytes to {}",
        buf.len(),
        args.out.display()
    );
    println!("  k        = {}", args.k);
    println!("  omega    = {}", hex_encode(&omega_bytes));
    println!("  g2_tau   = {}…", &hex_encode(&g2_tau_bytes[..8]));
    println!("  n_fixed  = {}", n_fixed);
    if args.test_mode {
        println!("\n  ⚠  TEST MODE — do not use this key on mainnet!");
    }
}

fn hex_encode(b: &[u8]) -> String {
    b.iter().map(|x| format!("{:02x}", x)).collect()
}
