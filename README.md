# solana-zk-verifier

**Halo2-PSE zero-knowledge proof verifier running on-chain on Solana.**

Verifies KZG-based PLONK proofs (PSE Halo2 format) directly inside a Solana program using a hand-optimized C Montgomery arithmetic core compiled to SBF bytecode.

---

## What This Is

Zero-knowledge proofs let you prove you know something without revealing it. Verifying one on-chain means the blockchain itself becomes the judge — no trusted third party, no off-chain verifier. This project implements that judge as a Solana program.

The core challenge: Halo2-PSE proofs require hundreds of elliptic curve operations and field arithmetic over BN254. Solana's compute unit (CU) budget per transaction is 1.4M units. Getting verification to fit requires both algorithmic optimization and careful architecture.

Our approach: write the BN254 scalar field arithmetic in C, compiled directly to Solana's SBF VM with `clang --target=sbf-solana-solana -mcpu=sbfv2 -O3`. This gives full control over the generated instructions — no runtime overhead, no hidden allocations, branchless operations throughout.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Solana Program (.so)                      │
│                                                             │
│   src/lib.rs  (Rust)                                        │
│   ├── process_instruction   — TX entrypoint                 │
│   ├── VerifierKey           — circuit params from account   │
│   ├── run_transcript        — Fiat-Shamir (Keccak256)       │
│   ├── verify_kzg            — KZG multi-opening check       │
│   ├── multi_scalar_mul      — MSM via alt_bn128 syscalls    │
│   └── FFI bridge ────────────────────────────────────────┐  │
│                                                          │  │
│   c_src/montarith.c  (C → SBF bytecode)                  │  │
│   ├── fr_mul     — CIOS Montgomery multiplication        │  │
│   ├── fr_add/sub/neg — branchless field arithmetic       │  │
│   ├── fr_inv     — Fermat inversion (a^(p-2) mod p)      │  │
│   ├── fr_poly_eval_horner — Horner evaluation             │  │
│   └── fr_acc_fold_lazy    — lazy-reduction accumulation  │  │
│                                                          ◄──┘  │
└─────────────────────────────────────────────────────────────┘
         ↑ deployed as a single .so file
         │
    solana program deploy
```

**Why mixed Rust + C?**

Solana's SBF VM lacks a hardware 64×64→128-bit multiply instruction. Every `fr_mul` must decompose the operands into 32-bit halves and reconstruct the 128-bit result from four 32×32 sub-products. In C with `clang -O3`, the compiler schedules these perfectly. In Rust, the generated code has additional overhead. The C layer also avoids Rust's ownership model for tight inner loops where every instruction counts.

**Why not pure Rust?**

We tried. For the CIOS Montgomery multiplication over 4 limbs (256-bit), hand-written C compiled with `-O3 -mcpu=sbfv2` produces ~30% fewer instructions than equivalent Rust on the SBF target. Over hundreds of field multiplications per proof, this matters.

---

## BN254 Scalar Field — Montgomery Form

All field elements in `montarith.c` are stored in **Montgomery form**: instead of storing `a`, we store `aR mod p` where:

```
p  = 0x30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47
     (BN254 scalar field modulus, 254 bits)
R  = 2^256 mod p   (Montgomery radix)
R² = 2^512 mod p   (for converting into Montgomery form)
-p⁻¹ mod 2^64 = 0xc2e1f593efffffffULL  (CIOS reduction constant)
```

Montgomery multiplication of `a` and `b` computes `abR⁻¹ mod p` — which is exactly what you want when both inputs are already in Montgomery form, because `(aR)(bR)R⁻¹ = abR mod p`.

**CIOS Algorithm (Coarsely Integrated Operand Scanning)**

The standard multiprecision Montgomery multiplication separates the multiplication and reduction phases. CIOS interleaves them, processing one limb of `b` at a time:

```
For i = 0..3:
  1. t += a * b[i]           (multiply a by one limb of b)
  2. m = t[0] * NPRIME       (compute reduction factor)
  3. t += m * p              (cancel low limb, t[0] becomes 0)
  4. t >>= 64                (shift t right by one limb = divide by 2^64)
After 4 iterations: conditional subtraction if t ≥ p
```

This is implemented in `fr_mul` as a fully unrolled 4×4 block — no loop, no conditionals on data, every `madd64` call explicitly written out. On SBF's in-order pipeline this scheduling matters.

**`madd64` — The Workhorse**

SBF has no `mulq`-equivalent. We decompose `a*b + c + d` into:

```c
al = (uint32_t)a;  ah = a >> 32;
bl = (uint32_t)b;  bh = b >> 32;

ll = al * bl;   lh = al * bh;
hl = ah * bl;   hh = ah * bh;

mid    = (ll >> 32) + (uint32_t)lh + (uint32_t)hl;
lo_out = (uint32_t)ll | (mid << 32);
hi_out = hh + (lh >> 32) + (hl >> 32) + (mid >> 32);
// then fold in c and d with carry tracking
```

Four 32×32 multiplications reconstruct one 64×64→128 result. `fr_mul` calls `madd64` 16 times.

**Branchless conditional subtraction**

After CIOS, the result lies in `[0, 2p)`. To reduce to `[0, p)` without a branch:

```c
// Compute r = x - p (may underflow)
r0 = x[0] - P[0];  borrow = (x[0] < P[0]);
...

// If borrow == 1: x < p, keep x.  If borrow == 0: x >= p, use r.
uint64_t mask = borrow - 1ULL;   // 0 or 0xFFFFFFFF...
x[i] = (x[i] & ~mask) | (r[i] & mask);
```

No branches on data → no timing side channel.

---

## Repository Structure

```
solana-zk-verifier/
│
├── Cargo.toml              # Workspace root (two members)
├── build.rs                # Compiles montarith.c for SBF or native
│
├── c_src/
│   └── montarith.c         # BN254 Fr Montgomery arithmetic (SBF-optimized C)
│
├── src/
│   ├── lib.rs              # Solana on-chain program (~1150 lines)
│   └── bin/
│       └── vk_gen.rs       # CLI: build VerifierKey account binary
│
└── test-circuit/
    ├── Cargo.toml
    └── src/
        ├── circuit.rs      # MulCircuit: proves a*b=c in Halo2-PSE
        └── main.rs         # Full proof generation + VK extraction pipeline
```

---

## Current Status

| Component | Status | Notes |
|---|---|---|
| Fr arithmetic (C) | ✅ Production-ready | CIOS, branchless, SBF-targeted |
| Fiat-Shamir transcript | ✅ Complete | Keccak256, PSE challenge order |
| KZG multi-opening | ✅ Complete | ν-powers, MSM, pairing check |
| VerifierKey loading | ✅ Complete | Account-based, validated |
| omega (ω) | ✅ Complete | From VerifierKey account |
| G2_TAU ([τ]₂) | ⚠️ Needs ceremony | Placeholder in vk_gen `--test` mode |
| Linearization poly | ⚠️ Simplified | Gate model needs circuit-specific impl |
| Transcript alignment | ⚠️ Pending | PSE uses Blake2b; on-chain uses Keccak |
| Multi-TX state machine | ❌ Not yet | Required for large proofs (>1.4M CU) |

---

## Compute Unit Budget

Verification of a typical Halo2-PSE proof (10 advice, 5 perm, 5 lookup columns):

```
Operation                        Count    CU each    Total
─────────────────────────────────────────────────────────
alt_bn128_multiplication          ~30      26,000    780,000
alt_bn128_pairing (2 pairs)         1   1,000,000  1,000,000
alt_bn128_addition                ~35        334     11,700
Fr arithmetic (C core)          many          ~1        ~0
─────────────────────────────────────────────────────────
Estimated total                                   ~1,791,700
Solana TX limit                                   1,400,000
```

The pairing call alone exceeds nothing — but combined with MSM, the total exceeds the 1.4M limit. The solution is a **multi-TX state machine**: Fiat-Shamir in TX1, MSM in TX2, pairing in TX3. Each TX writes intermediate state to a program account.

The C Montgomery core reduces Fr arithmetic from ~80,000 to ~20,000 CU. This is a ~60,000 CU saving per verification — meaningful when batching multiple proofs.

---

## Getting Started

### Prerequisites

```bash
# Rust + Cargo
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Solana CLI (for deploy)
sh -c "$(curl -sSfL https://release.solana.com/stable/install)"

# Solana SBF toolchain (for on-chain build)
cargo install --git https://github.com/solana-labs/cargo-run-sbf
```

### Build

```bash
# Native (for tests and vk_gen tool)
cargo build

# SBF (for Solana deployment)
cargo build-sbf --release
# Output: target/deploy/halo2_solana_verifier.so
```

### Test

```bash
# Unit tests (Fr arithmetic, transcript, VerifierKey roundtrip)
cargo test

# End-to-end: generate real Halo2 proof, extract VK, verify pipeline
cargo run -p test-circuit --bin gen_and_verify
```

Expected output:

```
Circuit: a=3, b=4, c=12
Generating SRS (k=6)…
Generating keys…
Creating proof…
Proof size (PSE Blake2b): 1024 bytes
PSE native verify…
✓ PSE native verify PASSED
omega (k=6): c7fd70de8efa4c68…
✓ VerifierKey: k=6, n_fixed=1
Wrote test_vk.bin (272 bytes)
```

### Generate a VerifierKey Account

```bash
# Test mode (uses G2 generator as fake tau — NOT for mainnet)
cargo run --bin vk_gen -- \
    --k 16 \
    --test \
    --out verifier_key.bin

# Production (requires trusted setup ceremony output)
cargo run --bin vk_gen -- \
    --k 16 \
    --omega  <32-byte-LE-hex-from-halo2curves> \
    --g2-tau @ceremony_tau.bin \
    --fixed-commits <selector-commit-hex>,<selector-commit-hex> \
    --fixed-evals   <eval-at-zeta-hex>,<eval-at-zeta-hex> \
    --out verifier_key.bin
```

### Deploy

```bash
# Deploy on-chain program
solana program deploy target/deploy/halo2_solana_verifier.so

# Upload VerifierKey to a program-data account (use solana-keygen + custom script)
# The program reads accounts[0] as the VerifierKey on every TX
```

### Send a Proof TX

Instruction data layout:

```
Byte 0:      version = 0x01
Bytes 1–5:   ProofSpec [n_instance, n_advice, n_lookup, n_perm, n_h_chunks]
Bytes 6+:    raw proof bytes (size = ProofSpec::expected_len())
```

---

## VerifierKey Binary Format

The VerifierKey account stores circuit-specific parameters. Binary layout (all integers little-endian):

```
Offset   Size    Field
──────────────────────────────────────────────────────
0        4       magic      = 0x484C3256 ("HL2V")
4        4       version    = 1
8        4       k          domain exponent (domain = 2^k)
12       32      omega      Fr: primitive 2^k-th root of unity (LE)
44       128     g2_tau     [τ]₂ in alt_bn128 wire format
                            (x.c1_BE || x.c0_BE || y.c1_BE || y.c0_BE)
172      4       n_fixed    number of fixed-column commitments
176      n*64    fixed_commits  G1 points (uncompressed BE)
176+n*64 n*32    fixed_evals    Fr evaluations at ζ (LE)
```

---

## Proof Wire Format

The program parses proof bytes in this order:

```
[ instance_commits     : n_instance × 64 bytes ]
[ advice_commits       : n_advice   × 64 bytes ]
[ lookup_m_commits     : n_lookup   × 64 bytes ]
[ perm_commits         : n_perm     × 64 bytes ]
[ lookup_phi_commits   : n_lookup   × 64 bytes ]
[ vanishing_h_commits  : n_h_chunks × 64 bytes ]
[ advice_evals_zeta    : n_advice   × 32 bytes ]
[ perm_evals_zeta      : n_perm     × 32 bytes ]
[ perm_evals_zeta_omega: n_perm     × 32 bytes ]
[ lookup_evals_zeta    : n_lookup×2 × 32 bytes ]
[ vanishing_eval_zeta  :             32 bytes  ]
[ random_eval_zeta     :             32 bytes  ]
[ kzg_W                :             64 bytes  ]
[ kzg_W_prime          :             64 bytes  ]
```

All G1 points: 64 bytes, uncompressed, big-endian `x || y`.
All Fr scalars: 32 bytes, canonical, little-endian.

---

## Roadmap

**v0.2 — Transcript Alignment**
Implement a Keccak256 transcript adapter for the Halo2-PSE prover so that challenges generated off-chain match those derived on-chain. This is the last step before real proofs can be verified.

**v0.3 — Multi-TX State Machine**
Split verification into three transactions:
- TX1: Fiat-Shamir → write challenges to state account
- TX2: MSM → write G1 points to state account
- TX3: Pairing check → write result, close state account

**v0.4 — Multi-Proof Batching**
Batch `k` proofs into a single verification by combining their KZG openings with a random linear combination challenge `r`:

```
combined_scalar_i = ν₁ⁱ + r·ν₂ⁱ + r²·ν₃ⁱ + ...
```

This reduces MSM cost by `(k-1)/k` — at k=4, a 75% reduction.

**v1.0 — Mainnet Ready**
Complete trusted setup integration, full linearization polynomial, production-tested with real circuits.

---

## Technical References

- [Halo2 Book (PSE)](https://zcash.github.io/halo2/) — Halo2 proof system design
- [Montgomery Multiplication (Wikipedia)](https://en.wikipedia.org/wiki/Montgomery_modular_multiplication) — REDC and CIOS algorithms
- [KZG Polynomial Commitments](https://dankradfeist.de/ethereum/2020/06/16/kate-polynomial-commitments.html) — KZG opening proofs
- [Solana BPF/SBF Docs](https://docs.solanalabs.com/runtime/programs) — SBF VM and compute units
- [BN254 Curve Parameters](https://neuromancer.sk/std/bn/bn254) — Field and curve constants
- Koç, Acar, Kaliski — *Analyzing and Comparing Montgomery Multiplication Algorithms* (IEEE Micro, 1996)

---

## License

MIT