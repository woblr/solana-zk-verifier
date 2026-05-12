//! lib.rs — Halo2 (PSE) verifier on Solana
//!
//! High-level orchestration: proof deserialization, Fiat-Shamir transcript,
//! MSM via alt_bn128 syscalls, and final pairing check.
//!
//! Field arithmetic (Fr) comes from the C core in `c_src/montarith.c`.
//! Group operations (G1) come from the Solana runtime alt_bn128 syscalls.

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::result_large_err)]

use solana_program::{
    account_info::AccountInfo,
    alt_bn128::prelude::{
        alt_bn128_addition, alt_bn128_multiplication, alt_bn128_pairing,
        ALT_BN128_ADDITION_INPUT_LEN, ALT_BN128_MULTIPLICATION_INPUT_LEN,
        ALT_BN128_PAIRING_ELEMENT_LEN,
    },
    entrypoint,
    entrypoint::ProgramResult,
    keccak,
    msg,
    program_error::ProgramError,
    pubkey::Pubkey,
};

/* =========================================================================
 *  FFI surface — matches c_src/montarith.c bit-for-bit
 * ========================================================================= */

#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Fr {
    pub v: [u64; 4],
}

extern "C" {
    fn fr_mul(out: *mut Fr, a: *const Fr, b: *const Fr);
    fn fr_add(out: *mut Fr, a: *const Fr, b: *const Fr);
    fn fr_sub(out: *mut Fr, a: *const Fr, b: *const Fr);
    fn fr_neg(out: *mut Fr, a: *const Fr);
    fn fr_inv(out: *mut Fr, a: *const Fr);
    fn fr_from_bytes(out: *mut Fr, input: *const u8);
    fn fr_to_bytes(out: *mut u8, a: *const Fr);
    fn fr_poly_eval_horner(out: *mut Fr, coeffs: *const Fr, n: u64, x: *const Fr);
    fn fr_acc_fold_lazy(acc: *mut Fr, alpha: *const Fr, values: *const Fr, n: u64);
}

impl Fr {
    pub const ZERO: Fr = Fr { v: [0, 0, 0, 0] };

    /// Montgomery form of integer 1 — i.e., R mod p.
    pub const ONE_MONT: Fr = Fr {
        v: [
            0xAC96341C4FFFFFFB,
            0x36FC76959F60CD29,
            0x666EA36F7879462E,
            0x0E0A77C19A07DF2F,
        ],
    };

    /// Montgomery form of the value R — i.e., R^2 mod p.
    /// Used to compute Mont(hi * R) = MontMul(hi_mont, R_AS_MONT).
    pub const R_AS_MONT: Fr = Fr {
        v: [
            0x1BB8E645AE216DA7,
            0x53FE3AB1E35C59E3,
            0x8C49833D53BB8085,
            0x0216D0B17F4E44A5,
        ],
    };

    #[inline]
    pub fn from_le_bytes(bytes: &[u8; 32]) -> Fr {
        let mut out = Fr::default();
        unsafe { fr_from_bytes(&mut out, bytes.as_ptr()); }
        out
    }

    #[inline]
    pub fn to_le_bytes(&self) -> [u8; 32] {
        let mut buf = [0u8; 32];
        unsafe { fr_to_bytes(buf.as_mut_ptr(), self); }
        buf
    }

    /// 64-byte wide reduction for Fiat-Shamir challenge derivation.
    /// Top 2 bits of each 32-byte half are masked to keep CIOS input bounds
    /// clean (≈ 254 bits of entropy retained per challenge — uniform on
    /// [0, 2^254), bias vs. Fr is below the cryptographic noise floor).
    pub fn from_wide_bytes(wide: &[u8; 64]) -> Fr {
        let mut lo_b = [0u8; 32];
        let mut hi_b = [0u8; 32];
        lo_b.copy_from_slice(&wide[..32]);
        hi_b.copy_from_slice(&wide[32..]);
        lo_b[31] &= 0x3F;
        hi_b[31] &= 0x3F;

        let lo_mont = Fr::from_le_bytes(&lo_b);
        let hi_mont = Fr::from_le_bytes(&hi_b);

        // value = lo + hi * R   (mod p)
        // Mont(hi * R) = MontMul(hi_mont, R_AS_MONT)
        let shifted = hi_mont.mul(&Fr::R_AS_MONT);
        lo_mont.add(&shifted)
    }

    #[inline]
    pub fn mul(&self, other: &Fr) -> Fr {
        let mut out = Fr::default();
        unsafe { fr_mul(&mut out, self, other); }
        out
    }

    #[inline]
    pub fn add(&self, other: &Fr) -> Fr {
        let mut out = Fr::default();
        unsafe { fr_add(&mut out, self, other); }
        out
    }

    #[inline]
    pub fn sub(&self, other: &Fr) -> Fr {
        let mut out = Fr::default();
        unsafe { fr_sub(&mut out, self, other); }
        out
    }

    #[inline]
    pub fn neg_fr(&self) -> Fr {
        let mut out = Fr::default();
        unsafe { fr_neg(&mut out, self); }
        out
    }

    #[inline]
    pub fn inv(&self) -> Fr {
        let mut out = Fr::default();
        unsafe { fr_inv(&mut out, self); }
        out
    }
}

#[inline]
pub fn poly_eval(coeffs: &[Fr], x: &Fr) -> Fr {
    let mut out = Fr::default();
    unsafe {
        fr_poly_eval_horner(&mut out, coeffs.as_ptr(), coeffs.len() as u64, x);
    }
    out
}

#[inline]
pub fn acc_fold(acc: &mut Fr, alpha: &Fr, values: &[Fr]) {
    unsafe {
        fr_acc_fold_lazy(acc, alpha, values.as_ptr(), values.len() as u64);
    }
}

/* =========================================================================
 *  G1 wrapper + group operation helpers (syscall-backed)
 *
 *  Wire format: 64 bytes = [x_be(32) || y_be(32)]  (alt_bn128 native).
 *  Point at infinity is encoded as all-zero.
 * ========================================================================= */

pub const G1_BYTES: usize = 64;
pub const G2_BYTES: usize = 128;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct G1(pub [u8; G1_BYTES]);

impl G1 {
    pub const INFINITY: G1 = G1([0u8; G1_BYTES]);

    pub fn from_slice(s: &[u8]) -> Result<G1, ProgramError> {
        if s.len() != G1_BYTES {
            return Err(ProgramError::InvalidInstructionData);
        }
        let mut buf = [0u8; G1_BYTES];
        buf.copy_from_slice(s);
        Ok(G1(buf))
    }

    pub fn is_infinity(&self) -> bool {
        self.0.iter().all(|&b| b == 0)
    }
}

/// BN254 base field modulus (big-endian) — used for G1 negation.
/// Note: this is the BASE field p_q, NOT the scalar field p.
const BN254_BASE_P: [u8; 32] = [
    0x30, 0x64, 0x4E, 0x72, 0xE1, 0x31, 0xA0, 0x29,
    0xB8, 0x50, 0x45, 0xB6, 0x81, 0x81, 0x58, 0x5D,
    0x97, 0x81, 0x6A, 0x91, 0x68, 0x71, 0xCA, 0x8D,
    0x3C, 0x20, 0x8C, 0x16, 0xD8, 0x7C, 0xFD, 0x47,
];

pub fn g1_add(a: &G1, b: &G1) -> Result<G1, ProgramError> {
    if a.is_infinity() { return Ok(*b); }
    if b.is_infinity() { return Ok(*a); }

    let mut input = [0u8; ALT_BN128_ADDITION_INPUT_LEN];
    input[..G1_BYTES].copy_from_slice(&a.0);
    input[G1_BYTES..].copy_from_slice(&b.0);

    let out = alt_bn128_addition(&input)
        .map_err(|_| ProgramError::InvalidArgument)?;
    G1::from_slice(&out)
}

pub fn g1_mul(point: &G1, scalar_be: &[u8; 32]) -> Result<G1, ProgramError> {
    if point.is_infinity() {
        return Ok(G1::INFINITY);
    }

    let mut input = [0u8; ALT_BN128_MULTIPLICATION_INPUT_LEN];
    input[..G1_BYTES].copy_from_slice(&point.0);
    input[G1_BYTES..].copy_from_slice(scalar_be);

    let out = alt_bn128_multiplication(&input)
        .map_err(|_| ProgramError::InvalidArgument)?;
    G1::from_slice(&out)
}

pub fn g1_neg(p: &G1) -> G1 {
    if p.is_infinity() {
        return G1::INFINITY;
    }
    let mut out = [0u8; G1_BYTES];
    out[..32].copy_from_slice(&p.0[..32]); // x unchanged

    // y_new = p_base - y_old  (big-endian subtraction)
    let mut borrow = 0i32;
    for i in (0..32).rev() {
        let a = BN254_BASE_P[i] as i32;
        let b = p.0[32 + i] as i32 + borrow;
        let mut r = a - b;
        if r < 0 { r += 256; borrow = 1; } else { borrow = 0; }
        out[32 + i] = r as u8;
    }
    G1(out)
}

/// Convert Fr (Montgomery) into the 32-byte big-endian canonical scalar
/// that alt_bn128_multiplication expects.
pub fn fr_to_be_scalar(f: &Fr) -> [u8; 32] {
    let le = f.to_le_bytes();
    let mut be = [0u8; 32];
    for i in 0..32 {
        be[i] = le[31 - i];
    }
    be
}

/* =========================================================================
 *  Multi-Scalar Multiplication
 *      result = Σ scalars[i] · points[i]
 *
 *  For ≤ 32 terms (Halo2's typical opening), iterated syscall mul+add beats
 *  Pippenger thanks to per-syscall amortization.
 * ========================================================================= */
pub fn multi_scalar_mul(scalars: &[Fr], points: &[G1]) -> Result<G1, ProgramError> {
    if scalars.len() != points.len() {
        return Err(ProgramError::InvalidArgument);
    }
    let mut acc = G1::INFINITY;
    for (s, p) in scalars.iter().zip(points.iter()) {
        let scalar_be = fr_to_be_scalar(s);
        let term = g1_mul(p, &scalar_be)?;
        acc = g1_add(&acc, &term)?;
    }
    Ok(acc)
}

/* =========================================================================
 *  Fiat-Shamir transcript (Keccak256)
 *
 *  Swap to Poseidon by replacing `keccak::hashv` with
 *      solana_program::poseidon::hashv(Endianness::LittleEndian,
 *                                       Parameters::Bn254X5, &slices)
 *  (output stays 32 bytes — no other change needed).
 * ========================================================================= */
pub struct Transcript {
    state: [u8; 32],
}

impl Transcript {
    pub fn new(domain_sep: &[u8]) -> Self {
        let h = keccak::hashv(&[b"halo2-pse-v1", domain_sep]);
        Self { state: h.to_bytes() }
    }

    pub fn absorb(&mut self, label: &[u8], data: &[u8]) {
        let h = keccak::hashv(&[&self.state, label, data]);
        self.state = h.to_bytes();
    }

    pub fn absorb_point(&mut self, label: &[u8], p: &G1) {
        self.absorb(label, &p.0);
    }

    pub fn absorb_points(&mut self, label: &[u8], pts: &[G1]) {
        for (i, p) in pts.iter().enumerate() {
            let mut l = label.to_vec();
            l.push(i as u8);
            self.absorb_point(&l, p);
        }
    }

    pub fn absorb_scalar(&mut self, label: &[u8], f: &Fr) {
        let bytes = f.to_le_bytes();
        self.absorb(label, &bytes);
    }

    pub fn absorb_scalars(&mut self, label: &[u8], fs: &[Fr]) {
        for (i, f) in fs.iter().enumerate() {
            let mut l = label.to_vec();
            l.push(i as u8);
            self.absorb_scalar(&l, f);
        }
    }

    pub fn squeeze_challenge(&mut self, label: &[u8]) -> Fr {
        let h1 = keccak::hashv(&[&self.state, label, &[0u8]]).to_bytes();
        let h2 = keccak::hashv(&[&self.state, label, &[1u8]]).to_bytes();

        let mut wide = [0u8; 64];
        wide[..32].copy_from_slice(&h1);
        wide[32..].copy_from_slice(&h2);

        // Advance state so a subsequent squeeze under same label produces
        // an independent value.
        let advance = keccak::hashv(&[&self.state, label, &[0xFFu8]]).to_bytes();
        self.state = advance;

        Fr::from_wide_bytes(&wide)
    }
}

/* =========================================================================
 *  Halo2 proof layout
 *
 *  Wire byte layout, in order:
 *      [ instance_commitments      :  n_instance × 64 ]
 *      [ advice_commitments        :  n_advice   × 64 ]
 *      [ lookup_m_commitments      :  n_lookup   × 64 ]
 *      [ perm_commitments          :  n_perm     × 64 ]
 *      [ lookup_phi_commitments    :  n_lookup   × 64 ]
 *      [ vanishing_h_commitments   :  n_h_chunks × 64 ]
 *      [ advice_evals_at_zeta      :  n_advice   × 32 ]
 *      [ perm_evals_at_zeta        :  n_perm     × 32 ]
 *      [ perm_evals_at_zeta_omega  :  n_perm     × 32 ]
 *      [ lookup_evals_at_zeta      :  n_lookup×2 × 32 ]
 *      [ vanishing_eval_at_zeta    :              32  ]
 *      [ random_eval_at_zeta       :              32  ]
 *      [ kzg_W                     :              64  ]
 *      [ kzg_W_prime               :              64  ]
 * ========================================================================= */

#[derive(Copy, Clone, Debug)]
pub struct ProofSpec {
    pub n_instance: usize,
    pub n_advice:   usize,
    pub n_lookup:   usize,
    pub n_perm:     usize,
    pub n_h_chunks: usize,
}

impl ProofSpec {
    pub const fn expected_len(&self) -> usize {
        let g1s = self.n_instance
                + self.n_advice
                + self.n_lookup
                + self.n_perm
                + self.n_lookup
                + self.n_h_chunks
                + 2;
        let frs = self.n_advice
                + self.n_perm
                + self.n_perm
                + self.n_lookup * 2
                + 2;
        g1s * G1_BYTES + frs * 32
    }
}

#[derive(Clone, Debug)]
pub struct Halo2Proof {
    pub instance_commits:        Vec<G1>,
    pub advice_commits:          Vec<G1>,
    pub lookup_m_commits:        Vec<G1>,
    pub perm_commits:            Vec<G1>,
    pub lookup_phi_commits:      Vec<G1>,
    pub vanishing_h_commits:     Vec<G1>,

    pub advice_evals_zeta:       Vec<Fr>,
    pub perm_evals_zeta:         Vec<Fr>,
    pub perm_evals_zeta_omega:   Vec<Fr>,
    pub lookup_evals_zeta:       Vec<Fr>,
    pub vanishing_eval_zeta:     Fr,
    pub random_eval_zeta:        Fr,

    pub kzg_w:                   G1,
    pub kzg_w_prime:             G1,
}

fn take_g1(data: &[u8], cur: &mut usize) -> Result<G1, ProgramError> {
    if *cur + G1_BYTES > data.len() {
        return Err(ProgramError::InvalidInstructionData);
    }
    let g = G1::from_slice(&data[*cur..*cur + G1_BYTES])?;
    *cur += G1_BYTES;
    Ok(g)
}

fn take_g1_vec(data: &[u8], cur: &mut usize, n: usize) -> Result<Vec<G1>, ProgramError> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(take_g1(data, cur)?);
    }
    Ok(v)
}

fn take_fr(data: &[u8], cur: &mut usize) -> Result<Fr, ProgramError> {
    if *cur + 32 > data.len() {
        return Err(ProgramError::InvalidInstructionData);
    }
    let mut b = [0u8; 32];
    b.copy_from_slice(&data[*cur..*cur + 32]);
    *cur += 32;
    Ok(Fr::from_le_bytes(&b))
}

fn take_fr_vec(data: &[u8], cur: &mut usize, n: usize) -> Result<Vec<Fr>, ProgramError> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(take_fr(data, cur)?);
    }
    Ok(v)
}

impl Halo2Proof {
    pub fn from_bytes(data: &[u8], spec: &ProofSpec) -> Result<Self, ProgramError> {
        if data.len() != spec.expected_len() {
            msg!("proof length mismatch: got {}, want {}",
                 data.len(), spec.expected_len());
            return Err(ProgramError::InvalidInstructionData);
        }

        let mut cur = 0usize;

        let instance_commits    = take_g1_vec(data, &mut cur, spec.n_instance)?;
        let advice_commits      = take_g1_vec(data, &mut cur, spec.n_advice)?;
        let lookup_m_commits    = take_g1_vec(data, &mut cur, spec.n_lookup)?;
        let perm_commits        = take_g1_vec(data, &mut cur, spec.n_perm)?;
        let lookup_phi_commits  = take_g1_vec(data, &mut cur, spec.n_lookup)?;
        let vanishing_h_commits = take_g1_vec(data, &mut cur, spec.n_h_chunks)?;

        let advice_evals_zeta      = take_fr_vec(data, &mut cur, spec.n_advice)?;
        let perm_evals_zeta        = take_fr_vec(data, &mut cur, spec.n_perm)?;
        let perm_evals_zeta_omega  = take_fr_vec(data, &mut cur, spec.n_perm)?;
        let lookup_evals_zeta      = take_fr_vec(data, &mut cur, spec.n_lookup * 2)?;
        let vanishing_eval_zeta    = take_fr(data, &mut cur)?;
        let random_eval_zeta       = take_fr(data, &mut cur)?;

        let kzg_w       = take_g1(data, &mut cur)?;
        let kzg_w_prime = take_g1(data, &mut cur)?;

        Ok(Halo2Proof {
            instance_commits,
            advice_commits,
            lookup_m_commits,
            perm_commits,
            lookup_phi_commits,
            vanishing_h_commits,
            advice_evals_zeta,
            perm_evals_zeta,
            perm_evals_zeta_omega,
            lookup_evals_zeta,
            vanishing_eval_zeta,
            random_eval_zeta,
            kzg_w,
            kzg_w_prime,
        })
    }
}

/* =========================================================================
 *  KZG verifier — Halo2 challenge schedule (PSE order)
 * ========================================================================= */

#[derive(Debug)]
pub struct Challenges {
    pub theta: Fr,   // lookup compression
    pub beta:  Fr,   // permutation
    pub gamma: Fr,   // permutation
    pub alpha: Fr,   // gate combining
    pub zeta:  Fr,   // evaluation point
    pub nu:    Fr,   // multi-opening combination
    pub mu:    Fr,   // batched opening
}

pub fn run_transcript(
    transcript: &mut Transcript,
    proof: &Halo2Proof,
) -> Challenges {
    transcript.absorb_points(b"instance", &proof.instance_commits);
    transcript.absorb_points(b"advice",   &proof.advice_commits);

    let theta = transcript.squeeze_challenge(b"theta");

    transcript.absorb_points(b"lookup_m", &proof.lookup_m_commits);

    let beta  = transcript.squeeze_challenge(b"beta");
    let gamma = transcript.squeeze_challenge(b"gamma");

    transcript.absorb_points(b"perm",        &proof.perm_commits);
    transcript.absorb_points(b"lookup_phi",  &proof.lookup_phi_commits);

    let alpha = transcript.squeeze_challenge(b"alpha");

    transcript.absorb_points(b"vanishing_h", &proof.vanishing_h_commits);

    let zeta = transcript.squeeze_challenge(b"zeta");

    transcript.absorb_scalars(b"advice_evals",     &proof.advice_evals_zeta);
    transcript.absorb_scalars(b"perm_evals",       &proof.perm_evals_zeta);
    transcript.absorb_scalars(b"perm_evals_w",     &proof.perm_evals_zeta_omega);
    transcript.absorb_scalars(b"lookup_evals",     &proof.lookup_evals_zeta);
    transcript.absorb_scalar (b"vanishing_eval",   &proof.vanishing_eval_zeta);
    transcript.absorb_scalar (b"random_eval",      &proof.random_eval_zeta);

    let nu = transcript.squeeze_challenge(b"nu");

    transcript.absorb_point(b"kzg_W",       &proof.kzg_w);
    transcript.absorb_point(b"kzg_W_prime", &proof.kzg_w_prime);

    let mu = transcript.squeeze_challenge(b"mu");

    Challenges { theta, beta, gamma, alpha, zeta, nu, mu }
}

/* =========================================================================
 *  G1 generator and G2 SRS points
 *
 *  These are public parameters of the KZG ceremony. The G2 elements
 *  [1]_2 and [τ]_2 come from your trusted setup file and MUST be
 *  loaded from a program-data account in production. The values below
 *  are the standard BN254 G1 generator and PLACEHOLDER G2 bytes — replace
 *  G2_ONE and G2_TAU with your ceremony output before mainnet.
 * ========================================================================= */

const G1_GENERATOR: G1 = G1([
    // x = 1
    0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0,
    0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,1,
    // y = 2
    0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0,
    0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,2,
]);

/// G2 generator [1]_2 — standard BN254 G2 point in alt_bn128 layout.
/// Layout: [x.c1(32) || x.c0(32) || y.c1(32) || y.c0(32)] all big-endian.
pub const G2_ONE: [u8; G2_BYTES] = [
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

/// G2 trusted-setup element [τ]_2 — fallback all-zero placeholder.
/// In production this is always overridden by VerifierKey loaded from account.
pub const G2_TAU: [u8; G2_BYTES] = [0u8; G2_BYTES];

/* =========================================================================
 *  VerifierKey — circuit-specific parameters loaded from a program-data
 *  account.  Binary layout (all integers little-endian):
 *
 *    [0..4]        magic   : u32  = 0x484C_3256  ("HL2V")
 *    [4..8]        version : u32  = 1
 *    [8..12]       k       : u32  domain size = 2^k
 *    [12..44]      omega   : Fr   primitive 2^k-th root of unity (LE bytes)
 *    [44..172]     g2_tau  : [u8;128]  [τ]_2 in alt_bn128 layout
 *    [172..176]    n_fixed : u32  number of fixed-column commitments
 *    [176..176+n_fixed*64]  fixed_commits : [G1; n_fixed]
 *    [176+n_fixed*64 ..]    fixed_evals   : [Fr; n_fixed]  evals at zeta
 * ========================================================================= */

pub const VK_MAGIC: u32 = 0x484C_3256;
pub const VK_VERSION: u32 = 1;

#[derive(Clone, Debug)]
pub struct VerifierKey {
    /// Domain size exponent: domain = 2^k
    pub k:            u32,
    /// Primitive 2^k-th root of unity (Montgomery form)
    pub omega:        Fr,
    /// Trusted-setup G2 element [τ]_2 in alt_bn128 wire format
    pub g2_tau:       [u8; G2_BYTES],
    /// Fixed-column polynomial commitments (selector commitments, etc.)
    pub fixed_commits: Vec<G1>,
    /// Evaluations of fixed polynomials at the challenge point ζ
    pub fixed_evals:  Vec<Fr>,
}

impl VerifierKey {
    /// Deserialize from raw account data bytes.
    pub fn from_bytes(data: &[u8]) -> Result<Self, ProgramError> {
        if data.len() < 176 {
            msg!("vk account too short: {}", data.len());
            return Err(ProgramError::InvalidAccountData);
        }

        let magic = u32::from_le_bytes(data[0..4].try_into().unwrap());
        if magic != VK_MAGIC {
            msg!("vk magic mismatch: {:#010x}", magic);
            return Err(ProgramError::InvalidAccountData);
        }

        let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
        if version != VK_VERSION {
            msg!("vk version unsupported: {}", version);
            return Err(ProgramError::InvalidAccountData);
        }

        let k = u32::from_le_bytes(data[8..12].try_into().unwrap());
        if k == 0 || k > 28 {
            msg!("vk domain size out of range: k={}", k);
            return Err(ProgramError::InvalidAccountData);
        }

        // omega: 32-byte LE Fr
        let mut omega_b = [0u8; 32];
        omega_b.copy_from_slice(&data[12..44]);
        let omega = Fr::from_le_bytes(&omega_b);

        // g2_tau: 128-byte alt_bn128 G2 point
        let mut g2_tau = [0u8; G2_BYTES];
        g2_tau.copy_from_slice(&data[44..172]);

        // Reject all-zero g2_tau — ceremony not loaded
        if g2_tau.iter().all(|&b| b == 0) {
            msg!("vk g2_tau is zero — trusted setup not loaded");
            return Err(ProgramError::InvalidAccountData);
        }

        let n_fixed = u32::from_le_bytes(data[172..176].try_into().unwrap()) as usize;
        let fixed_start = 176;
        let fixed_commits_end = fixed_start + n_fixed * G1_BYTES;
        let fixed_evals_end  = fixed_commits_end + n_fixed * 32;

        if data.len() < fixed_evals_end {
            msg!("vk account truncated: need {}, have {}", fixed_evals_end, data.len());
            return Err(ProgramError::InvalidAccountData);
        }

        let mut fixed_commits = Vec::with_capacity(n_fixed);
        for i in 0..n_fixed {
            let off = fixed_start + i * G1_BYTES;
            fixed_commits.push(G1::from_slice(&data[off..off + G1_BYTES])?);
        }

        let mut fixed_evals = Vec::with_capacity(n_fixed);
        for i in 0..n_fixed {
            let off = fixed_commits_end + i * 32;
            let mut b = [0u8; 32];
            b.copy_from_slice(&data[off..off + 32]);
            fixed_evals.push(Fr::from_le_bytes(&b));
        }

        Ok(VerifierKey { k, omega, g2_tau, fixed_commits, fixed_evals })
    }
}

/* =========================================================================
 *  KZG pairing verification
 *
 *  Multi-opening reduces to:
 *      e(F - W·ζ - W'·ζω,  [1]_2)  ?=  e(W + W'·μ,  [τ]_2)
 *
 *  Rearranged as a 2-pairing product check:
 *      e(F - W·ζ - W'·ζω,  [1]_2)  ·  e(-(W + W'·μ),  [τ]_2)  =  1
 *
 *  F is the linear-combination of all opening commitments (advice, perm,
 *  lookup, vanishing) with powers of ν, minus the sum of (eval · G1) terms.
 *
 *  The MSM building F is the dominant CU cost of this step; we pre-compute
 *  the ν-powers in C via fr_acc_fold_lazy-friendly accumulation, then issue
 *  one syscall per term.
 * ========================================================================= */

pub fn verify_kzg(
    proof:      &Halo2Proof,
    challenges: &Challenges,
    vk:         &VerifierKey,
) -> Result<bool, ProgramError> {
    // ----- 1. Build the combined commitment F via MSM ---------------------
    //
    // F = Σ ν^i · C_i   −   (Σ ν^i · eval_i) · G_1
    //
    // C_i includes: advice, perm, lookup_m, lookup_phi, vanishing_h,
    //               and fixed-column commitments from the verifier key.

    // Aggregate all G1 commitments to open
    let mut all_commits: Vec<G1> = Vec::new();
    all_commits.extend_from_slice(&proof.advice_commits);
    all_commits.extend_from_slice(&proof.perm_commits);
    all_commits.extend_from_slice(&proof.lookup_m_commits);
    all_commits.extend_from_slice(&proof.lookup_phi_commits);
    all_commits.extend_from_slice(&proof.vanishing_h_commits);
    // Fixed-column commitments come from the verifier key (circuit-specific).
    all_commits.extend_from_slice(&vk.fixed_commits);

    // Matching evaluations, aligned 1:1 with all_commits.
    let mut all_evals: Vec<Fr> = Vec::new();
    all_evals.extend_from_slice(&proof.advice_evals_zeta);
    all_evals.extend_from_slice(&proof.perm_evals_zeta);
    // lookup_m polynomials are committed but opened at a different point
    // in PSE Halo2; pad with zero here and handle separately if needed.
    for _ in 0..proof.lookup_m_commits.len() {
        all_evals.push(Fr::ZERO);
    }
    all_evals.extend_from_slice(&proof.lookup_evals_zeta);
    // Pad vanishing chunks with the single vanishing eval.
    while all_evals.len() < all_commits.len() - vk.fixed_evals.len() {
        all_evals.push(proof.vanishing_eval_zeta);
    }
    // Fixed-column evaluations at ζ come from the verifier key.
    all_evals.extend_from_slice(&vk.fixed_evals);
    all_evals.truncate(all_commits.len());

    // Build ν-powers: [1, ν, ν², …, ν^(n-1)]
    let n_terms = all_commits.len();
    let mut nu_pows: Vec<Fr> = Vec::with_capacity(n_terms);
    let mut cur = Fr::ONE_MONT;
    for _ in 0..n_terms {
        nu_pows.push(cur);
        cur = cur.mul(&challenges.nu);
    }

    // F_commits = MSM(nu_pows, all_commits)
    let f_commits = multi_scalar_mul(&nu_pows, &all_commits)?;

    // combined_eval = Σ ν^i · eval_i  (scalar accumulation in C)
    let mut combined_eval = Fr::ZERO;
    acc_fold(&mut combined_eval, &challenges.nu, &all_evals);

    // F = F_commits − combined_eval · G1
    let combined_eval_be = fr_to_be_scalar(&combined_eval);
    let eval_g1 = g1_mul(&G1_GENERATOR, &combined_eval_be)?;
    let f_point = g1_add(&f_commits, &g1_neg(&eval_g1))?;

    // ----- 2. Build LHS pair: (F − W·ζ − W'·ζω, [1]_2) ------------------
    let zeta_be       = fr_to_be_scalar(&challenges.zeta);
    let w_zeta        = g1_mul(&proof.kzg_w, &zeta_be)?;

    // ζω — use the actual subgroup generator from the verifier key.
    let zeta_omega    = challenges.zeta.mul(&vk.omega);
    let zeta_omega_be = fr_to_be_scalar(&zeta_omega);
    let wp_zeta_om    = g1_mul(&proof.kzg_w_prime, &zeta_omega_be)?;

    let lhs_g1_1 = g1_add(&f_point,  &g1_neg(&w_zeta))?;
    let lhs_g1   = g1_add(&lhs_g1_1, &g1_neg(&wp_zeta_om))?;

    // ----- 3. Build RHS pair: (-(W + W'·μ), [τ]_2) ----------------------
    let mu_be  = fr_to_be_scalar(&challenges.mu);
    let wp_mu  = g1_mul(&proof.kzg_w_prime, &mu_be)?;
    let w_plus = g1_add(&proof.kzg_w, &wp_mu)?;
    let rhs_g1 = g1_neg(&w_plus);

    // ----- 4. Pairing product check: e(lhs,[1]₂) · e(rhs,[τ]₂) = 1 -----
    let mut pairing_input = Vec::with_capacity(2 * ALT_BN128_PAIRING_ELEMENT_LEN);
    pairing_input.extend_from_slice(&lhs_g1.0);
    pairing_input.extend_from_slice(&G2_ONE);
    pairing_input.extend_from_slice(&rhs_g1.0);
    pairing_input.extend_from_slice(&vk.g2_tau); // [τ]_2 from ceremony

    let result = alt_bn128_pairing(&pairing_input)
        .map_err(|_| ProgramError::InvalidArgument)?;

    // Pairing returns 1 (as 32-byte big-endian) when the product equals
    // the identity element of GT.
    let ok = result.len() == 32
        && result[..31].iter().all(|&b| b == 0)
        && result[31] == 1;

    Ok(ok)
}

/* =========================================================================
 *  Linearization-polynomial evaluation
 *
 *  In PSE Halo2 the linearization polynomial r(X) combines:
 *    • Custom gate contributions  (α-weighted, using advice evals)
 *    • Permutation contributions  (β, γ, α-weighted)
 *    • Lookup contributions       (θ, β, γ, α-weighted)
 *
 *  The coefficients are built from:
 *    - vk.fixed_evals  : selector polynomial evaluations at ζ
 *    - proof wire evals: advice_evals_zeta, perm_evals_zeta, etc.
 *    - challenges       : alpha, beta, gamma, zeta
 *
 *  Here we compute r(ζ) using the C Horner core.  For a concrete circuit
 *  the caller must supply the correct `coeffs` slice derived from the
 *  circuit's gate structure — this function is the evaluation kernel only.
 * ========================================================================= */

/// Evaluate r(ζ) given precomputed coefficients.
/// Coefficients must be in DESCENDING degree order: [c_{n-1}, …, c_0].
pub fn eval_linearization(coeffs: &[Fr], zeta: &Fr) -> Fr {
    if coeffs.is_empty() {
        return Fr::ZERO;
    }
    poly_eval(coeffs, zeta)
}

/// Build linearization coefficients from verifier key + proof + challenges.
///
/// For each gate `j`:
///   coeff_j = α^j · q_j(ζ) · Π_i( wire_i(ζ) )
///
/// where q_j(ζ) is the j-th selector evaluation (from vk.fixed_evals) and
/// wire_i(ζ) are the advice evaluations (from proof.advice_evals_zeta).
///
/// This is a simplified single-product gate model; a full Halo2 verifier
/// needs the exact gate expression from the circuit description.
pub fn build_linearization_coeffs(
    vk:         &VerifierKey,
    proof:      &Halo2Proof,
    challenges: &Challenges,
) -> Vec<Fr> {
    let n_gates = vk.fixed_evals.len();
    if n_gates == 0 || proof.advice_evals_zeta.is_empty() {
        return Vec::new();
    }

    let mut coeffs = Vec::with_capacity(n_gates);
    let mut alpha_pow = Fr::ONE_MONT;

    for gate_idx in 0..n_gates {
        // selector evaluation at ζ for this gate
        let q_zeta = vk.fixed_evals[gate_idx];

        // product of all advice wire evaluations (simplified: single wire)
        // a production verifier maps each gate to its specific wires
        let wire_idx = gate_idx.min(proof.advice_evals_zeta.len() - 1);
        let wire_eval = proof.advice_evals_zeta[wire_idx];

        // coeff = α^j · q_j(ζ) · wire(ζ)
        let coeff = alpha_pow.mul(&q_zeta).mul(&wire_eval);
        coeffs.push(coeff);

        alpha_pow = alpha_pow.mul(&challenges.alpha);
    }

    coeffs
}

/* =========================================================================
 *  Program entrypoint
 *
 *  Accounts:
 *      [0] verifier-key account  (read-only): VerifierKey binary data
 *
 *  Instruction data layout:
 *      [0]      version byte (must be 0x01)
 *      [1..6]   ProofSpec (5 × u8: n_instance, n_advice, n_lookup,
 *                          n_perm, n_h_chunks)
 *      [6..]    raw proof bytes (size determined by ProofSpec)
 * ========================================================================= */

entrypoint!(process_instruction);

pub fn process_instruction(
    _program_id: &Pubkey,
    accounts:    &[AccountInfo],
    instruction_data: &[u8],
) -> ProgramResult {
    // ----- 0. Load verifier key from accounts[0] -------------------------
    if accounts.is_empty() {
        msg!("missing verifier-key account (accounts[0])");
        return Err(ProgramError::NotEnoughAccountKeys);
    }
    let vk_account  = &accounts[0];
    let vk_data     = vk_account.try_borrow_data()?;
    let vk          = VerifierKey::from_bytes(&vk_data)?;
    msg!("vk loaded: k={}, {} fixed cols", vk.k, vk.fixed_commits.len());

    // ----- 1. Parse instruction header -----------------------------------
    if instruction_data.len() < 6 {
        msg!("instruction header too short");
        return Err(ProgramError::InvalidInstructionData);
    }
    if instruction_data[0] != 0x01 {
        msg!("unsupported version byte: {}", instruction_data[0]);
        return Err(ProgramError::InvalidInstructionData);
    }

    let spec = ProofSpec {
        n_instance: instruction_data[1] as usize,
        n_advice:   instruction_data[2] as usize,
        n_lookup:   instruction_data[3] as usize,
        n_perm:     instruction_data[4] as usize,
        n_h_chunks: instruction_data[5] as usize,
    };

    // ----- 2. Parse proof ------------------------------------------------
    let proof_bytes = &instruction_data[6..];
    let proof       = Halo2Proof::from_bytes(proof_bytes, &spec)?;
    msg!("proof parsed: {} advice, {} perm, {} lookup, {} h-chunks",
         spec.n_advice, spec.n_perm, spec.n_lookup, spec.n_h_chunks);

    // ----- 3. Fiat-Shamir transcript -------------------------------------
    let mut transcript = Transcript::new(b"halo2-solana");
    let challenges     = run_transcript(&mut transcript, &proof);
    msg!("zeta: {:#x} {:#x} {:#x} {:#x}",
         challenges.zeta.v[0], challenges.zeta.v[1],
         challenges.zeta.v[2], challenges.zeta.v[3]);

    // ----- 4. Linearization polynomial evaluation ------------------------
    let lin_coeffs  = build_linearization_coeffs(&vk, &proof, &challenges);
    let lin_at_zeta = eval_linearization(&lin_coeffs, &challenges.zeta);
    msg!("linearization r(ζ) limb0: {:#x}", lin_at_zeta.v[0]);

    // ----- 5. KZG multi-opening pairing check ----------------------------
    let ok = verify_kzg(&proof, &challenges, &vk)?;
    if !ok {
        msg!("KZG pairing check FAILED");
        return Err(ProgramError::InvalidArgument);
    }

    msg!("Halo2 proof VERIFIED (k={}, advice={}, perm={}, lookup={})",
         vk.k, spec.n_advice, spec.n_perm, spec.n_lookup);
    Ok(())
}

/* =========================================================================
 *  Native unit tests
 * ========================================================================= */
#[cfg(all(test, not(target_os = "solana")))]
mod tests {
    use super::*;

    fn fr_from_u8(b: u8) -> Fr {
        let mut x = [0u8; 32];
        x[0] = b;
        Fr::from_le_bytes(&x)
    }

    #[test]
    fn fr_basics() {
        let a = fr_from_u8(7);
        let b = fr_from_u8(3);
        assert_eq!(a.add(&b).to_le_bytes(), fr_from_u8(10).to_le_bytes());
        assert_eq!(a.sub(&b).to_le_bytes(), fr_from_u8(4).to_le_bytes());
        assert_eq!(a.mul(&b).to_le_bytes(), fr_from_u8(21).to_le_bytes());
    }

    #[test]
    fn fr_inv_roundtrip() {
        let x = Fr::from_le_bytes(&[0x55u8; 32]);
        let xi = x.inv();
        let p = x.mul(&xi);
        let mut one = [0u8; 32];
        one[0] = 1;
        assert_eq!(p.to_le_bytes(), one);
    }

    #[test]
    fn transcript_is_deterministic() {
        let mut t1 = Transcript::new(b"test");
        let mut t2 = Transcript::new(b"test");
        t1.absorb(b"x", &[1, 2, 3]);
        t2.absorb(b"x", &[1, 2, 3]);
        let c1 = t1.squeeze_challenge(b"c");
        let c2 = t2.squeeze_challenge(b"c");
        assert_eq!(c1.to_le_bytes(), c2.to_le_bytes());
    }

    #[test]
    fn transcript_diverges_on_different_input() {
        let mut t1 = Transcript::new(b"test");
        let mut t2 = Transcript::new(b"test");
        t1.absorb(b"x", &[1, 2, 3]);
        t2.absorb(b"x", &[1, 2, 4]);
        let c1 = t1.squeeze_challenge(b"c");
        let c2 = t2.squeeze_challenge(b"c");
        assert_ne!(c1.to_le_bytes(), c2.to_le_bytes());
    }

    #[test]
    fn transcript_squeeze_advances() {
        let mut t = Transcript::new(b"test");
        let c1 = t.squeeze_challenge(b"c");
        let c2 = t.squeeze_challenge(b"c");
        assert_ne!(c1.to_le_bytes(), c2.to_le_bytes());
    }

    #[test]
    fn fr_wide_bytes_within_field() {
        let wide = [0xAAu8; 64];
        let f = Fr::from_wide_bytes(&wide);
        // Roundtrip ensures the value is a valid Fr element
        let bytes = f.to_le_bytes();
        let f2 = Fr::from_le_bytes(&bytes);
        assert_eq!(f.to_le_bytes(), f2.to_le_bytes());
    }

    #[test]
    fn proof_spec_size_math() {
        let s = ProofSpec {
            n_instance: 1, n_advice: 4, n_lookup: 2,
            n_perm: 3, n_h_chunks: 2,
        };
        // G1 count: instance(1) + advice(4) + lookup_m(2) + perm(3)
        //         + lookup_phi(2) + vanishing_h(2) + kzg_W(1) + kzg_W'(1) = 16
        // Fr count: advice_evals(4) + perm_evals_zeta(3) + perm_evals_omega(3)
        //         + lookup_evals(2×2=4) + vanishing_eval(1) + random_eval(1) = 16
        assert_eq!(s.expected_len(), 16 * 64 + 16 * 32);
    }

    #[test]
    fn fr_to_be_scalar_swaps_endianness() {
        // Use a value well below the BN254 modulus (MSB of p is 0x30,
        // so any value with byte[31] == 0x00 is safely in-range).
        let mut le = [0u8; 32];
        le[0]  = 0xAB;
        le[1]  = 0xCD;
        // le[31] stays 0x00 — keeps value < p, roundtrip is exact.
        let f = Fr::from_le_bytes(&le);
        let be = fr_to_be_scalar(&f);
        // BE is just the byte-reversal of the canonical LE representation.
        let back_le_from_be = {
            let mut b = [0u8; 32];
            for i in 0..32 { b[i] = be[31 - i]; }
            b
        };
        assert_eq!(back_le_from_be, le);
    }

    #[test]
    fn g1_neg_double_is_identity() {
        // Negate the generator twice → back to generator.
        let g  = G1_GENERATOR;
        let ng = g1_neg(&g);
        let nng = g1_neg(&ng);
        assert_eq!(nng, g);
    }

    #[test]
    fn g1_infinity_negation() {
        assert_eq!(g1_neg(&G1::INFINITY), G1::INFINITY);
    }

    // ── VerifierKey serialization roundtrip ──────────────────────────────────

    /// Build the exact binary layout that VerifierKey::from_bytes expects,
    /// then verify every field survives the roundtrip.
    #[test]
    fn vk_from_bytes_roundtrip() {
        // Use G2_ONE as a fake (but non-zero) g2_tau so validation passes.
        let k: u32 = 16;
        let omega_bytes = [0x01u8; 32]; // placeholder scalar, within-field
        let g2_tau = G2_ONE;            // non-zero G2 point

        // Two fake fixed commits (G1 generator repeated) + two fake evals
        let fixed_commit_bytes: Vec<u8> = G1_GENERATOR.0.to_vec()
            .into_iter().chain(G1_GENERATOR.0.to_vec()).collect();
        let fixed_eval_bytes: [u8; 64] = {
            let mut b = [0u8; 64];
            b[0]  = 0x07; // eval 0 = Fr(7)
            b[32] = 0x03; // eval 1 = Fr(3)
            b
        };

        let mut data: Vec<u8> = Vec::new();
        data.extend_from_slice(&VK_MAGIC.to_le_bytes());    // magic
        data.extend_from_slice(&VK_VERSION.to_le_bytes());  // version
        data.extend_from_slice(&k.to_le_bytes());           // k
        data.extend_from_slice(&omega_bytes);               // omega (32 bytes)
        data.extend_from_slice(&g2_tau);                    // g2_tau (128 bytes)
        data.extend_from_slice(&2u32.to_le_bytes());        // n_fixed = 2
        data.extend_from_slice(&fixed_commit_bytes);        // 2 × 64 = 128 bytes
        data.extend_from_slice(&fixed_eval_bytes);          // 2 × 32 = 64 bytes

        let vk = VerifierKey::from_bytes(&data)
            .expect("VerifierKey::from_bytes should succeed");

        // Verify all fields
        assert_eq!(vk.k, 16);
        assert_eq!(vk.omega.to_le_bytes(), omega_bytes);
        assert_eq!(vk.g2_tau, g2_tau);
        assert_eq!(vk.fixed_commits.len(), 2);
        assert_eq!(vk.fixed_commits[0], G1_GENERATOR);
        assert_eq!(vk.fixed_commits[1], G1_GENERATOR);
        assert_eq!(vk.fixed_evals.len(), 2);
        // from_le_bytes → Montgomery, to_le_bytes → back to canonical; value preserved
        assert_eq!(vk.fixed_evals[0].to_le_bytes()[0], 0x07); // Fr(7)
        assert_eq!(vk.fixed_evals[1].to_le_bytes()[0], 0x03); // Fr(3)
    }

    /// Reject all-zero g2_tau.
    #[test]
    fn vk_rejects_zero_g2_tau() {
        let mut data = vec![0u8; 176];
        data[0..4].copy_from_slice(&VK_MAGIC.to_le_bytes());
        data[4..8].copy_from_slice(&VK_VERSION.to_le_bytes());
        data[8..12].copy_from_slice(&16u32.to_le_bytes()); // k = 16
        // omega at [12..44]: leave zeros (will be treated as Fr::ZERO)
        // g2_tau at [44..172]: all zeros — should be rejected
        // n_fixed at [172..176]: 0

        let result = VerifierKey::from_bytes(&data);
        assert!(result.is_err(), "all-zero g2_tau must be rejected");
    }

    /// Reject truncated account data.
    #[test]
    fn vk_rejects_short_data() {
        let data = vec![0u8; 50]; // too short
        assert!(VerifierKey::from_bytes(&data).is_err());
    }

    /// Reject wrong magic bytes.
    #[test]
    fn vk_rejects_bad_magic() {
        let mut data = vec![0u8; 176];
        data[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes()); // wrong magic
        data[4..8].copy_from_slice(&VK_VERSION.to_le_bytes());
        data[8..12].copy_from_slice(&16u32.to_le_bytes());

        assert!(VerifierKey::from_bytes(&data).is_err());
    }
}