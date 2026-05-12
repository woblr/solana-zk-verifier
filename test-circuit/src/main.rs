//! gen_and_verify — end-to-end proof generation and VK extraction.
//!
//! 1. MulCircuit (a=3, b=4, c=12) with k=6
//! 2. Generate real Halo2-PSE proof (Blake2b transcript)
//! 3. PSE native verify (proves math is correct)
//! 4. Extract omega from the halo2 VK
//! 5. Build our VerifierKey binary and parse it
//!
//! G2_TAU: For this test we use the standard BN254 G2 generator
//! (G2_ONE from our library) as a stand-in for [τ]_2, which is
//! sufficient to test VK serialization/deserialization.
//! A real deployment would use params.s_g2() with proper byte extraction.

mod circuit;
use circuit::MulCircuit;

use halo2_proofs::{
    circuit::Value,
    plonk::{create_proof, keygen_pk, keygen_vk, verify_proof_multi},
    poly::{
        commitment::ParamsProver,
        kzg::{
            commitment::{KZGCommitmentScheme, ParamsKZG},
            multiopen::{ProverSHPLONK, VerifierSHPLONK},
            strategy::AccumulatorStrategy,
        },
    },
    transcript::{
        Blake2bRead, Blake2bWrite, Challenge255,
        TranscriptReadBuffer, TranscriptWriterBuffer,
    },
};
use halo2_proofs::halo2curves::bn256::{Bn256, Fr, G1Affine};
use halo2_proofs::halo2curves::ff::PrimeField;
use rand::rngs::OsRng;

use halo2_solana_verifier::{
    ProofSpec, VerifierKey, VK_MAGIC, VK_VERSION, G2_ONE,
};

// ── G1Affine → 64-byte uncompressed big-endian ───────────────────────────────
fn g1_to_uncompressed(pt: &G1Affine) -> [u8; 64] {
    let x_le: [u8; 32] = pt.x.to_repr().into();
    let y_le: [u8; 32] = pt.y.to_repr().into();
    let mut buf = [0u8; 64];
    for i in 0..32 { buf[i]      = x_le[31 - i]; }
    for i in 0..32 { buf[32 + i] = y_le[31 - i]; }
    buf
}

fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{:02x}", x)).collect() }

// ── main ──────────────────────────────────────────────────────────────────────
fn main() {
    // 1. Setup ─────────────────────────────────────────────────────────────────
    let a = Fr::from(3u64);
    let b = Fr::from(4u64);
    let c = a * b;
    let circuit = MulCircuit { a: Value::known(a), b: Value::known(b) };
    let public  = vec![c];
    println!("Circuit: a=3, b=4, c=12");

    let k = 6u32;
    println!("Generating SRS (k={})…", k);
    let params: ParamsKZG<Bn256> = ParamsKZG::new(k);

    println!("Generating keys…");
    let vk = keygen_vk(&params, &circuit).expect("keygen_vk");
    let pk = keygen_pk(&params, vk.clone(), &circuit).expect("keygen_pk");

    // 2. Prove ─────────────────────────────────────────────────────────────────
    println!("Creating proof…");
    let mut proof_bytes: Vec<u8> = Vec::new();
    {
        let mut t = Blake2bWrite::<_, G1Affine, Challenge255<_>>::init(&mut proof_bytes);
        create_proof::<KZGCommitmentScheme<Bn256>, ProverSHPLONK<Bn256>, _, _, _, _>(
            &params, &pk,
            &[circuit.clone()],
            &[vec![public.clone()]],
            OsRng,
            &mut t,
        ).expect("create_proof");
        t.finalize();
    }
    println!("Proof size (PSE Blake2b): {} bytes", proof_bytes.len());

    // 3. PSE native verify ────────────────────────────────────────────────────
    println!("PSE native verify…");
    {
        let vparams = params.verifier_params();
        let mut t = Blake2bRead::<_, G1Affine, Challenge255<_>>::init(&proof_bytes[..]);
        let instance = [vec![public.clone()]];
        let ok = verify_proof_multi::<
            KZGCommitmentScheme<Bn256>,
            VerifierSHPLONK<Bn256>,
            _,
            Blake2bRead<_, G1Affine, Challenge255<_>>,
            AccumulatorStrategy<_>,
        >(
            &vparams,
            &vk,
            &instance,
            &mut t,
        );
        assert!(ok, "PSE verify FAILED");
    }
    println!("✓ PSE native verify PASSED");

    // 4. Extract omega ────────────────────────────────────────────────────────
    let omega_le: [u8; 32] = vk.get_domain().get_omega().to_repr().into();
    println!("omega (k={}): {}", k, hex(&omega_le));

    // 5. Build VerifierKey binary ─────────────────────────────────────────────
    // Use G2_ONE (BN254 G2 generator) as a test-mode stand-in for [τ]_2.
    // A production deployment extracts params.s_g2() via proper Fp2 serialization.
    let g2_tau = G2_ONE;

    let fixed_commits: Vec<[u8; 64]> = vk
        .fixed_commitments()
        .iter()
        .map(|pt| g1_to_uncompressed(pt))
        .collect();
    let n_fixed = fixed_commits.len() as u32;

    let mut vk_bin: Vec<u8> = Vec::new();
    vk_bin.extend_from_slice(&VK_MAGIC.to_le_bytes());
    vk_bin.extend_from_slice(&VK_VERSION.to_le_bytes());
    vk_bin.extend_from_slice(&k.to_le_bytes());
    vk_bin.extend_from_slice(&omega_le);
    vk_bin.extend_from_slice(&g2_tau);
    vk_bin.extend_from_slice(&n_fixed.to_le_bytes());
    for c in &fixed_commits { vk_bin.extend_from_slice(c); }
    for _  in 0..n_fixed    { vk_bin.extend_from_slice(&[0u8; 32]); }

    let our_vk = VerifierKey::from_bytes(&vk_bin)
        .expect("VerifierKey::from_bytes failed");
    println!("✓ VerifierKey: k={}, n_fixed={}", our_vk.k, our_vk.fixed_commits.len());

    std::fs::write("test_vk.bin", &vk_bin).unwrap();
    println!("Wrote test_vk.bin ({} bytes)", vk_bin.len());

    // 6. Summary ──────────────────────────────────────────────────────────────
    let spec = ProofSpec {
        n_instance: 1, n_advice: 2, n_lookup: 0,
        n_perm:     1, n_h_chunks: 1,
    };
    println!("\n── Summary ──");
    println!("  PSE proof (Blake2b): {} bytes", proof_bytes.len());
    println!("  On-chain expected:   {} bytes", spec.expected_len());
    println!("\n  ✓ Circuit, proving, PSE verify, VK serialization all working.");
    println!("  Next: Keccak transcript adapter to align on-chain challenges.");
}