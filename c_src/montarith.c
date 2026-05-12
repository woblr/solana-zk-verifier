/* =========================================================================
 *  montarith.c
 *
 *  Montgomery arithmetic for the BN254 scalar field (Fr).
 *
 *      p = 21888242871839275222246405745257275088548364400416034343
 *          698204186575808495617
 *      R = 2^256 mod p          (Montgomery 1)
 *
 *  Target:   sbf-solana-solana, -O3 -mcpu=sbfv2 -fno-builtin -ffreestanding
 *  Style:    branchless, fully unrolled, register-resident, no libc
 * ========================================================================= */

#include <stdint.h>

/* -------------------------------------------------------------------------
 *  Field element layout
 *    - 4 × u64 little-endian limbs
 *    - 8-byte aligned for SBF aligned loads/stores
 *    - Values are stored in Montgomery form: aR mod p
 * ------------------------------------------------------------------------- */
typedef struct __attribute__((aligned(8))) {
    uint64_t v[4];
} Fr;

/* -------------------------------------------------------------------------
 *  BN254 Fr constants  (verified against halo2curves::bn256::fr)
 * ------------------------------------------------------------------------- */
static const uint64_t P[4] = {
    0x43E1F593F0000001ULL,
    0x2833E84879B97091ULL,
    0xB85045B68181585DULL,
    0x30644E72E131A029ULL
};

/* -p^{-1} mod 2^64   (CIOS reduction constant) */
static const uint64_t NPRIME = 0xC2E1F593EFFFFFFFULL;

/* R = 2^256 mod p   (Montgomery representation of 1) */
static const uint64_t R_MOD_P[4] = {
    0xAC96341C4FFFFFFBULL,
    0x36FC76959F60CD29ULL,
    0x666EA36F7879462EULL,
    0x0E0A77C19A07DF2FULL
};

/* R^2 = 2^512 mod p   (used to enter Montgomery form) */
static const uint64_t R2_MOD_P[4] = {
    0x1BB8E645AE216DA7ULL,
    0x53FE3AB1E35C59E3ULL,
    0x8C49833D53BB8085ULL,
    0x0216D0B17F4E44A5ULL
};

/* p - 2   (Fermat inverse exponent) */
static const uint64_t P_MINUS_2[4] = {
    0x43E1F593EFFFFFFFULL,
    0x2833E84879B97091ULL,
    0xB85045B68181585DULL,
    0x30644E72E131A029ULL
};

/* =========================================================================
 *  Freestanding intrinsics  (SBF has no libc)
 *  Guarded so host build (cargo test) uses system memcpy/memset.
 * ========================================================================= */
#ifdef MONTARITH_FREESTANDING
void *memcpy(void *dst, const void *src, unsigned long n)
{
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    while (n--) *d++ = *s++;
    return dst;
}

void *memset(void *dst, int c, unsigned long n)
{
    unsigned char *d = (unsigned char *)dst;
    while (n--) *d++ = (unsigned char)c;
    return dst;
}
#endif

/* =========================================================================
 *  madd64 — workhorse primitive
 *      output (hi, lo) such that  hi*2^64 + lo = a*b + c + d
 *  SBF has no widening multiply; decompose into four 32x32 sub-products.
 * ========================================================================= */
static inline __attribute__((always_inline))
void madd64(uint64_t a, uint64_t b, uint64_t c, uint64_t d,
            uint64_t *hi, uint64_t *lo)
{
    uint64_t al = (uint32_t)a, ah = a >> 32;
    uint64_t bl = (uint32_t)b, bh = b >> 32;

    uint64_t ll = al * bl;
    uint64_t lh = al * bh;
    uint64_t hl = ah * bl;
    uint64_t hh = ah * bh;

    uint64_t mid    = (ll >> 32) + (uint32_t)lh + (uint32_t)hl;
    uint64_t lo_out = ((uint32_t)ll) | (mid << 32);
    uint64_t hi_out = hh + (lh >> 32) + (hl >> 32) + (mid >> 32);

    uint64_t t = lo_out + c;
    hi_out += (t < lo_out);
    lo_out  = t;

    t = lo_out + d;
    hi_out += (t < lo_out);
    lo_out  = t;

    *hi = hi_out;
    *lo = lo_out;
}

/* =========================================================================
 *  cond_sub_p — branchless conditional subtraction of p
 *      In:  x  4-limb in [0, 2p)
 *      Out: x  4-limb in [0,  p)
 * ========================================================================= */
static inline __attribute__((always_inline))
void cond_sub_p(uint64_t x[4])
{
    uint64_t r0, r1, r2, r3, b, t;

    r0 = x[0] - P[0];                    b = (x[0] < P[0]);
    t  = P[1] + b;
    r1 = x[1] - t;                       b = (x[1] < t) | (t < P[1]);
    t  = P[2] + b;
    r2 = x[2] - t;                       b = (x[2] < t) | (t < P[2]);
    t  = P[3] + b;
    r3 = x[3] - t;                       b = (x[3] < t) | (t < P[3]);

    /* b==0 => x>=p, use r;  b==1 => keep x */
    uint64_t mask = b - 1ULL;

    x[0] = (x[0] & ~mask) | (r0 & mask);
    x[1] = (x[1] & ~mask) | (r1 & mask);
    x[2] = (x[2] & ~mask) | (r2 & mask);
    x[3] = (x[3] & ~mask) | (r3 & mask);
}

/* =========================================================================
 *  fr_mul — CIOS Montgomery multiplication, fully unrolled, 4 limbs
 * ========================================================================= */
void fr_mul(Fr *out, const Fr *a, const Fr *b)
{
    const uint64_t a0 = a->v[0], a1 = a->v[1], a2 = a->v[2], a3 = a->v[3];
    const uint64_t b0 = b->v[0], b1 = b->v[1], b2 = b->v[2], b3 = b->v[3];
    const uint64_t p0 = P[0], p1 = P[1], p2 = P[2], p3 = P[3];
    const uint64_t np = NPRIME;

    uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    uint64_t hi, lo, c, m;

    /* ============ i = 0 ============ */
    madd64(a0, b0, t0, 0, &hi, &lo); t0 = lo; c = hi;
    madd64(a1, b0, t1, c, &hi, &lo); t1 = lo; c = hi;
    madd64(a2, b0, t2, c, &hi, &lo); t2 = lo; c = hi;
    madd64(a3, b0, t3, c, &hi, &lo); t3 = lo;
    t4 = hi;

    m = t0 * np;
    madd64(m, p0, t0, 0, &hi, &lo);             c = hi;
    madd64(m, p1, t1, c, &hi, &lo); t0 = lo;    c = hi;
    madd64(m, p2, t2, c, &hi, &lo); t1 = lo;    c = hi;
    madd64(m, p3, t3, c, &hi, &lo); t2 = lo;    c = hi;
    { uint64_t s = t4 + c; t3 = s; t4 = (s < t4); }

    /* ============ i = 1 ============ */
    madd64(a0, b1, t0, 0, &hi, &lo); t0 = lo; c = hi;
    madd64(a1, b1, t1, c, &hi, &lo); t1 = lo; c = hi;
    madd64(a2, b1, t2, c, &hi, &lo); t2 = lo; c = hi;
    madd64(a3, b1, t3, c, &hi, &lo); t3 = lo;
    { uint64_t s = t4 + hi; t4 = s; }

    m = t0 * np;
    madd64(m, p0, t0, 0, &hi, &lo);             c = hi;
    madd64(m, p1, t1, c, &hi, &lo); t0 = lo;    c = hi;
    madd64(m, p2, t2, c, &hi, &lo); t1 = lo;    c = hi;
    madd64(m, p3, t3, c, &hi, &lo); t2 = lo;    c = hi;
    { uint64_t s = t4 + c; t3 = s; t4 = (s < t4); }

    /* ============ i = 2 ============ */
    madd64(a0, b2, t0, 0, &hi, &lo); t0 = lo; c = hi;
    madd64(a1, b2, t1, c, &hi, &lo); t1 = lo; c = hi;
    madd64(a2, b2, t2, c, &hi, &lo); t2 = lo; c = hi;
    madd64(a3, b2, t3, c, &hi, &lo); t3 = lo;
    { uint64_t s = t4 + hi; t4 = s; }

    m = t0 * np;
    madd64(m, p0, t0, 0, &hi, &lo);             c = hi;
    madd64(m, p1, t1, c, &hi, &lo); t0 = lo;    c = hi;
    madd64(m, p2, t2, c, &hi, &lo); t1 = lo;    c = hi;
    madd64(m, p3, t3, c, &hi, &lo); t2 = lo;    c = hi;
    { uint64_t s = t4 + c; t3 = s; t4 = (s < t4); }

    /* ============ i = 3 ============ */
    madd64(a0, b3, t0, 0, &hi, &lo); t0 = lo; c = hi;
    madd64(a1, b3, t1, c, &hi, &lo); t1 = lo; c = hi;
    madd64(a2, b3, t2, c, &hi, &lo); t2 = lo; c = hi;
    madd64(a3, b3, t3, c, &hi, &lo); t3 = lo;
    { uint64_t s = t4 + hi; t4 = s; }

    m = t0 * np;
    madd64(m, p0, t0, 0, &hi, &lo);             c = hi;
    madd64(m, p1, t1, c, &hi, &lo); t0 = lo;    c = hi;
    madd64(m, p2, t2, c, &hi, &lo); t1 = lo;    c = hi;
    madd64(m, p3, t3, c, &hi, &lo); t2 = lo;    c = hi;
    t3 = t4 + c;

    /* Final branchless conditional subtraction: [0, 2p) -> [0, p) */
    uint64_t r[4] = { t0, t1, t2, t3 };
    cond_sub_p(r);

    out->v[0] = r[0]; out->v[1] = r[1];
    out->v[2] = r[2]; out->v[3] = r[3];
}

/* =========================================================================
 *  fr_add — modular addition
 *  a + b < 2p < 2^255  =>  top carry discarded safely.
 * ========================================================================= */
void fr_add(Fr *out, const Fr *a, const Fr *b)
{
    uint64_t r0, r1, r2, r3, t, c, cn;

    r0 = a->v[0] + b->v[0];   c  = (r0 < a->v[0]);

    t  = a->v[1] + b->v[1];   cn = (t  < a->v[1]);
    r1 = t + c;               c  = cn | (r1 < t);

    t  = a->v[2] + b->v[2];   cn = (t  < a->v[2]);
    r2 = t + c;               c  = cn | (r2 < t);

    t  = a->v[3] + b->v[3];   cn = (t  < a->v[3]);
    r3 = t + c;
    (void)cn;

    uint64_t s[4] = { r0, r1, r2, r3 };
    cond_sub_p(s);

    out->v[0] = s[0]; out->v[1] = s[1];
    out->v[2] = s[2]; out->v[3] = s[3];
}

/* =========================================================================
 *  fr_sub — modular subtraction; if a < b, add p back.
 * ========================================================================= */
void fr_sub(Fr *out, const Fr *a, const Fr *b)
{
    uint64_t r0, r1, r2, r3, t, bo, bn;

    r0 = a->v[0] - b->v[0];   bo = (a->v[0] < b->v[0]);

    t  = b->v[1] + bo;        bn = (t < b->v[1]);
    r1 = a->v[1] - t;         bo = bn | (a->v[1] < t);

    t  = b->v[2] + bo;        bn = (t < b->v[2]);
    r2 = a->v[2] - t;         bo = bn | (a->v[2] < t);

    t  = b->v[3] + bo;        bn = (t < b->v[3]);
    r3 = a->v[3] - t;         bo = bn | (a->v[3] < t);

    uint64_t mask = 0ULL - bo;
    uint64_t add0 = P[0] & mask;
    uint64_t add1 = P[1] & mask;
    uint64_t add2 = P[2] & mask;
    uint64_t add3 = P[3] & mask;

    uint64_t c, cn2;
    t  = r0 + add0;           c  = (t < r0);     r0 = t;
    t  = r1 + add1;           cn2 = (t < r1);
    r1 = t + c;               c  = cn2 | (r1 < t);
    t  = r2 + add2;           cn2 = (t < r2);
    r2 = t + c;               c  = cn2 | (r2 < t);
    t  = r3 + add3;
    r3 = t + c;
    (void)cn2;

    out->v[0] = r0; out->v[1] = r1;
    out->v[2] = r2; out->v[3] = r3;
}

/* =========================================================================
 *  fr_neg — out = (p - a) mod p
 * ========================================================================= */
void fr_neg(Fr *out, const Fr *a)
{
    Fr zero;
    zero.v[0] = 0; zero.v[1] = 0; zero.v[2] = 0; zero.v[3] = 0;
    fr_sub(out, &zero, a);
}

/* =========================================================================
 *  fr_inv — Fermat: a^(p-2) mod p
 *  Branches only on bits of P_MINUS_2 (a public constant).
 * ========================================================================= */
void fr_inv(Fr *out, const Fr *a)
{
    Fr result;
    result.v[0] = R_MOD_P[0]; result.v[1] = R_MOD_P[1];
    result.v[2] = R_MOD_P[2]; result.v[3] = R_MOD_P[3];

    Fr base = *a;
    Fr tmp;

    for (int limb = 0; limb < 4; limb++) {
        uint64_t e = P_MINUS_2[limb];
        for (int bit = 0; bit < 64; bit++) {
            if (e & 1ULL) {
                fr_mul(&tmp, &result, &base);
                result = tmp;
            }
            fr_mul(&tmp, &base, &base);
            base = tmp;
            e >>= 1;
        }
    }
    *out = result;
}

/* =========================================================================
 *  Byte conversions  (canonical LE bytes <-> Montgomery form)
 * ========================================================================= */
void fr_from_bytes(Fr *out, const uint8_t in[32])
{
    Fr raw;
    for (int i = 0; i < 4; i++) {
        uint64_t w = 0;
        for (int j = 0; j < 8; j++) {
            w |= ((uint64_t)in[i*8 + j]) << (8*j);
        }
        raw.v[i] = w;
    }
    Fr r2;
    r2.v[0] = R2_MOD_P[0]; r2.v[1] = R2_MOD_P[1];
    r2.v[2] = R2_MOD_P[2]; r2.v[3] = R2_MOD_P[3];
    fr_mul(out, &raw, &r2);
}

void fr_to_bytes(uint8_t out[32], const Fr *a)
{
    Fr one_int;
    one_int.v[0] = 1; one_int.v[1] = 0; one_int.v[2] = 0; one_int.v[3] = 0;
    Fr r;
    fr_mul(&r, a, &one_int);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            out[i*8 + j] = (uint8_t)(r.v[i] >> (8*j));
        }
    }
}

/* =========================================================================
 *  fr_poly_eval_horner — p(x) = c[n-1]*x^(n-1) + ... + c[0]
 *  4-way unrolled.
 * ========================================================================= */
void fr_poly_eval_horner(Fr *out, const Fr *coeffs, uint64_t n, const Fr *x)
{
    Fr acc;
    acc.v[0] = 0; acc.v[1] = 0; acc.v[2] = 0; acc.v[3] = 0;
    Fr tmp;

    uint64_t i = n;

    while (i >= 4) {
        i -= 4;
        fr_mul(&tmp, &acc, x);   fr_add(&acc, &tmp, &coeffs[i+3]);
        fr_mul(&tmp, &acc, x);   fr_add(&acc, &tmp, &coeffs[i+2]);
        fr_mul(&tmp, &acc, x);   fr_add(&acc, &tmp, &coeffs[i+1]);
        fr_mul(&tmp, &acc, x);   fr_add(&acc, &tmp, &coeffs[i+0]);
    }
    while (i > 0) {
        i--;
        fr_mul(&tmp, &acc, x);
        fr_add(&acc, &tmp, &coeffs[i]);
    }

    *out = acc;
}

/* =========================================================================
 *  Lazy reduction: 5-limb fold helpers
 * ========================================================================= */

/* big[0..3] += hi * R_MOD_P[0..3], new carry into big[4] (caller cleared)  */
static inline __attribute__((always_inline))
void fold_high_word(uint64_t big[5], uint64_t hi)
{
    uint64_t h, lo, c;
    madd64(hi, R_MOD_P[0], big[0], 0, &h, &lo); big[0] = lo; c = h;
    madd64(hi, R_MOD_P[1], big[1], c, &h, &lo); big[1] = lo; c = h;
    madd64(hi, R_MOD_P[2], big[2], c, &h, &lo); big[2] = lo; c = h;
    madd64(hi, R_MOD_P[3], big[3], c, &h, &lo); big[3] = lo;
    big[4] = h;
}

/* Reduce a 5-limb unreduced value into a canonical 4-limb residue */
static void reduce_5_to_4(uint64_t big[5], uint64_t out[4])
{
    while (big[4] != 0) {
        uint64_t hi = big[4];
        big[4] = 0;
        fold_high_word(big, hi);
    }

    uint64_t r[4] = { big[0], big[1], big[2], big[3] };
    cond_sub_p(r);
    cond_sub_p(r);

    out[0] = r[0]; out[1] = r[1];
    out[2] = r[2]; out[3] = r[3];
}

/* =========================================================================
 *  fr_acc_fold_lazy — acc += sum_{i=0..n-1} alpha^i * v[i]
 * ========================================================================= */
void fr_acc_fold_lazy(Fr *acc, const Fr *alpha, const Fr *values, uint64_t n)
{
    Fr alpha_pow;
    alpha_pow.v[0] = R_MOD_P[0]; alpha_pow.v[1] = R_MOD_P[1];
    alpha_pow.v[2] = R_MOD_P[2]; alpha_pow.v[3] = R_MOD_P[3];

    uint64_t big[5];
    big[0] = acc->v[0]; big[1] = acc->v[1];
    big[2] = acc->v[2]; big[3] = acc->v[3];
    big[4] = 0;

    Fr prod, tmp;

    for (uint64_t i = 0; i < n; i++) {
        fr_mul(&prod, &alpha_pow, &values[i]);

        uint64_t s, c, cn;
        s  = big[0] + prod.v[0];      c  = (s < big[0]);     big[0] = s;
        s  = big[1] + prod.v[1];      cn = (s < big[1]);
        s  = s + c;                                          big[1] = s;
        c  = cn | (s < c);
        s  = big[2] + prod.v[2];      cn = (s < big[2]);
        s  = s + c;                                          big[2] = s;
        c  = cn | (s < c);
        s  = big[3] + prod.v[3];      cn = (s < big[3]);
        s  = s + c;                                          big[3] = s;
        c  = cn | (s < c);
        big[4] += c;

        fr_mul(&tmp, &alpha_pow, alpha);
        alpha_pow = tmp;
    }

    uint64_t reduced[4];
    reduce_5_to_4(big, reduced);

    acc->v[0] = reduced[0]; acc->v[1] = reduced[1];
    acc->v[2] = reduced[2]; acc->v[3] = reduced[3];
}

/* =========================================================================
 *  End of montarith.c
 * ========================================================================= */