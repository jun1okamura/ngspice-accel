/*
 * b4v5_neon_shim.h
 *
 * Exact IEEE-754 ARM64 NEON (float64x2_t x 4 = 8 FP64 lanes) implementation of
 * the 24 AVX-512F intrinsics used by src/b4v5_simd8.cpp (BSIM4v5 8-wide SoA engine).
 *
 * Enables full 8-lane unrolled SIMD execution across Apple Silicon's wide FP64
 * NEON execution units with ZERO edits to the BSIM4.5 physics equations.
 */
#ifndef B4V5_NEON_SHIM_H
#define B4V5_NEON_SHIM_H

#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstring>

typedef uint8_t __mmask8;

struct __m512d {
    float64x2_t v[4];
};

/* Comparison & rounding constants matching Intel AVX-512F semantics */
#ifndef _CMP_EQ_OQ
#define _CMP_EQ_OQ  0x00
#define _CMP_LT_OQ  0x01
#define _CMP_LE_OQ  0x02
#define _CMP_NEQ_OQ 0x0c
#define _CMP_GE_OQ  0x0d
#define _CMP_GT_OQ  0x0e
#endif

#ifndef _MM_FROUND_TO_NEAREST_INT
#define _MM_FROUND_TO_NEAREST_INT 0x00
#define _MM_FROUND_NO_EXC         0x08
#endif

#ifndef _MM_MANT_NORM_1_2
#define _MM_MANT_NORM_1_2  1
#define _MM_MANT_SIGN_zero 1
#endif

static inline __m512d _mm512_setzero_pd(void) {
    __m512d r;
    float64x2_t z = vdupq_n_f64(0.0);
    r.v[0] = z; r.v[1] = z; r.v[2] = z; r.v[3] = z;
    return r;
}

static inline __m512d _mm512_set1_pd(double a) {
    __m512d r;
    float64x2_t s = vdupq_n_f64(a);
    r.v[0] = s; r.v[1] = s; r.v[2] = s; r.v[3] = s;
    return r;
}

static inline __m512d _mm512_loadu_pd(const double *p) {
    __m512d r;
    r.v[0] = vld1q_f64(p);
    r.v[1] = vld1q_f64(p + 2);
    r.v[2] = vld1q_f64(p + 4);
    r.v[3] = vld1q_f64(p + 6);
    return r;
}

static inline __m512d _mm512_load_pd(const double *p) {
    return _mm512_loadu_pd(p);
}

static inline void _mm512_storeu_pd(double *p, __m512d a) {
    vst1q_f64(p,     a.v[0]);
    vst1q_f64(p + 2, a.v[1]);
    vst1q_f64(p + 4, a.v[2]);
    vst1q_f64(p + 6, a.v[3]);
}

static inline void _mm512_store_pd(double *p, __m512d a) {
    _mm512_storeu_pd(p, a);
}

static inline __m512d _mm512_add_pd(__m512d a, __m512d b) {
    __m512d r;
    r.v[0] = vaddq_f64(a.v[0], b.v[0]);
    r.v[1] = vaddq_f64(a.v[1], b.v[1]);
    r.v[2] = vaddq_f64(a.v[2], b.v[2]);
    r.v[3] = vaddq_f64(a.v[3], b.v[3]);
    return r;
}

static inline __m512d _mm512_sub_pd(__m512d a, __m512d b) {
    __m512d r;
    r.v[0] = vsubq_f64(a.v[0], b.v[0]);
    r.v[1] = vsubq_f64(a.v[1], b.v[1]);
    r.v[2] = vsubq_f64(a.v[2], b.v[2]);
    r.v[3] = vsubq_f64(a.v[3], b.v[3]);
    return r;
}

static inline __m512d _mm512_mul_pd(__m512d a, __m512d b) {
    __m512d r;
    r.v[0] = vmulq_f64(a.v[0], b.v[0]);
    r.v[1] = vmulq_f64(a.v[1], b.v[1]);
    r.v[2] = vmulq_f64(a.v[2], b.v[2]);
    r.v[3] = vmulq_f64(a.v[3], b.v[3]);
    return r;
}

static inline __m512d _mm512_div_pd(__m512d a, __m512d b) {
    __m512d r;
    r.v[0] = vdivq_f64(a.v[0], b.v[0]);
    r.v[1] = vdivq_f64(a.v[1], b.v[1]);
    r.v[2] = vdivq_f64(a.v[2], b.v[2]);
    r.v[3] = vdivq_f64(a.v[3], b.v[3]);
    return r;
}

static inline __m512d _mm512_sqrt_pd(__m512d a) {
    __m512d r;
    r.v[0] = vsqrtq_f64(a.v[0]);
    r.v[1] = vsqrtq_f64(a.v[1]);
    r.v[2] = vsqrtq_f64(a.v[2]);
    r.v[3] = vsqrtq_f64(a.v[3]);
    return r;
}

static inline __m512d _mm512_abs_pd(__m512d a) {
    __m512d r;
    r.v[0] = vabsq_f64(a.v[0]);
    r.v[1] = vabsq_f64(a.v[1]);
    r.v[2] = vabsq_f64(a.v[2]);
    r.v[3] = vabsq_f64(a.v[3]);
    return r;
}

static inline __m512d _mm512_min_pd(__m512d a, __m512d b) {
    __m512d r;
    r.v[0] = vminq_f64(a.v[0], b.v[0]);
    r.v[1] = vminq_f64(a.v[1], b.v[1]);
    r.v[2] = vminq_f64(a.v[2], b.v[2]);
    r.v[3] = vminq_f64(a.v[3], b.v[3]);
    return r;
}

static inline __m512d _mm512_max_pd(__m512d a, __m512d b) {
    __m512d r;
    r.v[0] = vmaxq_f64(a.v[0], b.v[0]);
    r.v[1] = vmaxq_f64(a.v[1], b.v[1]);
    r.v[2] = vmaxq_f64(a.v[2], b.v[2]);
    r.v[3] = vmaxq_f64(a.v[3], b.v[3]);
    return r;
}

/* Intel fmadd(a, b, c) = a*b + c  ==  NEON vfmaq_f64(c, a, b) */
static inline __m512d _mm512_fmadd_pd(__m512d a, __m512d b, __m512d c) {
    __m512d r;
    r.v[0] = vfmaq_f64(c.v[0], a.v[0], b.v[0]);
    r.v[1] = vfmaq_f64(c.v[1], a.v[1], b.v[1]);
    r.v[2] = vfmaq_f64(c.v[2], a.v[2], b.v[2]);
    r.v[3] = vfmaq_f64(c.v[3], a.v[3], b.v[3]);
    return r;
}

/* Intel fnmadd(a, b, c) = c - a*b  ==  NEON vfmsq_f64(c, a, b) */
static inline __m512d _mm512_fnmadd_pd(__m512d a, __m512d b, __m512d c) {
    __m512d r;
    r.v[0] = vfmsq_f64(c.v[0], a.v[0], b.v[0]);
    r.v[1] = vfmsq_f64(c.v[1], a.v[1], b.v[1]);
    r.v[2] = vfmsq_f64(c.v[2], a.v[2], b.v[2]);
    r.v[3] = vfmsq_f64(c.v[3], a.v[3], b.v[3]);
    return r;
}

static inline uint64x2_t _b4v5_neon_cmp_pair(float64x2_t a, float64x2_t b, int imm) {
    switch (imm) {
        case _CMP_EQ_OQ:  return vceqq_f64(a, b);
        case _CMP_LT_OQ:  return vcltq_f64(a, b);
        case _CMP_LE_OQ:  return vcleq_f64(a, b);
        case _CMP_GT_OQ:  return vcgtq_f64(a, b);
        case _CMP_GE_OQ:  return vcgeq_f64(a, b);
        case _CMP_NEQ_OQ: {
            /* Ordered non-equal: (a != b) && !isnan(a) && !isnan(b) */
            uint64x2_t ord = vandq_u64(vceqq_f64(a, a), vceqq_f64(b, b));
            return vandq_u64(ord, vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(a, b)))));
        }
        default:          return vdupq_n_u64(0);
    }
}

static inline __mmask8 _mm512_cmp_pd_mask(__m512d a, __m512d b, const int imm) {
    __mmask8 m = 0;
    for (int i = 0; i < 4; ++i) {
        uint64x2_t c;
        if (imm == _CMP_NEQ_OQ) {
            uint64x2_t ord = vandq_u64(vceqq_f64(a.v[i], a.v[i]), vceqq_f64(b.v[i], b.v[i]));
            uint64x2_t neq = vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(a.v[i], b.v[i]))));
            c = vandq_u64(ord, neq);
        } else {
            c = _b4v5_neon_cmp_pair(a.v[i], b.v[i], imm);
        }
        if (vgetq_lane_u64(c, 0)) m |= (__mmask8) (1u << (2 * i));
        if (vgetq_lane_u64(c, 1)) m |= (__mmask8) (1u << (2 * i + 1));
    }
    return m;
}

static inline uint64x2_t _b4v5_neon_mask2(__mmask8 k, int i) {
    uint64_t m0 = (k & (1u << (2 * i)))     ? ~0ULL : 0ULL;
    uint64_t m1 = (k & (1u << (2 * i + 1))) ? ~0ULL : 0ULL;
    uint64_t arr[2] = { m0, m1 };
    return vld1q_u64(arr);
}

static inline __m512d _mm512_mask_blend_pd(__mmask8 k, __m512d a, __m512d b) {
    __m512d r;
    for (int i = 0; i < 4; ++i) {
        r.v[i] = vbslq_f64(_b4v5_neon_mask2(k, i), b.v[i], a.v[i]);
    }
    return r;
}

static inline __m512d _mm512_mask_add_pd(__m512d src, __mmask8 k, __m512d a, __m512d b) {
    return _mm512_mask_blend_pd(k, src, _mm512_add_pd(a, b));
}

static inline __m512d _mm512_mask_mul_pd(__m512d src, __mmask8 k, __m512d a, __m512d b) {
    return _mm512_mask_blend_pd(k, src, _mm512_mul_pd(a, b));
}

static inline __m512d _mm512_roundscale_pd(__m512d a, const int imm) {
    (void) imm; /* b4v5_simd8 uses only _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC */
    __m512d r;
    r.v[0] = vrndnq_f64(a.v[0]);
    r.v[1] = vrndnq_f64(a.v[1]);
    r.v[2] = vrndnq_f64(a.v[2]);
    r.v[3] = vrndnq_f64(a.v[3]);
    return r;
}

/* Extract unbiased IEEE-754 exponent (finite positive x assumed in avx512_log_pd) */
static inline __m512d _mm512_getexp_pd(__m512d x) {
    const uint64x2_t exp_mask = vdupq_n_u64(0x7ff0000000000000ULL);
    const int64x2_t  bias     = vdupq_n_s64(1023);
    __m512d r;
    for (int i = 0; i < 4; ++i) {
        uint64x2_t u = vreinterpretq_u64_f64(x.v[i]);
        int64x2_t e = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(vandq_u64(u, exp_mask), 52)), bias);
        r.v[i] = vcvtq_f64_s64(e);
    }
    return r;
}

/* Extract normalized mantissa in [1.0, 2.0) with positive sign */
static inline __m512d _mm512_getmant_pd(__m512d x, const int norm, const int sign) {
    (void) norm; (void) sign; /* b4v5_simd8 uses _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero */
    const uint64x2_t mant_mask = vdupq_n_u64(0x000fffffffffffffULL);
    const uint64x2_t exp_one   = vdupq_n_u64(0x3ff0000000000000ULL);
    __m512d r;
    for (int i = 0; i < 4; ++i) {
        uint64x2_t u = vreinterpretq_u64_f64(x.v[i]);
        r.v[i] = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(u, mant_mask), exp_one));
    }
    return r;
}

/* Scale p by 2^floor(k): exact IEEE-754 branch-free exponent shift with clamp */
static inline __m512d _mm512_scalef_pd(__m512d p, __m512d k) {
    __m512d r;
    const float64x2_t lo_f = vdupq_n_f64(-1022.0);
    const float64x2_t hi_f = vdupq_n_f64(1023.0);
    const int64x2_t   bias = vdupq_n_s64(1023);
    for (int i = 0; i < 4; ++i) {
        float64x2_t kc = vmaxq_f64(lo_f, vminq_f64(hi_f, vrndmq_f64(k.v[i])));
        int64x2_t ki = vcvtq_s64_f64(kc);
        uint64x2_t bits = vshlq_n_u64(vreinterpretq_u64_s64(vaddq_s64(ki, bias)), 52);
        r.v[i] = vmulq_f64(p.v[i], vreinterpretq_f64_u64(bits));
    }
    return r;
}

#endif /* B4V5_NEON_SHIM_H */
