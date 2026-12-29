/*
 * accelerate_klu_hook.h  (Phase 2: Woodbury L2-W + Stale-LU Right-GMRES L2-K + SP+NOISE Fix)
 *
 * macOS Apple Accelerate SparseFactorizationLU (FP64 real + Complex_Double)
 * drop-in backend for ngspice-47's KLU wrapper (`src/maths/KLU/klusmp.c`).
 *
 * Features:
 *   - Native IEEE-754 FP64 direct sparse LU (`LU-Unpivoted -> LU-SPP -> LU-TPP` auto-latch)
 *   - MT-METIS parallel Nested Dissection (macOS 26.0+) / METIS / AMD ordering
 *   - Tier L2-W: Exact cached partial-row Sherman-Morrison-Woodbury with Multi-RHS basis bank
 *     (zero-refactor hits ~1 ms on N=35k; equilibrated GEPP + 1-step FP64 IR on M)
 *   - Tier L2-K: Exact matrix-free stale-LU Right-GMRES (CGS2) with adaptive R_est gating
 *     (skips full-rank delta-ag0 refactors when A_fac preconditions A_cur well)
 *   - Complex Double (.ac / .noise / .sp / .sp+NOISE) using DenseVector_Complex_Double loop
 *     for adjoint SparseGetTranspose() (works around macOS Accelerate multi-RHS transpose bug!)
 *
 * Environment variables (also respects NGSPICE_CUDSS* aliases):
 *   NGSPICE_ACCEL / NGSPICE_CUDSS          : 1=Accelerate LU (default), 0=stock KLU
 *   NGSPICE_ACCEL_MIN_N / ..._MIN_N        : min matrix dim N (default: 3000)
 *   NGSPICE_ACCEL_MIN_FILL                 : min sym factorSize_Double/8/nnz (default: 6.0; 0=off)
 *   NGSPICE_ACCEL_PIVOT                    : unpiv (default, auto-latch) | spp | tpp
 *   NGSPICE_ACCEL_ORDER                    : mtmetis (default, macOS 26+) | metis | amd | default
 *   NGSPICE_ACCEL_WOODBURY                 : 1=enable exact L2-W (default), 0=disable
 *   NGSPICE_ACCEL_WOODBURY_RCAP            : max cached rows (default: 64)
 *   NGSPICE_ACCEL_WOODBURY_KMAX            : max new rows per Multi-RHS expand (default: auto)
 *   NGSPICE_ACCEL_GMRES                    : 1=enable stale-LU Right-GMRES (default), 0=disable
 *   NGSPICE_ACCEL_GMRES_MAX                : max Krylov dim m (default: auto 2..4 from R_est)
 *   NGSPICE_ACCEL_GMRES_RTOL               : relative residual target (default: 1e-8)
 *   NGSPICE_ACCEL_VERBOSE / ..._VERBOSE    : 1=print init/stats (default), 0=quiet
 *   NGSPICE_ACCEL_AC / NGSPICE_CUDSS_AC    : 1=Accelerate complex .ac/.noise/.sp (default), 0=KLU
 */
#ifndef NGSPICE_ACCELERATE_KLU_HOOK_H
#define NGSPICE_ACCELERATE_KLU_HOOK_H

#ifdef NGSPICE_CUDSS

#include <Accelerate/Accelerate.h>
#ifdef I
#undef I
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ngspice/sperror.h"

#define ACCEL_W_MAX_RCAP 64
#define ACCEL_G_MAX_M    6

static inline SparseFactorization_t accel_pivot_enum(int lvl)
{
    if (lvl <= 0) return SparseFactorizationLUUnpivoted;
    if (lvl == 1) return SparseFactorizationLUSPP;
    return SparseFactorizationLUTPP;
}

static inline const char *accel_pivot_name(int lvl)
{
    if (lvl <= 0) return "LU-Unpivoted";
    if (lvl == 1) return "LU-SPP";
    return "LU-TPP";
}

static inline const char *accel_order_name(SparseOrder_t ord)
{
    if (ord == SparseOrderAMD)     return "AMD";
    if (ord == SparseOrderCOLAMD)  return "COLAMD";
    if (ord == SparseOrderMetis)   return "METIS";
#if defined(__MAC_26_0)
    if (ord == SparseOrderMTMetis) return "MT-METIS";
#endif
    return "Default";
}

typedef struct AccelDeltaEntry {
    int slot;
    int col;
    double da;
} AccelDeltaEntry;

typedef struct AccelKluCtx {
    int enabled;
    int verbose;
    int n;
    int nz;
    int pivot_lvl;         /* 0=Unpiv, 1=SPP, 2=TPP (auto-latches upward on singular/non-finite) */
    int pivot_max_auto;
    SparseOrder_t ord_alg;

    long *ap_long;         /* (n + 1) CSC columnStarts converted once from int32 KLUmatrixAp */
    double *b_work;        /* (n) scratch RHS */
    double *ax_fac;        /* (nz) snapshot of A at last real factor/refactor */
    int fac_ax_valid;      /* 1 once ax_fac matches current ctx->fac */

    int has_sym;
    int has_fac;
    SparseOpaqueSymbolicFactorization sym;
    SparseOpaqueFactorization_Double fac;

    /* Tier L2-W: Exact Cached Partial-Row Sherman-Morrison-Woodbury */
    int w_en;
    int w_rcap;
    int w_kmax_user;
    int w_r_bank;          /* number of cached columns currently in Y */
    int w_max_bank;
    int w_pending;         /* 0=normal solve, 1=woodbury solve, 2=exact zero-delta reuse, 3=gmres pending */
    int w_streak;          /* consecutive L2-W / Chord skips since last real refactor */
    int w_max_streak;
    double w_jfloor;       /* Chord-Woodbury threshold in Siemens (0.0 = exact in conservative) */
    double w_jtol;         /* relative conductance drift threshold (moderate) */
    double w_piv_tol_saved;
    int *w_row_slot;       /* (n) matrix row -> slot [0..r_bank-1] or -1 */
    int *w_bank_rows;      /* (r_cap) slot -> matrix row */
    double *w_Y;           /* (n * r_cap) col-major A_fac^{-1} e_{row} */
    double *w_x1;          /* (n) scratch A_fac^{-1} b */
    double *w_Enew;        /* (n * w_kmax_cap) scratch Multi-RHS E_new */
    double *w_Ynew;        /* (n * w_kmax_cap) scratch Multi-RHS Y_new */
    AccelDeltaEntry *w_deltas;
    int w_deltas_len;
    int w_deltas_cap;
    AccelDeltaEntry *w_skip;   /* skipped sub-jfloor entries (slot holds raw row index) for KCL gate */
    int w_skip_len;
    int w_skip_cap;
    double *w_x_prev;          /* (n) previous solution vector for step-weighted KCL residual gate */
    double *w_r_skip;          /* (n) scratch skipped-current accumulator */
    int w_has_x_prev;
    double w_kcl_tol;          /* max allowed skipped-entry KCL current |da * dV| [A] */
    int64_t n_w_kcl_hit;

    /* Tier L2-K: Matrix-Free Stale-LU Right-GMRES (CGS2) */
    int g_en;
    int g_m_user;
    double g_rtol;
    double *g_V;           /* (n * (ACCEL_G_MAX_M + 1)) Arnoldi basis */
    double *g_Z;           /* (n * ACCEL_G_MAX_M) preconditioned basis A_fac^{-1} V_j */
    double *g_w;           /* (n) scratch */
    double *g_r0;          /* (n) scratch */

    /* Stats & online R_est calibration */
    int64_t n_analysis;
    int64_t n_factor;
    int64_t n_refactor;
    int64_t n_solve;
    int64_t n_latches;
    int64_t n_singular;
    double  t_sym_ms;
    double  t_fac_ms;
    double  t_refac_ms;
    double  t_solve_ms;
    double  t_w_ms;
    double  t_g_ms;

    int64_t n_w_exact_skip;
    int64_t n_w_cached;
    int64_t n_w_mrhs;
    int64_t n_w_fallback;
    int64_t n_w_rows_added;
    int64_t n_g_calls;
    int64_t n_g_ok;
    int64_t n_g_solves;
    int64_t n_g_fallback;
} AccelKluCtx;

static inline double accel_now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

static inline int accel_env_int2(const char *primary, const char *fallback, int def_val)
{
    const char *v = getenv(primary);
    if (!v || !*v) v = fallback ? getenv(fallback) : NULL;
    if (!v || !*v) return def_val;
    return atoi(v);
}

static inline double accel_env_double2(const char *primary, const char *fallback, double def_val)
{
    const char *v = getenv(primary);
    if (!v || !*v) v = fallback ? getenv(fallback) : NULL;
    if (!v || !*v) return def_val;
    return atof(v);
}

static inline int accel_is_enabled(void)
{
    return accel_env_int2("NGSPICE_ACCEL", "NGSPICE_CUDSS", 1) != 0;
}

static inline int accel_min_n(void)
{
    const char *v = getenv("NGSPICE_ACCEL_MIN_N");
    if (v && *v) return atoi(v);
    v = getenv("NGSPICE_CUDSS_MIN_N");
    if (v && *v) return atoi(v);
    return 3000;
}

static inline double accel_min_fill(void)
{
    return accel_env_double2("NGSPICE_ACCEL_MIN_FILL", NULL, 6.0);
}

static inline int accel_initial_pivot_lvl(void)
{
    const char *v = getenv("NGSPICE_ACCEL_PIVOT");
    if (v && *v) {
        if (strcmp(v, "tpp") == 0 || strcmp(v, "TPP") == 0 || strcmp(v, "2") == 0) return 2;
        if (strcmp(v, "spp") == 0 || strcmp(v, "SPP") == 0 || strcmp(v, "1") == 0) return 1;
        return 0;
    }
    const char *pt = getenv("NGSPICE_CUDSS_PIVOT_TYPE");
    if (pt && *pt && atoi(pt) == 0) return 2;
    return 0;
}

static inline SparseOrder_t accel_pick_order(int n)
{
    const char *v = getenv("NGSPICE_ACCEL_ORDER");
    if (v && *v) {
        if (strcmp(v, "amd") == 0 || strcmp(v, "AMD") == 0)     return SparseOrderAMD;
        if (strcmp(v, "metis") == 0 || strcmp(v, "METIS") == 0) return SparseOrderMetis;
        if (strcmp(v, "default") == 0)                          return SparseOrderDefault;
        if (strcmp(v, "colamd") == 0 || strcmp(v, "COLAMD") == 0) {
            fprintf(stderr, "[ngspice-Accelerate] Note: COLAMD is unsupported for LU; using MT-METIS/METIS.\n");
        }
#if defined(__MAC_26_0)
        if (strcmp(v, "mtmetis") == 0 || strcmp(v, "MTMETIS") == 0) return SparseOrderMTMetis;
#endif
    }
    if (n < 500) return SparseOrderAMD;
#if defined(__MAC_26_0)
    if (__builtin_available(macOS 26.0, *)) {
        return SparseOrderMTMetis;
    }
#endif
    return SparseOrderMetis;
}

static inline int accel_check_runtime_avail(void)
{
    if (__builtin_available(macOS 15.5, *)) {
        return 1;
    }
    return 0;
}

static inline double accel_est_ratio(const AccelKluCtx *ctx)
{
    if (ctx->n_refactor < 2 || ctx->n_solve < 2) {
        return (ctx->n >= 25000) ? 7.5 : ((ctx->n >= 10000) ? 4.5 : 2.5);
    }
    double avg_r = ctx->t_refac_ms / (double) ctx->n_refactor;
    double avg_s = ctx->t_solve_ms / (double) ctx->n_solve;
    return (avg_s > 1e-6) ? (avg_r / avg_s) : 1.0;
}

static inline int accel_w_kmax(const AccelKluCtx *ctx)
{
    if (ctx->w_kmax_user > 0) return ctx->w_kmax_user;
    double r = accel_est_ratio(ctx);
    if (r >= 7.0) return 14;
    if (r >= 4.5) return 8;
    if (r >= 3.0) return 4;
    return 2;
}

static inline int accel_g_mmax(const AccelKluCtx *ctx)
{
    if (ctx->g_m_user > 0) {
        return (ctx->g_m_user > ACCEL_G_MAX_M) ? ACCEL_G_MAX_M : ctx->g_m_user;
    }
    double r = accel_est_ratio(ctx);
    if (r >= 7.0) return 4;
    if (r >= 5.5) return 3;
    return 0;
}

static void accel_w_reset_bank(AccelKluCtx *ctx)
{
    if (ctx->w_row_slot && ctx->w_bank_rows) {
        for (int s = 0; s < ctx->w_r_bank; ++s) {
            int row = ctx->w_bank_rows[s];
            if (row >= 0 && row < ctx->n) ctx->w_row_slot[row] = -1;
        }
    }
    ctx->w_r_bank = 0;
    ctx->w_pending = 0;
    ctx->w_streak = 0;
    ctx->w_deltas_len = 0;
}

static void accel_free_fac(AccelKluCtx *ctx)
{
    if (ctx->has_fac) {
        SparseCleanup(ctx->fac);
        ctx->has_fac = 0;
    }
    ctx->fac_ax_valid = 0;
    accel_w_reset_bank(ctx);
}

static void accel_free_sym(AccelKluCtx *ctx)
{
    accel_free_fac(ctx);
    if (ctx->has_sym) {
        SparseCleanup(ctx->sym);
        ctx->has_sym = 0;
    }
}

static void cudss_klu_destroy(KLUmatrix *km)
{
    if (!km || !km->CUDSSctx)
        return;
    AccelKluCtx *ctx = (AccelKluCtx *) km->CUDSSctx;

    if (ctx->verbose && (ctx->n_factor > 0 || ctx->n_refactor > 0 || ctx->n_solve > 0 ||
                         ctx->n_w_cached > 0 || ctx->n_w_mrhs > 0 || ctx->n_g_ok > 0)) {
        double avg_r = ctx->n_refactor > 0 ? ctx->t_refac_ms / (double) ctx->n_refactor : 0.0;
        double avg_s = ctx->n_solve > 0 ? ctx->t_solve_ms / (double) ctx->n_solve : 0.0;
        fprintf(stderr,
                "[ngspice-Accelerate] Destroy: N=%d, nnz=%d, pivot=%s, order=%s | "
                "sym=%lld (%.1fms), fac=%lld (%.1fms), refac=%lld (%.1fms, avg=%.2fms), "
                "solve=%lld (%.1fms, avg=%.2fms), R_est=%.2fx, latches=%lld, singular=%lld\n",
                ctx->n, ctx->nz, accel_pivot_name(ctx->pivot_lvl), accel_order_name(ctx->ord_alg),
                (long long) ctx->n_analysis, ctx->t_sym_ms,
                (long long) ctx->n_factor, ctx->t_fac_ms,
                (long long) ctx->n_refactor, ctx->t_refac_ms, avg_r,
                (long long) ctx->n_solve, ctx->t_solve_ms, avg_s,
                accel_est_ratio(ctx), (long long) ctx->n_latches, (long long) ctx->n_singular);
        if (ctx->w_en) {
            fprintf(stderr,
                    "[ngspice-Accelerate L2-W] skip0=%lld, cached=%lld, mrhs=%lld, kcl_hit=%lld, fallback=%lld | "
                    "rows_added=%lld (max_bank=%d) | t=%.1fms\n",
                    (long long) ctx->n_w_exact_skip, (long long) ctx->n_w_cached,
                    (long long) ctx->n_w_mrhs, (long long) ctx->n_w_kcl_hit,
                    (long long) ctx->n_w_fallback,
                    (long long) ctx->n_w_rows_added, ctx->w_max_bank, ctx->t_w_ms);
        }
        if (ctx->g_en) {
            fprintf(stderr,
                    "[ngspice-Accelerate L2-K] calls=%lld, ok=%lld (%.1f%%), fallback=%lld, "
                    "extra_solves=%lld (avg=%.2f) | t=%.1fms\n",
                    (long long) ctx->n_g_calls, (long long) ctx->n_g_ok,
                    ctx->n_g_calls > 0 ? 100.0 * (double) ctx->n_g_ok / (double) ctx->n_g_calls : 0.0,
                    (long long) ctx->n_g_fallback, (long long) ctx->n_g_solves,
                    ctx->n_g_calls > 0 ? (double) ctx->n_g_solves / (double) ctx->n_g_calls : 0.0,
                    ctx->t_g_ms);
        }
    }

    accel_free_sym(ctx);
    free(ctx->ap_long);
    free(ctx->b_work);
    free(ctx->ax_fac);
    free(ctx->w_row_slot);
    free(ctx->w_bank_rows);
    free(ctx->w_Y);
    free(ctx->w_x1);
    free(ctx->w_Enew);
    free(ctx->w_Ynew);
    free(ctx->w_deltas);
    free(ctx->w_skip);
    free(ctx->w_x_prev);
    free(ctx->w_r_skip);
    free(ctx->g_V);
    free(ctx->g_Z);
    free(ctx->g_w);
    free(ctx->g_r0);
    free(ctx);
    km->CUDSSctx = NULL;
    km->CUDSSluNnz = 0;
    km->CUDSS_t1_ready = 0;
}

static int accel_do_symbolic(KLUmatrix *km, AccelKluCtx *ctx)
{
    accel_free_sym(ctx);
    SparseMatrixStructure st = {
        .rowCount = ctx->n,
        .columnCount = ctx->n,
        .columnStarts = ctx->ap_long,
        .rowIndices = km->KLUmatrixAi,
        .attributes = { .kind = SparseOrdinary },
        .blockSize = 1
    };
    SparseSymbolicFactorOptions sfo = _SparseDefaultSymbolicFactorOptions;
    sfo.orderMethod = ctx->ord_alg;

    double t0 = accel_now_s();
    ctx->sym = SparseFactor(accel_pivot_enum(ctx->pivot_lvl), st, sfo);
    ctx->t_sym_ms += (accel_now_s() - t0) * 1000.0;
    ctx->n_analysis++;

    if (ctx->sym.status != SparseStatusOK) {
        SparseCleanup(ctx->sym);
        ctx->has_sym = 0;
        return -1;
    }
    ctx->has_sym = 1;
    return 0;
}

static int cudss_klu_analyze(KLUmatrix *km)
{
    if (!km || km->KLUmatrixN == 0 || km->KLUmatrixNZ == 0 ||
        !km->KLUmatrixAp || !km->KLUmatrixAi || !km->KLUmatrixAx)
        return -1;

    if (!accel_is_enabled() || !accel_check_runtime_avail() || (int) km->KLUmatrixN < accel_min_n()) {
        if (km->CUDSSctx) cudss_klu_destroy(km);
        return -1;
    }

    if (km->CUDSSctx) cudss_klu_destroy(km);

    AccelKluCtx *ctx = (AccelKluCtx *) calloc(1, sizeof(AccelKluCtx));
    if (!ctx) return -1;

    ctx->enabled = 1;
    ctx->verbose = accel_env_int2("NGSPICE_ACCEL_VERBOSE", "NGSPICE_CUDSS_VERBOSE", 1);
    ctx->n = (int) km->KLUmatrixN;
    ctx->nz = (int) km->KLUmatrixNZ;
    ctx->pivot_lvl = accel_initial_pivot_lvl();
    ctx->pivot_max_auto = 2;
    ctx->ord_alg = accel_pick_order(ctx->n);

    ctx->w_en = accel_env_int2("NGSPICE_ACCEL_WOODBURY", "NGSPICE_CUDSS_WOODBURY", 1) != 0;
    ctx->w_rcap = accel_env_int2("NGSPICE_ACCEL_WOODBURY_RCAP", "NGSPICE_CUDSS_WOODBURY_RCAP", ACCEL_W_MAX_RCAP);
    if (ctx->w_rcap < 2) ctx->w_rcap = 2;
    if (ctx->w_rcap > ACCEL_W_MAX_RCAP) ctx->w_rcap = ACCEL_W_MAX_RCAP;
    ctx->w_kmax_user = accel_env_int2("NGSPICE_ACCEL_WOODBURY_KMAX", "NGSPICE_CUDSS_WOODBURY_KMAX", 0);
    {
        /* KCL-residual-gated Chord-Woodbury: in moderate mode filter sub-jfloor inactive MOS drift
         * ONLY when ag0 is constant (n_raw_nz <= 2048), and verify skipped current |sum da * dV| <= w_kcl_tol! */
        /* Keep exact jfloor=0.0 by default (strictly faster & more accurate on stock NR loop);
         * opt into KCL-residual-gated Chord-Woodbury via NGSPICE_ACCEL_CHORD_JFLOOR=1e-6. */
        ctx->w_jfloor = accel_env_double2("NGSPICE_ACCEL_CHORD_JFLOOR", NULL, 0.0);
        ctx->w_jtol   = accel_env_double2("NGSPICE_ACCEL_CHORD_JTOL", NULL, 0.0);
        ctx->w_max_streak = accel_env_int2("NGSPICE_ACCEL_CHORD_MAX", NULL, 16);
        ctx->w_kcl_tol = accel_env_double2("NGSPICE_ACCEL_CHORD_VTOL", NULL, 1e-10);
    }

    ctx->g_en = accel_env_int2("NGSPICE_ACCEL_GMRES", "NGSPICE_CUDSS_GMRES", 1) != 0;
    ctx->g_m_user = accel_env_int2("NGSPICE_ACCEL_GMRES_MAX", "NGSPICE_CUDSS_GMRES_MAX", 0);
    ctx->g_rtol = accel_env_double2("NGSPICE_ACCEL_GMRES_RTOL", NULL, 1e-8);

    ctx->ap_long = (long *) malloc((size_t) (ctx->n + 1) * sizeof(long));
    ctx->b_work  = (double *) malloc((size_t) ctx->n * sizeof(double));
    if (!ctx->ap_long || !ctx->b_work) {
        free(ctx->ap_long); free(ctx->b_work); free(ctx);
        return -1;
    }
    for (int j = 0; j <= ctx->n; ++j) ctx->ap_long[j] = (long) km->KLUmatrixAp[j];

    if (ctx->w_en || ctx->g_en) {
        ctx->ax_fac = (double *) malloc((size_t) ctx->nz * sizeof(double));
        if (!ctx->ax_fac) { ctx->w_en = 0; ctx->g_en = 0; }
    }
    if (ctx->w_en) {
        int kalloc = (ctx->w_kmax_user > 0 && ctx->w_kmax_user <= ctx->w_rcap) ? ctx->w_kmax_user : ctx->w_rcap;
        if (kalloc > 24) kalloc = 24;
        ctx->w_row_slot  = (int *) malloc((size_t) ctx->n * sizeof(int));
        ctx->w_bank_rows = (int *) malloc((size_t) ctx->w_rcap * sizeof(int));
        ctx->w_Y         = (double *) malloc((size_t) ctx->n * (size_t) ctx->w_rcap * sizeof(double));
        ctx->w_x1        = (double *) malloc((size_t) ctx->n * sizeof(double));
        ctx->w_Enew      = (double *) calloc((size_t) ctx->n * (size_t) kalloc, sizeof(double));
        ctx->w_Ynew      = (double *) malloc((size_t) ctx->n * (size_t) kalloc * sizeof(double));
        ctx->w_deltas_cap = 2048;
        ctx->w_deltas    = (AccelDeltaEntry *) malloc((size_t) ctx->w_deltas_cap * sizeof(AccelDeltaEntry));
        ctx->w_skip_cap  = 2048;
        ctx->w_skip      = (AccelDeltaEntry *) malloc((size_t) ctx->w_skip_cap * sizeof(AccelDeltaEntry));
        ctx->w_x_prev    = (double *) calloc((size_t) ctx->n, sizeof(double));
        ctx->w_r_skip    = (double *) calloc((size_t) ctx->n, sizeof(double));
        if (!ctx->w_row_slot || !ctx->w_bank_rows || !ctx->w_Y || !ctx->w_x1 ||
            !ctx->w_Enew || !ctx->w_Ynew || !ctx->w_deltas || !ctx->w_skip ||
            !ctx->w_x_prev || !ctx->w_r_skip) {
            ctx->w_en = 0;
        } else {
            for (int i = 0; i < ctx->n; ++i) ctx->w_row_slot[i] = -1;
        }
    }
    if (ctx->g_en) {
        ctx->g_V  = (double *) malloc((size_t) ctx->n * (size_t) (ACCEL_G_MAX_M + 1) * sizeof(double));
        ctx->g_Z  = (double *) malloc((size_t) ctx->n * (size_t) ACCEL_G_MAX_M * sizeof(double));
        ctx->g_w  = (double *) malloc((size_t) ctx->n * sizeof(double));
        ctx->g_r0 = (double *) malloc((size_t) ctx->n * sizeof(double));
        if (!ctx->g_V || !ctx->g_Z || !ctx->g_w || !ctx->g_r0) ctx->g_en = 0;
    }

    if (accel_do_symbolic(km, ctx) != 0) {
        if (ctx->ord_alg != SparseOrderAMD) {
            ctx->ord_alg = SparseOrderAMD;
            if (accel_do_symbolic(km, ctx) != 0) {
                km->CUDSSctx = ctx;
                cudss_klu_destroy(km);
                return -1;
            }
        } else {
            km->CUDSSctx = ctx;
            cudss_klu_destroy(km);
            return -1;
        }
    }

    const double lu_est_elems = (double) ctx->sym.factorSize_Double / (double) sizeof(double);
    const double fill_ratio = (ctx->nz > 0) ? (lu_est_elems / (double) ctx->nz) : 0.0;
    const double min_fill = accel_min_fill();
    if (min_fill > 0.0 && fill_ratio < min_fill) {
        if (ctx->verbose) {
            fprintf(stderr,
                    "[ngspice-Accelerate] Fallback to KLU: N=%d, nnz=%d, fill_est=%.2fx < min_fill=%.2fx (sym=%.1fms)\n",
                    ctx->n, ctx->nz, fill_ratio, min_fill, ctx->t_sym_ms);
        }
        km->CUDSSctx = ctx;
        cudss_klu_destroy(km);
        return -1;
    }

    if (ctx->verbose) {
        fprintf(stderr,
                "[ngspice-Accelerate] Init: Apple Accelerate FP64 %s (%s) | N=%d, nnz=%d, fill_est=%.2fx | sym=%.1fms | L2W=%d L2K=%d\n",
                accel_pivot_name(ctx->pivot_lvl), accel_order_name(ctx->ord_alg),
                ctx->n, ctx->nz, fill_ratio, ctx->t_sym_ms, ctx->w_en, ctx->g_en);
    }

    km->CUDSSctx = ctx;
    km->CUDSS_t1_ready = 0;
    return 0;
}

static int accel_factor_once(KLUmatrix *km, AccelKluCtx *ctx, int full_factor, double piv_tol)
{
    SparseMatrixStructure st = {
        .rowCount = ctx->n,
        .columnCount = ctx->n,
        .columnStarts = ctx->ap_long,
        .rowIndices = km->KLUmatrixAi,
        .attributes = { .kind = SparseOrdinary },
        .blockSize = 1
    };
    SparseMatrix_Double A = { .structure = st, .data = km->KLUmatrixAx };
    SparseNumericFactorOptions nfo = _SparseDefaultNumericFactorOptions_Double;
    if (ctx->pivot_lvl == 2 && piv_tol > 0.0 && piv_tol <= 0.5) {
        nfo.pivotTolerance = piv_tol;
    } else if (ctx->pivot_lvl == 2) {
        nfo.pivotTolerance = 0.1;
    }

    double t0 = accel_now_s();
    if (!ctx->has_fac || full_factor) {
        accel_free_fac(ctx);
        ctx->fac = SparseFactor(ctx->sym, A, nfo);
        ctx->has_fac = 1;
        ctx->t_fac_ms += (accel_now_s() - t0) * 1000.0;
        ctx->n_factor++;
    } else {
        accel_w_reset_bank(ctx);
        SparseRefactor(A, &ctx->fac, nfo);
        ctx->t_refac_ms += (accel_now_s() - t0) * 1000.0;
        ctx->n_refactor++;
    }

    if (ctx->fac.status == SparseStatusOK) {
        if (ctx->ax_fac) {
            memcpy(ctx->ax_fac, km->KLUmatrixAx, (size_t) ctx->nz * sizeof(double));
            ctx->fac_ax_valid = 1;
        }
        return 0;
    }
    ctx->fac_ax_valid = 0;
    return -1;
}

/* Exact two-sided power-of-2 equilibrated GEPP + 1-step FP64 iterative refinement on r x r matrix M */
static int accel_small_lu_solve(int r, const double *M, const double *u, double *w)
{
    double LU[ACCEL_W_MAX_RCAP][ACCEL_W_MAX_RCAP];
    double sR[ACCEL_W_MAX_RCAP], sC[ACCEL_W_MAX_RCAP], y[ACCEL_W_MAX_RCAP];
    int piv[ACCEL_W_MAX_RCAP];

    for (int i = 0; i < r; ++i) {
        double rmax = 0.0;
        for (int j = 0; j < r; ++j) {
            double v = M[i * r + j];
            if (!isfinite(v)) return -1;
            double av = fabs(v);
            if (av > rmax) rmax = av;
        }
        if (rmax <= 1e-300 || !isfinite(rmax)) return -1;
        int er = 0;
        frexp(rmax, &er);
        int sh = -er;
        if (sh > 1000) sh = 1000;
        if (sh < -1000) sh = -1000;
        double sr = ldexp(1.0, sh);
        sR[i] = sr;
        if (!isfinite(u[i])) return -1;
        for (int j = 0; j < r; ++j) LU[i][j] = sr * M[i * r + j];
    }
    for (int j = 0; j < r; ++j) {
        double cmax = 0.0;
        for (int i = 0; i < r; ++i) {
            double av = fabs(LU[i][j]);
            if (av > cmax) cmax = av;
        }
        if (cmax <= 1e-300 || !isfinite(cmax)) return -1;
        int ec = 0;
        frexp(cmax, &ec);
        int sh = -ec;
        if (sh > 1000) sh = 1000;
        if (sh < -1000) sh = -1000;
        double sc = ldexp(1.0, sh);
        sC[j] = sc;
        for (int i = 0; i < r; ++i) LU[i][j] *= sc;
    }

    for (int k = 0; k < r; ++k) {
        int pv = k;
        double pmax = fabs(LU[k][k]);
        for (int i = k + 1; i < r; ++i) {
            double av = fabs(LU[i][k]);
            if (av > pmax) { pmax = av; pv = i; }
        }
        if (!isfinite(pmax) || pmax <= 1e-13) return -1;
        piv[k] = pv;
        if (pv != k) {
            for (int j = 0; j < r; ++j) {
                double t = LU[k][j]; LU[k][j] = LU[pv][j]; LU[pv][j] = t;
            }
        }
        double inv_d = 1.0 / LU[k][k];
        for (int i = k + 1; i < r; ++i) {
            double mult = LU[i][k] * inv_d;
            LU[i][k] = mult;
            for (int j = k + 1; j < r; ++j) LU[i][j] -= mult * LU[k][j];
        }
    }

    for (int i = 0; i < r; ++i) y[i] = sR[i] * u[i];
    for (int k = 0; k < r; ++k) {
        int pv = piv[k];
        if (pv != k) { double t = y[k]; y[k] = y[pv]; y[pv] = t; }
        double yk = y[k];
        for (int i = k + 1; i < r; ++i) y[i] -= LU[i][k] * yk;
    }
    for (int i = r - 1; i >= 0; --i) {
        double s = y[i];
        for (int j = i + 1; j < r; ++j) s -= LU[i][j] * y[j];
        y[i] = s / LU[i][i];
    }
    for (int j = 0; j < r; ++j) {
        double wv = sC[j] * y[j];
        if (!isfinite(wv)) return -1;
        w[j] = wv;
    }

    /* 1-step FP64 iterative refinement against unscaled M & u */
    for (int i = 0; i < r; ++i) {
        double res = u[i];
        for (int j = 0; j < r; ++j) res -= M[i * r + j] * w[j];
        y[i] = sR[i] * res;
    }
    for (int k = 0; k < r; ++k) {
        int pv = piv[k];
        if (pv != k) { double t = y[k]; y[k] = y[pv]; y[pv] = t; }
        double yk = y[k];
        for (int i = k + 1; i < r; ++i) y[i] -= LU[i][k] * yk;
    }
    for (int i = r - 1; i >= 0; --i) {
        double s = y[i];
        for (int j = i + 1; j < r; ++j) s -= LU[i][j] * y[j];
        y[i] = s / LU[i][i];
    }
    for (int j = 0; j < r; ++j) {
        double wv = w[j] + sC[j] * y[j];
        if (!isfinite(wv)) return -1;
        w[j] = wv;
    }
    return 0;
}

/* Try classifying A_cur - A_fac for exact skip (0), cached Woodbury (1), or Multi-RHS expand (1).
 * Returns 1 if handled via L2-W (ctx->w_pending set), 0 to fall back to refactor / GMRES. */
static int accel_try_woodbury_prepare(KLUmatrix *km, AccelKluCtx *ctx)
{
    if (!ctx->w_en || !ctx->has_fac || !ctx->fac_ax_valid || ctx->fac.status != SparseStatusOK)
        return 0;
    if (ctx->w_jfloor > 0.0 && ctx->w_streak >= ctx->w_max_streak)
        return 0;

    double tw0 = accel_now_s();
    const int n = ctx->n;
    const int *Ap = km->KLUmatrixAp;
    const int *Ai = km->KLUmatrixAi;
    const double *Ax = km->KLUmatrixAx;
    const double *Af = ctx->ax_fac;

    int kmax = accel_w_kmax(ctx);
    if (kmax > ctx->w_rcap) kmax = ctx->w_rcap;
    if (kmax > 24) kmax = 24;

    const double jfloor = ctx->w_jfloor;
    const double jtol   = ctx->w_jtol;

    int new_rows[ACCEL_W_MAX_RCAP];
    int n_new = 0;
    int nd = 0;
    int ns = 0;
    int n_raw_nz = 0;
    int aborted = 0;

    for (int j = 0; j < n && !aborted; ++j) {
        int p0 = Ap[j], p1 = Ap[j + 1];
        for (int p = p0; p < p1; ++p) {
            double da = Ax[p] - Af[p];
            if (da != 0.0) {
                n_raw_nz++;
                /* Never filter full-rank delta-ag0*C_lin changes with jfloor! */
                if (n_raw_nz > 2048) {
                    aborted = 1;
                    break;
                }
                int row = Ai[p];
                if (jfloor > 0.0) {
                    double ada = fabs(da);
                    double thr = jfloor;
                    if (jtol > 0.0) {
                        double rel = jtol * fabs(Af[p]);
                        if (rel > thr) thr = rel;
                    }
                    if (ada <= thr) {
                        if (ns < ctx->w_skip_cap) {
                            ctx->w_skip[ns].slot = row;
                            ctx->w_skip[ns].col  = j;
                            ctx->w_skip[ns].da   = da;
                            ns++;
                        }
                        continue;
                    }
                }
                int slot = ctx->w_row_slot[row];
                if (slot < 0) {
                    if (n_new >= kmax || ctx->w_r_bank + n_new >= ctx->w_rcap) {
                        aborted = 1;
                        break;
                    }
                    slot = ctx->w_r_bank + n_new;
                    ctx->w_row_slot[row] = slot;
                    new_rows[n_new++] = row;
                }
                if (nd >= ctx->w_deltas_cap) {
                    int ncap = ctx->w_deltas_cap * 2;
                    if (ncap > 65536) { aborted = 1; break; }
                    AccelDeltaEntry *tmp = (AccelDeltaEntry *) realloc(ctx->w_deltas, (size_t) ncap * sizeof(AccelDeltaEntry));
                    if (!tmp) { aborted = 1; break; }
                    ctx->w_deltas = tmp;
                    ctx->w_deltas_cap = ncap;
                }
                ctx->w_deltas[nd].slot = slot;
                ctx->w_deltas[nd].col  = j;
                ctx->w_deltas[nd].da   = da;
                nd++;
            }
        }
    }

    if (aborted) {
        /* Clean up tentative row_slot tags */
        for (int k = 0; k < n_new; ++k) ctx->w_row_slot[new_rows[k]] = -1;
        ctx->w_deltas_len = 0;
        ctx->t_w_ms += (accel_now_s() - tw0) * 1000.0;
        return 0;
    }

    /* Case 0: Zero active delta entries — reuse current factor (still KCL-gated if ns > 0!) */
    if (nd == 0) {
        ctx->w_pending = 2;
        ctx->w_deltas_len = 0;
        ctx->w_skip_len = ns;
        ctx->w_streak++;
        ctx->n_w_exact_skip++;
        ctx->t_w_ms += (accel_now_s() - tw0) * 1000.0;
        return 1;
    }

    /* Case 2: Need Multi-RHS basis expansion for n_new newly dirty rows */
    if (n_new > 0) {
        /* Check profitability once calibrated */
        if (ctx->n_refactor >= 4 && ctx->n_solve >= 4) {
            double avg_r = ctx->t_refac_ms / (double) ctx->n_refactor;
            double avg_s = ctx->t_solve_ms / (double) ctx->n_solve;
            double est_mrhs = avg_s * (0.55 + 0.40 * (double) n_new);
            if (est_mrhs > 0.85 * avg_r) {
                for (int k = 0; k < n_new; ++k) ctx->w_row_slot[new_rows[k]] = -1;
                ctx->w_deltas_len = 0;
                ctx->t_w_ms += (accel_now_s() - tw0) * 1000.0;
                return 0;
            }
        }
        /* Zero only the unit entries we set (Enew is kept zeroed across calls) */
        for (int k = 0; k < n_new; ++k) {
            ctx->w_Enew[(size_t) k * (size_t) n + (size_t) new_rows[k]] = 1.0;
        }
        DenseMatrix_Double mE = {
            .rowCount = n, .columnCount = n_new, .columnStride = n,
            .attributes = { .kind = SparseOrdinary },
            .data = ctx->w_Enew
        };
        DenseMatrix_Double mY = {
            .rowCount = n, .columnCount = n_new, .columnStride = n,
            .attributes = { .kind = SparseOrdinary },
            .data = ctx->w_Ynew
        };
        SparseSolve(ctx->fac, mE, mY);
        for (int k = 0; k < n_new; ++k) {
            ctx->w_Enew[(size_t) k * (size_t) n + (size_t) new_rows[k]] = 0.0;
            int slot = ctx->w_r_bank + k;
            ctx->w_bank_rows[slot] = new_rows[k];
            memcpy(ctx->w_Y + (size_t) slot * (size_t) n,
                   ctx->w_Ynew + (size_t) k * (size_t) n,
                   (size_t) n * sizeof(double));
        }
        ctx->w_r_bank += n_new;
        if (ctx->w_r_bank > ctx->w_max_bank) ctx->w_max_bank = ctx->w_r_bank;
        ctx->n_w_rows_added += n_new;
        ctx->n_w_mrhs++;
    } else {
        ctx->n_w_cached++;
    }

    ctx->w_deltas_len = nd;
    ctx->w_skip_len = ns;
    ctx->w_pending = 1;
    ctx->w_streak++;
    ctx->t_w_ms += (accel_now_s() - tw0) * 1000.0;
    return 1;
}

static int accel_real_refactor_with_latch(KLUmatrix *km, AccelKluCtx *ctx, int full_factor, double piv_tol)
{
    int ok = (accel_factor_once(km, ctx, full_factor, piv_tol) == 0);
    while (!ok && ctx->pivot_lvl < ctx->pivot_max_auto) {
        int prev_lvl = ctx->pivot_lvl;
        ctx->pivot_lvl++;
        ctx->n_latches++;
        if (ctx->verbose) {
            fprintf(stderr,
                    "[ngspice-Accelerate] Latching pivot %s -> %s (status=%d)\n",
                    accel_pivot_name(prev_lvl), accel_pivot_name(ctx->pivot_lvl),
                    (int) ctx->fac.status);
        }
        if (accel_do_symbolic(km, ctx) != 0) break;
        ok = (accel_factor_once(km, ctx, 1, piv_tol) == 0);
    }
    if (!ok) {
        ctx->n_singular++;
        return E_SINGULAR;
    }
    return 0;
}

static int cudss_klu_factor(KLUmatrix *km, int full_factor, double piv_tol, double piv_rel, double gmin_gpu)
{
    (void) piv_rel;
    (void) gmin_gpu;
    if (!km || !km->CUDSSctx) return E_SINGULAR;
    AccelKluCtx *ctx = (AccelKluCtx *) km->CUDSSctx;
    ctx->w_piv_tol_saved = piv_tol;
    ctx->w_pending = 0;

    if (!ctx->has_sym) {
        if (accel_do_symbolic(km, ctx) != 0) {
            ctx->n_singular++;
            return E_SINGULAR;
        }
        full_factor = 1;
    }

    if (!full_factor && ctx->has_fac && ctx->fac_ax_valid) {
        /* 1. Try Exact Woodbury (L2-W) / exact zero-delta skip */
        if (accel_try_woodbury_prepare(km, ctx)) {
            return 0;
        }
        /* 2. Full-rank delta (e.g. delta-ag0): defer to Stale-LU Right-GMRES if R_est justifies it */
        if (ctx->g_en && ctx->n_factor >= 2 && accel_g_mmax(ctx) > 0) {
            ctx->w_pending = 3;
            return 0;
        }
    }

    return accel_real_refactor_with_latch(km, ctx, full_factor, piv_tol);
}

/* CSC matvec: y = A_cur * x */
static void accel_csc_matvec(const KLUmatrix *km, int n, const double *x, double *y)
{
    const int *Ap = km->KLUmatrixAp;
    const int *Ai = km->KLUmatrixAi;
    const double *Ax = km->KLUmatrixAx;
    memset(y, 0, (size_t) n * sizeof(double));
    for (int j = 0; j < n; ++j) {
        double xj = x[j];
        if (xj == 0.0) continue;
        int p0 = Ap[j], p1 = Ap[j + 1];
        for (int p = p0; p < p1; ++p) {
            y[Ai[p]] += Ax[p] * xj;
        }
    }
}

/* Matrix-free preconditioned Right-GMRES (CGS2) solving A_cur * x = b with right preconditioner A_fac^{-1} */
static int accel_gmres_solve(KLUmatrix *km, AccelKluCtx *ctx, const double *b, double *x, int m_max)
{
    double tg0 = accel_now_s();
    const int n = ctx->n;
    double *V = ctx->g_V;
    double *Z = ctx->g_Z;
    double *w = ctx->g_w;

    double bn2 = 0.0;
    for (int i = 0; i < n; ++i) bn2 += b[i] * b[i];
    double bn = sqrt(bn2);
    if (!isfinite(bn) || bn == 0.0) {
        memset(x, 0, (size_t) n * sizeof(double));
        ctx->t_g_ms += (accel_now_s() - tg0) * 1000.0;
        return 1;
    }

    double inv_bn = 1.0 / bn;
    for (int i = 0; i < n; ++i) V[i] = b[i] * inv_bn;

    double H[ACCEL_G_MAX_M + 1][ACCEL_G_MAX_M];
    double cs[ACCEL_G_MAX_M], sn[ACCEL_G_MAX_M], g[ACCEL_G_MAX_M + 1];
    memset(H, 0, sizeof(H));
    memset(g, 0, sizeof(g));
    g[0] = bn;

    int k_done = 0;
    int converged = 0;
    for (int k = 0; k < m_max; ++k) {
        double *vk = V + (size_t) k * (size_t) n;
        double *zk = Z + (size_t) k * (size_t) n;
        DenseVector_Double vb = { .count = n, .data = vk };
        DenseVector_Double vz = { .count = n, .data = zk };
        SparseSolve(ctx->fac, vb, vz);
        ctx->n_g_solves++;

        accel_csc_matvec(km, n, zk, w);

        /* CGS2 orthogonalization */
        double *vnext = V + (size_t) (k + 1) * (size_t) n;
        for (int j = 0; j <= k; ++j) {
            const double *vj = V + (size_t) j * (size_t) n;
            double dot = 0.0;
            for (int i = 0; i < n; ++i) dot += vj[i] * w[i];
            H[j][k] = dot;
        }
        for (int j = 0; j <= k; ++j) {
            const double *vj = V + (size_t) j * (size_t) n;
            double hj = H[j][k];
            for (int i = 0; i < n; ++i) w[i] -= hj * vj[i];
        }
        /* Reorthogonalization pass */
        double h2[ACCEL_G_MAX_M];
        for (int j = 0; j <= k; ++j) {
            const double *vj = V + (size_t) j * (size_t) n;
            double dot = 0.0;
            for (int i = 0; i < n; ++i) dot += vj[i] * w[i];
            h2[j] = dot;
            H[j][k] += dot;
        }
        for (int j = 0; j <= k; ++j) {
            const double *vj = V + (size_t) j * (size_t) n;
            double hj = h2[j];
            for (int i = 0; i < n; ++i) w[i] -= hj * vj[i];
        }

        double wn2 = 0.0;
        for (int i = 0; i < n; ++i) wn2 += w[i] * w[i];
        double wn = sqrt(wn2);
        if (!isfinite(wn)) { converged = 0; break; }
        H[k + 1][k] = wn;
        if (wn > 0.0) {
            double inv_w = 1.0 / wn;
            for (int i = 0; i < n; ++i) vnext[i] = w[i] * inv_w;
        }

        /* Apply previous Givens rotations */
        for (int j = 0; j < k; ++j) {
            double t = cs[j] * H[j][k] + sn[j] * H[j + 1][k];
            H[j + 1][k] = -sn[j] * H[j][k] + cs[j] * H[j + 1][k];
            H[j][k] = t;
        }
        double denom = hypot(H[k][k], H[k + 1][k]);
        if (denom < 1e-300) { converged = 0; break; }
        cs[k] = H[k][k] / denom;
        sn[k] = H[k + 1][k] / denom;
        H[k][k] = denom;
        H[k + 1][k] = 0.0;

        g[k + 1] = -sn[k] * g[k];
        g[k]     =  cs[k] * g[k];
        k_done = k + 1;

        if (fabs(g[k + 1]) <= ctx->g_rtol * bn) {
            converged = 1;
            break;
        }
        /* Early stall abort: if step 0/1 didn't contract sharply, refactor immediately */
        if (k == 0 && fabs(g[1]) > 0.25 * bn) break;
        if (k == 1 && fabs(g[2]) > 0.01 * bn) break;
    }

    if (converged && k_done > 0) {
        double y[ACCEL_G_MAX_M];
        for (int i = k_done - 1; i >= 0; --i) {
            double s = g[i];
            for (int j = i + 1; j < k_done; ++j) s -= H[i][j] * y[j];
            if (fabs(H[i][i]) < 1e-300) { converged = 0; break; }
            y[i] = s / H[i][i];
        }
        if (converged) {
            memset(x, 0, (size_t) n * sizeof(double));
            for (int j = 0; j < k_done; ++j) {
                double yj = y[j];
                const double *zj = Z + (size_t) j * (size_t) n;
                for (int i = 0; i < n; ++i) x[i] += yj * zj[i];
            }
            for (int i = 0; i < n; ++i) {
                if (!isfinite(x[i])) { converged = 0; break; }
            }
        }
    }

    ctx->t_g_ms += (accel_now_s() - tg0) * 1000.0;
    return converged;
}

/* Step-weighted KCL current error gate for skipped sub-jfloor entries:
 * returns 1 if OK to keep Chord-Woodbury solution, 0 to force exact refactor. */
static int accel_w_check_kcl_gate(AccelKluCtx *ctx, const double *x_cand)
{
    if (ctx->w_skip_len <= 0) return 1;
    if (!ctx->w_has_x_prev) return 0;
    const double tol = ctx->w_kcl_tol;
    const int ns = ctx->w_skip_len;
    double max_err = 0.0;
    for (int k = 0; k < ns; ++k) {
        int row = ctx->w_skip[k].slot;
        int col = ctx->w_skip[k].col;
        double e = ctx->w_skip[k].da * (x_cand[col] - ctx->w_x_prev[col]);
        ctx->w_r_skip[row] += e;
    }
    for (int k = 0; k < ns; ++k) {
        int row = ctx->w_skip[k].slot;
        double ae = fabs(ctx->w_r_skip[row]);
        if (ae > max_err) max_err = ae;
        ctx->w_r_skip[row] = 0.0;
    }
    return (isfinite(max_err) && max_err <= tol) ? 1 : 0;
}

static int cudss_klu_solve_ex(KLUmatrix *km, double *host_vec)
{
    if (!km || !km->CUDSSctx || !host_vec) return 0;
    AccelKluCtx *ctx = (AccelKluCtx *) km->CUDSSctx;
    if (!ctx->has_fac || ctx->fac.status != SparseStatusOK) {
        memset(host_vec, 0, (size_t) ctx->n * sizeof(double));
        return 0;
    }

    const int n = ctx->n;
    const int pending = ctx->w_pending;
    ctx->w_pending = 0;

    memcpy(ctx->b_work, host_vec, (size_t) n * sizeof(double));

    /* --- Tier L2-W: Exact / KCL-Gated Chord Cached Partial-Row Woodbury --- */
    if (pending == 1) {
        double tw0 = accel_now_s();
        DenseVector_Double vb = { .count = n, .data = ctx->b_work };
        DenseVector_Double vx1 = { .count = n, .data = ctx->w_x1 };
        double ts0 = accel_now_s();
        SparseSolve(ctx->fac, vb, vx1);
        ctx->t_solve_ms += (accel_now_s() - ts0) * 1000.0;
        ctx->n_solve++;

        const int r = ctx->w_r_bank;
        double M[ACCEL_W_MAX_RCAP * ACCEL_W_MAX_RCAP];
        double u[ACCEL_W_MAX_RCAP];
        double w[ACCEL_W_MAX_RCAP];
        memset(M, 0, (size_t) r * (size_t) r * sizeof(double));
        memset(u, 0, (size_t) r * sizeof(double));
        for (int i = 0; i < r; ++i) M[i * r + i] = 1.0;

        for (int d = 0; d < ctx->w_deltas_len; ++d) {
            int s = ctx->w_deltas[d].slot;
            int col = ctx->w_deltas[d].col;
            double da = ctx->w_deltas[d].da;
            u[s] += da * ctx->w_x1[col];
            double *m_row = M + (size_t) s * (size_t) r;
            for (int j = 0; j < r; ++j) {
                m_row[j] += da * ctx->w_Y[(size_t) j * (size_t) n + (size_t) col];
            }
        }

        int w_ok = (accel_small_lu_solve(r, M, u, w) == 0);
        if (w_ok) {
            memcpy(host_vec, ctx->w_x1, (size_t) n * sizeof(double));
            for (int j = 0; j < r; ++j) {
                double wj = w[j];
                if (wj == 0.0) continue;
                const double *yj = ctx->w_Y + (size_t) j * (size_t) n;
                for (int i = 0; i < n; ++i) host_vec[i] -= wj * yj[i];
            }
            for (int i = 0; i < n; ++i) {
                if (!isfinite(host_vec[i])) { w_ok = 0; break; }
            }
        }
        int kcl_ok = w_ok ? accel_w_check_kcl_gate(ctx, host_vec) : 1;
        ctx->t_w_ms += (accel_now_s() - tw0) * 1000.0;
        if (w_ok && kcl_ok) {
            if (ctx->w_x_prev) {
                memcpy(ctx->w_x_prev, host_vec, (size_t) n * sizeof(double));
                ctx->w_has_x_prev = 1;
            }
            return 1;
        }
        if (w_ok && !kcl_ok) ctx->n_w_kcl_hit++;
        else                 ctx->n_w_fallback++;

        if (accel_real_refactor_with_latch(km, ctx, 0, ctx->w_piv_tol_saved) != 0) {
            memset(host_vec, 0, (size_t) n * sizeof(double));
            return 0;
        }
    }
    /* --- Tier L2-K: Matrix-Free Stale-LU Right-GMRES for full-rank delta-ag0 steps --- */
    else if (pending == 3) {
        int m_max = accel_g_mmax(ctx);
        ctx->n_g_calls++;
        if (m_max > 0 && accel_gmres_solve(km, ctx, ctx->b_work, host_vec, m_max)) {
            ctx->n_g_ok++;
            if (ctx->w_x_prev) {
                memcpy(ctx->w_x_prev, host_vec, (size_t) n * sizeof(double));
                ctx->w_has_x_prev = 1;
            }
            return 1;
        }
        ctx->n_g_fallback++;
        if (accel_real_refactor_with_latch(km, ctx, 0, ctx->w_piv_tol_saved) != 0) {
            memset(host_vec, 0, (size_t) n * sizeof(double));
            return 0;
        }
    }

    /* Normal direct solve (also used for pending == 2 zero-active-delta reuse!) */
    DenseVector_Double vb = { .count = n, .data = ctx->b_work };
    DenseVector_Double vx = { .count = n, .data = host_vec };

    double t0 = accel_now_s();
    SparseSolve(ctx->fac, vb, vx);
    ctx->t_solve_ms += (accel_now_s() - t0) * 1000.0;
    ctx->n_solve++;

    /* If pending == 2 skipped sub-jfloor drift, enforce the KCL current gate before accepting */
    if (pending == 2 && ctx->w_skip_len > 0 && !accel_w_check_kcl_gate(ctx, host_vec)) {
        ctx->n_w_kcl_hit++;
        if (accel_real_refactor_with_latch(km, ctx, 0, ctx->w_piv_tol_saved) != 0) {
            memset(host_vec, 0, (size_t) n * sizeof(double));
            return 0;
        }
        DenseVector_Double vb_r = { .count = n, .data = ctx->b_work };
        DenseVector_Double vx_r = { .count = n, .data = host_vec };
        double tr0 = accel_now_s();
        SparseSolve(ctx->fac, vb_r, vx_r);
        ctx->t_solve_ms += (accel_now_s() - tr0) * 1000.0;
        ctx->n_solve++;
    }

    int finite_ok = 1;
    for (int i = 0; i < n; ++i) {
        if (!isfinite(host_vec[i])) { finite_ok = 0; break; }
    }

    if (!finite_ok && ctx->pivot_lvl < ctx->pivot_max_auto) {
        ctx->pivot_lvl++;
        ctx->n_latches++;
        if (ctx->verbose) {
            fprintf(stderr,
                    "[ngspice-Accelerate] Non-finite solve detected; latching to %s and retrying\n",
                    accel_pivot_name(ctx->pivot_lvl));
        }
        if (accel_do_symbolic(km, ctx) == 0 && accel_factor_once(km, ctx, 1, 0.1) == 0) {
            DenseVector_Double vb2 = { .count = n, .data = ctx->b_work };
            DenseVector_Double vx2 = { .count = n, .data = host_vec };
            SparseSolve(ctx->fac, vb2, vx2);
            finite_ok = 1;
            for (int i = 0; i < n; ++i) {
                if (!isfinite(host_vec[i])) { finite_ok = 0; break; }
            }
        }
    }

    if (!finite_ok) {
        memset(host_vec, 0, (size_t) n * sizeof(double));
        return 0;
    }
    if (ctx->w_x_prev) {
        memcpy(ctx->w_x_prev, host_vec, (size_t) n * sizeof(double));
        ctx->w_has_x_prev = 1;
    }
    return 1;
}

static int64_t cudss_klu_get_lu_nnz(const KLUmatrix *km)
{
    (void) km;
    return -1;
}

static int cudss_klu_has_gpu_impl(void)
{
    return (accel_is_enabled() && accel_check_runtime_avail()) ? 1 : 0;
}

/* ==========================================================================
 * Complex Double solver for .ac, .noise, and .sp via Accelerate
 * Uses DenseVector_Complex_Double column loop for SparseGetTranspose() adjoint
 * solves to avoid Apple Accelerate's multi-RHS complex transpose bug.
 * ========================================================================== */
static int cudss_klu_complex_batch_available_impl(KLUmatrix *km)
{
    if (!km || km->KLUmatrixN == 0 || km->KLUmatrixNZ == 0 ||
        !km->KLUmatrixAp || !km->KLUmatrixAi || !km->KLUmatrixAxComplex)
        return 0;
    if (!accel_is_enabled() || !accel_check_runtime_avail()) return 0;
    if (!accel_env_int2("NGSPICE_ACCEL_AC", "NGSPICE_CUDSS_AC", 1)) return 0;
    if ((int) km->KLUmatrixN < accel_min_n()) return 0;
    return 1;
}

static int cudss_klu_complex_batch_solve_mrhs_impl(
    KLUmatrix *km,
    int F,
    int nrhs,
    const char *tag,
    const double *omega_list,
    int affine,
    const double *h_A0,
    const double *h_D,
    const double *h_Y_batch,
    int b_const,
    const double *h_b_in,
    int want_adj,
    const double *h_e_adj,
    double *h_x_out,
    double *h_z_out,
    double *out_decomp_s,
    double *out_solve_s)
{
    if (!cudss_klu_complex_batch_available_impl(km) || F <= 0 || nrhs <= 0 ||
        !omega_list || !h_b_in || !h_x_out)
        return -1;
    if (affine && (!h_A0 || !h_D)) return -1;
    if (!affine && !h_Y_batch) return -1;
    if (want_adj && (!h_e_adj || !h_z_out)) return -1;

    const int n = (int) km->KLUmatrixN;
    const int nz = (int) km->KLUmatrixNZ;
    const size_t rhs_stride = (size_t) n * (size_t) nrhs * 2ULL;
    const int verbose = accel_env_int2("NGSPICE_ACCEL_VERBOSE", "NGSPICE_CUDSS_VERBOSE", 1);

    long *ap_long = (long *) malloc((size_t) (n + 1) * sizeof(long));
    double *y_buf = affine ? (double *) malloc((size_t) nz * 2ULL * sizeof(double)) : NULL;
    double *b_copy = (double *) malloc(rhs_stride * sizeof(double));
    double *e_copy = want_adj ? (double *) malloc(rhs_stride * sizeof(double)) : NULL;
    if (!ap_long || (affine && !y_buf) || !b_copy || (want_adj && !e_copy)) {
        free(ap_long); free(y_buf); free(b_copy); free(e_copy);
        return -1;
    }
    for (int j = 0; j <= n; ++j) ap_long[j] = (long) km->KLUmatrixAp[j];
    if (want_adj) memcpy(e_copy, h_e_adj, rhs_stride * sizeof(double));
    if (b_const)  memcpy(b_copy, h_b_in,  rhs_stride * sizeof(double));

    SparseMatrixStructureComplex stc = {
        .rowCount = n, .columnCount = n,
        .columnStarts = ap_long, .rowIndices = km->KLUmatrixAi,
        .attributes = { .kind = SparseOrdinary }, .blockSize = 1
    };

    int pivot_lvl = accel_initial_pivot_lvl();
    if (pivot_lvl < 1 && accel_env_int2("NGSPICE_ACCEL_AC_UNPIV", NULL, 0) == 0)
        pivot_lvl = 1;
    SparseOrder_t ord = accel_pick_order(n);
    SparseSymbolicFactorOptions sfo = _SparseDefaultSymbolicFactorOptions;
    sfo.orderMethod = ord;
    SparseNumericFactorOptions nfo = _SparseDefaultNumericFactorOptions_Double;

    double t_sym_start = accel_now_s();
    SparseOpaqueSymbolicFactorization sym = SparseFactor(accel_pivot_enum(pivot_lvl), stc, sfo);
    if (sym.status != SparseStatusOK) {
        SparseCleanup(sym);
        free(ap_long); free(y_buf); free(b_copy); free(e_copy);
        return -1;
    }
    double decomp_s = accel_now_s() - t_sym_start;
    double solve_s = 0.0;

    int has_fac = 0;
    SparseOpaqueFactorization_Complex_Double fac;
    int rc = 0;

    for (int f = 0; f < F; ++f) {
        const double *y_ptr;
        if (affine) {
            const double w = omega_list[f];
            for (int p = 0; p < nz; ++p) {
                y_buf[2 * p]     = h_A0[2 * p]     + w * h_D[2 * p];
                y_buf[2 * p + 1] = h_A0[2 * p + 1] + w * h_D[2 * p + 1];
            }
            y_ptr = y_buf;
        } else {
            y_ptr = h_Y_batch + (size_t) f * (size_t) nz * 2ULL;
        }

        SparseMatrix_Complex_Double Az = {
            .structure = stc,
            .data = (_Complex double *) (void *) y_ptr
        };

        double td0 = accel_now_s();
        if (!has_fac) {
            fac = SparseFactor(sym, Az, nfo);
            has_fac = 1;
        } else {
            SparseRefactor(Az, &fac, nfo);
        }
        decomp_s += (accel_now_s() - td0);

        if (fac.status != SparseStatusOK && pivot_lvl < 2) {
            SparseCleanup(fac);
            SparseCleanup(sym);
            pivot_lvl = 2;
            sfo.orderMethod = ord;
            nfo.pivotTolerance = 0.1;
            sym = SparseFactor(accel_pivot_enum(pivot_lvl), stc, sfo);
            if (sym.status != SparseStatusOK) {
                SparseCleanup(sym);
                has_fac = 0;
                rc = -1;
                break;
            }
            td0 = accel_now_s();
            fac = SparseFactor(sym, Az, nfo);
            decomp_s += (accel_now_s() - td0);
        }
        if (fac.status != SparseStatusOK) {
            rc = -1;
            break;
        }

        if (!b_const) {
            memcpy(b_copy, h_b_in + (size_t) f * rhs_stride, rhs_stride * sizeof(double));
        }

        double ts0 = accel_now_s();
        DenseMatrix_Complex_Double mB = {
            .rowCount = n, .columnCount = nrhs, .columnStride = n,
            .attributes = { .kind = SparseOrdinary },
            .data = (_Complex double *) (void *) b_copy
        };
        DenseMatrix_Complex_Double mX = {
            .rowCount = n, .columnCount = nrhs, .columnStride = n,
            .attributes = { .kind = SparseOrdinary },
            .data = (_Complex double *) (void *) (h_x_out + (size_t) f * rhs_stride)
        };
        SparseSolve(fac, mB, mX);

        if (want_adj) {
            /* Unconjugated transpose A^T z = e solved column-by-column via DenseVector_Complex_Double
             * to avoid an Apple Accelerate bug in multi-RHS SparseSolve(SparseGetTranspose(fac), ...). */
            SparseOpaqueFactorization_Complex_Double fac_t = SparseGetTranspose(fac);
            double *z_base = h_z_out + (size_t) f * rhs_stride;
            for (int c = 0; c < nrhs; ++c) {
                DenseVector_Complex_Double vE = {
                    .count = n,
                    .data = (_Complex double *) (void *) (e_copy + (size_t) c * (size_t) n * 2ULL)
                };
                DenseVector_Complex_Double vZ = {
                    .count = n,
                    .data = (_Complex double *) (void *) (z_base + (size_t) c * (size_t) n * 2ULL)
                };
                SparseSolve(fac_t, vE, vZ);
            }
            SparseCleanup(fac_t);
        }
        solve_s += (accel_now_s() - ts0);

        const double *xf = h_x_out + (size_t) f * rhs_stride;
        for (size_t k = 0; k < rhs_stride; ++k) {
            if (!isfinite(xf[k])) { rc = -1; break; }
        }
        if (rc != 0) break;
    }

    if (has_fac) SparseCleanup(fac);
    SparseCleanup(sym);
    free(ap_long); free(y_buf); free(b_copy); free(e_copy);

    if (rc == 0) {
        if (out_decomp_s) *out_decomp_s = decomp_s;
        if (out_solve_s)  *out_solve_s  = solve_s;
        if (verbose) {
            fprintf(stderr,
                    "[ngspice-Accelerate %s] N=%d, F=%d, nrhs=%d, affine=%d, adj=%d, pivot=%s (%s) | "
                    "decomp=%.3fs, solve=%.3fs, total=%.3fs\n",
                    tag ? tag : "AC", n, F, nrhs, affine, want_adj,
                    accel_pivot_name(pivot_lvl), accel_order_name(ord),
                    decomp_s, solve_s, decomp_s + solve_s);
        }
    }
    return rc;
}

static int cudss_klu_complex_batch_solve_impl(
    KLUmatrix *km,
    int F,
    const double *omega_list,
    int affine,
    const double *h_A0,
    const double *h_D,
    const double *h_Y_batch,
    int b_const,
    const double *h_b_in,
    int want_adj,
    const double *h_e_adj,
    double *h_x_out,
    double *h_z_out,
    double *out_decomp_s,
    double *out_solve_s)
{
    return cudss_klu_complex_batch_solve_mrhs_impl(
        km, F, 1, want_adj ? "NOISE" : "AC",
        omega_list, affine, h_A0, h_D, h_Y_batch,
        b_const, h_b_in, want_adj, h_e_adj,
        h_x_out, h_z_out, out_decomp_s, out_solve_s);
}

/* Tier-1 GPU template stubs (UMA stamps directly into KLUmatrixAx) */
static int cudss_klu_t1_setup_templates_impl(KLUmatrix *km, const double *gconst_ax, const double *clin_ax)
{ (void) km; (void) gconst_ax; (void) clin_ax; return -1; }
static void cudss_klu_t1_set_volt_mask_impl(KLUmatrix *km, const unsigned char *is_volt_1based, int size)
{ (void) km; (void) is_volt_1based; (void) size; }
static void cudss_klu_t1_register_rhs_impl(KLUmatrix *km, double *rhs0, double *rhs1, int len)
{ (void) km; (void) rhs0; (void) rhs1; (void) len; }
static double *cudss_klu_get_pinned_rhs_impl(KLUmatrix *km)
{ (void) km; return NULL; }
static int cudss_klu_rhs_is_pinned(const KLUmatrix *km, const double *rhs)
{ (void) km; (void) rhs; return 0; }
static void cudss_klu_t1_zero_nl_impl(KLUmatrix *km)
{ (void) km; }
static int cudss_klu_t1_gpucap_setup_impl(
    KLUmatrix *km, int n_caps, const int *pos, const int *neg,
    const int *qcap, const double *capac, const double *m_arr)
{ (void) km; (void) n_caps; (void) pos; (void) neg; (void) qcap; (void) capac; (void) m_arr; return -1; }
static int cudss_klu_t1_gpucap_seed_impl(KLUmatrix *km, double * const *ckt_states, int max_order)
{ (void) km; (void) ckt_states; (void) max_order; return -1; }
static void cudss_klu_t1_gpucap_sync_to_host_impl(KLUmatrix *km, double * const *ckt_states, int max_order)
{ (void) km; (void) ckt_states; (void) max_order; }
static void cudss_klu_t1_gpucap_compute_rhs_impl(KLUmatrix *km, int is_gear, int order, const double *ag)
{ (void) km; (void) is_gear; (void) order; (void) ag; }
static int cudss_klu_t1_trannoise_res_setup_impl(
    KLUmatrix *km, int n_res, const int *pos, const int *neg, const double *sigma)
{ (void) km; (void) n_res; (void) pos; (void) neg; (void) sigma; return -1; }
static void cudss_klu_t1_trannoise_res_eval_impl(
    KLUmatrix *km, double t, double tstart, double dt_noise, unsigned long long seed)
{ (void) km; (void) t; (void) tstart; (void) dt_noise; (void) seed; }
static void cudss_klu_t1_gpucap_commit_step_impl(KLUmatrix *km, int is_gear, int order, const double *ag)
{ (void) km; (void) is_gear; (void) order; (void) ag; }
static void cudss_klu_t1_gpucap_firsttime_dup_impl(KLUmatrix *km)
{ (void) km; }
static void cudss_klu_t1_gpucap_rotate_impl(KLUmatrix *km, int max_order)
{ (void) km; (void) max_order; }
static void cudss_klu_t1_gpucap_trunc_impl(
    KLUmatrix *km, int is_gear, int order, double delta,
    const double *delta_old, double abstol, double reltol, double chgtol,
    double trtol, int smart_lte, double *timeStep)
{
    (void) km; (void) is_gear; (void) order; (void) delta;
    (void) delta_old; (void) abstol; (void) reltol; (void) chgtol;
    (void) trtol; (void) smart_lte; (void) timeStep;
}
static double cudss_klu_t1_gpucap_read_ccap_impl(KLUmatrix *km, int cap_idx)
{ (void) km; (void) cap_idx; return 0.0; }
static int cudss_klu_t1_mos_gather_begin_impl(KLUmatrix *km, int max_rhs_node)
{ (void) km; (void) max_rhs_node; return -1; }
static void cudss_klu_t1_mos_gather_add_mat_impl(KLUmatrix *km, const double *dst_ptr, const double *src_ptr)
{ (void) km; (void) dst_ptr; (void) src_ptr; }
static void cudss_klu_t1_mos_gather_add_rhs_impl(KLUmatrix *km, int node, const double *src_ptr)
{ (void) km; (void) node; (void) src_ptr; }
static int cudss_klu_t1_mos_gather_finalize_impl(KLUmatrix *km, int has_b4v5, int has_b4)
{ (void) km; (void) has_b4v5; (void) has_b4; return -1; }
static void cudss_klu_t1_mos_gather_execute_impl(KLUmatrix *km, double *ckt_rhs, const double *v_cur, double ag0, int is_pred)
{ (void) km; (void) ckt_rhs; (void) v_cur; (void) ag0; (void) is_pred; }
static int cudss_klu_t1_mos_gather_prepare_impl(
    KLUmatrix *km, double *ckt_rhs, const double *v_cur, double ag0, int is_pred,
    void *storage_buf, size_t storage_bytes)
{
    (void) km; (void) ckt_rhs; (void) v_cur; (void) ag0; (void) is_pred;
    (void) storage_buf; (void) storage_bytes;
    return 0;
}
static void cudss_klu_t1_mos_gather_omp_work_impl(void *storage_buf)
{ (void) storage_buf; }
static void cudss_klu_t1_mos_gather_finish_impl(void *storage_buf)
{ (void) storage_buf; }
static int cudss_klu_t1_mos_gather_flags_impl(KLUmatrix *km, int *has_b4v5, int *has_b4)
{
    (void) km;
    if (has_b4v5) *has_b4v5 = 0;
    if (has_b4)   *has_b4   = 0;
    return 0;
}
static void cudss_klu_t1_preassemble_linear_impl(KLUmatrix *km, double ag0)
{ (void) km; (void) ag0; }

#endif /* NGSPICE_CUDSS */
#endif /* NGSPICE_ACCELERATE_KLU_HOOK_H */
