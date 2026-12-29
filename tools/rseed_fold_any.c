/*
 * rseed_fold_any.c: Exact all-centers folded scanner across R's 2^32 seeds.
 *
 * Covers any monotone function of |z - c| for any real fold center c in (-inf, +inf):
 *   - abs(a + b * z)          (c = -a/b, increasing)
 *   - a + b * abs(z - c)      (increasing if b > 0, decreasing if b < 0)
 *   - a + b * (z - c)^2       (increasing if b > 0, decreasing if b < 0)
 *   - exp(|z - c|), etc.
 * Supports both R's rnorm (Inversion, 2 words/draw) and runif (1 word/draw),
 * from offset 0 (plus all LCG shifts staying within the first 227 words).
 *
 * Mathematical insight:
 *   For 9 draws z[0..8], as c sweeps (-inf, +inf), the rank order of |z[i] - c|
 *   changes only when c crosses one of the C(9, 2) = 36 midpoints (z[i] + z[j])/2.
 *   Crossing (z[i] + z[j])/2 (with z[i] < z[j]) swaps only the relative order of
 *   (i, j), which changes the inversion-table 9-code by an exact constant:
 *       delta = (i < j) ? -WEIGHT[j] : +WEIGHT[i].
 *   Thus all <= 37 distinct 9-codes per seed are enumerated in O(1) per step
 *   after merging 8 already-sorted runs of total length 36.
 *
 *   On a 9-code hit, full exact verification intersects the half-line constraints
 *   |z[u] - c| < |z[v] - c|  <=>  (z[v] > z[u] ? c < (z[u]+z[v])/2 : c > (z[u]+z[v])/2)
 *   lazily across m = 1 .. n_check - 1. A valid center c exists iff c_lo < c_hi.
 *
 * Build (from tools/):
 *   make rseed_fold_any
 *   # or: gcc -O3 -fopenmp -Wall -Wextra -o rseed_fold_any rseed_fold_any.c -lm
 *
 * Usage:
 *   rseed_fold_any <seqs.txt> [stream=rnorm|runif|both] [min_bits=64] [seed_lo seed_hi]
 */

#include <inttypes.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "seqindex.h"

#define MT_N 624
#define MT_M 397
#define FAST_WORDS 227
#define MAX_DRAWS MAX_N
#define MAX_WORDS (2 * MAX_DRAWS)

_Static_assert(MAX_WORDS <= MT_N - 1, "generator computes words 0..622 only");

typedef struct { uint32_t a, c; } affine32;

static affine32 lcg_power(unsigned steps) {
    affine32 r = {1u, 0u};
    for (unsigned i = 0; i < steps; i++) {
        r.a *= 69069u;
        r.c = r.c * 69069u + 1u;
    }
    return r;
}

static inline uint32_t temper(uint32_t y) {
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

/* Exact Wichura AS241 (matches R's qnorm5 and Python's statistics.NormalDist.inv_cdf). */
static inline double qnorm_exact(double p) {
    const double q = p - 0.5;
    if (fabs(q) <= 0.425) {
        const double r = 0.180625 - q * q;
        const double num = (((((((2.5090809287301226727e+3 * r +
                                  3.3430575583588128105e+4) * r +
                                  6.7265770927008700853e+4) * r +
                                  4.5921953931549871457e+4) * r +
                                  1.3731693765509461125e+4) * r +
                                  1.9715909503065514427e+3) * r +
                                  1.3314166789178437745e+2) * r +
                                  3.3871328727963666080e+0) * q;
        const double den = (((((((5.2264952788528545610e+3 * r +
                                  2.8729085735721942674e+4) * r +
                                  3.9307895800092710610e+4) * r +
                                  2.1213794301586595867e+4) * r +
                                  5.3941960214247511077e+3) * r +
                                  6.8718700749205790830e+2) * r +
                                  4.2313330701600911252e+1) * r +
                                  1.0);
        return num / den;
    }
    double r = (q <= 0.0) ? p : (1.0 - p);
    r = sqrt(-log(r));
    double num, den;
    if (r <= 5.0) {
        r -= 1.6;
        num = (((((((7.74545014278341407640e-4 * r +
                     2.27238449892691845833e-2) * r +
                     2.41780725177450611770e-1) * r +
                     1.27045825245236838258e+0) * r +
                     3.64784832476320460504e+0) * r +
                     5.76949722146069140550e+0) * r +
                     4.63033784615654529590e+0) * r +
                     1.42343711074968357734e+0);
        den = (((((((1.05075007164441684324e-9 * r +
                     5.47593808499534494600e-4) * r +
                     1.51986665636164571966e-2) * r +
                     1.48103976427480074590e-1) * r +
                     6.89767334985100004550e-1) * r +
                     1.67638483018380384940e+0) * r +
                     2.05319162663775882187e+0) * r +
                     1.0);
    } else {
        r -= 5.0;
        num = (((((((2.01033439929228813265e-7 * r +
                     2.71155556874348757815e-5) * r +
                     1.24266094738807843860e-3) * r +
                     2.65321895265761230930e-2) * r +
                     2.96560571828504891230e-1) * r +
                     1.78482653991729133580e+0) * r +
                     5.46378491116411436990e+0) * r +
                     6.65790464350110377720e+0);
        den = (((((((2.04426310338993978564e-15 * r +
                     1.42151175831644588870e-7) * r +
                     1.84631831751005468180e-5) * r +
                     7.86869131145613259100e-4) * r +
                     1.48753612908506148525e-2) * r +
                     1.36929880922735805310e-1) * r +
                     5.99832206555887937690e-1) * r +
                     1.0);
    }
    const double x = num / den;
    return (q < 0.0) ? -x : x;
}

static inline double r_unif_from_word(uint32_t w) {
    const double v = (double)w * 2.3283064365386963e-10;
    if (v <= 0.0) return 0.5 * 2.328306437080797e-10;
    if (1.0 - v <= 0.0) return 1.0 - 0.5 * 2.328306437080797e-10;
    return v;
}

static inline double r_rnorm_from_words(uint32_t w0, uint32_t w1) {
    const double u = (double)(w0 >> 5) + r_unif_from_word(w1);
    return qnorm_exact(u * (1.0 / 134217728.0));
}

static inline uint64_t double_to_ord(double d) {
    uint64_t u;
    memcpy(&u, &d, sizeof u);
    const uint64_t mask = (u >> 63) ? ~UINT64_C(0) : (UINT64_C(1) << 63);
    return u ^ mask;
}

static const int32_t DELTA_TAB[16] = {
    -1, -2, -6, -24, -120, -720, -5040, -40320,
    +1, +2, +6, +24, +120, +720, +5040, +40320
};

/* Per-sequence exact incremental constraint lists (handles arbitrary ties exactly). */
typedef struct {
    char id[24];
    int n_check;
    int n_full;
    float bits;
    uint16_t below_off[MAX_N];
    uint8_t  below_cnt[MAX_N];
    uint16_t above_off[MAX_N];
    uint8_t  above_cnt[MAX_N];
    uint8_t *adj; /* pool of earlier indices j < m */
} fold_seq;

static fold_seq *fseqs;
static uint64_t bitmap9[(N_CODES + 63) / 64];

static void build_fold_seqs(const char *path) {
    fseqs = calloc((size_t)n_seqs, sizeof *fseqs);
    if (!fseqs) { perror("calloc"); exit(2); }

    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(2); }
    char *line = malloc(LINE_MAX_BYTES);
    if (!line) { perror("malloc"); exit(2); }
    int idx = 0;
    while (fgets(line, LINE_MAX_BYTES, f)) {
        char *save = NULL, *tok = strtok_r(line, " \t\r\n", &save);
        if (!tok) continue;
        char id[24];
        snprintf(id, sizeof id, "%s", tok);
        double x[MAX_N];
        int n = 0;
        while (n < MAX_N && (tok = strtok_r(NULL, " \t\r\n", &save))) x[n++] = strtod(tok, NULL);
        if (n < 15) continue;

        /* Align with seqs[idx] (seq_load skips prefixes with > MAX_VARIANTS ties). */
        if (idx >= n_seqs || strcmp(seqs[idx].id, id) != 0) continue;

        fold_seq *fs = &fseqs[idx];
        memcpy(fs->id, id, sizeof id);
        fs->n_check = seqs[idx].n_check;
        fs->n_full = n;
        fs->bits = seqs[idx].bits;

        /* Precompute immediate-below and immediate-above earlier positions for each m. */
        size_t cap = (size_t)n * 4 + 16, len = 0;
        uint8_t *adj = malloc(cap);
        if (!adj) { perror("malloc"); exit(2); }

        for (int m = 0; m < n; m++) {
            double best_lo = -INFINITY, best_hi = INFINITY;
            int has_lo = 0, has_hi = 0;
            for (int j = 0; j < m; j++) {
                if (x[j] < x[m] && (!has_lo || x[j] > best_lo)) { best_lo = x[j]; has_lo = 1; }
                if (x[j] > x[m] && (!has_hi || x[j] < best_hi)) { best_hi = x[j]; has_hi = 1; }
            }
            fs->below_off[m] = (uint16_t)len;
            int cnt = 0;
            if (has_lo) {
                for (int j = 0; j < m; j++) {
                    if (x[j] == best_lo) {
                        if (len == cap) { cap *= 2; adj = realloc(adj, cap); }
                        adj[len++] = (uint8_t)j;
                        cnt++;
                    }
                }
            }
            fs->below_cnt[m] = (uint8_t)cnt;

            fs->above_off[m] = (uint16_t)len;
            cnt = 0;
            if (has_hi) {
                for (int j = 0; j < m; j++) {
                    if (x[j] == best_hi) {
                        if (len == cap) { cap *= 2; adj = realloc(adj, cap); }
                        adj[len++] = (uint8_t)j;
                        cnt++;
                    }
                }
            }
            fs->above_cnt[m] = (uint8_t)cnt;
        }
        fs->adj = adj;
        idx++;
    }
    fclose(f);
    free(line);
    if (idx != n_seqs) {
        fprintf(stderr, "internal mismatch: built %d fold_seqs vs %d seqs\n", idx, n_seqs);
        exit(2);
    }

    memset(bitmap9, 0, sizeof bitmap9);
    for (size_t i = 0; i < n_entries; i++) {
        const uint32_t c = entries[i].code;
        bitmap9[c >> 6] |= (UINT64_C(1) << (c & 63));
    }
}

typedef struct {
    uint32_t seed, w, far;
    int filled;
    uint32_t raw[MAX_WORDS], out[MAX_WORDS];
    int stream; /* 1 = rnorm, 0 = runif */
    int ndraws;
    double z[MAX_DRAWS];
} fctx;

static affine32 TO_MT0, JUMP_M;

static inline void fctx_reset(fctx *C, uint32_t seed) {
    C->seed = seed;
    C->w = TO_MT0.a * seed + TO_MT0.c;
    C->far = JUMP_M.a * C->w + JUMP_M.c;
    C->filled = 0;
}

static inline void fctx_fill_words(fctx *C, int need) {
    while (C->filled < need) {
        const int j = C->filled;
        const uint32_t xj = C->w;
        const uint32_t xj1 = 69069u * xj + 1u;
        const uint32_t xf = (j < FAST_WORDS) ? C->far : C->raw[j - FAST_WORDS];
        const uint32_t y = (xj & 0x80000000u) | (xj1 & 0x7fffffffu);
        const uint32_t r = xf ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        C->raw[j] = r;
        C->out[j] = temper(r);
        C->w = xj1;
        C->far = 69069u * C->far + 1u;
        C->filled = j + 1;
    }
}

static inline double fctx_get_draw(fctx *C, int m) {
    while (C->ndraws <= m) {
        const int k = C->ndraws;
        if (C->stream) {
            fctx_fill_words(C, 2 * k + 2);
            C->z[k] = r_rnorm_from_words(C->out[2 * k], C->out[2 * k + 1]);
        } else {
            fctx_fill_words(C, k + 1);
            C->z[k] = r_unif_from_word(C->out[k]);
        }
        C->ndraws = k + 1;
    }
    return C->z[m];
}

/* Enforce |za - c| < |zb - c|. Returns 1 if (c_lo, c_hi) remains nonempty. */
static inline int enforce_lt(double za, double zb, double *c_lo, double *c_hi) {
    if (zb > za) {
        const double mid = 0.5 * (za + zb);
        if (mid < *c_hi) *c_hi = mid;
        return *c_lo < *c_hi;
    } else if (zb < za) {
        const double mid = 0.5 * (za + zb);
        if (mid > *c_lo) *c_lo = mid;
        return *c_lo < *c_hi;
    }
    return 0;
}

static inline int check_pos_m(const fold_seq *fs, int dec, int m, const double *z,
                              double *c_lo, double *c_hi) {
    const double zm = z[m];
    const uint8_t *bp = fs->adj + fs->below_off[m];
    const int bc = fs->below_cnt[m];
    if (!dec) {
        for (int i = 0; i < bc; i++)
            if (!enforce_lt(z[bp[i]], zm, c_lo, c_hi)) return 0;
    } else {
        for (int i = 0; i < bc; i++)
            if (!enforce_lt(zm, z[bp[i]], c_lo, c_hi)) return 0;
    }
    const uint8_t *ap = fs->adj + fs->above_off[m];
    const int ac = fs->above_cnt[m];
    if (!dec) {
        for (int i = 0; i < ac; i++)
            if (!enforce_lt(zm, z[ap[i]], c_lo, c_hi)) return 0;
    } else {
        for (int i = 0; i < ac; i++)
            if (!enforce_lt(z[ap[i]], zm, c_lo, c_hi)) return 0;
    }
    return 1;
}

static int verify_fold(fctx *C, const fold_seq *fs, int dec,
                       double *out_lo, double *out_hi,
                       int *out_full_ok, double *out_full_lo, double *out_full_hi) {
    double c_lo = -INFINITY, c_hi = INFINITY;
    for (int m = 1; m < PREFIX; m++) {
        if (!check_pos_m(fs, dec, m, C->z, &c_lo, &c_hi)) return 0;
    }
    for (int m = PREFIX; m < fs->n_check; m++) {
        (void)fctx_get_draw(C, m);
        if (!check_pos_m(fs, dec, m, C->z, &c_lo, &c_hi)) return 0;
    }
    *out_lo = c_lo;
    *out_hi = c_hi;

    /* Extend as far as possible up to fs->n_full. */
    double flo = c_lo, fhi = c_hi;
    int full_ok = fs->n_check;
    for (int m = fs->n_check; m < fs->n_full; m++) {
        (void)fctx_get_draw(C, m);
        if (!check_pos_m(fs, dec, m, C->z, &flo, &fhi)) break;
        full_ok = m + 1;
    }
    *out_full_ok = full_ok;
    *out_full_lo = flo;
    *out_full_hi = fhi;
    return 1;
}

static inline void merge_u64(const uint64_t *a, int na, const uint64_t *b, int nb, uint64_t *dst) {
    int i = 0, j = 0, k = 0;
    while (i < na && j < nb) {
        if (a[i] <= b[j]) dst[k++] = a[i++];
        else              dst[k++] = b[j++];
    }
    while (i < na) dst[k++] = a[i++];
    while (j < nb) dst[k++] = b[j++];
}

/* Sweep all <= 37 distinct fold-center 9-codes for C->z[0..8]. */
static void scan_seed_stream(fctx *C, const uint32_t *start,
                             uint64_t *n_hits, uint64_t *n_candidates) {
    const double *z = C->z;

    /* Initial 9-code at c = -inf (increasing z). */
    uint32_t code = 0;
    for (int i = 1; i < PREFIX; i++) {
        uint32_t cnt = 0;
        const double zi = z[i];
        for (int j = 0; j < i; j++) cnt += (z[j] < zi);
        code += cnt * WEIGHT[i];
    }

    /* Sort 9 draws by value (insertion sort). */
    double zs[PREFIX];
    int ord[PREFIX];
    for (int i = 0; i < PREFIX; i++) {
        const double v = z[i];
        int j = i;
        while (j > 0 && zs[j - 1] > v) {
            zs[j] = zs[j - 1];
            ord[j] = ord[j - 1];
            j--;
        }
        zs[j] = v;
        ord[j] = i;
    }

    /* Build 8 already-sorted runs of lengths 8, 7, 6, 5, 4, 3, 2, 1. */
    uint64_t r0[8], r1[7], r2[6], r3[5], r4[4], r5[3], r6[2], r7[1];
    uint64_t *runs[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    for (int p = 0; p < 8; p++) {
        const double zp = zs[p];
        const int a = ord[p];
        uint64_t *rp = runs[p];
        for (int q = p + 1; q < 9; q++) {
            const int b = ord[q];
            const uint64_t idx = (a < b) ? (uint64_t)(b - 1) : (uint64_t)(8 + a - 1);
            rp[q - p - 1] = (double_to_ord(zp + zs[q]) & ~UINT64_C(0xF)) | idx;
        }
    }

    /* Merge 8 sorted runs -> 4 of len 9 -> 2 of len 18 -> 1 of len 36. */
    uint64_t t0[9], t1[9], t2[9], t3[9];
    merge_u64(r0, 8, r7, 1, t0);
    merge_u64(r1, 7, r6, 2, t1);
    merge_u64(r2, 6, r5, 3, t2);
    merge_u64(r3, 5, r4, 4, t3);

    uint64_t u0[18], u1[18], mid[36];
    merge_u64(t0, 9, t1, 9, u0);
    merge_u64(t2, 9, t3, 9, u1);
    merge_u64(u0, 18, u1, 18, mid);

    /* Avoid duplicate reports per (seed, stream) when a sequence has ties in its prefix. */
    uint64_t reported_mask = 0;

    for (int step = 0; step <= 36; step++) {
        if (__builtin_expect((bitmap9[code >> 6] >> (code & 63)) & 1ULL, 0)) {
            for (uint32_t e = start[code]; e < start[code + 1]; e++) {
                const uint32_t sq = entries[e].seq;
                const int dec = entries[e].decreasing;
                const unsigned bit_id = (sq << 1) | (unsigned)dec;
                if (bit_id < 64 && ((reported_mask >> bit_id) & 1ULL)) continue;
                (*n_candidates)++;
                double c_lo, c_hi, flo, fhi;
                int full_ok;
                if (verify_fold(C, &fseqs[sq], dec, &c_lo, &c_hi, &full_ok, &flo, &fhi)) {
                    if (bit_id < 64) reported_mask |= (UINT64_C(1) << bit_id);
                    (*n_hits)++;
#pragma omp critical
                    {
                        printf("HIT %s seed=%" PRIu32 " set.seed=%" PRId32 " stream=%s direction=%s "
                               "n_check=%d n_full=%d/%d bits=%.1f c_lo=%.12g c_hi=%.12g "
                               "full_c_lo=%.12g full_c_hi=%.12g\n",
                               fseqs[sq].id, C->seed, (int32_t)C->seed,
                               C->stream ? "rnorm" : "runif",
                               dec ? "decreasing" : "increasing",
                               fseqs[sq].n_check, full_ok, fseqs[sq].n_full, fseqs[sq].bits,
                               c_lo, c_hi, flo, fhi);
                        fflush(stdout);
                    }
                }
            }
        }
        if (step < 36) {
            code = (uint32_t)((int32_t)code + DELTA_TAB[mid[step] & 0xF]);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2 || argc == 5 || argc > 6) {
        fprintf(stderr,
                "usage: %s <seqs.txt> [stream=rnorm|runif|both] [min_bits=64] [seed_lo seed_hi]\n",
                argv[0]);
        return 2;
    }
    const char *seq_path = argv[1];
    int do_rnorm = 1, do_runif = 0;
    if (argc > 2) {
        if (strcmp(argv[2], "rnorm") == 0) { do_rnorm = 1; do_runif = 0; }
        else if (strcmp(argv[2], "runif") == 0) { do_rnorm = 0; do_runif = 1; }
        else if (strcmp(argv[2], "both") == 0) { do_rnorm = 1; do_runif = 1; }
        else { fprintf(stderr, "invalid stream '%s' (use rnorm|runif|both)\n", argv[2]); return 2; }
    }
    const double min_bits = argc > 3 ? atof(argv[3]) : 64.0;
    const int64_t seed_lo = argc > 5 ? strtoll(argv[4], NULL, 10) : 0;
    const int64_t seed_hi = argc > 5 ? strtoll(argv[5], NULL, 10) : (INT64_C(1) << 32);
    if (seed_lo < 0 || seed_hi > (INT64_C(1) << 32) || seed_lo >= seed_hi) {
        fprintf(stderr, "need 0 <= seed_lo < seed_hi <= 2^32\n");
        return 2;
    }

    const seq_index ix = seq_load(seq_path, min_bits, (FAST_WORDS - 2) / 2);
    build_fold_seqs(seq_path);
    const uint32_t *start = ix.start;

    fprintf(stderr,
            "rseed_fold_any: sequences=%d entries=%zu skipped_short=%d skipped_ties=%d "
            "stream=%s min_bits=%.0f range=[%" PRId64 ", %" PRId64 ") threads=%d\n",
            n_seqs, n_entries, ix.skipped_short, ix.skipped_ties,
            (do_rnorm && do_runif) ? "both" : (do_rnorm ? "rnorm" : "runif"),
            min_bits, seed_lo, seed_hi, omp_get_max_threads());

    TO_MT0 = lcg_power(52);
    JUMP_M = lcg_power(MT_M);

    uint64_t n_hits = 0, n_candidates = 0;
    const double t0 = omp_get_wtime();

#pragma omp parallel for schedule(dynamic, 1 << 17) reduction(+ : n_hits, n_candidates)
    for (int64_t s64 = seed_lo; s64 < seed_hi; s64++) {
        fctx C;
        fctx_reset(&C, (uint32_t)s64);

        if (do_rnorm) {
            fctx_fill_words(&C, 2 * PREFIX);
            C.stream = 1;
            C.ndraws = PREFIX;
            for (int i = 0; i < PREFIX; i++) {
                C.z[i] = r_rnorm_from_words(C.out[2 * i], C.out[2 * i + 1]);
            }
            scan_seed_stream(&C, start, &n_hits, &n_candidates);
        }

        if (do_runif) {
            fctx_fill_words(&C, PREFIX);
            C.stream = 0;
            C.ndraws = PREFIX;
            for (int i = 0; i < PREFIX; i++) {
                C.z[i] = r_unif_from_word(C.out[i]);
            }
            scan_seed_stream(&C, start, &n_hits, &n_candidates);
        }
    }

    const double dt = omp_get_wtime() - t0;
    const double nseeds = (double)(seed_hi - seed_lo);
    printf("DONE hits=%" PRIu64 " candidates=%" PRIu64 " seeds=%.0f sequences=%d seconds=%.2f "
           "rate=%.2fM/s threads=%d\n",
           n_hits, n_candidates, nseeds, n_seqs, dt,
           dt > 0 ? (nseeds / dt / 1e6) : 0.0, omp_get_max_threads());
    return 0;
}
