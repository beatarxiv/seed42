/*
 * rseed_scan: exhaustive search of R's whole seed space for a published sequence.
 *
 * Question it answers: are these n numbers, in this order, a monotone transform
 * of the first draws of some R session (Mersenne-Twister, default settings)?
 *
 * Two facts make the search exhaustive and cheap.
 *
 * 1. R has only 2^32 starting states. set.seed(s) and an unseeded session both go
 *    through RNG_Init(kind, Int32 seed) in src/main/RNG.c; the unseeded case passes
 *    TimeToSeed(), an unsigned int. So every fresh R session starts in one of 2^32
 *    states, whether or not set.seed was called.
 *
 * 2. RNG_Init fills the 624-word state with a plain LCG (x <- 69069 x + 1), so
 *    state word k is an affine function of the seed. Output k of the first block
 *    needs only words k, k+1 and k+397, which costs O(1) per output: no 624-word
 *    initialisation per seed.
 *
 * Matching uses rank order only. If x = g(z) with g monotone (a + b z, exp(a + b z),
 * qgamma(pnorm(z)), ...) then the ranks of x equal the ranks of the underlying
 * uniforms, so neither g nor qnorm is needed, and rounding only creates ties,
 * which are skipped. n values carry log2(n!) bits; the chance that a wrong seed
 * survives n values is 2/n! (increasing or decreasing g).
 *
 * Usage: rseed_scan <values.txt> [draws_per_value=2] [max_offset=0] [seed_lo seed_hi]
 *   draws_per_value: 2 for rnorm (inversion uses two uniforms), 1 for runif and
 *                    anything computed as q<dist>(runif(n)).
 *   max_offset:      also try sequences starting 1..max_offset values into the stream.
 *   seed_lo seed_hi: scan only seeds in [seed_lo, seed_hi), as unsigned 32-bit values
 *                    (default: all 2^32).
 *
 * Output: one line per surviving (seed, offset, direction), then the survival
 * histogram (how many seeds were still consistent after m values).
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define MT_M 397
#define MT_FIRST_HALF 227 /* N - M: outputs below this index need only the seed LCG */
#define MAX_N 110
#define MAX_HITS 4096

typedef struct { uint32_t a, c; } affine32; /* x -> a*x + c (mod 2^32) */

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

typedef struct {
    int n;
    int below[MAX_N]; /* index of the largest earlier value strictly below x[i], or -1 */
    int above[MAX_N]; /* index of the smallest earlier value strictly above x[i], or -1 */
} rank_pattern;

static rank_pattern build_pattern(const double *x, int n) {
    rank_pattern p;
    p.n = n;
    for (int i = 0; i < n; i++) {
        p.below[i] = p.above[i] = -1;
        for (int j = 0; j < i; j++) {
            if (x[j] < x[i] && (p.below[i] < 0 || x[j] > x[p.below[i]])) p.below[i] = j;
            if (x[j] > x[i] && (p.above[i] < 0 || x[j] < x[p.above[i]])) p.above[i] = j;
        }
    }
    return p;
}

typedef struct { uint32_t seed; int offset; int decreasing; } hit;

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <values.txt> [draws_per_value=2] [max_offset=0] [seed_lo seed_hi]\n", argv[0]);
        return 2;
    }
    int dpv = argc > 2 ? atoi(argv[2]) : 2;
    int max_offset = argc > 3 ? atoi(argv[3]) : 0;
    const int64_t seed_lo = argc > 5 ? strtoll(argv[4], NULL, 10) : 0;
    const int64_t seed_hi = argc > 5 ? strtoll(argv[5], NULL, 10) : (INT64_C(1) << 32);
    if (seed_lo < 0 || seed_hi > (INT64_C(1) << 32) || seed_lo >= seed_hi) {
        fprintf(stderr, "need 0 <= seed_lo < seed_hi <= 2^32\n");
        return 2;
    }
    if (dpv != 1 && dpv != 2) { fprintf(stderr, "draws_per_value must be 1 or 2\n"); return 2; }

    double x[MAX_N];
    int n = 0;
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror(argv[1]); return 2; }
    while (n < MAX_N && fscanf(f, "%lf", &x[n]) == 1) n++;
    fclose(f);
    if (n < 3) { fprintf(stderr, "need at least 3 values\n"); return 2; }
    if ((max_offset + n) * dpv + 1 >= MT_FIRST_HALF) {
        fprintf(stderr, "offset + n too large for the first-block shortcut\n");
        return 2;
    }

    const rank_pattern pat = build_pattern(x, n);
    /* mt[0] is the 52nd LCG iterate of the seed: 50 scrambling steps, one for the
       position slot i_seed[0], one for mt[0]. */
    const affine32 to_mt0 = lcg_power(52);
    const affine32 jump_m = lcg_power(MT_M);
    const int n_out = (max_offset + n) * dpv;

    uint64_t survive[MAX_N + 1] = {0};
    hit hits[MAX_HITS];
    int n_hits = 0;
    double t0 = omp_get_wtime();

#pragma omp parallel for schedule(static) reduction(+ : survive[:MAX_N + 1])
    for (int64_t s64 = seed_lo; s64 < seed_hi; s64++) {
        const uint32_t seed = (uint32_t)s64;
        uint32_t out[MT_FIRST_HALF];
        uint64_t key[MAX_N];
        uint32_t w = to_mt0.a * seed + to_mt0.c; /* mt[k] for the next output k */
        int filled = 0;

        for (int off = 0; off <= max_offset; off++) {
            int inc = 1, dec = 1, m = 0;
            for (; m < n && (inc || dec); m++) {
                const int need = (off + m + 1) * dpv;
                while (filled < need && filled < n_out) {
                    const uint32_t next = 69069u * w + 1u;
                    const uint32_t y = (w & 0x80000000u) | (next & 0x7fffffffu);
                    const uint32_t far = jump_m.a * w + jump_m.c; /* mt[k + 397] */
                    out[filled++] = temper(far ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u));
                    w = next;
                }
                const int k = (off + m) * dpv;
                /* rnorm: u = (floor(2^27 u1) + u2) / 2^27, so (u1 >> 5, u2) orders it. */
                key[m] = dpv == 2 ? ((uint64_t)(out[k] >> 5) << 32) | out[k + 1]
                                  : (uint64_t)out[k];
                const int b = pat.below[m], a = pat.above[m];
                if (b >= 0) { inc &= key[m] > key[b]; dec &= key[m] < key[b]; }
                if (a >= 0) { inc &= key[m] < key[a]; dec &= key[m] > key[a]; }
                if (!(inc || dec)) break;
            }
            /* m values were consistent before the first violation (m == n: all). */
            if (off == 0) for (int i = 0; i <= m; i++) survive[i]++;
            if (m == n) {
#pragma omp critical
                if (n_hits < MAX_HITS) hits[n_hits++] = (hit){seed, off, dec && !inc};
            }
        }
    }
    double dt = omp_get_wtime() - t0;

    for (int i = 0; i < n_hits; i++)
        printf("HIT seed=%" PRIu32 " (as set.seed: %" PRId32 ") offset=%d direction=%s\n",
               hits[i].seed, (int32_t)hits[i].seed, hits[i].offset,
               hits[i].decreasing ? "decreasing" : "increasing");
    const double n_seeds = (double)(seed_hi - seed_lo);
    printf("hits=%d seeds=%.0f offsets=%d n=%d seconds=%.1f threads=%d\n",
           n_hits, n_seeds, max_offset + 1, n, dt, omp_get_max_threads());
    printf("# m  seeds_consistent_with_first_m_values  expected_2*seeds/m!\n");
    double fact = 1.0;
    for (int m = 1; m <= n; m++) {
        fact *= m;
        double expect = m < 2 ? n_seeds : 2.0 * n_seeds / fact;
        printf("%3d %12" PRIu64 " %14.4g\n", m, survive[m], expect);
    }
    return n_hits > 0 ? 0 : 1;
}
