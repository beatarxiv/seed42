/*
 * numpy_index: test many published sequences against every 32-bit NumPy legacy seed.
 *
 * Streams covered, for np.random.seed(s) / RandomState(s) with 0 <= s < 2^32:
 *   uniform: random_sample / rand / uniform, one 53-bit double per value. MATLAB's
 *            rand after rng(s) is the same stream, so that is covered too.
 *   normal:  standard_normal / randn / normal (legacy polar method).
 *
 * Unlike R, the seeding is not affine, so there is no shortcut: each seed pays for
 * a full 624-word initialisation. In return the scanner looks at every starting
 * position in the first `blocks` blocks of 624 words (312 uniforms per block,
 * about 245 normals), so a sequence need not start at the top of the stream.
 *
 * NumPy's default_rng and an unseeded legacy generator take OS entropy and are
 * outside this search.
 *
 * A hit is a candidate, not a proof: confirm by replaying the generator and
 * reproducing the published numbers at their printed rounding.
 *
 * Usage: numpy_index <seqs.txt> [min_bits=72] [blocks=1] [seed_lo seed_hi]
 */
#include <omp.h>

#include "seqindex.h"

#define MT_N 624
#define MT_M 397
#define MAX_BLOCKS 8

static inline void init_genrand(uint32_t *mt, uint32_t seed) {
    mt[0] = seed;
    for (int i = 1; i < MT_N; i++) mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (uint32_t)i;
}

static inline uint32_t twist(uint32_t hi, uint32_t lo) {
    const uint32_t y = (hi & 0x80000000u) | (lo & 0x7fffffffu);
    return (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
}

/* Advance the state by one block and write its 624 tempered outputs. */
static inline void next_block(uint32_t *mt, uint32_t *out) {
    int i = 0;
    for (; i < MT_N - MT_M; i++) mt[i] = mt[i + MT_M] ^ twist(mt[i], mt[i + 1]);
    for (; i < MT_N - 1; i++) mt[i] = mt[i + MT_M - MT_N] ^ twist(mt[i], mt[i + 1]);
    mt[MT_N - 1] = mt[MT_M - 1] ^ twist(mt[MT_N - 1], mt[0]);
    for (i = 0; i < MT_N; i++) {
        uint32_t y = mt[i];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= y >> 18;
        out[i] = y;
    }
}

static inline uint64_t double_key(double d) { /* order-preserving map to uint64 */
    uint64_t u;
    memcpy(&u, &d, sizeof u);
    return (u >> 63) ? ~u : (u | UINT64_C(0x8000000000000000));
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <seqs.txt> [min_bits=72] [blocks=1] [seed_lo seed_hi]\n", argv[0]);
        return 2;
    }
    const double min_bits = argc > 2 ? atof(argv[2]) : 72.0;
    const int blocks = argc > 3 ? atoi(argv[3]) : 1;
    const int64_t seed_lo = argc > 5 ? strtoll(argv[4], NULL, 10) : 0;
    const int64_t seed_hi = argc > 5 ? strtoll(argv[5], NULL, 10) : (INT64_C(1) << 32);
    if (blocks < 1 || blocks > MAX_BLOCKS) { fprintf(stderr, "blocks must be 1..%d\n", MAX_BLOCKS); return 2; }
    if (seed_lo < 0 || seed_hi > (INT64_C(1) << 32) || seed_lo >= seed_hi) {
        fprintf(stderr, "need 0 <= seed_lo < seed_hi <= 2^32\n");
        return 2;
    }

    const seq_index ix = seq_load(argv[1], min_bits, MAX_N);
    fprintf(stderr, "sequences=%d entries=%zu skipped_short=%d skipped_ties=%d min_bits=%.0f blocks=%d threads=%d\n",
            n_seqs, n_entries, ix.skipped_short, ix.skipped_ties, min_bits, blocks, omp_get_max_threads());

    const int n_words = MT_N * blocks;
    uint64_t n_hits = 0, n_candidates = 0;
    const double t0 = omp_get_wtime();

#pragma omp parallel reduction(+ : n_hits, n_candidates)
    {
        uint32_t mt[MT_N];
        uint32_t *out = malloc((size_t)n_words * sizeof *out);
        uint64_t *key[2];
        key[0] = malloc((size_t)(n_words / 2) * sizeof(uint64_t)); /* uniform */
        key[1] = malloc((size_t)(n_words / 2 + 2) * sizeof(uint64_t)); /* normal */

#pragma omp for schedule(dynamic, 1 << 12)
        for (int64_t s64 = seed_lo; s64 < seed_hi; s64++) {
            const uint32_t seed = (uint32_t)s64;
            init_genrand(mt, seed);
            for (int b = 0; b < blocks; b++) next_block(mt, out + b * MT_N);

            int count[2];
            /* uniform: (a >> 5) * 2^26 + (b >> 6), a 53-bit integer, orders the double */
            count[0] = n_words / 2;
            for (int i = 0; i < count[0]; i++)
                key[0][i] = ((uint64_t)(out[2 * i] >> 5) << 26) | (out[2 * i + 1] >> 6);
            /* normal: legacy polar method; an accepted pair gives f*x2 then f*x1 */
            count[1] = 0;
            for (int w = 0; w + 4 <= n_words; w += 4) {
                const double u1 = ((out[w] >> 5) * 67108864.0 + (out[w + 1] >> 6)) / 9007199254740992.0;
                const double u2 = ((out[w + 2] >> 5) * 67108864.0 + (out[w + 3] >> 6)) / 9007199254740992.0;
                const double x1 = 2.0 * u1 - 1.0, x2 = 2.0 * u2 - 1.0;
                const double r2 = x1 * x1 + x2 * x2;
                if (r2 >= 1.0 || r2 == 0.0) continue;
                const double f = sqrt(-2.0 * log(r2) / r2);
                key[1][count[1]++] = double_key(f * x2);
                key[1][count[1]++] = double_key(f * x1);
            }

            for (int st = 0; st < 2; st++) {
                const uint64_t *k = key[st];
                for (int p = 0; p + PREFIX <= count[st]; p++) {
                    const uint32_t c = code_of_keys(k + p);
                    for (uint32_t e = ix.start[c]; e < ix.start[c + 1]; e++) {
                        const sequence *s = &seqs[entries[e].seq];
                        if (p + s->n_check > count[st]) continue;
                        n_candidates++;
                        if (!seq_check(s, entries[e].decreasing, k + p)) continue;
                        n_hits++;
#pragma omp critical
                        {
                            printf("HIT %s seed=%" PRIu32 " stream=%s offset=%d direction=%s n_check=%d bits=%.0f\n",
                                   s->id, seed, st ? "standard_normal" : "random_sample", p,
                                   entries[e].decreasing ? "decreasing" : "increasing", s->n_check, s->bits);
                            fflush(stdout);
                        }
                    }
                }
            }
        }
        free(out);
        free(key[0]);
        free(key[1]);
    }
    const double dt = omp_get_wtime() - t0;
    printf("DONE hits=%" PRIu64 " candidates=%" PRIu64 " seeds=%.0f sequences=%d blocks=%d seconds=%.1f threads=%d\n",
           n_hits, n_candidates, (double)(seed_hi - seed_lo), n_seqs, blocks, dt, omp_get_max_threads());
    return 0;
}
