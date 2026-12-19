/*
 * rseed_index: test many published sequences against R's whole seed space in one pass.
 *
 * rseed_scan asks "which seed made this one sequence?" and costs one sweep of 2^32
 * seeds per sequence. This tool turns it round: index every sequence once by the
 * rank pattern of its first 9 values, then stream the seeds past the index. Each
 * seed computes the rank pattern of its own first 9 draws (one for rnorm, one for
 * runif) and looks up which sequences, if any, share it. The cost of a sweep is then
 * nearly independent of how many sequences are being tested.
 *
 * Same facts as rseed_scan.c: R has 2^32 starting states (seeded or not), state word
 * k is an affine function of the seed, and the first 227 outputs need only words
 * k, k+1 and k+397. Matching is by rank order, so any monotone transform of the
 * draws is covered. Because set.seed(69069 s + 1) is the stream of set.seed(s)
 * moved on by one word, a hit at position 0 also covers sequences that start a
 * little way into a session; the reported seed is then one of a family
 * (see seed42/origins.py).
 *
 * A hit here is a candidate, not a proof: it says the first n_check values have
 * the rank order of the draws. Confirm by replaying the generator and reproducing
 * the published numbers at their printed rounding.
 *
 * Usage: rseed_index <seqs.txt> [min_bits=64] [seed_lo seed_hi]
 *   seqs.txt: one sequence per line, "<id> v1 v2 v3 ...", at least 15 values.
 *   min_bits: check the shortest prefix whose rank order carries this many bits
 *             (the whole line if it never does). Shorter prefixes reach sequences
 *             that start deeper into a session.
 *
 * Output: one "HIT" line per candidate, then a summary line.
 */
#include <omp.h>

#include "seqindex.h"

#define MT_M 397
#define MT_FIRST_HALF 227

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

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <seqs.txt> [min_bits=64] [seed_lo seed_hi]\n", argv[0]);
        return 2;
    }
    const double min_bits = argc > 2 ? atof(argv[2]) : 64.0;
    const int64_t seed_lo = argc > 4 ? strtoll(argv[3], NULL, 10) : 0;
    const int64_t seed_hi = argc > 4 ? strtoll(argv[4], NULL, 10) : (INT64_C(1) << 32);
    if (seed_lo < 0 || seed_hi > (INT64_C(1) << 32) || seed_lo >= seed_hi) {
        fprintf(stderr, "need 0 <= seed_lo < seed_hi <= 2^32\n");
        return 2;
    }

    const seq_index ix = seq_load(argv[1], min_bits, (MT_FIRST_HALF - 2) / 2);
    const uint32_t *start = ix.start;

    fprintf(stderr, "sequences=%d entries=%zu skipped_short=%d skipped_ties=%d min_bits=%.0f threads=%d\n",
            n_seqs, n_entries, ix.skipped_short, ix.skipped_ties, min_bits, omp_get_max_threads());

    const affine32 to_mt0 = lcg_power(52);
    const affine32 jump_m = lcg_power(MT_M);
    uint64_t n_hits = 0, n_candidates = 0;
    const double t0 = omp_get_wtime();

#pragma omp parallel for schedule(dynamic, 1 << 18) reduction(+ : n_hits, n_candidates)
    for (int64_t s64 = seed_lo; s64 < seed_hi; s64++) {
        const uint32_t seed = (uint32_t)s64;
        uint32_t out[MT_FIRST_HALF];
        uint32_t w = to_mt0.a * seed + to_mt0.c;
        int filled = 0;
#define FILL(need)                                                              \
        while (filled < (need)) {                                               \
            const uint32_t next = 69069u * w + 1u;                              \
            const uint32_t y = (w & 0x80000000u) | (next & 0x7fffffffu);        \
            const uint32_t far = jump_m.a * w + jump_m.c;                       \
            out[filled++] = temper(far ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u)); \
            w = next;                                                           \
        }
        FILL(2 * PREFIX);
        uint64_t kn[PREFIX], ku[PREFIX];
        for (int i = 0; i < PREFIX; i++) {
            kn[i] = ((uint64_t)(out[2 * i] >> 5) << 32) | out[2 * i + 1]; /* rnorm, inversion */
            ku[i] = out[i];                                              /* runif */
        }
        const uint32_t code[2] = {code_of_keys(ku), code_of_keys(kn)};

        for (int dpv = 1; dpv <= 2; dpv++) {
            const uint32_t c = code[dpv - 1];
            for (uint32_t e = start[c]; e < start[c + 1]; e++) {
                const sequence *s = &seqs[entries[e].seq];
                const int dec = entries[e].decreasing;
                n_candidates++;
                FILL(s->n_check * dpv);
                uint64_t keys[MAX_N];
                for (int m = 0; m < s->n_check; m++)
                    keys[m] = dpv == 2 ? ((uint64_t)(out[2 * m] >> 5) << 32) | out[2 * m + 1]
                                       : (uint64_t)out[m];
                if (seq_check(s, dec, keys)) {
                    n_hits++;
#pragma omp critical
                    {
                        printf("HIT %s seed=%" PRIu32 " set.seed=%" PRId32 " stream=%s direction=%s n_check=%d bits=%.0f\n",
                               s->id, seed, (int32_t)seed, dpv == 2 ? "rnorm" : "runif",
                               dec ? "decreasing" : "increasing", s->n_check, s->bits);
                        fflush(stdout);
                    }
                }
            }
        }
#undef FILL
    }
    const double dt = omp_get_wtime() - t0;
    printf("DONE hits=%" PRIu64 " candidates=%" PRIu64 " seeds=%.0f sequences=%d seconds=%.1f threads=%d\n",
           n_hits, n_candidates, (double)(seed_hi - seed_lo), n_seqs, dt, omp_get_max_threads());
    return 0;
}
