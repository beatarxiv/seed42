/*
 * rseed_deep: test many published sequences against R seeds at every stream position
 * in the first `blocks` blocks of 624 words, not only near the start.
 *
 * rseed_index covers the first couple of hundred words for every seed at almost no
 * cost. This scanner pays for the full Mersenne Twister state per seed, so it reaches
 * data drawn after earlier draws in the same session (a simulation loop, other
 * columns, a burn-in).
 *
 * Streams, for set.seed(s) with the default generators (Mersenne-Twister, Inversion):
 *   runif: one 32-bit word per value, every word offset.
 *   rnorm: two words per value, at both word parities.
 *
 * Two ways to choose seeds:
 *   a range:  rseed_deep <seqs.txt> <min_bits> <blocks> <seed_lo> <seed_hi>
 *   a list:   rseed_deep <seqs.txt> <min_bits> <blocks> @<file of unsigned seeds>
 * The list form is for a dictionary of likely seeds searched very deep.
 *
 * A hit is a candidate, not a proof: confirm by replaying in R at the printed rounding.
 * Sequences too short to carry min_bits are never reported.
 */
#include <omp.h>

#include "seqindex.h"

#define MT_N 624
#define MT_M 397

/* set.seed(s): 50 scrambling steps, one for the position slot, then the 624 words. */
static inline void r_init(uint32_t *mt, uint32_t seed) {
    for (int j = 0; j < 51; j++) seed = 69069u * seed + 1u;
    for (int j = 0; j < MT_N; j++) { seed = 69069u * seed + 1u; mt[j] = seed; }
}

static inline uint32_t twist(uint32_t hi, uint32_t lo) {
    const uint32_t y = (hi & 0x80000000u) | (lo & 0x7fffffffu);
    return (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
}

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

static const char *STREAM[3] = {"runif", "rnorm", "rnorm"};

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <seqs.txt> <min_bits> <blocks> <seed_lo> <seed_hi>\n"
                        "       %s <seqs.txt> <min_bits> <blocks> @<seed file>\n", argv[0], argv[0]);
        return 2;
    }
    const double min_bits = atof(argv[2]);
    const int blocks = atoi(argv[3]);
    if (blocks < 1 || blocks > 4096) { fprintf(stderr, "blocks must be 1..4096\n"); return 2; }

    uint32_t *list = NULL;
    int64_t n_list = 0, seed_lo = 0, seed_hi = 0;
    if (argv[4][0] == '@') {
        FILE *f = fopen(argv[4] + 1, "r");
        if (!f) { perror(argv[4] + 1); return 2; }
        int64_t cap = 1 << 16;
        list = malloc((size_t)cap * sizeof *list);
        unsigned long long v;
        while (fscanf(f, "%llu", &v) == 1) {
            if (n_list == cap) { cap *= 2; list = realloc(list, (size_t)cap * sizeof *list); }
            list[n_list++] = (uint32_t)v;
        }
        fclose(f);
        if (n_list == 0) { fprintf(stderr, "no seeds in list\n"); return 2; }
    } else {
        if (argc < 6) { fprintf(stderr, "need seed_lo and seed_hi\n"); return 2; }
        seed_lo = strtoll(argv[4], NULL, 10);
        seed_hi = strtoll(argv[5], NULL, 10);
        if (seed_lo < 0 || seed_hi > (INT64_C(1) << 32) || seed_lo >= seed_hi) {
            fprintf(stderr, "need 0 <= seed_lo < seed_hi <= 2^32\n");
            return 2;
        }
    }
    const int64_t n_seeds = list ? n_list : seed_hi - seed_lo;

    const seq_index ix = seq_load(argv[1], min_bits, MAX_N);
    int usable = 0;
    for (int i = 0; i < n_seqs; i++) usable += seqs[i].bits >= min_bits;
    fprintf(stderr, "sequences=%d usable=%d entries=%zu skipped_short=%d skipped_ties=%d min_bits=%.0f blocks=%d seeds=%" PRId64 " threads=%d\n",
            n_seqs, usable, n_entries, ix.skipped_short, ix.skipped_ties, min_bits, blocks, n_seeds, omp_get_max_threads());

    const int n_words = MT_N * blocks;
    uint64_t n_hits = 0, n_candidates = 0;
    const double t0 = omp_get_wtime();

#pragma omp parallel reduction(+ : n_hits, n_candidates)
    {
        uint32_t mt[MT_N];
        uint32_t *out = malloc((size_t)n_words * sizeof *out);
        uint64_t *key[3];
        for (int st = 0; st < 3; st++) key[st] = malloc((size_t)n_words * sizeof(uint64_t));

#pragma omp for schedule(dynamic, 64)
        for (int64_t i = 0; i < n_seeds; i++) {
            const uint32_t seed = list ? list[i] : (uint32_t)(seed_lo + i);
            r_init(mt, seed);
            for (int b = 0; b < blocks; b++) next_block(mt, out + b * MT_N);

            int count[3];
            count[0] = n_words; /* runif: the word itself orders the value */
            for (int w = 0; w < n_words; w++) key[0][w] = out[w];
            /* rnorm by inversion: u = (int)(2^27 * unif) + unif, at either word parity */
            for (int par = 0; par < 2; par++) {
                int c = 0;
                for (int w = par; w + 2 <= n_words; w += 2)
                    key[1 + par][c++] = ((uint64_t)(out[w] >> 5) << 32) | out[w + 1];
                count[1 + par] = c;
            }

            for (int st = 0; st < 3; st++) {
                const uint64_t *k = key[st];
                for (int p = 0; p + PREFIX <= count[st]; p++) {
                    const uint32_t c = code_of_keys(k + p);
                    for (uint32_t e = ix.start[c]; e < ix.start[c + 1]; e++) {
                        const sequence *s = &seqs[entries[e].seq];
                        if (s->bits < min_bits || p + s->n_check > count[st]) continue;
                        n_candidates++;
                        if (!seq_check(s, entries[e].decreasing, k + p)) continue;
                        n_hits++;
#pragma omp critical
                        {
                            printf("HIT %s seed=%" PRIu32 " set.seed=%" PRId32 " stream=%s word_offset=%d direction=%s n_check=%d bits=%.0f\n",
                                   s->id, seed, (int32_t)seed, STREAM[st], st == 0 ? p : 2 * p + (st - 1),
                                   entries[e].decreasing ? "decreasing" : "increasing", s->n_check, s->bits);
                            fflush(stdout);
                        }
                    }
                }
            }
        }
        free(out);
        for (int st = 0; st < 3; st++) free(key[st]);
    }
    const double dt = omp_get_wtime() - t0;
    printf("DONE hits=%" PRIu64 " candidates=%" PRIu64 " seeds=%" PRId64 " sequences=%d blocks=%d seconds=%.1f threads=%d\n",
           n_hits, n_candidates, n_seeds, n_seqs, blocks, dt, omp_get_max_threads());
    return 0;
}
