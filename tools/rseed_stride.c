/*
 * rseed_stride: test many published sequences against every 32-bit R seed, for columns
 * that take every w-th word of the stream rather than consecutive draws.
 *
 * Data made row by row (one rnorm per subject, then other draws), by
 * matrix(rnorm(n * k), ncol = k, byrow = TRUE), or by filling several columns in turn
 * puts value j of a column at stream word j * w. rseed_index only sees w = 2 (rnorm)
 * and w = 1 (runif). This scanner tries, for every seed:
 *   rnorm (inversion, two words per value): word strides w = 2..12
 *   runif (one word per value):             word strides w = 1..12
 * and both directions (increasing and decreasing monotone transforms), at stream
 * position 0. w = 2 rnorm and w = 1 runif repeat rseed_index and serve as a check.
 *
 * The stream. set.seed(s) sets state words x[k] = LCG^(52+k)(s), k = 0..623, with
 * LCG(x) = 69069 x + 1, and every later word follows the Mersenne Twister recurrence
 *   x[k + 624] = x[k + 397] ^ twist(x[k], x[k + 1]),
 * whose k-th untempered output is x[624 + k]. Outputs 0..226 need only initial words
 * (affine in the seed, O(1) each). Output k >= 227 needs output k - 227, and output
 * k >= 623 also needs outputs k - 624 and k - 623, so keeping the outputs already made
 * gives every later word in O(1) as well, with no full initialisation and no limit
 * inside the buffer. The buffer holds MAX_WORDS = (MAX_N - 1) * 12 + 2 = 1310 words,
 * enough for n_check <= MAX_N values at stride 12; this is checked at load time.
 *
 * Shifted starts. set.seed(69069 s + 1) gives the stream of set.seed(s) moved on by
 * one word, so a hit at position 0 also covers a column that starts r words into a
 * session; the reported seed is then LCG^r of the session seed. The two streams agree
 * at words 0 .. 226 - r. At words 227 - r .. 226 they differ, because set.seed fills
 * the last r state words by the LCG rather than by the twister, and the difference
 * spreads to later windows (454 - r .. 453, 623 - r .. 623, and so on). So a column
 * starting at word r > 0 is certainly found when its last checked word
 * r + (n_check - 1) w is at most 226 (for rnorm the second word of a value only breaks
 * ties in the first word's top 27 bits). Past that it is found only if no checked word
 * falls in a window where the streams differ. A column at r = 0 is exact at any depth.
 *
 * rnorm and runif at the same stride give nearly the same order: an rnorm value is
 * ordered by its first word's top 27 bits, a runif value by the whole word. Hits
 * therefore usually come in pairs (stream=rnorm and stream=runif, same seed and
 * stride); replaying at the printed rounding tells them apart.
 *
 * Evidence. The full sweep tests 2^32 seeds x 23 (stream, stride) pairs x 2
 * directions x sequences. With the 34,221-line corpus that is 2^52.59, so a hit must
 * carry at least 62.59 bits and the default min_bits is 63. Sequences whose whole line
 * carries fewer than min_bits bits are dropped before the scan and never reported.
 * (Counting rnorm and runif separately is conservative, given the near-equivalence.)
 *
 * A hit is a candidate, not a proof: confirm by replaying in R at the printed rounding.
 *
 * Usage: rseed_stride <seqs.txt> [min_bits=63] [seed_lo seed_hi]
 *        rseed_stride --dump <seed> <n_words>   (print tempered words, for testing)
 * Build: gcc -O3 -march=native -fopenmp -Wall -Wextra -o tools/rseed_stride tools/rseed_stride.c -lm
 */
#include <omp.h>

#include "seqindex.h"

#define MT_N 624
#define MT_M 397
#define MT_EASY 227 /* outputs 0..226 need only initial state words */
#define W_MAX 12
#define N_COMBOS 23 /* runif w = 1..12, rnorm w = 2..12 */
#define PREFIX_WORDS ((PREFIX - 1) * W_MAX + 2)
#define MAX_WORDS ((MAX_N - 1) * W_MAX + 2)
#define DEFAULT_MIN_BITS 63.0
#define CORPUS_LINES 34221.0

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

static inline uint32_t twist(uint32_t hi, uint32_t lo) {
    const uint32_t y = (hi & 0x80000000u) | (lo & 0x7fffffffu);
    return (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
}

static affine32 TO_X0, JUMP_M;

/* One seed's output stream, made lazily. */
typedef struct {
    uint32_t un[MAX_WORDS];  /* untempered outputs x[624 + k] */
    uint32_t out[MAX_WORDS]; /* tempered outputs, the 32-bit words R turns into doubles */
    uint32_t cur;            /* x[filled] while filled <= 623 */
    int filled;
} stream;

static inline void stream_start(stream *g, uint32_t seed) {
    g->cur = TO_X0.a * seed + TO_X0.c;
    g->filled = 0;
}

static inline void stream_fill(stream *g, int need) {
    int k = g->filled;
    if (k >= need) return;
    uint32_t cur = g->cur;
    uint32_t *un = g->un, *out = g->out;
    for (; k < need && k < MT_EASY; k++) { /* x[k], x[k+1], x[k+397] all initial */
        const uint32_t next = 69069u * cur + 1u;
        un[k] = (JUMP_M.a * cur + JUMP_M.c) ^ twist(cur, next);
        out[k] = temper(un[k]);
        cur = next;
    }
    for (; k < need && k < MT_N - 1; k++) { /* x[k+397] is output k-227 */
        const uint32_t next = 69069u * cur + 1u;
        un[k] = un[k - MT_EASY] ^ twist(cur, next);
        out[k] = temper(un[k]);
        cur = next;
    }
    if (k < need && k == MT_N - 1) { /* x[623] initial, x[624] = output 0 */
        un[k] = un[k - MT_EASY] ^ twist(cur, un[0]);
        out[k] = temper(un[k]);
        k++;
    }
    for (; k < need; k++) { /* everything from earlier outputs */
        un[k] = un[k - MT_EASY] ^ twist(un[k - MT_N], un[k - MT_N + 1]);
        out[k] = temper(un[k]);
    }
    g->cur = cur;
    g->filled = k;
}

/* Order key of value m: runif uses one word; rnorm by inversion uses
   u = (int)(2^27 * unif) + unif, ordered by (word1 >> 5, word2). */
static inline uint64_t key_at(const uint32_t *out, int p, int dpv) {
    return dpv == 2 ? ((uint64_t)(out[p] >> 5) << 32) | out[p + 1] : (uint64_t)out[p];
}

static int dump_words(const char *seed_arg, const char *n_arg) {
    const uint32_t seed = (uint32_t)strtoll(seed_arg, NULL, 10);
    const int n = atoi(n_arg);
    if (n < 1 || n > MAX_WORDS) { fprintf(stderr, "n_words must be 1..%d\n", MAX_WORDS); return 2; }
    stream *g = malloc(sizeof *g);
    stream_start(g, seed);
    stream_fill(g, n);
    for (int k = 0; k < n; k++) printf("%" PRIu32 "\n", g->out[k]);
    free(g);
    return 0;
}

int main(int argc, char **argv) {
    TO_X0 = lcg_power(52);
    JUMP_M = lcg_power(MT_M);
    if (argc == 4 && strcmp(argv[1], "--dump") == 0) return dump_words(argv[2], argv[3]);
    if (argc != 2 && argc != 3 && argc != 5) {
        fprintf(stderr, "usage: %s <seqs.txt> [min_bits=%.0f] [seed_lo seed_hi]\n"
                        "       %s --dump <seed> <n_words>\n", argv[0], DEFAULT_MIN_BITS, argv[0]);
        return 2;
    }
    const double min_bits = argc > 2 ? atof(argv[2]) : DEFAULT_MIN_BITS;
    const int64_t seed_lo = argc > 4 ? strtoll(argv[3], NULL, 10) : 0;
    const int64_t seed_hi = argc > 4 ? strtoll(argv[4], NULL, 10) : (INT64_C(1) << 32);
    if (seed_lo < 0 || seed_hi > (INT64_C(1) << 32) || seed_lo >= seed_hi) {
        fprintf(stderr, "need 0 <= seed_lo < seed_hi <= 2^32\n");
        return 2;
    }

    /* (stream, stride) pairs: dpv = words per value */
    int cw[N_COMBOS], cd[N_COMBOS], n_combos = 0;
    for (int w = 1; w <= W_MAX; w++) { cw[n_combos] = w; cd[n_combos++] = 1; }
    for (int w = 2; w <= W_MAX; w++) { cw[n_combos] = w; cd[n_combos++] = 2; }

    seq_index ix = seq_load(argv[1], min_bits, MAX_N);
    /* Drop sequences that cannot carry min_bits, then rebuild the code table. */
    int usable = 0, weak = 0;
    for (int i = 0; i < n_seqs; i++) {
        if (seqs[i].bits >= min_bits) usable++; else weak++;
        if ((seqs[i].n_check - 1) * W_MAX + 2 > MAX_WORDS) { fprintf(stderr, "n_check too long\n"); return 2; }
    }
    size_t kept = 0;
    for (size_t e = 0; e < n_entries; e++)
        if (seqs[entries[e].seq].bits >= min_bits) entries[kept++] = entries[e];
    n_entries = kept;
    memset(ix.start, 0, (N_CODES + 1) * sizeof *ix.start);
    for (size_t e = 0; e < n_entries; e++) ix.start[entries[e].code + 1]++;
    for (int c = 0; c < N_CODES; c++) ix.start[c + 1] += ix.start[c];
    if (usable == 0) { fprintf(stderr, "no sequence carries min_bits=%.2f\n", min_bits); return 2; }

    const double log2_full = 32.0 + log2((double)n_combos * 2.0 * usable);
    const double log2_corpus = 32.0 + log2((double)n_combos * 2.0 * CORPUS_LINES);
    fprintf(stderr, "sequences=%d usable=%d weak=%d entries=%zu skipped_short=%d skipped_ties=%d "
                    "min_bits=%.2f log2_search(full sweep, these sequences)=%.2f needs>=%.2f "
                    "(corpus: %.2f needs>=%.2f) threads=%d\n",
            n_seqs, usable, weak, n_entries, ix.skipped_short, ix.skipped_ties, min_bits,
            log2_full, log2_full + 10.0, log2_corpus, log2_corpus + 10.0, omp_get_max_threads());
    if (min_bits < log2_full + 10.0)
        fprintf(stderr, "WARNING: min_bits %.2f is below the evidence threshold %.2f\n", min_bits, log2_full + 10.0);

    const uint32_t *start = ix.start;
    uint64_t n_hits = 0, n_candidates = 0;
    const double t0 = omp_get_wtime();

#pragma omp parallel reduction(+ : n_hits, n_candidates)
    {
        stream *g = aligned_alloc(64, (sizeof(stream) + 63) & ~(size_t)63);
        uint64_t keys[MAX_N];

#pragma omp for schedule(dynamic, 1 << 16)
        for (int64_t s64 = seed_lo; s64 < seed_hi; s64++) {
            const uint32_t seed = (uint32_t)s64;
            stream_start(g, seed);
            stream_fill(g, PREFIX_WORDS);

            for (int ci = 0; ci < n_combos; ci++) {
                const int w = cw[ci], dpv = cd[ci];
                uint64_t k9[PREFIX];
                for (int i = 0; i < PREFIX; i++) k9[i] = key_at(g->out, i * w, dpv);
                const uint32_t c = code_of_keys(k9);

                for (uint32_t e = start[c]; e < start[c + 1]; e++) {
                    const sequence *s = &seqs[entries[e].seq];
                    const int dec = entries[e].decreasing;
                    n_candidates++;
                    /* Lazy form of seq_check: make words only as far as the first failure. */
                    uint64_t lo[MAX_N], hi[MAX_N];
                    int ok = 1;
                    for (int m = 0; m < s->n_check; m++) {
                        const int p = m * w;
                        if (p + dpv > g->filled) {
                            int need = p + dpv + 4 * W_MAX;
                            stream_fill(g, need < MAX_WORDS ? need : MAX_WORDS);
                        }
                        const uint64_t k = key_at(g->out, p, dpv);
                        const int b = s->below[m], a = s->above[m], gr = s->group[m];
                        if (b >= 0 && !(dec ? k < lo[b] : k > hi[b])) { ok = 0; break; }
                        if (a >= 0 && !(dec ? k > hi[a] : k < lo[a])) { ok = 0; break; }
                        if (gr == m) { lo[gr] = hi[gr] = k; }
                        else { if (k < lo[gr]) lo[gr] = k; if (k > hi[gr]) hi[gr] = k; }
                    }
                    if (!ok) continue;
                    /* Confirm with the shared exact check on the materialised keys. */
                    for (int m = 0; m < s->n_check; m++) keys[m] = key_at(g->out, m * w, dpv);
                    if (!seq_check(s, dec, keys)) {
                        fprintf(stderr, "internal error: lazy and shared checks disagree for %s\n", s->id);
                        abort();
                    }
                    n_hits++;
#pragma omp critical
                    {
                        printf("HIT %s seed=%" PRIu32 " set.seed=%" PRId32 " stream=%s stride=%d direction=%s n_check=%d bits=%.1f\n",
                               s->id, seed, (int32_t)seed, dpv == 2 ? "rnorm" : "runif", w,
                               dec ? "decreasing" : "increasing", s->n_check, s->bits);
                        fflush(stdout);
                    }
                }
            }
        }
        free(g);
    }
    const double dt = omp_get_wtime() - t0;
    printf("DONE hits=%" PRIu64 " candidates=%" PRIu64 " seeds=%" PRId64 " sequences=%d seconds=%.1f threads=%d\n",
           n_hits, n_candidates, seed_hi - seed_lo, usable, dt, omp_get_max_threads());
    return 0;
}
