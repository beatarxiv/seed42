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
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define MT_M 397
#define MT_FIRST_HALF 227
#define PREFIX 9
#define N_CODES 362880 /* 9! */
#define MAX_N 110
#define MAX_VARIANTS 24
#define LINE_MAX_BYTES (1 << 16)

static const uint32_t WEIGHT[PREFIX] = {0, 1, 2, 6, 24, 120, 720, 5040, 40320};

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

typedef struct {
    char id[24];
    int n_check;
    float bits;
    /* Values are grouped by equality; group ids are arbitrary labels. A draw must
       exceed every earlier draw of the nearest lower group and stay under every
       earlier draw of the nearest higher group, so tied values are handled exactly. */
    uint8_t group[MAX_N]; /* index of the first position holding this value */
    int8_t below[MAX_N];  /* group of the largest earlier value strictly below, or -1 */
    int8_t above[MAX_N];  /* group of the smallest earlier value strictly above, or -1 */
} sequence;

typedef struct { uint32_t code; uint32_t seq; uint8_t decreasing; } entry;

static sequence *seqs;
static int n_seqs, cap_seqs;
static entry *entries;
static size_t n_entries, cap_entries;

static void push_entry(uint32_t code, uint32_t seq, int decreasing) {
    if (n_entries == cap_entries) {
        cap_entries = cap_entries ? cap_entries * 2 : 1 << 16;
        entries = realloc(entries, cap_entries * sizeof *entries);
        if (!entries) { perror("realloc"); exit(2); }
    }
    entries[n_entries++] = (entry){code, seq, (uint8_t)decreasing};
}

/* Inversion-table code of a strict order on PREFIX items: rank[i] is item i's place. */
static uint32_t code_of_ranks(const int *rank) {
    uint32_t code = 0;
    for (int i = 1; i < PREFIX; i++) {
        uint32_t c = 0;
        for (int j = 0; j < i; j++) c += rank[j] < rank[i];
        code += c * WEIGHT[i];
    }
    return code;
}

/* Every strict order consistent with the (possibly tied) first PREFIX values. */
static void enumerate(int *arr, const int *group_end, int pos, uint32_t seq, int decreasing) {
    if (pos == PREFIX) {
        int rank[PREFIX];
        for (int p = 0; p < PREFIX; p++) rank[arr[p]] = decreasing ? PREFIX - 1 - p : p;
        push_entry(code_of_ranks(rank), seq, decreasing);
        return;
    }
    for (int k = pos; k < group_end[pos]; k++) {
        int t = arr[pos]; arr[pos] = arr[k]; arr[k] = t;
        enumerate(arr, group_end, pos + 1, seq, decreasing);
        t = arr[pos]; arr[pos] = arr[k]; arr[k] = t;
    }
}

/* Returns 0 if the prefix has too many tied arrangements to index. */
static int index_prefix(const double *x, uint32_t seq) {
    int arr[PREFIX], group_end[PREFIX];
    for (int i = 0; i < PREFIX; i++) arr[i] = i;
    for (int i = 1; i < PREFIX; i++) /* insertion sort by value */
        for (int j = i; j > 0 && x[arr[j]] < x[arr[j - 1]]; j--) {
            int t = arr[j]; arr[j] = arr[j - 1]; arr[j - 1] = t;
        }
    double variants = 1.0;
    for (int i = 0; i < PREFIX;) {
        int e = i + 1;
        while (e < PREFIX && x[arr[e]] == x[arr[i]]) e++;
        for (int p = i; p < e; p++) { group_end[p] = e; variants *= (double)(e - p); }
        i = e;
    }
    if (variants > MAX_VARIANTS) return 0;
    for (int dec = 0; dec <= 1; dec++) enumerate(arr, group_end, 0, seq, dec);
    return 1;
}

static double prefix_bits(const double *x, int n) {
    /* log2(n! / prod(tie!)) for the first n values */
    double bits = lgamma(n + 1.0) / M_LN2;
    for (int i = 0; i < n; i++) {
        int earlier = 0, count = 0;
        for (int j = 0; j < n; j++) {
            if (x[j] == x[i]) { count++; if (j < i) earlier = 1; }
        }
        if (!earlier) bits -= lgamma(count + 1.0) / M_LN2;
    }
    return bits;
}

static int cmp_entry(const void *p, const void *q) {
    const entry *a = p, *b = q;
    return a->code < b->code ? -1 : a->code > b->code;
}

static inline uint32_t code_of_keys(const uint64_t *k) {
    uint32_t code = 0;
    for (int i = 1; i < PREFIX; i++) {
        uint32_t c = 0;
        for (int j = 0; j < i; j++) c += k[j] < k[i];
        code += c * WEIGHT[i];
    }
    return code;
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

    FILE *f = fopen(argv[1], "r");
    if (!f) { perror(argv[1]); return 2; }
    char *line = malloc(LINE_MAX_BYTES);
    int skipped_short = 0, skipped_ties = 0;
    while (fgets(line, LINE_MAX_BYTES, f)) {
        char *save = NULL, *tok = strtok_r(line, " \t\r\n", &save);
        if (!tok) continue;
        char id[24];
        snprintf(id, sizeof id, "%s", tok);
        double x[MAX_N];
        int n = 0;
        while (n < MAX_N && (tok = strtok_r(NULL, " \t\r\n", &save))) x[n++] = strtod(tok, NULL);
        if (n < 15) { skipped_short++; continue; }

        int n_check = n;
        for (int m = PREFIX + 1; m <= n; m++)
            if (prefix_bits(x, m) >= min_bits) { n_check = m; break; }
        if (n_check * 2 + 1 >= MT_FIRST_HALF) n_check = (MT_FIRST_HALF - 2) / 2;

        if (n_seqs == cap_seqs) {
            cap_seqs = cap_seqs ? cap_seqs * 2 : 1024;
            seqs = realloc(seqs, (size_t)cap_seqs * sizeof *seqs);
            if (!seqs) { perror("realloc"); return 2; }
        }
        sequence *s = &seqs[n_seqs];
        memcpy(s->id, id, sizeof id);
        s->n_check = n_check;
        s->bits = (float)prefix_bits(x, n_check);
        for (int i = 0; i < n_check; i++) {
            int b = -1, a = -1, g = i;
            for (int j = 0; j < i; j++) {
                if (x[j] == x[i] && g == i) g = j;
                if (x[j] < x[i] && (b < 0 || x[j] > x[b])) b = j;
                if (x[j] > x[i] && (a < 0 || x[j] < x[a])) a = j;
            }
            s->group[i] = (uint8_t)g;
            s->below[i] = (int8_t)(b < 0 ? -1 : s->group[b]);
            s->above[i] = (int8_t)(a < 0 ? -1 : s->group[a]);
        }
        if (!index_prefix(x, (uint32_t)n_seqs)) { skipped_ties++; continue; }
        n_seqs++;
    }
    fclose(f);
    free(line);
    if (n_seqs == 0) { fprintf(stderr, "no usable sequences\n"); return 2; }

    qsort(entries, n_entries, sizeof *entries, cmp_entry);
    uint32_t *start = calloc(N_CODES + 1, sizeof *start);
    for (size_t i = 0; i < n_entries; i++) start[entries[i].code + 1]++;
    for (int c = 0; c < N_CODES; c++) start[c + 1] += start[c];

    fprintf(stderr, "sequences=%d entries=%zu skipped_short=%d skipped_ties=%d min_bits=%.0f threads=%d\n",
            n_seqs, n_entries, skipped_short, skipped_ties, min_bits, omp_get_max_threads());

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
                uint64_t lo[MAX_N], hi[MAX_N]; /* smallest and largest draw seen per group */
                int ok = 1;
                for (int m = 0; m < s->n_check && ok; m++) {
                    FILL((m + 1) * dpv);
                    const uint64_t k = dpv == 2 ? ((uint64_t)(out[2 * m] >> 5) << 32) | out[2 * m + 1]
                                                : (uint64_t)out[m];
                    const int b = s->below[m], a = s->above[m], g = s->group[m];
                    if (b >= 0) ok &= dec ? k < lo[b] : k > hi[b];
                    if (a >= 0) ok &= dec ? k > hi[a] : k < lo[a];
                    if (g == m) { lo[g] = hi[g] = k; }
                    else { if (k < lo[g]) lo[g] = k; if (k > hi[g]) hi[g] = k; }
                }
                if (ok) {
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
