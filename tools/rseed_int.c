/*
 * rseed_int: test integer-valued published columns against R's whole seed space.
 *
 * rseed_index matches rank order, so it cannot use columns of small integers (scores on
 * a 1-5 scale, counts, ages), where most values are tied. This tool sweeps R's 2^32
 * seeds (Mersenne-Twister, set.seed(s) or unseeded) against such columns and looks for:
 *
 *   sample_rejection  sample(a:b, n, replace=TRUE) in R >= 3.6 (sample.kind "Rejection").
 *                     R_unif_index(k): bits = ceil(log2 k), v = floor(65536*unif_rand())
 *                     masked to its low `bits` bits, redrawn while v >= k. With MT that is
 *                     v = (y >> 16) & (2^bits - 1) for the tempered output word y (k <= 2^15).
 *   sample_rounding   sample(a:b, n, TRUE) under sample.kind "Rounding" (the default before
 *                     R 3.6): floor(k*u) = (k*y) >> 32. floor(runif(n, a, a+k)) and
 *                     ceiling(runif(n, a-1, a-1+k)) give the same column, except where k*u
 *                     is an exact integer (probability below 2^-31 per value).
 *   round_runif       round(runif(n, a, a+d)) = a + round(d*u), ties to even as in R.
 *   rank_runif        any monotone map of runif(n) (cut, findInterval, floor or round with
 *                     any real bounds, clipping); reported when no exact family fits.
 *   rank_rnorm        any monotone map of rnorm(n) (inversion, R's default: 2 words a draw).
 *                     Covers round(rnorm(n, m, s)) for every m and s > 0. Each hit is then
 *                     checked for exact rounding: is there (m, s) with round(m + s*z_i) = x_i
 *                     for every matched value (and the same with clipping at both ends)?
 *
 * Index. Each target is normalised to x = (v - min)/step in [0, R], step = gcd of the
 * differences, and k is tried from R+1 to R+1+E, E = clamp(ceil(7 (R+1)/n), 2, 16), with
 * every offset that keeps the column inside [a, a+k-1].
 *  - sample_rejection: one exact-value key per (target, offset, bit class): the first m_b
 *    values packed b bits each. For one seed the masked words z_j of class b are the same for
 *    every k in the class; the accepted prefix only changes when k passes a rejected z_j, so
 *    a seed costs a handful of lookups per class, however many k the targets need.
 *  - sample_rounding, round_runif, rank_runif: all are monotone in u, so the k-free rank
 *    pattern of the first 10 draws finds the candidates (tied values enumerated, as in
 *    rseed_index); each is then checked exactly for every (k, offset).
 *  - rank_rnorm: the same rank pattern on the first 10 normal draws.
 * A hit must carry min_bits of evidence over the matched prefix: n*log2(k) for the uniform
 * families (round_runif counts its half-weight end values), log2(n!/prod(count!)) for the
 * rank families. The default is ceil(log2(search size)) + 10, search size = 2^32 seeds x
 * the number of (family, k, offset, direction) hypotheses summed over targets.
 *
 * Stream. State word i of set.seed(s) is an affine function of s, so output words are made
 * lazily from the seed: word j < 227 needs initial words j, j+1, j+397; later words use the
 * earlier outputs (the ordinary MT recurrence), so any column length works, up to MAX_N
 * values and MAX_WORDS words. Scanning stream position 0 also covers columns that start d
 * words into a session (seed LCG^d(s)), for their first 227-d words: n_match then stops
 * where the shifted stream departs, and the hit stands if that prefix carries min_bits.
 *
 * Usage: rseed_int <targets.txt> [min_bits|0=auto] [seed_lo seed_hi]
 *        rseed_int --gen words|sample_rejection|sample_rounding|round_runif|rnorm <set.seed> [k] <n>
 *   targets.txt: "<id> v1 v2 ..." integers, at least MIN_N values (the first MAX_N are used).
 * Output: one HIT line per hit (with an R expression that regenerates the column), then DONE.
 * Build: gcc -O3 -march=native -fopenmp -Wall -Wextra -o tools/rseed_int tools/rseed_int.c -lm
 */
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define MT_N 624
#define MT_M 397
#define MAX_N 300
#define MIN_N 20
#define MAX_WORDS 4096
#define RANK_L 10
#define RANK_CODES 3628800u /* 10! */
#define MAX_RANK_VARIANTS 65536 /* tie arrangements of the first 10 values, per direction */
#define MAX_K 32768             /* one 16-bit draw per rbits() call */
#define MAX_ABS 1000000         /* keeps a + d*u exact in double */
#define PREFIX_BITS 24          /* selectivity of a rejection-family key */
#define MAX_PREFIX 20
#define LINE_MAX_BYTES (1 << 20)

static const uint32_t FACT[RANK_L] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880};

/* ------------------------------------------------------------------ MT stream */

typedef struct { uint32_t a, c; } affine32;

static affine32 lcg_power(unsigned steps) {
    affine32 r = {1u, 0u};
    for (unsigned i = 0; i < steps; i++) { r.a *= 69069u; r.c = r.c * 69069u + 1u; }
    return r;
}

static affine32 TO_MT0, JUMP_M;

static inline uint32_t temper(uint32_t y) {
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

typedef struct {
    uint32_t w;      /* initial state word X[filled] while filled < 624 */
    int filled;
    uint32_t U[MAX_WORDS];   /* untempered outputs */
    uint32_t out[MAX_WORDS]; /* tempered outputs: unif_rand() = out/2^32 (0 -> 2^-33) */
} stream;

static inline void stream_init(stream *s, uint32_t seed) {
    s->w = TO_MT0.a * seed + TO_MT0.c; /* 50 scrambles, the mti slot, then mt[0] */
    s->filled = 0;
}

/* Output word j = X[j+397] ^ twist(X[j], X[j+1]), X[0..623] the seeded state and
   X[624+i] = output i (untempered). */
static inline void fill(stream *s, int need) {
    if (need > MAX_WORDS) need = MAX_WORDS;
    while (s->filled < need) {
        const int j = s->filled;
        uint32_t xj, xj1, xm;
        if (j < MT_N - 1) { xj = s->w; xj1 = 69069u * xj + 1u; s->w = xj1; }
        else if (j == MT_N - 1) { xj = s->w; xj1 = s->U[0]; }
        else { xj = s->U[j - MT_N]; xj1 = s->U[j - MT_N + 1]; }
        xm = j < MT_N - MT_M ? JUMP_M.a * xj + JUMP_M.c : s->U[j - (MT_N - MT_M)];
        const uint32_t y = (xj & 0x80000000u) | (xj1 & 0x7fffffffu);
        const uint32_t u = xm ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        s->U[j] = u;
        s->out[j] = temper(u);
        s->filled = j + 1;
    }
}

static inline int bits_for(uint32_t k) { return k <= 1 ? 0 : 32 - __builtin_clz(k - 1); }

/* Next sample_rejection index in [0,k) from word *j on, or -1 past MAX_WORDS. */
static inline int next_rejection(stream *s, int *j, uint32_t k) {
    const uint32_t mask = (1u << bits_for(k)) - 1u;
    for (;;) {
        if (*j >= MAX_WORDS) return -1;
        fill(s, *j + 1);
        const uint32_t z = (s->out[(*j)++] >> 16) & mask;
        if (z < k) return (int)z;
    }
}

static inline uint32_t rounding_index(uint32_t k, uint32_t y) { return (uint32_t)(((uint64_t)k * y) >> 32); }

/* round(a + d*u) - a with R's ties-to-even; a + d*u is exact for |a|, d below 2^20. */
static inline uint32_t round_index(uint32_t d, uint32_t y, int64_t a) {
    const uint64_t p = (uint64_t)d * y;
    const uint32_t j = (uint32_t)(p >> 32), rem = (uint32_t)p;
    if (rem > 0x80000000u) return j + 1;
    if (rem < 0x80000000u) return j;
    return ((a + j) & 1) ? j + 1 : j;
}

static inline double unif_of(uint32_t y) { return y ? y * 2.3283064365386963e-10 : 0.5 * 2.328306437080797e-10; }

/* qnorm(p, 0, 1) for 0 < p < 1: Wichura's AS241, as in R's qnorm.c. */
static double qnorm_std(double p) {
    const double q = p - 0.5;
    double r, val;
    if (fabs(q) <= .425) {
        r = .180625 - q * q;
        return q * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r + 67265.770927008700853) * r +
                        45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r +
                     133.14166789178437745) * r + 3.387132872796366608) /
               (((((((r * 5226.495278852545925 + 28729.085735721942674) * r + 39307.89580009271061) * r +
                    21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r +
                 42.313330701600911252) * r + 1.);
    }
    r = sqrt(-log(q < 0 ? p : 1 - p));
    if (r <= 5.) {
        r += -1.6;
        val = (((((((r * 7.7454501427834140764e-4 + .0227238449892691845833) * r + .24178072517745061177) * r +
                   1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r +
                4.6303378461565452959) * r + 1.42343711074968357734) /
              (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r + .0151986665636164571966) * r +
                   .14810397642748007459) * r + .68976733498510000455) * r + 1.6763848301838038494) * r +
                2.05319162663775882187) * r + 1.);
    } else {
        r += -5.;
        val = (((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r + .0012426609473880784386) * r +
                   .026532189526576123093) * r + .29656057182850489123) * r + 1.7848265399172913358) * r +
                5.4637849111641143699) * r + 6.6579046435011037772) /
              (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r +
                   7.868691311456132591e-4) * r + .0148753612908506148525) * r + .13692988092273580531) * r +
                .59983220655588793769) * r + 1.);
    }
    return q < 0.0 ? -val : val;
}

/* norm_rand() by inversion from output words 2i and 2i+1. */
static inline double rnorm_of(uint32_t y1, uint32_t y2) {
    double u = (double)(y1 >> 5) + unif_of(y2);
    return qnorm_std(u / 134217728.0);
}

static inline uint64_t rnorm_key(const stream *s, int i) {
    return ((uint64_t)(s->out[2 * i] >> 5) << 32) | s->out[2 * i + 1];
}

/* ------------------------------------------------------------------ targets */

typedef struct {
    char id[32];
    int n, R, E, step, exact_ok, rank_indexed;
    int32_t vmin;
    int32_t v[MAX_N];
    int32_t x[MAX_N];       /* (v - vmin)/step */
    uint16_t group[MAX_N];  /* first position holding this value */
    int16_t below[MAX_N];   /* group of the largest earlier value strictly below, or -1 */
    int16_t above[MAX_N];   /* group of the smallest earlier value strictly above, or -1 */
    float rank_bits[MAX_N + 1]; /* log2(m!/prod count!) of the first m values */
} target;

static target *T;
static int n_targets;

static int k_extra(int r1, int n) {
    int e = (int)ceil(7.0 * r1 / n);
    return e < 2 ? 2 : e > 16 ? 16 : e;
}

static int64_t gcd64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b) { int64_t t = a % b; a = b; b = t; }
    return a;
}

static int load_targets(const char *path, int *skipped) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(2); }
    char *line = malloc(LINE_MAX_BYTES);
    int cap = 0;
    while (fgets(line, LINE_MAX_BYTES, f)) {
        char *save = NULL, *tok = strtok_r(line, " \t\r\n", &save);
        if (!tok) continue;
        if (n_targets == cap) {
            cap = cap ? cap * 2 : 256;
            T = realloc(T, (size_t)cap * sizeof *T);
            if (!T) { perror("realloc"); exit(2); }
        }
        target *t = &T[n_targets];
        memset(t, 0, sizeof *t);
        snprintf(t->id, sizeof t->id, "%s", tok);
        int n = 0, bad = 0;
        while (n < MAX_N && (tok = strtok_r(NULL, " \t\r\n", &save))) {
            char *end;
            long v = strtol(tok, &end, 10);
            if (*end || v > MAX_ABS || v < -MAX_ABS) { bad = 1; break; }
            t->v[n++] = (int32_t)v;
        }
        if (bad || n < MIN_N) { (*skipped)++; continue; }
        t->n = n;
        int32_t lo = t->v[0], hi = t->v[0];
        for (int i = 1; i < n; i++) { if (t->v[i] < lo) lo = t->v[i]; if (t->v[i] > hi) hi = t->v[i]; }
        int64_t g = 0;
        for (int i = 0; i < n; i++) g = gcd64(g, (int64_t)t->v[i] - lo);
        if (g == 0) { (*skipped)++; continue; }
        t->vmin = lo;
        t->step = (int)g;
        t->R = (int)((hi - lo) / g);
        int distinct = 0;
        for (int i = 0; i < n; i++) {
            t->x[i] = (int32_t)((t->v[i] - lo) / g);
            int g0 = i, b = -1, a = -1;
            for (int j = 0; j < i; j++) {
                if (t->v[j] == t->v[i] && g0 == i) g0 = j;
                if (t->v[j] < t->v[i] && (b < 0 || t->v[j] > t->v[b])) b = j;
                if (t->v[j] > t->v[i] && (a < 0 || t->v[j] < t->v[a])) a = j;
            }
            distinct += g0 == i;
            t->group[i] = (uint16_t)g0;
            t->below[i] = (int16_t)(b < 0 ? -1 : t->group[b]);
            t->above[i] = (int16_t)(a < 0 ? -1 : t->group[a]);
        }
        if (distinct < 3) { (*skipped)++; continue; }
        t->rank_bits[0] = 0.f;
        double rb = 0.0;
        for (int m = 1; m <= n; m++) {
            int c = 0;
            for (int j = 0; j < m; j++) c += t->v[j] == t->v[m - 1];
            rb += log2((double)m / c);
            t->rank_bits[m] = (float)rb;
        }
        t->E = k_extra(t->R + 1, n);
        t->exact_ok = t->R + 1 <= MAX_K;
        n_targets++;
    }
    fclose(f);
    free(line);
    return n_targets;
}

/* ------------------------------------------------------------------ rank index */

static uint8_t *rank_bitmap;
static uint32_t *rank_start, *rank_payload; /* payload = target << 1 | decreasing */
static uint64_t *pairs;
static size_t n_pairs, cap_pairs;

static void push_pair(uint32_t code, uint32_t payload) {
    if (n_pairs == cap_pairs) {
        cap_pairs = cap_pairs ? cap_pairs * 2 : 1 << 20;
        pairs = realloc(pairs, cap_pairs * sizeof *pairs);
        if (!pairs) { perror("realloc"); exit(2); }
    }
    pairs[n_pairs++] = ((uint64_t)code << 32) | payload;
}

static uint32_t code_of_ranks(const int *rank) {
    uint32_t code = 0;
    for (int i = 1; i < RANK_L; i++) {
        uint32_t c = 0;
        for (int j = 0; j < i; j++) c += rank[j] < rank[i];
        code += c * FACT[i];
    }
    return code;
}

static void enumerate(int *arr, const int *group_end, int pos, uint32_t payload) {
    if (pos == RANK_L) {
        int rank[RANK_L];
        for (int p = 0; p < RANK_L; p++) rank[arr[p]] = (payload & 1) ? RANK_L - 1 - p : p;
        push_pair(code_of_ranks(rank), payload);
        return;
    }
    for (int k = pos; k < group_end[pos]; k++) {
        int t = arr[pos]; arr[pos] = arr[k]; arr[k] = t;
        enumerate(arr, group_end, pos + 1, payload);
        t = arr[pos]; arr[pos] = arr[k]; arr[k] = t;
    }
}

static int cmp_u64(const void *p, const void *q) {
    const uint64_t a = *(const uint64_t *)p, b = *(const uint64_t *)q;
    return a < b ? -1 : a > b;
}

static void build_rank_index(int *skipped_ties) {
    for (int ti = 0; ti < n_targets; ti++) {
        target *t = &T[ti];
        int arr[RANK_L], group_end[RANK_L];
        for (int i = 0; i < RANK_L; i++) arr[i] = i;
        for (int i = 1; i < RANK_L; i++)
            for (int j = i; j > 0 && t->v[arr[j]] < t->v[arr[j - 1]]; j--) { int x = arr[j]; arr[j] = arr[j - 1]; arr[j - 1] = x; }
        double variants = 1.0;
        for (int i = 0; i < RANK_L;) {
            int e = i + 1;
            while (e < RANK_L && t->v[arr[e]] == t->v[arr[i]]) e++;
            for (int p = i; p < e; p++) { group_end[p] = e; variants *= (double)(e - p); }
            i = e;
        }
        if (variants > MAX_RANK_VARIANTS) { (*skipped_ties)++; continue; }
        t->rank_indexed = 1;
        for (uint32_t dec = 0; dec <= 1; dec++) enumerate(arr, group_end, 0, ((uint32_t)ti << 1) | dec);
    }
    qsort(pairs, n_pairs, sizeof *pairs, cmp_u64);
    rank_start = calloc(RANK_CODES + 1, sizeof *rank_start);
    rank_bitmap = calloc(RANK_CODES / 8 + 1, 1);
    rank_payload = malloc((n_pairs ? n_pairs : 1) * sizeof *rank_payload);
    if (!rank_start || !rank_bitmap || !rank_payload) { perror("malloc"); exit(2); }
    for (size_t i = 0; i < n_pairs; i++) {
        const uint32_t code = (uint32_t)(pairs[i] >> 32);
        rank_start[code + 1]++;
        rank_bitmap[code >> 3] |= (uint8_t)(1u << (code & 7));
        rank_payload[i] = (uint32_t)pairs[i];
    }
    for (uint32_t c = 0; c < RANK_CODES; c++) rank_start[c + 1] += rank_start[c];
    free(pairs);
}

static inline uint32_t perm_code(const uint64_t *k) {
    uint32_t code = 0;
    for (int i = 1; i < RANK_L; i++) {
        uint32_t c = 0;
        for (int j = 0; j < i; j++) c += k[j] < k[i];
        code += c * FACT[i];
    }
    return code;
}

/* ------------------------------------------------------------------ rejection index */

typedef struct { uint64_t key; uint32_t t, klo, khi; int32_t c; } rej_entry;

typedef struct {
    int b, m, logsize;
    uint32_t kmin, kmax;
    rej_entry *e;
    size_t ne, cap;
    uint64_t *skey;
    uint32_t *sfirst, *scount;
} rej_class;

static rej_class RC[16];
static int active_classes[16], n_active;

static void rej_push(rej_class *cl, rej_entry en) {
    if (cl->ne == cl->cap) {
        cl->cap = cl->cap ? cl->cap * 2 : 1024;
        cl->e = realloc(cl->e, cl->cap * sizeof *cl->e);
        if (!cl->e) { perror("realloc"); exit(2); }
    }
    cl->e[cl->ne++] = en;
}

static int cmp_rej(const void *p, const void *q) {
    const rej_entry *a = p, *b = q;
    return a->key < b->key ? -1 : a->key > b->key;
}

static inline uint32_t hslot(uint64_t key, int logsize) {
    return (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> (64 - logsize));
}

/* Calls fn(t, c, klo, khi) for every (target, offset) whose k range meets class b. */
#define FOR_REJ_SPANS(t, BODY)                                                       \
    for (int c = 0; c <= (t)->E; c++) {                                              \
        const uint32_t k0 = (uint32_t)((t)->R + 1 + c);                              \
        uint32_t k1 = (uint32_t)((t)->R + 1 + (t)->E);                               \
        if (k1 > MAX_K) k1 = MAX_K;                                                  \
        if (k0 > k1) break;                                                          \
        for (int b = bits_for(k0); b <= bits_for(k1); b++) {                         \
            const uint32_t lo = k0 > (1u << (b - 1)) ? k0 : (1u << (b - 1)) + 1;     \
            const uint32_t hi = k1 < (1u << b) ? k1 : (1u << b);                     \
            if (lo > hi) continue;                                                   \
            BODY                                                                     \
        }                                                                            \
    }

static double build_rejection_index(void) {
    size_t count[16] = {0};
    for (int b = 0; b < 16; b++) { RC[b].b = b; RC[b].kmin = UINT32_MAX; RC[b].kmax = 0; }
    for (int ti = 0; ti < n_targets; ti++) {
        const target *t = &T[ti];
        if (!t->exact_ok) continue;
        FOR_REJ_SPANS(t, {
            count[b]++;
            if (lo < RC[b].kmin) RC[b].kmin = lo;
            if (hi > RC[b].kmax) RC[b].kmax = hi;
        })
    }
    double hyp = 0.0;
    for (int b = 2; b < 16; b++) {
        if (!count[b]) continue;
        rej_class *cl = &RC[b];
        int m = (int)ceil((PREFIX_BITS + log2((double)count[b])) / log2((double)cl->kmin));
        if (m > 64 / b) m = 64 / b;
        if (m > MAX_PREFIX) m = MAX_PREFIX;
        if (m < 1) m = 1;
        cl->m = m;
    }
    for (int ti = 0; ti < n_targets; ti++) {
        const target *t = &T[ti];
        if (!t->exact_ok) continue;
        FOR_REJ_SPANS(t, {
            rej_class *cl = &RC[b];
            if (t->n < cl->m) continue;
            uint64_t key = 0;
            for (int i = 0; i < cl->m; i++) key = (key << b) | (uint64_t)(t->x[i] + c);
            rej_push(cl, (rej_entry){key, (uint32_t)ti, lo, hi, c});
            hyp += hi - lo + 1;
        })
    }
    for (int b = 2; b < 16; b++) {
        rej_class *cl = &RC[b];
        if (!cl->ne) continue;
        qsort(cl->e, cl->ne, sizeof *cl->e, cmp_rej);
        size_t distinct = 0;
        for (size_t i = 0; i < cl->ne; i++) distinct += i == 0 || cl->e[i].key != cl->e[i - 1].key;
        cl->logsize = 4;
        while ((1ull << cl->logsize) < 2 * distinct) cl->logsize++;
        const size_t ns = (size_t)1 << cl->logsize;
        cl->skey = calloc(ns, sizeof *cl->skey);
        cl->sfirst = calloc(ns, sizeof *cl->sfirst);
        cl->scount = calloc(ns, sizeof *cl->scount);
        for (size_t i = 0; i < cl->ne;) {
            size_t e = i + 1;
            while (e < cl->ne && cl->e[e].key == cl->e[i].key) e++;
            uint32_t h = hslot(cl->e[i].key, cl->logsize);
            while (cl->scount[h]) h = (h + 1) & (uint32_t)(ns - 1);
            cl->skey[h] = cl->e[i].key;
            cl->sfirst[h] = (uint32_t)i;
            cl->scount[h] = (uint32_t)(e - i);
            i = e;
        }
        active_classes[n_active++] = b;
    }
    return hyp;
}

/* ------------------------------------------------------------------ checks */

static double min_bits;

static int check_rejection(stream *s, const target *t, uint32_t k, int c) {
    int j = 0;
    for (int i = 0; i < t->n; i++) {
        const int z = next_rejection(s, &j, k);
        if (z < 0 || z != t->x[i] + c) return i;
    }
    return t->n;
}

static int check_rounding(stream *s, const target *t, uint32_t k, int c) {
    for (int i = 0; i < t->n; i++) {
        if (i >= MAX_WORDS) return i;
        fill(s, i + 1);
        if ((int64_t)rounding_index(k, s->out[i]) != (int64_t)t->x[i] + c) return i;
    }
    return t->n;
}

/* a_par: the R-level lower bound a, whose parity decides exact .5 ties. */
static int check_round(stream *s, const target *t, uint32_t d, int c, int64_t a_par) {
    for (int i = 0; i < t->n; i++) {
        if (i >= MAX_WORDS) return i;
        fill(s, i + 1);
        if ((int64_t)round_index(d, s->out[i], a_par) != (int64_t)t->x[i] + c) return i;
    }
    return t->n;
}

static double round_bits(const target *t, uint32_t d, int c, int n) {
    double b = 0.0;
    for (int i = 0; i < n; i++) {
        const int idx = t->x[i] + c;
        b += log2((double)d) + ((idx == 0 || idx == (int)d) ? 1.0 : 0.0);
    }
    return b;
}

/* Weak order: is the column a monotone (dec: non-increasing) function of the draws? */
static int check_rank(stream *s, const target *t, int dec, int rnorm) {
    uint64_t lo[MAX_N], hi[MAX_N];
    for (int m = 0; m < t->n; m++) {
        const int need = rnorm ? 2 * m + 2 : m + 1;
        if (need > MAX_WORDS) return m;
        fill(s, need);
        const uint64_t k = rnorm ? rnorm_key(s, m) : (uint64_t)s->out[m];
        const int b = t->below[m], a = t->above[m], g = t->group[m];
        if (b >= 0 && !(dec ? k < lo[b] : k > hi[b])) return m;
        if (a >= 0 && !(dec ? k > hi[a] : k < lo[a])) return m;
        if (g == m) { lo[g] = hi[g] = k; }
        else { if (k < lo[g]) lo[g] = k; if (k > hi[g]) hi[g] = k; }
    }
    return t->n;
}

/* Is there (m, s>0) with round(m + s*z_i) = v_i for all i? clipped: the lowest and highest
   values also take everything beyond them. Maximises the margin over alpha = 1/s. */
typedef struct { int feasible; double mean, sd, margin; } lp_fit;

static double lp_margin(const double *lo, const double *hi, const int32_t *val, int q, int clipped, double alpha, double *beta) {
    double minA = INFINITY, maxB = -INFINITY;
    for (int j = 0; j < q; j++) {
        if (!(clipped && j == 0)) { const double a = lo[j] - alpha * (val[j] - 0.5); if (a < minA) minA = a; }
        if (!(clipped && j == q - 1)) { const double b = hi[j] - alpha * (val[j] + 0.5); if (b > maxB) maxB = b; }
    }
    *beta = 0.5 * (minA + maxB);
    return minA - maxB;
}

static lp_fit round_rnorm_fit(stream *s, const target *t, int n, int clipped) {
    double z[MAX_N], lo[MAX_N], hi[MAX_N];
    int32_t val[MAX_N];
    int q = 0;
    fill(s, 2 * n);
    for (int i = 0; i < n; i++) z[i] = rnorm_of(s->out[2 * i], s->out[2 * i + 1]);
    for (int i = 0; i < n; i++) { /* distinct values in increasing order */
        int pos = 0;
        while (pos < q && val[pos] < t->v[i]) pos++;
        if (pos < q && val[pos] == t->v[i]) {
            if (z[i] < lo[pos]) lo[pos] = z[i];
            if (z[i] > hi[pos]) hi[pos] = z[i];
            continue;
        }
        memmove(val + pos + 1, val + pos, (size_t)(q - pos) * sizeof *val);
        memmove(lo + pos + 1, lo + pos, (size_t)(q - pos) * sizeof *lo);
        memmove(hi + pos + 1, hi + pos, (size_t)(q - pos) * sizeof *hi);
        val[pos] = t->v[i]; lo[pos] = hi[pos] = z[i]; q++;
    }
    double a0 = 1e-9, a1 = 100.0, beta;
    for (int it = 0; it < 200; it++) { /* the margin is concave in alpha */
        const double m1 = a0 + (a1 - a0) / 3, m2 = a1 - (a1 - a0) / 3;
        if (lp_margin(lo, hi, val, q, clipped, m1, &beta) < lp_margin(lo, hi, val, q, clipped, m2, &beta)) a0 = m1;
        else a1 = m2;
    }
    const double alpha = 0.5 * (a0 + a1);
    lp_fit f;
    f.margin = lp_margin(lo, hi, val, q, clipped, alpha, &beta);
    f.sd = 1.0 / alpha;
    f.mean = -beta / alpha;
    f.feasible = f.margin > 0;
    for (int i = 0; i < n && f.feasible; i++) { /* replay as R would */
        double r = nearbyint(f.mean + f.sd * z[i]);
        if (clipped) { if (r < val[0]) r = val[0]; if (r > val[q - 1]) r = val[q - 1]; }
        f.feasible = r == t->v[i];
    }
    return f;
}

/* ------------------------------------------------------------------ hits */
/* The r= expressions name sample.kind: it persists in an R session, so a bare set.seed(s)
   after a "Rounding" call would replay the wrong sampler. */

/* Hits are held until the seed is done, keeping the strongest per (target, family): the
   rejection streams of neighbouring k share their first values, so a true k=38 hit also
   matches a prefix at k=39 and k=40; only the best is printed. */
#define MAX_PENDING 32
typedef struct { const target *t; const char *family; double bits; char line[800]; } pending_hit;
static _Thread_local pending_hit pending[MAX_PENDING];
static _Thread_local int n_pending;
static _Thread_local uint64_t n_printed;

static void flush_hits(void) {
    if (!n_pending) return;
#pragma omp critical(hit_output)
    {
        for (int i = 0; i < n_pending; i++) fputs(pending[i].line, stdout);
        fflush(stdout);
    }
    n_printed += (uint64_t)n_pending;
    n_pending = 0;
}

static void print_hit(const target *t, uint32_t seed, const char *family, const char *kfield,
                      const char *offfield, int n_match, double bits, const char *extra) {
    char line[800];
    snprintf(line, sizeof line, "HIT %s seed=%" PRIu32 " set.seed=%" PRId32 " family=%s %s %s step=%d n_match=%d n=%d bits=%.1f %s\n",
             t->id, seed, (int32_t)seed, family, kfield, offfield, t->step, n_match, t->n, bits, extra);
    for (int i = 0; i < n_pending; i++)
        if (pending[i].t == t && !strcmp(pending[i].family, family)) {
            if (bits > pending[i].bits) { pending[i].bits = bits; memcpy(pending[i].line, line, sizeof line); }
            return;
        }
    if (n_pending == MAX_PENDING) flush_hits();
    pending[n_pending].t = t;
    pending[n_pending].family = family;
    pending[n_pending].bits = bits;
    memcpy(pending[n_pending].line, line, sizeof line);
    n_pending++;
}

static void report_uniform(const target *t, uint32_t seed, const char *family, uint32_t k, int c, int n_match, double bits) {
    char kf[32], of[48], ex[512];
    const int64_t A = (int64_t)t->vmin - (int64_t)t->step * c;
    /* k is the number of possible values; for round_runif the call's width d is k-1 */
    snprintf(kf, sizeof kf, "k=%" PRIu32, strcmp(family, "round_runif") ? k : k + 1);
    snprintf(of, sizeof of, "offset=%" PRId64, A);
    char vec[128];
    if (t->step == 1) snprintf(vec, sizeof vec, "%" PRId64 ":%" PRId64, A, A + (int64_t)k - 1);
    else snprintf(vec, sizeof vec, "seq(%" PRId64 ",by=%d,length.out=%" PRIu32 ")", A, t->step, k);
    const int32_t s32 = (int32_t)seed;
    if (!strcmp(family, "sample_rejection"))
        snprintf(ex, sizeof ex, "r=set.seed(%d,sample.kind=\"Rejection\");sample(%s,%d,TRUE)", s32, vec, t->n);
    else if (!strcmp(family, "sample_rounding")) {
        if (t->step == 1)
            snprintf(ex, sizeof ex, "r=set.seed(%d,sample.kind=\"Rounding\");sample(%s,%d,TRUE) alt=set.seed(%d);floor(runif(%d,%" PRId64 ",%" PRId64 "))",
                     s32, vec, t->n, s32, t->n, A, A + (int64_t)k);
        else
            snprintf(ex, sizeof ex, "r=set.seed(%d,sample.kind=\"Rounding\");sample(%s,%d,TRUE)", s32, vec, t->n);
    } else { /* round_runif: k is d */
        if (t->step == 1)
            snprintf(ex, sizeof ex, "r=set.seed(%d);round(runif(%d,%" PRId64 ",%" PRId64 "))", s32, t->n, A, A + (int64_t)k);
        else
            snprintf(ex, sizeof ex, "r=set.seed(%d);%" PRId64 "+%d*round(runif(%d,0,%" PRIu32 "))", s32, A, t->step, t->n, k);
    }
    print_hit(t, seed, family, kf, of, n_match, bits, ex);
}

/* A rank_runif candidate: try every rounding-type family exactly, else report the rank hit. */
static uint64_t handle_rank_runif(stream *s, const target *t, int dec, uint32_t seed) {
    const int nw = check_rank(s, t, dec, 0);
    uint64_t hits = 0;
    if (t->exact_ok && !dec) {
        fill(s, 1);
        int kmax = t->R + 1 + t->E;
        if (kmax > MAX_K) kmax = MAX_K;
        if (nw * (log2((double)kmax) + 1.0) >= min_bits) { /* bound for every family below */
            for (int k = t->R + 1; k <= kmax; k++) { /* floor(k*u): sample_rounding, floor/ceiling runif */
                const int c = (int)rounding_index((uint32_t)k, s->out[0]) - t->x[0];
                if (c < 0 || c > k - 1 - t->R) continue;
                const int nm = check_rounding(s, t, (uint32_t)k, c);
                const double bits = nm * log2((double)k);
                if (bits >= min_bits) { report_uniform(t, seed, "sample_rounding", (uint32_t)k, c, nm, bits); hits++; }
            }
            for (int d = t->R; d <= kmax - 1; d++) { /* round(a + d*u) */
                const int c = (int)round_index((uint32_t)d, s->out[0], 0) - t->x[0];
                if (c < 0 || c > d - t->R) continue;
                const int64_t A = (int64_t)t->vmin - (int64_t)t->step * c;
                const int nm = check_round(s, t, (uint32_t)d, c, t->step == 1 ? A : 0);
                const double bits = round_bits(t, (uint32_t)d, c, nm);
                if (bits >= min_bits) { report_uniform(t, seed, "round_runif", (uint32_t)d, c, nm, bits); hits++; }
            }
        }
    }
    if (!hits && t->rank_bits[nw] >= min_bits) {
        char ex[160];
        snprintf(ex, sizeof ex, "direction=%s r=set.seed(%d);runif(%d)", dec ? "decreasing" : "increasing", (int32_t)seed, t->n);
        print_hit(t, seed, "rank_runif", "k=-", "offset=-", nw, t->rank_bits[nw], ex);
        hits++;
    }
    return hits;
}

static uint64_t handle_rank_rnorm(stream *s, const target *t, int dec, uint32_t seed) {
    const int nw = check_rank(s, t, dec, 1);
    if (t->rank_bits[nw] < min_bits) return 0;
    char ex[400];
    if (!dec) {
        const lp_fit f = round_rnorm_fit(s, t, nw, 0), g = round_rnorm_fit(s, t, nw, 1);
        int32_t lo = t->v[0], hi = t->v[0];
        for (int i = 0; i < nw; i++) { if (t->v[i] < lo) lo = t->v[i]; if (t->v[i] > hi) hi = t->v[i]; }
        if (f.feasible)
            snprintf(ex, sizeof ex, "direction=increasing round_rnorm=1 mean=%.6g sd=%.6g clipped_round_rnorm=%d r=set.seed(%d);round(rnorm(%d,%.9g,%.9g))",
                     f.mean, f.sd, g.feasible, (int32_t)seed, t->n, f.mean, f.sd);
        else if (g.feasible)
            snprintf(ex, sizeof ex, "direction=increasing round_rnorm=0 clipped_round_rnorm=1 mean=%.6g sd=%.6g r=set.seed(%d);pmin(pmax(round(rnorm(%d,%.9g,%.9g)),%d),%d)",
                     g.mean, g.sd, (int32_t)seed, t->n, g.mean, g.sd, lo, hi);
        else
            snprintf(ex, sizeof ex, "direction=increasing round_rnorm=0 clipped_round_rnorm=0 r=set.seed(%d);rnorm(%d)", (int32_t)seed, t->n);
    } else {
        snprintf(ex, sizeof ex, "direction=decreasing r=set.seed(%d);rnorm(%d)", (int32_t)seed, t->n);
    }
    print_hit(t, seed, "rank_rnorm", "k=-", "offset=-", nw, t->rank_bits[nw], ex);
    return 1;
}

/* ------------------------------------------------------------------ --gen (for tests) */

static int gen_main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s --gen <what> <set.seed> [k] <n>\n", argv[0]); return 2; }
    const char *what = argv[2];
    const uint32_t seed = (uint32_t)(int32_t)strtol(argv[3], NULL, 10);
    const int has_k = strcmp(what, "words") && strcmp(what, "rnorm");
    if (has_k && argc < 6) { fprintf(stderr, "%s needs k\n", what); return 2; }
    const uint32_t k = has_k ? (uint32_t)strtoul(argv[4], NULL, 10) : 0;
    int n = atoi(argv[has_k ? 5 : 4]);
    static stream s;
    stream_init(&s, seed);
    int j = 0;
    if (!strcmp(what, "rnorm") && 2 * n > MAX_WORDS) n = MAX_WORDS / 2;
    if (strcmp(what, "rnorm") && strcmp(what, "sample_rejection") && n > MAX_WORDS) n = MAX_WORDS;
    for (int i = 0; i < n; i++) {
        if (!strcmp(what, "words")) { fill(&s, i + 1); printf("%" PRIu32 "\n", s.out[i]); }
        else if (!strcmp(what, "sample_rejection")) {
            const int z = next_rejection(&s, &j, k);
            if (z < 0) break;
            printf("%d\n", z + 1);
        } else if (!strcmp(what, "sample_rounding")) { fill(&s, i + 1); printf("%" PRIu32 "\n", rounding_index(k, s.out[i]) + 1); }
        else if (!strcmp(what, "round_runif")) { fill(&s, i + 1); printf("%" PRIu32 "\n", round_index(k, s.out[i], 0)); }
        else if (!strcmp(what, "rnorm")) { fill(&s, 2 * i + 2); printf("%.17g\n", rnorm_of(s.out[2 * i], s.out[2 * i + 1])); }
        else { fprintf(stderr, "unknown --gen %s\n", what); return 2; }
    }
    return 0;
}

/* ------------------------------------------------------------------ main */

int main(int argc, char **argv) {
    TO_MT0 = lcg_power(52);
    JUMP_M = lcg_power(MT_M);
    if (argc > 1 && !strcmp(argv[1], "--gen")) return gen_main(argc, argv);
    if (argc < 2) {
        fprintf(stderr, "usage: %s <targets.txt> [min_bits|0=auto] [seed_lo seed_hi]\n", argv[0]);
        return 2;
    }
    const double min_bits_arg = argc > 2 ? atof(argv[2]) : 0.0;
    const int64_t seed_lo = argc > 4 ? strtoll(argv[3], NULL, 10) : 0;
    const int64_t seed_hi = argc > 4 ? strtoll(argv[4], NULL, 10) : (INT64_C(1) << 32);
    if (seed_lo < 0 || seed_hi > (INT64_C(1) << 32) || seed_lo >= seed_hi) {
        fprintf(stderr, "need 0 <= seed_lo < seed_hi <= 2^32\n");
        return 2;
    }

    int skipped = 0, skipped_ties = 0;
    load_targets(argv[1], &skipped);
    if (n_targets == 0) { fprintf(stderr, "no usable targets\n"); return 2; }
    build_rank_index(&skipped_ties);
    const double hyp_rej = build_rejection_index();
    double hyp_other = 0.0;
    int n_exact = 0;
    for (int i = 0; i < n_targets; i++) {
        const target *t = &T[i];
        n_exact += t->exact_ok;
        if (!t->rank_indexed) continue;
        hyp_other += 4; /* rank_runif and rank_rnorm, both directions */
        if (!t->exact_ok) continue;
        int kmax = t->R + 1 + t->E;
        if (kmax > MAX_K) kmax = MAX_K;
        for (int k = t->R + 1; k <= kmax; k++) hyp_other += 2.0 * (k - t->R); /* sample_rounding, round_runif */
    }
    const double log2_search = 32.0 + log2(hyp_rej + hyp_other);
    min_bits = min_bits_arg > 0 ? min_bits_arg : ceil(log2_search + 10.0);

    size_t rej_entries = 0;
    fprintf(stderr, "targets=%d skipped=%d exact_ok=%d rank_indexed=%d rank_skipped_ties=%d rank_entries=%" PRIu32 "\n",
            n_targets, skipped, n_exact, n_targets - skipped_ties, skipped_ties, rank_start[RANK_CODES]);
    for (int a = 0; a < n_active; a++) {
        const rej_class *cl = &RC[active_classes[a]];
        rej_entries += cl->ne;
        fprintf(stderr, "  rejection class bits=%d k=%" PRIu32 "..%" PRIu32 " prefix=%d entries=%zu\n",
                cl->b, cl->kmin, cl->kmax, cl->m, cl->ne);
    }
    fprintf(stderr, "hypotheses: rejection=%.0f rounding+round+rank=%.0f log2_search=%.2f min_bits=%.1f threads=%d seeds=[%" PRId64 ",%" PRId64 ")\n",
            hyp_rej, hyp_other, log2_search, min_bits, omp_get_max_threads(), seed_lo, seed_hi);

    uint64_t n_hits = 0, n_candidates = 0;
    const double t0 = omp_get_wtime();
#pragma omp parallel reduction(+ : n_hits, n_candidates)
    {
        stream *s = malloc(sizeof *s);
        if (!s) { perror("malloc"); exit(2); }
#pragma omp for schedule(dynamic, 1 << 14)
        for (int64_t s64 = seed_lo; s64 < seed_hi; s64++) {
            const uint32_t seed = (uint32_t)s64;
            stream_init(s, seed);
            fill(s, 2 * RANK_L);

            /* rank patterns of the first 10 uniforms and the first 10 normals */
            uint64_t ku[RANK_L], kn[RANK_L];
            for (int i = 0; i < RANK_L; i++) { ku[i] = s->out[i]; kn[i] = rnorm_key(s, i); }
            const uint32_t code[2] = {perm_code(ku), perm_code(kn)};
            for (int rn = 0; rn <= 1; rn++) {
                const uint32_t c = code[rn];
                if (!(rank_bitmap[c >> 3] & (1u << (c & 7)))) continue;
                for (uint32_t e = rank_start[c]; e < rank_start[c + 1]; e++) {
                    const target *t = &T[rank_payload[e] >> 1];
                    const int dec = rank_payload[e] & 1;
                    n_candidates++;
                    if (rn) handle_rank_rnorm(s, t, dec, seed); else handle_rank_runif(s, t, dec, seed);
                }
            }

            /* sample_rejection, one bit class at a time */
            for (int a = 0; a < n_active; a++) {
                const rej_class *cl = &RC[active_classes[a]];
                const int b = cl->b, m = cl->m;
                const uint32_t mask = (1u << b) - 1u, nslots = 1u << cl->logsize;
                uint32_t k = cl->kmin;
                while (k <= cl->kmax) {
                    uint64_t key = 0;
                    uint32_t zrej = 1u << b; /* smallest rejected value seen */
                    int got = 0, j = 0;
                    while (got < m && j < MAX_WORDS) {
                        if (j >= s->filled) fill(s, j + 16);
                        const uint32_t z = (s->out[j++] >> 16) & mask;
                        if (z < k) { key = (key << b) | z; got++; }
                        else if (z < zrej) zrej = z;
                    }
                    /* the same prefix holds for every k' in [k, kend] */
                    const uint32_t kend = zrej < cl->kmax ? zrej : cl->kmax;
                    if (got == m) {
                        for (uint32_t h = hslot(key, cl->logsize); cl->scount[h]; h = (h + 1) & (nslots - 1)) {
                            if (cl->skey[h] != key) continue;
                            for (uint32_t e = cl->sfirst[h]; e < cl->sfirst[h] + cl->scount[h]; e++) {
                                const rej_entry *en = &cl->e[e];
                                const uint32_t ka = en->klo > k ? en->klo : k, kb = en->khi < kend ? en->khi : kend;
                                for (uint32_t kk = ka; kk <= kb; kk++) {
                                    const target *t = &T[en->t];
                                    n_candidates++;
                                    const int nm = check_rejection(s, t, kk, en->c);
                                    const double bits = nm * log2((double)kk);
                                    if (bits >= min_bits) report_uniform(t, seed, "sample_rejection", kk, en->c, nm, bits);
                                }
                            }
                            break;
                        }
                    }
                    k = kend + 1;
                }
            }
            flush_hits();
        }
        n_hits += n_printed;
        free(s);
    }
    const double dt = omp_get_wtime() - t0;
    printf("DONE hits=%" PRIu64 " candidates=%" PRIu64 " seeds=%.0f targets=%d seconds=%.1f threads=%d log2_search=%.2f min_bits=%.1f\n",
           n_hits, n_candidates, (double)(seed_hi - seed_lo), n_targets, dt, omp_get_max_threads(), log2_search, min_bits);
    return 0;
}
