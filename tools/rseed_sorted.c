/*
 * rseed_sorted: find the R seed behind a published column whose order was lost.
 *
 * rseed_index matches the rank order of consecutive values, so it cannot see a column
 * that was sorted (sort(rnorm(n, m, s)), a spreadsheet sort) or shuffled (sample(x)).
 * This tool treats a column as a set and asks: after sorting, is it an affine image
 * a + b*z of the first n draws of some seed's rnorm or runif stream, rounded to the
 * printed decimals? The column is assumed to be the whole sample, draws 0..n-1. Since
 * set.seed(69069 s + 1) is the stream of set.seed(s) moved on by one word (for the
 * first ~226 words), scanning stream position 0 over all seeds also covers a sample
 * that starts a few words into a session; the seed reported is then one of a family.
 *
 * Index. For each length n among the targets, a seed keeps the three smallest and
 * three largest of its first n draws (a running top-3, no sort; order comes from the
 * 59-bit inversion key, so qnorm runs only on draws that are extremes) and forms four
 * affine-invariant ratios of extreme gaps to the range:
 *     e1 = (z2 - z1)/(zn - z1)          e2 = (zn - z(n-1))/(zn - z1)
 *     e3 = (z3 - z2)/(zn - z1)          e4 = (z(n-1) - z(n-2))/(zn - z1)
 * A target gives each ratio as an interval, by interval arithmetic over the rounding
 * intervals of its printed values, so rounding is tolerated rigorously. (e1, e2) are
 * bucketed on a grid per (stream, n), with the target entered in every cell its box
 * touches, so a seed makes one probe per length; e3 and e4 filter further.
 *
 * Confirmation. A candidate is decided exactly: sort all n draws, then ask whether
 * some (a, b) puts every a + b*z(i) inside the i-th value's rounding interval
 * [L_i, U_i]. Eliminating a (Fourier-Motzkin) leaves b in the intersection over pairs
 * z_i > z_j of [(L_i - U_j)/(z_i - z_j), (U_i - L_j)/(z_i - z_j)], which is nonempty
 * iff a solution exists. The reported (a, b) is the shortest decimal pair inside the
 * feasible region. A reflected set (b < 0, e.g. 1 - runif(n)) is searched as well.
 *
 * Generation. set.seed(s) makes mt[k] = LCG^(52+k)(s), LCG(x) = 69069 x + 1, so each
 * original state word is an affine function of the seed (two table entries). Output
 * words 0..226 need only mt[k], mt[k+1] and mt[k+397], so a short stream costs O(1)
 * per word without initialising the state. Words 227..623 also need word k-227 of the
 * new block, and later blocks run the ordinary recurrence, so every n up to MAX_N is
 * exact (checked bit for bit against R 4.3.3 over 4000 words, 7 blocks). rnorm
 * (inversion: two words per draw) stays in the short part for n <= 113, runif for
 * n <= 227.
 *
 * Evidence. bits = -log2 of a union bound on the chance that one wrong seed matches
 * the column, computed per stream from the printed values (see target_bits). It is
 * charged for both fitted parameters and gets no credit for order (the log2(n!/ties)
 * that sorting gave up is subtracted). A (target, stream) pair is searched only if it
 * can reach the threshold log2(2^32 seeds * 2 signs * K pairs) + 10, where K is the
 * number of pairs searched (largest self-consistent K), or min_bits if that is higher.
 *
 * Usage: rseed_sorted [--masked] <targets.txt> [min_bits|auto|all] [seed_lo seed_hi]
 *   Default mode: "<id> v1 v2 ..." one column per line, values as printed (the number
 *   of decimals sets each value's rounding step), any order, 15 <= n <= MAX_N.
 *   --masked mode: "<id> <full_n> <linear|log> <idx0>:<val0> <idx1>:<val1> ..."
 *   supports sorted samples of total size full_n with withheld interior ranks (as long
 *   as extremes 0, 1, 2 and full_n-3, full_n-2, full_n-1 are visible) and exact
 *   log-space rounding intervals when mode is "log".
 * Output: "HIT ..." per confirmed match, then "DONE ...". Diagnostics go to stderr.
 * Set RSEED_SORTED_LIST=1 to list the searched (target, stream) pairs on stderr.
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
#define MT_FIRST 227 /* output words 0..226 need only the seeded state */
#define MATRIX_A 0x9908b0dfu
#define UPPER 0x80000000u
#define LOWER 0x7fffffffu
#define MIN_N 15
#define MAX_N 2000
#define MAX_WORDS (2 * MAX_N)
#define GRID 128
#define LINE_MAX_BYTES (1 << 22)
#define N_STREAMS 2 /* 0 = runif, 1 = rnorm */
#define CALIB_SEEDS 2048
/* An entry whose filters pass more seeds than this (measured on the calibration seeds)
   is not screened by the index at a sane cost; it is left out and listed. */
#define PRE_CAP 0.05   /* fraction of seeds passing the four extreme-gap filters */
#define FULL_CAP 0.005 /* fraction of seeds passing all seven filters */
#define MASKED_PRE_CAP 0.20
#define MASKED_FULL_CAP 0.02

static const char *STREAM_NAME[N_STREAMS] = {"runif", "rnorm"};
static int masked_mode = 0;

/* ---------------------------------------------------------------- R's arithmetic */

/* R must be matched bit for bit, so no fused multiply-add in this block. */
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")

/* qnorm5(p, 0, 1, lower_tail = TRUE, log_p = FALSE) from R's nmath/qnorm.c (AS 241).
   p is in [2^-59, 1) here, so r = sqrt(-log(min(p, 1-p))) < 6.5 and the log_p and
   r >= 816 branches of R's code are never reached. */
static double qnorm_r(double p) {
    const double q = p - 0.5;
    double r, val;
    if (fabs(q) <= 0.425) {
        r = .180625 - q * q;
        return q * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r + 67265.770927008700853) * r +
                        45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r +
                     133.14166789178437745) * r + 3.387132872796366608) /
               (((((((r * 5226.495278852854561 + 28729.085735721942674) * r + 39307.89580009271061) * r +
                    21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r +
                 42.313330701600911252) * r + 1.);
    }
    r = sqrt(-log(q > 0 ? (0.5 - p + 0.5) : p));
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

/* unif_rand() for Mersenne-Twister: MT_genrand() then fixup(); 1 - x > 0 always holds. */
static double unif_word(uint32_t w) {
    const double x = (double)w * 2.3283064365386963e-10;
    return x <= 0.0 ? 0.5 * 2.328306437080797e-10 : x;
}

/* norm_rand() for INVERSION (R's default normal.kind). */
static double norm_words(uint32_t w0, uint32_t w1) {
    double u = unif_word(w0);
    u = (int)(134217728 * u) + unif_word(w1);
    return qnorm_r(u / 134217728);
}
#pragma GCC pop_options

/* ------------------------------------------------------------------ generator */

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

static affine32 TO_MT0;
static uint32_t STATE_A[MT_N], STATE_C[MT_N]; /* original mt[k] = STATE_A[k] * seed + STATE_C[k] */

static void init_state_tables(void) {
    affine32 f = TO_MT0;
    for (int k = 0; k < MT_N; k++) {
        STATE_A[k] = f.a;
        STATE_C[k] = f.c;
        f.a *= 69069u;
        f.c = f.c * 69069u + 1u;
    }
}

#define MAG(y) ((0u - ((y) & 1u)) & MATRIX_A)

/* One full MT19937 block in place: mt becomes the next 624 untempered words. */
static inline void mt_block(uint32_t *restrict mt) {
    int k;
    for (k = 0; k < MT_N - MT_M; k++) {
        const uint32_t y = (mt[k] & UPPER) | (mt[k + 1] & LOWER);
        mt[k] = mt[k + MT_M] ^ (y >> 1) ^ MAG(y);
    }
    for (; k < MT_N - 1; k++) {
        const uint32_t y = (mt[k] & UPPER) | (mt[k + 1] & LOWER);
        mt[k] = mt[k + (MT_M - MT_N)] ^ (y >> 1) ^ MAG(y);
    }
    const uint32_t y = (mt[MT_N - 1] & UPPER) | (mt[0] & LOWER);
    mt[MT_N - 1] = mt[MT_M - 1] ^ (y >> 1) ^ MAG(y);
}

/* Fill out[0 .. W) with the 32-bit outputs of set.seed(seed); mt[] is scratch. Every
   original state word is an affine function of the seed, so no LCG chain is walked.
   Words 0..226 need only original words k, k+1, k+397; past that the full block is
   made, and later blocks follow the ordinary recurrence. All loops vectorise. */
static void gen_words(uint32_t seed, int W, uint32_t *restrict out, uint32_t *restrict mt) {
    if (W <= MT_FIRST) {
        for (int k = 0; k <= W; k++) mt[k] = STATE_A[k] * seed + STATE_C[k];
        for (int k = MT_M; k < MT_M + W; k++) mt[k] = STATE_A[k] * seed + STATE_C[k];
        for (int k = 0; k < W; k++) {
            const uint32_t y = (mt[k] & UPPER) | (mt[k + 1] & LOWER);
            out[k] = temper(mt[k + MT_M] ^ (y >> 1) ^ MAG(y));
        }
        return;
    }
    for (int k = 0; k < MT_N; k++) mt[k] = STATE_A[k] * seed + STATE_C[k];
    for (int done = 0; done < W; done += MT_N) {
        mt_block(mt);
        const int m = W - done < MT_N ? W - done : MT_N;
        for (int k = 0; k < m; k++) out[done + k] = temper(mt[k]);
    }
}

/* 59-bit order key of draw i: the order of the draws, without calling qnorm. */
static inline uint64_t key_of(const uint32_t *w, int st, int i) {
    return st ? ((uint64_t)(w[2 * i] >> 5) << 32) | w[2 * i + 1] : (uint64_t)w[i];
}

/* -------------------------------------------------------------------- targets */

typedef struct {
    char id[48];
    int n;                    /* full sample size */
    int m;                    /* visible count (m == n when unmasked) */
    int is_log;               /* 1 if log-space intervals (--masked with mode "log") */
    int *pos_of;              /* length n: index in 0..m-1 or -1 when masked; NULL if unmasked */
    double *raw_v, *raw_step; /* length m: printed values and rounding steps */
    double *v, *lo, *hi;      /* length m: transformed (linear or log) values and [lo, hi] */
    double bits[N_STREAMS];
    int active[N_STREAMS];
} target;

#define N_BOX 7
typedef struct {
    double box[N_BOX][2]; /* intervals for e1..e4 (first cache line), then m1..m3 */
    int t, sign, stream, pad;
} entry; /* 128 bytes, 64-aligned */

typedef struct {
    int n, stream;
    double scale;      /* grid cells per unit of e */
    uint32_t occ_base; /* index of this slot's first occupied cell in occ_start[] */
    uint16_t cum[GRID * GRID / 64]; /* occupied cells before each bitmap word */
    uint64_t bitmap[GRID * GRID / 64];
} slot;

static target *targets;
static int n_targets;
static entry *entries;
static int n_entries;
static slot *slots;
static int n_slots;
static int slot_of[N_STREAMS][MAX_N + 1];
static uint32_t *cell_ent; /* entry ids, grouped by occupied cell in (slot, cell) order */
typedef struct {
    float lo[4], hi[4];  /* union of its entries' e1..e4 boxes, rounded outward */
    uint32_t start, end; /* its entries: cell_ent[start .. end) */
} occ_cell;
static occ_cell *occ;
static int nmax_stream[N_STREAMS];
static int len_list[N_STREAMS][MAX_N + 1], n_lens[N_STREAMS]; /* target lengths, ascending */

/* Rounding step of a printed number: 10^-(digits after the point - exponent). */
static double step_of(const char *s) {
    const char *dot = strchr(s, '.');
    const char *e = strpbrk(s, "eE");
    int frac = 0;
    if (dot) {
        const char *end = e ? e : s + strlen(s);
        frac = (int)(end - dot - 1);
    }
    const int ex = e ? atoi(e + 1) : 0;
    return pow(10.0, ex - frac);
}

typedef struct { double v, step; } vs_pair;

static int cmp_vs(const void *p, const void *q) {
    const vs_pair *a = p, *b = q;
    return a->v < b->v ? -1 : a->v > b->v;
}

typedef struct { int idx; double v, step; } ivs_pair;

static int cmp_ivs(const void *p, const void *q) {
    const ivs_pair *a = p, *b = q;
    return a->idx < b->idx ? -1 : a->idx > b->idx;
}

/* Evidence in bits that a match is not chance, per stream (see the header).
   With d_i the width of value i's rounding interval and the (a, b) grid chosen so that
   matching anywhere implies matching a grid point within d_i + d_min:
   P(one seed matches) <= sum over grid points of  n!/prod(ties!) * prod_i p_i(a, b).
   rnorm: p_i = (d_i + d_min) phi(t_i)/s at the normal fit (mean, MLE sd s), and the sum
          over the grid is a Gaussian integral of width s/sqrt(n) x s/sqrt(2n) over cells
          of d_min/2 x d_min/(2 tmax).
   runif: p_i = (d_i + d_min)/b, b >= range R; the sum over (a, b) gives R^2/((n-1)(n-2))
          over cells of d_min/2 x d_min/2.
   Ties earn their multinomial credit; order earns nothing. */
static void target_bits(target *t) {
    const int n = t->m;
    double mean = 0, ss = 0, dmin = INFINITY, maxdev = 0;
    for (int i = 0; i < n; i++) mean += t->v[i];
    mean /= n;
    for (int i = 0; i < n; i++) {
        const double d = t->v[i] - mean;
        ss += d * d;
        if (fabs(d) > maxdev) maxdev = fabs(d);
        const double w = t->hi[i] - t->lo[i];
        if (w < dmin) dmin = w;
    }
    const double s = sqrt(ss / n), R = t->v[n - 1] - t->v[0];
    double perm = lgamma(n + 1.0) / M_LN2;
    for (int i = 0; i < n;) { /* identical printed values (sorted, so adjacent) */
        int j = i + 1;
        while (j < n && t->raw_v[j] == t->raw_v[i] && t->raw_step[j] == t->raw_step[i]) j++;
        perm -= lgamma(j - i + 1.0) / M_LN2;
        i = j;
    }
    if (!(s > 0) || !(R > 0)) { t->bits[0] = t->bits[1] = -1e9; return; }
    const double tmax = maxdev / s;
    double bn = 0, bu = 0;
    for (int i = 0; i < n; i++) {
        const double w = (t->hi[i] - t->lo[i]) + dmin;
        bn += log2(s / w);
        bu += log2(R / w);
    }
    bn += n * (0.5 * log2(2 * M_PI) + 0.5 / M_LN2) - perm;
    bn -= 2 * log2(s / dmin) + log2(8 * M_PI * tmax / (M_SQRT2 * n));
    bu -= perm;
    bu -= 2 * log2(R / dmin) - log2((n - 1.0) * (n - 2.0)) + 2;
    t->bits[1] = bn;
    t->bits[0] = bu;
}

static int load_targets(const char *path, int *skipped_short, int *skipped_long) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(2); }
    char *line = malloc(LINE_MAX_BYTES);
    vs_pair *buf = malloc(sizeof *buf * (MAX_N + 1));
    int cap = 0;
    while (fgets(line, LINE_MAX_BYTES, f)) {
        char *save = NULL, *tok = strtok_r(line, " \t\r\n", &save);
        if (!tok) continue;
        char id[48];
        snprintf(id, sizeof id, "%s", tok);
        int n = 0, too_long = 0;
        while ((tok = strtok_r(NULL, " \t\r\n", &save))) {
            if (n == MAX_N) { too_long = 1; break; }
            buf[n].v = strtod(tok, NULL);
            buf[n].step = step_of(tok);
            n++;
        }
        if (too_long) { (*skipped_long)++; continue; }
        if (n < MIN_N) { (*skipped_short)++; continue; }
        qsort(buf, n, sizeof *buf, cmp_vs);
        if (n_targets == cap) {
            cap = cap ? 2 * cap : 1024;
            targets = realloc(targets, sizeof *targets * cap);
        }
        target *t = &targets[n_targets];
        memset(t, 0, sizeof *t);
        memcpy(t->id, id, sizeof id);
        t->n = n;
        t->m = n;
        t->is_log = 0;
        t->pos_of = NULL;
        t->raw_v = malloc(sizeof(double) * 4 * n);
        t->raw_step = t->raw_v + n;
        t->v = t->raw_v;
        t->lo = t->raw_v + 2 * n;
        t->hi = t->raw_v + 3 * n;
        double maxabs = 0;
        for (int i = 0; i < n; i++) if (fabs(buf[i].v) > maxabs) maxabs = fabs(buf[i].v);
        for (int i = 0; i < n; i++) {
            /* slack: printing and qnorm differences at the 1e-15 level, never more */
            const double h = 0.5 * buf[i].step * (1 + 1e-9) + 1e-13 * maxabs;
            t->raw_v[i] = buf[i].v;
            t->raw_step[i] = buf[i].step;
            t->lo[i] = buf[i].v - h;
            t->hi[i] = buf[i].v + h;
        }
        target_bits(t);
        n_targets++;
    }
    fclose(f);
    free(line);
    free(buf);
    return n_targets;
}

static int load_targets_masked(const char *path, int *skipped_short, int *skipped_long) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(2); }
    char *line = malloc(LINE_MAX_BYTES);
    ivs_pair *buf = malloc(sizeof *buf * (MAX_N + 1));
    int cap = 0;
    while (fgets(line, LINE_MAX_BYTES, f)) {
        char *save = NULL, *tok = strtok_r(line, " \t\r\n", &save);
        if (!tok || tok[0] == '#') continue;
        char id[48];
        snprintf(id, sizeof id, "%s", tok);
        tok = strtok_r(NULL, " \t\r\n", &save);
        if (!tok) continue;
        const int full_n = atoi(tok);
        tok = strtok_r(NULL, " \t\r\n", &save);
        if (!tok) continue;
        int is_log = 0;
        if (strcmp(tok, "log") == 0) is_log = 1;
        else if (strcmp(tok, "linear") != 0) {
            fprintf(stderr, "invalid mode '%s' in %s (use linear|log)\n", tok, id);
            exit(2);
        }
        if (full_n > MAX_N) { (*skipped_long)++; continue; }
        if (full_n < MIN_N) { (*skipped_short)++; continue; }
        int m = 0;
        while ((tok = strtok_r(NULL, " \t\r\n", &save))) {
            char *colon = strchr(tok, ':');
            if (!colon) { fprintf(stderr, "bad token '%s' in %s (expected idx:val)\n", tok, id); exit(2); }
            *colon = '\0';
            const int idx = atoi(tok);
            const char *vstr = colon + 1;
            if (idx < 0 || idx >= full_n) {
                fprintf(stderr, "idx %d out of range [0, %d) in %s\n", idx, full_n, id);
                exit(2);
            }
            if (m >= full_n) { fprintf(stderr, "too many entries in %s\n", id); exit(2); }
            buf[m].idx = idx;
            buf[m].v = strtod(vstr, NULL);
            buf[m].step = step_of(vstr);
            m++;
        }
        if (m < MIN_N) { (*skipped_short)++; continue; }
        qsort(buf, m, sizeof *buf, cmp_ivs);
        if (n_targets == cap) {
            cap = cap ? 2 * cap : 64;
            targets = realloc(targets, sizeof *targets * cap);
        }
        target *t = &targets[n_targets];
        memset(t, 0, sizeof *t);
        memcpy(t->id, id, sizeof id);
        t->n = full_n;
        t->m = m;
        t->is_log = is_log;
        t->pos_of = malloc(sizeof(int) * full_n);
        for (int r = 0; r < full_n; r++) t->pos_of[r] = -1;
        t->raw_v = malloc(sizeof(double) * 5 * m);
        t->raw_step = t->raw_v + m;
        t->v = t->raw_v + 2 * m;
        t->lo = t->raw_v + 3 * m;
        t->hi = t->raw_v + 4 * m;
        double maxabs = 0;
        for (int i = 0; i < m; i++) if (fabs(buf[i].v) > maxabs) maxabs = fabs(buf[i].v);
        int ok = 1;
        for (int i = 0; i < m; i++) {
            if (t->pos_of[buf[i].idx] >= 0) { ok = 0; break; }
            t->pos_of[buf[i].idx] = i;
            t->raw_v[i] = buf[i].v;
            t->raw_step[i] = buf[i].step;
            const double h = 0.5 * buf[i].step * (1 + 1e-9) + 1e-13 * maxabs;
            if (is_log) {
                if (buf[i].v - h <= 0) { ok = 0; break; }
                t->v[i] = log(buf[i].v);
                t->lo[i] = log(buf[i].v - h) - 1e-13;
                t->hi[i] = log(buf[i].v + h) + 1e-13;
            } else {
                t->v[i] = buf[i].v;
                t->lo[i] = buf[i].v - h;
                t->hi[i] = buf[i].v + h;
            }
        }
        if (!ok || t->pos_of[0] < 0 || t->pos_of[1] < 0 || t->pos_of[2] < 0 ||
            t->pos_of[full_n - 3] < 0 || t->pos_of[full_n - 2] < 0 || t->pos_of[full_n - 1] < 0) {
            fprintf(stderr, "skip %s: missing required extremes, duplicate index, or nonpositive log\n", id);
            free(t->pos_of);
            free(t->raw_v);
            continue;
        }
        target_bits(t);
        n_targets++;
    }
    fclose(f);
    free(line);
    free(buf);
    return n_targets;
}

/* --------------------------------------------------------------------- index */

/* Interval of (y_a - y_b)/(y_top - y_bottom) over the rounding intervals. */
static void ratio_box(const double *L, const double *U, int a, int b, int n, double out[2]) {
    const double den_lo = L[n - 1] - U[0], den_hi = U[n - 1] - L[0];
    double num_lo = L[a] - U[b], num_hi = U[a] - L[b];
    if (num_lo < 0) num_lo = 0;
    double lo = num_lo / den_hi, hi = num_hi / den_lo;
    if (hi > 1) hi = 1;
    out[0] = lo * (1 - 1e-12) - 1e-15;
    out[1] = hi * (1 + 1e-12) + 1e-15;
}

/* Middle ranks (0-based) for the second filter: m_j = (y(k_j) - y(0))/(y(n-1) - y(0)).
   In masked mode, sample n/4, 3n/4, and n/10 to avoid typical middle-block gaps. */
static inline int mid_rank(int n, int j) {
    if (masked_mode) return j == 0 ? n / 4 : j == 1 ? (3 * n) / 4 : n / 10;
    return j == 0 ? n / 2 : j == 1 ? n / 4 : (3 * n) / 4;
}

/* Rounding intervals in the orientation of an entry: sign -1 reflects (v -> -v).
   For masked targets, withheld interior ranks inherit monotonic brackets from visible neighbors. */
static void oriented(const target *t, int sign, double *L, double *U, int *vis_mask) {
    const int n = t->n;
    if (!t->pos_of) {
        for (int k = 0; k < n; k++) {
            if (sign > 0) { L[k] = t->lo[k]; U[k] = t->hi[k]; }
            else { L[k] = -t->hi[n - 1 - k]; U[k] = -t->lo[n - 1 - k]; }
            if (vis_mask) vis_mask[k] = 1;
        }
        return;
    }
    for (int r = 0; r < n; r++) {
        const int src_r = sign > 0 ? r : n - 1 - r;
        const int k = t->pos_of[src_r];
        if (k >= 0) {
            if (vis_mask) vis_mask[r] = 1;
            if (sign > 0) { L[r] = t->lo[k]; U[r] = t->hi[k]; }
            else { L[r] = -t->hi[k]; U[r] = -t->lo[k]; }
        } else {
            if (vis_mask) vis_mask[r] = 0;
        }
    }
    for (int r = 1; r < n; r++) if (t->pos_of[sign > 0 ? r : n - 1 - r] < 0) L[r] = L[r - 1];
    for (int r = n - 2; r >= 0; r--) if (t->pos_of[sign > 0 ? r : n - 1 - r] < 0) U[r] = U[r + 1];
}

static int make_entry(int ti, int sign, int st, entry *e, double *L, double *U) {
    const target *t = &targets[ti];
    const int n = t->n;
    oriented(t, sign, L, U, NULL);
    if (!(L[n - 1] - U[0] > 0)) return 0; /* range not resolved by the rounding */
    e->t = ti;
    e->sign = sign;
    e->stream = st;
    ratio_box(L, U, 1, 0, n, e->box[0]);
    ratio_box(L, U, n - 1, n - 2, n, e->box[1]);
    ratio_box(L, U, 2, 1, n, e->box[2]);
    ratio_box(L, U, n - 2, n - 3, n, e->box[3]);
    for (int j = 0; j < 3; j++) ratio_box(L, U, mid_rank(n, j), 0, n, e->box[4 + j]);
    return 1;
}

/* ----------------------------------------------------------------- scanning */

typedef struct { uint64_t k; uint32_t i; } key_pair;

typedef struct {
    uint32_t words[MAX_WORDS];
    uint32_t mtn[MT_N];
    double z[MAX_N];
    uint64_t zdone[(MAX_N + 63) / 64];
    uint64_t keys[MAX_N]; /* order keys of the current stream's draws */
    key_pair kp[MAX_N];
    double zs[MAX_N], L[MAX_N], U[MAX_N];
    int vm[MAX_N], vi[MAX_N];
    float *calib; /* calibration: the N_BOX ratios per slot and sample seed */
    int calib_row;
    int mid_n; /* length whose middle-rank ratios are in mid[] */
    double mid[3];
    uint64_t hits, candidates, prefilter;
} ctx;

static inline double getz(ctx *T, int st, int i) {
    const uint64_t bit = 1ull << (i & 63);
    if (!(T->zdone[i >> 6] & bit)) {
        T->z[i] = st ? norm_words(T->words[2 * i], T->words[2 * i + 1]) : unif_word(T->words[i]);
        T->zdone[i >> 6] |= bit;
    }
    return T->z[i];
}

static int cmp_kp(const void *p, const void *q) {
    const key_pair *a = p, *b = q;
    return a->k < b->k ? -1 : a->k > b->k;
}

/* Shortest decimal in [lo, hi] (lo <= hi), or NAN. */
static double simplest_in(double lo, double hi) {
    if (!(lo <= hi)) return NAN;
    if (lo <= 0 && hi >= 0) return 0;
    double sgn = 1;
    if (hi < 0) { const double t = lo; lo = -hi; hi = -t; sgn = -1; }
    for (int e = (int)floor(log10(hi)) + 1; e >= -300; e--) {
        const double step = pow(10.0, e);
        const double m = ceil(lo / step);
        const double x = m * step;
        if (x >= lo && x <= hi) return sgn * x;
    }
    return sgn * 0.5 * (lo + hi);
}

static FILE *hit_out;
static double threshold;

/* Exact decision for one candidate (seed, stream, n, entry). */
static void full_check(ctx *T, int st, uint32_t seed, const entry *E, int n) {
    const target *t = &targets[E->t];
    T->candidates++;
    for (int i = 0; i < n; i++) { T->kp[i].k = T->keys[i]; T->kp[i].i = (uint32_t)i; }
    qsort(T->kp, n, sizeof *T->kp, cmp_kp);
    double *zs = T->zs, *L = T->L, *U = T->U;
    for (int k = 0; k < n; k++) zs[k] = getz(T, st, (int)T->kp[k].i);
    oriented(t, E->sign, L, U, T->vm);

    int m = 0;
    for (int r = 0; r < n; r++) if (T->vm[r]) T->vi[m++] = r;
    const int *vi = T->vi;

    /* b-interval: intersection over visible pairs; extremes first (fast rejection), then all pairs */
    double blo = 0, bhi = INFINITY;
#define PAIR(I, J)                                                                 \
    do {                                                                           \
        const double dz = zs[I] - zs[J];                                           \
        if (dz > 0) {                                                              \
            const double l = (L[I] - U[J]) / dz, h = (U[I] - L[J]) / dz;           \
            if (l > blo) blo = l;                                                  \
            if (h < bhi) bhi = h;                                                  \
        } else if (L[I] > U[J] || L[J] > U[I]) return;                             \
        if (blo > bhi) return;                                                     \
    } while (0)
    PAIR(vi[m - 1], vi[0]);
    for (int p = 1; p < m - 1; p++) { PAIR(vi[p], vi[0]); PAIR(vi[m - 1], vi[p]); }
    for (int pi = 2; pi < m - 1; pi++)
        for (int pj = 1; pj < pi; pj++) PAIR(vi[pi], vi[pj]);
#undef PAIR
    if (!(bhi > 0)) return;

    /* shortest decimal b, then shortest decimal a for that b; midpoints as fallback */
    double b = simplest_in(blo > 0 ? blo : bhi * 1e-12, bhi), a = NAN;
    for (int attempt = 0; attempt < 2; attempt++) {
        if (attempt == 1) b = 0.5 * (blo + bhi);
        double alo = -INFINITY, ahi = INFINITY;
        for (int p = 0; p < m; p++) {
            const int r = vi[p];
            if (L[r] - b * zs[r] > alo) alo = L[r] - b * zs[r];
            if (U[r] - b * zs[r] < ahi) ahi = U[r] - b * zs[r];
        }
        a = attempt == 0 ? simplest_in(alo, ahi) : 0.5 * (alo + ahi);
        int ok = alo <= ahi;
        for (int p = 0; p < m && ok; p++) {
            const int r = vi[p];
            const double y = a + b * zs[r];
            ok = y >= L[r] && y <= U[r];
        }
        if (ok) break;
        if (attempt == 1) return; /* only a numerically empty region: not a match */
    }
    /* exact: visible values whose own rounding interval (no slack) holds a + b z (or exp(a + b z)) */
    int exact = 0;
    for (int p = 0; p < m; p++) {
        const int r = vi[p];
        const int src_r = E->sign > 0 ? r : n - 1 - r;
        const int k = t->pos_of ? t->pos_of[src_r] : src_r;
        const double y = E->sign > 0 ? a + b * zs[r] : -(a + b * zs[r]);
        const double pred = t->is_log ? exp(y) : y;
        exact += fabs(pred - t->raw_v[k]) <= 0.5 * t->raw_step[k];
    }
    if (E->sign < 0) { a = -a; b = -b; }
    T->hits++;
#pragma omp critical(hit_output)
    {
        if (masked_mode) {
            fprintf(hit_out, "HIT %s seed=%" PRIu32 " set.seed=%" PRId32 " stream=%s mode=%s n=%d m=%d a=%.12g b=%.12g exact=%d/%d bits=%.0f\n",
                    t->id, seed, (int32_t)seed, STREAM_NAME[st], t->is_log ? "log" : "linear",
                    n, m, a, b, exact, m, t->bits[st]);
        } else {
            fprintf(hit_out, "HIT %s seed=%" PRIu32 " set.seed=%" PRId32 " stream=%s n=%d a=%.12g b=%.12g exact=%d/%d bits=%.0f\n",
                    t->id, seed, (int32_t)seed, STREAM_NAME[st], n, a, b, exact, n, t->bits[st]);
        }
        fflush(hit_out);
    }
}

/* The three middle-rank ratios m_j of the seed's first n draws, cached per length.
   Keys are uniform, so a 64-bucket histogram of their top bits locates each rank's
   bucket in one pass; the few keys in that bucket are then sorted. */
static void mid_ratios(ctx *T, int st, int n, const double *e) {
    const int sh = st ? 53 : 26; /* rnorm keys have 59 bits, runif keys 32 */
    uint16_t cnt[65] = {0};
    const uint64_t *keys = T->keys;
    for (int i = 0; i < n; i++) cnt[(keys[i] >> sh) + 1]++;
    for (int b = 0; b < 64; b++) cnt[b + 1] += cnt[b]; /* cnt[b] = keys in buckets < b */
    int bucket[3], have[3] = {0, 0, 0};
    for (int j = 0; j < 3; j++) {
        const int k = mid_rank(n, j);
        int b = 0;
        while (cnt[b + 1] <= k) b++;
        bucket[j] = b;
    }
    key_pair *m = T->kp; /* members of the three buckets, MAX_N/3 each at most */
    const int cap = MAX_N / 3;
    int overflow = 0;
    for (int i = 0; i < n; i++) {
        const int b = (int)(keys[i] >> sh);
        for (int j = 0; j < 3; j++)
            if (b == bucket[j]) {
                if (have[j] < cap) m[j * cap + have[j]++] = (key_pair){keys[i], (uint32_t)i};
                else overflow = 1;
                break;
            }
    }
    if (overflow) { /* never expected for random keys; stay exact anyway */
        for (int i = 0; i < n; i++) { m[i].k = keys[i]; m[i].i = (uint32_t)i; }
        qsort(m, n, sizeof *m, cmp_kp);
        for (int j = 0; j < 3; j++) T->mid[j] = (getz(T, st, (int)m[mid_rank(n, j)].i) - e[4]) * e[5];
        T->mid_n = n;
        return;
    }
    for (int j = 0; j < 3; j++) {
        key_pair *a = m + j * cap;
        int len = have[j], want = mid_rank(n, j) - cnt[bucket[j]];
        for (int x = 1; x < len; x++) { /* insertion sort: buckets hold ~n/64 keys */
            const key_pair v = a[x];
            int y = x;
            while (y > 0 && a[y - 1].k > v.k) { a[y] = a[y - 1]; y--; }
            a[y] = v;
        }
        /* two draws mapping to the same bucket in more than one j: shared lists */
        if (j > 0 && bucket[j] == bucket[j - 1]) { a = m + (j - 1) * cap; len = have[j - 1]; }
        if (j > 1 && bucket[j] == bucket[j - 2]) { a = m + (j - 2) * cap; len = have[j - 2]; }
        if (want >= len) { fprintf(stderr, "internal error: middle-rank selection\n"); exit(3); }
        T->mid[j] = (getz(T, st, (int)a[want].i) - e[4]) * e[5];
    }
    T->mid_n = n;
}

static void probe(ctx *T, int st, int sl, uint32_t seed, const double *e, int n) {
    const slot *S = &slots[sl];
    int c1 = (int)(e[0] * S->scale), c2 = (int)(e[1] * S->scale);
    if (c1 >= GRID) c1 = GRID - 1;
    if (c2 >= GRID) c2 = GRID - 1;
    const uint32_t cell = (uint32_t)(c1 * GRID + c2);
    const uint64_t word = S->bitmap[cell >> 6], below = word & ((1ull << (cell & 63)) - 1);
    if (!((word >> (cell & 63)) & 1)) return;
    const occ_cell *O = &occ[S->occ_base + S->cum[cell >> 6] + (uint32_t)__builtin_popcountll(below)];
    for (int j = 0; j < 4; j++)
        if (e[j] < O->lo[j] || e[j] > O->hi[j]) return;
    for (uint32_t x = O->start; x < O->end; x++) {
        const entry *E = &entries[cell_ent[x]];
        if (e[0] < E->box[0][0] || e[0] > E->box[0][1] || e[1] < E->box[1][0] || e[1] > E->box[1][1] ||
            e[2] < E->box[2][0] || e[2] > E->box[2][1] || e[3] < E->box[3][0] || e[3] > E->box[3][1])
            continue;
        T->prefilter++;
        int ok = 1;
        if (T->mid_n != n) mid_ratios(T, st, n, e);
        for (int j = 0; j < 3 && ok; j++) ok = T->mid[j] >= E->box[4 + j][0] && T->mid[j] <= E->box[4 + j][1];
        if (!ok) continue;
        full_check(T, st, seed, E, n);
    }
}

typedef struct {
    uint64_t bk[3], tk[3]; /* three smallest (ascending) and largest (descending) keys */
    int bi[3], ti[3];      /* their draw indices */
} extremes;

static inline int ext_add(extremes *x, uint64_t k, int i) {
    int changed = 0;
    if (k < x->bk[2]) {
        int j = 2;
        while (j > 0 && x->bk[j - 1] > k) { x->bk[j] = x->bk[j - 1]; x->bi[j] = x->bi[j - 1]; j--; }
        x->bk[j] = k; x->bi[j] = i; changed = 1;
    }
    if (k > x->tk[2]) {
        int j = 2;
        while (j > 0 && x->tk[j - 1] < k) { x->tk[j] = x->tk[j - 1]; x->ti[j] = x->ti[j - 1]; j--; }
        x->tk[j] = k; x->ti[j] = i; changed = 1;
    }
    return changed;
}

/* One stream of one seed: running extremes over the first nmax draws, a probe at each
   target length. T->words must already hold the seed's outputs. Draws that leave the
   extremes unchanged (almost all, past the first few dozen) are skipped eight at a
   time by a vectorised range test. */
static void scan_stream(ctx *T, int st, uint32_t seed) {
    const int nmax = nmax_stream[st];
    if (nmax == 0) return;
    uint64_t *restrict keys = T->keys;
    const uint32_t *restrict w = T->words;
    if (st) for (int i = 0; i < nmax; i++) keys[i] = ((uint64_t)(w[2 * i] >> 5) << 32) | w[2 * i + 1];
    else for (int i = 0; i < nmax; i++) keys[i] = w[i];
    memset(T->zdone, 0, sizeof(uint64_t) * ((nmax + 63) / 64));
    T->mid_n = -1;

    extremes x = {{UINT64_MAX, UINT64_MAX, UINT64_MAX}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    for (int i = 0; i < 3; i++) { /* first three fill both lists */
        int j = i;
        while (j > 0 && x.bk[j - 1] > keys[i]) { x.bk[j] = x.bk[j - 1]; x.bi[j] = x.bi[j - 1]; j--; }
        x.bk[j] = keys[i]; x.bi[j] = i;
        j = i;
        while (j > 0 && x.tk[j - 1] < keys[i]) { x.tk[j] = x.tk[j - 1]; x.ti[j] = x.ti[j - 1]; j--; }
        x.tk[j] = keys[i]; x.ti[j] = i;
    }
    int pos = 3, dirty = 1;
    double e[6] = {0, 0, 0, 0, 0, 1}; /* e1..e4, z(0), 1/(z(n-1) - z(0)) */
    const int *lens = len_list[st];
    for (int li = 0; li < n_lens[st]; li++) {
        const int n = lens[li];
        int i = pos;
        for (; i + 8 <= n; i += 8) {
            const uint64_t lo3 = x.bk[2], hi3 = x.tk[2];
            int any = 0;
            for (int j = 0; j < 8; j++) any |= (keys[i + j] < lo3) | (keys[i + j] > hi3);
            if (any)
                for (int j = 0; j < 8; j++) dirty |= ext_add(&x, keys[i + j], i + j);
        }
        for (; i < n; i++) dirty |= ext_add(&x, keys[i], i);
        pos = n;
        if (dirty) {
            const double z1 = getz(T, st, x.bi[0]), z2 = getz(T, st, x.bi[1]), z3 = getz(T, st, x.bi[2]);
            const double zn = getz(T, st, x.ti[0]), zn1 = getz(T, st, x.ti[1]), zn2 = getz(T, st, x.ti[2]);
            const double inv = 1.0 / (zn - z1);
            e[0] = (z2 - z1) * inv;
            e[1] = (zn - zn1) * inv;
            e[2] = (z3 - z2) * inv;
            e[3] = (zn1 - zn2) * inv;
            e[4] = z1;
            e[5] = inv;
            dirty = 0;
        }
        const int sl = slot_of[st][n];
        if (T->calib) {
            float *c = T->calib + ((size_t)sl * CALIB_SEEDS + T->calib_row) * N_BOX;
            for (int j = 0; j < 4; j++) c[j] = (float)e[j];
            mid_ratios(T, st, n, e);
            for (int j = 0; j < 3; j++) c[4 + j] = (float)T->mid[j];
            continue;
        }
        probe(T, st, sl, seed, e, n);
    }
}

/* ---------------------------------------------------------------------- main */

typedef struct { double bits; int t, st; } pair_rank;

static int cmp_rank(const void *p, const void *q) {
    const pair_rank *a = p, *b = q;
    return a->bits > b->bits ? -1 : a->bits < b->bits;
}

static int cmp_float(const void *p, const void *q) {
    const float a = *(const float *)p, b = *(const float *)q;
    return a < b ? -1 : a > b;
}

static int cmp_double(const void *p, const void *q) {
    const double a = *(const double *)p, b = *(const double *)q;
    return a < b ? -1 : a > b;
}

typedef struct { uint32_t slot, cell, ent; } cell_rec;

static int cmp_cell(const void *p, const void *q) {
    const cell_rec *a = p, *b = q;
    if (a->slot != b->slot) return a->slot < b->slot ? -1 : 1;
    if (a->cell != b->cell) return a->cell < b->cell ? -1 : 1;
    return a->ent < b->ent ? -1 : a->ent > b->ent;
}

int main(int argc, char **argv) {
    int argi = 1;
    if (argi < argc && strcmp(argv[argi], "--masked") == 0) {
        masked_mode = 1;
        argi++;
    }
    const int rem = argc - argi;
    if (rem < 1 || rem == 3 || rem > 4) {
        fprintf(stderr, "usage: %s [--masked] <targets.txt> [min_bits|auto|all] [seed_lo seed_hi]\n", argv[0]);
        return 2;
    }
    const char *target_path = argv[argi];
    const int allow_all = (rem > 1 && strcmp(argv[argi + 1], "all") == 0);
    const double min_bits = (rem > 1 && !allow_all && strcmp(argv[argi + 1], "auto") != 0)
                                ? atof(argv[argi + 1])
                                : 0.0;
    const int64_t seed_lo = rem > 3 ? strtoll(argv[argi + 2], NULL, 10) : 0;
    const int64_t seed_hi = rem > 3 ? strtoll(argv[argi + 3], NULL, 10) : (INT64_C(1) << 32);
    if (seed_lo < 0 || seed_hi > (INT64_C(1) << 32) || seed_lo >= seed_hi) {
        fprintf(stderr, "need 0 <= seed_lo < seed_hi <= 2^32\n");
        return 2;
    }
    hit_out = stdout;
    TO_MT0 = lcg_power(52);
    init_state_tables();

    int skipped_short = 0, skipped_long = 0;
    if (masked_mode) load_targets_masked(target_path, &skipped_short, &skipped_long);
    else load_targets(target_path, &skipped_short, &skipped_long);
    if (n_targets == 0) { fprintf(stderr, "no usable targets\n"); return 2; }

    /* Threshold: largest K whose K-th best pair still clears log2(2^32 * 2 * K) + 10 (or all if requested). */
    pair_rank *rk = malloc(sizeof *rk * 2 * n_targets);
    int n_rk = 0;
    for (int t = 0; t < n_targets; t++)
        for (int st = 0; st < N_STREAMS; st++) rk[n_rk++] = (pair_rank){targets[t].bits[st], t, st};
    qsort(rk, n_rk, sizeof *rk, cmp_rank);
    int K = 0;
    if (allow_all) {
        K = n_rk;
    } else {
        for (int k = 1; k <= n_rk; k++) {
            const double need = 33.0 + log2((double)k) + 10.0;
            if (rk[k - 1].bits >= need && rk[k - 1].bits >= min_bits) K = k; else break;
        }
    }
    const double auto_thr = 33.0 + log2(K > 0 ? (double)K : 1.0) + 10.0;
    threshold = allow_all ? -1e9 : (auto_thr > min_bits ? auto_thr : min_bits);
    int active_per[N_STREAMS] = {0, 0}, active_targets = 0;
    for (int k = 0; k < K; k++) {
        target *t = &targets[rk[k].t];
        t->active[rk[k].st] = 1;
        active_per[rk[k].st]++;
    }
    for (int t = 0; t < n_targets; t++)
        if (targets[t].active[0] || targets[t].active[1]) active_targets++;
    free(rk);
    if (K == 0) { fprintf(stderr, "no target can reach the evidence threshold\n"); return 2; }

    /* Entries and slots */
    double *L = malloc(sizeof(double) * MAX_N), *U = malloc(sizeof(double) * MAX_N);
    entries = aligned_alloc(64, sizeof *entries * 4 * (size_t)n_targets);
    for (int st = 0; st < N_STREAMS; st++)
        for (int n = 0; n <= MAX_N; n++) slot_of[st][n] = -1;
    int degenerate = 0;
    for (int t = 0; t < n_targets; t++)
        for (int st = 0; st < N_STREAMS; st++) {
            if (!targets[t].active[st]) continue;
            for (int sign = 1; sign >= -1; sign -= 2) {
                if (!make_entry(t, sign, st, &entries[n_entries], L, U)) { degenerate++; continue; }
                n_entries++;
                const int n = targets[t].n;
                if (slot_of[st][n] < 0) slot_of[st][n] = n_slots++;
            }
        }
    slots = calloc((size_t)n_slots, sizeof *slots);
    for (int st = 0; st < N_STREAMS; st++)
        for (int n = 0; n <= MAX_N; n++)
            if (slot_of[st][n] >= 0) {
                slots[slot_of[st][n]].n = n;
                slots[slot_of[st][n]].stream = st;
                len_list[st][n_lens[st]++] = n;
                nmax_stream[st] = n;
            }
    const int W = 2 * nmax_stream[1] > nmax_stream[0] ? 2 * nmax_stream[1] : nmax_stream[0];

    /* Calibration on CALIB_SEEDS seeds: grid scale per slot (cells no finer than the
       typical target box, and wide enough that 99.5% of seeds fall inside the grid), and
       each entry's filter pass rates, which give the expected load and drop the entries
       the index cannot screen. */
    int unscreened = 0;
    double load_pre = 0, load_full = 0;
    {
        ctx *T = aligned_alloc(64, (sizeof(ctx) + 63) & ~(size_t)63);
        memset(T, 0, sizeof *T);
        T->calib = malloc(sizeof(float) * (size_t)n_slots * CALIB_SEEDS * N_BOX);
        for (int r = 0; r < CALIB_SEEDS; r++) {
            const uint32_t seed = 2654435761u * (uint32_t)(r + 1);
            T->calib_row = r;
            gen_words(seed, W, T->words, T->mtn);
            for (int st = 0; st < N_STREAMS; st++) scan_stream(T, st, seed);
        }
        double *widths = malloc(sizeof(double) * n_entries);
        float *mx = malloc(sizeof(float) * CALIB_SEEDS);
        for (int sl = 0; sl < n_slots; sl++) {
            const float *c = T->calib + (size_t)sl * CALIB_SEEDS * N_BOX;
            for (int r = 0; r < CALIB_SEEDS; r++) mx[r] = c[r * N_BOX] > c[r * N_BOX + 1] ? c[r * N_BOX] : c[r * N_BOX + 1];
            qsort(mx, CALIB_SEEDS, sizeof *mx, cmp_float);
            const double e995 = mx[(int)(0.995 * (CALIB_SEEDS - 1))];
            int nw = 0;
            for (int x = 0; x < n_entries; x++)
                if (entries[x].stream == slots[sl].stream && targets[entries[x].t].n == slots[sl].n) {
                    const double w1 = entries[x].box[0][1] - entries[x].box[0][0];
                    const double w2 = entries[x].box[1][1] - entries[x].box[1][0];
                    widths[nw++] = w1 > w2 ? w1 : w2;
                }
            qsort(widths, nw, sizeof *widths, cmp_double);
            double cw = nw ? widths[nw / 2] : 1.0;
            if (cw < e995 / GRID) cw = e995 / GRID;
            if (cw < 1e-7) cw = 1e-7;
            slots[sl].scale = 1.0 / cw;
        }
        const double pre_cap = masked_mode ? MASKED_PRE_CAP : PRE_CAP;
        const double full_cap = masked_mode ? MASKED_FULL_CAP : FULL_CAP;
        int kept = 0;
        for (int x = 0; x < n_entries; x++) {
            const entry *E = &entries[x];
            const float *c = T->calib + (size_t)slot_of[E->stream][targets[E->t].n] * CALIB_SEEDS * N_BOX;
            int pre = 0, full = 0;
            for (int r = 0; r < CALIB_SEEDS; r++, c += N_BOX) {
                int j = 0;
                while (j < N_BOX && c[j] >= E->box[j][0] && c[j] <= E->box[j][1]) j++;
                pre += j >= 4;
                full += j == N_BOX;
            }
            const double p_pre = (double)pre / CALIB_SEEDS, p_full = (double)full / CALIB_SEEDS;
            if (p_pre > pre_cap || p_full > full_cap) {
                unscreened++;
                fprintf(stderr, "UNSCREENED %s stream=%s sign=%+d n=%d bits=%.0f pass_extremes=%.3f pass_all=%.4f\n",
                        targets[E->t].id, STREAM_NAME[E->stream], E->sign, targets[E->t].n,
                        targets[E->t].bits[E->stream], p_pre, p_full);
                continue;
            }
            load_pre += p_pre;
            load_full += p_full;
            entries[kept++] = *E;
        }
        n_entries = kept;
        free(mx);
        free(widths);
        free(T->calib);
        free(T);
    }
    /* lengths left without entries need no probe, and nmax may shrink */
    {
        int used[N_STREAMS][MAX_N + 1];
        memset(used, 0, sizeof used);
        for (int x = 0; x < n_entries; x++) used[entries[x].stream][targets[entries[x].t].n] = 1;
        for (int st = 0; st < N_STREAMS; st++) {
            nmax_stream[st] = n_lens[st] = 0;
            for (int n = 0; n <= MAX_N; n++) {
                if (!used[st][n]) { slot_of[st][n] = -1; continue; }
                len_list[st][n_lens[st]++] = n;
                nmax_stream[st] = n;
            }
        }
    }
    const int W2 = 2 * nmax_stream[1] > nmax_stream[0] ? 2 * nmax_stream[1] : nmax_stream[0];

    /* Cells */
    size_t n_cells = 0, cap_cells = 1 << 16;
    cell_rec *cells = malloc(sizeof *cells * cap_cells);
    for (int x = 0; x < n_entries; x++) {
        const entry *E = &entries[x];
        const int sl = slot_of[E->stream][targets[E->t].n];
        const double sc = slots[sl].scale;
        int c1lo = (int)(E->box[0][0] * sc), c1hi = (int)(E->box[0][1] * sc);
        int c2lo = (int)(E->box[1][0] * sc), c2hi = (int)(E->box[1][1] * sc);
        if (c1lo < 0) c1lo = 0;
        if (c2lo < 0) c2lo = 0;
        if (c1hi >= GRID) c1hi = GRID - 1;
        if (c2hi >= GRID) c2hi = GRID - 1;
        if (c1lo >= GRID) c1lo = GRID - 1;
        if (c2lo >= GRID) c2lo = GRID - 1;
        for (int c1 = c1lo; c1 <= c1hi; c1++)
            for (int c2 = c2lo; c2 <= c2hi; c2++) {
                if (n_cells == cap_cells) { cap_cells *= 2; cells = realloc(cells, sizeof *cells * cap_cells); }
                cells[n_cells++] = (cell_rec){(uint32_t)sl, (uint32_t)(c1 * GRID + c2), (uint32_t)x};
                slots[sl].bitmap[(c1 * GRID + c2) >> 6] |= 1ull << ((c1 * GRID + c2) & 63);
            }
    }
    qsort(cells, n_cells, sizeof *cells, cmp_cell);
    cell_ent = malloc(sizeof(uint32_t) * (n_cells + 1));
    occ = malloc(sizeof *occ * (n_cells + 1));
    uint32_t n_occ = 0;
    for (int sl = 0; sl < n_slots; sl++) slots[sl].occ_base = UINT32_MAX;
    for (size_t i = 0; i < n_cells; i++) {
        cell_ent[i] = cells[i].ent;
        if (i == 0 || cells[i].slot != cells[i - 1].slot || cells[i].cell != cells[i - 1].cell) {
            if (slots[cells[i].slot].occ_base == UINT32_MAX) slots[cells[i].slot].occ_base = n_occ;
            if (n_occ) occ[n_occ - 1].end = (uint32_t)i;
            occ_cell *O = &occ[n_occ++];
            O->start = (uint32_t)i;
            for (int j = 0; j < 4; j++) { O->lo[j] = INFINITY; O->hi[j] = -INFINITY; }
        }
        occ_cell *O = &occ[n_occ - 1];
        const entry *E = &entries[cells[i].ent];
        for (int j = 0; j < 4; j++) {
            float lo = (float)E->box[j][0], hi = (float)E->box[j][1];
            if ((double)lo > E->box[j][0]) lo = nextafterf(lo, -INFINITY);
            if ((double)hi < E->box[j][1]) hi = nextafterf(hi, INFINITY);
            if (lo < O->lo[j]) O->lo[j] = lo;
            if (hi > O->hi[j]) O->hi[j] = hi;
        }
    }
    if (n_occ) occ[n_occ - 1].end = (uint32_t)n_cells;
    for (int sl = 0; sl < n_slots; sl++) {
        uint32_t run = 0;
        for (int wd = 0; wd < GRID * GRID / 64; wd++) {
            slots[sl].cum[wd] = (uint16_t)run;
            run += (uint32_t)__builtin_popcountll(slots[sl].bitmap[wd]);
        }
        if (slots[sl].occ_base == UINT32_MAX) slots[sl].occ_base = n_occ;
    }
    free(cells);

    /* what is actually searched, after unscreened entries were left out */
    int searched_targets = 0;
    {
        unsigned char *seen = calloc((size_t)n_targets, 1);
        for (int x = 0; x < n_entries; x++) seen[entries[x].t] |= (unsigned char)(1 << entries[x].stream);
        for (int t = 0; t < n_targets; t++) {
            targets[t].active[0] = seen[t] & 1;
            targets[t].active[1] = (seen[t] >> 1) & 1;
            if (seen[t]) searched_targets++;
        }
        free(seen);
    }
    fprintf(stderr,
            "targets=%d skipped_short=%d skipped_long=%d evidence_pairs=%d (runif=%d rnorm=%d, in %d targets) "
            "threshold_bits=%.1f (auto %.1f) entries=%d degenerate=%d unscreened=%d "
            "searched_targets=%d slots=%d cells=%zu nmax_runif=%d nmax_rnorm=%d words=%d threads=%d\n"
            "expected per seed: %.3g pass the extreme-gap filters, %.3g reach the exact check\n",
            n_targets, skipped_short, skipped_long, K, active_per[0], active_per[1], active_targets,
            threshold, auto_thr, n_entries, degenerate, unscreened, searched_targets, n_slots, n_cells,
            nmax_stream[0], nmax_stream[1], W2, omp_get_max_threads(), load_pre, load_full);
    if (getenv("RSEED_SORTED_LIST"))
        for (int t = 0; t < n_targets; t++)
            for (int st = 0; st < N_STREAMS; st++)
                if (targets[t].active[st])
                    fprintf(stderr, "PAIR %s stream=%s n=%d bits=%.1f\n", targets[t].id, STREAM_NAME[st],
                            targets[t].n, targets[t].bits[st]);

    uint64_t hits = 0, candidates = 0, prefilter = 0;
    const double t0 = omp_get_wtime();
#pragma omp parallel
    {
        ctx *T = aligned_alloc(64, (sizeof(ctx) + 63) & ~(size_t)63);
        memset(T, 0, sizeof *T);
#pragma omp for schedule(dynamic, 1 << 14)
        for (int64_t s64 = seed_lo; s64 < seed_hi; s64++) {
            const uint32_t seed = (uint32_t)s64;
            gen_words(seed, W2, T->words, T->mtn);
            for (int st = 0; st < N_STREAMS; st++) scan_stream(T, st, seed);
        }
#pragma omp atomic
        hits += T->hits;
#pragma omp atomic
        candidates += T->candidates;
#pragma omp atomic
        prefilter += T->prefilter;
        free(T);
    }
    const double dt = omp_get_wtime() - t0;
    fprintf(stderr, "passed_extremes_filter=%" PRIu64 " passed_middle_filter=%" PRIu64 "\n", prefilter, candidates);
    printf("DONE hits=%" PRIu64 " candidates=%" PRIu64 " seeds=%.0f targets=%d seconds=%.1f threads=%d\n", hits,
           candidates, (double)(seed_hi - seed_lo), searched_targets, dt, omp_get_max_threads());
    return 0;
}
