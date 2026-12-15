/*
 * rseed_filter: sweep R's 2^32 seeds for published columns made of FILTERED or FOLDED
 * draws. rseed_index sees only columns that are consecutive draws under a monotone
 * transform; this tool covers two common departures from that.
 *
 *  A. Rejected draws. x <- rnorm(N, m, s); x <- x[x > lo][1:n], or a loop that redraws
 *     until the value is in range: the column is the stream with some draws removed,
 *     order kept. With z the draw:
 *       reject_gt       kept iff z > lo            (lower tail removed)
 *       reject_lt       kept iff z < hi            (upper tail removed)
 *       reject_between  kept iff lo < z < hi       (both tails removed)
 *  B. Folded draws. abs(rnorm(n, 0, s)), z^2, or any monotone function of |z|: the
 *     column's order is the order of |z|. For runif the fold is |u - 0.5|
 *     (abs(runif(n, -1, 1)) and the like). Only a zero-centred fold is covered.
 *  Streams: rnorm (Inversion, two words per draw) and runif (one word per draw). The
 *  column may be any increasing or decreasing transform of the kept draws.
 *
 * Method. Draws are computed from stream position 0 of set.seed(s). Because
 * set.seed(69069 s + 1) is the stream of set.seed(s) moved on one word, a column that
 * starts t words into a session is also found (at a shifted seed) when t plus the words
 * it spans stays within 227.
 *  - The "window" is the first 9 kept draws. Every distinct window over all cut choices
 *    is enumerated, its rank code looked up in the seqindex.h index, and each candidate
 *    checked exactly on the kept subsequence. The check branches wherever a later draw
 *    could fall on either side of a cut that is not yet pinned down, so a reported hit
 *    is a real pair of cuts (lo, hi) that keeps exactly the draws checked.
 *  - One-sided windows: as the cut rises, the window changes only when the cut passes
 *    its smallest member, so the distinct windows form a chain of about 9 ln(M1/9)
 *    (~25 for M1 = 128), walked at O(9) each. Same downwards for reject_lt.
 *  - Two-sided windows: depth-first over the draws, the feasible (lo, hi) kept as a
 *    rectangle; draws outside it are skipped with 64-bit rank masks. About 320 windows
 *    per seed and stream for M2 = 64.
 *  - Prefilters: a bitmap of occupied 9-codes, then the possible ranks of the 10th
 *    kept draw against a bitmap over (9-code, rank of the 10th value), then per entry
 *    the possible ranks of the 10th and 11th kept draws.
 *
 * Limits (compile-time):
 *   L_DRAWS = 256  every checked kept draw lies among the first 256 draws (rnorm: words
 *                  0..511). The generator computes words 0..622 of the first MT block
 *                  exactly: words 0..226 from three initial words each, words 227..
 *                  from the stored earlier outputs.
 *   M1 = 128       one-sided windows lie among the first 128 draws.
 *   M2 = 64        two-sided windows lie among the first 64 draws.
 *   With keep fraction q a window needs about 9/q draws and the check about n_check/q.
 *   P(detectable) for n_check = 24 (75 bits, no ties): one-sided 1.00 at 80% rejected,
 *   0.996 at 85%, 0.91 at 88%, 0.66 at 90%; two-sided 0.99 at 75%, 0.91 at 80%,
 *   0.64 at 85%. For n_check = 40 (heavy ties): one-sided 0.97 at 80%; two-sided 0.99
 *   at 75%. M2 = 48 would cut the sweep cost by ~27% and two-sided reach to ~70%.
 *   Not covered: folds about a nonzero centre, fold plus cut, normal.kind other than
 *   Inversion, sequences seqindex.h skips (more than 24 tie orders in the first 9).
 *
 * Evidence. bits = log2(n_check! / prod(tie!)). For a fixed seed, stream, direction,
 *   sequence and a fixed pair of cut gaps among the first L_DRAWS draws, the kept draws
 *   are exchangeable, so their rank pattern is uniform and P(match) = 2^-bits. There
 *   are C(L_DRAWS + 2, 2) gap pairs (lo = -Inf and hi = +Inf included); fold adds 1.
 *   Search size = 2^32 seeds x 2 directions x N sequences x 2 streams x
 *   (C(L_DRAWS + 2, 2) + 1). Default min_bits = ceil(log2(size) + 10), with N the
 *   number of usable lines in seqs.txt (75 for the 34,221-line corpus). Sequences whose
 *   whole line carries fewer than min_bits bits are not searched.
 *
 * Usage: rseed_filter <seqs.txt> [min_bits (0 = default)] [seed_lo seed_hi]
 *        rseed_filter --words <set.seed value> <n>    print the first n tempered words
 *
 * Output: one HIT line per candidate, then a DONE line. Plain consecutive matches
 * (no draw rejected) are left to rseed_index and counted on stderr only.
 *   HIT <id> seed=<u32> set.seed=<i32> family=<f> stream=<s> cut_after_rank=<r|NA>
 *       direction=<d> n_check=<n> bits=<b> cut_before_rank=<r|NA> draws=<D>
 *       rejected=<D - n_check> p_lo=<quantile> p_hi=<quantile>
 * To regenerate a reject_* hit in R:
 *   set.seed(S); z <- rnorm(D)          # runif(D) for stream=runif
 *   zs <- sort(z); k <- rep(TRUE, D)
 *   k <- k & z > zs[cut_after_rank]     # unless NA
 *   k <- k & z < zs[cut_before_rank]    # unless NA
 *   z[k]   # n_check values in the column's order (reversed if direction=decreasing)
 * fold: abs(rnorm(n_check)) or abs(runif(n_check) - 0.5).
 * p_lo, p_hi: probability-scale position of the largest draw rejected as too low and of
 * the smallest rejected as too high, so p_lo + (1 - p_hi) estimates the rejection rate.
 *
 * Build: gcc -O3 -march=native -fopenmp -Wall -Wextra -o tools/rseed_filter tools/rseed_filter.c -lm
 */
#include "seqindex.h"
#include <omp.h>

#define MT_N 624
#define MT_M 397
#define FAST_WORDS 227 /* outputs 0..226 need only initial state words */
#define L_DRAWS 256
#define M1 128
#define M2 64
#define MAX_WORDS (2 * L_DRAWS)
#define F_LOW 1  /* a draw in the span was rejected as too low: lo is finite */
#define F_HIGH 2 /* a draw in the span was rejected as too high: hi is finite */
#define NEG_INF INT64_MIN
#define POS_INF INT64_MAX

_Static_assert(MAX_WORDS <= MT_N - 1, "generator computes words 0..622 only");
_Static_assert(M2 <= 64 && M2 <= M1 && M1 <= L_DRAWS, "horizons");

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

/* mask10 / mask11: key ranks the 10th / 11th published value may take among the
   first 9 / 10 (a necessary condition of the exact check, used as a prefilter). */
typedef struct { uint32_t seq; uint16_t mask10, mask11; uint8_t dec, n_check; } fentry;

static fentry *fent;      /* entries of strong sequences, sorted by 9-code */
static uint32_t *fstart;  /* fent[fstart[c] .. fstart[c+1]) share 9-code c */
static uint64_t *bitmap10;/* bit (code + r * 9!) set if some entry allows 10th rank r */
static uint64_t *bitmap9; /* bit code set if some entry has 9-code code (45 KB) */
static int8_t *pool;      /* per sequence: group, below, above for each checked position */
static uint32_t *pool_off;
static affine32 TO_MT0, JUMP_M;

typedef struct {
    /* generator: words of set.seed(seed) from position 0 */
    uint32_t seed, w, far;
    int filled;
    uint32_t raw[MAX_WORDS], out[MAX_WORDS];
    /* current key stream */
    int stream, fold, nkey;
    int64_t key[L_DRAWS];
    /* two-sided enumeration */
    int rank[M2], ties;
    uint64_t lt[M2 + 1]; /* positions (< M2) whose rank is < r */
    int64_t key_of_rank[M2];
    int kept_pos[PREFIX];
    /* exact check */
    const int8_t *sq;
    int n, dec, allow_reject;
    int64_t glo[MAX_N], ghi[MAX_N];
    int64_t ra, rd;
    int rflags, rspan;
    /* counters */
    uint64_t hits, candidates, windows, plain;
} ctx;

static inline void gen_reset(ctx *C, uint32_t seed) {
    C->seed = seed;
    C->w = TO_MT0.a * seed + TO_MT0.c;  /* state word 0 */
    C->far = JUMP_M.a * C->w + JUMP_M.c; /* state word 397 */
    C->filled = 0;
}

/* Tempered output words 0 .. need-1 of the first block (need <= 623). */
static inline void gen_fill(ctx *C, int need) {
    while (C->filled < need) {
        const int j = C->filled;
        const uint32_t xj = C->w, xj1 = 69069u * xj + 1u;
        const uint32_t xf = j < FAST_WORDS ? C->far : C->raw[j - FAST_WORDS];
        const uint32_t y = (xj & 0x80000000u) | (xj1 & 0x7fffffffu);
        const uint32_t r = xf ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        C->raw[j] = r;
        C->out[j] = temper(r);
        C->w = xj1;
        C->far = 69069u * C->far + 1u;
        C->filled = j + 1;
    }
}

/* Order key of draw p: rnorm by inversion uses (u1 * 2^27 truncated, u2), runif u. */
static inline int64_t plain_key(ctx *C, int p) {
    if (C->stream) {
        gen_fill(C, 2 * p + 2);
        return ((int64_t)(C->out[2 * p] >> 5) << 32) | (int64_t)C->out[2 * p + 1];
    }
    gen_fill(C, p + 1);
    return (int64_t)C->out[p];
}

static inline int64_t getkey(ctx *C, int p) {
    while (C->nkey <= p) {
        int64_t k = plain_key(C, C->nkey);
        if (C->fold) { /* |z| <-> |p - 1/2|, |u - 1/2| */
            const int64_t mid = C->stream ? (INT64_C(1) << 58) : (INT64_C(1) << 31);
            k = k >= mid ? k - mid : mid - k;
        }
        C->key[C->nkey++] = k;
    }
    return C->key[p];
}

static inline uint32_t code9(const int64_t *k) {
    uint32_t code = 0;
    for (int i = 1; i < PREFIX; i++) {
        uint32_t c = 0;
        for (int j = 0; j < i; j++) c += k[j] < k[i];
        code += c * WEIGHT[i];
    }
    return code;
}

static inline int rank9(const int64_t *kk, int64_t v) {
    int r = 0;
    for (int i = 0; i < PREFIX; i++) r += kk[i] < v;
    return r;
}

/* ---------------------------------------------------------------- exact check */

static inline int step_ok(const ctx *C, int m, int64_t v) {
    const int8_t *t = C->sq + 3 * m;
    const int bg = t[1], ag = t[2];
    if (bg >= 0 && !(C->dec ? v < C->glo[bg] : v > C->ghi[bg])) return 0;
    if (ag >= 0 && !(C->dec ? v > C->ghi[ag] : v < C->glo[ag])) return 0;
    return 1;
}

static inline void step_apply(ctx *C, int m, int64_t v) {
    const int g = C->sq[3 * m];
    if (g == m) { C->glo[g] = C->ghi[g] = v; }
    else { if (v < C->glo[g]) C->glo[g] = v; if (v > C->ghi[g]) C->ghi[g] = v; }
}

/* Continue from draw p with m values matched. Cuts: lo in [a, b), hi in (c, d], where
   b and c are the smallest and largest kept keys. Returns 1 at the first full match. */
static int check_rec(ctx *C, int p, int m, int64_t a, int64_t b, int64_t c, int64_t d, int flags) {
    for (;;) {
        if (m == C->n) { C->ra = a; C->rd = d; C->rflags = flags; C->rspan = p; return 1; }
        if (p >= L_DRAWS) return 0;
        const int64_t v = getkey(C, p);
        if (!C->allow_reject || (v >= b && v <= c && v > a && v < d)) { /* must be kept */
            if (!step_ok(C, m, v)) return 0;
            step_apply(C, m, v);
            m++; p++;
            continue;
        }
        if (v <= a || v >= d) { p++; continue; } /* must be rejected */
        const int low = v < b;                    /* either: branch */
        if (step_ok(C, m, v)) {
            const int g = C->sq[3 * m];
            const int64_t slo = g == m ? 0 : C->glo[g], shi = g == m ? 0 : C->ghi[g];
            step_apply(C, m, v);
            if (check_rec(C, p + 1, m + 1, a, low ? v : b, low ? c : v, d, flags)) return 1;
            if (g != m) { C->glo[g] = slo; C->ghi[g] = shi; }
        }
        if (low) { a = v; flags |= F_LOW; } else { d = v; flags |= F_HIGH; }
        p++;
    }
}

static void report(ctx *C, uint32_t si, const char *family) {
    const sequence *s = &seqs[si];
    const int span = C->rspan;
    char lo_s[24] = "NA", hi_s[24] = "NA", plo[24] = "NA", phi[24] = "NA";
    if (C->allow_reject) {
        const double scale = C->stream ? 576460752303423488.0 /* 2^59 */ : 4294967296.0;
        if (C->rflags & F_LOW) {
            int r = 0;
            for (int q = 0; q < span; q++) r += C->key[q] <= C->ra;
            snprintf(lo_s, sizeof lo_s, "%d", r);
            snprintf(plo, sizeof plo, "%.4f", (double)C->ra / scale);
        } else snprintf(plo, sizeof plo, "0");
        if (C->rflags & F_HIGH) {
            int r = 1;
            for (int q = 0; q < span; q++) r += C->key[q] < C->rd;
            snprintf(hi_s, sizeof hi_s, "%d", r);
            snprintf(phi, sizeof phi, "%.4f", (double)C->rd / scale);
        } else snprintf(phi, sizeof phi, "1");
    }
#pragma omp critical(hit_output)
    {
        printf("HIT %s seed=%" PRIu32 " set.seed=%" PRId32 " family=%s stream=%s cut_after_rank=%s"
               " direction=%s n_check=%d bits=%.0f cut_before_rank=%s draws=%d rejected=%d"
               " p_lo=%s p_hi=%s\n",
               s->id, C->seed, (int32_t)C->seed, family, C->stream ? "rnorm" : "runif", lo_s,
               C->dec ? "decreasing" : "increasing", s->n_check, s->bits, hi_s, span,
               span - s->n_check, plo, phi);
        fflush(stdout);
    }
}

/* Possible ranks (among the 9 window keys kk) of the 10th kept draw, scanning keys from
   draw q with cuts lo in [a, b), hi in (c, d]. Bit r set: the 10th may have rank r. */
static unsigned lm_keys(ctx *C, const int64_t *kk, int q, int64_t a, int64_t b, int64_t c, int64_t d,
                        unsigned lm) {
    for (; q < L_DRAWS; q++) {
        const int64_t v = getkey(C, q);
        if (v <= a || v >= d) continue;
        if (v >= b && v <= c) return lm | 1u << rank9(kk, v);
        if (v < b) { lm |= 1u; a = v; } else { lm |= 1u << 9; d = v; }
    }
    return lm;
}

static inline int occupied(uint32_t code) { return (bitmap9[code >> 6] >> (code & 63)) & 1u; }

static inline int bitmap_any(uint32_t code, unsigned lm) {
    for (unsigned t = lm; t; t &= t - 1) {
        const size_t bit = code + (size_t)__builtin_ctz(t) * N_CODES;
        if ((bitmap10[bit >> 6] >> (bit & 63)) & 1u) return 1;
    }
    return 0;
}

/* Possible ranks of the 10th kept draw (among kk[0..8]) and of the 11th (among kk[0..9])
   over every way the cuts can still fall. kk has room for 10 keys; m is 9 or 10. */
static void next_ranks(ctx *C, int64_t *kk, int m, int q, int64_t a, int64_t b, int64_t c, int64_t d,
                       int allow_reject, unsigned *lm10, unsigned *lm11) {
    for (; q < L_DRAWS; q++) {
        const int64_t v = getkey(C, q);
        if (allow_reject && (v <= a || v >= d)) continue;
        const int forced = !allow_reject || (v >= b && v <= c);
        int r = 0;
        for (int i = 0; i < m; i++) r += kk[i] < v;
        if (m == PREFIX) {
            *lm10 |= 1u << r;
            kk[PREFIX] = v;
            next_ranks(C, kk, PREFIX + 1, q + 1, a, v < b ? v : b, v > c ? v : c, d, allow_reject, lm10, lm11);
        } else {
            *lm11 |= 1u << r;
        }
        if (forced) return;
        if (v < b) a = v; else d = v; /* the reject branch */
    }
}

/* Exact check of every index entry for a window that passed the prefilter. The window:
   keys kk kept, every draw before p_next decided, cuts lo in [a, b), hi in (c, d]. */
static void check_window(ctx *C, const int64_t *kk, int p_next, int64_t a, int64_t b, int64_t c,
                         int64_t d, int flags, uint32_t code, int allow_reject, unsigned lm) {
    C->allow_reject = allow_reject;
    int64_t k10[PREFIX + 1];
    memcpy(k10, kk, sizeof(int64_t) * PREFIX);
    unsigned lm10 = 0, lm11 = 0;
    next_ranks(C, k10, PREFIX, p_next, a, b, c, d, allow_reject, &lm10, &lm11);
    (void)lm;
    for (uint32_t e = fstart[code]; e < fstart[code + 1]; e++) {
        const fentry *E = &fent[e];
        if (!(E->mask10 & lm10) || (E->n_check > PREFIX + 1 && !(E->mask11 & lm11))) continue;
        C->candidates++;
        const uint32_t si = E->seq;
        C->sq = pool + pool_off[si];
        C->n = E->n_check;
        C->dec = E->dec;
        int ok = 1;
        for (int m = 0; m < PREFIX && ok; m++) {
            if (!step_ok(C, m, kk[m])) ok = 0;
            else step_apply(C, m, kk[m]);
        }
        if (!ok || !check_rec(C, p_next, PREFIX, a, b, c, d, flags)) continue;
        const char *family;
        if (!allow_reject) family = "fold";
        else if (C->rflags == (F_LOW | F_HIGH)) family = "reject_between";
        else if (C->rflags == F_LOW) family = "reject_gt";
        else if (C->rflags == F_HIGH) family = "reject_lt";
        else { C->plain++; continue; } /* consecutive draws: rseed_index's job */
        C->hits++;
        report(C, si, family);
    }
}

/* One-sided chain. side 0: lo rises (reject_gt); side 1: hi falls (reject_lt). */
static void chain(ctx *C, int side) {
    int wp[PREFIX], n = 0, p = 0;
    while (n < PREFIX) wp[n++] = p++;
    int64_t a = NEG_INF, d = POS_INF;
    int flags = 0, first = 1;
    for (;;) {
        int64_t kk[PREFIX], mn = POS_INF, mx = NEG_INF;
        for (int i = 0; i < PREFIX; i++) {
            kk[i] = C->key[wp[i]];
            if (kk[i] < mn) mn = kk[i];
            if (kk[i] > mx) mx = kk[i];
        }
        if (!(side == 1 && first)) { /* the plain window is emitted once, by side 0 */
            C->windows++;
            const uint32_t code = code9(kk);
            if (occupied(code)) {
                const unsigned lm = lm_keys(C, kk, p, a, mn, mx, d, 0);
                if (bitmap_any(code, lm)) check_window(C, kk, p, a, mn, mx, d, flags, code, 1, lm);
            }
        }
        first = 0;
        /* move the cut past the extreme member (and any draw tied with it) */
        int m = 0;
        if (side == 0) { a = mn; flags = F_LOW; for (int i = 0; i < n; i++) if (kk[i] != mn) wp[m++] = wp[i]; }
        else { d = mx; flags = F_HIGH; for (int i = 0; i < n; i++) if (kk[i] != mx) wp[m++] = wp[i]; }
        n = m;
        while (n < PREFIX) {
            while (p < M1 && (side == 0 ? C->key[p] <= a : C->key[p] >= d)) p++;
            if (p >= M1) return;
            wp[n++] = p++;
        }
    }
}

static inline int64_t rank_lo_key(const ctx *C, int r) { return r < 0 ? NEG_INF : C->key_of_rank[r]; }
static inline int64_t rank_hi_key(const ctx *C, int r) { return r >= M2 ? POS_INF : C->key_of_rank[r]; }

/* Two-sided window found in rank space: prefilter with rank masks, then check. rem holds
   the draws (< M2) after the window whose rank lies strictly inside (ra, rd). */
static void two_sided_window(ctx *C, uint64_t rem, int ra, int rb, int rc, int rd, uint64_t kept,
                             uint32_t code) {
    unsigned lm = 0;
    int done = 0, a2 = ra, d2 = rd;
    if (!C->ties) { /* ranks are distinct: the 10th draw's rank is a popcount */
        while (rem) {
            const int q = __builtin_ctzll(rem), r = C->rank[q];
            rem &= rem - 1;
            if (r >= rb && r <= rc) {
                lm |= 1u << __builtin_popcountll(kept & ((UINT64_C(1) << r) - 1));
                done = 1;
                break;
            }
            if (r < rb) { lm |= 1u; a2 = r; rem &= ~C->lt[r + 1]; }
            else { lm |= 1u << 9; d2 = r; rem &= C->lt[r]; }
        }
    }
    int64_t kk[PREFIX];
    for (int i = 0; i < PREFIX; i++) kk[i] = C->key[C->kept_pos[i]];
    if (!done) { /* continue with keys: past M2, or from the window end if keys tie */
        int q0 = M2;
        if (C->ties) { q0 = C->kept_pos[PREFIX - 1] + 1; a2 = ra; d2 = rd; lm = 0; }
        lm = lm_keys(C, kk, q0, rank_lo_key(C, a2), C->key_of_rank[rb], C->key_of_rank[rc],
                     rank_hi_key(C, d2), lm);
    }
    if (!bitmap_any(code, lm)) return;
    /* The check restarts from the window end with the window's own cut rectangle. */
    check_window(C, kk, C->kept_pos[PREFIX - 1] + 1, C->key_of_rank[ra], C->key_of_rank[rb],
                 C->key_of_rank[rc], C->key_of_rank[rd], F_LOW | F_HIGH, code, 1, lm);
}

/* Two-sided windows (both a too-low and a too-high draw rejected inside the window).
   rem: undecided draws (< M2) whose rank lies in (ra, rd); others are rejected. */
static void dfs2(ctx *C, uint64_t rem, int m, int ra, int rb, int rc, int rd, int flags, uint32_t code,
                 uint64_t kept) {
    for (;;) {
        if (m == PREFIX) {
            if (flags == (F_LOW | F_HIGH)) {
                C->windows++;
                if (occupied(code)) two_sided_window(C, rem, ra, rb, rc, rd, kept, code);
            }
            return;
        }
        if (__builtin_popcountll(rem) < PREFIX - m) return;
        const int q = __builtin_ctzll(rem), r = C->rank[q];
        rem &= rem - 1;
        C->kept_pos[m] = q;
        if (r >= rb && r <= rc) { /* inside the kept range: must be kept */
            uint32_t cnt = 0;
            if (!C->ties) cnt = (uint32_t)__builtin_popcountll(kept & ((UINT64_C(1) << r) - 1));
            else for (int i = 0; i < m; i++) cnt += C->rank[C->kept_pos[i]] < r;
            code += cnt * WEIGHT[m];
            kept |= UINT64_C(1) << r;
            m++;
            continue;
        }
        if (r < rb) { /* keep (new minimum) or reject as too low */
            dfs2(C, rem, m + 1, ra, r, rc, rd, flags, code, kept | UINT64_C(1) << r);
            ra = r; flags |= F_LOW; rem &= ~C->lt[r + 1];
        } else {      /* keep (new maximum) or reject as too high */
            dfs2(C, rem, m + 1, ra, rb, r, rd, flags, code + (uint32_t)m * WEIGHT[m], kept | UINT64_C(1) << r);
            rd = r; flags |= F_HIGH; rem &= C->lt[r];
        }
    }
}

static void two_sided(ctx *C) {
    uint64_t byrank[M2] = {0};
    int rank[M2];
    for (int p = 0; p < M2; p++) {
        int r = 0;
        for (int q = 0; q < M2; q++) r += C->key[q] < C->key[p];
        rank[p] = r; /* equal keys share a rank, so no cut can separate them */
    }
    C->ties = 0;
    for (int p = 0; p < M2; p++) {
        const int r = rank[p];
        C->rank[p] = r;
        if (byrank[r]) C->ties = 1;
        byrank[r] |= UINT64_C(1) << p;
        C->key_of_rank[r] = C->key[p];
    }
    C->lt[0] = 0;
    for (int r = 0; r < M2; r++) C->lt[r + 1] = C->lt[r] | byrank[r];
    uint64_t seen = 0; /* ranks of the draws before the first kept one */
    for (int k0 = 0; k0 + PREFIX <= M2; k0++) {
        const int r0 = C->rank[k0];
        if (!((seen >> r0) & 1u)) {
            const uint64_t below = seen & ((UINT64_C(1) << r0) - 1);
            const uint64_t above = seen & ~((UINT64_C(2) << r0) - 1);
            const int ra = below ? 63 - __builtin_clzll(below) : -1;
            const int rd = above ? __builtin_ctzll(above) : M2;
            C->kept_pos[0] = k0;
            const uint64_t rem = C->lt[rd] & ~C->lt[ra + 1] & (~UINT64_C(0) << (k0 + 1));
            dfs2(C, rem, 1, ra, r0, r0, rd, (below ? F_LOW : 0) | (above ? F_HIGH : 0), 0,
                 UINT64_C(1) << r0);
        }
        seen |= UINT64_C(1) << r0;
    }
}

static void scan_seed(ctx *C, uint32_t seed) {
    gen_reset(C, seed);
    for (int stream = 1; stream >= 0; stream--) {
        C->stream = stream;
        C->fold = 0; C->nkey = 0;
        getkey(C, M1 - 1);
        chain(C, 0);
        chain(C, 1);
        two_sided(C);
        C->fold = 1; C->nkey = 0;
        int64_t kk[PREFIX];
        for (int i = 0; i < PREFIX; i++) kk[i] = getkey(C, i);
        C->windows++;
        const uint32_t code = code9(kk);
        const unsigned lm = 1u << rank9(kk, getkey(C, PREFIX));
        if (bitmap_any(code, lm)) check_window(C, kk, PREFIX, NEG_INF, 0, 0, POS_INF, 0, code, 0, lm);
    }
}

/* ---------------------------------------------------------------- index */

/* Key-rank interval allowed for value k (k = 9 or 10) among the first k (direction dec),
   rebuilt from the group / below / above structure of the exact check. */
static void kth_rank(const sequence *s, int dec, int k, int *lo, int *hi) {
    int order[PREFIX + 2], n_ord = 0, count[PREFIX + 2] = {0};
    for (int m = 0; m <= k; m++) {
        const int g = s->group[m];
        if (g == m) { /* a new value: insert just above its nearest lower group */
            int at = 0;
            if (s->below[m] >= 0)
                for (int i = 0; i < n_ord; i++) if (order[i] == s->below[m]) { at = i + 1; break; }
            for (int i = n_ord; i > at; i--) order[i] = order[i - 1];
            order[at] = g;
            n_ord++;
            if (s->above[m] >= 0 && (at + 1 >= n_ord || order[at + 1] != s->above[m])) {
                fprintf(stderr, "inconsistent order structure for %s\n", s->id);
                exit(2);
            }
        }
        if (m < k) count[g]++;
    }
    int idx = 0;
    while (order[idx] != s->group[k]) idx++;
    int less = 0, greater = 0;
    for (int i = 0; i < n_ord; i++) {
        if (i < idx) less += count[order[i]];
        if (i > idx) greater += count[order[i]];
    }
    const int eq = count[s->group[k]];
    *lo = dec ? greater : less;
    *hi = *lo + eq;
}

static void build_index(const seq_index *ix, double min_bits, int *n_strong, int *n_weak) {
    *n_strong = *n_weak = 0;
    uint8_t *strong = calloc((size_t)n_seqs, 1);
    size_t pool_len = 0;
    pool_off = malloc((size_t)n_seqs * sizeof *pool_off);
    for (int i = 0; i < n_seqs; i++) {
        strong[i] = seqs[i].bits >= min_bits - 1e-6;
        if (strong[i]) (*n_strong)++; else (*n_weak)++;
        pool_off[i] = (uint32_t)pool_len;
        pool_len += 3 * (size_t)seqs[i].n_check;
    }
    pool = malloc(pool_len);
    for (int i = 0; i < n_seqs; i++)
        for (int m = 0; m < seqs[i].n_check; m++) {
            pool[pool_off[i] + 3 * m] = (int8_t)seqs[i].group[m];
            pool[pool_off[i] + 3 * m + 1] = seqs[i].below[m];
            pool[pool_off[i] + 3 * m + 2] = seqs[i].above[m];
        }
    fent = malloc(n_entries * sizeof *fent);
    fstart = calloc(N_CODES + 1, sizeof *fstart);
    bitmap10 = calloc(((size_t)N_CODES * 10 + 63) / 64, sizeof *bitmap10);
    bitmap9 = calloc((N_CODES + 63) / 64, sizeof *bitmap9);
    size_t k = 0;
    for (uint32_t c = 0; c < N_CODES; c++) {
        fstart[c] = (uint32_t)k;
        for (uint32_t e = ix->start[c]; e < ix->start[c + 1]; e++) {
            const uint32_t si = entries[e].seq;
            if (!strong[si]) continue;
            int lo, hi, lo11 = 0, hi11 = PREFIX + 1;
            kth_rank(&seqs[si], entries[e].decreasing, PREFIX, &lo, &hi);
            if (seqs[si].n_check > PREFIX + 1) kth_rank(&seqs[si], entries[e].decreasing, PREFIX + 1, &lo11, &hi11);
            uint16_t mask = 0, mask11 = 0;
            for (int r = lo; r <= hi; r++) {
                mask |= (uint16_t)(1u << r);
                const size_t bit = c + (size_t)r * N_CODES;
                bitmap10[bit >> 6] |= UINT64_C(1) << (bit & 63);
            }
            for (int r = lo11; r <= hi11 && r <= PREFIX + 1; r++) mask11 |= (uint16_t)(1u << r);
            fent[k++] = (fentry){si, mask, mask11, entries[e].decreasing, (uint8_t)seqs[si].n_check};
            bitmap9[c >> 6] |= UINT64_C(1) << (c & 63);
        }
    }
    fstart[N_CODES] = (uint32_t)k;
    free(strong);
}

static long count_usable_lines(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(2); }
    char *line = malloc(LINE_MAX_BYTES);
    long n = 0;
    while (fgets(line, LINE_MAX_BYTES, f)) {
        char *save = NULL, *tok = strtok_r(line, " \t\r\n", &save);
        if (!tok) continue;
        int v = 0;
        while (v < 15 && strtok_r(NULL, " \t\r\n", &save)) v++;
        if (v >= 15) n++;
    }
    fclose(f);
    free(line);
    return n;
}

int main(int argc, char **argv) {
    TO_MT0 = lcg_power(52);
    JUMP_M = lcg_power(MT_M);
    if (argc >= 2 && !strcmp(argv[1], "--words")) {
        if (argc < 4) { fprintf(stderr, "usage: %s --words <set.seed value> <n>\n", argv[0]); return 2; }
        const int n = atoi(argv[3]);
        if (n < 1 || n > MAX_WORDS) { fprintf(stderr, "n must be 1..%d\n", MAX_WORDS); return 2; }
        static ctx G;
        gen_reset(&G, (uint32_t)strtoll(argv[2], NULL, 10));
        gen_fill(&G, n);
        for (int i = 0; i < n; i++) printf("%" PRIu32 "\n", G.out[i]);
        return 0;
    }
    if (argc < 2 || argc == 4) {
        fprintf(stderr, "usage: %s <seqs.txt> [min_bits (0 = default)] [seed_lo seed_hi]\n", argv[0]);
        return 2;
    }
    const int64_t seed_lo = argc > 4 ? strtoll(argv[3], NULL, 10) : 0;
    const int64_t seed_hi = argc > 4 ? strtoll(argv[4], NULL, 10) : (INT64_C(1) << 32);
    if (seed_lo < 0 || seed_hi > (INT64_C(1) << 32) || seed_lo >= seed_hi) {
        fprintf(stderr, "need 0 <= seed_lo < seed_hi <= 2^32\n");
        return 2;
    }

    /* Search size: seeds x directions x sequences x streams x (cut pairs + fold). */
    const long n_lines = count_usable_lines(argv[1]);
    if (n_lines < 1) { fprintf(stderr, "no usable lines\n"); return 2; }
    const double cuts = (double)(L_DRAWS + 2) * (L_DRAWS + 1) / 2.0 + 1.0;
    const double log2_size = 32.0 + 1.0 + log2((double)n_lines) + log2(2.0 * cuts);
    const double required = log2_size + 10.0;
    double min_bits = argc > 2 ? atof(argv[2]) : 0.0;
    if (min_bits <= 0) min_bits = ceil(required);
    else if (min_bits < required)
        fprintf(stderr, "WARNING: min_bits=%.1f is below log2(search size)+10=%.2f\n", min_bits, required);

    seq_index ix = seq_load(argv[1], min_bits, 100);
    int n_strong, n_weak;
    build_index(&ix, min_bits, &n_strong, &n_weak);
    fprintf(stderr,
            "lines=%ld sequences=%d strong=%d weak_skipped=%d short_skipped=%d ties_skipped=%d "
            "entries=%u log2_search=%.2f required_bits=%.2f min_bits=%.0f L_DRAWS=%d M1=%d M2=%d "
            "threads=%d\n",
            n_lines, n_seqs, n_strong, n_weak, ix.skipped_short, ix.skipped_ties, fstart[N_CODES],
            log2_size, required, min_bits, L_DRAWS, M1, M2, omp_get_max_threads());

    uint64_t hits = 0, candidates = 0, windows = 0, plain = 0;
    uint64_t done = 0;
    const double t0 = omp_get_wtime();
    double next_report = t0 + 60.0;
    const int64_t chunk = 1 << 12;
#pragma omp parallel reduction(+ : hits, candidates, windows, plain)
    {
        ctx *C = calloc(1, sizeof *C);
#pragma omp for schedule(dynamic, 1)
        for (int64_t c0 = seed_lo; c0 < seed_hi; c0 += chunk) {
            const int64_t c1 = c0 + chunk < seed_hi ? c0 + chunk : seed_hi;
            for (int64_t s = c0; s < c1; s++) scan_seed(C, (uint32_t)s);
            uint64_t now_done;
#pragma omp atomic capture
            now_done = done += (uint64_t)(c1 - c0);
            if (omp_get_thread_num() == 0 && omp_get_wtime() > next_report) {
                const double dt = omp_get_wtime() - t0;
                fprintf(stderr, "progress seeds=%" PRIu64 " of %.0f (%.2f%%) rate=%.0f/s elapsed=%.0fs\n",
                        now_done, (double)(seed_hi - seed_lo), 100.0 * now_done / (double)(seed_hi - seed_lo),
                        now_done / dt, dt);
                next_report = omp_get_wtime() + 60.0;
            }
        }
        hits = C->hits; candidates = C->candidates; windows = C->windows; plain = C->plain;
        free(C);
    }
    const double dt = omp_get_wtime() - t0;
    fprintf(stderr, "stats windows=%" PRIu64 " (%.1f per seed) plain_consecutive_skipped=%" PRIu64
            " seeds_per_sec_per_thread=%.0f\n",
            windows, windows / (double)(seed_hi - seed_lo), plain,
            (double)(seed_hi - seed_lo) / dt / omp_get_max_threads());
    printf("DONE hits=%" PRIu64 " candidates=%" PRIu64 " seeds=%.0f sequences=%d seconds=%.1f threads=%d\n",
           hits, candidates, (double)(seed_hi - seed_lo), n_strong, dt, omp_get_max_threads());
    return 0;
}
