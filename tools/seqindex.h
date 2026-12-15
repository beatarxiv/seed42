/*
 * seqindex.h: index published sequences by the rank pattern of their first 9 values.
 *
 * Shared by the seed scanners. A scanner computes, for each candidate stream, the
 * rank pattern of 9 consecutive draws, looks up which sequences share it, and
 * confirms each candidate with seq_check(). Ties in the published values (from
 * rounding) are handled exactly: tied values may come from draws in either order.
 */
#ifndef SEQINDEX_H
#define SEQINDEX_H

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PREFIX 9
#define N_CODES 362880 /* 9! */
#define MAX_N 110
#define MAX_VARIANTS 24
#define LINE_MAX_BYTES (1 << 16)

static const uint32_t WEIGHT[PREFIX] = {0, 1, 2, 6, 24, 120, 720, 5040, 40320};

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


typedef struct {
    uint32_t *start; /* entries[start[c] .. start[c+1]) share prefix code c */
    int skipped_short, skipped_ties;
} seq_index;

/* Load "<id> v1 v2 ..." lines. n_check is the shortest prefix whose rank order
   carries min_bits bits, capped at max_check values. */
static seq_index seq_load(const char *path, double min_bits, int max_check) {
    seq_index ix = {NULL, 0, 0};
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(2); }
    char *line = malloc(LINE_MAX_BYTES);
    while (fgets(line, LINE_MAX_BYTES, f)) {
        char *save = NULL, *tok = strtok_r(line, " \t\r\n", &save);
        if (!tok) continue;
        char id[24];
        snprintf(id, sizeof id, "%s", tok);
        double x[MAX_N];
        int n = 0;
        while (n < MAX_N && (tok = strtok_r(NULL, " \t\r\n", &save))) x[n++] = strtod(tok, NULL);
        if (n < 15) { ix.skipped_short++; continue; }

        int n_check = n;
        for (int m = PREFIX + 1; m <= n; m++)
            if (prefix_bits(x, m) >= min_bits) { n_check = m; break; }
        if (n_check > max_check) n_check = max_check;

        if (n_seqs == cap_seqs) {
            cap_seqs = cap_seqs ? cap_seqs * 2 : 1024;
            seqs = realloc(seqs, (size_t)cap_seqs * sizeof *seqs);
            if (!seqs) { perror("realloc"); exit(2); }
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
        if (!index_prefix(x, (uint32_t)n_seqs)) { ix.skipped_ties++; continue; }
        n_seqs++;
    }
    fclose(f);
    free(line);
    if (n_seqs == 0) { fprintf(stderr, "no usable sequences\n"); exit(2); }
    qsort(entries, n_entries, sizeof *entries, cmp_entry);
    ix.start = calloc(N_CODES + 1, sizeof *ix.start);
    for (size_t i = 0; i < n_entries; i++) ix.start[entries[i].code + 1]++;
    for (int c = 0; c < N_CODES; c++) ix.start[c + 1] += ix.start[c];
    return ix;
}

/* Do keys[0 .. n_check) have the rank order of the sequence (reversed if dec)? */
static inline int seq_check(const sequence *s, int dec, const uint64_t *keys) {
    uint64_t lo[MAX_N], hi[MAX_N]; /* smallest and largest draw seen per group */
    for (int m = 0; m < s->n_check; m++) {
        const uint64_t k = keys[m];
        const int b = s->below[m], a = s->above[m], g = s->group[m];
        if (b >= 0 && !(dec ? k < lo[b] : k > hi[b])) return 0;
        if (a >= 0 && !(dec ? k > hi[a] : k < lo[a])) return 0;
        if (g == m) { lo[g] = hi[g] = k; }
        else { if (k < lo[g]) lo[g] = k; if (k > hi[g]) hi[g] = k; }
    }
    return 1;
}

#endif
