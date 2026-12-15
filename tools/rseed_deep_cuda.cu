/*
 * rseed_deep_cuda: GPU port of rseed_deep.c with the same command line and output lines.
 *
 *   rseed_deep_cuda <seqs.txt> <min_bits> <blocks> <seed_lo> <seed_hi>
 *   rseed_deep_cuda <seqs.txt> <min_bits> <blocks> @<file of unsigned seeds>
 *
 * Build (in tools/): this one file is compiled twice. gcc compiles the index section
 * as C, so seq_load() from seqindex.h runs unchanged and the index is the CPU tool's;
 * nvcc compiles the GPU section and links the two.
 *
 *   gcc -O3 -Wall -Wextra -x c -c -o rseed_deep_cuda_index.o rseed_deep_cuda.cu
 *   nvcc -O3 -arch=native -o rseed_deep_cuda rseed_deep_cuda.cu rseed_deep_cuda_index.o -lm
 *
 * The GPU drops index entries whose sequence has bits < min_bits. The CPU skips those
 * before it counts a candidate, so the HIT set and candidates= keep the same meaning.
 *
 * Layout: one warp per seed. Each warp keeps the Mersenne Twister state as a ring of
 * the last 624 untempered words (word n of the stream lives in slot n mod 624, which is
 * how the in-place twist already works) and a ring of the last 256 tempered words.
 * Per step the 32 lanes make 32 new words, then scan the 32 word offsets that start
 * LAG words behind the newest word: one runif position and one rnorm position (parity
 * w & 1) per offset. LAG covers the longest exact check (2 * MAX_N words), so the check
 * reads its keys from the ring and no block is ever buffered whole. Prefix code, index
 * lookup and seq_check all run on the GPU; only hits come back.
 *
 * Speed notes (A100): a bitmap of non-empty codes sits in shared memory when the GPU
 * allows ~158 KB per block; the bucket entries found in one step are shared out over
 * the 32 lanes, because bucket sizes are very skewed; each entry carries the check data
 * for positions 9 and 10; and the 9-value prefix, which the code already fixes, is only
 * re-checked for a would-be hit. None of these changes which entries are counted or
 * which pass.
 */
#include <stddef.h>
#include <stdint.h>

/* ---- shared by both passes: plain C declarations ---- */
#define RSD_PREFIX 9
#define RSD_N_CODES 362880
#define RSD_MAX_N 110

typedef struct {
    int n_seqs, usable, skipped_short, skipped_ties;
    size_t n_entries; /* entries in the CPU index (all sequences) */
    size_t n_ent;     /* entries kept for the GPU (bits >= min_bits) */
    size_t n_pos;     /* check positions over kept sequences */
    uint32_t *start;  /* RSD_N_CODES + 1 offsets into ent */
    uint32_t *ent;    /* 4 words per entry: seq | dec << 31,
                         pos offset | n_check << 24 | prefix_implied << 31,
                         then copies of pos[] for check positions 9 and 10 */
    uint32_t *pos;    /* per check position m: below | above << 8 | next << 16 | flags << 24 */
    uint32_t *bitmap; /* bit c set iff code c has a kept entry */
    size_t n_implied; /* kept entries whose 9-value prefix check follows from the code */
    int tied;         /* kept sequences with a tie among their first n_check values */
} rsd_index;

#ifdef __cplusplus
extern "C" {
#endif
void rsd_load(const char *path, double min_bits, rsd_index *out);
void rsd_hit_fields(uint32_t seq, const char **id, int *n_check, double *bits);
#ifdef __cplusplus
}
#endif

#ifndef __CUDACC__
/* ---- index pass (gcc, C): the CPU tool's loader, flattened for the GPU ---- */
#include "seqindex.h"

_Static_assert(RSD_PREFIX == PREFIX && RSD_N_CODES == N_CODES && RSD_MAX_N == MAX_N,
               "seqindex.h constants changed");
_Static_assert(MAX_N < 128, "n_check is packed in 7 bits");

/* The GPU check holds no per-group min/max. A group is a linked list of its positions
   (next = following position with the same value, 0xff for none), and position m is
   tested against every earlier member of its below and above groups. That is the same
   test as seq_check(): k > hi[b] means k exceeds each earlier member of b, and so on.
   flags bit 0 / bit 1: the below / above group has a second member before m. */
static uint32_t pack_position(const sequence *s, int m) {
    int next = 0xff;
    for (int j = m + 1; j < s->n_check; j++)
        if (s->group[j] == s->group[m]) { next = j; break; }
    uint32_t flags = 0;
    for (int side = 0; side < 2; side++) {
        const int g = side ? s->above[m] : s->below[m];
        if (g < 0) continue;
        for (int j = g + 1; j < m; j++)
            if (s->group[j] == g) { flags |= 1u << side; break; }
    }
    return (uint32_t)(uint8_t)s->below[m] | (uint32_t)(uint8_t)s->above[m] << 8 | (uint32_t)next << 16 | flags << 24;
}

/* Does every set of 9 distinct keys with this prefix code pass seq_check() on the first
   9 positions? The prefix test depends only on the order of distinct keys, so one key
   set realizing the code decides it. When true, the GPU starts the check at position 9
   and re-runs it from position 0 only for a would-be hit (see test_entry). */
static int prefix_implied(const sequence *s, uint32_t code, int dec) {
    int digit[PREFIX] = {0}, order[PREFIX], n = 0;
    uint32_t rem = code;
    for (int i = PREFIX - 1; i >= 1; i--) { digit[i] = (int)(rem / WEIGHT[i]); rem %= WEIGHT[i]; }
    for (int i = 0; i < PREFIX; i++) { /* item i has digit[i] smaller items among 0..i-1 */
        for (int t = n; t > digit[i]; t--) order[t] = order[t - 1];
        order[digit[i]] = i;
        n++;
    }
    uint64_t keys[MAX_N];
    memset(keys, 0, sizeof keys);
    for (int r = 0; r < PREFIX; r++) keys[order[r]] = (uint64_t)r + 1;
    if (code_of_keys(keys) != code) { fprintf(stderr, "prefix decode failed for code %u\n", code); exit(2); }
    sequence head = *s;
    head.n_check = PREFIX;
    return seq_check(&head, dec, keys);
}

void rsd_load(const char *path, double min_bits, rsd_index *out) {
    const seq_index ix = seq_load(path, min_bits, MAX_N);
    memset(out, 0, sizeof *out);
    out->n_seqs = n_seqs;
    out->n_entries = n_entries;
    out->skipped_short = ix.skipped_short;
    out->skipped_ties = ix.skipped_ties;
    for (int i = 0; i < n_seqs; i++) out->usable += seqs[i].bits >= min_bits;

    uint32_t *pos_off = calloc((size_t)(unsigned)n_seqs, sizeof *pos_off);
    size_t n_pos = 0;
    for (int i = 0; i < n_seqs; i++)
        if (seqs[i].bits >= min_bits) { pos_off[i] = (uint32_t)n_pos; n_pos += (size_t)seqs[i].n_check; }
    if (n_pos >= (1u << 24)) { fprintf(stderr, "position table too large to pack\n"); exit(2); }
    uint32_t *pos = malloc((n_pos + 1) * sizeof *pos);
    for (int i = 0; i < n_seqs; i++) {
        const sequence *s = &seqs[i];
        if (s->bits < min_bits) continue;
        int tied = 0;
        for (int m = 0; m < s->n_check; m++) {
            pos[pos_off[i] + m] = pack_position(s, m);
            tied |= s->group[m] != m;
        }
        out->tied += tied;
    }

    uint32_t *start = calloc(N_CODES + 1, sizeof *start);
    uint32_t *ent = calloc(4 * n_entries + 4, sizeof *ent);
    uint32_t *bitmap = calloc((N_CODES + 31) / 32, sizeof *bitmap);
    size_t n_ent = 0;
    for (uint32_t c = 0; c < N_CODES; c++) {
        start[c] = (uint32_t)n_ent;
        for (uint32_t e = ix.start[c]; e < ix.start[c + 1]; e++) {
            const uint32_t q = entries[e].seq;
            if (seqs[q].bits < min_bits) continue;
            const int implied = prefix_implied(&seqs[q], c, entries[e].decreasing);
            out->n_implied += (size_t)implied;
            uint32_t *en = ent + 4 * n_ent;
            en[0] = q | (uint32_t)entries[e].decreasing << 31;
            en[1] = pos_off[q] | (uint32_t)seqs[q].n_check << 24 | (uint32_t)implied << 31;
            en[2] = pos[pos_off[q] + PREFIX]; /* n_check >= PREFIX + 1 always */
            en[3] = seqs[q].n_check > PREFIX + 1 ? pos[pos_off[q] + PREFIX + 1] : 0;
            n_ent++;
        }
        if (n_ent > start[c]) bitmap[c >> 5] |= 1u << (c & 31);
    }
    start[N_CODES] = (uint32_t)n_ent;
    free(pos_off);
    out->n_ent = n_ent;
    out->n_pos = n_pos;
    out->start = start;
    out->ent = ent;
    out->pos = pos;
    out->bitmap = bitmap;
}

void rsd_hit_fields(uint32_t seq, const char **id, int *n_check, double *bits) {
    *id = seqs[seq].id;
    *n_check = seqs[seq].n_check;
    *bits = seqs[seq].bits;
}

#else
/* ---- GPU pass (nvcc) ---- */
#include <cuda_runtime.h>

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MT_N 624
#define MT_M 397
#define BITMAP_WORDS ((RSD_N_CODES + 31) / 32)
#define RING 256              /* tempered words kept per warp */
#define LAG 220               /* scan offsets trail the newest word by this many words */
#define TAIL 32                /* T[RING + r] mirrors T[r] for r < TAIL */
#define WARP_WORDS (MT_N + RING + TAIL)
#define HIT_CAP (1u << 20)
#define FULL 0xffffffffu
#define CHUNK_SEEDS (INT64_C(1) << 24)

static_assert(2 * RSD_MAX_N <= LAG, "an exact check must fit behind the newest word");
static_assert(LAG + 32 <= RING, "scan window must stay inside the tempered ring");
static_assert(2 * RSD_PREFIX <= TAIL && TAIL % 32 == 0, "prefix reads must fit in the mirrored tail");

#define CUDA_CHECK(x)                                                                        \
    do {                                                                                     \
        cudaError_t e_ = (x);                                                                \
        if (e_ != cudaSuccess) {                                                             \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,          \
                    cudaGetErrorString(e_));                                                 \
            exit(3);                                                                         \
        }                                                                                    \
    } while (0)

struct GpuHit {
    uint32_t seq, seed;
    int32_t p;
    uint8_t st, dec, pad0, pad1;
};

struct Params {
    const uint32_t *start, *pos, *bitmap;
    const uint4 *ent;
    const uint32_t *list; /* seed list for this launch, or NULL for a range */
    uint64_t seed_lo;
    int64_t n_seeds;
    int n_words;
    int cnt[3];
    GpuHit *hits;
    unsigned int *n_hits;
    unsigned long long *n_cand;
};

/* Key m of a stream whose first word is w: stride 1 is runif (the word itself), stride 2
   is rnorm ((w0 >> 5) << 32 | w1). Written without a branch so lanes on different
   streams stay converged; runif reads one word it does not use. */
__device__ __forceinline__ uint64_t key_at(const uint32_t *T, int stride, int w, int m) {
    const int x = w + stride * m;
    const uint32_t a = T[x & (RING - 1)], b = T[(x + 1) & (RING - 1)];
    return stride == 1 ? (uint64_t)a : ((uint64_t)(a >> 5) << 32) | b;
}

/* seq_check() from seqindex.h, reading keys from the tempered ring. Instead of a running
   min/max per group, position m is compared with each earlier member of its below and
   above groups (see pack_position). Strict comparisons, as on the CPU. */
__device__ __forceinline__ bool check(const Params &P, const uint32_t *T, int stride, int w,
                                      uint32_t off, int m0, int nck, int dec, uint32_t pd9,
                                      uint32_t pd10) {
    const uint32_t *pos = P.pos + off;
    for (int m = m0; m < nck; m++) {
        const uint64_t k = key_at(T, stride, w, m);
        const uint32_t pd = m == RSD_PREFIX ? pd9 : m == RSD_PREFIX + 1 ? pd10 : __ldg(pos + m);
        const int b = (int8_t)pd, a = (int8_t)(pd >> 8);
        if (b >= 0) { /* inc: every earlier member of group b is below k; dec: above k */
            const uint64_t kb = key_at(T, stride, w, b);
            if (!(dec ? k < kb : kb < k)) return false;
            if (pd & (1u << 24))
                for (int j = (int)((__ldg(pos + b) >> 16) & 0xff); j < m; j = (int)((__ldg(pos + j) >> 16) & 0xff)) {
                    const uint64_t kj = key_at(T, stride, w, j);
                    if (!(dec ? k < kj : kj < k)) return false;
                }
        }
        if (a >= 0) { /* inc: every earlier member of group a is above k; dec: below k */
            const uint64_t ka = key_at(T, stride, w, a);
            if (!(dec ? ka < k : k < ka)) return false;
            if (pd & (1u << 25))
                for (int j = (int)((__ldg(pos + a) >> 16) & 0xff); j < m; j = (int)((__ldg(pos + j) >> 16) & 0xff)) {
                    const uint64_t kj = key_at(T, stride, w, j);
                    if (!(dec ? kj < k : k < kj)) return false;
                }
        }
    }
    return true;
}

/* code_of_keys() from seqindex.h; the weights are i! for i >= 1. */
template <typename K> __device__ __forceinline__ uint32_t code9(const K *k) {
    uint32_t code = 0, f = 1;
#pragma unroll
    for (int i = 1; i < RSD_PREFIX; i++) {
        f *= (uint32_t)i;
        uint32_t c = 0;
#pragma unroll
        for (int j = 0; j < i; j++) c += k[j] < k[i];
        code += c * f;
    }
    return code;
}

/* Test one index entry at stream position p (first word w); count it and keep a hit.
   When the entry's prefix test follows from its code (prefix_implied), the check starts
   at position 9; that can only fail to reject when two of the 9 keys are equal, so a
   would-be hit is confirmed by the full check from position 0. The accepted set is
   exactly seq_check()'s. */
__device__ __forceinline__ void test_entry(const Params &P, const uint32_t *T, uint32_t e, int st,
                                           int count, int p, int w, uint32_t seed, uint64_t &cand) {
    const uint4 en = __ldg(P.ent + e);
    const int nck = (int)((en.y >> 24) & 0x7f);
    if (p + nck > count) return;
    cand++;
    const int dec = (int)(en.x >> 31);
    const int m0 = (en.y >> 31) ? RSD_PREFIX : 0;
    const int stride = st ? 2 : 1;
    if (!check(P, T, stride, w, en.y & 0xffffffu, m0, nck, dec, en.z, en.w)) return;
    if (m0 && !check(P, T, stride, w, en.y & 0xffffffu, 0, nck, dec, en.z, en.w)) return;
    const unsigned slot = atomicAdd(P.n_hits, 1u);
    if (slot < HIT_CAP) P.hits[slot] = GpuHit{en.x & 0x7fffffffu, seed, p, (uint8_t)st, (uint8_t)dec, 0, 0};
}

__device__ __forceinline__ bool has_entries(const uint32_t *bitmap, uint32_t code) {
    return (bitmap[code >> 5] >> (code & 31)) & 1u;
}

/* WPB warps (seeds in flight) per block. SMEM_BITMAP: the block copies the 45 KB code
   bitmap into shared memory, so the per-position emptiness test never leaves the SM. */
template <int WPB, bool SMEM_BITMAP, int MIN_BLOCKS>
__global__ void __launch_bounds__(WPB * 32, MIN_BLOCKS) scan_kernel(const __grid_constant__ Params P) {
    extern __shared__ uint32_t smem[];
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    uint32_t *mt = smem + wib * WARP_WORDS, *T = mt + MT_N;
    const uint32_t *bitmap = P.bitmap;
    if (SMEM_BITMAP) {
        uint32_t *sb = smem + WPB * WARP_WORDS;
        for (int i = threadIdx.x; i < BITMAP_WORDS; i += blockDim.x) sb[i] = __ldg(P.bitmap + i);
        __syncthreads();
        bitmap = sb;
    }

    /* set.seed: mt[j] = LCG^(52 + j)(seed) = a_j * seed + c_j. Lane l starts at j = l
       and steps j by 32 with the 32-step map (A32, C32). */
    uint32_t a0 = 1, c0 = 0, A32 = 1, C32 = 0;
    for (int j = 0; j < 52 + lane; j++) { a0 *= 69069u; c0 = 69069u * c0 + 1u; }
    for (int j = 0; j < 32; j++) { A32 *= 69069u; C32 = 69069u * C32 + 1u; }

    const int64_t nwarps = (int64_t)gridDim.x * WPB;
    uint64_t cand = 0;
    for (int64_t i = (int64_t)blockIdx.x * WPB + wib; i < P.n_seeds; i += nwarps) {
        const uint32_t seed = P.list ? P.list[i] : (uint32_t)(P.seed_lo + (uint64_t)i);
        uint32_t a = a0, c = c0;
        for (int j = lane; j < MT_N; j += 32) {
            mt[j] = a * seed + c;
            a *= A32;
            c = A32 * c + C32;
        }
        __syncwarp();

        int s = lane; /* ring slot of word n0 + lane */
        for (int n0 = 0; n0 - LAG < P.n_words; n0 += 32) {
            /* x_n = x_{n-227} ^ twist(x_{n-624}, x_{n-623}); the slots hold the last 624 words */
            const int s1 = s + 1 == MT_N ? 0 : s + 1;
            const int sm = s + MT_M >= MT_N ? s + MT_M - MT_N : s + MT_M;
            const uint32_t xo = mt[s], xn = mt[s1], xm = mt[sm];
            __syncwarp();
            const uint32_t yy = (xo & 0x80000000u) | (xn & 0x7fffffffu);
            const uint32_t v = xm ^ (yy >> 1) ^ ((yy & 1u) ? 0x9908b0dfu : 0u);
            mt[s] = v;
            uint32_t y = v;
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c5680u;
            y ^= (y << 15) & 0xefc60000u;
            y ^= y >> 18;
            const int slot = (n0 + lane) & (RING - 1);
            T[slot] = y;
            if (slot < TAIL) T[RING + slot] = y; /* n0 is a multiple of 32: all lanes agree */
            s += 32;
            if (s >= MT_N) s -= MT_N;
            __syncwarp();

            /* word offset w: runif position w, and rnorm position w >> 1 at parity w & 1 */
            const int w = n0 - LAG + lane, par = w & 1, p = w >> 1;
            const int count_n = par ? P.cnt[2] : P.cnt[1];
            const bool vu = w >= 0 && w + RSD_PREFIX <= P.n_words;
            const bool vn = w >= 0 && p + RSD_PREFIX <= count_n;
            uint32_t ku[RSD_PREFIX], cu = 0, cn = 0;
            uint64_t kn[RSD_PREFIX];
            const uint32_t *tw = T + (w & (RING - 1)); /* words w .. w + 17 without wrapping */
#pragma unroll
            for (int j = 0; j < RSD_PREFIX; j++) {
                ku[j] = tw[j];
                kn[j] = ((uint64_t)(tw[2 * j] >> 5) << 32) | tw[2 * j + 1];
            }
            if (vu) cu = code9(ku);
            if (vn) cn = code9(kn);
            const bool hu = vu && has_entries(bitmap, cu);
            const bool hn = vn && has_entries(bitmap, cn);
            uint32_t u0 = 0, nu = 0, q0 = 0, nq = 0;
            if (hu) { u0 = __ldg(P.start + cu); nu = __ldg(P.start + cu + 1) - u0; }
            if (hn) { q0 = __ldg(P.start + cn); nq = __ldg(P.start + cn + 1) - q0; }

            /* Share this step's bucket entries out over the lanes: entry idx of the warp's
               list belongs to the first lane whose inclusive count exceeds idx. */
            const uint32_t mine = nu + nq;
            uint32_t incl = mine;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const uint32_t t = __shfl_up_sync(FULL, incl, d);
                if (lane >= d) incl += t;
            }
            const uint32_t total = __shfl_sync(FULL, incl, 31);
            for (uint32_t base = 0; base < total; base += 32) {
                const uint32_t idx = base + (uint32_t)lane;
                int owner = 0;
#pragma unroll
                for (int step = 16; step; step >>= 1)
                    if (__shfl_sync(FULL, incl, owner + step - 1) <= idx) owner += step;
                const uint32_t o_incl = __shfl_sync(FULL, incl, owner);
                const uint32_t o_mine = __shfl_sync(FULL, mine, owner);
                const uint32_t o_nu = __shfl_sync(FULL, nu, owner);
                const uint32_t o_u0 = __shfl_sync(FULL, u0, owner);
                const uint32_t o_q0 = __shfl_sync(FULL, q0, owner);
                if (idx < total) { /* one code path for both streams keeps lanes converged */
                    const uint32_t local = idx - (o_incl - o_mine);
                    const int ow = n0 - LAG + owner, opar = ow & 1;
                    const bool isu = local < o_nu;
                    test_entry(P, T, isu ? o_u0 + local : o_q0 + (local - o_nu), isu ? 0 : 1 + opar,
                               isu ? P.n_words : opar ? P.cnt[2] : P.cnt[1], isu ? ow : ow >> 1, ow,
                               seed, cand);
                }
            }
            __syncwarp();
        }
    }
    if (cand) atomicAdd(P.n_cand, (unsigned long long)cand);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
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
        list = (uint32_t *)malloc((size_t)cap * sizeof *list);
        unsigned long long v;
        while (fscanf(f, "%llu", &v) == 1) {
            if (n_list == cap) { cap *= 2; list = (uint32_t *)realloc(list, (size_t)cap * sizeof *list); }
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

    rsd_index ix;
    rsd_load(argv[1], min_bits, &ix);

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    /* Large layout (32 warps per block, bitmap in shared memory, ~158 KB) where the GPU
       allows it (A100, H100); otherwise 8 warps per block reading the bitmap through L1.
       RSEED_CUDA_SMALL=1 forces the small layout, for testing. */
    const char *force_small = getenv("RSEED_CUDA_SMALL");
    const size_t smem_big = ((size_t)32 * WARP_WORDS + BITMAP_WORDS) * sizeof(uint32_t);
    const bool big = !(force_small && force_small[0] == '1') && (size_t)prop.sharedMemPerBlockOptin >= smem_big;
    void (*kernel)(Params) = big ? scan_kernel<32, true, 1> : scan_kernel<8, false, 5>;
    const int wpb = big ? 32 : 8;
    const size_t smem = big ? smem_big : (size_t)8 * WARP_WORDS * sizeof(uint32_t);
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    int per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, wpb * 32, smem));
    if (per_sm < 1) { fprintf(stderr, "kernel does not fit on this GPU\n"); return 3; }
    const int grid = prop.multiProcessorCount * per_sm;
    const int threads = grid * wpb * 32;

    fprintf(stderr, "sequences=%d usable=%d entries=%zu skipped_short=%d skipped_ties=%d min_bits=%.0f blocks=%d seeds=%" PRId64 " threads=%d\n",
            ix.n_seqs, ix.usable, ix.n_entries, ix.skipped_short, ix.skipped_ties, min_bits, blocks, n_seeds, threads);
    fprintf(stderr, "gpu=%s sms=%d layout=%s warps_per_block=%d blocks_per_sm=%d grid=%d gpu_entries=%zu prefix_implied=%zu gpu_positions=%zu tied_sequences=%d\n",
            prop.name, prop.multiProcessorCount, big ? "shared_bitmap" : "global_bitmap", wpb, per_sm, grid,
            ix.n_ent, ix.n_implied, ix.n_pos, ix.tied);

    uint32_t *d_start, *d_pos, *d_bitmap, *d_list = NULL;
    uint4 *d_ent;
    GpuHit *d_hits;
    unsigned int *d_n_hits;
    unsigned long long *d_n_cand;
    const size_t bitmap_words = (RSD_N_CODES + 31) / 32;
    CUDA_CHECK(cudaMalloc(&d_start, (RSD_N_CODES + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent, (ix.n_ent + 1) * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_pos, (ix.n_pos + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_bitmap, bitmap_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_hits, HIT_CAP * sizeof(GpuHit)));
    CUDA_CHECK(cudaMalloc(&d_n_hits, sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&d_n_cand, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemcpy(d_start, ix.start, (RSD_N_CODES + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ent, ix.ent, (ix.n_ent + 1) * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, ix.pos, (ix.n_pos + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bitmap, ix.bitmap, bitmap_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_n_cand, 0, sizeof(unsigned long long)));
    if (list) {
        CUDA_CHECK(cudaMalloc(&d_list, (size_t)n_list * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_list, list, (size_t)n_list * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    Params P;
    memset(&P, 0, sizeof P);
    P.start = d_start;
    P.ent = d_ent;
    P.pos = d_pos;
    P.bitmap = d_bitmap;
    P.n_words = MT_N * blocks;
    P.cnt[0] = P.n_words; /* runif: one key per word */
    for (int par = 0; par < 2; par++) { /* rnorm: pairs (w, w + 1) from w = par with w + 2 <= n_words */
        int c = 0;
        for (int w = par; w + 2 <= P.n_words; w += 2) c++;
        P.cnt[1 + par] = c;
    }
    P.hits = d_hits;
    P.n_hits = d_n_hits;
    P.n_cand = d_n_cand;

    GpuHit *h_hits = (GpuHit *)malloc(HIT_CAP * sizeof(GpuHit));
    uint64_t n_hits = 0;
    const double t0 = now_sec();
    double last_report = t0;
    for (int64_t done = 0; done < n_seeds; done += CHUNK_SEEDS) {
        const int64_t n = n_seeds - done < CHUNK_SEEDS ? n_seeds - done : CHUNK_SEEDS;
        P.list = list ? d_list + done : NULL;
        P.seed_lo = (uint64_t)(seed_lo + done);
        P.n_seeds = n;
        CUDA_CHECK(cudaMemset(d_n_hits, 0, sizeof(unsigned int)));
        kernel<<<grid, wpb * 32, smem>>>(P);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned int nh = 0;
        CUDA_CHECK(cudaMemcpy(&nh, d_n_hits, sizeof nh, cudaMemcpyDeviceToHost));
        if (nh > HIT_CAP) {
            fprintf(stderr, "hit buffer overflow: %u hits in one launch (cap %u)\n", nh, HIT_CAP);
            return 4;
        }
        if (nh) CUDA_CHECK(cudaMemcpy(h_hits, d_hits, nh * sizeof(GpuHit), cudaMemcpyDeviceToHost));
        for (unsigned int h = 0; h < nh; h++) {
            const GpuHit *g = &h_hits[h];
            const char *id;
            int n_check;
            double bits;
            rsd_hit_fields(g->seq, &id, &n_check, &bits);
            printf("HIT %s seed=%" PRIu32 " set.seed=%" PRId32 " stream=%s word_offset=%d direction=%s n_check=%d bits=%.0f\n",
                   id, g->seed, (int32_t)g->seed, STREAM[g->st], g->st == 0 ? g->p : 2 * g->p + (g->st - 1),
                   g->dec ? "decreasing" : "increasing", n_check, bits);
        }
        fflush(stdout);
        n_hits += nh;
        const double t = now_sec();
        if (t - last_report > 30.0 || done + n == n_seeds) {
            fprintf(stderr, "progress seeds=%" PRId64 "/%" PRId64 " hits=%" PRIu64 " elapsed=%.1f rate=%.0f/s\n",
                    done + n, n_seeds, n_hits, t - t0, (double)(done + n) / (t - t0));
            last_report = t;
        }
    }
    const double dt = now_sec() - t0;
    unsigned long long n_candidates = 0;
    CUDA_CHECK(cudaMemcpy(&n_candidates, d_n_cand, sizeof n_candidates, cudaMemcpyDeviceToHost));
    printf("DONE hits=%" PRIu64 " candidates=%llu seeds=%" PRId64 " sequences=%d blocks=%d seconds=%.1f threads=%d\n",
           n_hits, n_candidates, n_seeds, ix.n_seqs, blocks, dt, threads);
    return 0;
}
#endif
