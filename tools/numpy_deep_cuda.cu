/*
 * numpy_deep_cuda: GPU deep scanner for NumPy legacy MT19937 (`np.random.RandomState`).
 *
 * Scans all 2^32 seeds across `blocks` MT19937 blocks (624 * blocks raw words) for four
 * monotone/folded streams simultaneously:
 *   - np_uniform          : random_sample() at all word parities (w % 2 == 0, 1)
 *   - abs(np_uniform-0.5) : symmetric folded uniform around 0.5
 *   - np_normal           : legacy Marsaglia polar standard_normal() across all 4 word
 *                           residues (w % 4 == 0..3), including odd-draw cached continuations
 *   - abs(np_normal)      : folded standard normal around 0
 *
 * Usage:
 *   numpy_deep_cuda <seqs.txt> <min_bits> <blocks> <seed_lo> <seed_hi>
 *
 * Build (in tools/): this one file is compiled twice, matching rseed_deep_cuda.cu.
 * gcc compiles the index section as C so seq_load() from seqindex.h runs unchanged;
 * nvcc compiles the GPU section and links the two.
 *
 *   gcc -O3 -Wall -Wextra -x c -c -o numpy_deep_cuda_index.o numpy_deep_cuda.cu
 *   nvcc -O3 -arch=native -o numpy_deep_cuda numpy_deep_cuda.cu numpy_deep_cuda_index.o -lm
 *
 * Layout: one warp per seed. Shared memory holds the 624-word MT19937 state ring, a
 * 256-word (+32 tail) tempered word ring, and four 128-float (+16 tail) normal rings
 * (one per polar word residue r = 0..3; 5,952 bytes/warp). Exact word offsets for
 * normal hits are reconstructed on the host from (seed, res, draw_pos).
 */
#include <stddef.h>
#include <stdint.h>

/* ---- shared by both passes: plain C declarations ---- */
#define RSD_PREFIX 9
#define RSD_N_CODES 362880
#define RSD_MAX_N 110

typedef struct {
    int n_seqs, usable, skipped_short, skipped_ties;
    size_t n_entries, n_ent, n_pos;
    uint32_t *start, *ent, *pos, *bitmap;
    size_t n_implied;
    int tied;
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

static int prefix_implied(const sequence *s, uint32_t code, int dec) {
    int digit[PREFIX] = {0}, order[PREFIX], n = 0;
    uint32_t rem = code;
    for (int i = PREFIX - 1; i >= 1; i--) { digit[i] = (int)(rem / WEIGHT[i]); rem %= WEIGHT[i]; }
    for (int i = 0; i < PREFIX; i++) {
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
            en[2] = pos[pos_off[q] + PREFIX];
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
/* ---- GPU pass (nvcc, C++ / CUDA) ---- */
#include <cuda_runtime.h>

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MT_N 624
#define MT_M 397
#define BITMAP_WORDS ((RSD_N_CODES + 31) / 32)
#define RING 256
#define LAG 220
#define TAIL 32
#define NRING 128
#define NTAIL 16
#define NLAG 110
#define HIT_CAP (1u << 20)
#define FULL 0xffffffffu
#define CHUNK_SEEDS (INT64_C(1) << 23)
#define HALF53 (UINT64_C(1) << 52)

/* mt[624] + T[288] + Z[4][144] (576 floats) = 1488 u32 = 5952 bytes/warp */
#define WARP_U32 (MT_N + RING + TAIL + 4 * (NRING + NTAIL))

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
    int32_t draw_pos;
    uint8_t st, dec, res, pad;
};

struct Params {
    const uint32_t *start, *pos, *bitmap;
    const uint4 *ent;
    uint64_t seed_lo;
    int64_t n_seeds;
    int n_words;
    GpuHit *hits;
    unsigned int *n_hits;
    unsigned long long *n_cand;
};

__device__ __forceinline__ uint64_t ukey_at(const uint32_t *T, int w, int m, bool folded) {
    const int x = w + 2 * m;
    const uint32_t a = T[x & (RING - 1)], b = T[(x + 1) & (RING - 1)];
    const uint64_t k = ((uint64_t)(a >> 5) << 26) | (uint64_t)(b >> 6);
    return folded ? (k >= HALF53 ? (k - HALF53) : (HALF53 - k)) : k;
}

__device__ __forceinline__ float nkey_at(const float *Zr, int p, int m, bool folded) {
    const float v = Zr[(p + m) & (NRING - 1)];
    return folded ? fabsf(v) : v;
}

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

__device__ __forceinline__ bool has_entries(const uint32_t *bitmap, uint32_t code) {
    return (bitmap[code >> 5] >> (code & 31)) & 1u;
}

__device__ __forceinline__ bool check_unif(const Params &P, const uint32_t *T, int w, bool folded,
                                           uint32_t off, int m0, int nck, int dec, uint32_t pd9,
                                           uint32_t pd10) {
    const uint32_t *pos = P.pos + off;
    for (int m = m0; m < nck; m++) {
        const uint64_t k = ukey_at(T, w, m, folded);
        const uint32_t pd = m == RSD_PREFIX ? pd9 : m == RSD_PREFIX + 1 ? pd10 : __ldg(pos + m);
        const int b = (int8_t)pd, a = (int8_t)(pd >> 8);
        if (b >= 0) {
            const uint64_t kb = ukey_at(T, w, b, folded);
            if (!(dec ? k < kb : kb < k)) return false;
            if (pd & (1u << 24))
                for (int j = (int)((__ldg(pos + b) >> 16) & 0xff); j < m; j = (int)((__ldg(pos + j) >> 16) & 0xff))
                    if (!(dec ? k < ukey_at(T, w, j, folded) : ukey_at(T, w, j, folded) < k)) return false;
        }
        if (a >= 0) {
            const uint64_t ka = ukey_at(T, w, a, folded);
            if (!(dec ? ka < k : k < ka)) return false;
            if (pd & (1u << 25))
                for (int j = (int)((__ldg(pos + a) >> 16) & 0xff); j < m; j = (int)((__ldg(pos + j) >> 16) & 0xff))
                    if (!(dec ? ukey_at(T, w, j, folded) < k : k < ukey_at(T, w, j, folded))) return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool check_norm(const Params &P, const float *Zr, int p, bool folded,
                                           uint32_t off, int m0, int nck, int dec, uint32_t pd9,
                                           uint32_t pd10) {
    const uint32_t *pos = P.pos + off;
    for (int m = m0; m < nck; m++) {
        const float k = nkey_at(Zr, p, m, folded);
        const uint32_t pd = m == RSD_PREFIX ? pd9 : m == RSD_PREFIX + 1 ? pd10 : __ldg(pos + m);
        const int b = (int8_t)pd, a = (int8_t)(pd >> 8);
        if (b >= 0) {
            const float kb = nkey_at(Zr, p, b, folded);
            if (!(dec ? k < kb : kb < k)) return false;
            if (pd & (1u << 24))
                for (int j = (int)((__ldg(pos + b) >> 16) & 0xff); j < m; j = (int)((__ldg(pos + j) >> 16) & 0xff))
                    if (!(dec ? k < nkey_at(Zr, p, j, folded) : nkey_at(Zr, p, j, folded) < k)) return false;
        }
        if (a >= 0) {
            const float ka = nkey_at(Zr, p, a, folded);
            if (!(dec ? ka < k : k < ka)) return false;
            if (pd & (1u << 25))
                for (int j = (int)((__ldg(pos + a) >> 16) & 0xff); j < m; j = (int)((__ldg(pos + j) >> 16) & 0xff))
                    if (!(dec ? nkey_at(Zr, p, j, folded) < k : k < nkey_at(Zr, p, j, folded))) return false;
        }
    }
    return true;
}

__device__ __forceinline__ void test_unif_bucket(const Params &P, const uint32_t *T, uint32_t code,
                                                 int w, bool folded, uint32_t seed, uint64_t &cand) {
    const uint32_t u0 = __ldg(P.start + code), u1 = __ldg(P.start + code + 1);
    for (uint32_t e = u0; e < u1; e++) {
        const uint4 en = __ldg(P.ent + e);
        const int nck = (int)((en.y >> 24) & 0x7f);
        if (w + 2 * nck > P.n_words) continue;
        cand++;
        const int dec = (int)(en.x >> 31);
        const int m0 = (en.y >> 31) ? RSD_PREFIX : 0;
        if (!check_unif(P, T, w, folded, en.y & 0xffffffu, m0, nck, dec, en.z, en.w)) continue;
        if (m0 && !check_unif(P, T, w, folded, en.y & 0xffffffu, 0, nck, dec, en.z, en.w)) continue;
        const unsigned slot = atomicAdd(P.n_hits, 1u);
        if (slot < HIT_CAP)
            P.hits[slot] = GpuHit{en.x & 0x7fffffffu, seed, w, (uint8_t)(folded ? 1 : 0),
                                  (uint8_t)dec, (uint8_t)(w & 1), 0};
    }
}

__device__ __forceinline__ void test_norm_bucket(const Params &P, const float *Zr,
                                                 uint32_t code, int p, int len_r, int r, bool folded,
                                                 uint32_t seed, uint64_t &cand) {
    const uint32_t u0 = __ldg(P.start + code), u1 = __ldg(P.start + code + 1);
    for (uint32_t e = u0; e < u1; e++) {
        const uint4 en = __ldg(P.ent + e);
        const int nck = (int)((en.y >> 24) & 0x7f);
        if (p + nck > len_r) continue;
        cand++;
        const int dec = (int)(en.x >> 31);
        const int m0 = (en.y >> 31) ? RSD_PREFIX : 0;
        if (!check_norm(P, Zr, p, folded, en.y & 0xffffffu, m0, nck, dec, en.z, en.w)) continue;
        if (m0 && !check_norm(P, Zr, p, folded, en.y & 0xffffffu, 0, nck, dec, en.z, en.w)) continue;
        const unsigned slot = atomicAdd(P.n_hits, 1u);
        if (slot < HIT_CAP)
            P.hits[slot] = GpuHit{en.x & 0x7fffffffu, seed, p, (uint8_t)(folded ? 3 : 2),
                                  (uint8_t)dec, (uint8_t)r, 0};
    }
}

template <int WPB>
__global__ void scan_numpy_kernel(const __grid_constant__ Params P) {
    extern __shared__ uint32_t smem[];
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    uint32_t *mt = smem + wib * WARP_U32;
    uint32_t *T = mt + MT_N;
    float *Z = (float *)(T + RING + TAIL);
    const uint32_t *bitmap = P.bitmap;

    const int64_t nwarps = (int64_t)gridDim.x * WPB;
    const int r = lane & 3;
    const uint32_t rmask = 0x11111111u << r;
    const uint32_t lane_before = (1u << lane) - 1u;
    uint64_t cand = 0;

    for (int64_t i = (int64_t)blockIdx.x * WPB + wib; i < P.n_seeds; i += nwarps) {
        const uint32_t seed = (uint32_t)(P.seed_lo + (uint64_t)i);

        if (lane == 0) {
            uint32_t prev = seed;
            mt[0] = prev;
            for (int k = 1; k < MT_N; k++) {
                prev = 1812433253u * (prev ^ (prev >> 30)) + (uint32_t)k;
                mt[k] = prev;
            }
        }
        __syncwarp();

        int len_r[4] = {0, 0, 0, 0};
        int scan_r[4] = {0, 0, 0, 0};
        int s = lane;

        for (int n0 = 0; n0 - LAG < P.n_words; n0 += 32) {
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
            if (slot < TAIL) T[RING + slot] = y;
            s += 32;
            if (s >= MT_N) s -= MT_N;
            __syncwarp();

            if (n0 >= 32 && n0 - 32 < P.n_words) {
                const int wp = n0 - 32 + lane;
                const bool valid_p = (wp + 4 <= P.n_words);
                bool accept = false;
                float z0 = 0.0f, z1 = 0.0f;
                if (valid_p) {
                    const uint32_t a0 = T[wp & (RING - 1)];
                    const uint32_t b0 = T[(wp + 1) & (RING - 1)];
                    const uint32_t a1 = T[(wp + 2) & (RING - 1)];
                    const uint32_t b1 = T[(wp + 3) & (RING - 1)];
                    const float INV53 = 1.0f / 9007199254740992.0f;
                    const float u1 = fmaf((float)(a0 >> 5), 67108864.0f, (float)(b0 >> 6)) * INV53;
                    const float u2 = fmaf((float)(a1 >> 5), 67108864.0f, (float)(b1 >> 6)) * INV53;
                    const float x1 = 2.0f * u1 - 1.0f;
                    const float x2 = 2.0f * u2 - 1.0f;
                    const float r2 = x1 * x1 + x2 * x2;
                    if (fabsf(r2 - 1.0f) < 1e-5f || r2 < 1e-5f) {
                        const double du1 = ((double)(a0 >> 5) * 67108864.0 + (double)(b0 >> 6)) / 9007199254740992.0;
                        const double du2 = ((double)(a1 >> 5) * 67108864.0 + (double)(b1 >> 6)) / 9007199254740992.0;
                        const double dx1 = 2.0 * du1 - 1.0, dx2 = 2.0 * du2 - 1.0;
                        const double dr2 = dx1 * dx1 + dx2 * dx2;
                        if (dr2 > 0.0 && dr2 < 1.0) {
                            accept = true;
                            const double df = sqrt(-2.0 * log(dr2) / dr2);
                            z0 = (float)(df * dx2);
                            z1 = (float)(df * dx1);
                        }
                    } else if (r2 < 1.0f) {
                        accept = true;
                        const float f = sqrtf(-2.0f * __logf(r2) / r2);
                        z0 = f * x2;
                        z1 = f * x1;
                    }
                }

                const uint32_t amask = __ballot_sync(FULL, accept);
                if (accept) {
                    const int idx_r = __popc(amask & rmask & lane_before);
                    const int pos0 = len_r[r] + 2 * idx_r;
                    const int s0 = pos0 & (NRING - 1);
                    const int s1n = (pos0 + 1) & (NRING - 1);
                    float *Zr = Z + r * (NRING + NTAIL);
                    Zr[s0] = z0;
                    if (s0 < NTAIL) Zr[NRING + s0] = z0;
                    Zr[s1n] = z1;
                    if (s1n < NTAIL) Zr[NRING + s1n] = z1;
                }
#pragma unroll
                for (int rr = 0; rr < 4; rr++)
                    len_r[rr] += 2 * __popc(amask & (0x11111111u << rr));
                __syncwarp();

                /* Pack all newly ready normal positions across all 4 residues into warp-wide passes */
                const int n0_r = max(0, (len_r[0] - NLAG) - scan_r[0]);
                const int n1_r = max(0, (len_r[1] - NLAG) - scan_r[1]);
                const int n2_r = max(0, (len_r[2] - NLAG) - scan_r[2]);
                const int n3_r = max(0, (len_r[3] - NLAG) - scan_r[3]);
                const int tot = n0_r + n1_r + n2_r + n3_r;
                for (int base_idx = 0; base_idx < tot; base_idx += 32) {
                    const int idx = base_idx + lane;
                    if (idx < tot) {
                        int rr, off;
                        if (idx < n0_r) { rr = 0; off = idx; }
                        else if (idx < n0_r + n1_r) { rr = 1; off = idx - n0_r; }
                        else if (idx < n0_r + n1_r + n2_r) { rr = 2; off = idx - n0_r - n1_r; }
                        else { rr = 3; off = idx - n0_r - n1_r - n2_r; }
                        const int p = scan_r[rr] + off;
                        const float *Zr = Z + rr * (NRING + NTAIL);
                        const float *zp = Zr + (p & (NRING - 1));
                        float kn[RSD_PREFIX], kf[RSD_PREFIX];
#pragma unroll
                        for (int j = 0; j < RSD_PREFIX; j++) {
                            kn[j] = zp[j];
                            kf[j] = fabsf(zp[j]);
                        }
                        const uint32_t cn = code9(kn);
                        if (has_entries(bitmap, cn)) test_norm_bucket(P, Zr, cn, p, len_r[rr], rr, false, seed, cand);
                        const uint32_t cf = code9(kf);
                        if (has_entries(bitmap, cf)) test_norm_bucket(P, Zr, cf, p, len_r[rr], rr, true, seed, cand);
                    }
                }
                scan_r[0] += n0_r;
                scan_r[1] += n1_r;
                scan_r[2] += n2_r;
                scan_r[3] += n3_r;
                __syncwarp();
            }

            /* Uniform random_sample & folded uniform */
            const int w = n0 - LAG + lane;
            if (w >= 0 && w + 2 * RSD_PREFIX <= P.n_words) {
                const uint32_t *tw = T + (w & (RING - 1));
                uint64_t ku[RSD_PREFIX], kf[RSD_PREFIX];
#pragma unroll
                for (int j = 0; j < RSD_PREFIX; j++) {
                    const uint64_t k = ((uint64_t)(tw[2 * j] >> 5) << 26) | (uint64_t)(tw[2 * j + 1] >> 6);
                    ku[j] = k;
                    kf[j] = k >= HALF53 ? (k - HALF53) : (HALF53 - k);
                }
                const uint32_t cu = code9(ku);
                if (has_entries(bitmap, cu)) test_unif_bucket(P, T, cu, w, false, seed, cand);
                const uint32_t cf = code9(kf);
                if (has_entries(bitmap, cf)) test_unif_bucket(P, T, cf, w, true, seed, cand);
            }
            __syncwarp();
        }

        /* Flush tail positions */
#pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            const int p_end = len_r[rr] - RSD_PREFIX + 1;
            if (p_end > scan_r[rr]) {
                const int n_rem = p_end - scan_r[rr];
                const float *Zr = Z + rr * (NRING + NTAIL);
                for (int off = lane; off < n_rem; off += 32) {
                    const int p = scan_r[rr] + off;
                    const float *zp = Zr + (p & (NRING - 1));
                    float kn[RSD_PREFIX], kf[RSD_PREFIX];
#pragma unroll
                    for (int j = 0; j < RSD_PREFIX; j++) {
                        kn[j] = zp[j];
                        kf[j] = fabsf(zp[j]);
                    }
                    const uint32_t cn = code9(kn);
                    if (has_entries(bitmap, cn)) test_norm_bucket(P, Zr, cn, p, len_r[rr], rr, false, seed, cand);
                    const uint32_t cf = code9(kf);
                    if (has_entries(bitmap, cf)) test_norm_bucket(P, Zr, cf, p, len_r[rr], rr, true, seed, cand);
                }
            }
        }
        __syncwarp();
    }
    if (cand) atomicAdd(P.n_cand, (unsigned long long)cand);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static const char *ST_NAME[4] = {
    "np_uniform", "abs(np_uniform-0.5)", "np_normal", "abs(np_normal)"
};

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <seqs.txt> <min_bits> <blocks> <seed_lo> <seed_hi>\n", argv[0]);
        return 2;
    }
    const double min_bits = atof(argv[2]);
    const int blocks = atoi(argv[3]);
    const int64_t seed_lo = strtoll(argv[4], NULL, 10);
    const int64_t seed_hi = strtoll(argv[5], NULL, 10);
    if (blocks < 1 || blocks > 16 || seed_lo < 0 || seed_hi > (INT64_C(1) << 32) || seed_lo >= seed_hi) {
        fprintf(stderr, "invalid blocks (1..16) or seed range [0, 2^32]\n");
        return 2;
    }
    const int64_t n_seeds = seed_hi - seed_lo;

    rsd_index ix;
    rsd_load(argv[1], min_bits, &ix);

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    int wpb = 5;
    size_t smem = (size_t)wpb * WARP_U32 * sizeof(uint32_t);
    int per_sm = 0;
    CUDA_CHECK(cudaFuncSetAttribute(scan_numpy_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, scan_numpy_kernel<5>, wpb * 32, smem));
    if (per_sm < 1) {
        wpb = 4;
        smem = (size_t)wpb * WARP_U32 * sizeof(uint32_t);
        CUDA_CHECK(cudaFuncSetAttribute(scan_numpy_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, scan_numpy_kernel<4>, wpb * 32, smem));
    }
    if (per_sm < 1) { fprintf(stderr, "kernel does not fit on GPU (smem=%zu)\n", smem); return 3; }
    const int grid = prop.multiProcessorCount * per_sm;
    const int threads = grid * wpb * 32;

    fprintf(stderr, "numpy_deep_cuda: sequences=%d usable=%d entries=%zu min_bits=%.0f blocks=%d seeds=%" PRId64 " threads=%d\n",
            ix.n_seqs, ix.usable, ix.n_entries, min_bits, blocks, n_seeds, threads);
    fprintf(stderr, "gpu=%s sms=%d wpb=%d blocks_per_sm=%d grid=%d smem=%zu\n",
            prop.name, prop.multiProcessorCount, wpb, per_sm, grid, smem);

    uint32_t *d_start, *d_pos, *d_bitmap;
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

    Params P;
    memset(&P, 0, sizeof P);
    P.start = d_start;
    P.ent = d_ent;
    P.pos = d_pos;
    P.bitmap = d_bitmap;
    P.n_words = MT_N * blocks;
    P.hits = d_hits;
    P.n_hits = d_n_hits;
    P.n_cand = d_n_cand;

    GpuHit *h_hits = (GpuHit *)malloc(HIT_CAP * sizeof(GpuHit));
    uint64_t n_hits = 0;
    const double t0 = now_sec();
    double last_report = t0;
    for (int64_t done = 0; done < n_seeds; done += CHUNK_SEEDS) {
        const int64_t n = n_seeds - done < CHUNK_SEEDS ? n_seeds - done : CHUNK_SEEDS;
        P.seed_lo = (uint64_t)(seed_lo + done);
        P.n_seeds = n;
        CUDA_CHECK(cudaMemset(d_n_hits, 0, sizeof(unsigned int)));
        if (wpb == 5) scan_numpy_kernel<5><<<grid, 5 * 32, smem>>>(P);
        else          scan_numpy_kernel<4><<<grid, 4 * 32, smem>>>(P);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned int nh = 0;
        CUDA_CHECK(cudaMemcpy(&nh, d_n_hits, sizeof nh, cudaMemcpyDeviceToHost));
        if (nh > HIT_CAP) { fprintf(stderr, "hit buffer overflow: %u\n", nh); return 4; }
        if (nh) CUDA_CHECK(cudaMemcpy(h_hits, d_hits, nh * sizeof(GpuHit), cudaMemcpyDeviceToHost));
        for (unsigned int h = 0; h < nh; h++) {
            const GpuHit *g = &h_hits[h];
            const char *id;
            int n_check;
            double bits;
            rsd_hit_fields(g->seq, &id, &n_check, &bits);
            printf("HIT %s seed=%" PRIu32 " stream=%s pos=%d res=%u direction=%s n_check=%d bits=%.0f\n",
                   id, g->seed, ST_NAME[g->st], g->draw_pos, (unsigned)g->res,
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
    free(h_hits);
    return 0;
}
#endif
