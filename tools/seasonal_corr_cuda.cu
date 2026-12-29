/*
 * seasonal_corr_cuda: GPU sign-bitmask + projected-correlation scanner for noisy
 * trend/seasonal targets across all 2^32 seeds and `blocks` MT19937 blocks.
 *
 * Given OLS residuals r (unit-norm, zero-mean, length n_vis in [64, 96]) after
 * removing a deterministic trend + harmonic basis, the scanner sweeps:
 *   mode = "r"     : R MT19937 rnorm (Inversion, both word parities w % 2 == 0, 1)
 *   mode = "numpy" : NumPy legacy standard_normal (Marsaglia polar, all 4 word
 *                    residues w % 4 == 0..3, including cached second-normal starts)
 *
 * Inner loop uses zero qnorm/log/sqrt calls:
 *   - R rnorm: sign(qnorm(u)) == (word0 >> 31). A 64-bit sliding sign window +
 *     __popcll Hamming prefilter (<= HAM_THRESH or >= 64 - HAM_THRESH) feeds a fast
 *     |corr(r, u - 0.5)| >= 0.70 screen and then an exact |corr(r, normcdfinv(u))| >= 0.80
 *     check.
 *   - NumPy standard_normal: sign(f*x2) == (x2 >= 0), sign(f*x1) == (x1 >= 0). Pure
 *     unit-disk acceptance + parallel 4-residue 64-bit sign packing + Hamming prefilter
 *     feeds an exact |corr(r, z)| >= 0.80 check.
 *
 * Usage:
 *   seasonal_corr_cuda <r|numpy> <targets.txt> <blocks> <seed_lo> <seed_hi>
 *
 * targets.txt format (one line per target, 64 <= n_vis <= 96):
 *   <id> <n_vis> <mask64_hex> <r_0> <r_1> ... <r_{n_vis-1}>
 * where bit m of mask64_hex is 1 iff r_m >= 0, and r is zero-mean unit-norm.
 *
 * Build (in tools/):
 *   nvcc -O3 -arch=native -o seasonal_corr_cuda seasonal_corr_cuda.cu -lm
 */
#include <cuda_runtime.h>

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MT_N 624
#define MT_M 397
#define FULL 0xffffffffu
#define MAX_TARGETS 16
#define MAX_NVIS 96
#define HIT_CAP 65536
#define CHUNK_SEEDS (INT64_C(1) << 24)

#define R_RING 256
#define NP_RING 384
#define NP_NRING 128

#define HAM_THRESH 14
#define CORR_U_THRESH 0.70f
#define CORR_Z_THRESH 0.80f

#define CUDA_CHECK(x)                                                                        \
    do {                                                                                     \
        cudaError_t e_ = (x);                                                                \
        if (e_ != cudaSuccess) {                                                             \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,          \
                    cudaGetErrorString(e_));                                                 \
            exit(3);                                                                         \
        }                                                                                    \
    } while (0)

struct Target {
    char id[32];
    int n_vis;
    uint64_t mask64;
    float r[MAX_NVIS]; /* unit-norm, zero-mean OLS residual vector */
};

struct Hit {
    uint32_t seed;
    int32_t target_idx;
    int32_t word_offset;
    int32_t draw_pos;
    float corr;
    uint8_t ham;
    uint8_t cached_second;
    uint8_t res;
    uint8_t pad;
};

__constant__ int c_n_targets;
__constant__ int c_n_vis[MAX_TARGETS];
__constant__ uint64_t c_mask64[MAX_TARGETS];
__constant__ float c_rvec[MAX_TARGETS][MAX_NVIS];

struct Params {
    uint64_t seed_lo;
    int64_t n_seeds;
    int n_words;
    Hit *hits;
    unsigned int *n_hits;
    unsigned long long *n_pre;
};

/* ---- R rnorm seasonal kernel ---- */
#define R_WARP_U32 (MT_N + R_RING)

template <int WPB>
__global__ void scan_r_seasonal_kernel(const __grid_constant__ Params P) {
    extern __shared__ uint32_t smem[];
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    uint32_t *mt = smem + wib * R_WARP_U32;
    uint32_t *T = mt + MT_N;

    uint32_t a0 = 1, c0 = 0, A32 = 1, C32 = 0;
    for (int j = 0; j < 52 + lane; j++) { a0 *= 69069u; c0 = 69069u * c0 + 1u; }
    for (int j = 0; j < 32; j++) { A32 *= 69069u; C32 = 69069u * C32 + 1u; }

    const int nt = c_n_targets;
    const int64_t nwarps = (int64_t)gridDim.x * WPB;
    const int par = lane >> 4;   /* 0 for lanes 0..15, 1 for lanes 16..31 */
    const int k = lane & 15;     /* 0..15 */
    const int sh = 32 + k;       /* window starts at overall bit 32+k -> draw N - 96 + k */
    unsigned long long pre = 0;

    for (int64_t i = (int64_t)blockIdx.x * WPB + wib; i < P.n_seeds; i += nwarps) {
        const uint32_t seed = (uint32_t)(P.seed_lo + (uint64_t)i);
        uint32_t a = a0, c = c0;
        for (int j = lane; j < MT_N; j += 32) {
            mt[j] = a * seed + c;
            a *= A32;
            c = A32 * c + C32;
        }
        __syncwarp();

        uint64_t slo0 = 0, shi0 = 0, slo1 = 0, shi1 = 0;
        int s = lane;
        for (int n0 = 0; n0 < P.n_words + 192; n0 += 32) {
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
            T[(n0 + lane) & (R_RING - 1)] = y;
            s += 32;
            if (s >= MT_N) s -= MT_N;
            __syncwarp();

            /* Pack 16 even sign bits and 16 odd sign bits */
            const uint32_t w_ev = (lane < 16) ? T[(n0 + 2 * lane) & (R_RING - 1)] : 0u;
            const uint32_t w_od = (lane < 16) ? T[(n0 + 2 * lane + 1) & (R_RING - 1)] : 0u;
            const uint32_t e16 = __ballot_sync(FULL, (lane < 16) && ((w_ev >> 31) != 0u));
            const uint32_t o16 = __ballot_sync(FULL, (lane < 16) && ((w_od >> 31) != 0u));

            slo0 = (slo0 >> 16) | (shi0 << 48);
            shi0 = (shi0 >> 16) | ((uint64_t)e16 << 48);
            slo1 = (slo1 >> 16) | (shi1 << 48);
            shi1 = (shi1 >> 16) | ((uint64_t)o16 << 48);

            const int N = (n0 >> 1) + 16;
            const int p = N - 96 + k;
            const int w_start = 2 * p + par;
            if (p >= 0 && w_start + 2 * 64 <= P.n_words) {
                const uint64_t slo = par ? slo1 : slo0;
                const uint64_t shi = par ? shi1 : shi0;
                const uint64_t win64 = (slo >> sh) | (shi << (64 - sh));
                for (int t = 0; t < nt; t++) {
                    const int nv = c_n_vis[t];
                    if (w_start + 2 * nv > P.n_words) continue;
                    const int ham = __popcll(win64 ^ c_mask64[t]);
                    if (ham <= HAM_THRESH || ham >= 64 - HAM_THRESH) {
                        pre++;
                        /* Stage 1: fast correlation with (u - 0.5) */
                        float dot_u = 0.0f, sum_u = 0.0f, sum_u2 = 0.0f;
                        for (int m = 0; m < nv; m++) {
                            const uint32_t a_w = T[(w_start + 2 * m) & (R_RING - 1)];
                            const float um = (float)(a_w >> 8) * (1.0f / 16777216.0f) - 0.5f;
                            dot_u += c_rvec[t][m] * um;
                            sum_u += um;
                            sum_u2 += um * um;
                        }
                        const float var_u = sum_u2 - (sum_u * sum_u) / (float)nv;
                        const float corr_u = (var_u > 1e-12f) ? (dot_u * rsqrtf(var_u)) : 0.0f;
                        if (fabsf(corr_u) >= CORR_U_THRESH) {
                            /* Stage 2: exact normcdfinv correlation */
                            float dot_z = 0.0f, sum_z = 0.0f, sum_z2 = 0.0f;
                            for (int m = 0; m < nv; m++) {
                                const uint32_t a_w = T[(w_start + 2 * m) & (R_RING - 1)];
                                const uint32_t b_w = T[(w_start + 2 * m + 1) & (R_RING - 1)];
                                double u = ((double)(a_w >> 5) + (double)b_w * 2.3283064365386963e-10) *
                                           (1.0 / 134217728.0);
                                if (u <= 1e-15) u = 1e-15;
                                if (u >= 1.0 - 1e-15) u = 1.0 - 1e-15;
                                const float zm = (float)normcdfinv(u);
                                dot_z += c_rvec[t][m] * zm;
                                sum_z += zm;
                                sum_z2 += zm * zm;
                            }
                            const float var_z = sum_z2 - (sum_z * sum_z) / (float)nv;
                            const float corr_z = (var_z > 1e-12f) ? (dot_z * rsqrtf(var_z)) : 0.0f;
                            if (fabsf(corr_z) >= CORR_Z_THRESH) {
                                const unsigned slot = atomicAdd(P.n_hits, 1u);
                                if (slot < HIT_CAP)
                                    P.hits[slot] = Hit{seed, t, w_start, p, corr_z, (uint8_t)ham, 0, (uint8_t)par, 0};
                            }
                        }
                    }
                }
            }
            __syncwarp();
        }
    }
    if (pre) atomicAdd(P.n_pre, pre);
}

/* ---- NumPy standard_normal seasonal kernel ---- */
/* Shared mem per warp: mt[624] + T[384] + WZ[4][128] (256 u32) = 1264 u32 = 5056 bytes */
#define NP_WARP_U32 (MT_N + NP_RING + 4 * (NP_NRING / 2))

__device__ __forceinline__ void eval_np_candidate(const Params &P, const uint32_t *T,
                                                  const uint16_t *WZr, int t, int p, int r,
                                                  int ham, uint32_t seed) {
    const int nv = c_n_vis[t];
    float dot_z = 0.0f, sum_z = 0.0f, sum_z2 = 0.0f;
    const float INV53 = 1.0f / 9007199254740992.0f;
    for (int m = 0; m < nv; m++) {
        const uint16_t tag = WZr[(p + m) & (NP_NRING - 1)];
        const int wp = (int)(tag & 0x7fffu);
        const int is_sec = (int)(tag >> 15);
        const int i0 = wp % NP_RING;
        const int i1 = i0 + 1 == NP_RING ? 0 : i0 + 1;
        const int i2 = i1 + 1 == NP_RING ? 0 : i1 + 1;
        const int i3 = i2 + 1 == NP_RING ? 0 : i2 + 1;
        const uint32_t a0 = T[i0], b0 = T[i1], a1 = T[i2], b1 = T[i3];
        const float u1 = fmaf((float)(a0 >> 5), 67108864.0f, (float)(b0 >> 6)) * INV53;
        const float u2 = fmaf((float)(a1 >> 5), 67108864.0f, (float)(b1 >> 6)) * INV53;
        const float x1 = 2.0f * u1 - 1.0f;
        const float x2 = 2.0f * u2 - 1.0f;
        const float r2 = x1 * x1 + x2 * x2;
        const float f = sqrtf(-2.0f * __logf(r2) / r2);
        const float zm = is_sec ? (f * x1) : (f * x2);
        dot_z += c_rvec[t][m] * zm;
        sum_z += zm;
        sum_z2 += zm * zm;
    }
    const float var_z = sum_z2 - (sum_z * sum_z) / (float)nv;
    const float corr_z = (var_z > 1e-12f) ? (dot_z * rsqrtf(var_z)) : 0.0f;
    if (fabsf(corr_z) >= CORR_Z_THRESH) {
        const uint16_t tag0 = WZr[p & (NP_NRING - 1)];
        const unsigned slot = atomicAdd(P.n_hits, 1u);
        if (slot < HIT_CAP)
            P.hits[slot] = Hit{seed, t, (int32_t)(tag0 & 0x7fffu), p, corr_z, (uint8_t)ham,
                               (uint8_t)(tag0 >> 15), (uint8_t)r, 0};
    }
}

template <int WPB>
__global__ void scan_np_seasonal_kernel(const __grid_constant__ Params P) {
    extern __shared__ uint32_t smem[];
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    uint32_t *mt = smem + wib * NP_WARP_U32;
    uint32_t *T = mt + MT_N;
    uint16_t *WZ = (uint16_t *)(T + NP_RING);

    const int nt = c_n_targets;
    const int64_t nwarps = (int64_t)gridDim.x * WPB;
    const int r = lane & 3;
    const uint32_t rmask = 0x11111111u << r;
    const uint32_t lane_before = (1u << lane) - 1u;
    unsigned long long pre = 0;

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

        uint64_t slo[4] = {0, 0, 0, 0}, shi[4] = {0, 0, 0, 0};
        int len_r[4] = {0, 0, 0, 0};
        int scan_r[4] = {0, 0, 0, 0};
        int s = lane;
        int tslot = lane; /* (n0 + lane) % NP_RING */

        for (int n0 = 0; n0 < P.n_words + 32; n0 += 32) {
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
            T[tslot] = y;
            s += 32;
            if (s >= MT_N) s -= MT_N;
            int prev_tslot = tslot - 32;
            if (prev_tslot < 0) prev_tslot += NP_RING;
            tslot += 32;
            if (tslot >= NP_RING) tslot -= NP_RING;
            __syncwarp();

            if (n0 >= 32) {
                const int wp = n0 - 32 + lane;
                const bool valid_p = (wp + 4 <= P.n_words);
                bool accept = false;
                uint32_t pair_signs = 0;
                if (valid_p) {
                    const int i0 = prev_tslot;
                    const int i1 = i0 + 1 == NP_RING ? 0 : i0 + 1;
                    const int i2 = i1 + 1 == NP_RING ? 0 : i1 + 1;
                    const int i3 = i2 + 1 == NP_RING ? 0 : i2 + 1;
                    const uint32_t a0 = T[i0], b0 = T[i1], a1 = T[i2], b1 = T[i3];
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
                            pair_signs = (dx2 >= 0.0 ? 1u : 0u) | (dx1 >= 0.0 ? 2u : 0u);
                        }
                    } else if (r2 < 1.0f) {
                        accept = true;
                        pair_signs = (x2 >= 0.0f ? 1u : 0u) | (x1 >= 0.0f ? 2u : 0u);
                    }
                }

                const uint32_t amask = __ballot_sync(FULL, accept);
                const uint32_t s0mask = __ballot_sync(FULL, accept && (pair_signs & 1u));
                const uint32_t s1mask = __ballot_sync(FULL, accept && (pair_signs & 2u));

                if (accept) {
                    const int idx_r = __popc(amask & rmask & lane_before);
                    const int pos0 = len_r[r] + 2 * idx_r;
                    uint16_t *WZr = WZ + r * NP_NRING;
                    WZr[pos0 & (NP_NRING - 1)] = (uint16_t)wp;
                    WZr[(pos0 + 1) & (NP_NRING - 1)] = (uint16_t)(wp | 0x8000u);
                }

                /* Parallel bit-packing: lanes 0..3 each pack one residue, then broadcast */
                uint32_t my_bits = 0;
                int my_nb = 0;
                if (lane < 4) {
                    uint32_t tmp = amask & (0x11111111u << lane);
                    int bp = 0;
                    while (tmp) {
                        const int b = __ffs(tmp) - 1;
                        tmp &= tmp - 1u;
                        if ((s0mask >> b) & 1u) my_bits |= (1u << bp);
                        if ((s1mask >> b) & 1u) my_bits |= (1u << (bp + 1));
                        bp += 2;
                    }
                    my_nb = bp;
                }
#pragma unroll
                for (int rr = 0; rr < 4; rr++) {
                    const int nb = __shfl_sync(FULL, my_nb, rr);
                    if (nb > 0) {
                        const uint32_t bits = __shfl_sync(FULL, my_bits, rr);
                        slo[rr] = (slo[rr] >> nb) | (shi[rr] << (64 - nb));
                        shi[rr] = (shi[rr] >> nb) | ((uint64_t)bits << (64 - nb));
                        len_r[rr] += nb;
                    }
                }
                __syncwarp();

                /* Pack all newly ready positions across all 4 residues into warp-wide passes */
                const int n0_r = max(0, (len_r[0] - 80) - scan_r[0]);
                const int n1_r = max(0, (len_r[1] - 80) - scan_r[1]);
                const int n2_r = max(0, (len_r[2] - 80) - scan_r[2]);
                const int n3_r = max(0, (len_r[3] - 80) - scan_r[3]);
                const int tot = n0_r + n1_r + n2_r + n3_r;
                if (tot > 0) {
                    for (int base_idx = 0; base_idx < tot; base_idx += 32) {
                        const int idx = base_idx + lane;
                        if (idx < tot) {
                            int rr, off;
                            if (idx < n0_r) { rr = 0; off = idx; }
                            else if (idx < n0_r + n1_r) { rr = 1; off = idx - n0_r; }
                            else if (idx < n0_r + n1_r + n2_r) { rr = 2; off = idx - n0_r - n1_r; }
                            else { rr = 3; off = idx - n0_r - n1_r - n2_r; }
                            const int p = scan_r[rr] + off;
                            const int sh = 128 - (len_r[rr] - p);
                            const uint64_t win64 = (slo[rr] >> sh) | (shi[rr] << (64 - sh));
                            for (int t = 0; t < nt; t++) {
                                if (p + c_n_vis[t] > len_r[rr]) continue;
                                const int ham = __popcll(win64 ^ c_mask64[t]);
                                if (ham <= HAM_THRESH || ham >= 64 - HAM_THRESH) {
                                    pre++;
                                    eval_np_candidate(P, T, WZ + rr * NP_NRING, t, p, rr, ham, seed);
                                }
                            }
                        }
                    }
                    scan_r[0] += n0_r;
                    scan_r[1] += n1_r;
                    scan_r[2] += n2_r;
                    scan_r[3] += n3_r;
                }
                __syncwarp();
            }
        }

        /* Flush tail positions */
#pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            const int p_end = len_r[rr] - 64 + 1;
            if (p_end > scan_r[rr]) {
                const int n_rem = p_end - scan_r[rr];
                for (int off = lane; off < n_rem; off += 32) {
                    const int p = scan_r[rr] + off;
                    const int sh = 128 - (len_r[rr] - p);
                    const uint64_t win64 = (sh == 64) ? shi[rr] : ((slo[rr] >> sh) | (shi[rr] << (64 - sh)));
                    for (int t = 0; t < nt; t++) {
                        if (p + c_n_vis[t] > len_r[rr]) continue;
                        const int ham = __popcll(win64 ^ c_mask64[t]);
                        if (ham <= HAM_THRESH || ham >= 64 - HAM_THRESH) {
                            pre++;
                            eval_np_candidate(P, T, WZ + rr * NP_NRING, t, p, rr, ham, seed);
                        }
                    }
                }
            }
        }
        __syncwarp();
    }
    if (pre) atomicAdd(P.n_pre, pre);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <r|numpy> <targets.txt> <blocks> <seed_lo> <seed_hi>\n", argv[0]);
        return 2;
    }
    const bool is_r = (strcmp(argv[1], "r") == 0);
    const bool is_np = (strcmp(argv[1], "numpy") == 0);
    if (!is_r && !is_np) { fprintf(stderr, "mode must be 'r' or 'numpy'\n"); return 2; }
    const int blocks = atoi(argv[3]);
    const int64_t seed_lo = strtoll(argv[4], NULL, 10);
    const int64_t seed_hi = strtoll(argv[5], NULL, 10);
    if (blocks < 1 || blocks > 16 || seed_lo < 0 || seed_hi > (INT64_C(1) << 32) || seed_lo >= seed_hi) {
        fprintf(stderr, "invalid blocks (1..16) or seed range [0, 2^32]\n");
        return 2;
    }

    FILE *f = fopen(argv[2], "r");
    if (!f) { perror(argv[2]); return 2; }
    Target targets[MAX_TARGETS];
    int nt = 0;
    char line[8192];
    while (nt < MAX_TARGETS && fgets(line, sizeof line, f)) {
        char *save = NULL, *tok = strtok_r(line, " \t\r\n", &save);
        if (!tok || tok[0] == '#') continue;
        Target *tg = &targets[nt];
        memset(tg, 0, sizeof *tg);
        snprintf(tg->id, sizeof tg->id, "%s", tok);
        tok = strtok_r(NULL, " \t\r\n", &save);
        if (!tok) { fprintf(stderr, "missing n_vis for %s\n", tg->id); return 2; }
        tg->n_vis = atoi(tok);
        if (tg->n_vis < 64 || tg->n_vis > MAX_NVIS) {
            fprintf(stderr, "n_vis %d out of range [64, %d] for %s\n", tg->n_vis, MAX_NVIS, tg->id);
            return 2;
        }
        tok = strtok_r(NULL, " \t\r\n", &save);
        if (!tok) { fprintf(stderr, "missing mask64 for %s\n", tg->id); return 2; }
        tg->mask64 = strtoull(tok, NULL, 16);
        for (int m = 0; m < tg->n_vis; m++) {
            tok = strtok_r(NULL, " \t\r\n", &save);
            if (!tok) { fprintf(stderr, "truncated residual vector for %s\n", tg->id); return 2; }
            tg->r[m] = (float)strtod(tok, NULL);
        }
        nt++;
    }
    fclose(f);
    if (nt == 0) { fprintf(stderr, "no targets loaded\n"); return 2; }

    int h_nvis[MAX_TARGETS] = {0};
    uint64_t h_mask64[MAX_TARGETS] = {0};
    float h_rvec[MAX_TARGETS][MAX_NVIS];
    memset(h_rvec, 0, sizeof h_rvec);
    for (int t = 0; t < nt; t++) {
        h_nvis[t] = targets[t].n_vis;
        h_mask64[t] = targets[t].mask64;
        memcpy(h_rvec[t], targets[t].r, (size_t)targets[t].n_vis * sizeof(float));
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_n_targets, &nt, sizeof nt));
    CUDA_CHECK(cudaMemcpyToSymbol(c_n_vis, h_nvis, sizeof h_nvis));
    CUDA_CHECK(cudaMemcpyToSymbol(c_mask64, h_mask64, sizeof h_mask64));
    CUDA_CHECK(cudaMemcpyToSymbol(c_rvec, h_rvec, sizeof h_rvec));

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    const int wpb = is_r ? 8 : 6;
    const size_t smem = (size_t)wpb * (is_r ? R_WARP_U32 : NP_WARP_U32) * sizeof(uint32_t);
    int per_sm = 0;
    if (is_r) {
        CUDA_CHECK(cudaFuncSetAttribute(scan_r_seasonal_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, scan_r_seasonal_kernel<8>, 8 * 32, smem));
    } else {
        CUDA_CHECK(cudaFuncSetAttribute(scan_np_seasonal_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, scan_np_seasonal_kernel<6>, 6 * 32, smem));
    }
    if (per_sm < 1) { fprintf(stderr, "kernel does not fit on GPU (smem=%zu)\n", smem); return 3; }
    const int grid = prop.multiProcessorCount * per_sm;
    const int64_t n_seeds = seed_hi - seed_lo;
    fprintf(stderr, "seasonal_corr_cuda: mode=%s targets=%d blocks=%d seeds=%" PRId64 " gpu=%s grid=%d wpb=%d per_sm=%d smem=%zu\n",
            argv[1], nt, blocks, n_seeds, prop.name, grid, wpb, per_sm, smem);

    Hit *d_hits, *h_hits = (Hit *)malloc(HIT_CAP * sizeof(Hit));
    unsigned int *d_n_hits;
    unsigned long long *d_n_pre;
    CUDA_CHECK(cudaMalloc(&d_hits, HIT_CAP * sizeof(Hit)));
    CUDA_CHECK(cudaMalloc(&d_n_hits, sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&d_n_pre, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_n_pre, 0, sizeof(unsigned long long)));

    Params P;
    memset(&P, 0, sizeof P);
    P.n_words = MT_N * blocks;
    P.hits = d_hits;
    P.n_hits = d_n_hits;
    P.n_pre = d_n_pre;

    uint64_t total_hits = 0;
    const double t0 = now_sec();
    double last_report = t0;
    for (int64_t done = 0; done < n_seeds; done += CHUNK_SEEDS) {
        const int64_t n = n_seeds - done < CHUNK_SEEDS ? n_seeds - done : CHUNK_SEEDS;
        P.seed_lo = (uint64_t)(seed_lo + done);
        P.n_seeds = n;
        CUDA_CHECK(cudaMemset(d_n_hits, 0, sizeof(unsigned int)));
        if (is_r) scan_r_seasonal_kernel<8><<<grid, 8 * 32, smem>>>(P);
        else      scan_np_seasonal_kernel<6><<<grid, 6 * 32, smem>>>(P);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned int nh = 0;
        CUDA_CHECK(cudaMemcpy(&nh, d_n_hits, sizeof nh, cudaMemcpyDeviceToHost));
        if (nh > HIT_CAP) nh = HIT_CAP;
        if (nh) CUDA_CHECK(cudaMemcpy(h_hits, d_hits, nh * sizeof(Hit), cudaMemcpyDeviceToHost));
        for (unsigned int h = 0; h < nh; h++) {
            const Hit *g = &h_hits[h];
            printf("HIT %s mode=%s seed=%" PRIu32 " set.seed=%" PRId32 " word_offset=%d draw_pos=%d cached_second=%u res=%u ham=%u corr=%.5f\n",
                   targets[g->target_idx].id, argv[1], g->seed, (int32_t)g->seed,
                   g->word_offset, g->draw_pos, (unsigned)g->cached_second, (unsigned)g->res,
                   (unsigned)g->ham, g->corr);
        }
        fflush(stdout);
        total_hits += nh;
        const double t = now_sec();
        if (t - last_report > 30.0 || done + n == n_seeds) {
            fprintf(stderr, "progress seeds=%" PRId64 "/%" PRId64 " hits=%" PRIu64 " elapsed=%.1f rate=%.0f/s\n",
                    done + n, n_seeds, total_hits, t - t0, (double)(done + n) / (t - t0));
            last_report = t;
        }
    }
    unsigned long long n_pre = 0;
    CUDA_CHECK(cudaMemcpy(&n_pre, d_n_pre, sizeof n_pre, cudaMemcpyDeviceToHost));
    const double dt = now_sec() - t0;
    printf("DONE mode=%s hits=%" PRIu64 " pre_pass=%llu seeds=%" PRId64 " blocks=%d seconds=%.1f\n",
           argv[1], total_hits, n_pre, n_seeds, blocks, dt);
    free(h_hits);
    return 0;
}
