// ds4_pf.cuh (22 Dec 2026): the kernels that only a chunk of a prompt uses (T tokens at once, hundreds to thousands). Its dense products
// and its experts run in FP16 pairs, twice a P100's FP32 rate, with their sums taken to FP32 every 256 columns: a block takes up to 32
// tokens (of one expert) x 256 rows. DS4_PF_HALF=0: the dense ones as cuBLAS Sgemm over weights widened on the fly. The rest of a chunk (hyper-
// connections, attention, compressors, indexer, router) are ds4_kern.cuh's kernels with a bigger grid.
#pragma once
#include "ds4_kern.cuh"

namespace ds4 {

// ------------------------------------------------------------------ dense matrices, widened
__global__ void k_q8_wide(const int8_t* __restrict__ q, const uint16_t* __restrict__ s, size_t n, float* __restrict__ out) {   // a thread 4 weights
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n / 4; i += (size_t) gridDim.x * blockDim.x) {
        const uint32_t v = __ldg((const unsigned*) q + i) ^ 0x80808080u;
        const float d = h16(s + i / 8), e = d * 0.00390625f, f = d * -32896.f;
        *(float4*) (out + 4 * i) = make_float4(q8w(v, 0, e, f), q8w(v, 1, e, f), q8w(v, 2, e, f), q8w(v, 3, e, f));
    }
}
__global__ void k_bf16_wide(const uint16_t* __restrict__ w, size_t n, float* __restrict__ out) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        out[i] = __uint_as_float((uint32_t) w[i] << 16);
}
// T rows of cols floats (row stride ldx) as f16 rows of cols, a row divided by a power of two so that its largest value is in [0.5, 1)
// (xs[t]: that power); cols a multiple of 1024. SW: columns 4i, 4i + 2 and 4i + 1, 4i + 3 side by side, as k_gemm_half pairs them
template <int SW>
__global__ void __launch_bounds__(256) k_rows_half(const float* __restrict__ x, int ldx, int cols, __half* __restrict__ out, float* __restrict__ xs) {
    __shared__ float red[8];
    const float4* r = (const float4*) (x + (size_t) blockIdx.x * ldx);
    uint2* o = (uint2*) (out + (size_t) blockIdx.x * cols);
    float mx = 0.f;
    for (int i = threadIdx.x; i < cols / 4; i += 256) {
        const float4 v = r[i];
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    mx = bmax<8>(mx, red);
    int e = (int) ((__float_as_uint(mx) >> 23) & 255) - 126;
    e = max(-100, min(100, e));
    const float inv = __uint_as_float((uint32_t) (127 - e) << 23);
    for (int i = threadIdx.x; i < cols / 4; i += 256) {
        const float4 v = r[i];
        uint2 u;
        *(__half2*) &u.x = __floats2half2_rn(v.x * inv, (SW ? v.z : v.y) * inv), *(__half2*) &u.y = __floats2half2_rn((SW ? v.y : v.z) * inv, v.w * inv);
        o[i] = u;
    }
    if (threadIdx.x == 0) xs[blockIdx.x] = __uint_as_float((uint32_t) (127 + e) << 23);
}
// The tiled products of a chunk. A block: TP tokens (8 a warp, NT = 4 TP threads) x 128 rows (4 a lane), 32 columns a step: the weights
// and x of a step go through shared memory as f16 pairs, the sums to f32 every 256 columns (cuBLAS's Hgemm keeps them in f16: ten times
// the error on this model's 4096-wide rows). What counts on a P100 (bench/mb_tile.cu): few enough registers for two blocks an SM (8 rows
// a lane and their sums leave room for one, which stands still at every barrier and load: 7.1 against 11.3 TFLOPS), the next step's
// global loads issued before this step's products, the decode spread over all threads.
// fetch(s): this thread's global loads of step s; store(s): into ws[pair][row], xw[pair][token]
constexpr int TR = 128;
template <int TP, class F, class S>
__device__ __forceinline__ void tile_run(int ns, bool act, const uint32_t (&ws)[16][TR + 4], const uint32_t (&xw)[16][TP + 4], F&& fetch, S&& store,
                                         float (&sum)[8][4]) {
    const int pg = threadIdx.x >> 5, rc = (threadIdx.x & 31) * 4;
    __half2 acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = as_h2(0u), sum[i][j] = 0.f;
    fetch(0);
    for (int s = 0; s < ns; ++s) {
        __syncthreads();
        store(s);
        __syncthreads();
        if (s + 1 < ns) fetch(s + 1);
        if (!act) continue;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint4 a0 = *(const uint4*) &xw[kk][pg * 8], a1 = *(const uint4*) &xw[kk][pg * 8 + 4], v = *(const uint4*) &ws[kk][rc];
            const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, b[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __hfma2(as_h2(a[i]), as_h2(b[j]), acc[i][j]);
        }
        if ((s & 7) == 7)
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) sum[i][j] += h2sum(acc[i][j]), acc[i][j] = as_h2(0u);
    }
}
// Y[t][r] = xs[t] * W[r] . X[t] (+ Y[t][r] if acc): a Q8_0 matrix times a chunk's f16 rows (k_rows_half<1>). grid (T / 64, rows / 128, G):
// G matrices of nrows rows one behind the other, token t's rows for them at X[t * G + g]. A P100 converts f32 to f16 at a quarter of its
// rate, so a weight becomes f16 by its bits: 0x6400 | (q + 128) is 1152 + q, and (that - 1152) * scale is rounded once, as the f32
// product was
constexpr int GP = 64;
constexpr float GSC = 32.f;   // weights are held times this in f16
__global__ void __launch_bounds__(256) k_gemm_half(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows,
                                                   const __half* __restrict__ X, const float* __restrict__ xs, int T, float* __restrict__ Y, int ldy, int acc) {
    __shared__ __align__(16) uint32_t ws[16][TR + 4];
    __shared__ __align__(16) uint32_t xw[16][GP + 4];
    const int tt = blockIdx.x * GP, g = blockIdx.z, G = gridDim.z, tid = threadIdx.x, r = tid & 127, h = tid >> 7, xp = tid >> 2, xk = tid & 3;
    const int pg = tid >> 5, rc = (tid & 31) * 4, row = g * nrows + blockIdx.y * TR + r, ns = ncols >> 5;
    const uint4* xr = tt + xp < T ? (const uint4*) (X + ((size_t) (tt + xp) * G + g) * ncols) + xk : nullptr;   // 8 of a step's 32 values a thread
    const uint4* p = (const uint4*) (Q + (size_t) row * ncols) + h;                                             // and 16 of a row's 32 weights
    const uint16_t* sc = S + (size_t) row * ns;
    const __half2 off = as_h2(0xe480e480u);   // -1152
    uint4 q, x = make_uint4(0, 0, 0, 0);
    float d;
    float sum[8][4];
    const bool act = tt + pg * 8 < T;
    tile_run<GP>(ns, act, ws, xw,
        [&](int s) {
            q = __ldg(p + 2 * s), d = h16(sc + s);
            if (xr) x = __ldg(xr + 4 * s);
        },
        [&](int) {
            const __half2 e = __float2half2_rn(d * GSC);
            const uint32_t v[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ws[8 * h + 2 * j][r] = as_u32(__hmul2(__hadd2(as_h2((v[j] & 0x00ff00ffu) ^ 0x64806480u), off), e));
                ws[8 * h + 2 * j + 1][r] = as_u32(__hmul2(__hadd2(as_h2(((v[j] >> 8) & 0x00ff00ffu) ^ 0x64806480u), off), e));
            }
            uint32_t* o = &xw[4 * xk][xp];
            o[0] = x.x, o[GP + 4] = x.y, o[2 * (GP + 4)] = x.z, o[3 * (GP + 4)] = x.w;
        }, sum);
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = tt + pg * 8 + i;
        if (t >= T) break;
        const float f = xs[t * G + g] * (1.f / GSC);
        float4* o = (float4*) (Y + (size_t) t * ldy + g * nrows + blockIdx.y * TR + rc);
        float4 v = make_float4(sum[i][0] * f, sum[i][1] * f, sum[i][2] * f, sum[i][3] * f);
        if (acc) {
            const float4 w = *o;
            v.x += w.x, v.y += w.y, v.z += w.z, v.w += w.w;
        }
        *o = v;
    }
}
// rows p0 .. p0 + n - 1 of w 4-byte words from one place to another
__global__ void k_cp_rows(const unsigned* __restrict__ src, Ring rs, unsigned* __restrict__ dst, Ring rd, int p0, int w) {
    const int p = p0 + blockIdx.x;
    for (int i = threadIdx.x; i < w; i += blockDim.x) dst[rd(p) * w + i] = src[rs(p) * w + i];
}

// ------------------------------------------------------------------ a chunk's experts. A group of experts at a time; its picks are numbered
// 0 .. n - 1 in the order (expert, token): rows[i] = t * TK + k. A tile: up to MP (64, or 32 for an expert's last few) of them of one expert
struct MoeTile { int u, o0, n, pad; };   // u: the expert's place in base[]
constexpr int MPL = 64, MPS = 32;
constexpr float WSC = 64.f;              // weights are held times this in f16
// DOWN 0: gate (blockIdx.z 0) gv[i] = silu(min(g, 10)) and up (1) uv[i] = clamp(u) * HSC, f16, one launch for both; 1: out[i] = weight *
// down . (gv[i] * uv[i]), f32
template <int TY, int DOWN, int MP>
__global__ void __launch_bounds__(4 * MP) k_moe(const MoeTile* __restrict__ tiles, int t0, const uint8_t* const* __restrict__ base,
                                                const int* __restrict__ rows, ExpMat M0, ExpMat M1, ExpTab X, const __half* __restrict__ xin,
                                                const float* __restrict__ fac, __half* __restrict__ gv, __half* __restrict__ uv, float* __restrict__ out) {
    constexpr int KC = DOWN ? FEC : N, NS = KC / 32, NOUT = DOWN ? N : FEC, NT = 4 * MP, HT = 256 / NT;   // HT: half units of 16 weights a thread
    const bool up = blockIdx.z;
    const ExpMat M = up ? M1 : M0;
    __shared__ __align__(16) uint32_t ws[16][TR + 4];
    __shared__ __align__(16) uint32_t xw[16][MP + 4];
    __shared__ uint4 cb[TabW<TY>::CB];
    tab_load<TY>(X, cb, nullptr);
    const MoeTile tl = tiles[t0 + blockIdx.x];
    const uint8_t* half = base[tl.u];
    const int n0 = blockIdx.y * TR, tid = threadIdx.x, pg = tid >> 5, rc = (tid & 31) * 4;   // picks pg * 8 .. + 7, rows rc .. + 3
    const int xp = tid >> 2, xk = tid & 3;   // this thread's x: pick xp, 8 of a unit's 32 values
    const uint2 *xr = nullptr, *xu = nullptr;
    if (xp < tl.n) {
        const int i = tl.o0 + xp;
        if (DOWN) xr = (const uint2*) (gv + (size_t) i * KC), xu = (const uint2*) (uv + (size_t) i * KC);
        else xr = (const uint2*) (xin + (size_t) (rows[i] / TK) * KC);
    }
    const size_t row = (size_t) (n0 + (tid & 127)) * M.sb;
    uint2 q[HT], ax;
    float dd = 1.f;
    uint4 x0 = make_uint4(0, 0, 0, 0), x1 = x0;
    float sum[8][4];
    const bool act = pg * 8 < tl.n;
    tile_run<MP>(NS, act, ws, xw,
        [&](int s) {
            const size_t k = row + (s >> 3);
            const int j = s & 7;
#pragma unroll
            for (int v = 0; v < HT; ++v) {
                const int h = (tid >> 7) + v;
                if (TY == TY_MXFP4) q[v] = __ldg((const uint2*) (half + M.code + k * 128) + 2 * j + h);
                else q[v].x = __ldg((const uint32_t*) (half + M.code + k * 64) + 2 * j + h);
            }
            if (TY == TY_IQ3XXS) ax.x = __ldg((const uint32_t*) (half + M.aux + k * 32) + j);
            if (j == 0) {
                if (TY != TY_IQ3XXS) ax = __ldg((const uint2*) (half + M.aux) + k);
                if (TY != TY_MXFP4) dd = h16((const uint16_t*) (half + M.d) + k);
            }
            if (!xr) return;
            if (TY == TY_MXFP4) *(uint2*) &x0.x = __ldg(xr + 8 * s + xk), *(uint2*) &x0.z = __ldg(xr + 8 * s + 4 + xk);   // values 4 xk .. + 3, and 16 further
            else x0 = __ldg((const uint4*) (xr + 8 * s) + xk);                                                            // values 8 xk .. + 7
            if (DOWN) {
                if (TY == TY_MXFP4) *(uint2*) &x1.x = __ldg(xu + 8 * s + xk), *(uint2*) &x1.z = __ldg(xu + 8 * s + 4 + xk);
                else x1 = __ldg((const uint4*) (xu + 8 * s) + xk);
            }
        },
        [&](int s) {
            const int j = s & 7;
            const uint32_t a = TY == TY_IQ3XXS ? ax.x : ((j < 4 ? ax.x : ax.y) >> (8 * (j & 3))) & 255;
#pragma unroll
            for (int v = 0; v < HT; ++v) {
                const int h = (tid >> 7) + v;
                uint32_t w[8];
                const float sc = half_unit<TY>(cb, q[v], a, dd, h, w);
                const __half2 f = __float2half2_rn(sc * WSC);
#pragma unroll
                for (int i = 0; i < 8; ++i) ws[8 * h + i][tid & 127] = as_u32(__hmul2(as_h2(w[i]), f));
            }
            uint4 x = x0;
            if (DOWN) {
                x.x = as_u32(__hmul2(as_h2(x0.x), as_h2(x1.x))), x.y = as_u32(__hmul2(as_h2(x0.y), as_h2(x1.y)));
                x.z = as_u32(__hmul2(as_h2(x0.z), as_h2(x1.z))), x.w = as_u32(__hmul2(as_h2(x0.w), as_h2(x1.w)));
            }
            uint32_t* o = &xw[4 * xk][xp];
            constexpr int ST = MP + 4;
            if (TY == TY_MXFP4) {
                o[0] = (x.x & 0xffffu) | (x.z << 16), o[ST] = (x.x >> 16) | (x.z & 0xffff0000u);
                o[2 * ST] = (x.y & 0xffffu) | (x.w << 16), o[3 * ST] = (x.y >> 16) | (x.w & 0xffff0000u);
            } else
                o[0] = x.x, o[ST] = x.y, o[2 * ST] = x.z, o[3 * ST] = x.w;
        }, sum);
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int p = pg * 8 + i;
        if (p >= tl.n) break;
        const size_t o = (size_t) (tl.o0 + p) * NOUT + n0 + rc;
        const int pick = rows[tl.o0 + p];
        const float f = DOWN ? fac[pick] * (1.f / (HSC * WSC)) : fac[pick / TK] * (1.f / WSC);
        if (DOWN) *(float4*) (out + o) = make_float4(sum[i][0] * f, sum[i][1] * f, sum[i][2] * f, sum[i][3] * f);
        else {
            __half2 r[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float a = sum[i][2 * j] * f, b = sum[i][2 * j + 1] * f;
                if (up) a = fminf(fmaxf(a, -SWLIM), SWLIM) * HSC, b = fminf(fmaxf(b, -SWLIM), SWLIM) * HSC;
                else a = silu(fminf(a, SWLIM)), b = silu(fminf(b, SWLIM));
                r[j] = __floats2half2_rn(a, b);
            }
            *(uint2*) ((up ? uv : gv) + o) = make_uint2(as_u32(r[0]), as_u32(r[1]));
        }
    }
}
// part[t] += the group's outputs of token t, in the order of its picks: a block of 256 a token
struct SumRow { int t, n, pos[TK]; };
__global__ void __launch_bounds__(256) k_moe_sum(const SumRow* __restrict__ r, const float* __restrict__ y, float* __restrict__ part) {
    const SumRow R = r[blockIdx.x];
    float4* o = (float4*) (part + (size_t) R.t * N);
    for (int i = threadIdx.x; i < N / 4; i += 256) {
        float4 s = o[i];
        for (int k = 0; k < R.n; ++k) {
            const float4 v = __ldg((const float4*) (y + (size_t) R.pos[k] * N) + i);
            s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
        }
        o[i] = s;
    }
}

// the join of k_rows_half's rows: both cards add the same two rounded parts, x0[t] * p0[t] + x1[t] * p1[t] (out: [T][N])
__global__ void k_add_half(const __half* __restrict__ p0, const float* __restrict__ x0, const __half* __restrict__ p1, const float* __restrict__ x1,
                           float* __restrict__ o0, float* __restrict__ o1) {
    const int t = blockIdx.x;
    const float f0 = x0[t], f1 = x1[t];
    for (int i = threadIdx.x; i < N / 4; i += blockDim.x) {
        const uint2 a = __ldg((const uint2*) (p0 + (size_t) t * N) + i), b = __ldg((const uint2*) (p1 + (size_t) t * N) + i);
        const float2 a0 = __half22float2(as_h2(a.x)), a1 = __half22float2(as_h2(a.y)), b0 = __half22float2(as_h2(b.x)), b1 = __half22float2(as_h2(b.y));
        ((float4*) (o0 + (size_t) t * N))[i] = make_float4(a0.x * f0, a0.y * f0, a1.x * f0, a1.y * f0);
        ((float4*) (o1 + (size_t) t * N))[i] = make_float4(b0.x * f1, b0.y * f1, b1.x * f1, b1.y * f1);
    }
}

// y += the CPU's sums, read from mapped host memory. A block: 1024 values
__global__ void __launch_bounds__(256) k_add_host(const float* h, float* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * 1024 + 4 * threadIdx.x;
    if (i >= n) return;
    const float4 a = *(const float4*) (h + i), b = *(const float4*) (y + i);
    *(float4*) (y + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
}  // namespace ds4
