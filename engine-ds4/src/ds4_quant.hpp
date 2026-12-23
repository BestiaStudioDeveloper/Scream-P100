// ds4_quant.hpp (22 Dec 2026): the host side of engine-ds4's weight formats (DeepSeek V4 Flash, Unsloth's UD-Q2_K_XL).
//
// Dense matrices live on the cards as Q8_0 in two arrays (q int8 [rows][cols], s f16 [rows][cols / 32]): the file's Q8_0 ones as they
// are, its Q4_K / Q5_K / Q6_K ones requantized (their own step is 4 to 16 times coarser than the one added).
//
// Experts stay in the file's formats (IQ2_XS, IQ3_XXS, MXFP4), a half a card: the card's 1024 of the 2048 hidden units, so gate and up
// by rows and down by columns. Inside a half every matrix's fields lie apart, so each load is aligned (the same bytes in total):
//   IQ2_XS   codes [rows][sb][32 u16] | scales [rows][sb][8 B] | d [rows][sb] f16
//   IQ3_XXS  codes [rows][sb][64 B] | scale and signs [rows][sb][8 u32] | d [rows][sb] f16
//   MXFP4    nibbles [rows][8 sb][16 B] | exponents [rows][8 sb]
// with sb = columns / 256.
#pragma once
#include "ds4_tables.h"
#include "gguf_min.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ds4 {
using q4e::GTensor;

inline float h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        const float f = (float) m * 0x1p-24f;
        std::memcpy(&u, &f, 4);
        u |= s;
    } else
        u = e == 31 ? s | 0x7f800000u | (m << 13) : s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f2h(float f) {   // round to nearest, ties to even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x47800000u) return (uint16_t) (s | (a > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (a < 0x33000001u) return (uint16_t) s;
    const int e = (int) (a >> 23);
    uint32_t m = (a & 0x7fffffu) | 0x800000u;
    int sh = 13;
    uint32_t base = 0;
    if (e < 113) sh += 113 - e; else base = (uint32_t) (e - 113) << 10;
    uint32_t r = m >> sh;
    const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (r & 1))) ++r;
    return (uint16_t) (s | (base + r));
}
inline float bf2f(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void scale_min_k4(int j, const uint8_t* s, uint8_t& d, uint8_t& m) {
    if (j < 4) d = s[j] & 63, m = s[j + 4] & 63;
    else d = (uint8_t) ((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4)), m = (uint8_t) ((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
}
// n values (whole blocks) of a tensor row in ggml's own values
inline void dequant(uint32_t type, const uint8_t* p, float* y, int64_t n) {
    uint16_t h;
    auto half_at = [&](const uint8_t* a) { std::memcpy(&h, a, 2); return h2f(h); };
    switch (type) {
        case q4e::G_F32: std::memcpy(y, p, (size_t) n * 4); return;
        case q4e::G_BF16:
            for (int64_t i = 0; i < n; ++i) std::memcpy(&h, p + 2 * i, 2), y[i] = bf2f(h);
            return;
        case q4e::G_F16:
            for (int64_t i = 0; i < n; ++i) y[i] = half_at(p + 2 * i);
            return;
        case q4e::G_Q8_0:
            for (int64_t b = 0; b < n / 32; ++b, p += 34, y += 32) {
                const float d = half_at(p);
                for (int i = 0; i < 32; ++i) y[i] = d * (float) (int8_t) p[2 + i];
            }
            return;
        case q4e::G_Q4_K:
            for (int64_t b = 0; b < n / 256; ++b, p += 144) {
                const float d = half_at(p), mn = half_at(p + 2);
                const uint8_t* q = p + 16;
                for (int j = 0; j < 8; j += 2, q += 32) {
                    uint8_t s0, m0, s1, m1;
                    scale_min_k4(j, p + 4, s0, m0), scale_min_k4(j + 1, p + 4, s1, m1);
                    const float d0 = d * s0, o0 = mn * m0, d1 = d * s1, o1 = mn * m1;
                    for (int l = 0; l < 32; ++l) *y++ = d0 * (float) (q[l] & 15) - o0;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (float) (q[l] >> 4) - o1;
                }
            }
            return;
        case q4e::G_Q5_K:
            for (int64_t b = 0; b < n / 256; ++b, p += 176) {
                const float d = half_at(p), mn = half_at(p + 2);
                const uint8_t *qh = p + 16, *q = p + 48;
                for (int j = 0; j < 8; j += 2, q += 32) {
                    uint8_t s0, m0, s1, m1;
                    scale_min_k4(j, p + 4, s0, m0), scale_min_k4(j + 1, p + 4, s1, m1);
                    const float d0 = d * s0, o0 = mn * m0, d1 = d * s1, o1 = mn * m1;
                    for (int l = 0; l < 32; ++l) *y++ = d0 * (float) ((q[l] & 15) + ((qh[l] >> j) & 1 ? 16 : 0)) - o0;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (float) ((q[l] >> 4) + ((qh[l] >> (j + 1)) & 1 ? 16 : 0)) - o1;
                }
            }
            return;
        case q4e::G_Q6_K:
            for (int64_t b = 0; b < n / 256; ++b, p += 210) {
                const float d = half_at(p + 208);
                const uint8_t *ql = p, *qh = p + 128;
                const int8_t* sc = (const int8_t*) p + 192;
                for (int k = 0; k < 2; ++k, y += 128, ql += 64, qh += 32, sc += 8)
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        y[l] = d * sc[is] * (float) (((ql[l] & 15) | ((qh[l] & 3) << 4)) - 32);
                        y[l + 32] = d * sc[is + 2] * (float) (((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32);
                        y[l + 64] = d * sc[is + 4] * (float) (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                        y[l + 96] = d * sc[is + 6] * (float) (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    }
            }
            return;
    }
    throw std::runtime_error("ds4: no dequantizer for tensor type " + std::to_string(type));
}
// 32 floats -> a Q8_0 block, as ggml's reference quantizer
inline void q8_block(const float* x, int8_t* q, uint16_t* s) {
    float a = 0;
    for (int i = 0; i < 32; ++i) a = std::max(a, std::fabs(x[i]));
    const float d = a / 127.f, id = d ? 1.f / d : 0.f;
    *s = f2h(d);
    for (int i = 0; i < 32; ++i) q[i] = (int8_t) std::lround(x[i] * id);
}

// ------------------------------------------------------------------ expert halves
struct MatFmt {   // one matrix of a half: rows x cols (cols = 256 sb) of a type, its three fields' places
    uint32_t type = 0;
    int rows = 0, sb = 0;
    size_t code = 0, aux = 0, d = 0, end = 0;   // byte offsets in the half
    static size_t code_b(uint32_t t) { return t == q4e::G_MXFP4 ? 128 : 64; }
    static size_t aux_b(uint32_t t) { return t == q4e::G_IQ3_XXS ? 32 : 8; }
    static size_t d_b(uint32_t t) { return t == q4e::G_MXFP4 ? 0 : 2; }
    void place(uint32_t t, int r, int cols, size_t at) {
        if (t != q4e::G_IQ2_XS && t != q4e::G_IQ3_XXS && t != q4e::G_MXFP4)
            throw std::runtime_error("ds4: expert tensors of type " + std::to_string(t) + " are not supported");
        type = t, rows = r, sb = cols / 256;
        const size_t n = (size_t) r * sb;
        code = at, aux = code + n * code_b(t), d = aux + n * aux_b(t), end = d + n * d_b(t);
    }
};
struct HalfFmt {
    MatFmt gate, up, down;
    size_t bytes = 0;
};
// rows [r0, r0 + f.rows) x columns [c0, c0 + 256 f.sb) of an expert's matrix (src: its first row, src_cols wide) into a half
inline void pack_mat(const MatFmt& f, const uint8_t* src, int src_cols, int r0, int c0, uint8_t* half) {
    const size_t bb = f.type == q4e::G_IQ2_XS ? 74 : f.type == q4e::G_IQ3_XXS ? 98 : 136;   // a superblock's bytes in the file
    const size_t row_b = (size_t) (src_cols / 256) * bb;
    for (int r = 0; r < f.rows; ++r)
        for (int b = 0; b < f.sb; ++b) {
            const uint8_t* s = src + (size_t) (r0 + r) * row_b + (size_t) (c0 / 256 + b) * bb;
            const size_t k = (size_t) r * f.sb + b;
            if (f.type == q4e::G_MXFP4) {   // 8 blocks of (exponent, 16 bytes)
                for (int j = 0; j < 8; ++j) half[f.aux + k * 8 + j] = s[17 * j], std::memcpy(half + f.code + k * 128 + 16 * j, s + 17 * j + 1, 16);
            } else {
                std::memcpy(half + f.d + k * 2, s, 2);
                std::memcpy(half + f.code + k * 64, s + 2, 64);
                std::memcpy(half + f.aux + k * MatFmt::aux_b(f.type), s + 66, MatFmt::aux_b(f.type));
            }
        }
}
// a packed row as floats (tests and the CPU path's check): cols = 256 sb values
inline void unpack_row(const MatFmt& f, const uint8_t* half, int r, float* y) {
    for (int b = 0; b < f.sb; ++b, y += 256) {
        const size_t k = (size_t) r * f.sb + b;
        const uint8_t *code = half + f.code + k * MatFmt::code_b(f.type), *aux = half + f.aux + k * MatFmt::aux_b(f.type);
        if (f.type == q4e::G_MXFP4) {
            static const int v[8] = {0, 1, 2, 3, 4, 6, 8, 12};
            for (int j = 0; j < 8; ++j) {
                const float d = std::ldexp(1.f, (int) aux[j] - 128);
                for (int i = 0; i < 16; ++i) {
                    const uint8_t q = code[16 * j + i];
                    y[32 * j + i] = d * (float) (q & 8 ? -v[q & 7] : v[q & 7]);
                    y[32 * j + i + 16] = d * (float) (q & 128 ? -v[(q >> 4) & 7] : v[(q >> 4) & 7]);
                }
            }
            continue;
        }
        uint16_t h;
        std::memcpy(&h, half + f.d + k * 2, 2);
        const float d = h2f(h);
        for (int g = 0; g < 32; ++g) {   // 8 values
            uint64_t mag;
            uint32_t s7;
            float sc;
            if (f.type == q4e::G_IQ2_XS) {
                uint16_t c;
                std::memcpy(&c, code + 2 * g, 2);
                mag = iq2xs_grid[c & 511], s7 = c >> 9;
                sc = d * (0.5f + (float) ((aux[g / 4] >> (g & 2 ? 4 : 0)) & 15)) * 0.25f;
            } else {
                uint32_t w;
                std::memcpy(&w, aux + 4 * (g / 4), 4);
                mag = (uint64_t) iq3xxs_grid[code[2 * g]] | (uint64_t) iq3xxs_grid[code[2 * g + 1]] << 32;
                s7 = (w >> (7 * (g & 3))) & 127;
                sc = d * (0.5f + (float) (w >> 28)) * 0.5f;
            }
            const uint32_t s8 = s7 | (uint32_t) (__builtin_popcount(s7) & 1) << 7;   // the 8th sign makes the count even
            for (int i = 0; i < 8; ++i) y[8 * g + i] = sc * (float) ((mag >> (8 * i)) & 255) * ((s8 >> i) & 1 ? -1.f : 1.f);
        }
    }
}

}  // namespace ds4
