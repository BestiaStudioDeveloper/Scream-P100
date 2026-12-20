// engine-mg (20 Dec 2026): Meta's Muse Glimmer 1.5 30B (dense, Q4_K) on two Tesla P100 16 GB, written from scratch.
// The model's math follows llama.cpp's src/models/muse-glimmer.cpp (b8cf501a3), written from its description:
//   x = rms(embd) (no weight); a layer: xa = rms(x) attn_norm; q, k, v, g = Wq, Wk, Wv, Wg . xa; q, k = rms per head (q_norm, k_norm);
//   RoPE (llama.cpp's NORM: pairs 2i, 2i + 1, base 500000) on the sliding-window layers only (pattern from the GGUF: window 2048,
//   the 13 others global and without RoPE); attention (GQA 32 / 2, scale 1/sqrt(128)); o *= sigmoid(g); y = Wo . o;
//   x += rms(y, 1e-8) post_attention_norm; xf = rms(x) ffn_norm; h = silu(Wgate . xf) * (Wup . xf); y = Wdown . h;
//   x += rms(y, 1e-8) post_ffw_norm; logits = 20 tanh((Wout . rms(x) output_norm) * 0.196 / 20).
// Both cards on every layer: card c has query heads 16c .. 16c + 15 and KV head c (one GQA group each), the gate rows of its heads,
// the input columns of Wo of its heads, half of the FFN's hidden width, half of the vocabulary. The partials of Wo and Wdown meet
// in 8-byte words (a count and the float) written card to card over P2P, as engine-m5n's; both cards add card 0's and card 1's
// in the same order, so both keep the same hidden state bit for bit.
// Phase 1: correctness first (tools/compare.py against llama.cpp's ref_dump).
#include "gguf_min.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <functional>
#include <thread>
#include <vector>

#include "mg_pf.cuh"
#include "q4e_serve.hpp"
#include "mg_power.hpp"

namespace mg {

// ------------------------------------------------------------------ host
static float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s << 31;
        else {
            int ee = -1;
            uint32_t mm = m;
            do ++ee, mm <<= 1; while (!(mm & 1024));
            f = (s << 31) | ((uint32_t) (127 - 15 - ee) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) f = (s << 31) | 0x7f800000u | (m << 13);
    else f = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}
// one Q4_K row (nb blocks) to floats, as ggml's dequantize_row_q4_K
static void deq_q4k_row(const uint8_t* row, int nb, float* y) {
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * QB;
        uint16_t dh, mh;
        std::memcpy(&dh, blk, 2), std::memcpy(&mh, blk + 2, 2);
        const float d = h2f(dh), dm = h2f(mh);
        const uint8_t* sc = blk + 4;
        const uint8_t* q = blk + 16;
        for (int j = 0; j < 4; ++j) {
            int s1, m1, s2, m2;
            auto smk = [&](int jj, int& dd, int& mm) {
                if (jj < 4) dd = sc[jj] & 63, mm = sc[jj + 4] & 63;
                else dd = (sc[jj + 4] & 0xF) | ((sc[jj - 4] >> 6) << 4), mm = (sc[jj + 4] >> 4) | ((sc[jj] >> 6) << 4);
            };
            smk(2 * j, s1, m1), smk(2 * j + 1, s2, m2);
            const float d1 = d * s1, mm1 = dm * m1, d2 = d * s2, mm2 = dm * m2;
            for (int l = 0; l < 32; ++l) y[b * QK + 64 * j + l] = d1 * (q[32 * j + l] & 0xF) - mm1;
            for (int l = 0; l < 32; ++l) y[b * QK + 64 * j + 32 + l] = d2 * (q[32 * j + l] >> 4) - mm2;
        }
    }
}

struct Mat {   // Q4_K rows on a card
    uint8_t* d = nullptr;
    int rows = 0, nb = 0;
};
struct Layer {
    Mat qkvg, o, gu, fd;   // the card's rows of Wq | Wk | Wv | Wgate (4352), Wo's columns, its rows of ffn gate | up (19968), Wdown's columns
    float *an, *fn, *pa, *pf, *qn, *kn;   // attn_norm, ffn_norm, post_attention_norm, post_ffw_norm, q_norm, k_norm
    __half *K = nullptr, *V = nullptr;    // the card's KV head, [cap][128] (row pos % cap)
    int cap = 0;
    bool swa = true;
};
constexpr int QKVG = 2 * QC + 2 * HD;   // a token's q | k | v | gate on a card
struct Card {
    int c = 0;
    cudaStream_t st{};
    std::vector<Layer> L;
    Mat out;
    float* onorm = nullptr;
    // a chunk's rows (TMAX of each): x the residual, xa the normed input (f32; xa16 f16 for the products), qkvg, o (o16), part (the
    // partials of Wo / Wdown), gu (h16: silu(gate) up), apart the attention splits
    float *x, *xa, *qkvg, *o, *part, *gu, *apart, *logits, *am;
    __half *xa16, *o16, *h16;
    Xch X{};
    unsigned jk = 0;   // exchanges so far (both cards alike)
    int* dtok = nullptr;    // on the card: a token's position and first exchange count (graphs)
    int* htok = nullptr;    // page-locked: the same, copied to dtok at the start of every token
    cudaGraphExec_t g1 = nullptr;   // one token, captured at the first
    float* dinbox = nullptr;        // reading's exchange: the other card's partials, XSLOTS x the largest chunk x N (f32)
    cudaEvent_t evx[XSLOTS] = {};   // this card's copy of exchange k done (slot k % XSLOTS)
    cudaStream_t st2{};             // reading's copies of a split product
    cudaEvent_t evg[4] = {};        // a split product's part done
    size_t vram = 0;
};
struct Model {
    q4e::GgufMin g;
    int ctx = 8192, tmax = 512;
    float rope_base = 500000.f, logit_scale = 0.196f, softcap = 20.f;
    int swa_window = 2048;
    Card cards[NC];
    const uint8_t* embd = nullptr;   // token_embd rows in the mapping
    explicit Model(const std::string& p) : g(p) {}
    size_t apart_floats() const { return (size_t) (tmax + 256) * QHC * APART; }
};

static void* dalloc(Card& K, size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n));
    K.vram += n;
    return p;
}
static float* falloc(Card& K, size_t n) {
    float* p = (float*) dalloc(K, n * 4);
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
static __half* halloc(Card& K, size_t n) {
    __half* p = (__half*) dalloc(K, n * 2);
    CK(cudaMemset(p, 0, n * 2));
    return p;
}
static float* up_f32(Card& K, const q4e::GTensor& t) {
    if (t.type != q4e::G_F32) throw std::runtime_error("mg: " + t.name + " is not F32");
    float* p = (float*) dalloc(K, t.nbytes);
    CK(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice));
    return p;
}
// rows [r0, r0 + nr) of a Q4_K matrix
static Mat up_rows(Card& K, const q4e::GTensor& t, int64_t r0, int64_t nr) {
    if (t.type != q4e::G_Q4_K) throw std::runtime_error("mg: " + t.name + " is not Q4_K");
    Mat m;
    m.rows = (int) nr, m.nb = (int) (t.ne[0] / QK);
    const size_t rb = (size_t) m.nb * QB;
    m.d = (uint8_t*) dalloc(K, rb * nr);
    CK(cudaMemcpy(m.d, t.data + rb * r0, rb * nr, cudaMemcpyHostToDevice));
    return m;
}
// rows of several Q4_K matrices of the same width, one after another
struct RowPart {
    const q4e::GTensor* t;
    int64_t r0, nr;
};
static Mat up_cat(Card& K, std::initializer_list<RowPart> parts) {
    Mat m;
    const int64_t ne0 = parts.begin()->t->ne[0];
    m.nb = (int) (ne0 / QK);
    const size_t rb = (size_t) m.nb * QB;
    for (auto& p : parts) {
        if (p.t->type != q4e::G_Q4_K || p.t->ne[0] != ne0) throw std::runtime_error("mg: " + p.t->name + " cannot join the others");
        m.rows += (int) p.nr;
    }
    m.d = (uint8_t*) dalloc(K, rb * m.rows);
    size_t off = 0;
    for (auto& p : parts) {
        CK(cudaMemcpy(m.d + off, p.t->data + rb * p.r0, rb * p.nr, cudaMemcpyHostToDevice));
        off += rb * p.nr;
    }
    return m;
}
// every row's blocks [b0, b0 + nbk) of a Q4_K matrix (its input columns 256 b0 ..)
static Mat up_cols(Card& K, const q4e::GTensor& t, int b0, int nbk) {
    if (t.type != q4e::G_Q4_K) throw std::runtime_error("mg: " + t.name + " is not Q4_K");
    Mat m;
    m.rows = (int) t.ne[1], m.nb = nbk;
    const size_t rb = (size_t) (t.ne[0] / QK) * QB, cb = (size_t) nbk * QB;
    std::vector<uint8_t> h(cb * m.rows);
    for (int r = 0; r < m.rows; ++r) std::memcpy(h.data() + cb * r, t.data + rb * r + (size_t) b0 * QB, cb);
    m.d = (uint8_t*) dalloc(K, h.size());
    CK(cudaMemcpy(m.d, h.data(), h.size(), cudaMemcpyHostToDevice));
    return m;
}

static void load_card(Model& M, int c) {
    Card& K = M.cards[c];
    K.c = c;
    CK(cudaSetDevice(c));
    CK(cudaStreamCreateWithFlags(&K.st, cudaStreamNonBlocking));
    auto& g = M.g;
    std::vector<int64_t> pat;
    if (g.has("muse-glimmer.attention.sliding_window_pattern")) pat = g.ia("muse-glimmer.attention.sliding_window_pattern");
    K.L.resize(NL);
    for (int il = 0; il < NL; ++il) {
        Layer& L = K.L[(size_t) il];
        auto t = [&](const char* n) -> const q4e::GTensor& { return g.t("blk." + std::to_string(il) + "." + n); };
        L.qkvg = up_cat(K, {{&t("attn_q.weight"), (int64_t) QC * c, QC}, {&t("attn_k.weight"), (int64_t) HD * c, HD},
                            {&t("attn_v.weight"), (int64_t) HD * c, HD}, {&t("attn_gate.weight"), (int64_t) QC * c, QC}});
        L.o = up_cols(K, t("attn_output.weight"), NBO * c, NBO);
        L.gu = up_cat(K, {{&t("ffn_gate.weight"), (int64_t) FFC * c, FFC}, {&t("ffn_up.weight"), (int64_t) FFC * c, FFC}});
        L.fd = up_cols(K, t("ffn_down.weight"), NBD * c, NBD);
        L.an = up_f32(K, t("attn_norm.weight"));
        L.fn = up_f32(K, t("ffn_norm.weight"));
        L.pa = up_f32(K, t("post_attention_norm.weight"));
        L.pf = up_f32(K, t("post_ffw_norm.weight"));
        L.qn = up_f32(K, t("attn_q_norm.weight"));
        L.kn = up_f32(K, t("attn_k_norm.weight"));
        L.swa = pat.empty() ? (il % 4 != 3) : pat[(size_t) il] != 0;
        L.cap = L.swa ? std::min(M.ctx, M.swa_window + M.tmax) : M.ctx;   // a ring on the window layers
        L.K = (__half*) dalloc(K, (size_t) L.cap * HD * 2);
        L.V = (__half*) dalloc(K, (size_t) L.cap * HD * 2);
    }
    K.out = up_rows(K, g.t("output.weight"), (int64_t) VH * c, VH);
    K.onorm = up_f32(K, g.t("output_norm.weight"));
    const size_t T = (size_t) M.tmax;
    K.x = falloc(K, T * N), K.xa = falloc(K, T * N), K.qkvg = falloc(K, T * QKVG), K.o = falloc(K, T * QC), K.part = falloc(K, T * N);
    K.gu = falloc(K, T * 2 * FFC), K.apart = falloc(K, M.apart_floats()), K.logits = falloc(K, VH), K.am = falloc(K, 2);
    K.xa16 = halloc(K, T * N), K.o16 = halloc(K, T * QC), K.h16 = halloc(K, T * FFC);
    K.dtok = (int*) dalloc(K, 64);
    K.dinbox = falloc(K, (size_t) XSLOTS * T * N);
    for (auto& e : K.evx) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (auto& e : K.evg) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&K.st2, cudaStreamNonBlocking));
    CK(cudaHostAlloc((void**) &K.htok, 64, cudaHostAllocPortable));
}
static void setup_xch(Model& M) {
    const size_t slot = (size_t) M.tmax * N, words = XSLOTS * slot, bytes = words * 8;
    bool p2p = !(env("MG_XCHG") && std::string(env("MG_XCHG")) == "host");
    int a = 0, b = 0;
    CK(cudaDeviceCanAccessPeer(&a, 0, 1));
    CK(cudaDeviceCanAccessPeer(&b, 1, 0));
    if (!a || !b) p2p = false;
    for (int c = 0; c < NC && p2p; ++c) {
        CK(cudaSetDevice(c));
        const cudaError_t e = cudaDeviceEnablePeerAccess(1 - c, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError(), p2p = false;
    }
    unsigned long long* inbox[NC] = {};
    if (p2p) {
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            inbox[c] = (unsigned long long*) dalloc(M.cards[c], bytes);
        }
        const size_t pw = std::min(words, (size_t) XSLOTS * N);   // the probe: the first rows of both slots
        std::vector<unsigned long long> got(pw);
        for (int c = 0; c < NC && p2p; ++c) {   // card c's stores into the other card's inbox
            CK(cudaSetDevice(c));
            k_probe<<<16, 256>>>(inbox[1 - c], (int) pw, 0x9e3779b97f4a7c15ull * (c + 1));
            CK(cudaDeviceSynchronize());
            CK(cudaSetDevice(1 - c));
            CK(cudaMemcpy(got.data(), inbox[1 - c], pw * 8, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < pw; ++i)
                if (got[i] != 0x9e3779b97f4a7c15ull * (c + 1) + (unsigned long long) i * 2654435761ull) {
                    p2p = false;
                    break;
                }
        }
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMemset(inbox[c], 0, bytes));
            CK(cudaDeviceSynchronize());
        }
    }
    if (!p2p) {
        unsigned long long* h;
        CK(cudaHostAlloc((void**) &h, NC * bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(h, 0, NC * bytes);
        for (int c = 0; c < NC; ++c) CK(cudaHostGetDevicePointer((void**) &inbox[c], h + c * words, 0));
    }
    for (int c = 0; c < NC; ++c) {
        Card& K = M.cards[c];
        K.X.send = inbox[1 - c];
        K.X.recv = inbox[c];
        K.X.slot = slot;
    }
    std::fprintf(stderr, "mg: exchange %s\n", p2p ? "card to card (P2P)" : "through mapped host memory");
}

// 20 Dec (evening, from engine-m5n): card 1's work on one thread that lives as long as the program instead of a new thread a
// token. The caller runs card 0. The worker spins ~20 ms for the next job, then sleeps. MG_POOL=0: a new thread a call.
struct CardPool {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<int> state{0};   // 0 idle, 1 a job posted, 2 done
    const std::function<void(int)>* job = nullptr;
    bool quit = false, on = true, started = false;
    CardPool() { on = !(std::getenv("MG_POOL") && std::atoi(std::getenv("MG_POOL")) == 0); }
    void loop() {
        for (;;) {
            for (int spins = 0; state.load(std::memory_order_acquire) != 1;) {
                if (++spins < 150000) {
                    __builtin_ia32_pause();
                    continue;
                }
                std::unique_lock<std::mutex> l(mu);
                cv.wait(l, [&] { return state.load(std::memory_order_acquire) == 1 || quit; });
                if (quit) return;
            }
            (*job)(1);
            state.store(2, std::memory_order_release);
        }
    }
    // f(1) on the worker and f(0) here; back when both are done
    void both(const std::function<void(int)>& f) {
        if (!on) {
            std::thread t1([&]() { f(1); });
            f(0);
            t1.join();
            return;
        }
        if (!started) th = std::thread([this]() { loop(); }), started = true;
        {
            std::lock_guard<std::mutex> l(mu);
            job = &f;
            state.store(1, std::memory_order_release);
        }
        cv.notify_one();
        f(0);
        while (state.load(std::memory_order_acquire) != 2) __builtin_ia32_pause();
        state.store(0, std::memory_order_relaxed);
    }
    ~CardPool() {
        if (!started) return;
        {
            std::lock_guard<std::mutex> l(mu);
            quit = true;
        }
        cv.notify_one();
        th.join();
    }
};
static CardPool g_pool;

struct Engine {
    Model& M;
    float* hemb = nullptr;   // page-locked: the chunk's embeddings
    float* hlog = nullptr;   // page-locked: both halves of the logits
    float* am[NC] = {};
    explicit Engine(Model& m) : M(m) {
        CK(cudaHostAlloc((void**) &hemb, (size_t) M.tmax * N * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &hlog, (size_t) VOCAB * 4, cudaHostAllocPortable));
        for (int c = 0; c < NC; ++c) CK(cudaHostAlloc((void**) &am[c], 8, cudaHostAllocPortable));
        setup_cfg();
    }
    void set_emb(const int* toks, int T) {
        for (int t = 0; t < T; ++t) {
            if (toks[t] < 0 || toks[t] >= VOCAB) throw std::runtime_error("mg: token " + std::to_string(toks[t]) + " outside the vocabulary");
            deq_q4k_row(M.embd + (size_t) toks[t] * NBN * QB, NBN, hemb + (size_t) t * N);
        }
    }
    struct MvCfg {
        int wpb, rpw, dt;   // warps a block, rows a warp, the dot (0: u8x4, 1: 128 + q, 2: f16 products)
    };
    // per matrix kind (MG_MV_QKVG=16,2,1 etc. to try others). mvbench + the engine, 20 Dec round 2 (125 W): the 128 + q dot wins on
    // all five; then the tiles swept in the engine itself (mvbench alone favoured smaller blocks): 33.9 -> 42.5 tok/s, the same 128 tokens
    // round 3: DT 2, f16 products, on all five: 42.7 -> ~47 tok/s at 125 W (49.3 at 185 W); KL against
    // llama.cpp as f32 (0.00092 / 0.00090 on 18 tokens, 0.00305 / 0.00304 on 24, 0.00133 / 0.0013 3.6k deep), the same 128 + 128 + 64 tokens.
    // MG_DOT=1: the f32 dots (DT 1) with these tiles; the f32 tiles were 16,2 / 8,4 / 32,4 / 32,4 / 32,8
    MvCfg cq{8, 4, 2}, co{16, 4, 2}, cg{32, 4, 2}, cd{16, 4, 2}, ch{8, 4, 2};
    static void cfg_env(const char* k, MvCfg& c) {
        if (const char* v = env(k)) std::sscanf(v, "%d,%d,%d", &c.wpb, &c.rpw, &c.dt);
    }
    void setup_cfg() {
        cfg_env("MG_MV_QKVG", cq), cfg_env("MG_MV_O", co), cfg_env("MG_MV_GU", cg), cfg_env("MG_MV_D", cd), cfg_env("MG_MV_HEAD", ch);
        if (const char* v = env("MG_DOT")) {   // one dot for all
            const int d = std::atoi(v);
            cq.dt = co.dt = cg.dt = cd.dt = ch.dt = d;
        }
    }   // (shared memory: nb x (4 x 65 or 68 + 8) x 4 bytes, at most 43.7 KB for Wdown: under the 48 KB a block may take without opting in)
    int send = env("MG_SEND") ? std::atoi(env("MG_SEND")) : 0;   // 1: Wo / Wdown send their rows to the other card themselves (slower, 20 Dec)
    template <int STG, int DT>
    void mv2d(Card& K, const Mat& m, const float* x, float* y, MvCfg c, unsigned long long* snd, unsigned kk) {
        const int rows_b = c.wpb * c.rpw, grid = (m.rows + rows_b - 1) / rows_b;
        const size_t sm = mv_smem(m.nb, DT);
        switch (c.wpb) {
            case 8: k_mv2<8, STG, DT><<<grid, 256, sm, K.st>>>(m.d, m.rows, m.nb, x, y, c.rpw, snd, kk); break;
            case 16: k_mv2<16, STG, DT><<<grid, 512, sm, K.st>>>(m.d, m.rows, m.nb, x, y, c.rpw, snd, kk); break;
            default: k_mv2<32, STG, DT><<<grid, 1024, sm, K.st>>>(m.d, m.rows, m.nb, x, y, c.rpw, snd, kk); break;
        }
    }
    template <int STG>
    void mv16(Card& K, const Mat& m, const float* x, float* y, MvCfg c) {
        const int rows_b = c.wpb * c.rpw, grid = (m.rows + rows_b - 1) / rows_b;
        const size_t sm = mv16_smem(m.nb);
        switch (c.wpb) {
            case 8: k_mv16<8, STG><<<grid, 256, sm, K.st>>>(m.d, m.rows, m.nb, x, y, c.rpw); break;
            case 16: k_mv16<16, STG><<<grid, 512, sm, K.st>>>(m.d, m.rows, m.nb, x, y, c.rpw); break;
            default: k_mv16<32, STG><<<grid, 1024, sm, K.st>>>(m.d, m.rows, m.nb, x, y, c.rpw); break;
        }
    }
    // xchg: the rows are the partials of exchange K.jk (sent from here when MG_SEND=1; k_join then only waits)
    template <int STG>
    void mv2(Card& K, const Mat& m, const float* x, float* y, MvCfg c, bool xchg = false) {
        unsigned long long* snd = xchg && send ? K.X.send + (size_t) (K.jk % XSLOTS) * K.X.slot : nullptr;
        if (c.dt == 2) mv16<STG>(K, m, x, y, c);   // f16 products (round 3)
        else if (c.dt) mv2d<STG, 1>(K, m, x, y, c, snd, K.jk);
        else mv2d<STG, 0>(K, m, x, y, c, snd, K.jk);
    }
    // attention of T tokens at pos0 .. (their q | k | v | gate in K.qkvg) on layer L -> K.o (T == 1) or K.o16. One token: splits of 128
    // positions (up to 112 splits); with graphs (MG_GRAPH=1) always 112
    // splits (graphs: the grid cannot follow the position); a split takes 128 positions up to 14,336 (the 128-position splits of
    // before, the rest empty: they leave at once and the join skips them, so the same bits), then span / 112
    void attention(Card& K, const Layer& L, int pos0, int T, const int* dtok) {
        const float scale = 1.f / sqrtf((float) HD);
        const int window = L.swa ? M.swa_window : 0;
        const int lo = window > 0 ? std::max(0, pos0 - window + 1) : 0, span = pos0 + T - lo;
        if (T == 1) {
            const int S = graphs ? 112 : std::max(1, std::min(112, cdiv(span, AT)));
            if (ahg == 4) k_attn_part<1, 4><<<dim3(S, 1, 4), AT, 0, K.st>>>(K.qkvg, QKVG, 1, L.K, L.V, L.cap, pos0, window, S, scale, K.apart, dtok);
            else if (ahg == 2) k_attn_part<1, 2><<<dim3(S, 1, 2), AT, 0, K.st>>>(K.qkvg, QKVG, 1, L.K, L.V, L.cap, pos0, window, S, scale, K.apart, dtok);
            else k_attn_part<1><<<dim3(S, 1), AT, 0, K.st>>>(K.qkvg, QKVG, 1, L.K, L.V, L.cap, pos0, window, S, scale, K.apart, dtok);
            k_attn_comb<<<dim3(1, QHC), HD, 0, K.st>>>(K.apart, S, K.qkvg, QKVG, K.o, nullptr);
        } else {
            if (fa) {   // MG_FA=1 (default): the FlashAttention-style f16 kernel, gate included
                k_fa<<<cdiv(T, 4), FT, 0, K.st>>>(K.qkvg, QKVG, T, L.K, L.V, L.cap, pos0, window, scale, K.o16);
                return;
            }
            const int G = cdiv(T, 2);
            int S = std::max(1, std::min(cdiv(112, G), cdiv(span, 256)));
            while ((size_t) T * S * QHC * APART > M.apart_floats()) --S;
            k_attn_part<2><<<dim3(S, G), AT, 0, K.st>>>(K.qkvg, QKVG, T, L.K, L.V, L.cap, pos0, window, S, scale, K.apart, nullptr);
            k_attn_comb<<<dim3(T, QHC), HD, 0, K.st>>>(K.apart, S, K.qkvg, QKVG, nullptr, K.o16);
        }
    }
    // reading's exchange (MG_XDMA=1, default, 20 Dec): the partials (f32) go to the other card's dinbox by a copy engine, the stream
    // waits on the other card's event, k_join_dma adds them as k_join does (the same bits). The host threads meet once an exchange
    // (rec) so that each waits on the other's event of this exchange, not an older one. Two slots, as k_join's inbox.
    // W (the product making the partials) with MG_XSPLIT=H > 1 (default 2): the product runs in H parts of the chunk's tokens and each
    // part's copy (second stream st2) overlaps the next part's product; the same products, the same bits (default 4)
    int xdma = env("MG_XDMA") ? std::atoi(env("MG_XDMA")) : 1;
    int xsplit = env("MG_XSPLIT") ? std::max(1, std::min(4, std::atoi(env("MG_XSPLIT")))) : 4;   // 20 Dec: 1 314, 2 322, 4 326 tok/s
    std::atomic<unsigned> rec[NC] = {};
    void xjoin_dma(Card& K, int c, int T, const float* pw, const float* wn, float* xa, __half* xa16, const Mat* W = nullptr,
                   const __half* X = nullptr) {
        Card& O = M.cards[1 - c];
        const unsigned k = K.jk++;
        const size_t off = (size_t) (k % XSLOTS) * M.tmax * N;
        const int H = W ? std::min(xsplit, cdiv(T, 64)) : 1;
        if (H > 1) {
            const int part = cdiv(cdiv(T, 64), H) * 64, ldx = W->nb * QK;
            int h = 0;
            for (int a = 0; a < T; a += part, ++h) {
                const int b = std::min(T, a + part);
                gemm_q4k(W->d, W->rows, W->nb, X + (size_t) a * ldx, b - a, K.part + (size_t) a * N, N, K.st);
                CK(cudaEventRecord(K.evg[h], K.st));
                CK(cudaStreamWaitEvent(K.st2, K.evg[h], 0));
                CK(cudaMemcpyPeerAsync(O.dinbox + off + (size_t) a * N, 1 - c, K.part + (size_t) a * N, c, (size_t) (b - a) * N * 4, K.st2));
            }
            CK(cudaEventRecord(K.evx[k % XSLOTS], K.st2));
            CK(cudaStreamWaitEvent(K.st, K.evx[k % XSLOTS], 0));   // this card's copies done before part is written again
        } else {
            if (W) gemm_q4k(W->d, W->rows, W->nb, X, T, K.part, N, K.st);
            CK(cudaMemcpyPeerAsync(O.dinbox + off, 1 - c, K.part, c, (size_t) T * N * 4, K.st));
            CK(cudaEventRecord(K.evx[k % XSLOTS], K.st));
        }
        rec[c].store(k + 1, std::memory_order_release);
        while (rec[1 - c].load(std::memory_order_acquire) < k + 1) std::this_thread::yield();
        CK(cudaStreamWaitEvent(K.st, O.evx[k % XSLOTS], 0));
        k_join_dma<<<T, 1024, 0, K.st>>>(K.part, K.dinbox + off, c, K.x, pw, wn, xa, xa16);
    }
    // the chunk's T tokens at pos0 .. on card c (embeddings in hemb) into the card's stream: T == 1 the mat-vec path, else the products
    // (f16 tokens). Leaves xa (f32) = rms(x) output_norm of every token, and the last token's logits and argmax. dtok (one token): the
    // position and the first exchange's count come from the card (K.dtok), so the same launches serve every token (graphs)
    void enqueue(int c, int pos0, int T, const int* dtok) {
        Card& K = M.cards[c];
        const bool one = T == 1;
        CK(cudaMemcpyAsync(K.xa, hemb, (size_t) T * N * 4, cudaMemcpyHostToDevice, K.st));
        k_rms_t<<<T, 1024, 0, K.st>>>(K.xa, nullptr, K.x, nullptr, N, EPS);
        k_rms_t<<<T, 1024, 0, K.st>>>(K.x, K.L[0].an, one ? K.xa : nullptr, one ? nullptr : K.xa16, N, EPS);
        for (int il = 0; il < NL; ++il) {
            Layer& L = K.L[(size_t) il];
            const bool lastl = il + 1 == NL;
            if (one) mv2<0>(K, L.qkvg, K.xa, K.qkvg, cq);
            else gemm_q4k(L.qkvg.d, L.qkvg.rows, L.qkvg.nb, K.xa16, T, K.qkvg, QKVG, K.st);
            k_qk<<<dim3(QHC + 1, T), HD, 0, K.st>>>(K.qkvg, QKVG, L.qn, L.kn, pos0, L.swa ? 1 : 0, M.rope_base, L.K, L.V, L.cap, dtok);
            attention(K, L, pos0, T, dtok);
            if (!one && xdma) {
                xjoin_dma(K, c, T, L.pa, L.fn, nullptr, K.xa16, &L.o, K.o16);
            } else {
                if (one) mv2<0>(K, L.o, K.o, K.part, co, true);
                else gemm_q4k(L.o.d, L.o.rows, L.o.nb, K.o16, T, K.part, N, K.st);
                k_join<<<T, 1024, 0, K.st>>>(K.part, K.X, dtok ? 0u : K.jk++, c, K.x, L.pa, L.fn, one ? K.xa : nullptr, one ? nullptr : K.xa16,
                                             one && send, dtok, 2u * il);
            }
            if (one) {
                mv2<0>(K, L.gu, K.xa, K.gu, cg);
                mv2<1>(K, L.fd, K.gu, K.part, cd, true);
            } else {
                gemm_q4k(L.gu.d, L.gu.rows, L.gu.nb, K.xa16, T, K.gu, 2 * FFC, K.st);
                k_swiglu16<<<cdiv(T * FFC, 256), 256, 0, K.st>>>(K.gu, K.h16, T);
                if (!xdma) gemm_q4k(L.fd.d, L.fd.rows, L.fd.nb, K.h16, T, K.part, N, K.st);
            }
            const float* wn = lastl ? K.onorm : K.L[(size_t) il + 1].an;
            if (!one && xdma) xjoin_dma(K, c, T, L.pf, wn, lastl ? K.xa : nullptr, lastl ? nullptr : K.xa16, &L.fd, K.h16);
            else k_join<<<T, 1024, 0, K.st>>>(K.part, K.X, dtok ? 0u : K.jk++, c, K.x, L.pf, wn, (one || lastl) ? K.xa : nullptr,
                                              (one || lastl) ? nullptr : K.xa16, one && send, dtok, 2u * il + 1);
        }
        head(K, T - 1, false);
    }
    // MG_GRAPH=1: one token = one CUDA graph a card (captured at the first); off: no gain measured (20 Dec: 44.79 vs 44.74 tok/s)
    int graphs = env("MG_GRAPH") ? std::atoi(env("MG_GRAPH")) : 0;
    int ahg = env("MG_AHG") ? std::atoi(env("MG_AHG")) : 4;   // writing's attention: the 16 heads in 1, 2 or 4 groups of blocks (20 Dec evening, the same bits)
    int fa = env("MG_FA") ? std::atoi(env("MG_FA")) : 1;   // reading's attention: 1 k_fa (f16, 20 Dec), 0 k_attn_part<2> + k_attn_comb (f32)
    void forward(int c, int pos0, int T) {
        Card& K = M.cards[c];
        CK(cudaSetDevice(c));
        if (T == 1 && !send) {
            K.htok[0] = pos0, K.htok[1] = (int) K.jk;
            if (graphs && K.g1) {
                CK(cudaGraphLaunch(K.g1, K.st));
            } else {
                if (graphs) CK(cudaStreamBeginCapture(K.st, cudaStreamCaptureModeThreadLocal));
                CK(cudaMemcpyAsync(K.dtok, K.htok, 8, cudaMemcpyHostToDevice, K.st));
                enqueue(c, pos0, 1, K.dtok);
                if (graphs) {
                    cudaGraph_t g;
                    CK(cudaStreamEndCapture(K.st, &g));
                    CK(cudaGraphInstantiate(&K.g1, g, 0));
                    CK(cudaGraphDestroy(g));
                    CK(cudaGraphLaunch(K.g1, K.st));
                }
            }
            K.jk += 2 * NL;
        } else {
            enqueue(c, pos0, T, nullptr);
        }
        CK(cudaStreamSynchronize(K.st));
    }
    // the logits of token t of the chunk (its xa row): softcap, argmax; dump: both halves into hlog
    void head(Card& K, int t, bool dump) {
        mv2<0>(K, K.out, K.xa + (size_t) t * N, K.logits, ch);
        k_softcap<<<(VH + 255) / 256, 256, 0, K.st>>>(K.logits, VH, M.logit_scale, M.softcap);
        k_argmax<<<1, 1024, 0, K.st>>>(K.logits, VH, VH * K.c, K.am);
        CK(cudaMemcpyAsync(am[K.c], K.am, 8, cudaMemcpyDeviceToHost, K.st));
        if (dump) CK(cudaMemcpyAsync(hlog + (size_t) VH * K.c, K.logits, (size_t) VH * 4, cudaMemcpyDeviceToHost, K.st));
    }
    int argmax() const {
        int i0, i1;
        std::memcpy(&i0, &am[0][1], 4), std::memcpy(&i1, &am[1][1], 4);
        return am[0][0] >= am[1][0] ? i0 : i1;
    }
    // T tokens at pos0 .. through both cards; returns the argmax after the last. flog: the logits of tokens dump_lo .. T - 1 appended
    int run(const int* toks, int T, int pos0, int dump_lo = -1, std::FILE* flog = nullptr) {
        if (T < 1 || T > M.tmax) throw std::runtime_error("mg: a chunk of " + std::to_string(T) + " tokens");
        if (pos0 + T > M.ctx) throw std::runtime_error("mg: the context (" + std::to_string(M.ctx) + ") is full");
        set_emb(toks, T);
        g_pool.both([&](int c) { forward(c, pos0, T); });
        const int next = argmax();
        if (flog && dump_lo >= 0)
            for (int t = std::max(0, dump_lo); t < T; ++t) {
                for (int c = 0; c < NC; ++c) {
                    CK(cudaSetDevice(c));
                    head(M.cards[c], t, true);
                }
                for (int c = 0; c < NC; ++c) {
                    CK(cudaSetDevice(c));
                    CK(cudaStreamSynchronize(M.cards[c].st));
                }
                std::fwrite(hlog, 4, VOCAB, flog);
            }
        return next;
    }
};

// the model's numbers from the GGUF, both cards loaded, the exchange set up
static void load_all(Model& M) {
    const double t0 = now_s();
    if (M.g.has("muse-glimmer.rope.freq_base")) M.rope_base = (float) M.g.f("muse-glimmer.rope.freq_base");
    if (M.g.has("muse-glimmer.logit_scale")) M.logit_scale = (float) M.g.f("muse-glimmer.logit_scale");
    if (M.g.has("muse-glimmer.final_logit_softcapping")) M.softcap = (float) M.g.f("muse-glimmer.final_logit_softcapping");
    if (M.g.has("muse-glimmer.attention.sliding_window")) M.swa_window = (int) M.g.i("muse-glimmer.attention.sliding_window");
    M.embd = M.g.t("token_embd.weight").data;
    if (!std::getenv("MG_EMB_RAM") || std::atoi(std::getenv("MG_EMB_RAM")) != 0) {   // 20 Dec evening: the token table (Q4_K, ~0.58 GB) out of the
        // mapping once, so a new token's row is no page fault on the model file between two tokens; MG_EMB_RAM=0: the mapping
        static std::vector<uint8_t> emb_ram;
        const size_t nb = (size_t) VOCAB * NBN * QB;
        emb_ram.assign(M.embd, M.embd + nb);
        M.embd = emb_ram.data();
    }
    std::vector<std::thread> th;
    for (int c = 0; c < NC; ++c) th.emplace_back([&, c]() { load_card(M, c); });
    for (auto& t : th) t.join();
    setup_xch(M);
    for (int c = 0; c < NC; ++c) std::fprintf(stderr, "mg: card %d: %.2f GiB\n", c, M.cards[c].vram / 1073741824.0);
    std::fprintf(stderr, "mg: loaded in %.1f s (context %d, chunk %d, window %d, rope base %.0f, logit scale %.4f, softcap %.1f)\n",
                 now_s() - t0, M.ctx, M.tmax, M.swa_window, M.rope_base, M.logit_scale, M.softcap);
}

// ------------------------------------------------------------------ serving (20 Dec): q4e's line protocol (q4e_serve.hpp)
// One conversation. A new prompt goes on from the longest prefix it shares with the conversation: the global layers keep every
// position, and the window layers' ring (window + chunk rows) still holds positions p - window .. p - 1 when the conversation
// went at most chunk tokens past p (a chat's next turn); further, the prompt is read again from 0.
struct MgServe : q4e::ServeEngine {
    Model& M;
    Engine& E;
    std::vector<int> toks;
    int pending = -1;
    std::vector<float> hl;
    MgServe(Model& m, Engine& e) : M(m), E(e), hl((size_t) VOCAB) {}
    int vocab() const override { return VOCAB; }
    int max_context() const override { return M.ctx; }
    bool is_eos(int t) const override { return t == 200001 || t == 200008; }   // <|end_of_text|>, <|eot|> (not <|eom|>: a message's end)
    int max_window() const override { return 1; }
    const std::vector<int>& tokens() const override { return toks; }
    std::string info() const override { return "model=muse-glimmer-1.5 engine_build=mg"; }
    int rewind(int p) override {
        pending = -1;
        const int L = (int) toks.size();
        if (p >= L) return L;
        const int cap = std::min(M.ctx, M.swa_window + M.tmax);
        const int kept = (cap >= M.ctx || L - p <= cap - M.swa_window) ? p : 0;
        toks.resize((size_t) kept);
        std::fprintf(stderr, "mg serve: back to position %d (asked %d of %d)\n", kept, p, L);
        return kept;
    }
    int prefill(const int* ids, int n, const std::function<bool(int)>& chunk_done) override {
        pending = -1;
        ReadPower::Hold power_hold(n);   // MG_READ_POWER: the higher limit while a long read runs (q4e's)
        int next = -1;
        for (int i = 0; i < n;) {
            const int pos = (int) toks.size(), T = std::min(M.tmax, n - i);
            if (pos + T > M.ctx) throw std::runtime_error("the prompt is longer than the context");
            next = E.run(ids + i, T, pos);
            toks.insert(toks.end(), ids + i, ids + i + T);
            i += T;
            if (!chunk_done(i)) return -1;
        }
        return next;
    }
    void verify(const int* win, int n, int* next) override {
        if (n != 1) throw std::runtime_error("mg verifies one token a window");
        if ((int) toks.size() >= M.ctx) throw std::runtime_error("the context is full");
        next[0] = E.run(win, 1, (int) toks.size());
        pending = win[0];
    }
    void commit(int a) override {
        if (a != 0 || pending < 0) throw std::runtime_error("mg: commit without its verify");
        toks.push_back(pending);
        pending = -1;
    }
    const float* logits(int r) override {   // the last head's logits (the prompt's last token or the last verify), both halves
        if (r != 0) return nullptr;
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMemcpy(hl.data() + (size_t) VH * c, M.cards[c].logits, (size_t) VH * 4, cudaMemcpyDeviceToHost));
        }
        return hl.data();
    }
};

static int serve_main(int argc, char** argv) {
    const q4e::ServeArgs a = q4e::parse_serve_args(argc, argv);
    ReadPower::get().at_start();   // a limit left raised by an engine killed mid-read goes back
    Model* M = new Model(a.model);
    M->ctx = a.max_ctx;
    M->tmax = env("MG_CHUNK") ? std::max(1, std::atoi(env("MG_CHUNK"))) : 1024;
    load_all(*M);
    Engine* E = new Engine(*M);
    MgServe S(*M, *E);
    return q4e::serve(S, a);
}

}  // namespace mg

using namespace mg;

int main(int argc, char** argv) {
    if (q4e::wants_serve(argc, argv)) {
        try {
            return serve_main(argc, argv);
        } catch (const std::exception& ex) {
            std::printf("ERR %s\n", ex.what());
            std::fflush(stdout);
            std::fprintf(stderr, "mg: %s\n", ex.what());
            return 1;
        }
    }
    std::string model, tokf, dump;
    int gen = 0, ctx = 8192, last = 0, chunk = env("MG_CHUNK") ? std::atoi(env("MG_CHUNK")) : 1024;   // 20 Dec: 1024 +2 % (the same bits)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value after " + a); return argv[++i]; };
        if (a == "--model") model = nx();
        else if (a == "--tokens") tokf = nx();
        else if (a == "--dump") dump = nx();
        else if (a == "--gen") gen = std::stoi(nx());
        else if (a == "--ctx") ctx = std::stoi(nx());
        else if (a == "--last") last = std::stoi(nx());
        else if (a == "--chunk") chunk = std::stoi(nx());
    }
    if (model.empty() || tokf.empty()) {
        std::fprintf(stderr, "mg --model GLIMMER.gguf --tokens prompt.bin [--gen N] [--dump DIR] [--last N] [--ctx N] [--chunk N (1: a token at a time)]\n"
                             "mg --serve --native GLIMMER.gguf [--max-context N]   (q4e's line protocol on stdin / stdout)\n");
        return 2;
    }
    try {
        Model M(model);
        M.ctx = ctx;
        M.tmax = std::max(1, chunk);
        load_all(M);
        std::vector<int> toks;
        {
            std::FILE* f = std::fopen(tokf.c_str(), "rb");
            if (!f) throw std::runtime_error("cannot open " + tokf);
            int v;
            while (std::fread(&v, 4, 1, f) == 1) toks.push_back(v);
            std::fclose(f);
        }
        Engine E(M);
        std::FILE* flog = dump.empty() ? nullptr : std::fopen((dump + "/logits.bin").c_str(), "wb");
        const int n = (int) toks.size();
        const int dfrom = flog ? (last > 0 ? std::max(0, n - last) : 0) : n;   // the first position whose logits are dumped
        double tp = now_s();
        int next = -1;
        for (int p = 0; p < n;) {
            const int T = std::min(M.tmax, n - p);
            next = E.run(toks.data() + p, T, p, dfrom < p + T ? std::max(0, dfrom - p) : -1, flog);
            p += T;
        }
        const double tg = now_s();
        std::fprintf(stderr, "mg: prompt of %d tokens in %.2f s (%.1f tok/s)\n", n, tg - tp, n / (tg - tp));
        if (flog) std::fclose(flog);
        std::vector<int> out;
        for (int i = 0; i < gen; ++i) {
            out.push_back(next);
            next = E.run(&out.back(), 1, n + i);
        }
        if (gen > 0) {
            std::fprintf(stderr, "mg: %d tokens written in %.2f s = %.2f tok/s\n", gen, now_s() - tg, gen / (now_s() - tg));
            if (!dump.empty()) {
                std::FILE* f = std::fopen((dump + "/out_tokens.bin").c_str(), "wb");
                std::fwrite(out.data(), 4, out.size(), f);
                std::fclose(f);
            }
            std::fprintf(stderr, "tokens:");
            for (int t : out) std::fprintf(stderr, " %d", t);
            std::fprintf(stderr, "\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mg: %s\n", e.what());
        return 1;
    }
    return 0;
}
