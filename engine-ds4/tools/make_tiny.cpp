// make_tiny.cpp (22 Dec 2026): a small random model with DeepSeek V4 Flash's exact tensor shapes and quantization types, for engine-ds4's
// tests on a machine without the real 96.8 GB file. The same widths (4096, 64 heads of 512, FF 2048, 4 HC streams, the CSA / HCA
// compressors and the indexer), few layers, few experts, a small vocabulary. The quantized blocks are random bits with a chosen
// block scale (every bit pattern of these formats is a valid block), so no quantizer is needed. llama.cpp loads the file too
// (tokenizer "none"), so its CPU logits are the reference: ref/ref_dump.cpp.
//   g++ -O2 -std=c++17 make_tiny.cpp -o make_tiny && ./make_tiny OUT.gguf [layers 6] [experts 16] [vocab 4096] [seed 1]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    double u() { return (double) (next() >> 11) * 0x1p-53; }
    double n() { return std::sqrt(-2.0 * std::log(u() + 1e-300)) * std::cos(6.283185307179586 * u()); }
    void bytes(uint8_t* p, size_t n) {
        while (n >= 8) {
            const uint64_t v = next();
            std::memcpy(p, &v, 8), p += 8, n -= 8;
        }
        if (n) {
            const uint64_t v = next();
            std::memcpy(p, &v, n);
        }
    }
};

static uint16_t f2h(float f) {   // f32 -> f16, nearest, normal range only (the scales here are far from its ends)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sg = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 255) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {   // subnormal
        if (e < -10) return (uint16_t) sg;
        m |= 0x800000u;
        const int sh = 14 - e;
        return (uint16_t) (sg | ((m + (1u << (sh - 1))) >> sh));
    }
    const uint32_t r = ((uint32_t) e << 10) + ((m + 0x1000u) >> 13);
    return (uint16_t) (sg | r);
}

enum { F32 = 0, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XS = 17, IQ3_XXS = 18, I32 = 26, BF16 = 30, MXFP4 = 39 };
static void tinfo(int t, int& bl, int& by) {
    switch (t) {
        case F32: case I32: bl = 1, by = 4; break;
        case BF16: bl = 1, by = 2; break;
        case Q8_0: bl = 32, by = 34; break;
        case Q4_K: bl = 256, by = 144; break;
        case Q5_K: bl = 256, by = 176; break;
        case Q6_K: bl = 256, by = 210; break;
        case IQ2_XS: bl = 256, by = 74; break;
        case IQ3_XXS: bl = 256, by = 98; break;
        case MXFP4: bl = 32, by = 17; break;
        default: std::abort();
    }
}
struct T {
    std::string name;
    int type;
    std::vector<int64_t> ne;
    double sd, mean;   // quantized: the weights' rough rms; F32 / BF16: N(mean, sd); I32: below sd
    size_t bytes, off;
};

struct W {
    FILE* f;
    size_t n = 0;
    void raw(const void* p, size_t k) { if (std::fwrite(p, 1, k, f) != k) std::perror("write"), std::exit(1); n += k; }
    template <class X> void v(X x) { raw(&x, sizeof x); }
    void s(const std::string& a) { v<uint64_t>(a.size()), raw(a.data(), a.size()); }
};

int main(int argc, char** argv) {
    if (argc < 2) return std::fprintf(stderr, "make_tiny OUT.gguf [layers] [experts] [vocab] [seed]\n"), 1;
    const int L = argc > 2 ? std::atoi(argv[2]) : 6, NE = argc > 3 ? std::atoi(argv[3]) : 16, V = argc > 4 ? std::atoi(argv[4]) : 4096;
    Rng R{(uint64_t) (argc > 5 ? std::atoi(argv[5]) : 1)};
    const int hash = L >= 6 ? 2 : 1, dense0 = 2;   // hash-routed layers, layers without compression
    std::vector<int> ratio(L + 1, 0);
    for (int l = dense0; l < L; ++l) ratio[l] = (l - dense0) % 2 ? 128 : 4;

    std::vector<T> ts;
    auto add = [&](const std::string& n, int t, std::vector<int64_t> ne, double sd, double mean = 0) { ts.push_back({n, t, ne, sd, mean, 0, 0}); };
    add("token_embd.weight", Q5_K, {4096, V}, 1.0);
    add("output.weight", Q4_K, {4096, V}, 0.03);
    add("output_norm.weight", F32, {4096}, 0.1, 1);
    add("output_hc_fn.weight", F32, {16384, 4}, 0.01);
    add("output_hc_base.weight", F32, {4}, 1);
    add("output_hc_scale.weight", F32, {1}, 0.1, 1);
    for (int l = 0; l < L; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const bool odd = L > 3 && l == L - 2, last = l == L - 1;   // as the real file's layers 26 and 42
        add(b + "attn_norm.weight", F32, {4096}, 0.1, 1);
        add(b + "attn_sinks.weight", F32, {64}, 1.0);
        add(b + "attn_q_a.weight", odd ? Q6_K : Q5_K, {4096, 1024}, 1 / 64.0);
        add(b + "attn_q_a_norm.weight", F32, {1024}, 0.1, 1);
        add(b + "attn_q_b.weight", Q8_0, {1024, 32768}, 1 / 32.0);
        add(b + "attn_kv.weight", Q8_0, {4096, 512}, 1 / 64.0);
        add(b + "attn_kv_a_norm.weight", F32, {512}, 0.5, 3);
        add(b + "attn_output_a.weight", Q8_0, {4096, 8192}, 1 / 64.0);
        add(b + "attn_output_b.weight", Q8_0, {8192, 4096}, 1 / 90.0);
        for (const char* p : {"attn", "ffn"}) {
            add(b + "hc_" + p + "_fn.weight", F32, {16384, 24}, 0.01);
            add(b + "hc_" + p + "_base.weight", F32, {24}, 1.0);
            add(b + "hc_" + p + "_scale.weight", F32, {3}, 0.2, 1);
        }
        if (ratio[l]) {
            const int r = ratio[l], w = r == 4 ? 1024 : 512;
            add(b + "attn_compressor_ape.weight", F32, {w, r}, 0.3);
            add(b + "attn_compressor_kv.weight", Q8_0, {4096, w}, 1 / 64.0);
            add(b + "attn_compressor_gate.weight", Q8_0, {4096, w}, 1 / 64.0);
            add(b + "attn_compressor_norm.weight", F32, {512}, 0.5, 3);
            if (r == 4) {
                add(b + "indexer.proj.weight", F32, {4096, 64}, 1 / 64.0);
                add(b + "indexer.attn_q_b.weight", Q8_0, {1024, 8192}, 1 / 32.0);
                add(b + "indexer_compressor_ape.weight", F32, {256, 4}, 0.3);
                add(b + "indexer_compressor_kv.weight", Q8_0, {4096, 256}, 1 / 64.0);
                add(b + "indexer_compressor_gate.weight", Q8_0, {4096, 256}, 1 / 64.0);
                add(b + "indexer_compressor_norm.weight", F32, {128}, 0.1, 1);
            }
        }
        add(b + "ffn_norm.weight", F32, {4096}, 0.1, 1);
        add(b + "ffn_gate_inp.weight", BF16, {4096, NE}, 1 / 32.0);
        if (l < hash) add(b + "ffn_gate_tid2eid.weight", I32, {6, V}, NE);
        else add(b + "exp_probs_b.bias", F32, {NE}, 0.05);
        const int gu = odd ? IQ3_XXS : IQ2_XS, dn = odd || last ? MXFP4 : IQ3_XXS;
        add(b + "ffn_gate_exps.weight", gu, {4096, 2048, NE}, 1 / 24.0);
        add(b + "ffn_up_exps.weight", gu, {4096, 2048, NE}, 1 / 16.0);   // some past the clamp at 10
        add(b + "ffn_down_exps.weight", dn, {2048, 4096, NE}, 1 / 64.0);
        add(b + "ffn_gate_shexp.weight", odd ? Q6_K : Q5_K, {4096, 2048}, 1 / 24.0);
        add(b + "ffn_up_shexp.weight", odd ? Q6_K : Q5_K, {4096, 2048}, 1 / 16.0);
        add(b + "ffn_down_shexp.weight", odd ? Q8_0 : Q6_K, {2048, 4096}, 1 / 64.0);
    }
    const size_t A = 32;
    size_t off = 0;
    for (auto& t : ts) {
        int bl, by;
        tinfo(t.type, bl, by);
        size_t n = 1;
        for (auto d : t.ne) n *= (size_t) d;
        t.bytes = n / bl * by, t.off = off;
        off = (off + t.bytes + A - 1) / A * A;
    }

    W w{std::fopen(argv[1], "wb")};
    if (!w.f) return std::perror(argv[1]), 1;
    std::vector<std::function<void()>> kv;
    auto ks = [&](const std::string& k, const std::string& s) { kv.push_back([&w, k, s] { w.s(k), w.v<uint32_t>(8), w.s(s); }); };
    auto ku = [&](const std::string& k, uint32_t x) { kv.push_back([&w, k, x] { w.s(k), w.v<uint32_t>(4), w.v(x); }); };
    auto kf = [&](const std::string& k, float x) { kv.push_back([&w, k, x] { w.s(k), w.v<uint32_t>(6), w.v(x); }); };
    auto kb = [&](const std::string& k, bool x) { kv.push_back([&w, k, x] { w.s(k), w.v<uint32_t>(7), w.v<uint8_t>(x); }); };
    const std::string a = "deepseek4.";
    ks("general.architecture", "deepseek4");
    ks("general.name", "DeepSeek V4 Flash shapes, random");
    ku(a + "vocab_size", V), ku(a + "block_count", L), ku(a + "context_length", 1048576), ku(a + "embedding_length", 4096);
    ku(a + "attention.head_count", 64), ku(a + "attention.head_count_kv", 1);
    ks(a + "rope.scaling.type", "yarn"), kf(a + "rope.scaling.factor", 16), ku(a + "rope.scaling.original_context_length", 65536);
    kf(a + "rope.scaling.yarn_beta_fast", 32), kf(a + "rope.scaling.yarn_beta_slow", 1), kf(a + "rope.freq_base", 10000);
    kf(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    ku(a + "expert_count", NE), ku(a + "expert_used_count", 6), ku(a + "expert_gating_func", 4);
    ku(a + "attention.key_length", 512), ku(a + "attention.value_length", 512), ku(a + "rope.dimension_count", 64);
    ku(a + "attention.q_lora_rank", 1024), ku(a + "attention.sliding_window", 128), ku(a + "expert_feed_forward_length", 2048);
    ku(a + "expert_shared_count", 1), kf(a + "expert_weights_scale", 1.5f), kb(a + "expert_weights_norm", true);
    kf(a + "swiglu_clamp_exp", 10.f), kf(a + "swiglu_clamp_shexp", 10.f);
    ku(a + "attention.indexer.head_count", 64), ku(a + "attention.indexer.key_length", 128), ku(a + "attention.indexer.top_k", 512);
    ku(a + "attention.output_group_count", 8), ku(a + "attention.output_lora_rank", 1024);
    kv.push_back([&] {
        w.s(a + "attention.compress_ratios"), w.v<uint32_t>(9), w.v<uint32_t>(4), w.v<uint64_t>(ratio.size());
        for (int r : ratio) w.v<uint32_t>(r);
    });
    kf(a + "attention.compress_rope_freq_base", 160000.f), ku(a + "hyper_connection.count", 4);
    ku(a + "hyper_connection.sinkhorn_iterations", 20), kf(a + "hyper_connection.epsilon", 1e-6f), ku(a + "hash_layer_count", hash);
    ks("tokenizer.ggml.model", "none");
    ku("tokenizer.ggml.bos_token_id", 0), ku("tokenizer.ggml.eos_token_id", 1);

    w.raw("GGUF", 4), w.v<uint32_t>(3), w.v<uint64_t>(ts.size()), w.v<uint64_t>(kv.size());
    for (auto& k : kv) k();
    for (auto& t : ts) {
        w.s(t.name), w.v<uint32_t>((uint32_t) t.ne.size());
        for (auto d : t.ne) w.v<uint64_t>((uint64_t) d);
        w.v<uint32_t>((uint32_t) t.type), w.v<uint64_t>(t.off);
    }
    const uint8_t zero[64] = {};
    if (w.n % A) w.raw(zero, A - w.n % A);
    const size_t base = w.n;
    std::vector<uint8_t> buf;
    for (auto& t : ts) {
        if (base + t.off > w.n) w.raw(zero, base + t.off - w.n);
        int bl, by;
        tinfo(t.type, bl, by);
        size_t left = t.bytes / by;
        while (left) {
            const size_t nb = left < 65536 ? left : 65536;
            buf.resize(nb * by);
            uint8_t* p = buf.data();
            if (t.type != F32 && t.type != BF16 && t.type != I32) R.bytes(p, buf.size());
            for (size_t i = 0; i < nb; ++i, p += by) {
                const double j = t.sd * (0.7 + 0.6 * R.u());   // the block's rms
                uint16_t h;
                switch (t.type) {
                    case F32: { const float x = (float) (t.mean + t.sd * R.n()); std::memcpy(p, &x, 4); break; }
                    case I32: { const int32_t x = (int32_t) (R.next() % (uint64_t) t.sd); std::memcpy(p, &x, 4); break; }
                    case BF16: { const float x = (float) (t.mean + t.sd * R.n()); std::memcpy(p, (const uint8_t*) &x + 2, 2); break; }
                    case Q8_0: h = f2h((float) (j / 73)), std::memcpy(p, &h, 2); break;
                    case Q4_K: h = f2h((float) (j / 320)), std::memcpy(p, &h, 2), h = f2h((float) (j / 320 * 7.5)), std::memcpy(p + 2, &h, 2); break;
                    case Q5_K: h = f2h((float) (j / 650)), std::memcpy(p, &h, 2), h = f2h((float) (j / 650 * 15.5)), std::memcpy(p + 2, &h, 2); break;
                    case Q6_K: h = f2h((float) (j / 1350)), std::memcpy(p + 208, &h, 2); break;
                    case IQ2_XS: h = f2h((float) (j / 58)), std::memcpy(p, &h, 2); break;
                    case IQ3_XXS: h = f2h((float) (j / 115)), std::memcpy(p, &h, 2); break;
                    case MXFP4: p[0] = (uint8_t) (128 + (int) std::lround(std::log2(j / 6.4)) + (int) (R.next() % 3) - 1); break;
                }
            }
            if (t.type == I32) {   // the 6 experts of a token are different ones
                int32_t* e = (int32_t*) buf.data();
                for (size_t r = 0; r + 6 <= nb; r += 6)
                    for (int c = 1; c < 6; ++c)
                        for (bool again = true; again;) {
                            again = false;
                            for (int d = 0; d < c; ++d)
                                if (e[r + d] == e[r + c]) e[r + c] = (e[r + c] + 1) % NE, again = true;
                        }
            }
            w.raw(buf.data(), buf.size());
            left -= nb;
        }
    }
    std::fclose(w.f);
    std::printf("make_tiny: %s, %d layers, %d experts, vocabulary %d, %.2f GB\n", argv[1], L, NE, V, w.n / 1e9);
    return 0;
}
