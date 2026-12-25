// C++20 Parity & Latency Verification Harness for libmeguviz_core (MeguvizCAC v1.5.0-HeavenLoop).

#include "meguviz/charlm_v150.hpp"
#include "meguviz/meguviz_core.h"
#include "meguviz/mgvz9_loader.hpp"
#include "meguviz/text_features.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace meguviz;

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

template <typename Vec>
static void write_fvec(std::ostream& os, const Vec& v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ",";
        os << std::setprecision(8) << static_cast<double>(v[i]);
    }
    os << "]";
}

template <typename Vec>
static void write_ivec(std::ostream& os, const Vec& v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ",";
        os << v[i];
    }
    os << "]";
}

int main(int argc, char** argv) {
    std::string release_dir;
    std::string ort_dll;
    std::string extra_charlm;
    std::string dump_json;
    int threads = 2;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--release-dir" && i + 1 < argc) release_dir = argv[++i];
        else if (a == "--ort-dll" && i + 1 < argc) ort_dll = argv[++i];
        else if (a == "--extra-charlm" && i + 1 < argc) extra_charlm = argv[++i];
        else if (a == "--dump-json" && i + 1 < argc) dump_json = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    }
    if (release_dir.empty()) {
        std::cerr << "Usage: test_meguviz_core --release-dir <dir> [--ort-dll <dll>] [--extra-charlm <bin>] [--dump-json <out.json>]\n";
        return 1;
    }

    namespace fs = std::filesystem;
    fs::path rdir(release_dir);
    std::string err;

    std::cout << "=== libmeguviz_core " << mvz_version() << " C++20 Parity & Latency Suite ===\n";

    // 1. MGVZ9 Unpacker test (W4 + W8 + FP16)
    MgvzBundle bundle;
    fs::path mgvz_p = rdir / "bundle_v9_heavenloop_v150.mgvz";
    if (!bundle.load_file(mgvz_p.string(), &err)) {
        std::cerr << "[FAIL] MGVZ9 load: " << err << "\n";
        return 2;
    }
    std::cout << "[OK] MGVZ9 loaded: format=" << bundle.format() << ", tensors=" << bundle.tensor_count() << "\n";

    std::vector<std::string> probe_tensors = {
        "rung0.emb1.weight",      // W8 2D
        "rung0.emb2.weight",      // W4 2D (gs=64)
        "pos_emb",                // W4 (gs=32)
        "rung0.in_norm.weight",   // FP16 1D
        "core.blocks.0.ff_up.weight" // W4 2D (gs=64)
    };

    // 2. CharLM loader + BPE tokenizer
    CompactCharLMV150 charlm;
    if (!charlm.load_file((rdir / "charlm_v150.bin").string(), &err)) {
        std::cerr << "[FAIL] CharLM load: " << err << "\n";
        return 3;
    }
    std::cout << "[OK] CharLM loaded: vocab=" << charlm.vocab_size() << ", total_keys=" << charlm.total_keys() << "\n";

    CompactCharLMV150 extra_lm;
    bool has_extra_lm = false;
    if (!extra_charlm.empty() && fs::exists(extra_charlm)) {
        if (!extra_lm.load_file(extra_charlm, &err)) {
            std::cerr << "[FAIL] Extra CharLM load: " << err << "\n";
            return 3;
        }
        has_extra_lm = true;
        std::cout << "[OK] Extra CharLM loaded: vocab=" << extra_lm.vocab_size() << ", total_keys=" << extra_lm.total_keys() << "\n";
    }

    BiliPickyBPETokenizer tok;
    if (!tok.load_file((rdir / "bili_picky_bpe_12k.json").string(), &err)) {
        std::cerr << "[FAIL] BPE load: " << err << "\n";
        return 4;
    }
    std::cout << "[OK] BiliPickyBPETokenizer loaded: vocab=" << tok.vocab_size() << "\n";

    // 3. Engine creation (Pure-C ABI + Dynamic ORT 5-stage sessions!)
    MvzEngine* engine = nullptr;
    char err_buf[512] = {};
    int rc = mvz_engine_create(release_dir.c_str(), ort_dll.empty() ? nullptr : ort_dll.c_str(), threads, &engine, err_buf, sizeof(err_buf));
    if (rc != 0 || !engine) {
        std::cerr << "[FAIL] mvz_engine_create rc=" << rc << ": " << err_buf << "\n";
        return 5;
    }
    std::cout << "[OK] mvz_engine_create succeeded (5-stage ONNX sessions live!)\n";

    // Diverse Zero-PII / Multilingual / Anti-Spoof / Code / Promo / Long-Doc probe set
    const std::vector<std::string> probes = {
        "笑死我了，这个插件装完直接起飞[doge]",
        "总的来说，这项技术具有非常显著的综合优势。不仅提升了效率，还优化了整体用户体验。",
        "回复 @测试A : 关注工种号交流2群 168688884 助理老师：xhs54199 领取资料[doge]",
        "回复 @UltraLongRandomUserNameForBoundaryTest_998877665544332211 : 关注工种号交流2群 999888777 助理老师：abc98765 领取资料[doge]",
        "PyTorch 2.6 + ONNX Runtime 1.32 benchmark: fp32 diff=1.2e-6 on RTX 4060 Ti (CUDA 12.6).",
        "Привет мир! Это обычный комментарий на русском языке без смешивания.",
        "𝑇𝑒𝑠𝑡 𝐚𝐥𝐩𝐡𝐚 123\u200B\u202E Ｈｅｌｌｏ ⼀⼆三",
        "先说结论，我个人其实并不反对大模型辅助写文案，但是评论区里那种千篇一律的起承转合一眼就能看出来。真正的人类留言往往带着即兴情绪、跳跃逻辑或者具体的生活细节，比如我昨晚装显卡驱动蓝屏了三次，气得差点把机箱踹一脚。\n\n然而，值得注意的是，当我们从多维度综合审视当前内容生态时，不难发现算法推荐机制与创作者表达之间存在深刻的结构性张力。综上所述，唯有在技术创新与人文关怀之间寻求动态平衡，才能真正推动行业实现高质量的可持续发展。",
        "前排提醒一下大家，今天这个实测视频做得确实很扎实，从拆机散热到烤机噪音全都给到了实拍数据，我自己去年买的那款老型号在夏天满载时风扇简直像直升机起飞，换了硅脂才稍微好一点。顺便补充一个细节，作者在第三分钟提到功耗墙的时候说得非常准确，很多评测博主为了好看只会放跑分截图，根本不管长时间运行会不会掉频。\n\n另外，评论区看到有人贴了一段标准模板：「综上所述，该产品在性能释放、能耗控制与工业设计等多个维度均展现出卓越的综合竞争力，不仅显著提升了用户的日常使用体验，更为行业树立了全新的价值标杆。」这种句式一看就很像直接套出来的总结段落，大家买东西之前还是多看看真实长期使用反馈比较靠谱。至于售后保修和二手残值这块，我觉得只要别买首发溢价太离谱的版本，等双十一或者明年春天价格稳定下来再入手，性价比会舒服很多，欢迎用过同款的老哥来评论区补充真实续航和发热情况。",
    };

    // 4. Native C++20 C1 Zero-PII gate check (probe[2] vs probe[3])
    MvzPrediction p_pii_a{}, p_pii_b{};
    if (mvz_engine_predict_full(engine, probes[2].c_str(), 1, 4, &p_pii_a) != 0 ||
        mvz_engine_predict_full(engine, probes[3].c_str(), 1, 4, &p_pii_b) != 0) {
        std::cerr << "[FAIL] C1 predict_full failed: " << mvz_engine_last_error(engine) << "\n";
        mvz_engine_destroy(engine);
        return 6;
    }
    float c1_diff = std::max(std::abs(p_pii_a.logit_ai - p_pii_b.logit_ai), std::abs(p_pii_a.logit_promo - p_pii_b.logit_promo));
    std::cout << "[GATE C1] C++20 Zero-PII max_abs_diff = " << std::setprecision(8) << c1_diff
              << (c1_diff == 0.0f ? " (PASS == 0.0!)\n" : " (FAIL!)\n");
    if (c1_diff != 0.0f) {
        mvz_engine_destroy(engine);
        return 7;
    }

    // 5. Latency benchmark (B=1 R0 microseconds & B=1 T2/T2.5 ms)
    MvzR0Result r0_bench{};
    MvzPrediction p_bench{};
    for (int w = 0; w < 5; ++w) mvz_engine_predict_r0(engine, probes[0].c_str(), &r0_bench);
    auto t0 = std::chrono::steady_clock::now();
    constexpr int kR0Iters = 100;
    for (int it = 0; it < kR0Iters; ++it) mvz_engine_predict_r0(engine, probes[0].c_str(), &r0_bench);
    auto t1 = std::chrono::steady_clock::now();
    double r0_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kR0Iters;

    for (int w = 0; w < 2; ++w) mvz_engine_predict_full(engine, probes[1].c_str(), 1, 2, &p_bench);
    auto t2s = std::chrono::steady_clock::now();
    constexpr int kT2Iters = 10;
    for (int it = 0; it < kT2Iters; ++it) mvz_engine_predict_full(engine, probes[1].c_str(), 1, 2, &p_bench);
    auto t2e = std::chrono::steady_clock::now();
    double t2_ms = std::chrono::duration<double, std::milli>(t2e - t2s).count() / kT2Iters;

    std::cout << std::fixed << std::setprecision(2)
              << "[BENCH] C++20 B=1 R0 latency: " << r0_us << " us (" << (r0_us / 1000.0) << " ms)\n"
              << "[BENCH] C++20 B=1 T2/T2.5 latency: " << t2_ms << " ms\n";

    // 6. Dump structured parity JSON for automated Python vs C++20 cross-check!
    if (!dump_json.empty()) {
        std::ofstream os(dump_json, std::ios::binary);
        os << "{\n";
        os << "  \"version\": \"" << mvz_version() << "\",\n";
        os << "  \"c1_zero_pii_diff\": " << std::setprecision(9) << c1_diff << ",\n";
        os << "  \"bench_r0_us\": " << std::setprecision(3) << r0_us << ",\n";
        os << "  \"bench_t2_ms\": " << std::setprecision(3) << t2_ms << ",\n";

        // MGVZ9 tensor samples
        os << "  \"mgvz9_tensors\": {\n";
        bool first_t = true;
        for (const auto& tname : probe_tensors) {
            MgvzTensorFP32 tf;
            if (!bundle.unpack_tensor(tname, tf, &err)) continue;
            if (!first_t) os << ",\n";
            first_t = false;
            double sum = 0.0, sq = 0.0;
            for (float v : tf.data) { sum += v; sq += static_cast<double>(v) * v; }
            std::vector<float> head(tf.data.begin(), tf.data.begin() + std::min<size_t>(16, tf.data.size()));
            std::vector<float> tail(tf.data.end() - std::min<size_t>(8, tf.data.size()), tf.data.end());
            os << "    \"" << tname << "\": {"
               << "\"q\":\"" << tf.q_mode << "\",\"numel\":" << tf.data.size()
               << ",\"sum\":" << std::setprecision(9) << sum
               << ",\"l2\":" << std::setprecision(9) << std::sqrt(sq)
               << ",\"head\":"; write_fvec(os, head);
            os << ",\"tail\":"; write_fvec(os, tail);
            os << "}";
        }
        os << "\n  },\n";

        // Per-probe full features + inference outputs
        os << "  \"probes\": [\n";
        for (size_t i = 0; i < probes.size(); ++i) {
            if (i) os << ",\n";
            auto canon = canonicalize_zero_pii_v150(probes[i]);
            auto r0f = extract_apex_char_single_v140(canon, &charlm);
            auto f56 = extract_style_features_56d(canon);
            std::vector<int64_t> bpe_ids;
            std::vector<std::pair<int, int>> bpe_offs;
            tok.encode_head_tail_with_offsets(canon.clean_u32, 288, 192, bpe_ids, bpe_offs);
            auto eng = make_engram_bigram_ids(bpe_ids, kEngramBuckets);
            auto trig = make_engram_trigram_ids(bpe_ids, kTrigramBuckets);
            auto loc8 = charlm.extract_token_local_8ch(canon.clean_u32, bpe_offs);
            std::vector<float> loc8_flat;
            loc8_flat.reserve(loc8.size() * 8);
            for (const auto& row : loc8) loc8_flat.insert(loc8_flat.end(), row.begin(), row.end());

            MvzR0Result r0_res{};
            MvzPrediction full_d2{}, full_d4{}, prod_res{};
            mvz_engine_predict_r0(engine, probes[i].c_str(), &r0_res);
            mvz_engine_predict_full(engine, probes[i].c_str(), 1, 2, &full_d2);
            mvz_engine_predict_full(engine, probes[i].c_str(), 1, 4, &full_d4);
            mvz_engine_predict_full(engine, probes[i].c_str(), 0, 0, &prod_res);

            os << "    {\n";
            os << "      \"idx\": " << i << ",\n";
            os << "      \"clean\": \"" << json_escape(canon.clean_utf8) << "\",\n";
            os << "      \"spoof_any\": " << canon.meta.spoof_any << ",\n";
            os << "      \"support_pairs\": " << r0f.support_pairs << ",\n";
            os << "      \"r0_c1\": "; write_ivec(os, r0f.c1); os << ",\n";
            os << "      \"r0_c2\": "; write_ivec(os, r0f.c2); os << ",\n";
            os << "      \"r0_c3\": "; write_ivec(os, r0f.c3); os << ",\n";
            os << "      \"r0_feats\": "; write_fvec(os, r0f.feats); os << ",\n";
            if (has_extra_lm) {
                auto ex9 = extra_lm.extract_9d_u32(canon.clean_u32);
                os << "      \"extra_charlm_9d\": "; write_fvec(os, ex9); os << ",\n";
            }
            os << "      \"bpe_ids\": "; write_ivec(os, bpe_ids); os << ",\n";
            os << "      \"engram_ids\": "; write_ivec(os, eng); os << ",\n";
            os << "      \"trigram_ids\": "; write_ivec(os, trig); os << ",\n";
            os << "      \"local_charlm_flat\": "; write_fvec(os, loc8_flat); os << ",\n";
            os << "      \"style56\": "; write_fvec(os, f56); os << ",\n";
            os << "      \"r0\": {\"la\":" << std::setprecision(8) << r0_res.logit_ai_r0
               << ",\"lp\":" << r0_res.logit_promo_r0
               << ",\"pa\":" << r0_res.prob_ai_r0
               << ",\"pp\":" << r0_res.prob_promo_r0
               << ",\"def_ai\":" << r0_res.p_defer_ai_r0
               << ",\"def_pr\":" << r0_res.p_defer_pr_r0 << "},\n";
            os << "      \"d2\": {\"la\":" << full_d2.logit_ai << ",\"lp\":" << full_d2.logit_promo
               << ",\"pa\":" << full_d2.prob_ai << ",\"pp\":" << full_d2.prob_promo
               << ",\"ra\":" << full_d2.exit_rung_ai << ",\"rp\":" << full_d2.exit_rung_pr << "},\n";
            os << "      \"d4\": {\"la\":" << full_d4.logit_ai << ",\"lp\":" << full_d4.logit_promo
               << ",\"pa\":" << full_d4.prob_ai << ",\"pp\":" << full_d4.prob_promo
               << ",\"ra\":" << full_d4.exit_rung_ai << ",\"rp\":" << full_d4.exit_rung_pr << "},\n";
            os << "      \"prod\": {\"la\":" << prod_res.logit_ai << ",\"lp\":" << prod_res.logit_promo
               << ",\"pa\":" << prod_res.prob_ai << ",\"pp\":" << prod_res.prob_promo
               << ",\"ra\":" << prod_res.exit_rung_ai << ",\"rp\":" << prod_res.exit_rung_pr << "}\n";
            os << "    }";
        }
        os << "\n  ]\n}\n";
        std::cout << "[OK] Wrote parity dump to " << dump_json << "\n";
    }

    mvz_engine_destroy(engine);
    return 0;
}
