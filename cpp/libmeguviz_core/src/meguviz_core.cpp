#include "meguviz/meguviz_core.h"
#include "meguviz/charlm_v150.hpp"
#include "meguviz/json_min.hpp"
#include "meguviz/ort_dynamic.hpp"
#include "meguviz/text_features.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace meguviz;

inline double sigmoid_clamped(double x) noexcept {
    double c = std::clamp(x, -30.0, 30.0);
    return 1.0 / (1.0 + std::exp(-c));
}

bool parse_lut(const JsonValue* obj, SplineTempLut& out) {
    out.x.clear();
    out.y.clear();
    if (!obj || !obj->is_object()) return false;
    const auto* xv = obj->find("x");
    const auto* yv = obj->find("y");
    if (!xv || !yv || !xv->is_array() || !yv->is_array()) return false;
    if (xv->as_array().size() != yv->as_array().size() || xv->as_array().empty()) return false;
    out.x.reserve(xv->as_array().size());
    out.y.reserve(yv->as_array().size());
    for (const auto& v : xv->as_array()) out.x.push_back(v.as_double(0.0));
    for (const auto& v : yv->as_array()) out.y.push_back(v.as_double(0.0));
    return true;
}

struct R0Policy {
    bool enabled{false};
    double tau{0.03};
    double defer_max{0.30};
    int max_chars{180};
};

struct EscPolicy {
    bool enabled{true};
    double tau_escalate{0.45};
    double uncertain_lo{0.10};
    double uncertain_hi{0.90};
    double bound_margin{4.2};
};

struct DeepResult {
    float logit_ai{0.0f};
    float logit_promo{0.0f};
    std::vector<float> emb_ai;
    std::vector<float> emb_pr;
    int32_t exit_rung{2};
};

} // namespace

struct MvzEngine {
    OrtDynamicRuntime ort;
    std::unique_ptr<OrtDynamicSession> sess_r0;
    std::unique_ptr<OrtDynamicSession> sess_t2;
    std::unique_ptr<OrtDynamicSession> sess_t3;
    std::unique_ptr<OrtDynamicSession> sess_t4;
    std::unique_ptr<OrtDynamicSession> sess_long;

    BiliPickyBPETokenizer tokenizer;
    CompactCharLMV150 charlm;

    int max_len{288};
    int head_len{192};
    int long_char_trigger{300};
    bool use_local_charlm{true};
    double temp_ai{1.0};
    double temp_pr{1.0};

    R0Policy r0_ai_pol;
    R0Policy r0_pr_pol;
    EscPolicy t3_pol{true, 0.45, 0.10, 0.90, 4.2};
    EscPolicy t4_pol{true, 0.55, 0.15, 0.85, 2.4};

    SplineTempLut lut_ai_r0;
    SplineTempLut lut_pr_r0;
    SplineTempLut lut_ai_full;
    SplineTempLut lut_pr_full;

    mutable std::string last_error;

    bool init(const std::string& release_dir, const std::string& ort_lib, int threads, std::string* err_out) {
        namespace fs = std::filesystem;
        fs::path rdir(release_dir);

        // 1. Load manifest.json
        fs::path mf_path = rdir / "manifest.json";
        std::ifstream mf_f(mf_path, std::ios::binary | std::ios::ate);
        if (!mf_f) {
            if (err_out) *err_out = "Cannot open manifest.json in " + release_dir;
            return false;
        }
        std::string mf_txt(static_cast<size_t>(mf_f.tellg()), '\0');
        mf_f.seekg(0, std::ios::beg);
        mf_f.read(mf_txt.data(), static_cast<std::streamsize>(mf_txt.size()));

        JsonValue mf;
        try {
            mf = parse_json(mf_txt);
        } catch (const std::exception& ex) {
            if (err_out) *err_out = std::string("manifest.json parse error: ") + ex.what();
            return false;
        }

        if (const auto* v = mf.find("max_len")) max_len = static_cast<int>(v->as_int(288));
        if (const auto* v = mf.find("head_len")) head_len = static_cast<int>(v->as_int(192));
        if (const auto* v = mf.find("long_char_trigger")) long_char_trigger = static_cast<int>(v->as_int(300));
        if (const auto* v = mf.find("use_local_charlm_inject")) use_local_charlm = v->as_bool(true);
        if (const auto* v = mf.find("temp_ai")) temp_ai = v->as_double(1.0);
        if (const auto* v = mf.find("temp_promo")) temp_pr = v->as_double(1.0);

        parse_lut(mf.find("lut_ai_r0"), lut_ai_r0);
        parse_lut(mf.find("lut_promo_r0"), lut_pr_r0);
        parse_lut(mf.find("lut_ai_full"), lut_ai_full);
        parse_lut(mf.find("lut_promo_full"), lut_pr_full);

        if (const auto* p = mf.find("rung0_ai_ltt_policy"); p && p->is_object()) {
            r0_ai_pol.enabled = p->find("enabled") ? p->find("enabled")->as_bool(false) : false;
            r0_ai_pol.tau = p->find("tau_ai") ? p->find("tau_ai")->as_double(0.03) : 0.03;
            r0_ai_pol.defer_max = p->find("defer_max") ? p->find("defer_max")->as_double(0.30) : 0.30;
            r0_ai_pol.max_chars = static_cast<int>(p->find("max_chars") ? p->find("max_chars")->as_int(180) : 180);
        }
        if (const auto* p = mf.find("rung0_pr_ltt_policy"); p && p->is_object()) {
            r0_pr_pol.enabled = p->find("enabled") ? p->find("enabled")->as_bool(false) : false;
            r0_pr_pol.tau = p->find("tau_promo") ? p->find("tau_promo")->as_double(0.04) : 0.04;
            r0_pr_pol.defer_max = p->find("defer_max") ? p->find("defer_max")->as_double(0.30) : 0.30;
            r0_pr_pol.max_chars = static_cast<int>(p->find("max_chars") ? p->find("max_chars")->as_int(180) : 180);
        }
        if (const auto* p = mf.find("t3_escalation_policy"); p && p->is_object()) {
            t3_pol.enabled = p->find("enabled") ? p->find("enabled")->as_bool(true) : true;
            t3_pol.tau_escalate = p->find("tau_escalate") ? p->find("tau_escalate")->as_double(0.45) : 0.45;
            t3_pol.uncertain_lo = p->find("uncertain_lo") ? p->find("uncertain_lo")->as_double(0.10) : 0.10;
            t3_pol.uncertain_hi = p->find("uncertain_hi") ? p->find("uncertain_hi")->as_double(0.90) : 0.90;
            t3_pol.bound_margin = p->find("t3_bound_margin") ? p->find("t3_bound_margin")->as_double(4.2) : 4.2;
        }
        if (const auto* p = mf.find("t4_escalation_policy"); p && p->is_object()) {
            t4_pol.enabled = p->find("enabled") ? p->find("enabled")->as_bool(true) : true;
            t4_pol.tau_escalate = p->find("tau_escalate") ? p->find("tau_escalate")->as_double(0.55) : 0.55;
            t4_pol.uncertain_lo = p->find("uncertain_lo") ? p->find("uncertain_lo")->as_double(0.15) : 0.15;
            t4_pol.uncertain_hi = p->find("uncertain_hi") ? p->find("uncertain_hi")->as_double(0.85) : 0.85;
            t4_pol.bound_margin = p->find("t4_bound_margin") ? p->find("t4_bound_margin")->as_double(2.4) : 2.4;
        }

        // 2. Load tokenizer & optional CharLM
        if (!tokenizer.load_file((rdir / "bili_picky_bpe_12k.json").string(), err_out)) return false;
        fs::path lm_p = rdir / "charlm_v150.bin";
        if (fs::exists(lm_p)) {
            if (!charlm.load_file(lm_p.string(), err_out)) return false;
        }

        // 3. Init dynamic ONNX Runtime & load 5 modular FP32 sessions
        if (!ort.init(ort_lib, err_out)) return false;
        sess_r0 = ort.create_session((rdir / "v150_r0_apexchar_fp32.onnx").string(), threads, err_out);
        if (!sess_r0) return false;
        sess_t2 = ort.create_session((rdir / "v150_t2_heaven_fp32.onnx").string(), threads, err_out);
        if (!sess_t2) return false;
        sess_t3 = ort.create_session((rdir / "v150_t3_heaven_fp32.onnx").string(), threads, err_out);
        if (!sess_t3) return false;
        sess_t4 = ort.create_session((rdir / "v150_t4_heaven_fp32.onnx").string(), threads, err_out);
        if (!sess_t4) return false;
        sess_long = ort.create_session((rdir / "v150_dynaseam_fp32.onnx").string(), threads, err_out);
        if (!sess_long) return false;
        return true;
    }

    bool run_r0_canonical(
        const CanonicalResult& canon,
        R0FeaturesSingle& r0f,
        std::unordered_map<std::string, OrtTensorData>& r0_out,
        std::string* err_out
    ) const {
        r0f = extract_apex_char_single_v140(canon, charlm.is_loaded() ? &charlm : nullptr);
        const int64_t clen = static_cast<int64_t>(r0f.c1.size());
        std::unordered_map<std::string, OrtTensorData> feed;
        feed.emplace("c1", OrtTensorData::from_i64({1, clen}, r0f.c1));
        feed.emplace("c2", OrtTensorData::from_i64({1, clen}, r0f.c2));
        feed.emplace("c3", OrtTensorData::from_i64({1, clen}, r0f.c3));
        feed.emplace("mask", OrtTensorData::from_f32({1, clen}, r0f.mask));
        feed.emplace("feats", OrtTensorData::from_f32({1, kR0FeatDim}, std::vector<float>(r0f.feats.begin(), r0f.feats.end())));
        return sess_r0->run(feed, r0_out, err_out);
    }

    bool run_deep_single(
        const CanonicalResult& canon,
        const R0FeaturesSingle& r0f,
        const std::unordered_map<std::string, OrtTensorData>& r0_out,
        int force_depth,
        DeepResult& out,
        std::string* err_out
    ) const {
        auto f56 = extract_style_features_56d(canon);
        std::vector<int64_t> ids;
        std::vector<std::pair<int, int>> offs;
        tokenizer.encode_head_tail_with_offsets(canon.clean_u32, max_len, head_len, ids, offs);
        auto eng = make_engram_bigram_ids(ids, kEngramBuckets);
        auto trig = make_engram_trigram_ids(ids, kTrigramBuckets);

        size_t n_s = ids.size();
        size_t ml = std::max<size_t>(2, n_s);
        if (ml % 2 == 1) ++ml;

        std::vector<int64_t> ids_pad(ml, tokenizer.pad_id());
        std::vector<int64_t> msk_pad(ml, 0);
        std::vector<int64_t> eg_pad(ml, 0);
        std::vector<int64_t> tg_pad(ml, 0);
        std::vector<float> loc_pad(ml * kLocalCharLmDim, 0.0f);

        for (size_t i = 0; i < n_s; ++i) {
            ids_pad[i] = ids[i];
            msk_pad[i] = 1;
            eg_pad[i] = eng[i];
            tg_pad[i] = trig[i];
        }
        if (use_local_charlm && charlm.is_loaded()) {
            auto loc = charlm.extract_token_local_8ch(canon.clean_u32, offs);
            for (size_t i = 0; i < n_s; ++i) {
                for (int k = 0; k < kLocalCharLmDim; ++k) {
                    loc_pad[i * kLocalCharLmDim + static_cast<size_t>(k)] = loc[i][static_cast<size_t>(k)];
                }
            }
        }

        const int64_t seq_l = static_cast<int64_t>(ml);
        OrtTensorData mask_t = OrtTensorData::from_i64({1, seq_l}, msk_pad);
        OrtTensorData zc_t = r0_out.at("z_char");
        OrtTensorData la0_t = r0_out.at("logit_ai_r0");
        OrtTensorData lp0_t = r0_out.at("logit_promo_r0");
        OrtTensorData sup_t = OrtTensorData::from_f32({1}, {r0f.support_pairs});
        OrtTensorData lm_t = OrtTensorData::from_f32({1}, {r0f.feats[kR0FeatDim - 1]});

        std::unordered_map<std::string, OrtTensorData> t2_feed;
        t2_feed.emplace("input_ids", OrtTensorData::from_i64({1, seq_l}, ids_pad));
        t2_feed.emplace("attention_mask", mask_t);
        t2_feed.emplace("style_feats", OrtTensorData::from_f32({1, kStyleFeatDim56}, std::vector<float>(f56.begin(), f56.end())));
        t2_feed.emplace("engram_ids", OrtTensorData::from_i64({1, seq_l}, eg_pad));
        t2_feed.emplace("trigram_ids", OrtTensorData::from_i64({1, seq_l}, tg_pad));
        t2_feed.emplace("local_charlm", OrtTensorData::from_f32({1, seq_l, kLocalCharLmDim}, loc_pad));
        t2_feed.emplace("z_char", zc_t);
        t2_feed.emplace("logit_ai_r0", la0_t);
        t2_feed.emplace("logit_promo_r0", lp0_t);
        t2_feed.emplace("support_pairs", sup_t);
        t2_feed.emplace("charlm_logit", lm_t);

        std::unordered_map<std::string, OrtTensorData> t2;
        if (!sess_t2->run(t2_feed, t2, err_out)) return false;

        out.logit_ai = t2.at("logit_ai_t25_final").f32[0];
        out.logit_promo = t2.at("logit_promo_t2_final").f32[0];
        out.emb_ai = t2.at("emb_ai_t2").f32;
        out.emb_pr = t2.at("emb_pr_t2").f32;
        out.exit_rung = 2;

        const bool run_t3_en = (force_depth >= 3) || (force_depth == 0 && t3_pol.enabled);
        bool do_t3 = false;
        if (run_t3_en) {
            if (force_depth >= 3) {
                do_t3 = true;
            } else {
                double p25 = sigmoid_clamped(static_cast<double>(out.logit_ai) / temp_ai);
                double p_esc3 = static_cast<double>(t2.at("p_escalate_t3").f32[0]);
                do_t3 = (std::abs(out.logit_ai) <= t3_pol.bound_margin) &&
                        (p_esc3 >= t3_pol.tau_escalate || (p25 >= t3_pol.uncertain_lo && p25 <= t3_pol.uncertain_hi));
            }
        }
        if (!do_t3) return true;

        std::unordered_map<std::string, OrtTensorData> t3_feed;
        t3_feed.emplace("ai_streams_t2", t2.at("ai_streams_t2"));
        t3_feed.emplace("pr_stream_t2", t2.at("pr_stream_t2"));
        t3_feed.emplace("slots_t1", t2.at("slots_t1"));
        t3_feed.emplace("anchor", t2.at("anchor"));
        t3_feed.emplace("cov_t2", t2.at("cov_t2"));
        t3_feed.emplace("k_ev_0", t2.at("k_ev_0"));
        t3_feed.emplace("v_ev_0", t2.at("v_ev_0"));
        t3_feed.emplace("attention_mask", mask_t);
        t3_feed.emplace("k_haar", t2.at("k_haar"));
        t3_feed.emplace("v_haar", t2.at("v_haar"));
        t3_feed.emplace("haar_mask", t2.at("haar_mask"));
        t3_feed.emplace("h0_pool", t2.at("h0_pool"));
        t3_feed.emplace("h_pool_0", t2.at("h_pool_0"));
        t3_feed.emplace("pr_attr_0", t2.at("pr_attr_0"));
        t3_feed.emplace("zh_bus_t2", t2.at("zh_bus_t2"));
        t3_feed.emplace("ebt_grad_norm_t2", t2.at("ebt_grad_norm_t2"));
        t3_feed.emplace("ebt_margin_t2", t2.at("ebt_margin_t2"));
        t3_feed.emplace("st_ai", t2.at("st_ai"));
        t3_feed.emplace("st_pr", t2.at("st_pr"));
        t3_feed.emplace("z_char", zc_t);
        t3_feed.emplace("logit_ai_r0", la0_t);
        t3_feed.emplace("logit_promo_r0", lp0_t);
        t3_feed.emplace("logit_promo_r1", t2.at("logit_promo_r1"));
        t3_feed.emplace("logit_ai_t1", t2.at("logit_ai_t1"));
        t3_feed.emplace("logit_promo_t1", t2.at("logit_promo_t1"));
        t3_feed.emplace("logit_ai_t2", t2.at("logit_ai_t2"));
        t3_feed.emplace("logit_ai_t2_final", t2.at("logit_ai_t2_final"));
        t3_feed.emplace("logit_ai_t25_final", t2.at("logit_ai_t25_final"));
        t3_feed.emplace("logit_promo_t2_final", t2.at("logit_promo_t2_final"));
        t3_feed.emplace("emb_ai_t2", t2.at("emb_ai_t2"));
        t3_feed.emplace("emb_pr_t2", t2.at("emb_pr_t2"));
        t3_feed.emplace("g_sup", t2.at("g_sup"));
        t3_feed.emplace("charlm_logit", lm_t);

        std::unordered_map<std::string, OrtTensorData> t3;
        if (!sess_t3->run(t3_feed, t3, err_out)) return false;

        out.logit_ai = t3.at("logit_ai_t3_final").f32[0];
        out.logit_promo = t3.at("logit_promo_t3_final").f32[0];
        out.emb_ai = t3.at("emb_ai_t3").f32;
        out.emb_pr = t3.at("emb_pr_t3").f32;
        out.exit_rung = 3;

        const bool run_t4_en = (force_depth >= 4) || (force_depth == 0 && t4_pol.enabled);
        bool do_t4 = false;
        if (run_t4_en) {
            if (force_depth >= 4) {
                do_t4 = true;
            } else {
                double p3 = sigmoid_clamped(static_cast<double>(out.logit_ai) / temp_ai);
                double p_esc4 = static_cast<double>(t3.at("p_escalate_t4").f32[0]);
                do_t4 = (std::abs(out.logit_ai) <= t4_pol.bound_margin) &&
                        (p_esc4 >= t4_pol.tau_escalate || (p3 >= t4_pol.uncertain_lo && p3 <= t4_pol.uncertain_hi));
            }
        }
        if (!do_t4) return true;

        std::unordered_map<std::string, OrtTensorData> t4_feed;
        t4_feed.emplace("ai_streams_t3", t3.at("ai_streams_t3"));
        t4_feed.emplace("pr_stream_t3", t3.at("pr_stream_t3"));
        t4_feed.emplace("slots_t2", t2.at("slots_t2"));
        t4_feed.emplace("anchor", t2.at("anchor"));
        t4_feed.emplace("cov_t3", t3.at("cov_t3"));
        t4_feed.emplace("k_ev_0", t2.at("k_ev_0"));
        t4_feed.emplace("v_ev_0", t2.at("v_ev_0"));
        t4_feed.emplace("attention_mask", mask_t);
        t4_feed.emplace("k_haar", t2.at("k_haar"));
        t4_feed.emplace("v_haar", t2.at("v_haar"));
        t4_feed.emplace("haar_mask", t2.at("haar_mask"));
        t4_feed.emplace("h0_pool", t2.at("h0_pool"));
        t4_feed.emplace("h_pool_0", t2.at("h_pool_0"));
        t4_feed.emplace("pr_attr_0", t2.at("pr_attr_0"));
        t4_feed.emplace("zh_bus_t3", t3.at("zh_bus_t3"));
        t4_feed.emplace("ebt_grad_norm_t3", t3.at("ebt_grad_norm_t3"));
        t4_feed.emplace("ebt_margin_t3", t3.at("ebt_margin_t3"));
        t4_feed.emplace("st_ai", t2.at("st_ai"));
        t4_feed.emplace("st_pr", t2.at("st_pr"));
        t4_feed.emplace("z_char", zc_t);
        t4_feed.emplace("logit_ai_r0", la0_t);
        t4_feed.emplace("logit_promo_r0", lp0_t);
        t4_feed.emplace("logit_promo_r1", t2.at("logit_promo_r1"));
        t4_feed.emplace("logit_ai_t1", t2.at("logit_ai_t1"));
        t4_feed.emplace("logit_promo_t1", t2.at("logit_promo_t1"));
        t4_feed.emplace("logit_ai_t25_final", t2.at("logit_ai_t25_final"));
        t4_feed.emplace("logit_ai_t3", t3.at("logit_ai_t3"));
        t4_feed.emplace("logit_ai_t3_final", t3.at("logit_ai_t3_final"));
        t4_feed.emplace("logit_promo_t3_final", t3.at("logit_promo_t3_final"));
        t4_feed.emplace("emb_ai_t3", t3.at("emb_ai_t3"));
        t4_feed.emplace("emb_pr_t3", t3.at("emb_pr_t3"));
        t4_feed.emplace("g_sup", t2.at("g_sup"));
        t4_feed.emplace("charlm_logit", lm_t);

        std::unordered_map<std::string, OrtTensorData> t4;
        if (!sess_t4->run(t4_feed, t4, err_out)) return false;

        out.logit_ai = t4.at("logit_ai_t4_final").f32[0];
        out.logit_promo = t4.at("logit_promo_t4_final").f32[0];
        out.emb_ai = t4.at("emb_ai_t4").f32;
        out.emb_pr = t4.at("emb_pr_t4").f32;
        out.exit_rung = 4;
        return true;
    }
};

extern "C" {

MVZ_API const char* mvz_version(void) {
    return "1.5.0-heavenloop";
}

MVZ_API int mvz_engine_create(
    const char* release_dir_utf8,
    const char* ort_lib_path_utf8,
    int32_t intra_op_threads,
    MvzEngine** out_engine,
    char* err_buf,
    size_t err_buf_len
) {
    if (!out_engine || !release_dir_utf8) {
        if (err_buf && err_buf_len > 0) std::snprintf(err_buf, err_buf_len, "Null argument to mvz_engine_create");
        return -1;
    }
    *out_engine = nullptr;
    auto eng = std::make_unique<MvzEngine>();
    std::string err;
    std::string ort_p = ort_lib_path_utf8 ? std::string(ort_lib_path_utf8) : std::string();
    if (!eng->init(release_dir_utf8, ort_p, intra_op_threads, &err)) {
        if (err_buf && err_buf_len > 0) std::snprintf(err_buf, err_buf_len, "%s", err.c_str());
        return -2;
    }
    *out_engine = eng.release();
    return 0;
}

MVZ_API void mvz_engine_destroy(MvzEngine* engine) {
    delete engine;
}

MVZ_API const char* mvz_engine_last_error(const MvzEngine* engine) {
    if (!engine) return "null engine";
    return engine->last_error.c_str();
}

MVZ_API int mvz_engine_predict_r0(
    MvzEngine* engine,
    const char* text_utf8,
    MvzR0Result* out_result
) {
    if (!engine || !out_result) return -1;
    std::string_view sv = text_utf8 ? std::string_view(text_utf8) : std::string_view();
    auto canon = canonicalize_zero_pii_v150(sv);
    R0FeaturesSingle r0f;
    std::unordered_map<std::string, OrtTensorData> r0_out;
    std::string err;
    if (!engine->run_r0_canonical(canon, r0f, r0_out, &err)) {
        engine->last_error = std::move(err);
        return -2;
    }

    float la0 = r0_out.at("logit_ai_r0").f32[0];
    float lp0 = r0_out.at("logit_promo_r0").f32[0];
    double pa0 = sigmoid_clamped(static_cast<double>(la0));
    double pp0 = sigmoid_clamped(static_cast<double>(lp0));
    if (engine->lut_ai_r0.valid()) pa0 = engine->lut_ai_r0.apply(pa0);
    if (engine->lut_pr_r0.valid()) pp0 = engine->lut_pr_r0.apply(pp0);

    out_result->prob_ai_r0 = static_cast<float>(pa0);
    out_result->prob_promo_r0 = static_cast<float>(pp0);
    out_result->logit_ai_r0 = la0;
    out_result->logit_promo_r0 = lp0;
    out_result->p_defer_ai_r0 = r0_out.at("p_defer_ai_r0").f32[0];
    out_result->p_defer_pr_r0 = r0_out.at("p_defer_pr_r0").f32[0];
    out_result->support_pairs = r0f.support_pairs;
    out_result->spoof_flag = r0f.spoof_flag;
    out_result->clean_chars = static_cast<int32_t>(canon.clean_u32.size());
    return 0;
}

MVZ_API int mvz_engine_predict_full(
    MvzEngine* engine,
    const char* text_utf8,
    int32_t force_full,
    int32_t force_depth,
    MvzPrediction* out_pred
) {
    if (!engine || !out_pred) return -1;
    std::string_view sv = text_utf8 ? std::string_view(text_utf8) : std::string_view();
    // P0 FIX #1: Pre-canonicalize ONCE before ANY length check or branching!
    auto canon = canonicalize_zero_pii_v150(sv);
    const int clean_len = static_cast<int>(canon.clean_u32.size());
    std::string err;

    // Long document path -> DynaSeam
    if (clean_len >= engine->long_char_trigger) {
        auto chunks = plan_long_chunks_v11(canon, 240, 165, 8);
        if (chunks.size() <= 1) {
            R0FeaturesSingle r0f;
            std::unordered_map<std::string, OrtTensorData> r0_out;
            if (!engine->run_r0_canonical(canon, r0f, r0_out, &err)) { engine->last_error = err; return -2; }
            DeepResult dr;
            if (!engine->run_deep_single(canon, r0f, r0_out, 0, dr, &err)) { engine->last_error = err; return -3; }
            double pa = sigmoid_clamped(static_cast<double>(dr.logit_ai) / engine->temp_ai);
            double pp = sigmoid_clamped(static_cast<double>(dr.logit_promo) / engine->temp_pr);
            if (engine->lut_ai_full.valid()) pa = engine->lut_ai_full.apply(pa);
            if (engine->lut_pr_full.valid()) pp = engine->lut_pr_full.apply(pp);
            *out_pred = {static_cast<float>(pa), static_cast<float>(pp), dr.logit_ai, dr.logit_promo, 5, 5, clean_len, canon.meta.spoof_any};
            return 0;
        }
        const int64_t nc = static_cast<int64_t>(chunks.size());
        std::vector<float> all_ea, all_ep, all_la, all_lp, all_meta, all_valid(static_cast<size_t>(nc), 1.0f);
        int64_t d_ai = 192, d_pr = 192;
        for (const auto& ch : chunks) {
            R0FeaturesSingle r0f;
            std::unordered_map<std::string, OrtTensorData> r0_out;
            if (!engine->run_r0_canonical(ch.canon, r0f, r0_out, &err)) { engine->last_error = err; return -2; }
            DeepResult dr;
            if (!engine->run_deep_single(ch.canon, r0f, r0_out, 0, dr, &err)) { engine->last_error = err; return -3; }
            d_ai = static_cast<int64_t>(dr.emb_ai.size());
            d_pr = static_cast<int64_t>(dr.emb_pr.size());
            all_ea.insert(all_ea.end(), dr.emb_ai.begin(), dr.emb_ai.end());
            all_ep.insert(all_ep.end(), dr.emb_pr.begin(), dr.emb_pr.end());
            all_la.push_back(dr.logit_ai);
            all_lp.push_back(dr.logit_promo);
            all_meta.insert(all_meta.end(), ch.chunk_meta.begin(), ch.chunk_meta.end());
        }
        std::unordered_map<std::string, OrtTensorData> l_feed, l_out;
        l_feed.emplace("emb_ai", OrtTensorData::from_f32({1, nc, d_ai}, all_ea));
        l_feed.emplace("emb_pr", OrtTensorData::from_f32({1, nc, d_pr}, all_ep));
        l_feed.emplace("lg_ai", OrtTensorData::from_f32({1, nc}, all_la));
        l_feed.emplace("lg_pr", OrtTensorData::from_f32({1, nc}, all_lp));
        l_feed.emplace("meta", OrtTensorData::from_f32({1, nc, kChunkMetaDim}, all_meta));
        l_feed.emplace("valid", OrtTensorData::from_f32({1, nc}, all_valid));
        if (!engine->sess_long->run(l_feed, l_out, &err)) { engine->last_error = err; return -4; }

        float doc_ai = l_out.at("doc_ai").f32[0];
        float doc_pr = l_out.at("doc_promo").f32[0];
        double pa = sigmoid_clamped(static_cast<double>(doc_ai) / engine->temp_ai);
        double pp = sigmoid_clamped(static_cast<double>(doc_pr) / engine->temp_pr);
        if (engine->lut_ai_full.valid()) pa = engine->lut_ai_full.apply(pa);
        if (engine->lut_pr_full.valid()) pp = engine->lut_pr_full.apply(pp);
        *out_pred = {static_cast<float>(pa), static_cast<float>(pp), doc_ai, doc_pr, 5, 5, clean_len, canon.meta.spoof_any};
        return 0;
    }

    // Short/medium path -> R0 + Decoupled Independent AI/Promo Early-Exit Latching!
    R0FeaturesSingle r0f;
    std::unordered_map<std::string, OrtTensorData> r0_out;
    if (!engine->run_r0_canonical(canon, r0f, r0_out, &err)) { engine->last_error = err; return -2; }

    float la0 = r0_out.at("logit_ai_r0").f32[0];
    float lp0 = r0_out.at("logit_promo_r0").f32[0];
    float pdef_ai = r0_out.at("p_defer_ai_r0").f32[0];
    float pdef_pr = r0_out.at("p_defer_pr_r0").f32[0];
    double pa0 = sigmoid_clamped(static_cast<double>(la0));
    double pp0 = sigmoid_clamped(static_cast<double>(lp0));
    if (engine->lut_ai_r0.valid()) pa0 = engine->lut_ai_r0.apply(pa0);
    if (engine->lut_pr_r0.valid()) pp0 = engine->lut_pr_r0.apply(pp0);

    bool allow_r0 = (force_full == 0 && force_depth == 0);
    std::string cl_lo = canon.clean_utf8;
    for (char& c : cl_lo) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    bool no_url = (canon.clean_utf8.find("<URL>") == std::string::npos) && (cl_lo.find("http") == std::string::npos);

    bool ai_exit = allow_r0 && engine->r0_ai_pol.enabled && clean_len <= engine->r0_ai_pol.max_chars &&
                   r0f.spoof_flag == 0.0f && no_url && pdef_ai <= engine->r0_ai_pol.defer_max && pa0 <= engine->r0_ai_pol.tau;
    bool pr_exit = allow_r0 && engine->r0_pr_pol.enabled && clean_len <= engine->r0_pr_pol.max_chars &&
                   r0f.spoof_flag == 0.0f && no_url && pdef_pr <= engine->r0_pr_pol.defer_max && pp0 <= engine->r0_pr_pol.tau;

    if (ai_exit && pr_exit) {
        *out_pred = {static_cast<float>(pa0), static_cast<float>(pp0), la0, lp0, 0, 0, clean_len, r0f.spoof_flag};
        return 0;
    }

    DeepResult dr;
    if (!engine->run_deep_single(canon, r0f, r0_out, force_depth, dr, &err)) { engine->last_error = err; return -3; }

    double pa_f = sigmoid_clamped(static_cast<double>(dr.logit_ai) / engine->temp_ai);
    double pp_f = sigmoid_clamped(static_cast<double>(dr.logit_promo) / engine->temp_pr);
    if (engine->lut_ai_full.valid()) pa_f = engine->lut_ai_full.apply(pa_f);
    if (engine->lut_pr_full.valid()) pp_f = engine->lut_pr_full.apply(pp_f);

    out_pred->prob_ai = static_cast<float>(ai_exit ? pa0 : pa_f);
    out_pred->logit_ai = ai_exit ? la0 : dr.logit_ai;
    out_pred->exit_rung_ai = ai_exit ? 0 : dr.exit_rung;
    out_pred->prob_promo = static_cast<float>(pr_exit ? pp0 : pp_f);
    out_pred->logit_promo = pr_exit ? lp0 : dr.logit_promo;
    out_pred->exit_rung_pr = pr_exit ? 0 : dr.exit_rung;
    out_pred->clean_chars = clean_len;
    out_pred->spoof_flag = r0f.spoof_flag;
    return 0;
}

} // extern "C"
