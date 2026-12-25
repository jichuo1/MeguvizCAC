#include "meguviz/charlm_v150.hpp"
#include "meguviz/text_features.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace meguviz {

static constexpr double kCharLmSmooth[4] = {0.0, 8.0, 8.0, 12.0};

static uint16_t rd_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
static uint32_t rd_u32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}
static float rd_f32(const uint8_t* p) noexcept {
    float v = 0.0f;
    std::memcpy(&v, p, 4);
    return v;
}

bool CompactCharLMV150::load_file(const std::string& path, std::string* err_out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err_out) *err_out = "Failed to open CharLM binary: " + path;
        return false;
    }
    std::streamsize sz = f.tellg();
    if (sz < 16) {
        if (err_out) *err_out = "CharLM binary too small: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        if (err_out) *err_out = "Failed to read CharLM binary: " + path;
        return false;
    }
    return load_buffer(buf.data(), buf.size(), err_out);
}

bool CompactCharLMV150::load_buffer(const uint8_t* data, size_t size, std::string* err_out) {
    loaded_ = false;
    vocab_.clear();
    unigrams_.clear();
    for (auto& tb : tables_) tb = CharLmTable{};

    if (size < 16 || std::memcmp(data, "MGLM140\0", 8) != 0) {
        if (err_out) *err_out = "Invalid CompactCharLMV150 magic (expected MGLM140\\0)";
        return false;
    }

    size_t pos = 8;
    uint16_t n_vocab = rd_u16(data + pos); pos += 2;
    uint16_t max_ch = rd_u16(data + pos); pos += 2;
    uint32_t vocab_blen = rd_u32(data + pos); pos += 4;
    max_chars_ = static_cast<int>(max_ch);

    if (pos + vocab_blen > size) {
        if (err_out) *err_out = "CharLM vocab truncated";
        return false;
    }
    std::string_view vocab_sv(reinterpret_cast<const char*>(data + pos), vocab_blen);
    pos += vocab_blen;

    auto vocab_cps = utf8_to_u32(vocab_sv);
    if (vocab_cps.size() != n_vocab) {
        if (err_out) *err_out = "CharLM vocab codepoint count mismatch";
        return false;
    }
    vocab_.reserve(vocab_cps.size() * 2 + 16);
    for (size_t i = 0; i < vocab_cps.size(); ++i) {
        vocab_[vocab_cps[i]] = static_cast<uint32_t>(i + 2);
    }

    const size_t uni_bytes = static_cast<size_t>(kCharLmVocab) * 2 * 4;
    const size_t head_bytes = 33 * 4 * 3 + 4;
    if (pos + uni_bytes + head_bytes > size) {
        if (err_out) *err_out = "CharLM unigrams/head truncated";
        return false;
    }

    unigrams_.resize(static_cast<size_t>(kCharLmVocab) * 2);
    for (size_t i = 0; i < unigrams_.size(); ++i) {
        unigrams_[i] = rd_f32(data + pos);
        pos += 4;
    }
    for (size_t i = 0; i < 33; ++i) { feat_mean_[i] = rd_f32(data + pos); pos += 4; }
    for (size_t i = 0; i < 33; ++i) { feat_scale_[i] = std::max(rd_f32(data + pos), 1e-5f); pos += 4; }
    for (size_t i = 0; i < 33; ++i) { coef_[i] = rd_f32(data + pos); pos += 4; }
    bias_ = rd_f32(data + pos); pos += 4;

    for (int oi = 0; oi < 3; ++oi) {
        if (pos + 8 > size) {
            if (err_out) *err_out = "CharLM table header truncated";
            return false;
        }
        uint32_t nk = rd_u32(data + pos); pos += 4;
        uint32_t n_ov = rd_u32(data + pos); pos += 4;

        CharLmTable& tb = tables_[oi];
        tb.keys.resize(nk);
        tb.counts_neg.resize(nk);
        tb.counts_pos.resize(nk);

        if (oi == 0) {
            if (pos + static_cast<size_t>(nk) * 4 > size) {
                if (err_out) *err_out = "CharLM order-2 keys truncated";
                return false;
            }
            for (uint32_t i = 0; i < nk; ++i) {
                tb.keys[i] = static_cast<uint64_t>(rd_u32(data + pos));
                pos += 4;
            }
        } else {
            if (pos + static_cast<size_t>(nk) * 6 > size) {
                if (err_out) *err_out = "CharLM order-3/4 keys truncated";
                return false;
            }
            const uint8_t* lo_ptr = data + pos;
            pos += static_cast<size_t>(nk) * 4;
            const uint8_t* hi_ptr = data + pos;
            pos += static_cast<size_t>(nk) * 2;
            for (uint32_t i = 0; i < nk; ++i) {
                uint64_t lo = static_cast<uint64_t>(rd_u32(lo_ptr + i * 4));
                uint64_t hi = static_cast<uint64_t>(rd_u16(hi_ptr + i * 2));
                tb.keys[i] = lo | (hi << 32);
            }
        }

        if (pos + static_cast<size_t>(nk) * 4 > size) {
            if (err_out) *err_out = "CharLM counts truncated";
            return false;
        }
        for (uint32_t i = 0; i < nk; ++i) {
            tb.counts_neg[i] = static_cast<uint32_t>(rd_u16(data + pos)); pos += 2;
            tb.counts_pos[i] = static_cast<uint32_t>(rd_u16(data + pos)); pos += 2;
        }

        if (n_ov > 0) {
            if (pos + static_cast<size_t>(n_ov) * 12 > size) {
                if (err_out) *err_out = "CharLM overflow entries truncated";
                return false;
            }
            std::vector<uint32_t> ov_idx(n_ov);
            for (uint32_t i = 0; i < n_ov; ++i) {
                ov_idx[i] = rd_u32(data + pos); pos += 4;
            }
            for (uint32_t i = 0; i < n_ov; ++i) {
                uint32_t c0 = rd_u32(data + pos); pos += 4;
                uint32_t c1 = rd_u32(data + pos); pos += 4;
                if (ov_idx[i] < nk) {
                    tb.counts_neg[ov_idx[i]] = c0;
                    tb.counts_pos[ov_idx[i]] = c1;
                }
            }
        }

        // Derive sorted (contexts, den) by grouping consecutive identical (keys[i] >> 12)
        if (nk > 0) {
            tb.contexts.reserve(nk / 2 + 1);
            tb.den_neg.reserve(nk / 2 + 1);
            tb.den_pos.reserve(nk / 2 + 1);
            uint64_t cur_ctx = tb.keys[0] >> kCharLmBits;
            uint32_t sum0 = tb.counts_neg[0];
            uint32_t sum1 = tb.counts_pos[0];
            for (uint32_t i = 1; i < nk; ++i) {
                uint64_t ctx = tb.keys[i] >> kCharLmBits;
                if (ctx == cur_ctx) {
                    sum0 += tb.counts_neg[i];
                    sum1 += tb.counts_pos[i];
                } else {
                    tb.contexts.push_back(cur_ctx);
                    tb.den_neg.push_back(sum0);
                    tb.den_pos.push_back(sum1);
                    cur_ctx = ctx;
                    sum0 = tb.counts_neg[i];
                    sum1 = tb.counts_pos[i];
                }
            }
            tb.contexts.push_back(cur_ctx);
            tb.den_neg.push_back(sum0);
            tb.den_pos.push_back(sum1);
        }
    }

    loaded_ = true;
    return true;
}

size_t CompactCharLMV150::total_keys() const noexcept {
    size_t s = 0;
    for (const auto& tb : tables_) s += tb.keys.size();
    return s;
}

void CompactCharLMV150::lookup_sorted(
    const std::vector<uint64_t>& sorted_keys,
    const std::vector<uint32_t>& v0,
    const std::vector<uint32_t>& v1,
    uint64_t query,
    double& out0,
    double& out1
) noexcept {
    auto it = std::lower_bound(sorted_keys.begin(), sorted_keys.end(), query);
    if (it != sorted_keys.end() && *it == query) {
        size_t idx = static_cast<size_t>(it - sorted_keys.begin());
        out0 = static_cast<double>(v0[idx]);
        out1 = static_cast<double>(v1[idx]);
    } else {
        out0 = 0.0;
        out1 = 0.0;
    }
}

std::array<float, 33> CompactCharLMV150::extract_raw33_u32(const std::vector<uint32_t>& cps) const {
    std::array<float, 33> out{};
    if (!loaded_) return out;

    const size_t raw_len = std::min(cps.size(), static_cast<size_t>(max_chars_));
    const size_t L = std::max<size_t>(1, raw_len);
    std::vector<uint64_t> ids(L, 1ull);
    if (raw_len == 0) {
        auto it = vocab_.find(0u);
        ids[0] = (it != vocab_.end()) ? static_cast<uint64_t>(it->second) : 1ull;
    } else {
        for (size_t i = 0; i < raw_len; ++i) {
            auto it = vocab_.find(cps[i]);
            ids[i] = (it != vocab_.end()) ? static_cast<uint64_t>(it->second) : 1ull;
        }
    }

    // Build order 1..4 keys
    std::array<std::vector<uint64_t>, 4> keys;
    keys[0] = ids;
    for (int lag = 1; lag < kCharLmOrder; ++lag) {
        keys[lag].resize(L);
        for (size_t i = 0; i < L; ++i) {
            uint64_t prev = (i >= static_cast<size_t>(lag)) ? ids[i - lag] : 0ull;
            keys[lag][i] = keys[lag - 1][i] | (prev << (kCharLmBits * lag));
        }
    }

    std::vector<double> p0(L), p1(L);
    for (size_t i = 0; i < L; ++i) {
        size_t id = static_cast<size_t>(ids[i]);
        p0[i] = static_cast<double>(unigrams_[id * 2]);
        p1[i] = static_cast<double>(unigrams_[id * 2 + 1]);
    }

    const double inv_l = 1.0 / static_cast<double>(L);
    for (int order = 0; order < kCharLmOrder; ++order) {
        double sum_llr = 0.0, sum_pos = 0.0, sum_neg = 0.0, sum_sq = 0.0;
        double sum_lp0 = 0.0, sum_lp1 = 0.0;
        double min_llr = std::numeric_limits<double>::infinity();
        double max_llr = -std::numeric_limits<double>::infinity();

        for (size_t i = 0; i < L; ++i) {
            if (order > 0) {
                const auto& tb = tables_[order - 1];
                double j0 = 0.0, j1 = 0.0, d0 = 0.0, d1 = 0.0;
                lookup_sorted(tb.keys, tb.counts_neg, tb.counts_pos, keys[order][i], j0, j1);
                lookup_sorted(tb.contexts, tb.den_neg, tb.den_pos, keys[order][i] >> kCharLmBits, d0, d1);
                const double sm = kCharLmSmooth[order];
                p0[i] = (j0 + sm * p0[i]) / (d0 + sm);
                p1[i] = (j1 + sm * p1[i]) / (d1 + sm);
            }
            const double lp0 = std::log(std::max(p0[i], 1e-12));
            const double lp1 = std::log(std::max(p1[i], 1e-12));
            const double llr = lp1 - lp0;
            sum_llr += llr;
            sum_pos += (llr > 0.0 ? llr : 0.0);
            sum_neg += (llr < 0.0 ? llr : 0.0);
            sum_sq += llr * llr;
            sum_lp0 += lp0;
            sum_lp1 += lp1;
            if (llr < min_llr) min_llr = llr;
            if (llr > max_llr) max_llr = llr;
        }

        const double avg = sum_llr * inv_l;
        const double var = std::max(sum_sq * inv_l - avg * avg, 0.0);
        const int base = order * 8;
        out[base + 0] = static_cast<float>(avg);
        out[base + 1] = static_cast<float>(sum_pos * inv_l);
        out[base + 2] = static_cast<float>(sum_neg * inv_l);
        out[base + 3] = static_cast<float>(std::sqrt(var));
        out[base + 4] = static_cast<float>(sum_lp0 * inv_l);
        out[base + 5] = static_cast<float>(sum_lp1 * inv_l);
        out[base + 6] = static_cast<float>(min_llr);
        out[base + 7] = static_cast<float>(max_llr);
    }

    out[32] = static_cast<float>(std::log1p(static_cast<double>(L)));
    return out;
}

std::array<float, 9> CompactCharLMV150::raw33_to_9d(const std::array<float, 33>& r) const {
    std::array<float, 9> out{};
    if (!loaded_) return out;

    double z_raw = static_cast<double>(bias_);
    for (int i = 0; i < 33; ++i) {
        float xs = std::clamp((r[i] - feat_mean_[i]) / feat_scale_[i], -8.0f, 8.0f);
        z_raw += static_cast<double>(xs) * static_cast<double>(coef_[i]);
    }
    float z_soft = static_cast<float>(4.0 * std::tanh(z_raw / 4.0));

    out[0] = std::clamp(r[0], -3.0f, 3.0f);
    out[1] = std::clamp(r[8], -3.0f, 3.0f);
    out[2] = std::clamp(r[16], -3.0f, 3.0f);
    out[3] = std::clamp(r[24], -3.0f, 3.0f);
    out[4] = std::clamp(r[25], 0.0f, 3.0f);
    out[5] = std::clamp(r[26], -3.0f, 0.0f);
    out[6] = std::clamp(r[27], 0.0f, 3.0f);
    out[7] = std::clamp(r[31] / 3.0f, -2.0f, 2.0f);
    out[8] = z_soft;
    return out;
}

std::array<float, 9> CompactCharLMV150::extract_9d_u32(const std::vector<uint32_t>& cps) const {
    return raw33_to_9d(extract_raw33_u32(cps));
}

std::array<float, 9> CompactCharLMV150::extract_9d_utf8(const std::string& clean_utf8) const {
    return extract_9d_u32(utf8_to_u32(clean_utf8));
}

// Match `<(?:MENTION|URL|CONTACT_ID|REPLY_HDR|BOS|EOS|PAD|SEP|UNK)>` directly on UTF-32 codepoints!
static std::vector<uint8_t> placeholder_valid_mask_u32(const std::vector<uint32_t>& cps) {
    static const char* kPlaceholders[] = {
        "<MENTION>", "<URL>", "<CONTACT_ID>", "<REPLY_HDR>",
        "<BOS>", "<EOS>", "<PAD>", "<SEP>", "<UNK>"
    };
    const size_t n = cps.size();
    std::vector<uint8_t> valid(n, 1u);
    for (size_t i = 0; i < n; ++i) {
        if (cps[i] != '<') continue;
        for (const char* tag : kPlaceholders) {
            size_t len = std::strlen(tag);
            if (i + len <= n) {
                bool eq = true;
                for (size_t k = 0; k < len; ++k) {
                    if (cps[i + k] != static_cast<uint32_t>(static_cast<unsigned char>(tag[k]))) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    for (size_t k = 0; k < len; ++k) valid[i + k] = 0u;
                    i += len - 1;
                    break;
                }
            }
        }
    }
    return valid;
}

void CompactCharLMV150::score_span(
    const std::vector<uint32_t>& cps,
    size_t start,
    size_t end,
    size_t keep_from,
    std::vector<std::array<float, 4>>& dst_llr,
    std::vector<std::array<float, 4>>& dst_hit
) const {
    if (end <= start) return;
    const size_t L = end - start;
    std::vector<uint64_t> ids(L, 1ull);
    for (size_t i = 0; i < L; ++i) {
        auto it = vocab_.find(cps[start + i]);
        ids[i] = (it != vocab_.end()) ? static_cast<uint64_t>(it->second) : 1ull;
    }

    std::array<std::vector<uint64_t>, 4> keys;
    keys[0] = ids;
    for (int lag = 1; lag < kCharLmOrder; ++lag) {
        keys[lag].resize(L);
        for (size_t i = 0; i < L; ++i) {
            uint64_t prev = (i >= static_cast<size_t>(lag)) ? ids[i - lag] : 0ull;
            keys[lag][i] = keys[lag - 1][i] | (prev << (kCharLmBits * lag));
        }
    }

    const size_t off = keep_from - start;
    for (size_t i = 0; i < L; ++i) {
        size_t id = static_cast<size_t>(ids[i]);
        double p0 = static_cast<double>(unigrams_[id * 2]);
        double p1 = static_cast<double>(unigrams_[id * 2 + 1]);
        std::array<float, 4> llr_row{};
        std::array<float, 4> hit_row{};

        for (int order = 0; order < kCharLmOrder; ++order) {
            if (order == 0) {
                hit_row[0] = (ids[i] >= 2ull) ? 1.0f : 0.0f;
            } else {
                const auto& tb = tables_[order - 1];
                double j0 = 0.0, j1 = 0.0, d0 = 0.0, d1 = 0.0;
                lookup_sorted(tb.keys, tb.counts_neg, tb.counts_pos, keys[order][i], j0, j1);
                lookup_sorted(tb.contexts, tb.den_neg, tb.den_pos, keys[order][i] >> kCharLmBits, d0, d1);
                hit_row[order] = ((j0 + j1) > 0.0) ? 1.0f : 0.0f;
                const double sm = kCharLmSmooth[order];
                p0 = (j0 + sm * p0) / (d0 + sm);
                p1 = (j1 + sm * p1) / (d1 + sm);
            }
            const double lp0 = std::log(std::max(p0, 1e-12));
            const double lp1 = std::log(std::max(p1, 1e-12));
            llr_row[order] = static_cast<float>(std::clamp(lp1 - lp0, -3.0, 3.0));
        }

        if (i >= off) {
            size_t dst_i = keep_from + (i - off);
            dst_llr[dst_i] = llr_row;
            dst_hit[dst_i] = hit_row;
        }
    }
}

void CompactCharLMV150::extract_char_level_llr_and_hits(
    const std::vector<uint32_t>& cps,
    std::vector<std::array<float, 4>>& out_llr,
    std::vector<std::array<float, 4>>& out_hit,
    int max_eval_chars
) const {
    const size_t n = cps.size();
    out_llr.assign(n, std::array<float, 4>{0, 0, 0, 0});
    out_hit.assign(n, std::array<float, 4>{0, 0, 0, 0});
    if (!loaded_ || n == 0) return;

    auto valid = placeholder_valid_mask_u32(cps);
    // v1.5.0 Fix #1: Exclude pure-ASCII chars (<128) so EN/code/version numbers NEVER false-fire!
    for (size_t i = 0; i < n; ++i) {
        if (cps[i] < 128u) valid[i] = 0u;
    }

    const size_t max_ev = static_cast<size_t>(std::max(8, max_eval_chars));
    if (n <= max_ev) {
        score_span(cps, 0, n, 0, out_llr, out_hit);
    } else {
        const size_t half = max_ev / 2;
        score_span(cps, 0, half, 0, out_llr, out_hit);
        const size_t tail_keep = n - half;
        const size_t ctx_start = (tail_keep >= 3) ? (tail_keep - 3) : 0;
        score_span(cps, ctx_start, n, tail_keep, out_llr, out_hit);
    }

    for (size_t i = 0; i < n; ++i) {
        if (!valid[i]) {
            out_llr[i] = {0.0f, 0.0f, 0.0f, 0.0f};
            out_hit[i] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
}

std::vector<std::array<float, 8>> CompactCharLMV150::extract_token_local_8ch(
    const std::vector<uint32_t>& cps,
    const std::vector<std::pair<int, int>>& char_offsets
) const {
    const size_t L = char_offsets.size();
    std::vector<std::array<float, 8>> out(L, std::array<float, 8>{0, 0, 0, 0, 0, 0, 0, 0});
    if (!loaded_ || L == 0 || cps.empty()) return out;

    std::vector<std::array<float, 4>> char_llr, char_hit;
    extract_char_level_llr_and_hits(cps, char_llr, char_hit);
    const int n = static_cast<int>(cps.size());

    std::vector<float> share(static_cast<size_t>(n), 0.0f);
    for (const auto& [a, b] : char_offsets) {
        if (0 <= a && a < b && b <= n) {
            for (int c = a; c < b; ++c) share[static_cast<size_t>(c)] += 1.0f;
        }
    }
    for (float& s : share) {
        if (s < 1.0f) s = 1.0f;
    }

    for (size_t ti = 0; ti < L; ++ti) {
        int a = char_offsets[ti].first;
        int b = char_offsets[ti].second;
        if (a < 0 || b <= a || a >= n) continue;
        int b_c = std::min(b, n);
        double w_sum = 0.0;
        for (int c = a; c < b_c; ++c) w_sum += 1.0 / static_cast<double>(share[static_cast<size_t>(c)]);
        if (w_sum <= 1e-8) continue;
        double inv_w = 1.0 / w_sum;
        for (int c = a; c < b_c; ++c) {
            double wn = (1.0 / static_cast<double>(share[static_cast<size_t>(c)])) * inv_w;
            for (int k = 0; k < 4; ++k) {
                out[ti][k] += static_cast<float>(static_cast<double>(char_llr[static_cast<size_t>(c)][k]) * wn);
                out[ti][4 + k] += static_cast<float>(static_cast<double>(char_hit[static_cast<size_t>(c)][k]) * wn);
            }
        }
    }
    return out;
}

} // namespace meguviz
