#pragma once
// Pure C++20 CompactCharLMV150 (`MGLM140`) loader & exact LLR / 9-d / BPE-offset 8-ch local extractor.

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace meguviz {

constexpr int kCharLmBits = 12;
constexpr int kCharLmVocab = 1 << kCharLmBits; // 4096
constexpr int kCharLmOrder = 4;
constexpr int kCharLmFeatDim = 9;
constexpr int kLocalCharLmDim = 8;

struct CharLmTable {
    std::vector<uint64_t> keys;
    std::vector<uint32_t> counts_neg;
    std::vector<uint32_t> counts_pos;
    std::vector<uint64_t> contexts;
    std::vector<uint32_t> den_neg;
    std::vector<uint32_t> den_pos;
};

class CompactCharLMV150 {
public:
    bool load_file(const std::string& path, std::string* err_out = nullptr);
    bool load_buffer(const uint8_t* data, size_t size, std::string* err_out = nullptr);

    bool is_loaded() const noexcept { return loaded_; }
    int max_chars() const noexcept { return max_chars_; }
    size_t vocab_size() const noexcept { return vocab_.size(); }
    size_t total_keys() const noexcept;

    // Exact match to Python `CompactCharLMV140.extract_raw33` & `extract_9d` (input: already-canonical UTF-32 codepoints).
    std::array<float, 33> extract_raw33_u32(const std::vector<uint32_t>& cps) const;
    std::array<float, 9> raw33_to_9d(const std::array<float, 33>& raw33) const;
    std::array<float, 9> extract_9d_utf8(const std::string& clean_utf8) const;
    std::array<float, 9> extract_9d_u32(const std::vector<uint32_t>& cps) const;

    // Exact match to Python `CompactCharLMV150.extract_char_level_llr_and_hits` (non-ASCII cp>=128 + PII zeroed!).
    void extract_char_level_llr_and_hits(
        const std::vector<uint32_t>& cps,
        std::vector<std::array<float, 4>>& out_llr,
        std::vector<std::array<float, 4>>& out_hit,
        int max_eval_chars = 1024
    ) const;

    // Exact match to Python `CompactCharLMV150.extract_token_local_8ch` (BOS/EOS/PII/ASCII === 0.0!).
    std::vector<std::array<float, 8>> extract_token_local_8ch(
        const std::vector<uint32_t>& cps,
        const std::vector<std::pair<int, int>>& char_offsets
    ) const;

private:
    bool loaded_{false};
    int max_chars_{256};
    std::unordered_map<uint32_t, uint32_t> vocab_;
    std::vector<float> unigrams_; // [4096 * 2]
    std::array<float, 33> feat_mean_{};
    std::array<float, 33> feat_scale_{};
    std::array<float, 33> coef_{};
    float bias_{0.0f};
    std::array<CharLmTable, 3> tables_{};

    static void lookup_sorted(
        const std::vector<uint64_t>& sorted_keys,
        const std::vector<uint32_t>& v0,
        const std::vector<uint32_t>& v1,
        uint64_t query,
        double& out0,
        double& out1
    ) noexcept;

    void score_span(
        const std::vector<uint32_t>& cps,
        size_t start,
        size_t end,
        size_t keep_from,
        std::vector<std::array<float, 4>>& dst_llr,
        std::vector<std::array<float, 4>>& dst_hit
    ) const;
};

} // namespace meguviz
