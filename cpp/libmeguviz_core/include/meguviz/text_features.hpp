#pragma once
// Pure C++20 Zero-PII Canonicalizer, R0 ApexChar Extractor, Picky-BPE Tokenizer,
// 56-d Macro-Stylometry Extractor, Boundary-Aware Chunker & Spline-Temp Calibration LUT.

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace meguviz {

class CompactCharLMV150;

constexpr int kR0B1 = 4096;
constexpr int kR0B2 = 16384;
constexpr int kR0B3 = 8192;
constexpr int kR0StructDim = 17;
constexpr int kR0FeatDim = 26; // 17 struct + 9 CharLM
constexpr int kR0MaxChars = 192;
constexpr int kR0HeadChars = 140;
constexpr int kEngramBuckets = 8192;
constexpr int kTrigramBuckets = 8192;
constexpr int kStyleFeatDim56 = 56;
constexpr int kChunkMetaDim = 6;

// Strict UTF-8 <-> UTF-32 utilities
std::vector<uint32_t> utf8_to_u32(std::string_view utf8);
std::string u32_to_utf8(const std::vector<uint32_t>& cps);
std::string u32_slice_to_utf8(const std::vector<uint32_t>& cps, size_t start, size_t end);

struct CanonicalMeta {
    float has_reply_hdr{0.0f};
    float mention_cnt{0.0f};
    float homoglyph_ratio{0.0f};
    float invisible_log{0.0f};
    float astral_math_ratio{0.0f};
    float bidi_flag{0.0f};
    float fullwidth_ratio{0.0f};
    float astral_emoji_log{0.0f};
    float spoof_any{0.0f};
    float clean_len{0.0f};
};

struct CanonicalResult {
    std::string clean_utf8;
    std::vector<uint32_t> clean_u32;
    CanonicalMeta meta;
};

// Exact Zero-PII v1.5.0 pre-canonicalizer (unbounded reply header / @mentions, UTS#39, astral math, Kangxi, contact IDs)
CanonicalResult canonicalize_zero_pii_v150(std::string_view raw_utf8, int max_chars = 2048);

// Adjacent alnum/CJK/Kana/Hangul distinct pair counter (v1.4.0/v1.5.0 short-FP guard)
float count_distinct_support_pairs_v140(const std::vector<uint32_t>& clean_u32, int max_chars = 256);

struct R0FeaturesSingle {
    std::vector<int64_t> c1;
    std::vector<int64_t> c2;
    std::vector<int64_t> c3;
    std::vector<float> mask;
    std::array<float, kR0FeatDim> feats{};
    float spoof_flag{0.0f};
    float support_pairs{0.0f};
};

// Exact single-item R0 feature extractor (min padded len = 8, matching Python `extract_apex_char_batch_v140`!)
R0FeaturesSingle extract_apex_char_single_v140(
    const CanonicalResult& canon,
    const CompactCharLMV150* charlm = nullptr,
    int max_chars = kR0MaxChars,
    int head_chars = kR0HeadChars
);

// Exact deterministic Bigram & Trigram Engram hashers (`v07_features.py`)
std::vector<int64_t> make_engram_bigram_ids(const std::vector<int64_t>& token_ids, int buckets = kEngramBuckets);
std::vector<int64_t> make_engram_trigram_ids(const std::vector<int64_t>& token_ids, int buckets = kTrigramBuckets);

// Tail-preserving Spline-Temp Monotone Calibration LUT (`apply_spline_temp_lut`)
struct SplineTempLut {
    std::vector<double> x;
    std::vector<double> y;
    bool valid() const noexcept { return !x.empty() && x.size() == y.size(); }
    float apply(double p) const noexcept;
};

// Exact 56-d Length-Invariant Zero-PII Macro-Stylometry & Commercial Clues (`extract_style_features_56d`)
std::array<float, kStyleFeatDim56> extract_style_features_56d(const CanonicalResult& canon);

struct LongChunkV11 {
    int chunk_idx{0};
    int start_char{0};
    int end_char{0};
    CanonicalResult canon;
    std::array<float, kChunkMetaDim> chunk_meta{};
};

// Paragraph & Sentence-Boundary-Aware Overlap-Save Chunker (`plan_long_chunks_v11`)
std::vector<LongChunkV11> plan_long_chunks_v11(
    const CanonicalResult& canon,
    int target_chars = 240,
    int stride_chars = 165,
    int max_chunks = 8
);

// Pure C++20 HuggingFace ByteLevel BPE Tokenizer (`bili_picky_bpe_12k.json`) with exact char offsets!
class BiliPickyBPETokenizer {
public:
    bool load_file(const std::string& json_path, std::string* err_out = nullptr);
    bool is_loaded() const noexcept { return loaded_; }

    int64_t pad_id() const noexcept { return pad_id_; }
    int64_t bos_id() const noexcept { return bos_id_; }
    int64_t eos_id() const noexcept { return eos_id_; }
    int64_t unk_id() const noexcept { return unk_id_; }
    size_t vocab_size() const noexcept { return vocab_.size(); }

    void encode_raw_with_offsets(
        const std::vector<uint32_t>& cps,
        std::vector<int64_t>& out_ids,
        std::vector<std::pair<int, int>>& out_offsets
    ) const;

    // Exact match to `encode_bpe_head_tail_with_offsets_v150`
    void encode_head_tail_with_offsets(
        const std::vector<uint32_t>& cps,
        int max_len,
        int head_len,
        std::vector<int64_t>& out_ids,
        std::vector<std::pair<int, int>>& out_offsets
    ) const;

private:
    struct SpecialTok {
        std::vector<uint32_t> cps;
        int64_t id{0};
    };

    bool loaded_{false};
    int64_t pad_id_{0};
    int64_t bos_id_{1};
    int64_t eos_id_{2};
    int64_t sep_id_{3};
    int64_t unk_id_{7};

    std::vector<SpecialTok> specials_;
    std::unordered_map<std::string, int64_t> vocab_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::array<std::string, 256> byte_to_uni_;

    void init_byte_to_unicode();
    void encode_segment_bpe(
        const std::vector<uint32_t>& cps,
        int seg_start,
        int seg_end,
        std::vector<int64_t>& out_ids,
        std::vector<std::pair<int, int>>& out_offsets
    ) const;
};

} // namespace meguviz
