#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <istream>
#include <ostream>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Counts = std::array<U32, 2>;
constexpr unsigned bits = 12, vocab = 1U << bits;
static_assert(std::endian::native == std::endian::little, "Training files use little-endian numbers");

struct Row {
    U32 label;
    std::vector<U32> text;
    U32 fold = 0;
    U32 support = 0;
    std::vector<float> style;
    U32 group = 0;
};
struct Entry {
    U64 key;
    Counts counts;
};
struct OrderTable {
    std::vector<Entry> joints, contexts;
};
struct Sequence {
    std::vector<U32> alphabet;
    std::unordered_map<U32, U32> ids;
    std::array<Counts, vocab> unigram{};
    std::array<OrderTable, 3> orders;
};

template <typename T> T read_value(std::istream& in) {
    T result{};
    if (!in.read(reinterpret_cast<char*>(&result), sizeof(result))) throw std::runtime_error("Truncated input");
    return result;
}
template <typename T> void write_value(std::ostream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}
using Rows = std::vector<const Row*>;
enum class RowFormat { legacy, source, promo, joint };
std::vector<Row> read_rows(const std::filesystem::path& path, RowFormat format = RowFormat::legacy,
                           bool allow_empty = false);
Sequence fit_sequence(const Rows& rows);
void write_sequence(std::ostream& out, const Sequence& model);
struct SequenceWork {
    U64 positions = 0, computed_contexts = 0;
    bool indexed = false;
};
void sequence_features(const Sequence& model, const Rows& rows, std::span<double> output,
                       SequenceWork* work = nullptr);
