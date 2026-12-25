// Train the class-conditional 1--4 character tables on normalized Unicode rows.
#include "sequence.h"
#include <algorithm>
#include <cmath>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

std::vector<Row> read_rows(const std::filesystem::path& path, RowFormat format, bool allow_empty) {
    std::ifstream in(path, std::ios::binary);
    const bool folded = format != RowFormat::legacy;
    const char* expected = format == RowFormat::legacy  ? "PLSQIN01"
                           : format == RowFormat::promo ? "PLPROM02"
                           : format == RowFormat::joint ? "PLJNT001"
                                                        : "PLTRN002";
    char magic[8];
    if (!in.read(magic, sizeof(magic)) || std::string(magic, 8) != expected)
        throw std::runtime_error("Unknown training pack format");
    const U32 n = read_value<U32>(in);
    const U32 style_dim = folded ? read_value<U32>(in) : 0;
    if (style_dim != 0 && style_dim != 56) throw std::runtime_error("Unexpected style feature count");
    if (format == RowFormat::joint && style_dim != 56) throw std::runtime_error("Missing source style");
    const auto bytes = std::filesystem::file_size(path);
    const U64 header = folded ? 16 : 12, fixed = folded ? 16 + 4 * style_dim : 8;
    if ((!n && !allow_empty) || n > (bytes - header) / fixed)
        throw std::runtime_error("Invalid training row count");
    std::vector<Row> rows;
    rows.reserve(n);
    U64 total = 0;
    for (U32 i = 0; i < n; ++i) {
        const auto label = read_value<U32>(in);
        const auto fold = folded ? read_value<U32>(in) : 0;
        const auto support = folded ? read_value<U32>(in) : 0;
        const auto length = read_value<U32>(in);
        total += std::max(1U, length);
        if (label > 1 || fold > 5 || total > std::numeric_limits<U32>::max() ||
            U64(length) * 4 > bytes - static_cast<U64>(in.tellg()))
            throw std::runtime_error("Invalid label or length");
        auto& row = rows.emplace_back(
            Row{label, std::vector<U32>(length), fold, support, std::vector<float>(style_dim)});
        if (format == RowFormat::promo) {
            row.group = support;
            row.support = 0;
        }
        in.read(reinterpret_cast<char*>(row.text.data()), std::streamsize(length) * 4);
        if (style_dim) in.read(reinterpret_cast<char*>(row.style.data()), style_dim * sizeof(float));
        if (!in) throw std::runtime_error("Truncated codepoints");
        for (U32 ch : row.text)
            if (ch > 0x10ffff) throw std::runtime_error("Invalid Unicode codepoint");
    }
    if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("Trailing input");
    return rows;
}

static OrderTable make_table(std::vector<U64>& tagged, U32 min_count) {
    std::sort(tagged.begin(), tagged.end());
    std::vector<Entry> kept, contexts;
    for (size_t i = 0; i < tagged.size();) {
        const U64 key = tagged[i] >> 1;
        Counts counts{};
        do {
            ++counts[tagged[i++] & 1];
        } while (i < tagged.size() && (tagged[i] >> 1) == key);
        if (counts[0] + counts[1] < min_count) continue;
        kept.push_back({key, counts});
        const U64 ctx = key >> bits;
        if (contexts.empty() || contexts.back().key != ctx) contexts.push_back({ctx, {}});
        for (int c = 0; c < 2; ++c) contexts.back().counts[c] += counts[c];
    }
    return {std::move(kept), std::move(contexts)};
}

Sequence fit_sequence(const Rows& rows) {
    Sequence model;
    std::unordered_map<U32, U32> freq;
    std::size_t events = 0;
    for (const auto* item : rows) {
        const auto& row = *item;
        events += std::max<std::size_t>(1, row.text.size());
        for (auto ch : row.text) {
            ++freq[ch];
        }
    }
    std::vector<std::pair<U32, U32>> ranked(freq.begin(), freq.end());
    std::sort(ranked.begin(), ranked.end(),
              [](auto a, auto b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
    ranked.resize(std::min<std::size_t>(ranked.size(), vocab - 2));
    auto& vocabulary = model.ids;
    for (auto [ch, count] : ranked) {
        vocabulary.emplace(ch, static_cast<U32>(vocabulary.size()) + 2);
        model.alphabet.push_back(ch);
    }
    std::array<std::vector<U64>, 3> tagged;
    for (auto& order : tagged) order.reserve(events);
    for (const auto* item : rows) {
        const auto& row = *item;
        U64 history = 0;
        auto count = [&](U32 ch) {
            const auto found = vocabulary.find(ch);
            const U32 id = found == vocabulary.end() ? 1 : found->second;
            ++model.unigram[id][row.label];
            history = (history << bits) | id;
            for (unsigned j = 0; j < tagged.size(); ++j) {
                const U64 mask = (U64{1} << (bits * (2 + j))) - 1;
                tagged[j].push_back(((history & mask) << 1) | row.label);
            }
        };
        if (row.text.empty()) count(0);
        for (auto ch : row.text) count(ch);
    }
    for (unsigned j = 0; j < tagged.size(); ++j) model.orders[j] = make_table(tagged[j], 2 + j);
    return model;
}

void write_sequence(std::ostream& out, const Sequence& model) {
    out.write("PLSQMD01", 8);
    write_value(out, static_cast<U32>(model.alphabet.size()));
    for (U32 ch : model.alphabet) write_value(out, ch);
    for (auto counts : model.unigram) {
        write_value(out, counts[0]);
        write_value(out, counts[1]);
    }
    for (const auto& order : model.orders) {
        for (auto* entries : {&order.joints, &order.contexts}) {
            write_value(out, static_cast<U32>(entries->size()));
            for (const auto& entry : *entries) {
                write_value(out, entry.key);
                write_value(out, entry.counts[0]);
                write_value(out, entry.counts[1]);
            }
        }
    }
}

namespace {
U64 hash_context(U64 key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    return key ^ (key >> 33);
}
class CountLookup {
    const std::vector<Entry>* sorted = nullptr;
    std::vector<Entry> slots;
  public:
    void open(const std::vector<Entry>& entries, bool index) {
        sorted = &entries;
        if (!index || entries.empty()) return;
        slots.resize(std::bit_ceil(entries.size() + entries.size() / 2 + 1));
        const size_t mask = slots.size() - 1;
        for (const auto& entry : entries) {
            if (entry.key > (U64{1} << 48) - 1) throw std::runtime_error("Invalid character n-gram");
            auto i = hash_context(entry.key) & mask;
            while (slots[i].key) i = (i + 1) & mask;
            slots[i] = {entry.key + 1, entry.counts};
        }
    }
    Counts get(U64 key) const {
        if (slots.empty()) {
            auto it = std::lower_bound(sorted->begin(), sorted->end(), key,
                                       [](const Entry& e, U64 k) { return e.key < k; });
            return it != sorted->end() && it->key == key ? it->counts : Counts{};
        }
        const size_t mask = slots.size() - 1;
        auto i = hash_context(key) & mask;
        while (slots[i].key && slots[i].key != key + 1) i = (i + 1) & mask;
        return slots[i].counts;
    }
};
using LogProbs = std::array<std::array<double, 2>, 4>;
struct CachedContext {
    U64 tag = 0;
    LogProbs logs;
};
} // namespace

void sequence_features(const Sequence& model, const Rows& rows, std::span<double> output, SequenceWork* work) {
    if (output.size() != 33 * rows.size()) throw std::runtime_error("Invalid sequence output size");
    size_t tokens = 0, entries = 0;
    for (auto row : rows) tokens += std::max<size_t>(1, row->text.size());
    for (const auto& o : model.orders) entries += o.joints.size() + o.contexts.size();
    // Short requests use the sorted artifact directly. Only large batches amortize building an index.
    const bool indexed = tokens > entries / 24;
    std::array<CountLookup, 3> joints, den;
    for (size_t k = 0; k < 3; ++k) {
        joints[k].open(model.orders[k].joints, indexed);
        den[k].open(model.orders[k].contexts, indexed);
    }
    std::array<double, 2> total{0.5 * vocab, 0.5 * vocab};
    for (auto counts : model.unigram)
        for (unsigned c = 0; c < 2; ++c) total[c] += counts[c];
    auto evaluate = [&](U64 history, U32 id) {
        LogProbs logs;
        std::array<double, 2> p;
        for (unsigned c = 0; c < 2; ++c) p[c] = (model.unigram[id][c] + 0.5) / total[c];
        for (unsigned k = 0; k < 4; ++k) {
            if (k) {
                const U64 key = history & ((U64{1} << (bits * (k + 1))) - 1);
                const auto j = joints[k - 1].get(key), d = den[k - 1].get(key >> bits);
                const double smooth = k == 3 ? 12.0 : 8.0;
                for (unsigned c = 0; c < 2; ++c)
                    p[c] = (j[c] + smooth * p[c]) / (d[c] + smooth);
            }
            logs[k] = {std::log(p[0]), std::log(p[1])};
        }
        return logs;
    };
    const size_t slots = tokens < 128 ? 0 : std::bit_ceil(std::min<size_t>(tokens, 16384));
    std::vector<CachedContext> cache(slots);
    U64 computed = 0;
    for (size_t r = 0; r < rows.size(); ++r) {
        const auto& text = rows[r]->text;
        const size_t n = std::max<size_t>(1, text.size());
        auto v = output.subspan(33 * r, 33);
        std::fill(v.begin(), v.end(), 0.0);
        U64 history = 0;
        for (size_t i = 0; i < n; ++i) {
            auto hit = model.ids.find(text.empty() ? 0 : text[i]);
            U32 id = hit == model.ids.end() ? 1 : hit->second;
            history = ((history << bits) | id) & ((U64{1} << (4 * bits)) - 1);
            LogProbs local;
            const LogProbs* logs = &local;
            if (slots) {
                auto& entry = cache[hash_context(history) & (slots - 1)];
                if (entry.tag != history + 1) {
                    entry = {history + 1, evaluate(history, id)};
                    ++computed;
                }
                logs = &entry.logs;
            } else {
                local = evaluate(history, id);
                ++computed;
            }
            for (unsigned k = 0; k < 4; ++k) {
                const auto [a, b] = (*logs)[k];
                double delta = b - a;
                auto f = v.subspan(8 * k, 8);
                f[0] += delta;
                f[1] += std::max(0.0, delta);
                f[2] += std::min(0.0, delta);
                f[3] += delta * delta;
                f[4] += a;
                f[5] += b;
                f[6] = i ? std::min(f[6], delta) : delta;
                f[7] = i ? std::max(f[7], delta) : delta;
            }
        }
        for (unsigned k = 0; k < 4; ++k) {
            auto f = v.subspan(8 * k, 8);
            for (unsigned j = 0; j < 6; ++j) f[j] /= n;
            f[3] = std::sqrt(std::max(0.0, f[3] - f[0] * f[0]));
        }
        v[32] = std::log1p(static_cast<double>(n));
    }
    if (work) *work = {tokens, computed, indexed};
}
