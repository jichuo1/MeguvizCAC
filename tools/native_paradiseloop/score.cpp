#include "score.h"
#include "source_model.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>

namespace {
void expect(std::istream& in, const char* magic) {
    char s[8];
    if (!in.read(s, 8) || std::string_view(s, 8) != magic) throw std::runtime_error("Invalid model signature");
}
template <typename T> std::vector<T> array(std::istream& in, size_t count) {
    auto begin = in.tellg();
    in.seekg(0, std::ios::end);
    auto end = in.tellg();
    in.seekg(begin);
    if (begin < 0 || end < begin || static_cast<U64>(end - begin) / sizeof(T) < count)
        throw std::runtime_error("Truncated model array");
    std::vector<T> v(count);
    if (!in.read(reinterpret_cast<char*>(v.data()), sizeof(T) * count))
        throw std::runtime_error("Could not read model array");
    return v;
}
Linear read_linear(std::istream& in, U32 dim) {
    if (read_value<U32>(in) != dim) throw std::runtime_error("Invalid linear dimensions");
    double bias = read_value<double>(in);
    return {array<double>(in, dim), bias};
}
Sequence read_sequence(std::istream& in) {
    expect(in, "PLSQMD01");
    Sequence s;
    U32 chars = read_value<U32>(in);
    if (chars > vocab - 2) throw std::runtime_error("Invalid alphabet");
    s.alphabet = array<U32>(in, chars);
    for (U32 i = 0; i < chars; ++i) s.ids.emplace(s.alphabet[i], i + 2);
    for (auto& c : s.unigram) {
        c[0] = read_value<U32>(in);
        c[1] = read_value<U32>(in);
    }
    static_assert(sizeof(Entry) == 16 && offsetof(Entry, counts) == 8);
    for (auto& o : s.orders)
        for (auto* entries : {&o.joints, &o.contexts}) *entries = array<Entry>(in, read_value<U32>(in));
    return s;
}
Forest read_forest(std::istream& in, U32 dim, U32 rounds, U32 max_leaves) {
    Forest f{read_value<double>(in)};
    if (read_value<U32>(in) != dim) throw std::runtime_error("Invalid forest width");
    for (U32 i = 0; i < dim; ++i) {
        U32 bins = read_value<U32>(in);
        if (bins > 254) throw std::runtime_error("Invalid bin count");
        f.edges.push_back(array<double>(in, bins));
    }
    if (read_value<U32>(in) != rounds) throw std::runtime_error("Invalid forest rounds");
    for (U32 t = 0; t < rounds; ++t) {
        U32 n = read_value<U32>(in);
        if (!n || n > 2 * max_leaves - 1) throw std::runtime_error("Invalid tree size");
        auto& tree = f.trees.emplace_back(n);
        for (U32 i = 0; i < n; ++i) {
            auto& v = tree[i];
            v.feature = read_value<U32>(in);
            v.bin = read_value<U32>(in);
            v.left = read_value<U32>(in);
            v.right = read_value<U32>(in);
            v.count = read_value<U32>(in);
            v.value = read_value<double>(in);
            if (v.feature != UINT32_MAX && (v.feature >= dim || v.bin >= f.edges[v.feature].size() ||
                                            v.left <= i || v.right <= i || v.left >= n || v.right >= n))
                throw std::runtime_error("Invalid split");
        }
    }
    return f;
}
void require_end(std::istream& in) {
    if (in.peek() != EOF) throw std::runtime_error("Trailing native model bytes");
}
struct Rule {
    double short_cut, strong, floor, cut;
    U32 budget, alerts;
};
struct EvidenceScale {
    double center, width;
    double z(double v) const { return (v - center) / width; }
};
void source_scores(std::istream& in, const Rows& rows, std::vector<Sparse> x, std::ostream& out,
                   bool actions_only, bool trace, SourceProfile profile, SequenceWork* work) {
    expect(in, "PLSRC001");
    auto sequence = read_sequence(in);
    read_linear(in, 9);
    auto linear = read_linear(in, 33);
    auto tree = read_forest(in, 33, 90, 12);
    auto idf = array<double>(in, lex_dim);
    auto lexical = read_linear(in, lex_dim);
    auto style = read_forest(in, 56, 100, 15);
    std::array<EvidenceScale, 5> scale;
    for (auto& s : scale) {
        s.center = read_value<double>(in);
        s.width = read_value<double>(in);
        if (!(s.width > 0)) throw std::runtime_error("Invalid scale");
    }
    double lex_cut = read_value<double>(in), style_cut = read_value<double>(in);
    for (int i = 0; i < 4; ++i) read_value<U32>(in);
    std::array<Rule, 2> saved_rules;
    for (auto& r : saved_rules) {
        r = {read_value<double>(in), read_value<double>(in), read_value<double>(in),
             read_value<double>(in), read_value<U32>(in),    read_value<U32>(in)};
    }
    require_end(in);
    std::span<const Rule> rules(saved_rules);
    if (profile != SourceProfile::both) rules = rules.subspan(profile == SourceProfile::recall ? 1 : 0, 1);
    weight_tfidf(x, idf);
    std::vector<double> anchors, corrected;
    Rows take;
    std::vector<size_t> indices;
    std::vector<uint8_t> routes;
    if (trace) routes.reserve(rules.size() * rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& row = *rows[i];
        if (row.style.size() != 56) throw std::runtime_error("Expected the canonical 56 style features");
        double u = scale[0].z(sparse_score(lexical, x[i]));
        double anchor = u - lex_cut;
        if (row.support >= source_support) {
            std::array<double, 56> v;
            std::copy_n(row.style.begin(), 56, v.begin());
            anchor = anchor_blend(u, scale[1].z(style.predict(v.data()))) - style_cut;
        }
        double a = scale[2].z(anchor);
        anchors.push_back(a);
        corrected.push_back(a);
        bool review = false;
        for (const auto& r : rules) {
            bool needed = (row.support >= source_support || a >= r.floor) &&
                          (!actions_only ||
                           (a < r.strong && a + correction_limit >= r.cut && a - correction_limit < r.cut));
            review |= needed;
            if (trace) routes.push_back(static_cast<uint8_t>(needed));
        }
        if (review) {
            take.push_back(&row);
            indices.push_back(i);
        }
    }
    if (!take.empty()) {
        Matrix features(take.size(), 33);
        sequence_features(sequence, take, features.data, work);
        for (size_t k = 0; k < take.size(); ++k) {
            size_t i = indices[k];
            auto v = features.data.data() + 33 * k;
            double a = anchors[i], l = scale[3].z(linear.predict(v)), t = scale[4].z(tree.predict(v));
            corrected[i] = sequence_blend(a, l, t);
        }
    }
    for (size_t i = 0; i < rows.size(); ++i)
        for (const auto& r : rules) {
            double a = anchors[i], z = a - r.strong;
            if (rows[i]->support >= source_support || a >= r.floor) z = std::max(z, corrected[i] - r.cut);
            if (actions_only)
                write_value(out, static_cast<uint8_t>(!rows[i]->text.empty() && z >= 0));
            else
                write_value(out, z);
        }
    if (trace) out.write(reinterpret_cast<const char*>(routes.data()), routes.size());
}
void promo_scores(std::istream& in, const Rows& rows, std::vector<Sparse> x, std::ostream& out, bool actions_only) {
    expect(in, "PLPRO001");
    auto idf = array<double>(in, lex_dim);
    std::array<Linear, 2> heads;
    std::array<std::array<double, 2>, 2> thresholds;
    for (U32 i = 0; i < 2; ++i) {
        heads[i] = read_linear(in, lex_dim);
        for (auto& v : thresholds[i]) v = read_value<double>(in);
    }
    read_value<U32>(in);
    require_end(in);
    weight_tfidf(x, idf);
    for (size_t i = 0; i < rows.size(); ++i)
        for (U32 h = 0; h < 2; ++h) {
            double z = sparse_score(heads[h], x[i]);
            if (actions_only)
                for (double cut : thresholds[h])
                    write_value(out, static_cast<uint8_t>(!rows[i]->text.empty() && z >= cut));
            else
                write_value(out, z);
        }
}
} // namespace
void score_native(const std::filesystem::path& model, const std::filesystem::path& pack, std::ostream& out,
                  bool promotion, bool actions_only, bool trace, SourceProfile profile, SequenceWork* work) {
    std::ifstream in(model, std::ios::binary);
    if (!in) throw std::runtime_error("Could not open model");
    auto data = read_rows(pack, promotion ? RowFormat::promo : RowFormat::source, true);
    Rows rows;
    for (const auto& r : data) rows.push_back(&r);
    out.write(trace ? (actions_only ? "PLTRA001" : "PLTRC001") : (actions_only ? "PLACT001" : "PLSCR001"), 8);
    write_value(out, static_cast<U32>(rows.size()));
    write_value(out, static_cast<U32>(profile != SourceProfile::both ? 1 : actions_only && promotion ? 4 : 2));
    if (promotion)
        promo_scores(in, rows, lexical_counts(rows), out, actions_only);
    else
        source_scores(in, rows, lexical_counts(rows), out, actions_only, trace, profile, work);
}

void score_joint(const std::filesystem::path& source, const std::filesystem::path& promo,
                 const std::filesystem::path& pack, std::ostream& out, bool actions_only, JointWork& work) {
    std::ifstream source_in(source, std::ios::binary), promo_in(promo, std::ios::binary);
    if (!source_in || !promo_in) throw std::runtime_error("Could not open both joint scoring models");
    auto data = read_rows(pack, RowFormat::joint, true);
    Rows full;
    for (const auto& row : data) full.push_back(&row);
    auto full_counts = lexical_counts(full);
    auto source_rows = full;
    std::vector<Row> prefixes;
    prefixes.reserve(std::count_if(full.begin(), full.end(), [](auto row) { return row->text.size() > 128; }));
    std::vector<Sparse> source_counts(full.size());
    Rows truncated;
    std::vector<size_t> truncated_indices;
    for (size_t i = 0; i < data.size(); ++i) {
        const auto& row = data[i];
        work.full_positions += row.text.size();
        work.source_positions += std::min<size_t>(128, row.text.size());
        if (row.text.size() <= 128) {
            source_counts[i] = full_counts[i];
            work.shared_positions += row.text.size();
        } else {
            // Trim before collapsing whitespace, exactly as the independent source analyzer does.
            auto& p = prefixes.emplace_back(Row{row.label, {row.text.begin(), row.text.begin() + 128},
                                                 row.fold, row.support, row.style});
            source_rows[i] = &p;
            truncated.push_back(&p);
            truncated_indices.push_back(i);
        }
    }
    auto prefix_counts = lexical_counts(truncated);
    for (size_t i = 0; i < truncated.size(); ++i)
        source_counts[truncated_indices[i]] = std::move(prefix_counts[i]);
    out.write(actions_only ? "PLJAC001" : "PLJSC001", 8);
    write_value(out, static_cast<U32>(data.size()));
    write_value(out, U32{2});
    write_value(out, U32(actions_only ? 4 : 2));
    source_scores(source_in, source_rows, std::move(source_counts), out, actions_only, false, SourceProfile::both, nullptr);
    promo_scores(promo_in, full, std::move(full_counts), out, actions_only);
}
