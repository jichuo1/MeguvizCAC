#include "promo.h"
#include <algorithm>
#include <fstream>
#include <numeric>
#include <unordered_set>

namespace {
Sparse difference(const Sparse& a, const Sparse& b) {
    Sparse result;
    size_t i = 0, j = 0;
    while (i < a.size() || j < b.size()) {
        if (j == b.size() || (i < a.size() && a[i].first < b[j].first))
            result.push_back(a[i++]);
        else if (i == a.size() || b[j].first < a[i].first) {
            result.emplace_back(b[j].first, -b[j].second);
            ++j;
        } else {
            auto v = a[i].second - b[j].second;
            if (v) result.emplace_back(a[i].first, v);
            ++i;
            ++j;
        }
    }
    return result;
}
} // namespace
void fit_promo(const std::filesystem::path& pack, std::ostream& out) {
    // For this pack fold 0 is labeled fit, 1 is IDF-only fit, 4 is held-out calibration.
    auto rows = read_rows(pack, RowFormat::promo);
    Rows train, cal;
    for (const auto& r : rows) {
        if (!r.style.empty()) throw std::runtime_error("Unexpected style fields in a promotion pack");
        if (r.fold == 4 && r.label == 0)
            cal.push_back(&r);
        else if (r.fold <= 1)
            train.push_back(&r);
        else
            throw std::runtime_error("Invalid promotion training partition");
    }
    auto x = lexical_counts(train);
    auto idf = fit_idf(x);
    weight_tfidf(x, idf);
    std::vector<Sparse> fit;
    std::vector<U32> labels;
    std::vector<size_t> positive, negative;
    for (size_t i = 0; i < train.size(); ++i)
        if (train[i]->fold == 0) {
            fit.push_back(x[i]);
            labels.push_back(train[i]->label);
            (train[i]->label ? positive : negative).push_back(i);
        }
    auto point = fit_sparse(fit, lex_dim, labels, false);
    std::vector<std::vector<std::pair<U32, double>>> postings(lex_dim);
    for (U32 n = 0; n < negative.size(); ++n)
        for (auto [j, v] : x[negative[n]]) postings[j].emplace_back(n, v);
    std::vector<U32> uses(negative.size());
    std::vector<std::pair<U32, U32>> pairs;
    for (U32 i : positive) {
        std::vector<double> sim(negative.size());
        // SciPy's sorted CSR dot product accumulates in increasing column order.
        for (auto [term, v] : x[i])
            for (auto [n, w] : postings[term]) sim[n] += v * w;
        // At most one negative per video is eligible. Keep its best admissible row,
        // then select just six videos. Stable ties use the original negative row index.
        std::unordered_map<U32, U32> by_group;
        size_t length = train[i]->text.size();
        for (U32 n = 0; n < negative.size(); ++n) {
            if (sim[n] <= 0) continue;
            auto j = negative[n];
            auto* r = train[j];
            if (r->group == train[i]->group || uses[n] >= 8 ||
                r->text.size() > std::max<size_t>(32, 2 * length) ||
                2 * r->text.size() < std::min<size_t>(length, 512))
                continue;
            auto [it, inserted] = by_group.try_emplace(r->group, n);
            if (!inserted && sim[n] > sim[it->second]) it->second = n;
        }
        std::vector<U32> rank;
        for (auto [group, n] : by_group) rank.push_back(n);
        size_t take = std::min<size_t>(6, rank.size());
        std::partial_sort(rank.begin(), rank.begin() + take, rank.end(),
                          [&](U32 a, U32 b) { return sim[a] != sim[b] ? sim[a] > sim[b] : a < b; });
        for (size_t k = 0; k < take; ++k) {
            U32 n = rank[k];
            pairs.emplace_back(i, static_cast<U32>(negative[n]));
            ++uses[n];
        }
    }
    std::vector<double> weights(labels.size(), 1);
    for (bool pos : {true, false})
        for (auto [i, j] : pairs) {
            fit.push_back(pos ? difference(x[i], x[j]) : difference(x[j], x[i]));
            labels.push_back(pos);
            weights.push_back(0.25);
        }
    auto rank_head = fit_sparse(fit, lex_dim, labels, false, weights);
    auto location = [&](const Linear& h) {
        std::vector<double> v;
        for (auto i : negative) v.push_back(sparse_score(h, x[i]));
        return std::pair{percentile(v, 0.5), std::max(1e-4, (percentile(v, 0.9) - percentile(v, 0.1)) / 2.563)};
    };
    auto [pm, pw] = location(point);
    auto [rm, rw] = location(rank_head);
    for (size_t j = 0; j < lex_dim; ++j)
        rank_head.coef[j] = 0.4 * rank_head.coef[j] / rw + 0.6 * point.coef[j] / pw;
    rank_head.bias = 0.4 * (rank_head.bias - rm) / rw + 0.6 * (point.bias - pm) / pw;
    auto cx = lexical_counts(cal);
    weight_tfidf(cx, idf);
    out.write("PLPRO001", 8);
    out.write(reinterpret_cast<const char*>(idf.data()), idf.size() * sizeof(double));
    for (const auto& h : {&point, &rank_head}) {
        h->save(out);
        std::vector<double> margins;
        for (const auto& v : cx) margins.push_back(sparse_score(*h, v));
        write_value(out, percentile(margins, 0.99, true));
        write_value(out, percentile(margins, 0.9925, true));
    }
    write_value(out, static_cast<U32>(pairs.size()));
}
