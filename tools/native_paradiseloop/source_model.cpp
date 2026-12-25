#include "source_model.h"
#include <algorithm>
#include <cmath>
#include <future>
#include <numeric>

SequenceReader fit_reader(const Rows& rows, Matrix* audit, unsigned workers) {
    Matrix oof(rows.size(), 33);
    std::vector<U32> y;
    for (auto row : rows) y.push_back(row->label);
    Sequence full;
    auto fold_job = [&](U32 fold) {
        if (fold == 3) {
            full = fit_sequence(rows);
            return;
        }
        Rows fit, test;
        std::vector<size_t> idx;
        unsigned classes = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            auto* r = rows[i];
            if (r->fold == fold) {
                test.push_back(r);
                idx.push_back(i);
            } else {
                fit.push_back(r);
                classes |= 1u << r->label;
            }
        }
        if (test.empty() || classes != 3)
            throw std::runtime_error("Each held fold must exist and its fit must contain both classes");
        Matrix held(test.size(), 33);
        sequence_features(fit_sequence(fit), test, held.data);
        for (size_t i = 0; i < test.size(); ++i)
            std::copy_n(held.data.data() + 33 * i, 33, oof.data.data() + 33 * idx[i]);
    };
    // Each job writes disjoint OOF rows; the fourth learns the independent deployment tables.
    for (U32 start = 0; start < 4; start += workers) {
        U32 end = std::min(4u, start + workers);
        std::vector<std::future<void>> jobs;
        for (U32 k = start; k + 1 < end; ++k) jobs.push_back(std::async(std::launch::async, fold_job, k));
        fold_job(end - 1);
        for (auto& job : jobs) job.get();
    }
    std::vector<U32> columns(33);
    std::iota(columns.begin(), columns.end(), 0);
    SequenceReader reader{std::move(full), fit_standardized(oof, y, {0, 1, 2, 3, 4, 5, 6, 7, 32}),
                          fit_standardized(oof, y, columns), fit_forest(oof, y, 90, 12, 0.07, 2)};
    if (audit) *audit = std::move(oof);
    return reader;
}

void SequenceReader::save(std::ostream& out) const {
    write_sequence(out, sequence);
    unigram.save(out);
    linear.save(out);
    tree.save(out);
}
double percentile(std::vector<double> values, double q, bool higher) {
    if (values.empty()) throw std::runtime_error("Empty calibration cohort");
    std::sort(values.begin(), values.end());
    double pos = (values.size() - 1) * q;
    size_t lo = static_cast<size_t>(pos), hi = static_cast<size_t>(std::ceil(pos));
    if (higher) return values[hi];
    double f = pos - lo, delta = values[hi] - values[lo];
    return f < 0.5 ? values[lo] + f * delta : values[hi] - delta * (1 - f);
}
namespace {
struct Scale {
    double median, width;
    double transform(double v) const { return (v - median) / width; }
    void save(std::ostream& out) const {
        write_value(out, median);
        write_value(out, width);
    }
};
Scale normalize(const std::vector<double>& v, double floor) {
    return {percentile(v, 0.5), std::max(floor, (percentile(v, 0.9) - percentile(v, 0.1)) / 2.563)};
}
double at_budget(std::vector<double> v, int n) {
    if (v.empty()) return 1e9;
    std::sort(v.begin(), v.end(), std::greater<>());
    if (n <= 0) return std::nextafter(v.front(), INFINITY);
    if (static_cast<size_t>(n) >= v.size()) return v.back();
    return v[n - 1] == v[n] ? std::nextafter(v[n - 1], INFINITY) : v[n - 1];
}
struct Parts {
    std::vector<double> lex, style, linear, tree, anchor, blend;
};
Linear fit_lexical(std::vector<Sparse>& counts, const Rows& rows, const std::vector<U32>& labels,
                   std::string_view mode) {
    if (mode == "plain") return fit_sparse(counts, lex_dim, labels, true);
    const bool term_weight = mode == "weighted" || mode == "balanced-weighted" || mode == "weighted-hardness";
    const bool support_weight = mode == "balanced" || mode == "balanced-weighted";
    const bool hardness = mode == "hardness" || mode == "weighted-hardness";
    if (!term_weight && !support_weight && !hardness) throw std::runtime_error("Unknown lexical fit");
    std::array<Counts, 4> strata{};
    Counts total{};
    std::vector<Counts> df(lex_dim);
    auto band = [](U32 pairs) -> size_t { return (pairs >= 8) + (pairs >= 16) + (pairs >= 32); };
    for (size_t i = 0; i < rows.size(); ++i) {
        U32 y = labels[i];
        ++total[y];
        ++strata[band(rows[i]->support)][y];
        if (term_weight)
            for (auto [j, v] : counts[i]) ++df[j][y];
    }
    std::vector<double> factors(lex_dim, 1), weights;
    if (term_weight) {
        for (size_t j = 0; j < lex_dim; ++j) {
            double a = (df[j][1] + 1.0) / (total[1] + 2.0), b = (df[j][0] + 1.0) / (total[0] + 2.0);
            factors[j] = 0.625 + 0.5 * std::min(4.0, std::abs(std::log(a) - std::log(b)));
        }
        for (auto& row : counts)
            for (auto& [j, v] : row) v *= factors[j];
    }
    if (support_weight) {
        for (auto* row : rows) {
            auto mass = strata[band(row->support)];
            double ratio = (double(mass[0]) + mass[1]) / rows.size() * total[row->label] / mass[row->label];
            weights.push_back(std::clamp(std::sqrt(ratio), 0.5, 2.0));
        }
    }
    if (hardness) {
        // Neither document frequency nor supervised term weights for a held row may use its fold.
        // The difficulty teacher is plain lexical. The final readout can also use supervised weights.
        weights.resize(rows.size());
        for (U32 fold = 0; fold < 3; ++fold) {
            Rows fit, held;
            std::vector<size_t> indices;
            std::vector<U32> y;
            for (size_t i = 0; i < rows.size(); ++i) {
                if (rows[i]->fold != fold) {
                    fit.push_back(rows[i]);
                    y.push_back(labels[i]);
                } else {
                    held.push_back(rows[i]);
                    indices.push_back(i);
                }
            }
            auto fit_x = lexical_counts(fit), held_x = lexical_counts(held);
            auto fold_idf = fit_idf(fit_x);
            weight_tfidf(fit_x, fold_idf);
            weight_tfidf(held_x, fold_idf);
            auto teacher = fit_sparse(fit_x, lex_dim, y, true);
            for (size_t k = 0; k < held.size(); ++k) {
                auto i = indices[k];
                double signed_score = (labels[i] ? 1.0 : -1.0) * sparse_score(teacher, held_x[k]);
                weights[i] = 0.5 + 2.0 / (1 + std::exp(std::clamp(signed_score, -40.0, 40.0)));
            }
        }
    }
    auto head = fit_sparse(counts, lex_dim, labels, true, weights);
    if (term_weight)
        for (size_t j = 0; j < lex_dim; ++j) head.coef[j] *= factors[j];
    return head;
}
} // namespace
void fit_source(const std::vector<Row>& data, bool with_anchor, std::ostream& out, Matrix* audit,
                unsigned workers, std::string_view lexical_fit, int short_share) {
    Rows train, scale, cal;
    for (const auto& r : data) {
        if (r.fold < 3)
            train.push_back(&r);
        else if (r.fold == 3)
            scale.push_back(&r);
        else if (r.fold == 4)
            cal.push_back(&r);
        else
            throw std::runtime_error("Evaluation rows are not accepted by source training");
    }
    if (!with_anchor && (!scale.empty() || !cal.empty()))
        throw std::runtime_error("Unexpected calibration rows for sequence-only training");
    auto reader = fit_reader(train, audit, workers);
    out.write(with_anchor ? "PLSRC001" : "PLRDR001", 8);
    reader.save(out);
    if (!with_anchor) return;
    if (scale.empty() || cal.empty() || std::any_of(data.begin(), data.end(), [](const Row& r) {
            return r.style.size() != 56 || (r.fold >= 3 && r.label != 0);
        }))
        throw std::runtime_error("Full source training needs style and held-out negatives");
    auto counts = lexical_counts(train);
    auto idf = fit_idf(counts);
    weight_tfidf(counts, idf);
    Matrix styles(train.size(), 56);
    std::vector<U32> y;
    for (size_t i = 0; i < train.size(); ++i) {
        y.push_back(train[i]->label);
        std::copy(train[i]->style.begin(), train[i]->style.end(), styles.data.data() + i * 56);
    }
    auto lex = fit_lexical(counts, train, y, lexical_fit);
    for (auto& w : lex.coef) w = static_cast<float>(w); // existing anchor stores FP32 coefficients
    auto style = fit_forest(styles, y, 100, 15, 0.075, 1);
    out.write(reinterpret_cast<const char*>(idf.data()), sizeof(double) * idf.size());
    lex.save(out);
    style.save(out);
    auto parts = [&](const Rows& rows) {
        auto sparse = lexical_counts(rows);
        weight_tfidf(sparse, idf);
        Matrix seq(rows.size(), 33);
        sequence_features(reader.sequence, rows, seq.data);
        Parts p;
        for (size_t i = 0; i < rows.size(); ++i) {
            std::array<double, 56> x;
            std::copy_n(rows[i]->style.begin(), 56, x.begin());
            p.lex.push_back(sparse_score(lex, sparse[i]));
            p.style.push_back(style.predict(x.data()));
            p.linear.push_back(reader.linear.predict(seq.data.data() + 33 * i));
            p.tree.push_back(reader.tree.predict(seq.data.data() + 33 * i));
        }
        return p;
    };
    auto s = parts(scale), c = parts(cal);
    auto ls = normalize(s.lex, 1e-4), ss = normalize(s.style, 1e-4);
    for (auto* p : {&s, &c})
        for (size_t i = 0; i < p->lex.size(); ++i) {
            p->lex[i] = ls.transform(p->lex[i]);
            p->style[i] = ss.transform(p->style[i]);
        }
    auto lex_cut = percentile(c.lex, 0.99, true);
    int parent_budget = 0, fallback = 0;
    std::vector<double> supported;
    for (size_t i = 0; i < cal.size(); ++i) {
        parent_budget += c.lex[i] >= lex_cut;
        if (cal[i]->support >= source_support)
            supported.push_back(anchor_blend(c.lex[i], c.style[i]));
        else
            fallback += c.lex[i] >= lex_cut;
    }
    if (short_share >= 0) {
        std::vector<double> sparse;
        for (size_t i = 0; i < cal.size(); ++i)
            if (cal[i]->support < source_support) sparse.push_back(c.lex[i]);
        int quota = static_cast<int>(std::lround(parent_budget * short_share / 100.0));
        lex_cut = at_budget(sparse, quota);
        fallback = static_cast<int>(std::count_if(sparse.begin(), sparse.end(),
                                                   [&](double x) { return x >= lex_cut; }));
    }
    auto style_cut = at_budget(supported, parent_budget - fallback);
    auto add_anchor = [&](Parts& p, const Rows& rows) {
        for (size_t i = 0; i < rows.size(); ++i)
            p.anchor.push_back(rows[i]->support >= source_support
                                   ? anchor_blend(p.lex[i], p.style[i]) - style_cut
                                   : p.lex[i] - lex_cut);
    };
    add_anchor(s, scale);
    add_anchor(c, cal);
    auto as = normalize(s.anchor, 1e-5), linear_scale = normalize(s.linear, 1e-5),
         tree_scale = normalize(s.tree, 1e-5);
    for (size_t i = 0; i < cal.size(); ++i) {
        double a = as.transform(c.anchor[i]), l = linear_scale.transform(c.linear[i]),
               t = tree_scale.transform(c.tree[i]);
        c.anchor[i] = a;
        c.blend.push_back(sequence_blend(a, l, t));
    }
    for (auto sc : {ls, ss, as, linear_scale, tree_scale}) sc.save(out);
    write_value(out, lex_cut);
    write_value(out, style_cut);
    write_value(out, static_cast<U32>(cal.size()));
    write_value(out, static_cast<U32>(fallback));
    write_value(out, static_cast<U32>(parent_budget));
    write_value(out, static_cast<U32>(std::count_if(supported.begin(), supported.end(),
                                                    [&](double v) { return v >= style_cut; })));
    // Keep the two selected operating rates. They give 39 and 44 alerts on the frozen 4,202-row split.
    for (unsigned reference_budget : {39u, 44u}) {
        double alpha = (reference_budget - 0.5) / 4202.0;
        int budget = static_cast<int>(std::ceil(alpha * cal.size()));
        double shortcut = std::min(as.transform(0), percentile(c.anchor, 1 - alpha, true));
        double strong = at_budget(c.anchor, static_cast<int>(std::nearbyint(0.1 * budget)));
        double floor = percentile(c.anchor, 0.96);
        int direct = 0;
        std::vector<double> eligible;
        for (size_t i = 0; i < cal.size(); ++i) {
            if (c.anchor[i] >= strong)
                ++direct;
            else if (cal[i]->support >= source_support || c.anchor[i] >= floor)
                eligible.push_back(c.blend[i]);
        }
        double cut = at_budget(eligible, budget - direct);
        for (auto v : {shortcut, strong, floor, cut}) write_value(out, v);
        write_value(out, static_cast<U32>(budget));
        U32 alerts = direct + static_cast<U32>(std::count_if(eligible.begin(), eligible.end(),
                                                             [&](double v) { return v >= cut; }));
        if (alerts > static_cast<U32>(budget)) throw std::runtime_error("Calibration budget exceeded");
        write_value(out, alerts);
    }
}
