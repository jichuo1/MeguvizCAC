#include "readers.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace {
constexpr U32 bins = 255, min_leaf = 20;
struct Histogram {
    double gradient = 0, hessian = 0;
    U32 count = 0;
    void subtract(const Histogram& h) {
        gradient -= h.gradient;
        hessian -= h.hessian;
        count -= h.count;
    }
};
struct Split {
    double gain = 0, left_value = 0, right_value = 0;
    U32 feature = 0, bin = 0;
};
struct Leaf {
    U32 node;
    std::vector<U32> rows;
    std::vector<Histogram> hist;
    Split best{};
};

std::vector<double> thresholds(const Matrix& x, U32 c, const std::vector<double>& weights) {
    std::vector<U32> order(x.n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](U32 a, U32 b) { return x(a, c) < x(b, c); });
    std::vector<double> distinct, edges;
    for (U32 i : order)
        if (distinct.empty() || distinct.back() != x(i, c)) distinct.push_back(x(i, c));
    if (distinct.size() <= bins) {
        for (size_t i = 1; i < distinct.size(); ++i) edges.push_back((distinct[i - 1] + distinct[i]) * 0.5);
        return edges;
    }
    std::vector<double> cdf;
    double total = 0;
    for (U32 i : order) {
        total += weights[i];
        cdf.push_back(total);
    }
    for (U32 i = 1; i < bins; ++i) {
        auto rank = (i * (100.0 / bins) / 100.0) * total;
        auto it = std::lower_bound(cdf.begin(), cdf.end(), rank);
        size_t pos = it - cdf.begin();
        double v = x(order[pos], c);
        if (*it - rank <= std::numeric_limits<double>::epsilon() && pos + 1 < order.size())
            v = (v + x(order[pos + 1], c)) * 0.5;
        if (edges.empty() || edges.back() != v) edges.push_back(v);
    }
    return edges;
}

std::vector<Histogram> histogram(const Matrix& x, const std::vector<uint8_t>& binned,
                                 const std::vector<U32>& rows, const std::vector<float>& g,
                                 const std::vector<float>& h) {
    std::vector<Histogram> result(x.dim * bins);
    for (U32 c = 0; c < x.dim; ++c) {
        const auto* column = binned.data() + c * x.n;
        auto* hist = result.data() + c * bins;
        for (U32 i : rows) {
            auto& b = hist[column[i]];
            b.gradient += g[i];
            b.hessian += h[i];
            ++b.count;
        }
    }
    return result;
}

Split best_split(const Leaf& leaf, const std::vector<std::vector<double>>& edges, double value, double l2) {
    Split best;
    if (leaf.rows.size() < 2 * min_leaf) return best;
    double total_g = 0, total_h = 0;
    for (size_t b = 0; b < bins; ++b) {
        total_g += leaf.hist[b].gradient;
        total_h += leaf.hist[b].hessian;
    }
    for (U32 c = 0; c < edges.size(); ++c) {
        double g = 0, h = 0;
        U32 n = 0;
        for (U32 j = 0; j < edges[c].size(); ++j) {
            const auto& b = leaf.hist[c * bins + j];
            n += b.count;
            g += b.gradient;
            h += b.hessian;
            if (n < min_leaf || h < 1e-3) continue;
            if (leaf.rows.size() - n < min_leaf || total_h - h < 1e-3) break;
            double left = -g / (h + l2 + 1e-15), right = -(total_g - g) / (total_h - h + l2 + 1e-15);
            double gain = total_g * value - left * g - right * (total_g - g);
            if (gain > best.gain) best = {gain, left, right, c, j};
        }
    }
    return best;
}
} // namespace

Forest fit_forest(const Matrix& x, const std::vector<U32>& y, U32 iterations, U32 max_leaves, double rate,
                  double l2) {
    const auto positive = std::count(y.begin(), y.end(), 1U);
    if (y.size() != x.n || !positive || positive == y.size() || x.dim == 0 ||
        !std::all_of(x.data.begin(), x.data.end(), [](double v) { return std::isfinite(v); }))
        throw std::runtime_error("Binary tree training requires two classes and finite feature columns");
    const double class_weight[] = {0.5 * x.n / (x.n - positive), 0.5 * x.n / positive};
    std::vector<double> weights(x.n);
    for (size_t i = 0; i < x.n; ++i) weights[i] = class_weight[y[i]];
    Forest forest{0.0};
    std::vector<uint8_t> binned(x.n * x.dim);
    for (U32 c = 0; c < x.dim; ++c) {
        auto& edges = forest.edges.emplace_back(thresholds(x, c, weights));
        for (size_t i = 0; i < x.n; ++i)
            binned[c * x.n + i] =
                static_cast<uint8_t>(std::lower_bound(edges.begin(), edges.end(), x(i, c)) - edges.begin());
    }
    std::vector<double> raw(x.n, forest.base);
    std::vector<float> gradient(x.n), hessian(x.n);
    std::vector<U32> all(x.n);
    std::iota(all.begin(), all.end(), 0);
    for (U32 t = 0; t < iterations; ++t) {
        for (size_t i = 0; i < x.n; ++i) {
            const double e = std::exp(-raw[i]), inv = 1 / (1 + e);
            gradient[i] = static_cast<float>(weights[i] * ((1 - y[i]) - y[i] * e) * inv);
            hessian[i] = static_cast<float>(weights[i] * e * inv * inv);
        }
        auto& tree = forest.trees.emplace_back(1);
        tree[0].count = static_cast<U32>(x.n);
        std::vector<Leaf> leaves;
        leaves.push_back({0, all, histogram(x, binned, all, gradient, hessian)});
        leaves[0].best = best_split(leaves[0], forest.edges, 0, l2);
        while (leaves.size() < max_leaves) {
            auto it = std::max_element(leaves.begin(), leaves.end(),
                                       [](const Leaf& a, const Leaf& b) { return a.best.gain < b.best.gain; });
            if (it->best.gain <= 0) break;
            auto split = it->best;
            U32 left_index = static_cast<U32>(tree.size()), right_index = left_index + 1;
            auto& node = tree[it->node];
            node.feature = split.feature;
            node.bin = split.bin;
            node.left = left_index;
            node.right = right_index;
            Leaf left{left_index}, right{right_index};
            auto* col = binned.data() + split.feature * x.n;
            for (U32 i : it->rows) (col[i] <= split.bin ? left : right).rows.push_back(i);
            tree.emplace_back().value = split.left_value;
            tree.emplace_back().value = split.right_value;
            tree[left_index].count = static_cast<U32>(left.rows.size());
            tree[right_index].count = static_cast<U32>(right.rows.size());
            if (leaves.size() + 1 < max_leaves) {
                auto& small = left.rows.size() < right.rows.size() ? left : right;
                auto& large = left.rows.size() < right.rows.size() ? right : left;
                small.hist = histogram(x, binned, small.rows, gradient, hessian);
                large.hist = std::move(it->hist);
                for (size_t j = 0; j < large.hist.size(); ++j) large.hist[j].subtract(small.hist[j]);
                left.best = best_split(left, forest.edges, split.left_value, l2);
                right.best = best_split(right, forest.edges, split.right_value, l2);
            }
            *it = std::move(left);
            leaves.push_back(std::move(right));
        }
        for (const auto& leaf : leaves) {
            auto& v = tree[leaf.node].value;
            v *= rate;
            for (U32 i : leaf.rows) raw[i] += v;
        }
    }
    return forest;
}

double Forest::predict(const double* x) const {
    double score = base;
    for (const auto& tree : trees) {
        U32 i = 0;
        while (tree[i].feature != UINT32_MAX) {
            const auto& node = tree[i];
            i = x[node.feature] <= edges[node.feature][node.bin] ? node.left : node.right;
        }
        score += tree[i].value;
    }
    return score;
}
void Forest::save(std::ostream& out) const {
    write_value(out, base);
    write_value(out, static_cast<U32>(edges.size()));
    for (const auto& e : edges) {
        write_value(out, static_cast<U32>(e.size()));
        out.write(reinterpret_cast<const char*>(e.data()), sizeof(double) * e.size());
    }
    write_value(out, static_cast<U32>(trees.size()));
    for (const auto& tree : trees) {
        write_value(out, static_cast<U32>(tree.size()));
        for (const auto& node : tree) {
            for (U32 v : {node.feature, node.bin, node.left, node.right, node.count}) write_value(out, v);
            write_value(out, node.value);
        }
    }
}
