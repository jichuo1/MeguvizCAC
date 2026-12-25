#pragma once
#include "sequence.h"

struct Matrix {
    std::size_t n;
    U32 dim;
    std::vector<double> data;
    Matrix(std::size_t n, U32 dim) : n(n), dim(dim), data(n * dim) {}
    double operator()(std::size_t r, U32 c) const { return data[r * dim + c]; }
};
struct TreeNode {
    U32 feature = UINT32_MAX, bin = 0, left = 0, right = 0, count = 0;
    double value = 0;
};
struct Forest {
    double base;
    std::vector<std::vector<double>> edges;
    std::vector<std::vector<TreeNode>> trees;
    double predict(const double* x) const;
    void save(std::ostream& out) const;
};
Forest fit_forest(const Matrix& x, const std::vector<U32>& y, U32 iterations, U32 max_leaves, double rate,
                  double l2);
struct Linear {
    std::vector<double> coef;
    double bias = 0;
    double predict(const double* x) const;
    void save(std::ostream& out) const;
};
using Sparse = std::vector<std::pair<U32, double>>;
Linear fit_sparse(const std::vector<Sparse>& x, U32 dim, const std::vector<U32>& y, bool balanced,
                  const std::vector<double>& sample_weights = {});
Linear fit_standardized(const Matrix& x, const std::vector<U32>& y, const std::vector<U32>& columns);
