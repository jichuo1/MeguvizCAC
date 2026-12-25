#include "readers.h"
#include "linear.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace {
double dot(int n, const double* x, int sx, const double* y, int sy) {
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += x[i * sx] * y[i * sy];
    return sum;
}
void axpy(int n, double a, const double* x, int sx, double* y, int sy) {
    for (int i = 0; i < n; ++i) y[i * sy] += a * x[i * sx];
}
// The bundled BLAS callback declares its destination const. TRON passes its writable CG direction.
void scale(int n, double a, const double* x, int sx) {
    auto* dest = const_cast<double*>(x);
    for (int i = 0; i < n; ++i) dest[i * sx] *= a;
}
double norm(int n, const double* x, int sx) { return std::sqrt(dot(n, x, sx, x, sx)); }
} // namespace

Linear fit_sparse(const std::vector<Sparse>& x, U32 dim, const std::vector<U32>& y, bool balanced,
                  const std::vector<double>& sample_weights) {
    if (y.size() != x.size() || x.size() > INT32_MAX || !dim || dim >= INT32_MAX ||
        (!sample_weights.empty() && sample_weights.size() != y.size()))
        throw std::runtime_error("Invalid logistic input");
    std::vector<feature_node> nodes;
    std::size_t count = 2 * x.size();
    for (const auto& row : x) count += row.size();
    nodes.reserve(count);
    std::vector<feature_node*> points;
    std::vector<double> labels(y.begin(), y.end()), weights = sample_weights;
    if (weights.empty()) weights.assign(x.size(), 1.0);
    double class_mass[2] = {};
    for (size_t i = 0; i < x.size(); ++i) {
        if (y[i] > 1 || !std::isfinite(weights[i]) || weights[i] <= 0)
            throw std::runtime_error("Invalid binary logistic label or weight");
        class_mass[y[i]] += weights[i];
        const auto start = nodes.size();
        for (auto [j, v] : x[i]) {
            if (j >= dim || !std::isfinite(v)) throw std::runtime_error("Invalid sparse feature");
            if (v) nodes.push_back({static_cast<int>(j + 1), v});
        }
        nodes.push_back({static_cast<int>(dim + 1), 1.0});
        nodes.push_back({-1, 0});
        points.push_back(nodes.data() + start);
    }
    if (!class_mass[0] || !class_mass[1]) throw std::runtime_error("Logistic training needs both classes");
    double mass = class_mass[0] + class_mass[1];
    double class_weights[] = {0.5 * mass / class_mass[0], 0.5 * mass / class_mass[1]};
    int weight_labels[] = {0, 1};
    problem problem_data{
        static_cast<int>(x.size()), static_cast<int>(dim + 1), labels.data(), points.data(), 1, weights.data()};
    parameter options{};
    options.solver_type = L2R_LR;
    options.eps = 1e-4;
    options.C = 4;
    options.max_iter = 500;
    options.nr_weight = balanced ? 2 : 0;
    options.weight_label = weight_labels;
    options.weight = class_weights;
    if (const char* error = check_parameter(&problem_data, &options)) throw std::runtime_error(error);
    BlasFunctions blas{dot, axpy, scale, norm};
    set_print_string_function([](const char*) {});
    auto* model = train(&problem_data, &options, &blas);
    Linear result{{model->w, model->w + dim}, model->w[dim]};
    free_and_destroy_model(&model);
    return result;
}

Linear fit_standardized(const Matrix& x, const std::vector<U32>& y, const std::vector<U32>& cols) {
    std::vector<double> mu(cols.size()), sd(cols.size());
    std::vector<Sparse> matrix(x.n);
    for (size_t j = 0; j < cols.size(); ++j) {
        for (size_t i = 0; i < x.n; ++i) mu[j] += x(i, cols[j]);
        mu[j] /= x.n;
        double correction = 0;
        for (size_t i = 0; i < x.n; ++i) {
            double d = x(i, cols[j]) - mu[j];
            correction += d;
            sd[j] += d * d;
        }
        double variance = std::max(0.0, (sd[j] - correction * correction / x.n) / x.n);
        double eps = std::numeric_limits<double>::epsilon();
        sd[j] = variance <= x.n * eps * variance + std::pow(x.n * mu[j] * eps, 2) ? 1.0 : std::sqrt(variance);
    }
    for (size_t i = 0; i < x.n; ++i)
        for (U32 j = 0; j < cols.size(); ++j) matrix[i].emplace_back(j, (x(i, cols[j]) - mu[j]) / sd[j]);
    auto model = fit_sparse(matrix, static_cast<U32>(cols.size()), y, true);
    for (size_t j = 0; j < cols.size(); ++j) {
        model.coef[j] /= sd[j];
        model.bias -= mu[j] * model.coef[j];
    }
    return model;
}
double Linear::predict(const double* x) const {
    return bias + std::inner_product(coef.begin(), coef.end(), x, 0.0);
}
void Linear::save(std::ostream& out) const {
    write_value(out, static_cast<U32>(coef.size()));
    write_value(out, bias);
    out.write(reinterpret_cast<const char*>(coef.data()), sizeof(double) * coef.size());
}
