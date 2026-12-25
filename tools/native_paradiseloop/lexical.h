#pragma once
#include "readers.h"
constexpr U32 lex_dim = 65536;
std::vector<Sparse> lexical_counts(const Rows& rows);
std::vector<double> fit_idf(const std::vector<Sparse>& counts);
void weight_tfidf(std::vector<Sparse>& counts, const std::vector<double>& idf);
double sparse_score(const Linear& model, const Sparse& row);
