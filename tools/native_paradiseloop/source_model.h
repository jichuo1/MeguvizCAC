#pragma once
#include "lexical.h"
#include <algorithm>
#include <cmath>

// PLSRC001 pins this selected policy for both calibration and scoring.
constexpr U32 source_support = 16;
constexpr double correction_limit = 1.25;
inline double anchor_blend(double lex, double style) { return lex + 0.35 * (style - lex); }
inline double sequence_blend(double anchor, double linear, double tree) {
    double z = 0.45 * anchor + 0.30 * linear + 0.25 * tree - 0.22 * std::abs(tree - linear);
    return anchor + std::clamp(z - anchor, -correction_limit, correction_limit);
}

struct SequenceReader {
    Sequence sequence;
    Linear unigram, linear;
    Forest tree;
    void save(std::ostream& out) const;
};
SequenceReader fit_reader(const Rows& rows, Matrix* audit, unsigned workers);
void fit_source(const std::vector<Row>& data, bool with_anchor, std::ostream& out, Matrix* audit,
                unsigned workers, std::string_view lexical_fit = "plain", int short_share = -1);
double percentile(std::vector<double> values, double q, bool higher = false);
