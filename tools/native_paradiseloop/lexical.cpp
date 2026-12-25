#include "lexical.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace {
// MurmurHash3 x86_32 on the UTF-8 bytes of each original character n-gram.
U32 bucket(const char* bytes, size_t n) {
    auto mix = [](U32 k) { return std::rotl(k * 0xcc9e2d51u, 15) * 0x1b873593u; };
    U32 h = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        U32 k;
        std::memcpy(&k, bytes + i, 4);
        h = std::rotl(h ^ mix(k), 13) * 5 + 0xe6546b64u;
    }
    U32 tail = 0;
    for (size_t j = i; j < n; ++j) tail |= U32(static_cast<unsigned char>(bytes[j])) << (8 * (j - i));
    h ^= mix(tail);
    h ^= static_cast<U32>(n);
    h ^= h >> 16;
    h *= 0x85ebca6b;
    h ^= h >> 13;
    h *= 0xc2b2ae35;
    h ^= h >> 16;
    return ((h >> 31) ? 0U - h : h) % lex_dim;
}
bool whitespace(U32 c) {
    return (c >= 9 && c <= 13) || (c >= 28 && c <= 32) || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f ||
           c == 0x3000;
}
void utf8(std::string& s, U32 c) {
    if (c < 0x80) {
        s.push_back(static_cast<char>(c));
        return;
    }
    if (c < 0x800)
        s.push_back(static_cast<char>(0xc0 | (c >> 6)));
    else {
        if (c < 0x10000)
            s.push_back(static_cast<char>(0xe0 | (c >> 12)));
        else {
            s.push_back(static_cast<char>(0xf0 | (c >> 18)));
            s.push_back(static_cast<char>(0x80 | ((c >> 12) & 63)));
        }
        s.push_back(static_cast<char>(0x80 | ((c >> 6) & 63)));
    }
    s.push_back(static_cast<char>(0x80 | (c & 63)));
}
} // namespace
std::vector<Sparse> lexical_counts(const Rows& rows) {
    std::vector<Sparse> result(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& t = rows[i]->text;
        std::string bytes;
        std::vector<size_t> offsets;
        for (size_t j = 0; j < t.size();) {
            U32 c = t[j++];
            if (whitespace(c) && j < t.size() && whitespace(t[j])) {
                do {
                    ++j;
                } while (j < t.size() && whitespace(t[j]));
                c = 32;
            }
            offsets.push_back(bytes.size());
            utf8(bytes, c);
        }
        offsets.push_back(bytes.size());
        std::vector<U32> ids;
        for (size_t start = 0; start + 1 < offsets.size(); ++start) {
            for (size_t n = 1; n <= 3 && start + n < offsets.size(); ++n)
                ids.push_back(bucket(bytes.data() + offsets[start], offsets[start + n] - offsets[start]));
        }
        std::sort(ids.begin(), ids.end());
        for (U32 id : ids) {
            auto& row = result[i];
            if (row.empty() || row.back().first != id)
                row.emplace_back(id, 1);
            else
                ++row.back().second;
        }
    }
    return result;
}
std::vector<double> fit_idf(const std::vector<Sparse>& counts) {
    std::vector<double> idf(lex_dim, 1);
    for (const auto& row : counts)
        for (auto [j, v] : row) ++idf[j];
    for (auto& v : idf) v = std::log((counts.size() + 1.0) / v) + 1;
    return idf;
}
void weight_tfidf(std::vector<Sparse>& counts, const std::vector<double>& idf) {
    for (auto& row : counts) {
        double sum = 0;
        for (auto& [j, v] : row) {
            v = (1 + std::log(v)) * idf[j];
            sum += v * v;
        }
        if (sum) {
            const double norm = std::sqrt(sum);
            for (auto& [j, v] : row) v /= norm;
        }
    }
}
double sparse_score(const Linear& model, const Sparse& row) {
    double sum = 0;
    for (auto [j, v] : row) sum += model.coef[j] * v;
    return model.bias + sum;
}
