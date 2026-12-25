#include "meguviz/text_features.hpp"
#include "meguviz/charlm_v150.hpp"
#include "meguviz/json_min.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <unordered_set>

namespace meguviz {

// ---------------------------------------------------------------------------
// 1. UTF-8 <-> UTF-32 Utilities
// ---------------------------------------------------------------------------

std::vector<uint32_t> utf8_to_u32(std::string_view s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        if (c < 0x80u) {
            out.push_back(c);
            ++i;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < n) {
            uint32_t cp = ((c & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
            out.push_back(cp);
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < n) {
            uint32_t cp = ((c & 0x0Fu) << 12) |
                          ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                          (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
            out.push_back(cp);
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < n) {
            uint32_t cp = ((c & 0x07u) << 18) |
                          ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                          ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                          (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
            out.push_back(cp);
            i += 4;
        } else {
            out.push_back(0xFFFDu);
            ++i;
        }
    }
    return out;
}

static void push_u8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

std::string u32_slice_to_utf8(const std::vector<uint32_t>& cps, size_t start, size_t end) {
    std::string out;
    end = std::min(end, cps.size());
    if (start >= end) return out;
    out.reserve((end - start) * 2);
    for (size_t i = start; i < end; ++i) push_u8(out, cps[i]);
    return out;
}

std::string u32_to_utf8(const std::vector<uint32_t>& cps) {
    return u32_slice_to_utf8(cps, 0, cps.size());
}

// ---------------------------------------------------------------------------
// 2. Unicode Classification & Exact Zero-PII Canonicalizer (`v1.5.0`)
// ---------------------------------------------------------------------------

namespace {

bool is_unicode_ws(uint32_t cp) noexcept {
    if (cp == 0x20 || (cp >= 0x09 && cp <= 0x0D) || cp == 0x1C || cp == 0x1D || cp == 0x1E || cp == 0x1F)
        return true;
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000)
        return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    return false;
}

bool is_ascii_alpha(uint32_t cp) noexcept {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}
bool is_ascii_digit(uint32_t cp) noexcept { return cp >= '0' && cp <= '9'; }
bool is_ascii_alnum(uint32_t cp) noexcept { return is_ascii_alpha(cp) || is_ascii_digit(cp); }

uint32_t ascii_lower(uint32_t cp) noexcept {
    return (cp >= 'A' && cp <= 'Z') ? (cp + 32u) : cp;
}

bool is_cjk(uint32_t cp) noexcept {
    return (cp >= 0x4E00u && cp <= 0x9FFFu) ||
           (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0xF900u && cp <= 0xFAFFu) ||
           (cp >= 0x20000u && cp <= 0x2FA1Fu);
}

bool is_unicode_letter(uint32_t cp) noexcept {
    if (is_ascii_alpha(cp)) return true;
    if (is_cjk(cp)) return true;
    if ((cp >= 0x00C0u && cp <= 0x024Fu && cp != 0x00D7u && cp != 0x00F7u)) return true;
    if ((cp >= 0x0370u && cp <= 0x03FFu) || (cp >= 0x0400u && cp <= 0x052Fu)) return true;
    if ((cp >= 0x3041u && cp <= 0x3096u) || (cp >= 0x30A1u && cp <= 0x30FAu) || cp == 0x30FCu) return true;
    if (cp >= 0xAC00u && cp <= 0xD7A3u) return true;
    if ((cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au)) return true;
    return false;
}

bool is_unicode_number(uint32_t cp) noexcept {
    if (is_ascii_digit(cp)) return true;
    if (cp >= 0xFF10u && cp <= 0xFF19u) return true;
    if (cp >= 0x2460u && cp <= 0x2473u) return true; // ①..⑳
    return false;
}

bool is_py_isalnum(uint32_t cp) noexcept {
    return is_unicode_letter(cp) || is_unicode_number(cp);
}

bool is_cyrillic_or_greek(uint32_t cp) noexcept {
    return (cp >= 0x0400u && cp <= 0x052Fu) || (cp >= 0x0370u && cp <= 0x03FFu);
}

bool is_zero_width(uint32_t cp) noexcept {
    switch (cp) {
        case 0x200Bu: case 0x200Cu: case 0x200Du: case 0x200Eu: case 0x200Fu:
        case 0x2060u: case 0xFEFFu: case 0x00ADu: case 0x034Fu: case 0x061Cu:
            return true;
        default:
            return false;
    }
}

bool is_bidi_override(uint32_t cp) noexcept {
    return (cp >= 0x202Au && cp <= 0x202Eu) || (cp >= 0x2066u && cp <= 0x2069u);
}

uint32_t fold_math_alphanum(uint32_t cp) noexcept {
    if (cp < 0x1D400u || cp > 0x1D7FFu) return 0u;
    if (cp >= 0x1D7CEu && cp <= 0x1D7FFu) return static_cast<uint32_t>('0') + ((cp - 0x1D7CEu) % 10u);
    if (cp <= 0x1D6A3u) {
        uint32_t off = (cp - 0x1D400u) % 52u;
        return (off < 26u) ? (static_cast<uint32_t>('A') + off) : (static_cast<uint32_t>('a') + (off - 26u));
    }
    return 0u;
}

// Exact 214 Kangxi Radicals U+2F00..U+2FD5 -> NFKC CJK Unified Ideographs
static constexpr uint32_t kKangxiMap[214] = {
    0x4E00, 0x4E28, 0x4E36, 0x4E3F, 0x4E59, 0x4E85, 0x4E8C, 0x4EA0, 0x4EBA, 0x513F, 0x5165, 0x516B, 0x5182, 0x5196, 0x51AB, 0x51E0,
    0x51F5, 0x5200, 0x529B, 0x52F9, 0x5315, 0x531A, 0x5338, 0x5341, 0x535C, 0x5369, 0x5382, 0x53B6, 0x53C8, 0x53E3, 0x56D7, 0x571F,
    0x58EB, 0x5902, 0x590A, 0x5915, 0x5927, 0x5973, 0x5B50, 0x5B80, 0x5BF8, 0x5C0F, 0x5C22, 0x5C38, 0x5C6E, 0x5C71, 0x5DDB, 0x5DE5,
    0x5DF1, 0x5DFE, 0x5E72, 0x5E7A, 0x5E7F, 0x5EF4, 0x5EFE, 0x5F0B, 0x5F13, 0x5F50, 0x5F61, 0x5F73, 0x5FC3, 0x6208, 0x6236, 0x624B,
    0x652F, 0x6534, 0x6587, 0x6597, 0x65A4, 0x65B9, 0x65E0, 0x65E5, 0x66F0, 0x6708, 0x6728, 0x6B20, 0x6B62, 0x6B79, 0x6BB3, 0x6BCB,
    0x6BD4, 0x6BDB, 0x6C0F, 0x6C14, 0x6C34, 0x706B, 0x722A, 0x7236, 0x723B, 0x723F, 0x7247, 0x7259, 0x725B, 0x72AC, 0x7384, 0x7389,
    0x74DC, 0x74E6, 0x7518, 0x751F, 0x7528, 0x7530, 0x758B, 0x7592, 0x7676, 0x767D, 0x76AE, 0x76BF, 0x76EE, 0x77DB, 0x77E2, 0x77F3,
    0x793A, 0x79B8, 0x79BE, 0x7A74, 0x7ACB, 0x7AF9, 0x7C73, 0x7CF8, 0x7F36, 0x7F51, 0x7F8A, 0x7FBD, 0x8001, 0x800C, 0x8012, 0x8033,
    0x807F, 0x8089, 0x81E3, 0x81EA, 0x81F3, 0x81FC, 0x820C, 0x821B, 0x821F, 0x826E, 0x8272, 0x8278, 0x864D, 0x866B, 0x8840, 0x884C,
    0x8863, 0x897E, 0x898B, 0x89D2, 0x8A00, 0x8C37, 0x8C46, 0x8C55, 0x8C78, 0x8C9D, 0x8D64, 0x8D70, 0x8DB3, 0x8EAB, 0x8ECA, 0x8F9B,
    0x8FB0, 0x8FB5, 0x9091, 0x9149, 0x91C6, 0x91CC, 0x91D1, 0x9577, 0x9580, 0x961C, 0x96B6, 0x96B9, 0x96E8, 0x9751, 0x975E, 0x9762,
    0x9769, 0x97CB, 0x97ED, 0x97F3, 0x9801, 0x98A8, 0x98DB, 0x98DF, 0x9996, 0x9999, 0x99AC, 0x9AA8, 0x9AD8, 0x9ADF, 0x9B25, 0x9B2F,
    0x9B32, 0x9B3C, 0x9B5A, 0x9CE5, 0x9E75, 0x9E7F, 0x9EA5, 0x9EBB, 0x9EC3, 0x9ECD, 0x9ED1, 0x9EF9, 0x9EFD, 0x9F0E, 0x9F13, 0x9F20,
    0x9F3B, 0x9F4A, 0x9F52, 0x9F8D, 0x9F9C, 0x9FA0
};

uint32_t map_confusable_latin(uint32_t cp) noexcept {
    switch (cp) {
        // Cyrillic lowercase
        case 0x0430u: return 'a'; case 0x0435u: return 'e'; case 0x043Eu: return 'o';
        case 0x0440u: return 'p'; case 0x0441u: return 'c'; case 0x0443u: return 'y';
        case 0x0445u: return 'x'; case 0x0456u: return 'i'; case 0x0458u: return 'j';
        case 0x0455u: return 's'; case 0x0501u: return 'd';
        // Cyrillic uppercase
        case 0x0410u: return 'A'; case 0x0412u: return 'B'; case 0x0415u: return 'E';
        case 0x041Au: return 'K'; case 0x041Cu: return 'M'; case 0x041Du: return 'H';
        case 0x041Eu: return 'O'; case 0x0420u: return 'P'; case 0x0421u: return 'C';
        case 0x0422u: return 'T'; case 0x0425u: return 'X'; case 0x0406u: return 'I';
        case 0x0408u: return 'J'; case 0x0405u: return 'S';
        // Greek lowercase
        case 0x03B1u: return 'a'; case 0x03BFu: return 'o'; case 0x03C1u: return 'p';
        case 0x03BDu: return 'v'; case 0x03BAu: return 'k'; case 0x03C7u: return 'x';
        case 0x03B9u: return 'i'; case 0x03B5u: return 'e';
        // Greek uppercase
        case 0x0391u: return 'A'; case 0x0392u: return 'B'; case 0x0395u: return 'E';
        case 0x0396u: return 'Z'; case 0x0397u: return 'H'; case 0x0399u: return 'I';
        case 0x039Au: return 'K'; case 0x039Cu: return 'M'; case 0x039Du: return 'N';
        case 0x039Fu: return 'O'; case 0x03A1u: return 'P'; case 0x03A4u: return 'T';
        case 0x03A5u: return 'Y'; case 0x03A7u: return 'X';
        default: return 0u;
    }
}

bool is_mention_stop(uint32_t cp) noexcept {
    if (is_unicode_ws(cp)) return true;
    switch (cp) {
        case ',': case 0xFF0Cu: case 0x3002u: case 0xFF01u: case '!':
        case 0xFF1Fu: case '?': case '@': case ':': case 0xFF1Au:
        case '(': case ')': case 0xFF08u: case 0xFF09u:
        case '[': case ']': case 0x3010u: case 0x3011u:
            return true;
        default:
            return false;
    }
}

void append_ascii_to_u32(std::vector<uint32_t>& dst, const char* s) {
    while (*s) dst.push_back(static_cast<uint32_t>(static_cast<unsigned char>(*s++)));
}

// Match `^\s*回[复覆]\s*@[^\s:：]+\s*[:：]\s*`
size_t match_reply_hdr_v150(const std::vector<uint32_t>& cps) {
    size_t i = 0, n = cps.size();
    while (i < n && is_unicode_ws(cps[i])) ++i;
    if (i + 2 > n || cps[i] != 0x56DEu /*回*/ || (cps[i + 1] != 0x590Du /*复*/ && cps[i + 1] != 0x8986u /*覆*/))
        return 0;
    i += 2;
    while (i < n && is_unicode_ws(cps[i])) ++i;
    if (i >= n || cps[i] != '@') return 0;
    ++i;
    size_t name_start = i;
    while (i < n && !is_unicode_ws(cps[i]) && cps[i] != ':' && cps[i] != 0xFF1Au) ++i;
    if (i == name_start) return 0;
    while (i < n && is_unicode_ws(cps[i])) ++i;
    if (i >= n || (cps[i] != ':' && cps[i] != 0xFF1Au)) return 0;
    ++i;
    while (i < n && is_unicode_ws(cps[i])) ++i;
    return i;
}

bool match_u32_ci_at(const std::vector<uint32_t>& cps, size_t pos, const std::vector<uint32_t>& pat) {
    if (pos + pat.size() > cps.size()) return false;
    for (size_t k = 0; k < pat.size(); ++k) {
        if (ascii_lower(cps[pos + k]) != ascii_lower(pat[k])) return false;
    }
    return true;
}

// Exact match for `_CONTACT_ID_PII_RE` from `v11_features.py`:
// `((?:加微|加v|vx|v信|薇信|威信|微信|绿泡泡|扣群|q群|qq群?|交流\d*群|粉丝[群裙]|进[群裙]|君羊|小红书|xhs|助理(?:老师)?|微信号|扣扣|🐧|🛰️)\s*[:：号是]?\s*)[A-Za-z0-9_\-]{5,20}`
std::vector<uint32_t> scrub_contact_id_pii_u32(const std::vector<uint32_t>& cps) {
    static const std::vector<std::vector<uint32_t>> kStaticPrefixes = {
        utf8_to_u32("加微"), utf8_to_u32("加v"), utf8_to_u32("vx"), utf8_to_u32("v信"),
        utf8_to_u32("薇信"), utf8_to_u32("威信"), utf8_to_u32("微信号"), utf8_to_u32("微信"),
        utf8_to_u32("绿泡泡"), utf8_to_u32("扣群"), utf8_to_u32("q群"), utf8_to_u32("qq群"),
        utf8_to_u32("qq"), utf8_to_u32("粉丝群"), utf8_to_u32("粉丝裙"), utf8_to_u32("进群"),
        utf8_to_u32("进裙"), utf8_to_u32("君羊"), utf8_to_u32("小红书"), utf8_to_u32("xhs"),
        utf8_to_u32("助理老师"), utf8_to_u32("助理"), utf8_to_u32("扣扣"),
        utf8_to_u32("🐧"), utf8_to_u32("🛰️"), utf8_to_u32("🛰"),
    };
    static const std::vector<uint32_t> kJiaoLiu = utf8_to_u32("交流");

    std::vector<uint32_t> out;
    out.reserve(cps.size() + 16);
    const size_t n = cps.size();
    size_t i = 0;

    while (i < n) {
        size_t pref_end = 0;

        // Check `交流\d*群`
        if (match_u32_ci_at(cps, i, kJiaoLiu)) {
            size_t j = i + kJiaoLiu.size();
            while (j < n && is_ascii_digit(cps[j])) ++j;
            if (j < n && cps[j] == 0x7FA4u /*群*/) pref_end = j + 1;
        }
        if (pref_end == 0) {
            for (const auto& pat : kStaticPrefixes) {
                if (match_u32_ci_at(cps, i, pat)) {
                    pref_end = i + pat.size();
                    break;
                }
            }
        }

        if (pref_end > i) {
            size_t j = pref_end;
            while (j < n && is_unicode_ws(cps[j])) ++j;
            if (j < n && (cps[j] == ':' || cps[j] == 0xFF1Au || cps[j] == 0x53F7u /*号*/ || cps[j] == 0x662Fu /*是*/)) {
                ++j;
                while (j < n && is_unicode_ws(cps[j])) ++j;
            }
            size_t id_start = j;
            while (j < n && (j - id_start) < 20 &&
                   (is_ascii_alnum(cps[j]) || cps[j] == '_' || cps[j] == '-')) {
                ++j;
            }
            if (j - id_start >= 5) {
                for (size_t k = i; k < id_start; ++k) out.push_back(cps[k]);
                append_ascii_to_u32(out, "<CONTACT_ID>");
                i = j;
                continue;
            }
        }
        out.push_back(cps[i]);
        ++i;
    }
    return out;
}

} // namespace

CanonicalResult canonicalize_zero_pii_v150(std::string_view raw_utf8, int max_chars) {
    auto cps_in = utf8_to_u32(raw_utf8);

    // Step 0 (`v1.5.0` pre-canonicalizer): unbounded reply header & inline @mentions
    std::vector<uint32_t> pre;
    pre.reserve(cps_in.size() + 16);
    size_t pos = 0;
    size_t hdr_len = match_reply_hdr_v150(cps_in);
    if (hdr_len > 0) {
        append_ascii_to_u32(pre, "<REPLY_HDR> ");
        pos = hdr_len;
    }
    while (pos < cps_in.size()) {
        if (cps_in[pos] == '@' && pos + 1 < cps_in.size() && !is_mention_stop(cps_in[pos + 1])) {
            ++pos;
            while (pos < cps_in.size() && !is_mention_stop(cps_in[pos])) ++pos;
            append_ascii_to_u32(pre, "<MENTION>");
        } else {
            pre.push_back(cps_in[pos]);
            ++pos;
        }
    }

    // Step 1 (`v07`): truncate to max_chars*2, detect script mix BEFORE confusable folding
    const size_t cap2 = static_cast<size_t>(std::max(1, max_chars)) * 2;
    if (pre.size() > cap2) pre.resize(cap2);

    bool has_latin_or_cjk = false;
    int cyr_grk_total = 0;
    for (uint32_t cp : pre) {
        if ((cp >= 0x41u && cp <= 0x5Au) || (cp >= 0x61u && cp <= 0x7Au) || (cp >= 0x4E00u && cp <= 0x9FFFu)) {
            has_latin_or_cjk = true;
        } else if (is_cyrillic_or_greek(cp)) {
            ++cyr_grk_total;
        }
    }
    const bool mixed_script_context = has_latin_or_cjk && (cyr_grk_total > 0);

    // Step 2: Single-pass astral + confusable + invisible stripping
    std::vector<uint32_t> out_u32;
    out_u32.reserve(std::min<size_t>(pre.size(), static_cast<size_t>(max_chars)));
    int invisible_cnt = 0;
    float bidi_flag = 0.0f;
    int astral_math_cnt = 0;
    int homoglyph_cnt = 0;
    int cjk_compat_cnt = 0;
    int fullwidth_cnt = 0;
    int astral_emoji_cnt = 0;
    int vis_len = 0;

    for (uint32_t cp : pre) {
        if (is_bidi_override(cp)) {
            bidi_flag = 1.0f;
            ++invisible_cnt;
            continue;
        }
        if (is_zero_width(cp) || (cp >= 0xE0000u && cp <= 0xE007Fu) ||
            (cp >= 0xFE00u && cp <= 0xFE0Fu) || (cp >= 0xE0100u && cp <= 0xE01EFu)) {
            ++invisible_cnt;
            continue;
        }
        uint32_t ma = fold_math_alphanum(cp);
        if (ma != 0u) {
            ++astral_math_cnt;
            out_u32.push_back(ma);
            ++vis_len;
            if (static_cast<int>(out_u32.size()) >= max_chars) break;
            continue;
        }
        if (cp >= 0xFF01u && cp <= 0xFF5Eu) {
            ++fullwidth_cnt;
            out_u32.push_back(cp - 0xFEE0u);
            ++vis_len;
            if (static_cast<int>(out_u32.size()) >= max_chars) break;
            continue;
        }
        if (cp >= 0x2F00u && cp <= 0x2FD5u) {
            ++cjk_compat_cnt;
            out_u32.push_back(kKangxiMap[cp - 0x2F00u]);
            ++vis_len;
            if (static_cast<int>(out_u32.size()) >= max_chars) break;
            continue;
        }
        if ((cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x2F800u && cp <= 0x2FA1Fu)) {
            ++cjk_compat_cnt;
            out_u32.push_back(cp);
            ++vis_len;
            if (static_cast<int>(out_u32.size()) >= max_chars) break;
            continue;
        }
        if (mixed_script_context) {
            uint32_t cf = map_confusable_latin(cp);
            if (cf != 0u) {
                ++homoglyph_cnt;
                out_u32.push_back(cf);
                ++vis_len;
                if (static_cast<int>(out_u32.size()) >= max_chars) break;
                continue;
            }
        }
        if (cp > 0xFFFFu) {
            ++astral_emoji_cnt;
            out_u32.push_back(cp);
            ++vis_len;
            if (static_cast<int>(out_u32.size()) >= max_chars) break;
            continue;
        }
        out_u32.push_back(cp);
        ++vis_len;
        if (static_cast<int>(out_u32.size()) >= max_chars) break;
    }

    // `.strip()` Unicode whitespace
    size_t st = 0;
    while (st < out_u32.size() && is_unicode_ws(out_u32[st])) ++st;
    size_t en = out_u32.size();
    while (en > st && is_unicode_ws(out_u32[en - 1])) --en;
    std::vector<uint32_t> trimmed(out_u32.begin() + static_cast<ptrdiff_t>(st), out_u32.begin() + static_cast<ptrdiff_t>(en));

    // Step 3 (`v130`): scrub contact IDs -> `<CONTACT_ID>`
    auto final_u32 = scrub_contact_id_pii_u32(trimmed);

    const float denom = static_cast<float>(std::max(1, vis_len));
    CanonicalResult res;
    res.clean_u32 = std::move(final_u32);
    res.clean_utf8 = u32_to_utf8(res.clean_u32);
    res.meta.has_reply_hdr = 0.0f;
    res.meta.mention_cnt = 0.0f;
    res.meta.homoglyph_ratio = std::min(1.0f, static_cast<float>(homoglyph_cnt + cjk_compat_cnt) / denom * 5.0f);
    res.meta.invisible_log = std::min(1.0f, static_cast<float>(std::log1p(invisible_cnt)) / 3.0f);
    res.meta.astral_math_ratio = std::min(1.0f, static_cast<float>(astral_math_cnt) / denom * 4.0f);
    res.meta.bidi_flag = bidi_flag;
    res.meta.fullwidth_ratio = std::min(1.0f, static_cast<float>(fullwidth_cnt) / denom * 3.0f);
    res.meta.astral_emoji_log = std::min(1.0f, static_cast<float>(std::log1p(astral_emoji_cnt)) / 3.0f);
    res.meta.spoof_any = (homoglyph_cnt > 0 || invisible_cnt > 0 || astral_math_cnt > 0 || bidi_flag > 0.0f || cjk_compat_cnt > 0) ? 1.0f : 0.0f;
    res.meta.clean_len = static_cast<float>(res.clean_u32.size());
    return res;
}

// ---------------------------------------------------------------------------
// 3. Support Pairs & R0 ApexChar Extractor (`extract_apex_char_batch_v140`)
// ---------------------------------------------------------------------------

float count_distinct_support_pairs_v140(const std::vector<uint32_t>& clean_u32, int max_chars) {
    const size_t n = std::min(clean_u32.size(), static_cast<size_t>(std::max(0, max_chars)));
    if (n < 2) return 0.0f;
    std::unordered_set<uint64_t> pairs;
    pairs.reserve(n);
    uint32_t prev = clean_u32[0];
    bool prev_ok = is_py_isalnum(prev);
    for (size_t i = 1; i < n; ++i) {
        uint32_t ch = clean_u32[i];
        bool ok = is_py_isalnum(ch);
        if (prev_ok && ok) {
            pairs.insert((static_cast<uint64_t>(prev) << 32) | static_cast<uint64_t>(ch));
        }
        prev = ch;
        prev_ok = ok;
    }
    return static_cast<float>(pairs.size());
}

R0FeaturesSingle extract_apex_char_single_v140(
    const CanonicalResult& canon,
    const CompactCharLMV150* charlm,
    int max_chars,
    int head_chars
) {
    R0FeaturesSingle r;
    r.spoof_flag = canon.meta.spoof_any;
    r.support_pairs = count_distinct_support_pairs_v140(canon.clean_u32, 256);

    const int body_cap = std::max(8, max_chars - 2);
    const int h_cap = std::min(head_chars, body_cap - 4);
    const int t_cap = body_cap - h_cap;

    const auto& cl = canon.clean_u32;
    std::vector<uint32_t> trimmed;
    if (static_cast<int>(cl.size()) > body_cap) {
        trimmed.reserve(static_cast<size_t>(body_cap));
        trimmed.insert(trimmed.end(), cl.begin(), cl.begin() + h_cap);
        trimmed.insert(trimmed.end(), cl.end() - t_cap, cl.end());
    } else {
        trimmed = cl;
    }

    const size_t L = trimmed.size() + 2;
    const size_t ml = std::max<size_t>(8, L);
    r.c1.assign(ml, 0);
    r.c2.assign(ml, 0);
    r.c3.assign(ml, 0);
    r.mask.assign(ml, 0.0f);

    std::vector<uint32_t> codes;
    codes.reserve(L);
    codes.push_back(2u); // BOS_CP
    codes.insert(codes.end(), trimmed.begin(), trimmed.end());
    codes.push_back(3u); // EOS_CP

    for (size_t i = 0; i < L; ++i) {
        r.mask[i] = 1.0f;
        uint32_t u1 = (((codes[i] * 2654435761u) >> 20) % static_cast<uint32_t>(kR0B1 - 1)) + 1u;
        r.c1[i] = static_cast<int64_t>(u1);
    }
    if (L >= 2) {
        uint32_t last_u2 = 1u;
        for (size_t i = 0; i + 1 < L; ++i) {
            uint32_t h2 = (codes[i] * 1315423911u) ^ (codes[i + 1] * 2654435761u);
            last_u2 = ((h2 >> 18) % static_cast<uint32_t>(kR0B2 - 1)) + 1u;
            r.c2[i] = static_cast<int64_t>(last_u2);
        }
        r.c2[L - 1] = static_cast<int64_t>(last_u2);
    }
    if (L >= 3) {
        uint32_t last_u3 = 1u;
        for (size_t i = 0; i + 2 < L; ++i) {
            uint32_t h3 = (codes[i] * 1315423911u) ^ (codes[i + 1] * 2654435761u) ^ (codes[i + 2] * 2246822519u);
            last_u3 = ((h3 >> 19) % static_cast<uint32_t>(kR0B3 - 1)) + 1u;
            r.c3[i] = static_cast<int64_t>(last_u3);
        }
        r.c3[L - 2] = static_cast<int64_t>(last_u3);
        r.c3[L - 1] = static_cast<int64_t>(last_u3);
    } else {
        for (size_t i = 0; i < L; ++i) r.c3[i] = r.c1[i];
    }

    // 17-d structural scalars
    const size_t Lf = std::max<size_t>(1, cl.size());
    const size_t bc_len = cl.empty() ? 1 : std::min<size_t>(cl.size(), 512);
    const double inv_l = 1.0 / static_cast<double>(bc_len);

    double cjk = 0, alnum = 0, digits = 0, spaces = 0, newlines = 0;
    double cn_comma = 0, cn_period = 0, cn_colon = 0, cn_semi = 0;
    double emdash = 0, quote_cn = 0, bracket_emo = 0, qmark = 0, exclam = 0;
    std::unordered_set<uint32_t> uniq_cp;
    uniq_cp.reserve(bc_len);

    if (cl.empty()) {
        uniq_cp.insert(0u);
    } else {
        for (size_t i = 0; i < bc_len; ++i) {
            uint32_t cp = cl[i];
            uniq_cp.insert(cp);
            if (cp >= 0x4E00u && cp <= 0x9FFFu) ++cjk;
            if ((cp >= 48 && cp <= 57) || (cp >= 65 && cp <= 90) || (cp >= 97 && cp <= 122)) ++alnum;
            if (cp >= 48 && cp <= 57) ++digits;
            if (cp == 32 || cp == 9) ++spaces;
            if (cp == 10) ++newlines;
            if (cp == 0xFF0Cu || cp == 44) ++cn_comma;
            if (cp == 0x3002u) ++cn_period;
            if (cp == 0xFF1Au || cp == 58) ++cn_colon;
            if (cp == 0xFF1Bu || cp == 59) ++cn_semi;
            if (cp == 0x2014u || cp == 0x2015u) ++emdash;
            if (cp == 0x300Cu || cp == 0x300Du || cp == 0x201Cu || cp == 0x201Du) ++quote_cn;
            if (cp == 91) ++bracket_emo;
            if (cp == 63 || cp == 0xFF1Fu) ++qmark;
            if (cp == 33 || cp == 0xFF01u) ++exclam;
        }
    }

    // `full_cl.strip().endswith("。")`
    double ends_per = 0.0;
    size_t trim_end = cl.size();
    while (trim_end > 0 && is_unicode_ws(cl[trim_end - 1])) --trim_end;
    if (trim_end > 0 && cl[trim_end - 1] == 0x3002u) ends_per = 1.0;

    const double uniq_ratio = static_cast<double>(uniq_cp.size()) * inv_l;

    r.feats[0] = static_cast<float>(std::log1p(static_cast<double>(Lf)) / 6.0);
    r.feats[1] = static_cast<float>(cjk * inv_l);
    r.feats[2] = static_cast<float>(alnum * inv_l);
    r.feats[3] = static_cast<float>(digits * inv_l);
    r.feats[4] = static_cast<float>(spaces * inv_l);
    r.feats[5] = static_cast<float>(std::min(1.0, newlines / 6.0));
    r.feats[6] = static_cast<float>(std::min(1.0, cn_comma * inv_l * 10.0));
    r.feats[7] = static_cast<float>(std::min(1.0, cn_period * inv_l * 10.0));
    r.feats[8] = static_cast<float>(std::min(1.0, cn_colon * 0.25));
    r.feats[9] = static_cast<float>(std::min(1.0, cn_semi * 0.25));
    r.feats[10] = static_cast<float>(std::min(1.0, emdash * 0.25));
    r.feats[11] = static_cast<float>(std::min(1.0, quote_cn * 0.25));
    r.feats[12] = static_cast<float>(std::min(1.0, bracket_emo * 0.25));
    r.feats[13] = static_cast<float>(std::min(1.0, (qmark + exclam) * inv_l * 10.0));
    r.feats[14] = static_cast<float>(ends_per);
    r.feats[15] = static_cast<float>(uniq_ratio);
    r.feats[16] = static_cast<float>(std::min(3.0, static_cast<double>(r.support_pairs) / 32.0));

    if (charlm && charlm->is_loaded()) {
        auto f9 = charlm->extract_9d_u32(cl);
        for (int k = 0; k < 9; ++k) r.feats[kR0StructDim + k] = f9[k];
    } else {
        for (int k = 0; k < 9; ++k) r.feats[kR0StructDim + k] = 0.0f;
    }
    return r;
}

// ---------------------------------------------------------------------------
// 4. Engram Bigram & Trigram Hashers + Spline-Temp LUT
// ---------------------------------------------------------------------------

std::vector<int64_t> make_engram_bigram_ids(const std::vector<int64_t>& token_ids, int buckets) {
    const size_t n = token_ids.size();
    std::vector<int64_t> out(n, 0);
    uint32_t prev = 0;
    const uint32_t mod = static_cast<uint32_t>(std::max(2, buckets - 1));
    for (size_t i = 0; i < n; ++i) {
        uint32_t tid = static_cast<uint32_t>(token_ids[i]);
        uint32_t h = (prev * 1315423911u) ^ (tid * 2654435761u);
        out[i] = static_cast<int64_t>((h % mod) + 1u);
        prev = tid;
    }
    return out;
}

std::vector<int64_t> make_engram_trigram_ids(const std::vector<int64_t>& token_ids, int buckets) {
    const size_t n = token_ids.size();
    std::vector<int64_t> out(n, 0);
    uint32_t p2 = 0, p1 = 0;
    const uint32_t mod = static_cast<uint32_t>(std::max(2, buckets - 1));
    for (size_t i = 0; i < n; ++i) {
        uint32_t tid = static_cast<uint32_t>(token_ids[i]);
        uint32_t h = (p2 * 2246822519u) ^ (p1 * 1315423911u) ^ (tid * 2654435761u);
        out[i] = static_cast<int64_t>((h % mod) + 1u);
        p2 = p1;
        p1 = tid;
    }
    return out;
}

float SplineTempLut::apply(double p) const noexcept {
    if (!valid()) return static_cast<float>(p);
    if (p <= x.front()) return static_cast<float>(y.front());
    if (p >= x.back()) return static_cast<float>(y.back());
    auto it = std::lower_bound(x.begin(), x.end(), p);
    if (it == x.begin()) return static_cast<float>(y.front());
    size_t hi = static_cast<size_t>(it - x.begin());
    size_t lo = hi - 1;
    double dx = x[hi] - x[lo];
    if (dx <= 1e-15) return static_cast<float>(y[lo]);
    double t = (p - x[lo]) / dx;
    return static_cast<float>(y[lo] + t * (y[hi] - y[lo]));
}

// ---------------------------------------------------------------------------
// 5. 56-d Length-Invariant Macro-Stylometry & Commercial Clues (`v11_features.py`)
// ---------------------------------------------------------------------------

namespace {

int char_script_bucket(uint32_t cp) noexcept {
    if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) || (cp >= 0xF900u && cp <= 0xFAFFu)) return 1;
    if ((cp >= 65 && cp <= 90) || (cp >= 97 && cp <= 122)) return 2;
    if (cp >= 48 && cp <= 57) return 3;
    if (cp >= 0x3040u && cp <= 0x30FFu) return 4;
    if (cp >= 0xAC00u && cp <= 0xD7AFu) return 5;
    return 0;
}

size_t count_sub_u32(const std::vector<uint32_t>& text, const std::vector<uint32_t>& pat, bool ci = false) {
    if (pat.empty() || text.size() < pat.size()) return 0;
    size_t cnt = 0;
    size_t i = 0;
    while (i + pat.size() <= text.size()) {
        bool eq = true;
        for (size_t k = 0; k < pat.size(); ++k) {
            uint32_t a = ci ? ascii_lower(text[i + k]) : text[i + k];
            uint32_t b = ci ? ascii_lower(pat[k]) : pat[k];
            if (a != b) { eq = false; break; }
        }
        if (eq) {
            ++cnt;
            i += pat.size();
        } else {
            ++i;
        }
    }
    return cnt;
}

bool contains_any_u32(const std::vector<uint32_t>& text, const std::vector<std::vector<uint32_t>>& pats, bool ci = false) {
    for (const auto& p : pats) {
        if (count_sub_u32(text, p, ci) > 0) return true;
    }
    return false;
}

size_t count_any_u32(const std::vector<uint32_t>& text, const std::vector<std::vector<uint32_t>>& pats, bool ci = false) {
    size_t tot = 0;
    for (const auto& p : pats) tot += count_sub_u32(text, p, ci);
    return tot;
}

std::vector<std::pair<size_t, size_t>> find_quote_spans_u32(const std::vector<uint32_t>& cps, bool long_mode) {
    std::vector<std::pair<size_t, size_t>> spans;
    const size_t n = cps.size();
    const size_t min_inner = long_mode ? 8 : 4;
    const size_t max_inner = long_mode ? 600 : 120;
    size_t i = 0;
    while (i < n) {
        uint32_t c = cps[i];
        if (long_mode && i + 3 <= n && c == '`' && cps[i + 1] == '`' && cps[i + 2] == '`') {
            size_t j = i + 3;
            while (j + 3 <= n && (j - (i + 3)) <= 800) {
                if (cps[j] == '`' && cps[j + 1] == '`' && cps[j + 2] == '`') {
                    if (j - (i + 3) >= 12) {
                        spans.emplace_back(i, j + 3);
                        i = j + 3;
                        goto next_iter;
                    }
                    break;
                }
                ++j;
            }
        }
        if (c == 0x300Cu /*「*/ || c == 0x300Eu /*『*/ || c == 0x201Cu /*“*/ || c == '"' || (!long_mode && c == 0x300Au /*《*/)) {
            size_t j = i + 1;
            while (j < n && (j - (i + 1)) <= max_inner) {
                uint32_t d = cps[j];
                if (long_mode && d == '\n') break;
                bool is_close = (d == 0x300Du /*」*/ || d == 0x300Fu /*』*/ || d == 0x201Du /*”*/ || d == '"' || (!long_mode && d == 0x300Bu /*》*/));
                if (is_close) {
                    if (j - (i + 1) >= min_inner) {
                        spans.emplace_back(i, j + 1);
                        i = j + 1;
                        goto next_iter;
                    }
                    break;
                }
                ++j;
            }
        }
        ++i;
    next_iter:;
    }
    return spans;
}

bool has_quote_intro_u32(const std::vector<uint32_t>& cps, size_t start, size_t end) {
    static const std::vector<std::vector<uint32_t>> kIntros = {
        utf8_to_u32("原文如下"), utf8_to_u32("引用一下"), utf8_to_u32("贴一段"), utf8_to_u32("复制一段"),
        utf8_to_u32("有人发了"), utf8_to_u32("AI生成的"), utf8_to_u32("大模型写的"), utf8_to_u32("ChatGPT说"),
        utf8_to_u32("DeepSeek说"), utf8_to_u32("机翻原文"), utf8_to_u32("原话是"), utf8_to_u32("评论区看到的"),
    };
    end = std::min(end, cps.size());
    if (start >= end) return false;
    std::vector<uint32_t> slice(cps.begin() + static_cast<ptrdiff_t>(start), cps.begin() + static_cast<ptrdiff_t>(end));
    return contains_any_u32(slice, kIntros, false);
}

} // namespace

std::array<float, kStyleFeatDim56> extract_style_features_56d(const CanonicalResult& canon) {
    // Match Python `MeguvizV150CascadeEngine._prep_deep_inputs`: `extract_style_features_56d(clean)`
    // runs `canonicalize_zero_pii_v11` on the already-canonicalized text so `meta` reflects post-clean state!
    auto canon2 = canonicalize_zero_pii_v150(canon.clean_utf8, 8192);
    const auto& cl = canon2.clean_u32;
    const auto& meta = canon2.meta;
    const size_t n_cl = cl.size();

    // Strip Bilibili emotes `\[[^\s\[\]]{1,24}\]`
    std::vector<uint32_t> no_emote;
    no_emote.reserve(n_cl);
    int emote_cnt = 0;
    for (size_t i = 0; i < n_cl; ) {
        if (cl[i] == '[') {
            size_t j = i + 1;
            while (j < n_cl && (j - i - 1) <= 24 && !is_unicode_ws(cl[j]) && cl[j] != '[' && cl[j] != ']') ++j;
            if (j < n_cl && cl[j] == ']' && (j - i - 1) >= 1 && (j - i - 1) <= 24) {
                ++emote_cnt;
                i = j + 1;
                continue;
            }
        }
        no_emote.push_back(cl[i]);
        ++i;
    }

    // Paragraphs split by `\n+`
    std::vector<size_t> p_lens;
    {
        size_t i = 0;
        while (i < no_emote.size()) {
            while (i < no_emote.size() && no_emote[i] == '\n') ++i;
            size_t st = i;
            while (i < no_emote.size() && no_emote[i] != '\n') ++i;
            size_t a = st, b = i;
            while (a < b && is_unicode_ws(no_emote[a])) ++a;
            while (b > a && is_unicode_ws(no_emote[b - 1])) --b;
            if (b > a) p_lens.push_back(b - a);
        }
    }
    const size_t n_paras = std::max<size_t>(1, p_lens.size());
    if (p_lens.empty()) p_lens.push_back(std::max<size_t>(1, no_emote.size()));
    double p_mean = 0.0;
    for (size_t l : p_lens) p_mean += static_cast<double>(l);
    p_mean /= static_cast<double>(p_lens.size());
    double p_var = 0.0;
    for (size_t l : p_lens) { double d = static_cast<double>(l) - p_mean; p_var += d * d; }
    double p_std = std::sqrt(p_var / static_cast<double>(p_lens.size()));
    double para_len_cv = (n_paras >= 2) ? std::min(2.0, p_std / (p_mean + 1e-3)) : 0.0;

    // Quote coverage ratio
    auto q_spans = find_quote_spans_u32(cl, true);
    if (q_spans.empty()) q_spans = find_quote_spans_u32(cl, false);
    size_t quoted_chars = 0;
    for (const auto& [qs, qe] : q_spans) quoted_chars += (qe - qs);
    double quote_ratio = std::min(1.0, static_cast<double>(quoted_chars) / static_cast<double>(std::max<size_t>(1, n_cl)));

    // Single-space normalized text (`norm`) + lowercase compact text (`compact`)
    std::vector<uint32_t> norm;
    norm.reserve(no_emote.size());
    bool in_ws = true;
    for (uint32_t cp : no_emote) {
        if (is_unicode_ws(cp)) {
            if (!in_ws) {
                norm.push_back(' ');
                in_ws = true;
            }
        } else {
            norm.push_back(cp);
            in_ws = false;
        }
    }
    if (!norm.empty() && norm.back() == ' ') norm.pop_back();

    const size_t n_ch = std::max<size_t>(1, norm.size());
    const double per100 = static_cast<double>(n_ch) / 100.0 + 0.5;

    std::vector<uint32_t> compact;
    compact.reserve(norm.size());
    for (uint32_t cp : norm) {
        if (!is_unicode_ws(cp)) compact.push_back(ascii_lower(cp));
    }

    // UTF-8 byte entropy
    std::string norm_utf8 = u32_to_utf8(norm);
    const size_t n_b = std::max<size_t>(1, norm_utf8.size());
    std::array<size_t, 256> b_cnt{};
    for (unsigned char b : norm_utf8) ++b_cnt[b];
    const double inv_nb = 1.0 / static_cast<double>(n_b);
    double entropy = 0.0;
    for (size_t c : b_cnt) {
        if (c > 0) {
            double p = static_cast<double>(c) * inv_nb;
            entropy -= p * std::log2(p);
        }
    }

    // Script composition & switches
    int cjk = 0, ascii_a = 0, digits = 0, kana = 0, hangul = 0, switches = 0;
    int prev_b = 0;
    for (uint32_t cp : norm) {
        int b = char_script_bucket(cp);
        if (b == 1) ++cjk;
        else if (b == 2) ++ascii_a;
        else if (b == 3) ++digits;
        else if (b == 4) ++kana;
        else if (b == 5) ++hangul;
        if ((b == 1 || b == 2 || b == 4 || b == 5) &&
            (prev_b == 1 || prev_b == 2 || prev_b == 4 || prev_b == 5) && b != prev_b) {
            ++switches;
        }
        if (b != 0) prev_b = b;
    }

    // MATTR-64 + burstiness
    double mattr_64 = 0.0, mattr_std = 0.0;
    if (!compact.empty()) {
        if (compact.size() <= 64) {
            std::unordered_set<uint32_t> s(compact.begin(), compact.end());
            mattr_64 = static_cast<double>(s.size()) / static_cast<double>(compact.size());
        } else {
            std::vector<double> vals;
            for (size_t st = 0; st + 64 <= compact.size(); st += 32) {
                std::unordered_set<uint32_t> s(compact.begin() + static_cast<ptrdiff_t>(st), compact.begin() + static_cast<ptrdiff_t>(st + 64));
                vals.push_back(static_cast<double>(s.size()) / 64.0);
            }
            for (double v : vals) mattr_64 += v;
            mattr_64 /= static_cast<double>(vals.size());
            double var = 0.0;
            for (double v : vals) { double d = v - mattr_64; var += d * d; }
            mattr_std = std::sqrt(var / static_cast<double>(vals.size()));
        }
    }

    // Repeat 4-gram ratio
    double rep4_ratio = 0.0;
    if (compact.size() >= 12) {
        struct G4Hash {
            size_t operator()(const std::array<uint32_t, 4>& a) const noexcept {
                uint64_t h = 14695981039346656037ull;
                for (uint32_t x : a) { h ^= x; h *= 1099511628211ull; }
                return static_cast<size_t>(h);
            }
        };
        std::unordered_map<std::array<uint32_t, 4>, int, G4Hash> gc;
        const size_t n_g = compact.size() - 3;
        gc.reserve(n_g);
        for (size_t i = 0; i < n_g; ++i) {
            ++gc[{compact[i], compact[i + 1], compact[i + 2], compact[i + 3]}];
        }
        size_t rep = 0;
        for (const auto& kv : gc) if (kv.second > 1) rep += static_cast<size_t>(kv.second - 1);
        rep4_ratio = std::min(1.0, static_cast<double>(rep) / static_cast<double>(std::max<size_t>(1, n_g)) * 2.5);
    }

    // Head-tail bigram Jaccard drift
    double ht_drift = 0.0;
    if (compact.size() >= 80) {
        const size_t k = std::max<size_t>(24, static_cast<size_t>(static_cast<double>(compact.size()) * 0.35));
        std::unordered_set<uint64_t> bh, bt;
        for (size_t i = 0; i + 1 < k; ++i) bh.insert((static_cast<uint64_t>(compact[i]) << 32) | compact[i + 1]);
        size_t t0 = compact.size() - k;
        for (size_t i = t0; i + 1 < compact.size(); ++i) bt.insert((static_cast<uint64_t>(compact[i]) << 32) | compact[i + 1]);
        if (!bh.empty() && !bt.empty()) {
            size_t inter = 0;
            for (uint64_t bg : bh) if (bt.count(bg)) ++inter;
            size_t uni = bh.size() + bt.size() - inter;
            ht_drift = 1.0 - (static_cast<double>(inter) / static_cast<double>(uni));
        }
    }

    // Structural & punctuation counts
    size_t cjk_spaces = 0;
    for (size_t i = 0; i < no_emote.size(); ) {
        if (no_emote[i] >= 0x4E00u && no_emote[i] <= 0x9FFFu) {
            size_t j = i + 1;
            while (j < no_emote.size() && (no_emote[j] == ' ' || no_emote[j] == '\t')) ++j;
            if (j > i + 1 && j < no_emote.size() && no_emote[j] >= 0x4E00u && no_emote[j] <= 0x9FFFu) {
                ++cjk_spaces;
                i = j + 1;
                continue;
            }
        }
        ++i;
    }

    size_t emdashes = 0;
    for (size_t i = 0; i < norm.size(); ) {
        if (i + 1 < norm.size() && ((norm[i] == 0x2014u && norm[i + 1] == 0x2014u) || (norm[i] == '-' && norm[i + 1] == '-'))) {
            ++emdashes; i += 2;
        } else if (norm[i] == 0x2014u || norm[i] == 0x2013u) {
            ++emdashes; ++i;
        } else {
            ++i;
        }
    }

    size_t colons = 0, commas = 0, periods = 0, q_exc = 0, casual_tone = 0;
    size_t br_l[5] = {}, br_r[5] = {};
    for (size_t i = 0; i < norm.size(); ++i) {
        uint32_t c = norm[i];
        if (c == ':' || c == 0xFF1Au) ++colons;
        if (c == ',' || c == 0xFF0Cu || c == 0x3001u) ++commas;
        if (c == '.' || c == 0x3002u) ++periods;
        if (c == '?' || c == 0xFF1Fu || c == '!' || c == 0xFF01u) ++q_exc;
        if (c == '~' || c == 0xFF5Eu || c == 0x2026u || c == 0x5566u /*啦*/ || c == 0x5462u /*呢*/ ||
            c == 0x5440u /*呀*/ || c == 0x54C7u /*哇*/ || c == 0x54AFu /*咯*/ || c == 0x561Bu /*嘛*/ || c == 0x8349u /*草*/)
            ++casual_tone;
        if (c == '(') ++br_l[0]; else if (c == ')') ++br_r[0];
        else if (c == 0xFF08u) ++br_l[1]; else if (c == 0xFF09u) ++br_r[1];
        else if (c == 0x300Au) ++br_l[2]; else if (c == 0x300Bu) ++br_r[2];
        else if (c == 0x201Cu) ++br_l[3]; else if (c == 0x201Du) ++br_r[3];
        else if (c == '[') ++br_l[4]; else if (c == ']') ++br_r[4];
    }
    casual_tone += count_sub_u32(norm, utf8_to_u32("哈哈"), false);

    size_t tot_br = 0, matched_br = 0;
    for (int k = 0; k < 5; ++k) {
        tot_br += br_l[k] + br_r[k];
        matched_br += 2 * std::min(br_l[k], br_r[k]);
    }
    double punct_closure = tot_br > 0 ? (static_cast<double>(matched_br) / static_cast<double>(tot_br)) : 0.0;

    // Book quotes `《[^》]{1,40}》`
    size_t book_quotes = 0;
    for (size_t i = 0; i < norm.size(); ) {
        if (norm[i] == 0x300Au) {
            size_t j = i + 1;
            while (j < norm.size() && (j - i - 1) <= 40 && norm[j] != 0x300Bu) ++j;
            if (j < norm.size() && norm[j] == 0x300Bu && j > i + 1) {
                ++book_quotes; i = j + 1; continue;
            }
        }
        ++i;
    }

    static const std::vector<std::vector<uint32_t>> kScoreWords = {
        utf8_to_u32("评分"), utf8_to_u32("打分"), utf8_to_u32("星级"), utf8_to_u32("推荐度")
    };
    size_t scorecards = count_any_u32(norm, kScoreWords, false);
    for (size_t i = 0; i < norm.size(); ++i) {
        if (is_ascii_digit(norm[i])) {
            size_t j = i;
            while (j < norm.size() && is_ascii_digit(norm[j])) ++j;
            if (j < norm.size() && norm[j] == '.') {
                ++j;
                while (j < norm.size() && is_ascii_digit(norm[j])) ++j;
            }
            while (j < norm.size() && is_unicode_ws(norm[j])) ++j;
            if (j < norm.size() && norm[j] == '/') {
                ++j;
                while (j < norm.size() && is_unicode_ws(norm[j])) ++j;
                if ((j + 3 <= norm.size() && norm[j] == '1' && norm[j + 1] == '0' && norm[j + 2] == '0') ||
                    (j + 2 <= norm.size() && norm[j] == '1' && norm[j + 1] == '0') ||
                    (j < norm.size() && norm[j] == '5')) {
                    ++scorecards;
                    i = j;
                }
            }
        }
    }

    // List marks, markdown scaffolds, kaomojis, upper_tech
    size_t list_marks = 0;
    for (size_t i = 0; i < no_emote.size(); ++i) {
        bool at_b = (i == 0) || no_emote[i - 1] == '\n' || no_emote[i - 1] == 0xFF0Cu || no_emote[i - 1] == 0x3002u ||
                    no_emote[i - 1] == 0xFF1Bu || no_emote[i - 1] == ';' || is_unicode_ws(no_emote[i - 1]);
        if (!at_b) continue;
        uint32_t c = no_emote[i];
        if (c >= 0x2460u && c <= 0x2469u) { ++list_marks; continue; } // ①..⑩
        if (c >= '1' && c <= '9') {
            size_t j = i + 1;
            if (j < no_emote.size() && is_ascii_digit(no_emote[j])) ++j;
            if (j < no_emote.size() && (no_emote[j] == '.' || no_emote[j] == 0x3001u || no_emote[j] == ')' || no_emote[j] == 0xFF09u)) {
                ++list_marks;
            }
        } else if ((c == '-' || c == 0x2022u || c == '*') && i + 1 < no_emote.size() && is_unicode_ws(no_emote[i + 1])) {
            ++list_marks;
        }
    }

    static const std::vector<std::vector<uint32_t>> kMdWords = {
        utf8_to_u32("首先"), utf8_to_u32("其次"), utf8_to_u32("再次"), utf8_to_u32("最后"),
        utf8_to_u32("总而言之"), utf8_to_u32("综上所述"), utf8_to_u32("值得注意的是"), utf8_to_u32("另一方面"),
        utf8_to_u32("第一、"), utf8_to_u32("第一."), utf8_to_u32("第一："), utf8_to_u32("第一:"),
        utf8_to_u32("第二、"), utf8_to_u32("第二."), utf8_to_u32("第二："), utf8_to_u32("第二:"),
        utf8_to_u32("第三、"), utf8_to_u32("第三."), utf8_to_u32("第三："), utf8_to_u32("第三:"),
    };
    size_t md_scaffolds = 0;
    for (size_t i = 0; i < no_emote.size(); ++i) {
        if (i == 0 || no_emote[i - 1] == '\n') {
            size_t j = i;
            while (j < no_emote.size() && (no_emote[j] == ' ' || no_emote[j] == '\t')) ++j;
            if (j < no_emote.size() && no_emote[j] == '#') {
                size_t k = j;
                while (k < no_emote.size() && k - j < 4 && no_emote[k] == '#') ++k;
                if (k < no_emote.size() && is_unicode_ws(no_emote[k])) { ++md_scaffolds; continue; }
            }
            if (j + 2 < no_emote.size() && no_emote[j] == '*' && no_emote[j + 1] == '*') {
                ++md_scaffolds; continue;
            }
            for (const auto& w : kMdWords) {
                if (match_u32_ci_at(no_emote, j, w)) { ++md_scaffolds; break; }
            }
        }
    }

    size_t kaomojis = 0;
    for (size_t i = 0; i < no_emote.size(); ) {
        uint32_t c = no_emote[i];
        if (c == '(' || c == '[' || c == 0xFF08u || c == 0x3010u) {
            size_t j = i + 1;
            bool ok = true;
            while (j < no_emote.size() && (j - i - 1) <= 12) {
                uint32_t d = no_emote[j];
                if (d == ')' || d == ']' || d == 0xFF09u || d == 0x3011u) {
                    if (ok && (j - i - 1) >= 2) { ++kaomojis; i = j + 1; goto next_k; }
                    break;
                }
                if (d == '(' || d == ')' || d == '\n' || (d >= 0x4E00u && d <= 0x9FFFu) || is_ascii_alnum(d)) {
                    ok = false; break;
                }
                ++j;
            }
        }
        ++i;
    next_k:;
    }

    size_t upper_tech = 0;
    for (size_t i = 0; i < norm.size(); ) {
        bool word_start = (i == 0) || (!is_ascii_alnum(norm[i - 1]) && norm[i - 1] != '_');
        if (word_start && norm[i] >= 'A' && norm[i] <= 'Z') {
            size_t j = i + 1;
            while (j < norm.size() && ((norm[j] >= 'A' && norm[j] <= 'Z') || is_ascii_digit(norm[j]) || norm[j] == '_')) ++j;
            bool word_end = (j == norm.size()) || (!is_ascii_alnum(norm[j]) && norm[j] != '_');
            size_t wlen = j - i;
            if (word_end && wlen >= 2 && wlen <= 13) ++upper_tech;
            i = j;
        } else {
            ++i;
        }
    }

    // Sentences split by `[。！？!?；;\n]+`
    std::vector<size_t> s_lens;
    {
        auto is_sent_sep = [](uint32_t cp) {
            return cp == 0x3002u || cp == 0xFF01u || cp == 0xFF1Fu || cp == '!' || cp == '?' || cp == 0xFF1Bu || cp == ';' || cp == '\n';
        };
        size_t i = 0;
        while (i < no_emote.size()) {
            while (i < no_emote.size() && is_sent_sep(no_emote[i])) ++i;
            size_t st = i;
            while (i < no_emote.size() && !is_sent_sep(no_emote[i])) ++i;
            size_t a = st, b = i;
            while (a < b && is_unicode_ws(no_emote[a])) ++a;
            while (b > a && is_unicode_ws(no_emote[b - 1])) --b;
            if (b > a) s_lens.push_back(b - a);
        }
    }
    const size_t n_sents = std::max<size_t>(1, s_lens.size());
    if (s_lens.empty()) s_lens.push_back(n_ch);
    double s_mean = 0.0;
    for (size_t l : s_lens) s_mean += static_cast<double>(l);
    s_mean /= static_cast<double>(s_lens.size());
    double s_var = 0.0;
    for (size_t l : s_lens) { double d = static_cast<double>(l) - s_mean; s_var += d * d; }
    double s_std = std::sqrt(s_var / static_cast<double>(s_lens.size()));
    double sent_cv = std::min(2.0, s_std / (s_mean + 1e-3));

    // Commercial / Promo pure-text clues (8-d)
    static const std::vector<std::vector<uint32_t>> kPromoPrice = {
        utf8_to_u32("券后"), utf8_to_u32("领券"), utf8_to_u32("领劵"), utf8_to_u32("到手价"),
        utf8_to_u32("史低"), utf8_to_u32("直降"), utf8_to_u32("百亿补贴"), utf8_to_u32("国补"),
        utf8_to_u32("秒杀价"), utf8_to_u32("折合"), utf8_to_u32("神券"), utf8_to_u32("优惠券"),
        utf8_to_u32("优惠劵"), utf8_to_u32("返佣"), utf8_to_u32("蓝链"), utf8_to_u32("蓝色文字"),
        utf8_to_u32("小蓝字"), utf8_to_u32("置顶链接"), utf8_to_u32("评论区置顶"), utf8_to_u32("凑单"),
        utf8_to_u32("抄作业")
    };
    static const std::vector<std::vector<uint32_t>> kPromoCta = {
        utf8_to_u32("关注一下"), utf8_to_u32("求关注"), utf8_to_u32("互关"), utf8_to_u32("互粉"),
        utf8_to_u32("点个关注"), utf8_to_u32("私信领"), utf8_to_u32("私信发"), utf8_to_u32("私信我"),
        utf8_to_u32("思信"), utf8_to_u32("滴我"), utf8_to_u32("免费领"), utf8_to_u32("戳我主页"),
        utf8_to_u32("看我主页"), utf8_to_u32("主页置顶"), utf8_to_u32("主页橱窗"), utf8_to_u32("简介自取"),
        utf8_to_u32("加微"), utf8_to_u32("加v"), utf8_to_u32("vx"), utf8_to_u32("薇信"),
        utf8_to_u32("威信"), utf8_to_u32("绿泡泡"), utf8_to_u32("扣群"), utf8_to_u32("粉丝群"),
        utf8_to_u32("粉丝裙"), utf8_to_u32("进群"), utf8_to_u32("进裙"), utf8_to_u32("君羊"),
        utf8_to_u32("公众号"), utf8_to_u32("公粽号"), utf8_to_u32("工种号"), utf8_to_u32("功重号"),
        utf8_to_u32("接单"), utf8_to_u32("代做"), utf8_to_u32("晚八点"), utf8_to_u32("手慢无"),
        utf8_to_u32("冲就完了"), utf8_to_u32("🐧"), utf8_to_u32("🍠"), utf8_to_u32("<CONTACT_ID>")
    };
    static const std::vector<std::vector<uint32_t>> kPromoShill = {
        utf8_to_u32("亲测有效"), utf8_to_u32("亲测好用"), utf8_to_u32("闭眼入"), utf8_to_u32("闭眼冲"),
        utf8_to_u32("无脑入"), utf8_to_u32("无脑冲"), utf8_to_u32("入手不亏"), utf8_to_u32("回购第"),
        utf8_to_u32("已经回购"), utf8_to_u32("不踩雷"), utf8_to_u32("早买早享受"), utf8_to_u32("性价比无敌"),
        utf8_to_u32("质感封神"), utf8_to_u32("良心推荐"), utf8_to_u32("强烈安利"), utf8_to_u32("真心安利"),
        utf8_to_u32("强烈建议入手")
    };
    static const std::vector<std::vector<uint32_t>> kPromoKdb = {
        utf8_to_u32("课代表"), utf8_to_u32("省流总结"), utf8_to_u32("空降")
    };
    static const std::vector<std::vector<uint32_t>> kPromoEnSelf = {
        utf8_to_u32("check my channel"), utf8_to_u32("subscribe to my"), utf8_to_u32("please support"),
        utf8_to_u32("new to bilibili"), utf8_to_u32("my artwork"), utf8_to_u32("follow my channel")
    };
    static const std::vector<std::vector<uint32_t>> kOsUrl = {
        utf8_to_u32("github.com"), utf8_to_u32("gitee.com"), utf8_to_u32("arxiv.org"), utf8_to_u32("huggingface.co"),
        utf8_to_u32("docs.python.org"), utf8_to_u32("pytorch.org"), utf8_to_u32("wikipedia.org"),
        utf8_to_u32("zhihu.com/question"), utf8_to_u32("stackoverflow.com"),
        utf8_to_u32("开源仓库"), utf8_to_u32("开源项目"), utf8_to_u32("官方文档")
    };
    static const std::vector<std::vector<uint32_t>> kCommUrl = {
        utf8_to_u32("taobao.com"), utf8_to_u32("tmall.com"), utf8_to_u32("jd.com"), utf8_to_u32("pinduoduo.com"),
        utf8_to_u32("yangkeduo.com"), utf8_to_u32("goofish.com"), utf8_to_u32("1688.com"), utf8_to_u32("tb.cn"),
        utf8_to_u32("u.jd.com"), utf8_to_u32("pan.quark.cn"), utf8_to_u32("pan.baidu.com"),
        utf8_to_u32("拼多多"), utf8_to_u32("京东自营"), utf8_to_u32("淘宝搜"), utf8_to_u32("天猫超市"), utf8_to_u32("闲鱼同款")
    };

    size_t p_price = count_any_u32(cl, kPromoPrice, false);
    size_t p_sku = 0;
    size_t p_cta = count_any_u32(cl, kPromoCta, true);
    size_t p_shill = count_any_u32(cl, kPromoShill, false);
    double p_kdb = contains_any_u32(cl, kPromoKdb, false) ? 1.0 : 0.0;
    double p_en_self = contains_any_u32(cl, kPromoEnSelf, true) ? 1.0 : 0.0;
    double has_os_url = contains_any_u32(cl, kOsUrl, true) ? 1.0 : 0.0;
    double has_comm_url = contains_any_u32(cl, kCommUrl, true) ? 1.0 : 0.0;

    auto rate = [&](double cnt) -> float {
        return static_cast<float>(std::min(1.5, std::log1p(cnt / per100) / 2.0));
    };

    std::array<float, kStyleFeatDim56> f{};
    f[0]  = static_cast<float>(std::min(1.8, std::log1p(static_cast<double>(n_ch)) / 6.0));
    f[1]  = static_cast<float>(std::min(1.8, std::log1p(static_cast<double>(n_b)) / 6.5));
    f[2]  = static_cast<float>(std::min(1.0, entropy / 8.0));
    f[3]  = static_cast<float>(mattr_64);
    f[4]  = static_cast<float>(static_cast<double>(cjk) / static_cast<double>(n_ch));
    f[5]  = static_cast<float>(static_cast<double>(ascii_a) / static_cast<double>(n_ch));
    f[6]  = static_cast<float>(static_cast<double>(digits) / static_cast<double>(n_ch));
    f[7]  = static_cast<float>(static_cast<double>(kana) / static_cast<double>(n_ch));
    f[8]  = static_cast<float>(static_cast<double>(hangul) / static_cast<double>(n_ch));
    f[9]  = static_cast<float>(std::min(1.0, static_cast<double>(switches) / static_cast<double>(n_ch) * 6.0));
    f[10] = static_cast<float>(std::min(1.0, static_cast<double>(cjk_spaces) / std::max(1.0, static_cast<double>(n_ch) / 10.0)));
    f[11] = rate(static_cast<double>(emdashes));
    f[12] = rate(static_cast<double>(colons));
    f[13] = static_cast<float>(punct_closure);
    f[14] = rate(static_cast<double>(book_quotes));
    f[15] = rate(static_cast<double>(scorecards));
    f[16] = rate(static_cast<double>(list_marks));
    f[17] = static_cast<float>(has_os_url);
    f[18] = static_cast<float>(std::min(1.0, std::log1p(static_cast<double>(emote_cnt)) / 2.5));
    f[19] = rate(static_cast<double>(kaomojis));
    f[20] = meta.has_reply_hdr;
    f[21] = static_cast<float>(std::min(1.5, std::log1p(static_cast<double>(n_sents)) / 3.5));
    f[22] = static_cast<float>(std::min(1.5, std::log1p(s_mean) / 5.0));
    f[23] = static_cast<float>(std::min(1.5, std::log1p(s_std) / 4.5));
    f[24] = static_cast<float>(std::min(1.0, static_cast<double>(commas) / static_cast<double>(commas + periods + 1)));
    f[25] = rate(static_cast<double>(q_exc));
    f[26] = rate(static_cast<double>(casual_tone));
    f[27] = rate(static_cast<double>(upper_tech));
    f[28] = meta.invisible_log;
    f[29] = meta.homoglyph_ratio;
    f[30] = meta.fullwidth_ratio;
    f[31] = meta.astral_math_ratio;
    f[32] = meta.bidi_flag;
    f[33] = meta.spoof_any;
    f[34] = std::min(1.0f, meta.mention_cnt / 3.0f);
    f[35] = quote_ratio > 0.02 ? 1.0f : 0.0f;
    f[36] = static_cast<float>(quote_ratio);
    f[37] = meta.astral_emoji_log;
    f[38] = static_cast<float>(std::min(1.0, static_cast<double>(emote_cnt) / std::max(1.0, static_cast<double>(n_ch) / 15.0)));
    f[39] = has_quote_intro_u32(cl, 0, cl.size()) ? 1.0f : 0.0f;
    f[40] = static_cast<float>(std::min(1.5, std::log1p(static_cast<double>(n_paras)) / 2.5));
    f[41] = static_cast<float>(std::min(1.5, para_len_cv));
    f[42] = static_cast<float>(std::min(1.5, sent_cv));
    f[43] = static_cast<float>(std::min(1.0, mattr_std * 5.0));
    f[44] = static_cast<float>(ht_drift);
    f[45] = static_cast<float>(rep4_ratio);
    f[46] = rate(static_cast<double>(md_scaffolds));
    f[47] = static_cast<float>(std::min(1.0, (n_ch > 256 ? 1.0 : 0.0) * std::log1p(static_cast<double>(n_ch > 256 ? (n_ch - 256) : 0)) / 7.0));
    f[48] = rate(static_cast<double>(p_price));
    f[49] = static_cast<float>(std::min(1.0, static_cast<double>(p_sku) / 3.0));
    f[50] = rate(static_cast<double>(p_cta));
    f[51] = rate(static_cast<double>(p_shill));
    f[52] = static_cast<float>(p_kdb);
    f[53] = static_cast<float>(has_comm_url);
    f[54] = static_cast<float>(p_en_self);
    f[55] = static_cast<float>(std::max(0.0, has_comm_url - has_os_url));
    return f;
}

// ---------------------------------------------------------------------------
// 6. Paragraph & Sentence-Boundary-Aware Overlap-Save Chunker (`plan_long_chunks_v11`)
// ---------------------------------------------------------------------------

std::vector<LongChunkV11> plan_long_chunks_v11(
    const CanonicalResult& canon,
    int target_chars,
    int stride_chars,
    int max_chunks
) {
    const auto& cl = canon.clean_u32;
    const int n = static_cast<int>(cl.size());
    std::vector<LongChunkV11> chunks;
    if (n == 0) return chunks;

    auto q_spans = find_quote_spans_u32(cl, true);
    if (q_spans.empty()) q_spans = find_quote_spans_u32(cl, false);

    auto quote_overlap_frac = [&](int st, int en) -> double {
        if (en <= st || q_spans.empty()) return 0.0;
        int ov = 0;
        for (const auto& [qs, qe] : q_spans) {
            int a = std::max(st, static_cast<int>(qs));
            int b = std::min(en, static_cast<int>(qe));
            if (b > a) ov += (b - a);
        }
        return std::min(1.0, static_cast<double>(ov) / static_cast<double>(en - st));
    };

    auto snap_end = [&](int start, int ideal_end) -> int {
        if (ideal_end >= n) return n;
        int lo = std::max(start + 80, ideal_end - 45);
        int hi = std::min(n, ideal_end + 45);
        int best_pos = -1, best_dist = 1000000000;
        // Pass 1: paragraph break `\n+`
        for (int p = lo; p < hi; ) {
            if (cl[static_cast<size_t>(p)] == '\n') {
                while (p < hi && cl[static_cast<size_t>(p)] == '\n') ++p;
                int dist = std::abs(p - ideal_end);
                if (dist < best_dist) { best_dist = dist; best_pos = p; }
            } else {
                ++p;
            }
        }
        if (best_pos != -1) return best_pos;
        // Pass 2: sentence boundary `[。！？!?；;]`
        for (int p = lo; p < hi; ++p) {
            uint32_t c = cl[static_cast<size_t>(p)];
            if (c == 0x3002u || c == 0xFF01u || c == 0xFF1Fu || c == '!' || c == '?' || c == 0xFF1Bu || c == ';') {
                int cand = p + 1;
                int dist = std::abs(cand - ideal_end);
                if (dist < best_dist) { best_dist = dist; best_pos = cand; }
            }
        }
        return (best_pos != -1) ? best_pos : ideal_end;
    };

    std::vector<std::pair<int, int>> raw_spans;
    if (n <= target_chars + 45) {
        raw_spans.emplace_back(0, n);
    } else {
        int st = 0;
        while (st < n && static_cast<int>(raw_spans.size()) < max_chunks) {
            int en = snap_end(st, st + target_chars);
            raw_spans.emplace_back(st, en);
            if (en >= n) break;
            int next_st = std::max(st + 64, std::min(en - 32, st + stride_chars));
            if (n - next_st < 70 && !raw_spans.empty()) {
                if (n - st <= target_chars + 110) {
                    raw_spans.back() = {st, n};
                    break;
                }
                next_st = std::max(st + 64, n - target_chars);
            }
            st = next_st;
        }
    }

    const double log_m = std::min(1.5, std::log1p(static_cast<double>(raw_spans.size())) / 3.0);
    chunks.reserve(raw_spans.size());
    for (size_t idx = 0; idx < raw_spans.size(); ++idx) {
        int st = raw_spans[idx].first;
        int en = raw_spans[idx].second;
        LongChunkV11 lc;
        lc.chunk_idx = static_cast<int>(idx);
        lc.start_char = st;
        lc.end_char = en;
        lc.canon.clean_u32.assign(cl.begin() + st, cl.begin() + en);
        lc.canon.clean_utf8 = u32_to_utf8(lc.canon.clean_u32);
        lc.canon.meta = canon.meta;
        lc.canon.meta.clean_len = static_cast<float>(en - st);

        double q_frac = quote_overlap_frac(st, en);
        size_t ctx_st = static_cast<size_t>(std::max(0, st - 40));
        double has_q_intro = (has_quote_intro_u32(cl, ctx_st, static_cast<size_t>(en)) && q_frac > 0.15) ? 1.0 : 0.0;
        lc.chunk_meta = {
            static_cast<float>(static_cast<double>(st) / static_cast<double>(std::max(1, n))),
            static_cast<float>(static_cast<double>(en) / static_cast<double>(std::max(1, n))),
            static_cast<float>(log_m),
            static_cast<float>(q_frac),
            static_cast<float>(has_q_intro),
            static_cast<float>(std::min(1.5, static_cast<double>(en - st) / static_cast<double>(std::max(1, target_chars)))),
        };
        chunks.push_back(std::move(lc));
    }
    return chunks;
}

// ---------------------------------------------------------------------------
// 7. Pure C++20 HuggingFace ByteLevel BPE Tokenizer (`bili_picky_bpe_12k.json`)
// ---------------------------------------------------------------------------

void BiliPickyBPETokenizer::init_byte_to_unicode() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;

    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(extra++);
        std::string s;
        push_u8(s, cp);
        byte_to_uni_[static_cast<size_t>(b)] = std::move(s);
    }
}

bool BiliPickyBPETokenizer::load_file(const std::string& json_path, std::string* err_out) {
    loaded_ = false;
    specials_.clear();
    vocab_.clear();
    merge_ranks_.clear();
    init_byte_to_unicode();

    std::ifstream f(json_path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err_out) *err_out = "Failed to open BPE tokenizer JSON: " + json_path;
        return false;
    }
    std::streamsize sz = f.tellg();
    f.seekg(0, std::ios::beg);
    std::string raw(static_cast<size_t>(sz), '\0');
    if (!f.read(raw.data(), sz)) {
        if (err_out) *err_out = "Failed to read BPE tokenizer JSON: " + json_path;
        return false;
    }

    JsonValue root;
    try {
        root = parse_json(raw);
    } catch (const std::exception& ex) {
        if (err_out) *err_out = std::string("BPE JSON parse error: ") + ex.what();
        return false;
    }

    if (const auto* added = root.find("added_tokens"); added && added->is_array()) {
        for (const auto& item : added->as_array()) {
            const auto* id_v = item.find("id");
            const auto* ct_v = item.find("content");
            if (id_v && ct_v && ct_v->is_string()) {
                SpecialTok st;
                st.id = id_v->as_int(0);
                st.cps = utf8_to_u32(ct_v->as_string());
                if (ct_v->as_string() == "<PAD>") pad_id_ = st.id;
                else if (ct_v->as_string() == "<BOS>") bos_id_ = st.id;
                else if (ct_v->as_string() == "<EOS>") eos_id_ = st.id;
                else if (ct_v->as_string() == "<SEP>") sep_id_ = st.id;
                else if (ct_v->as_string() == "<UNK>") unk_id_ = st.id;
                specials_.push_back(std::move(st));
            }
        }
        std::sort(specials_.begin(), specials_.end(), [](const SpecialTok& a, const SpecialTok& b) {
            return a.cps.size() > b.cps.size();
        });
    }

    const auto* model = root.find("model");
    if (!model || !model->is_object()) {
        if (err_out) *err_out = "BPE JSON missing 'model' object";
        return false;
    }
    const auto* vocab_v = model->find("vocab");
    if (!vocab_v || !vocab_v->is_object()) {
        if (err_out) *err_out = "BPE JSON missing 'model.vocab'";
        return false;
    }
    vocab_.reserve(vocab_v->as_object().size() * 2);
    for (const auto& [k, v] : vocab_v->as_object()) {
        vocab_[k] = v.as_int(0);
    }

    if (const auto* merges_v = model->find("merges"); merges_v && merges_v->is_array()) {
        const auto& marr = merges_v->as_array();
        merge_ranks_.reserve(marr.size() * 2);
        int32_t rank = 0;
        for (const auto& entry : marr) {
            std::string key;
            if (entry.is_array() && entry.as_array().size() == 2) {
                key = entry.as_array()[0].as_string();
                key.push_back('\x1F');
                key += entry.as_array()[1].as_string();
            } else if (entry.is_string()) {
                const auto& ms = entry.as_string();
                size_t sp = ms.find(' ');
                if (sp != std::string::npos) {
                    key = ms.substr(0, sp);
                    key.push_back('\x1F');
                    key += ms.substr(sp + 1);
                }
            }
            if (!key.empty()) merge_ranks_[std::move(key)] = rank++;
        }
    }

    loaded_ = true;
    return true;
}

void BiliPickyBPETokenizer::encode_segment_bpe(
    const std::vector<uint32_t>& cps,
    int seg_start,
    int seg_end,
    std::vector<int64_t>& out_ids,
    std::vector<std::pair<int, int>>& out_offsets
) const {
    // Exact GPT-2 ByteLevel pre-tokenizer regex:
    // `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
    int i = seg_start;
    while (i < seg_end) {
        int tok_st = i;
        int tok_en = i;

        // Branch 1: English contractions `'s|'t|'re|'ve|'m|'ll|'d`
        if (cps[static_cast<size_t>(i)] == '\'' && i + 1 < seg_end) {
            uint32_t c1 = cps[static_cast<size_t>(i + 1)];
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                tok_en = i + 2;
            } else if (i + 2 < seg_end) {
                uint32_t c2 = cps[static_cast<size_t>(i + 2)];
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    tok_en = i + 3;
                }
            }
        }

        if (tok_en == tok_st) {
            int j = i;
            bool lead_sp = (cps[static_cast<size_t>(j)] == ' ');
            if (lead_sp && j + 1 < seg_end) {
                uint32_t nxt = cps[static_cast<size_t>(j + 1)];
                if (is_unicode_letter(nxt)) {
                    ++j;
                    while (j < seg_end && is_unicode_letter(cps[static_cast<size_t>(j)])) ++j;
                    tok_en = j;
                } else if (is_unicode_number(nxt)) {
                    ++j;
                    while (j < seg_end && is_unicode_number(cps[static_cast<size_t>(j)])) ++j;
                    tok_en = j;
                } else if (!is_unicode_ws(nxt)) {
                    ++j;
                    while (j < seg_end && !is_unicode_ws(cps[static_cast<size_t>(j)]) &&
                           !is_unicode_letter(cps[static_cast<size_t>(j)]) && !is_unicode_number(cps[static_cast<size_t>(j)]))
                        ++j;
                    tok_en = j;
                }
            }
            if (tok_en == tok_st) {
                uint32_t c = cps[static_cast<size_t>(i)];
                if (is_unicode_letter(c)) {
                    j = i + 1;
                    while (j < seg_end && is_unicode_letter(cps[static_cast<size_t>(j)])) ++j;
                    tok_en = j;
                } else if (is_unicode_number(c)) {
                    j = i + 1;
                    while (j < seg_end && is_unicode_number(cps[static_cast<size_t>(j)])) ++j;
                    tok_en = j;
                } else if (!is_unicode_ws(c)) {
                    j = i + 1;
                    while (j < seg_end && !is_unicode_ws(cps[static_cast<size_t>(j)]) &&
                           !is_unicode_letter(cps[static_cast<size_t>(j)]) && !is_unicode_number(cps[static_cast<size_t>(j)]))
                        ++j;
                    tok_en = j;
                } else {
                    // `\s+(?!\S)|\s+`
                    j = i + 1;
                    while (j < seg_end && is_unicode_ws(cps[static_cast<size_t>(j)])) ++j;
                    if (j < seg_end && (j - i) > 1) {
                        tok_en = j - 1; // keep last space for next word!
                    } else {
                        tok_en = j;
                    }
                }
            }
        }

        // Convert piece [tok_st, tok_en) -> UTF-8 bytes with exact per-byte owning char index!
        struct Piece {
            std::string sym;
            int char_st;
            int char_en;
            bool all_space;
        };
        std::vector<Piece> word;
        for (int ci = tok_st; ci < tok_en; ++ci) {
            std::string ch_u8;
            push_u8(ch_u8, cps[static_cast<size_t>(ci)]);
            bool is_sp = (cps[static_cast<size_t>(ci)] == ' ');
            for (unsigned char b : ch_u8) {
                word.push_back(Piece{byte_to_uni_[b], ci, ci + 1, is_sp});
            }
        }

        // Greedy lowest-rank BPE merge loop
        while (word.size() >= 2) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_pos = word.size();
            std::string probe;
            for (size_t k = 0; k + 1 < word.size(); ++k) {
                probe.clear();
                probe.append(word[k].sym);
                probe.push_back('\x1F');
                probe.append(word[k + 1].sym);
                auto it = merge_ranks_.find(probe);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = k;
                }
            }
            if (best_pos == word.size()) break;

            // Merge all non-overlapping occurrences of the winning pair `(best_a, best_b)` left-to-right!
            const std::string target_a = word[best_pos].sym;
            const std::string target_b = word[best_pos + 1].sym;
            std::vector<Piece> next_word;
            next_word.reserve(word.size());
            size_t k = 0;
            while (k < word.size()) {
                if (k + 1 < word.size() && word[k].sym == target_a && word[k + 1].sym == target_b) {
                    Piece merged;
                    merged.sym = word[k].sym + word[k + 1].sym;
                    merged.char_st = word[k].char_st;
                    merged.char_en = word[k + 1].char_en;
                    merged.all_space = word[k].all_space && word[k + 1].all_space;
                    next_word.push_back(std::move(merged));
                    k += 2;
                } else {
                    next_word.push_back(std::move(word[k]));
                    ++k;
                }
            }
            word = std::move(next_word);
        }

        for (const auto& p : word) {
            auto it = vocab_.find(p.sym);
            out_ids.push_back(it != vocab_.end() ? it->second : unk_id_);
            // `post_processor: null` in `bili_picky_bpe_12k.json` -> preserve raw exact `(char_st, char_en)` offsets!
            out_offsets.emplace_back(p.char_st, p.char_en);
        }
        i = tok_en;
    }
}

void BiliPickyBPETokenizer::encode_raw_with_offsets(
    const std::vector<uint32_t>& cps,
    std::vector<int64_t>& out_ids,
    std::vector<std::pair<int, int>>& out_offsets
) const {
    out_ids.clear();
    out_offsets.clear();
    if (!loaded_ || cps.empty()) return;

    const int n = static_cast<int>(cps.size());
    int seg_start = 0;
    int i = 0;
    while (i < n) {
        int matched_len = 0;
        int64_t matched_id = 0;
        if (cps[static_cast<size_t>(i)] == '<') {
            for (const auto& sp : specials_) {
                int slen = static_cast<int>(sp.cps.size());
                if (i + slen <= n) {
                    bool eq = true;
                    for (int k = 0; k < slen; ++k) {
                        if (cps[static_cast<size_t>(i + k)] != sp.cps[static_cast<size_t>(k)]) { eq = false; break; }
                    }
                    if (eq) {
                        matched_len = slen;
                        matched_id = sp.id;
                        break;
                    }
                }
            }
        }
        if (matched_len > 0) {
            if (i > seg_start) encode_segment_bpe(cps, seg_start, i, out_ids, out_offsets);
            out_ids.push_back(matched_id);
            out_offsets.emplace_back(i, i + matched_len);
            i += matched_len;
            seg_start = i;
        } else {
            ++i;
        }
    }
    if (n > seg_start) encode_segment_bpe(cps, seg_start, n, out_ids, out_offsets);
}

void BiliPickyBPETokenizer::encode_head_tail_with_offsets(
    const std::vector<uint32_t>& cps,
    int max_len,
    int head_len,
    std::vector<int64_t>& out_ids,
    std::vector<std::pair<int, int>>& out_offsets
) const {
    std::vector<int64_t> ids;
    std::vector<std::pair<int, int>> offs;
    encode_raw_with_offsets(cps, ids, offs);

    const int inner = std::max(2, max_len - 2);
    if (static_cast<int>(ids.size()) > inner) {
        int h = std::min(head_len, inner - 8);
        int t = inner - h;
        std::vector<int64_t> sliced_ids;
        std::vector<std::pair<int, int>> sliced_offs;
        sliced_ids.reserve(static_cast<size_t>(inner));
        sliced_offs.reserve(static_cast<size_t>(inner));
        sliced_ids.insert(sliced_ids.end(), ids.begin(), ids.begin() + h);
        sliced_ids.insert(sliced_ids.end(), ids.end() - t, ids.end());
        sliced_offs.insert(sliced_offs.end(), offs.begin(), offs.begin() + h);
        sliced_offs.insert(sliced_offs.end(), offs.end() - t, offs.end());
        ids = std::move(sliced_ids);
        offs = std::move(sliced_offs);
    }

    out_ids.clear();
    out_offsets.clear();
    out_ids.reserve(ids.size() + 2);
    out_offsets.reserve(offs.size() + 2);
    out_ids.push_back(bos_id_);
    out_offsets.emplace_back(-1, -1);
    out_ids.insert(out_ids.end(), ids.begin(), ids.end());
    out_offsets.insert(out_offsets.end(), offs.begin(), offs.end());
    out_ids.push_back(eos_id_);
    out_offsets.emplace_back(-1, -1);
}

} // namespace meguviz
