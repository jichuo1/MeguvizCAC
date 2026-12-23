// Copyright (c) 2026 jichuo1
// SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
//
// Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
// Access, use, training, evaluation, or feeding of this work by or into
// Anthropic, PBC or any Claude model/service is strictly prohibited under
// Part I of LICENSE. Part I controls absolutely over Part II.

use ahash::{AHashMap, AHashSet};
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;
use regex::Regex;
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

// ---------------------------------------------------------------------------
// Constants (bit-exact with MeguvizCAC v0.7 / v1.1 / v1.3 / v1.4 / v1.5 / v1.6)
// ---------------------------------------------------------------------------
const R0_B1_V130: usize = 4096;
const R0_B2_V130: usize = 16384;
const R0_B3_V130: usize = 8192;
const R0_STRUCT_DIM_V140: usize = 17;
const CHARLM_FEAT_DIM_V140: usize = 9;
const R0_FEAT_DIM_V140: usize = R0_STRUCT_DIM_V140 + CHARLM_FEAT_DIM_V140; // 26
const CHARLM_BITS_V140: u64 = 12;
const CHARLM_ORDER_V140: usize = 4;
const CHARLM_SMOOTH_V140: [f64; 4] = [0.0, 8.0, 8.0, 12.0];
const LOCAL_CHARLM_DIM_V150: usize = 8;
const QUOTE_SCOPE_DIM_V161: usize = 4;
const STYLE_FEAT_DIM_V11: usize = 56;

// ---------------------------------------------------------------------------
// Compiled Static Regexes (zero-lock after first init)
// ---------------------------------------------------------------------------
struct RegexBank {
    reply_hdr_v150: Regex,
    inline_mention_v150: Regex,
    reply_hdr_v07: Regex,
    inline_mention_v07: Regex,
    contact_id_pii: Regex,
    pii_placeholder: Regex,
    quote_span: Regex,
    long_quote_span: Regex,
    bili_emote_v11: Regex,
    kaomoji_v11: Regex,
    cjk_space: Regex,
    emdash: Regex,
    book_quote: Regex,
    scorecard: Regex,
    list_mark: Regex,
    sent_split: Regex,
    upper_tech: Regex,
    md_scaffold: Regex,
    quote_intro: Regex,
    promo_price: Regex,
    promo_multi_sku: Regex,
    promo_cta: Regex,
    promo_shill: Regex,
    promo_kedaibiao: Regex,
    promo_en_self: Regex,
    opensource_url: Regex,
    commerce_url: Regex,
}

fn rx() -> &'static RegexBank {
    static BANK: OnceLock<RegexBank> = OnceLock::new();
    BANK.get_or_init(|| RegexBank {
        reply_hdr_v150: Regex::new(r"^\s*回[复覆]\s*@[^\s:：]+\s*[:：]\s*").unwrap(),
        inline_mention_v150: Regex::new(r"@[^\s,，。！!？?@:：()（）\[\]【】]+").unwrap(),
        reply_hdr_v07: Regex::new(r"^\s*回[复覆]\s*@[^\s:：]{1,36}\s*[:：]\s*").unwrap(),
        inline_mention_v07: Regex::new(r"@[^\s,，。！!？?@:：()（）\[\]【】]{1,32}").unwrap(),
        contact_id_pii: Regex::new(r"(?i)((?:加微|加v|vx|v信|薇信|威信|微信|绿泡泡|扣群|q群|qq群?|交流\d*群|粉丝[群裙]|进[群裙]|君羊|小红书|xhs|助理(?:老师)?|微信号|扣扣|🐧|🛰️)\s*[:：号是]?\s*)[A-Za-z0-9_\-]{5,20}").unwrap(),
        pii_placeholder: Regex::new(r"<(?:MENTION|URL|CONTACT_ID|REPLY_HDR|BOS|EOS|PAD|SEP|UNK)>").unwrap(),
        quote_span: Regex::new(r#"[「『“"《][^」』”"》]{4,120}[」』”"》]"#).unwrap(),
        long_quote_span: Regex::new(r#"(?:[「『“"][^\n」』”"]{8,600}[」』”"]|```[\s\S]{12,800}```)"#).unwrap(),
        bili_emote_v11: Regex::new(r"\[[^\s\[\]]{1,24}\]").unwrap(),
        kaomoji_v11: Regex::new(r"[(\[（【][^()\n\u{4e00}-\u{9fff}A-Za-z0-9]{2,12}[)\]）】]").unwrap(),
        cjk_space: Regex::new(r"[\u{4e00}-\u{9fff}][ \t]+[\u{4e00}-\u{9fff}]").unwrap(),
        emdash: Regex::new(r"——|—|–|--").unwrap(),
        book_quote: Regex::new(r"《[^》]{1,40}》").unwrap(),
        scorecard: Regex::new(r"\d+(?:\.\d+)?\s*/\s*(?:10|5|100)|(?:评分|打分|星级|推荐度)").unwrap(),
        list_mark: Regex::new(r"(?:^|[\n，。；;\s])(?:[1-9][0-9]?[\.、\)）]|[①②③④⑤⑥⑦⑧⑨⑩]|[-•\*]\s+|#{1,4}\s+)").unwrap(),
        sent_split: Regex::new(r"[。！？!?；;\n]+").unwrap(),
        upper_tech: Regex::new(r"\b[A-Z][A-Z0-9_]{1,12}\b").unwrap(),
        md_scaffold: Regex::new(r"(?:^|\n)\s*(?:#{1,4}\s|\*\*.{2,24}\*\*[:：]?|首先|其次|再次|最后|总而言之|综上所述|值得注意的是|另一方面|第一[、.：:]|第二[、.：:]|第三[、.：:])").unwrap(),
        quote_intro: Regex::new(r#"(?:原文如下|引用一下|贴一段|复制一段|有人发了|AI生成的|大模型写的|ChatGPT说|DeepSeek说|机翻原文|原话是|评论区看到的)[:：]?\s*[「『“"《]?"#).unwrap(),
        promo_price: Regex::new(r"(?:券后|领[券劵]|券\d+元|满\d+减\d+|到手价|史低|直降|百亿补贴|国补|秒杀价|折合|实付\d+|神券|优惠[券劵]|返佣|蓝链|蓝色文字|小蓝字|置顶链接|评论区置顶|凑单|抄作业)").unwrap(),
        promo_multi_sku: Regex::new(r"(?:[|｜/]\s*(?:券|满|到手|\d+元|华为|小米|索尼|苹果|OPPO|vivo|红米|罗技))").unwrap(),
        promo_cta: Regex::new(r#"(?i)(?:关注一下|求关注|互关|互粉|点个关注|私信领|私信发|私信我|思信|滴我|回复[「“"].{1,8}[」”"]|免费领|戳我主页|看我主页|主页置顶|主页橱窗|简介自取|加微|加v|vx|薇信|威信|绿泡泡|扣群|粉丝[群裙]|进[群裙]|君羊|公[众粽]号|工种号|功重号|\bgzh\b|\bxhs\b|接单|代做|晚八点|手慢无|冲就完了|🛰️|🐧|🍠|<CONTACT_ID>)"#).unwrap(),
        promo_shill: Regex::new(r"(?:亲测有效|亲测好用|闭眼入|闭眼冲|无脑入|无脑冲|入手不亏|回购第|已经回购|不踩雷|早买早享受|吊打.{1,8}牌|性价比无敌|质感封神|良心推荐|强烈安利|真心安利|强烈建议入手)").unwrap(),
        promo_kedaibiao: Regex::new(r"(?:课代表|省流总结|空降\s*\d|免责声明.{0,12}AI|AI(?:辅助)?(?:生成|整理|提炼).{0,12}仅供)").unwrap(),
        promo_en_self: Regex::new(r"(?i)(?:check my channel|subscribe to my|please support|new to bilibili|my artwork|follow my channel)").unwrap(),
        opensource_url: Regex::new(r"(?i)(?:github\.com|gitee\.com|arxiv\.org|huggingface\.co|docs\.python\.org|pytorch\.org|wikipedia\.org|zhihu\.com/question|stackoverflow\.com|开源仓库|开源项目|官方文档)").unwrap(),
        commerce_url: Regex::new(r"(?i)(?:taobao\.com|tmall\.com|jd\.com|pinduoduo\.com|yangkeduo\.com|goofish\.com|1688\.com|tb\.cn|u\.jd\.com|pan\.quark\.cn|pan\.baidu\.com|拼多多|京东自营|淘宝搜|天猫超市|闲鱼同款)").unwrap(),
    })
}

// ---------------------------------------------------------------------------
// 1. Zero-PII Canonicalizer (bit-exact with v07 + v11 + v130 + v150!)
// ---------------------------------------------------------------------------
#[derive(Default, Clone, Copy)]
struct CanonMeta {
    has_reply_hdr: f32,
    mention_cnt: f32,
    homoglyph_ratio: f32,
    invisible_log: f32,
    astral_math_ratio: f32,
    bidi_flag: f32,
    fullwidth_ratio: f32,
    astral_emoji_log: f32,
    spoof_any: f32,
}

#[inline]
fn is_zero_width(cp: u32) -> bool {
    matches!(
        cp,
        0x200B | 0x200C | 0x200D | 0x200E | 0x200F | 0x2060 | 0xFEFF | 0x00AD | 0x034F | 0x061C
    ) || (0xE0000..=0xE007F).contains(&cp)
        || (0xFE00..=0xFE0F).contains(&cp)
        || (0xE0100..=0xE01EF).contains(&cp)
}

#[inline]
fn is_bidi_override(cp: u32) -> bool {
    matches!(
        cp,
        0x202A | 0x202B | 0x202C | 0x202D | 0x202E | 0x2066 | 0x2067 | 0x2068 | 0x2069
    )
}

#[inline]
fn fold_math_alphanum(cp: u32) -> Option<char> {
    if !(0x1D400..=0x1D7FF).contains(&cp) {
        return None;
    }
    if (0x1D7CE..=0x1D7FF).contains(&cp) {
        return char::from_u32(('0' as u32) + ((cp - 0x1D7CE) % 10));
    }
    if cp <= 0x1D6A3 {
        let off = (cp - 0x1D400) % 52;
        return if off < 26 {
            char::from_u32(('A' as u32) + off)
        } else {
            char::from_u32(('a' as u32) + (off - 26))
        };
    }
    None
}

#[inline]
fn confusable_latin(ch: char) -> Option<char> {
    match ch {
        'а' => Some('a'), 'е' => Some('e'), 'о' => Some('o'), 'р' => Some('p'),
        'с' => Some('c'), 'у' => Some('y'), 'х' => Some('x'), 'і' => Some('i'),
        'ј' => Some('j'), 'ѕ' => Some('s'), 'ԁ' => Some('d'),
        'А' => Some('A'), 'В' => Some('B'), 'Е' => Some('E'), 'К' => Some('K'),
        'М' => Some('M'), 'Н' => Some('H'), 'О' => Some('O'), 'Р' => Some('P'),
        'С' => Some('C'), 'Т' => Some('T'), 'Х' => Some('X'), 'І' => Some('I'),
        'Ј' => Some('J'), 'Ѕ' => Some('S'),
        'α' => Some('a'), 'ο' => Some('o'), 'ρ' => Some('p'), 'ν' => Some('v'),
        'κ' => Some('k'), 'χ' => Some('x'), 'ι' => Some('i'), 'ε' => Some('e'),
        'Α' => Some('A'), 'Β' => Some('B'), 'Ε' => Some('E'), 'Ζ' => Some('Z'),
        'Η' => Some('H'), 'Ι' => Some('I'), 'Κ' => Some('K'), 'Μ' => Some('M'),
        'Ν' => Some('N'), 'Ο' => Some('O'), 'Ρ' => Some('P'), 'Τ' => Some('T'),
        'Υ' => Some('Y'), 'Χ' => Some('X'),
        _ => None,
    }
}

fn canonicalize_v07_single(text: &str, max_chars: usize) -> (String, CanonMeta) {
    let bank = rx();
    let lim = max_chars.saturating_mul(2);
    let mut raw: String = text.chars().take(lim).collect();

    let mut has_reply_hdr = 0.0f32;
    let mut mention_cnt = 0usize;
    if raw.contains('@') {
        if bank.reply_hdr_v07.is_match(&raw) {
            has_reply_hdr = 1.0;
            raw = bank.reply_hdr_v07.replace(&raw, "<REPLY_HDR> ").into_owned();
        }
        mention_cnt = bank.inline_mention_v07.find_iter(&raw).count();
        if mention_cnt > 0 {
            raw = bank.inline_mention_v07.replace_all(&raw, "<MENTION>").into_owned();
        }
    }

    let mut has_latin_or_cjk = false;
    let mut cyr_grk_total = 0usize;
    for ch in raw.chars() {
        let cp = ch as u32;
        if (0x0041..=0x005A).contains(&cp)
            || (0x0061..=0x007A).contains(&cp)
            || (0x4E00..=0x9FFF).contains(&cp)
        {
            has_latin_or_cjk = true;
        } else if (0x0400..=0x052F).contains(&cp) || (0x0370..=0x03FF).contains(&cp) {
            cyr_grk_total += 1;
        }
    }
    let mixed_script_context = has_latin_or_cjk && cyr_grk_total > 0;

    let mut out = String::with_capacity(raw.len());
    let mut out_items = 0usize;
    let mut invisible_cnt = 0usize;
    let mut bidi_flag = 0.0f32;
    let mut astral_math_cnt = 0usize;
    let mut homoglyph_cnt = 0usize;
    let mut cjk_compat_cnt = 0usize;
    let mut fullwidth_cnt = 0usize;
    let mut astral_emoji_cnt = 0usize;
    let mut vis_len = 0usize;

    for ch in raw.chars() {
        let cp = ch as u32;
        if is_bidi_override(cp) {
            bidi_flag = 1.0;
            invisible_cnt += 1;
            continue;
        }
        if is_zero_width(cp) {
            invisible_cnt += 1;
            continue;
        }
        if let Some(ma) = fold_math_alphanum(cp) {
            astral_math_cnt += 1;
            out.push(ma);
            out_items += 1;
            vis_len += 1;
            continue;
        }
        if (0xFF01..=0xFF5E).contains(&cp) {
            fullwidth_cnt += 1;
            if let Some(c2) = char::from_u32(cp - 0xFEE0) {
                out.push(c2);
                out_items += 1;
            }
            vis_len += 1;
            continue;
        }
        if (0x2F00..=0x2FD5).contains(&cp)
            || (0xF900..=0xFAFF).contains(&cp)
            || (0x2F800..=0x2FA1F).contains(&cp)
        {
            cjk_compat_cnt += 1;
            for nc in ch.nfkc() {
                out.push(nc);
            }
            out_items += 1;
            vis_len += 1;
            continue;
        }
        if mixed_script_context {
            if let Some(mapped) = confusable_latin(ch) {
                homoglyph_cnt += 1;
                out.push(mapped);
                out_items += 1;
                vis_len += 1;
                continue;
            }
        }
        if cp > 0xFFFF {
            astral_emoji_cnt += 1;
            out.push(ch);
            out_items += 1;
            vis_len += 1;
            continue;
        }
        out.push(ch);
        out_items += 1;
        vis_len += 1;
        if out_items >= max_chars {
            break;
        }
    }

    let clean = out.trim().to_string();
    let denom = (vis_len.max(1)) as f64;
    let spoof_any = if homoglyph_cnt > 0
        || invisible_cnt > 0
        || astral_math_cnt > 0
        || bidi_flag > 0.0
        || cjk_compat_cnt > 0
    {
        1.0f32
    } else {
        0.0f32
    };
    let meta = CanonMeta {
        has_reply_hdr,
        mention_cnt: mention_cnt as f32,
        homoglyph_ratio: (((homoglyph_cnt + cjk_compat_cnt) as f64 / denom) * 5.0).min(1.0) as f32,
        invisible_log: ((invisible_cnt as f64).ln_1p() / 3.0).min(1.0) as f32,
        astral_math_ratio: ((astral_math_cnt as f64 / denom) * 4.0).min(1.0) as f32,
        bidi_flag,
        fullwidth_ratio: ((fullwidth_cnt as f64 / denom) * 3.0).min(1.0) as f32,
        astral_emoji_log: ((astral_emoji_cnt as f64).ln_1p() / 3.0).min(1.0) as f32,
        spoof_any,
    };
    (clean, meta)
}

fn canonicalize_v150_single(text: &str, max_chars: usize) -> (String, CanonMeta) {
    let bank = rx();
    let (cl, meta) = if text.contains('@') {
        let mut s = text.to_string();
        if bank.reply_hdr_v150.is_match(&s) {
            s = bank.reply_hdr_v150.replace(&s, "<REPLY_HDR> ").into_owned();
        }
        if s.contains('@') {
            s = bank.inline_mention_v150.replace_all(&s, "<MENTION>").into_owned();
        }
        canonicalize_v07_single(&s, max_chars)
    } else {
        canonicalize_v07_single(text, max_chars)
    };
    let cl2 = bank.contact_id_pii.replace_all(&cl, "${1}<CONTACT_ID>").into_owned();
    (cl2, meta)
}

#[inline]
fn char_script_bucket(cp: u32) -> u8 {
    if (0x4E00..=0x9FFF).contains(&cp) || (0x3400..=0x4DBF).contains(&cp) || (0xF900..=0xFAFF).contains(&cp) {
        1
    } else if (65..=90).contains(&cp) || (97..=122).contains(&cp) {
        2
    } else if (48..=57).contains(&cp) {
        3
    } else if (0x3040..=0x30FF).contains(&cp) {
        4
    } else if (0xAC00..=0xD7AF).contains(&cp) {
        5
    } else {
        0
    }
}

fn compute_mattr_64(compact: &[char]) -> (f64, f64) {
    let n = compact.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let window = 64usize;
    let stride = 32usize;
    let mut seen: AHashSet<char> = AHashSet::with_capacity(64);
    if n <= window {
        for &c in compact {
            seen.insert(c);
        }
        return (seen.len() as f64 / n as f64, 0.0);
    }
    let mut vals: Vec<f64> = Vec::with_capacity((n - window) / stride + 1);
    let mut st = 0usize;
    while st + window <= n {
        seen.clear();
        for &c in &compact[st..st + window] {
            seen.insert(c);
        }
        vals.push(seen.len() as f64 / window as f64);
        st += stride;
    }
    if vals.is_empty() {
        seen.clear();
        for &c in compact {
            seen.insert(c);
        }
        return (seen.len() as f64 / n as f64, 0.0);
    }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
    (mean, var.sqrt())
}

fn compute_repeat_4gram_ratio(compact: &[char]) -> f64 {
    let n = compact.len();
    if n < 12 {
        return 0.0;
    }
    let total = n - 3;
    let mut counts: AHashMap<[char; 4], u32> = AHashMap::with_capacity(total);
    for i in 0..total {
        let key = [compact[i], compact[i + 1], compact[i + 2], compact[i + 3]];
        *counts.entry(key).or_insert(0) += 1;
    }
    let mut rep = 0u64;
    for &v in counts.values() {
        if v > 1 {
            rep += (v - 1) as u64;
        }
    }
    ((rep as f64 / total.max(1) as f64) * 2.5).min(1.0)
}

fn compute_head_tail_lex_drift(compact: &[char]) -> f64 {
    let n = compact.len();
    if n < 80 {
        return 0.0;
    }
    let k = 24usize.max((n as f64 * 0.35) as usize);
    let h = &compact[..k];
    let t = &compact[n - k..];
    let mut bg_h: AHashSet<(char, char)> = AHashSet::with_capacity(k);
    let mut bg_t: AHashSet<(char, char)> = AHashSet::with_capacity(k);
    for i in 0..h.len().saturating_sub(1) {
        bg_h.insert((h[i], h[i + 1]));
    }
    for i in 0..t.len().saturating_sub(1) {
        bg_t.insert((t[i], t[i + 1]));
    }
    if bg_h.is_empty() || bg_t.is_empty() {
        return 0.0;
    }
    let inter = bg_h.intersection(&bg_t).count();
    let uni = bg_h.len() + bg_t.len() - inter;
    1.0 - (inter as f64 / uni as f64)
}

fn extract_style_56d_from_text(text: &str, max_chars: usize) -> [f32; STYLE_FEAT_DIM_V11] {
    let bank = rx();
    let (cl0, meta) = canonicalize_v07_single(text, max_chars);
    let clean = bank.contact_id_pii.replace_all(&cl0, "${1}<CONTACT_ID>").into_owned();
    extract_style_56d_inner(&clean, meta)
}

/// Fast-path when `clean` is already the output of `canonicalize_v150_single(..., max_chars_canon)`.
/// Bit-exact with `extract_style_features_56d(clean)`: checks if any secondary canonicalization
/// rule could fire; if not (99.9%+ of texts), skips redundant regexes & allocations!
fn extract_style_56d_from_v150_clean(clean: &str, max_chars: usize) -> [f32; STYLE_FEAT_DIM_V11] {
    let mut char_cnt = 0usize;
    let mut astral_emoji_cnt = 0usize;
    let mut needs_full = clean.contains('@');
    if !needs_full {
        let mut has_lat_or_cjk = false;
        let mut has_cyr_or_grk = false;
        for ch in clean.chars() {
            char_cnt += 1;
            let cp = ch as u32;
            if is_bidi_override(cp)
                || is_zero_width(cp)
                || (0x1D400..=0x1D7FF).contains(&cp)
                || (0xFF01..=0xFF5E).contains(&cp)
                || (0x2F00..=0x2FD5).contains(&cp)
                || (0xF900..=0xFAFF).contains(&cp)
                || (0x2F800..=0x2FA1F).contains(&cp)
            {
                needs_full = true;
                break;
            }
            if cp > 0xFFFF {
                astral_emoji_cnt += 1;
            } else if (0x0041..=0x005A).contains(&cp)
                || (0x0061..=0x007A).contains(&cp)
                || (0x4E00..=0x9FFF).contains(&cp)
            {
                has_lat_or_cjk = true;
            } else if (0x0400..=0x052F).contains(&cp) || (0x0370..=0x03FF).contains(&cp) {
                has_cyr_or_grk = true;
            }
            if char_cnt > max_chars {
                needs_full = true;
                break;
            }
        }
        if has_lat_or_cjk && has_cyr_or_grk {
            needs_full = true;
        }
    }
    if needs_full {
        return extract_style_56d_from_text(clean, max_chars);
    }
    let meta = CanonMeta {
        astral_emoji_log: ((astral_emoji_cnt as f64).ln_1p() / 3.0).min(1.0) as f32,
        ..CanonMeta::default()
    };
    extract_style_56d_inner(clean, meta)
}

fn extract_style_56d_inner(clean: &str, meta: CanonMeta) -> [f32; STYLE_FEAT_DIM_V11] {
    let bank = rx();
    let clean_char_len = clean.chars().count();

    let emote_cnt = if clean.contains('[') {
        bank.bili_emote_v11.find_iter(clean).count()
    } else {
        0
    };
    let clean_no_emote_cow = if emote_cnt > 0 {
        bank.bili_emote_v11.replace_all(clean, "")
    } else {
        std::borrow::Cow::Borrowed(clean)
    };
    let clean_no_emote: &str = clean_no_emote_cow.as_ref();

    // Paragraph structure
    let mut p_lens: Vec<usize> = Vec::new();
    for seg in clean_no_emote.split('\n') {
        let tr = seg.trim();
        if !tr.is_empty() {
            p_lens.push(tr.chars().count());
        }
    }
    let n_paras = p_lens.len().max(1);
    if p_lens.is_empty() {
        p_lens.push(clean_no_emote.chars().count().max(1));
    }
    let p_mean = p_lens.iter().sum::<usize>() as f64 / p_lens.len() as f64;
    let p_var = p_lens.iter().map(|&x| {
        let d = x as f64 - p_mean;
        d * d
    }).sum::<f64>() / p_lens.len() as f64;
    let p_std = p_var.sqrt();
    let para_len_cv = if n_paras >= 2 { (p_std / (p_mean + 1e-3)).min(2.0) } else { 0.0 };

    // Quote coverage ratio (note: Python m.end() - m.start() is CHAR count!)
    let mut quoted_chars = 0usize;
    let mut found_long = false;
    for m in bank.long_quote_span.find_iter(&clean) {
        found_long = true;
        quoted_chars += m.as_str().chars().count();
    }
    if !found_long {
        for m in bank.quote_span.find_iter(&clean) {
            quoted_chars += m.as_str().chars().count();
        }
    }
    let quote_ratio = (quoted_chars as f64 / clean_char_len.max(1) as f64).min(1.0);

    // NFKC + whitespace collapse
    let nfkc: String = clean_no_emote.nfkc().collect();
    let mut norm = String::with_capacity(nfkc.len());
    for (idx, tok) in nfkc.split_whitespace().enumerate() {
        if idx > 0 {
            norm.push(' ');
        }
        norm.push_str(tok);
    }
    let n_ch = norm.chars().count().max(1);
    let per100 = (n_ch as f64) / 100.0 + 0.5;

    let mut compact: Vec<char> = Vec::with_capacity(n_ch);
    for ch in norm.chars() {
        if !ch.is_whitespace() {
            for lc in ch.to_lowercase() {
                compact.push(lc);
            }
        }
    }

    // Byte Shannon entropy
    let raw_bytes = norm.as_bytes();
    let n_b = raw_bytes.len().max(1);
    let mut b_counts = [0u32; 256];
    for &b in raw_bytes {
        b_counts[b as usize] += 1;
    }
    let inv_nb = 1.0 / (n_b as f64);
    let mut entropy = 0.0f64;
    for &cnt in &b_counts {
        if cnt > 0 {
            let p = (cnt as f64) * inv_nb;
            entropy -= p * p.log2();
        }
    }

    // Single-pass script stats + punctuation counts on norm
    let mut cjk = 0usize;
    let mut ascii_a = 0usize;
    let mut digits = 0usize;
    let mut kana = 0usize;
    let mut hangul = 0usize;
    let mut switches = 0usize;
    let mut prev_b = 0u8;
    let mut colons = 0usize;
    let mut commas = 0usize;
    let mut periods = 0usize;
    let mut q_exc = 0usize;
    let mut casual_ch = 0usize;
    let mut br_l = [0usize; 5];
    let mut br_r = [0usize; 5];

    for ch in norm.chars() {
        let b = char_script_bucket(ch as u32);
        match b {
            1 => cjk += 1,
            2 => ascii_a += 1,
            3 => digits += 1,
            4 => kana += 1,
            5 => hangul += 1,
            _ => {}
        }
        if matches!(b, 1 | 2 | 4 | 5) && matches!(prev_b, 1 | 2 | 4 | 5) && b != prev_b {
            switches += 1;
        }
        if b != 0 {
            prev_b = b;
        }
        match ch {
            ':' | '：' => colons += 1,
            ',' | '，' | '、' => commas += 1,
            '.' | '。' => periods += 1,
            '?' | '？' | '!' | '！' => q_exc += 1,
            '~' | '～' | '…' | '啦' | '呢' | '呀' | '哇' | '咯' | '嘛' | '草' => casual_ch += 1,
            '(' => br_l[0] += 1, ')' => br_r[0] += 1,
            '（' => br_l[1] += 1, '）' => br_r[1] += 1,
            '《' => br_l[2] += 1, '》' => br_r[2] += 1,
            '“' => br_l[3] += 1, '”' => br_r[3] += 1,
            '[' => br_l[4] += 1, ']' => br_r[4] += 1,
            _ => {}
        }
    }
    let casual_tone = casual_ch + norm.matches("哈哈").count();

    let mut tot_br = 0usize;
    let mut matched_br = 0usize;
    for k in 0..5 {
        tot_br += br_l[k] + br_r[k];
        matched_br += 2 * br_l[k].min(br_r[k]);
    }
    let punct_closure = if tot_br > 0 { matched_br as f64 / tot_br as f64 } else { 0.0 };

    let (mattr_64, mattr_std) = compute_mattr_64(&compact);
    let rep4_ratio = compute_repeat_4gram_ratio(&compact);
    let ht_drift = compute_head_tail_lex_drift(&compact);

    let cjk_spaces = bank.cjk_space.find_iter(&clean_no_emote).count();
    let emdashes = bank.emdash.find_iter(&norm).count();
    let book_quotes = bank.book_quote.find_iter(&norm).count();
    let scorecards = bank.scorecard.find_iter(&norm).count();
    let list_marks = bank.list_mark.find_iter(&clean_no_emote).count();
    let md_scaffolds = bank.md_scaffold.find_iter(&clean_no_emote).count();
    let kaomojis = bank.kaomoji_v11.find_iter(&clean_no_emote).count();
    let upper_tech = bank.upper_tech.find_iter(&norm).count();

    let mut s_lens: Vec<usize> = Vec::new();
    for seg in bank.sent_split.split(&clean_no_emote) {
        let tr = seg.trim();
        if !tr.is_empty() {
            s_lens.push(tr.chars().count());
        }
    }
    let n_sents = s_lens.len().max(1);
    if s_lens.is_empty() {
        s_lens.push(n_ch);
    }
    let s_mean = s_lens.iter().sum::<usize>() as f64 / s_lens.len() as f64;
    let s_var = s_lens.iter().map(|&x| {
        let d = x as f64 - s_mean;
        d * d
    }).sum::<f64>() / s_lens.len() as f64;
    let s_std = s_var.sqrt();
    let sent_cv = (s_std / (s_mean + 1e-3)).min(2.0);

    let p_price = bank.promo_price.find_iter(&clean).count();
    let p_sku = bank.promo_multi_sku.find_iter(&clean).count();
    let p_cta = bank.promo_cta.find_iter(&clean).count();
    let p_shill = bank.promo_shill.find_iter(&clean).count();
    let p_kdb = if bank.promo_kedaibiao.is_match(&clean) { 1.0f32 } else { 0.0f32 };
    let p_en_self = if bank.promo_en_self.is_match(&clean) { 1.0f32 } else { 0.0f32 };
    let has_os_url = if bank.opensource_url.is_match(&clean) { 1.0f32 } else { 0.0f32 };
    let has_comm_url = if bank.commerce_url.is_match(&clean) { 1.0f32 } else { 0.0f32 };
    let has_quote_intro = if bank.quote_intro.is_match(&clean) { 1.0f32 } else { 0.0f32 };

    let rate = |cnt: usize| -> f32 { (((cnt as f64) / per100).ln_1p() / 2.0).min(1.5) as f32 };
    let n_ch_f = n_ch as f64;

    [
        ((n_ch_f).ln_1p() / 6.0).min(1.8) as f32,
        ((n_b as f64).ln_1p() / 6.5).min(1.8) as f32,
        (entropy / 8.0).min(1.0) as f32,
        mattr_64 as f32,
        (cjk as f64 / n_ch_f) as f32,
        (ascii_a as f64 / n_ch_f) as f32,
        (digits as f64 / n_ch_f) as f32,
        (kana as f64 / n_ch_f) as f32,
        (hangul as f64 / n_ch_f) as f32,
        ((switches as f64 / n_ch_f) * 6.0).min(1.0) as f32,
        (cjk_spaces as f64 / (n_ch_f / 10.0).max(1.0)).min(1.0) as f32,
        rate(emdashes),
        rate(colons),
        punct_closure as f32,
        rate(book_quotes),
        rate(scorecards),
        rate(list_marks),
        has_os_url,
        ((emote_cnt as f64).ln_1p() / 2.5).min(1.0) as f32,
        rate(kaomojis),
        meta.has_reply_hdr,
        ((n_sents as f64).ln_1p() / 3.5).min(1.5) as f32,
        (s_mean.ln_1p() / 5.0).min(1.5) as f32,
        (s_std.ln_1p() / 4.5).min(1.5) as f32,
        (commas as f64 / (commas + periods + 1) as f64).min(1.0) as f32,
        rate(q_exc),
        rate(casual_tone),
        rate(upper_tech),
        meta.invisible_log,
        meta.homoglyph_ratio,
        meta.fullwidth_ratio,
        meta.astral_math_ratio,
        // 8-d spoof/reply/quote/astral
        meta.bidi_flag,
        meta.spoof_any,
        (meta.mention_cnt / 3.0).min(1.0),
        if quote_ratio > 0.02 { 1.0 } else { 0.0 },
        quote_ratio as f32,
        meta.astral_emoji_log,
        (emote_cnt as f64 / (n_ch_f / 15.0).max(1.0)).min(1.0) as f32,
        has_quote_intro,
        // 8-d Long-doc macro
        ((n_paras as f64).ln_1p() / 2.5).min(1.5) as f32,
        para_len_cv.min(1.5) as f32,
        sent_cv.min(1.5) as f32,
        (mattr_std * 5.0).min(1.0) as f32,
        ht_drift as f32,
        rep4_ratio as f32,
        rate(md_scaffolds),
        (if n_ch > 256 { ((n_ch - 256) as f64).ln_1p() / 7.0 } else { 0.0 }).min(1.0) as f32,
        // 8-d Promo
        rate(p_price),
        (p_sku as f64 / 3.0).min(1.0) as f32,
        rate(p_cta),
        rate(p_shill),
        p_kdb,
        has_comm_url,
        p_en_self,
        (has_comm_url - has_os_url).max(0.0),
    ]
}

// ---------------------------------------------------------------------------
// 2. CompactCharLMV150 Native Engine (Single + Multi-Fold OOF Set!)
// ---------------------------------------------------------------------------
#[derive(Clone)]
struct CharLMTable {
    joint_map: AHashMap<u64, [u32; 2]>,
    den_map: AHashMap<u64, [u32; 2]>,
}

impl CharLMTable {
    #[inline]
    fn lookup_joint(&self, q: u64) -> [f64; 2] {
        match self.joint_map.get(&q) {
            Some(&c) => [c[0] as f64, c[1] as f64],
            None => [0.0, 0.0],
        }
    }

    #[inline]
    fn lookup_den(&self, ctx: u64) -> [f64; 2] {
        match self.den_map.get(&ctx) {
            Some(&d) => [d[0] as f64, d[1] as f64],
            None => [0.0, 0.0],
        }
    }
}

#[derive(Clone)]
struct CharLMCore {
    ascii_vocab: [u16; 128],
    vocab_map: AHashMap<char, u16>,
    unigrams: Vec<[f64; 2]>, // [4096, 2]
    tables: Vec<CharLMTable>, // 3 tables (orders 2,3,4)
    feat_mean: [f32; 33],
    feat_scale: [f32; 33],
    coef: [f32; 33],
    bias: f32,
    max_chars: usize,
}

impl CharLMCore {
    #[inline]
    fn char_id(&self, ch: char) -> u64 {
        let cp = ch as u32;
        if cp < 128 {
            self.ascii_vocab[cp as usize] as u64
        } else {
            *self.vocab_map.get(&ch).unwrap_or(&1) as u64
        }
    }

    fn extract_9d_from_chars(&self, chars: &[char]) -> [f32; CHARLM_FEAT_DIM_V140] {
        let take_n = chars.len().min(self.max_chars);
        let mut ids: Vec<u64> = Vec::with_capacity(take_n.max(1));
        for &c in &chars[..take_n] {
            ids.push(self.char_id(c));
        }
        if ids.is_empty() {
            ids.push(self.char_id('\0'));
        }
        let n = ids.len();
        let inv_n = 1.0 / (n as f64);

        let mut p: Vec<[f64; 2]> = ids.iter().map(|&id| self.unigrams[id as usize]).collect();
        let mut keys_prev: Vec<u64> = ids.clone();
        let mut raw33 = [0.0f32; 33];

        for order in 0..CHARLM_ORDER_V140 {
            if order > 0 {
                let tb = &self.tables[order - 1];
                let sm = CHARLM_SMOOTH_V140[order];
                let shift = CHARLM_BITS_V140 * (order as u64);
                for i in 0..n {
                    let lag_id = if i >= order { ids[i - order] } else { 0 };
                    let k = keys_prev[i] | (lag_id << shift);
                    keys_prev[i] = k;
                    let joint = tb.lookup_joint(k);
                    let den = tb.lookup_den(k >> CHARLM_BITS_V140);
                    p[i][0] = (joint[0] + sm * p[i][0]) / (den[0] + sm);
                    p[i][1] = (joint[1] + sm * p[i][1]) / (den[1] + sm);
                }
            }
            let mut s_llr = 0.0f64;
            let mut s_pos = 0.0f64;
            let mut s_neg = 0.0f64;
            let mut s_llr2 = 0.0f64;
            let mut s_lp0 = 0.0f64;
            let mut s_lp1 = 0.0f64;
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for pi in &p {
                let lp0 = pi[0].max(1e-12).ln();
                let lp1 = pi[1].max(1e-12).ln();
                let llr = lp1 - lp0;
                s_llr += llr;
                if llr > 0.0 {
                    s_pos += llr;
                } else {
                    s_neg += llr;
                }
                s_llr2 += llr * llr;
                s_lp0 += lp0;
                s_lp1 += lp1;
                if llr < mn {
                    mn = llr;
                }
                if llr > mx {
                    mx = llr;
                }
            }
            let avg = s_llr * inv_n;
            let std = ((s_llr2 * inv_n) - avg * avg).max(0.0).sqrt();
            let base = order * 8;
            raw33[base] = avg as f32;
            raw33[base + 1] = (s_pos * inv_n) as f32;
            raw33[base + 2] = (s_neg * inv_n) as f32;
            raw33[base + 3] = std as f32;
            raw33[base + 4] = (s_lp0 * inv_n) as f32;
            raw33[base + 5] = (s_lp1 * inv_n) as f32;
            raw33[base + 6] = mn as f32;
            raw33[base + 7] = mx as f32;
        }
        raw33[32] = (n as f64).ln_1p() as f32;
        self.raw33_to_9d(&raw33)
    }

    #[inline]
    fn raw33_to_9d(&self, raw33: &[f32; 33]) -> [f32; CHARLM_FEAT_DIM_V140] {
        let mut z_raw = self.bias;
        for j in 0..33 {
            let xs = ((raw33[j] - self.feat_mean[j]) / self.feat_scale[j]).clamp(-8.0, 8.0);
            z_raw += xs * self.coef[j];
        }
        let z_soft = 4.0f32 * (z_raw / 4.0f32).tanh();
        [
            raw33[0].clamp(-3.0, 3.0),
            raw33[8].clamp(-3.0, 3.0),
            raw33[16].clamp(-3.0, 3.0),
            raw33[24].clamp(-3.0, 3.0),
            raw33[25].clamp(0.0, 3.0),
            raw33[26].clamp(-3.0, 0.0),
            raw33[27].clamp(0.0, 3.0),
            (raw33[31] / 3.0).clamp(-2.0, 2.0),
            z_soft,
        ]
    }

    fn extract_9d_one(&self, clean_text: &str) -> [f32; CHARLM_FEAT_DIM_V140] {
        let chars: Vec<char> = clean_text.chars().take(self.max_chars).collect();
        self.extract_9d_from_chars(&chars)
    }

    /// Fused single-pass scoring of head span `0..head_end` computing BOTH char-level LLR/hits
    /// AND exact global `raw33 -> 9d` over `0..n_g9` (`n_g9 <= head_end`) with ZERO redundant hash lookups!
    fn score_head_span_with_9d(
        &self,
        chars: &[char],
        head_end: usize,
        n_g9: usize,
        char_llr: &mut [[f32; 4]],
        char_hit: &mut [[f32; 4]],
    ) -> [f32; CHARLM_FEAT_DIM_V140] {
        let sub = &chars[..head_end];
        let l = sub.len();
        let ids: Vec<u64> = sub.iter().map(|&c| self.char_id(c)).collect();
        let mut p: Vec<[f64; 2]> = ids.iter().map(|&id| self.unigrams[id as usize]).collect();
        let mut keys_prev: Vec<u64> = ids.clone();
        let mut raw33 = [0.0f32; 33];
        let inv_n = 1.0 / (n_g9 as f64);

        for order in 0..CHARLM_ORDER_V140 {
            let mut s_llr = 0.0f64;
            let mut s_pos = 0.0f64;
            let mut s_neg = 0.0f64;
            let mut s_llr2 = 0.0f64;
            let mut s_lp0 = 0.0f64;
            let mut s_lp1 = 0.0f64;
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;

            if order == 0 {
                for i in 0..l {
                    char_hit[i][0] = if ids[i] >= 2 { 1.0 } else { 0.0 };
                    let lp0 = p[i][0].max(1e-12).ln();
                    let lp1 = p[i][1].max(1e-12).ln();
                    let llr = lp1 - lp0;
                    char_llr[i][0] = llr.clamp(-3.0, 3.0) as f32;
                    if i < n_g9 {
                        s_llr += llr;
                        if llr > 0.0 { s_pos += llr; } else { s_neg += llr; }
                        s_llr2 += llr * llr;
                        s_lp0 += lp0;
                        s_lp1 += lp1;
                        if llr < mn { mn = llr; }
                        if llr > mx { mx = llr; }
                    }
                }
            } else {
                let tb = &self.tables[order - 1];
                let sm = CHARLM_SMOOTH_V140[order];
                let shift = CHARLM_BITS_V140 * (order as u64);
                for i in 0..l {
                    let lag_id = if i >= order { ids[i - order] } else { 0 };
                    let k = keys_prev[i] | (lag_id << shift);
                    keys_prev[i] = k;
                    let joint = tb.lookup_joint(k);
                    let den = tb.lookup_den(k >> CHARLM_BITS_V140);
                    p[i][0] = (joint[0] + sm * p[i][0]) / (den[0] + sm);
                    p[i][1] = (joint[1] + sm * p[i][1]) / (den[1] + sm);
                    char_hit[i][order] = if (joint[0] + joint[1]) > 0.0 { 1.0 } else { 0.0 };
                    let lp0 = p[i][0].max(1e-12).ln();
                    let lp1 = p[i][1].max(1e-12).ln();
                    let llr = lp1 - lp0;
                    char_llr[i][order] = llr.clamp(-3.0, 3.0) as f32;
                    if i < n_g9 {
                        s_llr += llr;
                        if llr > 0.0 { s_pos += llr; } else { s_neg += llr; }
                        s_llr2 += llr * llr;
                        s_lp0 += lp0;
                        s_lp1 += lp1;
                        if llr < mn { mn = llr; }
                        if llr > mx { mx = llr; }
                    }
                }
            }
            let avg = s_llr * inv_n;
            let std = ((s_llr2 * inv_n) - avg * avg).max(0.0).sqrt();
            let base = order * 8;
            raw33[base] = avg as f32;
            raw33[base + 1] = (s_pos * inv_n) as f32;
            raw33[base + 2] = (s_neg * inv_n) as f32;
            raw33[base + 3] = std as f32;
            raw33[base + 4] = (s_lp0 * inv_n) as f32;
            raw33[base + 5] = (s_lp1 * inv_n) as f32;
            raw33[base + 6] = mn as f32;
            raw33[base + 7] = mx as f32;
        }
        raw33[32] = (n_g9 as f64).ln_1p() as f32;
        self.raw33_to_9d(&raw33)
    }

    fn extract_v170_ph16_one(&self, clean_text: &str) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        out[3] = 1.0; // Q default
        out[14] = 1.0; // R42 default
        let chars: Vec<char> = clean_text.chars().take(self.max_chars).collect();
        let l = chars.len();
        if l == 0 {
            return out;
        }
        let ids: Vec<u64> = chars.iter().map(|&c| self.char_id(c)).collect();
        let mut p0: Vec<f64> = ids.iter().map(|&id| self.unigrams[id as usize][0]).collect();
        let mut keys_prev: Vec<u64> = ids.clone();
        let mut mean_h = [0.0f64; 4];
        let mut h4 = vec![0.0f64; l];
        let cov_voc_cnt = ids.iter().filter(|&&id| id >= 2).count();
        let mut cov_ge3_cnt = 0usize;

        for order in 0..CHARLM_ORDER_V140 {
            if order == 0 {
                let mut s = 0.0f64;
                for &pv in &p0 {
                    let hv = (-pv.max(1e-12).ln()).clamp(0.05, 18.0);
                    s += hv;
                }
                mean_h[0] = s / (l as f64);
            } else {
                let tb = &self.tables[order - 1];
                let sm = CHARLM_SMOOTH_V140[order];
                let shift = CHARLM_BITS_V140 * (order as u64);
                let mut s = 0.0f64;
                for i in 0..l {
                    let lag_id = if i >= order { ids[i - order] } else { 0 };
                    let k = keys_prev[i] | (lag_id << shift);
                    keys_prev[i] = k;
                    let joint = tb.lookup_joint(k);
                    let den = tb.lookup_den(k >> CHARLM_BITS_V140);
                    p0[i] = (joint[0] + sm * p0[i]) / (den[0] + sm);
                    let hv = (-p0[i].max(1e-12).ln()).clamp(0.05, 18.0);
                    s += hv;
                    if order == 2 && joint[0] > 0.0 {
                        cov_ge3_cnt += 1;
                    } else if order == 3 {
                        h4[i] = hv;
                    }
                }
                mean_h[order] = s / (l as f64);
            }
        }

        // Welford FP64 mean & variance on h4
        let mut w_mean = 0.0f64;
        let mut w_m2 = 0.0f64;
        let mut j_tail_sum = 0.0f64;
        for (idx, &x) in h4.iter().enumerate() {
            let k = (idx + 1) as f64;
            let delta = x - w_mean;
            w_mean += delta / k;
            w_m2 += delta * (x - w_mean);
            if x > 14.0 {
                j_tail_sum += x - 14.0;
            }
        }
        let var = w_m2 / (l as f64);

        let mut d_sum = 0.0f64;
        for i in 0..(l.saturating_sub(1)) {
            let diff = h4[i + 1] - h4[i];
            d_sum += diff * diff;
        }
        let d_val = if l >= 2 { d_sum / ((l - 1) as f64) } else { 0.0 };

        let valid_q = if l >= 6 && var > 1e-6 { 1.0f64 } else { 0.0f64 };
        let q_val = if valid_q > 0.5 { d_val / (var + 1e-6) } else { 1.0 };

        let mut ps = vec![0.0f64; l + 1];
        for i in 0..l {
            ps[i + 1] = ps[i] + h4[i];
        }
        let n2 = l / 2;
        let e2 = if n2 >= 3 {
            let mut s2 = 0.0f64;
            for j in 0..n2 {
                let d2 = ((ps[2 * j + 2] - ps[2 * j + 1]) - (ps[2 * j + 1] - ps[2 * j])) * 0.5;
                s2 += d2 * d2;
            }
            s2 / (n2 as f64)
        } else {
            0.0
        };
        let n4 = l / 4;
        let e4 = if n4 >= 3 {
            let mut s4 = 0.0f64;
            for j in 0..n4 {
                let d4 = ((ps[4 * j + 4] - ps[4 * j + 2]) - (ps[4 * j + 2] - ps[4 * j])) * 0.25;
                s4 += d4 * d4;
            }
            s4 / (n4 as f64)
        } else {
            0.0
        };
        let valid_haar = if n4 >= 3 { 1.0f64 } else { 0.0f64 };
        let r42 = if valid_haar > 0.5 { e4 / (e2 + 1e-4) } else { 1.0 };

        out[0] = w_mean as f32;
        out[1] = (var + 1e-4).ln() as f32;
        out[2] = (d_val + 1e-4).ln() as f32;
        out[3] = q_val as f32;
        out[4] = valid_q as f32;
        out[5] = (mean_h[0] - mean_h[3]) as f32;
        out[6] = (mean_h[1] - mean_h[2]) as f32;
        out[7] = (mean_h[2] - mean_h[3]) as f32;
        out[8] = (cov_ge3_cnt as f64 / l as f64) as f32;
        out[9] = (cov_voc_cnt as f64 / l as f64) as f32;
        out[10] = (l as f64).ln_1p() as f32;
        out[11] = (j_tail_sum / l as f64) as f32;
        out[12] = (e2 + 1e-4).ln() as f32;
        out[13] = (e4 + 1e-4).ln() as f32;
        out[14] = r42 as f32;
        out[15] = valid_haar as f32;
        out
    }

    fn score_char_span(
        &self,
        chars: &[char],
        start: usize,
        end: usize,
        keep_from: usize,
        char_llr: &mut [[f32; 4]],
        char_hit: &mut [[f32; 4]],
    ) {
        if end <= start {
            return;
        }
        let sub = &chars[start..end];
        let l = sub.len();
        let ids: Vec<u64> = sub.iter().map(|&c| self.char_id(c)).collect();
        let mut p: Vec<[f64; 2]> = ids.iter().map(|&id| self.unigrams[id as usize]).collect();
        let mut keys_prev: Vec<u64> = ids.clone();
        let off = keep_from - start;

        for order in 0..CHARLM_ORDER_V140 {
            if order == 0 {
                for i in off..l {
                    let dst = keep_from + (i - off);
                    char_hit[dst][0] = if ids[i] >= 2 { 1.0 } else { 0.0 };
                    let lp0 = p[i][0].max(1e-12).ln();
                    let lp1 = p[i][1].max(1e-12).ln();
                    char_llr[dst][0] = (lp1 - lp0).clamp(-3.0, 3.0) as f32;
                }
            } else {
                let tb = &self.tables[order - 1];
                let sm = CHARLM_SMOOTH_V140[order];
                let shift = CHARLM_BITS_V140 * (order as u64);
                for i in 0..l {
                    let lag_id = if i >= order { ids[i - order] } else { 0 };
                    let k = keys_prev[i] | (lag_id << shift);
                    keys_prev[i] = k;
                    let joint = tb.lookup_joint(k);
                    let den = tb.lookup_den(k >> CHARLM_BITS_V140);
                    p[i][0] = (joint[0] + sm * p[i][0]) / (den[0] + sm);
                    p[i][1] = (joint[1] + sm * p[i][1]) / (den[1] + sm);
                    if i >= off {
                        let dst = keep_from + (i - off);
                        char_hit[dst][order] = if (joint[0] + joint[1]) > 0.0 { 1.0 } else { 0.0 };
                        let lp0 = p[i][0].max(1e-12).ln();
                        let lp1 = p[i][1].max(1e-12).ln();
                        char_llr[dst][order] = (lp1 - lp0).clamp(-3.0, 3.0) as f32;
                    }
                }
            }
        }
    }

    fn extract_9d_and_local_from_chars(
        &self,
        clean_text: &str,
        chars: &[char],
        offs: &[(i32, i32)],
        out_row: &mut [f32],
        need_local: bool,
    ) -> [f32; CHARLM_FEAT_DIM_V140] {
        let n = chars.len();
        if !need_local || n == 0 || offs.is_empty() {
            return self.extract_9d_from_chars(chars);
        }
        let max_eval = 1024usize;
        let head_end = if n <= max_eval { n } else { max_eval / 2 };
        let n_g9 = n.min(self.max_chars);

        let mut char_llr = vec![[0.0f32; 4]; n];
        let mut char_hit = vec![[0.0f32; 4]; n];

        let g9 = if n_g9 <= head_end {
            let v9 = self.score_head_span_with_9d(chars, head_end, n_g9, &mut char_llr, &mut char_hit);
            if n > max_eval {
                let half = max_eval / 2;
                let tail_keep = n - half;
                let ctx_start = tail_keep.saturating_sub(3);
                self.score_char_span(chars, ctx_start, n, tail_keep, &mut char_llr, &mut char_hit);
            }
            v9
        } else {
            let v9 = self.extract_9d_from_chars(chars);
            let half = max_eval / 2;
            self.score_char_span(chars, 0, half, 0, &mut char_llr, &mut char_hit);
            let tail_keep = n - half;
            let ctx_start = tail_keep.saturating_sub(3);
            self.score_char_span(chars, ctx_start, n, tail_keep, &mut char_llr, &mut char_hit);
            v9
        };

        let mut valid = vec![false; n];
        for (i, &ch) in chars.iter().enumerate() {
            if (ch as u32) >= 128 {
                valid[i] = true;
            }
        }
        if clean_text.contains('<') {
            let bank = rx();
            for m in bank.pii_placeholder.find_iter(clean_text) {
                let cs = clean_text[..m.start()].chars().count();
                let ce = cs + m.as_str().chars().count();
                for v in valid.iter_mut().take(ce.min(n)).skip(cs) {
                    *v = false;
                }
            }
        }
        for i in 0..n {
            if !valid[i] {
                char_llr[i] = [0.0; 4];
                char_hit[i] = [0.0; 4];
            }
        }

        let n_tok = offs.len();
        let mut share = vec![0.0f32; n];
        for &(a, b) in offs {
            if a >= 0 && b > a && (b as usize) <= n {
                for s in &mut share[(a as usize)..(b as usize)] {
                    *s += 1.0;
                }
            }
        }
        for s in &mut share {
            if *s < 1.0 {
                *s = 1.0;
            }
        }

        let max_tok = out_row.len() / LOCAL_CHARLM_DIM_V150;
        let lim = n_tok.min(max_tok);
        for ti in 0..lim {
            let (a, b) = offs[ti];
            if a < 0 || b <= a || (a as usize) >= n {
                continue;
            }
            let au = a as usize;
            let bu = (b as usize).min(n);
            let mut w_sum = 0.0f32;
            for ci in au..bu {
                w_sum += 1.0 / share[ci];
            }
            if w_sum <= 1e-8 {
                continue;
            }
            let inv_w = 1.0 / w_sum;
            let base = ti * LOCAL_CHARLM_DIM_V150;
            let mut acc_l = [0.0f32; 4];
            let mut acc_h = [0.0f32; 4];
            for ci in au..bu {
                let wn = (1.0 / share[ci]) * inv_w;
                for k in 0..4 {
                    acc_l[k] += char_llr[ci][k] * wn;
                    acc_h[k] += char_hit[ci][k] * wn;
                }
            }
            for k in 0..4 {
                out_row[base + k] = acc_l[k];
                out_row[base + 4 + k] = acc_h[k];
            }
        }
        g9
    }

    fn extract_local_8ch_one(
        &self,
        clean_text: &str,
        starts: &[i32],
        ends: &[i32],
        out_row: &mut [f32], // len == max_len * 8
    ) {
        let n_tok = starts.len();
        if n_tok == 0 || clean_text.is_empty() {
            return;
        }
        let chars: Vec<char> = clean_text.chars().collect();
        let n = chars.len();
        if n == 0 {
            return;
        }

        // Valid mask: non-ASCII AND outside <PII> placeholders
        let mut valid = vec![false; n];
        for (i, &ch) in chars.iter().enumerate() {
            if (ch as u32) >= 128 {
                valid[i] = true;
            }
        }
        // Only run placeholder regex if '<' is present (fast-path!)
        if clean_text.contains('<') {
            let bank = rx();
            // Map byte offset -> char index once when '<' is present
            for m in bank.pii_placeholder.find_iter(clean_text) {
                let cs = clean_text[..m.start()].chars().count();
                let ce = cs + m.as_str().chars().count();
                for v in valid.iter_mut().take(ce.min(n)).skip(cs) {
                    *v = false;
                }
            }
        }

        let mut char_llr = vec![[0.0f32; 4]; n];
        let mut char_hit = vec![[0.0f32; 4]; n];
        let max_eval = 1024usize;
        if n <= max_eval {
            self.score_char_span(&chars, 0, n, 0, &mut char_llr, &mut char_hit);
        } else {
            let half = max_eval / 2;
            self.score_char_span(&chars, 0, half, 0, &mut char_llr, &mut char_hit);
            let tail_keep = n - half;
            let ctx_start = tail_keep.saturating_sub(3);
            self.score_char_span(&chars, ctx_start, n, tail_keep, &mut char_llr, &mut char_hit);
        }
        for i in 0..n {
            if !valid[i] {
                char_llr[i] = [0.0; 4];
                char_hit[i] = [0.0; 4];
            }
        }

        let mut share = vec![0.0f32; n];
        for ti in 0..n_tok {
            let a = starts[ti];
            let b = ends[ti];
            if a >= 0 && b > a && (b as usize) <= n {
                for s in &mut share[(a as usize)..(b as usize)] {
                    *s += 1.0;
                }
            }
        }
        for s in &mut share {
            if *s < 1.0 {
                *s = 1.0;
            }
        }

        let max_tok = out_row.len() / LOCAL_CHARLM_DIM_V150;
        let lim = n_tok.min(max_tok);
        for ti in 0..lim {
            let a = starts[ti];
            let b = ends[ti];
            if a < 0 || b <= a || (a as usize) >= n {
                continue;
            }
            let au = a as usize;
            let bu = (b as usize).min(n);
            let mut w_sum = 0.0f32;
            for ci in au..bu {
                w_sum += 1.0 / share[ci];
            }
            if w_sum <= 1e-8 {
                continue;
            }
            let inv_w = 1.0 / w_sum;
            let base = ti * LOCAL_CHARLM_DIM_V150;
            let mut acc_l = [0.0f32; 4];
            let mut acc_h = [0.0f32; 4];
            for ci in au..bu {
                let wn = (1.0 / share[ci]) * inv_w;
                for k in 0..4 {
                    acc_l[k] += char_llr[ci][k] * wn;
                    acc_h[k] += char_hit[ci][k] * wn;
                }
            }
            for k in 0..4 {
                out_row[base + k] = acc_l[k];
                out_row[base + 4 + k] = acc_h[k];
            }
        }
    }

    /// v1.6.2 TriSeam-R: 1-pass per-char order-4 LLR trajectory + fixed-width `win_chars` Kadane focal window
    /// + exact O(L) log-domain Interval Mixture `E_lambda` (strictly zeroed on ASCII & PII placeholders).
    fn kadane_focal_window_one(&self, clean_text: &str, win_chars: usize, lambda: f32) -> (usize, usize, f32, f32) {
        let chars: Vec<char> = clean_text.chars().collect();
        let n = chars.len();
        if n == 0 {
            return (0, 0, 0.0, 0.0);
        }
        let mut valid = vec![false; n];
        for (i, &ch) in chars.iter().enumerate() {
            if (ch as u32) >= 128 {
                valid[i] = true;
            }
        }
        if clean_text.contains('<') {
            let bank = rx();
            for m in bank.pii_placeholder.find_iter(clean_text) {
                let cs = clean_text[..m.start()].chars().count();
                let ce = cs + m.as_str().chars().count();
                for v in valid.iter_mut().take(ce.min(n)).skip(cs) {
                    *v = false;
                }
            }
        }

        let mut char_llr = vec![[0.0f32; 4]; n];
        let mut char_hit = vec![[0.0f32; 4]; n];
        self.score_char_span(&chars, 0, n, 0, &mut char_llr, &mut char_hit);

        let mut r = vec![0.0f64; n];
        for i in 0..n {
            if valid[i] {
                r[i] = char_llr[i][3] as f64;
            }
        }

        // Fixed-width sliding max-sum window (exact length-constrained Kadane for Deep focal routing)
        let w = win_chars.max(16).min(n);
        let mut cur_sum = 0.0f64;
        for &rv in r.iter().take(w) {
            cur_sum += rv;
        }
        let mut best_sum = cur_sum;
        let mut best_st = 0usize;
        for st in 1..=(n - w) {
            cur_sum += r[st + w - 1] - r[st - 1];
            if cur_sum > best_sum {
                best_sum = cur_sum;
                best_st = st;
            }
        }
        let peak_llr = (best_sum / (w as f64)) as f32;

        // Exact O(L) log-domain Interval Mixture Likelihood `log E_lambda = v_L - log Z_lambda(L)`
        let lam = (lambda as f64).clamp(1e-4, 0.9999);
        let log_lam = lam.ln();
        #[inline]
        fn logaddexp(a: f64, b: f64) -> f64 {
            let m = a.max(b);
            if m.is_infinite() {
                m
            } else {
                m + ((a - m).exp() + (b - m).exp()).ln()
            }
        }
        let mut u = 0.0f64;
        let mut v = f64::NEG_INFINITY;
        for (t, &rt) in r.iter().enumerate() {
            u = if t == 0 {
                rt
            } else {
                rt + logaddexp(0.0, log_lam + u)
            };
            v = if t == 0 { u } else { logaddexp(v, u) };
        }
        let mut z_sum = 0.0f64;
        let mut pow_l = 1.0f64;
        for k in 1..=n {
            z_sum += ((n - k + 1) as f64) * pow_l;
            pow_l *= lam;
        }
        let log_e_lam = (v - z_sum.max(1.0).ln()) as f32;
        (best_st, best_st + w, peak_llr, log_e_lam)
    }
}

fn build_charlm_core_from_py(
    vocab_chars: &str,
    vocab_ids: &[u16],
    unigrams: PyReadonlyArray2<f32>,
    table_keys: Vec<PyReadonlyArray1<u64>>,
    table_counts: Vec<PyReadonlyArray2<u32>>,
    table_contexts: Vec<PyReadonlyArray1<u64>>,
    table_den: Vec<PyReadonlyArray2<u32>>,
    feat_mean: PyReadonlyArray1<f32>,
    feat_scale: PyReadonlyArray1<f32>,
    coef: PyReadonlyArray1<f32>,
    bias: f32,
    max_chars: usize,
) -> PyResult<CharLMCore> {
    let mut ascii_vocab = [1u16; 128];
    let mut vocab_map: AHashMap<char, u16> = AHashMap::with_capacity(vocab_ids.len());
    for (ch, &id) in vocab_chars.chars().zip(vocab_ids.iter()) {
        let cp = ch as u32;
        if cp < 128 {
            ascii_vocab[cp as usize] = id;
        } else {
            vocab_map.insert(ch, id);
        }
    }
    let u_view = unigrams.as_array();
    let mut uni_vec = Vec::with_capacity(u_view.nrows());
    for i in 0..u_view.nrows() {
        uni_vec.push([u_view[[i, 0]] as f64, u_view[[i, 1]] as f64]);
    }
    let mut tables = Vec::with_capacity(table_keys.len());
    for oi in 0..table_keys.len() {
        let ks = table_keys[oi].as_slice()?;
        let cv = table_counts[oi].as_array();
        let mut joint_map: AHashMap<u64, [u32; 2]> = AHashMap::with_capacity(ks.len());
        for i in 0..ks.len() {
            joint_map.insert(ks[i], [cv[[i, 0]], cv[[i, 1]]]);
        }
        let ctxs = table_contexts[oi].as_slice()?;
        let dv = table_den[oi].as_array();
        let mut den_map: AHashMap<u64, [u32; 2]> = AHashMap::with_capacity(ctxs.len());
        for i in 0..ctxs.len() {
            den_map.insert(ctxs[i], [dv[[i, 0]], dv[[i, 1]]]);
        }
        tables.push(CharLMTable { joint_map, den_map });
    }
    let fm_s = feat_mean.as_slice()?;
    let fs_s = feat_scale.as_slice()?;
    let cf_s = coef.as_slice()?;
    let mut fm = [0.0f32; 33];
    let mut fs = [1.0f32; 33];
    let mut cf = [0.0f32; 33];
    fm.copy_from_slice(&fm_s[..33]);
    fs.copy_from_slice(&fs_s[..33]);
    cf.copy_from_slice(&cf_s[..33]);
    Ok(CharLMCore {
        ascii_vocab,
        vocab_map,
        unigrams: uni_vec,
        tables,
        feat_mean: fm,
        feat_scale: fs,
        coef: cf,
        bias,
        max_chars,
    })
}

#[pyclass]
pub struct RustOOFCharLMSet {
    full: CharLMCore,
    folds: Vec<CharLMCore>,
}

#[pymethods]
impl RustOOFCharLMSet {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        vocab_chars: &str,
        vocab_ids: Vec<u16>,
        unigrams: PyReadonlyArray2<f32>,
        table_keys: Vec<PyReadonlyArray1<u64>>,
        table_counts: Vec<PyReadonlyArray2<u32>>,
        table_contexts: Vec<PyReadonlyArray1<u64>>,
        table_den: Vec<PyReadonlyArray2<u32>>,
        feat_mean: PyReadonlyArray1<f32>,
        feat_scale: PyReadonlyArray1<f32>,
        coef: PyReadonlyArray1<f32>,
        bias: f32,
        max_chars: usize,
    ) -> PyResult<Self> {
        let full = build_charlm_core_from_py(
            vocab_chars, &vocab_ids, unigrams, table_keys, table_counts, table_contexts, table_den,
            feat_mean, feat_scale, coef, bias, max_chars,
        )?;
        Ok(Self { full, folds: Vec::new() })
    }

    #[allow(clippy::too_many_arguments)]
    fn add_fold(
        &mut self,
        vocab_chars: &str,
        vocab_ids: Vec<u16>,
        unigrams: PyReadonlyArray2<f32>,
        table_keys: Vec<PyReadonlyArray1<u64>>,
        table_counts: Vec<PyReadonlyArray2<u32>>,
        table_contexts: Vec<PyReadonlyArray1<u64>>,
        table_den: Vec<PyReadonlyArray2<u32>>,
        feat_mean: PyReadonlyArray1<f32>,
        feat_scale: PyReadonlyArray1<f32>,
        coef: PyReadonlyArray1<f32>,
        bias: f32,
        max_chars: usize,
    ) -> PyResult<()> {
        let fold = build_charlm_core_from_py(
            vocab_chars, &vocab_ids, unigrams, table_keys, table_counts, table_contexts, table_den,
            feat_mean, feat_scale, coef, bias, max_chars,
        )?;
        self.folds.push(fold);
        Ok(())
    }

    /// Parallel batch extraction of BOTH global 9d AND (optional) token-aligned local 8ch with per-row OOF fold routing!
    fn extract_9d_and_local_batch<'py>(
        &self,
        py: Python<'py>,
        clean_texts: Vec<String>,
        fold_ids: PyReadonlyArray1<'py, i32>,
        flat_starts: PyReadonlyArray1<'py, i32>,
        flat_ends: PyReadonlyArray1<'py, i32>,
        row_splits: PyReadonlyArray1<'py, i32>,
        max_len: usize,
        need_local: bool,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray3<f32>>)> {
        let n = clean_texts.len();
        let fids = fold_ids.as_slice()?.to_vec();
        let f_st = flat_starts.as_slice()?.to_vec();
        let f_en = flat_ends.as_slice()?.to_vec();
        let splits = row_splits.as_slice()?.to_vec();

        let (g9_flat, loc_flat) = py.allow_threads(|| {
            let mut g9 = vec![0.0f32; n * CHARLM_FEAT_DIM_V140];
            let mut loc = if need_local {
                vec![0.0f32; n * max_len * LOCAL_CHARLM_DIM_V150]
            } else {
                Vec::new()
            };

            if need_local {
                g9.par_chunks_mut(CHARLM_FEAT_DIM_V140)
                    .zip(loc.par_chunks_mut(max_len * LOCAL_CHARLM_DIM_V150))
                    .enumerate()
                    .for_each(|(i, (g_row, l_row))| {
                        let fid = fids[i];
                        let lm = if fid >= 0 && (fid as usize) < self.folds.len() {
                            &self.folds[fid as usize]
                        } else {
                            &self.full
                        };
                        let v9 = lm.extract_9d_one(&clean_texts[i]);
                        g_row.copy_from_slice(&v9);
                        let s0 = splits[i] as usize;
                        let s1 = splits[i + 1] as usize;
                        lm.extract_local_8ch_one(&clean_texts[i], &f_st[s0..s1], &f_en[s0..s1], l_row);
                    });
            } else {
                g9.par_chunks_mut(CHARLM_FEAT_DIM_V140)
                    .enumerate()
                    .for_each(|(i, g_row)| {
                        let fid = fids[i];
                        let lm = if fid >= 0 && (fid as usize) < self.folds.len() {
                            &self.folds[fid as usize]
                        } else {
                            &self.full
                        };
                        let v9 = lm.extract_9d_one(&clean_texts[i]);
                        g_row.copy_from_slice(&v9);
                    });
            }
            (g9, loc)
        });

        let g9_arr = Array2::from_shape_vec((n, CHARLM_FEAT_DIM_V140), g9_flat)
            .unwrap()
            .into_pyarray(py);
        let loc_arr = if need_local {
            Array3::from_shape_vec((n, max_len, LOCAL_CHARLM_DIM_V150), loc_flat)
                .unwrap()
                .into_pyarray(py)
        } else {
            Array3::<f32>::zeros((0, 0, LOCAL_CHARLM_DIM_V150)).into_pyarray(py)
        };
        Ok((g9_arr, loc_arr))
    }

    fn extract_9d_batch<'py>(
        &self,
        py: Python<'py>,
        clean_texts: Vec<String>,
        fold_ids: Option<PyReadonlyArray1<'py, i32>>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let n = clean_texts.len();
        let fids: Vec<i32> = match fold_ids {
            Some(arr) => arr.as_slice()?.to_vec(),
            None => vec![-1; n],
        };
        let g9_flat = py.allow_threads(|| {
            let mut g9 = vec![0.0f32; n * CHARLM_FEAT_DIM_V140];
            g9.par_chunks_mut(CHARLM_FEAT_DIM_V140)
                .enumerate()
                .for_each(|(i, g_row)| {
                    let fid = fids[i];
                    let lm = if fid >= 0 && (fid as usize) < self.folds.len() {
                        &self.folds[fid as usize]
                    } else {
                        &self.full
                    };
                    g_row.copy_from_slice(&lm.extract_9d_one(&clean_texts[i]));
                });
            g9
        });
        Ok(Array2::from_shape_vec((n, CHARLM_FEAT_DIM_V140), g9_flat).unwrap().into_pyarray(py))
    }

    /// v1.6.2 TriSeam-R: 1-pass Rust Kadane focal window + O(L) Interval Mixture `log E_lambda` (<0.03ms).
    #[pyo3(signature = (clean_text, win_chars=160, lambda=0.92))]
    fn kadane_focal_window(
        &self,
        py: Python<'_>,
        clean_text: &str,
        win_chars: usize,
        lambda: f32,
    ) -> (usize, usize, f32, f32) {
        py.allow_threads(|| self.full.kadane_focal_window_one(clean_text, win_chars, lambda))
    }

    /// v1.7.0 M6: Pure P_H^(1..4) 16-d features (0B extra prior, zero P_A, Rayon-parallel).
    #[pyo3(signature = (clean_texts, fold_ids=None))]
    fn extract_v170_ph16_batch<'py>(
        &self,
        py: Python<'py>,
        clean_texts: Vec<String>,
        fold_ids: Option<PyReadonlyArray1<'py, i32>>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let n = clean_texts.len();
        let fids: Vec<i32> = match fold_ids {
            Some(arr) => arr.as_slice()?.to_vec(),
            None => vec![-1; n],
        };
        let ph_flat = py.allow_threads(|| {
            let mut ph = vec![0.0f32; n * 16];
            ph.par_chunks_mut(16).enumerate().for_each(|(i, row)| {
                let fid = fids[i];
                let lm = if fid >= 0 && (fid as usize) < self.folds.len() {
                    &self.folds[fid as usize]
                } else {
                    &self.full
                };
                row.copy_from_slice(&lm.extract_v170_ph16_one(&clean_texts[i]));
            });
            ph
        });
        Ok(Array2::from_shape_vec((n, 16), ph_flat).unwrap().into_pyarray(py))
    }
}

// ---------------------------------------------------------------------------
// 3. Quote Scope 4D Bounded-Stack FSM (bit-exact with v160_discourse_causal_ops!)
// ---------------------------------------------------------------------------
fn quote_scope_from_chars(chars: &[char], offs: &[(i32, i32)], out_row: &mut [f32]) {
    let n_tok = offs.len();
    let n = chars.len();
    if n_tok == 0 || n == 0 {
        return;
    }
    let mut states = vec![0u8; n];
    let mut stack: Vec<(char, usize)> = Vec::with_capacity(4);
    let mut unknown_flag = false;
    let mut sym_dq_open = false;
    let mut sym_sq_open = false;
    let max_depth = 4usize;

    for (i, &ch) in chars.iter().enumerate() {
        let open_pair = match ch {
            '「' => Some('」'),
            '『' => Some('』'),
            '“' => Some('”'),
            '【' => Some('】'),
            '《' => Some('》'),
            _ => None,
        };
        if let Some(close_c) = open_pair {
            states[i] = 3;
            if stack.len() >= max_depth {
                unknown_flag = true;
            } else {
                stack.push((close_c, i));
            }
        } else if matches!(ch, '」' | '』' | '”' | '】' | '》') {
            states[i] = 3;
            if stack.last().map(|x| x.0) == Some(ch) {
                stack.pop();
            } else {
                unknown_flag = true;
            }
        } else if ch == '"' || ch == '\'' {
            states[i] = 3;
            let is_open = if ch == '"' { &mut sym_dq_open } else { &mut sym_sq_open };
            if !*is_open {
                if stack.len() >= max_depth {
                    unknown_flag = true;
                } else {
                    *is_open = true;
                    stack.push((ch, i));
                }
            } else if stack.last().map(|x| x.0) == Some(ch) {
                stack.pop();
                *is_open = false;
            } else {
                unknown_flag = true;
            }
        } else if unknown_flag {
            states[i] = 2;
        } else if !stack.is_empty() {
            states[i] = 1;
        } else {
            states[i] = 0;
        }
    }

    if !stack.is_empty() {
        let first_unclosed = stack.iter().map(|x| x.1).min().unwrap_or(0);
        for s in states.iter_mut().skip(first_unclosed + 1) {
            if *s != 3 {
                *s = 2;
            }
        }
    }

    let max_tok = out_row.len() / QUOTE_SCOPE_DIM_V161;
    let lim = n_tok.min(max_tok);
    for ti in 0..lim {
        let (sa, sb) = offs[ti];
        let a = sa.clamp(0, n as i32) as usize;
        let b = sb.clamp(a as i32, n as i32) as usize;
        let base = ti * QUOTE_SCOPE_DIM_V161;
        if b <= a {
            out_row[base] = 1.0;
            continue;
        }
        let inv_len = 1.0f32 / ((b - a) as f32);
        for &st in &states[a..b] {
            if (st as usize) < QUOTE_SCOPE_DIM_V161 {
                out_row[base + (st as usize)] += inv_len;
            }
        }
    }
}

fn quote_scope_one(clean_text: &str, starts: &[i32], ends: &[i32], out_row: &mut [f32]) {
    let n_tok = starts.len();
    if n_tok == 0 || clean_text.is_empty() {
        return;
    }
    let chars: Vec<char> = clean_text.chars().collect();
    let n = chars.len();
    let mut states = vec![0u8; n];
    let mut stack: Vec<(char, usize)> = Vec::with_capacity(4);
    let mut unknown_flag = false;
    let mut sym_dq_open = false;
    let mut sym_sq_open = false;
    let max_depth = 4usize;

    for (i, &ch) in chars.iter().enumerate() {
        let open_pair = match ch {
            '「' => Some('」'),
            '『' => Some('』'),
            '“' => Some('”'),
            '【' => Some('】'),
            '《' => Some('》'),
            _ => None,
        };
        if let Some(close_c) = open_pair {
            states[i] = 3;
            if stack.len() >= max_depth {
                unknown_flag = true;
            } else {
                stack.push((close_c, i));
            }
        } else if matches!(ch, '」' | '』' | '”' | '】' | '》') {
            states[i] = 3;
            if stack.last().map(|x| x.0) == Some(ch) {
                stack.pop();
            } else {
                unknown_flag = true;
            }
        } else if ch == '"' || ch == '\'' {
            states[i] = 3;
            let is_open = if ch == '"' { &mut sym_dq_open } else { &mut sym_sq_open };
            if !*is_open {
                if stack.len() >= max_depth {
                    unknown_flag = true;
                } else {
                    *is_open = true;
                    stack.push((ch, i));
                }
            } else if stack.last().map(|x| x.0) == Some(ch) {
                stack.pop();
                *is_open = false;
            } else {
                unknown_flag = true;
            }
        } else if unknown_flag {
            states[i] = 2;
        } else if !stack.is_empty() {
            states[i] = 1;
        } else {
            states[i] = 0;
        }
    }

    if !stack.is_empty() {
        let first_unclosed = stack.iter().map(|x| x.1).min().unwrap_or(0);
        for s in states.iter_mut().skip(first_unclosed + 1) {
            if *s != 3 {
                *s = 2;
            }
        }
    }

    let max_tok = out_row.len() / QUOTE_SCOPE_DIM_V161;
    let lim = n_tok.min(max_tok);
    for ti in 0..lim {
        let a = starts[ti].clamp(0, n as i32) as usize;
        let b = ends[ti].clamp(a as i32, n as i32) as usize;
        let base = ti * QUOTE_SCOPE_DIM_V161;
        if b <= a {
            out_row[base] = 1.0;
            continue;
        }
        let inv_len = 1.0f32 / ((b - a) as f32);
        for &st in &states[a..b] {
            if (st as usize) < QUOTE_SCOPE_DIM_V161 {
                out_row[base + (st as usize)] += inv_len;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. ApexChar R0++ Batch Extractor (bit-exact with v140 + v160 expanded tables!)
// ---------------------------------------------------------------------------
fn count_distinct_support_pairs(chars: &[char]) -> f32 {
    let lim = chars.len().min(256);
    if lim < 2 {
        return 0.0;
    }
    let mut pairs: AHashSet<(char, char)> = AHashSet::with_capacity(lim);
    let mut prev = chars[0];
    let mut prev_ok = prev.is_alphanumeric();
    for &ch in &chars[1..lim] {
        let ok = ch.is_alphanumeric();
        if prev_ok && ok {
            pairs.insert((prev, ch));
        }
        prev = ch;
        prev_ok = ok;
    }
    pairs.len() as f32
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn extract_apex_char_batch_rs<'py>(
    py: Python<'py>,
    clean_texts: Vec<String>,
    b2: usize,
    b3: usize,
    max_chars: usize,
    head_chars: usize,
    precomputed_9d: PyReadonlyArray2<'py, f32>,
) -> PyResult<(
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let n = clean_texts.len();
    if n == 0 {
        return Ok((
            Array2::<i64>::zeros((0, 8)).into_pyarray(py),
            Array2::<i64>::zeros((0, 8)).into_pyarray(py),
            Array2::<i64>::zeros((0, 8)).into_pyarray(py),
            Array2::<f32>::zeros((0, 8)).into_pyarray(py),
            Array2::<f32>::zeros((0, R0_FEAT_DIM_V140)).into_pyarray(py),
            Array1::<f32>::zeros(0).into_pyarray(py),
        ));
    }
    let g9_slice = precomputed_9d.as_slice()?.to_vec();
    let is_expanded = b2 != R0_B2_V130 || b3 != R0_B3_V130;
    let body_cap = max_chars.saturating_sub(2).max(8);
    let h_cap = head_chars.min(body_cap.saturating_sub(4));
    let t_cap = body_cap - h_cap;

    let (ml, c1_v, c2_v, c3_v, cm_v, cf_v, sup_v) = py.allow_threads(|| {
        // Compute max length across batch
        let char_vecs: Vec<Vec<char>> = clean_texts.par_iter().map(|s| s.chars().collect()).collect();
        let ml = char_vecs
            .par_iter()
            .map(|cv| cv.len().min(body_cap) + 2)
            .max()
            .unwrap_or(8)
            .max(8);

        let mut c1_v = vec![0i64; n * ml];
        let mut c2_v = vec![0i64; n * ml];
        let mut c3_v = vec![0i64; n * ml];
        let mut cm_v = vec![0.0f32; n * ml];
        let mut cf_v = vec![0.0f32; n * R0_FEAT_DIM_V140];
        let mut sup_v = vec![0.0f32; n];

        let b1_m = (R0_B1_V130 - 1) as u32;
        let b2_m_v140 = (R0_B2_V130 - 1) as u32;
        let b3_m_v140 = (R0_B3_V130 - 1) as u32;
        let b2_m_exp = b2.saturating_sub(1).max(2) as u64;
        let b3_m_exp = b3.saturating_sub(1).max(2) as u64;

        c1_v.par_chunks_mut(ml)
            .zip(c2_v.par_chunks_mut(ml))
            .zip(c3_v.par_chunks_mut(ml))
            .zip(cm_v.par_chunks_mut(ml))
            .zip(cf_v.par_chunks_mut(R0_FEAT_DIM_V140))
            .zip(sup_v.par_iter_mut())
            .enumerate()
            .for_each(|(i, (((((r1, r2), r3), rm), rf), rsup))| {
                let cv = &char_vecs[i];
                let sup = count_distinct_support_pairs(cv);
                *rsup = sup;

                let l_body = cv.len().min(body_cap);
                let l_tot = l_body + 2;
                let mut codes = Vec::with_capacity(l_tot);
                codes.push(2u32);
                if cv.len() > body_cap {
                    for &ch in &cv[..h_cap] {
                        codes.push(ch as u32);
                    }
                    for &ch in &cv[cv.len() - t_cap..] {
                        codes.push(ch as u32);
                    }
                } else {
                    for &ch in cv {
                        codes.push(ch as u32);
                    }
                }
                codes.push(3u32);

                for j in 0..l_tot {
                    rm[j] = 1.0;
                    let u1 = ((codes[j].wrapping_mul(2654435761) >> 20) % b1_m) + 1;
                    r1[j] = u1 as i64;
                }

                if is_expanded {
                    for j in 0..l_tot {
                        let a = r1[j] as u64;
                        let b = if j + 1 < l_tot { r1[j + 1] as u64 } else { 0 };
                        let c = if j + 2 < l_tot { r1[j + 2] as u64 } else { 0 };
                        r2[j] = ((((a.wrapping_mul(1315423911) ^ b.wrapping_mul(2654435761)) & 0x7FFF_FFFF) % b2_m_exp) + 1) as i64;
                        r3[j] = ((((a.wrapping_mul(73856093) ^ b.wrapping_mul(19349663) ^ c.wrapping_mul(83492791)) & 0x7FFF_FFFF) % b3_m_exp) + 1) as i64;
                    }
                } else {
                    if l_tot >= 2 {
                        let mut last_u2 = 1i64;
                        for j in 0..(l_tot - 1) {
                            let h2 = codes[j].wrapping_mul(1315423911) ^ codes[j + 1].wrapping_mul(2654435761);
                            let u2 = (((h2 >> 18) % b2_m_v140) + 1) as i64;
                            r2[j] = u2;
                            last_u2 = u2;
                        }
                        r2[l_tot - 1] = last_u2;
                    }
                    if l_tot >= 3 {
                        let mut last_u3 = 1i64;
                        for j in 0..(l_tot - 2) {
                            let h3 = codes[j].wrapping_mul(1315423911)
                                ^ codes[j + 1].wrapping_mul(2654435761)
                                ^ codes[j + 2].wrapping_mul(2246822519);
                            let u3 = (((h3 >> 19) % b3_m_v140) + 1) as i64;
                            r3[j] = u3;
                            last_u3 = u3;
                        }
                        r3[l_tot - 2] = last_u3;
                        r3[l_tot - 1] = last_u3;
                    } else {
                        for j in 0..l_tot {
                            r3[j] = r1[j];
                        }
                    }
                }

                // 17-d structural scalars on first 512 chars
                let lf = cv.len().max(1) as f64;
                let lb = cv.len().min(512).max(1);
                let inv_l = 1.0 / (lb as f64);
                let mut cjk = 0u32;
                let mut alnum = 0u32;
                let mut digits = 0u32;
                let mut spaces = 0u32;
                let mut newlines = 0u32;
                let mut cn_comma = 0u32;
                let mut cn_period = 0u32;
                let mut cn_colon = 0u32;
                let mut cn_semi = 0u32;
                let mut emdash = 0u32;
                let mut quote_cn = 0u32;
                let mut bracket_emo = 0u32;
                let mut qmark = 0u32;
                let mut exclam = 0u32;
                let mut uniq: AHashSet<u32> = AHashSet::with_capacity(lb.min(128));

                if cv.is_empty() {
                    uniq.insert(0);
                } else {
                    for &ch in cv.iter().take(512) {
                        let cp = ch as u32;
                        uniq.insert(cp);
                        if (0x4E00..=0x9FFF).contains(&cp) {
                            cjk += 1;
                        } else if (48..=57).contains(&cp) {
                            alnum += 1;
                            digits += 1;
                        } else if (65..=90).contains(&cp) || (97..=122).contains(&cp) {
                            alnum += 1;
                        } else {
                            match cp {
                                32 | 9 => spaces += 1,
                                10 => newlines += 1,
                                0xFF0C | 44 => cn_comma += 1,
                                0x3002 => cn_period += 1,
                                0xFF1A | 58 => cn_colon += 1,
                                0xFF1B | 59 => cn_semi += 1,
                                0x2014 | 0x2015 => emdash += 1,
                                0x300C | 0x300D | 0x201C | 0x201D => quote_cn += 1,
                                91 => bracket_emo += 1,
                                63 | 0xFF1F => qmark += 1,
                                33 | 0xFF01 => exclam += 1,
                                _ => {}
                            }
                        }
                    }
                }
                let ends_per = if clean_texts[i].trim().ends_with('。') { 1.0f32 } else { 0.0f32 };
                rf[0] = (lf.ln_1p() / 6.0) as f32;
                rf[1] = (cjk as f64 * inv_l) as f32;
                rf[2] = (alnum as f64 * inv_l) as f32;
                rf[3] = (digits as f64 * inv_l) as f32;
                rf[4] = (spaces as f64 * inv_l) as f32;
                rf[5] = ((newlines as f64) / 6.0).min(1.0) as f32;
                rf[6] = ((cn_comma as f64) * inv_l * 10.0).min(1.0) as f32;
                rf[7] = ((cn_period as f64) * inv_l * 10.0).min(1.0) as f32;
                rf[8] = ((cn_colon as f64) * 0.25).min(1.0) as f32;
                rf[9] = ((cn_semi as f64) * 0.25).min(1.0) as f32;
                rf[10] = ((emdash as f64) * 0.25).min(1.0) as f32;
                rf[11] = ((quote_cn as f64) * 0.25).min(1.0) as f32;
                rf[12] = ((bracket_emo as f64) * 0.25).min(1.0) as f32;
                rf[13] = (((qmark + exclam) as f64) * inv_l * 10.0).min(1.0) as f32;
                rf[14] = ends_per;
                rf[15] = (uniq.len() as f64 * inv_l) as f32;
                rf[16] = ((sup as f64) / 32.0).min(3.0) as f32;
                // Copy precomputed 9d CharLM features
                let g0 = i * CHARLM_FEAT_DIM_V140;
                rf[R0_STRUCT_DIM_V140..R0_FEAT_DIM_V140].copy_from_slice(&g9_slice[g0..g0 + CHARLM_FEAT_DIM_V140]);
            });

        (ml, c1_v, c2_v, c3_v, cm_v, cf_v, sup_v)
    });

    Ok((
        Array2::from_shape_vec((n, ml), c1_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, ml), c2_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, ml), c3_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, ml), cm_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, R0_FEAT_DIM_V140), cf_v).unwrap().into_pyarray(py),
        Array1::from_vec(sup_v).into_pyarray(py),
    ))
}

// ---------------------------------------------------------------------------
// 5. Parallel Batch Canonicalize + Style-56D + Quote-Scope + Engram Builder
// ---------------------------------------------------------------------------
#[pyfunction]
fn canonicalize_and_style56_batch_rs<'py>(
    py: Python<'py>,
    raw_texts: Vec<String>,
    max_chars_canon: usize,
    max_chars_style: usize,
) -> PyResult<(Vec<String>, Bound<'py, PyArray2<f32>>)> {
    let n = raw_texts.len();
    let (cleans, f56_flat) = py.allow_threads(|| {
        let mut cleans = vec![String::new(); n];
        let mut f56 = vec![0.0f32; n * STYLE_FEAT_DIM_V11];
        cleans
            .par_iter_mut()
            .zip(f56.par_chunks_mut(STYLE_FEAT_DIM_V11))
            .enumerate()
            .for_each(|(i, (cl_out, st_out))| {
                let (cl, _) = canonicalize_v150_single(&raw_texts[i], max_chars_canon);
                let feat = extract_style_56d_from_v150_clean(&cl, max_chars_style);
                st_out.copy_from_slice(&feat);
                *cl_out = cl;
            });
        (cleans, f56)
    });
    let arr = Array2::from_shape_vec((n, STYLE_FEAT_DIM_V11), f56_flat).unwrap().into_pyarray(py);
    Ok((cleans, arr))
}

#[pyfunction]
fn style56_from_clean_batch_rs<'py>(
    py: Python<'py>,
    clean_texts: Vec<String>,
    max_chars_style: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let n = clean_texts.len();
    let f56_flat = py.allow_threads(|| {
        let mut f56 = vec![0.0f32; n * STYLE_FEAT_DIM_V11];
        f56.par_chunks_mut(STYLE_FEAT_DIM_V11)
            .enumerate()
            .for_each(|(i, st_out)| {
                let feat = extract_style_56d_from_v150_clean(&clean_texts[i], max_chars_style);
                st_out.copy_from_slice(&feat);
            });
        f56
    });
    Ok(Array2::from_shape_vec((n, STYLE_FEAT_DIM_V11), f56_flat).unwrap().into_pyarray(py))
}

#[pyfunction]
fn canonicalize_v150_batch_rs(py: Python<'_>, raw_texts: Vec<String>, max_chars: usize) -> Vec<String> {
    py.allow_threads(|| {
        raw_texts
            .par_iter()
            .map(|t| canonicalize_v150_single(t, max_chars).0)
            .collect()
    })
}

#[pyfunction]
fn canonicalize_v150_with_spoof_batch_rs<'py>(
    py: Python<'py>,
    raw_texts: Vec<String>,
    max_chars: usize,
) -> PyResult<(Vec<String>, Bound<'py, PyArray1<f32>>)> {
    let n = raw_texts.len();
    let (cleans, spoofs) = py.allow_threads(|| {
        let mut cleans = vec![String::new(); n];
        let mut spoofs = vec![0.0f32; n];
        cleans
            .par_iter_mut()
            .zip(spoofs.par_iter_mut())
            .enumerate()
            .for_each(|(i, (cl_out, sp_out))| {
                let (cl, meta) = canonicalize_v150_single(&raw_texts[i], max_chars);
                *cl_out = cl;
                *sp_out = meta.spoof_any;
            });
        (cleans, spoofs)
    });
    Ok((cleans, Array1::from_vec(spoofs).into_pyarray(py)))
}

#[pyfunction]
fn extract_quote_scope_4d_batch_rs<'py>(
    py: Python<'py>,
    clean_texts: Vec<String>,
    flat_starts: PyReadonlyArray1<'py, i32>,
    flat_ends: PyReadonlyArray1<'py, i32>,
    row_splits: PyReadonlyArray1<'py, i32>,
    max_len: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let n = clean_texts.len();
    let f_st = flat_starts.as_slice()?.to_vec();
    let f_en = flat_ends.as_slice()?.to_vec();
    let splits = row_splits.as_slice()?.to_vec();
    let qsc_flat = py.allow_threads(|| {
        let mut qsc = vec![0.0f32; n * max_len * QUOTE_SCOPE_DIM_V161];
        qsc.par_chunks_mut(max_len * QUOTE_SCOPE_DIM_V161)
            .enumerate()
            .for_each(|(i, q_row)| {
                let s0 = splits[i] as usize;
                let s1 = splits[i + 1] as usize;
                quote_scope_one(&clean_texts[i], &f_st[s0..s1], &f_en[s0..s1], q_row);
            });
        qsc
    });
    Ok(Array3::from_shape_vec((n, max_len, QUOTE_SCOPE_DIM_V161), qsc_flat).unwrap().into_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn build_bpe_engram_tensors_rs<'py>(
    py: Python<'py>,
    flat_ids: PyReadonlyArray1<'py, i64>,
    row_splits: PyReadonlyArray1<'py, i32>,
    max_len: usize,
    pad_id: i64,
    engram_buckets: usize,
    trigram_buckets: usize,
) -> PyResult<(
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
)> {
    let f_ids = flat_ids.as_slice()?.to_vec();
    let splits = row_splits.as_slice()?.to_vec();
    let n = splits.len().saturating_sub(1);
    let eg_m = (engram_buckets.saturating_sub(1)).max(1) as u64;
    let tg_m = (trigram_buckets.saturating_sub(1)).max(1) as u64;

    let (ids_v, msk_v, eg_v, tg_v) = py.allow_threads(|| {
        let mut ids_v = vec![pad_id; n * max_len];
        let mut msk_v = vec![0i64; n * max_len];
        let mut eg_v = vec![0i64; n * max_len];
        let mut tg_v = vec![0i64; n * max_len];

        ids_v
            .par_chunks_mut(max_len)
            .zip(msk_v.par_chunks_mut(max_len))
            .zip(eg_v.par_chunks_mut(max_len))
            .zip(tg_v.par_chunks_mut(max_len))
            .enumerate()
            .for_each(|(i, (((ri, rm), re), rt))| {
                let s0 = splits[i] as usize;
                let s1 = splits[i + 1] as usize;
                let ns = (s1 - s0).min(max_len);
                let mut p2 = 0u64;
                let mut p1 = 0u64;
                for j in 0..ns {
                    let tid = f_ids[s0 + j];
                    let tu = tid as u64;
                    ri[j] = tid;
                    rm[j] = 1;
                    let h2 = ((p1.wrapping_mul(1315423911)) ^ (tu.wrapping_mul(2654435761))) & 0xFFFF_FFFF;
                    re[j] = ((h2 % eg_m) + 1) as i64;
                    let h3 = ((p2.wrapping_mul(2246822519)) ^ (p1.wrapping_mul(1315423911)) ^ (tu.wrapping_mul(2654435761))) & 0xFFFF_FFFF;
                    rt[j] = ((h3 % tg_m) + 1) as i64;
                    p2 = p1;
                    p1 = tu;
                }
            });
        (ids_v, msk_v, eg_v, tg_v)
    });

    Ok((
        Array2::from_shape_vec((n, max_len), ids_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, max_len), msk_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, max_len), eg_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, max_len), tg_v).unwrap().into_pyarray(py),
    ))
}

// ---------------------------------------------------------------------------
// 6. Turbo v3 Fused Single-Pass Post-BPE + R0 + Pure-Rust SHA16 Batch Engine
// ---------------------------------------------------------------------------
#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_apex_char_row(
    clean_text: &str,
    cv: &[char],
    g9: &[f32; CHARLM_FEAT_DIM_V140],
    is_expanded: bool,
    body_cap: usize,
    h_cap: usize,
    t_cap: usize,
    b1_m: u32,
    b2_m_v140: u32,
    b3_m_v140: u32,
    b2_m_exp: u64,
    b3_m_exp: u64,
    r1: &mut [i64],
    r2: &mut [i64],
    r3: &mut [i64],
    rm: &mut [f32],
    rf: &mut [f32],
) -> f32 {
    let sup = count_distinct_support_pairs(cv);
    let l_body = cv.len().min(body_cap);
    let l_tot = l_body + 2;
    let mut codes = Vec::with_capacity(l_tot);
    codes.push(2u32);
    if cv.len() > body_cap {
        for &ch in &cv[..h_cap] {
            codes.push(ch as u32);
        }
        for &ch in &cv[cv.len() - t_cap..] {
            codes.push(ch as u32);
        }
    } else {
        for &ch in cv {
            codes.push(ch as u32);
        }
    }
    codes.push(3u32);

    for j in 0..l_tot {
        rm[j] = 1.0;
        let u1 = ((codes[j].wrapping_mul(2654435761) >> 20) % b1_m) + 1;
        r1[j] = u1 as i64;
    }

    if is_expanded {
        for j in 0..l_tot {
            let a = r1[j] as u64;
            let b = if j + 1 < l_tot { r1[j + 1] as u64 } else { 0 };
            let c = if j + 2 < l_tot { r1[j + 2] as u64 } else { 0 };
            r2[j] = ((((a.wrapping_mul(1315423911) ^ b.wrapping_mul(2654435761)) & 0x7FFF_FFFF) % b2_m_exp) + 1) as i64;
            r3[j] = ((((a.wrapping_mul(73856093) ^ b.wrapping_mul(19349663) ^ c.wrapping_mul(83492791)) & 0x7FFF_FFFF) % b3_m_exp) + 1) as i64;
        }
    } else {
        if l_tot >= 2 {
            let mut last_u2 = 1i64;
            for j in 0..(l_tot - 1) {
                let h2 = codes[j].wrapping_mul(1315423911) ^ codes[j + 1].wrapping_mul(2654435761);
                let u2 = (((h2 >> 18) % b2_m_v140) + 1) as i64;
                r2[j] = u2;
                last_u2 = u2;
            }
            r2[l_tot - 1] = last_u2;
        }
        if l_tot >= 3 {
            let mut last_u3 = 1i64;
            for j in 0..(l_tot - 2) {
                let h3 = codes[j].wrapping_mul(1315423911)
                    ^ codes[j + 1].wrapping_mul(2654435761)
                    ^ codes[j + 2].wrapping_mul(2246822519);
                let u3 = (((h3 >> 19) % b3_m_v140) + 1) as i64;
                r3[j] = u3;
                last_u3 = u3;
            }
            r3[l_tot - 2] = last_u3;
            r3[l_tot - 1] = last_u3;
        } else {
            for j in 0..l_tot {
                r3[j] = r1[j];
            }
        }
    }

    let lf = cv.len().max(1) as f64;
    let lb = cv.len().min(512).max(1);
    let inv_l = 1.0 / (lb as f64);
    let mut cjk = 0u32;
    let mut alnum = 0u32;
    let mut digits = 0u32;
    let mut spaces = 0u32;
    let mut newlines = 0u32;
    let mut cn_comma = 0u32;
    let mut cn_period = 0u32;
    let mut cn_colon = 0u32;
    let mut cn_semi = 0u32;
    let mut emdash = 0u32;
    let mut quote_cn = 0u32;
    let mut bracket_emo = 0u32;
    let mut qmark = 0u32;
    let mut exclam = 0u32;
    let mut uniq: AHashSet<u32> = AHashSet::with_capacity(lb.min(128));

    if cv.is_empty() {
        uniq.insert(0);
    } else {
        for &ch in cv.iter().take(512) {
            let cp = ch as u32;
            uniq.insert(cp);
            if (0x4E00..=0x9FFF).contains(&cp) {
                cjk += 1;
            } else if (48..=57).contains(&cp) {
                alnum += 1;
                digits += 1;
            } else if (65..=90).contains(&cp) || (97..=122).contains(&cp) {
                alnum += 1;
            } else {
                match cp {
                    32 | 9 => spaces += 1,
                    10 => newlines += 1,
                    0xFF0C | 44 => cn_comma += 1,
                    0x3002 => cn_period += 1,
                    0xFF1A | 58 => cn_colon += 1,
                    0xFF1B | 59 => cn_semi += 1,
                    0x2014 | 0x2015 => emdash += 1,
                    0x300C | 0x300D | 0x201C | 0x201D => quote_cn += 1,
                    91 => bracket_emo += 1,
                    63 | 0xFF1F => qmark += 1,
                    33 | 0xFF01 => exclam += 1,
                    _ => {}
                }
            }
        }
    }
    let ends_per = if clean_text.trim().ends_with('。') { 1.0f32 } else { 0.0f32 };
    rf[0] = (lf.ln_1p() / 6.0) as f32;
    rf[1] = (cjk as f64 * inv_l) as f32;
    rf[2] = (alnum as f64 * inv_l) as f32;
    rf[3] = (digits as f64 * inv_l) as f32;
    rf[4] = (spaces as f64 * inv_l) as f32;
    rf[5] = ((newlines as f64) / 6.0).min(1.0) as f32;
    rf[6] = ((cn_comma as f64) * inv_l * 10.0).min(1.0) as f32;
    rf[7] = ((cn_period as f64) * inv_l * 10.0).min(1.0) as f32;
    rf[8] = ((cn_colon as f64) * 0.25).min(1.0) as f32;
    rf[9] = ((cn_semi as f64) * 0.25).min(1.0) as f32;
    rf[10] = ((emdash as f64) * 0.25).min(1.0) as f32;
    rf[11] = ((quote_cn as f64) * 0.25).min(1.0) as f32;
    rf[12] = ((bracket_emo as f64) * 0.25).min(1.0) as f32;
    rf[13] = (((qmark + exclam) as f64) * inv_l * 10.0).min(1.0) as f32;
    rf[14] = ends_per;
    rf[15] = (uniq.len() as f64 * inv_l) as f32;
    rf[16] = ((sup as f64) / 32.0).min(3.0) as f32;
    rf[R0_STRUCT_DIM_V140..R0_FEAT_DIM_V140].copy_from_slice(g9);
    sup
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn extract_post_bpe_all_rs<'py>(
    py: Python<'py>,
    clean_texts: Vec<String>,
    enc_ids: Vec<Vec<i64>>,
    enc_offs: Vec<Vec<(i32, i32)>>,
    bos_id: i64,
    eos_id: i64,
    pad_id: i64,
    max_len: usize,
    head_len: usize,
    bucket_len: bool,
    engram_buckets: usize,
    trigram_buckets: usize,
    charlm: Option<PyRef<'py, RustOOFCharLMSet>>,
    fold_ids: Option<PyReadonlyArray1<'py, i32>>,
    use_local_charlm: bool,
    need_quote_scope: bool,
    need_r0: bool,
    r0_b2: usize,
    r0_b3: usize,
    r0_max_chars: usize,
    r0_head_chars: usize,
) -> PyResult<(
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let n = clean_texts.len();
    if n == 0 {
        return Ok((
            Array2::<i64>::zeros((0, 2)).into_pyarray(py),
            Array2::<i64>::zeros((0, 2)).into_pyarray(py),
            Array2::<i64>::zeros((0, 2)).into_pyarray(py),
            Array2::<i64>::zeros((0, 2)).into_pyarray(py),
            Array3::<f32>::zeros((0, 2, LOCAL_CHARLM_DIM_V150)).into_pyarray(py),
            Array3::<f32>::zeros((0, 2, QUOTE_SCOPE_DIM_V161)).into_pyarray(py),
            Array2::<i64>::zeros((0, 8)).into_pyarray(py),
            Array2::<i64>::zeros((0, 8)).into_pyarray(py),
            Array2::<i64>::zeros((0, 8)).into_pyarray(py),
            Array2::<f32>::zeros((0, 8)).into_pyarray(py),
            Array2::<f32>::zeros((0, R0_FEAT_DIM_V140)).into_pyarray(py),
            Array1::<f32>::zeros(0).into_pyarray(py),
        ));
    }
    let fids: Vec<i32> = match fold_ids {
        Some(arr) => arr.as_slice()?.to_vec(),
        None => vec![-1; n],
    };
    let charlm_ref: Option<&RustOOFCharLMSet> = charlm.as_deref();

    let inner = max_len.saturating_sub(2).max(2);
    let h_cap_bpe = head_len.min(inner.saturating_sub(8));
    let t_cap_bpe = inner - h_cap_bpe;
    let eg_m = engram_buckets.saturating_sub(1).max(1) as u64;
    let tg_m = trigram_buckets.saturating_sub(1).max(1) as u64;

    let is_expanded = r0_b2 != R0_B2_V130 || r0_b3 != R0_B3_V130;
    let body_cap = r0_max_chars.saturating_sub(2).max(8);
    let h_cap_r0 = r0_head_chars.min(body_cap.saturating_sub(4));
    let t_cap_r0 = body_cap - h_cap_r0;
    let b1_m = (R0_B1_V130 - 1) as u32;
    let b2_m_v140 = (R0_B2_V130 - 1) as u32;
    let b3_m_v140 = (R0_B3_V130 - 1) as u32;
    let b2_m_exp = r0_b2.saturating_sub(1).max(2) as u64;
    let b3_m_exp = r0_b3.saturating_sub(1).max(2) as u64;

    let (ml, ml_r0, ids_v, msk_v, eg_v, tg_v, loc_v, qsc_v, c1_v, c2_v, c3_v, cm_v, cf_v, sup_v) = py.allow_threads(|| {
        let ml_raw = enc_ids
            .iter()
            .map(|v| v.len().min(inner) + 2)
            .max()
            .unwrap_or(2)
            .max(2);
        let max_even = if max_len % 2 == 0 { max_len } else { max_len + 1 };
        let ml = if bucket_len {
            let b16 = ((ml_raw + 15) / 16) * 16;
            b16.min(max_even).max(16)
        } else {
            ml_raw + (ml_raw & 1)
        };

        let char_vecs: Vec<Vec<char>> = clean_texts.par_iter().map(|s| s.chars().collect()).collect();
        let ml_r0 = if need_r0 {
            char_vecs
                .par_iter()
                .map(|cv| cv.len().min(body_cap) + 2)
                .max()
                .unwrap_or(8)
                .max(8)
        } else {
            0
        };

        let mut ids_v = vec![pad_id; n * ml];
        let mut msk_v = vec![0i64; n * ml];
        let mut eg_v = vec![0i64; n * ml];
        let mut tg_v = vec![0i64; n * ml];
        let mut loc_v = vec![0.0f32; n * ml * LOCAL_CHARLM_DIM_V150];
        let mut qsc_v = if need_quote_scope {
            vec![0.0f32; n * ml * QUOTE_SCOPE_DIM_V161]
        } else {
            Vec::new()
        };
        let mut c1_v = if need_r0 { vec![0i64; n * ml_r0] } else { Vec::new() };
        let mut c2_v = if need_r0 { vec![0i64; n * ml_r0] } else { Vec::new() };
        let mut c3_v = if need_r0 { vec![0i64; n * ml_r0] } else { Vec::new() };
        let mut cm_v = if need_r0 { vec![0.0f32; n * ml_r0] } else { Vec::new() };
        let mut cf_v = if need_r0 { vec![0.0f32; n * R0_FEAT_DIM_V140] } else { Vec::new() };
        let mut sup_v = if need_r0 { vec![0.0f32; n] } else { Vec::new() };

        // Single parallel pass across all rows sharing `char_vecs[i]`!
        let run_row = |i: usize,
                       ri: &mut [i64],
                       rm: &mut [i64],
                       re: &mut [i64],
                       rt: &mut [i64],
                       rloc: &mut [f32],
                       rqsc: Option<&mut [f32]>,
                       r0_out: Option<(&mut [i64], &mut [i64], &mut [i64], &mut [f32], &mut [f32], &mut f32)>| {
            let raw_ids = &enc_ids[i];
            let raw_offs = &enc_offs[i];
            let l_body = raw_ids.len().min(inner);
            let ns = (l_body + 2).min(ml);
            let mut full_offs: Vec<(i32, i32)> = Vec::with_capacity(ns);
            full_offs.push((-1, -1));

            let mut p2 = 0u64;
            let mut p1 = 0u64;
            let mut push_tok = |j: usize, tid: i64| {
                let tu = tid as u64;
                ri[j] = tid;
                rm[j] = 1;
                let h2 = ((p1.wrapping_mul(1315423911)) ^ (tu.wrapping_mul(2654435761))) & 0xFFFF_FFFF;
                re[j] = ((h2 % eg_m) + 1) as i64;
                let h3 = ((p2.wrapping_mul(2246822519)) ^ (p1.wrapping_mul(1315423911)) ^ (tu.wrapping_mul(2654435761))) & 0xFFFF_FFFF;
                rt[j] = ((h3 % tg_m) + 1) as i64;
                p2 = p1;
                p1 = tu;
            };

            push_tok(0, bos_id);
            let mut pos = 1usize;
            if raw_ids.len() > inner {
                for k in 0..h_cap_bpe {
                    if pos + 1 >= ns { break; }
                    push_tok(pos, raw_ids[k]);
                    full_offs.push(raw_offs[k]);
                    pos += 1;
                }
                let t_st = raw_ids.len() - t_cap_bpe;
                for k in t_st..raw_ids.len() {
                    if pos + 1 >= ns { break; }
                    push_tok(pos, raw_ids[k]);
                    full_offs.push(raw_offs[k]);
                    pos += 1;
                }
            } else {
                for k in 0..raw_ids.len() {
                    if pos + 1 >= ns { break; }
                    push_tok(pos, raw_ids[k]);
                    full_offs.push(raw_offs[k]);
                    pos += 1;
                }
            }
            if pos < ns {
                push_tok(pos, eos_id);
                full_offs.push((-1, -1));
            }

            let cv = &char_vecs[i];
            let g9 = if let Some(clm) = charlm_ref {
                let fid = fids[i];
                let lm = if fid >= 0 && (fid as usize) < clm.folds.len() {
                    &clm.folds[fid as usize]
                } else {
                    &clm.full
                };
                lm.extract_9d_and_local_from_chars(&clean_texts[i], cv, &full_offs, rloc, use_local_charlm)
            } else {
                [0.0f32; CHARLM_FEAT_DIM_V140]
            };

            if let Some(q_row) = rqsc {
                quote_scope_from_chars(cv, &full_offs, q_row);
            }
            if let Some((r1, r2, r3, rm_c, rf, rsup)) = r0_out {
                *rsup = fill_apex_char_row(
                    &clean_texts[i], cv, &g9, is_expanded, body_cap, h_cap_r0, t_cap_r0,
                    b1_m, b2_m_v140, b3_m_v140, b2_m_exp, b3_m_exp, r1, r2, r3, rm_c, rf,
                );
            }
        };

        if need_quote_scope && need_r0 {
            ids_v.par_chunks_mut(ml)
                .zip(msk_v.par_chunks_mut(ml))
                .zip(eg_v.par_chunks_mut(ml))
                .zip(tg_v.par_chunks_mut(ml))
                .zip(loc_v.par_chunks_mut(ml * LOCAL_CHARLM_DIM_V150))
                .zip(qsc_v.par_chunks_mut(ml * QUOTE_SCOPE_DIM_V161))
                .zip(c1_v.par_chunks_mut(ml_r0))
                .zip(c2_v.par_chunks_mut(ml_r0))
                .zip(c3_v.par_chunks_mut(ml_r0))
                .zip(cm_v.par_chunks_mut(ml_r0))
                .zip(cf_v.par_chunks_mut(R0_FEAT_DIM_V140))
                .zip(sup_v.par_iter_mut())
                .enumerate()
                .for_each(|(i, (((((((((((ri, rm), re), rt), rloc), rqsc), r1), r2), r3), rmc), rf), rsup))| {
                    run_row(i, ri, rm, re, rt, rloc, Some(rqsc), Some((r1, r2, r3, rmc, rf, rsup)));
                });
        } else if !need_quote_scope && need_r0 {
            ids_v.par_chunks_mut(ml)
                .zip(msk_v.par_chunks_mut(ml))
                .zip(eg_v.par_chunks_mut(ml))
                .zip(tg_v.par_chunks_mut(ml))
                .zip(loc_v.par_chunks_mut(ml * LOCAL_CHARLM_DIM_V150))
                .zip(c1_v.par_chunks_mut(ml_r0))
                .zip(c2_v.par_chunks_mut(ml_r0))
                .zip(c3_v.par_chunks_mut(ml_r0))
                .zip(cm_v.par_chunks_mut(ml_r0))
                .zip(cf_v.par_chunks_mut(R0_FEAT_DIM_V140))
                .zip(sup_v.par_iter_mut())
                .enumerate()
                .for_each(|(i, ((((((((((ri, rm), re), rt), rloc), r1), r2), r3), rmc), rf), rsup))| {
                    run_row(i, ri, rm, re, rt, rloc, None, Some((r1, r2, r3, rmc, rf, rsup)));
                });
        } else if need_quote_scope {
            ids_v.par_chunks_mut(ml)
                .zip(msk_v.par_chunks_mut(ml))
                .zip(eg_v.par_chunks_mut(ml))
                .zip(tg_v.par_chunks_mut(ml))
                .zip(loc_v.par_chunks_mut(ml * LOCAL_CHARLM_DIM_V150))
                .zip(qsc_v.par_chunks_mut(ml * QUOTE_SCOPE_DIM_V161))
                .enumerate()
                .for_each(|(i, (((((ri, rm), re), rt), rloc), rqsc))| {
                    run_row(i, ri, rm, re, rt, rloc, Some(rqsc), None);
                });
        } else {
            ids_v.par_chunks_mut(ml)
                .zip(msk_v.par_chunks_mut(ml))
                .zip(eg_v.par_chunks_mut(ml))
                .zip(tg_v.par_chunks_mut(ml))
                .zip(loc_v.par_chunks_mut(ml * LOCAL_CHARLM_DIM_V150))
                .enumerate()
                .for_each(|(i, ((((ri, rm), re), rt), rloc))| {
                    run_row(i, ri, rm, re, rt, rloc, None, None);
                });
        }

        (ml, ml_r0, ids_v, msk_v, eg_v, tg_v, loc_v, qsc_v, c1_v, c2_v, c3_v, cm_v, cf_v, sup_v)
    });

    Ok((
        Array2::from_shape_vec((n, ml), ids_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, ml), msk_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, ml), eg_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, ml), tg_v).unwrap().into_pyarray(py),
        Array3::from_shape_vec((n, ml, LOCAL_CHARLM_DIM_V150), loc_v).unwrap().into_pyarray(py),
        if need_quote_scope {
            Array3::from_shape_vec((n, ml, QUOTE_SCOPE_DIM_V161), qsc_v).unwrap().into_pyarray(py)
        } else {
            Array3::<f32>::zeros((0, 0, QUOTE_SCOPE_DIM_V161)).into_pyarray(py)
        },
        if need_r0 { Array2::from_shape_vec((n, ml_r0), c1_v).unwrap().into_pyarray(py) } else { Array2::<i64>::zeros((0, 0)).into_pyarray(py) },
        if need_r0 { Array2::from_shape_vec((n, ml_r0), c2_v).unwrap().into_pyarray(py) } else { Array2::<i64>::zeros((0, 0)).into_pyarray(py) },
        if need_r0 { Array2::from_shape_vec((n, ml_r0), c3_v).unwrap().into_pyarray(py) } else { Array2::<i64>::zeros((0, 0)).into_pyarray(py) },
        if need_r0 { Array2::from_shape_vec((n, ml_r0), cm_v).unwrap().into_pyarray(py) } else { Array2::<f32>::zeros((0, 0)).into_pyarray(py) },
        if need_r0 { Array2::from_shape_vec((n, R0_FEAT_DIM_V140), cf_v).unwrap().into_pyarray(py) } else { Array2::<f32>::zeros((0, R0_FEAT_DIM_V140)).into_pyarray(py) },
        if need_r0 { Array1::from_vec(sup_v).into_pyarray(py) } else { Array1::<f32>::zeros(0).into_pyarray(py) },
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn extract_r0_only_batch_rs<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    already_canonical: bool,
    max_chars_canon: usize,
    charlm: Option<PyRef<'py, RustOOFCharLMSet>>,
    fold_ids: Option<PyReadonlyArray1<'py, i32>>,
    r0_b2: usize,
    r0_b3: usize,
    r0_max_chars: usize,
    r0_head_chars: usize,
) -> PyResult<(
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let n = texts.len();
    if n == 0 {
        return Ok((
            Array2::<i64>::zeros((0, 8)).into_pyarray(py),
            Array2::<i64>::zeros((0, 8)).into_pyarray(py),
            Array2::<i64>::zeros((0, 8)).into_pyarray(py),
            Array2::<f32>::zeros((0, 8)).into_pyarray(py),
            Array2::<f32>::zeros((0, R0_FEAT_DIM_V140)).into_pyarray(py),
            Array1::<f32>::zeros(0).into_pyarray(py),
        ));
    }
    let fids: Vec<i32> = match fold_ids {
        Some(arr) => arr.as_slice()?.to_vec(),
        None => vec![-1; n],
    };
    let charlm_ref: Option<&RustOOFCharLMSet> = charlm.as_deref();
    let is_expanded = r0_b2 != R0_B2_V130 || r0_b3 != R0_B3_V130;
    let body_cap = r0_max_chars.saturating_sub(2).max(8);
    let h_cap_r0 = r0_head_chars.min(body_cap.saturating_sub(4));
    let t_cap_r0 = body_cap - h_cap_r0;
    let b1_m = (R0_B1_V130 - 1) as u32;
    let b2_m_v140 = (R0_B2_V130 - 1) as u32;
    let b3_m_v140 = (R0_B3_V130 - 1) as u32;
    let b2_m_exp = r0_b2.saturating_sub(1).max(2) as u64;
    let b3_m_exp = r0_b3.saturating_sub(1).max(2) as u64;

    let (ml, c1_v, c2_v, c3_v, cm_v, cf_v, sup_v) = py.allow_threads(|| {
        let cleans: Vec<String> = if already_canonical {
            texts
        } else {
            texts.par_iter().map(|t| canonicalize_v150_single(t, max_chars_canon).0).collect()
        };
        let char_vecs: Vec<Vec<char>> = cleans.par_iter().map(|s| s.chars().collect()).collect();
        let ml = char_vecs
            .par_iter()
            .map(|cv| cv.len().min(body_cap) + 2)
            .max()
            .unwrap_or(8)
            .max(8);

        let mut c1_v = vec![0i64; n * ml];
        let mut c2_v = vec![0i64; n * ml];
        let mut c3_v = vec![0i64; n * ml];
        let mut cm_v = vec![0.0f32; n * ml];
        let mut cf_v = vec![0.0f32; n * R0_FEAT_DIM_V140];
        let mut sup_v = vec![0.0f32; n];

        c1_v.par_chunks_mut(ml)
            .zip(c2_v.par_chunks_mut(ml))
            .zip(c3_v.par_chunks_mut(ml))
            .zip(cm_v.par_chunks_mut(ml))
            .zip(cf_v.par_chunks_mut(R0_FEAT_DIM_V140))
            .zip(sup_v.par_iter_mut())
            .enumerate()
            .for_each(|(i, (((((r1, r2), r3), rm), rf), rsup))| {
                let cv = &char_vecs[i];
                let g9 = if let Some(clm) = charlm_ref {
                    let fid = fids[i];
                    let lm = if fid >= 0 && (fid as usize) < clm.folds.len() {
                        &clm.folds[fid as usize]
                    } else {
                        &clm.full
                    };
                    lm.extract_9d_from_chars(cv)
                } else {
                    [0.0f32; CHARLM_FEAT_DIM_V140]
                };
                *rsup = fill_apex_char_row(
                    &cleans[i], cv, &g9, is_expanded, body_cap, h_cap_r0, t_cap_r0,
                    b1_m, b2_m_v140, b3_m_v140, b2_m_exp, b3_m_exp, r1, r2, r3, rm, rf,
                );
            });
        (ml, c1_v, c2_v, c3_v, cm_v, cf_v, sup_v)
    });

    Ok((
        Array2::from_shape_vec((n, ml), c1_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, ml), c2_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, ml), c3_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, ml), cm_v).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, R0_FEAT_DIM_V140), cf_v).unwrap().into_pyarray(py),
        Array1::from_vec(sup_v).into_pyarray(py),
    ))
}

// Pure-Rust RFC 3174 SHA-1 (zero extra crates!) for parallel `text_sha16_batch_rs`
fn sha1_hex16(data: &[u8]) -> String {
    let mut h0: u32 = 0x67452301;
    let mut h1: u32 = 0xEFCDAB89;
    let mut h2: u32 = 0x98BADCFE;
    let mut h3: u32 = 0x10325476;
    let mut h4: u32 = 0xC3D2E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut buf = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    buf.extend_from_slice(data);
    buf.push(0x80);
    while (buf.len() % 64) != 56 {
        buf.push(0);
    }
    buf.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    for chunk in buf.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A827999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDCu32),
                _ => (b ^ c ^ d, 0xCA62C1D6u32),
            };
            let temp = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }
    let _ = h4;
    format!("{:08x}{:08x}", h0, h1)
}

#[pyfunction]
fn text_sha16_batch_rs(py: Python<'_>, texts: Vec<String>) -> Vec<String> {
    py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| {
                let mut norm = String::with_capacity(t.len());
                let mut first = true;
                for tok in t.split_whitespace() {
                    if !first {
                        norm.push(' ');
                    }
                    first = false;
                    for ch in tok.chars() {
                        for lc in ch.to_lowercase() {
                            norm.push(lc);
                        }
                    }
                }
                sha1_hex16(norm.as_bytes())
            })
            .collect()
    })
}

#[inline]
fn v170_script_bucket(ch: char) -> usize {
    let cp = ch as u32;
    if (0x4E00..=0x9FFF).contains(&cp) || (0x3400..=0x4DBF).contains(&cp) || (0x20000..=0x2A6DF).contains(&cp) {
        return 0;
    }
    if (0x41..=0x5A).contains(&cp) || (0x61..=0x7A).contains(&cp) || (0x00C0..=0x024F).contains(&cp) {
        return 1;
    }
    if (0x3040..=0x30FF).contains(&cp) || (0x31F0..=0x31FF).contains(&cp) {
        return 2;
    }
    3
}

fn v170_uisr_and_surf_one(text: &str, bpe_len: f32, surf: &mut [f32], uisr: &mut [f32]) {
    let chars: Vec<char> = text.chars().take(2048).collect();
    let n = chars.len();
    if n == 0 {
        return;
    }
    let inv_n = 1.0f64 / (n as f64);
    let mut counts = [0usize; 4];
    let mut first_pos = [1.0f64; 4];
    let mut last_pos = [0.0f64; 4];
    let mut head_c = [0usize; 4];
    let mut mid_c = [0usize; 4];
    let mut tail_c = [0usize; 4];
    let mut sum_runs = [0usize; 4];
    let mut cnt_runs = [0usize; 4];
    let mut max_runs = [0usize; 4];
    let mut trans_out = [0usize; 4];

    let mut n_digit = 0usize;
    let mut n_space = 0usize;
    let mut n_punct = 0usize;
    let mut n_upper = 0usize;
    let mut n_latin_ascii = 0usize;
    let mut n_nl = 0usize;
    let mut punct_runs = 0usize;
    let mut in_punct_run = false;
    let mut uniq_mod64 = 0u64;

    let mut prev_b: i32 = -1;
    let mut cur_run = 0usize;
    let mut n_switches = 0usize;
    let mut all_sum_runs = 0usize;
    let mut all_cnt_runs = 0usize;
    let mut all_max_run = 0usize;
    let t1 = n / 3;
    let t2 = (2 * n) / 3;

    let mut n_bytes = 0usize;
    for (i, &ch) in chars.iter().enumerate() {
        n_bytes += ch.len_utf8();
        let b = v170_script_bucket(ch);
        counts[b] += 1;
        let pos_f = (i as f64) * inv_n;
        if pos_f < first_pos[b] {
            first_pos[b] = pos_f;
        }
        if pos_f > last_pos[b] {
            last_pos[b] = pos_f;
        }
        if i < t1 {
            head_c[b] += 1;
        } else if i < t2 {
            mid_c[b] += 1;
        } else {
            tail_c[b] += 1;
        }

        if (b as i32) == prev_b {
            cur_run += 1;
        } else {
            if prev_b >= 0 {
                let pb = prev_b as usize;
                sum_runs[pb] += cur_run;
                cnt_runs[pb] += 1;
                if cur_run > max_runs[pb] {
                    max_runs[pb] = cur_run;
                }
                all_sum_runs += cur_run;
                all_cnt_runs += 1;
                if cur_run > all_max_run {
                    all_max_run = cur_run;
                }
                trans_out[pb] += 1;
                n_switches += 1;
            }
            prev_b = b as i32;
            cur_run = 1;
        }

        let cp = ch as u32;
        uniq_mod64 |= 1u64 << (cp & 63);
        if (0x30..=0x39).contains(&cp) {
            n_digit += 1;
            in_punct_run = false;
        } else if ch.is_whitespace() {
            n_space += 1;
            if ch == '\n' {
                n_nl += 1;
            }
            in_punct_run = false;
        } else if (0x41..=0x5A).contains(&cp) || (0x61..=0x7A).contains(&cp) {
            n_latin_ascii += 1;
            if (0x41..=0x5A).contains(&cp) {
                n_upper += 1;
            }
            in_punct_run = false;
        } else if b == 3 {
            n_punct += 1;
            if !in_punct_run {
                punct_runs += 1;
                in_punct_run = true;
            }
        } else {
            in_punct_run = false;
        }
    }
    if prev_b >= 0 {
        let pb = prev_b as usize;
        sum_runs[pb] += cur_run;
        cnt_runs[pb] += 1;
        if cur_run > max_runs[pb] {
            max_runs[pb] = cur_run;
        }
        all_sum_runs += cur_run;
        all_cnt_runs += 1;
        if cur_run > all_max_run {
            all_max_run = cur_run;
        }
    }

    let r_h = (counts[0] as f64) * inv_n;
    let r_l = (counts[1] as f64) * inv_n;
    let r_k = (counts[2] as f64) * inv_n;
    let r_o = (counts[3] as f64) * inv_n;
    let log_l = (n as f64).ln_1p() / 6.0;
    let fert = (bpe_len as f64) / (n.max(1) as f64);

    surf[0] = r_h as f32;
    surf[1] = r_l as f32;
    surf[2] = r_k as f32;
    surf[3] = r_o as f32;
    surf[4] = log_l as f32;
    surf[5] = fert.clamp(0.0, 4.0) as f32;

    let mean_run = ((all_sum_runs as f64) / (all_cnt_runs.max(1) as f64)) * inv_n;
    let max_run = (all_max_run as f64) * inv_n;

    uisr[0] = r_h as f32;
    uisr[1] = r_l as f32;
    uisr[2] = r_k as f32;
    uisr[3] = r_o as f32;
    uisr[4] = ((n_digit as f64) * inv_n) as f32;
    uisr[5] = ((n_space as f64) * inv_n) as f32;
    uisr[6] = ((n_punct as f64) * inv_n) as f32;
    uisr[7] = ((n_upper as f64) / (n_latin_ascii.max(1) as f64)) as f32;
    uisr[8] = (((n_bytes as f64) * inv_n) / 4.0).min(1.5) as f32;
    uisr[9] = ((uniq_mod64.count_ones() as f64) / 64.0) as f32;
    uisr[10] = log_l as f32;
    uisr[11] = mean_run.min(1.0) as f32;
    uisr[12] = max_run.min(1.0) as f32;
    uisr[13] = ((n_switches as f64) / ((n.saturating_sub(1)).max(1) as f64)) as f32;
    uisr[14] = ((punct_runs as f64) * inv_n) as f32;
    uisr[15] = ((n_nl as f64) * inv_n) as f32;

    let n_h = t1.max(1) as f64;
    let n_m = (t2 - t1).max(1) as f64;
    let n_t = (n - t2).max(1) as f64;
    for b in 0..4 {
        let off = 16 + b * 12;
        let cnt = counts[b];
        if cnt == 0 {
            continue;
        }
        let mean_r = ((sum_runs[b] as f64) / (cnt_runs[b].max(1) as f64)) * inv_n;
        let max_r = (max_runs[b] as f64) * inv_n;
        let hf = (head_c[b] as f64) / n_h;
        let mf = (mid_c[b] as f64) / n_m;
        let tf = (tail_c[b] as f64) / n_t;
        let mu3 = (hf + mf + tf) / 3.0;
        let var3 = ((hf - mu3).powi(2) + (mf - mu3).powi(2) + (tf - mu3).powi(2)) / 3.0;

        uisr[off] = ((cnt as f64) * inv_n) as f32;
        uisr[off + 1] = ((cnt as f64).ln_1p() / 6.0) as f32;
        uisr[off + 2] = mean_r.min(1.0) as f32;
        uisr[off + 3] = max_r.min(1.0) as f32;
        uisr[off + 4] = first_pos[b] as f32;
        uisr[off + 5] = last_pos[b] as f32;
        uisr[off + 6] = (last_pos[b] - first_pos[b]).max(0.0) as f32;
        uisr[off + 7] = ((trans_out[b] as f64) / (cnt.max(1) as f64)) as f32;
        uisr[off + 8] = hf as f32;
        uisr[off + 9] = mf as f32;
        uisr[off + 10] = tf as f32;
        uisr[off + 11] = var3 as f32;
    }
}

#[pyfunction]
fn extract_v170_uisr_and_surf_batch_rs<'py>(
    py: Python<'py>,
    clean_texts: Vec<String>,
    bpe_lens: PyReadonlyArray1<'py, f32>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let n = clean_texts.len();
    let bl = bpe_lens.as_slice()?.to_vec();
    let (surf_flat, uisr_flat) = py.allow_threads(|| {
        let mut surf = vec![0.0f32; n * 8];
        let mut uisr = vec![0.0f32; n * 64];
        surf.par_chunks_mut(8)
            .zip(uisr.par_chunks_mut(64))
            .enumerate()
            .for_each(|(i, (s_row, u_row))| {
                v170_uisr_and_surf_one(&clean_texts[i], bl[i], s_row, u_row);
            });
        (surf, uisr)
    });
    Ok((
        Array2::from_shape_vec((n, 8), surf_flat).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, 64), uisr_flat).unwrap().into_pyarray(py),
    ))
}

#[pymodule]
fn _meguviz_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustOOFCharLMSet>()?;
    m.add_function(wrap_pyfunction!(extract_apex_char_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize_and_style56_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(style56_from_clean_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize_v150_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize_v150_with_spoof_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(extract_quote_scope_4d_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(build_bpe_engram_tensors_rs, m)?)?;
    m.add_function(wrap_pyfunction!(extract_post_bpe_all_rs, m)?)?;
    m.add_function(wrap_pyfunction!(extract_r0_only_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(text_sha16_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(extract_v170_uisr_and_surf_batch_rs, m)?)?;
    Ok(())
}
