import { createHash } from 'node:crypto';
import { normalizeText } from './filter.mjs';

export const DEFAULT_PUBLISHED_SINCE = '2026-10-31';

export function isDateString(value) {
    if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
    const time = new Date(value + 'T00:00:00Z');
    return Number.isFinite(time.getTime()) && time.toISOString().slice(0, 10) === value;
}

function clock(value) {
    if (Number.isSafeInteger(value) && value >= 0 && value <= 253402300799) {
        return clock(new Date(value * 1000).toISOString());
    }
    if (typeof value !== 'string') return null;
    const text = value.trim();
    const iso = /^\d{4}-\d\d-\d\dT\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:\d\d)$/.test(text);
    if (iso && isDateString(text.slice(0, 10)) && Number.isFinite(Date.parse(text))) {
        const timestamp = Math.floor(Date.parse(text) / 1000);
        const cst = new Date((timestamp + 8 * 3600) * 1000);
        return {hour: cst.getUTCHours(), minute: cst.getUTCMinutes(), timestamp};
    }
    const local = /^(?:(\d{4})[-/])?(\d{1,2})[-/](\d{1,2})[ T](\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s|$)/.exec(text);
    if (!local) return null;
    const [, year, month, day, h, m, s = '0'] = local;
    const hour = Number(h), minute = Number(m);
    const check = new Date(Date.UTC(Number(year ?? 2000), +month - 1, +day, hour, minute, +s));
    if (check.getUTCMonth() !== +month - 1 || check.getUTCDate() !== +day ||
            hour > 23 || minute > 59 || +s > 59) return null;
    return {hour, minute, timestamp: year ? check.getTime() / 1000 - 8 * 3600 : null};
}

export function publicationStatus(value, since) {
    const input = typeof value === 'string' ? value.trim() : value;
    const stamped = clock(typeof input === 'string' && /^\d{10}$/.test(input) ? Number(input) : input)?.timestamp;
    const date = stamped != null ? new Date((stamped + 8 * 3600) * 1000).toISOString().slice(0, 10) : input;
    if (!isDateString(date)) return 'unknown_date';
    return date < since ? 'before_date' : 'eligible';
}

function titleOverlap(text, title) {
    const chars = [...normalizeText(title).slice(0, 300)];
    const lengths = new Uint16Array(chars.length + 1);
    let best = 0;
    for (const char of text) {
        for (let i = chars.length; i > 0; i--) {
            lengths[i] = chars[i - 1] === char ? lengths[i - 1] + 1 : 0;
            best = Math.max(best, lengths[i]);
        }
    }
    return best;
}

export function observedSignals(text, row, video) {
    const signals = {};
    if (row.level !== 'unknown') signals.is_top_level = row.level === 'top';
    const posted = clock(row.postedAt);
    if (posted) {
        signals.cron_01_02 = posted.minute === 1 || posted.minute === 2;
        signals.cron_00_04 = posted.minute <= 4;
        signals.cron_30_34 = posted.minute >= 30 && posted.minute <= 34;
        signals.cron_qtr15 = posted.minute % 15 === 0;
        signals.is_night_cst = posted.hour < 6;
        const published = clock(video.publishedAt);
        if (posted.timestamp !== null && published?.timestamp != null && posted.timestamp >= published.timestamp) {
            signals.pub_to_post_lag_sec = posted.timestamp - published.timestamp;
        }
    }
    if (row.level === 'top' && Number.isSafeInteger(row.loadedReplies) && row.loadedReplies >= 0) {
        signals.thread_loaded_reply_zero = row.loadedReplies === 0;
    }
    if (typeof video.title === 'string' && video.title.trim()) signals.title_lcs_len = titleOverlap(text, video.title);
    return signals;
}

export function templateKey(text) {
    const template = normalizeText(text).toLowerCase()
        .replace(/\[(?:doge|大笑|惊喜|微笑|点赞|笑哭|吃瓜|捂脸|委屈|流泪|疑惑|星星眼)\]|[\u{1f1e6}-\u{1faff}\u2600-\u27bf\ufe0e\ufe0f\u200d]/gu, '')
        .replace(/\s+/g, '');
    return template ? createHash('sha256').update(template).digest('hex') : null;
}

export function maxSimilarities(texts) {
    const gramIndex = new Map();
    const previousSizes = [];
    const best = Array(texts.length).fill(undefined);
    let eligible = 0;
    for (const [id, text] of texts.entries()) {
        const chars = [...normalizeText(text).toLowerCase().replace(/\s+/g, '')];
        const grams = new Set();
        for (let i = 0; i + 2 < chars.length; i++) grams.add(chars[i] + chars[i + 1] + chars[i + 2]);
        previousSizes[id] = grams.size;
        if (!grams.size) continue;
        eligible++;
        const shared = new Map();
        for (const gram of grams) {
            const peers = gramIndex.get(gram) ?? [];
            for (const peer of peers) shared.set(peer, (shared.get(peer) ?? 0) + 1);
            peers.push(id);
            gramIndex.set(gram, peers);
        }
        for (const [peer, intersection] of shared) {
            const jaccard = intersection / (grams.size + previousSizes[peer] - intersection);
            best[id] = Math.max(best[id] ?? 0, jaccard);
            best[peer] = Math.max(best[peer] ?? 0, jaccard);
        }
    }
    return best.map((score, id) => eligible > 1 && previousSizes[id] ? Number((score ?? 0).toFixed(6)) : undefined);
}
