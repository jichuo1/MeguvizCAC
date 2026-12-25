export async function digest(value) {
    const bytes = typeof value === 'string' ? new TextEncoder().encode(value) : value;
    const hash = await crypto.subtle.digest('SHA-256', bytes);
    return Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, '0')).join('');
}

export function cropPixels(box, viewport, bitmap) {
    const sx = bitmap.width / viewport.width;
    const sy = bitmap.height / viewport.height;
    const x = Math.max(0, Math.floor(box.x * sx));
    const y = Math.max(0, Math.floor(box.y * sy));
    const right = Math.min(bitmap.width, Math.ceil(box.right * sx));
    const bottom = Math.min(bitmap.height, Math.ceil(box.bottom * sy));
    if (right <= x || bottom <= y) throw new Error('评论截图边界无效');
    return {x, y, width: right - x, height: bottom - y};
}

export function reviewText(text) {
    return text.replace(/(?:https?:\/\/|\bwww\.)[^\s，。！？）]+/gi, '<LINK>')
        .replace(/\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b/gi, '<CONTACT>')
        .replace(/[@＠][^\s，。！？、：；]+/g, '<USER>')
        .replace(/(?:\+?86[ -]?)?\b1[3-9]\d{9}\b/g, '<PHONE>')
        .replace(/\b\d{17}[0-9Xx]\b/g, '<CONTACT>')
        .replace(/((?:微信|QQ|群号|联系|VX)\s*[:：]?\s*)[a-z0-9_-]{5,}/gi, '$1<CONTACT>')
        .replace(/\s+/g, ' ').trim();
}

export function exportRows(items) {
    return items.filter(r => r.label === 'ai' || r.label === 'human')
        .map(r => ({id: r.id, video_id: r.videoId || null, source_url: r.url || null,
            video_title: r.metadata?.videoTitle || null, video_published_at: r.metadata?.videoPublishedAt || null,
            thread_id: r.threadId || null, comment_level: r.level || null,
            posted_at_display: r.metadata?.posted || r.posted || null, captured_at: r.videoId ? r.createdAt || null : null,
            metadata_observed_at: r.metadata?.observedAt || (r.posted ? r.createdAt || null : null),
            like_count: r.metadata?.likeCount ?? null, like_count_display: r.metadata?.likeDisplay || null,
            thread_reply_count: r.metadata?.threadReplyCount ?? null, thread_loaded_reply_count: r.metadata?.threadLoadedReplyCount ?? null,
            text: reviewText(r.text || '') || null, y_ai: Number(r.label === 'ai'),
            annotation_source: 'manual_binary', annotation_status: 'human_reviewed',
            provenance_verified: false, admitted_to_training: false, admitted_to_formal_holdout: false,
            split: 'unassigned', image_only: !reviewText(r.text || ''), labelled_at: r.updatedAt || null}));
}
