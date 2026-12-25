export const DEFAULT_PRIORITY_VIDEO_TAGS = Object.freeze([
    'AI', '肥鱼', 'DeepSeek', '插件', '动漫', '鲸鱼娘',
    'AIGC', '人工智能', '大模型', 'ChatGPT', 'GPT', 'OpenAI',
    'Claude', 'Anthropic', 'Gemini', 'Gemma', 'Grok', 'Qwen', '通义千问', '千问',
    'Kimi', '月之暗面', '豆包', 'Doubao', '文心一言', 'ERNIE', '智谱清言', 'GLM',
    'Llama', 'Mistral', 'MiniMax', 'Copilot',
]);

const TRADITIONAL_SEARCH_TERMS = new Map([
    ['肥鱼', '肥魚'], ['动漫', '動漫'], ['鲸鱼娘', '鯨魚娘'],
]);

export function videoSearchTerms(terms) {
    const search = terms.flatMap(term => [term, TRADITIONAL_SEARCH_TERMS.get(term)].filter(Boolean));
    return [...new Map(search.map(term => [term.normalize('NFKC').toLowerCase(), term])).values()];
}

function normalizeTag(tag) {
    return tag.normalize('NFKC').replace(/[\u200B-\u200D\uFEFF]/g, '')
        .trim().toLowerCase().replaceAll('魚', '鱼').replaceAll('體', '体')
        .replaceAll('問', '问').replaceAll('億', '亿').replaceAll('動', '动').replaceAll('鯨', '鲸');
}

export function videoTagMatcher(terms = DEFAULT_PRIORITY_VIDEO_TAGS) {
    if (!Array.isArray(terms) || terms.length > 100 ||
            terms.some(term => typeof term !== 'string' || !normalizeTag(term) || term.length > 80)) {
        throw new Error('priority_video_tags 须是最多 100 个非空标签词的数组');
    }
    const patterns = new Map();
    for (const term of terms) {
        const key = normalizeTag(term);
        if (patterns.has(key)) continue;
        const quoted = key.replace(/[\\^$.*+?()[\]{}|]/g, '\\$&');
        const suffix = ['ai', 'aigc'].includes(key) ? '' : '(?:v?\\d+[a-z0-9]*)?';
        // Latin terms need boundaries; CJK text can be immediately adjacent to an AI/model tag.
        const left = /^[a-z0-9]/.test(key) ? '(?<![a-z0-9])' : '';
        const right = /[a-z0-9]$/.test(key) ? suffix + '(?![a-z0-9])' : '';
        patterns.set(key, {term, regex: new RegExp(left + quoted + right)});
    }
    if (!patterns.size) return null;
    return values => {
        const tags = Array.isArray(values)
            ? values.slice(0, 100).filter(tag => typeof tag === 'string' && tag.length <= 200).map(normalizeTag)
            : [];
        return [...patterns.values()].filter(({regex}) => tags.some(tag => regex.test(tag))).map(({term}) => term);
    };
}
