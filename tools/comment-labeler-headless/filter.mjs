// Same inclusion rules as tools/comment-labeler/capture.js.
export function matchHints(name, text) {
    const normalizedName = name.normalize('NFKC').replace(/[\s\u200B-\u200D\uFEFF]/g, '');
    const byName = /[鲸鯨]|(?:肥|大胖)[鱼魚]|[鱼魚]京|白[饭飯]|哈基米|DeepSeek|Gemini|机器人|智能体/i.test(normalizedName);
    const byText = /[这這]一[条條]|[记記][着著下]|本[鲸鯨鱼魚]|自动(?:发评|评论|回复)|(?:生成|发评)日志|我是.{0,5}(?:AI|机器人|智能体)/i.test(text.normalize('NFKC'));
    const evidence = [];
    const normalizedText = text.normalize('NFKC');
    if (/<\s*USER\s*>/i.test(normalizedText)) evidence.push('user_placeholder');
    if (/已[浏瀏][览覽]\s*\d+\s*[条條]\s*[视視][频頻]/.test(normalizedText)) evidence.push('viewed_video_counter');
    if (/\bBGM\s*:\s*[没沒][认認]出[来來]/i.test(normalizedText)) evidence.push('unrecognized_bgm');
    if (/［[^\r\n［］]{1,80}］/.test(text)) evidence.push('fullwidth_brackets');
    return {byName, byText, evidence};
}

export function normalizeText(text) {
    return text.normalize('NFKC').replace(/\s+/g, ' ').trim();
}

export function redact(text) {
    return normalizeText(text)
        .replace(/https?:\/\/[^\s<>，。；！？]+/gi, '[链接]')
        .replace(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b/gi, '[邮箱]')
        .replace(/(?<!\d)(?:\+?86[ -]?)?1[3-9]\d(?:[ -]?\d{4}){2}(?!\d)/g, '[手机号]')
        .replace(/(?<!\d)\d{17}[\dXx](?!\d)/g, '[证件号]')
        .replace(/\bUID\s*[:：]?\s*\d+/gi, '[账号标识]')
        .replace(/\b(?:\d{1,3}\.){3}\d{1,3}\b|[\da-f]{1,4}:(?:[\da-f]{0,4}:){1,6}[\da-f]{1,4}/gi, '[地址]')
        .replace(/[@＠][^\s，。；！？@＠]+/g, '[提及用户]');
}
