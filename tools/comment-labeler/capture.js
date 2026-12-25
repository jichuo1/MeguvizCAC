// This function is serialized into the active tab. Keep every dependency inside it.
export function inspectComments(action = 'inspect', delta = 0) {
    const video = location.protocol === 'https:' && location.hostname === 'www.bilibili.com'
        ? location.pathname.match(/^\/video\/(BV[A-Za-z0-9]{10})(?:\/|$)/)?.[1] : null;
    if (!video) return {status: 'wrong-page'};
    const section = document.querySelector('#commentapp');
    const comments = section?.querySelector('bili-comments');
    const root = comments?.shadowRoot;
    const rendered = element => element && element.getBoundingClientRect().height > 0 &&
        getComputedStyle(element).visibility !== 'hidden';
    const mask = root?.getElementById('limit-mask');
    const continuation = root?.getElementById('continuations');
    const tailText = continuation?.innerText || '';
    const notice = [rendered(mask) ? mask.innerText : '', tailText,
        !root ? document.body?.innerText?.slice(0, 260) || '' : ''].join(' ');
    if (/安全风控|请求过于频繁|访问过于频繁|请进行安全验证|错误号.{0,3}412/.test(notice)) return {status: 'restricted'};
    if (rendered(mask) && /登录后|请登录/.test(mask.innerText)) return {status: 'login'};
    if (!section) return {status: 'waiting'};
    if (action === 'ready') return {status: 'ok', video};
    if (action === 'start' || action === 'rewind') {
        if (action === 'rewind' || section.getBoundingClientRect().top > innerHeight * 0.65) {
            window.scrollBy({top: section.getBoundingClientRect().top - 85, behavior: 'instant'});
        }
        return {status: 'ok', video};
    }
    if (action === 'advance') {
        window.scrollBy({top: delta, behavior: 'instant'});
        return {status: 'ok', video, scroll: scrollY};
    }
    if (!root) return {status: 'waiting'};

    // Bilibili nests comment, reply, user and rich text in separate shadow roots.
    function richText(node) {
        if (node.nodeType === Node.TEXT_NODE) return node.textContent || '';
        if (node.nodeType !== Node.ELEMENT_NODE) return '';
        if (node.localName === 'br') return ' ';
        if (node.localName === 'img') {
            const alt = node.getAttribute('alt') || '';
            return /^\[[^\[\]\r\n]{1,30}\]$/.test(alt) ? alt : '';
        }
        if (node.localName === 'a' && (/^[@＠]/.test(node.innerText.trim()) ||
            /space\.bilibili\.com/.test(node.getAttribute('href') || ''))) return '';
        return Array.from(node.childNodes, richText).join('');
    }

    const header = document.querySelector('.bili-header__bar');
    const top = rendered(header) && header.getBoundingClientRect().top < 3
        ? Math.max(4, header.getBoundingClientRect().bottom + 3) : 4;
    const sectionRect = section.getBoundingClientRect();
    const commentHeader = root.querySelector('bili-comments-header-renderer')?.shadowRoot;
    const composerSelector = '.bili-comments-bottom-fixed-wrapper';
    const composers = [...root.querySelectorAll(composerSelector), ...(commentHeader?.querySelectorAll(composerSelector) || [])];
    const bottom = composers.reduce((edge, composer) => {
        if (!rendered(composer)) return edge;
        const rect = composer.getBoundingClientRect();
        const style = getComputedStyle(composer);
        if (!['fixed', 'sticky'].includes(style.position) || Number(style.opacity) === 0 ||
                rect.right <= sectionRect.left || rect.left >= sectionRect.right ||
                rect.bottom <= top || rect.top >= edge) return edge;
        return Math.max(top, Math.min(edge, rect.top - 4));
    }, innerHeight - 5);
    const height = bottom - top;
    const maxScroll = Math.max(0, document.scrollingElement.scrollHeight - innerHeight);
    const feed = root.getElementById('contents') || root;
    const threads = Array.from(feed.querySelectorAll('bili-comment-thread-renderer'));
    let nextCard = Infinity;

    function bounds(renderer) {
        if (!renderer) return null;
        const rect = renderer.getBoundingClientRect();
        if (rect.top > top + 12 && rect.bottom > bottom && rect.top < innerHeight + 120) {
            nextCard = Math.min(nextCard, rect.top);
        }
        const fit = rect.top >= top - 1 && rect.bottom <= bottom;
        const oversized = rect.height > height && rect.top >= top - 1 && rect.top < top + 44;
        if (height < 55 || (!fit && !oversized) || rect.width < 80 || rect.height < 12 || rect.left < -1 ||
            rect.right > innerWidth + 1 || getComputedStyle(renderer).visibility === 'hidden') return null;
        return {box: {x: Math.max(0, rect.left), y: Math.max(top, rect.top),
            right: Math.min(innerWidth, rect.right), bottom: Math.min(bottom, rect.bottom)}, partial: oversized && !fit};
    }

    function exactCount(display) {
        if (!/^(?:\d+|\d{1,3}(?:,\d{3})+)$/.test(display)) return null;
        const count = Number(display.replaceAll(',', ''));
        return Number.isSafeInteger(count) ? count : null;
    }

    function read(renderer, level, parent, measured, threadCounts) {
        const tree = renderer?.shadowRoot;
        if (!tree) return null;
        const body = tree.getElementById(level === 'reply' ? 'main' : 'content') || tree;
        const rich = body.querySelector('bili-rich-text')?.shadowRoot;
        const message = rich?.getElementById('contents') || rich?.querySelector('p');
        const text = message ? richText(message).replace(/\s+/g, ' ').trim() : '';
        if (!text) return null;
        const user = tree.querySelector('bili-comment-user-info')?.shadowRoot;
        const anchor = user?.getElementById('user-name')?.querySelector('a') || user?.querySelector('a[href*="space.bilibili.com"]');
        const displayName = anchor?.innerText?.trim() || '';
        const actorKey = anchor?.getAttribute('href')?.match(/space\.bilibili\.com\/(\d+)/)?.[1] || displayName;
        const actions = tree.querySelector('bili-comment-action-buttons-renderer')?.shadowRoot;
        const time = actions?.getElementById('pubdate');
        const posted = (time?.innerText || '').split(/IP\s*[属屬]地/)[0].trim();
        const likeText = actions?.getElementById('like')?.innerText?.trim() || '';
        const likeDisplay = /^\d[\d,.]*(?:[万萬亿億kK])?\+?$/.test(likeText) ? likeText : null;
        const stamp = time?.getAttribute('title') || (/^20\d\d-\d\d-\d\d/.test(posted) ? posted : '');
        const key = JSON.stringify([actorKey, stamp, text]);
        const hints = [];
        const normalizedName = displayName.normalize('NFKC').replace(/[\s\u200B-\u200D\uFEFF]/g, '');
        if (/[鲸鯨]|(?:肥|大胖)[鱼魚]|[鱼魚]京|白[饭飯]|哈基米|DeepSeek|Gemini|机器人|智能体/i.test(normalizedName)) hints.push('账号名称');
        if (/[这這]一[条條]|[记記][着著下]|本[鲸鯨鱼魚]|自动(?:发评|评论|回复)|(?:生成|发评)日志|我是.{0,5}(?:AI|机器人|智能体)/i.test(text.normalize('NFKC'))) hints.push('正文线索');
        return {key, parentKey: parent?.key || null, parentText: parent?.text || null, text,
            level, posted, hints, likeDisplay, likeCount: exactCount(likeDisplay || ''), ...threadCounts, ...measured};
    }

    const rows = [];
    for (const thread of threads) {
        const tree = thread.shadowRoot;
        const topComment = tree?.getElementById('comment') || tree?.querySelector('bili-comment-renderer');
        const topBounds = bounds(topComment);
        const replies = tree?.querySelector('bili-comment-replies-renderer')?.shadowRoot;
        const loadedReplies = [...(replies?.querySelectorAll('bili-comment-reply-renderer') || [])];
        const visibleReplies = loadedReplies.map(renderer => [renderer, bounds(renderer)]).filter(([, measured]) => measured);
        if (!topBounds && !visibleReplies.length) continue;
        const replyCount = ['view-more', 'pagination-head'].map(id => replies?.getElementById(id))
            .filter(rendered).map(element => element.innerText.match(/共\s*([\d,]+)\s*条回复/)?.[1])
            .find(value => value);
        const threadCounts = {threadReplyCount: exactCount(replyCount || ''),
            threadLoadedReplyCount: replies ? loadedReplies.length : null};
        const parent = read(topComment, 'top', null, topBounds, threadCounts);
        if (parent?.box) rows.push(parent);
        for (const [renderer, measured] of visibleReplies) {
            const row = read(renderer, 'reply', parent, measured, threadCounts);
            if (row) rows.push(row);
        }
    }
    const stride = height >= 55 ? height * 0.68 : innerHeight * 0.45;
    const preferred = Number.isFinite(nextCard) ? nextCard - top - 8 : stride;
    const published = document.querySelector('meta[property="video:release_date"]')?.content;
    const publishedAt = published && /(?:Z|[+-]\d{2}:\d{2})$/.test(published) && Number.isFinite(Date.parse(published))
        ? new Date(published).toISOString() : null;
    const title = document.querySelector('#viewbox_report h1, h1.video-title')?.innerText ||
        document.querySelector('meta[property="og:title"]')?.content || '';
    return {status: 'ok', video, url: 'https://www.bilibili.com/video/' + video + '/',
        videoTitle: title.trim().slice(0, 200) || null, videoPublishedAt: publishedAt,
        width: innerWidth, height: innerHeight, scroll: scrollY, threads: threads.length,
        safeTop: top, safeBottom: bottom, bottom: scrollY >= maxScroll - 4,
        loading: continuation?.getAttribute('aria-busy') === 'true' || /加载中|正在加载/.test(tailText),
        tailDone: /没有更多|已加载全部|到底了|暂无评论|还没有评论/.test(tailText),
        advance: Math.max(8, Math.min(stride, preferred)), rows};
}
