import { spawn } from 'node:child_process';
import { mkdtemp, readFile, rm, stat } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { matchHints } from './filter.mjs';
import { DEFAULT_PUBLISHED_SINCE, publicationStatus } from './signals.mjs';

const ORIGIN = 'https://www.bilibili.com';
const SEARCH_ORIGIN = 'https://search.bilibili.com';
const GATES = new Set([401, 403, 412, 429]);
const GATE_TEXT = /安全风控|请求过于频繁|访问过于频繁|请进行安全验证|错误号.{0,3}412/;

export function videoIdFromPath(path) {
    return /^\/(?:[a-z]{2}(?:-[A-Za-z]{2,8})?\/)?video\/(BV[A-Za-z0-9]{10})\/?$/.exec(path)?.[1];
}

function defaultSearchUrl(keyword, page) {
    const url = new URL('/zh-Hans/video', SEARCH_ORIGIN);
    url.search = new URLSearchParams({keyword, order: 'pubdate', page: String(page)});
    return url.href;
}

async function readPage(response) {
    const reader = response.body?.getReader();
    if (!reader) throw new Error('接口没有返回正文');
    const decoder = new TextDecoder();
    let size = 0;
    let json = '';
    try {
        while (true) {
            const {done, value} = await reader.read();
            if (done) break;
            size += value.length;
            if (size > 8 * 1024 * 1024) throw new Error('接口单页超过 8 MiB');
            json += decoder.decode(value, {stream: true});
        }
        return JSON.parse(json + decoder.decode());
    } finally {
        await reader.cancel().catch(() => {});
    }
}

export async function apiSource(endpoint, keyFile, {fetchPage = fetch, publishedSince = DEFAULT_PUBLISHED_SINCE} = {}) {
    const base = new URL(endpoint);
    if (base.protocol !== 'https:' || base.username || base.password || base.search || base.hash) {
        throw new Error('接口地址必须是无查询参数的 HTTPS URL');
    }
    const file = await stat(keyFile);
    if (!file.isFile() || file.size > 4096 || (process.platform !== 'win32' && (file.mode & 0o077))) {
        throw new Error('AccessKey 文件必须是小于 4 KiB 的私有文件（Linux 权限 0600）');
    }
    const key = (await readFile(keyFile, 'utf8')).trim();
    if (!/^[!-~]+$/.test(key)) throw new Error('AccessKey 为空或包含无效字符');
    return {
        async scan(bvid, save, pace, signal, pages, prioritize) {
            let cursor = null;
            let publishedAt;
            let title;
            const cursors = new Set();
            for (let page = 0; page < pages; page++) {
                const url = new URL(base);
                url.searchParams.set('bvid', bvid);
                if (cursor !== null) url.searchParams.set('cursor', cursor);
                await pace();
                const response = await fetchPage(url, {
                    headers: { Authorization: 'Bearer ' + key, Accept: 'application/json' },
                    redirect: 'error', signal: AbortSignal.any([signal, AbortSignal.timeout(15000)]),
                });
                if (!response.ok) {
                    await response.body?.cancel().catch(() => {});
                    if (GATES.has(response.status)) return 'access_gate';
                    throw new Error('接口 HTTP ' + response.status);
                }
                const data = await readPage(response);
                if (page === 0) {
                    publishedAt = data?.video_published_at;
                    const status = publicationStatus(publishedAt, publishedSince);
                    if (status !== 'eligible') return status;
                }
                title = data?.video_title ?? title;
                if (!Array.isArray(data?.comments) || data.comments.length > 1000 ||
                        !(data.next_cursor === null ||
                            (typeof data.next_cursor === 'string' && data.next_cursor.length > 0 && data.next_cursor.length <= 512))) {
                    throw new Error('接口分页响应不符合约定');
                }
                if (page === 0 && prioritize && await prioritize(data.video_tags) === false) return 'tag_mismatch';
                const rows = [];
                for (const row of data.comments) {
                    if (typeof row?.text !== 'string') continue;
                    const hints = matchHints(typeof row.author_name === 'string' ? row.author_name : '', row.text);
                    if (hints.byName || hints.byText || hints.evidence.length) {
                        const level = typeof row.is_reply === 'boolean' ? (row.is_reply ? 'reply' : 'top') : 'unknown';
                        rows.push({text: row.text, hints, level,
                            postedAt: row.posted_at, loadedReplies: row.loaded_reply_count});
                    }
                }
                if (!signal.aborted) save(rows, data.comments.length, {
                    title, publishedAt,
                });
                if (data.next_cursor === null) return 'complete';
                cursor = data.next_cursor;
                if (cursors.has(cursor)) throw new Error('接口重复返回相同游标');
                cursors.add(cursor);
            }
            return 'page_limit';
        },
        async close() {},
    };
}

function searchCards(origin, gateText, fromPath) {
    if (location.origin !== origin || !document.body) return {videos: [], empty: false};
    const emptyView = document.querySelector('.search-empty, .bili-empty, .search-no-result');
    const notice = document.body.innerText.slice(0, 1000);
    if (gateText.test(notice) || /登录后(?:才可|即可|查看|搜索)|请先登录后/.test(notice)) {
        return {accessGate: true, videos: []};
    }
    const scope = document.querySelector('main, #app') ?? document.body;
    const videos = new Set();
    for (const anchor of scope.querySelectorAll('a[href*="/video/BV"]')) {
        const link = new URL(anchor.href, location.href);
        if (link.origin !== origin && link.origin !== 'https://www.bilibili.com') continue;
        const bvid = fromPath(link.pathname);
        if (bvid) videos.add(bvid);
    }
    return {videos: [...videos].slice(0, 100), empty: Boolean(emptyView?.getBoundingClientRect().height) ||
        /没有找到相关|未找到相关|没有搜索到|暂无搜索结果|暂无相关视频/.test(notice)};
}

function inspect(offset, origin, bvid, match, headerOnly, fromPath) {
    if (location.origin !== origin || fromPath(location.pathname) !== bvid) {
        return {status: 'wrong_page'};
    }
    const section = document.getElementById('commentapp');
    const root = section?.querySelector('bili-comments')?.shadowRoot;
    const tail = root?.getElementById('continuations');
    const mask = root?.getElementById('limit-mask');
    const visible = el => Boolean(el?.getBoundingClientRect().height && getComputedStyle(el).visibility !== 'hidden');
    const notice = [visible(mask) ? mask.innerText : '', visible(tail) ? tail.innerText : '',
        !root ? document.body?.innerText?.slice(0, 500) : ''].join(' ');
    if (/安全风控|请求过于频繁|访问过于频繁|请进行安全验证|错误号.{0,3}412/.test(notice) ||
            (visible(mask) && /登录后|请登录/.test(mask.innerText))) return {status: 'access_gate'};
    if (!section && /视频不见了|稿件不可见|视频仅限/.test(notice)) return {status: 'unavailable'};
    const title = document.querySelector('#viewbox_report h1, h1.video-title')?.innerText ||
        document.querySelector('meta[property="og:title"]')?.content;
    if (headerOnly) {
        const candidates = [
            document.querySelector('meta[property="video:release_date"], meta[itemprop="datePublished"]')?.content,
            document.querySelector('#viewbox_report time[datetime]')?.getAttribute('datetime'),
            window.__INITIAL_STATE__?.videoData?.pubdate,
            document.querySelector('#viewbox_report .pubdate-ip-text, .video-info-detail-list .pubdate-ip-text')?.innerText,
        ].filter(value => typeof value === 'string' || typeof value === 'number');
        const builtIn = window.__INITIAL_STATE__?.tags;
        const fromState = Array.isArray(builtIn) ? builtIn.slice(0, 100).map(tag => tag?.tag_name ?? tag) : [];
        const displayed = [...document.querySelectorAll('.video-tag-container .tag-panel a, .tag-panel a')].slice(0, 100)
            .map(anchor => anchor.innerText?.trim());
        const videoTags = [...fromState, ...displayed].filter(tag => typeof tag === 'string' && tag.length <= 200);
        const tagsSettled = Array.isArray(builtIn) || document.readyState === 'complete';
        return {status: 'checking_date', candidates, title, videoTags, tagsSettled};
    }
    if (!root) {
        section?.scrollIntoView({block: 'center'});
        return {status: 'waiting'};
    }
    const feed = root.getElementById('contents');
    const threads = [...(feed?.querySelectorAll('bili-comment-thread-renderer') ?? [])];
    if (!threads.length && section.getBoundingClientRect().top > innerHeight) {
        section.scrollIntoView({block: 'center'});
    }
    function textOf(node) {
        if (node.nodeType === 3) return node.textContent ?? '';
        if (node.nodeType !== 1) return '';
        if (node.localName === 'br') return ' ';
        if (node.localName === 'img') {
            const alt = node.getAttribute('alt') ?? '';
            return /^\[[^\[\]\r\n]{1,30}\]$/.test(alt) ? alt : '';
        }
        if (node.localName === 'a' && (/^[@＠]/.test(node.innerText.trim()) ||
                /space\.bilibili\.com/.test(node.getAttribute('href') ?? ''))) return '';
        return Array.from(node.childNodes, textOf).join('');
    }
    const rows = [];
    let scanned = 0;
    function read(renderer, reply, loadedReplies) {
        const tree = renderer?.shadowRoot;
        const body = tree?.getElementById(reply ? 'main' : 'content') ?? tree;
        const rich = body?.querySelector('bili-rich-text')?.shadowRoot;
        const node = rich?.getElementById('contents') ?? rich?.querySelector('p');
        if (!visible(node)) return false;
        const text = textOf(node).replace(/\s+/g, ' ').trim();
        if (text) {
            scanned++;
            const user = tree.querySelector('bili-comment-user-info')?.shadowRoot;
            const name = user?.getElementById('user-name')?.querySelector('a') ??
                user?.getElementById('user-name') ?? user?.querySelector('a[href*="space.bilibili.com"]');
            const hints = match(name?.innerText ?? '', text);
            if (hints.byName || hints.byText || hints.evidence.length) {
                const posted = tree.querySelector('bili-comment-action-buttons-renderer')
                    ?.shadowRoot?.getElementById('pubdate');
                rows.push({text, hints, level: reply ? 'reply' : 'top', loadedReplies,
                    postedAt: posted?.getAttribute('title') || posted?.innerText});
            }
        }
        return true;
    }
    let next = offset;
    for (const thread of threads.slice(offset, offset + 60)) {
        const tree = thread.shadowRoot;
        const replies = tree?.querySelector('bili-comment-replies-renderer')?.shadowRoot;
        const loaded = replies?.querySelectorAll('bili-comment-reply-renderer') ?? [];
        if (!read(tree?.getElementById('comment') ?? tree?.querySelector('bili-comment-renderer'), false, loaded.length)) break;
        for (const reply of loaded) read(reply, true);
        next++;
    }
    const done = next === threads.length &&
        /没有更多|已加载全部|到底了|暂无评论|还没有评论/.test(
            (root.getElementById('end')?.innerText ?? '') + ' ' + (tail?.innerText ?? '') +
            (threads.length ? '' : ' ' + (feed?.innerText ?? '')));
    return {status: done ? 'complete' : 'ok', next, scanned, rows, title};
}

function openCdp(url) {
    const socket = new WebSocket(url);
    const pending = new Map();
    const ready = new Promise((resolve, reject) => {
        socket.addEventListener('open', resolve, {once: true});
        socket.addEventListener('error', () => reject(new Error('无法连接本地浏览器')), {once: true});
        socket.addEventListener('close', () => reject(new Error('本地浏览器连接已关闭')), {once: true});
        setTimeout(() => reject(new Error('本地浏览器连接超时')), 8000).unref();
    });
    socket.addEventListener('close', () => {
        for (const handle of pending.values()) handle.finish(null, new Error('浏览器连接已关闭'));
    });
    const listeners = new Map();
    socket.addEventListener('message', ({data}) => {
        const message = JSON.parse(data);
        if (message.id) pending.get(message.id)?.finish(message.result, message.error && new Error('浏览器操作失败'));
        else listeners.get(message.sessionId)?.(message);
    });
    let seq = 0;
    return {ready, listeners, close: () => socket.close(),
        async call(method, params = {}, sessionId) {
            await ready;
            const id = ++seq;
            return new Promise((resolve, reject) => {
                function finish(result, error) {
                    clearTimeout(timer);
                    pending.delete(id);
                    if (error) reject(error);
                    else resolve(result);
                }
                const timer = setTimeout(() => finish(null, new Error('浏览器操作超时')), 15000);
                pending.set(id, {finish});
                try { socket.send(JSON.stringify({id, method, params, sessionId})); }
                catch (error) { finish(null, error); }
            });
        }};
}

export async function browserSource(executable, {
    videoUrl = bvid => ORIGIN + '/video/' + bvid + '/', searchUrl = defaultSearchUrl,
    publishedSince = DEFAULT_PUBLISHED_SINCE,
} = {}) {
    const profile = await mkdtemp(join(tmpdir(), 'meguviz-comments-'));
    const child = spawn(executable, [
        '--headless=new', '--remote-debugging-port=0', '--user-data-dir=' + profile,
        '--disable-sync', '--no-first-run', '--mute-audio', 'about:blank',
    ], {stdio: 'ignore', windowsHide: true});
    let launchError;
    child.on('error', error => { launchError = error; });
    const exited = new Promise(resolve => {
        child.once('exit', resolve);
        child.once('error', resolve);
    });
    let cdp;
    const close = async () => {
        if (cdp) {
            await Promise.race([cdp.call('Browser.close').catch(() => {}), delay(1500)]);
            cdp.close();
        }
        if (child.exitCode === null) child.kill();
        await Promise.race([exited, delay(1500)]);
        await rm(profile, {recursive: true, force: true, maxRetries: 2}).catch(() => {});
    };
    try {
        let address;
        for (let i = 0; i < 80 && !address; i++) {
            if (launchError || child.exitCode !== null) throw new Error('无头浏览器启动失败');
            const portFile = await readFile(join(profile, 'DevToolsActivePort'), 'utf8').catch(error => {
                if (error.code !== 'ENOENT') throw error;
            });
            if (portFile) {
                const [port, path] = portFile.trim().split(/\r?\n/);
                if (/^\d{1,5}$/.test(port) && /^\/devtools\/browser\/[a-f\d-]+$/.test(path ?? '')) {
                    address = 'ws://127.0.0.1:' + port + path;
                }
            }
            if (!address) await delay(100);
        }
        if (!address) throw new Error('无头浏览器启动超时');
        cdp = openCdp(address);
        await cdp.ready;
    } catch (error) {
        await close();
        throw error;
    }
    async function withTab(address, pace, use) {
        const origin = new URL(address).origin;
        const {targetId} = await cdp.call('Target.createTarget', {url: 'about:blank'});
        let sessionId;
        try {
            ({sessionId} = await cdp.call('Target.attachToTarget', {targetId, flatten: true}));
            const call = (method, params) => cdp.call(method, params, sessionId);
            let blocked = false;
            cdp.listeners.set(sessionId, ({method, params}) => {
                if (method !== 'Network.responseReceived' || !GATES.has(params.response.status)) return;
                const url = new URL(params.response.url);
                if ((url.origin === origin && params.type === 'Document') ||
                    (url.hostname === 'api.bilibili.com' &&
                        /^\/x\/(?:v2\/reply|web-interface\/(?:wbi\/)?search)\//.test(url.pathname))) blocked = true;
            });
            await call('Network.enable');
            await call('Network.setCacheDisabled', {cacheDisabled: true});
            await call('Network.setBlockedURLs', {urls: ['*.bilivideo.com/*', '*.bilivideo.cn/*']});
            await pace();
            const nav = await call('Page.navigate', {url: address});
            if (nav.errorText && !blocked) throw new Error('B 站网页导航失败');
            const evaluate = async expression => {
                const {result, exceptionDetails} = await call('Runtime.evaluate', {expression, returnByValue: true});
                if (exceptionDetails) throw new Error('B 站网页解析失败');
                return result.value;
            };
            return await use({origin, evaluate, blocked: () => blocked});
        } finally {
            cdp.listeners.delete(sessionId);
            await cdp.call('Target.closeTarget', {targetId}).catch(() => {});
        }
    }
    async function search(keyword, page, pace, signal) {
        return withTab(searchUrl(keyword, page), pace, async ({origin, evaluate, blocked}) => {
            const read = '(' + searchCards + ')(' + JSON.stringify(origin) + ',' + GATE_TEXT + ',' + videoIdFromPath + ')';
            const end = Date.now() + 10000;
            while (!signal.aborted && Date.now() < end) {
                if (blocked()) return {accessGate: true, videos: []};
                const view = await evaluate(read);
                if (blocked() || view.accessGate) return {accessGate: true, videos: []};
                if (view.videos.length || view.empty) return view;
                await delay(250);
            }
            return {videos: [], unavailable: true};
        });
    }
    async function scan(bvid, save, pace, signal, pages, prioritize) {
        return withTab(videoUrl(bvid), pace, async ({origin, evaluate, blocked}) => {
            let offset = 0;
            let scrolls = 0;
            let publication;
            let tagWaitStarted;
            let deadline = Date.now() + 120000;
            let lastProgress = Date.now();
            let lastScroll = 0;
            while (!signal.aborted && Date.now() < deadline) {
                if (blocked()) return 'access_gate';
                const args = [offset, origin, bvid].map(value => JSON.stringify(value)).join(',');
                const view = await evaluate('(' + inspect + ')(' + args + ',' + matchHints + ',' + !publication +
                    ',' + videoIdFromPath + ')');
                if (blocked() || view.status === 'access_gate') return 'access_gate';
                if (view.status === 'unavailable') return 'unavailable';
                if (signal.aborted) break;
                if (!publication) {
                    const date = view.candidates?.map(value => ({value, status: publicationStatus(value, publishedSince)}))
                        .find(item => item.status !== 'unknown_date');
                    if (date?.status === 'before_date') return date.status;
                    if (date?.status === 'eligible') {
                        tagWaitStarted ??= Date.now();
                        if (prioritize && !view.videoTags.length && !view.tagsSettled &&
                                Date.now() - tagWaitStarted < 1200) {
                            await delay(200);
                            continue;
                        }
                        publication = {publishedAt: date.value, title: view.title};
                        if (prioritize && await prioritize(view.videoTags) === false) return 'tag_mismatch';
                        lastProgress = Date.now();
                        deadline = lastProgress + 120000;
                        continue;
                    }
                    if (Date.now() - lastProgress > 15000) return 'unknown_date';
                    await delay(350);
                    continue;
                }
                if (view.next > offset) {
                    save(view.rows, view.scanned, {...publication, title: view.title ?? publication.title});
                    offset = view.next;
                    lastProgress = Date.now();
                }
                if (view.status === 'complete') return 'complete';
                if (Date.now() - lastProgress > 24000) return 'incomplete';
                if (view.status === 'ok' && Date.now() - lastScroll >= 1800) {
                    if (scrolls >= pages) return 'page_limit';
                    await pace();
                    await evaluate('document.getElementById("commentapp")?.querySelector("bili-comments")?.shadowRoot'
                        + '?.getElementById("continuations")?.scrollIntoView({block:"center"})');
                    lastScroll = Date.now();
                    scrolls++;
                }
                await delay(350);
            }
            return 'incomplete';
        });
    }
    return {close, search, scan};
}
