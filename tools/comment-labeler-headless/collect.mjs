#!/usr/bin/env node
import { createHash, randomUUID } from 'node:crypto';
import { mkdir, open, readFile, rename, rm } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { normalizeText, redact } from './filter.mjs';
import { DEFAULT_PUBLISHED_SINCE, isDateString, maxSimilarities, observedSignals, templateKey } from './signals.mjs';
import { apiSource, browserSource, videoIdFromPath } from './sources.mjs';
import { DEFAULT_PRIORITY_VIDEO_TAGS, videoSearchTerms, videoTagMatcher } from './video-tags.mjs';

function parseVideos(input) {
    const ids = new Set();
    for (const [line, item] of input.replace(/^\uFEFF/, '').split(/\r?\n/).entries()) {
        const token = item.trim();
        if (!token || token.startsWith('#')) continue;
        let bvid = /^(BV[A-Za-z0-9]{10})$/.exec(token)?.[1];
        if (!bvid && token.startsWith('https://www.bilibili.com/')) {
            bvid = videoIdFromPath(new URL(token).pathname);
        }
        if (!bvid) throw new Error('第 ' + (line + 1) + ' 行须为 BV 号或 B 站视频链接');
        ids.add(bvid);
    }
    if (!ids.size) throw new Error('视频队列为空');
    return [...ids];
}

export class Store {
    constructor(db) {
        this.db = db;
        db.exec([
            'PRAGMA journal_mode = WAL;',
            'CREATE TABLE IF NOT EXISTS comments (digest TEXT PRIMARY KEY, video_id TEXT NOT NULL, text TEXT NOT NULL,',
            '  level TEXT NOT NULL, match_by TEXT NOT NULL, meta TEXT NOT NULL, template TEXT);',
            'CREATE INDEX IF NOT EXISTS comments_video ON comments(video_id);',
            'CREATE TABLE IF NOT EXISTS template_videos (',
            '  template TEXT NOT NULL, video_id TEXT NOT NULL, PRIMARY KEY (template, video_id));',
            'CREATE TABLE IF NOT EXISTS progress (',
            '  video_id TEXT PRIMARY KEY, outcome TEXT NOT NULL, max_pages INTEGER NOT NULL);',
            'CREATE TABLE IF NOT EXISTS collection_scope (published_since TEXT NOT NULL);',
            'CREATE TABLE IF NOT EXISTS discovery_queue (ordinal INTEGER PRIMARY KEY, video_id TEXT NOT NULL UNIQUE);',
            'CREATE TABLE IF NOT EXISTS discovery_rejected (video_id TEXT NOT NULL, term_set TEXT NOT NULL,',
            '  retry_after INTEGER NOT NULL, PRIMARY KEY (video_id, term_set));',
        ].join('\n'));
        this.findProgress = db.prepare('SELECT outcome, max_pages FROM progress WHERE video_id = ?');
        this.setProgress = db.prepare('INSERT OR REPLACE INTO progress VALUES (?, ?, ?)');
        this.addTemplate = db.prepare('INSERT OR IGNORE INTO template_videos VALUES (?, ?)');
        this.addComment = db.prepare('INSERT OR IGNORE INTO comments VALUES (?, ?, ?, ?, ?, ?, ?)');
        this.readComment = db.prepare('SELECT level, match_by, meta FROM comments WHERE digest = ? AND video_id = ?');
        this.updateComment = db.prepare('UPDATE comments SET level = ?, match_by = ?, meta = ? WHERE digest = ?');
        this.addDiscovery = db.prepare('INSERT OR IGNORE INTO discovery_queue(video_id) VALUES (?)');
        this.findDiscovery = db.prepare('SELECT 1 FROM discovery_queue WHERE video_id = ?');
        this.rejectDiscovery = db.prepare('INSERT OR REPLACE INTO discovery_rejected VALUES (?, ?, unixepoch() + 86400)');
        this.findRejection = db.prepare('SELECT 1 FROM discovery_rejected WHERE video_id = ? AND term_set = ? AND retry_after > unixepoch()');
    }

    done(video, pages) {
        const row = this.findProgress.get(video);
        return row?.outcome === 'complete' || row?.outcome === 'before_date' ||
            (row?.outcome === 'page_limit' && row.max_pages >= pages);
    }

    useDateScope(since) {
        const stored = this.db.prepare('SELECT published_since FROM collection_scope LIMIT 1').get();
        if (stored?.published_since === since) return;
        const hasRecords = this.db.prepare('SELECT EXISTS(SELECT 1 FROM comments) OR EXISTS(SELECT 1 FROM progress) AS used').get().used;
        if (stored || hasRecords) throw new Error('日期范围有变化或旧数据未核对发布日期，请使用新的 --state 目录');
        this.db.prepare('INSERT INTO collection_scope VALUES (?)').run(since);
    }

    pendingDiscovery(pages) {
        return this.db.prepare('SELECT video_id FROM discovery_queue ORDER BY ordinal').all()
            .map(row => row.video_id).filter(video => !this.done(video, pages));
    }

    save(video, rows, metadata) {
        let added = 0;
        this.db.exec('BEGIN IMMEDIATE');
        try {
            for (const row of rows) {
                if (row.text.length > 5000) continue;
                const text = redact(normalizeText(row.text));
                if (!text) continue;
                const {byName, byText, evidence} = row.hints;
                const matched = [...(byName ? ['name'] : []), ...(byText ? ['text'] : []), ...evidence];
                if (!matched.length) continue;
                const digest = createHash('sha256').update(text.toLowerCase()).digest('hex');
                const template = templateKey(text);
                const signals = observedSignals(text, row, metadata);
                if (template) this.addTemplate.run(template, video);
                const changes = this.addComment.run(digest, video, text, row.level, JSON.stringify(matched),
                    JSON.stringify(signals), template).changes;
                added += changes;
                if (!changes) {
                    const previous = this.readComment.get(digest, video);
                    if (previous) {
                        const formerMatches = JSON.parse(previous.match_by);
                        const matches = [...new Set([...formerMatches, ...matched])];
                        const sameLevel = previous.level === row.level || previous.level === 'unknown';
                        const meta = sameLevel ? JSON.stringify({...signals, ...JSON.parse(previous.meta)}) : previous.meta;
                        const level = previous.level === 'unknown' ? row.level : previous.level;
                        if (meta !== previous.meta || matches.length !== formerMatches.length || level !== previous.level) {
                            this.updateComment.run(level, JSON.stringify(matches), meta, digest);
                        }
                    }
                }
            }
            this.db.exec('COMMIT');
        } catch (error) {
            this.db.exec('ROLLBACK');
            throw error;
        }
        return added;
    }

    async export(path) {
        const tmp = path + '.' + randomUUID() + '.tmp';
        const file = await open(tmp, 'wx', 0o600);
        let total = 0;
        let buffer = '';
        try {
            const videos = this.db.prepare('SELECT DISTINCT video_id FROM comments ORDER BY video_id');
            const rowsByVideo = this.db.prepare('SELECT * FROM comments WHERE video_id = ? ORDER BY rowid');
            const videoCount = this.db.prepare('SELECT count(*) AS n FROM template_videos WHERE template = ?');
            for (const {video_id} of videos.iterate()) {
                const rows = rowsByVideo.all(video_id);
                const scores = maxSimilarities(rows.map(row => row.text));
                for (const [index, row] of rows.entries()) {
                    const signals = JSON.parse(row.meta);
                    if (scores[index] !== undefined) signals.same_video_max_3gram_jaccard = scores[index];
                    if (row.template) signals.cross_video_template_dup_cnt = videoCount.get(row.template).n - 1;
                    buffer += JSON.stringify({video_id, comment_id: 'text:' + row.digest, text: row.text,
                        comment_level: row.level === 'unknown' ? null : row.level,
                        matched_by: JSON.parse(row.match_by), meta_signals: signals}) + '\n';
                    if (buffer.length >= 65536) {
                        await file.writeFile(buffer);
                        buffer = '';
                    }
                    total++;
                }
            }
            if (buffer) await file.writeFile(buffer);
            await file.sync();
            await file.close();
            await rename(tmp, path);
            return total;
        } finally {
            await file.close().catch(() => {});
            await rm(tmp, {force: true});
        }
    }
}

function makePacer(interval) {
    let nextRequest = performance.now();
    return async signal => {
        signal.throwIfAborted();
        const slot = Math.max(performance.now(), nextRequest);
        nextRequest = slot + interval;
        await delay(Math.max(0, slot - performance.now()), undefined, {signal});
    };
}

export async function discoverVideos(store, source, terms, options) {
    const {pages, searchPages, candidateLimit, schedule, signal} = options;
    const termSet = createHash('sha256').update(JSON.stringify(terms)).digest('hex');
    const saved = store.pendingDiscovery(pages);
    const chosen = new Set(saved);
    const fresh = [];
    const active = new Set(videoSearchTerms(terms));
    const stats = {searchPagesVisited: 0, searchUnavailable: 0, searchCandidates: 0, resumedVideos: saved.length, accessGate: false};
    let consecutiveUnavailable = 0;
    for (let page = 1; page <= searchPages && fresh.length < candidateLimit && !signal.aborted && consecutiveUnavailable < 3; page++) {
        const results = [];
        for (const term of active) {
            if (signal.aborted) break;
            let result;
            try { result = await source.search(term, page, () => schedule(signal), signal); }
            catch {
                if (signal.aborted) break;
                result = {unavailable: true};
            }
            stats.searchPagesVisited++;
            if (result.accessGate) {
                stats.accessGate = true;
                return {videos: [], termSet, stats};
            }
            if (result.unavailable) {
                stats.searchUnavailable++;
                active.delete(term);
                if (++consecutiveUnavailable >= 3) break;
                continue;
            }
            consecutiveUnavailable = 0;
            if (!result.videos?.length) {
                active.delete(term);
                continue;
            }
            results.push(result.videos.filter(video => /^BV[A-Za-z0-9]{10}$/.test(video) &&
                !chosen.has(video) && !store.done(video, pages) && !store.findRejection.get(video, termSet)));
        }
        // Round-robin the per-term results so broad queries such as AI cannot fill the whole batch.
        const longest = Math.max(0, ...results.map(list => list.length));
        for (let index = 0; index < longest && fresh.length < candidateLimit; index++) {
            for (const list of results) {
                const video = list[index];
                if (!video || chosen.has(video)) continue;
                chosen.add(video);
                fresh.push(video);
                if (fresh.length === candidateLimit) break;
            }
        }
    }
    stats.searchCandidates = fresh.length;
    return {videos: [...saved, ...fresh], termSet, stats};
}

export async function runCollection(store, source, videos, options) {
    const {workers, interval, pages, signal, report, matchVideoTags, discoveryScope} = options;
    const queue = videos.filter(video => !store.done(video, pages));
    const stats = {queued: videos.length, skipped: 0, scanned: 0, added: 0, finished: 0, incomplete: 0,
        excludedByDate: 0, unknownDate: 0, tagPrioritized: 0, discoveryQueued: 0, discoveryTagExcluded: 0};
    stats.skipped = videos.length - queue.length;
    const controller = new AbortController();
    const stop = AbortSignal.any([signal, controller.signal]);
    const schedule = options.schedule ?? makePacer(interval);
    let failure;
    let accessGate = false;
    const pace = () => schedule(stop);
    async function scan(video, prioritize) {
        let matchedVideoTags = [];
        try {
            if (stop.aborted) return;
            const outcome = await source.scan(video, (rows, scanned, info) => {
                stats.scanned += scanned;
                stats.added += store.save(video, rows, info);
            }, pace, stop, pages, prioritize && (async tags => {
                matchedVideoTags = matchVideoTags(tags);
                await prioritize(matchedVideoTags.length !== 0);
                stop.throwIfAborted();
                if (discoveryScope && !store.findDiscovery.get(video)) {
                    if (!matchedVideoTags.length) return false;
                    stats.discoveryQueued += store.addDiscovery.run(video).changes;
                }
                if (matchedVideoTags.length) stats.tagPrioritized++;
            }));
            if (outcome === 'access_gate') {
                accessGate = true;
                controller.abort();
                return;
            }
            if (stop.aborted) return;
            if (outcome === 'complete' || outcome === 'page_limit') {
                store.setProgress.run(video, outcome, pages);
                stats.finished++;
            } else if (outcome === 'before_date') {
                store.setProgress.run(video, outcome, pages);
                stats.excludedByDate++;
            } else if (outcome === 'tag_mismatch' && discoveryScope) {
                store.rejectDiscovery.run(video, discoveryScope);
                stats.discoveryTagExcluded++;
            } else {
                stats.incomplete++;
                if (outcome === 'unknown_date') stats.unknownDate++;
            }
            report({video, outcome, ...(matchedVideoTags.length ? {matchedVideoTags} : {})});
        } catch (error) {
            if (!stop.aborted) {
                failure = error;
                controller.abort();
            }
        }
    }
    async function pool(items, run) {
        let next = 0;
        await Promise.all(Array.from({length: Math.min(workers, items.length)}, async () => {
            while (next < items.length) await run(items[next++]);
        }));
    }
    if (matchVideoTags) {
        const window = workers * 2;
        for (let i = 0; i < queue.length && !stop.aborted; i += window) {
            const jobs = queue.slice(i, i + window).map(video => {
                const ready = Promise.withResolvers();
                const release = Promise.withResolvers();
                const done = scan(video, async matched => {
                    ready.resolve(matched);
                    await release.promise;
                }).finally(() => ready.resolve(false));
                return {ready: ready.promise, start: release.resolve, done};
            });
            // Release matching headers first, while retaining queue order within each priority.
            const flags = await Promise.all(jobs.map(job => job.ready));
            const ranked = [...jobs.filter((_, i) => flags[i]), ...jobs.filter((_, i) => !flags[i])];
            await pool(ranked, async job => { job.start(); await job.done; });
        }
    } else await pool(queue, video => scan(video));
    return {...stats, accessGate, interrupted: signal.aborted, failure};
}

const HELP = 'node collect.mjs --config config.json --state /path/to/state [--videos videos.txt] [--access-key-file /path/to/key]\n' +
    'node collect.mjs --export-only --state /path/to/state';

async function main() {
    const {values} = parseArgs({options: {
        config: {type: 'string'}, videos: {type: 'string'}, state: {type: 'string'},
        'access-key-file': {type: 'string'}, 'export-only': {type: 'boolean'}, help: {type: 'boolean'},
    }});
    if (values.help) {
        console.log(HELP);
        return;
    }
    if (!values.state || (!values['export-only'] && !values.config)) throw new Error(HELP);
    if (process.platform !== 'win32') process.umask(0o077);
    const state = resolve(values.state);
    await mkdir(state, {recursive: true, mode: 0o700});
    const lock = new DatabaseSync(join(state, '.collector-lock.sqlite3'));
    const controller = new AbortController();
    const interrupt = () => controller.abort();
    const exportPath = join(state, 'comments.jsonl');
    let db;
    let source;
    let searchBrowser;
    try {
        try { lock.exec('BEGIN EXCLUSIVE'); }
        catch { throw new Error('这个状态目录正在由另一个采集进程使用'); }
        db = new DatabaseSync(join(state, 'comments.sqlite3'));
        const store = new Store(db);
        if (values['export-only']) {
            console.log(JSON.stringify({exported: await store.export(exportPath), file: 'comments.jsonl'}));
            return;
        }
        const manualVideos = values.videos ? parseVideos(await readFile(values.videos, 'utf8')) : null;
        const config = JSON.parse(await readFile(values.config, 'utf8'));
        const workers = config.workers ?? 2;
        const interval = config.min_interval_ms ?? 1500;
        const pages = config.max_pages ?? 30;
        const publishedSince = config.published_since ?? DEFAULT_PUBLISHED_SINCE;
        const terms = config.priority_video_tags ?? DEFAULT_PRIORITY_VIDEO_TAGS;
        const matchVideoTags = videoTagMatcher(terms);
        const searchPages = config.discovery_pages ?? 1;
        const candidateLimit = config.discovery_max_candidates ?? 120;
        const chrome = config.chrome ?? '/usr/bin/google-chrome-stable';
        if (!isDateString(publishedSince)) throw new Error('published_since 须为有效的 YYYY-MM-DD 日期');
        if (!Number.isInteger(workers) || workers < 1 || workers > 4 ||
            !Number.isInteger(interval) || interval < 1000 ||
            !Number.isInteger(pages) || pages < 1 || pages > 100) {
            throw new Error('workers 须为 1–4，min_interval_ms 至少 1000，max_pages 须为 1–100');
        }
        if (!manualVideos && (!matchVideoTags || !Number.isInteger(searchPages) || searchPages < 1 || searchPages > 10 ||
                !Number.isInteger(candidateLimit) || candidateLimit < 1 || candidateLimit > 2000 ||
                typeof chrome !== 'string' || !chrome.trim())) {
            throw new Error('自动搜索需要非空的优先标签和 Chrome 路径，discovery_pages 须为 1–10，discovery_max_candidates 须为 1–2000');
        }
        store.useDateScope(publishedSince);
        if (config.source === 'browser' && !values['access-key-file'] && typeof chrome === 'string') {
            source = await browserSource(chrome, {publishedSince});
        } else if (config.source === 'api' && values['access-key-file'] && typeof config.endpoint === 'string') {
            source = await apiSource(config.endpoint, values['access-key-file'], {publishedSince});
            if (!manualVideos) searchBrowser = await browserSource(chrome, {publishedSince});
        } else {
            throw new Error('browser 模式需要 chrome 路径。api 模式需要 endpoint 和 --access-key-file。');
        }
        process.on('SIGINT', interrupt);
        process.on('SIGTERM', interrupt);
        const started = performance.now();
        const schedule = makePacer(interval);
        const signal = controller.signal;
        const discovery = manualVideos ? null : await discoverVideos(store, searchBrowser ?? source, terms, {
            pages, searchPages, candidateLimit, schedule, signal,
        });
        if (discovery) console.log(JSON.stringify({discovery: discovery.stats}));
        const result = await runCollection(store, source, manualVideos ?? discovery.videos, {workers, interval, pages, matchVideoTags,
            schedule, discoveryScope: discovery?.termSet, signal, report: event => console.log(JSON.stringify(event))});
        const seconds = (performance.now() - started) / 1000;
        const exported = await store.export(exportPath);
        const {failure, ...stats} = result;
        console.log(JSON.stringify({...stats, publishedSince, exported, seconds: Number(seconds.toFixed(3))}));
        if (failure) {
            console.error('采集中断。已保留提交到数据库的批次。');
            process.exitCode = 1;
        } else if (result.accessGate || result.interrupted || result.incomplete || discovery?.stats.accessGate ||
                (discovery?.stats.searchUnavailable && !discovery.videos.length)) {
            process.exitCode = 2;
        }
    } finally {
        process.off('SIGINT', interrupt);
        process.off('SIGTERM', interrupt);
        try { await Promise.all([source?.close(), searchBrowser?.close()]); }
        finally {
            db?.close();
            lock.close();
        }
    }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    main().catch(error => {
        // Avoid echoing keys, endpoint addresses or upstream response bodies.
        const output = error.message?.startsWith('Unexpected') ? '配置无效' : error.message;
        console.error(typeof output === 'string' && !output.includes('https://') ? output : '运行或配置错误');
        process.exitCode = 1;
    });
}
