import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { Store, discoverVideos, runCollection } from './collect.mjs';
import { matchHints } from './filter.mjs';
import { maxSimilarities, observedSignals, publicationStatus } from './signals.mjs';
import { apiSource, browserSource } from './sources.mjs';
import { DEFAULT_PRIORITY_VIDEO_TAGS, videoSearchTerms, videoTagMatcher } from './video-tags.mjs';

const BV = 'BV1xK4y1S7ZZ';
const options = overrides => ({
    workers: 2, interval: 5, pages: 10, signal: new AbortController().signal, report() {}, ...overrides,
});

async function scratch(t) {
    const folder = await mkdtemp(join(tmpdir(), 'meguviz-test-'));
    t.after(() => rm(folder, {recursive: true, force: true}));
    return folder;
}

test('port of the extension rules and additional disclosure markers', () => {
    assert.deepEqual(matchHints(' 肥　魚 ', '正常讨论'), {byName: true, byText: false, evidence: []});
    assert.deepEqual(matchHints('路人', '這一條記著'), {byName: false, byText: true, evidence: []});
    assert.deepEqual(matchHints('', '<USER> 已浏览 203 条视频，BGM：沒認出來 ［...］').evidence,
        ['user_placeholder', 'viewed_video_counter', 'unrecognized_bgm', 'fullwidth_brackets']);
    assert.deepEqual(matchHints('', '[...] 这首 BGM 很好听'), {byName: false, byText: false, evidence: []});
});

test('only observed timestamps and peer similarities enter the numeric metadata', () => {
    assert.deepEqual(observedSignals('自动评论', {level: 'top', postedAt: '2分钟前'}, {}), {is_top_level: true});
    assert.deepEqual(observedSignals('各画各的，别争正统', {
        level: 'top', loadedReplies: 0, postedAt: '2026-12-02T00:02:00+08:00',
    }, {publishedAt: '2026-12-01T23:02:00+08:00', title: '各画各的才好'}), {
        is_top_level: true, cron_01_02: true, cron_00_04: true, cron_30_34: false, cron_qtr15: false,
        is_night_cst: true, pub_to_post_lag_sec: 3600, thread_loaded_reply_zero: true, title_lcs_len: 4,
    });
    assert.deepEqual(maxSimilarities(['abcd', 'abce', 'xyza', 'a']), [0.333333, 0.333333, 0, undefined]);
});

test('HTTPS adapter follows cursors, deduplicates and only persists eligible, redacted data', async t => {
    const dir = await scratch(t);
    const key = join(dir, 'key');
    await writeFile(key, 'synthetic-test-token', {mode: 0o600});
    const db = new DatabaseSync(':memory:');
    t.after(() => db.close());
    const store = new Store(db);
    const seen = [];
    const other = 'BV2222222222';
    const source = await apiSource('https://comments.example.invalid/authorized/comments', key,
        {fetchPage: async (url, request) => {
            assert.equal(request.redirect, 'error');
            assert.equal(request.headers.Authorization, 'Bearer synthetic-test-token');
            assert.equal(url.searchParams.has('access_key'), false);
            const video = url.searchParams.get('bvid');
            const cursor = url.searchParams.get('cursor');
            seen.push([video, cursor]);
            const rows = cursor ? [{text: '自动评论：各画各的，别争正统'}] :
                [{author_name: '合成的鲸鱼昵称', text: '自动评论：各画各的，别争正宗'},
                    {text: '一般讨论'}, {text: 'BGM：没认出来，email@example.test'}];
            if (video === other) rows.splice(0, rows.length, {text: '自动评论：各画各的，别争正宗🐟'});
            return Response.json({comments: rows, video_published_at: '2026-11-01',
                next_cursor: !cursor && video === BV ? 'next' : null});
        }});
    const result = await runCollection(store, source, [BV, other], options());
    assert.equal(result.added, 4);
    assert.equal(result.finished, 2);
    assert.ok(seen.some(([video, next]) => video === BV && next === 'next'));
    const path = join(dir, 'comments.jsonl');
    assert.equal(await store.export(path), 4);
    const contents = await readFile(path, 'utf8');
    assert.doesNotMatch(contents, /邮箱@|email@example|合成的鲸鱼昵称|一般讨论|synthetic-test-token/);
    const rows = contents.trim().split('\n').map(JSON.parse);
    const hit = rows.find(row => row.text.endsWith('争正宗'));
    assert.equal(hit.meta_signals.cross_video_template_dup_cnt, 1);
    assert.ok(hit.meta_signals.same_video_max_3gram_jaccard > 0.5);
    assert.ok(rows.find(row => row.text.includes('[邮箱]')).matched_by.includes('unrecognized_bgm'));
    assert.equal((await runCollection(store, source, [BV, other], options())).skipped, 2);
    assert.equal(seen.length, 3);
});

test('restricted response stops dispatching and keeps partial batches available', async t => {
    const dir = await scratch(t);
    const key = join(dir, 'key');
    await writeFile(key, 'synthetic-test-token', {mode: 0o600});
    const db = new DatabaseSync(':memory:');
    t.after(() => db.close());
    const store = new Store(db);
    let calls = 0;
    const source = await apiSource('https://comments.example.invalid/comments', key, {fetchPage: async () => {
        calls++;
        return calls === 1 ? Response.json({comments: [{text: '这一条保留'}], video_published_at: '2026-11-01', next_cursor: 'next'}) :
            new Response(null, {status: 429});
    }});
    const result = await runCollection(store, source, [BV, 'BV2222222222'], options({workers: 1}));
    assert.equal(result.accessGate, true);
    assert.equal(result.added, 1);
    assert.equal(result.finished, 0);
    assert.equal(calls, 2);
    assert.equal(await store.export(join(dir, 'comments.jsonl')), 1);
});

test('date cutoff includes Beijing midnight and rejects earlier or unknown publication without saving', async t => {
    const since = '2026-10-31';
    assert.equal(publicationStatus('2026-10-30T16:00:00Z', since), 'eligible');
    assert.equal(publicationStatus('2026-10-30T15:59:59Z', since), 'before_date');
    assert.equal(publicationStatus('2026-10-31', since), 'eligible');
    assert.equal(publicationStatus('2026-11-31T12:00:00+08:00', since), 'unknown_date');
    const dir = await scratch(t);
    const key = join(dir, 'key');
    await writeFile(key, 'synthetic-test-token', {mode: 0o600});
    const db = new DatabaseSync(':memory:');
    t.after(() => db.close());
    const store = new Store(db);
    store.useDateScope(since);
    store.useDateScope(since);
    assert.throws(() => store.useDateScope('2026-11-01'), /新的 --state/);
    const old = 'BV2222222222';
    const unknown = 'BV3333333333';
    const calls = [];
    const source = await apiSource('https://comments.example.invalid/comments', key, {fetchPage: async url => {
        const video = url.searchParams.get('bvid');
        calls.push(video);
        return Response.json({comments: [{text: '这一条记下'}],
            video_published_at: video === BV ? since : video === old ? '2026-10-30' : undefined,
            next_cursor: video === BV ? null : 'exclusion-must-not-paginate'});
    }});
    const result = await runCollection(store, source, [BV, old, unknown], options());
    assert.equal(result.added, 1);
    assert.equal(result.excludedByDate, 1);
    assert.equal(result.unknownDate, 1);
    assert.equal(calls.length, 3);
    assert.equal(store.done(old, 10), true);
    assert.equal(store.done(unknown, 10), false);
});

test('video tags reorder an eligible batch without refetching API first pages', async t => {
    const matchVideoTags = videoTagMatcher();
    assert.deepEqual(matchVideoTags(['AI生成评论', '肥魚', 'dEePsEeK-R1', 'qWEN2.5', 'Gemini3-Pro']),
        ['AI', '肥鱼', 'DeepSeek', 'Gemini', 'Qwen']);
    assert.deepEqual(matchVideoTags(['插件推荐', '動漫剪輯', '鯨魚娘']), ['插件', '动漫', '鲸鱼娘']);
    const queries = videoSearchTerms(DEFAULT_PRIORITY_VIDEO_TAGS);
    for (const term of ['插件', '动漫', '動漫', '鲸鱼娘', '鯨魚娘']) assert.ok(queries.includes(term));
    assert.deepEqual(matchVideoTags(['email', 'detail', 'openair', '普通视频']), []);
    assert.equal(videoTagMatcher([]), null);
    const dir = await scratch(t);
    const key = join(dir, 'key');
    await writeFile(key, 'synthetic-test-token', {mode: 0o600});
    const db = new DatabaseSync(':memory:');
    t.after(() => db.close());
    const store = new Store(db);
    const matched = 'BV2222222222';
    const served = [];
    const reports = [];
    const source = await apiSource('https://comments.example.invalid/comments', key, {fetchPage: async url => {
        const bvid = url.searchParams.get('bvid');
        served.push(bvid);
        return Response.json({video_published_at: '2026-11-01', video_title: 'AI 标题',
            video_tags: bvid === matched ? ['dEePsEeK-R1'] : ['游戏'],
            comments: [{text: '这一条记下 ' + bvid}], next_cursor: null});
    }});
    const result = await runCollection(store, source, [BV, matched],
        options({workers: 1, matchVideoTags, report: event => reports.push(event)}));
    assert.deepEqual(served, [BV, matched]);
    assert.deepEqual(reports, [{video: matched, outcome: 'complete', matchedVideoTags: ['DeepSeek']},
        {video: BV, outcome: 'complete'}]);
    assert.equal(result.tagPrioritized, 1);
    assert.equal(result.added, 2);
    let collectedAfterGate = false;
    const gate = 'BV4444444444';
    const restricted = {
        async scan(video, save, pace, signal, pages, prioritize) {
            await pace();
            if (video === gate) return 'access_gate';
            await prioritize(['AI']);
            collectedAfterGate = true;
        },
    };
    const stopped = await runCollection(store, restricted, ['BV3333333333', gate],
        options({workers: 1, matchVideoTags}));
    assert.equal(stopped.accessGate, true);
    assert.equal(stopped.added, 0);
    assert.equal(collectedAfterGate, false);
});

test('auto discovery deduplicates across keywords, keeps eligible unfinished work, and stops on a search gate', async t => {
    const db = new DatabaseSync(':memory:');
    t.after(() => db.close());
    const store = new Store(db);
    const normal = 'BV2222222222';
    const old = 'BV3333333333';
    const delayed = 'BV4444444444';
    const terms = ['AI', 'DeepSeek'];
    const config = options({workers: 1, searchPages: 1, candidateLimit: 10, schedule: async () => {}});
    const searches = {async search(term) {
        return {videos: term === 'AI' ? [BV, old, normal, 'not a BV'] : [BV, delayed, old]};
    }};
    const initial = await discoverVideos(store, searches, terms, config);
    assert.deepEqual(initial.videos, [BV, old, delayed, normal]);
    assert.equal(initial.stats.searchCandidates, 4);
    assert.deepEqual(store.pendingDiscovery(10), []);
    const capture = {async scan(video, save, pace, signal, pages, gate) {
        if (video === old) return 'before_date';
        if (await gate(video === normal ? ['无关'] : ['DeepSeek-R1']) === false) return 'tag_mismatch';
        return video === delayed ? 'incomplete' : 'complete';
    }};
    const result = await runCollection(store, capture, initial.videos,
        {...config, matchVideoTags: videoTagMatcher(terms), discoveryScope: initial.termSet});
    assert.equal(result.discoveryQueued, 2);
    assert.equal(result.discoveryTagExcluded, 1);
    assert.equal(result.excludedByDate, 1);
    assert.deepEqual(store.pendingDiscovery(10), [delayed]);
    const next = await discoverVideos(store, searches, terms, config);
    assert.deepEqual(next.videos, [delayed]);
    assert.equal(next.stats.searchCandidates, 0);
    const blocked = await discoverVideos(store, {async search() { return {accessGate: true}; }}, terms, config);
    assert.equal(blocked.stats.accessGate, true);
    assert.deepEqual(blocked.videos, []);
    assert.deepEqual(store.pendingDiscovery(10), [delayed]);
});

test('headless Chrome reads and scrolls realistic shadow trees without exposing author data',
    {skip: !process.env.MEGUVIZ_TEST_CHROME, timeout: 30000}, async t => {
        const html = [
            '<meta property="video:release_date" content="2026-12-02T00:00:00+08:00">',
            '<h1 class="video-title">各画各的一样</h1><div style="height:1000px"></div>',
            '<section id="commentapp"><bili-comments style="display:block"></bili-comments></section>',
            '<script>',
            'window.__INITIAL_STATE__ = {tags:[{tag_name:"DeePSeeK-V3"}]};',
            'const root = document.querySelector("bili-comments").attachShadow({mode:"open"});',
            'root.innerHTML = \'<div id="contents" style="min-height:800px"></div><div id="continuations" style="height:40px">更多</div>\';',
            'const target = root.getElementById("contents");',
            'function add(text, name) {',
            'const thread = document.createElement("bili-comment-thread-renderer"); target.append(thread);',
            'const tree = thread.attachShadow({mode:"open"}); tree.innerHTML = \'<div id="comment"></div>\';',
            'const item = tree.getElementById("comment").attachShadow({mode:"open"});',
            'item.innerHTML = \'<div id="content"><bili-rich-text></bili-rich-text></div><bili-comment-user-info></bili-comment-user-info><bili-comment-action-buttons-renderer></bili-comment-action-buttons-renderer>\';',
            'const words = item.querySelector("bili-rich-text").attachShadow({mode:"open"});',
            'words.innerHTML = \'<p id="contents"></p>\'; words.querySelector("p").textContent = text;',
            'const user = item.querySelector("bili-comment-user-info").attachShadow({mode:"open"});',
            'user.innerHTML = \'<div id="user-name"><a></a></div>\'; user.querySelector("a").textContent = name;',
            'const button = item.querySelector("bili-comment-action-buttons-renderer").attachShadow({mode:"open"});',
            'button.innerHTML = \'<time id="pubdate" title="2026-12-02 00:02:00">2分钟前</time>\';',
            '}',
            'add("各画各的，别争正宗", "测试鲸鱼"); add("一般讨论", "普通昵称");',
            'const tail = root.getElementById("continuations");',
            'new IntersectionObserver(entries => { if (entries[0].isIntersecting && tail.textContent==="更多") {',
            '  add("各画各的［下一页］", "普通昵称"); tail.textContent="没有更多";',
            '} }).observe(tail);',
            '</script>',
        ].join('\n');
        const server = createServer((req, res) => {
            if (req.url.startsWith('/search')) {
                res.writeHead(200, {'content-type': 'text/html; charset=utf-8'}).end(
                    '<main><a href="/zh-Hans/video/' + BV + '/">结果</a><a href="/video/' + BV + '?from=search">重复</a>' +
                    '<a href="https://example.invalid/video/BV5555555555">外站</a></main>');
                return;
            }
            if (req.url.includes('BV2222222222')) return res.writeHead(403).end();
            if (req.url.includes('BV3333333333')) {
                return res.writeHead(200, {'content-type': 'text/html; charset=utf-8'}).end('<p>视频不见了</p>');
            }
            const page = req.url.includes('BV4444444444') ? html.replace('2026-12-02T', '2026-10-30T') : html;
            res.writeHead(200, {'content-type': 'text/html; charset=utf-8'}).end(page);
        });
        await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
        t.after(() => new Promise(resolve => server.close(resolve)));
        const source = await browserSource(process.env.MEGUVIZ_TEST_CHROME, {
            videoUrl: id => 'http://127.0.0.1:' + server.address().port + '/zh-Hans/video/' + id + '/',
            searchUrl: term => 'http://127.0.0.1:' + server.address().port + '/search?q=' + encodeURIComponent(term),
        });
        t.after(() => source.close());
        const db = new DatabaseSync(':memory:');
        t.after(() => db.close());
        const store = new Store(db);
        const reports = [];
        const discovery = await discoverVideos(store, source, ['DeepSeek'],
            options({searchPages: 1, candidateLimit: 10, schedule: async () => {}}));
        assert.deepEqual(discovery.videos, [BV]);
        const results = await runCollection(store, source, discovery.videos, options({workers: 1,
            matchVideoTags: videoTagMatcher(), discoveryScope: discovery.termSet, report: event => reports.push(event)}));
        assert.equal(results.failure, undefined);
        assert.equal(results.finished, 1);
        assert.equal(results.scanned, 3);
        assert.equal(results.added, 2);
        assert.equal(results.discoveryQueued, 1);
        assert.equal(results.tagPrioritized, 1);
        assert.deepEqual(reports[0].matchedVideoTags, ['DeepSeek']);
        const dir = await scratch(t);
        await store.export(join(dir, 'comments.jsonl'));
        const contents = await readFile(join(dir, 'comments.jsonl'), 'utf8');
        assert.match(contents, /pub_to_post_lag_sec":120/);
        assert.match(contents, /same_video_max_3gram_jaccard/);
        assert.match(contents, /fullwidth_brackets/);
        assert.doesNotMatch(contents, /普通昵称|测试鲸鱼|一般讨论/);
        const attempts = [];
        await runCollection(store, source, ['BV3333333333'], options({report: item => attempts.push(item)}));
        assert.equal(attempts[0].outcome, 'unavailable');
        const excluded = await runCollection(store, source, ['BV4444444444'], options());
        assert.equal(excluded.excludedByDate, 1);
        assert.equal(excluded.scanned, 0);
        await delay(50);
        const gate = await runCollection(store, source, ['BV2222222222'], options());
        assert.equal(gate.accessGate, true);
    });
