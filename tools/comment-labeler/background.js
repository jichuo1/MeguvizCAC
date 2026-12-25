import {inspectComments} from './capture.js';
import {addBatch, listRecords} from './store.js';
import {cropPixels, digest, reviewText} from './records.js';
import {BATCH_KEY, batchSummary, goalMet, makeBatchPlan, pendingRetry} from './batch.js';

const WAIT = 670;
const PAGE_WAIT = 24000;
const TAIL_WAIT = 8000;
const CAPTURE_REVISION = 2;
const EMPTY_BATCH = {added: 0, refreshed: 0, metadataFilled: 0};
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
let current;
let starting = false;

class TemporaryPageError extends Error {}

function activeVideo(url) {
    try {
        const source = new URL(url);
        return source.origin === 'https://www.bilibili.com' && /^\/video\/BV[A-Za-z0-9]{10}(?:\/|$)/.test(source.pathname);
    } catch {
        return false;
    }
}

async function update(job, phase, message) {
    await chrome.storage.session.set({captureState: {
        phase, message, captured: job.captured, refreshed: job.refreshed, metadataFilled: job.metadataFilled,
        screens: job.screens, limit: job.limit,
        batch: job.plan ? batchSummary(job.plan) : null,
    }});
}

async function getActiveTab(job) {
    if (job.cancelled) throw new Error(job.cancelled);
    const [tab] = await chrome.tabs.query({windowId: job.windowId, active: true});
    if (!tab || tab.id !== job.tabId) throw new Error('已切换标签页，采集停止');
    if (tab.url && !activeVideo(tab.url)) throw new Error('已离开 B 站视频页，采集停止');
    return tab;
}

async function assertActive(job) {
    const tab = await getActiveTab(job);
    if (!tab.url && job.plan) throw new TemporaryPageError('标签页仍在加载');
    if (!activeVideo(tab.url)) throw new Error('请打开 B 站 BV 视频评论区');
    const actualPath = new URL(tab.url).pathname.replace(/\/$/, '');
    if (actualPath !== job.path) throw new Error('视频已切换，采集停止');
}

async function pageComments(job, action, delta) {
    let result;
    try {
        const frames = await chrome.scripting.executeScript({
            target: {tabId: job.tabId}, func: inspectComments, args: [action, delta],
        });
        result = frames[0]?.result;
    } catch (error) {
        if (/frame.*(?:removed|detached|not found)|document.*(?:unloaded|not found)|no frame with id/i.test(error.message)) {
            return {status: 'waiting'};
        }
        throw error;
    }
    if (result?.status === 'restricted') throw new Error('页面显示访问限制，采集停止');
    if (result?.status === 'login') throw new Error('当前页面要求登录后查看评论');
    return result;
}

async function inspect(job, action, delta) {
    await assertActive(job);
    const result = await pageComments(job, action, delta);
    if (result?.status === 'wrong-page') throw new Error('请打开 B 站 BV 视频评论区');
    return result || {status: 'waiting'};
}

function stable(before, after) {
    return after.status === 'ok' && before.video === after.video && before.scroll === after.scroll &&
        before.width === after.width && before.height === after.height &&
        Math.abs(before.safeTop - after.safeTop) < 0.6 && Math.abs(before.safeBottom - after.safeBottom) < 0.6;
}

function sameBox(a, b) {
    return b && ['x', 'y', 'right', 'bottom'].every(k => Math.abs(a[k] - b[k]) <= 0.6);
}

const keyFor = row => JSON.stringify([row.level, row.parentKey, row.key]);

async function saveView(job, view) {
    const visible = view.rows.filter(row => (!job.hintOnly || row.hints.length) && !job.seen.has(keyFor(row)));
    if (!visible.length) return EMPTY_BATCH;
    await assertActive(job);
    let data;
    try {
        data = await chrome.tabs.captureVisibleTab(job.windowId, {format: 'png'});
    } catch (error) {
        if (/MAX_CAPTURE_VISIBLE_TAB_CALLS_PER_SECOND|image readback failed|failed to capture tab/i.test(error.message)) return null;
        throw error;
    }
    if (!data) return null;
    const after = await inspect(job, 'inspect', 0);
    if (!stable(view, after)) return null;
    const checkedRows = new Map(after.rows.map(row => [keyFor(row), row]));
    const verified = visible.filter(row => sameBox(row.box, checkedRows.get(keyFor(row))?.box));
    if (!verified.length) return null;
    const observedAt = new Date().toISOString();
    const videoTitle = reviewText(after.videoTitle || '') || null;
    const bitmap = await createImageBitmap(await (await fetch(data)).blob());
    const items = [];
    try {
        for (const row of verified) {
            const id = await digest(JSON.stringify([view.video, keyFor(row)]));
            const threadId = await digest(JSON.stringify([view.video, row.parentKey || row.key]));
            const crop = cropPixels(row.box, view, bitmap);
            const canvas = new OffscreenCanvas(crop.width, crop.height);
            canvas.getContext('2d').drawImage(bitmap, crop.x, crop.y, crop.width, crop.height,
                0, 0, crop.width, crop.height);
            const picture = await canvas.convertToBlob({type: 'image/png'});
            const currentRow = checkedRows.get(keyFor(row));
            const metadata = {observedAt, posted: currentRow.posted || null,
                videoTitle, videoPublishedAt: after.videoPublishedAt,
                likeDisplay: currentRow.likeDisplay, likeCount: currentRow.likeCount,
                threadReplyCount: currentRow.threadReplyCount, threadLoadedReplyCount: currentRow.threadLoadedReplyCount};
            items.push({record: {id, threadId, url: view.url, videoId: view.video, level: row.level,
                text: reviewText(row.text), parentText: reviewText(row.parentText || ''), posted: row.posted,
                hints: row.hints, partial: row.partial, captureRevision: CAPTURE_REVISION,
                metadata, label: 'pending', createdAt: observedAt,
                ...(job.plan ? {batchId: job.plan.id} : {})}, picture});
        }
        await assertActive(job);
        const saved = await addBatch(items, {refreshOlderPictures: job.refreshOlderPictures});
        for (const row of verified) job.seen.add(keyFor(row));
        return {...saved, incomplete: verified.length !== visible.length};
    } finally {
        bitmap.close();
    }
}

async function waitForPage(probe, timeout) {
    const deadline = performance.now() + timeout;
    let interval = WAIT;
    do {
        const result = await probe();
        if (result) return result;
        const remaining = deadline - performance.now();
        if (remaining <= 0) return null;
        await sleep(Math.min(interval, remaining));
        interval = Math.min(2000, Math.round(interval * 1.4));
    } while (true);
}

function waitForComments(job) {
    return waitForPage(async () => {
        const view = await inspect(job, 'inspect', 0);
        if (view.status === 'ok' && (view.threads || view.tailDone)) return view;
        return null;
    }, job.single ? 4700 : PAGE_WAIT);
}

async function waitForMore(job, before) {
    let loading = before.loading;
    const started = performance.now();
    const result = await waitForPage(async () => {
        const view = await inspect(job, 'inspect', 0);
        if (view.status === 'ok') {
            loading = view.loading;
            if (view.tailDone || view.threads !== before.threads || !view.bottom) return view;
            if (!loading && performance.now() - started >= TAIL_WAIT) return view;
        }
        return null;
    }, PAGE_WAIT);
    if (!result) throw new TemporaryPageError('评论下一页加载超时');
    return result;
}

function countText(job) {
    return `新切片 ${job.captured} 条` + (job.refreshOlderPictures ? `，补拍 ${job.refreshed} 条` : '') +
        (job.metadataFilled ? `，补齐元数据 ${job.metadataFilled} 条` : '');
}

async function scanVideo(job) {
    let note = '';
    const firstScreen = job.screens;
    if (!job.single) await inspect(job, 'start', 0);
    let view = await waitForComments(job);
    if (!view) throw new TemporaryPageError('等候评论首屏超时');
    if (!view.threads) return {read: false, note: '暂无评论'};
    job.readCurrent = true;
    for (let i = 0; i < job.limit; i++) {
        if (i > 0) view = await waitForComments(job);
        let settled = false;
        for (let attempt = 0; view && attempt < 3; attempt++) {
            const saved = await saveView(job, view);
            if (saved) {
                job.captured += saved.added;
                job.refreshed += saved.refreshed;
                job.metadataFilled += saved.metadataFilled;
                if (job.plan) job.plan.added += saved.added;
                if (!saved.incomplete) {
                    settled = true;
                    break;
                }
            }
            if (attempt < 2) {
                await sleep(WAIT * (attempt + 1));
                view = await waitForComments(job);
            }
        }
        if (!settled) throw new TemporaryPageError(view ? '评论区域暂未稳定' : '评论区重新加载超时');
        job.screens++;
        await update(job, 'running', `${job.visitCaption || ''}已检查 ${job.screens - firstScreen} 屏，${countText(job)}`);
        if (job.single) break;
        if (i + 1 < job.limit) {
            if (view.bottom) {
                const tail = view.tailDone ? view : await waitForMore(job, view);
                if (tail.threads !== view.threads) continue;
                if (tail.bottom) {
                    note = '，已到当前加载尾部';
                    break;
                }
                view = tail;
            }
            await inspect(job, 'advance', view.advance);
            await sleep(WAIT);
        }
    }
    if (!job.single && job.screens - firstScreen === job.limit) note = '，已达到本视频的屏数上限';
    return {read: true, note};
}

async function navigateVideo(job, video) {
    const currentTab = await getActiveTab(job);
    const pathname = `/video/${video}`;
    const alreadyOpen = activeVideo(currentTab.url) && new URL(currentTab.url).pathname.replace(/\/$/, '') === pathname;
    job.path = pathname;
    if (!alreadyOpen) await chrome.tabs.update(job.tabId, {url: `https://www.bilibili.com${pathname}/`});
    const ready = await waitForPage(async () => {
        const tab = await getActiveTab(job);
        if (activeVideo(tab.url) && new URL(tab.url).pathname.replace(/\/$/, '') === pathname) {
            const page = await pageComments(job, 'ready', 0);
            if (page?.status === 'ok' && page.video === video) return page;
        }
        return null;
    }, PAGE_WAIT);
    if (!ready) throw new TemporaryPageError('视频评论区加载超时');
    if (alreadyOpen) await inspect(job, 'rewind', 0);
}

async function runBatch(job) {
    const plan = job.plan;
    const write = () => chrome.storage.local.set({[BATCH_KEY]: plan});
    const snapshot = await listRecords();
    plan.added = snapshot.filter(row => row.batchId === plan.id).length;
    plan.phase = 'running';
    await write();
    try {
        while (!goalMet(plan)) {
            const retried = plan.position >= plan.videos.length;
            const index = retried ? plan.visits.findIndex(pendingRetry) : plan.position;
            if (index < 0) break;
            const id = plan.videos[index];
            job.visitCaption = `${retried ? '补扫' : '视频'} ${index + 1}/${plan.videos.length} · `;
            await update(job, 'running', `${job.visitCaption}等待评论区，累计 ${plan.added} 条`);
            const start = job.captured;
            job.seen.clear();
            job.readCurrent = false;
            let result;
            try {
                await navigateVideo(job, id);
                result = await scanVideo(job);
            } catch (error) {
                if (!(error instanceof TemporaryPageError)) throw error;
                result = {read: job.readCurrent, retryable: true, note: error.message};
            }
            const previous = plan.visits[index];
            plan.visits[index] = {videoId: id, ...result, retried, read: previous?.read || result.read,
                added: (previous?.added || 0) + job.captured - start};
            if (!retried) plan.position++;
            await write();
        }
        plan.phase = 'done';
        const {read, unresolved} = batchSummary(plan);
        plan.message = goalMet(plan) ? '批量目标已达到' : '视频队列已用完，未达到两个目标';
        if (unresolved) plan.message += `，${unresolved} 个视频补扫后仍未完整采集`;
        await write();
        await update(job, 'done', `${plan.message}。已读 ${read} 个视频，新增 ${plan.added} 条`);
    } catch (error) {
        plan.phase = 'paused';
        plan.message = error.message || '批量采集已暂停';
        await write();
        await update(job, 'done', `${plan.message}。累计 ${plan.added} 条，可从当前视频重扫续跑`);
    }
}

async function capture(job) {
    try {
        await update(job, 'running', '正在读取评论区…');
        if (job.plan) return await runBatch(job);
        const {note, read} = await scanVideo(job);
        if (!read) {
            await update(job, 'done', note);
            return;
        }
        await update(job, 'done', `采集完成，${countText(job)}${note}`);
        if (job.openAfter && (job.captured || job.refreshed || job.metadataFilled) && !job.cancelled) {
            await chrome.tabs.create({windowId: job.windowId, url: chrome.runtime.getURL('label.html')});
        }
    } catch (error) {
        await update(job, 'done', `${error.message || '采集失败'}。${countText(job)}`);
    } finally {
        if (current === job) current = null;
    }
}

chrome.tabs.onActivated.addListener(({tabId, windowId}) => {
    if (current && windowId === current.windowId && tabId !== current.tabId) current.cancelled = '已切换标签页，采集停止';
});
chrome.tabs.onUpdated.addListener((tabId, change) => {
    if (current?.tabId !== tabId || (!change.url && change.status !== 'loading')) return;
    if (current.plan && (!change.url || (activeVideo(change.url) &&
            new URL(change.url).pathname.replace(/\/$/, '') === current.path))) return;
    current.cancelled = '页面正在切换，采集停止';
});

async function request(message) {
    if (message.op === 'open') {
        await chrome.tabs.create({url: chrome.runtime.getURL('label.html')});
        return {};
    }
    if (message.op === 'status') {
        const {captureState} = await chrome.storage.session.get('captureState');
        if (captureState?.phase === 'running' && !current) {
            return {state: {...captureState, phase: 'done', message: '上次采集已结束，可查看已保存的切片'}};
        }
        return {state: captureState};
    }
    if (message.op === 'stop') {
        if (current) current.cancelled = '已手动停止';
        return {};
    }
    if (message.op === 'saveBatch') {
        if (current || starting) throw new Error('请先停止正在采集的任务');
        const plan = makeBatchPlan(message.videos, message);
        await chrome.storage.local.set({[BATCH_KEY]: plan});
        return {count: plan.videos.length};
    }
    if (message.op === 'startBatch') {
        if (current || starting) throw new Error('已有采集任务正在运行');
        starting = true;
        try {
            const plan = (await chrome.storage.local.get(BATCH_KEY))[BATCH_KEY];
            if (!plan || plan.phase === 'done') throw new Error('请先在标注台保存一份批量视频队列');
            const tabs = message.tabId != null ? [await chrome.tabs.get(message.tabId)] :
                await chrome.tabs.query({currentWindow: true});
            const tab = tabs.find(t => activeVideo(t.url));
            if (!tab) throw new Error('请先在本窗口的 B 站视频页打开插件，再启动批量队列');
            if (!tab.active) await chrome.tabs.update(tab.id, {active: true});
            current = {tabId: tab.id, windowId: tab.windowId, path: new URL(tab.url).pathname.replace(/\/$/, ''),
                hintOnly: true, openAfter: false, refreshOlderPictures: false, single: false,
                limit: plan.limit, plan, captured: 0, refreshed: 0, metadataFilled: 0, screens: 0, seen: new Set(), cancelled: ''};
            const task = current;
            await update(task, 'running', '准备批量采集…');
            void capture(task);
            return {};
        } finally {
            starting = false;
        }
    }
    if (message.op !== 'capture') throw new Error('操作无效');
    if (current || starting) throw new Error('已有采集任务正在运行');
    const tab = await chrome.tabs.get(message.tabId);
    if (current || starting) throw new Error('已有采集任务正在运行');
    if (!tab.active || !activeVideo(tab.url)) throw new Error('请在 B 站 BV 视频页使用采集');
    const single = message.mode === 'single';
    const screenLimit = Number(message.limit);
    current = {tabId: tab.id, windowId: tab.windowId, path: new URL(tab.url).pathname.replace(/\/$/, ''),
        hintOnly: Boolean(message.hintOnly), openAfter: Boolean(message.openAfter),
        refreshOlderPictures: Boolean(message.refreshOlderPictures), single,
        limit: single ? 1 : Math.min(120, Math.max(1, Number.isInteger(screenLimit) ? screenLimit : 24)),
        captured: 0, refreshed: 0, metadataFilled: 0, screens: 0, seen: new Set(), cancelled: ''};
    const task = current;
    await update(task, 'running', '准备采集…');
    void capture(task);
    return {};
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (sender.id !== chrome.runtime.id || !sender.url?.startsWith(chrome.runtime.getURL(''))) return;
    request(message).then(sendResponse, error => sendResponse({error: error.message || '操作失败'}));
    return true;
});
