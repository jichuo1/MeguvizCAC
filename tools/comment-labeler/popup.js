import {BATCH_KEY, batchSummary} from './batch.js';

const get = (id) => document.getElementById(id);
const send = message => chrome.runtime.sendMessage(message);
const [tab] = await chrome.tabs.query({active: true, currentWindow: true});
const onVideo = /^https:\/\/www\.bilibili\.com\/video\/BV[A-Za-z0-9]{10}(?:[/?#]|$)/.test(tab?.url || '');
let running = false;
let plan;
get('popup-batch').hidden = !onVideo;
get('page-help').textContent = onVideo
    ? '从当前评论位置开始。已展开的楼中楼也会按条切片。'
    : '请先打开 B 站 BV 视频页，在评论区使用采集。';

function render(state) {
    running = state?.phase === 'running';
    get('single').disabled = get('run').disabled = running || !onVideo;
    get('stop').hidden = !running;
    get('popup-videos').disabled = get('popup-batch-save').disabled = running;
    get('batch-start-popup').disabled = running || !plan || plan.phase === 'done';
    get('capture-message').textContent = state?.message || '';
    const progress = (running ? state?.batch : null) || (plan && batchSummary(plan));
    get('popup-batch-status').textContent = progress
        ? `已查 ${progress.visited}/${progress.total} 个 · 已读 ${progress.read} 个 · 新增 ${progress.added} 条 · 待补扫 ${progress.deferred} 个`
        : '';
}

async function act(message) {
    try {
        const response = await send(message);
        if (response?.error) throw new Error(response.error);
        render((await send({op: 'status'}))?.state);
        if (message.op === 'open') window.close();
    } catch (error) {
        get('capture-message').textContent = error.message;
        get('single').disabled = get('run').disabled = running || !onVideo;
    }
}

function start(mode) {
    get('single').disabled = get('run').disabled = true;
    return act({op: 'capture', mode, tabId: tab.id, limit: get('limit').value,
        hintOnly: get('hints').checked, openAfter: get('open-after').checked,
        refreshOlderPictures: get('refresh-pictures').checked});
}
get('single').addEventListener('click', () => start('single'));
get('run').addEventListener('click', () => start('continuous'));
get('stop').addEventListener('click', () => act({op: 'stop'}));
get('popup-batch-save').addEventListener('click', async () => {
    const videos = get('popup-videos').value;
    await act({op: 'saveBatch', videos});
});
get('batch-start-popup').addEventListener('click', () => act({op: 'startBatch', tabId: tab.id}));
get('open').addEventListener('click', () => act({op: 'open'}));
chrome.storage.onChanged.addListener(async (changes, scope) => {
    if (scope === 'session' && changes.captureState) render(changes.captureState.newValue);
    if (scope === 'local' && changes[BATCH_KEY]) {
        plan = changes[BATCH_KEY].newValue;
        render((await send({op: 'status'}))?.state);
    }
});
plan = (await chrome.storage.local.get(BATCH_KEY))[BATCH_KEY];
get('popup-batch').open = Boolean(plan);
render((await send({op: 'status'}))?.state);
