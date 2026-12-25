import {addBatch, getPicture, listRecords, updateRecord} from './store.js';
import {digest, exportRows, reviewText} from './records.js';
import {BATCH_KEY, batchSummary} from './batch.js';

const el = id => document.getElementById(id);
const LABELS = {ai: '是 AI', human: '不是 AI', skip: '待核验', pending: '未标注'};
let records = [];
let activeId;
let filter = 'pending';
let pictureUrl;
let renderId = 0;
let busy = false;
const history = [];

function notify(message) {
    el('feedback').textContent = message;
}

function ordered() {
    return records.filter(r => (!el('hints-only').checked || r.hints.length) &&
        (filter === 'all' || (filter === 'done' ? ['ai', 'human'].includes(r.label) : r.label === filter)));
}

function activeRecord() {
    return records.find(r => r.id === activeId);
}

function paintList(queue) {
    el('totals').textContent = `共 ${records.length} 条 · 已标 ${records.filter(r => r.label === 'ai' || r.label === 'human').length} 条`;
    el('export').disabled = !records.some(r => r.label === 'ai' || r.label === 'human');
    const list = document.createDocumentFragment();
    const activePosition = queue.findIndex(row => row.id === activeId);
    const first = Math.max(0, activePosition - 50);
    for (const row of queue.slice(first, first + 120)) {
        const li = document.createElement('li');
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'item';
        button.setAttribute('aria-current', String(row.id === activeId));
        const name = document.createElement('span');
        name.textContent = row.text || row.fileName || '导入的截图';
        const badge = document.createElement('small');
        badge.textContent = LABELS[row.label];
        button.append(name, badge);
        button.addEventListener('click', () => {
            activeId = row.id;
            void render();
        });
        li.append(button);
        list.append(li);
    }
    el('queue').replaceChildren(list);
    el('queue').querySelector('[aria-current="true"]')?.scrollIntoView({block: 'nearest'});
}

function setImage(blob) {
    if (pictureUrl) URL.revokeObjectURL(pictureUrl);
    pictureUrl = blob ? URL.createObjectURL(blob) : undefined;
    const img = el('picture');
    el('image-button').hidden = !pictureUrl;
    if (pictureUrl) img.src = pictureUrl;
    else img.removeAttribute('src');
}

async function render() {
    const ticket = ++renderId;
    const queue = ordered();
    if (!queue.some(r => r.id === activeId)) activeId = queue[0]?.id;
    paintList(queue);
    const row = activeRecord();
    const i = queue.findIndex(r => r.id === activeId);
    el('empty').hidden = !!row;
    el('active').hidden = !row;
    el('undo').disabled = !history.length;
    if (!row) {
        setImage(null);
        el('empty').querySelector('h2').textContent = records.length ? '当前筛选没有评论' : '等你加入待标评论';
        el('empty').querySelector('p').textContent = records.length
            ? '切换队列，或采集更多评论。' : '从扩展菜单批量采集 B 站评论，或将多张截图拖进来。';
        return;
    }
    el('position').textContent = `${i + 1} / ${queue.length}`;
    const level = row.level === 'top' ? '顶层评论' : row.level === 'reply' ? '回复' : '导入截图';
    const likes = row.metadata?.likeDisplay ? `赞 ${row.metadata.likeDisplay}` : null;
    const replies = row.metadata?.threadReplyCount != null ? `全楼 ${row.metadata.threadReplyCount} 回复` : null;
    el('origin').textContent = [level, row.metadata?.posted || row.posted, likes, replies, ...(row.hints || [])].filter(Boolean).join(' · ');
    el('source').hidden = !row.url;
    if (row.url) el('source').href = row.url;
    el('context').hidden = !row.parentText;
    el('parent-text').textContent = row.parentText || '';
    el('view-note').hidden = !row.partial;
    el('view-note').textContent = row.partial ? '此条超过一屏，切片显示上半部。全文可在下方查看。' : '';
    el('text-value').textContent = row.text || '此截图暂无正文。';
    el('text-edit').hidden = Boolean(row.videoId);
    el('edit-text').value = row.text || '';
    el('prev').disabled = i <= 0;
    el('next').disabled = i >= queue.length - 1;
    el('current-label').textContent = LABELS[row.label];
    el('current-label').dataset.label = row.label;
    setImage(null);
    const picture = await getPicture(row.id);
    if (ticket === renderId) setImage(picture);
}

async function reload() {
    records = (await listRecords()).sort((a, b) => a.createdAt.localeCompare(b.createdAt) || a.id.localeCompare(b.id));
    await render();
}

function report(promise) {
    promise.catch(error => notify(error.message || '操作失败'));
}

function remember(result) {
    const index = records.findIndex(r => r.id === result.id);
    if (index >= 0) records[index] = result;
}

async function label(value) {
    if (busy) return;
    const row = activeRecord();
    if (!row) return;
    const queue = ordered();
    const at = queue.findIndex(r => r.id === row.id);
    busy = true;
    try {
        const saved = await updateRecord(row.id, {label: value});
        if (!saved) throw new Error('记录已不存在，请刷新队列');
        history.push({id: row.id, label: row.label, filter});
        remember(saved);
        activeId = queue[at + 1]?.id || row.id;
        notify(`已保存 · ${LABELS[value]}`);
        await render();
    } finally {
        busy = false;
    }
}

async function undo() {
    if (busy || !history.length) return;
    busy = true;
    try {
        const last = history.at(-1);
        const saved = await updateRecord(last.id, {label: last.label});
        if (!saved) throw new Error('记录已不存在，请刷新队列');
        history.pop();
        remember(saved);
        changeFilter(last.filter);
        activeId = last.id;
        await render();
        notify('已撤销上次标注');
    } finally {
        busy = false;
    }
}

function changeFilter(newFilter) {
    filter = newFilter;
    for (const button of document.querySelectorAll('[data-filter]')) {
        button.setAttribute('aria-pressed', String(button.dataset.filter === filter));
    }
}

async function navigate(delta) {
    const queue = ordered();
    const i = queue.findIndex(r => r.id === activeId);
    if (queue[i + delta]) {
        activeId = queue[i + delta].id;
        await render();
    }
}

async function importImages(files) {
    const items = [];
    for (const file of files) {
        if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type) || file.size > 25 * 1024 * 1024) continue;
        const id = 'image:' + await digest(await file.arrayBuffer());
        items.push({record: {id, fileName: file.name || '', hints: [], text: '', label: 'pending',
            createdAt: new Date().toISOString()}, picture: file});
    }
    const {added} = await addBatch(items);
    changeFilter('pending');
    el('hints-only').checked = false;
    await reload();
    notify(items.length ? `导入 ${added} 张新截图` : '请选择 PNG、JPEG 或 WebP 截图（每张不超过 25 MiB）');
}

function exportLabels() {
    const rows = exportRows(records);
    const blob = new Blob([rows.map(r => JSON.stringify(r)).join('\n') + '\n'], {type: 'application/x-ndjson'});
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'meguviz-manual-labels-' + new Date().toISOString().slice(0, 10) + '.jsonl';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    notify(`已导出 ${rows.length} 个二元标签，其中 ${rows.filter(r => r.image_only).length} 条只有截图。`);
}

for (const button of document.querySelectorAll('[data-filter]')) {
    button.addEventListener('click', () => { changeFilter(button.dataset.filter); report(render()); });
}
el('hints-only').addEventListener('change', () => report(render()));
el('yes').addEventListener('click', () => report(label('ai')));
el('no').addEventListener('click', () => report(label('human')));
el('skip').addEventListener('click', () => report(label('skip')));
el('prev').addEventListener('click', () => report(navigate(-1)));
el('next').addEventListener('click', () => report(navigate(1)));
el('undo').addEventListener('click', () => report(undo()));
el('refresh').addEventListener('click', () => report(reload()));
el('import').addEventListener('click', () => el('files').click());
el('files').addEventListener('change', () => {
    const files = [...el('files').files];
    el('files').value = '';
    if (files.length) report(importImages(files));
});
el('export').addEventListener('click', exportLabels);
el('save-text').addEventListener('click', () => report((async () => {
    const row = activeRecord();
    if (!row || row.videoId) return;
    const saved = await updateRecord(row.id, {text: reviewText(el('edit-text').value)});
    if (saved) remember(saved);
    await render();
    notify('正文已保存');
})()));
el('image-button').addEventListener('click', () => {
    if (!pictureUrl) return;
    el('zoom-image').src = pictureUrl;
    el('zoom').showModal();
});
el('zoom-close').addEventListener('click', () => el('zoom').close());
el('zoom').addEventListener('close', () => el('zoom-image').removeAttribute('src'));
document.addEventListener('dragover', event => {
    if (event.dataTransfer.types.includes('Files')) event.preventDefault();
});
document.addEventListener('drop', event => {
    const files = [...event.dataTransfer.files];
    if (files.length) {
        event.preventDefault();
        report(importImages(files));
    }
});
document.addEventListener('keydown', event => {
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || event.isComposing || event.repeat ||
        el('zoom').open || event.target.matches?.('input, textarea, [contenteditable]')) return;
    const key = event.key.toLowerCase();
    const actions = {'1': () => label('ai'), '2': () => label('human'), '3': () => label('skip'),
        z: undo, arrowleft: () => navigate(-1), arrowright: () => navigate(1)};
    if (actions[key]) {
        event.preventDefault();
        report(actions[key]());
    }
});
chrome.storage.onChanged.addListener((changes, scope) => {
    if (scope === 'session' && changes.captureState?.newValue?.phase === 'done') report(reload());
});
report(reload());

const batchRequest = async message => {
    const response = await chrome.runtime.sendMessage(message);
    if (response?.error) throw new Error(response.error);
    return response;
};

async function renderBatch() {
    const plan = (await chrome.storage.local.get(BATCH_KEY))[BATCH_KEY];
    const state = (await batchRequest({op: 'status'})).state;
    const running = state?.phase === 'running';
    if (plan || running) {
        el('batch-panel').open = true;
        const progress = (running ? state?.batch : null) || (plan && batchSummary(plan));
        const totals = progress ? `已查 ${progress.visited}/${progress.total} 个视频 · 读到评论 ${progress.read} 个 · 新切片 ${progress.added}/${progress.target} 条 · 待补扫 ${progress.deferred} 个` : '';
        el('batch-status').textContent = running ? `${totals} · ${state.message}` : `${totals}${plan?.message ? ' · '+plan.message : ''}`;
    }
    el('batch-start').disabled = running || !plan || plan.phase === 'done';
    el('batch-save').disabled = running;
    el('batch-stop').hidden = !running;
}

function batchAction(message) {
    return batchRequest(message).then(renderBatch).catch(error=> { el('batch-status').textContent = error.message; });
}

el('batch-import').addEventListener('click', () => el('batch-file').click());
el('batch-file').addEventListener('change', async () => {
    const file = el('batch-file').files[0];
    if (!file) return;
    if (file.size > 512000) {
        el('batch-status').textContent = '请使用只含 BV 号或链接的 TXT 文件';
        return;
    }
    el('batch-videos').value = await file.text();
    el('batch-file').value = '';
    await batchAction({op: 'saveBatch', videos: el('batch-videos').value});
});
el('batch-save').addEventListener('click', () => batchAction({op: 'saveBatch', videos: el('batch-videos').value}));
el('batch-start').addEventListener('click', () => batchAction({op: 'startBatch'}));
el('batch-stop').addEventListener('click', () => batchAction({op: 'stop'}));
chrome.storage.onChanged.addListener((changes, scope) => {
    if ((scope === 'local' && changes[BATCH_KEY]) || (scope === 'session' && changes.captureState)) report(renderBatch());
});
report(renderBatch());
