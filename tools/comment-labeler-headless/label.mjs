#!/usr/bin/env node
import { basename, extname, resolve } from 'node:path';
import { emitKeypressEvents } from 'node:readline';
import { createInterface as prompt } from 'node:readline/promises';
import { DatabaseSync } from 'node:sqlite';
import { pathToFileURL } from 'node:url';
import { parseArgs, stripVTControlCharacters } from 'node:util';
import { Worker } from 'node:worker_threads';

import { LABELS, ReviewProject, commentOf, importBatch, isObject, pathKey } from './review-project.mjs';
const SIGNALS = {
    cron_01_02: '整点 01–02 分', cron_00_04: '整点 00–04 分',
    cron_30_34: '半点 30–34 分', cron_qtr15: '每 15 分钟',
    pub_to_post_lag_sec: '投稿至发评间隔（秒）', is_night_cst: '北京时间深夜',
    is_top_level: '主楼评论', thread_loaded_reply_zero: '已加载回复为零',
    title_lcs_len: '标题最长连续重合字数', same_video_max_3gram_jaccard: '同视频 3-gram 最大相似度',
    cross_video_template_dup_cnt: '同模板的其他视频数',
};
const safe = value => stripVTControlCharacters(String(value)).replace(
    /[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069]/g, '').replace(/\t/g, '  ');
const segmenter = new Intl.Segmenter('zh', {granularity: 'grapheme'});
const widthOf = char => /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}\p{Extended_Pictographic}\uff01-\uff60\uffe0-\uffe6\u3000-\u303f]/u.test(char) ? 2 : 1;
const width = text => [...segmenter.segment(text)].reduce((count, part) => count + widthOf(part.segment), 0);
const pad = (text, columns) => text + ' '.repeat(Math.max(0, columns - width(text)));

function wrap(value, columns) {
    const lines = [];
    for (const line of safe(value).split('\n')) {
        let text = '';
        let size = 0;
        for (const {segment} of segmenter.segment(line)) {
            const next = widthOf(segment);
            if (size + next > columns && text) {
                lines.push(text);
                text = '';
                size = 0;
            }
            text += segment;
            size += next;
        }
        lines.push(text);
    }
    return lines;
}

const pretty = value => typeof value === 'string' ? value :
    typeof value === 'boolean' ? (value ? '是' : '否') : JSON.stringify(value, null, 2);

export function nicknamePattern(row) {
    const names = new Set();
    const alias = /^(?:u_?name|user_?name|author_?name|member_?name|nick(?:_?name)?|display_?name|昵称|用户名)$/i;
    const isAlias = (key, parent) => alias.test(key) ||
        (/^(?:name|用户名)$/i.test(key) && /^(?:user|author|member|account|profile)$/i.test(parent));
    function addName(value) {
        const name = safe(value).trim();
        if (name && name.length <= 100 && !name.includes('\n')) names.add(name);
    }
    function visit(value, parent = '') {
        if (Array.isArray(value)) {
            for (const child of value) visit(child, parent);
        } else if (isObject(value)) {
            for (const [key, child] of Object.entries(value)) {
                if (typeof child === 'string' && isAlias(key, parent)) addName(child);
                else if (isObject(child) || Array.isArray(child)) visit(child, key);
            }
        }
    }
    visit(row.record);
    visit(row.context);
    for (const {field, value} of row.variants ?? []) {
        const keys = field.split('.');
        if (typeof value === 'string' && isAlias(keys.at(-1), keys.at(-2))) addName(value);
    }
    const namesEscaped = [...names].sort((a, b) => b.length - a.length)
        .map(name => name.replace(/[\\^$.*+?()[\]{}|]/g, '\\$&'));
    const known = namesEscaped.length ? ['(?:[@＠])?(?:' + namesEscaped.join('|') + ')'] : [];
    return new RegExp([...known,
        String.raw`(?<![A-Za-z0-9._%+-])[@＠][^\s@＠，。！？、；：,!?;:()（）「」\[\]【】<>]{1,48}(?=\s|$)`,
        String.raw`\[提及用户\]`].join('|'), 'giu');
}

export function rowPanels(row) {
    const body = commentOf(row.record);
    const groups = [];
    const {meta_signals: signals, matched_by: matches, ...fields} = row.record;
    if (matches !== undefined) groups.push('匹配线索\n' +
        (Array.isArray(matches) && matches.every(item => typeof item === 'string') ? matches.join('  ·  ') : pretty(matches)));
    if (signals !== undefined) groups.push('采集信号\n' + (isObject(signals)
        ? Object.entries(signals).map(([key, value]) => (SIGNALS[key] ?? key) + '  ' + pretty(value)).join('\n')
        : pretty(signals)));
    if (body.nested) {
        fields[body.key] = Object.fromEntries(Object.entries(fields[body.key]).filter(([key]) => key !== body.nested));
        if (!Object.keys(fields[body.key]).length) delete fields[body.key];
    } else if (body.key) delete fields[body.key];
    if (Object.keys(fields).length) groups.push('原始字段\n' +
        Object.entries(fields).map(([key, value]) => key + '  ' + pretty(value)).join('\n'));
    if (row.context.length) groups.push('批次上下文\n' + pretty(row.context));
    if (row.variants?.length) groups.push('重复记录的字段差异\n' + pretty(row.variants));
    return {body: body.text, metadata: groups.join('\n\n') || '这条评论没有附带元数据。'};
}

export function parsePathList(input) {
    const value = input.trim();
    if (!value) return [];
    const quoted = /"([^"]+)"|'([^']+)'/g;
    const groups = [...value.matchAll(quoted)];
    if (groups.length && /^[\s|]*$/.test(value.replace(quoted, ''))) {
        return groups.map(group => group[1] ?? group[2]);
    }
    return value.split('|').map(part => part.trim().replace(/^(['"])(.*)\1$/, '$2')).filter(Boolean);
}

function backgroundImport(state, files) {
    return new Promise((resolve, reject) => {
        const worker = new Worker(new URL('./review-import-worker.mjs', import.meta.url), {workerData: {state, files}});
        let result;
        worker.once('message', message => { result = message; });
        worker.once('error', reject);
        worker.once('exit', code => {
            if (code === 0 && result) resolve(result);
            else reject(new Error('后台导入意外退出，已提交的记录可以续用'));
        });
    });
}

function importStatus(result) {
    const counts = '新增 ' + result.added + '  合并 ' + result.merged + '  跳过 ' + result.unchanged;
    const conflicts = result.conflicts ? '  标签冲突 ' + result.conflicts + '（保留项目内标签）' : '';
    const failure = result.issues.length ? '\n' + result.issues.length + ' 个文件导入失败 · ' +
        result.issues[0].file + ' · ' + result.issues[0].error : '';
    return '导入完成 · ' + counts + conflicts + failure;
}

function terminal(project, destination, defaultFormat, initialMessage) {
    const input = process.stdin;
    const output = process.stdout;
    let ids;
    let labels;
    let counts;
    function reload() {
        const queue = project.queue();
        ids = queue.map(row => row.id);
        labels = new Map(queue.filter(row => row.label !== null).map(row => [row.id, row]));
        counts = {ai: 0, human: 0, uncertain: 0};
        for (const {label} of labels.values()) counts[label]++;
    }
    reload();
    const firstPending = (begin, except) => {
        for (let offset = 0; offset < ids.length; offset++) {
            const index = (begin + offset) % ids.length;
            const id = ids[index];
            if (id !== except && !labels.has(id)) return index;
        }
        return null;
    };
    const saved = ids.indexOf(project.cursor());
    let current = saved >= 0 ? saved : firstPending(0) ?? 0;
    let focus = 0;
    let offsets = [0, 0];
    let extents = [0, 0];
    let viewport = 1;
    let message = initialMessage;
    let busy = false;
    let ended = false;
    let exporting = false;
    let preferredFormat = defaultFormat;
    let importTask;
    let cancelPrompt;
    let quitRequested = false;
    const oldRaw = Boolean(input.isRaw);
    const screen = '\x1b[?1049h\x1b[?25l';
    const restore = '\x1b[?25h\x1b[?1049l';
    let cached;

    function draw() {
        const columns = Math.max(12, (output.columns ?? 80) - 1);
        const height = Math.max(8, output.rows ?? 24);
        const wide = columns >= 99;
        const left = wide ? Math.floor(columns * 0.55) : columns;
        const right = wide ? columns - left - 3 : columns;
        const label = labels.get(ids[current])?.label;
        const status = ids.length ? '第 ' + (current + 1) + ' / ' + ids.length + ' 条  ·  ' + (LABELS[label] ?? '待打标')
            : '空队列 · 按 I 导入';
        const count = '已标 ' + labels.size + '/' + ids.length +
            '  ·  AI ' + counts.ai + '  真人 ' + counts.human + '  不确定 ' + counts.uncertain;
        const footer = [...wrap('1 是 AI   2 不是 AI   3 不确定   ←→ 换条   N 下一条待标', columns),
            ...wrap('I 导入  U 撤销  E 导出  Q 退出  Tab 切栏  ↑↓ 滚动  PgUp/PgDn 翻页', columns)];
        const header = [...wrap('Meguviz  评论打标  ·  ' + status, columns), ...wrap(count, columns)];
        const notice = exporting ? '导出格式 · J JSON   L JSONL   T TXT   Esc 返回'
            : message || (importTask ? '正在导入，可以继续打标' : '');
        const notices = wrap(notice, columns).slice(0, 2);
        viewport = Math.max(1, height - header.length - footer.length - 3 - notices.length);
        if (cached?.index !== current || cached?.columns !== columns) {
            const row = ids.length ? project.row(ids[current]) : null;
            const panels = row ? rowPanels(row) : {body: '按 I 选择一个或多个 JSON／JSONL 文件。', metadata: '导入后显示。'};
            cached = {index: current, columns, panels: [wrap(panels.body, left), wrap(panels.metadata, right)],
                nicknames: row ? nicknamePattern(row) : null};
        }
        const panels = cached.panels;
        const highlight = text => process.env.NO_COLOR || !cached.nicknames ? text :
            text.replace(cached.nicknames, match => '\x1b[1;96m' + match + '\x1b[22;39m');
        extents = panels.map(lines => Math.max(0, lines.length - viewport));
        offsets = offsets.map((offset, i) => Math.min(offset, extents[i]));
        const heading = (name, i) => (focus === i ? '› ' : '  ') + name + '  ' +
            (offsets[i] + 1) + '–' + Math.min(offsets[i] + viewport, panels[i].length) + '/' + panels[i].length;
        const pane = wide ? [pad(heading('评论正文', 0), left) + ' │ ' + heading('全部元数据', 1),
            ...Array.from({length: viewport}, (_, row) =>
                highlight(pad(panels[0][offsets[0] + row] ?? '', left)) + ' │ ' +
                highlight(panels[1][offsets[1] + row] ?? ''))] :
            [heading(focus === 0 ? '评论正文 · Tab 查看元数据' : '全部元数据 · Tab 返回正文', focus),
                ...Array.from({length: viewport}, (_, row) => highlight(panels[focus][offsets[focus] + row] ?? ''))];
        const bold = text => '\x1b[1m' + text + '\x1b[22m';
        const rule = '\x1b[2m' + '─'.repeat(columns) + '\x1b[22m';
        const frame = [bold(header[0]), ...header.slice(1), rule, bold(pane[0]), ...pane.slice(1), rule,
            ...notices.map(bold), ...footer];
        output.write('\x1b[H\x1b[2J' + frame.slice(0, height).join('\r\n'));
    }

    function move(index, remember = true) {
        const target = Math.min(Math.max(0, ids.length - 1), Math.max(0, index));
        if (remember) project.setCursor(ids[target]);
        current = target;
        offsets = [0, 0];
        focus = 0;
    }
    function applyReview(next) {
        const previous = labels.get(next.id);
        if (previous) counts[previous.label]--;
        if (next.label) {
            counts[next.label]++;
            labels.set(next.id, next);
        } else labels.delete(next.id);
    }
    function cleanUp() {
        ended = true;
        input.off('keypress', onKey);
        output.off('resize', draw);
        process.off('SIGTERM', terminate);
        process.off('SIGINT', terminate);
        input.setRawMode(oldRaw);
        input.pause();
        output.write(restore);
    }
    let resolveDone;
    const done = new Promise(resolveDoneValue => { resolveDone = resolveDoneValue; });
    async function save(format, quit) {
        if (busy || ended) return;
        busy = true;
        try {
            await importTask;
            const path = destination(format);
            const count = await project.export(path, format);
            preferredFormat = format;
            message = '已导出 ' + count + ' 条 · ' + basename(path);
            if (quit) {
                cleanUp();
                output.write('已导出 ' + count + ' 条  ' + safe(path) + '\n');
                resolveDone();
            }
        } catch (error) {
            message = '导出失败 · ' + error.message + '\n标签已保存，可按 E 重试。';
            if (quit) {
                cleanUp();
                process.stderr.write(message + '\n');
                process.exitCode = 1;
                resolveDone();
            }
        } finally {
            busy = false;
            if (!ended && quitRequested) terminate();
            else if (!ended) draw();
        }
    }
    function terminate() {
        if (busy) {
            quitRequested = true;
            cancelPrompt?.();
            return;
        }
        quitRequested = false;
        void save(preferredFormat, true);
    }

    async function chooseImports() {
        if (importTask) {
            message = '当前导入正在运行，仍可继续打标。';
            draw();
            return;
        }
        busy = true;
        input.off('keypress', onKey);
        output.off('resize', draw);
        input.setRawMode(false);
        output.write('\x1b[H\x1b[2J\x1b[?25h');
        const reader = prompt({input, output});
        const abort = new AbortController();
        cancelPrompt = () => abort.abort();
        reader.on('SIGINT', cancelPrompt);
        reader.on('close', cancelPrompt);
        let files = [];
        try {
            files = parsePathList(await reader.question('粘贴文件路径，多个路径用 | 隔开或分别加引号。回车导入，Ctrl+C 返回。\n> ',
                {signal: abort.signal}));
        } catch (error) {
            if (error.name !== 'AbortError') message = '读取导入路径失败 · ' + error.message;
        } finally {
            reader.close();
            cancelPrompt = undefined;
            input.setRawMode(true);
            input.resume();
            input.on('keypress', onKey);
            output.on('resize', draw);
            output.write('\x1b[?25l');
            busy = false;
        }
        if (quitRequested) return terminate();
        if (!files.length) return draw();
        try { files = project.queueImports(files); }
        catch (error) {
            message = '无法保存导入队列 · ' + error.message;
            return draw();
        }
        message = '';
        importTask = backgroundImport(project.state, files).then(result => {
            const wasComplete = ids.length === labels.size;
            reload();
            cached = undefined;
            if (wasComplete) {
                const next = firstPending(current);
                if (next !== null) move(next);
            }
            message = importStatus(result);
        }).catch(error => {
            message = '导入结束，刷新队列失败 · ' + error.message;
        }).finally(() => {
            importTask = undefined;
            if (!busy && !ended) draw();
        });
        draw();
    }
    function onKey(char, key) {
        if (busy || ended) return;
        const name = key?.name ?? char;
        if (name === 'q' || (key?.ctrl && name === 'c')) return terminate();
        if (exporting) {
            if (name === 'escape' || name === 'e') {
                exporting = false;
                return draw();
            }
            const format = {j: 'json', l: 'jsonl', t: 'txt'}[name];
            if (format) {
                exporting = false;
                message = '正在导出 ' + format.toUpperCase();
                draw();
                return void save(format, false);
            }
            return;
        }
        if (name === 'e') {
            exporting = true;
            return draw();
        }
        if (name === 'i') return void chooseImports();
        const vote = {1: 'ai', 2: 'human', 3: 'uncertain'}[char];
        message = '';
        try {
            if (vote && ids.length) {
                const id = ids[current];
                const next = firstPending(current + 1, id);
                applyReview(project.judge(id, vote, next === null ? id : ids[next]));
                message = '已保存  ' + LABELS[vote] + (next === null ? '  ·  全部已标' : '');
                if (next !== null) move(next, false);
            } else if (name === 'u') {
                const result = project.undo();
                if (result) {
                    applyReview(result);
                    move(ids.indexOf(result.id), false);
                    message = '已撤销上一笔';
                } else message = '没有可撤销的打标';
            } else if (name === 'left' || name === 'right') move(current + (name === 'left' ? -1 : 1));
            else if (name === 'n') {
                const next = firstPending(current + 1);
                if (next !== null) move(next);
                else message = '全部评论已经打标';
            } else if (name === 'tab') focus = 1 - focus;
            else if (['up', 'down', 'pageup', 'pagedown', 'home', 'end'].includes(name)) {
                const step = name === 'up' ? -1 : name === 'down' ? 1 : name === 'pageup' ? -viewport : viewport;
                const next = name === 'home' ? 0 : name === 'end' ? extents[focus] : offsets[focus] + step;
                offsets[focus] = Math.min(extents[focus], Math.max(0, next));
            } else return;
        } catch { message = '保存失败，请检查打标数据库是否可写。'; }
        draw();
    }
    emitKeypressEvents(input);
    input.setRawMode(true);
    input.resume();
    input.on('keypress', onKey);
    output.on('resize', draw);
    process.on('SIGTERM', terminate);
    process.on('SIGINT', terminate);
    output.write(screen);
    draw();
    return done;
}

async function main() {
    const {values, positionals} = parseArgs({allowPositionals: true, options: {
        out: {type: 'string'}, state: {type: 'string'}, format: {type: 'string'},
        'export-only': {type: 'boolean'}, help: {type: 'boolean'},
    }});
    if (values.help) {
        console.log('node label.mjs [input.json ...] [--state reviews.sqlite3] [--out labelled.jsonl] ' +
            '[--format json|jsonl|txt] [--export-only]');
        return;
    }
    if (!values['export-only'] && (!process.stdin.isTTY || !process.stdout.isTTY)) {
        throw new Error('打标器需要运行在交互终端中。仅导出时可使用 --export-only。');
    }
    const files = positionals.map(file => resolve(file));
    if (process.platform !== 'win32') process.umask(0o077);
    const state = resolve(values.state ?? (files.length ? files[0] + '.labels.sqlite3' : 'reviews.sqlite3'));
    const lockPath = state + '.session.sqlite3';
    const inferred = values.out && extname(values.out).slice(1).toLowerCase();
    const formats = ['json', 'jsonl', 'txt'];
    const defaultFormat = values.format ?? (formats.includes(inferred) ? inferred : 'jsonl');
    if (!formats.includes(defaultFormat)) throw new Error('--format 须为 json、jsonl 或 txt');
    const stem = values.out ? resolve(values.out.slice(0, values.out.length - extname(values.out).length))
        : files.length && !values.state ? files[0] + '.labelled' : state.replace(/(?:\.labels)?\.(?:sqlite3?|db)$/i, '') + '.labelled';
    const destination = format => values.out && format === defaultFormat ? resolve(values.out) : stem + '.' + format;
    const defaultOut = destination(defaultFormat);
    const reserved = [state, lockPath, ...files].map(pathKey);
    if (files.some(file => [pathKey(state), pathKey(lockPath)].includes(pathKey(file))) ||
            reserved.includes(pathKey(defaultOut))) {
        throw new Error('导入文件、打标数据库及导出文件必须使用不同路径');
    }
    const lock = new DatabaseSync(lockPath);
    let db;
    try {
        try { lock.exec('BEGIN EXCLUSIVE'); }
        catch { throw new Error('此项目已在另一个打标器进程中打开'); }
        db = new DatabaseSync(state);
        const project = new ReviewProject(db, state);
        const pending = values['export-only'] && !files.length ? [] : project.queueImports(files);
        const imported = pending.length ? await importBatch(project, pending) : null;
        if (values['export-only']) {
            const exported = await project.export(defaultOut, defaultFormat);
            console.log(JSON.stringify({rows: project.queue().length, exported, format: defaultFormat, file: defaultOut,
                ...(imported ? {imported} : {})}));
            if (imported?.issues.length) process.exitCode = 2;
        } else {
            await terminal(project, destination, defaultFormat, imported ? importStatus(imported) : '');
        }
    } finally {
        db?.close();
        lock.close();
    }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    main().catch(error => {
        console.error(safe(error.message));
        process.exitCode = 1;
    });
}
