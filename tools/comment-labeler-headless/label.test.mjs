import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import { nicknamePattern, parsePathList, rowPanels } from './label.mjs';
import { importBatch, parseImport, ReviewProject } from './review-project.mjs';

test('imports arrays, JSONL and nested collection journals with full metadata and context', () => {
    const rows = parseImport('\ufeff' + [
        JSON.stringify({bvid: 'BV0000000000', rows: [{text: '鲸鱼说过', meta_signals: {cron_00_04: true},
            author: {name: '鲸鱼', custom: {keep: '附加字段'}}}]}),
        JSON.stringify({data: {comments: [{content: {message: '第二条', extra: 3}}]}}),
    ].join('\n'));
    assert.equal(rows.length, 2);
    const panels = rowPanels(rows[0]);
    assert.equal(panels.body, '鲸鱼说过');
    assert.match(panels.metadata, /整点 00–04 分 {2}是/);
    assert.match(panels.metadata, /附加字段/);
    assert.match(panels.metadata, /BV0000000000/);
    assert.match(rowPanels(rows[1]).metadata, /"extra": 3/);
    assert.equal(parseImport('["一", "二"]').length, 2);
    assert.throws(() => parseImport('{"comments":[{"no_text":true}]}'), /缺少.*正文/);
});

test('recognizes nested aliases and mentions without treating nickname punctuation as syntax', () => {
    const [row] = parseImport(JSON.stringify({text: '和@外部用户 交流，有测试(A+)和@鲸鱼聊天，也有[提及用户]',
        authorName: '测试(A+)', member: {uname: '鲸鱼'}, source: {name: '普通标题'}}));
    const regex = nicknamePattern(row);
    assert.deepEqual([...row.record.text.matchAll(regex)].map(match => match[0]), [
        '@外部用户', '测试(A+)', '@鲸鱼', '[提及用户]',
    ]);
    assert.equal('普通标题'.match(regex), null);
});

test('saved decisions, cursor and uncertain export survive restart and preserve source fields', async t => {
    const dir = await mkdtemp(join(tmpdir(), 'meguviz-label-test-'));
    t.after(() => rm(dir, {recursive: true, force: true}));
    const database = join(dir, 'reviews.sqlite3');
    const input = join(dir, 'input.json');
    await writeFile(input, '[{"comment":"甲","score":77},{"text":"乙"},{"text":"丙"},{"text":"丁"}]');
    let db = new DatabaseSync(database);
    let project = new ReviewProject(db, database);
    await project.importFile(input);
    project.judge(1, 'ai', 2);
    project.judge(2, 'human', 3);
    project.judge(3, 'uncertain', 4);
    project.judge(4, 'human');
    db.close();
    db = new DatabaseSync(database);
    try {
        project = new ReviewProject(db, database);
        assert.equal(project.cursor(), 4);
        assert.equal(project.undo().label, null);
        assert.equal(project.queue().find(item => item.id === 4).label, null);
        assert.equal(project.cursor(), 4);
        const json = join(dir, 'labelled.json');
        const jsonl = join(dir, 'labelled.jsonl');
        const txt = join(dir, 'labelled.txt');
        assert.equal(await project.export(json, 'json'), 3);
        assert.equal(await project.export(jsonl, 'jsonl'), 3);
        assert.equal(await project.export(txt, 'txt'), 3);
        const result = JSON.parse(await readFile(json, 'utf8'));
        assert.deepEqual(result, (await readFile(jsonl, 'utf8')).trim().split('\n').map(JSON.parse));
        assert.deepEqual(result.map(row => row.y_ai), [1, 0, null]);
        assert.deepEqual(result.map(row => row.annotation_status), ['human_reviewed', 'human_reviewed', 'needs_review']);
        assert.equal(result[0].score, 77);
        assert.equal(result[0].text, '甲');
        assert.match(await readFile(txt, 'utf8'), /是 AI\t1\t甲\n不是 AI\t0\t乙\n不确定\t\t丙\n/);
        await assert.rejects(project.export(input, 'json'), /路径.*相同/);
    } finally { db.close(); }
});

test('merges multiple files and new source revisions while preserving prior manual judgments', async t => {
    const dir = await mkdtemp(join(tmpdir(), 'meguviz-label-merge-'));
    const chart = join(dir, 'one file.json');
    const update = join(dir, 'two files.jsonl');
    const missing = join(dir, 'missing.json');
    assert.deepEqual(parsePathList('"' + chart + '" "' + update + '"'), [chart, update]);
    assert.deepEqual(parsePathList(chart + ' | "' + update + '"'), [chart, update]);
    const state = join(dir, 'reviews.sqlite3');
    const db = new DatabaseSync(state);
    t.after(async () => {
        db.close();
        await rm(dir, {recursive: true, force: true});
    });
    const project = new ReviewProject(db, state);
    await writeFile(chart, JSON.stringify([{video_id: 'BV1', text: 'Ａ   评价', meta_signals: {night: true}}]));
    await writeFile(update, JSON.stringify({video_id: 'BV1', text: 'A 评价', author_name: '小鲸鱼',
        meta_signals: {night: false, cron_00_04: true}, annotation_source: 'manual_binary', annotation_status: 'human_reviewed',
        label: 'human', y_ai: 0}));
    assert.equal((await project.importFile(chart)).added, 1);
    project.judge(1, 'ai', 1);
    const imported = await importBatch(project, [missing, update, chart]);
    assert.deepEqual([imported.added, imported.merged, imported.unchanged, imported.conflicts, imported.issues.length],
        [0, 1, 1, 1, 1]);
    const merged = project.row(1);
    assert.equal(merged.record.author_name, '小鲸鱼');
    assert.deepEqual(merged.record.meta_signals, {night: true, cron_00_04: true});
    assert.ok(merged.variants.some(entry => entry.field === 'meta_signals.night' && entry.value === false));
    assert.equal(project.queue()[0].label, 'ai');
    await writeFile(chart, JSON.stringify([{video_id: 'BV1', text: 'Ａ 评价'}, {video_id: 'BV2', text: 'A 评价'}]));
    assert.equal((await project.importFile(chart)).added, 1);
    assert.equal(project.queue().length, 2);
    assert.equal((await project.importFile(chart)).unchanged, true);
});

test('a forced process exit retains the last committed judgment and next cursor', {timeout: 12000}, async t => {
    const dir = await mkdtemp(join(tmpdir(), 'meguviz-label-interrupt-'));
    t.after(() => rm(dir, {recursive: true, force: true}));
    const input = join(dir, 'input.json');
    const pending = join(dir, 'pending.json');
    const state = join(dir, 'project.sqlite3');
    await writeFile(input, '[{"text":"已存"},{"text":"未标"}]');
    await writeFile(pending, '[{"text":"未标"},{"text":"待导入"}]');
    const module = new URL('./review-project.mjs', import.meta.url).href;
    const script = [
        'import {DatabaseSync} from "node:sqlite";',
        'import {ReviewProject} from ' + JSON.stringify(module) + ';',
        'const [state,input,pending] = process.argv.slice(1);',
        'const p = new ReviewProject(new DatabaseSync(state),state);',
        'await p.importFile(input); p.judge(1,"ai",2); p.queueImports([pending]);',
        'process.stdout.write("committed\\n"); process.stdin.resume();',
    ].join('\n');
    const child = spawn(process.execPath, ['--input-type=module', '-e', script, state, input, pending],
        {stdio: ['pipe', 'pipe', 'pipe']});
    const exited = once(child, 'exit');
    try {
        const reached = await Promise.race([once(child.stdout, 'data').then(([data]) => data.toString()), exited]);
        assert.equal(reached, 'committed\n');
    } finally {
        child.kill('SIGKILL');
        await exited;
    }
    const db = new DatabaseSync(state);
    try {
        const project = new ReviewProject(db, state);
        assert.deepEqual(project.queue().map(row => row.label), ['ai', null]);
        assert.equal(project.cursor(), 2);
        assert.deepEqual(project.queueImports([]), [pending]);
        const imported = await importBatch(project, project.queueImports([]));
        assert.equal(imported.added, 1);
        assert.equal(imported.merged, 1);
        assert.deepEqual(project.queueImports([]), []);
    } finally { db.close(); }
});

test('imports reviewed rows and cursor from a v1.3 sidecar under their exact source hash', async t => {
    const dir = await mkdtemp(join(tmpdir(), 'meguviz-label-legacy-'));
    t.after(() => rm(dir, {recursive: true, force: true}));
    const input = join(dir, 'input.json');
    const payload = '[{"text":"之前已打标"},{"text":"继续打标"}]';
    await writeFile(input, payload);
    const source = createHash('sha256').update(payload).digest('hex');
    const old = new DatabaseSync(input + '.labels.sqlite3');
    old.exec('CREATE TABLE annotations(source TEXT,row_index INTEGER,label TEXT,labelled_at TEXT);' +
        'CREATE TABLE label_session(source TEXT,row_index INTEGER);');
    old.prepare('INSERT INTO annotations VALUES(?,?,?,?)').run(source, 0, 'uncertain', '2026-12-02T00:00:00Z');
    old.prepare('INSERT INTO label_session VALUES(?,?)').run(source, 1);
    old.close();
    const state = join(dir, 'new-project.sqlite3');
    const db = new DatabaseSync(state);
    try {
        const project = new ReviewProject(db, state);
        await project.importFile(input);
        assert.equal(project.queue()[0].label, 'uncertain');
        assert.equal(project.cursor(), 2);
        assert.equal(project.row(2).record.text, '继续打标');
    } finally { db.close(); }
});
