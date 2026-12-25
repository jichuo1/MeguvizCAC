import { createHash, randomUUID } from 'node:crypto';
import { open, readFile, rename, rm, stat } from 'node:fs/promises';
import { basename, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { setTimeout as delay } from 'node:timers/promises';

export const LABELS = {ai: '是 AI', human: '不是 AI', uncertain: '不确定'};
const TEXT_KEYS = ['text', 'review_text', 'content', 'message', 'comment'];
const CONTAINERS = ['rows', 'comments', 'records', 'items', 'samples', 'data'];
export const isObject = value => value !== null && typeof value === 'object' && !Array.isArray(value);

export function commentOf(record) {
    for (const key of TEXT_KEYS) {
        const value = record[key];
        if (typeof value === 'string' && value.trim()) return {key, text: value};
        if (isObject(value) && typeof value.message === 'string' && value.message.trim()) {
            return {key, text: value.message, nested: 'message'};
        }
    }
    return {key: null, text: ''};
}

export function parseImport(input) {
    const clean = input.replace(/^\uFEFF/, '').trim();
    if (!clean) throw new Error('导入文件为空');
    let parsed;
    try { parsed = JSON.parse(clean); }
    catch {
        parsed = clean.split(/\r?\n/).flatMap((line, i) => {
            if (!line.trim()) return [];
            try { return [JSON.parse(line)]; }
            catch { throw new Error('JSON 或 JSONL 格式无效。若为 JSONL，请检查第 ' + (i + 1) + ' 行。'); }
        });
    }
    const rows = [];
    function append(value, context = [], depth = 0) {
        if (depth > 40) throw new Error('评论队列嵌套过深');
        if (Array.isArray(value)) {
            for (const row of value) append(row, context, depth + 1);
        } else if (typeof value === 'string' && value.trim()) {
            rows.push({record: {text: value}, context});
        } else if (isObject(value)) {
            const body = commentOf(value);
            const key = body.key ? null : CONTAINERS.find(name => Array.isArray(value[name]) ||
                (name === 'data' && isObject(value[name])));
            if (key) {
                const fields = Object.fromEntries(Object.entries(value).filter(([name]) => name !== key));
                append(value[key], Object.keys(fields).length ? [...context, fields] : context, depth + 1);
            } else if (body.key) rows.push({record: value, context});
            else throw new Error('第 ' + (rows.length + 1) + ' 条缺少可识别的评论正文');
        } else throw new Error('第 ' + (rows.length + 1) + ' 条须为评论对象或非空文本');
    }
    append(parsed);
    if (!rows.length) throw new Error('导入文件没有可打标的评论');
    return rows;
}

const hash = value => createHash('sha256').update(value).digest('hex');
const packed = value => JSON.stringify(value);
const labelValue = label => label === 'uncertain' ? null : Number(label === 'ai');
const scalar = value => typeof value === 'string' ? value.trim() : Number.isSafeInteger(value) ? String(value) : '';
const distinct = values => [...new Map(values.map(value => [packed(value), value])).values()];

function identity(row) {
    const {record, context} = row;
    const scope = [record, ...context.toReversed()].map(part => scalar(part.video_id ?? part.bvid)).find(Boolean) ?? '';
    const reference = scalar(record.comment_id ?? record.rpid ?? record.reply_id);
    const task = scalar(record.task_id);
    const text = commentOf(record).text.normalize('NFKC').replace(/\s+/gu, ' ').trim();
    return [
        ...(reference ? [['comment', scope, reference]] : []),
        ...(task ? [['task', task]] : []),
        ['text', scope, text],
    ].map(key => hash(packed(key)));
}

function mergedFields(previous, incoming, conflicts, prefix = []) {
    const fields = new Map(Object.entries(previous));
    for (const [key, value] of Object.entries(incoming)) {
        const before = fields.get(key);
        if (before === undefined || before === null || before === '') fields.set(key, value);
        else if (value === null || value === '' || packed(before) === packed(value)) continue;
        else if (isObject(before) && isObject(value) && prefix.length < 25) {
            fields.set(key, mergedFields(before, value, conflicts, [...prefix, key]));
        } else if (Array.isArray(before) && Array.isArray(value)) fields.set(key, distinct([...before, ...value]));
        else conflicts.push({field: [...prefix, key].join('.'), value});
    }
    return Object.fromEntries(fields);
}

function embeddedReview(record) {
    if (record.annotation_source !== 'manual_binary' ||
            !['human_reviewed', 'needs_review'].includes(record.annotation_status)) return null;
    const label = record.y_ai === 1 ? 'ai' : record.y_ai === 0 ? 'human' :
        record.y_ai === null && record.annotation_status === 'needs_review' ? 'uncertain' : null;
    if (!label || (record.label && record.label !== label)) return null;
    return {label, labelled_at: typeof record.labelled_at === 'string' ? record.labelled_at : null};
}

export function pathKey(path) {
    const absolute = resolve(path);
    return process.platform === 'win32' ? absolute.toLowerCase() : absolute;
}

export async function importBatch(project, files) {
    const summary = {added: 0, merged: 0, unchanged: 0, conflicts: 0, issues: []};
    for (const file of files) {
        try {
            const result = await project.importFile(file);
            summary.added += result.added;
            summary.merged += result.merged;
            summary.unchanged += Number(result.unchanged);
            summary.conflicts += result.conflicts;
        } catch (error) {
            summary.issues.push({file: basename(file), error: error.code === 'ENOENT' ? '找不到文件' : error.message});
            if (error.code === 'ERR_SQLITE_ERROR' || error.code === 'EIO') continue;
        }
        project.finishImport.run(resolve(file));
    }
    return summary;
}

async function legacyReviews(db, state, sourcePath, digest) {
    const sidecar = sourcePath + '.labels.sqlite3';
    const sameDatabase = pathKey(sidecar) === pathKey(state);
    try { if (!sameDatabase && !(await stat(sidecar)).isFile()) return null; }
    catch (error) { if (error.code === 'ENOENT') return null; throw error; }
    const legacy = sameDatabase ? db : new DatabaseSync(sidecar, {readOnly: true});
    try {
        const exists = table => legacy.prepare("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?").get(table);
        if (!exists('annotations')) return null;
        const reviews = legacy.prepare('SELECT row_index,label,labelled_at FROM annotations WHERE source=?').all(digest);
        const cursor = exists('label_session')
            ? legacy.prepare('SELECT row_index FROM label_session WHERE source=?').get(digest)?.row_index : undefined;
        return {reviews: new Map(reviews.map(row => [row.row_index, row])), cursor};
    } finally { if (!sameDatabase) legacy.close(); }
}

export class ReviewProject {
    constructor(db, state) {
        this.db = db;
        this.state = state;
        db.exec([
            'PRAGMA busy_timeout=3000; PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;',
            'CREATE TABLE IF NOT EXISTS review_items (id INTEGER PRIMARY KEY, payload TEXT NOT NULL,',
            "  label TEXT CHECK(label IN ('ai','human','uncertain')), labelled_at TEXT);",
            'CREATE TABLE IF NOT EXISTS review_keys (key TEXT PRIMARY KEY, item INTEGER NOT NULL REFERENCES review_items(id));',
            'CREATE TABLE IF NOT EXISTS review_inputs (digest TEXT NOT NULL, path TEXT NOT NULL, PRIMARY KEY(digest, path));',
            'CREATE TABLE IF NOT EXISTS review_pending_inputs (path TEXT PRIMARY KEY);',
            'CREATE TABLE IF NOT EXISTS review_cursor (slot INTEGER PRIMARY KEY CHECK(slot=1), item INTEGER NOT NULL);',
            'CREATE TABLE IF NOT EXISTS review_history (id INTEGER PRIMARY KEY, item INTEGER NOT NULL, label TEXT, labelled_at TEXT);',
        ].join('\n'));
        this.knownInput = db.prepare('SELECT 1 FROM review_inputs WHERE digest=? LIMIT 1');
        this.addInput = db.prepare('INSERT OR IGNORE INTO review_inputs VALUES (?,?)');
        this.inputPaths = db.prepare('SELECT DISTINCT path FROM review_inputs');
        this.addPending = db.prepare('INSERT OR IGNORE INTO review_pending_inputs VALUES(?)');
        this.finishImport = db.prepare('DELETE FROM review_pending_inputs WHERE path=?');
        this.readKey = db.prepare('SELECT item FROM review_keys WHERE key=?');
        this.addKey = db.prepare('INSERT OR IGNORE INTO review_keys VALUES (?,?)');
        this.readItem = db.prepare('SELECT * FROM review_items WHERE id=?');
        this.addItem = db.prepare('INSERT INTO review_items(payload,label,labelled_at) VALUES (?,?,?)');
        this.update = db.prepare('UPDATE review_items SET payload=?,label=?,labelled_at=? WHERE id=?');
        this.updateLabel = db.prepare('UPDATE review_items SET label=?,labelled_at=? WHERE id=?');
        this.setCursorRow = db.prepare('INSERT OR REPLACE INTO review_cursor VALUES(1,?)');
        this.readCursor = db.prepare('SELECT item FROM review_cursor WHERE slot=1');
        this.lastChange = db.prepare('SELECT * FROM review_history ORDER BY id DESC LIMIT 1');
        this.addChange = db.prepare('INSERT INTO review_history(item,label,labelled_at) VALUES(?,?,?)');
        this.removeChange = db.prepare('DELETE FROM review_history WHERE id=?');
    }

    queueImports(files) {
        if (files.length) this.transaction(() => {
            for (const file of files) this.addPending.run(resolve(file));
        });
        return this.db.prepare('SELECT path FROM review_pending_inputs ORDER BY rowid').all().map(row => row.path);
    }

    transaction(work) {
        this.db.exec('BEGIN IMMEDIATE');
        try {
            const result = work();
            this.db.exec('COMMIT');
            return result;
        } catch (error) {
            this.db.exec('ROLLBACK');
            throw error;
        }
    }

    async importFile(path) {
        const source = resolve(path);
        if (pathKey(source) === pathKey(this.state)) throw new Error('打标数据库不能作为导入文件');
        const bytes = await readFile(source);
        const digest = hash(bytes);
        if (this.knownInput.get(digest)) {
            this.addInput.run(digest, source);
            return {added: 0, merged: 0, unchanged: true, conflicts: 0};
        }
        const rows = parseImport(bytes.toString('utf8'));
        const legacy = await legacyReviews(this.db, this.state, source, digest);
        const result = {added: 0, merged: 0, unchanged: false, conflicts: 0};
        let resumeAt;
        const batchSize = 250;
        for (let start = 0; start < rows.length; start += batchSize) {
            this.transaction(() => {
                for (let index = start; index < Math.min(rows.length, start + batchSize); index++) {
                    const row = rows[index];
                    const keys = identity(row);
                    let item = keys.map(key => this.readKey.get(key)?.item).find(Boolean);
                    const prior = legacy?.reviews.get(index) ?? embeddedReview(row.record);
                    const vote = prior && Object.hasOwn(LABELS, prior.label) ? prior : null;
                    if (item) {
                        const previous = this.readItem.get(item);
                        const stored = JSON.parse(previous.payload);
                        const changes = [];
                        const record = mergedFields(stored.record, row.record, changes);
                        const payload = {record, context: distinct([...stored.context, ...row.context]),
                            variants: distinct([...(stored.variants ?? []), ...changes])};
                        if (previous.label && vote && previous.label !== vote.label) result.conflicts++;
                        const label = previous.label ?? vote?.label ?? null;
                        const at = previous.label ? previous.labelled_at : vote?.labelled_at ?? null;
                        this.update.run(packed(payload), label, at, item);
                        result.merged++;
                    } else {
                        item = this.addItem.run(packed(row), vote?.label ?? null, vote?.labelled_at ?? null).lastInsertRowid;
                        result.added++;
                    }
                    for (const key of keys) this.addKey.run(key, item);
                    if (index === legacy?.cursor) resumeAt = item;
                }
            });
            if (start + batchSize < rows.length) await delay(1);
        }
        this.transaction(() => {
            this.addInput.run(digest, source);
            if (resumeAt && !this.cursor()) this.setCursor(resumeAt);
        });
        return result;
    }

    queue() {
        return this.db.prepare('SELECT id,label,labelled_at FROM review_items ORDER BY id').all();
    }

    row(id) {
        return JSON.parse(this.readItem.get(id).payload);
    }

    cursor() { return this.readCursor.get()?.item; }
    setCursor(id) { if (id) this.setCursorRow.run(id); }

    judge(id, label, nextId) {
        return this.transaction(() => {
            const previous = this.readItem.get(id);
            const at = new Date().toISOString();
            this.addChange.run(id, previous.label, previous.labelled_at);
            this.updateLabel.run(label, at, id);
            this.setCursor(nextId ?? id);
            return {id, label, labelled_at: at};
        });
    }

    undo() {
        return this.transaction(() => {
            const old = this.lastChange.get();
            if (!old) return null;
            this.updateLabel.run(old.label, old.labelled_at, old.item);
            this.setCursor(old.item);
            this.removeChange.run(old.id);
            return {id: old.item, label: old.label, labelled_at: old.labelled_at};
        });
    }

    async export(destination, format) {
        const reserved = [this.state, this.state + '.session.sqlite3',
            ...this.inputPaths.all().map(row => row.path)].map(pathKey);
        if (reserved.includes(pathKey(destination))) throw new Error('导出路径与导入文件或项目数据库相同');
        const temp = destination + '.' + randomUUID() + '.tmp';
        const handle = await open(temp, 'wx', 0o600);
        let count = 0;
        try {
            let buffer = format === 'json' ? '[\n' : format === 'txt' ? '标签\ty_ai\t评论\n' : '';
            for (const {payload, label, labelled_at} of this.db.prepare(
                'SELECT payload,label,labelled_at FROM review_items WHERE label IS NOT NULL ORDER BY id').iterate()) {
                const {record, context, variants} = JSON.parse(payload);
                const text = commentOf(record).text;
                const y = labelValue(label);
                const result = {
                    ...record, text, label, y_ai: y, annotation_source: 'manual_binary',
                    annotation_status: label === 'uncertain' ? 'needs_review' : 'human_reviewed', labelled_at,
                };
                if (context.length) result.import_context = Object.hasOwn(record, 'import_context')
                    ? {record: record.import_context, wrappers: context} : context;
                if (variants?.length) result.import_variants = Object.hasOwn(record, 'import_variants')
                    ? distinct([].concat(record.import_variants, variants)) : variants;
                if (format === 'txt') {
                    buffer += LABELS[label] + '\t' + (y ?? '') + '\t' +
                        text.replace(/\\/g, '\\\\').replace(/\r\n?|\n/g, '\\n').replace(/\t/g, '\\t')
                            .replace(/[\u0000-\u001f\u007f-\u009f]/g,
                                char => '\\u' + char.charCodeAt(0).toString(16).padStart(4, '0')) + '\n';
                } else if (format === 'json') buffer += (count ? ',\n' : '') + '  ' + packed(result);
                else buffer += packed(result) + '\n';
                count++;
                if (buffer.length >= 65536) {
                    await handle.writeFile(buffer);
                    buffer = '';
                }
            }
            if (format === 'json') buffer += (count ? '\n' : '') + ']\n';
            if (buffer) await handle.writeFile(buffer);
            await handle.sync();
            await handle.close();
            await rename(temp, destination);
            return count;
        } finally {
            await handle.close().catch(() => {});
            await rm(temp, {force: true});
        }
    }
}
