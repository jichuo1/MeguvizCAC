const DATABASE = 'meguviz-comment-labeler';
let connection;

function open() {
    connection ??= new Promise((resolve, reject) => {
        const request = indexedDB.open(DATABASE, 1);
        request.onupgradeneeded = () => {
            request.result.createObjectStore('records', {keyPath: 'id'});
            request.result.createObjectStore('pictures');
        };
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
    });
    return connection;
}

function done(tx) {
    return new Promise((resolve, reject) => {
        tx.oncomplete = resolve;
        tx.onabort = () => reject(tx.error || new Error('本地保存失败'));
        tx.onerror = () => reject(tx.error || new Error('本地保存失败'));
    });
}

function value(request) {
    return new Promise((resolve, reject) => {
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
    });
}

export async function addBatch(items, {refreshOlderPictures = false} = {}) {
    const db = await open();
    const tx = db.transaction(['records', 'pictures'], 'readwrite');
    const finish = done(tx);
    const rec = tx.objectStore('records');
    const pictures = tx.objectStore('pictures');
    let added = 0;
    let refreshed = 0;
    let metadataFilled = 0;
    const unique = new Map(items.map(item => [item.record.id, item]));
    for (const {record, picture} of unique.values()) {
        const lookup = rec.get(record.id);
        lookup.onsuccess = () => {
            const previous = lookup.result;
            if (previous) {
                const changes = {};
                const hints = previous.hints || [];
                if (record.hints?.some(hint => !hints.includes(hint))) changes.hints = [...new Set([...hints, ...record.hints])];
                if (!previous.metadata && record.metadata) {
                    changes.metadata = record.metadata;
                    metadataFilled++;
                }
                if (refreshOlderPictures && picture && record.captureRevision > (previous.captureRevision || 1) &&
                        (!record.partial || previous.partial)) {
                    changes.captureRevision = record.captureRevision;
                    changes.partial = record.partial;
                    pictures.put(picture, record.id);
                    refreshed++;
                }
                if (Object.keys(changes).length) rec.put({...previous, ...changes});
                return;
            }
            rec.add(record);
            if (picture) pictures.add(picture, record.id);
            added++;
        };
    }
    await finish;
    return {added, refreshed, metadataFilled};
}

export async function listRecords() {
    const db = await open();
    return value(db.transaction('records').objectStore('records').getAll());
}

export async function getPicture(id) {
    const db = await open();
    return value(db.transaction('pictures').objectStore('pictures').get(id));
}

export async function updateRecord(id, changes) {
    const db = await open();
    const tx = db.transaction('records', 'readwrite');
    const finish = done(tx);
    const records = tx.objectStore('records');
    let result;
    const req = records.get(id);
    req.onsuccess = () => {
        if (!req.result) return;
        result = {...req.result, ...changes, id, updatedAt: new Date().toISOString()};
        records.put(result);
    };
    await finish;
    return result;
}
