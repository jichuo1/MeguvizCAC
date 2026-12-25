import { DatabaseSync } from 'node:sqlite';
import { parentPort, workerData } from 'node:worker_threads';
import { importBatch, ReviewProject } from './review-project.mjs';

const db = new DatabaseSync(workerData.state);
try {
    parentPort.postMessage(await importBatch(new ReviewProject(db, workerData.state), workerData.files));
} finally {
    db.close();
}
