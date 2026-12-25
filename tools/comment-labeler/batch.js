export const BATCH_KEY = 'commentBatchPlan';

export function makeBatchPlan(text, setting) {
    const videos = [...new Set(String(text || '').match(/\bBV[A-Za-z0-9]{10}\b/g) || [])];
    if (!videos.length) throw new Error('请导入或粘贴 BV 视频清单');
    if (videos.length > 1200) throw new Error('每个队列最多支持 1200 个视频');
    const count = (value, fallback, max) => {
        const n = Number(value);
        return Number.isInteger(n) && n > 0 ? Math.min(n, max) : fallback;
    };
    return {id: crypto.randomUUID(), videos, position: 0, visits: [], added: 0,
        target: count(setting.target, 10000, 100000), minVideos: count(setting.minVideos, 100, 1200),
        limit: count(setting.limit, 36, 120), phase: 'ready'};
}

export function goalMet(plan) {
    return plan.added >= plan.target && plan.visits.filter(v => v.read).length >= plan.minVideos;
}

export function pendingRetry(visit) {
    return !visit.retried && (visit.retryable ?? !visit.read);
}

export function batchSummary(plan) {
    return {visited: plan.position, total: plan.videos.length, added: plan.added, target: plan.target,
        read: plan.visits.filter(visit => visit.read).length,
        deferred: plan.visits.filter(pendingRetry).length,
        unresolved: plan.visits.filter(visit => visit.retried && visit.retryable).length};
}
