"""ParadiseLoop design pilot. Train disposable tiny models and publish only aggregates."""

import argparse
import copy
import hashlib
import json
import math
import re
import sqlite3
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac.v11_features import canonicalize_zero_pii_v11

WIDTH, WINDOW, MAX_CHARS, VOCAB = 32, 8, 128, 4096
BLOCKS = MAX_CHARS // WINDOW
AXES = ("ai", "promo")
ARMS = {"forward_static": (False, False), "opposed_static": (True, False),
        "forward_feedback": (False, True), "opposed_feedback": (True, True)}
POLICIES = ("preview", "dense", "top2", "random2", "ends2", "blank2")
CUTOFFS = ((30, 70), (25, 65))


def hash_string(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def binary_label(value, low, high):
    return 1 if value >= high else (0 if value <= low else -1)


def normalize_text(text):
    clean, _ = canonicalize_zero_pii_v11(text)
    return unicodedata.normalize("NFKC", clean).casefold().strip()


def load_data(path, rows_per_pack, *, full_text=False):
    sql = """SELECT s.text_sha, s.text, s.video_id, h.ai_score, h.promo_score
             FROM label_history h JOIN samples s ON s.sample_id=h.sample_id
             WHERE h.label_layer=? AND s.split='train' AND s.is_eval_frozen=0
               AND h.ai_score IS NOT NULL AND h.promo_score IS NOT NULL
             ORDER BY s.text_sha, s.sample_id"""
    raw, excluded_reference = [], set()
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        for pack in range(1, 7):
            layer = f"v13_hl_v2_pack{pack:02d}_gold"
            part = db.execute(sql, (layer,)).fetchall()
            if len(part) <= 1024:
                raise ValueError(f"insufficient reference rows in {layer}")
            excluded_reference.update(row[0] for row in part[:1024])
            raw.extend((*row, pack) for row in part[1024:1024 + rows_per_pack])
    seen_sha, seen_tokens, seen_templates = set(), set(), set()
    ids, labels, groups, packs, lengths, sample_sha, visible_texts = [], [], [], [], [], [], []
    exclusions = Counter()
    for digest, text, video, ai, promo, pack in sorted(raw, key=lambda x: (x[0], x[-1])):
        if digest in excluded_reference or digest in seen_sha:
            exclusions["old_or_duplicate_sha"] += 1
            continue
        seen_sha.add(digest)
        y = [binary_label(v, *cut) for v, cut in zip((ai, promo), CUTOFFS)]
        if y == [-1, -1]:
            exclusions["both_uncertain"] += 1
            continue
        cleaned = normalize_text(text)
        visible = cleaned[:MAX_CHARS]
        if not visible:
            exclusions["empty_after_normalization"] += 1
            continue
        template = re.sub(r"\d+", "#", "".join(visible.split()))
        tokens = tuple(2 + (ord(c) % (VOCAB - 2)) for c in visible)
        if template in seen_templates or tokens in seen_tokens:
            exclusions["duplicate_visible_template_or_ids"] += 1
            continue
        seen_templates.add(template)
        seen_tokens.add(tokens)
        ids.append(tokens + (0,) * (MAX_CHARS - len(tokens)))
        groups.append(f"v:{video}" if video else f"t:{digest}")
        labels.append(y)
        packs.append(pack)
        lengths.append(len(cleaned))
        sample_sha.append(digest)
        visible_texts.append(cleaned if full_text else visible)
    # Fixed split before fitting. Model-visible exact templates and videos cannot cross partitions.
    buckets = np.array([int(hash_string("paradise-140-split|" + g)[:12], 16) % 10 for g in groups])
    sets = {"train": np.flatnonzero(buckets < 6), "select": np.flatnonzero((buckets >= 6) & (buckets < 8)),
            "test": np.flatnonzero(buckets >= 8)}
    group_arr, y, length = np.array(groups), np.array(labels), np.array(lengths)
    part_groups = [set(group_arr[v]) for v in sets.values()]
    assert all(not part_groups[i].intersection(part_groups[j]) for i,j in ((0,1),(0,2),(1,2)))
    h = hashlib.sha256()
    for digest, label, bucket, group, pack in zip(sample_sha, y, buckets, groups, packs):
        h.update(f"{digest}|{label.tolist()}|{bucket}|{group}|{pack}\n".encode())
    stats = {}
    for name, ix in sets.items():
        if not len(ix):
            raise ValueError(f"empty {name} partition")
        stats[name] = {"rows": len(ix), "groups": len(part_groups[list(sets).index(name)]),
                       "truncated": int((length[ix] > MAX_CHARS).sum()),
                       "pack_counts": np.bincount(np.array(packs)[ix], minlength=7)[1:].tolist(),
                       "positive_valid": {a: [int((y[ix, j] == 1).sum()), int((y[ix, j] >= 0).sum())] for j,a in enumerate(AXES)}}
    info = {"reference_sha_excluded": len(excluded_reference), "before_dedup": len(raw), "retained": len(ids),
            "dedup_reasons": dict(exclusions), "split_sha256": h.hexdigest(), "partitions": stats}
    rng = np.random.default_rng(1440)
    priorities = rng.random((len(ids), BLOCKS), dtype=np.float32)
    return (np.array(ids, dtype=np.int32), y.astype(np.float32), priorities, group_arr, length,
            sets, info, visible_texts, np.array(packs))


class ParadisePilot(nn.Module):
    def __init__(self, opposed, feedback):
        super().__init__()
        self.opposed, self.feedback = opposed, feedback
        self.char = nn.Embedding(VOCAB, WIDTH, padding_idx=0)
        self.positions = nn.Parameter(torch.randn(BLOCKS, WIDTH) * .03)
        self.roles = nn.Parameter(torch.randn(4, WIDTH) * .15)
        self.values = nn.Linear(WIDTH, 2 * WIDTH)
        self.decay = nn.Parameter(torch.tensor([0.2, 0.8]))
        self.mix = nn.Linear(2 * WIDTH, WIDTH)
        self.n_scan = nn.LayerNorm(WIDTH)
        self.q = nn.Linear(WIDTH, WIDTH, bias=False)
        self.k = nn.Linear(WIDTH, WIDTH, bias=False)
        self.up = nn.Linear(WIDTH, WIDTH)
        self.down = nn.Linear(WIDTH, WIDTH)
        self.n_role, self.n_block = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.coarse_head = nn.Linear(4 * WIDTH, 2)
        self.local_dw = nn.Conv1d(WIDTH, WIDTH, 3, padding=1, groups=WIDTH)
        self.local_out = nn.Linear(2 * WIDTH, WIDTH)
        self.fine_head = nn.Linear(WIDTH, 2)
        position = torch.arange(BLOCKS)
        self.register_buffer("offset", position[:, None] - position[None, :])

    def lane(self, values, decay, right):
        m = values.shape[1]
        diff = self.offset[:m, :m]
        distance = -diff if right else diff
        # Strict triangle. The centre appears once on the outer residual path.
        weights = (1 - decay) * decay.pow((distance - 1).clamp_min(0)) * (distance > 0)
        return torch.matmul(weights, values)

    def preview(self, ids):
        b, n = ids.shape
        m = n // WINDOW
        mask = ids.reshape(b, m, WINDOW) != 0
        valid = mask.any(-1)
        words = self.char(ids).reshape(b, m, WINDOW, WIDTH)
        h = (words * mask[..., None]).sum(2) / mask.sum(2, keepdim=True).clamp_min(1)
        h = (h + self.positions[:m]) * valid[..., None]
        a, b_values = (self.values(h) * valid[..., None]).chunk(2, dim=-1)
        decay = self.decay.sigmoid()
        left = self.lane(a, decay[0], False)
        other = self.lane(b_values, decay[1], self.opposed)
        h = self.n_scan(h + self.mix(torch.cat((left, other), dim=-1))) * valid[..., None]
        z0 = self.roles.expand(ids.shape[0], -1, -1)
        def affinity(z, blocks):
            return torch.matmul(self.q(z), self.k(blocks).transpose(1, 2)) / math.sqrt(WIDTH)
        a0 = affinity(z0, h)
        read = a0.masked_fill(~valid[:,None], -1e4).softmax(-1)
        z1 = self.n_role(z0 + read @ self.up(h))
        # Same projections and dimensions in the static control. Only the source of the values changes.
        back = a0.softmax(1).transpose(1, 2) @ self.down(z1 if self.feedback else z0)
        h1 = self.n_block(h + back) * valid[..., None]
        a1 = affinity(z1, h1).masked_fill(~valid[:,None], -1e4)
        z2 = self.n_role(z1 + a1.softmax(-1) @ self.up(h1))
        logits = self.coarse_head(z2.flatten(1))
        relevance = torch.logsumexp(a1.reshape(ids.shape[0], 2, 2, m), dim=2)
        ranking = relevance.softmax(-1).amax(1)
        return logits, (words, mask, valid, h1, relevance, ranking)

    def block_logits(self, cached, choose, blank=False):
        words, mask, valid, h, _, _ = cached
        rows, cols = choose.nonzero(as_tuple=True)
        w, ok = words[rows, cols], mask[rows, cols, :, None]
        if blank:
            w = torch.zeros_like(w)
        feat = F.gelu(self.local_dw(w.transpose(1,2)).transpose(1,2)) * ok
        avg = feat.sum(1) / ok.sum(1).clamp_min(1)
        peak = feat.masked_fill(~ok, -1e4).amax(1)
        local = self.fine_head(F.gelu(self.local_out(torch.cat((avg, peak), dim=1)) + h[rows,cols]))
        return h.new_zeros((*valid.shape, 2)).index_put((rows, cols), local)

    def verify(self, cached, policy, priorities):
        _, _, valid, _, relevance, ranking = cached
        m = valid.shape[1]
        if policy == "dense":
            choose = valid
        else:
            if policy == "random2":
                order = priorities[:, :m]
            elif policy == "ends2":
                positions = torch.arange(m, device=valid.device)[None]
                order = -torch.minimum(positions, valid.sum(1)[:, None] - 1 - positions).float()
            else:
                order = ranking
            ix = order.masked_fill(~valid, -1e4).topk(min(2, m), dim=1).indices
            choose = torch.zeros_like(valid).scatter_(1, ix, True) & valid
        logits_by_block = self.block_logits(cached, choose, blank=policy == "blank2")
        w_gate = relevance.masked_fill(~choose[:,None], -1e4).softmax(-1)
        residual = (w_gate * logits_by_block.transpose(1,2)).sum(-1)
        return residual, choose.sum(1)

    def forward(self, ids, policy, priorities):
        coarse, cached = self.preview(ids)
        if policy == "preview":
            return coarse, coarse, torch.zeros_like(ids[:,0])
        residual, count = self.verify(cached, policy, priorities)
        return coarse, coarse + residual, count


def bce(logits, targets, weights):
    valid = targets >= 0
    loss = F.binary_cross_entropy_with_logits(logits, targets.clamp_min(0), pos_weight=weights, reduction="none")
    return ((loss * valid).sum(0) / valid.sum(0).clamp_min(1)).mean()


def train_model(model, ids, labels, pri, index, seed, epochs, batch_size, *, fused=None):
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01, fused=fused)
    y = labels[index]
    weight = ((y == 0).sum(0) / (y == 1).sum(0).clamp_min(1)).sqrt().clamp(1.0, 10.0)
    permutation = np.random.default_rng(seed + 1400)
    steps = 0
    for epoch in range(epochs):
        shuffled = permutation.permutation(index)
        for begin in range(0, len(shuffled), batch_size):
            ix = shuffled[begin:begin + batch_size]
            policy = "dense" if epoch == 0 else ("dense", "top2", "dense", "random2")[steps % 4]
            coarse, decision, _ = model(ids[ix], policy, pri[ix])
            loss = bce(decision, labels[ix], weight) + .35 * bce(coarse, labels[ix], weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            steps += 1
    return steps


@torch.inference_mode()
def collect(model, ids, pri, index):
    scores = defaultdict(list)
    counts = defaultdict(list)
    for begin in range(0, len(index), 192):
        ix = index[begin:begin+192]
        coarse, cached = model.preview(ids[ix])
        for policy in POLICIES:
            if policy == "preview":
                decision, count = coarse, torch.zeros_like(ids[ix,0])
            else:
                residual, count = model.verify(cached, policy, pri[ix])
                decision = coarse + residual
            scores[policy].append(decision.cpu().numpy())
            counts[policy].append(count.cpu().numpy())
    return ({k: np.concatenate(v) for k,v in scores.items()}, {k: np.concatenate(v) for k,v in counts.items()})


def selection_threshold(y, scores):
    if np.unique(y).size < 2:
        return None
    precision, recall, thresholds = precision_recall_curve(y, scores)
    predicted = np.searchsorted(np.sort(-scores), -thresholds, side="right")
    mask = (precision[:-1] >= .95) & (predicted >= 5)
    if not mask.any():
        return None
    choices = np.flatnonzero(mask)
    return float(thresholds[choices[np.argmax(recall[:-1][choices])]])


@torch.inference_mode()
def window_oracle(model, ids, pri, targets, index):
    """Enumerate feasible pairs for the fixed verifier. Use labels only in the diagnostic."""
    envelopes = {"real_words": [], "blank_words": []}
    max_violation = 0.0
    for begin in range(0, len(index), 192):
        rows = index[begin:begin + 192]
        coarse, cached = model.preview(ids[rows])
        _, _, valid, _, relevance, _ = cached
        blocks = valid.shape[1]
        # A singleton is legal precisely when the comment has just one valid block.
        left, right = torch.triu_indices(blocks, blocks, device=ids.device)
        allowed = valid[:, left] & valid[:, right]
        allowed &= (left != right) | (valid.sum(1, keepdim=True) == 1)
        left_weight = (relevance[:, :, left] - relevance[:, :, right]).sigmoid().transpose(1, 2)
        for name in envelopes:
            blank = name == "blank_words"
            local = model.block_logits(cached, valid, blank=blank)
            residual = local[:, right] + left_weight * (local[:, left] - local[:, right])
            low = coarse + residual.masked_fill(~allowed[..., None], torch.inf).amin(1)
            high = coarse + residual.masked_fill(~allowed[..., None], -torch.inf).amax(1)
            policy = "blank2" if blank else "top2"
            learned = coarse + model.verify(cached, policy, pri[rows])[0]
            excess = torch.maximum(learned - high, low - learned).max().item()
            max_violation = max(max_violation, excess)
            by_label = torch.where(targets[rows] == 1, high, low)
            envelopes[name].append(by_label.cpu().numpy())
    if max_violation > 1e-5:
        raise ValueError(f"learned pair outside enumerated score envelope: {max_violation}")
    y = targets[index].cpu().numpy()
    summary = {"max_score_envelope_violation": max_violation}
    for name, batches in envelopes.items():
        scores = np.concatenate(batches)
        summary[name] = {}
        for j, axis in enumerate(AXES):
            known = y[:, j] >= 0
            if np.unique(y[known, j]).size == 2:
                summary[name][axis] = float(average_precision_score(y[known, j], scores[known, j]))
    return summary


def lexical_reference(texts, targets, sets, pack_ids):
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    hashed = HashingVectorizer(analyzer="char", ngram_range=(1, 3), n_features=65536,
                               norm=None, alternate_sign=False, lowercase=False).transform(texts)
    train, select, test = (sets[key] for key in ("train", "select", "test"))
    def fit_and_score(fit_rows, score_rows):
        tfidf = TfidfTransformer(sublinear_tf=True).fit(hashed[fit_rows])
        train_features = tfidf.transform(hashed[fit_rows])
        score_features = tfidf.transform(hashed[score_rows])
        logits = np.zeros((len(score_rows), len(AXES)))
        for j in range(len(AXES)):
            known = targets[fit_rows, j] >= 0
            y = targets[fit_rows, j][known]
            if np.unique(y).size < 2:
                return None
            clf = LogisticRegression(C=4.0, max_iter=500, solver="liblinear", random_state=1400)
            clf.fit(train_features[known], y)
            logits[:, j] = clf.decision_function(score_features)
        return logits

    with threadpool_limits(limits=1):
        scores = fit_and_score(train, np.concatenate((select, test)))
        if scores is None:
            return {"status": "insufficient training labels"}, {}
        selection, test_scores = scores[:len(select)], scores[len(select):]
        main = summarize(targets[select], targets[test], {"char_1to3": selection},
                         {"char_1to3": test_scores})["char_1to3"]
        shifts = {}
        for pack in np.unique(pack_ids):
            training_other_packs = train[pack_ids[train] != pack]
            within_test = pack_ids[test] == pack
            rows = test[within_test]
            if not len(rows) or not len(training_other_packs):
                continue
            held_out = fit_and_score(training_other_packs, rows)
            if held_out is None:
                continue
            axes = {}
            for j, axis in enumerate(AXES):
                keep = targets[rows, j] >= 0
                y = targets[rows, j][keep]
                axes[axis] = {"known": len(y), "positives": int(y.sum())}
                if np.unique(y).size == 2:
                    axes[axis].update(
                        ap_all_train_packs=float(average_precision_score(y, test_scores[within_test, j][keep])),
                        ap_pack_excluded=float(average_precision_score(y, held_out[keep, j])))
            shifts[str(pack)] = {"train_rows": len(training_other_packs), "test_rows": len(rows), "axes": axes}
    return main, shifts


def check_chain_exclusion():
    """Check exact contiguous-factor deletion for a log-semiring chain, in FP64."""
    rng = np.random.default_rng(1400)
    lengths, states = (1, 2, 8, 16), 6
    cases, worst = 0, 0.0
    for length in lengths:
        factors = rng.normal(size=(length, states, states))
        start, end = rng.normal(size=(2, states))
        prefix = [start]
        for factor in factors:
            prefix.append(np.logaddexp.reduce(prefix[-1][:, None] + factor, axis=0))
        suffix = [None] * (length + 1)
        suffix[-1] = end
        for i in reversed(range(length)):
            suffix[i] = np.logaddexp.reduce(factors[i] + suffix[i + 1][None, :], axis=1)
        for first in range(length):
            for last in range(first, length):
                cached = np.logaddexp.reduce(prefix[first] + suffix[last + 1])
                direct = start
                for i, factor in enumerate(factors):
                    if not first <= i <= last:
                        direct = np.logaddexp.reduce(direct[:, None] + factor, axis=0)
                expected = np.logaddexp.reduce(direct + end)
                worst = max(worst, abs(float(cached - expected)))
                cases += 1
    if worst > 1e-10:
        raise ValueError(f"chain-exclusion identity failed: {worst}")
    return {"lengths": lengths, "states": states, "seed": 1400, "cases": cases, "dtype": "FP64",
            "max_abs_log_partition_error": worst}


def summarize(y_select, y_test, validation, scores):
    answer = {}
    for policy, z in scores.items():
        axes = {}
        for j, axis in enumerate(AXES):
            keep = y_test[:,j] >= 0
            y, logits = y_test[keep,j] > 0, z[keep,j]
            if np.unique(y).size < 2:
                axes[axis] = {"n": len(y), "positives": int(y.sum())}
                continue
            allowed = y_select[:,j] >= 0
            threshold = selection_threshold(y_select[allowed,j], validation[policy][allowed,j])
            result = {"n": len(y), "positives": int(y.sum()), "ap": float(average_precision_score(y,logits)),
                      "auroc": float(roc_auc_score(y,logits)), "validation_p95_threshold": threshold}
            if threshold is not None:
                pred = logits >= threshold
                tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
                result["test_at_locked_threshold"] = {"tp": tp, "fp": fp, "fn": int(y.sum())-tp,
                    "precision": tp/(tp+fp) if tp+fp else None, "recall": tp/int(y.sum())}
            axes[axis] = result
        answer[policy] = axes
    return answer


def contrasts():
    full = lambda arm: (arm, "dense")
    same = lambda policy: ("opposed_feedback",policy)
    return {
        "direction_with_static_return": [(1,full("opposed_static")),(-1,full("forward_static"))],
        "feedback_with_forward_lanes": [(1,full("forward_feedback")),(-1,full("forward_static"))],
        "direction_with_feedback": [(1,full("opposed_feedback")),(-1,full("forward_feedback"))],
        "feedback_with_opposed_lanes": [(1,full("opposed_feedback")),(-1,full("opposed_static"))],
        "full_factorial_interaction": [(1,full("opposed_feedback")),(-1,full("opposed_static")),(-1,full("forward_feedback")),(1,full("forward_static"))],
        "both_minus_control": [(1,same("dense")),(-1,full("forward_static"))],
        "top2_minus_dense": [(1,same("top2")),(-1,same("dense"))],
        "top2_minus_random2": [(1,same("top2")),(-1,same("random2"))],
        "top2_minus_ends2": [(1,same("top2")),(-1,same("ends2"))],
        "top2_minus_blank2": [(1,same("top2")),(-1,same("blank2"))],
        "top2_minus_preview": [(1,same("top2")),(-1,same("preview"))],
    }


def paired_report(runs, y, groups, draws=300):
    comparisons = contrasts()
    output = {}
    for j, axis in enumerate(AXES):
        mask = y[:,j] >= 0
        target = y[mask,j] > 0
        if np.unique(target).size < 2:
            continue
        _, group_id = np.unique(groups[mask],return_inverse=True)
        n_groups = int(group_id.max()) + 1
        prepared = {}
        for seed, arms in runs.items():
            for arm, policies in arms.items():
                for policy, pred in policies.items():
                    z = pred[mask,j]
                    order = np.argsort(-z, kind="stable")
                    ends = np.flatnonzero(np.r_[z[order][1:] != z[order][:-1], True])
                    prepared[(seed,arm,policy)] = (target[order], group_id[order], ends)
        def eval_draw(group_weights):
            aps = defaultdict(list)
            for (_,arm,policy),(sorted_y, g, ends) in prepared.items():
                w = group_weights[g]
                tp = np.cumsum(sorted_y*w)[ends]
                total = np.cumsum(w)[ends]
                if tp[-1] == 0:
                    return None
                prec = tp / np.maximum(total, 1)
                aps[(arm,policy)].append(float(np.dot(np.diff(np.r_[0,tp]), prec)/tp[-1]))
            return {name: float(sum(coef*np.mean(aps[key]) for coef,key in terms))
                    for name,terms in comparisons.items()}
        point = eval_draw(np.ones(n_groups, dtype=int))
        rng = np.random.default_rng(1400)
        boots = defaultdict(list)
        for _ in range(draws):
            d = eval_draw(np.bincount(rng.integers(n_groups,size=n_groups), minlength=n_groups))
            if d:
                for name,value in d.items():
                    boots[name].append(value)
        output[axis] = {k: {"mean_ap_delta": v, "cluster_percentile95": np.quantile(boots[k],[.025,.975]).tolist(),
                             "draws": len(boots[k]), "clusters": n_groups} for k,v in point.items()}
    return output


@torch.inference_mode()
def check_model(model, ids, pri):
    device = ids.device
    short = ids[:1,:WINDOW].clone()
    if not torch.any(short):
        short[0,0] = 2
    padded = F.pad(short,(0, 3*WINDOW))
    p = pri[:1]
    a = model(short,"dense",p)[1]
    b = model(padded,"dense",p)[1]
    c = model(short,"top2",p)[1]
    x = torch.randn((1,5,WIDTH),device=device,generator=torch.Generator(device=device).manual_seed(19))
    d = model.decay[1].sigmoid()
    flip = (model.lane(x,d,True) - model.lane(x.flip(1),d,False).flip(1)).abs().max()
    return {"pad_max":float((a-b).abs().max()),"top2_all_valid_max":float((a-c).abs().max()),"reverse_identity_max":float(flip)}


@torch.inference_mode()
def benchmark_cpu(model, ids, pri, idx):
    copy_model = copy.deepcopy(model).cpu().eval()
    take = idx[np.linspace(0,len(idx)-1,min(192,len(idx)),dtype=int)]
    items = []
    for i in take:
        w = ids[i:i+1].cpu()
        trimmed = max(WINDOW, math.ceil(int((w!=0).sum())/WINDOW)*WINDOW)
        items.append((w[:,:trimmed].long(), pri[i:i+1].cpu()))
    policies = ("preview", "dense", "top2")
    for w,p in items[:12]:
        for pol in policies:
            copy_model(w,pol,p)
    samples = defaultdict(list)
    for rep in range(3):
        for i,(w,p) in enumerate(items):
            offset = (rep+i) % len(policies)
            for pol in policies[offset:]+policies[:offset]:
                t = time.perf_counter_ns()
                copy_model(w,pol,p)
                samples[pol].append((time.perf_counter_ns()-t)/1e6)
    return {p:{"n": len(t),"p50_ms":float(np.median(t)), "p95_ms":float(np.quantile(t,.95))}
            for p,t in samples.items()}


@torch.inference_mode()
def trained_reference(directory, texts, targets, sets, device):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    from tools import xtremeloop_preflight as pre
    from tools import xtremeloop_dynamics_probe as dyn
    parent, tokenizer, signature, fusion = pre.load_model(directory, pre.MeguvizV12ApexNanoModel,
                                                        pre.load_bundle_v7_v12_into_model, device)
    # The older engine sees the same visible text, tokenized by its own canonical frontend.
    order = sorted(range(len(texts)), key=lambda i: (len(texts[i]),i))
    proj, _ = np.linalg.qr(np.random.default_rng(1300).normal(size=(192,16)))
    features = np.zeros((len(texts),2,35),dtype=np.float64)
    full = np.empty((len(texts),2))
    for base in range(0,len(order),32):
        ix = order[base:base+32]
        batch = pre.inputs([texts[i] for i in ix],tokenizer,device)
        evidence, first = dyn.first_step(parent,batch)
        second = dyn.next_step(parent,evidence,first,dyn.doubt(first),1)
        first_emb, second_emb = (s["emb"].cpu().numpy() for s in (first,second))
        for j,(axis,field,cols) in enumerate((("ai","logit",np.r_[:192]),("promo","logit_promo",np.r_[:128,192:256]))):
            r0, t1, t2 = first["r0_"+axis].cpu().numpy(),first[field].cpu().numpy(),second[field].cpu().numpy()
            e1, e2 = first_emb[:,cols] @ proj, second_emb[:,cols] @ proj
            features[ix,j] = np.column_stack((r0,t1,t2,e2,e2-e1))
            full[ix,j] = (fusion["w_t1"]*t1 + fusion["w_t2"]*t2 + fusion["w_ebt"]*second["ebt_margin"].cpu().numpy()
                          if axis=="ai" else t2)
    history = np.zeros_like(full)
    with threadpool_limits(limits=1):
        for j in range(2):
            train = sets["train"]
            train = train[targets[train,j]>=0]
            if np.unique(targets[train,j]).size < 2:
                return {"parent":signature, "status":"insufficient training labels for history head"}
            clf = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,solver="lbfgs"))
            clf.fit(features[train,j],targets[train,j])
            history[:,j] = clf.decision_function(features[:,j])
    values = {"parent_r0":features[:,:,0],"parent_raw_t2":features[:,:,2],"parent_full_raw":full,"history35":history}
    selection, test = sets["select"], sets["test"]
    return {"parent": signature, "input":"same normalized first 128 characters; per-parent tokenizer and native batch padding",
            "scores":summarize(targets[selection],targets[test],{k:v[selection] for k,v in values.items()},
                               {k:v[test] for k,v in values.items()})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database",type=Path,default=ROOT/"master-db/meguviz_unified_corpus.sqlite3")
    parser.add_argument("--per-pack",type=int,default=3826)
    parser.add_argument("--seeds",type=int,nargs="+",default=[1401,1402,1403])
    parser.add_argument("--epochs",type=int,default=4)
    parser.add_argument("--batch",type=int,default=128)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reference-dir",type=Path,help="Optional local 1.2.0-R1 directory for matched-cohort history baseline")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if min(args.per_pack,args.epochs,args.batch)<1 or len(set(args.seeds))!=len(args.seeds):
        parser.error("positive sizes and distinct seeds required")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    ids_np, labels_np, pri_np, groups, lengths, sets, manifest, visible_texts, packs = load_data(args.database,args.per_pack)
    ids = torch.from_numpy(ids_np).to(device=args.device,dtype=torch.long)
    y = torch.from_numpy(labels_np).to(args.device)
    pri = torch.from_numpy(pri_np).to(args.device)
    keep_sel, keep_test = sets["select"],sets["test"]
    print(f"retained={len(ids)} partitions={[len(v) for v in sets.values()]}",file=sys.stderr,flush=True)
    report = {"protocol": 4, "data":manifest,"seeds":args.seeds,"epochs":args.epochs,"batch":args.batch,
              "rows_per_pack_requested_after_offset":args.per_pack, "window":WINDOW,"max_chars":MAX_CHARS,"width":WIDTH,"vocab":VOCAB,
              "torch":str(torch.__version__),"gpu":torch.cuda.get_device_name() if args.device=="cuda" else "CPU",
              "dtype":"FP32","tf32":False,"train_from_scratch":True,"runs":{}}
    probe_predictions = {}
    for seed in args.seeds:
        arm_outputs = {}
        report["runs"][str(seed)] = {}
        for arm,(direction,feedback) in ARMS.items():
            torch.manual_seed(seed)
            model = ParadisePilot(direction,feedback).to(args.device)
            if args.device=="cuda": torch.cuda.synchronize()
            t = time.perf_counter()
            updates = train_model(model,ids,y,pri,sets["train"],seed,args.epochs,args.batch)
            if args.device=="cuda": torch.cuda.synchronize()
            train_seconds = time.perf_counter()-t
            model.eval()
            validation,_ = collect(model,ids,pri,keep_sel)
            scores,counts = collect(model,ids,pri,keep_test)
            arm_outputs[arm] = scores
            stats = {"parameters":sum(v.numel() for v in model.parameters()),"updates":updates,
                     "train_seconds":train_seconds,"scores":summarize(labels_np[keep_sel],labels_np[keep_test],validation,scores)}
            if arm=="opposed_feedback":
                stats["equivalence"] = check_model(model,ids,pri)
                stats["diagnostic_label_oracle"] = window_oracle(model,ids,pri,y,keep_test)
                if seed==args.seeds[0]:
                    report["cpu_eager_one_thread_batch1"] = benchmark_cpu(model,ids,pri,keep_test)
                    report["test_windows"] = {p:{"total":int(c.sum()),"mean":float(c.mean())} for p,c in counts.items()}
                    report["test_examples_over_two_windows"] = int((counts["dense"]>2).sum())
            report["runs"][str(seed)][arm] = stats
            print(f"seed={seed} arm={arm} updates={updates} train_s={train_seconds:.1f}",file=sys.stderr,flush=True)
        probe_predictions[seed] = arm_outputs
    report["paired_cluster_bootstrap"] = paired_report(probe_predictions,labels_np[keep_test],groups[keep_test])
    # Length-conditioned comparison on examples that truly have a choice of evidence.
    long_mask = lengths[keep_test] > 2 * WINDOW
    for label, sample_mask in [("over_two_windows",long_mask),("at_most_two_windows",~long_mask)]:
        segment = {}
        for j,axis in enumerate(AXES):
            take = sample_mask & (labels_np[keep_test,j]>=0)
            target = labels_np[keep_test,j][take] > 0
            if np.unique(target).size < 2:
                continue
            segment[axis] = {"n":len(target),"positives":int(target.sum()),"mean_ap": {
                pol: float(np.mean([average_precision_score(target,arms["opposed_feedback"][pol][take,j])
                                    for arms in probe_predictions.values()])) for pol in POLICIES}}
        report.setdefault("test_length_slices",{})[label]=segment
    report["lexical_reference"], report["lexical_pack_holdout"] = lexical_reference(visible_texts, labels_np, sets, packs)
    report["analytic_chain_exclusion"] = check_chain_exclusion()
    if args.reference_dir:
        print("Scoring matched-cohort pretrained reference",file=sys.stderr,flush=True)
        report["reference"] = trained_reference(args.reference_dir,visible_texts,labels_np,sets,args.device)
    encoded = json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="paradiseloop-", dir=args.out.parent) as staging:
            staged = Path(staging) / "report.json"
            staged.write_text(encoded, encoding="utf-8")
            staged.replace(args.out)
    else:
        print(encoded,end="")


if __name__=="__main__":
    main()
