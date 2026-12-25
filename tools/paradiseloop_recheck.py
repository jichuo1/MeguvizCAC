"""Cross-fitted lexical and contextual correction study for ParadiseLoop 1.4."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import time

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import paradiseloop_pilot as pilot

AXES = pilot.AXES
W = 16
WIDTH = 32
MAX_CHARS = pilot.MAX_CHARS
ARMS = ("score_only", "dense_residual", "local_only", "forward_full", "opposed_full",
        "forward_out", "opposed_out")
FINALE = [f"v13_finale_pack{n}_neon_committee_gold" for n in (1, 2)]
OLD = [f"v13_hl_v2_pack{n:02d}_gold" for n in range(1, 7)]
SOURCE = ["v11_wave1_gold", "v11_wave2_gold", "v121_wave3_gold"]
FEATURE_VERSION = "leave_window_16_v1"
DB_PATH = ROOT / "master-db/meguviz_unified_corpus.sqlite3"


def normalize(text):
    return pilot.normalize_text(text)


def template(text):
    return re.sub(r"\d+", "#", "".join(text.split()))


def hnum(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def char_ids(text):
    return tuple(2 + ord(c) % (pilot.VOCAB - 2) for c in text)


def open_db(path):
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    conn.execute("BEGIN")
    return conn


def read_layer(db, layer):
    return db.execute("""SELECT s.text_sha,s.sample_id,s.text,s.video_id,s.origin_type,
                         s.generator_model,s.batch_ref,h.ai_score,h.promo_score,h.extra_json
                         FROM label_history h JOIN samples s USING(sample_id)
                         WHERE h.label_layer=? AND s.split='train' AND s.is_eval_frozen=0
                         ORDER BY s.text_sha,s.sample_id""", (layer,))


def row_group(row):
    return "v:" + row["video_id"] if row["video_id"] else "t:" + row["text_sha"]


def binary_scores(row):
    return [pilot.binary_label(row[k], *cut) if row[k] is not None else -1
            for k, cut in zip(("ai_score", "promo_score"), pilot.CUTOFFS)]


def reserve_source_batch(generator, batch):
    return hnum(f"paradise-review-source|{generator}|{batch}") % 4 == 0


@dataclass
class Cohort:
    texts: list
    labels: list
    groups: list
    sets: dict
    manifest: dict
    strict: list = field(default_factory=list)
    pairs: list = field(default_factory=list)
    generators: list = field(default_factory=list)
    selection_audit: dict = field(default_factory=dict)

    def append(self, text, label, group):
        ix = len(self.texts)
        self.texts.append(text)
        self.labels.append(label)
        self.groups.append(group)
        return ix


def build_cohort(database):
    _, y, _, groups, _, sets, manifest, texts, _ = pilot.load_data(database, 3826)
    c = Cohort(texts, y.tolist(), groups.tolist(), dict(sets), manifest)
    used_for_fit = set(groups[np.concatenate((sets["train"], sets["select"]))])
    seen_sha, old_groups, seen_templates, seen_ids = set(), set(), set(), set()
    with open_db(database) as db:
        for layer in OLD:
            for row in read_layer(db, layer):
                v = normalize(row["text"])[:MAX_CHARS]
                seen_sha.add(row["text_sha"])
                old_groups.add(row_group(row))
                seen_templates.add(template(v))
                seen_ids.add(char_ids(v))
        for i, layer in enumerate(FINALE, 1):
            ids, counts = [], Counter()
            for row in read_layer(db, layer):
                counts["input"] += 1
                group = row_group(row)
                v = normalize(row["text"])[:MAX_CHARS]
                key, encoding = template(v), char_ids(v)
                if group in used_for_fit:
                    counts["fit_or_selection_video"] += 1
                    continue
                if (not v or row["text_sha"] in seen_sha or key in seen_templates or encoding in seen_ids):
                    counts["observed_text_or_template"] += 1
                    continue
                label = binary_scores(row)
                if max(label) < 0:
                    counts["both_unknown"] += 1
                    continue
                ix = c.append(v, label, group)
                ids.append(ix)
                if group not in old_groups:
                    c.strict.append(ix)
                seen_sha.add(row["text_sha"])
                seen_templates.add(key)
                seen_ids.add(encoding)
            c.sets[f"finale{i}"] = np.array(ids, dtype=int)
            c.selection_audit[f"finale{i}"] = dict(counts, kept=len(ids))
        c.sets["finale"] = np.concatenate((c.sets["finale1"], c.sets["finale2"]))
        c.sets["strict"] = np.array(c.strict, dtype=int)
        sources = {}
        for layer in SOURCE:
            for row in read_layer(db, layer):
                g, batch = row["generator_model"], row["batch_ref"]
                if row["origin_type"] == "confirmed_synth_ai" and g and batch and not reserve_source_batch(g, batch):
                    sources[row["text_sha"]] = (g, batch, row["text"])
        source_ids, retained = [], Counter()
        for digest, (g, batch, raw) in sorted(sources.items(), key=lambda x: hnum("source-test|" + x[0])):
            v = normalize(raw)[:MAX_CHARS]
            key, encoding = template(v), char_ids(v)
            if not v or retained[g] >= 250 or digest in seen_sha or key in seen_templates or encoding in seen_ids:
                continue
            source_ids.append(c.append(v, [1, -1], f"s:{g}|{batch}"))
            c.generators.append(g)
            retained[g] += 1
            seen_sha.add(digest)
            seen_templates.add(key)
            seen_ids.add(encoding)
        c.sets["source"] = np.array(source_ids, dtype=int)
        c.selection_audit["known_generated_by_model"] = dict(retained)
    pair_path = ROOT / "v11-omniguard-datafactory/v11_wave1_promo_counterfactual_pairs_1600.jsonl"
    with pair_path.open(encoding="utf8") as f:
        for i, line in enumerate(f):
            pair = json.loads(line)
            a, b = [normalize(pair[k])[:MAX_CHARS] for k in ("promo_text", "organic_text")]
            keys, enc = {template(a), template(b)}, {char_ids(a), char_ids(b)}
            if not a or not b or len(keys) < 2 or len(enc) < 2 or seen_templates & keys or seen_ids & enc:
                continue
            gid = f"pair:{i}"
            ai = c.append(a, [-1, 1], gid)
            bi = c.append(b, [-1, 0], gid)
            c.pairs.append((ai, bi, pair["category"]))
            seen_templates.update(keys)
            seen_ids.update(enc)
    c.sets["pairs"] = np.array([ix for a,b,_ in c.pairs for ix in (a,b)], dtype=int)
    c.labels = np.asarray(c.labels, dtype=np.float32)
    c.groups = np.asarray(c.groups)
    assert all(not used_for_fit.intersection(c.groups[c.sets[k]]) for k in ("finale","pairs","source"))
    assert not old_groups.intersection(c.groups[c.sets["strict"]])
    return c


class Lexical:
    def __init__(self, counts, y, train):
        self.idf = TfidfTransformer(sublinear_tf=True).fit(counts[train])
        x = self.idf.transform(counts[train])
        self.heads = []
        for j in range(2):
            labels = y[train,j]
            known = labels >= 0
            head = LogisticRegression(C=4.0, max_iter=500, solver="liblinear", random_state=1400)
            head.fit(x[known], labels[known])
            self.heads.append(head)

    def score(self, counts):
        x = self.idf.transform(counts)
        return np.column_stack([h.decision_function(x) for h in self.heads])


def hasher():
    return HashingVectorizer(analyzer="char", ngram_range=(1,3), n_features=65536,
                             norm=None, alternate_sign=False, lowercase=False)


def feature_signature(c):
    h = hashlib.sha256(FEATURE_VERSION.encode())
    for text, label, g in zip(c.texts, c.labels, c.groups):
        h.update(json.dumps([text, label.tolist(), g], ensure_ascii=False).encode())
        h.update(b"\n")
    h.update(c.sets["train"].astype("<i8").tobytes())
    return h.hexdigest()


def fill_windows(features, c, rows, vector, counts, model):
    for offset in range(0, len(rows), 256):
        batch = rows[offset:offset+256]
        full = model.score(counts[batch])
        features["full"][batch] = full
        left, right, span, owner = [], [], [], []
        for i, row in enumerate(batch):
            text = c.texts[row]
            for start in range(0, len(text), W):
                stop = min(start + W, len(text))
                left.append(text[:start])
                right.append(text[stop:])
                span.append((start, stop))
                owner.append(i)
        # Recompute sublinear TF and L2 after deletion. The two retained pieces do not share an n-gram.
        remaining = model.score(vector.transform(left) + vector.transform(right))
        effect = np.abs(full[np.asarray(owner)] - remaining)
        bounds = np.r_[0, np.cumsum(np.bincount(owner, minlength=len(batch)))]
        for i, row in enumerate(batch):
            text = c.texts[row]
            for j in range(2):
                ix = int(bounds[i] + np.argmax(effect[bounds[i]:bounds[i+1], j]))
                a, b = span[ix]
                pieces = (text[a:b], text[max(0,a-W):a], text[max(0,a-2*W):max(0,a-W)], text[b:b+W])
                for lane, piece in enumerate(pieces):
                    encoded = char_ids(piece)
                    features["lanes"][row,j,lane,:len(encoded)] = encoded
                features["outside"][row,j] = remaining[ix]
                features["where"][row,j] = (a / MAX_CHARS, b / MAX_CHARS, len(text) / MAX_CHARS)


def materialize(c, cache):
    signature = feature_signature(c)
    path = cache / f"features-{signature}.npz"
    vector = hasher()
    counts = vector.transform(c.texts)
    train = c.sets["train"]
    parent = Lexical(counts, c.labels, train)
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            return {k:data[k] for k in data.files}, vector, parent, signature
    n = len(c.texts)
    features = {"full":np.zeros((n,2), dtype=np.float64), "outside":np.zeros((n,2,2),dtype=np.float32),
                "where":np.zeros((n,2,3),dtype=np.float32), "lanes":np.zeros((n,2,4,W),dtype=np.int16)}
    fold = np.array([hnum("paradise-oof|" + g) % 4 for g in c.groups[train]])
    for k in range(4):
        fit, held = train[fold != k], train[fold == k]
        assert not set(c.groups[fit]).intersection(c.groups[held])
        fill_windows(features, c, held, vector, counts, Lexical(counts, c.labels, fit))
    other = np.setdiff1d(np.arange(n), train)
    fill_windows(features, c, other, vector, counts, parent)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / "features.npz"
        np.savez_compressed(staged, **features)
        staged.replace(path)
    return features, vector, parent, signature


class LocalCorrection(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.embed = nn.Embedding(pilot.VOCAB, WIDTH, padding_idx=0)
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, padding=1)
        self.read = nn.Linear(2*WIDTH, WIDTH)
        self.role = nn.Embedding(2, 6)
        self.score = nn.Sequential(nn.Linear(3*WIDTH+11, 48), nn.GELU(), nn.Linear(48,1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, data, rows, intervention=None):
        arm = self.arm
        full = data["full"][rows]
        lanes = data["lanes"][rows]
        axis = torch.arange(2, device=full.device)
        if intervention == "swap_local":
            donors = data["donors"][rows]
            lanes = lanes.clone()
            lanes[:,:,0] = data["lanes"][donors,axis,0]
        if intervention == "blank_local":
            lanes = lanes.clone()
            lanes[:,:,0] = 0
        selected = [0, 1, 3 if arm.startswith("opposed") else 2]
        ids = lanes[:,:,selected].reshape(-1, W).long()
        mask = ids != 0
        embed = self.embed(ids).transpose(1,2)
        x = F.gelu(self.conv(embed)).transpose(1,2)
        avg = (x * mask[...,None]).sum(1) / mask.sum(1,keepdim=True).clamp_min(1)
        peak = x.masked_fill(~mask[...,None], -1e4).amax(1)
        rep = F.gelu(self.read(torch.cat((avg,peak),-1))) * mask.any(1,keepdim=True)
        rep = rep.reshape(-1, 2, 3, WIDTH)
        where = data["where"][rows]
        if arm == "score_only":
            rep = torch.zeros_like(rep)
            where = torch.zeros_like(where)
        elif arm == "local_only":
            rep = torch.cat((rep[:,:,:1],torch.zeros_like(rep[:,:,1:])), dim=2)
        message = full[:,None].expand(-1,2,-1)
        if arm.endswith("_out"):
            message = data["outside"][rows]
            if intervention == "swap_message":
                message = data["outside"][data["message_donors"][rows],axis]
        feat = torch.cat((rep.flatten(2), message.clamp(-12,12)/4, where,
                          self.role(axis)[None].expand(len(rows),-1,-1)), dim=-1)
        return 3 * torch.tanh(self.score(feat).squeeze(-1))


class DenseCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(pilot.VOCAB, WIDTH, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(MAX_CHARS,WIDTH)*.02)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(WIDTH,4,64,dropout=0,
                                   activation="gelu",batch_first=True,norm_first=True) for _ in range(2))
        self.out = nn.Linear(WIDTH+2, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, data, rows, intervention=None):
        ids = data["ids"][rows].long()
        valid = ids != 0
        x = self.embed(ids) + self.pos
        for block in self.blocks:
            x = block(x,src_key_padding_mask=~valid)
        mean = (x * valid[...,None]).sum(1) / valid.sum(1,keepdim=True)
        return 3 * torch.tanh(self.out(torch.cat((mean,data["full"][rows].clamp(-12,12)/4),dim=-1)))


def make_donors(c, features):
    n = len(c.texts)
    donors = np.tile(np.arange(n)[:,None],(1,2))
    messages = donors.copy()
    rng = np.random.default_rng(14100)
    for name in ("train","select","test","finale1","finale2","source","pairs"):
        idx = c.sets[name]
        for axis in range(2):
            lengths = (features["lanes"][idx,axis,0] != 0).sum(1)
            coarse_bin = np.digitize(features["full"][idx,axis],[-5,-3,-1,0,1])
            for dest, cats in ((donors, lengths), (messages, coarse_bin)):
                for cat in np.unique(cats):
                    order = rng.permutation(idx[cats == cat])
                    dest[order,axis] = np.roll(order,1)
    return donors, messages


def train_one(c, data, arm, seed, epochs, batch):
    torch.manual_seed(seed)
    model = (DenseCorrection() if arm == "dense_residual" else LocalCorrection(arm)).to(data["full"].device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    train = c.sets["train"]
    labels = data["targets"][train]
    w = ((labels == 0).sum(0) / (labels == 1).sum(0).clamp_min(1)).sqrt().clamp(1,6)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        ix = rng.permutation(train)
        for begin in range(0,len(ix),batch):
            rows = ix[begin:begin+batch]
            target = data["targets"][rows]
            mask = target >= 0
            delta = model(data,rows)
            logits = data["full"][rows] + delta
            bce = F.binary_cross_entropy_with_logits(logits+w.log(),target.clamp_min(0),pos_weight=w,reduction="none")
            loss = ((bce*mask).sum(0)/mask.sum(0).clamp_min(1)).mean() + .01*(delta.square()*mask).sum()/mask.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.0)
            optimizer.step()
    model.eval()
    policies = [arm]
    if arm == "opposed_out":
        policies += ["blank_local","swap_local","swap_message"]
    pred = {}
    with torch.inference_mode():
        rows_all = np.setdiff1d(np.arange(len(c.texts)), train)
        for pol in policies:
            out = np.zeros((len(c.texts),2),dtype=np.float64)
            for begin in range(0,len(rows_all),256):
                rows = rows_all[begin:begin+256]
                out[rows] = (data["full"][rows] + model(data,rows,None if pol==arm else pol)).cpu().numpy()
            pred[pol] = out
    return pred, sum(p.numel() for p in model.parameters())


def locked_thresholds(c, scores):
    result = {}
    for j, axis in enumerate(AXES):
        ids = c.sets["select"]
        ids = ids[c.labels[ids,j] >= 0]
        y, z = c.labels[ids,j], scores[ids,j]
        result[axis] = {"p95":pilot.selection_threshold(y,z),
                        "alert2":float(np.quantile(z,.98,method="higher"))}
    return result


def decisions(y, base, candidate):
    rescued_fp = int(np.sum((y == 0) & base & ~candidate))
    rescued_fn = int(np.sum((y == 1) & ~base & candidate))
    lost_tp = int(np.sum((y == 1) & base & ~candidate))
    new_fp = int(np.sum((y == 0) & ~base & candidate))
    tp = int(np.sum((y == 1) & candidate))
    fp = int(np.sum((y == 0) & candidate))
    return {"tp":tp,"fp":fp,"fn":int((y==1).sum())-tp,"rescued_fp":rescued_fp,"rescued_fn":rescued_fn,
            "lost_tp":lost_tp,"new_fp":new_fp,"net_errors_removed":rescued_fp+rescued_fn-lost_tp-new_fp}


def score_table(c, runs):
    primary = next(iter(runs))
    names = list(runs[primary])
    t = {seed:{name:locked_thresholds(c,z) for name,z in predictions.items()}
         for seed,predictions in runs.items()}
    table, action, sizes = {}, {}, {}
    for cohort in ("test","finale","strict","finale1","finale2","pairs","source"):
        idx = c.sets[cohort]
        table[cohort], action[cohort], sizes[cohort] = {}, {}, {"rows":len(idx),"groups":len(set(c.groups[idx]))}
        for j,axis in enumerate(AXES):
            keep = idx[c.labels[idx,j] >= 0]
            y = c.labels[keep,j]
            sizes[cohort][axis] = {"valid":len(keep),"positive":int(y.sum())}
            if not len(keep):
                continue
            score_axis, action_axis = {}, {}
            for name in names:
                if len(np.unique(y)) == 2:
                    aps = [float(average_precision_score(y,predictions[name][keep,j])) for predictions in runs.values()]
                    score_axis[name] = {"mean":float(np.mean(aps)),"by_seed":aps}
                if name not in ("lexical","score_only","dense_residual","opposed_full","opposed_out"):
                    continue
                action_axis[name] = {}
                for policy in ("alert2","p95"):
                    for seed,pred in runs.items():
                        old, new = t[seed]["lexical"][axis][policy], t[seed][name][axis][policy]
                        key = str(seed)
                        if new is None:
                            record = None
                        elif old is None:
                            chosen = pred[name][keep,j] >= new
                            record = {"tp":int(np.sum((y==1)&chosen)),"fp":int(np.sum((y==0)&chosen)),
                                      "fn":int(np.sum((y==1)&~chosen))}
                        else:
                            record = decisions(y,pred["lexical"][keep,j]>=old,pred[name][keep,j]>=new)
                        action_axis[name].setdefault(policy,{})[key] = record
            table[cohort][axis], action[cohort][axis] = score_axis, action_axis
    return table, action, sizes, t


def paired_intervals(c, runs, draws):
    contrasts = [("opposed_out",b) for b in ("lexical","dense_residual","score_only","opposed_full",
                    "forward_out","blank_local","swap_local","swap_message")]
    contrasts.append(("dense_residual","lexical"))
    output = {}
    for cohort in ("test","finale","strict"):
        out = {}
        for j, axis in enumerate(AXES):
            rows = c.sets[cohort]
            rows = rows[c.labels[rows,j]>=0]
            y = c.labels[rows,j].astype(int)
            if len(np.unique(y))<2:
                continue
            _, members = np.unique(c.groups[rows],return_inverse=True)
            n = int(members.max()+1)
            orderings = {}
            for name in sorted({m for pair in contrasts for m in pair}):
                orderings[name] = []
                for run in runs.values():
                    z = run[name][rows,j]
                    order = np.argsort(-z, kind="stable")
                    ends = np.flatnonzero(np.r_[z[order][1:] != z[order][:-1],True])
                    orderings[name].append((members[order],y[order],ends))
            rng = np.random.default_rng(14102)
            numbers = defaultdict(list)
            for _ in range(draws):
                w = np.bincount(rng.integers(n,size=n),minlength=n)
                if np.dot(w[members],y) == 0:
                    continue
                aps = {}
                for name, per_seed in orderings.items():
                    vals = []
                    for g, target, ends in per_seed:
                        weights = w[g]
                        tp = np.cumsum(weights*target)[ends]
                        total = np.cumsum(weights)[ends]
                        vals.append(float(np.dot(np.diff(np.r_[0,tp]),tp/np.maximum(total,1))/tp[-1]))
                    aps[name] = np.mean(vals)
                for a,b in contrasts:
                    numbers[a+"__minus__"+b].append(aps[a]-aps[b])
            out[axis] = {k:{"cluster_percentile95":np.quantile(vals,[.025,.975]).tolist(),"draws":len(vals)}
                         for k,vals in numbers.items()}
        output[cohort] = out
    return output


def one_sided_veto(c, runs, thresholds):
    """Lock a veto using selection only; compare with an equally sized lexical veto there."""
    report = {}
    for seed, pred in runs.items():
        per_axis = {}
        for j, axis in enumerate(AXES):
            base = pred["lexical"][:,j]
            delta = pred["opposed_out"][:,j] - base
            results = {}
            for policy, cut in thresholds[seed]["lexical"][axis].items():
                if cut is None:
                    results[policy] = None
                    continue
                selection = c.sets["select"]
                selection = selection[(c.labels[selection,j]>=0)&(base[selection]>=cut)]
                y = c.labels[selection,j]
                tp = int((y==1).sum())
                allowance = int(.05*tp)
                best = (0,0)
                dcut = None
                for limit in (-2.5,-2.,-1.5,-1.,-.5,0.):
                    removed = delta[selection] < limit
                    lost = int((removed & (y==1)).sum())
                    saved = int((removed & (y==0)).sum())
                    if tp>=20 and lost<=allowance and saved>=3 and (saved,-lost)>best:
                        dcut, best = limit, (saved,-lost)
                veto_select = delta[selection]<dcut if dcut is not None else np.zeros(len(y),bool)
                count = int(veto_select.sum())
                # Drop the least confident baseline alerts. Include ties at the chosen rank.
                lexical_cut = float(np.sort(base[selection])[count-1]) if count else None
                result = {"baseline_threshold":cut, "delta_threshold":dcut,"lexical_veto_max":lexical_cut,
                          "selected_baseline_positives":tp,"allowed_loss":allowance,
                          "select_learned_vetoes":count,
                          "select_lexical_vetoes":int((base[selection]<=lexical_cut).sum()) if count else 0,
                          "holdout":{}}
                for cohort in ("test","finale","strict"):
                    rows = c.sets[cohort]
                    rows = rows[c.labels[rows,j]>=0]
                    target = c.labels[rows,j]
                    alerts = base[rows]>=cut
                    learned = alerts & (delta[rows]>=dcut) if dcut is not None else alerts.copy()
                    cheap = alerts & (base[rows]>lexical_cut) if count else alerts.copy()
                    result["holdout"][cohort] = {"learned":decisions(target,alerts,learned),
                                                  "lexical":decisions(target,alerts,cheap)}
                results[policy] = result
            per_axis[axis] = results
        report[seed] = per_axis
    return report


def pair_tests(c, runs):
    result = {}
    for cat in ["all"]+sorted({cat for _,_,cat in c.pairs}):
        pairs = [(a,b) for a,b,k in c.pairs if cat == "all" or k == cat]
        a, b = np.asarray(pairs).T
        result[cat] = {"pairs":len(pairs)}
        for name in ("lexical","dense_residual","opposed_full","opposed_out","blank_local"):
            results = []
            for pred in runs.values():
                diff = pred[name][a,1] - pred[name][b,1]
                results.append({"strict_win":int((diff>0).sum()),"tie":int((diff==0).sum()),
                                "mean_margin":float(np.mean(diff))})
            result[cat][name] = results
    return result


SCOPE = {"quotation":r"[“”「」『』]|有人说|别人说|他说|她说|原话|引用|转述",
         "denial_or_warning":r"没有|千万别|不要|不是|并非|举报|别信|别去|骗子|警惕|拒绝",
         "contact":r"加群|进群|私信|联系|扫码|主页|优惠|下单|领取|微信|私聊"}


def action_slices(c, predictions, thresholds):
    out = {}
    idx = c.sets["finale"]
    for slice_name, pattern in SCOPE.items():
        rows = np.array([i for i in idx if re.search(pattern,c.texts[i])],dtype=int)
        out[slice_name] = {}
        for j,axis in enumerate(AXES):
            keep = rows[c.labels[rows,j] >= 0]
            y = c.labels[keep,j]
            base = predictions["lexical"][keep,j] >= thresholds["lexical"][axis]["alert2"]
            candidate = predictions["opposed_out"][keep,j] >= thresholds["opposed_out"][axis]["alert2"]
            out[slice_name][axis] = dict(known=len(y),positive=int(y.sum()),**decisions(y,base,candidate))
    return out


def long_evidence(vector, parent):
    path = ROOT/"v11-omniguard-datafactory/v11_wave2_longform_gold_1200.jsonl.gz"
    with gzip.open(path,"rt",encoding="utf8") as f:
        docs = [json.loads(line) for line in f]
    texts = [row["text"] for row in docs]
    def pieces(parts):
        return vector.transform([normalize(part) for part in parts])
    def fragments(cols):
        counts = pieces(cols[0])
        for col in cols[1:]:
            counts += pieces(col)
        return parent.score(counts)
    scores = {"whole":fragments([texts]),"head128":fragments([[s[:128] for s in texts]]),
              "tail128":fragments([[s[-128:] for s in texts]]),
              "head64_tail64":fragments([[s[:64] for s in texts],[s[-64:] for s in texts]])}
    spans, owners, local = [], [], []
    for i,s in enumerate(texts):
        starts = sorted(set(range(0,len(s)-63,64)) | {len(s)-64})
        for a in starts:
            spans.append((a,a+64))
            owners.append(i)
            local.append(s[a:a+64])
    local_scores = fragments([local])
    rng = np.random.default_rng(14104)
    random_values = rng.random(len(local))
    selected = {name:[] for name in ("head128","tail128","head64_tail64","top2x64","random2x64")}
    for name in ("top2x64","random2x64"):
        scores[name] = np.zeros((len(texts),2))
    bounds = np.r_[0,np.cumsum(np.bincount(owners))]
    for i,s in enumerate(texts):
        selected["head128"].append([[(0,128)]]*2)
        selected["tail128"].append([[(len(s)-128,len(s))]]*2)
        selected["head64_tail64"].append([[(0,64),(len(s)-64,len(s))]]*2)
        for name in ("top2x64","random2x64"):
            by_axis = []
            for j in range(2):
                values = local_scores[:,j] if name=="top2x64" else random_values
                lo,hi=bounds[i:i+2]
                order = lo+np.argsort(-values[lo:hi],kind="stable")
                l,r=spans[order[0]]
                other = next(k for k in order[1:] if spans[k][0]>=r or spans[k][1]<=l)
                by_axis.append([spans[order[0]],spans[other]])
            selected[name].append(by_axis)
    for name in ("top2x64","random2x64"):
        for j in range(2):
            chunks = [[s[spans_i[j][k][0]:spans_i[j][k][1]] for s,spans_i in zip(texts,selected[name])] for k in (0,1)]
            scores[name][:,j] = fragments(chunks)[:,j]
    results = {"documents":len(docs),"unique_full_normalized":len({normalize(x) for x in texts}),
               "length_min_max":[min(map(len,texts)),max(map(len,texts))],
               "archetypes":dict(Counter(row["archetype"] for row in docs)),"axes":{}}
    for j,axis in enumerate(AXES):
        field=axis+"_spans"
        y=np.array([pilot.binary_label(row[axis+"_score"],*pilot.CUTOFFS[j]) for row in docs])
        known=y>=0
        all_spans=[(i,tuple(span)) for i,row in enumerate(docs) for span in row[field]]
        assert all(0<=a<b<=len(texts[i]) for i,(a,b) in all_spans)
        groups = [(i,row[field]) for i,row in enumerate(docs) if row[field]]
        stats={"valid":int(known.sum()),"positive":int((y==1).sum()),"spans":len(all_spans),
               "docs_with_spans":len(groups),"spans_start_before_128":sum(a<128 for _,(a,b) in all_spans),
               "spans_touch_end":sum(b==len(texts[i]) for i,(a,b) in all_spans),
               "ap":{k:float(average_precision_score(y[known],v[known,j])) for k,v in scores.items()},
               "coverage":{}}
        for name,windows in selected.items():
            hits,recall=[],[]
            for i,annotated in groups:
                exact=np.zeros(len(texts[i]),dtype=bool)
                read=exact.copy()
                for a,b in annotated: exact[a:b]=True
                for a,b in windows[i][j]: read[a:b]=True
                overlap=int(np.sum(read & exact))
                hits.append(overlap>0)
                recall.append(overlap/exact.sum())
            stats["coverage"][name]={"hit_docs":int(np.sum(hits)),"mean_span_character_recall":float(np.mean(recall))}
        eligible,real_ctx,sham_ctx=[],[[],[]],[[],[]]
        for i,bands in groups:
            if len(bands)!=1 or y[i]!=1:
                continue
            a,b=bands[0]
            length=b-a
            choices=[k for k in range(len(texts[i])-length+1) if k+length<=a or k>=b]
            if not choices:
                continue
            k=choices[hnum(f"paradise-span|{i}|{axis}")%len(choices)]
            eligible.append(i)
            for ctx,left,right in ((real_ctx,a,b),(sham_ctx,k,k+length)):
                ctx[0].append(texts[i][:left])
                ctx[1].append(texts[i][right:])
        if eligible:
            original=scores["whole"][eligible,j]
            real_drop=original-fragments(real_ctx)[:,j]
            sham_drop=original-fragments(sham_ctx)[:,j]
            stats["matched_deletion"]={"n":len(eligible),"mean_real_logit_drop":float(real_drop.mean()),
                "mean_sham_logit_drop":float(sham_drop.mean()),"median_extra_drop":float(np.median(real_drop-sham_drop)),
                "real_exceeds_sham":int((real_drop>sham_drop).sum())}
        results["axes"][axis]=stats
    return results


def write_json(path, doc):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        staged=Path(temporary)/"result.json"
        staged.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
        staged.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database",type=Path,default=DB_PATH)
    parser.add_argument("--work",type=Path,default=ROOT/"scratch/paradiseloop-r1-work")
    parser.add_argument("--out",type=Path,default=ROOT/"docs/evidence/paradiseloop-v1.4.0-recheck.json")
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds",nargs="+",type=int,default=[1411,1412,1413])
    parser.add_argument("--epochs",type=int,default=5)
    parser.add_argument("--batch",type=int,default=256)
    parser.add_argument("--draws",type=int,default=600)
    args=parser.parse_args()
    if min(args.epochs,args.batch,args.draws)<1 or len(args.seeds)!=len(set(args.seeds)):
        parser.error("positive budgets and distinct seeds required")
    args.work.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    c=build_cohort(args.database)
    print("cohorts",{k:len(v) for k,v in c.sets.items()},flush=True)
    with threadpool_limits(limits=1):
        f,vector,parent,signature=materialize(c,args.work)
        length_results=long_evidence(vector,parent)
    data={k:torch.from_numpy(v).to(args.device) for k,v in f.items()}
    data["full"]=data["full"].float()
    ids=np.zeros((len(c.texts),MAX_CHARS),dtype=np.int16)
    for i,s in enumerate(c.texts):
        ids[i,:len(s)]=char_ids(s)
    donors,messages=make_donors(c,f)
    for k,v in (("targets",c.labels),("ids",ids),("donors",donors),("message_donors",messages)):
        data[k]=torch.from_numpy(v).to(args.device)
    base = f["full"]
    runs,training={},{}
    code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for seed in args.seeds:
        predictions={"lexical":base}
        training[seed]={}
        for arm in ARMS:
            start=time.perf_counter()
            cache=args.work/f"fit-{signature[:12]}-{code_hash[:12]}-{args.device}-{seed}-{arm}-{args.epochs}-{args.batch}.npz"
            if cache.is_file():
                with np.load(cache,allow_pickle=False) as z:
                    names=[k for k in z.files if k not in ("parameters","training_seconds")]
                    out={k:z[k] for k in names}
                    info={"parameters":int(z["parameters"]),"training_seconds":float(z["training_seconds"])}
            else:
                out,params=train_one(c,data,arm,seed,args.epochs,args.batch)
                info={"parameters":params,"training_seconds":time.perf_counter()-start}
                with tempfile.TemporaryDirectory(dir=args.work) as tmp:
                    staged=Path(tmp)/"fit.npz"
                    np.savez_compressed(staged,**out,**info)
                    staged.replace(cache)
            training[seed][arm]=info
            predictions.update(out)
            print(seed,arm,round(info["training_seconds"],1),flush=True)
        runs[seed]=predictions
    table,actions,sizes,threshold=score_table(c,runs)
    first=args.seeds[0]
    generated={}
    for generator in sorted(set(c.generators)):
        rows=c.sets["source"][np.asarray(c.generators)==generator]
        result={"known_generated":len(rows)}
        for name in ("lexical","dense_residual","opposed_out"):
            cut=threshold[first][name]["ai"]["p95"]
            result[name]=None if cut is None else int((runs[first][name][rows,0]>=cut).sum())
        generated[generator]=result
    report={"protocol":1,"feature_sha256":signature,"script_sha256":code_hash,"database_split":c.manifest,
            "seeds":args.seeds,"epochs":args.epochs,"batch":args.batch,"window":W,"width":WIDTH,
            "device":torch.cuda.get_device_name() if args.device=="cuda" else "CPU","torch":str(torch.__version__),
            "training":training,"sizes":sizes,"external_filters":c.selection_audit,
            "internal_external_evaluation_group_overlap":len(set(c.groups[c.sets["test"]])&set(c.groups[c.sets["finale"]])),
            "scores":table,"actions":actions,"select_thresholds":threshold,
            "scope_diagnostics_seed1":action_slices(c,runs[first],threshold[first]),"known_generated_seed1":generated,
            "pair_tests":pair_tests(c,runs),"long_evidence":length_results,
            "one_sided_veto":one_sided_veto(c,runs,threshold),
            "paired_ap":paired_intervals(c,runs,args.draws)}
    write_json(args.out,report)
    print("wrote",args.out,flush=True)


if __name__=="__main__":
    main()
