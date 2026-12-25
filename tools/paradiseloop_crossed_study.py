"""Train on the frozen origin cohort and score independent crossed and archival controls."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bili_round01_generate import CONTACT
from tools import paradiseloop_origin as origin
from tools import paradiseloop_recheck as base
from tools.paradiseloop_crossed_generate import WORK, KEEP, QUOTA, read, sha

SNAP = WORK / "snapshot"
DB = SNAP / "master.sqlite3"
ARMS = ("old_seen", "old_unseen", "new_seen", "new_unseen")
MODEL_IDS = {"kimi": "moonshotai/Kimi-K3.1-Pro", "qwen": "qwen4-max", "step": "step-5-preview"}
DIFFS = {"topic_at_old": (1, 0), "flow_on_seen": (2, 0), "topic_at_new": (3, 2), "flow_on_unseen": (3, 1)}
# Each topic represents the same semantic activity, but archival facts and prompts are not identical.
# Train two complementary source-topic holdouts. Score each archival text once under each model.
TOPIC_PAIRS = (
    ("游戏速通", "游戏/老游戏速通路线开发"),
    ("键盘测评", "科技数码/机械键盘声学结构对比"),
    ("烘焙", "美食探店/家庭版焦糖布丁翻车救场"),
    ("动画分镜", "动画/分镜机位拆解"),
    ("骑行记录", "运动户外/百公里耐力骑行补给策略"),
    ("电影镜头分析", "影视拉片/经典电影长镜头调度"),
)


def dump_rows(name, rows):
    raw = b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in rows)
    path = WORK / (name + ".jsonl.gz")
    if not path.exists():
        path.write_bytes(gzip.compress(raw, mtime=0))
    if gzip.decompress(path.read_bytes()) != raw:
        raise ValueError(f"frozen manifest changed: {name}")
    return {"file": path.name, "rows": len(rows), "uncompressed_sha256": sha(raw)}


def hashed(s):
    return sha(s.encode())


def bucket(s):
    return int(np.searchsorted([16, 32, 64], len(s)))


def order(pool):
    return sorted(pool, key=lambda s: base.hnum("paradise-matched-pool|" + s))


def choose(pool, sizes):
    bins = defaultdict(list)
    for s in order(pool):
        bins[bucket(s)].append(s)
    if any(len(bins[k]) < n for k, n in sizes.items()):
        raise ValueError("insufficient training rows in the locked length bins")
    return [s for k, n in sizes.items() for s in bins[k][:n]]


def linear(idf, model, typography=False):
    return dict(idf=idf, coef=model.coef_[0], bias=model.intercept_[0], typography=typography)


def small_heads(x, targets, seed, joint):
    active = np.unique(x.indices)
    view = x[:, active].tocsr()
    torch.manual_seed(seed)
    offsets = torch.from_numpy(view.indptr.astype(np.int64))
    indices = torch.from_numpy(view.indices.astype(np.int64))
    weights = torch.from_numpy(view.data.astype(np.float32))
    labels = torch.from_numpy(targets.astype(np.float32))
    enc = torch.nn.EmbeddingBag(len(active), 8, mode="sum", include_last_offset=True)
    torch.nn.init.normal_(enc.weight, std=0.025)
    out = torch.nn.Linear(8, 2)
    opt = torch.optim.AdamW([*enc.parameters(), *out.parameters()], lr=0.012, weight_decay=0.01)
    for _ in range(55):
        opt.zero_grad()
        logits = out(torch.tanh(enc(indices, offsets, per_sample_weights=weights)))
        loss = F.binary_cross_entropy_with_logits(logits[:, 0], labels[:, 0])
        if joint:
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(logits[:, 1], labels[:, 1])
        loss.backward()
        opt.step()
    return dict(
        active=active,
        embedding=enc.weight.detach().numpy(),
        out=out.weight[0].detach().numpy(),
        bias=float(out.bias[0].detach()),
    )


def scores(head, texts):
    vector = base.hasher()
    if head.get("typography"):
        texts = [origin.typography(t) for t in texts]
    x = head["idf"].transform(vector.transform(texts))
    if "embedding" in head:
        return np.tanh(x[:, head["active"]] @ head["embedding"]) @ head["out"] + head["bias"]
    return np.asarray(x @ head["coef"]).ravel() + head["bias"]


def archive_rows(db, families, cohort, blocked_templates):
    excluded = {r[2] for pool in families.values() for r in pool}
    excluded.update(g.split("|", 1)[1] for g in cohort.groups[cohort.sets["source"]])
    mapping = {
        topic: (i, flow) for i, pair in enumerate(TOPIC_PAIRS) for topic, flow in zip(pair, ("old", "new"))
    }
    aliases = {v: k for k, v in MODEL_IDS.items()}
    sql = """SELECT s.text_sha,s.text,s.generator_model,s.source_db,s.topic,s.batch_ref,b.prompt_sha256
           FROM samples s JOIN synth_batches b ON s.batch_ref=b.batch_pk
           WHERE s.origin_type='confirmed_synth_ai' AND s.split='train' AND s.is_eval_frozen=0
           AND s.generator_model IN (?,?,?) AND b.prompt_sha256 IS NOT NULL AND b.terminal='ok'
           AND coalesce(s.tier_reason,'')!='plan_b_synth_pipeline_dump_purged'"""
    available = defaultdict(list)
    for digest, raw, model, source, topic, batch, prompt in db.execute(sql, tuple(aliases)):
        if topic not in mapping or batch in excluded or base.reserve_source_batch(model, batch):
            continue
        idx, flow = mapping[topic]
        if source != {"old": "db3_synth_r01_150k", "new": "db4_synth_v04_250k"}[flow]:
            continue
        t = base.normalize(raw)[:128]
        if t and base.template(t) not in blocked_templates:
            available[(aliases[model], flow, idx)].append((digest, t, batch, prompt))
    counts = Counter()
    seen = set(blocked_templates)
    records = []
    for (family, flow, idx), candidates in sorted(available.items()):
        selected = 0
        for digest, t, batch, prompt in sorted(candidates, key=lambda r: base.hnum("r3-archive|" + r[0])):
            key = base.template(t)
            if key in seen or counts[family, flow, idx, batch] >= 3:
                continue
            seen.add(key)
            counts[family, flow, idx, batch] += 1
            selected += 1
            records.append(
                dict(
                    family=family,
                    flow=flow,
                    topic_pair=idx,
                    topic=TOPIC_PAIRS[idx][0 if flow == "old" else 1],
                    batch=batch,
                    prompt_sha256=prompt,
                    text_sha=digest,
                    text=t,
                )
            )
            if selected == 25:
                break
    return records


def prepare():
    snap = read(SNAP / "manifest.json")
    with DB.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == snap["sha256"]
    with patch.object(base, "ROOT", SNAP):
        c = base.build_cohort(DB)
    with base.open_db(DB) as db:
        fam, used = origin.sample_generators(db, c)
        history = origin.historic(db, c, used)
        pos = [r for f in origin.TRAIN for r in fam[f]]
        source = {r[1]: r for r in pos}
        meta = {}
        keys = list({r[0] for r in pos})
        for i in range(0, len(keys), 400):
            part = keys[i : i + 400]
            q = (
                "select text_sha,source_db,synth_format,epistemic_tier,tier_reason from samples where text_sha in ("
                + ",".join("?" for _ in part)
                + ")"
            )
            meta.update({r[0]: dict(r) for r in db.execute(q, part)})
        with zipfile.ZipFile(SNAP / "scratch/paradiseloop-review-600/paradiseloop-review-600.zip") as z:
            blind = {
                base.template(base.normalize(json.loads(line)["text"])[:128])
                for line in z.read("review-A.jsonl").splitlines()
            }
        forbidden = set(used) | blind
        archive = archive_rows(db, fam, c, forbidden)
    negids, _, _ = origin.background(c, list(source))
    neg_pool = [c.texts[i] for i in negids]
    counts = c.sets["train"]
    real_pool = [c.texts[i] for i in counts if c.labels[i, 0] == 1]
    vector = base.hasher()
    idf, ab, sizes, shape_idf, shape_model = origin.matched_positive_pool(c, list(source), neg_pool, vector)
    models = {
        "source": linear(idf, ab["matched_generated_pos"]),
        "teacher_positive": linear(idf, ab["matched_real_pos"]),
        "typography": linear(shape_idf, shape_model, True),
    }
    fitted = choose(list(source), sizes)
    negatives = choose(neg_pool, sizes)
    real = choose(real_pool, sizes)
    clean = [s for s, r in source.items() if meta[r[0]]["tier_reason"] != "plan_b_synth_pipeline_dump_purged"]
    targets = np.r_[np.ones(len(fitted)), np.zeros(len(negatives))]
    trainx = idf.transform(vector.transform(fitted + negatives))
    style = np.r_[[source[s][4] / 100 for s in fitted], np.zeros(len(negatives))]
    models["style_soft"] = linear(idf, origin.fit_soft(trainx, style))
    clean_bins = Counter(bucket(s) for s in clean)
    clean_sizes = {k: min(n, clean_bins[k]) for k, n in sizes.items()}
    sensitivity_all = choose(list(source), clean_sizes)
    clean_fit = choose(clean, clean_sizes)
    sensitivity_neg = choose(neg_pool, clean_sizes)
    sensitivity_y = np.r_[np.ones(len(clean_fit)), np.zeros(len(sensitivity_neg))]
    sx = idf.transform(vector.transform(sensitivity_all + sensitivity_neg))
    models["source_same_n"] = linear(idf, origin.fit_soft(sx, sensitivity_y))
    cx = idf.transform(vector.transform(clean_fit + sensitivity_neg))
    models["source_clean"] = linear(idf, origin.fit_soft(cx, sensitivity_y))
    for seed in (14301, 14302, 14303):
        for joint in (False, True):
            key = ("joint_source_style" if joint else "single_bottleneck") + f"_{seed}"
            models[key] = dict(idf=idf, **small_heads(trainx, np.column_stack((targets, style)), seed, joint))
    val = c.sets["select"]
    val = val[c.labels[val, 0] == 0]
    calibration = [c.texts[i] for i in val]
    # Complementary topic holdouts must retain equal counts and the exact same proxy negatives in both fits.
    # Shrink stratum budgets symmetrically if the three-topic removal exhausts a sparse length bin.
    train_topics = [{TOPIC_PAIRS[i][0] for i in indices} for indices in (range(3), range(3, 6))]
    fold_pools = [[s for s in clean if source[s][3] not in banned] for banned in train_topics]
    fold_sizes = {
        k: min(n, *(sum(bucket(s) == k for s in pool) for pool in fold_pools)) for k, n in sizes.items()
    }
    fold_neg = choose(neg_pool, fold_sizes)
    fold_training = []
    for idx, pool in enumerate(fold_pools):
        chosen = choose(pool, fold_sizes)
        fi = TfidfTransformer(sublinear_tf=True)
        xx = fi.fit_transform(vector.transform(chosen + fold_neg))
        labels = np.r_[np.ones(len(chosen)), np.zeros(len(fold_neg))]
        models[f"archive_fold_{idx}"] = linear(fi, origin.fit_soft(xx, labels))
        fold_training.append(chosen)
        assert train_topics[idx].isdisjoint({source[s][3] for s in chosen})
        assert train_topics[1 - idx] <= {source[s][3] for s in chosen}
    cuts = {}
    operating = {}
    for name, model in models.items():
        z = scores(model, calibration)
        cut = float(np.quantile(z, 0.99, method="higher"))
        cuts[name] = cut
        operating[name] = dict(n=len(z), alerts=int((z >= cut).sum()), threshold=cut)
    held = [r[1] for f in origin.HELD for r in fam[f]]
    baseline = read(WORK / "baseline.json")
    for name, prior in (
        ("source", "matched_generated_pos"),
        ("teacher_positive", "matched_real_pos"),
        ("typography", "matched_typography"),
    ):
        assert (
            int((scores(models[name], held) >= cuts[name]).sum())
            == baseline["evaluation"]["held_families"]["alerts"][prior]
        )
        assert abs(cuts[name] - baseline["calibration"][prior]["threshold"]) < 1e-8
    tests = {"historical_proxy": [r[0] for r in history], "previous_900_generation_records": held}
    for label in ("test", "finale"):
        ids = c.sets[label]
        tests[label + "_teacher_negative"] = [c.texts[i] for i in ids if c.labels[i, 0] == 0]
    backgrounds = {
        k: dict(n=len(t), alerts={a: int((scores(m, t) >= cuts[a]).sum()) for a, m in models.items()})
        for k, t in tests.items()
    }
    splits = []
    for role, items in (
        ("source", fitted),
        ("sensitivity_all", sensitivity_all),
        ("clean", clean_fit),
        ("archive_fold_0", fold_training[0]),
        ("archive_fold_1", fold_training[1]),
    ):
        for s in items:
            r = source[s]
            splits.append(
                dict(
                    split=role,
                    text_sha=r[0],
                    visible_sha=hashed(s),
                    batch=r[2],
                    topic=r[3],
                    style=r[4],
                    **{k: v for k, v in meta[r[0]].items() if k != "text_sha"},
                )
            )
    for role, items in (
        ("matched_neg", negatives),
        ("matched_teacher_pos", real),
        ("sensitivity_neg", sensitivity_neg),
        ("archive_matched_neg", fold_neg),
    ):
        splits.extend(dict(split=role, visible_sha=hashed(s)) for s in items)
    splits.extend(
        dict(split="calibration", visible_sha=hashed(c.texts[i]), group=str(c.groups[i])) for i in val
    )
    splits.extend(
        dict(split="previous_900", text_sha=r[0], visible_sha=hashed(r[1]), batch=r[2], topic=r[3], family=f)
        for f in origin.HELD
        for r in fam[f]
    )
    splits.extend(dict(split="historical_proxy", visible_sha=hashed(s), group=g) for s, g in history)
    manifest = dump_rows("fit-selection-control", splits)
    arch_manifest = dump_rows("archival-rows", archive)
    blocked = dump_rows(
        "forbidden-visible-templates",
        sorted(hashed(s) for s in forbidden | {base.template(r["text"]) for r in archive}),
    )
    bundle = WORK / "fitted.joblib"
    joblib.dump(dict(models=models, cuts=cuts), bundle, compress=3)
    with bundle.open("rb") as f:
        fitted_hash = hashlib.file_digest(f, "sha256").hexdigest()
    fit = dict(
        database_sha256=snap["sha256"],
        inputs=manifest,
        archival=arch_manifest,
        blocked=blocked,
        fitted_sha256=fitted_hash,
        matched_bins=sizes,
        clean_sensitivity_bins=clean_sizes,
        source_clean_replacements=len(set(sensitivity_all) - set(clean_fit)),
        archive_matched_bins=fold_sizes,
        archive_omitted_topics=[sorted(s) for s in train_topics],
        baseline_input=baseline["input_sha256"],
        operating_points=operating,
        backgrounds=backgrounds,
    )
    base.write_json(WORK / "fit.json", fit)
    return fit


def rows(name):
    with gzip.open(WORK / (name + ".jsonl.gz"), "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def archived_eval(records, models, cuts):
    texts = [r["text"] for r in records]
    hit = np.array([scores(models[f"archive_fold_{i}"], texts) >= cuts[f"archive_fold_{i}"] for i in (0, 1)])
    omitted = np.array([int(r["topic_pair"] >= 3) for r in records])
    index = np.arange(len(records))
    unseen = hit[omitted, index]
    seen = hit[1 - omitted, index]
    result = {}
    for family in MODEL_IDS:
        result[family] = {}
        for flow in ("old", "new"):
            ids = np.array(
                [i for i, r in enumerate(records) if r["family"] == family and r["flow"] == flow], dtype=int
            )
            if not len(ids):
                result[family][flow] = {"n": 0}
                continue

            def bucket_result(j):
                return dict(n=len(j), seen=int(seen[j].sum()), unseen=int(unseen[j].sum()))

            group = [records[i]["batch"] for i in ids]
            pair = origin.paired_recall(unseen[ids], seen[ids], group)
            result[family][flow] = dict(
                **bucket_result(ids),
                batches=len(set(group)),
                unseen_minus_seen=pair,
                by_topic={
                    topic: bucket_result([i for i in ids if records[i]["topic_pair"] == j])
                    for j, (topic, _) in enumerate(TOPIC_PAIRS)
                },
            )
    return result


def frozen_cleaner():
    path = SNAP / "synth_sanitize.py"
    if sha(path.read_bytes()) != read(SNAP / "manifest.json")["files"][path.name]:
        raise ValueError("snapshot parser digest changed")
    spec = importlib.util.spec_from_file_location("paradise_r3_frozen_sanitize", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def collect_rows(protocol):
    parse_llm_batch_output = frozen_cleaner().parse_llm_batch_output
    forbidden = set(rows("forbidden-visible-templates"))
    candidates = []
    requests = []
    quality = Counter()
    for job in protocol["jobs"]:
        name = job["id"]
        found = []
        directories = [
            "receipts",
            "followup-receipts",
            "qwen-api-receipts",
            *(d.relative_to(WORK).as_posix() for d in sorted((WORK / "attempts").glob("*")) if d.is_dir()),
        ]
        for directory in directories:
            p = WORK / directory / (name + ".json")
            if p.exists():
                r = read(p)
                assert r["id"] == name and r["prompt_sha256"] == job["prompt_sha256"]
                request = dict(
                    id=name,
                    attempt=directory,
                    transport=r.get(
                        "transport",
                        "zcode" if directory == "receipts" or job["family"] == "step" else "opencode-cli",
                    ),
                    status=r["status"],
                    requested_model=job["model"],
                    prompt_sha256=job["prompt_sha256"],
                )
                if r["status"] == "ok":
                    request.update(
                        returned_model=r["returned_model"],
                        returned_provider=r["returned_provider"],
                        response_sha256=r["response_sha256"],
                        finish_reason=r.get("finish_reason"),
                        usage=r.get("usage", {}),
                    )
                    if "reported_cost" in r:
                        request["cli_reported_cost"] = r["reported_cost"]
                elif r.get("error_detail"):
                    request["error_detail"] = r["error_detail"]
                requests.append(request)
                if r["status"] == "ok":
                    assert sha(r["text"].encode()) == r["response_sha256"]
                    found.append(r)
        if not found:
            continue
        if len(found) > 1:
            raise ValueError("multiple successful dispatches for the same request")
        receipt = found[0]
        parsed, stats = parse_llm_batch_output(
            receipt["text"],
            valid_keys=[1],
            quotas={1: QUOTA},
            min_len=4,
            max_len=320,
            contact_re=CONTACT,
            allow_split_salvage=False,
            finish_reason=receipt.get("finish_reason"),
        )
        quality.update(stats.as_dict())
        for ordinal, _, raw in parsed:
            text = base.normalize(raw)[:128]
            template = hashed(base.template(text))
            candidates.append(
                dict(
                    job=name,
                    family=job["family"],
                    cell=job["flow"] + "_" + job["novelty"],
                    block=job["block"],
                    topic=job["topic"],
                    prompt_sha256=job["prompt_sha256"],
                    returned_model=receipt["returned_model"],
                    ordinal=ordinal,
                    text=text,
                    text_sha=hashed(raw),
                    template=template,
                )
            )
    with base.open_db(DB) as db:
        digests = list({r["text_sha"] for r in candidates})
        already = set()
        for i in range(0, len(digests), 400):
            part = digests[i : i + 400]
            already.update(
                r[0]
                for r in db.execute(
                    "select text_sha from samples where text_sha in (" + ",".join("?" for _ in part) + ")",
                    part,
                )
            )
    per_template = defaultdict(set)
    for r in candidates:
        per_template[r["template"]].add(r["job"])
    quota = Counter()
    selected = []
    used = set()
    for r in candidates:
        t = r["template"]
        if t in forbidden or r["text_sha"] in already or len(per_template[t]) > 1 or t in used:
            quality["excluded_overlap"] += 1
            continue
        if quota[r["job"]] < KEEP:
            selected.append(r)
            used.add(t)
            quota[r["job"]] += 1
    return selected, requests, dict(quality)


def contrasts(z):
    if not len(z):
        return {}
    values = {k: z[:, a] - z[:, b] for k, (a, b) in DIFFS.items()}
    values["interaction"] = values["topic_at_new"] - values["topic_at_old"]
    indices = list(itertools.product(range(len(z)), repeat=len(z)))
    draws = np.array(indices)
    return {
        k: dict(
            mean=float(np.mean(v)),
            by_block=v.tolist(),
            paired_block_percentile95=np.quantile(v[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        )
        for k, v in values.items()
    }


def prospective_eval(records, models, cuts):
    if not records:
        return {}, {}
    texts = [r["text"] for r in records]
    hits = {k: scores(m, texts) >= cuts[k] for k, m in models.items() if not k.startswith("archive_")}
    result = {}
    matrices = {}
    for family in MODEL_IDS:
        groups = {
            cell: [i for i, r in enumerate(records) if r["family"] == family and r["cell"] == cell]
            for cell in ARMS
        }
        cells = {}
        for cell, ids in groups.items():
            cells[cell] = dict(
                n=len(ids),
                blocks=len({records[i]["block"] for i in ids}),
                hits={k: int(v[ids].sum()) for k, v in hits.items()},
                mean_visible_length=float(np.mean([len(texts[i]) for i in ids])) if ids else None,
                lengths=Counter(str(bucket(texts[i])) for i in ids),
            )
        m = []
        block_ids = []
        for b in range(1, 6):
            per = [[i for i in groups[cell] if records[i]["block"] == b] for cell in ARMS]
            if all(per):
                n = min(map(len, per))
                m.append([hits["source"][ids[:n]].mean() for ids in per])
                block_ids.append(b)
        matched = {}
        for k in range(4):
            per = [[i for i in groups[cell] if bucket(texts[i]) == k] for cell in ARMS]
            n = min(map(len, per))
            if n:
                matched[str(k)] = {"weight": n, "rates": [float(hits["source"][ids].mean()) for ids in per]}
        weight = sum(v["weight"] for v in matched.values())
        standardized = (
            (sum(v["weight"] * np.array(v["rates"]) for v in matched.values()) / weight).tolist()
            if weight
            else None
        )
        result[family] = dict(
            cells=cells,
            complete_blocks=block_ids,
            source_contrasts=contrasts(np.asarray(m)),
            length_overlap=matched,
            length_overlap_n_per_cell=weight,
            length_standardized_source_rates=standardized,
        )
        matrices[family] = dict(zip(block_ids, m))
    common = sorted(set.intersection(*(set(d) for d in matrices.values())))
    pooled = contrasts(np.asarray([np.mean([v[i] for v in matrices.values()], axis=0) for i in common]))
    complete = [f for f, values in matrices.items() if len(values) == 5]
    observed = {}
    if complete:
        matrix = np.array([np.mean([matrices[f][i] for f in complete], axis=0) for i in range(1, 6)])
        observed = dict(families=complete, contrasts=contrasts(matrix))
    return result, dict(
        all_planned_families_common_blocks=common,
        all_planned_families_contrasts=pooled,
        descriptive_complete_families=observed,
    )


def evaluate(out):
    fit = read(WORK / "fit.json")
    protocol = read(WORK / "protocol.json")
    bundle = WORK / "fitted.joblib"
    with bundle.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == fit["fitted_sha256"]
    data = joblib.load(bundle)
    models = data["models"]
    cuts = data["cuts"]
    private, requests, quality = collect_rows(protocol)
    lock_id = hashed("\n".join(r["job"] + "|" + r["text_sha"] for r in private))[:16]
    locked = dump_rows("locked-new-evaluation-" + lock_id, private)
    arc = archived_eval(rows("archival-rows"), models, cuts)
    fresh, pooled = prospective_eval(private, models, cuts)
    import sklearn, scipy

    source_files = (
        "tools/paradiseloop_crossed_generate.py",
        "tools/paradiseloop_crossed_study.py",
        "tools/paradiseloop_crossed_routes.py",
        "tools/paradiseloop_origin.py",
        "tools/paradiseloop_recheck.py",
        "tools/paradiseloop_pilot.py",
        "synth_sanitize.py",
        "bili_round01_data.py",
        "bili_round01_generate.py",
        "meguviz_cac/v11_features.py",
        "meguviz_cac/v07_features.py",
        "meguviz_cac/v05_features.py",
    )
    versions = dict(
        python=sys.version.split()[0],
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        scipy=scipy.__version__,
        torch=str(torch.__version__),
    )
    report = dict(
        protocol_sha256=sha((WORK / "protocol.json").read_bytes()),
        snapshot=read(SNAP / "manifest.json")["sha256"],
        software=versions,
        source_sha256={
            p: sha(((SNAP if p == "synth_sanitize.py" else ROOT) / p).read_bytes()) for p in source_files
        },
        fit=fit,
        archival=arc,
        prospective=fresh,
        pooled=pooled,
        locked_new_evaluation=locked,
        parsing=quality,
        requests=requests,
        planned_requests=len(protocol["jobs"]),
        route_checks=read(WORK / "route-audit.json") if (WORK / "route-audit.json").exists() else {},
    )
    base.write_json(out, report)
    print("scored", len(private), "preserved archival texts", fit["archival"]["rows"], out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "evaluate"))
    p.add_argument("--out", type=Path, default=ROOT / "docs/evidence/paradiseloop-v1.4.0-round3-crossed.json")
    a = p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if a.action == "prepare":
            fit = prepare()
            print("fit and archival inputs locked", fit["inputs"], fit["archival"])
        else:
            evaluate(a.out)
