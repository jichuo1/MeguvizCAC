"""Matched-size R7 follow-up. Refill purged positives from topic-clean requests; reserve unused texts."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac.paradiseloop_recall import visible_source_text
from tools import paradiseloop_crossed_study as crossed
from tools.native_paradiseloop.training_io import run_scores, write_pack
from tools.paradiseloop_crossed_generate import read, sha
from tools.paradiseloop_native_train import digest
from tools.paradiseloop_recheck import open_db, hnum, template, write_json, reserve_source_batch
from tools.paradiseloop_topic_data import (
    KIMI,
    NOVEL,
    WORK,
    SNAP,
    locked_rows,
    pack_records,
    topic_name,
    write_records,
)
from tools.paradiseloop_topic_study import Experiment, eval_pack, balanced_draw
from tools.paradiseloop_weighted_study import cohorts, load_rows, PANELS
from tools.paradiseloop_precision_holdout import WORK as R5

DIR = WORK / "refill"
CAPACITY = DIR / "eligible-prompts"
FOLDS = DIR / "matched-folds"
REPORT = ROOT / "docs/evidence/paradiseloop-v1.4.0-topic-refill.json"
SPEED = ROOT / "docs/evidence/paradiseloop-v1.4.0-topic-refill-serving.json"
ARMS = ("plain", "kimi", "kimi-history", "weighted-history")


def lengths(n):
    return int(n > 16) + int(n > 32) + int(n > 64)


def freeze(exp):
    DIR.mkdir(exist_ok=True)
    old = cohorts()
    fit = [r for r in old if r["role"] in ("fit_negative", "fit_positive")]
    train_groups = {r["group"]: (r["family"], r["flow"]) for r in fit if r["y"]}
    previous = list(old)
    for p in PANELS:
        previous += load_rows(R5, p, "digest")
    prior = {template(r["text"]) for r in previous + exp.extra + exp.kimi + exp.cross + exp.dev + exp.reg}
    with zipfile.ZipFile(SNAP / "scratch/paradiseloop-review-600/paradiseloop-review-600.zip") as z:
        prior.update(
            template(visible_source_text(json.loads(s)["text"]))
            for s in z.read("review-A.jsonl").splitlines()
        )
    with patch.object(crossed, "KEEP", crossed.QUOTA):
        all_cards, _, _ = crossed.collect_rows(read(crossed.WORK / "protocol.json"))
    cards = [dict(r, y=1) for r in all_cards if template(r["text"]) not in prior]
    if len(exp.cross) != 200 or not {r["text_sha"] for r in exp.cross} <= {r["text_sha"] for r in all_cards}:
        raise ValueError("could not reconcile the original controlled card panel")
    prior.update(template(r["text"]) for r in cards)
    audit_groups = {r["group"] for r in exp.kimi if r["role"] == "audit"}
    hist = []
    hist_groups = {r["group"] for r in exp.dev if r["role"] in ("historical717", "old_risk_dev")}
    fit_hist = set(sorted(hist_groups, key=lambda g: hnum("r7-refill-history|" + g))[::2])
    if fit_hist & {r["group"] for r in exp.reg}:
        raise ValueError("historical fit videos overlap regression background")
    per_group = Counter()
    for r in sorted(exp.dev, key=lambda x: hnum("r7-historical-text|" + x["text"])):
        if (
            r["role"] in ("historical717", "old_risk_dev")
            and r["group"] in fit_hist
            and per_group[r["group"]] < 24
        ):
            hist.append(dict(r, role="archive_negative"))
            per_group[r["group"]] += 1
    extra = []
    audit = []
    with open_db(SNAP / "master.sqlite3") as db:
        query = """select s.text_sha,s.text,s.batch_ref,s.topic,b.prompt_sha256 from samples s join synth_batches b
                 on s.batch_ref=b.batch_pk where s.origin_type='confirmed_synth_ai' and s.split='train'
                 and s.is_eval_frozen=0 and b.terminal='ok' and b.prompt_sha256 is not null and s.topic is not null
                 and coalesce(s.tier_reason,'') not in ('plan_b_synth_pipeline_dump_purged','plan_b_synth_stripped_too_short')
                 and (s.generator_model=? or lower(s.generator_model) like '%deepseek%' or s.generator_model='glm-5.3')"""
        material = sorted(
            (hnum("r7-clean-refill|" + k), k, raw, b, t, p)
            for k, raw, b, t, p in db.execute(query, (KIMI,))
            if b in audit_groups or (b in train_groups and not exp.purges[p].intersection(NOVEL))
        )
        cap = Counter()
        for _, key, raw, b, t, p in material:
            if b in train_groups and cap[b] >= 128:
                continue
            text = visible_source_text(raw)
            sig = template(text)
            if len(text) < 4 or sig in prior:
                continue
            prior.add(sig)
            if b in audit_groups:
                audit.append(dict(group=b, prompt=p, topic=topic_name(t), text_sha=key, text=text, y=1))
            else:
                fam, flow = train_groups[b]
                extra.append(
                    dict(
                        group=b,
                        prompt=p,
                        topic=topic_name(t),
                        text=text,
                        text_sha=key,
                        y=1,
                        family=fam,
                        flow=flow,
                        length=lengths(len(text)),
                    )
                )
                cap[b] += 1
    augmented = extra + hist
    write_pack(
        DIR / "refill.train",
        [r["text"] for r in augmented],
        [r["y"] for r in augmented],
        [hnum("r5-group-oof|" + r["group"]) % 3 for r in augmented],
        with_style=True,
    )
    files = {
        n: locked_rows(DIR / (n + ".jsonl.gz"), data)
        for n, data in (("fit", augmented), ("reserve-archive", audit), ("reserve-cards", cards))
    }
    doc = dict(
        parent=exp.signature,
        files=files,
        pack_sha=digest(DIR / "refill.train"),
        spares=len(extra),
        historical=len(hist),
        historical_fit_videos=sorted(fit_hist),
        audit_new=len(audit),
        audit_topics=dict(Counter(r["topic"] for r in audit)),
        reserve_cards=len(cards),
        target_positive=11200,
        method="fit spare texts only from existing DeepSeek/GLM fit prompts; retain family/flow mass, then original length bins where available; never relax topic or request exclusions",
    )
    if (DIR / "freeze.json").exists() and read(DIR / "freeze.json") != doc:
        raise ValueError("refill freeze changed")
    write_json(DIR / "freeze.json", doc)
    print("matched-size freeze", len(extra), len(hist), len(audit), len(cards), flush=True)


def split_rows(name, meta):
    data = gzip.decompress((DIR / (name + ".jsonl.gz")).read_bytes())
    if sha(data) != meta["files"][name]:
        raise ValueError("refill frozen rows changed")
    return [json.loads(s) for s in data.splitlines()]


def extend(exp):
    CAPACITY.mkdir(exist_ok=True)
    meta = read(DIR / "freeze.json")
    old = cohorts()
    fit = [r for r in old if r["role"] in ("fit_negative", "fit_positive")]
    spare = split_rows("fit", meta)
    pools = Counter((r["family"], r["flow"]) for r in fit if r["y"])
    needed = set()
    for banned in [set(NOVEL) | {t} for t in exp.m["topics"]] + [set(NOVEL)] + [{t} for t in NOVEL]:
        present = Counter(
            (fit[r["index"]]["family"], fit[r["index"]]["flow"])
            for r in exp.meta
            if r["role"] == "fit_positive" and not exp.purges[r["prompt"]] & banned
        )
        present.update(
            (r["family"], r["flow"]) for r in spare if r["y"] and not exp.purges[r["prompt"]] & banned
        )
        needed.update(k for k, n in pools.items() if present[k] < n)
    blocked = {r["group"] for r in fit if r["y"]}
    prior = (
        list(old)
        + exp.extra
        + exp.kimi
        + exp.cross
        + exp.reg
        + spare
        + split_rows("reserve-cards", meta)
        + split_rows("reserve-archive", meta)
    )
    for name in PANELS:
        prior += load_rows(R5, name, "digest")
    blocked.update(
        r["group"]
        for r in prior
        if r.get("y")
        and "group" in r
        and r.get("role") not in ("short", "adapt", "fit_positive", "recorded1067", None)
    )
    seen = {template(r["text"]) for r in prior}
    human = SNAP / "scratch/paradiseloop-review-600"
    review_groups = {v["group_sha"] for v in read(human / "coordinator-key.json")["cases"].values()}
    with zipfile.ZipFile(human / "paradiseloop-review-600.zip") as z:
        seen.update(
            template(visible_source_text(json.loads(s)["text"]))
            for s in z.read("review-A.jsonl").splitlines()
        )
    groups = defaultdict(set)
    extra = []
    with open_db(SNAP / "master.sqlite3") as db:
        for p, t in db.execute("""select distinct b.prompt_sha256,s.topic from synth_batches b join samples s
            on s.batch_ref=b.batch_pk where b.prompt_sha256 is not null and s.topic is not null"""):
            groups[p].add(topic_name(t))
        sql = """select s.text_sha,s.text,s.batch_ref,s.topic,s.generator_model,s.source_db,b.prompt_sha256 from samples s join synth_batches b
            on s.batch_ref=b.batch_pk where s.split='train' and s.is_eval_frozen=0 and s.origin_type='confirmed_synth_ai'
            and s.topic is not null and b.terminal='ok' and b.prompt_sha256 is not null and coalesce(s.tier_reason,'') not in
            ('plan_b_synth_pipeline_dump_purged','plan_b_synth_stripped_too_short') and (lower(s.generator_model) like '%deepseek%' or s.generator_model='glm-5.3')"""
        material = []
        for key, raw, b, t, m, src, p in db.execute(sql):
            f = "glm" if m == "glm-5.3" else "deepseek"
            flow = {"db3_synth_r01_150k": "old", "db4_synth_v04_250k": "new"}.get(src)
            if (
                (f, flow) in needed
                and b not in blocked
                and not groups[p] & set(NOVEL)
                and not reserve_source_batch(m, b)
                and sha(("s:" + m + "|" + b).encode()) not in review_groups
            ):
                material.append((hnum("r7-capacity|" + key), key, raw, b, t, p, f, flow))
        for _, key, raw, b, t, p, f, flow in sorted(material):
            text = visible_source_text(raw)
            sig = template(text)
            if len(text) < 4 or sig in seen:
                continue
            seen.add(sig)
            extra.append(
                dict(
                    group=b,
                    prompt=p,
                    topic=topic_name(t),
                    text=text,
                    text_sha=key,
                    y=1,
                    family=f,
                    flow=flow,
                    length=lengths(len(text)),
                )
            )
    if not extra:
        raise ValueError("supplemental prompt pool is empty")
    prior_archive = {r["group"] for r in old if r["role"] == "recorded1067"}
    # Historical GLM archive prompts may contribute different texts only. No GLM archive group
    # is used as a validation or regression group in R7; every prior visible template is excluded.
    for banned in [set(NOVEL) | {t} for t in exp.m["topics"]] + [set(NOVEL)] + [{t} for t in NOVEL]:
        covered = Counter(
            (fit[r["index"]]["family"], fit[r["index"]]["flow"])
            for r in exp.meta
            if r["role"] == "fit_positive" and not exp.purges[r["prompt"]] & banned
        )
        covered.update(
            (r["family"], r["flow"]) for r in spare + extra if r["y"] and not groups[r["prompt"]] & banned
        )
        if any(covered[k] < n for k, n in pools.items()):
            raise ValueError(f"insufficient matched capacity for {banned}: {covered}")
    write_pack(
        CAPACITY / "capacity.train",
        [r["text"] for r in extra],
        [1] * len(extra),
        [hnum("r5-group-oof|" + r["group"]) % 3 for r in extra],
        with_style=True,
    )
    doc = dict(
        files={"capacity": locked_rows(CAPACITY / "capacity.jsonl.gz", extra)},
        pack_sha=digest(CAPACITY / "capacity.train"),
        previously_evaluated_glm_prompt_count=len(prior_archive & {r["group"] for r in extra}),
        strata=sorted([list(k) for k in needed]),
        rows=len(extra),
        prompt_topics={p: sorted(groups[p]) for p in sorted({r["prompt"] for r in extra})},
    )
    if (CAPACITY / "capacity.json").exists() and read(CAPACITY / "capacity.json") != doc:
        raise ValueError("capacity freeze changed")
    write_json(CAPACITY / "capacity.json", doc)
    print("additional clean prompts", doc["strata"], doc["rows"], len(doc["prompt_topics"]), flush=True)


class Refill:
    def __init__(self, exp):
        self.exp = exp
        self.freeze = read(DIR / "freeze.json")
        if self.freeze["parent"] != exp.signature or digest(DIR / "refill.train") != self.freeze["pack_sha"]:
            raise ValueError("refill provenance mismatch")
        self.rows = split_rows("fit", self.freeze)
        self.bin = pack_records(DIR / "refill.train")
        self.original_pool_size = len(self.rows)
        self.capacity = read(CAPACITY / "capacity.json")
        if digest(CAPACITY / "capacity.train") != self.capacity["pack_sha"]:
            raise ValueError("capacity pack changed")
        exp.purges.update({p: set(v) for p, v in self.capacity["prompt_topics"].items()})
        raw = gzip.decompress((CAPACITY / "capacity.jsonl.gz").read_bytes())
        if sha(raw) != self.capacity["files"]["capacity"]:
            raise ValueError("capacity rows changed")
        self.rows.extend(json.loads(x) for x in raw.splitlines())
        self.bin.extend(pack_records(CAPACITY / "capacity.train"))
        self.arch = split_rows("reserve-archive", self.freeze)
        self.cards = split_rows("reserve-cards", self.freeze)
        self.src = [r for r in cohorts() if r["role"] in ("fit_negative", "fit_positive")]
        self.dev = [r for r in exp.dev if r["group"] not in set(self.freeze["historical_fit_videos"])]
        self.neg_history = [i for i, r in enumerate(self.rows) if not r["y"]]
        self.sig = sha(
            (
                exp.signature
                + digest(DIR / "freeze.json")
                + digest(CAPACITY / "capacity.json")
                + digest(Path(__file__))
            ).encode()
        )

    def fit(self, arm, banned, path, tmp):
        exp = self.exp

        def allowed(r):
            return not (banned & exp.purges[r["prompt"]])

        kept = [r for r in exp.meta if r["role"] == "fit_positive" and allowed(r)]
        missing = Counter()
        for r in exp.meta:
            if r["role"] != "fit_positive" or allowed(r):
                continue
            s = self.src[r["index"]]
            missing[s["family"], s["flow"], lengths(len(s["text"]))] += 1
        spares = []
        fallback = defaultdict(list)
        for i, r in enumerate(self.rows):
            if not r["y"] or not allowed(r):
                continue
            key = (r["family"], r["flow"], r["length"])
            if missing[key] > 0:
                spares.append(i)
                missing[key] -= 1
            else:
                fallback[key[:2]].append(i)
        redistributed = sum(missing.values())
        by_source = Counter()
        for (f, flow, _), n in missing.items():
            by_source[f, flow] += n
        for k, n in by_source.items():
            if len(fallback[k]) < n:
                raise ValueError(
                    f"insufficient clean replacement rows for {k}: {n} requested, {len(fallback[k])} available"
                )
            spares.extend(fallback[k][:n])
        if len(kept) + len(spares) != 11200:
            raise ValueError("positive sample target was missed")
        kimi = []
        if arm != "plain":
            kimi = balanced_draw(
                [r for r in exp.extra if r["role"] == "adapt" and allowed(r)], max(1, len(kept) // 5)
            )
        # Keep identical Kimi dose to the reduced-size R7 fit and restore only the purged background.
        replaced = {
            r["index"] for r in sorted(kept, key=lambda r: hnum("r7-replace|" + str(r["index"])))[: len(kimi)]
        }
        kept_ids = {r["index"] for r in kept} - replaced
        hist = self.neg_history if arm.endswith("history") else []
        negs = sorted(
            (r for r in exp.meta if r["role"] == "fit_negative"),
            key=lambda r: hnum("r7-swap-neg|" + str(r["index"])),
        )
        lost_neg = {r["index"] for r in negs[: len(hist)]}
        base = [
            r
            for r in exp.meta
            if r["index"] not in lost_neg and (r["role"] != "fit_positive" or r["index"] in kept_ids)
        ]
        extra = kimi + [r for r in exp.extra if r["role"] == "cal_refill"]
        blocks = (
            [exp.base[r["index"]] for r in base]
            + [self.bin[i] for i in spares + hist]
            + [exp.add[r["index"]] for r in extra]
        )
        write_records(tmp / "fit.train", blocks)
        lex = "weighted-hardness" if arm == "weighted-history" else "plain"
        subprocess.run(
            [str(exp.exe), "source", str(tmp / "fit.train"), str(path), "--threads", "2", "--lexical", lex],
            check=True,
            stdout=subprocess.PIPE,
        )
        groups = {r["group"] for r in base + extra} | {self.rows[i]["group"] for i in spares + hist}
        return dict(
            model_sha=digest(path),
            input_sha=digest(tmp / "fit.train"),
            positive=11200,
            negative=len(negs),
            kimi=len(kimi),
            spares=len(spares),
            other_clean_prompt_rows=sum(i >= self.original_pool_size for i in spares),
            historical=len(hist),
            redistributed_length_bins=redistributed,
            banned=sorted(banned),
        ), groups


def cv(e, shard):
    exp = e.exp
    folder = FOLDS
    folder.mkdir(exist_ok=True)
    sel = [r for r in exp.kimi if r["role"] == "select"]
    audit = [r for r in exp.kimi if r["role"] == "audit"]
    hist_dev = np.array([r["role"] in ("historical717", "old_risk_dev") for r in e.dev])
    with tempfile.TemporaryDirectory(dir=DIR) as td:
        tmp = Path(td)
        out = tmp / "out"
        model = tmp / "model"
        write_records(tmp / "cal", exp.cal)
        eval_pack(tmp / "neg", e.dev)
        for i, t in enumerate(exp.m["topics"]):
            if shard is not None and i % 3 != shard:
                continue
            file = folder / f"{i:02d}.json"
            sealed = folder / f"{i:02d}-sealed.npz"
            if file.exists():
                rec = read(file)
                if rec["signature"] != e.sig or rec["sealed_sha"] != digest(sealed):
                    raise ValueError("refill fold changed")
                continue
            rows = [r for r in sel + audit + e.arch if r["topic"] == t]
            n = sum(r["topic"] == t for r in sel)
            eval_pack(tmp / "cases", rows)
            table = {}
            projection = {}
            for arm in ARMS:
                receipt, _ = e.fit(arm, set(NOVEL) | {t}, model, tmp)
                cal = run_scores(exp.exe, "source", model, tmp / "cal", out, True).sum(axis=0).tolist()
                if cal[0] > 39 or cal[1] > 44:
                    raise ValueError("calibration overflow")
                fp = run_scores(exp.exe, "source", model, tmp / "neg", out, True, profile="recall")[:, 0]
                decisions = run_scores(exp.exe, "source", model, tmp / "cases", out, True, profile="recall")[
                    :, 0
                ]
                table[arm] = dict(
                    receipt=receipt,
                    cal=cal,
                    dev=[int(decisions[:n].sum()), n],
                    fp=int(fp.sum()),
                    neg=len(fp),
                    historical_fp=int(fp[hist_dev].sum()),
                    historical_n=int(hist_dev.sum()),
                )
                projection[arm] = decisions[n:]
            np.savez_compressed(sealed, **projection)
            write_json(file, dict(topic=t, signature=e.sig, arms=table, sealed_sha=digest(sealed)))
            print("refilled LOTO", i + 1, t, flush=True)


def lock(e):
    folds = [read(FOLDS / f"{i:02d}.json") for i in range(24)]
    if any(f["signature"] != e.sig for f in folds):
        raise ValueError("invalid refill selection folds")
    table = {}
    for a in ARMS:
        x = [f["arms"][a] for f in folds]
        rates = sorted(s["dev"][0] / s["dev"][1] for s in x)
        table[a] = dict(
            minimum=rates[0],
            bottom3=float(np.mean(rates[:3])),
            macro=float(np.mean(rates)),
            fp=sum(s["fp"] for s in x),
            n=sum(s["neg"] for s in x),
            historical_fp=sum(s["historical_fp"] for s in x),
        )
    eligible = [
        a
        for a, s in table.items()
        if s["fp"] * 4202 <= 44 * s["n"] and s["historical_fp"] <= table["plain"]["historical_fp"]
    ]
    if not eligible:
        raise ValueError("no refill recipe meets development risk")
    winner = max(
        eligible, key=lambda a: (table[a]["minimum"], table[a]["bottom3"], table[a]["macro"], -table[a]["fp"])
    )
    doc = dict(
        winner=winner,
        eligible=eligible,
        table=table,
        signature=e.sig,
        folds=[digest(FOLDS / f"{i:02d}.json") for i in range(24)],
    )
    if (DIR / "lock.json").exists() and read(DIR / "lock.json") != doc:
        raise ValueError("refill lock changed")
    write_json(DIR / "lock.json", doc)
    print("refill locked", winner, table, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "extend", "cv", "lock"))
    parser.add_argument("--shard", type=int, choices=range(3))
    args = parser.parse_args()
    exp = Experiment()
    if args.stage == "freeze":
        freeze(exp)
    elif args.stage == "extend":
        extend(exp)
    elif args.stage == "cv":
        cv(Refill(exp), args.shard)
    else:
        lock(Refill(exp))
