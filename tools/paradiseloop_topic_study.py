"""Fit group-purged leave-one-topic-out source models and lock the choice before opening audit outcomes."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.native_paradiseloop.training_io import find_trainer, run_scores, write_pack
from tools.paradiseloop_native_train import WORK as NATIVE, digest
from tools.paradiseloop_recheck import hnum, write_json
from tools.paradiseloop_topic_data import WORK, NOVEL, pack_records, restore_rows, write_records
from tools.paradiseloop_crossed_generate import read, sha

# Each recipe describes new examples, the lexical fit, and the short share of the FIRST exit budget.
# The complete model is independently calibrated at the original 39/44-alert budgets in every fit.
ARMS = {
    "plain": ("original", "plain", None),
    "weighted": ("original", "weighted-hardness", None),
    "plain65": ("original", "plain", 65),
    "kimi": ("kimi", "plain", None),
    "kimi-weighted": ("kimi", "weighted-hardness", None),
    "kimi45": ("kimi", "plain", 45),
    "replay": ("mixed", "plain", None),
    "replay65": ("mixed", "plain", 65),
    "replay80": ("mixed", "plain", 80),
}
REPORT = ROOT / "docs/evidence/paradiseloop-v1.4.0-topic.json"
FINAL = ROOT / "artifacts/v1.4.0-topic"


def balanced_draw(rows, quota):
    cells = defaultdict(list)
    for r in rows:
        length = len(r["text"])
        cells[r["topic"], 0 if length <= 16 else 1 if length <= 32 else 2].append(r)
    for cell in cells.values():
        cell.sort(key=lambda r: hnum("r7-replay|" + r["text_sha"]))
    chosen = []
    for level in range(max(map(len, cells.values()), default=0)):
        for key in sorted(cells):
            if level < len(cells[key]):
                chosen.append(cells[key][level])
                if len(chosen) == quota:
                    return chosen
    return chosen


class Experiment:
    def __init__(self):
        self.m = read(WORK / "freeze.json")
        self.exe = find_trainer(ROOT)
        self.meta = restore_rows("source", self.m)
        self.extra = restore_rows("additional", self.m)
        self.kimi = restore_rows("kimi", self.m)
        self.dev = restore_rows("dev_negative", self.m)
        self.cross = restore_rows("crossed", self.m)
        self.reg = restore_rows("regression", self.m)
        s = NATIVE / "source.train"
        if digest(s) != self.m["source_sha"] or digest(WORK / "additional.train") != self.m["extra_sha"]:
            raise ValueError("source input pack changed")
        self.base = pack_records(s)
        self.add = pack_records(WORK / "additional.train")
        for i, r in enumerate(self.extra):
            r["index"] = i
        self.purges = {p: set(v) for p, v in self.m["prompt_topics"].items()}
        self.cal = [self.base[r["index"]] for r in self.meta if r["role"] == "calibration"]
        self.cal += [self.add[r["index"]] for r in self.extra if r["role"] == "cal_refill"]
        if len(self.cal) != 4202:
            raise ValueError("calibration denominator changed")
        self.signature = sha(
            json.dumps(
                [
                    self.m["files"],
                    ARMS,
                    self.m["source_sha"],
                    self.m["extra_sha"],
                    self.m["prompt_topics"],
                    digest(self.exe),
                    digest(Path(__file__)),
                    digest(Path(__file__).with_name("paradiseloop_topic_data.py")),
                ],
                sort_keys=True,
            ).encode()
        )

    def fit(self, arm, banned, dest, tmp):
        pool, lex, share = ARMS[arm]

        def safe(r):
            return not self.purges[r["prompt"]].intersection(banned)

        pos = [r for r in self.meta if r["role"] == "fit_positive" and safe(r)]
        pos.sort(key=lambda r: hnum("r7-replace|" + str(r["index"])))
        added = []
        if pool != "original":
            added += balanced_draw(
                [r for r in self.extra if r["role"] == "adapt" and safe(r)], max(1, len(pos) // 5)
            )
        if pool == "mixed":
            added += balanced_draw(
                [r for r in self.extra if r["role"] == "short" and safe(r)], max(1, len(pos) // 6)
            )
        remove = {r["index"] for r in pos[: len(added)]}
        kept_ids = {r["index"] for r in pos if r["index"] not in remove}
        kept = [r for r in self.meta if r["role"] != "fit_positive" or r["index"] in kept_ids]
        extra = added + [r for r in self.extra if r["role"] == "cal_refill"]
        packed = [self.base[r["index"]] for r in kept] + [self.add[r["index"]] for r in extra]
        train_prompts = {r["prompt"] for r in kept + extra if r["prompt"]}
        if any(self.purges[p] & banned for p in train_prompts) or len(kept_ids) + len(added) != len(pos):
            raise ValueError("purge or equal positive sample budget failed")
        path = tmp / "fold.train"
        write_records(path, packed)
        cmd = [str(self.exe), "source", str(path), str(dest), "--threads", "2", "--lexical", lex]
        if share is not None:
            cmd += ["--short-share", str(share)]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
        receipt = dict(
            positive=len(pos),
            negative=sum(r["role"] == "fit_negative" for r in kept),
            scale=sum(r["role"] == "scale_negative" for r in kept),
            calibration=len(self.cal),
            added=dict(Counter(r["role"] for r in added)),
            groups=len(train_prompts),
            train_sha=digest(path),
            model_sha=digest(dest),
            banned=sorted(banned),
        )
        return receipt, train_prompts


def eval_pack(path, rows):
    write_pack(
        path,
        [r["text"] for r in rows],
        [r["y"] for r in rows],
        [5] * len(rows),
        with_style=True,
        scoring=True,
    )


def per_topic(rows, mask, d):
    result = {}
    for t in sorted({r["topic"] for r, yes in zip(rows, mask) if yes}):
        ids = [i for i, r in enumerate(rows) if mask[i] and r["topic"] == t]
        result[t] = dict(n=len(ids), tp=int(d[ids].sum()), groups=len({rows[i]["group"] for i in ids}))
    return result


def rank(arms, table):
    def key(arm):
        x = table[arm]
        rates = sorted(v["tp"] / v["n"] for v in x["topics"].values())
        if not rates:
            raise ValueError("empty validation objective")
        return (
            rates[0],
            float(np.mean(rates[:3])),
            float(np.mean(rates)),
            x["short_recall"],
            -x["fp"],
            -x["work"],
        )

    eligible = [a for a in arms if table[a]["fp"] <= (44 * table[a]["negatives"]) // 4202]
    if not eligible:
        raise ValueError("no candidate within the development false-alert budget")
    return max(eligible, key=key)


def cross_validate(exp, shard=None):
    folder = WORK / "folds"
    folder.mkdir(exist_ok=True)
    roles = np.array([r["role"] for r in exp.kimi])
    lengths = np.array([len(r["text"]) for r in exp.kimi])
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        tmp = Path(td)
        kp = tmp / "kimi.train"
        npack = tmp / "dev.train"
        cpack = tmp / "cal.train"
        eval_pack(kp, exp.kimi)
        eval_pack(npack, exp.dev)
        write_records(cpack, exp.cal)
        for i, topic in enumerate(exp.m["topics"]):
            if shard is not None and i % 3 != shard:
                continue
            path = folder / (f"{i:02d}.json")
            sealed = folder / (f"{i:02d}-audit.npz")
            if path.exists():
                prior = read(path)
                if (
                    prior["signature"] != exp.signature
                    or prior["topic"] != topic
                    or digest(sealed) != prior["sealed_sha"]
                ):
                    raise ValueError("incompatible fold receipts; use a distinct research revision")
                continue
            banned = set(NOVEL) | {topic}
            target = np.array([r["topic"] == topic for r in exp.kimi])
            inner = np.array(
                [r["role"] == "select" and not (exp.purges[r["prompt"]] & banned) for r in exp.kimi]
            )
            usable = {
                t
                for t, v in per_topic(exp.kimi, inner, np.zeros(len(inner), bool)).items()
                if v["n"] >= 8 and v["groups"] >= 2
            }
            inner &= np.array([r["topic"] in usable for r in exp.kimi])
            held = target & (roles == "select")
            audit = np.flatnonzero(target & (roles == "audit"))
            if not held.any() or not len(audit) or len(usable) < 5:
                raise ValueError(f"insufficient grouped topic coverage in {topic}")
            table = {}
            projections = {}
            for arm in ARMS:
                model = tmp / "source.bin"
                receipt, _ = exp.fit(arm, banned, model, tmp)
                ca = run_scores(exp.exe, "source", model, cpack, tmp / "out", True).sum(axis=0).tolist()
                if any(a > b for a, b in zip(ca, [39, 44])):
                    raise ValueError("fixed calibration budget exceeded")
                d, route = run_scores(exp.exe, "source", model, kp, tmp / "out", True, True)
                neg = run_scores(exp.exe, "source", model, npack, tmp / "out", True)[:, 1]
                high = d[:, 1]
                projections[arm] = high[audit]
                short = inner & (lengths <= 16)
                table[arm] = dict(
                    receipt=receipt,
                    cal=ca,
                    fp=int(neg.sum()),
                    negatives=len(neg),
                    topics=per_topic(exp.kimi, inner, high),
                    short_recall=float(high[short].mean()) if short.any() else 0.0,
                    work=int(lengths[inner & route[:, 1]].sum()),
                    held_dev=per_topic(exp.kimi, held, high)[topic],
                    held_short=[int(high[held & (lengths <= 16)].sum()), int((held & (lengths <= 16)).sum())],
                    held_work=int(lengths[held & route[:, 1]].sum()),
                )
            nested = rank(ARMS, table)
            # Audit decisions are sealed. Both local and deployment selectors read only development summaries.
            np.savez_compressed(sealed, indices=audit, **projections)
            write_json(
                path,
                dict(
                    signature=exp.signature,
                    topic=topic,
                    nested=nested,
                    arms=table,
                    sealed_sha=digest(sealed),
                    inner_topics=len(usable),
                    inner_rows=int(inner.sum()),
                ),
            )
            print(
                "LOTO", i + 1, "/ 24", topic, "selected", nested, "dev", table[nested]["held_dev"], flush=True
            )


def lock(exp):
    folds = [read(WORK / "folds" / (f"{i:02d}.json")) for i in range(len(exp.m["topics"]))]
    if any(f["signature"] != exp.signature for f in folds):
        raise ValueError("inconsistent LOTO runs")
    table = {}
    for arm in ARMS:
        blocks = [f["arms"][arm] for f in folds]
        short = np.sum([b["held_short"] for b in blocks], axis=0)
        table[arm] = dict(
            topics={f["topic"]: b["held_dev"] for f, b in zip(folds, blocks)},
            short_recall=float(short[0] / max(1, short[1])),
            work=sum(b["held_work"] for b in blocks),
            fp=sum(b["fp"] for b in blocks),
            negatives=sum(b["negatives"] for b in blocks),
        )
    winner = rank(ARMS, table)
    doc = dict(
        signature=exp.signature,
        winner=winner,
        table=table,
        fold_receipts=[digest(WORK / "folds" / (f"{i:02d}.json")) for i in range(len(folds))],
        selection="largest minimum of 24 archive development recalls, then bottom-three mean, macro, short recall, negative alerts and sequence work; 44/4202 fixed",
        promotion="require strictly improved archive audit minimum and controlled five-topic minimum against both incumbents, at least 41/50 controlled Kimi, and no additional contemporary or pooled historical alerts vs original recall",
    )
    path = WORK / "locked.json"
    if path.exists() and read(path) != doc:
        raise ValueError("selection lock changed")
    write_json(path, doc)
    print(
        "locked",
        winner,
        {a: min(v["tp"] / v["n"] for v in d["topics"].values()) for a, d in table.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("cv", "lock"))
    p.add_argument("--shard", type=int, choices=range(3), help="one of three independent fold workers")
    args = p.parse_args()
    if args.stage == "cv":
        cross_validate(Experiment(), args.shard)
    else:
        lock(Experiment())
