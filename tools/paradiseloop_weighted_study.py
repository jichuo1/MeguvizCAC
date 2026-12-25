"""Group-aware lexical training under the frozen source budgets; no extra inference features."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac.paradiseloop_recall import visible_source_text
from meguviz_cac.paradiseloop_precision import visible_predict
from tools.native_paradiseloop.training_io import (
    find_trainer,
    read_artifact,
    run_scores,
    score_texts,
    write_pack,
)
from tools.paradiseloop_boundary_study import NEG, PROFILES, WORK, counts, load_rows
from tools.paradiseloop_crossed_generate import read, sha
from tools.paradiseloop_native_train import WORK as NATIVE, DEFAULT_EXPORT, digest, export
from tools.paradiseloop_precision_holdout import MODELS, WORK as HELD
from tools.paradiseloop_recall_data import FLOW, SNAP, SNAP_SHA, WORK as COHORT
from tools.paradiseloop_recall_eval import paired_interval
from tools.paradiseloop_recheck import hnum, open_db, reserve_source_batch, template, write_json

ARMS = ("plain", "weighted", "balanced", "balanced-weighted", "hardness", "weighted-hardness")
REPORT = ROOT / "docs/evidence/paradiseloop-v1.4.0-weighted.json"
PANELS = ("evaluation", "decision-evaluation", "replication", "calibrated-evaluation")


def cohorts():
    return load_rows(COHORT, "cohort", "sha256") + load_rows(COHORT, "confirmation", "sha256")


def freeze(confirm=False):
    if digest(SNAP / "master.sqlite3") != SNAP_SHA:
        raise ValueError("frozen database changed")
    WORK.mkdir(parents=True, exist_ok=True)
    old = cohorts()
    excluded = {
        r["group"]
        for r in old
        if r["role"].startswith("fit_")
        or r["role"] in (*NEG, "scale_negative", "dev_positive", "calibration", "crossed200")
    }
    for panel in PANELS:
        old.extend(load_rows(HELD, panel, "digest"))
    if confirm:
        old.extend(load_rows(WORK, "fresh", "digest"))
    stem = "confirm" if confirm else "fresh"
    salt = "r6-confirm|" if confirm else "r6-fresh|"
    seen_groups = {r["group"] for r in old}
    seen = {template(r["text"]) for r in old}
    used_sha = {r["text_sha"] for r in old if "text_sha" in r}
    forms = SNAP / "scratch/paradiseloop-review-600"
    human_groups = {r["group_sha"] for r in read(forms / "coordinator-key.json")["cases"].values()}
    with zipfile.ZipFile(forms / "paradiseloop-review-600.zip") as z:
        seen.update(
            template(visible_source_text(json.loads(s)["text"]))
            for s in z.read("review-A.jsonl").splitlines()
        )
    rows = []

    def take(pool, role, family, flow, target, cap):
        per_group = Counter()
        start = len(rows)
        for _, _, key, raw, group in sorted(pool):
            if key in used_sha or group in excluded or per_group[group] >= cap:
                continue
            t = visible_source_text(raw)
            canon = template(t)
            if not canon or canon in seen:
                continue
            seen.add(canon)
            used_sha.add(key)
            per_group[group] += 1
            rows.append(
                dict(
                    text=t,
                    text_sha=key,
                    group=group,
                    y=int(role == "generated"),
                    role=role,
                    family=family,
                    flow=flow,
                    seen_eval_group=group in seen_groups,
                )
            )
            if len(rows) - start == target:
                break

    with open_db(SNAP / "master.sqlite3") as db:
        sql = """select s.text_sha,s.text,s.generator_model,s.source_db,s.batch_ref from samples s
                 join synth_batches b on b.batch_pk=s.batch_ref where s.origin_type='confirmed_synth_ai'
                 and s.split='train' and s.is_eval_frozen=0 and b.terminal='ok' and b.prompt_sha256 is not null
                 and s.generator_model in (?,?,?) and coalesce(s.tier_reason,'') not in
                 ('plan_b_synth_pipeline_dump_purged','plan_b_synth_stripped_too_short')"""
        by_cell = defaultdict(list)
        for key, raw, m, src, b in db.execute(sql, tuple(MODELS)):
            if (
                src in FLOW
                and b not in excluded
                and not reserve_source_batch(m, b)
                and sha(("s:" + m + "|" + b).encode()) not in human_groups
            ):
                by_cell[MODELS[m], FLOW[src]].append((b in seen_groups, hnum(salt + key), key, raw, b))
        for (family, flow), pool in sorted(by_cell.items()):
            take(pool, "generated", family, flow, 200, 10)
        for role, condition, n, cap in (
            ("current", "era_bucket='current_2026' and eff_ai_score<=30", 3000, 8),
            ("history", "posted_ts>0 and posted_ts<1609459200", 1000, 30),
            ("temporal", "posted_ts>=1609459200 and posted_ts<1669852800", 1200, 20),
        ):
            pool = []
            query = (
                """select text_sha,text,video_id from samples where origin_type='real_bili'
                       and split='train' and is_eval_frozen=0 and video_id is not null and """
                + condition
            )
            for key, raw, vid in db.execute(query):
                g = "v:" + vid
                if g not in excluded and sha(g.encode()) not in human_groups:
                    pool.append((g in seen_groups, hnum(salt + key), key, raw, g))
            take(pool, role, "", "", n, cap)
            excluded.update(r["group"] for r in rows if r["role"] == role)
    payload = b"".join(
        (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in rows
    )
    path = WORK / (stem + ".jsonl.gz")
    data_sha = sha(payload)
    if path.exists() and sha(gzip.decompress(path.read_bytes())) != data_sha:
        raise ValueError("existing R6 freeze conflicts")
    path.write_bytes(gzip.compress(payload, mtime=0))
    doc = dict(
        snapshot=SNAP_SHA,
        digest=data_sha,
        distinct_templates=len({template(r["text"]) for r in rows}),
        counts=dict(Counter(r["role"] for r in rows)),
        cells=dict(Counter(r["family"] + "/" + r["flow"] for r in rows if r["y"])),
        groups={
            k: len({r["group"] for r in rows if r["role"] == k}) for k in sorted({r["role"] for r in rows})
        },
        fresh_group_rows=dict(Counter(r["role"] for r in rows if not r["seen_eval_group"])),
    )
    write_json(WORK / (stem + ".json"), doc)
    print(stem, doc, flush=True)


def pack_rows(path, rows):
    write_pack(
        path,
        [r["text"] for r in rows],
        [r["y"] for r in rows],
        [5] * len(rows),
        with_style=True,
        scoring=True,
    )


def select():
    exe = find_trainer(ROOT)
    train = NATIVE / "source.train"
    receipt = read(train.with_suffix(".train.json"))
    fresh = read(WORK / "fresh.json")
    if receipt["snapshot"] != SNAP_SHA or digest(train) != receipt["input_sha256"]:
        raise ValueError("source training pack mismatch")
    rows = [r for r in cohorts() if r["role"] in (*NEG, "dev_positive")]
    roles, flows = (np.array([r[k] for r in rows]) for k in ("role", "flow"))
    textsizes = np.array([len(r["text"]) for r in rows])
    pack = WORK / "dev.train"
    pack_rows(pack, rows)
    reports, hashes = {}, {}
    for arm in ARMS:
        model = WORK / (arm + ".bin")
        subprocess.run(
            [str(exe), "source", str(train), str(model), "--lexical", arm, "--threads", "2"], check=True
        )
        hashes[arm] = digest(model)
        if (
            arm == "plain"
            and hashes[arm] != read(DEFAULT_EXPORT / "source-verified.json")["native_model_sha256"]
        ):
            raise ValueError("baseline did not reproduce")
        d, trace = run_scores(exe, "source", model, pack, WORK / "dev.score", True, True)
        reports[arm] = {
            name: dict(
                flow_tp={
                    f: int(d[(roles == "dev_positive") & (flows == f), j].sum()) for f in ("old", "new")
                },
                fp={k: int(d[roles == k, j].sum()) for k in NEG},
                sequence_positions=int(textsizes[trace[:, j]].sum()),
            )
            for j, name in enumerate(PROFILES)
        }

    def delta(arm, name):
        a, b = reports[arm][name], reports["plain"][name]
        return (
            sum(a["flow_tp"].values()) - sum(b["flow_tp"].values()),
            sum(b["fp"].values()) - sum(a["fp"].values()),
        )

    def eligible(arm):
        for name in PROFILES:
            a, b = reports[arm][name], reports["plain"][name]
            if min(delta(arm, name)) < 0 or any(a["fp"][k] > b["fp"][k] + 1 for k in NEG):
                return False
            if any(a["flow_tp"][k] < b["flow_tp"][k] - 1 for k in ("old", "new")):
                return False
        return True

    passed = [k for k in ARMS[1:] if eligible(k)]

    def rank(k):
        tp, fps = delta(k, "standard")
        return (tp + fps, tp, -reports[k]["standard"]["sequence_positions"])

    winner = max(passed or ARMS[1:], key=rank)
    doc = dict(
        snapshot=SNAP_SHA,
        train_sha=receipt["input_sha256"],
        fresh_sha=fresh["digest"],
        confirm_sha=read(WORK / "confirm.json")["digest"],
        development=reports,
        model_sha256=hashes,
        winner=winner,
        eligible=passed,
        acceptance="For both profiles require development pass; on fresh and R5 replay "
        "TP cannot decrease, current FP and combined historical FP cannot increase. "
        "A strict improvement on fresh current is required.",
    )
    write_json(WORK / "weighted-selection.json", doc)
    print("locked", winner, passed, reports[winner], reports["plain"], flush=True)


def verify():
    choice = read(WORK / "weighted-selection.json")
    if any(read(WORK / (k + ".json"))["digest"] != choice[k + "_sha"] for k in ("fresh", "confirm")):
        raise ValueError("holdout changed since selection")
    exe = find_trainer(ROOT)
    result = {}
    for panel, rows in (
        ("confirm", load_rows(WORK, "confirm", "digest")),
        ("fresh", load_rows(WORK, "fresh", "digest")),
        ("replay", load_rows(HELD, "calibrated-evaluation", "digest")),
        ("crossed", [r for r in cohorts() if r["role"] == "crossed200"]),
    ):
        pack = WORK / (panel + "-weighted.train")
        pack_rows(pack, rows)
        role, family, flow, group, y = (
            np.array([r[k] for r in rows]) for k in ("role", "family", "flow", "group", "y")
        )
        n = np.array([len(r["text"]) for r in rows])
        values = []
        for arm in ("plain", choice["winner"]):
            model = WORK / (arm + ".bin")
            if digest(model) != choice["model_sha256"][arm]:
                raise ValueError("locked weights changed")
            d, routes = run_scores(exe, "source", model, pack, WORK / "weighted-output.bin", True, True)
            scores = run_scores(exe, "source", model, pack, WORK / "weighted-output.bin")
            if (d[:, 0] & ~d[:, 1]).any() or not np.array_equal((scores >= 0) & (n > 0)[:, None], d):
                raise ValueError("dense/early or nested profiles disagree")
            values.append((d, routes))
        result[panel] = {}
        for j, name in enumerate(PROFILES):
            masks = {
                f + "/" + v: (family == f) & (flow == v)
                for f, v in sorted(set(zip(family[y == 1], flow[y == 1])))
            }
            if panel != "crossed":
                for neg in ("current", "history", "temporal"):
                    masks[neg] = np.isin(role, ("generated", neg))
                    masks[neg + "/negative_up_to_16"] = (role == neg) & (n <= 16)
            report = {}
            for k, mask in masks.items():
                d0, d1 = [v[0][:, j] for v in values]
                item = dict(
                    reference=counts(rows, mask, d0),
                    candidate=counts(rows, mask, d1),
                    sequence_positions=[int(n[mask & v[1][:, j]].sum()) for v in values],
                    saved_fp=int((mask & (y == 0) & d0 & ~d1).sum()),
                    new_fp=int((mask & (y == 0) & ~d0 & d1).sum()),
                )
                if y[mask].size and np.unique(y[mask]).size == 2:
                    item["paired_95"] = paired_interval(y[mask], group[mask], d0[mask], d1[mask])
                report[k] = item
            result[panel][name] = report
    passed = {k: choice["winner"] in choice["eligible"] for k in PROFILES}
    for panel in ("fresh", "replay", "confirm"):
        for name in PROFILES:
            s = result[panel][name]
            a, b = s["current"]["candidate"], s["current"]["reference"]
            hist = sum(s[k]["candidate"]["fp"] - s[k]["reference"]["fp"] for k in ("history", "temporal"))
            passed[name] &= a["tp"] >= b["tp"] and a["fp"] <= b["fp"] and hist <= 0
            if panel == "fresh":
                passed[name] &= a["tp"] > b["tp"] or a["fp"] < b["fp"]
            print(panel, name, "tp/fp", b["tp"], b["fp"], "->", a["tp"], a["fp"], "historical delta", hist)
    write_json(
        REPORT,
        dict(
            selection=choice,
            freeze=read(WORK / "fresh.json"),
            confirm=read(WORK / "confirm.json"),
            panels=result,
            passes_by_profile=passed,
            passes=all(passed.values()),
        ),
    )
    print("profile guards", passed)


def export_challenger():
    doc = read(REPORT)
    if not doc["passes_by_profile"]["recall"]:
        raise ValueError("the locked high-recall candidate did not pass")
    choice = doc["selection"]
    arm = choice["winner"]
    model = WORK / (arm + ".bin")
    if digest(model) != choice["model_sha256"][arm]:
        raise ValueError("locked challenger artifact mismatch")
    receipt = read(NATIVE / "source.train.json")
    if receipt["input_sha256"] != choice["train_sha"]:
        raise ValueError("challenger training receipt mismatch")
    rows = (
        load_rows(HELD, "calibrated-evaluation", "digest")
        + load_rows(WORK, "fresh", "digest")
        + load_rows(WORK, "confirm", "digest")
    )
    keys = [r["text_sha"] for r in rows]
    if len(set(keys)) != len(rows):
        raise ValueError("overlapping source verification texts")
    raw = {}
    with open_db(SNAP / "master.sqlite3") as db:
        for start in range(0, len(keys), 400):
            part = keys[start : start + 400]
            placeholders = ",".join("?" for _ in part)
            raw.update(
                db.execute(
                    f"select text_sha,text from samples where split='train' and is_eval_frozen=0 and text_sha in ({placeholders})",
                    part,
                )
            )
    originals = [raw[k] for k in keys]
    visible = [visible_source_text(t) for t in originals]
    if visible != [r["text"] for r in rows]:
        raise ValueError("raw text replay differs from research input")
    profile = read_artifact(model)["recall"]
    with threadpool_limits(limits=2):
        expected = visible_predict(profile, visible)
        fast = visible_predict(profile, visible, actions_only=True)
    exe = find_trainer(ROOT)
    scores = score_texts(exe, "source", model, originals, False, WORK, profile="recall")[:, 0]
    actions, routes, _ = score_texts(
        exe, "source", model, originals, True, WORK, trace=True, profile="recall"
    )
    drift = float(np.max(np.abs(scores - [r["score"] for r in expected])))
    if (
        drift > 1e-8
        or not np.array_equal(actions[:, 0], [r["alert"] for r in expected])
        or not np.array_equal(actions[:, 0], [r["alert"] for r in fast])
        or not np.array_equal(routes[:, 0], [r["route"] == "sequence" for r in fast])
    ):
        raise ValueError("exported host and standalone C++ scores diverged")
    dest = ROOT / "artifacts/v1.4.0-weighted"
    manifest = export("source", model, dest, dict(**receipt, lexical_fit=arm))
    doc["research_export"] = dict(
        native_file=manifest["native_file"],
        sha256=digest(model),
        profile="recall",
        raw_replay_rows=len(rows),
        action_flips=0,
        route_flips=0,
        max_score_drift=drift,
    )
    write_json(REPORT, doc)
    print("explicit research bundle", dest / manifest["native_file"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "freeze-confirm", "select", "verify", "export"))
    {
        "freeze": freeze,
        "freeze-confirm": lambda: freeze(True),
        "select": select,
        "verify": verify,
        "export": export_challenger,
    }[p.parse_args().action]()
