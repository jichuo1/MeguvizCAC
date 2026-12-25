"""Verify both exported profiles against original SQLite text, dense scoring, and exact early exits."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac.paradiseloop_recall import SourceDetector, visible_source_text
from tools.paradiseloop_precision_exits import CALIBRATED_ARTIFACT, apply, components
from tools.paradiseloop_precision_study import NEXT
from tools.paradiseloop_precision_holdout import WORK
from tools.paradiseloop_recall_data import SNAP, BUNDLES, unpack
from tools.paradiseloop_recall_eval import default_source_bundle
from tools.paradiseloop_recheck import open_db, write_json
from tools.paradiseloop_crossed_generate import read, sha


def checks(out):
    report = read(ROOT / "docs/evidence/paradiseloop-v1.4.0-precision-final.json")
    prior = read(ROOT / "docs/evidence/paradiseloop-v1.4.0-recall-refinement.json")
    assert prior["profiles"]["standard"]["bundle"]["sha256"] == sha(
        (BUNDLES / "source-recall-v140.joblib").read_bytes()
    )
    files = ("evaluation", "decision-evaluation", "replication", "calibrated-evaluation")
    cases = {f: unpack(WORK / (f + ".jsonl.gz")) for f in files}
    previous = set()
    for f in files:
        keys = {r["text_sha"] for r in cases[f]}
        assert len(keys) == len(cases[f]) and keys.isdisjoint(previous)
        previous |= keys
    rows = cases["calibrated-evaluation"]
    dbtexts = {}
    keys = [r["text_sha"] for r in rows]
    with open_db(SNAP / "master.sqlite3") as db:
        for off in range(0, len(keys), 300):
            chunk = keys[off : off + 300]
            params = ",".join("?" for _ in chunk)
            dbtexts.update(
                {
                    r[0]: r[1]
                    for r in db.execute(
                        f"select text_sha,text from samples where split='train' and is_eval_frozen=0 and text_sha in ({params})",
                        chunk,
                    )
                }
            )
    raw = [dbtexts[k] for k in keys]
    assert [visible_source_text(t) for t in raw] == [r["text"] for r in rows]
    roles = np.array([r["role"] for r in rows])
    default = SourceDetector(default_source_bundle("standard"))
    anchor, seq, support, _ = components(joblib.load(NEXT / "source-standard.joblib"), rows)
    legacy = SourceDetector(BUNDLES / "source-recall-v140.joblib")
    incumbent = legacy.predict_actions(raw)
    gen = roles == "generated"
    old_alert = np.array([r["alert"] for r in incumbent])
    fp = {k: int(old_alert[roles == k].sum()) for k in ("current", "history", "temporal")}
    summary = {}
    stored = {}
    for key, mode in (("standard", "standard"), ("higher_recall", "recall")):
        prof = report["profiles"][key]
        bundle = default_source_bundle(mode)
        assert bundle.parent == CALIBRATED_ARTIFACT and sha(bundle.read_bytes()) == prof["bundle"]["sha256"]
        detector = SourceDetector(bundle)
        dense = detector.predict(raw)
        fast = detector.predict_actions(raw)
        actions = np.array([r["alert"] for r in fast])
        stored[key] = actions
        assert np.array_equal(actions, [r["alert"] for r in dense])
        independent = apply(prof["rule"], anchor, seq, support)[0]
        raw_drift = float(np.max(np.abs(independent - np.array([r["score"] for r in dense]))))
        assert raw_drift < 1e-8 and np.array_equal(actions, independent >= 0)
        for tag in ("current", "history", "temporal"):
            m = prof["suites"]["final_" + tag]
            assert (m["candidate"]["tp"], m["candidate"]["fp"]) == (
                int(actions[gen].sum()),
                int(actions[roles == tag].sum()),
            )
            if key == "standard":
                assert (m["incumbent"]["tp"], m["incumbent"]["fp"]) == (int(old_alert[gen].sum()), fp[tag])
        near = np.argsort(np.abs([r["score"] for r in dense]))[:18]
        alone = [detector.predict([raw[i]])[0] for i in near]
        drift = max(abs(q["score"] - dense[i]["score"]) for q, i in zip(alone, near))
        assert drift < 1e-8 and all(q["alert"] == dense[i]["alert"] for q, i in zip(alone, near))
        sentinels = ["", " ", "👋", "回复 @甲 :\u200b测试[doge]？", "甲" * 8193]
        assert [r["alert"] for r in detector.predict(sentinels)] == [
            r["alert"] for r in detector.predict_actions(sentinels)
        ]
        assert not detector.predict([""])[0]["alert"]
        summary[key] = dict(
            raw_rows=len(raw),
            fast_dense_flips=0,
            maximum_near_threshold_batch_drift=drift,
            raw_vs_offline_full_score_max_error=raw_drift,
            sequence_invocations=dict(Counter(r["route"] for r in fast)),
            sha256=sha(bundle.read_bytes()),
        )
    assert not (stored["standard"] & ~stored["higher_recall"]).any()
    rng = np.random.default_rng(145099)
    picks = np.concatenate(
        (
            rng.choice(np.flatnonzero(gen), 48, replace=False),
            rng.choice(np.flatnonzero(roles == "current"), 144, replace=False),
        )
    )
    rng.shuffle(picks)
    sample = [raw[i] for i in picks]
    calls = {
        "incumbent": legacy.predict_actions,
        "dense": default.predict,
        "certified_actions": default.predict_actions,
    }
    for fun in calls.values():
        fun(sample[:12])
    timing = {k: [] for k in calls}
    names = list(calls)
    for i, t in enumerate(sample):
        order = names[i % 3 :] + names[: i % 3]
        for k in order:
            start = perf_counter()
            calls[k]([t])
            timing[k].append((perf_counter() - start) * 1000)
    bench = {}
    for k, v in timing.items():
        batch = []
        for _ in range(5):
            start = perf_counter()
            for off in range(0, len(sample), 32):
                calls[k](sample[off : off + 32])
            batch.append(len(sample) / (perf_counter() - start))
        bench[k] = dict(
            p50_ms=float(np.median(v)),
            p95_ms=float(np.quantile(v, 0.95)),
            batch32_rows_per_sec=float(np.median(batch)),
        )
    srcs = (
        "meguviz_cac/paradiseloop_precision.py",
        "meguviz_cac/paradiseloop_sequence.py",
        "tools/paradiseloop_precision_train.py",
        "tools/paradiseloop_precision_study.py",
        "tools/paradiseloop_precision_exits.py",
        "tools/paradiseloop_precision_holdout.py",
        "tools/paradiseloop_precision_promo.py",
        "meguviz_cac/paradiseloop_recall.py",
        "tools/paradiseloop_recall_eval.py",
    )
    write_json(
        out,
        dict(
            raw_sha_overlap_between_new_panels=0,
            total_distinct_raw_rows=len(previous),
            profiles=summary,
            standard_alerts_retained_in_high_profile=True,
            host_batch1_n=len(sample),
            cpu_benchmark=bench,
            source_sha256={p: sha((ROOT / p).read_bytes()) for p in srcs},
        ),
    )
    print(summary, bench)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "docs/evidence/paradiseloop-v1.4.0-precision-qa.json")
    with threadpool_limits(limits=1):
        checks(p.parse_args().out)
