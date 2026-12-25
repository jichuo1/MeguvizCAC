"""Paired host benchmarks for exact single-profile decisions, context reuse and raw preparation."""

import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import unicodedata
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac.paradiseloop_recall import visible_source_text
from meguviz_cac.v11_features import extract_style_features_56d
from tools import paradiseloop_pilot as pilot, paradiseloop_recheck as base
from tools.native_paradiseloop.training_io import (
    find_trainer,
    run_scores,
    score_joint_texts,
    score_texts,
    write_pack,
)
from tools.paradiseloop_boundary_study import WORK, load_rows
from tools.paradiseloop_native_train import WORK as NATIVE, digest, prepare
from tools.paradiseloop_precision_holdout import WORK as HELD
from tools.paradiseloop_recall_data import SNAP, SNAP_SHA
from tools.paradiseloop_recheck import write_json

REPORT = ROOT / "docs/evidence/paradiseloop-v1.4.0-serving.json"
BASE_SHA = "8b397f4437df32e4950dd50bf4619123fd98e25109b76ec74adf1cde1f1e16d3"


def paired(items, old, new, check):
    times = [[], []]
    for i, item in enumerate(items):
        pair = [None, None]
        for arm in (0, 1) if i % 2 == 0 else (1, 0):
            start = perf_counter()
            pair[arm] = (old, new)[arm](item)
            times[arm].append((perf_counter() - start) * 1000)
        check(*pair)

    def summary(v):
        return dict(p50_ms=float(np.median(v)), p95_ms=float(np.percentile(v, 95)))

    return dict(
        pairs=len(items),
        old=summary(times[0]),
        new=summary(times[1]),
        median_paired_ratio=float(np.median(np.asarray(times[0]) / times[1])),
    )


def heavy_normalize(text):
    return unicodedata.normalize("NFKC", extract_style_features_56d(text)[0]).casefold().strip()


def original_promo_pack(path):
    from tools.paradiseloop_coverage import load_full

    if digest(SNAP / "master.sqlite3") != SNAP_SHA:
        raise ValueError("snapshot mismatch")
    with patch.object(base, "ROOT", SNAP), patch.object(pilot, "normalize_text", heavy_normalize):
        texts, labels, groups, sets, _ = load_full(SNAP / "master.sqlite3")
    y = labels[:, 1]
    fit = sets["train"]
    cal = [i for i in sets["select"] if y[i] == 0 and base.hnum("r4-promo-develop|" + groups[i]) % 2]
    ids = np.r_[fit, np.asarray(cal, int)]
    gid = {g: i for i, g in enumerate(sorted(set(groups[ids])))}
    write_pack(
        path,
        [texts[i] for i in ids],
        np.maximum(y[ids], 0),
        np.r_[(y[fit] < 0).astype(int), np.full(len(cal), 4)],
        groups=[gid[groups[i]] for i in ids],
    )
    return digest(path)


def run(old_exe):
    new_exe = find_trainer(ROOT)
    if digest(old_exe) != BASE_SHA:
        raise ValueError("baseline executable hash must match the native migration receipt")
    rows = [
        r for r in load_rows(HELD, "calibrated-evaluation", "digest") if r["role"] in ("current", "generated")
    ]
    keys = [r["text_sha"] for r in rows]
    raw = {}
    with base.open_db(SNAP / "master.sqlite3") as db:
        for start in range(0, len(keys), 400):
            ix = keys[start : start + 400]
            sql = (
                "select text_sha,text from samples where split='train' and is_eval_frozen=0 and text_sha in ("
                + ",".join("?" for _ in ix)
                + ")"
            )
            raw.update(db.execute(sql, ix))
    originals = [raw[k] for k in keys]
    assert [visible_source_text(t) for t in originals] == [r["text"] for r in rows]
    source, promo = (NATIVE / (s + ".model") for s in ("source", "promo"))
    report = dict(
        snapshot=SNAP_SHA,
        baseline_exe=BASE_SHA,
        new_exe=digest(new_exe),
        source_model=digest(source),
        promo_model=digest(promo),
        latency={},
    )
    rng = np.random.default_rng(140627)

    def exact(a, b):
        np.testing.assert_array_equal(a, b)

    with tempfile.TemporaryDirectory(dir=WORK) as td:
        tmp = Path(td)
        out = tmp / "scored"
        replay = NATIVE / "source-eval.bin"
        qa = {}
        for actions in (False, True):
            reference, routes = run_scores(old_exe, "source", source, replay, out, actions, True)
            both, br = run_scores(new_exe, "source", source, replay, out, actions, True)
            exact(reference, both)
            exact(routes, br)
            audit = {}
            for j, profile in enumerate(("standard", "recall")):
                scores, flags = run_scores(new_exe, "source", source, replay, out, actions, True, profile)
                exact(reference[:, j], scores[:, 0])
                exact(routes[:, j], flags[:, 0])
            for name in ("both", "standard", "recall"):
                cmd = [str(new_exe), "score-source", str(source), str(replay), str(out), "--work"]
                if actions:
                    cmd.append("--actions-only")
                if name != "both":
                    cmd += ["--profile", name]
                audit[name] = json.loads(subprocess.check_output(cmd))
            qa["actions" if actions else "scores"] = dict(
                rows=len(reference),
                both_profiles_exact=True,
                single_profiles_exact=True,
                routes_exact=True,
                work=audit,
            )
        report["replay"] = qa

        def raw_source(exe, samples, profile=None):
            return score_texts(exe, "source", source, samples, True, tmp, profile=profile)[:, 0]

        def raw_promo_old(samples):
            with patch.object(base, "normalize", heavy_normalize):
                return score_texts(old_exe, "promo", promo, samples, False, tmp)

        def raw_promo_new(samples):
            return score_texts(new_exe, "promo", promo, samples, False, tmp)

        def independent_heads(samples, actions):
            return (
                score_texts(new_exe, "source", source, samples, actions, tmp),
                score_texts(new_exe, "promo", promo, samples, actions, tmp),
            )

        def joint_heads(samples, actions):
            return score_joint_texts(new_exe, source, promo, samples, actions, tmp)

        def same_heads(separate, joint):
            for left, right in zip(separate, joint, strict=True):
                exact(left, right)

        for actions in (False, True):
            sour, pr, work = score_joint_texts(new_exe, source, promo, originals, actions, tmp, measure=True)
            same_heads(independent_heads(originals, actions), (sour, pr))
        report["joint"] = dict(
            raw_rows=len(originals),
            exact_scores=True,
            exact_actions=True,
            work=work,
            long_rows=sum(len(base.normalize(t)) > 128 for t in originals),
            separate_lexical_positions=work["full_positions"] + work["source_positions"],
            joint_lexical_positions=work["full_positions"]
            + work["source_positions"]
            - work["shared_positions"],
        )
        for task, old, new in (
            (
                "source",
                lambda samples: raw_source(old_exe, samples),
                lambda samples: raw_source(new_exe, samples, "standard"),
            ),
            ("promo", raw_promo_old, raw_promo_new),
        ):
            for size, repeats in ((1, 120), (64, 60)):
                items = [
                    [originals[i] for i in rng.choice(len(rows), size, replace=False)]
                    for _ in range(repeats + 2)
                ]
                for warmup in items[:2]:
                    exact(old(warmup), new(warmup))
                report["latency"][task + "_raw_batch" + str(size)] = paired(items[2:], old, new, exact)
        for size, repeats in ((1, 80), (64, 50)):
            items = [
                [originals[i] for i in rng.choice(len(rows), size, replace=False)] for _ in range(repeats + 2)
            ]
            old = partial(independent_heads, actions=True)
            new = partial(joint_heads, actions=True)
            for warmup in items[:2]:
                same_heads(old(warmup), new(warmup))
            report["latency"]["joint_raw_batch" + str(size)] = paired(items[2:], old, new, same_heads)

        def packed(exe, profile):
            return run_scores(exe, "source", source, replay, out, True, profile=profile)[:, 0]

        report["latency"]["source_packed_full_replay"] = paired(
            range(9), lambda _: packed(old_exe, None), lambda _: packed(new_exe, "standard"), exact
        )

        def train_source(exe):
            subprocess.run(
                [str(exe), "source", str(NATIVE / "source.train"), str(tmp / "retrained"), "--threads", "2"],
                capture_output=True,
                check=True,
            )
            return digest(tmp / "retrained")

        report["latency"]["source_plain_fit_and_digest"] = paired(
            range(5), lambda _: train_source(old_exe), lambda _: train_source(new_exe), exact
        )

        def new_pack(_):
            return prepare("promo", tmp / "new.train")["input_sha256"]

        def compare_packs(a, b):
            if a != b or b != digest(NATIVE / "promo.train"):
                raise ValueError("training pack differs")

        report["latency"]["promotion_preparation"] = paired(
            range(4), lambda _: original_promo_pack(tmp / "old.train"), new_pack, compare_packs
        )
        report["promotion_pack_sha256"] = digest(NATIVE / "promo.train")
    write_json(REPORT, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-exe", type=Path, default=WORK / "pl_train_before.exe")
    run(p.parse_args().baseline_exe)
