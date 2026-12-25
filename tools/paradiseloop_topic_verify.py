"""Open the R7 audit predictions, replay the regression panels and time the locked native recipe."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac.paradiseloop_precision import visible_predict
from meguviz_cac.paradiseloop_recall import visible_source_text
from tools.native_paradiseloop.training_io import read_artifact, run_scores, score_joint_texts, score_texts
from tools.paradiseloop_crossed_generate import read
from tools.paradiseloop_native_train import digest, export, manifest_model, DEFAULT_EXPORT
from tools.paradiseloop_recheck import hnum, open_db, write_json
from tools.paradiseloop_topic_data import NOVEL, SNAP, SNAP_SHA, WORK, write_records
from tools.paradiseloop_topic_study import Experiment, FINAL, REPORT, eval_pack

SPEED = ROOT / "docs/evidence/paradiseloop-v1.4.0-topic-serving.json"


def lock_record(exp):
    lock = read(WORK / "locked.json")
    if lock["signature"] != exp.signature:
        raise ValueError("selection signature mismatch")
    return lock


def transfer_lock(exp):
    # A secondary selection uses the five old fact cards only. Every card is scored by its own
    # archive fold, which removed that topic and all five new topics from fitting and calibration.
    primary = lock_record(exp)
    table = primary["table"]
    floor = {k: min(v["tp"] / v["n"] for v in arm["topics"].values()) for k, arm in table.items()}
    best = floor[primary["winner"]]
    shortlist = [
        k
        for k, v in floor.items()
        if v >= max(floor["plain"], floor["weighted"], best - 0.03)
        and table[k]["fp"] <= (44 * table[k]["negatives"]) // 4202
    ]
    if not shortlist:
        shortlist = [primary["winner"]]
    seen = [r for r in exp.cross if r["family"] == "kimi" and r["cell"].endswith("_seen")]
    statistics = {k: {} for k in shortlist}
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        tmp = Path(td)
        for t in sorted({r["topic"] for r in seen}):
            these = [dict(r, y=1) for r in seen if r["topic"] == t]
            eval_pack(tmp / "cards", these)
            i = exp.m["topics"].index(t)
            fold = read(WORK / "folds" / f"{i:02d}.json")
            for arm in shortlist:
                receipt, _ = exp.fit(arm, set(NOVEL) | {t}, tmp / "model", tmp)
                if receipt != fold["arms"][arm]["receipt"]:
                    raise ValueError("card fold fit changed")
                values = run_scores(
                    exp.exe, "source", tmp / "model", tmp / "cards", tmp / "out", True, profile="recall"
                )
                statistics[arm][t] = [int(values.sum()), len(these)]

    def key(k):
        v = list(statistics[k].values())
        return (min(tp / n for tp, n in v), sum(tp for tp, _ in v), floor[k], -table[k]["fp"])

    choice = max(shortlist, key=key)
    doc = dict(
        primary_lock=digest(WORK / "locked.json"),
        winner=choice,
        shortlist=shortlist,
        archive_development_minimum=floor,
        seen=statistics,
        rule="within 3 percentage points of best eligible archive development minimum; then maximize seen-card minimum and total; audit and unseen cards sealed",
    )
    dest = WORK / "transfer-lock.json"
    if dest.exists() and read(dest) != doc:
        raise ValueError("transfer lock changed")
    write_json(dest, doc)
    print("transfer locked", choice, statistics, flush=True)


def transfer_record():
    doc = read(WORK / "transfer-lock.json")
    if doc["primary_lock"] != digest(WORK / "locked.json"):
        raise ValueError("mismatched transfer lock")
    return doc


def breakdown(rows, d):
    d = np.asarray(d, bool)
    names = np.array([r["topic"] for r in rows])
    by = {}
    for t in sorted(set(names)):
        mask = names == t
        by[t] = dict(
            n=int(mask.sum()),
            tp=int(d[mask].sum()),
            recall=float(d[mask].mean()),
            groups=len({r.get("group", r.get("job")) for r in rows if r["topic"] == t}),
        )
    low = min(s["recall"] for s in by.values())
    return dict(
        n=len(rows),
        tp=int(d.sum()),
        micro=float(d.mean()),
        macro=float(np.mean([s["recall"] for s in by.values()])),
        worst=low,
        worst_topics=[t for t, s in by.items() if s["recall"] == low],
        by_topic=by,
    )


def minimum_interval(rows, old, new):
    # A request can generate several topics, so resample requests jointly for both models and every topic.
    _, topic = np.unique([r["topic"] for r in rows], return_inverse=True)
    groups, g = np.unique([r["group"] for r in rows], return_inverse=True)
    shape = (len(groups), int(topic.max()) + 1)
    matrices = [np.zeros(shape, int) for _ in range(3)]
    for mat, values in zip(matrices, (np.ones(len(rows), int), old, new)):
        np.add.at(mat, (g, topic), values)
    weights = np.random.default_rng(14703).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=2000
    )
    total, a, b = (weights @ m for m in matrices)
    use = (total > 0).all(axis=1)
    change = (b[use] / total[use]).min(axis=1) - (a[use] / total[use]).min(axis=1)
    return dict(
        groups=len(groups),
        usable_draws=int(use.sum()),
        draws=len(weights),
        interval=np.quantile(change, [0.025, 0.975]).tolist(),
    )


def open_archive(exp, lock):
    rows = []
    transfer = transfer_record()["winner"]
    runs = {k: [] for k in ("plain", "weighted", "fixed", "nested", "transfer")}
    budget = {k: [] for k in runs}
    train_sizes = []
    selected = []
    for i, t in enumerate(exp.m["topics"]):
        path = WORK / "folds" / (f"{i:02d}.json")
        fold = read(path)
        sealed = path.with_name(f"{i:02d}-audit.npz")
        if digest(path) != lock["fold_receipts"][i] or digest(sealed) != fold["sealed_sha"]:
            raise ValueError("fold changed")
        with np.load(sealed, allow_pickle=False) as pred:
            subset = [exp.kimi[j] for j in pred["indices"]]
            if not all(r["topic"] == t and r["role"] == "audit" for r in subset):
                raise ValueError("wrong outer rows")
            rows.extend(subset)
            for name, arm in (
                ("plain", "plain"),
                ("weighted", "weighted"),
                ("fixed", lock["winner"]),
                ("nested", fold["nested"]),
                ("transfer", transfer),
            ):
                runs[name].extend(pred[arm].tolist())
                budget[name].append(fold["arms"][arm]["cal"])
        selected.append(fold["nested"])
        train_sizes.append(fold["arms"][lock["winner"]]["receipt"]["positive"])
    if (
        len({r["text_sha"] for r in rows}) != len(rows)
        or len(rows) != exp.m["kimi_partitions"]["audit"]["rows"]
    ):
        raise ValueError("outer rows did not receive exactly one prediction")
    novel = np.array([not r["prior"] for r in rows])
    by_model = {}
    for name, values in runs.items():
        by_model[name] = breakdown(rows, values)
        by_model[name]["calibration_alert_ranges"] = (
            np.asarray(budget[name]).min(axis=0).tolist(),
            np.asarray(budget[name]).max(axis=0).tolist(),
        )
        if novel.any():
            by_model[name]["never_previously_evaluated"] = breakdown(
                [r for r in rows if not r["prior"]], np.asarray(values)[novel]
            )
    return dict(
        models=by_model,
        verified_topics=len(exp.m["topics"]),
        fit_positive_range=[min(train_sizes), max(train_sizes)],
        nested_recipes=dict(Counter(selected)),
        new_texts=int(novel.sum()),
        paired_minimum_vs_plain={
            k: minimum_interval(rows, runs["plain"], runs[k])
            for k in ("weighted", "fixed", "nested", "transfer")
        },
        paired_minimum_vs_weighted={
            k: minimum_interval(rows, runs["weighted"], runs[k]) for k in ("fixed", "nested", "transfer")
        },
    )


def crossed_metrics(rows, d):
    out = {}
    for fam in ("kimi", "step"):
        out[fam] = {}
        for novelty in ("unseen", "seen"):
            ix = [i for i, r in enumerate(rows) if r["family"] == fam and r["cell"].endswith("_" + novelty)]
            if not ix:
                continue
            out[fam][novelty] = breakdown([rows[i] for i in ix], d[ix])
            out[fam][novelty]["flows"] = {
                s: int(sum(d[i] for i in ix if rows[i]["cell"].startswith(s + "_"))) for s in ("old", "new")
            }
            for topic, item in out[fam][novelty]["by_topic"].items():
                for flow in ("old", "new"):
                    cells = [
                        i for i in ix if rows[i]["topic"] == topic and rows[i]["cell"].startswith(flow + "_")
                    ]
                    item[flow] = [int(d[cells].sum()), len(cells)]
    return out


def archive_risk(exp, shard):
    choice = lock_record(exp)
    transfer = transfer_record()["winner"]
    folder = WORK / "outer-risk"
    folder.mkdir(exist_ok=True)
    rows = [r for r in exp.reg if not r["y"]]
    training_videos = {
        r["group"]
        for r in exp.meta + exp.extra
        if r["role"] in ("fit_negative", "scale_negative", "calibration", "cal_refill")
    }
    if training_videos & {r["group"] for r in rows}:
        raise ValueError("external background intersects fit, scaling or calibration videos")
    current = np.array([r["role"] == "current" for r in rows])
    slot = np.array([hnum("r7-background-fold|" + r["group"]) % len(exp.m["topics"]) for r in rows])
    lock_sha = digest(WORK / "locked.json")
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        tmp = Path(td)
        pack = tmp / "background"
        eval_pack(pack, rows)
        for i, topic in enumerate(exp.m["topics"]):
            if shard is not None and i % 3 != shard:
                continue
            fold = read(WORK / "folds" / f"{i:02d}.json")
            path = folder / f"{i:02d}.json"
            if path.exists() and read(path)["lock_sha"] == lock_sha:
                continue
            model = tmp / "model"
            arms = dict(
                plain="plain",
                weighted="weighted",
                fixed=choice["winner"],
                nested=fold["nested"],
                transfer=transfer,
            )
            values = {}
            for arm in set(arms.values()):
                receipt, _ = exp.fit(arm, set(NOVEL) | {topic}, model, tmp)
                if receipt != fold["arms"][arm]["receipt"]:
                    raise ValueError("could not reproduce outer-fold model")
                actions = run_scores(exp.exe, "source", model, pack, tmp / "out", True, profile="recall")[
                    :, 0
                ]
                values[arm] = {
                    name: [int(actions[mask].sum()), int(mask.sum())]
                    for name, mask in (
                        ("current", current),
                        ("historical", ~current),
                        ("assigned_current", current & (slot == i)),
                        ("assigned_historical", ~current & (slot == i)),
                    )
                }
            write_json(
                path, dict(lock_sha=lock_sha, topic=topic, runs={k: values[a] for k, a in arms.items()})
            )
            print("background", i + 1, "/ 24", flush=True)


def collect_risk(exp):
    folder = WORK / "outer-risk"
    lock_sha = digest(WORK / "locked.json")
    rows = [read(folder / f"{i:02d}.json") for i in range(len(exp.m["topics"]))]
    if any(r["lock_sha"] != lock_sha or r["topic"] != t for r, t in zip(rows, exp.m["topics"])):
        raise ValueError("background verification does not match the selected models")
    out = {}
    for method in rows[0]["runs"]:
        summary = {}
        for cohort in ("current", "historical"):
            v = [r["runs"][method][cohort] for r in rows]
            totals = np.asarray([r["runs"][method]["assigned_" + cohort] for r in rows]).sum(axis=0).tolist()
            if totals[1] != v[0][1]:
                raise ValueError("one-prediction-per-video allocation failed")
            summary[cohort] = dict(
                rows=v[0][1],
                fp_range=[min(x[0] for x in v), max(x[0] for x in v)],
                one_fold_per_video_fp=totals[0],
                one_fold_per_video_fpr=totals[0] / totals[1],
            )
        out[method] = summary
    return out


def regression(rows, d, mask):
    y = np.array([r["y"] for r in rows], bool)
    role = np.array([r["role"] for r in rows])
    panel = np.array([r["panel"] for r in rows])

    def metrics(use):
        pos = use & y
        neg = use & ~y
        tp = int(d[pos].sum())
        fp = int(d[neg].sum())
        n = int(pos.sum())
        m = int(neg.sum())
        return dict(
            positive=n,
            negative=m,
            tp=tp,
            fp=fp,
            recall=tp / n if n else None,
            fpr=fp / m if m else None,
            accuracy=(tp + m - fp) / (m + n) if m + n else None,
        )

    out = {
        p: metrics(mask & (panel == p) & np.isin(role, ("generated", "current"))) for p in sorted(set(panel))
    }
    out["current"] = metrics(mask & np.isin(role, ("generated", "current")))
    out["historical"] = metrics(mask & np.isin(role, ("history", "temporal")))
    return out


def evaluate(exp):
    lock = lock_record(exp)
    winner = lock["winner"]
    archive = open_archive(exp, lock)
    archive["external_background"] = collect_risk(exp)
    transfer = transfer_record()
    arms = list(dict.fromkeys(("plain", "weighted", winner, transfer["winner"])))
    controls = exp.reg
    batch_prompt = {r["group"]: r["prompt"] for r in exp.meta + exp.extra if r["prompt"]}
    results = {}
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        tmp = Path(td)
        cp = tmp / "cal"
        xp = tmp / "cross"
        rp = tmp / "reg"
        write_records(cp, exp.cal)
        eval_pack(xp, [dict(r, y=1) for r in exp.cross])
        eval_pack(rp, controls)
        all_prompts = set()
        matched = {}
        for arm in arms:
            model = WORK / ("all-five-" + arm + ".bin")
            receipt, trained = exp.fit(arm, set(NOVEL), model, tmp)
            all_prompts.update(trained)
            matched[arm] = (model, receipt)
        clean = np.array([batch_prompt.get(r["group"]) not in all_prompts for r in controls])
        live = {
            "original": manifest_model(DEFAULT_EXPORT, "source"),
            "r6-weighted": manifest_model(ROOT / "artifacts/v1.4.0-weighted", "source"),
        }
        for name, (model, receipt) in {**matched, **{k: (v, None) for k, v in live.items()}}.items():
            cal = run_scores(exp.exe, "source", model, cp, tmp / "out", True).sum(axis=0).tolist()
            if receipt and any(a > b for a, b in zip(cal, (39, 44))):
                raise ValueError("exceeded calibration risk")
            x = run_scores(exp.exe, "source", model, xp, tmp / "out", True)
            r = run_scores(exp.exe, "source", model, rp, tmp / "out", True)
            results[name] = dict(
                receipt=receipt,
                model_sha=digest(model),
                calibration_alerts=cal,
                crossed=crossed_metrics(exp.cross, x[:, 1]),
                regression=regression(controls, r[:, 1], clean),
                standard=dict(
                    crossed=crossed_metrics(exp.cross, x[:, 0]),
                    regression=regression(controls, r[:, 0], clean),
                ),
            )
        individual = {arm: [] for arm in arms}
        one_rows = []
        fold_stats = {}
        for t in NOVEL:
            ix = [i for i, r in enumerate(exp.cross) if r["topic"] == t]
            one_rows.extend(exp.cross[i] for i in ix)
            fold_stats[t] = {}
            for arm in arms:
                model = tmp / "single.bin"
                receipt, _ = exp.fit(arm, {t}, model, tmp)
                d = run_scores(exp.exe, "source", model, xp, tmp / "out", True)
                individual[arm].extend(d[ix, 1].tolist())
                c = run_scores(exp.exe, "source", model, cp, tmp / "out", True).sum(axis=0).tolist()
                if any(a > b for a, b in zip(c, (39, 44))):
                    raise ValueError("single-topic budget exceeded")
                neg = run_scores(exp.exe, "source", model, rp, tmp / "out", True, profile="recall")[:, 0]
                current = np.array([r["role"] == "current" for r in controls])
                fold_stats[t][arm] = dict(
                    receipt=receipt,
                    cal=c,
                    external_current_fp=int(neg[current].sum()),
                    external_current_rows=int(current.sum()),
                )
    one = {arm: crossed_metrics(one_rows, np.asarray(pred)) for arm, pred in individual.items()}
    model = results[winner]
    audit = archive["models"]
    old = results["original"]["regression"]

    def check(arm, archive_method):
        outcome = results[arm]
        worst = outcome["crossed"]["kimi"]["unseen"]
        return dict(
            archive_fixed=audit[archive_method]["worst"]
            > max(audit["plain"]["worst"], audit["weighted"]["worst"]),
            controlled_minimum=worst["worst"]
            > max(
                results[n]["crossed"]["kimi"]["unseen"]["worst"]
                for n in ("original", "r6-weighted", "plain", "weighted")
            ),
            controlled_total=worst["tp"] >= 41,
            contemporary=outcome["regression"]["current"]["fp"] <= old["current"]["fp"],
            historical=outcome["regression"]["historical"]["fp"] <= old["historical"]["fp"],
        )

    guard = check(winner, "fixed")
    result = dict(
        snapshot=SNAP_SHA,
        lock_sha=digest(WORK / "locked.json"),
        model_sha=model["model_sha"],
        winner=winner,
        secondary=transfer,
        freeze={k: v for k, v in exp.m.items() if k != "prompt_topics"},
        archive=archive,
        individual=one,
        individual_folds=fold_stats,
        all_five=results,
        regression_rows_excluded_for_training_group=int((~clean).sum()),
        guard=guard,
        secondary_guard=check(transfer["winner"], "transfer"),
        passed=all(guard.values()),
    )
    write_json(REPORT, result)
    print(
        "archive",
        [(k, v["worst"], v["tp"]) for k, v in audit.items()],
        "crossed",
        [
            (n, s["crossed"]["kimi"]["unseen"]["tp"], s["crossed"]["kimi"]["unseen"]["worst"])
            for n, s in results.items()
        ],
        "guard",
        guard,
        flush=True,
    )


def benchmark(exp):
    results = read(REPORT)
    winner = lock_record(exp)["winner"]
    models = {
        "original": manifest_model(DEFAULT_EXPORT, "source"),
        "r6-weighted": manifest_model(ROOT / "artifacts/v1.4.0-weighted", "source"),
        "r7": WORK / ("all-five-" + winner + ".bin"),
    }
    if digest(models["r7"]) != results["model_sha"]:
        raise ValueError("selected binary changed")
    alternate = results["secondary"]["winner"]
    if alternate != winner:
        models["r7-transfer"] = WORK / ("all-five-" + alternate + ".bin")
        if digest(models["r7-transfer"]) != results["all_five"][alternate]["model_sha"]:
            raise ValueError("secondary selection binary changed")
    info = dict(
        snapshot=SNAP_SHA,
        recipe=winner,
        training=results["all_five"][winner]["receipt"],
        selection_sha=results["lock_sha"],
        quality_guard=results["passed"],
    )
    return benchmark_models(exp, models, "r7", FINAL, SPEED, info)


def benchmark_models(exp, models, active, export_dir, report_path, info):
    promo = manifest_model(DEFAULT_EXPORT, "promo")
    cases = [r for r in exp.reg if r["role"] in ("generated", "current") and r["panel"] == "r6-confirm"]
    keys = [r["text_sha"] for r in cases]
    raw = {}
    with open_db(SNAP / "master.sqlite3") as db:
        for i in range(0, len(keys), 400):
            part = keys[i : i + 400]
            placeholders = ",".join("?" for _ in part)
            raw.update(
                db.execute(
                    f"select text_sha,text from samples where split='train' and is_eval_frozen=0 and text_sha in ({placeholders})",
                    part,
                )
            )
    originals = [raw[k] for k in keys]
    if [visible_source_text(t) for t in originals] != [r["text"] for r in cases]:
        raise ValueError("raw benchmark mismatch")
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        tmp = Path(td)
        pack = tmp / "rows"
        out = tmp / "out"

        def measured_work(rows):
            eval_pack(pack, rows)
            work = {}
            for name, model in models.items():
                cmd = [
                    str(exp.exe),
                    "score-source",
                    str(model),
                    str(pack),
                    str(out),
                    "--actions-only",
                    "--profile",
                    "recall",
                    "--work",
                ]
                stats = json.loads(subprocess.check_output(cmd))
                _, routes = run_scores(exp.exe, "source", model, pack, out, True, True, "recall")
                stats["sequence_rows"] = int(routes.sum())
                work[name] = stats
            return work

        work = measured_work(cases)
        controlled = [
            dict(r, y=1) for r in exp.cross if r["family"] == "kimi" and r["cell"].endswith("_unseen")
        ]
        kimi_work = measured_work(controlled)
        xs, xp, joint = score_joint_texts(exp.exe, models[active], promo, originals, True, tmp, measure=True)
        independent = score_texts(exp.exe, "source", models[active], originals, True, tmp)
        if not np.array_equal(xs, independent) or not np.array_equal(
            xp, score_texts(exp.exe, "promo", promo, originals, True, tmp)
        ):
            raise ValueError("joint actions differ from independent axes")
        spans = {}
        rng = np.random.default_rng(14707)
        names = list(models)
        for task, size, repetitions in (
            ("source", 1, 96),
            ("source", 64, 48),
            ("joint", 1, 72),
            ("joint", 64, 36),
            ("kimi", 1, len(controlled)),
        ):
            times = {n: [] for n in names}
            for i in range(repetitions + len(names)):
                if task == "kimi":
                    x = [controlled[(i - len(names)) % len(controlled)]["text"]]
                else:
                    x = [originals[j] for j in rng.choice(len(cases), size, replace=False)]
                start_index = i % len(names)
                order = names[start_index:] + names[:start_index]
                if (i // len(names)) % 2:
                    order = order[::-1]
                for n in order:
                    start = perf_counter()
                    if task == "joint":
                        score_joint_texts(exp.exe, models[n], promo, x, True, tmp)
                    else:
                        score_texts(exp.exe, "source", models[n], x, True, tmp, profile="recall")
                    elapsed = (perf_counter() - start) * 1000
                    if i >= len(names):
                        times[n].append(elapsed)
            spans[task + "_" + str(size)] = dict(
                pairs=repetitions,
                models={
                    n: dict(p50=float(np.median(t)), p95=float(np.percentile(t, 95)))
                    for n, t in times.items()
                },
            )
        evidence = read_artifact(models[active])
        check_rows = cases + [dict(r, y=1) for r in exp.cross]
        expected = [r["text"] for r in check_rows]
        eval_pack(pack, check_rows)
        scores = run_scores(exp.exe, "source", models[active], pack, out)
        qa = {}
        with threadpool_limits(limits=2):
            for j, n in enumerate(("standard", "recall")):
                py = visible_predict(evidence[n], expected)
                d = run_scores(exp.exe, "source", models[active], pack, out, True, profile=n)[:, 0]
                if not np.array_equal(d, [r["alert"] for r in py]):
                    raise ValueError("C++ and compatible host decisions disagree")
                drift = float(max(abs(scores[:, j] - [r["score"] for r in py])))
                if drift > 1e-8:
                    raise ValueError("numeric replay drift")
                qa[n] = dict(rows=len(d), action_flips=0, max_score_drift=drift)
    manifest = export("source", models[active], export_dir, info)
    write_json(
        report_path,
        dict(
            snapshot=SNAP_SHA,
            exe_sha=digest(exp.exe),
            models={n: digest(v) for n, v in models.items()},
            benchmark_rows=len(cases),
            work=work,
            controlled_kimi_work=kimi_work,
            controlled_kimi_visible_positions=sum(len(r["text"]) for r in controlled),
            joint_work=joint,
            timing_ms=spans,
            compatibility=qa,
            export=manifest["native_file"],
            source_visible_positions=sum(len(r["text"]) for r in cases),
        ),
    )
    print("benchmark", spans, "work", work, "joint", joint, flush=True)


def supplement(exp):
    from tools import paradiseloop_crossed_study as crossed
    from tools.paradiseloop_topic_data import locked_rows
    from tools.paradiseloop_weighted_study import cohorts
    from tools.paradiseloop_recheck import template

    report = read(REPORT)
    lock = lock_record(exp)
    with patch.object(crossed, "KEEP", crossed.QUOTA):
        rows, _, _ = crossed.collect_rows(read(crossed.WORK / "protocol.json"))

    def identity(r):
        return (r["job"], r["ordinal"], r["text_sha"])

    selected = {identity(r) for r in exp.cross}
    if not selected.issubset({identity(r) for r in rows}):
        raise ValueError("surplus replay does not reproduce the original 200 cases")
    prior = {template(r["text"]) for r in cohorts() + exp.extra + exp.kimi + exp.dev + exp.reg + exp.cross}
    clean = [dict(r, y=1) for r in rows if identity(r) not in selected and template(r["text"]) not in prior]
    if not clean:
        raise ValueError("no disjoint reserve responses available")
    checksum = locked_rows(WORK / "receipt-surplus.jsonl.gz", clean)
    models = {
        n: WORK / ("all-five-" + n + ".bin")
        for n in dict.fromkeys(("plain", "weighted", lock["winner"], report["secondary"]["winner"]))
    }
    models.update(original=manifest_model(DEFAULT_EXPORT, "source"))
    models["r6-weighted"] = manifest_model(ROOT / "artifacts/v1.4.0-weighted", "source")
    result = {}
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        tmp = Path(td)
        eval_pack(tmp / "surplus", clean)
        for n, p in models.items():
            if digest(p) != report["all_five"][n]["model_sha"]:
                raise ValueError("surplus model changed")
            values = run_scores(exp.exe, "source", p, tmp / "surplus", tmp / "out", True, profile="recall")
            result[n] = crossed_metrics(clean, values[:, 0])
    report["same_prompt_supplement"] = dict(
        rows=len(clean),
        hash=checksum,
        groups=len({r["job"] for r in clean}),
        exclusions=len(rows) - len(selected) - len(clean),
        same_prompt_as_controlled=True,
        models=result,
    )
    write_json(REPORT, report)
    print(
        "reserve",
        len(clean),
        [(n, x["kimi"]["unseen"]["tp"], x["kimi"]["unseen"]["n"]) for n, x in result.items()],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("transfer-lock", "risk", "evaluate", "benchmark", "supplement"))
    p.add_argument("--shard", type=int, choices=range(3))
    args = p.parse_args()
    if args.stage == "risk":
        archive_risk(Experiment(), args.shard)
    else:
        {
            "transfer-lock": transfer_lock,
            "evaluate": evaluate,
            "benchmark": benchmark,
            "supplement": supplement,
        }[args.stage](Experiment())
