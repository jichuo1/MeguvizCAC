"""Verify the locked matched-size recipe on the archive, unseen texts, controls, and independent background."""

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.native_paradiseloop.training_io import read_artifact, run_scores
from tools.paradiseloop_native_train import DEFAULT_EXPORT, manifest_model, digest, export
from meguviz_cac.paradiseloop_precision import visible_predict
from threadpoolctl import threadpool_limits
from tools.paradiseloop_crossed_generate import read
from tools.paradiseloop_recheck import hnum, write_json
from tools.paradiseloop_recall_eval import paired_interval
from tools.paradiseloop_topic_data import WORK, NOVEL, SNAP_SHA, write_records
from tools.paradiseloop_topic_study import Experiment, FINAL, eval_pack
from tools.paradiseloop_topic_refill import Refill, DIR, FOLDS, REPORT, SPEED, ARMS
from tools.paradiseloop_topic_verify import (
    breakdown,
    minimum_interval,
    crossed_metrics,
    regression,
    benchmark_models,
)


def locked(e):
    lock = read(DIR / "lock.json")
    if lock["signature"] != e.sig:
        raise ValueError("refill selection signature mismatch")
    return lock


def risk(e, shard):
    lock = locked(e)
    exp = e.exp
    folder = DIR / "risk"
    folder.mkdir(exist_ok=True)
    negatives = [r for r in exp.reg if not r["y"]]
    current = np.array([r["role"] == "current" for r in negatives])
    slot = np.array([hnum("r7-background-fold|" + r["group"]) % 24 for r in negatives])
    with tempfile.TemporaryDirectory(dir=DIR) as td:
        tmp = Path(td)
        model = tmp / "model"
        out = tmp / "out"
        eval_pack(tmp / "background", negatives)
        for i, t in enumerate(exp.m["topics"]):
            if shard is not None and i % 3 != shard:
                continue
            dest = folder / f"{i:02d}.json"
            fold = read(FOLDS / f"{i:02d}.json")
            if digest(FOLDS / f"{i:02d}.json") != lock["folds"][i]:
                raise ValueError("fold changed")
            lock_sha = digest(DIR / "lock.json")
            if dest.exists() and read(dest)["lock_sha"] == lock_sha:
                continue
            values = {}
            for arm in dict.fromkeys(("plain", lock["winner"])):
                receipt, fit_groups = e.fit(arm, set(NOVEL) | {t}, model, tmp)
                if receipt != fold["arms"][arm]["receipt"] or fit_groups & {r["group"] for r in negatives}:
                    raise ValueError("external background provenance mismatch")
                flags = run_scores(exp.exe, "source", model, tmp / "background", out, True, profile="recall")[
                    :, 0
                ]
                values[arm] = {
                    k: [int(flags[m].sum()), int(m.sum())]
                    for k, m in (
                        ("current", current),
                        ("historical", ~current),
                        ("assigned_current", current & (slot == i)),
                        ("assigned_historical", ~current & (slot == i)),
                    )
                }
            reserve = [r for r in e.arch if r["topic"] == t]
            # These extra texts were not part of the first 1,172 archive predictions.
            old = {}
            if reserve:
                eval_pack(tmp / "reserve", reserve)
                for a in ("plain", "weighted", "kimi"):
                    receipt, _ = exp.fit(a, set(NOVEL) | {t}, model, tmp)
                    r7 = read(WORK / "folds" / f"{i:02d}.json")
                    if receipt != r7["arms"][a]["receipt"]:
                        raise ValueError("reduced R7 fit changed")
                    old[a] = run_scores(
                        exp.exe, "source", model, tmp / "reserve", out, True, profile="recall"
                    )[:, 0].tolist()
            write_json(dest, dict(topic=t, lock_sha=lock_sha, methods=values, reduced_reserve=old))
            print("refill background", i + 1, flush=True)


def archive(e, lock):
    originals = []
    reserve = []
    pred = {k: [] for k in ARMS}
    extra = {k: [] for k in (*ARMS, "reduced-plain", "reduced-weighted", "reduced-kimi")}
    risk_table = []
    training = {}
    for i, t in enumerate(e.exp.m["topics"]):
        path = FOLDS / f"{i:02d}.json"
        fold = read(path)
        seal = path.with_name(f"{i:02d}-sealed.npz")
        if digest(path) != lock["folds"][i] or digest(seal) != fold["sealed_sha"]:
            raise ValueError("outer predictions changed")
        rx = read(DIR / "risk" / f"{i:02d}.json")
        if rx["lock_sha"] != digest(DIR / "lock.json") or rx["topic"] != t:
            raise ValueError("outer risk changed")
        risk_table.append(rx["methods"])
        training[t] = {
            arm: dict(
                calibration=v["cal"],
                positive=v["receipt"]["positive"],
                negative=v["receipt"]["negative"],
                kimi=v["receipt"]["kimi"],
                archive_negatives=v["receipt"]["historical"],
                spare_rows=v["receipt"]["spares"],
                other_clean_prompts_rows=v["receipt"]["other_clean_prompt_rows"],
                length_bin_redistribution=v["receipt"]["redistributed_length_bins"],
            )
            for arm, v in fold["arms"].items()
        }
        old = [r for r in e.exp.kimi if r["topic"] == t and r["role"] == "audit"]
        new = [r for r in e.arch if r["topic"] == t]
        originals.extend(old)
        reserve.extend(new)
        with np.load(seal, allow_pickle=False) as decisions:
            for a in ARMS:
                flags = decisions[a]
                if len(flags) != len(old) + len(new):
                    raise ValueError("archive shape mismatch")
                pred[a].extend(flags[: len(old)].tolist())
                extra[a].extend(flags[len(old) :].tolist())
        for a, v in rx["reduced_reserve"].items():
            extra["reduced-" + a].extend(v)
    bg = {}
    for a in risk_table[0]:
        bg[a] = {}
        for role in ("current", "historical"):
            c = np.asarray([r[a][role] for r in risk_table])
            fp, n = np.sum([r[a]["assigned_" + role] for r in risk_table], axis=0).tolist()
            if n != c[0, 1]:
                raise ValueError("video allocation did not cover negative set exactly once")
            bg[a][role] = dict(
                fp=fp, n=n, fpr=fp / n, per_fold_fp_range=[int(c[:, 0].min()), int(c[:, 0].max())]
            )
    return dict(
        training_by_topic=training,
        main={k: breakdown(originals, v) for k, v in pred.items()},
        fresh={k: breakdown(reserve, v) for k, v in extra.items()},
        risk=bg,
        matched_min_delta=minimum_interval(originals, pred["plain"], pred[lock["winner"]]),
        extra_texts=len(reserve),
        extra_topics=len(set(r["topic"] for r in reserve)),
        unique_background_by_video=True,
    )


def evaluate(e):
    exp = e.exp
    lock = locked(e)
    winner = lock["winner"]
    arc = archive(e, lock)
    comp = {}
    predictions = {}
    solo = {}
    receipts = {}
    arms = list(ARMS)
    with tempfile.TemporaryDirectory(dir=DIR) as td:
        tmp = Path(td)
        out = tmp / "out"
        cross = [dict(r, y=1) for r in exp.cross]
        panels = cross + e.cards
        eval_pack(tmp / "cards", panels)
        eval_pack(tmp / "regression", exp.reg)
        write_records(tmp / "cal", exp.cal)
        group_union = set()
        models = {}
        for arm in arms:
            models[arm] = DIR / ("all-five-" + arm + ".bin")
            receipts[arm], groups = e.fit(arm, set(NOVEL), models[arm], tmp)
            group_union.update(groups)
        models.update(
            {
                "original": manifest_model(DEFAULT_EXPORT, "source"),
                "r6-weighted": manifest_model(ROOT / "artifacts/v1.4.0-weighted", "source"),
                "reduced-kimi": WORK / "all-five-kimi.bin",
            }
        )
        clean = np.array([r["group"] not in group_union for r in exp.reg])
        for name, model in models.items():
            cal = run_scores(exp.exe, "source", model, tmp / "cal", out, True).sum(axis=0).tolist()
            if name in arms and (cal[0] > 39 or cal[1] > 44):
                raise ValueError("final calibration budget exceeded")
            cd = run_scores(exp.exe, "source", model, tmp / "cards", out, True)
            rg = run_scores(exp.exe, "source", model, tmp / "regression", out, True)
            predictions[name] = rg[:, 1]
            comp[name] = dict(cal=cal, model_sha=digest(model))
            for j, profile in enumerate(("standard", "recall")):
                comp[name][profile] = dict(
                    crossed=crossed_metrics(cross, cd[: len(cross), j]),
                    reserve=crossed_metrics(e.cards, cd[len(cross) :, j]),
                    regression=regression(exp.reg, rg[:, j], clean),
                )
        cat = []
        kept = []
        for t in NOVEL:
            ix = [i for i, r in enumerate(panels) if r["topic"] == t]
            cat.extend(panels[i] for i in ix)
            kept.extend(i < len(cross) for i in ix)
            for arm in arms:
                model = tmp / "model"
                e.fit(arm, {t}, model, tmp)
                cal = run_scores(exp.exe, "source", model, tmp / "cal", out, True).sum(axis=0)
                if (cal > np.array([39, 44])).any():
                    raise ValueError("individual calibration budget exceeded")
                vals = run_scores(exp.exe, "source", model, tmp / "cards", out, True, profile="recall")[ix, 0]
                solo.setdefault(arm, []).extend(vals.tolist())
        split = np.asarray(kept)
        individual = {
            k: dict(
                crossed=crossed_metrics([r for r, keep in zip(cat, split) if keep], np.asarray(v)[split]),
                reserve=crossed_metrics(
                    [r for r, keep in zip(cat, split) if not keep], np.asarray(v)[~split]
                ),
            )
            for k, v in solo.items()
        }
    picked = comp[winner]["recall"]
    orig = comp["original"]["recall"]
    matched = comp["plain"]["recall"]
    kimi = picked["crossed"]["kimi"]["unseen"]
    reduced = read(ROOT / "docs/evidence/paradiseloop-v1.4.0-topic.json")["archive"]["models"]["fixed"]
    guard = dict(
        archive=arc["main"][winner]["worst"] > arc["main"]["plain"]["worst"]
        and arc["main"][winner]["worst"] >= reduced["worst"],
        controlled_minimum=kimi["worst"]
        > max(orig["crossed"]["kimi"]["unseen"]["worst"], matched["crossed"]["kimi"]["unseen"]["worst"]),
        controlled_total=kimi["tp"] >= 41,
        contemporary=picked["regression"]["current"]["fp"] <= orig["regression"]["current"]["fp"],
        historical=picked["regression"]["historical"]["fp"] <= orig["regression"]["historical"]["fp"],
        same_prompt_reserve=picked["reserve"]["kimi"]["unseen"]["tp"]
        >= orig["reserve"]["kimi"]["unseen"]["tp"],
    )
    record = dict(
        snapshot=SNAP_SHA,
        freeze={k: v for k, v in e.freeze.items() if k != "historical_fit_videos"},
        historical_fit_video_count=len(e.freeze["historical_fit_videos"]),
        capacity={k: v for k, v in e.capacity.items() if k != "prompt_topics"},
        capacity_prompt_count=len(e.capacity["prompt_topics"]),
        selection=lock,
        winner=winner,
        archive=arc,
        all_five=comp,
        individual=individual,
        matched_fit=receipts,
        excluded_regression_groups_rows=int((~clean).sum()),
        guard=guard,
        passed=all(guard.values()),
    )
    mask = clean & np.array([r["role"] in ("generated", "current") for r in exp.reg])
    labels = np.array([r["y"] for r in exp.reg])[mask]
    groups = np.array([r["group"] for r in exp.reg])[mask]
    record["current_paired_95"] = {
        k: paired_interval(labels, groups, v[mask], predictions[winner][mask])
        for k, v in predictions.items()
        if k != winner
    }
    write_json(REPORT, record)
    print(
        "equal-size archive",
        [(k, round(v["worst"], 4), v["tp"]) for k, v in arc["main"].items()],
        "guard",
        guard,
        flush=True,
    )
    for k, v in comp.items():
        m = v["recall"]
        print(
            k,
            "Kimi",
            m["crossed"]["kimi"]["unseen"]["tp"],
            m["crossed"]["kimi"]["unseen"]["worst"],
            "reserve",
            m["reserve"]["kimi"]["unseen"]["tp"],
            "false",
            m["regression"]["current"]["fp"],
            m["regression"]["historical"]["fp"],
        )


def benchmark(e):
    lock = locked(e)
    r = read(REPORT)
    arm = lock["winner"]
    models = {
        "original": manifest_model(DEFAULT_EXPORT, "source"),
        "r6-weighted": manifest_model(ROOT / "artifacts/v1.4.0-weighted", "source"),
        "reduced-kimi": WORK / "all-five-kimi.bin",
        "refill": DIR / ("all-five-" + arm + ".bin"),
    }
    for alternate in ("kimi", "kimi-history"):
        if alternate != arm:
            name = "refill-" + alternate
            models[name] = DIR / ("all-five-" + alternate + ".bin")
            if digest(models[name]) != r["matched_fit"][alternate]["model_sha"]:
                raise ValueError("comparison model differs from its matched fit")
    if digest(models["refill"]) != r["matched_fit"][arm]["model_sha"]:
        raise ValueError("benchmark candidate changed")
    info = dict(
        snapshot=SNAP_SHA,
        recipe=arm,
        training=r["matched_fit"][arm],
        selection_sha=digest(DIR / "lock.json"),
        quality_guard=r["passed"],
    )
    benchmark_models(e.exp, models, "refill", FINAL / "refill", SPEED, info)


def nested(e, shard):
    # Use the same development ordering as the matched-size lock, but give each outer selector
    # only other topics evaluated by models that have never trained on its target prompt/topic.
    exp = e.exp
    lock = locked(e)
    folder = DIR / "nested"
    folder.mkdir(exist_ok=True)
    bg = [r for r in exp.reg if not r["y"]]
    current = np.array([r["role"] == "current" for r in bg])
    slots = np.array([hnum("r7-background-fold|" + r["group"]) % 24 for r in bg])
    with tempfile.TemporaryDirectory(dir=DIR) as td:
        tmp = Path(td)
        eval_pack(tmp / "neg", bg)
        for i, t in enumerate(exp.m["topics"]):
            if shard is not None and i % 3 != shard:
                continue
            path = FOLDS / f"{i:02d}.json"
            if digest(path) != lock["folds"][i]:
                raise ValueError("matched fold differs from lock")
            fold = read(path)
            banned = set(NOVEL) | {t}
            inner = [r for r in exp.kimi if r["role"] == "select" and not exp.purges[r["prompt"]] & banned]
            labels = np.array([r["topic"] for r in inner])
            topics = [
                k
                for k in sorted(set(labels))
                if (labels == k).sum() >= 8 and len({r["group"] for r in inner if r["topic"] == k}) >= 2
            ]
            if t in topics or len(topics) < 5:
                raise ValueError("invalid nested development topics")
            eval_pack(tmp / "inner", inner)
            table = {}
            eligible = []
            for arm in ARMS:
                stats = fold["arms"][arm]
                rec, _ = e.fit(arm, banned, tmp / arm, tmp)
                if rec != stats["receipt"]:
                    raise ValueError("nested training input or model differs from the sealed fold")
                d = run_scores(
                    exp.exe, "source", tmp / arm, tmp / "inner", tmp / "out", True, profile="recall"
                )[:, 0]
                rates = sorted(float(d[labels == k].mean()) for k in topics)
                table[arm] = [rates[0], float(np.mean(rates[:3])), float(np.mean(rates)), -stats["fp"]]
                if (
                    stats["fp"] * 4202 <= 44 * stats["neg"]
                    and stats["historical_fp"] <= fold["arms"]["plain"]["historical_fp"]
                ):
                    eligible.append(arm)
            if not eligible:
                raise ValueError("no admissible nested recipe")
            choice = max(eligible, key=table.get)
            d = run_scores(exp.exe, "source", tmp / choice, tmp / "neg", tmp / "out", True, profile="recall")[
                :, 0
            ]
            risks = {
                k: [int(d[m].sum()), int(m.sum())]
                for k, m in (("current", current & (slots == i)), ("historical", ~current & (slots == i)))
            }
            write_json(
                folder / f"{i:02d}.json",
                dict(
                    lock_sha=digest(DIR / "lock.json"),
                    topic=t,
                    choice=choice,
                    inner_topics=len(topics),
                    eligible=eligible,
                    development=table,
                    risk=risks,
                ),
            )
            print("matched nested", i + 1, t, choice, flush=True)


def nested_report(e):
    lock = locked(e)
    exp = e.exp
    rows = []
    reserve = []
    pred = []
    ref = []
    alt = []
    selected = {}
    risk = {}
    for i, t in enumerate(exp.m["topics"]):
        item = read(DIR / "nested" / f"{i:02d}.json")
        fold = read(FOLDS / f"{i:02d}.json")
        sealed = FOLDS / f"{i:02d}-sealed.npz"
        if (
            item["lock_sha"] != digest(DIR / "lock.json")
            or digest(sealed) != fold["sealed_sha"]
            or digest(FOLDS / f"{i:02d}.json") != lock["folds"][i]
        ):
            raise ValueError("nested audit provenance mismatch")
        old = [r for r in exp.kimi if r["role"] == "audit" and r["topic"] == t]
        new = [r for r in e.arch if r["topic"] == t]
        rows += old
        reserve += new
        selected[t] = item["choice"]
        for k, v in item["risk"].items():
            risk[k] = np.asarray(risk.get(k, [0, 0])) + np.array(v)
        with np.load(sealed, allow_pickle=False) as f:
            d = f[item["choice"]]
            if len(d) != len(old) + len(new):
                raise ValueError("nested audit row mismatch")
            pred += d[: len(old)].tolist()
            ref += f["plain"][: len(old)].tolist()
            alt += d[len(old) :].tolist()
    report = read(REPORT)
    report["fully_nested"] = dict(
        archive=breakdown(rows, pred),
        extra=breakdown(reserve, alt),
        chosen_by_topic=selected,
        risk={k: v.tolist() for k, v in risk.items()},
        paired_minimum_vs_plain=minimum_interval(rows, ref, pred),
    )
    write_json(REPORT, report)
    print(
        "nested outer",
        report["fully_nested"]["archive"]["worst"],
        int(sum(pred)),
        report["fully_nested"]["risk"],
    )


def export_history_ablation(e):
    report = read(REPORT)
    arm = "kimi-history"
    source = DIR / ("all-five-" + arm + ".bin")
    rec = report["matched_fit"][arm]
    if digest(source) != rec["model_sha"]:
        raise ValueError("ablation binary changed")
    rows = (
        [r for r in e.exp.reg if r["panel"] == "r6-confirm"]
        + e.arch
        + e.cards
        + [dict(r, y=1) for r in e.exp.cross]
    )
    host = read_artifact(source)
    qa = {}
    with tempfile.TemporaryDirectory(dir=DIR) as td, threadpool_limits(limits=2):
        tmp = Path(td)
        eval_pack(tmp / "cases", rows)
        scores = run_scores(e.exp.exe, "source", source, tmp / "cases", tmp / "out")
        for i, name in enumerate(("standard", "recall")):
            py = visible_predict(host[name], [r["text"] for r in rows])
            d = run_scores(e.exp.exe, "source", source, tmp / "cases", tmp / "out", True, profile=name)[:, 0]
            drift = float(np.max(np.abs(scores[:, i] - [r["score"] for r in py])))
            if drift > 1e-8 or not np.array_equal(d, [r["alert"] for r in py]):
                raise ValueError("ablation host replay mismatch")
            qa[name] = dict(rows=len(d), action_flips=0, max_score_drift=drift)
    manifest = export(
        "source",
        source,
        FINAL / arm,
        dict(
            snapshot=SNAP_SHA,
            recipe=arm,
            training=rec,
            selection_status="prespecified ablation; not the development winner",
            selection_sha=digest(DIR / "lock.json"),
        ),
    )
    report["ablation_export"] = dict(
        recipe=arm, native_file=manifest["native_file"], sha256=rec["model_sha"], compatibility=qa
    )
    write_json(REPORT, report)
    print(manifest["native_file"], qa)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("risk", "evaluate", "benchmark", "nested", "nested-report", "ablation-export")
    )
    p.add_argument("--shard", type=int, choices=range(3))
    a = p.parse_args()
    e = Refill(Experiment())
    if a.stage == "risk":
        risk(e, a.shard)
    elif a.stage == "nested":
        nested(e, a.shard)
    else:
        {
            "evaluate": evaluate,
            "benchmark": benchmark,
            "nested-report": nested_report,
            "ablation-export": export_history_ablation,
        }[a.stage](e)
