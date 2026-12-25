"""Select a supported style branch on development data and verify it on unused video/batch groups."""

import argparse
from pathlib import Path
import sys
import tempfile

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac import paradiseloop_recall as arch
from tools.paradiseloop_recall_confirm import prepare as prepare_confirmation
from tools.paradiseloop_recall_data import BUNDLES, WORK, SNAP_SHA, unpack
from tools.paradiseloop_recall_train import cohort
from tools.paradiseloop_recall_eval import (
    EVALUATIONS,
    metrics,
    paired_interval,
    equal_fp,
    raw_verification,
    benchmark,
)
from tools.paradiseloop_crossed_generate import read, sha
from tools.paradiseloop_recheck import write_json

POLICIES = {
    "lexical": dict(min_pairs=10**6, weight=0.0),
    "support8": dict(min_pairs=8, weight=0.35),
    "support12": dict(min_pairs=12, weight=0.35),
    "support16": dict(min_pairs=16, weight=0.35),
    "support12_bounded": dict(min_pairs=12, weight=0.35, limit=2.0),
    "support12_agreement": dict(min_pairs=12, weight=0.35, lexical_floor=0.0),
    "support12_half": dict(min_pairs=12, weight=0.50),
}
FINAL = BUNDLES / "source-recall-v140.joblib"


def feature_parts(rows):
    pkg = joblib.load(WORK / "sparse.joblib")
    sc = read(WORK / "selection.json")["seeds"]["14401"]["scales"]
    text = [r["text"] for r in rows]
    z = arch.margin_parts(pkg, text, ("lex", "style"))
    return (
        (z["lex"] - sc["lex"][0]) / sc["lex"][1],
        (z["style"] - sc["style"][0]) / sc["style"][1],
        arch.support_counts(text),
    )


def at_budget(values, budget):
    if not len(values):
        return 1e9
    if budget <= 0:
        return float(np.nextafter(values.max(), np.inf))
    if budget >= len(values):
        return float(values.min())
    threshold = float(np.partition(values, len(values) - budget)[len(values) - budget])
    return float(np.nextafter(threshold, np.inf)) if (values >= threshold).sum() > budget else threshold


def calibrate(policy, u, v, support, mask, alpha):
    cut = float(np.quantile(u[mask], 1 - alpha, method="higher"))
    active = arch.style_route(policy, support, u)
    total = int((u[mask] >= cut).sum())
    fallback = int(((u >= cut) & mask & ~active).sum())
    fused = arch.supported_margin(policy, u, v)
    style_cut = at_budget(fused[mask & active], total - fallback)
    signed = np.where(active, fused - style_cut, u - cut)
    actual = int((signed[mask] >= 0).sum())
    if actual > total:
        raise ValueError("exceeded original negative budget")
    return (
        signed,
        active,
        dict(
            **policy,
            lex_cut=cut,
            style_cut=style_cut,
            budget=total,
            actual=actual,
            lexical_alerts=fallback,
            style_alerts=actual - fallback,
            n=int(mask.sum()),
        ),
    )


def select():
    prepare_confirmation()
    rows = cohort({"dev_positive", "dev_negative", "historical717"})
    rows.extend(r for r in unpack(WORK / "confirmation.jsonl.gz") if r["role"] == "old_risk_dev")
    u, v, s = feature_parts(rows)
    role = np.array([r["role"] for r in rows])
    flow = np.array([r["flow"] for r in rows])
    dn = role == "dev_negative"
    dp = role == "dev_positive"
    record = {}
    for name, policy in POLICIES.items():
        z, active, budget = calibrate(policy, u, v, s, dn, 0.01)
        p = z >= 0
        per = {f: float(p[dp & (flow == f)].mean()) for f in ("old", "new")}
        record[name] = dict(
            macro=float(np.mean(list(per.values()))),
            flows=per,
            calibration=budget,
            dev_recall=float(p[dp].mean()),
            risk={
                k: dict(n=int((role == k).sum()), alerts=int(p[role == k].sum()))
                for k in ("historical717", "old_risk_dev")
            },
        )
    baseline = record["lexical"]
    eligible = [
        n
        for n, d in record.items()
        if all(
            gr["alerts"] <= baseline["risk"][k]["alerts"] + int(0.002 * gr["n"])
            for k, gr in d["risk"].items()
        )
    ]
    top = max(record[n]["macro"] for n in eligible)
    winner = next(n for n in POLICIES if n in eligible and record[n]["macro"] >= top - 0.0025)
    lock = dict(
        winner=winner,
        policy=POLICIES[winner],
        development=record,
        eligible=eligible,
        rule="maximize Ling per-flow mean recall at the baseline dev budget; historical proxy alert increase <=0.2pp in both risk pools; 0.25pp simpler-arm tie band",
        confirmation_sha256=read(WORK / "confirmation.json")["sha256"],
    )
    write_json(WORK / "route-selection.json", lock)
    print(
        "refinement locked",
        winner,
        {k: (round(d["macro"], 4), [x["alerts"] for x in d["risk"].values()]) for k, d in record.items()},
        flush=True,
    )


def ship(policy, file):
    parent = joblib.load(WORK / "source-detector.joblib")
    # Always use the fixed original lexical and 56-D style experts, including for a lexical-only fallback.
    reference = joblib.load(WORK / "sparse.joblib")
    scale = read(WORK / "selection.json")["seeds"]["14401"]["scales"]
    bundle = dict(
        schema=1,
        name="supported_style",
        policy=policy,
        threshold=0.0,
        scales={k: scale[k] for k in ("lex", "style")},
        linear={"lex": reference["linear"]["lex"]},
        idf={"char": reference["idf"]["char"]},
        style=reference["style"],
        cohort=parent["cohort"],
    )
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=file.parent) as directory:
        staged = Path(directory) / file.name
        joblib.dump(bundle, staged, compress=5)
        staged.replace(file)


def evaluate(out):
    lock = read(WORK / "route-selection.json")
    rows = cohort({"calibration", *(r for pair in EVALUATIONS.values() for r in pair)})
    rows.extend(r for r in unpack(WORK / "confirmation.jsonl.gz") if r["role"] != "old_risk_dev")
    u, v, s = feature_parts(rows)
    role = np.array([r["role"] for r in rows])
    family = np.array([r["family"] for r in rows])
    y = np.array([r["y"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    pairs = {
        **EVALUATIONS,
        "independent_history": ("family_confirm", "old_confirm"),
        "independent_current": ("family_confirm", "current_confirm"),
        "separate_generator_batches": ("recorded1067", "old_confirm"),
    }
    output = {}
    for label, alpha, path in (
        ("standard", 0.01, FINAL),
        ("higher_recall", 0.02, BUNDLES / "source-recall-v140-high.joblib"),
    ):
        mask = role == "calibration"
        z, route, policy = calibrate(lock["policy"], u, v, s, mask, alpha)
        b, _, base = calibrate(POLICIES["lexical"], u, v, s, mask, alpha)
        flat = 0.65 * u + 0.35 * v
        flatcut = float(np.quantile(flat[mask], 1 - alpha, method="higher"))
        f = flat - flatcut
        ship(policy, path)
        result = {}
        for key, (pos, neg) in pairs.items():
            take = np.isin(role, (pos, neg))
            yy = y[take]
            m = {
                name: metrics(yy, vec[take], 0.0)
                for name, vec in (("lexical", b), ("flat_fusion", f), ("selected", z))
            }
            bpred = b[take] >= 0
            p = z[take] >= 0
            cells = {}
            for ff in sorted(set(family[role == pos])):
                q = (role == pos) & (family == ff)
                cells[ff] = dict(
                    n=int(q.sum()), lexical=int((b[q] >= 0).sum()), selected=int((z[q] >= 0).sum())
                )
            result[key] = dict(
                metrics=m,
                ci=paired_interval(yy, groups[take], bpred, p),
                per_family=cells,
                positive_style_route=float(route[role == pos].mean()),
                negative_style_route=float(route[role == neg].mean()),
                corrections=dict(
                    rescued_fn=int((~bpred & p & (yy == 1)).sum()),
                    lost_tp=int((bpred & ~p & (yy == 1)).sum()),
                    removed_fp=int((bpred & ~p & (yy == 0)).sum()),
                    new_fp=int((~bpred & p & (yy == 0)).sum()),
                ),
                retrospective_at_equal_fp={
                    name: equal_fp(yy, vec[take], m["lexical"]["fp"])
                    for name, vec in (("lexical", b), ("selected", z))
                },
            )
        output[label] = dict(
            policy=policy,
            baseline=base,
            metrics=result,
            qa=raw_verification(path, rows, z, 0.0),
            bundle=dict(file=path.name, bytes=path.stat().st_size, sha256=sha(path.read_bytes())),
        )
    timing = benchmark(
        {
            "selected": FINAL,
            "flat": WORK / "source-detector.joblib",
            "lexical": WORK / "same-data-lexical.joblib",
        },
        rows,
    )
    report = dict(
        snapshot=SNAP_SHA,
        selection=lock,
        confirmation=read(WORK / "confirmation.json"),
        profiles=output,
        cpu_batch1=timing,
        historical717_used_in_refinement=True,
        initial_cohorts_exploratory_after_refinement=True,
    )
    profiles = {k: dict(**v["bundle"], calibration=v["policy"]["actual"]) for k, v in output.items()}
    assert output["higher_recall"]["policy"]["lex_cut"] <= output["standard"]["policy"]["lex_cut"]
    assert output["higher_recall"]["policy"]["style_cut"] <= output["standard"]["policy"]["style_cut"]
    write_json(out, report)
    write_json(BUNDLES / "manifest.json", dict(schema=1, purpose="host architecture research", input_chars=128,
                                               snapshot=SNAP_SHA, calibration_negatives=4202, profiles=profiles))
    print(
        lock["winner"],
        {
            k: (
                d["metrics"]["lexical"]["tp"],
                d["metrics"]["selected"]["tp"],
                d["metrics"]["lexical"]["fp"],
                d["metrics"]["selected"]["fp"],
            )
            for k, d in output["standard"]["metrics"].items()
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "evaluate"))
    p.add_argument(
        "--out", type=Path, default=ROOT / "docs/evidence/paradiseloop-v1.4.0-recall-refinement.json"
    )
    a = p.parse_args()
    with threadpool_limits(limits=1):
        if a.action == "select":
            select()
        else:
            evaluate(a.out)
