"""Select on development guards, then compare with the immutable former standard at locked thresholds."""

import argparse
import hashlib
from pathlib import Path
import sys
import tempfile

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac import paradiseloop_precision as model
from meguviz_cac.paradiseloop_recall import support_counts
from tools.paradiseloop_crossed_generate import read
from tools.paradiseloop_precision_holdout import WORK
from tools.paradiseloop_recall_data import WORK as PARENT, BUNDLES, unpack, SNAP_SHA
from tools.paradiseloop_recall_eval import metrics, paired_interval, equal_fp
from tools.paradiseloop_recheck import write_json

NEXT = ROOT / "artifacts/v1.4.0-precision"
DEV = {
    "scale_negative",
    "dev_negative",
    "dev_positive",
    "calibration",
    "test_negative",
    "historical717",
    "old_risk_dev",
}
BUDGETS = (0.0075, 0.01, 0.015, 0.02)
OLD_PROFILES = {"standard": "source-recall-v140.joblib", "recall": "source-recall-v140-high.joblib"}


def package():
    p = {"parent": joblib.load(BUNDLES / OLD_PROFILES["standard"])}
    for name in ("sequence", "factors"):
        p.update(joblib.load(WORK / (name + ".joblib")))
    return p


def features(p, rows):
    texts = [r["text"] for r in rows]
    a, raw = model.anchor_scores(p["parent"], texts)
    return dict(anchor=a, **model.evidence(p, texts, raw, model.LANGUAGE | model.FACTORS))


def budget_cut(z, budget):
    return float(np.quantile(z, 1.0 - budget, method="higher"))


def locations(raw, mask):
    out = {}
    for k, v in raw.items():
        a, b, c = np.quantile(v[mask], [0.1, 0.5, 0.9])
        out[k] = (float(b), float(max((c - a) / 2.563, 1e-5)))
    return out


def open_dev():
    rows = unpack(PARENT / "cohort.jsonl.gz") + unpack(PARENT / "confirmation.jsonl.gz")
    return [r for r in rows if r["role"] in DEV]


def select():
    rows = open_dev()
    roles = np.array([r["role"] for r in rows])
    flow = np.array([r["flow"] for r in rows])
    p = package()
    raw = features(p, rows)
    sc = locations(raw, roles == "scale_negative")
    z = model.normalized(raw, sc)
    z["content_pairs"] = support_counts([r["text"] for r in rows])
    dp = roles == "dev_positive"
    cal = roles == "calibration"

    def summary(pred):
        cells = {f: float(pred[dp & (flow == f)].mean()) for f in ("old", "new")}
        return dict(
            tp=int(pred[dp].sum()),
            macro=float(np.mean(list(cells.values()))),
            flow_recall=cells,
            fp={
                s: int(pred[roles == s].sum())
                for s in ("dev_negative", "test_negative", "historical717", "old_risk_dev", "calibration")
            },
        )

    baseline = summary(raw["anchor"] >= 0)
    table = {}
    cuts = {}
    admissible = {}
    for b in BUDGETS:
        k = str(b)
        table[k] = {}
        cuts[k] = {}
        for name, policy in model.POLICIES.items():
            v = model.blend(policy, z)
            cut = budget_cut(v[cal], b)
            m = summary(v >= cut)
            table[k][name] = m
            cuts[k][name] = cut

        def eligible(m):
            fp = m["fp"]
            ref = baseline["fp"]
            return (
                m["macro"] >= baseline["macro"]
                and fp["test_negative"] < ref["test_negative"]
                and fp["dev_negative"] <= ref["dev_negative"] + 1
                and fp["historical717"] + fp["old_risk_dev"] <= ref["historical717"] + ref["old_risk_dev"] + 1
            )

        admissible[k] = [n for n, m in table[k].items() if n != "incumbent" and eligible(m)]
    chosen_budget = 0.0075 if admissible[str(0.0075)] or not admissible[str(0.01)] else 0.01
    options = admissible[str(chosen_budget)]
    if not options:
        # Keep a research challenger for validation; do not equate this fallback with passing the guard.
        options = [
            n
            for n in model.POLICIES
            if n != "incumbent"
            and table[str(chosen_budget)][n]["fp"]["test_negative"] <= baseline["fp"]["test_negative"]
        ]
    if not options:
        options = [n for n in model.POLICIES if n != "incumbent"]
    maximum = max(table[str(chosen_budget)][n]["macro"] for n in options)
    close = [n for n in options if table[str(chosen_budget)][n]["macro"] >= maximum - 0.002]
    choice = min(
        close,
        key=lambda n: (
            sum(
                table[str(chosen_budget)][n]["fp"][k]
                for k in ("test_negative", "historical717", "old_risk_dev")
            ),
            list(model.POLICIES).index(n),
        ),
    )
    spec = dict(
        winner=choice,
        standard_budget=chosen_budget,
        high_recall_budget=0.015,
        policy=model.POLICIES[choice],
        scales=sc,
        cutoffs=cuts,
        development=table,
        admissible=admissible,
        incumbent=baseline,
        guard_passed=choice in admissible[str(chosen_budget)],
        evaluation_digest=read(WORK / "evaluation.json")["digest"],
        promotion_rule="On new texts, standard candidate must have at least incumbent TP, no more contemporary FP, and no more summed contemporary/historical FP, with a strict improvement. Small historical deviations must be disclosed.",
        fit_counts={"positive": 11200, "negative": 9085},
        fit_data_digest=read(PARENT / "cohort.json")["sha256"],
    )
    write_json(WORK / "selection.json", spec)
    for n in model.POLICIES:
        m = table[str(chosen_budget)][n]
        print(n, round(m["macro"], 4), m["fp"], flush=True)
    print("locked", choice, chosen_budget, spec["guard_passed"], baseline, flush=True)


def compact(p, spec, arm, b):
    policy = model.POLICIES[arm]
    needed = set(policy["terms"])
    q = dict(
        schema=1,
        name="precision_fusion",
        parent=p["parent"],
        arm=arm,
        policy=policy,
        scales={k: v for k, v in spec["scales"].items() if k in needed | {"anchor"}},
        threshold=spec["cutoffs"][str(b)][arm],
        training_data=spec["fit_data_digest"],
        input_chars=128,
    )
    if needed & model.LANGUAGE:
        q["sequence"] = p["sequence"]
        q.update({k: p[k] for k in needed & model.LANGUAGE})
    if needed & model.FACTORS:
        q["active"] = p["active"]
        q.update({k: p[k] for k in needed & model.FACTORS})
    return q


def dump(p, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        joblib.dump(p, stage, compress=5)
        stage.replace(path)
    return dict(
        file=path.name, bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )


def evaluate(out):
    spec = read(WORK / "selection.json")
    arm = spec["winner"]
    p = package()
    untouched = unpack(WORK / "evaluation.jsonl.gz")
    known = unpack(PARENT / "cohort.jsonl.gz") + unpack(PARENT / "confirmation.jsonl.gz")
    roles_needed = {
        "fresh_positive",
        "test_negative",
        "crossed200",
        "historical717",
        "previous900",
        "family_confirm",
        "current_confirm",
        "old_confirm",
        "recorded1067",
        "calibration",
    }
    rows = untouched + [r for r in known if r["role"] in roles_needed]
    texts = [r["text"] for r in rows]
    role = np.array([r["role"] for r in rows])
    y = np.array([r["y"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    family = np.array([r["family"] for r in rows])
    lengths = np.array(list(map(len, texts)))
    raw = features(p, rows)
    z = model.normalized(raw, spec["scales"])
    z["content_pairs"] = support_counts(texts)
    alt = model.blend(model.POLICIES[arm], z)
    old = raw["anchor"]
    high_parent = joblib.load(BUNDLES / OLD_PROFILES["recall"])
    high_old = model.anchor_scores(high_parent, texts)[0]
    suites = {
        "new_current": ("generated", "current"),
        "new_history": ("generated", "history"),
        "prior_short_regression": ("fresh_positive", "test_negative"),
        "prior_paired": ("crossed200", "historical717"),
        "prior_900": ("previous900", "historical717"),
        "prior_confirmation": ("family_confirm", "current_confirm"),
        "prior_history": ("family_confirm", "old_confirm"),
        "prior_multifamily": ("recorded1067", "old_confirm"),
    }
    report = {}
    for profile, b, path, inc in (
        ("standard", spec["standard_budget"], "source-standard.joblib", old),
        ("equal_budget", 0.01, None, old),
        ("higher_recall", spec["high_recall_budget"], "source-high-recall.joblib", high_old),
    ):
        cut = spec["cutoffs"][str(b)][arm]
        anchor_cut = spec["cutoffs"][str(b)]["incumbent"]
        same = z["anchor"] - anchor_cut
        suites_report = {}
        for name, pair in suites.items():
            take = np.isin(role, pair)
            yy = y[take]
            a = inc[take] >= 0
            v = alt[take] >= cut
            baseline = metrics(yy, inc[take], 0.0)
            candidate = metrics(yy, alt[take], cut)

            def counts(mask):
                return dict(
                    n=int(mask.sum()),
                    incumbent=int(((inc >= 0) & mask).sum()),
                    candidate=int(((alt >= cut) & mask).sum()),
                )

            slices = {
                s: counts((role == pair[1]) & mask)
                for s, mask in (
                    ("up_to16", lengths <= 16),
                    ("17to32", (lengths > 16) & (lengths <= 32)),
                    ("33to64", (lengths > 32) & (lengths <= 64)),
                    ("over64", lengths > 64),
                )
            }
            suites_report[name] = dict(
                incumbent=baseline,
                candidate=candidate,
                incumbent_rethresholded=metrics(yy, same[take], 0.0),
                ci=paired_interval(yy, groups[take], a, v),
                negative_lengths=slices,
                family={
                    f: counts((role == pair[0]) & (family == f)) for f in sorted(set(family[role == pair[0]]))
                },
                changes=dict(
                    rescued_fn=int((~a & v & (yy == 1)).sum()),
                    lost_tp=int((a & ~v & (yy == 1)).sum()),
                    removed_fp=int((a & ~v & (yy == 0)).sum()),
                    new_fp=int((~a & v & (yy == 0)).sum()),
                ),
                retrospective_fixed_fp={
                    k: equal_fp(yy, m[take], baseline["fp"])
                    for k, m in (("incumbent", inc), ("candidate", alt))
                },
            )
        item = dict(
            budget=b,
            threshold=cut,
            calibration_alerts=int((alt[role == "calibration"] >= cut).sum()),
            incumbent_calibration_alerts=int((inc[role == "calibration"] >= 0).sum()),
            suites=suites_report,
        )
        if path:
            item["bundle"] = dump(compact(p, spec, arm, b), NEXT / path)
        report[profile] = item
    cur = report["standard"]["suites"]["new_current"]
    hist = report["standard"]["suites"]["new_history"]
    b, v = cur["incumbent"], cur["candidate"]
    bh, vh = hist["incumbent"], hist["candidate"]
    qualified = (
        spec["guard_passed"]
        and v["tp"] >= b["tp"]
        and v["fp"] <= b["fp"]
        and v["fp"] + vh["fp"] <= b["fp"] + bh["fp"]
        and (v["tp"] > b["tp"] or v["fp"] + vh["fp"] < b["fp"] + bh["fp"])
    )
    d = dict(
        snapshot=SNAP_SHA,
        holdout=read(WORK / "evaluation.json"),
        selection=spec,
        profiles=report,
        qualified_as_standard=qualified,
    )
    write_json(out, d)
    write_json(
        NEXT / "manifest.json",
        dict(
            schema=1,
            purpose="host architecture research",
            arm=arm,
            standard_promoted=qualified,
            profiles={k: s["bundle"] for k, s in report.items() if "bundle" in s},
            input_chars=128,
        ),
    )
    print(
        "qualifies",
        qualified,
        [
            (k, s["candidate"]["tp"], s["candidate"]["fp"], s["incumbent"]["tp"], s["incumbent"]["fp"])
            for k, s in report["standard"]["suites"].items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select", "evaluate"))
    p.add_argument("--out", type=Path, default=ROOT / "docs/evidence/paradiseloop-v1.4.0-precision.json")
    a = p.parse_args()
    with threadpool_limits(limits=2):
        if a.stage == "select":
            select()
        else:
            evaluate(a.out)
