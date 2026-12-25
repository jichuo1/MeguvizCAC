"""Lock a shared false-positive budget for an incumbent confidence exit and a sequence re-read."""

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac import paradiseloop_precision as model
from meguviz_cac.paradiseloop_recall import support_counts
from tools.paradiseloop_precision_study import NEXT, OLD_PROFILES, budget_cut, dump
from tools.paradiseloop_precision_holdout import WORK
from tools.paradiseloop_recall_data import BUNDLES, WORK as PARENT, unpack, SNAP_SHA
from tools.paradiseloop_recall_refine import at_budget
from tools.paradiseloop_recall_eval import metrics, paired_interval, equal_fp
from tools.paradiseloop_recheck import write_json
from tools.paradiseloop_crossed_generate import read

ARTIFACT = ROOT / "artifacts/v1.4.0-sequence-exits"
CALIBRATED_ARTIFACT = ROOT / "artifacts/v1.4.0-sequence-calibrated"
DEV = {
    "dev_positive",
    "dev_negative",
    "test_negative",
    "historical717",
    "old_risk_dev",
    "calibration",
    "crossed200",
}
OLD_SUITES = {
    "prior_short_regression": ("fresh_positive", "test_negative"),
    "prior_paired": ("crossed200", "historical717"),
    "prior_900": ("previous900", "historical717"),
    "prior_confirmation": ("family_confirm", "current_confirm"),
    "prior_history": ("family_confirm", "old_confirm"),
    "prior_multifamily": ("recorded1067", "old_confirm"),
}


def components(p, rows):
    texts = [r["text"] for r in rows]
    anchor, lex = model.anchor_scores(p["parent"], texts)
    z = model.normalized(model.evidence(p, texts, lex, p["policy"]["terms"]), p["scales"])
    z["anchor"] = (anchor - p["scales"]["anchor"][0]) / p["scales"]["anchor"][1]
    support = support_counts(texts)
    z["content_pairs"] = support
    return z["anchor"], model.blend(p["policy"], z), support, anchor


def fit_rule(spec, a, z, s, alpha, inc_zero):
    total = int(np.ceil(alpha * len(a)))
    shortcut = min(inc_zero, budget_cut(a, alpha))
    short = s < spec["support"]
    reserved = short & (a >= shortcut) if spec["keep_short"] else np.zeros(len(a), bool)
    balance = total - int(reserved.sum())
    if balance < 0:
        return None
    quota = round(balance * spec["fraction"])
    rule = dict(
        **spec,
        short_cut=float(shortcut),
        strong_cut=at_budget(a[~reserved], quota),
        floor=float(np.quantile(a, spec["floor_quantile"])),
        budget=total,
    )
    direct, allow = model.first_exit(rule, a, s)
    balance = total - int((direct >= 0).sum())
    if balance < 0:
        return None
    rule["reader_cut"] = at_budget(z[(direct < 0) & allow], balance)
    signed, _, _ = apply(rule, a, z, s)
    rule["calibration_alerts"] = int((signed >= 0).sum())
    assert rule["calibration_alerts"] <= total
    return rule


def apply(rule, a, z, s):
    direct, allow = model.first_exit(rule, a, s)
    return np.maximum(direct, np.where(allow, z - rule["reader_cut"], -np.inf)), direct, allow


def select():
    p = joblib.load(NEXT / "source-standard.joblib")
    rows = [
        r
        for r in unpack(PARENT / "cohort.jsonl.gz") + unpack(PARENT / "confirmation.jsonl.gz")
        if r["role"] in DEV
    ]
    roles = np.array([r["role"] for r in rows])
    flow = np.array([r["flow"] for r in rows])
    a, z, s, inc = components(p, rows)
    cal = roles == "calibration"
    dp = roles == "dev_positive"
    inc_zero = -p["scales"]["anchor"][0] / p["scales"]["anchor"][1]

    def measure(pred):
        return dict(
            macro=float(np.mean([pred[dp & (flow == f)].mean() for f in ("old", "new")])),
            paired=int(pred[roles == "crossed200"].sum()),
            fp={
                k: int(pred[roles == k].sum())
                for k in ("dev_negative", "test_negative", "historical717", "old_risk_dev")
            },
        )

    ref = measure(inc >= 0)
    table = {}
    eligible = {}
    for alpha in (0.0075, 0.01):
        k = str(alpha)
        table[k] = {}
        eligible[k] = []
        for fraction in (0.1, 0.25, 0.4, 0.55, 0.7):
            for support, q, keep in (
                (0, 0, False),
                (8, 0.90, False),
                (12, 0.95, False),
                (16, 0.96, False),
                (12, 0, True),
                (16, 0, True),
            ):
                key = f"share{fraction}_pairs{support}_q{q}_keep{int(keep)}"
                arm = dict(fraction=fraction, support=support, floor_quantile=q, keep_short=keep)
                rule = fit_rule(arm, a[cal], z[cal], s[cal], alpha, inc_zero)
                if rule is None:
                    continue
                m = measure(apply(rule, a, z, s)[0] >= 0)
                fp = m["fp"]
                old = ref["fp"]
                table[k][key] = dict(metrics=m, spec=arm)
                if (
                    m["macro"] >= ref["macro"]
                    and m["paired"] >= ref["paired"]
                    and fp["test_negative"] < old["test_negative"]
                    and fp["dev_negative"] <= old["dev_negative"] + 1
                    and fp["historical717"] <= old["historical717"]
                    and fp["old_risk_dev"] <= old["old_risk_dev"] + 1
                ):
                    eligible[k].append(key)
    alpha = 0.0075 if eligible["0.0075"] or not eligible["0.01"] else 0.01
    k = str(alpha)
    choices = eligible[k]
    if not choices:
        choices = [
            n for n, d in table[k].items() if d["metrics"]["fp"]["test_negative"] < ref["fp"]["test_negative"]
        ]

    def rank(n):
        m = table[k][n]["metrics"]
        return (
            min(m["macro"] - ref["macro"], (m["paired"] - ref["paired"]) / 200),
            m["macro"],
            -sum(m["fp"].values()),
            m["paired"],
        )

    winner = max(choices, key=rank)
    arm = table[k][winner]["spec"]
    rules = {}
    for name, b in (("standard", alpha), ("equal_budget", 0.01), ("higher_recall", 0.015)):
        rules[name] = fit_rule(arm, a[cal], z[cal], s[cal], b, inc_zero)
        if rules[name] is None:
            raise ValueError("insufficient budget")
    result = dict(
        winner=winner,
        standard_budget=alpha,
        guard_passed=winner in eligible[k],
        development=table,
        eligible=eligible,
        reference=ref,
        rules=rules,
        paired200_used_for_selection=True,
        second_digest=read(WORK / "decision-evaluation.json")["digest"],
        replication_digest=read(WORK / "replication.json")["digest"],
        promotion="lock before second panel; recall and accuracy must not fall, contemporary & combined FP cannot increase, and at least one strict gain",
    )
    write_json(WORK / "exit-selection.json", result)
    print("exit choice", winner, alpha, len(eligible[k]), table[k][winner]["metrics"], ref, flush=True)


def select_budget():
    original = read(WORK / "exit-selection.json")
    spec = original["development"][str(original["standard_budget"])][original["winner"]]["spec"]
    p = joblib.load(NEXT / "source-standard.joblib")
    rows = [
        r
        for r in unpack(PARENT / "cohort.jsonl.gz") + unpack(PARENT / "confirmation.jsonl.gz")
        if r["role"] in DEV
    ]
    roles = np.array([r["role"] for r in rows])
    flow = np.array([r["flow"] for r in rows])
    cal = roles == "calibration"
    pos = roles == "dev_positive"
    a, z, s, inc = components(p, rows)
    older = model.anchor_scores(joblib.load(BUNDLES / OLD_PROFILES["recall"]), [r["text"] for r in rows])[0]
    zero = -p["scales"]["anchor"][0] / p["scales"]["anchor"][1]

    def counts(pred):
        return dict(
            macro=float(np.mean([pred[pos & (flow == f)].mean() for f in ("old", "new")])),
            paired=int(pred[roles == "crossed200"].sum()),
            fp={
                k: int(pred[roles == k].sum())
                for k in ("dev_negative", "test_negative", "historical717", "old_risk_dev")
            },
        )

    choices = {}
    curves = {}
    passed = {}
    refs = {}
    for profile, base, low, high in (("standard", inc, 32, 43), ("higher_recall", older, 44, 85)):
        reference = counts(base >= 0)
        opts = []
        curves[profile] = {}
        refs[profile] = reference
        for limit in range(low, high + 1):
            # This count maps to an interior point of the desired order statistic interval.
            rule = fit_rule(spec, a[cal], z[cal], s[cal], (limit - 0.5) / int(cal.sum()), zero)
            if rule is None:
                continue
            value = counts(apply(rule, a, z, s)[0] >= 0)
            ok = (
                value["macro"] >= reference["macro"]
                and value["paired"] >= reference["paired"]
                and all(value["fp"][k] <= reference["fp"][k] for k in reference["fp"])
                and value["fp"]["test_negative"] < reference["fp"]["test_negative"]
            )
            curves[profile][limit] = dict(**value, passed=ok)
            if ok:
                opts.append((limit, rule))
        passed[profile] = bool(opts)
        choices[profile] = opts[0][1] if opts else original["rules"][profile]
    choices["equal_budget"] = original["rules"]["equal_budget"]
    answer = dict(
        winner=original["winner"],
        rules=choices,
        guard_passed=all(passed.values()),
        passed_by_profile=passed,
        standard_budget=choices["standard"]["budget"] / int(cal.sum()),
        development=curves,
        reference=refs,
        primary_digest=read(WORK / "calibrated-evaluation.json")["digest"],
        rule="same frozen exits and weights; smallest integer budget meeting both recall guards and all proxy false-positive caps; require noninferior TP and contemporary FP and summed FP on a further panel before promotion",
    )
    write_json(WORK / "minimum-budget-selection.json", answer)
    print(
        "minimum locked quotas",
        [(k, x["calibration_alerts"]) for k, x in choices.items()],
        passed,
        flush=True,
    )


def evaluate(out, minimum=False):
    choice = read(WORK / ("minimum-budget-selection.json" if minimum else "exit-selection.json"))
    p = joblib.load(NEXT / "source-standard.joblib")
    rows = unpack(WORK / "decision-evaluation.jsonl.gz") + unpack(WORK / "replication.jsonl.gz")
    if minimum:
        rows.extend(
            dict(r, role="final_" + r["role"]) for r in unpack(WORK / "calibrated-evaluation.jsonl.gz")
        )
    first = unpack(WORK / "evaluation.jsonl.gz")
    rows.extend([dict(r, role="first_" + r["role"]) for r in first])
    need = {role for pair in OLD_SUITES.values() for role in pair}
    rows.extend(
        r
        for r in unpack(PARENT / "cohort.jsonl.gz") + unpack(PARENT / "confirmation.jsonl.gz")
        if r["role"] in need
    )
    role = np.array([r["role"] for r in rows])
    y = np.array([r["y"] for r in rows])
    family = np.array([r["family"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    size = np.array([len(r["text"]) for r in rows])
    a, z, s, inc = components(p, rows)
    hi = model.anchor_scores(joblib.load(BUNDLES / OLD_PROFILES["recall"]), [r["text"] for r in rows])[0]
    suites = {
        **OLD_SUITES,
        "new_current": ("generated", "current"),
        "new_history": ("generated", "history"),
        "first_current": ("first_generated", "first_current"),
        "first_history": ("first_generated", "first_history"),
    }
    for name in ("current_replay", "early2021_22"):
        if (role == name).any():
            suites[name] = ("generated", name)
    if minimum:
        for neg in ("current", "history", "temporal"):
            if (role == ("final_" + neg)).any():
                suites["final_" + neg] = ("final_generated", "final_" + neg)
    profiles = {}
    decisions = {}
    for profile, rule in choice["rules"].items():
        parent = hi if profile == "higher_recall" else inc
        score, direct, allow = apply(rule, a, z, s)
        decisions[profile] = score >= 0
        stats = {}
        for name, pair in suites.items():
            m = np.isin(role, pair)
            yy = y[m]
            old = parent[m] >= 0
            actions = score[m] >= 0

            def counts(mask):
                return dict(
                    n=int(mask.sum()), old=int((parent[mask] >= 0).sum()), new=int((score[mask] >= 0).sum())
                )

            stats[name] = dict(
                incumbent=metrics(yy, parent[m], 0),
                candidate=metrics(yy, score[m], 0),
                ci=paired_interval(yy, groups[m], old, actions),
                corrections=dict(
                    rescued_fn=int((~old & actions & (yy == 1)).sum()),
                    lost_tp=int((old & ~actions & (yy == 1)).sum()),
                    removed_fp=int((old & ~actions & (yy == 0)).sum()),
                    new_fp=int((~old & actions & (yy == 0)).sum()),
                ),
                families={
                    f: counts((role == pair[0]) & (family == f)) for f in sorted(set(family[role == pair[0]]))
                },
                negative_lengths={
                    f: counts((role == pair[1]) & mask)
                    for f, mask in (
                        ("up_to16", size <= 16),
                        ("17_to32", (size > 16) & (size <= 32)),
                        ("33_to64", (size > 32) & (size <= 64)),
                        ("over64", size > 64),
                    )
                },
                equal_fp={
                    k: equal_fp(yy, v[m], int(old[yy == 0].sum()))
                    for k, v in (("incumbent", parent), ("candidate", score))
                },
            )
        # On the new panel, compare to the deployed predecessor at its own locked operating point.
        primary = "final_current" if minimum else "new_current"
        old = stats[primary]["incumbent"]
        new = stats[primary]["candidate"]
        guards = (
            [k for k in ("final_current", "final_history", "final_temporal") if k in stats]
            if minimum
            else ["new_current", "new_history"]
        )
        ofp = sum(stats[k]["incumbent"]["fp"] for k in guards)
        nfp = sum(stats[k]["candidate"]["fp"] for k in guards)
        replay = None if minimum else stats.get("current_replay")
        guard = choice["passed_by_profile"].get(profile, False) if minimum else choice["guard_passed"]
        accepted = (
            guard
            and new["tp"] >= old["tp"]
            and new["fp"] <= old["fp"]
            and nfp <= ofp
            and (not replay or replay["candidate"]["fp"] <= replay["incumbent"]["fp"])
            and (new["tp"] > old["tp"] or nfp < ofp)
        )
        seq_needed = (direct < 0) & allow
        if "bound" in p["policy"]:
            seq_needed &= (a + p["policy"]["bound"] >= rule["reader_cut"]) & (
                a - p["policy"]["bound"] < rule["reader_cut"]
            )
        q = dict(p, exit_rule=rule, threshold=0.0)
        item = dict(
            rule=rule,
            suites=stats,
            accepted=accepted if profile != "equal_budget" else None,
            reader_calls_new={
                k: dict(n=int((role == k).sum()), calls=int(seq_needed[role == k].sum()))
                for k in (
                    ("final_generated", "final_current", "final_history", "final_temporal")
                    if minimum
                    else ("generated", "current", "history")
                )
            },
        )
        target = CALIBRATED_ARTIFACT if minimum else ARTIFACT
        if profile != "equal_budget":
            item["bundle"] = dump(
                q,
                target / ("source-standard.joblib" if profile == "standard" else "source-high-recall.joblib"),
            )
        profiles[profile] = item
    monotone = not np.any(decisions["standard"] & ~decisions["higher_recall"])
    if minimum:
        normal = choice["rules"]["standard"]
        high = choice["rules"]["higher_recall"]
        if not monotone or any(high[k] > normal[k] for k in ("strong_cut", "reader_cut", "short_cut")):
            raise ValueError("recall profile must preserve all standard positive decisions")
    d = dict(
        snapshot=SNAP_SHA,
        selection=choice,
        profiles=profiles,
        second_panel=read(WORK / "decision-evaluation.json"),
        first_panel=read(WORK / "evaluation.json"),
        replication=read(WORK / "replication.json"),
        no_standard_alert_lost_on_high=monotone,
    )
    if minimum:
        d["verification_panel"] = read(WORK / "calibrated-evaluation.json")
    write_json(out, d)
    write_json(
        target / "manifest.json",
        dict(
            schema=1,
            purpose="host architecture research",
            input_chars=128,
            standard_promoted=profiles["standard"]["accepted"],
            high_promoted=profiles["higher_recall"]["accepted"],
            architecture=p["arm"],
            snapshot_sha256=SNAP_SHA,
            calibration_negatives=4202,
            calibrated_alert_counts={
                k: v["rule"]["calibration_alerts"] for k, v in profiles.items() if "bundle" in v
            },
            profiles={k: s["bundle"] for k, s in profiles.items() if "bundle" in s},
        ),
    )
    for name, pf in profiles.items():
        print(
            name,
            pf["accepted"],
            [
                (
                    k,
                    row["candidate"]["tp"],
                    row["candidate"]["fp"],
                    row["incumbent"]["tp"],
                    row["incumbent"]["fp"],
                )
                for k, row in pf["suites"].items()
            ],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select", "evaluate", "select-budget", "verify-budget"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    with threadpool_limits(limits=2):
        if a.stage == "select":
            select()
        elif a.stage == "select-budget":
            select_budget()
        else:
            fine = a.stage == "verify-budget"
            evaluate(
                a.out
                or ROOT
                / "docs/evidence"
                / (
                    "paradiseloop-v1.4.0-precision-final.json"
                    if fine
                    else "paradiseloop-v1.4.0-precision-exits.json"
                ),
                fine,
            )
