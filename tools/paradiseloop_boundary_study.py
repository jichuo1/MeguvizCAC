"""Select a bounded character-boundary reader on development groups, then replay the locked rule."""

import argparse
from pathlib import Path
import re
import sys

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac import paradiseloop_precision as precision
from meguviz_cac.paradiseloop_recall import support_counts
from tools.native_paradiseloop.training_io import read_artifact
from tools.paradiseloop_crossed_generate import read
from tools.paradiseloop_native_sequence import checked_export
from tools.paradiseloop_native_train import DEFAULT_EXPORT, digest
from tools.paradiseloop_precision_exits import fit_rule
from tools.paradiseloop_precision_holdout import WORK as HELD
from tools.paradiseloop_precision_train import lr
from tools.paradiseloop_recall_data import WORK as COHORT, SNAP_SHA, unpack
from tools.paradiseloop_recall_eval import paired_interval
from tools.paradiseloop_recall_train import FIT
from tools.paradiseloop_recheck import write_json

WORK = ROOT / "scratch/paradiseloop-architecture-r6"
REPORT = ROOT / "docs/evidence/paradiseloop-v1.4.0-boundary.json"
NEG = ("dev_negative", "test_negative", "historical717", "old_risk_dev")
PROFILES = ("standard", "recall")
WIDTH = 8
WHITESPACE = re.compile(r"\s\s+")


def load_rows(directory, name, key):
    path = directory / (name + ".jsonl.gz")
    checked_export(path, key)
    return unpack(path)


def parent():
    doc = read(DEFAULT_EXPORT / "source-verified.json")
    path = DEFAULT_EXPORT / doc["native_file"]
    if digest(path) != doc["native_model_sha256"]:
        raise ValueError("source verification digest mismatch")
    return read_artifact(path), doc["native_model_sha256"]


def boundary_counts(texts):
    # Separate namespaces preserve direction. Divide short inputs so each codepoint is read once.
    left, right = [], []
    for text in texts:
        text = WHITESPACE.sub(" ", text)  # Same character stream as sklearn's full lexical analyzer.
        half = (len(text) + 1) // 2
        left.append(text[: min(WIDTH, half)])
        right.append(text[max(half, len(text) - WIDTH) :])
    vec = HashingVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        n_features=32768,
        lowercase=False,
        norm=None,
        alternate_sign=False,
    )
    return hstack((vec.transform(left), vec.transform(right)), format="csr")


def evidence(package, edge, rows):
    texts = [r["text"] for r in rows]
    anchor, lexical = precision.anchor_scores(package["parent"], texts)
    raw = precision.evidence(package, texts, lexical, ("lm_linear", "lm_tree"))
    z = precision.normalized(dict(anchor=anchor, **raw), package["scales"])
    x = edge["idf"].transform(boundary_counts(texts))
    z["edge"] = np.asarray(x @ edge["coef"]).ravel() + edge["bias"]
    z["support"] = support_counts(texts)
    z["length"] = np.array(list(map(len, texts)))
    return z


def stages(z, edge, spec):
    a = z["anchor"]
    e = (z["edge"] - edge["center"]) / edge["width"]
    a = a + np.clip(spec["weight"] * (e - a), -spec["edge_bound"], spec["edge_bound"])
    l, t = z["lm_linear"], z["lm_tree"]
    blend = 0.45 * a + 0.30 * l + 0.25 * t - 0.22 * np.abs(t - l)
    cap = spec["sequence_bound"]
    return a, a + np.clip(blend - a, -cap, cap)


def apply(z, spec, rule, anchor, corrected):
    a, s, length = z["anchor"], z["support"], z["length"]
    b, cap = spec["edge_bound"], spec["sequence_bound"]
    cut, strong, floor = (rule[k] for k in ("reader_cut", "strong_cut", "floor"))

    def allowed(x):
        return (s >= rule["support"]) | (x >= floor)

    score = np.maximum(anchor - strong, np.where(allowed(anchor), corrected - cut, -np.inf))
    lo, hi = a - b, a + b
    sure_pos = (lo >= strong) | (allowed(lo) & (lo - cap >= cut))
    sure_neg = (hi < strong) & (~allowed(hi) | (hi + cap < cut))
    edge_read = ~(sure_neg | sure_pos) & (b > 0)
    seq_read = (anchor < strong) & allowed(anchor) & (anchor + cap >= cut) & (anchor - cap < cut) & (cap > 0)
    if b:
        seq_read &= edge_read
    decision = (length > 0) & (score >= 0)
    if np.any((sure_pos & (length > 0) & ~decision) | (sure_neg & decision)):
        raise ArithmeticError("invalid early exit")
    return decision, edge_read, seq_read


def cost(z, pred, mask):
    _, e, s = pred
    n = z["length"]
    edge = int(np.minimum(n, 2 * WIDTH)[e & mask].sum())
    sequence = int(n[s & mask].sum())
    return dict(
        edge_rows=int((e & mask).sum()),
        sequence_rows=int((s & mask).sum()),
        standalone_edge_characters=edge,
        sequence_characters=sequence,
        separate_pass_characters=edge + sequence,
    )


def counts(rows, mask, decisions):
    y = np.array([r["y"] for r in rows])[mask]
    d = decisions[mask]
    tp, fp = int(d[y == 1].sum()), int(d[y == 0].sum())
    p, n = int(y.sum()), int((y == 0).sum())
    return dict(
        tp=tp,
        fp=fp,
        tn=n - fp,
        fn=p - tp,
        recall=tp / p if p else None,
        fpr=fp / n if n else None,
        accuracy=(tp + n - fp) / (p + n) if p + n else None,
        precision=tp / (tp + fp) if tp + fp else None,
    )


def select():
    WORK.mkdir(parents=True, exist_ok=True)
    base, base_sha = parent()
    old = load_rows(COHORT, "cohort", "sha256")
    fit = [r for r in old if r["role"] in FIT]
    x = boundary_counts([r["text"] for r in fit])
    idf = TfidfTransformer(sublinear_tf=True)
    head = lr().fit(idf.fit_transform(x), [r["y"] for r in fit])
    edge = dict(idf=idf, coef=head.coef_[0], bias=float(head.intercept_[0]))
    old += load_rows(COHORT, "confirmation", "sha256")
    rows = [r for r in old if r["role"] in (*NEG, "dev_positive", "scale_negative", "calibration")]
    z = evidence(base["standard"], edge, rows)
    role, flow = (np.array([r[k] for r in rows]) for k in ("role", "flow"))
    scale, cal, pos = (role == k for k in ("scale_negative", "calibration", "dev_positive"))
    low, center, high = np.quantile(z["edge"][scale], [0.1, 0.5, 0.9])
    edge.update(center=float(center), width=max(1e-5, float((high - low) / 2.563)))
    path = WORK / "boundary.joblib"
    joblib.dump(edge, path)
    use = pos | np.isin(role, NEG)
    fit_groups = {r["group"] for r in fit}
    if fit_groups & {r["group"] for r in rows}:
        raise ValueError("development and fit groups intersect")
    arms = [
        dict(weight=w, edge_bound=b, sequence_bound=cap)
        for w, b in ((0, 0), (0.25, 0.65), (0.5, 0.85), (0.75, 1.0))
        for cap in (0, 0.5, 0.9, 1.25)
    ]
    baseline = dict(weight=0, edge_bound=0, sequence_bound=1.25)

    def measure(pred):
        d = pred[0]
        return dict(
            flow_tp={f: int(d[pos & (flow == f)].sum()) for f in ("old", "new")},
            fp={k: int(d[role == k].sum()) for k in NEG},
            cost=cost(z, pred, use),
        )

    records = []
    for spec in arms:
        a, corrected = stages(z, edge, spec)
        rules, results = {}, {}
        for name in PROFILES:
            prior = base[name]["exit_rule"]
            if spec == baseline:
                rule = prior
            else:
                alpha = (prior["budget"] - 0.5) / cal.sum()
                shape = {k: prior[k] for k in ("fraction", "support", "floor_quantile", "keep_short")}
                center_a, width_a = base[name]["scales"]["anchor"]
                rule = fit_rule(shape, a[cal], corrected[cal], z["support"][cal], alpha, -center_a / width_a)
            rules[name] = rule
            results[name] = measure(apply(z, spec, rule, a, corrected))
        records.append(dict(spec=spec, rules=rules, development=results))
    ref = next(r for r in records if r["spec"] == baseline)

    def gains(r, name):
        v, b = r["development"][name], ref["development"][name]
        return (
            sum(v["flow_tp"].values()) - sum(b["flow_tp"].values()),
            sum(b["fp"].values()) - sum(v["fp"].values()),
            b["cost"]["sequence_characters"] - v["cost"]["sequence_characters"],
        )

    def acceptable(r):
        for name in PROFILES:
            v, b = r["development"][name], ref["development"][name]
            tp, fp, _ = gains(r, name)
            if tp < 0 or fp < 0 or any(v["fp"][k] > b["fp"][k] + 1 for k in NEG):
                return False
            if any(v["flow_tp"][k] < b["flow_tp"][k] - 1 for k in ("old", "new")):
                return False
        return True

    eligible = [r for r in records if r is not ref and acceptable(r)]
    # One development correction resolves a tie in favour of the lower-cost cascade.
    best = max((sum(gains(r, "standard")[:2]) for r in eligible), default=0)
    close = [r for r in eligible if sum(gains(r, "standard")[:2]) >= best - 1]
    winner = max(close, key=lambda r: gains(r, "standard")[2]) if close else ref
    doc = dict(
        snapshot=SNAP_SHA,
        base=base_sha,
        edge_sha256=digest(path),
        width=WIDTH,
        train=len(fit),
        scale=int(scale.sum()),
        calibration=int(cal.sum()),
        arms=records,
        eligible=len(eligible),
        winner=winner,
        reference=ref,
        acceptance="Locked final current TP >= baseline, current FP <= baseline, "
        "combined historical/temporal FP <= baseline; at least one strict quality gain. "
        "Report crossed topics and full reread costs separately.",
    )
    write_json(WORK / "selection.json", doc)
    print("selected", winner["spec"], "eligible", len(eligible))
    for name in PROFILES:
        print(name, ref["development"][name], winner["development"][name])


def verify():
    choice = read(WORK / "selection.json")
    base, base_sha = parent()
    path = WORK / "boundary.joblib"
    if base_sha != choice["base"] or digest(path) != choice["edge_sha256"]:
        raise ValueError("locked model changed")
    edge = joblib.load(path)
    old = load_rows(COHORT, "cohort", "sha256")
    old += load_rows(COHORT, "confirmation", "sha256")
    replay = [
        r for r in old if r["role"] in ("crossed200", "family_confirm", "current_confirm", "old_confirm")
    ]
    rows = load_rows(HELD, "calibrated-evaluation", "digest") + replay
    z = evidence(base["standard"], edge, rows)
    role, family, flow, groups, y = (
        np.array([r[k] for r in rows]) for k in ("role", "family", "flow", "group", "y")
    )
    result = {}
    for name in PROFILES:
        preds = []
        for variant in ("reference", "winner"):
            selected = choice[variant]
            spec, rule = selected["spec"], selected["rules"][name]
            preds.append(apply(z, spec, rule, *stages(z, edge, spec)))
        before, after = [p[0] for p in preds]

        def compare(mask):
            return dict(
                reference=counts(rows, mask, before),
                candidate=counts(rows, mask, after),
                costs=[cost(z, p, mask) for p in preds],
            )

        suites = {}
        for label, pos, neg in (
            ("current", "generated", "current"),
            ("history", "generated", "history"),
            ("temporal", "generated", "temporal"),
            ("confirmation", "family_confirm", "current_confirm"),
        ):
            mask = (role == pos) | (role == neg)
            suites[label] = compare(mask)
            suites[label]["paired_95"] = paired_interval(y[mask], groups[mask], before[mask], after[mask])
        masks = {
            "crossed/" + f + "/" + v: (role == "crossed200") & (family == f) & (flow == v)
            for f, v in sorted(set(zip(family[role == "crossed200"], flow[role == "crossed200"])))
        }
        masks.update(
            {
                "generated/" + f + "/" + v: (role == "generated") & (family == f) & (flow == v)
                for f, v in sorted(set(zip(family[role == "generated"], flow[role == "generated"])))
            }
        )
        for neg in ("current", "history", "temporal", "old_confirm"):
            masks[neg + "/up_to_16"] = (role == neg) & (z["length"] <= 16)
        main = suites["current"]
        tp = main["candidate"]["tp"] - main["reference"]["tp"]
        fp = main["candidate"]["fp"] - main["reference"]["fp"]
        historical = sum(
            suites[k]["candidate"]["fp"] - suites[k]["reference"]["fp"] for k in ("history", "temporal")
        )
        result[name] = dict(
            suites=suites,
            slices={k: compare(v) for k, v in masks.items()},
            passes=tp >= 0 and fp <= 0 and historical <= 0 and (tp > 0 or fp < 0 or historical < 0),
        )
        print(name, "current", main, "history delta", historical, "passes", result[name]["passes"])
    write_json(
        REPORT,
        dict(
            selection=choice, held_digest=read(HELD / "calibrated-evaluation.json")["digest"], profiles=result
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "verify"))
    with threadpool_limits(limits=2):
        (select if p.parse_args().action == "select" else verify)()
