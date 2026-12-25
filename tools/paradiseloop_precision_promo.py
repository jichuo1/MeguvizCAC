"""Scope-separated and hard-pair promotion readouts, using the existing full-comment training rows."""

import argparse
from collections import Counter, defaultdict
import json
import re
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import joblib
import numpy as np
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import paradiseloop_coverage as coverage
from tools import paradiseloop_recheck as base
from tools.paradiseloop_precision_holdout import WORK
from tools.paradiseloop_recall_data import SNAP, SNAP_SHA
from tools.paradiseloop_recall_eval import metrics, paired_interval
from tools.paradiseloop_crossed_generate import read, sha

QUOTED = re.compile(r'“[^”\n]{1,500}”|「[^」\n]{1,500}」|『[^』\n]{1,500}』|"[^"\n]{1,500}"')
CLAUSE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;\n]*")
REPORT = re.compile(
    r"有人.{0,5}(?:说|让|喊)|他(?:们)?说|她(?:们)?说|原话|转述|举报|警惕|请勿|不要(?:加|信|买|点)|别(?:信|加群|上当|去买)|劝退|骗子"
)
NEW_LAYERS = ("v12_gold_v2", "v11_wave1_gold", "v11_wave2_gold", "v11_wave25_gold", "v121_wave3_gold")
PROMO_EXPORT = ROOT / "artifacts/v1.4.0-promo-rank/promo-ranking.joblib"


def fields(text):
    quoted = []

    def extract(m):
        quoted.append(m[0])
        return " "

    body = QUOTED.sub(extract, text)
    own = []
    reported = list(quoted)
    for m in CLAUSE.finditer(body):
        (reported if REPORT.search(m[0]) else own).append(m[0])
    return " ".join(own), " ".join(reported)


def make_panel(texts, groups, sets):
    blocked = set(groups[np.concatenate([sets["train"], sets["select"], sets["finale"]])])
    seen = {base.template(t[:128]) for t in texts}
    key = read(SNAP / "scratch/paradiseloop-review-600/coordinator-key.json")
    review = {r["group_sha"] for r in key["cases"].values()}
    entries = defaultdict(list)
    with base.open_db(SNAP / "master.sqlite3") as db:
        for layer in NEW_LAYERS:
            for r in base.read_layer(db, layer):
                if r["origin_type"] != "real_bili" or not r["video_id"]:
                    continue
                group = base.row_group(r)
                if group in blocked or sha(group.encode()) in review:
                    continue
                y = base.binary_scores(r)[1]
                if y < 0:
                    continue
                t = base.normalize(r["text"])
                k = base.template(t[:128])
                if t and k not in seen:
                    entries[k].append((r["text_sha"], t, y, group))
    records = []
    for bucket in entries.values():
        if len({r[2] for r in bucket}) == 1:
            records.append(min(bucket))
    records.sort(key=lambda r: r[0])
    return records


def scored(model, mats):
    return {n: np.asarray(mats[k] @ w).ravel() + bias for n, (k, w, bias) in model.items()}


def score_export(pkg, raw):
    if not raw:
        return []
    texts = [base.normalize(t) for t in raw]
    x = pkg["idf"].transform(base.hasher().transform(texts))
    if pkg["space"] == "scope":
        own, reported = zip(*(fields(t) for t in texts))
        x = hstack(
            (
                x,
                pkg["idf"].transform(base.hasher().transform(own)),
                pkg["idf"].transform(base.hasher().transform(reported)),
            ),
            format="csr",
        )
    scores = x @ pkg["coef"] + pkg["intercept"]
    cut = pkg["threshold"]
    return [dict(score=float(v), threshold=cut, alert=bool(t and v >= cut)) for t, v in zip(texts, scores)]


def run(out):
    with patch.object(base, "ROOT", SNAP):
        text, y, groups, sets, _ = coverage.load_full(SNAP / "master.sqlite3")
    panel = make_panel(text, groups, sets)
    orig = len(text)
    sets["new_panel"] = np.arange(orig, orig + len(panel))
    text = text + [r[1] for r in panel]
    y = np.r_[y[:, 1], np.array([r[2] for r in panel])]
    groups = np.r_[groups, [r[3] for r in panel]]
    tr = sets["train"]
    fit = tr[y[tr] >= 0]
    lab = y[fit]
    vect = base.hasher()
    raw = vect.transform(text)
    idf = TfidfTransformer(sublinear_tf=True).fit(raw[tr])
    x = idf.transform(raw)
    own, report = zip(*(fields(t) for t in text))
    # Both scope channels reuse train-only IDF. Same underlying comment and characters for all arms.
    xs = hstack((x, idf.transform(vect.transform(own)), idf.transform(vect.transform(report))), format="csr")
    mats = {"full": x, "scope": xs}
    heads = {}
    pairs = []
    pi = fit[lab == 1]
    ni = fit[lab == 0]
    sim = (x[pi] @ x[ni].T).toarray()
    neglen = np.array([len(text[i]) for i in ni])
    used = Counter()
    for j, pos in enumerate(pi):
        score = sim[j].copy()
        score[
            (groups[ni] == groups[pos])
            | (neglen > max(32, len(text[pos]) * 2))
            | (neglen * 2 < min(len(text[pos]), 512))
        ] = -1
        local = set()
        for n in np.argsort(-score, kind="stable"):
            if score[n] <= 0:
                break
            idx = int(ni[n])
            if groups[idx] in local or used[idx] >= 8:
                continue
            pairs.append((int(pos), idx))
            local.add(groups[idx])
            used[idx] += 1
            if len(local) == 6:
                break
    a, b = map(np.array, zip(*pairs))
    for kind, matrix in mats.items():
        for n, weight in (("point", 0.0), ("rank", 0.25)):
            xx = matrix[fit]
            yy = lab
            sw = np.ones(len(fit))
            if weight:
                diff = matrix[a] - matrix[b]
                xx = vstack((xx, diff, -diff), format="csr")
                yy = np.r_[lab, np.ones(len(a)), np.zeros(len(a))]
                sw = np.r_[sw, np.full(2 * len(a), weight)]
            m = LogisticRegression(C=4, solver="liblinear", max_iter=500, random_state=14501).fit(
                xx, yy, sample_weight=sw
            )
            heads[kind + "_" + n] = (kind, m.coef_[0], float(m.intercept_[0]))
    pred = scored(heads, mats)
    trainneg = fit[lab == 0]

    def z(v):
        a, b, c = np.quantile(v[trainneg], [0.1, 0.5, 0.9])
        return (v - b) / max((c - a) / 2.563, 1e-4)

    for n in ("full_rank", "scope_point", "scope_rank"):
        pred["blend_" + n] = 0.6 * z(pred["full_point"]) + 0.4 * z(pred[n])
    select = sets["select"]
    select = select[y[select] >= 0]
    md = np.array([base.hnum("r4-promo-develop|" + groups[i]) % 2 == 0 for i in select])
    dev = select[md]
    cal = select[~md]
    cal = cal[y[cal] == 0]
    cuts = {n: float(np.quantile(v[cal], 0.99, method="higher")) for n, v in pred.items()}
    sel = {k: metrics(y[dev], v[dev], cuts[k]) for k, v in pred.items()}
    old = sel["full_point"]
    eligible = [k for k, m in sel.items() if m["fp"] <= old["fp"] and m["tp"] >= old["tp"]]
    winner = max(eligible, key=lambda k: (sel[k]["tp"], -sel[k]["fp"], sel[k]["ap"]))
    base.write_json(WORK / "promo-selection.json", dict(winner=winner, dev=sel, cut=cuts))
    tight = float(np.quantile(pred[winner][cal], 0.9925, method="higher"))
    suites = {}
    for name in ("test", "finale", "transfer", "transfer_strict", "new_panel"):
        idx = sets[name]
        idx = idx[y[idx] >= 0]
        labels = y[idx]
        if len(np.unique(labels)) < 2:
            suites[name] = dict(n=len(idx), positives=int(labels.sum()))
            continue
        table = {k: metrics(labels, v[idx], cuts[k]) for k, v in pred.items()}
        ci = paired_interval(
            labels,
            groups[idx],
            pred["full_point"][idx] >= cuts["full_point"],
            pred[winner][idx] >= cuts[winner],
        )
        suites[name] = dict(
            metrics=table,
            ci=ci,
            video_groups=len(set(groups[idx])),
            tight=metrics(labels, pred[winner][idx], tight),
        )
    # Fold the fixed mixture into a single linear readout. A full-document head occupies
    # only the first channel when fused with the three-channel scope representation.
    source = winner.removeprefix("blend_")
    space, coef, intercept = heads[source]
    if winner.startswith("blend_"):

        def scale(k):
            lo, m, hi = np.quantile(pred[k][trainneg], [0.1, 0.5, 0.9])
            return m, max((hi - lo) / 2.563, 1e-4)

        fm, fs = scale("full_point")
        sm, ss = scale(source)
        coef = 0.4 * coef / ss
        coef[: x.shape[1]] += 0.6 * heads["full_point"][1] / fs
        intercept = 0.4 * (intercept - sm) / ss + 0.6 * (heads["full_point"][2] - fm) / fs
    reproduced = mats[space] @ coef + intercept
    exported_cut = float(np.quantile(reproduced[cal], 0.99, method="higher"))
    exported_tight = float(np.quantile(reproduced[cal], 0.9925, method="higher"))
    export = dict(
        idf=idf,
        space=space,
        coef=coef,
        intercept=intercept,
        threshold=exported_cut,
        tight_threshold=exported_tight,
    )
    dest = PROMO_EXPORT
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        staged = Path(td) / dest.name
        joblib.dump(export, staged, compress=5)
        staged.replace(dest)
    error = float(np.max(np.abs(reproduced - pred[winner])))
    assert error < 1e-7 and not np.any((reproduced >= exported_cut) != (pred[winner] >= cuts[winner]))
    assert not np.any((reproduced >= exported_tight) != (pred[winner] >= tight))
    base.write_json(
        out,
        dict(
            snapshot=SNAP_SHA,
            winner=winner,
            pair_count=len(a),
            fit_rows=len(fit),
            fit_positives=len(pi),
            selection=sel,
            calibrated_alerts={k: int((v[cal] >= cuts[k]).sum()) for k, v in pred.items()},
            new_panel_hash=sha("\n".join(r[0] for r in panel).encode()),
            suites=suites,
            tight_cut=tight,
            tight_calibration_alerts=int((pred[winner][cal] >= tight).sum()),
            export_rows=len(text),
            export_max_delta=error,
            bundle_bytes=dest.stat().st_size,
            bundle_sha256=sha(dest.read_bytes()),
        ),
    )
    joblib.dump(
        dict(
            heads=heads,
            idf=idf,
            selected=winner,
            cuts=cuts,
            normalization={
                k: np.quantile(v[trainneg], [0.1, 0.5, 0.9]).tolist() for k, v in pred.items() if k in heads
            },
        ),
        WORK / "promo-challengers.joblib",
        compress=3,
    )
    print(
        "promo",
        winner,
        len(panel),
        len(a),
        [
            (
                k,
                s.get("metrics", {}).get(winner, {}).get("tp"),
                s.get("metrics", {}).get(winner, {}).get("fp"),
            )
            for k, s in suites.items()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, default=ROOT / "docs/evidence/paradiseloop-v1.4.0-precision-promo.json"
    )
    p.add_argument("--text", action="append")
    p.add_argument("--tight", action="store_true")
    p.add_argument("--backend", choices=("auto", "cpp", "python"), default="auto", help="scoring backend")
    a = p.parse_args()
    if not a.text and a.backend != "auto":
        p.error("--backend selects a scoring backend with --text. Use paradiseloop_native_train.py train promo to fit the native heads.")
    with threadpool_limits(limits=2):
        if a.text:
            from tools.native_paradiseloop.training_io import verified_runtime, score_texts

            native = verified_runtime(ROOT, "promo", a.backend)
            if native:
                exe, model, receipt = native
                work = ROOT / "scratch/paradiseloop-native"
                work.mkdir(parents=True, exist_ok=True)
                values = score_texts(exe, "promo", model, a.text, False, work)[:, 1]
                cut = receipt["rank_thresholds"][int(a.tight)]
                output = [
                    dict(score=float(v), threshold=cut, alert=bool(v >= cut and base.normalize(t)))
                    for v, t in zip(values, a.text)
                ]
            else:
                pkg = joblib.load(PROMO_EXPORT)
                if a.tight:
                    pkg["threshold"] = pkg["tight_threshold"]
                output = score_export(pkg, a.text)
            print(json.dumps(output, ensure_ascii=False))
        else:
            run(a.out)
