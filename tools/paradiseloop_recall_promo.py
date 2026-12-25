"""Compare full-document and latent-window promotion heads on the existing video splits."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac.paradiseloop_recall import vectorizer
from tools import paradiseloop_coverage as coverage
from tools import paradiseloop_recheck as base
from tools.paradiseloop_recall_data import WORK, SNAP, SNAP_SHA
from tools.paradiseloop_recall_train import quantile
from tools.paradiseloop_recall_eval import metrics, paired_interval, equal_fp

SPECS = {
    "full": ("full",),
    "weighted": ("weighted",),
    "gapped": ("gapped",),
    "full_and_weighted": ("full", "weighted"),
    "full_and_local": ("full", "mil"),
    "gapped_and_local": ("gapped", "mil"),
    "local": ("mil",),
}


def windows(t):
    if len(t) <= 96:
        return [t]
    starts = sorted(set(range(0, len(t) - 95, 48)) | {len(t) - 96})
    return [t[a : a + 96] for a in starts]


def blocks(texts):
    spans = [windows(t) for t in texts]
    ptr = np.r_[0, np.cumsum([len(s) for s in spans])]
    return [s for chunks in spans for s in chunks], ptr


def fit(x, y):
    m = LogisticRegression(C=4, max_iter=500, solver="liblinear", random_state=1400)
    return m.fit(x, y)


def heads(pkg, texts, required):
    char = pkg["idf"].transform(vectorizer("char").transform(texts))
    z = {}
    for name in ("full", "weighted"):
        if name in required:
            coef, bias = pkg[name]
            z[name] = np.asarray(char @ coef).ravel() + bias
    if "gapped" in required:
        gap = pkg["gap_idf"].transform(vectorizer("gap").transform(texts))
        a, b, bias = pkg["gapped"]
        z["gapped"] = np.asarray(char @ a + gap @ b).ravel() + bias
    if "mil" in required:
        local, ptr = blocks(texts)
        sub = pkg["idf"].transform(vectorizer("char").transform(local))
        coef, bias = pkg["mil"]
        m = np.asarray(sub @ coef).ravel() + bias
        z["mil"] = np.maximum.reduceat(m, ptr[:-1])
    return z


def combine(name, z, scale):
    keys = SPECS[name]
    if len(keys) == 1:
        return z[keys[0]]

    def norm(k):
        return (z[k] - scale[k][0]) / scale[k][1]

    return 0.65 * norm(keys[0]) + 0.35 * norm(keys[1])


def scores(pkg, raw):
    texts = [base.normalize(t) for t in raw]
    if not texts:
        return []
    s = combine(pkg["name"], heads(pkg, texts, SPECS[pkg["name"]]), pkg["scale"])
    return [
        dict(score=float(v), threshold=pkg["cut"], alert=bool(t and v >= pkg["cut"]))
        for t, v in zip(texts, s)
    ]


def run(out):
    with patch.object(base, "ROOT", SNAP):
        texts, labels, groups, sets, audit = coverage.load_full(SNAP / "master.sqlite3")
    y = labels[:, 1]
    tr = sets["train"]
    known = tr[y[tr] >= 0]
    vect = vectorizer("char")
    v2 = vectorizer("gap")
    ids = TfidfTransformer(sublinear_tf=True).fit(vect.transform([texts[i] for i in tr]))
    g_id = TfidfTransformer(sublinear_tf=True).fit(v2.transform([texts[i] for i in tr]))
    tt = [texts[i] for i in known]
    yy = y[known]
    x = ids.transform(vect.transform(tt))
    g = g_id.transform(v2.transform(tt))
    base_m = fit(x, yy)
    wide = fit(hstack((x, g), format="csr"), yy)
    binary = x.copy()
    binary.data[:] = 1
    pos = np.asarray(binary[yy == 1].sum(0)).ravel()
    neg = np.asarray(binary[yy == 0].sum(0)).ravel()
    ratio = 0.25 + np.clip(
        np.abs(np.log((pos + 1) / (yy.sum() + 2)) - np.log((neg + 1) / ((1 - yy).sum() + 2))), 0, 4
    )
    weighted = fit(x.multiply(ratio), yy)
    # One witness per training document, both positive evidence and hard negative windows are reselected.
    window_text, ptr = blocks(tt)
    wx = ids.transform(vect.transform(window_text))
    local = base_m
    for _ in range(2):
        margin = local.decision_function(wx)
        witness = [a + np.argmax(margin[a:b]) for a, b in zip(ptr[:-1], ptr[1:])]
        local = fit(wx[witness], yy)
    n = x.shape[1]
    coef = wide.coef_[0]
    pkg = dict(
        idf=ids,
        gap_idf=g_id,
        full=(base_m.coef_[0], float(base_m.intercept_[0])),
        weighted=(weighted.coef_[0] * ratio, float(weighted.intercept_[0])),
        gapped=(coef[:n], coef[n:], float(wide.intercept_[0])),
        mil=(local.coef_[0], float(local.intercept_[0])),
    )
    z = heads(pkg, texts, {"full", "weighted", "gapped", "mil"})
    scale = {}
    for k, v in z.items():
        a, m, b = np.quantile(v[known[yy == 0]], [0.1, 0.5, 0.9])
        scale[k] = (float(m), float(max((b - a) / 2.563, 1e-4)))
    pred = {name: combine(name, z, scale) for name in SPECS}
    pick = sets["select"]
    pick = pick[y[pick] >= 0]
    is_dev = np.array([base.hnum("r4-promo-develop|" + groups[i]) % 2 == 0 for i in pick])
    dev, cal = pick[is_dev], pick[~is_dev]
    assert set(groups[dev]).isdisjoint(groups[cal])
    scores_dev = {name: metrics(y[dev], v[dev], quantile(v[dev[y[dev] == 0]])) for name, v in pred.items()}
    eligible = [k for k in SPECS if scores_dev[k]["accuracy"] >= scores_dev["full"]["accuracy"] - 0.0025]
    winner = max(eligible, key=lambda k: (scores_dev[k]["recall"], scores_dev[k]["ap"]))
    cuts = {name: quantile(v[cal[y[cal] == 0]]) for name, v in pred.items()}
    report = {}
    for partition in ("test", "finale", "transfer", "transfer_strict"):
        ix = sets[partition]
        ix = ix[y[ix] >= 0]
        t = y[ix]
        group = groups[ix]
        ms = {k: metrics(t, v[ix], cuts[k]) for k, v in pred.items()}
        a = pred["full"][ix] >= cuts["full"]
        b = pred[winner][ix] >= cuts[winner]
        report[partition] = dict(
            metrics=ms,
            paired_delta_ci=paired_interval(t, group, a, b),
            retrospective_at_full_fp={
                k: equal_fp(t, pred[k][ix], ms["full"]["fp"]) for k in dict.fromkeys(("full", winner))
            },
        )
    needed = set(SPECS[winner])
    compact = {
        k: v for k, v in pkg.items() if k in needed or k == "idf" or (k == "gap_idf" and "gapped" in needed)
    }
    compact.update(name=winner, cut=cuts[winner], scale={k: scale[k] for k in needed})
    file = WORK / "promo-study.joblib"
    joblib.dump(compact, file, compress=5)
    # Use isolated new-video samples with raw-to-visible normalization checked against exact scoring.
    ix = [i for i in sets["transfer_strict"] if base.normalize(texts[i]) == texts[i]][:64]
    replay = scores(joblib.load(file), [texts[i] for i in ix])
    assert ix and np.max(np.abs([r["score"] - pred[winner][i] for r, i in zip(replay, ix)])) < 1e-6
    result = dict(
        snapshot=SNAP_SHA,
        winner=winner,
        same_data_baseline="full",
        n_train=len(known),
        n_train_pos=int(yy.sum()),
        dev_rows=len(dev),
        dev_positives=int(y[dev].sum()),
        calibration_negatives=int((y[cal] == 0).sum()),
        calibrated_alerts={k: int((v[cal[y[cal] == 0]] >= cuts[k]).sum()) for k, v in pred.items()},
        cuts=cuts,
        selection=scores_dev,
        evaluations=report,
        transfer_group_overlap=audit["transfer_group_overlap"],
        inference_replay_rows=len(replay),
        bundle_bytes=file.stat().st_size,
    )
    base.write_json(out, result)
    print(
        "promo",
        winner,
        {
            k: (
                v["metrics"]["full"]["tp"],
                v["metrics"][winner]["tp"],
                v["metrics"]["full"]["fp"],
                v["metrics"][winner]["fp"],
            )
            for k, v in report.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "docs/evidence/paradiseloop-v1.4.0-recall-promo.json")
    p.add_argument("--text", action="append")
    a = p.parse_args()
    with threadpool_limits(limits=2):
        if a.text:
            print(json.dumps(scores(joblib.load(WORK / "promo-study.joblib"), a.text), ensure_ascii=False))
        else:
            run(a.out)
