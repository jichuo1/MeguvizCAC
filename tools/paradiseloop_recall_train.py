"""Fit the architectural arms on equal data and select on a held-out generator family."""

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from scipy.sparse import hstack
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac import paradiseloop_recall as arch
from tools.paradiseloop_recall_data import WORK, prepare, unpack
from tools.paradiseloop_recheck import hnum, write_json
from tools.paradiseloop_crossed_generate import read

SEEDS = (14401, 14402, 14403)
FIT = {"fit_positive", "fit_negative"}
DEV = {"scale_negative", "dev_positive", "dev_negative"}


def cohort(roles):
    return [r for r in unpack(WORK / "cohort.jsonl.gz") if r["role"] in roles]


def sparse_fit():
    rows = cohort(FIT)
    texts = [r["text"] for r in rows]
    y = np.array([r["y"] for r in rows])
    idfs = {}
    x = {}
    for k in ("char", "gap", "wide"):
        tf = arch.vectorizer(k).transform(texts)
        idfs[k] = TfidfTransformer(sublinear_tf=True)
        x[k] = idfs[k].fit_transform(tf).tocsr()
    linear = {}

    def fit(name, terms, indices=None, weight=None):
        use = np.arange(len(y)) if indices is None else indices
        matrix = hstack([x[k][use] for k in terms], format="csr") if len(terms) > 1 else x[terms[0]][use]
        if weight is not None:
            matrix = matrix.multiply(weight).tocsr()
        head = LogisticRegression(
            C=4, class_weight="balanced", solver="liblinear", max_iter=500, random_state=14401
        )
        head.fit(matrix, y[use])
        w = head.coef_[0] * (weight if weight is not None else 1)
        offsets = np.cumsum([0] + [x[k].shape[1] for k in terms])
        linear[name] = dict(
            bias=float(head.intercept_[0]),
            terms=[(k, w[a:b].astype("float32")) for k, a, b in zip(terms, offsets, offsets[1:])],
        )

    fit("lex", ["char"])
    fit("wide", ["wide"])
    fit("gap_linear", ["char", "gap"])
    binary = x["char"].copy()
    binary.data[:] = 1
    pos = np.asarray(binary[y == 1].sum(0)).ravel()
    neg = np.asarray(binary[y == 0].sum(0)).ravel()
    ratio = np.log((pos + 1) / (y.sum() + 2)) - np.log((neg + 1) / ((1 - y).sum() + 2))
    fit("nb", ["char"], weight=np.clip(np.abs(ratio), 0, 4) + 0.25)
    families = np.array([r["family"] for r in rows])
    flows = np.array([r["flow"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    sham = np.zeros(len(y), dtype=int)
    for family in ("deepseek", "glm"):
        for flow in ("old", "new"):
            idx = np.where((families == family) & (flows == flow))[0]
            sizes = Counter(groups[idx])
            counts = [0, 0]
            assignment = {}
            for group in sorted(sizes, key=lambda g: hnum("r4-placebo|" + g)):
                slot = int(counts[1] < counts[0])
                assignment[group] = slot
                counts[slot] += sizes[group]
            sham[idx] = [assignment[g] for g in groups[idx]]
    expert_counts = {}
    for i, f in enumerate(("old", "new")):
        for prefix, mask in (("flow", flows == f), ("random", sham == i)):
            ix = np.where((y == 0) | mask)[0]
            fit(prefix + str(i), ["char"], ix)
            expert_counts[prefix + str(i)] = int(y[ix].sum())
    style = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=15,
        learning_rate=0.075,
        l2_regularization=1,
        early_stopping=False,
        random_state=14401,
    )
    sty = arch.style_features(texts)
    weights = np.where(y == 1, 0.5 * len(y) / y.sum(), 0.5 * len(y) / (1 - y).sum())
    style.fit(sty, y, sample_weight=weights)
    joblib.dump(
        dict(linear=linear, idf=idfs, style=style, expert_positive_counts=expert_counts),
        WORK / "sparse.joblib",
        compress=3,
    )
    print("sparse and style heads trained", len(y), expert_counts, flush=True)


def neural_fit(device):
    rows = cohort(FIT)
    ids = torch.as_tensor(arch.encode([r["text"] for r in rows]), device=device).long()
    labels = torch.tensor([r["y"] for r in rows], dtype=torch.float32, device=device)
    weights = torch.where(labels == 1, 0.5 * len(rows) / labels.sum(), 0.5 * len(rows) / (1 - labels).sum())
    for seed in SEEDS:
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
        rng = np.random.default_rng(seed)
        model = arch.CharacterReader().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.015)
        epochs = 6
        batch = 192
        updates = epochs * ((len(rows) + batch - 1) // batch)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=0.00035)
        start = time.perf_counter()
        for epoch in range(epochs):
            model.train()
            shuffled = rng.permutation(len(rows))
            avg = 0.0
            for off in range(0, len(rows), batch):
                take = torch.as_tensor(shuffled[off : off + batch], device=device)
                x = ids[take]
                length = max(1, int(x.ne(0).sum(1).max()))
                z = model(x[:, :length])
                target = labels[take, None].expand_as(z)
                loss = F.binary_cross_entropy_with_logits(z, target, reduction="none")
                loss = (weights[take] * (loss[:, 0] * 0.35 + loss[:, 1] * 0.25 + loss[:, 2] * 0.40)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
                schedule.step()
                avg += float(loss.detach()) * len(take)
            print("reader", seed, "epoch", epoch + 1, "loss", round(avg / len(rows), 4), flush=True)
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(state, WORK / f"reader-{seed}.pt")
        print("reader fit completed", seed, round(time.perf_counter() - start, 1), flush=True)


def quantile(z):
    return float(np.quantile(z, 0.99, method="higher"))


def scaling(parts, mask):
    result = {}
    for key, z in parts.items():
        p10, med, p90 = np.quantile(z[mask], [0.1, 0.5, 0.9])
        result[key] = (float(med), float(max((p90 - p10) / 2.563, 1e-4)))
    return result


def sparse_package():
    pkg = joblib.load(WORK / "sparse.joblib")
    gate = WORK / "gates.joblib"
    if gate.exists():
        pkg.update(joblib.load(gate))
    return pkg


def fit_gates():
    rows = cohort(FIT)
    background = cohort({"scale_negative"})
    texts = [r["text"] for r in rows]
    scale_text = [r["text"] for r in background]
    y = np.array([r["y"] for r in rows])
    length = np.array([len(s) for s in texts])
    vector = arch.vectorizer("char")
    counts = vector.transform(texts)
    scounts = vector.transform(scale_text)
    style = arch.style_features(texts)
    sstyle = arch.style_features(scale_text)
    group = np.array([hnum("r4-gate-oof|" + r["group"]) % 3 for r in rows])
    weights = np.where(y == 1, 0.5 * len(y) / y.sum(), 0.5 * len(y) / (1 - y).sum())
    oof = np.empty((len(rows), 2))
    for fold in range(3):
        fit = group != fold
        target = ~fit
        idf = TfidfTransformer(sublinear_tf=True).fit(counts[fit])
        lr = LogisticRegression(
            C=4, class_weight="balanced", solver="liblinear", max_iter=500, random_state=14401
        )
        lr.fit(idf.transform(counts[fit]), y[fit])
        tree = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=15,
            learning_rate=0.075,
            l2_regularization=1,
            early_stopping=False,
            random_state=14401,
        ).fit(style[fit], y[fit], sample_weight=weights[fit])
        for j, (s, z) in enumerate(
            (
                (
                    lr.decision_function(idf.transform(scounts)),
                    lr.decision_function(idf.transform(counts[target])),
                ),
                (tree.decision_function(sstyle), tree.decision_function(style[target])),
            )
        ):
            a, m, b = np.quantile(s, [0.1, 0.5, 0.9])
            oof[target, j] = (z - m) / max((b - a) / 2.563, 1e-4)
    neg = np.flatnonzero(y == 0)
    pos = np.flatnonzero(y == 1)
    risk = 0.65 * oof[:, 0] + 0.35 * oof[:, 1]
    hard = neg[risk[neg] >= np.quantile(risk[neg], 0.95)]
    rng = np.random.default_rng(14405)
    pi = np.repeat(pos, 4)
    ni = rng.choice(hard, size=len(pi))
    gates = {}
    for key in ("gate_fixed", "gate_length", "gate_tail"):
        X = arch.fusion_features(oof[:, 0], oof[:, 1], length, key != "gate_fixed")
        diff = X[pi] - X[ni]

        def loss(w):
            z = X @ w
            denom = weights.sum()
            v = np.dot(weights, np.logaddexp(0, z) - y * z) / denom
            g = X.T @ (weights * (expit(z) - y)) / denom
            if key == "gate_tail":
                delta = diff @ w
                v += 0.65 * np.logaddexp(0, -delta).mean()
                g -= 0.65 * (diff.T @ expit(-delta)) / len(delta)
            v += 0.001 * np.sum(w[:-1] ** 2)
            g[:-1] += 0.002 * w[:-1]
            return v, g

        bounded = 2 if key == "gate_fixed" else 4
        optimum = minimize(
            loss,
            np.zeros(X.shape[1]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] * bounded + [(None, None)] * (X.shape[1] - bounded),
            options={"maxiter": 300},
        )
        if not optimum.success:
            raise RuntimeError(optimum.message)
        gates[key] = optimum.x
    base = joblib.load(WORK / "sparse.joblib")
    raw = arch.margin_parts(base, scale_text, ("lex", "style"))
    gate_scale = scaling(raw, np.ones(len(background), dtype=bool))
    joblib.dump(dict(gates=gates, gate_scale=gate_scale), WORK / "gates.joblib", compress=3)
    print("OOF gates ready", len(rows), "hard negative tail", len(hard), flush=True)


def choose_model(device):
    rows = cohort(DEV)
    role = np.array([r["role"] for r in rows])
    flow = np.array([r["flow"] for r in rows])
    labels = np.array([r["y"] for r in rows])
    texts = [r["text"] for r in rows]
    dev = role != "scale_negative"
    dn = role == "dev_negative"
    scale = ~dev
    package = sparse_package()
    needed = set().union(*arch.BRANCHES.values())
    parts = arch.margin_parts(package, texts, {k for k in needed if not k.startswith("cnn")})
    seeds = {}
    for seed in SEEDS:
        model = torch.load(WORK / f"reader-{seed}.pt", map_location="cpu", weights_only=True)
        exits = arch.neural_scores(model, texts, device)
        parts.update({f"cnn{i}": exits[:, i] for i in range(3)})
        scales = scaling(parts, scale)
        metrics = {}
        for name in arch.BRANCHES:
            z = arch.combine(name, parts, scales)
            threshold = quantile(z[dn])
            pred = z >= threshold
            recalls = {f: float(pred[flow == f].mean()) for f in ("old", "new")}
            metrics[name] = dict(
                recall=float(pred[role == "dev_positive"].mean()),
                by_flow=recalls,
                macro_recall=float(np.mean(list(recalls.values()))),
                accuracy=float(np.mean(pred[dev] == labels[dev])),
                ap=float(average_precision_score(labels[dev], z[dev])),
                fp=int(pred[dn].sum()),
            )
        seeds[seed] = dict(metrics=metrics, scales=scales)
    # Select before processing calibration and evaluation splits. A single predeclared seed ships.
    # Average development recall across independent fits; within 0.25 pp prefer the earlier (simpler) arm.
    avg = {
        name: float(np.mean([s["metrics"][name]["macro_recall"] for s in seeds.values()]))
        for name in arch.BRANCHES
    }
    eligible = {
        n: v
        for n, v in avg.items()
        if min(s["metrics"][n]["accuracy"] - s["metrics"]["lexical"]["accuracy"] for s in seeds.values())
        >= -0.0025
    }
    best = max(eligible.values())
    winner = next(n for n in arch.BRANCHES if n in eligible and eligible[n] >= best - 0.0025)
    info = dict(
        winner=winner,
        shipping_seed=SEEDS[0],
        cohort=read(WORK / "cohort.json")["sha256"],
        rule="mean Ling flow-macro recall at 1% development proxy FPR; accuracy tolerance 0.25pp each seed; within 0.25pp prefer earlier arm",
        mean_dev_recall=avg,
        seeds=seeds,
        order=list(arch.BRANCHES),
        expert_positive_counts=package["expert_positive_counts"],
    )
    write_json(WORK / "selection.json", info)
    print("locked development winner", winner, {k: round(v, 4) for k, v in avg.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("sparse", "neural", "gates", "select"))
    p.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    a = p.parse_args()
    prepare()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if a.stage == "sparse":
            sparse_fit()
        elif a.stage == "neural":
            neural_fit(a.device)
        elif a.stage == "gates":
            fit_gates()
        else:
            choose_model(a.device)
