"""Fit sequence likelihood and lexical interaction models on the original 20,285 examples."""

import argparse
from functools import partial
from pathlib import Path
import sys
import tempfile

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac import paradiseloop_sequence as seq
from meguviz_cac.paradiseloop_recall import vectorizer
from tools.paradiseloop_precision_holdout import WORK
from tools.paradiseloop_recall_data import WORK as PREVIOUS
from tools.paradiseloop_recall_train import cohort, FIT
from tools.paradiseloop_recheck import hnum


def data():
    rows = cohort(FIT)
    texts = [r["text"] for r in rows]
    y = np.array([r["y"] for r in rows], dtype=int)
    fold = np.array([hnum("r5-group-oof|" + r["group"]) % 3 for r in rows])
    return texts, y, fold


def lr():
    return LogisticRegression(
        C=4, class_weight="balanced", solver="liblinear", max_iter=500, random_state=14501
    )


def fit_language(texts, y, fold, fit_sequence=seq.train_sequence):
    features = np.empty((len(y), 33))
    for k in range(3):
        train = fold != k
        test = ~train
        m = fit_sequence([s for s, t in zip(texts, train) if t], y[train])
        features[test] = seq.sequence_features(m, [s for s, t in zip(texts, test) if t])
        print("sequence OOF", k, int(test.sum()), flush=True)
    model = fit_sequence(texts, y)
    result = {"sequence": model}
    for key, cols in (("lm_unigram", np.r_[0:8, 32]), ("lm_linear", np.arange(33))):
        x = features[:, cols]
        sc = StandardScaler().fit(x)
        readout = lr().fit(sc.transform(x), y)
        coef = readout.coef_[0] / sc.scale_
        result[key] = dict(
            columns=cols, coef=coef, bias=float(readout.intercept_[0] - np.dot(sc.mean_, coef))
        )
    weights = np.where(y == 1, 0.5 * len(y) / y.sum(), 0.5 * len(y) / (1 - y).sum())
    result["lm_tree"] = HistGradientBoostingClassifier(
        max_iter=90,
        max_leaf_nodes=12,
        learning_rate=0.07,
        l2_regularization=2,
        early_stopping=False,
        random_state=14501,
    ).fit(features, y, sample_weight=weights)
    return result


def train_language(executable=None, output=None, backend="auto", trainer=None):
    from tools.native_paradiseloop.sequence_io import fit_native
    from tools.native_paradiseloop.training_io import find_trainer, fit_reader_native

    full = find_trainer(ROOT, trainer) if not executable and backend != "python" else None
    if backend == "cpp" and full is None:
        raise FileNotFoundError("build pl_train or pass --trainer")
    if full:
        result = fit_reader_native(full, WORK, *data())
    else:
        fit = partial(fit_native, executable.resolve(), WORK) if executable else seq.train_sequence
        result = fit_language(*data(), fit_sequence=fit)
    path = output or WORK / "sequence.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "sequence.joblib"
        joblib.dump(result, staged, compress=5)
        staged.replace(path)
    print("sequence counts", [len(z["keys"]) for z in result["sequence"]["tables"]], flush=True)


def tensors(csr, device):
    csr = csr.tocsr()
    lengths = np.diff(csr.indptr)
    width = max(1, int(lengths.max()))
    ids = np.zeros((csr.shape[0], width), dtype=np.int32)
    values = np.zeros_like(ids, dtype=np.float32)
    owner = np.repeat(np.arange(csr.shape[0]), lengths)
    col = np.arange(len(owner)) - csr.indptr[owner]
    ids[owner, col] = csr.indices + 1
    values[owner, col] = csr.data
    return torch.as_tensor(ids, device=device), torch.as_tensor(values, device=device)


def learn_factor(ids, values, lex, y, weights, active_count, rank, hard_weight, seed, device):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    linear = torch.nn.Embedding(active_count + 1, 1, padding_idx=0, device=device)
    torch.nn.init.zeros_(linear.weight)
    params = list(linear.parameters())
    embedding = None
    sign = None
    if rank:
        embedding = torch.nn.Embedding(active_count + 1, rank, padding_idx=0, device=device)
        torch.nn.init.normal_(embedding.weight, std=0.06)
        with torch.no_grad():
            embedding.weight[0].zero_()
        sign = torch.tensor([1.0, -1.0] * (rank // 2), device=device)
        params += list(embedding.parameters())
    opt = torch.optim.AdamW(params, lr=0.024, weight_decay=0.025)
    n = len(y)
    budget = 7 * ((n + 255) // 256)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, budget, eta_min=0.0015)
    for _ in range(7):
        order = rng.permutation(n)
        for off in range(0, n, 256):
            take = torch.as_tensor(order[off : off + 256], device=device)
            ii = ids[take].long()
            v = values[take]
            residual = (linear(ii).squeeze(-1) * v).sum(1)
            if embedding is not None:
                ev = embedding(ii) * v.unsqueeze(-1)
                interactions = ev.sum(1).square() - ev.square().sum(1)
                residual = residual + 0.5 * (interactions @ sign)
            z = lex[take] + 3 * torch.tanh(residual / 3)
            w = weights[take] if hard_weight else torch.ones_like(z)
            loss = (F.binary_cross_entropy_with_logits(z, y[take], reduction="none") * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3)
            opt.step()
            sched.step()
    record = dict(linear=linear.weight[1:, 0].detach().cpu().numpy().copy())
    if embedding is not None:
        record.update(embedding=embedding.weight[1:].detach().cpu().numpy().copy(), sign=sign.cpu().numpy())
    return record


def train_factors(device):
    texts, y, fold = data()
    counts = vectorizer("char").transform(texts).tocsr()
    oof = np.empty(len(y))
    for k in range(3):
        fit = fold != k
        idf = TfidfTransformer(sublinear_tf=True).fit(counts[fit])
        m = lr().fit(idf.transform(counts[fit]), y[fit])
        oof[~fit] = m.decision_function(idf.transform(counts[~fit]))
    base = joblib.load(PREVIOUS / "sparse.joblib")
    x = base["idf"]["char"].transform(counts)
    active = np.flatnonzero(np.bincount(x.indices, minlength=x.shape[1]) >= 3)
    ids, values = tensors(x[:, active], device)
    ty = torch.as_tensor(y, dtype=torch.float32, device=device)
    lx = torch.as_tensor(oof, dtype=torch.float32, device=device)
    neg_tail = np.quantile(oof[y == 0], 0.90)
    pos_tail = np.quantile(oof[y == 1], 0.45)
    hard = np.where((y == 0) & (oof >= neg_tail), 5.0, np.where((y == 1) & (oof <= pos_tail), 2.0, 1.0))
    hard *= np.where(y == 1, 0.5 * len(y) / y.sum(), 0.5 * len(y) / (1 - y).sum())
    weight = torch.as_tensor(hard, dtype=torch.float32, device=device)
    output = dict(active=active)
    for key, rank, hard_weight, seed in (
        ("linear_tail", 0, True, 14501),
        ("fm_plain", 8, False, 14501),
        ("fm_tail", 8, True, 14501),
        ("fm_tail_seed2", 8, True, 14502),
    ):
        output[key] = learn_factor(ids, values, lx, ty, weight, len(active), rank, hard_weight, seed, device)
        print("trained", key, len(active), flush=True)
    joblib.dump(output, WORK / "factors.joblib", compress=5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("sequence", "factors"))
    p.add_argument("--sequence-trainer", type=Path, help="compiled pl_sequence executable")
    p.add_argument("--sequence-output", type=Path, help="destination for the fitted sequence readers")
    p.add_argument(
        "--backend", choices=("auto", "cpp", "python"), default="auto", help="sequence training backend"
    )
    p.add_argument("--trainer", type=Path, help="whole native pl_train executable")
    p.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    a = p.parse_args()
    if a.stage != "sequence" and (
        a.sequence_trainer or a.sequence_output or a.trainer or a.backend != "auto"
    ):
        p.error("sequence options require the sequence stage")
    if (a.sequence_trainer and (a.trainer or a.backend != "auto")) or (a.trainer and a.backend == "python"):
        p.error("select one sequence backend")
    WORK.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if a.stage == "sequence":
            train_language(a.sequence_trainer, a.sequence_output, a.backend, a.trainer)
        else:
            train_factors(a.device)
