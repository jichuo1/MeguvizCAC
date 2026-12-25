"""Trace the trained parent at fixed recurrence depths. Emit aggregates only."""

import argparse
import json
import math
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import xtremeloop_preflight as preflight

STATE_KEYS = ("slots", "carry_m_l", "zh_bus")
EVIDENCE_KEYS = ("s_anchor", "k_ev", "v_ev", "m_pool", "k_haar", "v_haar", "h0_pool", "span_base")
AXES = {"ai": ("logit", 30, 70), "promo": ("logit_promo", 25, 65)}


def first_step(model, batch):
    r0 = model.forward_rung0(batch["r0_c1"], batch["r0_c3"], batch["r0_mask"], batch["r0_feats"])
    char = r0["z_char"]
    prefix_inputs = {k: batch[k] for k in ("input_ids", "attention_mask", "style_feats", "engram_ids", "trigram_ids")}
    prefix = model.forward_rung1_prefix(**prefix_inputs, z_char=char)
    first = model.forward_rung2_t1(**prefix_inputs, **{k: prefix[k] for k in ("x1_in", "h0_1", "r1_pkt")}, z_char=char)
    evidence = {k: first[k] for k in EVIDENCE_KEYS}
    evidence.update(z_char=char, attention_mask=batch["attention_mask"], style_feats=batch["style_feats"])
    state = {**first["exit1_out"], **{k: first[k] for k in STATE_KEYS}}
    state.update(r0_ai=r0["logit_ai_r0"], r0_promo=r0["logit_promo_r0"])
    return evidence, state


def doubt(readout):
    confidence = (2 * readout["logit"].sigmoid() - 1).abs()
    return torch.stack((confidence, readout["slot_spread"], readout["p_defer2"], readout["ebt_grad_norm"]), dim=1)


def next_step(model, evidence, state, signal, index):
    return model.forward_rung3_step(**evidence, **{k: state[k] for k in STATE_KEYS},
                                    u_doubt_scalars=signal, outer_idx=index)


def norm_ratio(delta, reference):
    return delta.flatten(1).norm(dim=1) / reference.flatten(1).norm(dim=1).clamp_min(1e-9)


def add_readout(sink, name, state):
    for axis, (field, _, _) in AXES.items():
        sink[name + "_" + axis].append(state[field].detach().cpu().numpy())


def collect(model, rows, tokenizer, device):
    sink = defaultdict(list)
    parity = 0.0
    order = sorted(range(len(rows)), key=lambda i: (len(rows[i][0]), i))
    for begin in range(0, len(order), 16):
        batch = preflight.inputs([rows[i][0] for i in order[begin:begin + 16]], tokenizer, device)
        evidence, state = first_step(model, batch)
        anchor = evidence["s_anchor"]
        signal = doubt(state)
        add_readout(sink, "t1", state)
        for k in ("r0_ai", "r0_promo", "emb"):
            sink["t1_embedding" if k == "emb" else k].append(state[k].cpu().numpy())
        for depth in range(2, 7):
            previous = state
            state = next_step(model, evidence, previous, signal, depth - 1)
            add_readout(sink, f"t{depth}", state)
            if depth <= 3:
                sink[f"t{depth}_embedding"].append(state["emb"].cpu().numpy())
            new, old = state["slots"], previous["slots"]
            slow = norm_ratio(new[:, :4] - old[:, :4], old[:, :4])
            fast = norm_ratio(new[:, 4:] - old[:, 4:], old[:, 4:])
            anchor_distance = norm_ratio(new - anchor, anchor)
            carry = norm_ratio(state["carry_m_l"] - previous["carry_m_l"], previous["carry_m_l"])
            for k, v in (("slow", slow), ("fast", fast), ("from_anchor", anchor_distance), ("carry", carry)):
                sink[f"t{depth}_{k}"].append(v.cpu().numpy())
            if begin == 0 and depth in (2, 3, 6):
                ref = model(**batch, outer_steps=depth, return_aux=True)
                parity = max(parity, *(float((ref[k] - state[k]).abs().max()) for k, _, _ in AXES.values()),
                             float((ref["slots_final"] - new).abs().max()))
            if depth == 3:
                variants = {
                    "t3_refresh": (previous, doubt(previous), 2),
                    "t3_index1": (previous, signal, 1),
                    "t3_no_handoff": (previous, None, 2),
                    "t3_no_carry_input": ({**previous, "carry_m_l": torch.zeros_like(previous["carry_m_l"])}, signal, 2),
                    "t3_skip_reread": (previous, signal, 2),
                }
                for name, (start, control, index) in variants.items():
                    cm = patch.object(model.core, "_active_reread_and_haar", lambda slots, *args: slots
                                      ) if name == "t3_skip_reread" else nullcontext()
                    with cm:
                        out = next_step(model, evidence, start, control, index)
                    add_readout(sink, name, out)
    inverse = np.argsort(order)
    return {key: np.concatenate(values)[inverse] for key, values in sink.items()}, parity


def interval_ap(y, old, new, groups):
    if np.unique(y).size < 2:
        return None
    _, index = np.unique(groups, return_inverse=True)
    n = int(index.max()) + 1
    rng = np.random.default_rng(1300)
    delta = []
    for _ in range(400):
        w = np.bincount(rng.integers(n, size=n), minlength=n)[index]
        keep = w > 0
        if np.unique(y[keep]).size == 2:
            delta.append(average_precision_score(y[keep], new[keep], sample_weight=w[keep]) -
                         average_precision_score(y[keep], old[keep], sample_weight=w[keep]))
    return {"clusters": n, "draws": len(delta), "percentile_95": np.quantile(delta, [0.025, 0.975]).tolist()} if delta else None


def summarize(scores, rows):
    groups = np.array([row[1] for row in rows])
    labels = {"ai": np.array([row[2] for row in rows]), "promo": np.array([row[3] for row in rows])}
    report = {}
    for axis, (_, low, high) in AXES.items():
        lab = labels[axis]
        mask = (lab <= low) | (lab >= high)
        y = lab[mask] >= high
        if not y.size:
            report[axis] = {"status": "no labels outside the uncertain band"}
            continue
        old, new = (scores[f"t{t}_{axis}"][mask] for t in (2, 3))
        full = {}
        for k, v in scores.items():
            if k.endswith("_" + axis):
                full[k[:-(len(axis) + 1)]] = preflight.binary_metrics(lab, v, low, high)
        correct_old, correct_new = (old >= 0) == y, (new >= 0) == y
        benefits = (~correct_old & correct_new).astype(int) - (correct_old & ~correct_new).astype(int)
        k = max(1, int(len(y) * 0.20))
        ranking = {"low_confidence": -np.abs(old), "logit_disagreement": np.abs(old - scores[f"t1_{axis}"][mask]),
                   "slow_slot_movement": scores["t2_slow"][mask], "label_oracle": benefits}
        route = {}
        for mode, value in ranking.items():
            selected = np.argsort(-value, kind="stable")[:k]
            route[mode] = {"selected": k, "rescues": int((benefits[selected] == 1).sum()),
                           "harms": int((benefits[selected] == -1).sum()), "net": int(benefits[selected].sum())}
        diffs = {k: np.abs(scores[k + "_" + axis][mask] - new) for k in full if k.startswith("t3_")}
        report[axis] = {"scores": full, "t3_minus_t2_ap": interval_ap(y, old, new, groups[mask]),
                        "raw_zero_threshold": {"rescues": int((benefits == 1).sum()), "harms": int((benefits == -1).sum()),
                                               "fn_to_tp": int(((benefits == 1) & y).sum()),
                                               "fp_to_tn": int(((benefits == 1) & ~y).sum()),
                                               "tp_to_fn": int(((benefits == -1) & y).sum()),
                                               "tn_to_fp": int(((benefits == -1) & ~y).sum()),
                                               "random_k_expected_net": float(k * benefits.mean()), "route_at_20pc": route},
                        "intervention_abs_logit_delta_t3": {k: {"median": float(np.median(d)), "p95": float(np.quantile(d, .95)), "max": float(d.max())} for k, d in diffs.items()}}
    state = {k: float(np.median(v)) for k, v in scores.items() if k.rsplit("_", 1)[-1] in ("slow", "fast", "anchor", "carry")}
    return report, state


def decoder_probe(scores, rows):
    """Matched linear decoders trained only on other video groups inside the TRAIN slice."""
    groups = np.array([row[1] for row in rows])
    result = {}
    for axis, (_, low, high) in AXES.items():
        label = np.array([row[2 if axis == "ai" else 3] for row in rows])
        keep = (label <= low) | (label >= high)
        y, g = label[keep] >= high, groups[keep]
        if min(np.sum(y), np.sum(~y)) < 8 or np.unique(g).size < 4:
            result[axis] = {"status": "insufficient classes or groups for four folds"}
            continue
        base = np.column_stack([scores[f"{ear}_{axis}"][keep] for ear in ("r0", "t1", "t2")])
        cols = np.r_[:192] if axis == "ai" else np.r_[:128, 192:256]
        # A fixed, label-independent projection gives both histories identical parameter budgets.
        rng = np.random.default_rng(1300)
        proj, _ = np.linalg.qr(rng.normal(size=(len(cols), 16)))
        emb1, emb2, emb3 = (scores[f"t{r}_embedding"][keep][:, cols] for r in (1, 2, 3))
        z1, z2, z3 = (emb @ proj for emb in (emb1, emb2, emb3))
        raw_features = np.column_stack((base, emb1, emb2, np.ones(y.size)))
        features = {"t2_scores": base, "t2_state": np.column_stack((base, z2)),
                    "t2_past_change": np.column_stack((base, z2, z2 - z1)),
                    "t3_next_change": np.column_stack((base, z2, z3 - z2))}
        predictions = {name: np.zeros(y.size) for name in features}
        stored_half = np.zeros(y.size)
        exact_max_diff = 0.0
        splits = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=1300)
        per_fold = []
        for train, test in splits.split(base, y, groups=g):
            if np.unique(y[train]).size < 2 or np.unique(y[test]).size < 2:
                break
            assert not set(g[train]).intersection(g[test])
            fold = {"n": len(test), "positives": int(y[test].sum())}
            for name, values in features.items():
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500, solver="lbfgs"))
                clf.fit(values[train], y[train])
                predictions[name][test] = clf.decision_function(values[test])
                fold[name] = float(average_precision_score(y[test], predictions[name][test]))
                if name == "t2_past_change":
                    scaler, head = clf.steps[0][1], clf.steps[1][1]
                    coef = head.coef_[0] / scaler.scale_
                    bias = head.intercept_[0] - np.dot(coef, scaler.mean_)
                    history = coef[19:]
                    folded = np.r_[coef[:3], -(proj @ history), proj @ (coef[3:19] + history), bias]
                    assert folded.size == raw_features.shape[1] == 388
                    flat = raw_features[test]
                    exact_max_diff = max(exact_max_diff, float(np.max(np.abs(flat @ folded - predictions[name][test]))))
                    stored_half[test] = flat.astype(np.float32) @ folded.astype(np.float16).astype(np.float32)
            per_fold.append(fold)
        if len(per_fold) != 4:
            result[axis] = {"status": "one or more folds missing a class"}
            continue
        result[axis] = {"n": len(y), "positives": int(y.sum()), "groups": len(np.unique(g)), "folds": per_fold,
                        "pooled_ap": {k: float(average_precision_score(y, v)) for k, v in predictions.items()},
                        "t3_minus_t2_history": interval_ap(y, predictions["t2_past_change"], predictions["t3_next_change"], g),
                        "t2_history_minus_raw_t2": interval_ap(y, base[:, 2], predictions["t2_past_change"], g),
                        "folded_history": {"coefficients": raw_features.shape[1], "fp64_max_abs": exact_max_diff,
                                           "fp16_storage_fp32_accum_max_abs": float(np.abs(stored_half - predictions["t2_past_change"]).max()),
                                           "fp16_storage_fp32_accum_ap": float(average_precision_score(y, stored_half)),
                                           "fp16_zero_threshold_flips": int(np.sum((stored_half >= 0) != (predictions["t2_past_change"] >= 0)))}}
    return result


def state_gain(model, texts, tokenizer, device):
    """Directional finite differences of the frozen T2 -> T3 joint state, Euclidean norm."""
    with torch.no_grad():
        evidence, first = first_step(model, preflight.inputs(texts, tokenizer, device))
        signal = doubt(first)
        second = next_step(model, evidence, first, signal, 1)
    shapes = [second[k].shape for k in STATE_KEYS]
    sizes = [math.prod(shape[1:]) for shape in shapes]
    x = torch.cat([second[k].flatten(1) for k in STATE_KEYS], dim=1).detach().requires_grad_()

    def transition(flat):
        blocks = flat.split(sizes, dim=1)
        state = {k: block.reshape(shape) for k, block, shape in zip(STATE_KEYS, blocks, shapes)}
        out = next_step(model, evidence, state, signal, 2)
        return torch.cat([out[k].flatten(1) for k in STATE_KEYS], dim=1)

    generator = torch.Generator(device=device).manual_seed(1300)
    direction = torch.nn.functional.normalize(torch.randn(x.shape, device=device, generator=generator), dim=1)
    y = transition(x)
    eps = 0.001 * x.detach().norm(dim=1, keepdim=True).clamp_min(1.0)

    @torch.no_grad()
    def slope(v, h):
        return (transition(x + h * v) - transition(x - h * v)) / (2 * h)

    for _ in range(5):
        jv = torch.nn.functional.normalize(slope(direction, eps), dim=1)
        jt = torch.autograd.grad(y, x, jv, retain_graph=True)[0]
        direction = torch.nn.functional.normalize(jt.detach(), dim=1)
    ratios = [slope(direction, eps * scale).norm(dim=1).cpu().numpy() for scale in (1.0, 0.5)]
    return {"n": len(texts), "state_dimensions": sum(sizes), "direction_updates": 5,
            "norm": "Euclidean on unwhitened slots, carry_m_l, zh_bus; static evidence and T1 doubt fixed",
            "relative_eps": [0.001, 0.0005],
            "gains_min_median_max": [[float(a.min()), float(np.median(a)), float(a.max())] for a in ratios],
            "both_above_one": int(np.sum((ratios[0] > 1) & (ratios[1] > 1)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-pack", type=int, default=1024)
    parser.add_argument("--database", type=Path, default=ROOT / "master-db/meguviz_unified_corpus.sqlite3")
    parser.add_argument("--parent", type=Path, default=ROOT / "scratch/v120_r1_release")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.per_pack < 1:
        parser.error("--per-pack must be positive")
    torch.manual_seed(1300)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    rows, fingerprint = preflight.training_slice(args.database, args.per_pack)
    model, tokenizer, signature, _ = preflight.load_model(args.parent, preflight.MeguvizV12ApexNanoModel,
                                                        preflight.load_bundle_v7_v12_into_model, args.device)
    model.requires_grad_(False)
    with torch.no_grad():
        scores, parity = collect(model, rows, tokenizer, args.device)
    metrics, distances = summarize(scores, rows)
    with threadpool_limits(limits=1):
        decoder = decoder_probe(scores, rows)
    subset = np.linspace(0, len(rows) - 1, min(24, len(rows)), dtype=int)
    gain = state_gain(model, [rows[i][0] for i in subset], tokenizer, args.device)
    d0 = float(0.50 + 0.50 * torch.sigmoid(model.core.spectral_damp_logit).detach().cpu())
    report = {"protocol": 1, "parent": signature, "torch": str(torch.__version__), "device": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
              "dtype": "FP32", "tf32": False, "batch": 16, "rows": len(rows), "per_pack": args.per_pack,
              "sample_labels_sha256": fingerprint, "native_forward_first_batch_max_abs": parity, "axes": metrics,
              "state_relative_update_medians": distances, "joint_state_gain": gain, "slot_damping_t2_t3": [d0, d0 / math.sqrt(2)],
              "group_oof_linear_decoder": decoder}
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
