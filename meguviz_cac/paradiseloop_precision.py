"""Evidence re-scoring for the recall model. A score is a decision margin, not a probability."""

import numpy as np
from . import paradiseloop_recall as legacy
from . import paradiseloop_sequence as seq

# Weights apply after centering and scaling each reader on a held-out background split.
POLICIES = {
    "incumbent": dict(terms={"anchor": 1.0}),
    **{
        k: dict(terms={k: 1.0})
        for k in ("lm_unigram", "lm_linear", "lm_tree", "linear_tail", "fm_plain", "fm_tail")
    },
    **{
        f"anchor_{k}": dict(terms={"anchor": 0.60, k: 0.40})
        for k in ("lm_unigram", "lm_linear", "lm_tree", "linear_tail", "fm_plain", "fm_tail")
    },
    "sequence_majority": dict(terms={"anchor": 0.35, "lm_linear": 0.65}),
    "factor_majority": dict(terms={"anchor": 0.35, "fm_tail": 0.65}),
    "sequence_factor": dict(terms={"anchor": 0.3, "lm_linear": 0.4, "fm_tail": 0.3}),
    "tree_factor": dict(terms={"anchor": 0.3, "lm_tree": 0.4, "fm_tail": 0.3}),
    "bounded_sequence": dict(terms={"anchor": 0.55, "lm_linear": 0.45}, bound=1.25),
    "local_sequence": dict(terms={"anchor": 0.55, "lm_linear": 0.45}, bound=1.25, band=(0.25, 4.0)),
    "local_factor": dict(terms={"anchor": 0.55, "fm_tail": 0.45}, bound=1.25, band=(0.25, 4.0)),
    "supported_tree": dict(
        terms={"anchor": 0.4, "lm_linear": 0.2, "lm_tree": 0.4}, tree_support=16, bound=1.25
    ),
    "supported_tree_strict": dict(
        terms={"anchor": 0.4, "lm_linear": 0.2, "lm_tree": 0.4}, tree_support=24, bound=1.25
    ),
    "sequence_agreement": dict(
        terms={"anchor": 0.45, "lm_linear": 0.30, "lm_tree": 0.25}, disagreement=0.22, bound=1.25
    ),
    "supported_agreement": dict(
        terms={"anchor": 0.4, "lm_linear": 0.2, "lm_tree": 0.4},
        tree_support=16,
        disagreement=0.18,
        bound=1.25,
    ),
}
FACTORS = {"linear_tail", "fm_plain", "fm_tail", "fm_tail_seed2"}
LANGUAGE = {"lm_unigram", "lm_linear", "lm_tree"}


def anchor_scores(parent, texts, support=None):
    raw = legacy.margin_parts(parent, texts, ("lex",))["lex"]
    sc = parent["scales"]
    p = parent["policy"]
    u = (raw - sc["lex"][0]) / sc["lex"][1]
    supported = legacy.style_route(p, legacy.support_counts(texts) if support is None else support, u)
    signed = u - p["lex_cut"]
    if supported.any():
        v = parent["style"].decision_function(
            legacy.style_features([s for s, t in zip(texts, supported) if t])
        )
        v = (v - sc["style"][0]) / sc["style"][1]
        signed[supported] = legacy.supported_margin(p, u[supported], v) - p["style_cut"]
    return signed, raw


def evidence(package, texts, raw, wanted):
    result = {}
    language = set(wanted) & LANGUAGE
    if language:
        result.update(seq.sequence_logits(package, texts, language))
    factors = set(wanted) & FACTORS
    if factors:
        counts = legacy.vectorizer("char").transform(texts)
        x = package["parent"]["idf"]["char"].transform(counts)[:, package["active"]]
        for k in factors:
            result[k] = raw + seq.factor_delta(package[k], x)
    return result


def normalized(raw, scales):
    return {k: (v - scales[k][0]) / scales[k][1] for k, v in raw.items()}


def blend(policy, z):
    if "tree_support" in policy:
        z = dict(z)
        reliability = np.minimum(1.0, z["content_pairs"] / policy["tree_support"])
        z["lm_tree"] = z["lm_linear"] + reliability * (z["lm_tree"] - z["lm_linear"])
    result = sum(w * z[k] for k, w in policy["terms"].items())
    if "disagreement" in policy:
        result -= policy["disagreement"] * np.abs(z["lm_tree"] - z["lm_linear"])
    if "bound" in policy:
        anchor = z["anchor"]
        result = anchor + np.clip(result - anchor, -policy["bound"], policy["bound"])
        if "band" in policy:
            lo, hi = policy["band"]
            result = np.where((anchor >= lo) & (anchor <= hi), result, anchor)
    return result


def first_exit(rule, anchor, support):
    direct = anchor - rule["strong_cut"]
    short = support < rule["support"]
    if rule["keep_short"]:
        direct = np.where(short, np.maximum(direct, anchor - rule["short_cut"]), direct)
        allowed = ~short
    else:
        allowed = ~short | (anchor >= rule["floor"])
    return direct, allowed


def visible_predict(package, texts, actions_only=False):
    if not texts:
        return []
    policy = package["policy"]
    sc = package["scales"]
    support = legacy.support_counts(texts)
    anchor, linear = anchor_scores(package["parent"], texts, support)
    a = (anchor - sc["anchor"][0]) / sc["anchor"][1]
    if "band" in policy:
        lo, hi = policy["band"]
        take = (a >= lo) & (a <= hi)
    else:
        take = np.ones(len(a), dtype=bool)
    rule = package.get("exit_rule")
    direct, allowed = (
        first_exit(rule, a, support) if rule else (None, np.ones(len(a), dtype=bool))
    )
    take &= allowed
    cut = rule["reader_cut"] if rule else package["threshold"]
    if actions_only:
        if rule:
            take &= direct < 0
        if "bound" in policy:
            take &= (a + policy["bound"] >= cut) & (a - policy["bound"] < cut)
    score = a.copy()
    if take.any():
        sub = [s for s, ok in zip(texts, take) if ok]
        features = evidence(package, sub, linear[take], policy["terms"])
        z = normalized(features, sc)
        z["anchor"] = a[take]
        if "tree_support" in policy:
            z["content_pairs"] = support[take]
        score[take] = blend(policy, z)
    if rule:
        score = np.maximum(direct, np.where(allowed, score - cut, -np.inf))
        cut = 0.0
    if actions_only:
        return [
            dict(alert=bool(t and v >= cut), route="sequence" if run else "early_exit")
            for t, v, run in zip(texts, score, take)
        ]
    return [
        dict(
            score=float(v),
            threshold=cut,
            alert=bool(t and v >= cut),
            route=package["arm"] if run else "incumbent",
        )
        for t, v, run in zip(texts, score, take)
    ]
