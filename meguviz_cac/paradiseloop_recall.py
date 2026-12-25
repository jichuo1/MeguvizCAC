"""Text-only source scoring for the ParadiseLoop recall architecture study."""

import unicodedata
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
import torch
from torch import nn

from .v10_apexloop import MultiScaleRhythmConvV10
from .v11_features import canonicalize_zero_pii_v11, extract_style_features_56d
from tools.paradiseloop_recheck import hasher

WIDTH, VOCAB, LIMIT = 40, 8192, 128
BRANCHES = {
    "lexical": ("lex",),
    "wide_lexical": ("wide",),
    "nb_lexical": ("nb",),
    "gapped_lexical": ("gap_linear",),
    "style": ("style",),
    "random_experts": ("random0", "random1"),
    "flow_experts": ("flow0", "flow1"),
    "cnn_pool": ("cnn0",),
    "read_once": ("cnn1",),
    "read_twice": ("cnn2",),
    "lex_style": ("lex", "style"),
    "lex_read": ("lex", "cnn2"),
    "gapped_read": ("gap_linear", "cnn2"),
    "flow_read": ("flow0", "flow1", "cnn2"),
    "gapped_read_style": ("gap_linear", "cnn2", "style"),
    "oof_fusion": ("gate_fixed",),
    "length_fusion": ("gate_length",),
    "tail_rank_fusion": ("gate_tail",),
}


def gap_tokens(text):
    for step in (2, 3, 5):
        prefix = str(step)
        for a, b in zip(text, text[step:]):
            yield prefix + a + b
    for a, b, c in zip(text, text[1:], text[3:]):
        yield "t" + a + b + c


def vectorizer(kind):
    if kind == "char":
        return hasher()
    if kind == "wide":
        return HashingVectorizer(
            analyzer="char",
            ngram_range=(1, 3),
            n_features=131072,
            norm=None,
            alternate_sign=False,
            lowercase=False,
        )
    if kind == "gap":
        return HashingVectorizer(
            analyzer=gap_tokens, n_features=65536, norm=None, alternate_sign=False, lowercase=False
        )
    raise ValueError(kind)


def encode(texts):
    ids = np.zeros((len(texts), LIMIT), dtype=np.int32)
    for i, t in enumerate(texts):
        chars = [1 + ord(ch) % (VOCAB - 1) for ch in t[:LIMIT]]
        ids[i, : len(chars)] = chars
    return ids


class CharacterReader(nn.Module):
    """Masked multiscale convolution followed by two shared evidence reads."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH, padding_idx=0)
        self.rhythm = MultiScaleRhythmConvV10(WIDTH)
        self.project = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH))
        self.initial = nn.Linear(2 * WIDTH, WIDTH)
        self.keys = nn.Linear(WIDTH, WIDTH, bias=False)
        self.values = nn.Linear(WIDTH, WIDTH)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.update = nn.GRUCell(WIDTH, WIDTH)
        self.verdict = nn.Linear(WIDTH, 1)

    def forward(self, ids, steps=2):
        valid = ids.ne(0)
        h = self.project(self.rhythm(self.embed(ids), valid)) * valid.unsqueeze(-1)
        mean = h.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        peak = h.masked_fill(~valid.unsqueeze(-1), -1e4).amax(1)
        peak = torch.where(valid.any(1, keepdim=True), peak, torch.zeros_like(peak))
        state = torch.tanh(self.initial(torch.cat((mean, peak), dim=1)))
        outputs = [self.verdict(state).squeeze(-1)]
        if steps:
            key, value = self.keys(h), self.values(h)
            for _ in range(steps):
                logit = (key * self.query(state).unsqueeze(1)).sum(-1) * (WIDTH**-0.5)
                weight = logit.masked_fill(~valid, -1e4).softmax(-1) * valid
                evidence = (value * weight.unsqueeze(-1)).sum(1)
                state = self.update(evidence, state)
                outputs.append(self.verdict(state).squeeze(-1))
        return torch.stack(outputs, dim=-1)


@torch.inference_mode()
def neural_scores(state, texts, device="cpu", steps=2, batch=256):
    if isinstance(state, CharacterReader):
        model = state
    else:
        model = CharacterReader().to(device)
        model.load_state_dict(state)
        model.eval()
    ids = encode(texts)
    output = []
    for start in range(0, len(ids), batch):
        x = torch.as_tensor(ids[start : start + batch], device=device).long()
        length = max(1, int(x.ne(0).sum(1).max()))
        output.append(model(x[:, :length], steps).cpu().numpy())
    return np.concatenate(output) if output else np.empty((0, steps + 1))


def style_features(texts):
    return np.stack([extract_style_features_56d(s)[1] for s in texts]).astype(np.float32)


def fusion_features(u, v, lengths, vary_length):
    if not vary_length:
        return np.column_stack((u, v, np.ones(len(u))))
    t = np.clip((np.log2(1 + np.asarray(lengths)) - 4.0) / 3.0, 0, 1)
    return np.column_stack(((1 - t) * u, (1 - t) * v, t * u, t * v, t, np.ones(len(u))))


def margin_parts(package, texts, needed, device="cpu", vectorizers=None):
    parts = {}
    gate_keys = set(needed) & set(package.get("gates", {}))
    if gate_keys:
        needed = set(needed) | {"lex", "style"}
    sparse = {key for key in needed if key in package.get("linear", {})}
    features = {kind for key in sparse for kind, _ in package["linear"][key]["terms"]}
    x = {
        k: package["idf"][k].transform(
            (vectorizers[k] if vectorizers is not None else vectorizer(k)).transform(texts)
        )
        for k in features
    }
    for key in sparse:
        head = package["linear"][key]
        z = np.full(len(texts), head["bias"], dtype=np.float64)
        for kind, coef in head["terms"]:
            z += np.asarray(x[kind] @ coef).ravel()
        parts[key] = z
    if "style" in needed:
        parts["style"] = package["style"].decision_function(style_features(texts))
    for key in gate_keys:
        scales = package["gate_scale"]
        u = (parts["lex"] - scales["lex"][0]) / scales["lex"][1]
        v = (parts["style"] - scales["style"][0]) / scales["style"][1]
        features = fusion_features(u, v, [len(s) for s in texts], key != "gate_fixed")
        parts[key] = features @ package["gates"][key]
    exits = [int(k[-1]) for k in needed if k.startswith("cnn")]
    if exits:
        z = neural_scores(package["neural"], texts, device, max(exits))
        parts.update({f"cnn{i}": z[:, i] for i in exits})
    return parts


def combine(name, parts, scales):
    keys = BRANCHES[name]
    if len(keys) == 1:
        return parts[keys[0]]
    z = {k: (parts[k] - scales[k][0]) / scales[k][1] for k in keys}
    if name in ("random_experts", "flow_experts", "flow_read"):
        mixture = np.logaddexp(z[keys[0]], z[keys[1]]) - np.log(2)
        if name == "flow_read":
            return 0.6 * mixture + 0.4 * z["cnn2"]
        return mixture
    if name == "lex_style":
        return 0.65 * z["lex"] + 0.35 * z["style"]
    if name == "gapped_read_style":
        return 0.45 * z["gap_linear"] + 0.35 * z["cnn2"] + 0.20 * z["style"]
    return 0.6 * z[keys[0]] + 0.4 * z[keys[1]]


def support_counts(texts):
    # Repeated punctuation or one repeated syllable supplies little independent stylistic evidence.
    return np.asarray([len({(a, b) for a, b in zip(s, s[1:]) if a.isalnum() and b.isalnum()}) for s in texts])


def visible_source_text(raw):
    clean, _ = canonicalize_zero_pii_v11(raw)
    return unicodedata.normalize("NFKC", clean).casefold().strip()[:LIMIT]


def style_route(policy, support, lex):
    active = support >= policy["min_pairs"]
    if policy.get("lexical_floor") is not None:
        active &= lex >= policy["lexical_floor"]
    return active


def supported_margin(policy, lex, sty):
    delta = sty - lex
    if policy.get("limit") is not None:
        delta = np.clip(delta, -policy["limit"], policy["limit"])
    return lex + policy["weight"] * delta


def predict(package, raw_texts, device="cpu", vectorizers=None):
    texts = [visible_source_text(t) for t in raw_texts]
    if not texts:
        return []
    name = package["name"]
    if name == "precision_fusion":
        from .paradiseloop_precision import visible_predict

        return visible_predict(package, texts)
    if name == "supported_style":
        policy = package["policy"]
        sc = package["scales"]
        u = (margin_parts(package, texts, ("lex",), vectorizers=vectorizers)["lex"] - sc["lex"][0]) / sc[
            "lex"
        ][1]
        active = style_route(policy, support_counts(texts), u)
        signed = u - policy["lex_cut"]
        if active.any():
            values = package["style"].decision_function(
                style_features([t for t, k in zip(texts, active) if k])
            )
            v = (values - sc["style"][0]) / sc["style"][1]
            signed[active] = supported_margin(policy, u[active], v) - policy["style_cut"]
        return [
            dict(
                score=float(s),
                threshold=0.0,
                alert=bool(t and s >= 0),
                route="lexical_and_style" if a else "lexical",
            )
            for s, t, a in zip(signed, texts, active)
        ]
    parts = margin_parts(package, texts, BRANCHES[name], device, vectorizers)
    score = combine(name, parts, package["scales"])
    return [
        dict(score=float(s), threshold=package["threshold"], alert=bool(t and s >= package["threshold"]))
        for s, t in zip(score, texts)
    ]


class SourceDetector:
    """Load one selected host research bundle and reuse its reader across calls."""

    def __init__(self, path, device="cpu"):
        import joblib

        self.device = device
        self.package = joblib.load(path)
        if self.package.get("schema") != 1 or self.package["name"] not in (
            *BRANCHES,
            "supported_style",
            "precision_fusion",
        ):
            raise ValueError("unrecognized ParadiseLoop source bundle")
        self.vectorizers = {k: vectorizer(k) for k in self.package.get("idf", {})}
        if "neural" in self.package:
            reader = CharacterReader().to(device)
            reader.load_state_dict(self.package["neural"])
            self.package["neural"] = reader.eval()

    def predict(self, texts):
        return predict(self.package, texts, self.device, self.vectorizers)

    def predict_actions(self, texts):
        if self.package["name"] == "precision_fusion":
            from .paradiseloop_precision import visible_predict

            return visible_predict(self.package, [visible_source_text(t) for t in texts], actions_only=True)
        return [
            {"alert": r["alert"], "route": r.get("route", self.package["name"])} for r in self.predict(texts)
        ]
