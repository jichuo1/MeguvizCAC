"""Compact class-conditional character sequence and factor-interaction readers."""

from collections import Counter
import numpy as np

BITS = 12
VOCAB = 1 << BITS
ORDER = 4
SMOOTH = (0.0, 8.0, 8.0, 12.0)


def _events(texts, vocabulary):
    lengths = np.array([max(1, len(t)) for t in texts], dtype=np.int32)
    owners = np.repeat(np.arange(len(texts), dtype=np.int32), lengths)
    starts = np.r_[0, np.cumsum(lengths[:-1])]
    position = np.arange(len(owners)) - starts[owners]
    ids = np.fromiter(
        (vocabulary.get(ch, 1) for t in texts for ch in (t or "\0")), dtype=np.uint64, count=len(owners)
    )
    keys = [ids]
    for lag in range(1, ORDER):
        prev = np.zeros_like(ids)
        if len(ids) > lag:
            prev[lag:] = ids[:-lag]
        prev[position < lag] = 0
        keys.append(keys[-1] | np.left_shift(prev, BITS * lag))
    return lengths, starts, owners, keys


def _table(keys, classes, min_count):
    uniq, inv, total = np.unique(keys, return_inverse=True, return_counts=True)
    gen = np.bincount(inv, weights=classes).astype(np.uint32)
    counts = np.column_stack((total.astype(np.uint32) - gen, gen))
    take = total >= min_count
    kept = uniq[take]
    counts = counts[take]
    contexts, at = np.unique(kept >> BITS, return_index=True)
    den = np.add.reduceat(counts, at, axis=0, dtype=np.uint32)
    return dict(keys=kept, counts=counts, contexts=contexts, den=den)


def train_sequence(texts, labels):
    freq = Counter(ch for t in texts for ch in t)
    vocabulary = {
        ch: i + 2
        for i, (ch, _) in enumerate(sorted(freq.items(), key=lambda it: (-it[1], it[0]))[: VOCAB - 2])
    }
    _, _, doc, keys = _events(texts, vocabulary)
    classes = np.asarray(labels)[doc]
    counts = np.column_stack(
        [np.bincount(keys[0].astype(int), weights=(classes == i), minlength=VOCAB) for i in (0, 1)]
    )
    unigrams = (counts + 0.5) / (counts.sum(axis=0) + 0.5 * VOCAB)
    tables = [_table(keys[i], classes, n) for i, n in enumerate((2, 3, 4), start=1)]
    return dict(vocabulary=vocabulary, unigrams=unigrams, tables=tables)


def _lookup(sorted_keys, values, query):
    matches = np.searchsorted(sorted_keys, query)
    valid = matches < len(sorted_keys)
    valid[valid] = sorted_keys[matches[valid]] == query[valid]
    result = np.zeros((len(query), 2), dtype=np.float64)
    result[valid] = values[matches[valid]]
    return result


def sequence_features(model, texts):
    all_features = []
    for start in range(0, len(texts), 512):
        group = texts[start : start + 512]
        lengths, ptr, owners, keys = _events(group, model["vocabulary"])
        n = len(group)
        p = model["unigrams"][keys[0].astype(int)]
        features = []
        for order in range(ORDER):
            if order:
                table = model["tables"][order - 1]
                joint = _lookup(table["keys"], table["counts"], keys[order])
                den = _lookup(table["contexts"], table["den"], keys[order] >> BITS)
                p = (joint + SMOOTH[order] * p) / (den + SMOOTH[order])
            logp = np.log(p)
            llr = logp[:, 1] - logp[:, 0]

            def mean(x):
                return np.bincount(owners, weights=x, minlength=n) / lengths

            avg = mean(llr)
            features.extend(
                (
                    avg,
                    mean(np.maximum(llr, 0)),
                    mean(np.minimum(llr, 0)),
                    np.sqrt(np.maximum(mean(llr**2) - avg**2, 0)),
                    mean(logp[:, 0]),
                    mean(logp[:, 1]),
                    np.minimum.reduceat(llr, ptr),
                    np.maximum.reduceat(llr, ptr),
                )
            )
        features.append(np.log1p(lengths))
        all_features.append(np.column_stack(features))
    return np.vstack(all_features) if all_features else np.empty((0, ORDER * 8 + 1))


def sequence_logits(package, texts, keys):
    feats = sequence_features(package["sequence"], texts)
    out = {}
    for key in keys:
        if key == "lm_tree":
            out[key] = package[key].decision_function(feats)
        else:
            head = package[key]
            if head.get("ordered_sum"):
                # Native calibration includes equality at the last accepted score. Keep its reduction order.
                value = np.zeros(len(feats), dtype=np.float64)
                for col, weight in zip(head["columns"], head["coef"], strict=True):
                    value += feats[:, col] * weight
                out[key] = value + head["bias"]
            else:
                out[key] = feats[:, head["columns"]] @ head["coef"] + head["bias"]
    return out


def factor_delta(head, x):
    weight = head["linear"]
    value = np.asarray(x @ weight, dtype=np.float64).ravel()
    if "embedding" in head:
        emb = head["embedding"]
        interaction = (x @ emb) ** 2 - x.power(2) @ (emb**2)
        value += 0.5 * (interaction @ head["sign"])
    return 3 * np.tanh(value / 3)
