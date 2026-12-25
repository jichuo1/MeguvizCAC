"""Versioned frozen-row exchange for the standalone source trainer."""

from pathlib import Path
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer

from meguviz_cac.paradiseloop_native import NativeForest
from meguviz_cac.paradiseloop_precision import POLICIES
from meguviz_cac.paradiseloop_recall import LIMIT, style_features, support_counts
from tools.native_paradiseloop.sequence_io import read_sequence


def find_trainer(root, explicit=None):
    name = "pl_train.exe" if os.name == "nt" else "pl_train"
    if explicit is not None:
        path = Path(explicit).resolve(strict=True)
        if not path.is_file():
            raise ValueError("native trainer must be an executable file")
        return path
    build = root / "scratch/paradiseloop-native/build"
    for path in (build / "Release" / name, build / name):
        if path.is_file():
            return path
    system = shutil.which(name)
    return Path(system) if system else None


def verified_runtime(root, task, backend="auto", bundle=None):
    if bundle is not None and backend == "cpp" and bundle.suffix != ".bin":
        raise ValueError("C++ scoring takes a native .bin model")
    if bundle is not None and backend == "python" and bundle.suffix == ".bin":
        raise ValueError("Python scoring takes a compatible .joblib bundle")
    if backend == "python" or (bundle is not None and bundle.suffix != ".bin"):
        return None
    exe = find_trainer(root)
    directory = root / "artifacts/v1.4.0-native"
    receipt = directory / (task + "-verified.json")
    if exe is None or (bundle is None and not receipt.is_file()):
        if backend == "cpp" or bundle is not None:
            raise FileNotFoundError("build pl_train and select a verified or explicit native model")
        return None
    if bundle is not None:
        return exe, bundle, {}
    spec = json.loads(receipt.read_text(encoding="utf8"))
    if (
        spec["format"] != 1
        or spec["task"] != task
        or spec["native_file"] != task + "-" + spec["native_model_sha256"][:16] + ".bin"
    ):
        raise ValueError("invalid native verification receipt")
    model = directory / spec["native_file"]
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["native_model_sha256"]:
            raise ValueError("verified native model digest mismatch")
    return exe, model, spec


def write_pack(path, texts, y, fold, with_style=False, groups=None, scoring=False, joint=False):
    if (not texts and not scoring) or not len(y) == len(fold) == len(texts):
        raise ValueError("rows, labels and partitions must match and training rows cannot be empty")
    if groups is not None and (with_style or len(groups) != len(y)):
        raise ValueError("invalid promotion groups")
    if joint and not (scoring and with_style and groups is None):
        raise ValueError("a joint pack requires source style and scoring rows")
    magic = b"PLJNT001" if joint else b"PLTRN002" if groups is None else b"PLPROM02"
    with path.open("wb") as out:
        out.write(struct.pack("<8sII", magic, len(y), 56 if with_style else 0))
        for start in range(0, len(y), 1024):
            batch = texts[start : start + 1024]
            visible = [t[:LIMIT] for t in batch] if joint else batch
            support = support_counts(visible) if with_style else np.zeros(len(batch), dtype=int)
            style = None
            if with_style:
                if scoring:
                    use = support >= 16
                    style = np.zeros((len(batch), 56), dtype="<f4")
                    if use.any():
                        style[use] = style_features([t for t, ok in zip(visible, use) if ok])
                else:
                    style = style_features(batch)
            for j, t in enumerate(batch):
                i = start + j
                if y[i] not in (0, 1) or fold[i] not in range(6):
                    raise ValueError("invalid training label or partition")
                group_or_support = support[j] if groups is None else groups[i]
                out.write(struct.pack("<IIII", int(y[i]), int(fold[i]), int(group_or_support), len(t)))
                out.write(t.encode("utf-32-le", errors="surrogatepass"))
                if style is not None:
                    out.write(style[j].astype("<f4", copy=False).tobytes())


def vector(stream, dtype, count):
    data = np.fromfile(stream, dtype, count=count)
    if len(data) != count:
        raise ValueError("truncated native training artifact")
    return data


def u32(stream):
    return int(vector(stream, "<u4", 1)[0])


def linear(stream, dim):
    if u32(stream) != dim:
        raise ValueError("invalid linear head width")
    bias = float(vector(stream, "<f8", 1)[0])
    return vector(stream, "<f8", dim), bias


def forest(stream, dim, rounds, leaves):
    base = vector(stream, "<f8", 1)[0]
    if u32(stream) != dim:
        raise ValueError("invalid tree input width")
    edges = []
    for _ in range(dim):
        count = u32(stream)
        if count > 254:
            raise ValueError("invalid tree bin count")
        edges.append(vector(stream, "<f8", count))
    if u32(stream) != rounds:
        raise ValueError("invalid tree count")
    dtype = np.dtype([(k, "<u4") for k in ("feature", "bin", "left", "right", "count")] + [("value", "<f8")])
    trees = []
    for _ in range(rounds):
        count = u32(stream)
        if not 1 <= count <= leaves * 2 - 1:
            raise ValueError("invalid node count")
        trees.append(vector(stream, dtype, count))
    return NativeForest(base, edges, trees)


def read_artifact(path, cohort_digest=None):
    with path.open("rb") as f:
        magic = f.read(8)
        if magic == b"PLPRO001":
            idf = TfidfTransformer(sublinear_tf=True)
            idf.idf_ = vector(f, "<f8", 65536)
            idf.n_features_in_ = 65536
            result = {}
            for key in ("point", "rank"):
                coef, bias = linear(f, 65536)
                cut, tight = map(float, vector(f, "<f8", 2))
                result[key] = dict(
                    idf=idf, space="full", coef=coef, intercept=bias, threshold=cut, tight_threshold=tight
                )
            result["pairs"] = u32(f)
            if f.read(1):
                raise ValueError("trailing promotion artifact data")
            return result
        if magic not in (b"PLRDR001", b"PLSRC001"):
            raise ValueError("unknown native reader format")
        readers = dict(sequence=read_sequence(f))
        for key, cols in (("lm_unigram", np.r_[0:8, 32]), ("lm_linear", np.arange(33))):
            coef, bias = linear(f, len(cols))
            readers[key] = dict(columns=cols, coef=coef, bias=bias, ordered_sum=True)
        readers["lm_tree"] = forest(f, 33, 90, 12)
        if magic == b"PLRDR001":
            if f.read(1):
                raise ValueError("trailing native reader data")
            return readers
        idf = TfidfTransformer(sublinear_tf=True)
        idf.idf_ = vector(f, "<f8", 65536)
        idf.n_features_in_ = 65536
        coef, bias = linear(f, 65536)
        style = forest(f, 56, 100, 15)
        scales = {k: vector(f, "<f8", 2).tolist() for k in ("lex", "style", "anchor", "lm_linear", "lm_tree")}
        lex_cut, style_cut = map(float, vector(f, "<f8", 2))
        total, fallback, budget, style_alerts = map(int, vector(f, "<u4", 4))
        parent = dict(
            schema=1,
            name="supported_style",
            cohort=cohort_digest,
            threshold=0.0,
            style=style,
            linear={"lex": dict(bias=bias, terms=[("char", coef.astype("f4"))])},
            idf={"char": idf},
            scales={k: scales[k] for k in ("lex", "style")},
            policy=dict(
                min_pairs=16,
                weight=0.35,
                lex_cut=lex_cut,
                style_cut=style_cut,
                n=total,
                budget=budget,
                actual=fallback + style_alerts,
                lexical_alerts=fallback,
                style_alerts=style_alerts,
            ),
        )
        common = dict(
            schema=1,
            name="precision_fusion",
            arm="sequence_agreement",
            parent=parent,
            policy=POLICIES["sequence_agreement"],
            training_data=cohort_digest,
            threshold=0.0,
            input_chars=128,
            scales={k: scales[k] for k in ("anchor", "lm_linear", "lm_tree")},
            **{k: v for k, v in readers.items() if k != "lm_unigram"},
        )
        profiles = {}
        for key in ("standard", "recall"):
            short, strong, floor, cut = map(float, vector(f, "<f8", 4))
            budget, alerts = map(int, vector(f, "<u4", 2))
            profiles[key] = dict(
                **common,
                exit_rule=dict(
                    fraction=0.1,
                    support=16,
                    floor_quantile=0.96,
                    keep_short=False,
                    short_cut=short,
                    strong_cut=strong,
                    floor=floor,
                    reader_cut=cut,
                    budget=budget,
                    calibration_alerts=alerts,
                ),
            )
        if f.read(1):
            raise ValueError("trailing native source data")
        return profiles


def fit_reader_native(executable, work, texts, y, fold):
    with tempfile.TemporaryDirectory(dir=work) as directory:
        pack, model = (Path(directory) / s for s in ("input.bin", "reader.bin"))
        write_pack(pack, texts, y, fold)
        subprocess.run([str(executable), "sequence", str(pack), str(model)], check=True)
        return read_artifact(model)


def run_scores(executable, task, model, pack, output, actions=False, trace=False, profile=None):
    if trace and task != "source":
        raise ValueError("only source profiles have conditional exits")
    if profile is not None and (task != "source" or profile not in ("standard", "recall")):
        raise ValueError("single-profile scoring requires a source operating point")
    command = [
        str(executable),
        "trace-source" if trace else "score-" + task,
        str(model),
        str(pack),
        str(output),
    ]
    if profile is not None:
        command.extend(["--profile", profile])
    subprocess.run(command + (["--actions-only"] if actions else []), check=True)
    with output.open("rb") as stream:
        magic, n, width = struct.unpack("<8sII", stream.read(16))
        expected_width = 1 if profile is not None else 4 if actions and task == "promo" else 2
        expected_magic = (
            (b"PLTRA001" if actions else b"PLTRC001") if trace else (b"PLACT001" if actions else b"PLSCR001")
        )
        if magic != expected_magic or width != expected_width:
            raise ValueError("unknown score format")
        record_bytes = (1 if actions else 8) + int(trace)
        if os.fstat(stream.fileno()).st_size != 16 + n * width * record_bytes:
            raise ValueError("invalid score payload length")
        scores = vector(stream, "u1" if actions else "<f8", n * width).reshape(n, width)
        if actions:
            scores = scores.astype(bool)
        routes = vector(stream, "u1", n * width).reshape(n, width).astype(bool) if trace else None
        if stream.read(1):
            raise ValueError("trailing score data")
        return (scores, routes) if trace else scores


def score_texts(executable, task, model, raw, actions, work, trace=False, profile=None):
    from meguviz_cac.paradiseloop_recall import visible_source_text
    from tools.paradiseloop_recheck import normalize

    normalizer = normalize if task == "promo" else visible_source_text
    texts = [normalizer(t) for t in raw]
    zeros = np.zeros(len(texts), dtype=int)
    with tempfile.TemporaryDirectory(dir=work) as directory:
        pack, output = (Path(directory) / s for s in ("rows.bin", "scores.bin"))
        write_pack(
            pack,
            texts,
            zeros,
            np.full(len(raw), 5),
            with_style=task == "source",
            groups=zeros if task == "promo" else None,
            scoring=True,
        )
        result = run_scores(executable, task, model, pack, output, actions, trace, profile)
        return (*result, np.asarray([bool(t) for t in texts])) if trace else result


def score_joint_texts(executable, source, promo, raw, actions, work, *, measure=False):
    from tools.paradiseloop_recheck import normalize

    texts = [normalize(t) for t in raw]
    with tempfile.TemporaryDirectory(dir=work) as directory:
        pack, output = (Path(directory) / s for s in ("rows.bin", "scores.bin"))
        write_pack(pack, texts, [0] * len(texts), [5] * len(texts), with_style=True, scoring=True, joint=True)
        command = [str(executable), "score-joint", str(source), str(promo), str(pack), str(output)]
        if actions:
            command.append("--actions-only")
        run = subprocess.run(command + (["--work"] if measure else []), check=True, stdout=subprocess.PIPE)
        with output.open("rb") as stream:
            magic, n, sw, pw = struct.unpack("<8sIII", stream.read(20))
            expected = (b"PLJAC001" if actions else b"PLJSC001", len(texts), 2, 4 if actions else 2)
            if (magic, n, sw, pw) != expected:
                raise ValueError("invalid joint score header")
            dtype = "u1" if actions else "<f8"
            result = [vector(stream, dtype, n * w).reshape(n, w) for w in (sw, pw)]
            if stream.read(1):
                raise ValueError("trailing joint score data")
        if actions:
            result = [v.astype(bool) for v in result]
        return (*result, json.loads(run.stdout)) if measure else tuple(result)
