"""Paired replay and timing for the fully native 1.4.0 training entry."""

import argparse
from pathlib import Path
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import vstack
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac import paradiseloop_precision as policy
from meguviz_cac import paradiseloop_sequence as seq
from meguviz_cac.paradiseloop_recall import vectorizer, visible_source_text
from tools.paradiseloop_native_train import WORK, DEFAULT_EXPORT, digest, promo_cohort, source_rows
from tools.native_paradiseloop.training_io import (
    find_trainer,
    read_artifact,
    run_scores,
    score_texts,
    verified_runtime,
    write_pack,
)
from tools.paradiseloop_native_sequence import checked_export, model_hash
from tools.paradiseloop_precision_exits import fit_rule
from tools.paradiseloop_precision_holdout import WORK as HOLDOUT
from tools.paradiseloop_precision_study import locations
from tools.paradiseloop_precision_train import fit_language, lr
from tools.paradiseloop_recall_data import SNAP, SNAP_SHA, unpack, WORK as COHORT
from tools.paradiseloop_recall_eval import default_source_bundle
from tools.paradiseloop_recall_refine import calibrate
from tools.paradiseloop_recheck import open_db, write_json

REPORT = ROOT / "docs/evidence"
PANELS = ("evaluation", "decision-evaluation", "replication", "calibrated-evaluation")


def read_rows(path):
    texts, labels, folds, aux, styles = [], [], [], [], []
    with path.open("rb") as f:
        magic, n, dim = struct.unpack("<8sII", f.read(16))
        assert magic in (b"PLTRN002", b"PLPROM02")
        for _ in range(n):
            y, fold, v, length = struct.unpack("<IIII", f.read(16))
            texts.append(f.read(4 * length).decode("utf-32-le", errors="surrogatepass"))
            labels.append(y)
            folds.append(fold)
            aux.append(v)
            if dim:
                styles.append(np.frombuffer(f.read(4 * dim), "<f4"))
        assert not f.read(1)
    return texts, np.array(labels), np.array(folds), np.array(aux), np.asarray(styles)


def operate(exe, task, model, pack, rows, actions=False):
    path = WORK / ("verify-" + task + ("-actions.bin" if actions else "-scores.bin"))
    val = run_scores(exe, task, model, pack, path, actions)
    assert len(val) == rows
    return val


def activate(task):
    manifest = json.loads((DEFAULT_EXPORT / (task + "-manifest.json")).read_text(encoding="utf8"))
    actual = digest(WORK / (task + ".model"))
    assert actual == manifest["native_model_sha256"] == digest(DEFAULT_EXPORT / manifest["native_file"])
    record = {k: manifest[k] for k in ("format", "task", "native_file", "native_model_sha256")}
    if task == "promo":
        m = read_artifact(WORK / "promo.model")["rank"]
        record["rank_thresholds"] = [m["threshold"], m["tight_threshold"]]
    record["verification"] = "paradiseloop-v1.4.0-native-full-" + task + ".json"
    write_json(DEFAULT_EXPORT / (task + "-verified.json"), record)


def tree_comparison(a, b):
    bin_equal = all(np.array_equal(x, y) for x, y in zip(a._bin_mapper.bin_thresholds_, b.edges))

    def walk(nodes, i=0):
        n = nodes[i]
        if n["is_leaf"]:
            return [(-1, -1)], [n["value"]]
        l, lv = walk(nodes, n["left"])
        r, rv = walk(nodes, n["right"])
        return [(int(n["feature_idx"]), int(n["bin_threshold"]))] + l + r, lv + rv

    drift = 0.0
    for old, new in zip(a._predictors, b.trees, strict=True):
        op, ov = walk(old[0].nodes)
        np_, nv = walk(new.nodes)
        assert op == np_
        drift = max(drift, float(np.max(np.abs(np.asarray(ov) - nv))))
    assert bin_equal and drift < 1e-10
    return dict(
        rounds=len(b.trees),
        columns=len(b.edges),
        all_bin_edges_exact=bin_equal,
        all_split_features_and_bins_exact=True,
        max_leaf_difference=drift,
    )


def source_qa(exe):
    model = WORK / "source.model"
    native = read_artifact(model)
    old = {k: joblib.load(default_source_bundle(k)) for k in native}
    a, b = old["standard"], native["standard"]
    assert model_hash(a["sequence"]) == model_hash(b["sequence"])
    assert np.array_equal(a["parent"]["idf"]["char"].idf_, b["parent"]["idf"]["char"].idf_)
    tx, y, fold = source_rows("sequence")
    oof = np.empty((len(tx), 33))
    for k in range(3):
        fit = fold != k
        m = seq.train_sequence([s for s, t in zip(tx, fit) if t], y[fit])
        oof[~fit] = seq.sequence_features(m, [s for s, t in zip(tx, fit) if not t])
    audit = WORK / "audit-oof.bin"
    check = WORK / "audit-source.bin"
    subprocess.run(
        [str(exe), "source", str(WORK / "source.train"), str(check), str(audit), "--threads", "1"],
        check=True,
    )
    exact = np.array_equal(oof, np.fromfile(audit, "<f8").reshape(oof.shape))
    assert exact and digest(check) == digest(model)
    qa = dict(
        oof_rows=len(y),
        oof_features=33,
        oof_bit_exact=exact,
        tables_sha256=model_hash(b["sequence"]),
        source_serial_and_parallel_model_sha256=digest(model),
        lexical_idf_exact=True,
        trees={
            "sequence": tree_comparison(a["lm_tree"], b["lm_tree"]),
            "style": tree_comparison(a["parent"]["style"], b["parent"]["style"]),
        },
        max_linear_weight_drift=float(np.max(np.abs(a["lm_linear"]["coef"] - b["lm_linear"]["coef"]))),
        max_lexical_fp32_weight_drift=float(
            np.max(
                np.abs(
                    a["parent"]["linear"]["lex"]["terms"][0][1]
                    - b["parent"]["linear"]["lex"]["terms"][0][1]
                )
            )
        ),
    )
    rows = []
    suites = []
    for panel in PANELS:
        p = HOLDOUT / (panel + ".jsonl.gz")
        checked_export(p, "digest")
        entries = unpack(p)
        rows += entries
        suites += [panel] * len(entries)
    keys = [r["text_sha"] for r in rows]
    assert len(keys) == len(set(keys))
    raw = {}
    with open_db(SNAP / "master.sqlite3") as db:
        for start in range(0, len(keys), 400):
            group = keys[start : start + 400]
            params = ",".join("?" for _ in group)
            raw.update(
                db.execute(
                    f"SELECT text_sha,text FROM samples WHERE split='train' AND is_eval_frozen=0 AND text_sha IN ({params})",
                    group,
                )
            )
    texts = [visible_source_text(raw[k]) for k in keys]
    assert texts == [r["text"] for r in rows]
    qa["original_sqlite_rows"] = len(rows)
    for r in unpack(COHORT / "cohort.jsonl.gz"):
        if r["role"] in (
            "scale_negative",
            "calibration",
            "crossed200",
            "historical717",
            "fresh_positive",
            "test_negative",
        ):
            texts.append(r["text"])
            rows.append(r)
            suites.append("earlier")
    pack = WORK / "source-eval.bin"
    write_pack(pack, texts, np.zeros(len(rows), int), np.full(len(rows), 5), with_style=True, scoring=True)
    scores, dense_routes = run_scores(
        exe, "source", model, pack, WORK / "verify-source-scores.bin", trace=True
    )
    actions, fast_routes = run_scores(
        exe, "source", model, pack, WORK / "verify-source-actions.bin", True, trace=True
    )
    visible = np.asarray([bool(t) for t in texts])
    assert np.array_equal(actions, (scores >= 0) & visible[:, None])
    suites = np.array(suites)
    roles = np.array([r["role"] for r in rows])
    qa["profiles"] = {}
    for j, k in enumerate(("standard", "recall")):
        ref = np.array([r["score"] for r in policy.visible_predict(old[k], texts)])
        values = policy.visible_predict(native[k], texts)
        bridge = np.array([r["score"] for r in values])
        fast_values = policy.visible_predict(native[k], texts, True)
        assert np.array_equal(dense_routes[:, j], [r["route"] != "incumbent" for r in values])
        assert np.array_equal(fast_routes[:, j], [r["route"] == "sequence" for r in fast_values])
        assert np.array_equal(actions[:, j], [r["alert"] for r in fast_values])
        orig = (ref >= 0) & visible
        groups = {}
        for s, role in sorted(set(zip(suites, roles))):
            m = (suites == s) & (roles == role)
            groups[s + "/" + role] = dict(
                rows=int(m.sum()),
                old_alerts=int(orig[m].sum()),
                native_alerts=int(actions[m, j].sum()),
                action_flips=int(np.count_nonzero(orig[m] != actions[m, j])),
            )
        held = suites != "earlier"
        qa["profiles"][k] = dict(
            slices=groups,
            rows=len(ref),
            all_action_flips=int(np.count_nonzero(orig != actions[:, j])),
            held_action_flips=int(np.count_nonzero(orig[held] != actions[held, j])),
            host_vs_native_flips=int(np.count_nonzero(((bridge >= 0) & visible) != actions[:, j])),
            max_score_difference=float(np.max(np.abs(ref - scores[:, j]))),
            max_host_vs_native_score_difference=float(np.max(np.abs(bridge - scores[:, j]))),
            dense_route_flips=0,
            fast_route_flips=0,
            fast_sequence_reads=int(fast_routes[:, j].sum()),
        )
    assert not (actions[:, 0] & ~actions[:, 1]).any()
    assert all(
        p["all_action_flips"] == 0 and p["host_vs_native_flips"] == 0 for p in qa["profiles"].values()
    )
    return qa


def promo_qa(exe):
    from tools.paradiseloop_precision_promo import PROMO_EXPORT

    text, y, groups, sets = promo_cohort()
    n = len(text)
    model = WORK / "promo.model"
    native = read_artifact(model)
    old = joblib.load(PROMO_EXPORT)
    baseline = joblib.load(HOLDOUT / "promo-challengers.joblib")
    x = old["idf"].transform(vectorizer("char").transform(text))
    _, point, bias = baseline["heads"]["full_point"]
    point_z = np.asarray(x @ point + bias)
    ranked = np.asarray(x @ old["coef"] + old["intercept"])
    ids = sets["select"]
    from tools.paradiseloop_recheck import hnum

    cal = [i for i in ids if y[i] == 0 and hnum("r4-promo-develop|" + groups[i]) % 2]
    thresholds = np.array(
        [
            baseline["cuts"]["full_point"],
            np.quantile(point_z[cal], 0.9925, method="higher"),
            old["threshold"],
            old["tight_threshold"],
        ]
    )
    pack = WORK / "promo-eval.bin"
    zero = np.zeros(n, int)
    write_pack(pack, text, zero, np.full(n, 5), groups=zero)
    scores = operate(exe, "promo", model, pack, n)
    actions = operate(exe, "promo", model, pack, n, True)
    visible = np.array([bool(t) for t in text])[:, None]
    ref = (np.column_stack((point_z, point_z, ranked, ranked)) >= thresholds) & visible
    cpp_threshold = np.array(
        [native[k][cut] for k in ("point", "rank") for cut in ("threshold", "tight_threshold")]
    )
    assert np.array_equal(actions, (scores[:, [0, 0, 1, 1]] >= cpp_threshold) & visible)
    names = ("point", "point_tight", "rank", "rank_tight")
    result = dict(
        rows=n,
        hard_pairs=native["pairs"],
        idf_exact=bool(np.array_equal(old["idf"].idf_, native["rank"]["idf"].idf_)),
        calibration_rows=len(cal),
        max_point_score_difference=float(np.abs(scores[:, 0] - point_z).max()),
        max_rank_score_difference=float(np.abs(scores[:, 1] - ranked).max()),
        suites={},
    )
    masks = {"all": np.arange(n), "calibration": np.array(cal)}
    masks.update({k: sets[k] for k in ("test", "finale", "transfer", "transfer_strict", "new_panel")})
    for suite, ix in masks.items():
        group = {}
        for j, name in enumerate(names):
            target = y[ix]
            group[name] = dict(
                rows=len(ix),
                flips=int(np.count_nonzero(ref[ix, j] != actions[ix, j])),
                tp=int(np.sum(actions[ix, j] & (target == 1))),
                fp=int(np.sum(actions[ix, j] & (target == 0))),
                old_tp=int(np.sum(ref[ix, j] & (target == 1))),
                old_fp=int(np.sum(ref[ix, j] & (target == 0))),
            )
        result["suites"][suite] = group
    assert result["hard_pairs"] == 1038 and result["idf_exact"]
    assert all(v["flips"] == 0 for v in result["suites"]["all"].values())
    return result


def neural_qa():
    from tools.paradiseloop_native_neural import load_result
    import torch

    result = {}
    pack = torch.load(WORK.parent / "pilot-1401.pt", weights_only=True)
    labels = pack["labels"][pack["evaluation"]].numpy()
    select = int(pack["select_rows"])
    for arm in ("forward_static", "opposed_static", "forward_feedback", "opposed_feedback"):
        base, native = [load_result(WORK / f"gpu-{arm}-{k}/result.pt") for k in ("py", "cpp")]
        ref = base["scores"].numpy()
        scores = native["scores"].numpy()
        assert int(base["steps"]) == int(native["steps"]) == 432
        flips = []
        for j in range(2):
            cut = np.quantile(ref[:select, j][labels[:select, j] == 0], 0.99, method="higher")
            valid = labels[select:, j] >= 0
            flips.append(
                int(np.count_nonzero((ref[select:, j][valid] >= cut) != (scores[select:, j][valid] >= cut)))
            )
        result[arm] = dict(
            steps=432,
            reloaded_rows=len(scores),
            max_difference=float(np.abs(scores - ref).max()),
            ai_flips=flips[0],
            promo_flips=flips[1],
        )
        assert not any(flips) and result[arm]["max_difference"] < 1e-4
    return result


def host_qa(exe):
    env = dict(os.environ)
    env["PATH"] = (
        os.pathsep.join(str(Path(os.environ["SystemRoot"]) / p) for p in ("System32", ""))
        if os.name == "nt"
        else ""
    )
    assert not shutil.which("python", path=env["PATH"]) and not shutil.which("python3", path=env["PATH"])
    results = {}
    workers_seconds = {k: [] for k in (1, 2, 4)}
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        stage = Path(td)
        for task in ("sequence", "source", "promo"):
            model = stage / (task + ".bin")
            subprocess.run([str(exe), task, str(WORK / (task + ".train")), str(model)], env=env, check=True)
            assert digest(model) == digest(WORK / (task + ".model"))
            results[task] = dict(model_sha256=digest(model))
            if task != "sequence":
                out = stage / (task + "-actions.bin")
                command = "score-promo" if task == "promo" else "trace-source"
                subprocess.run(
                    [
                        str(exe),
                        command,
                        str(model),
                        str(WORK / (task + "-eval.bin")),
                        str(out),
                        "--actions-only",
                    ],
                    check=True,
                    env=env,
                )
                assert digest(out) == digest(WORK / ("verify-" + task + "-actions.bin"))
                results[task]["actions_sha256"] = digest(out)
        for order in ((1, 2, 4), (2, 4, 1), (4, 1, 2)):
            for workers in order:
                model = stage / "thread-source.bin"
                start = perf_counter()
                subprocess.run(
                    [str(exe), "source", str(WORK / "source.train"), str(model), "--threads", str(workers)],
                    env=env,
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                workers_seconds[workers].append(perf_counter() - start)
                assert digest(model) == results["source"]["model_sha256"]

    examples = [
        "",
        "回复 @甲 :\u200b最后一下是支架碰桌面的声音[doge]",
        "如果你想加入我们的交流群，欢迎私信。",
        "树" * 180,
    ]

    def cli(filename, args):
        command = [sys.executable, "-B", "-X", "utf8", str(ROOT / "tools" / filename), *args]
        for t in examples:
            command += ["--text", t]
        result = subprocess.run(command, check=True, stdout=subprocess.PIPE)
        return json.loads(result.stdout.decode("utf8"))

    source_cases = 0
    src_manifest = json.loads((DEFAULT_EXPORT / "source-manifest.json").read_text(encoding="utf8"))
    for profile in ("standard", "recall"):
        for flag in ([], ["--actions-only"]):
            args = ["score", "--profile", profile, *flag]
            auto = cli("paradiseloop_recall_eval.py", args)
            cpp = cli("paradiseloop_recall_eval.py", [*args, "--backend", "cpp"])
            path = DEFAULT_EXPORT / src_manifest["bundles"][profile]["file"]
            host = cli("paradiseloop_recall_eval.py", [*args, "--bundle", str(path)])
            assert auto == cpp
            for a, b in zip(auto, host, strict=True):
                assert a.keys() == b.keys() and a["alert"] == b["alert"] and a["route"] == b["route"]
                if not flag:
                    assert abs(a["score"] - b["score"]) < 1e-10
            source_cases += len(auto)
    for flag in ([], ["--tight"]):
        auto = cli("paradiseloop_precision_promo.py", flag)
        old = cli("paradiseloop_precision_promo.py", [*flag, "--backend", "python"])
        for a, b in zip(auto, old, strict=True):
            assert a.keys() == b.keys() and a["alert"] == b["alert"] and abs(a["score"] - b["score"]) < 1e-9
    return dict(
        standalone_without_python_on_path=results,
        source_fold_workers_seconds=workers_seconds,
        source_cli_records=source_cases,
        promotion_cli_records=2 * len(examples),
    )


def reference_source(text, y, fold, support, styles):
    """Refit exactly the selected source branches using existing Python operators on the same pack."""
    train = fold < 3
    held = ~train
    scale = fold[held] == 3
    cal = ~scale
    fit_y = y[train]
    readers = fit_language([t for t, m in zip(text, train) if m], fit_y, fold[train])
    counts = vectorizer("char").transform(text)
    idf = TfidfTransformer(sublinear_tf=True).fit(counts[train])
    x = idf.transform(counts)
    lex = lr().fit(x[train], fit_y)
    z = np.asarray(x[held] @ lex.coef_[0].astype("f4")) + lex.intercept_[0]
    weight = np.where(fit_y, 0.5 * len(fit_y) / fit_y.sum(), 0.5 * len(fit_y) / (len(fit_y) - fit_y.sum()))
    style = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=15,
        learning_rate=0.075,
        l2_regularization=1,
        early_stopping=False,
        random_state=14401,
    ).fit(styles[train], fit_y, sample_weight=weight)
    v = style.decision_function(styles[held])
    from tools.paradiseloop_recall_train import scaling

    norm = scaling(dict(lex=z, style=v), scale)
    u = (z - norm["lex"][0]) / norm["lex"][1]
    v = (v - norm["style"][0]) / norm["style"][1]
    anchor, _, parent = calibrate(dict(min_pairs=16, weight=0.35), u, v, support[held], cal, 0.01)
    scores = seq.sequence_logits(readers, [t for t, m in zip(text, held) if m], ("lm_linear", "lm_tree"))
    raw = dict(anchor=anchor, **scores)
    loc = locations(raw, scale)
    normalized = policy.normalized(raw, loc)
    a = normalized["anchor"]
    blend = policy.blend(policy.POLICIES["sequence_agreement"], normalized)
    spec = dict(fraction=0.1, support=16, floor_quantile=0.96, keep_short=False)
    rules = [
        fit_rule(
            spec,
            a[cal],
            blend[cal],
            support[held][cal],
            (budget - 0.5) / cal.sum(),
            -loc["anchor"][0] / loc["anchor"][1],
        )
        for budget in (39, 44)
    ]
    return dict(
        readers=readers, lex=lex, idf=idf, style=style, parent=parent, scales=(norm, loc), rules=rules
    )


def reference_promo(text, y, fold, groups):
    """Refit the deployed point and full-document ranking heads, with the same pairs and thresholds."""
    train = fold < 2
    fit = np.flatnonzero(fold == 0)
    cal = fold == 4
    raw = vectorizer("char").transform(text)
    idf = TfidfTransformer(sublinear_tf=True).fit(raw[train])
    x = idf.transform(raw)
    pos = fit[y[fit] == 1]
    neg = fit[y[fit] == 0]
    sim = (x[pos] @ x[neg].T).toarray()
    length = np.array([len(t) for t in text])
    pairs = []
    used = np.zeros(len(text), int)
    for r, i in enumerate(pos):
        v = sim[r]
        v[
            (groups[neg] == groups[i])
            | (length[neg] > max(32, 2 * length[i]))
            | (2 * length[neg] < min(length[i], 512))
        ] = -1
        taken = set()
        for j in np.argsort(-v, kind="stable"):
            if v[j] <= 0:
                break
            k = neg[j]
            if groups[k] in taken or used[k] >= 8:
                continue
            taken.add(groups[k])
            used[k] += 1
            pairs.append((i, k))
            if len(taken) == 6:
                break
    a, b = map(np.array, zip(*pairs))

    def lr_p(matrix, labels, w=None):
        return LogisticRegression(C=4, solver="liblinear", max_iter=500, random_state=14501).fit(
            matrix, labels, sample_weight=w
        )

    point = lr_p(x[fit], y[fit])
    diff = x[a] - x[b]
    rank = lr_p(
        vstack((x[fit], diff, -diff), format="csr"),
        np.r_[y[fit], np.ones(len(a)), np.zeros(len(b))],
        np.r_[np.ones(len(fit)), np.full(2 * len(a), 0.25)],
    )

    def loc(m):
        lo, center, hi = np.quantile(m.decision_function(x[neg]), [0.1, 0.5, 0.9])
        return center, max((hi - lo) / 2.563, 1e-4)

    pm, pw = loc(point)
    rm, rw = loc(rank)
    blend = 0.4 * rank.coef_[0] / rw + 0.6 * point.coef_[0] / pw
    bias = 0.4 * (rank.intercept_[0] - rm) / rw + 0.6 * (point.intercept_[0] - pm) / pw
    cut = lambda z: np.quantile(z, [0.99, 0.9925], method="higher")
    return dict(
        idf=idf,
        point=point,
        coef=blend,
        bias=bias,
        pairs=len(a),
        cuts=[cut(point.decision_function(x[cal])), cut(x[cal] @ blend + bias)],
    )


def score_timing(exe, repeats):
    from meguviz_cac.paradiseloop_recall import SourceDetector

    rows = unpack(HOLDOUT / "calibrated-evaluation.jsonl.gz")
    picks = np.random.default_rng(14601).choice(len(rows), 512, replace=False)
    keys = [rows[i]["text_sha"] for i in picks]
    with open_db(SNAP / "master.sqlite3") as db:
        raw = dict(
            db.execute(
                "SELECT text_sha,text FROM samples WHERE text_sha IN (" + ",".join("?" for _ in keys) + ")",
                keys,
            )
        )
    report = {}
    with threadpool_limits(limits=1):
        for n in (1, 512):
            batch = [raw[k] for k in keys[:n]]
            times = []
            expected = None
            for i in range(repeats):
                pair = {}
                for arm in ("cpp", "python") if i % 2 else ("python", "cpp"):
                    start = perf_counter()
                    if arm == "python":
                        detector = SourceDetector(default_source_bundle("standard"))
                        received = np.asarray([r["alert"] for r in detector.predict(batch)])
                    else:
                        _, model, _ = verified_runtime(ROOT, "source", "cpp")
                        scores, _, visible = score_texts(
                            exe, "source", model, batch, False, WORK, trace=True
                        )
                        received = (scores[:, 0] >= 0) & visible
                    pair[arm] = perf_counter() - start
                    if expected is None:
                        expected = received
                    assert np.array_equal(expected, received)
                times.append(pair)
            report[str(n)] = dict(
                pairs=times,
                median_seconds={k: float(np.median([p[k] for p in times])) for k in ("cpp", "python")},
            )
    return report


def benchmark(exe, repeats):
    if repeats < 2:
        raise ValueError("use at least two counterbalanced pairs")
    report = {}
    for task in ("sequence", "source", "promo"):
        pack = WORK / (task + ".train")

        def python():
            text, y, fold, aux, styles = read_rows(pack)
            if task == "sequence":
                obj = fit_language(text, y, fold)
            elif task == "source":
                obj = reference_source(text, y, fold, aux, styles)
            else:
                obj = reference_promo(text, y, fold, aux)
            joblib.dump(obj, WORK / "timed-reference.joblib", compress=0)

        def cpp():
            subprocess.run(
                [str(exe), task, str(pack), str(WORK / ("timed-" + task + ".bin")), "--threads", "2"],
                check=True,
                stdout=subprocess.DEVNULL,
            )

        samples = []
        for i in range(repeats):
            pair = {}
            for key, f in (
                (("cpp", cpp), ("python", python)) if i % 2 else (("python", python), ("cpp", cpp))
            ):
                start = perf_counter()
                f()
                pair[key] = perf_counter() - start
            samples.append(pair)
        assert digest(WORK / ("timed-" + task + ".bin")) == digest(WORK / (task + ".model"))
        median = {k: float(np.median([s[k] for s in samples])) for k in ("python", "cpp")}
        report[task] = dict(
            pairs=samples,
            median_seconds=median,
            median_paired_speedup=float(np.median([s["python"] / s["cpp"] for s in samples])),
            cpp_faster=sum(s["cpp"] < s["python"] for s in samples),
            pack_bytes=pack.stat().st_size,
            model_bytes=(WORK / (task + ".model")).stat().st_size,
            input_sha256=digest(pack),
        )
        print(task, report[task]["median_seconds"], flush=True)
    return dict(
        repeats=repeats,
        native_fold_workers=2,
        python_threadpool_limit=2,
        scope="same frozen pack to fitted weights and calibrated thresholds on disk; excludes raw SQLite preparation and import startup",
        tasks=report,
        raw_source_score=score_timing(exe, repeats),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("source", "promo", "neural", "benchmark", "host"))
    p.add_argument("--trainer", type=Path)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    exe = find_trainer(ROOT, a.trainer)
    if a.stage != "neural" and exe is None:
        p.error("pl_train must be built")
    with threadpool_limits(limits=2):
        if a.stage == "source":
            result = source_qa(exe)
        elif a.stage == "promo":
            result = promo_qa(exe)
        elif a.stage == "neural":
            result = neural_qa()
        elif a.stage == "host":
            result = host_qa(exe)
        else:
            result = benchmark(exe, a.repeats)
    write_json(
        REPORT / f"paradiseloop-v1.4.0-native-full-{a.stage}.json",
        dict(
            snapshot=SNAP_SHA,
            trainer_sha256=digest(exe)
            if a.stage != "neural"
            else digest(exe.with_name("pl_pilot" + exe.suffix)),
            result=result,
        ),
    )
    if a.stage in ("source", "promo"):
        activate(a.stage)
    print(a.stage, "verified", flush=True)


if __name__ == "__main__":
    main()
