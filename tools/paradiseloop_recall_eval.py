"""Locked operating-point evaluation and the raw text CLI for the selected source model."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac import paradiseloop_recall as arch
from tools.paradiseloop_crossed_generate import WORK as ROUND3, read, sha
from tools.paradiseloop_crossed_study import scores as previous_scores
from tools.paradiseloop_recall_data import WORK, SNAP_SHA, BUNDLES
from tools.paradiseloop_recall_train import SEEDS, cohort, quantile, sparse_package
from tools.paradiseloop_recheck import normalize, write_json

EVALUATIONS = {
    "fresh_archive": ("fresh_positive", "test_negative"),
    "paired_crossed": ("crossed200", "historical717"),
    "previous_families": ("previous900", "historical717"),
    "archival_topics": ("archive393", "finale_negative"),
}
DEFAULT_BUNDLE = WORK / "source-detector.joblib"


def default_source_bundle(profile):
    latest = ROOT / "artifacts/v1.4.0-sequence-calibrated"
    manifest = latest / "manifest.json"
    key = "higher_recall" if profile == "recall" else "standard"
    if manifest.is_file():
        entry = read(manifest)
        if entry.get("high_promoted" if profile == "recall" else "standard_promoted"):
            spec = entry["profiles"][key]
            expected_name = "source-high-recall.joblib" if profile == "recall" else "source-standard.joblib"
            if entry.get("schema") != 1 or spec["file"] != expected_name:
                raise ValueError("unexpected source research manifest or bundle name")
            path = latest / expected_name
            if sha(path.read_bytes()) != spec["sha256"]:
                raise ValueError("promoted source bundle digest mismatch")
            return path
    return BUNDLES / (
        "source-recall-v140-high.joblib" if profile == "recall" else "source-recall-v140.joblib"
    )


def weighted_recall_bundle(backend):
    from tools.native_paradiseloop.training_io import find_trainer
    from tools.paradiseloop_native_train import digest, manifest_model

    directory = ROOT / "artifacts/v1.4.0-weighted"
    manifest = read(directory / "source-manifest.json")
    if manifest["task"] != "source" or manifest["format"] != 1 or not manifest["input"].get("lexical_fit"):
        raise ValueError("invalid weighted research export")
    if backend == "cpp" or (backend == "auto" and find_trainer(ROOT)):
        return manifest_model(directory, "source")
    spec = manifest["bundles"]["recall"]
    if spec["file"] != "source-recall-" + spec["sha256"][:16] + ".joblib":
        raise ValueError("invalid weighted recall bundle name")
    path = directory / spec["file"]
    if digest(path) != spec["sha256"]:
        raise ValueError("weighted recall bundle digest mismatch")
    return path


def metrics(y, z, cut):
    pred = z >= cut
    n = len(y)
    pos = y == 1
    neg = ~pos
    tp = int((pred & pos).sum())
    fp = int((pred & neg).sum())
    fn = int(pos.sum() - tp)
    tn = int(neg.sum() - fp)
    prec, rec, _ = precision_recall_curve(y, z)
    return dict(
        n=n,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        recall=tp / (tp + fn),
        fpr=fp / (fp + tn),
        accuracy=(tp + tn) / n,
        precision=tp / (tp + fp) if tp + fp else None,
        balanced_accuracy=0.5 * (tp / (tp + fn) + tn / (tn + fp)),
        ap=float(average_precision_score(y, z)),
        r_at_p95=float(np.max(rec[prec >= 0.95], initial=0)),
    )


def paired_interval(y, groups, base_pred, pred):
    rng = np.random.default_rng(144069)
    variations = []
    for target in (1, 0):
        mask = y == target
        _, ids = np.unique(groups[mask], return_inverse=True)
        n = int(ids.max() + 1)
        total = np.bincount(ids)
        gain = np.bincount(ids, weights=pred[mask].astype(float) - base_pred[mask], minlength=n)
        samples = rng.integers(0, n, (1200, n))
        variations.append((gain[samples].sum(1), total[samples].sum(1)))
    (tp, np_), (fp, nn) = variations
    return {
        k: np.quantile(z, [0.025, 0.975]).tolist()
        for k, z in (("recall", tp / np_), ("fpr", fp / nn), ("accuracy", (tp - fp) / (np_ + nn)))
    }


def equal_fp(y, z, budget):
    neg = np.sort(z[y == 0])[::-1]
    cutoff = np.nextafter(neg[budget], np.inf) if budget < len(neg) else -np.inf
    p = z >= cutoff
    return dict(tp=int(p[y == 1].sum()), fp=int(p[y == 0].sum()), recall=float(p[y == 1].mean()))


def ship(name, seed, pkg, scales, cut, path):
    needs = set(arch.BRANCHES[name])
    bundle = dict(
        schema=1,
        name=name,
        threshold=float(cut),
        scales={k: scales[k] for k in needs if k in scales},
        cohort=read(WORK / "cohort.json")["sha256"],
        seed=seed,
    )
    if needs.intersection(pkg["gates"]):
        bundle["gates"] = {k: v for k, v in pkg["gates"].items() if k in needs}
        bundle["gate_scale"] = pkg["gate_scale"]
        needs.update(("lex", "style"))
    bundle["linear"] = {k: h for k, h in pkg["linear"].items() if k in needs}
    kinds = {kind for h in bundle["linear"].values() for kind, _ in h["terms"]}
    bundle["idf"] = {k: pkg["idf"][k] for k in kinds}
    if "style" in needs:
        bundle["style"] = pkg["style"]
    if any(k.startswith("cnn") for k in needs):
        bundle["neural"] = torch.load(WORK / f"reader-{seed}.pt", weights_only=True, map_location="cpu")
    joblib.dump(bundle, path, compress=5)


def raw_verification(path, rows, values, cut):
    from tools.paradiseloop_crossed_study import frozen_cleaner, CONTACT

    frozen_rows = read(ROOT / "docs/evidence/paradiseloop-v1.4.0-round3-crossed.json")[
        "locked_new_evaluation"
    ]
    from tools.paradiseloop_recall_data import unpack

    locked = unpack(ROUND3 / frozen_rows["file"])
    parser = frozen_cleaner().parse_llm_batch_output
    raw = {}
    for job in {r["job"] for r in locked}:
        for folder in ("receipts", "followup-receipts", "qwen-api-receipts"):
            receipt = ROUND3 / folder / (job + ".json")
            if not receipt.exists():
                continue
            d = read(receipt)
            if d["status"] != "ok":
                continue
            parsed, _ = parser(
                d["text"],
                valid_keys=[1],
                quotas={1: 7},
                min_len=4,
                max_len=320,
                contact_re=CONTACT,
                allow_split_salvage=False,
                finish_reason=d.get("finish_reason"),
            )
            for _, _, text in parsed:
                raw[sha(text.encode())] = text
    strings = [raw[r["text_sha"]] for r in locked]
    idx = [i for i, r in enumerate(rows) if r["role"] == "crossed200"]
    assert [rows[i]["text"] for i in idx] == [normalize(s)[:128] for s in strings]
    engine = arch.SourceDetector(path, "cpu")
    scored = engine.predict(strings)
    err = float(np.max(np.abs(np.array([r["score"] for r in scored]) - values[idx])))
    flips = sum(r["alert"] != bool(z >= cut) for r, z in zip(scored, values[idx]))
    assert err < 1e-4 and flips == 0, (err, flips)
    sentinels = ["", " ", "好", "🙂", "前缀" + "甲" * 130 + "尾部", strings[0], strings[-1]]
    together = engine.predict(sentinels)
    single = [engine.predict([s])[0] for s in sentinels]
    max_batch_delta = max(abs(a["score"] - b["score"]) for a, b in zip(together, single))
    assert max_batch_delta < 1e-4 and all(a["alert"] == b["alert"] for a, b in zip(together, single))
    assert not together[0]["alert"] and not together[1]["alert"]
    return dict(
        raw_generation_receipts=len(scored),
        maximum_score_delta=err,
        action_flips=flips,
        batch_sentinel_max_delta=max_batch_delta,
    )


def benchmark(paths, rows):
    chosen = [r["text"] for r in rows if r["role"] in ("fresh_positive", "test_negative")]
    rng = np.random.default_rng(144091)
    samples = [chosen[i] for i in rng.choice(len(chosen), 144, replace=False)]
    engines = {k: arch.SourceDetector(p) for k, p in paths.items()}
    for e in engines.values():
        e.predict(samples[:12])
    times = {k: [] for k in paths}
    for j, t in enumerate(samples):
        keys = list(paths) if j % 2 else list(reversed(paths))
        for k in keys:
            begin = perf_counter()
            engines[k].predict([t])
            times[k].append((perf_counter() - begin) * 1000)
    return {
        k: dict(
            n=len(v),
            p50_ms=float(np.median(v)),
            p95_ms=float(np.quantile(v, 0.95)),
            bundle_bytes=paths[k].stat().st_size,
        )
        for k, v in times.items()
    }


def evaluate(device, out):
    selection = read(WORK / "selection.json")
    winner = selection["winner"]
    seed = selection["shipping_seed"]
    roles = {"calibration", *(role for pair in EVALUATIONS.values() for role in pair)}
    rows = cohort(roles)
    texts = [r["text"] for r in rows]
    role = np.array([r["role"] for r in rows])
    fam = np.array([r["family"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    y = np.array([r["y"] for r in rows])
    cal = role == "calibration"
    lengths = np.array(list(map(len, texts)))
    pkg = sparse_package()
    scales = selection["seeds"][str(seed)]["scales"]
    needed = set().union(*arch.BRANCHES.values())
    parts = arch.margin_parts(pkg, texts, {k for k in needed if not k.startswith("cnn")})
    vectors = {}
    repeat = {}
    for s in SEEDS:
        exits = arch.neural_scores(
            torch.load(WORK / f"reader-{s}.pt", map_location="cpu", weights_only=True), texts, device
        )
        parts.update({f"cnn{i}": exits[:, i] for i in range(3)})
        sc = selection["seeds"][str(s)]["scales"]
        if s == seed:
            vectors = {name: arch.combine(name, parts, sc) for name in arch.BRANCHES}
        v = arch.combine(winner, parts, sc)
        repeat[str(s)] = {
            k: metrics(y[mask], v[mask], quantile(v[cal]))
            for k, p in EVALUATIONS.items()
            if (mask := np.isin(role, p)).any()
        }
    previous = joblib.load(ROUND3 / "fitted.joblib")
    vectors["round3_source"] = previous_scores(previous["models"]["source"], texts)
    cuts = {k: quantile(v[cal]) for k, v in vectors.items()}
    assert abs(cuts["round3_source"] - previous["cuts"]["source"]) < 1e-7
    operating = {
        k: dict(n=int(cal.sum()), alerts=int((v[cal] >= cuts[k]).sum()), threshold=cuts[k])
        for k, v in vectors.items()
    }
    results = {}
    for key, (pos, neg) in EVALUATIONS.items():
        mask = np.isin(role, (pos, neg))
        yy = y[mask]
        g = groups[mask]
        table = {k: metrics(yy, v[mask], cuts[k]) for k, v in vectors.items()}
        b = vectors["lexical"][mask] >= cuts["lexical"]
        p = vectors[winner][mask] >= cuts[winner]
        fpc = table["lexical"]["fp"]
        per = {}
        for label in sorted(set(fam[mask & (y == 1)])):
            m = mask & (fam == label)
            per[label] = dict(
                n=int(m.sum()),
                **{
                    k: int((vectors[k][m] >= cuts[k]).sum())
                    for k in dict.fromkeys(("round3_source", "lexical", winner))
                },
            )
        cutslice = {}
        for desc, m in (
            ("up_to_16", mask & (lengths <= 16)),
            ("17_to_32", mask & (lengths > 16) & (lengths <= 32)),
            ("33_to_64", mask & (lengths > 32) & (lengths <= 64)),
            ("over_64", mask & (lengths > 64)),
        ):
            if len(np.unique(y[m])) == 2:
                cutslice[desc] = {
                    k: metrics(y[m], vectors[k][m], cuts[k]) for k in dict.fromkeys(("lexical", winner))
                }
        actions = dict(
            rescued_fn=int((~b & p & (yy == 1)).sum()),
            lost_tp=int((b & ~p & (yy == 1)).sum()),
            removed_fp=int((b & ~p & (yy == 0)).sum()),
            new_fp=int((~b & p & (yy == 0)).sum()),
        )
        results[key] = dict(
            metrics=table,
            per_family=per,
            length=cutslice,
            actions_vs_same_data_lexical=actions,
            paired_delta_ci=paired_interval(yy, g, b, p),
            retrospective_at_lexical_fp={
                k: equal_fp(yy, vectors[k][mask], fpc) for k in dict.fromkeys(("lexical", winner))
            },
        )
    ship(winner, seed, pkg, scales, cuts[winner], DEFAULT_BUNDLE)
    comparison = WORK / "same-data-lexical.joblib"
    ship("lexical", seed, pkg, scales, cuts["lexical"], comparison)
    qa = raw_verification(DEFAULT_BUNDLE, rows, vectors[winner], cuts[winner])
    cpu = benchmark({"selected": DEFAULT_BUNDLE, "lexical": comparison}, rows)
    report = dict(
        snapshot=SNAP_SHA,
        cohort=read(WORK / "cohort.json"),
        selection=selection,
        operating_points=operating,
        evaluations=results,
        seed_repeat=repeat,
        raw_text_replay=qa,
        cpu_batch1=cpu,
        candidate=dict(
            name=winner,
            file=DEFAULT_BUNDLE.name,
            sha256=hashlib.sha256(DEFAULT_BUNDLE.read_bytes()).hexdigest(),
        ),
        seeds=list(SEEDS),
        neural=dict(
            width=arch.WIDTH,
            character_buckets=arch.VOCAB,
            limit=arch.LIMIT,
            epochs=6,
            batch=192,
            parameters=sum(p.numel() for p in arch.CharacterReader().parameters()),
            device=torch.cuda.get_device_name() if device == "cuda" else "CPU",
        ),
    )
    write_json(out, report)
    print(
        winner,
        {
            k: (v["metrics"]["lexical"]["recall"], v["metrics"][winner]["recall"], v["metrics"][winner]["fp"])
            for k, v in results.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument(
        "--out", type=Path, default=ROOT / "docs/evidence/paradiseloop-v1.4.0-recall-architecture.json"
    )
    ev.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    sc = sub.add_parser("score")
    sc.add_argument("--bundle", type=Path)
    sc.add_argument("--backend", choices=("auto", "cpp", "python"), default="auto")
    sc.add_argument("--profile", choices=("standard", "recall", "weighted-recall"), default="standard")
    sc.add_argument(
        "--actions-only",
        action="store_true",
        help="Return decisions, skipping the sequence reader when the decision is already determined",
    )
    sc.add_argument("--text", action="append", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if a.action == "evaluate":
            evaluate(a.device, a.out)
        else:
            from tools.native_paradiseloop.training_io import verified_runtime, score_texts

            if a.profile == "weighted-recall":
                a.bundle = a.bundle or weighted_recall_bundle(a.backend)
                a.profile = "recall"
            native = verified_runtime(ROOT, "source", a.backend, a.bundle)
            if native:
                exe, model, _ = native
                work = ROOT / "scratch/paradiseloop-native"
                work.mkdir(parents=True, exist_ok=True)
                scores, routes, visible = score_texts(
                    exe, "source", model, a.text, a.actions_only, work, trace=True, profile=a.profile
                )
                if a.actions_only:
                    output = [
                        dict(alert=bool(z), route="sequence" if r else "early_exit")
                        for z, r in zip(scores[:, 0], routes[:, 0])
                    ]
                else:
                    output = [
                        dict(
                            score=float(z),
                            threshold=0.0,
                            alert=bool(v and z >= 0),
                            route="sequence_agreement" if r else "incumbent",
                        )
                        for z, r, v in zip(scores[:, 0], routes[:, 0], visible)
                    ]
            else:
                path = a.bundle or default_source_bundle(a.profile)
                detector = arch.SourceDetector(path)
                output = detector.predict_actions(a.text) if a.actions_only else detector.predict(a.text)
            print(json.dumps(output, ensure_ascii=False))
