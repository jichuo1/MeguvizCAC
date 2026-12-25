"""Benchmark native sequence table fitting with the original folds, readers and frozen exits."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac import paradiseloop_sequence as seq
from meguviz_cac.paradiseloop_recall import SourceDetector, visible_source_text
from tools.native_paradiseloop.sequence_io import fit_native, read_model, write_texts
from tools.paradiseloop_precision_train import data, fit_language
from tools.paradiseloop_precision_holdout import WORK as HOLDOUT
from tools.paradiseloop_recall_data import WORK as COHORT, SNAP, SNAP_SHA, unpack
from tools.paradiseloop_recall_eval import default_source_bundle
from tools.paradiseloop_recheck import open_db, write_json

WORK = ROOT / "scratch/paradiseloop-native"
REPORT = ROOT / "docs/evidence/paradiseloop-v1.4.0-native-sequence.json"


def model_hash(model):
    h = hashlib.sha256()
    codes = [ord(c) for c, _ in sorted(model["vocabulary"].items(), key=lambda x: x[1])]
    parts = [np.asarray(codes, dtype="<u4"), model["unigrams"]]
    for table in model["tables"]:
        parts.extend(table[k] for k in ("keys", "counts", "contexts", "den"))
    for part in parts:
        h.update(str((part.shape, part.dtype.str)).encode())
        h.update(part.tobytes())
    return h.hexdigest()


def checked_export(path, digest_key):
    stem = path.name.removesuffix(".jsonl.gz")
    doc = json.loads(path.with_name(stem + ".json").read_text(encoding="utf8"))
    with gzip.open(path, "rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == doc[digest_key]
    return doc


def replay(readers):
    case_path = HOLDOUT / "calibrated-evaluation.jsonl.gz"
    meta = checked_export(case_path, "digest")
    assert meta["snapshot"] == SNAP_SHA
    cases = unpack(case_path)
    keys = [r["text_sha"] for r in cases]
    raw = {}
    with open_db(SNAP / "master.sqlite3") as db:
        for off in range(0, len(keys), 400):
            group = keys[off : off + 400]
            bind = ",".join("?" for _ in group)
            raw.update(
                db.execute(
                    f"SELECT text_sha,text FROM samples WHERE split='train' "
                    f"AND is_eval_frozen=0 AND text_sha IN ({bind})",
                    group,
                )
            )
    texts = [raw[k] for k in keys]
    assert [visible_source_text(t) for t in texts] == [r["text"] for r in cases]
    roles = np.asarray([r["role"] for r in cases])
    profiles = {}
    for key in ("standard", "recall"):
        original = SourceDetector(default_source_bundle(key))
        baseline = original.predict(texts)
        original.package.update({k: v for k, v in readers.items() if k in original.package})
        actual = original.predict(texts)
        old = np.array([r["alert"] for r in baseline])
        new = np.array([r["alert"] for r in actual])
        fast = np.array([r["alert"] for r in original.predict_actions(texts)])
        drift = float(
            np.max(np.abs(np.array([r["score"] for r in baseline]) - [r["score"] for r in actual]))
        )
        assert np.array_equal(old, new) and np.array_equal(new, fast) and drift < 1e-9
        counts = {role: int(new[roles == role].sum()) for role in meta["counts"]}
        total = meta["counts"]
        profiles[key] = dict(
            alerts=counts,
            action_flips=int(np.count_nonzero(old != new)),
            max_score_drift=drift,
            recall=counts["generated"] / total["generated"],
            current_accuracy=(counts["generated"] + total["current"] - counts["current"])
            / (total["generated"] + total["current"]),
        )
    return dict(panel_sha256=meta["digest"], cases=meta["counts"], profiles=profiles)


def run(exe, repeats, reverse_order):
    WORK.mkdir(parents=True, exist_ok=True)
    meta = checked_export(COHORT / "cohort.jsonl.gz", "sha256")
    assert meta["snapshot"] == SNAP_SHA
    texts, labels, folds = data()
    edge = ["", "\0", "\t\n", "𠀀🚀哈", "abab", "abab", "abab", "abab", "abc", "bcd"] + [
        chr(0x3000 + i) for i in range(seq.VOCAB + 7)
    ]
    binary = np.arange(len(edge)) % 2
    assert model_hash(fit_native(exe, WORK, edge, binary)) == model_hash(seq.train_sequence(edge, binary))
    samples, fold_hashes, last = [], {}, {}
    for r in range(repeats):
        pair = {}
        cpp_first = bool(r % 2) != reverse_order
        for name in ("cpp", "python") if cpp_first else ("python", "cpp"):
            stages, models = [], []

            def fit(text, y):
                start = perf_counter()
                model = fit_native(exe, WORK, text, y) if name == "cpp" else seq.train_sequence(text, y)
                stages.append(perf_counter() - start)
                models.append(model)
                return model

            start = perf_counter()
            last[name] = fit_language(texts, labels, folds, fit_sequence=fit)
            pair[name] = dict(
                total_reader_seconds=perf_counter() - start,
                table_fit_seconds=sum(stages),
                fold_and_full_table_fit_seconds=stages,
            )
            hashes = [model_hash(m) for m in models]
            if fold_hashes:
                assert hashes == fold_hashes["sha256"]
            else:
                fold_hashes = dict(
                    sha256=hashes,
                    vocabulary=[len(m["vocabulary"]) for m in models],
                    kept_per_order=[[len(t["keys"]) for t in m["tables"]] for m in models],
                )
        samples.append(pair)
    # Direct, interpreter-free fit on the same reusable input, including process startup and model write.
    pack, artifact = WORK / "source-training.bin", WORK / "source-tables.bin"
    write_texts(pack, texts, labels)
    solo = []
    for _ in range(repeats):
        start = perf_counter()
        subprocess.run([str(exe), str(pack), str(artifact)], check=True)
        solo.append(perf_counter() - start)
    assert model_hash(read_model(artifact)) == fold_hashes["sha256"][-1]
    compact = WORK / "sequence-cpp.joblib"
    joblib.dump(last["cpp"], compact, compress=5)
    parity = replay(joblib.load(compact))
    median = {
        k: {
            metric: float(np.median([p[k][metric] for p in samples]))
            for metric in ("total_reader_seconds", "table_fit_seconds")
        }
        for k in ("python", "cpp")
    }
    report = dict(
        training_rows=len(texts),
        positives=int(labels.sum()),
        fold_held_rows=np.bincount(folds).tolist(),
        snapshot_sha256=SNAP_SHA,
        cohort_sha256=meta["sha256"],
        native_binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        standalone_model_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        standalone_model_bytes=artifact.stat().st_size,
        code_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                ROOT / "tools/native_paradiseloop/sequence.cpp",
                ROOT / "tools/native_paradiseloop/sequence_io.py",
                ROOT / "tools/paradiseloop_precision_train.py",
            )
        },
        repeats=repeats,
        comparison_order_reversed=reverse_order,
        reader_thread_limit=2,
        oof_tables=fold_hashes,
        standalone_full_fit_seconds=solo,
        median=median,
        timing=samples,
        original_raw_replay=parity,
    )
    write_json(REPORT, report)
    print("median seconds", median, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=WORK / "build/Release/pl_sequence.exe")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--reverse-order", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    with threadpool_limits(limits=2):
        run(args.exe.resolve(), args.repeats, args.reverse_order)
