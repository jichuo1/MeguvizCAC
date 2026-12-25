"""Prepare frozen inputs, train native 1.4.0 models and export compatible host bundles."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.native_paradiseloop.training_io import (
    find_trainer,
    read_artifact,
    score_joint_texts,
    score_texts,
    write_pack,
)
from tools.paradiseloop_recall_data import SNAP, SNAP_SHA, WORK as COHORT
from tools.paradiseloop_recheck import write_json

WORK = ROOT / "scratch/paradiseloop-native/full"
DEFAULT_EXPORT = ROOT / "artifacts/v1.4.0-native"
TASKS = ("sequence", "source", "promo")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def promo_cohort():
    from tools import paradiseloop_recheck as base
    from tools.paradiseloop_coverage import load_full
    from tools.paradiseloop_precision_promo import make_panel

    with patch.object(base, "ROOT", SNAP):
        text, y, groups, sets, _ = load_full(SNAP / "master.sqlite3")
    panel = make_panel(text, groups, sets)
    n = len(text)
    sets["new_panel"] = np.arange(n, n + len(panel))
    return (
        text + [r[1] for r in panel],
        np.r_[y[:, 1], [r[2] for r in panel]],
        np.r_[groups, [r[3] for r in panel]],
        sets,
    )


def source_rows(task):
    from tools.paradiseloop_precision_train import data
    from tools.paradiseloop_recall_train import cohort

    texts, y, folds = data()
    if task == "source":
        extra = cohort({"scale_negative", "calibration"})
        texts += [r["text"] for r in extra]
        y = np.r_[y, [r["y"] for r in extra]]
        folds = np.r_[folds, [3 if r["role"] == "scale_negative" else 4 for r in extra]]
    return texts, y, folds


def prepare(task, path):
    from tools.paradiseloop_native_sequence import checked_export
    from tools.paradiseloop_recheck import hnum

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "rows"
        if task == "promo":
            if digest(SNAP / "master.sqlite3") != SNAP_SHA:
                raise ValueError("promotion training snapshot digest mismatch")
            # Only training examples and the original independent negative calibration half are serialized.
            from tools.paradiseloop_pilot import load_data

            _, labels, _, groups, _, sets, _, texts, _ = load_data(
                SNAP / "master.sqlite3", 3826, full_text=True
            )
            y = labels[:, 1]
            fit = sets["train"]
            cal = [i for i in sets["select"] if y[i] == 0 and hnum("r4-promo-develop|" + groups[i]) % 2]
            ids = np.r_[fit, np.asarray(cal, dtype=int)]
            group_ids = {g: i for i, g in enumerate(sorted(set(groups[ids])))}
            write_pack(
                staged,
                [texts[i] for i in ids],
                np.maximum(y[ids], 0),
                np.r_[(y[fit] < 0).astype(int), np.full(len(cal), 4)],
                groups=[group_ids[groups[i]] for i in ids],
            )
            counts = dict(idf=len(fit), fit=int((y[fit] >= 0).sum()), calibration=len(cal))
            cohort_digest = None
        else:
            meta = checked_export(COHORT / "cohort.jsonl.gz", "sha256")
            if meta["snapshot"] != SNAP_SHA:
                raise ValueError("source training snapshot digest mismatch")
            texts, y, folds = source_rows(task)
            write_pack(staged, texts, y, folds, with_style=(task == "source"))
            counts = dict(
                fit=int((folds < 3).sum()),
                scale=int((folds == 3).sum()),
                calibration=int((folds == 4).sum()),
            )
            cohort_digest = meta["sha256"]
        staged.replace(path)
    doc = dict(
        schema=1,
        task=task,
        input_sha256=digest(path),
        snapshot=SNAP_SHA,
        cohort=cohort_digest,
        counts=counts,
    )
    write_json(path.with_suffix(path.suffix + ".json"), doc)
    return doc


def save_bundle(directory, stem, package):
    # Content-addressed files allow paired-profile exports to be published by a single manifest replacement.
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp) / "model.joblib"
        joblib.dump(package, staged, compress=5)
        h = digest(staged)
        path = directory / (stem + "-" + h[:16] + ".joblib")
        if not path.exists() or digest(path) != h:
            staged.replace(path)
    return dict(file=path.name, sha256=h)


def export(task, model, directory, receipt):
    directory.mkdir(parents=True, exist_ok=True)
    package = read_artifact(model, receipt.get("cohort") if receipt else None)
    if task == "sequence":
        items = {"reader": package}
    elif task == "source":
        items = {k: package[k] for k in ("standard", "recall")}
    else:
        items = {k: package[k] for k in ("point", "rank")}
    bundles = {k: save_bundle(directory, task + "-" + k, p) for k, p in items.items()}
    model_digest = digest(model)
    native_file = directory / (task + "-" + model_digest[:16] + ".bin")
    if not native_file.is_file() or digest(native_file) != model_digest:
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            staged = Path(temp) / "model.bin"
            shutil.copyfile(model, staged)
            if digest(staged) != model_digest:
                raise ValueError("native artifact changed during export")
            staged.replace(native_file)
    manifest = dict(
        format=1,
        task=task,
        input=receipt,
        native_model_sha256=model_digest,
        native_file=native_file.name,
        bundles=bundles,
    )
    write_json(directory / (task + "-manifest.json"), manifest)
    return manifest


def manifest_model(directory, task):
    doc = json.loads((directory / (task + "-manifest.json")).read_text(encoding="utf8"))
    model = directory / doc["native_file"]
    if model.parent.resolve() != directory.resolve() or digest(model) != doc["native_model_sha256"]:
        raise ValueError("native scoring artifact digest mismatch")
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "fit", "train", "export", "score"))
    p.add_argument("task", choices=(*TASKS, "joint"))
    p.add_argument(
        "--input", type=Path, help="existing frozen pack for fit/export, destination for prepare/train"
    )
    p.add_argument("--model", type=Path)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_EXPORT)
    p.add_argument("--trainer", type=Path)
    p.add_argument("--text", action="append", help="raw text for native scoring")
    p.add_argument("--actions-only", action="store_true")
    p.add_argument("--threads", type=int, choices=range(1, 5), default=2, help="source OOF training workers")
    a = p.parse_args()
    if a.task == "joint":
        if a.action != "score" or not a.text or a.model:
            p.error("joint scoring needs score joint --text and a directory with both model manifests")
        exe = find_trainer(ROOT, a.trainer)
        if not exe:
            p.error("build pl_train or specify --trainer")
        WORK.mkdir(parents=True, exist_ok=True)
        source, promo = (manifest_model(a.output_dir, task) for task in ("source", "promo"))
        s, pvals = score_joint_texts(exe, source, promo, a.text, a.actions_only, WORK)
        pnames = ("point", "point_tight", "rank", "rank_tight") if a.actions_only else ("point", "rank")
        print(
            json.dumps(
                [
                    dict(source=dict(zip(("standard", "recall"), sv)), promo=dict(zip(pnames, pv)))
                    for sv, pv in zip(s.tolist(), pvals.tolist())
                ],
                ensure_ascii=False,
            )
        )
        return
    pack = (a.input or WORK / (a.task + ".train")).resolve()
    model = (a.model or WORK / (a.task + ".model")).resolve()
    if a.action == "score":
        if not a.text or a.task == "sequence":
            p.error("score requires source or promo and at least one --text")
        if not a.model:
            model = manifest_model(a.output_dir, a.task)
        exe = find_trainer(ROOT, a.trainer)
        if not exe:
            p.error("build the pl_train target or specify --trainer")
        WORK.mkdir(parents=True, exist_ok=True)
        values = score_texts(exe, a.task, model, a.text, a.actions_only, WORK)
        names = (
            ("standard", "recall")
            if a.task == "source"
            else (("point", "point_tight", "rank", "rank_tight") if a.actions_only else ("point", "rank"))
        )
        print(json.dumps([dict(zip(names, row)) for row in values.tolist()], ensure_ascii=False))
        return
    if pack == model:
        p.error("input and model paths must differ")
    sidecar = pack.with_suffix(pack.suffix + ".json")
    model_receipt = model.with_suffix(model.suffix + ".json")
    if a.action == "export" and not model_receipt.is_file():
        # A standalone C++ model can be converted without its training rows. Do not invent provenance.
        print(json.dumps(export(a.task, model, a.output_dir, None), ensure_ascii=False))
        return
    if a.action == "prepare" or (a.action == "train" and not pack.exists()):
        receipt = prepare(a.task, pack)
    else:
        receipt = json.loads(sidecar.read_text(encoding="utf8"))
        if (
            receipt["schema"] != 1
            or receipt["snapshot"] != SNAP_SHA
            or receipt["task"] != a.task
            or receipt["input_sha256"] != digest(pack)
        ):
            raise ValueError("frozen training pack mismatch")
    if a.action == "prepare":
        print(json.dumps(receipt))
        return
    if a.action in ("fit", "train"):
        exe = find_trainer(ROOT, a.trainer)
        if not exe:
            p.error("build the pl_train target or specify --trainer")
        model.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=model.parent) as temp:
            pinned, staged = (Path(temp) / s for s in ("input.bin", "model.bin"))
            shutil.copyfile(pack, pinned)
            if digest(pinned) != receipt["input_sha256"]:
                raise ValueError("training pack changed during fit")
            workers = ["--threads", str(a.threads)] if a.task != "promo" else []
            subprocess.run([str(exe), a.task, str(pinned), str(staged), *workers], check=True)
            trained = dict(task=a.task, input_sha256=receipt["input_sha256"], model_sha256=digest(staged))
            manifest = export(a.task, staged, a.output_dir, receipt)
            staged.replace(model)
            write_json(model.with_suffix(model.suffix + ".json"), trained)
        print(json.dumps(manifest, ensure_ascii=False))
        return
    trained = json.loads(model.with_suffix(model.suffix + ".json").read_text(encoding="utf8"))
    if trained != dict(task=a.task, input_sha256=receipt["input_sha256"], model_sha256=digest(model)):
        raise ValueError("model does not match its training receipt")
    print(json.dumps(export(a.task, model, a.output_dir, receipt), ensure_ascii=False))


if __name__ == "__main__":
    main()
