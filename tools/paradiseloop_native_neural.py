"""Paired native/Python training of the original opposed-feedback neural pilot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import paradiseloop_pilot as pilot
from tools.paradiseloop_recall_data import SNAP, SNAP_SHA
from tools.paradiseloop_recheck import write_json

WORK = ROOT / "scratch/paradiseloop-native"
EVIDENCE = ROOT / "docs/evidence/paradiseloop-v1.4.0-native-neural.json"
EPOCHS, BATCH = 4, 128


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seed_files(seeds):
    return {
        name: digest(WORK / name) for seed in seeds for name in (f"pilot-{seed}.pt", f"initial-{seed}.pt")
    }


def prepare(seeds):
    WORK.mkdir(parents=True, exist_ok=True)
    snapshot = SNAP / "master.sqlite3"
    if digest(snapshot) != SNAP_SHA:
        raise ValueError("training snapshot digest mismatch")
    ids, labels, priorities, _, _, sets, info, _, _ = pilot.load_data(snapshot, 3826)
    previous = json.loads(
        (ROOT / "docs/evidence/paradiseloop-v1.4.0-pilot.json").read_text(encoding="utf8")
    )
    if info["split_sha256"] != previous["data"]["split_sha256"]:
        raise ValueError("pilot split differs from the recorded run")
    base = {
        k: torch.from_numpy(v)
        for k, v in dict(
            ids=ids,
            labels=labels,
            priorities=priorities,
            train=sets["train"],
            evaluation=np.r_[sets["select"], sets["test"]],
        ).items()
    }
    base.update(
        batch=torch.tensor(BATCH), version=torch.tensor(1), select_rows=torch.tensor(len(sets["select"]))
    )
    for seed in seeds:
        rng = np.random.default_rng(seed + 1400)
        orders = np.stack([rng.permutation(sets["train"]) for _ in range(EPOCHS)])
        torch.save(
            dict(**base, seed=torch.tensor(seed), orders=torch.from_numpy(orders)),
            WORK / f"pilot-{seed}.pt",
        )
        torch.manual_seed(seed)
        initial = pilot.ParadisePilot(True, True)
        torch.save({k: p.detach() for k, p in initial.named_parameters()}, WORK / f"initial-{seed}.pt")
    manifest = WORK / "pilot-data.json"
    previous = json.loads(manifest.read_text(encoding="utf8")) if manifest.exists() else {}
    files = (
        previous.get("seed_files", {}).copy()
        if previous.get("split_sha256") == info["split_sha256"]
        and previous.get("snapshot_sha256") == SNAP_SHA
        else {}
    )
    files.update(seed_files(seeds))
    write_json(manifest, dict(snapshot_sha256=SNAP_SHA, seed_files=files, **info))


def python_train(seed, device, one_step, dest, fused, arm="opposed_feedback"):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pack = torch.load(WORK / f"pilot-{seed}.pt", weights_only=True)
    model = pilot.ParadisePilot(*pilot.ARMS[arm])
    state = dict(model.state_dict())
    state.update(torch.load(WORK / f"initial-{seed}.pt", weights_only=True))
    model.load_state_dict(state)
    model.to(device)
    ids, y, pri = (
        pack["ids"].to(device, torch.long),
        pack["labels"].to(device),
        pack["priorities"].to(device),
    )
    ix = pack["evaluation"].to(device)
    train = pack["train"].numpy()
    first_ix = pack["orders"][0, :BATCH].to(device)
    fit_y = y[train]
    weight = ((fit_y == 0).sum(0) / (fit_y == 1).sum(0).clamp_min(1)).sqrt().clamp(1, 10)
    with torch.no_grad():
        before = model(ids[ix[:32]], "top2", pri[ix[:32]])[1].cpu()
    # Capture the first actual training forward without a second untimed forward.
    first = []

    def record_first(module, inputs, output):
        first.extend(z.detach() for z in output[:2])
        handle.remove()

    handle = model.register_forward_hook(record_first)
    first_update = []

    def mark_second(module, inputs):
        if first:
            if device == "cuda":
                torch.cuda.synchronize()
            first_update.append(perf_counter() - start)
            clock_hook.remove()

    clock_hook = model.register_forward_pre_hook(mark_second)
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    if one_step:
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01, fused=fused or None)
        coarse, decision, _ = model(ids[first_ix], "dense", pri[first_ix])
        target = y[first_ix]
        loss = pilot.bce(decision, target, weight) + 0.35 * pilot.bce(coarse, target, weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        steps = 1
    else:
        steps = pilot.train_model(model, ids, y, pri, train, seed, EPOCHS, BATCH, fused=fused or None)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = perf_counter() - start
    clock_hook.remove()
    first_loss = pilot.bce(first[1], y[first_ix], weight) + 0.35 * pilot.bce(first[0], y[first_ix], weight)
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), dest / "checkpoint.pt")
    restored = pilot.ParadisePilot(*pilot.ARMS[arm]).to(device)
    restored.load_state_dict(torch.load(dest / "checkpoint.pt", map_location=device, weights_only=True))
    with torch.no_grad():
        scores = torch.cat([model(ids[j], "top2", pri[j])[1].cpu() for j in ix.split(192)])
        replay = torch.cat([restored(ids[j], "top2", pri[j])[1].cpu() for j in ix.split(192)])
    assert torch.equal(scores, replay)
    torch.save(
        dict(
            before=before,
            scores=scores,
            first_loss=first_loss.cpu(),
            steps=torch.tensor(steps),
            first_update_seconds=torch.tensor(
                first_update[0] if first_update else seconds, dtype=torch.float64
            ),
            train_seconds=torch.tensor(seconds, dtype=torch.float64),
        ),
        dest / "result.pt",
    )


def native_env():
    env = dict(os.environ)
    if os.name == "nt":
        env["PATH"] = str(Path(torch.__file__).parent / "lib") + os.pathsep + env["PATH"]
    return env


def load_result(path):
    from torch.jit._pickle import restore_type_tag

    with torch.serialization.safe_globals([restore_type_tag]):
        return torch.load(path, weights_only=True)


def pair(exe, seed, device, one_step, native_first, fused=False):
    tag = f"{device}-{seed}-{'step1' if one_step else 'full'}" + ("-fused" if fused else "")
    commands = {
        "python": [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            __file__,
            "python-train",
            "--seeds",
            str(seed),
            "--device",
            device,
            "--dest",
            str(WORK / (tag + "-python")),
        ]
        + (["--one-step"] if one_step else []),
        "cpp": [
            str(exe),
            str(WORK / f"pilot-{seed}.pt"),
            str(WORK / (tag + "-cpp")),
            device,
            str(WORK / f"initial-{seed}.pt"),
        ]
        + (["1"] if one_step else []),
    }
    timings = {}
    for name in ("cpp", "python") if native_first else ("python", "cpp"):
        start = perf_counter()
        subprocess.run(commands[name] + (["--fused"] if fused else []), check=True, env=native_env())
        timings[name] = perf_counter() - start
    # Native result contains a typed tensor dictionary written by torch::pickle_save.
    ref, native = [load_result(WORK / (tag + "-" + k) / "result.pt") for k in ("python", "cpp")]
    pack = torch.load(WORK / f"pilot-{seed}.pt", weights_only=True)
    labels = pack["labels"][pack["evaluation"]].numpy()
    split = int(pack["select_rows"])
    r, n = ref["scores"].numpy(), native["scores"].numpy()
    assert (
        int(ref["steps"])
        == int(native["steps"])
        == (1 if one_step else EPOCHS * int(np.ceil(pack["train"].numel() / BATCH)))
    )
    assert r.shape == n.shape == labels.shape and np.isfinite(r).all() and np.isfinite(n).all()
    result = dict(
        seed=seed,
        device=device,
        optimizer="fused" if fused else "default",
        steps=int(native["steps"]),
        process_order=list(timings),
        max_initial_logit_error=float((ref["before"] - native["before"]).abs().max()),
        first_loss_abs_error=abs(float(ref["first_loss"]) - float(native["first_loss"])),
        max_final_logit_error=float(np.max(np.abs(r - n))),
        mean_final_logit_error=float(np.mean(np.abs(r - n))),
        seconds={k: float(v["train_seconds"]) for k, v in (("python", ref), ("cpp", native))},
        first_update_seconds={
            k: float(v["first_update_seconds"]) for k, v in (("python", ref), ("cpp", native))
        },
        remaining_updates_seconds={
            k: float(v["train_seconds"] - v["first_update_seconds"])
            for k, v in (("python", ref), ("cpp", native))
            if not one_step
        },
        process_wall_seconds=timings,
        checkpoint_reload_identical_rows=len(n),
        axes={},
    )
    assert result["max_initial_logit_error"] < 1e-5 and result["first_loss_abs_error"] < 1e-5
    if one_step:
        assert result["max_final_logit_error"] < 1e-4
    for j, axis in enumerate(pilot.AXES):
        valid = labels[split:, j] >= 0
        target = labels[split:, j][valid] > 0
        on_select = labels[:split, j]
        use = on_select >= 0
        cut = pilot.selection_threshold(on_select[use], r[:split, j][use])
        negative99 = float(np.quantile(r[:split, j][on_select == 0], 0.99, method="higher"))
        stats = dict(n=len(target), positive=int(target.sum()), ap={}, at_python_select_negative_p99={})
        for name, score in (("python", r), ("cpp", n)):
            margin = score[split:, j][valid]
            stats["ap"][name] = float(average_precision_score(target, margin))
            for key, t in (("at_python_select_negative_p99", negative99), ("at_python_select_p95", cut)):
                if t is not None:
                    pred = margin >= t
                    stats.setdefault(key, {})[name] = dict(
                        tp=int((pred & target).sum()), fp=int((pred & ~target).sum())
                    )
        stats.update(python_select_negative_p99=negative99, python_select_p95=cut)
        stats["action_flips_at_p99"] = int(
            np.count_nonzero((r[split:, j][valid] >= negative99) != (n[split:, j][valid] >= negative99))
        )
        result["axes"][axis] = stats
    return result


def benchmark(exe, seeds, device, reverse_order):
    data = json.loads((WORK / "pilot-data.json").read_text(encoding="utf8"))
    files = seed_files(seeds)
    if any(data.get("seed_files", {}).get(k) != v for k, v in files.items()):
        raise ValueError("pilot data or initial weights differ from prepare; regenerate the selected seeds")
    smoke = pair(exe, seeds[0], "cpu", True, False)
    runs, fused_runs = [], []
    for i, seed in enumerate(seeds):
        variants = (False,) if device == "cpu" else ((False, True) if i % 2 == 0 else (True, False))
        for fused in variants[::-1] if reverse_order else variants:
            (fused_runs if fused else runs).append(
                pair(exe, seed, device, False, ((i % 2 == 0) != fused) != reverse_order, fused)
            )
    # The comparison above imports common random weights. This run exercises native initialization as well.
    seed = seeds[0]
    native_dir = WORK / f"{device}-{seed}-native-init"
    subprocess.run(
        [str(exe), str(WORK / f"pilot-{seed}.pt"), str(native_dir), device], check=True, env=native_env()
    )
    direct = load_result(native_dir / "result.pt")
    paired = load_result(WORK / f"{device}-{seed}-full-cpp/result.pt")
    assert int(direct["steps"]) == runs[0]["steps"] and torch.isfinite(direct["scores"]).all()
    report = dict(
        arm="opposed_feedback",
        eval_policy="top2",
        seed_list=seeds,
        comparison_order_reversed=reverse_order,
        dtype="float32",
        tf32=False,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        snapshot_sha256=data["snapshot_sha256"],
        split_sha256=data["split_sha256"],
        input_sha256=files,
        partitions=data["partitions"],
        epochs=EPOCHS,
        batch=BATCH,
        cpu_one_update=smoke,
        runs=runs,
        matched_fused_runs=fused_runs,
        native_initialization=dict(
            seed=seed,
            steps=int(direct["steps"]),
            max_initial_logit_difference_vs_imported=float(
                (direct["before"] - paired["before"]).abs().max()
            ),
            max_final_logit_difference_vs_imported=float((direct["scores"] - paired["scores"]).abs().max()),
            reload_rows=direct["scores"].shape[0],
        ),
        median_train_seconds={
            k: float(np.median([r["seconds"][k] for r in runs])) for k in ("python", "cpp")
        },
        median_remaining_update_seconds={
            k: float(np.median([r["remaining_updates_seconds"][k] for r in runs]))
            for k in ("python", "cpp")
        },
        source_sha256={
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "tools/native_paradiseloop/pilot.cpp",
                ROOT / "tools/paradiseloop_pilot.py",
                exe,
            )
        },
    )
    write_json(EVIDENCE, report)
    print("training seconds", report["median_train_seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "benchmark", "train", "python-train"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1401, 1402, 1403])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--exe", type=Path, default=WORK / "build/Release/pl_pilot.exe")
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--one-step", action="store_true")
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--arm", choices=tuple(pilot.ARMS), default="opposed_feedback")
    parser.add_argument(
        "--standard-adamw", action="store_true", help="use the regular optimizer in native training"
    )
    parser.add_argument(
        "--reverse-order", action="store_true", help="counterbalance frontend and optimizer order"
    )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.seeds)
    elif args.action == "benchmark":
        benchmark(args.exe.resolve(), args.seeds, args.device, args.reverse_order)
    elif args.action == "train":
        if args.dest and len(args.seeds) > 1:
            parser.error("--dest selects a single checkpoint directory and requires one seed")
        manifest = WORK / "pilot-data.json"
        info = json.loads(manifest.read_text(encoding="utf8")) if manifest.exists() else {}
        missing = [
            s
            for s in args.seeds
            if info.get("snapshot_sha256") != SNAP_SHA
            or f"pilot-{s}.pt" not in info.get("seed_files", {})
            or not (WORK / f"pilot-{s}.pt").is_file()
        ]
        if missing:
            prepare(missing)
            info = json.loads(manifest.read_text(encoding="utf8"))
        for seed in args.seeds:
            pack = WORK / f"pilot-{seed}.pt"
            if digest(pack) != info["seed_files"][pack.name]:
                raise ValueError("frozen neural pack digest mismatch")
            dest = args.dest or WORK / f"trained-{args.device}-{args.arm}-{seed}"
            cmd = [str(args.exe.resolve()), str(pack), str(dest), args.device]
            if args.one_step:
                cmd.extend(["-", "1"])
            cmd.extend(["--arm", args.arm])
            if args.device == "cuda" and not args.standard_adamw:
                cmd.append("--fused")
            subprocess.run(cmd, check=True, env=native_env())
    else:
        python_train(args.seeds[0], args.device, args.one_step, args.dest, args.fused, args.arm)
