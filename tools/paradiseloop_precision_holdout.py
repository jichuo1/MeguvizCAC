"""Reserve new texts from the existing SQLite snapshot, with training/selection groups excluded."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac.paradiseloop_recall import visible_source_text
from tools import paradiseloop_recheck as base
from tools.paradiseloop_recall_data import SNAP, WORK as PARENT, unpack, FLOW, SNAP_SHA
from tools.paradiseloop_crossed_generate import read, sha

WORK = ROOT / "scratch/paradiseloop-precision-architecture"
MODELS = {"moonshotai/Kimi-K3.1-Pro": "kimi", "qwen4-max": "qwen", "step-5-preview": "step"}


def prepare(second=False, final=False):
    WORK.mkdir(exist_ok=True)
    if not (WORK / ".gitignore").exists():
        (WORK / ".gitignore").write_text("*\n", encoding="utf8")
    stem = "calibrated-evaluation" if final else "decision-evaluation" if second else "evaluation"
    path = WORK / (stem + ".jsonl.gz")
    manifest = WORK / (stem + ".json")
    if path.exists() and manifest.exists():
        doc = read(manifest)
        if sha(gzip.decompress(path.read_bytes())) != doc["digest"]:
            raise ValueError("holdout digest mismatch")
        return doc
    old = unpack(PARENT / "cohort.jsonl.gz") + unpack(PARENT / "confirmation.jsonl.gz")
    first_panel = unpack(WORK / "evaluation.jsonl.gz") if second or final else []
    first = list(first_panel)
    if final:
        first += unpack(WORK / "decision-evaluation.jsonl.gz") + unpack(WORK / "replication.jsonl.gz")
    prior_groups = {r["group"] for r in old + first}
    excluded = {
        r["group"]
        for r in old
        if r["role"]
        in (
            "fit_positive",
            "fit_negative",
            "dev_positive",
            "dev_negative",
            "scale_negative",
            "calibration",
            "historical717",
            "old_risk_dev",
            "test_negative",
            "crossed200",
        )
    }
    used = {base.template(r["text"]) for r in old + first}
    if second and not final:
        excluded.update(r["group"] for r in first if r["role"] == "current")
    salt = "r5-final-risk" if final else "r5-second" if second else "r5"
    forms = SNAP / "scratch/paradiseloop-review-600"
    key = read(forms / "coordinator-key.json")
    review_groups = {r["group_sha"] for r in key["cases"].values()}
    with zipfile.ZipFile(forms / "paradiseloop-review-600.zip") as z:
        used.update(
            base.template(visible_source_text(json.loads(s)["text"]))
            for s in z.read("review-A.jsonl").splitlines()
        )
    rows = []

    def take(pool, role, family, flow, n, cap):
        counts = Counter()
        for _, digest, raw, group in sorted(pool):
            if counts[group] >= cap:
                continue
            t = visible_source_text(raw)
            k = base.template(t)
            if not t or k in used:
                continue
            used.add(k)
            counts[group] += 1
            rows.append(
                dict(
                    role=role,
                    family=family,
                    flow=flow,
                    group=group,
                    text=t,
                    text_sha=digest,
                    previous_eval_group=group in prior_groups,
                    y=int(role == "generated"),
                )
            )
            if sum(counts.values()) >= n:
                break

    with base.open_db(SNAP / "master.sqlite3") as db:
        pool = defaultdict(list)
        q = """select s.text_sha,s.text,s.generator_model,s.source_db,s.batch_ref from samples s
             join synth_batches b on b.batch_pk=s.batch_ref where s.split='train' and s.is_eval_frozen=0
             and s.origin_type='confirmed_synth_ai' and s.generator_model in (?,?,?) and b.terminal='ok'
             and b.prompt_sha256 is not null and coalesce(s.tier_reason,'') not in
             ('plan_b_synth_pipeline_dump_purged','plan_b_synth_stripped_too_short')"""
        for digest, raw, m, src, b in db.execute(q, tuple(MODELS)):
            if (
                b in excluded
                or src not in FLOW
                or base.reserve_source_batch(m, b)
                or sha(("s:" + m + "|" + b).encode()) in review_groups
            ):
                continue
            pool[MODELS[m], FLOW[src]].append((base.hnum(salt + "-new|" + digest), digest, raw, b))
        for (f, flow), p in sorted(pool.items()):
            take(p, "generated", f, flow, 220, 12)
        negative_plans = [
            ("current", "era_bucket='current_2026' and eff_ai_score<=30", 3200, 10),
            ("history", "posted_ts>0 and posted_ts<1609459200", 1200, 35),
        ]
        if final:
            negative_plans.append(("temporal", "posted_ts>=1609459200 and posted_ts<1669852800", 1600, 20))
        for role, condition, n, cap in negative_plans:
            q = f"""select text_sha,text,video_id from samples where origin_type='real_bili' and split='train'
                  and is_eval_frozen=0 and video_id is not null and {condition} order by text_sha"""
            pool = []
            for digest, raw, v in db.execute(q):
                group = "v:" + v
                if group not in excluded and sha(group.encode()) not in review_groups:
                    pool.append((base.hnum(salt + "-proxy|" + digest), digest, raw, group))
            take(pool, role, "", "", n, cap)
            excluded.update(r["group"] for r in rows if r["role"] == role)
    assert len({base.template(r["text"]) for r in rows}) == len(rows)
    payload = b"".join(
        (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in rows
    )
    path.write_bytes(gzip.compress(payload, mtime=0))
    roles = sorted({r["role"] for r in rows})
    d = dict(
        snapshot=SNAP_SHA,
        digest=sha(payload),
        counts=dict(Counter(r["role"] for r in rows)),
        groups={s: len({r["group"] for r in rows if r["role"] == s}) for s in roles},
        previously_observed_eval_groups={
            s: len({r["group"] for r in rows if r["role"] == s and r["previous_eval_group"]}) for s in roles
        },
        family_flow=dict(Counter(r["family"] + "/" + r["flow"] for r in rows if r["y"])),
        prior_text_overlap=0,
        overlap_with_first_panel={
            s: len(
                {r["group"] for r in rows if r["role"] == s}
                & {r["group"] for r in first_panel if r["role"] == s}
            )
            for s in roles
        },
    )
    base.write_json(manifest, d)
    return d


def supplement():
    # The strict second contemporary panel excludes all first-panel videos; keep a larger new-text
    # replication on those evaluation-only videos as a separate endpoint. Never pool its interval with the strict one.
    path = WORK / "replication.jsonl.gz"
    manifest = WORK / "replication.json"
    if path.exists() and manifest.exists():
        d = read(manifest)
        if sha(gzip.decompress(path.read_bytes())) != d["digest"]:
            raise ValueError("replication digest mismatch")
        return d
    first = unpack(WORK / "evaluation.jsonl.gz")
    second = unpack(WORK / "decision-evaluation.jsonl.gz")
    old = unpack(PARENT / "cohort.jsonl.gz") + unpack(PARENT / "confirmation.jsonl.gz")
    used = {base.template(r["text"]) for r in old + first + second}
    group_set = {r["group"] for r in first if r["role"] == "current"}
    excluded = {
        r["group"]
        for r in old
        if r["role"]
        in (
            "fit_negative",
            "dev_negative",
            "scale_negative",
            "calibration",
            "historical717",
            "old_risk_dev",
            "test_negative",
            "crossed200",
        )
    }
    previous_negative = {r["group"] for r in first + second if not r["y"]}
    key = read(SNAP / "scratch/paradiseloop-review-600/coordinator-key.json")
    review = {r["group_sha"] for r in key["cases"].values()}
    with zipfile.ZipFile(SNAP / "scratch/paradiseloop-review-600/paradiseloop-review-600.zip") as z:
        used.update(
            base.template(visible_source_text(json.loads(s)["text"]))
            for s in z.read("review-A.jsonl").splitlines()
        )
    out = []
    with base.open_db(SNAP / "master.sqlite3") as db:
        for role, where, n in (
            ("current_replay", "era_bucket='current_2026' and eff_ai_score<=30", 3200),
            ("early2021_22", "posted_ts>=1609459200 and posted_ts<1669852800", 1600),
        ):
            sql = f"select text_sha,text,video_id from samples where origin_type='real_bili' and split='train' and is_eval_frozen=0 and video_id is not null and {where}"
            entries = []
            caps = Counter()
            for digest, raw, vid in db.execute(sql):
                g = "v:" + vid
                if g in excluded or sha(g.encode()) in review:
                    continue
                if (role == "current_replay" and g not in group_set) or (
                    role == "early2021_22" and g in previous_negative
                ):
                    continue
                entries.append((base.hnum("r5-replay|" + digest), digest, raw, g))
            for _, digest, raw, g in sorted(entries):
                if caps[g] >= 16:
                    continue
                t = visible_source_text(raw)
                k = base.template(t)
                if not t or k in used:
                    continue
                used.add(k)
                caps[g] += 1
                out.append(dict(role=role, group=g, text=t, text_sha=digest, family="", flow="", y=0))
                if sum(caps.values()) >= n:
                    break
    payload = b"".join(
        (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in out
    )
    path.write_bytes(gzip.compress(payload, mtime=0))
    d = dict(
        digest=sha(payload),
        counts=dict(Counter(r["role"] for r in out)),
        groups={s: len({r["group"] for r in out if r["role"] == s}) for s in set(r["role"] for r in out)},
    )
    base.write_json(manifest, d)
    return d


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--second", action="store_true")
    p.add_argument("--supplement", action="store_true")
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    print(supplement() if args.supplement else prepare(args.second, args.final))
