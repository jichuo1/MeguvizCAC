"""Unscored batch/video groups for checking the source fusion correction."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.paradiseloop_recall_data import WORK, SNAP, FLOW, unpack
from tools.paradiseloop_crossed_generate import read, sha
from tools import paradiseloop_recheck as base
from tools import paradiseloop_origin as origin


def prepare():
    dest = WORK / "confirmation.jsonl.gz"
    if dest.exists():
        d = read(WORK / "confirmation.json")
        if sha(gzip.decompress(dest.read_bytes())) != d["sha256"]:
            raise ValueError("confirmation data changed")
        return d
    primary = unpack(WORK / "cohort.jsonl.gz")
    with patch.object(base, "ROOT", SNAP):
        c = base.build_cohort(SNAP / "master.sqlite3")
    occupied = {r["group"] for r in primary} | set(str(g) for g in c.groups)
    used = {base.template(r["text"]) for r in primary} | set(base.template(t) for t in c.texts)
    review = read(SNAP / "scratch/paradiseloop-review-600/coordinator-key.json")
    excluded = {k["group_sha"] for k in review["cases"].values()}
    from zipfile import ZipFile

    with ZipFile(SNAP / "scratch/paradiseloop-review-600/paradiseloop-review-600.zip") as z:
        used.update(
            base.template(base.normalize(json.loads(line)["text"])[:128])
            for line in z.read("review-A.jsonl").splitlines()
        )
    out = []
    hist = defaultdict(list)

    def accept(text):
        t = base.normalize(text)[:128]
        key = base.template(t)
        if not t or key in used:
            return None
        used.add(key)
        return t

    with base.open_db(SNAP / "master.sqlite3") as db:
        sql = """select text_sha,text,video_id from samples where origin_type='real_bili' and split='train' and
               is_eval_frozen=0 and posted_ts>0 and posted_ts<1609459200 and video_id is not null order by text_sha"""
        for digest, raw, video in db.execute(sql):
            g = "v:" + video
            if g in occupied or sha(g.encode()) in excluded or len(hist[g]) >= 45:
                continue
            t = accept(raw)
            if t:
                hist[g].append(t)
        loads = [0, 0, 0]
        splits = {}
        for g, items in sorted(hist.items(), key=lambda a: (-len(a[1]), base.hnum("r4-old-video|" + a[0]))):
            idx = min(range(3), key=loads.__getitem__)
            loads[idx] += len(items)
            splits[g] = idx
            role = "old_risk_dev" if idx == 0 else "old_confirm"
            out.extend(dict(role=role, text=t, y=0, group=g, family="", flow="") for t in items)
        occupied.update(hist)
        q = """select text_sha,text,video_id from samples where origin_type='real_bili' and split='train' and
             is_eval_frozen=0 and era_bucket='current_2026' and eff_ai_score<=20 and video_id is not null order by text_sha"""
        n = 0
        cap = Counter()
        for digest, raw, video in db.execute(q):
            g = "v:" + video
            if g in occupied or sha(g.encode()) in excluded or cap[g] >= 8:
                continue
            t = accept(raw)
            if not t:
                continue
            out.append(dict(role="current_confirm", text=t, y=0, group=g, family="", flow=""))
            cap[g] += 1
            n += 1
            if n == 1600:
                break
        # These exact batches were excluded from the first comparison, including every training arm.
        bg = {str(c.groups[i]).split("|", 1)[1] for i in c.sets["source"]}
        assert not bg.intersection(r["group"] for r in primary)
        cand = defaultdict(list)
        vals = list(bg)
        for off in range(0, len(vals), 300):
            piece = vals[off : off + 300]
            place = ",".join("?" for _ in piece)
            q = f"""select s.text_sha,s.text,s.generator_model,s.source_db,s.batch_ref from samples s join synth_batches b on b.batch_pk=s.batch_ref
                  where s.batch_ref in ({place}) and s.origin_type='confirmed_synth_ai' and s.split='train' and s.is_eval_frozen=0
                  and b.terminal='ok' and b.prompt_sha256 is not null and coalesce(s.tier_reason,'')!='plan_b_synth_pipeline_dump_purged'"""
            for digest, raw, m, src, b in db.execute(q, piece):
                f = origin.family(m)
                if f in origin.HELD and src in FLOW:
                    cand[f, FLOW[src]].append((base.hnum("r4-independent|" + digest), raw, b))
        for (f, flow), pool in sorted(cand.items()):
            selected = 0
            caps = Counter()
            for _, raw, b in sorted(pool):
                if caps[b] >= 16:
                    continue
                t = accept(raw)
                if not t:
                    continue
                out.append(dict(role="family_confirm", text=t, y=1, group=b, family=f, flow=flow))
                caps[b] += 1
                selected += 1
                if selected == 240:
                    break
        for g, i in zip(c.generators, c.sets["source"]):
            t = c.texts[i]
            group = str(c.groups[i]).split("|", 1)[1]
            out.append(dict(role="recorded1067", text=t, y=1, group=group, family=origin.family(g), flow=""))
    role_sets = {k: {r["group"] for r in out if r["role"] == k} for k in {r["role"] for r in out}}
    assert role_sets["old_risk_dev"].isdisjoint(role_sets["old_confirm"])
    for k in ("old_risk_dev", "old_confirm", "current_confirm", "family_confirm", "recorded1067"):
        assert role_sets[k].isdisjoint({r["group"] for r in primary})
    data = b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in out)
    dest.write_bytes(gzip.compress(data, mtime=0))
    d = dict(
        sha256=sha(data),
        rows=dict(Counter(r["role"] for r in out)),
        groups={k: len(v) for k, v in role_sets.items()},
        held_cells=dict(Counter(r["family"] + "/" + r["flow"] for r in out if r["role"] == "family_confirm")),
    )
    base.write_json(WORK / "confirmation.json", d)
    return d


if __name__ == "__main__":
    print(prepare())
