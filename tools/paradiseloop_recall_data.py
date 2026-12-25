"""Fixed, group-disjoint inputs for the ParadiseLoop recall architecture comparison."""

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import paradiseloop_origin as origin
from tools import paradiseloop_recheck as base
from tools.paradiseloop_crossed_generate import WORK as ROUND3, read, sha

WORK = ROOT / "scratch/paradiseloop-recall-architecture"
BUNDLES = ROOT / "artifacts/v1.4.0-recall"
SNAP = ROUND3 / "snapshot"
SNAP_SHA = "89c1a8156ecf6a27fec59e1e6bdb5f9c84b16b5a31a013ead57fa56b26f9ad3a"
FLOW = {"db3_synth_r01_150k": "old", "db4_synth_v04_250k": "new"}


def unpack(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def prepare():
    WORK.mkdir(exist_ok=True)
    ignore = WORK / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n", encoding="utf8")
    output = WORK / "cohort.jsonl.gz"
    if output.exists() and (WORK / "cohort.json").exists():
        doc = read(WORK / "cohort.json")
        if sha(gzip.decompress(output.read_bytes())) != doc["sha256"]:
            raise ValueError("cohort digest changed")
        return doc
    dbpath = SNAP / "master.sqlite3"
    with dbpath.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == SNAP_SHA
    with patch.object(base, "ROOT", SNAP):
        c = base.build_cohort(dbpath)
    prior = read(ROOT / "docs/evidence/paradiseloop-v1.4.0-round3-crossed.json")
    archive = unpack(ROUND3 / prior["fit"]["archival"]["file"])
    challenge = unpack(ROUND3 / prior["locked_new_evaluation"]["file"])
    docrows = []

    def add(role, text, label, group, family="", flow=""):
        docrows.append(dict(role=role, text=text, y=int(label), group=str(group), family=family, flow=flow))

    for i in c.sets["train"]:
        if c.labels[i, 0] != 0:
            continue
        fold = base.hnum("r4-neg-video|" + c.groups[i]) % 10
        role = "scale_negative" if fold == 0 else "dev_negative" if fold in (1, 2) else "fit_negative"
        add(role, c.texts[i], 0, c.groups[i])
    for src, name in (("select", "calibration"), ("test", "test_negative"), ("finale", "finale_negative")):
        for i in c.sets[src]:
            if c.labels[i, 0] == 0:
                add(name, c.texts[i], 0, c.groups[i])
    for r in challenge:
        add("crossed200", r["text"], 1, r["family"] + "|" + r["job"], r["family"], r["cell"])
    for r in archive:
        add("archive393", r["text"], 1, r["batch"], r["family"], r["flow"])
    with zipfile.ZipFile(SNAP / "scratch/paradiseloop-review-600/paradiseloop-review-600.zip") as forms:
        protected = {
            base.template(base.normalize(json.loads(line)["text"])[:128])
            for line in forms.read("review-A.jsonl").splitlines()
        }
    with base.open_db(dbpath) as db:
        families, occupied = origin.sample_generators(db, c)
        historic = origin.historic(db, c, occupied)
        for t, g in historic:
            add("historical717", t, 0, "v:" + g)
        old900 = {r[0] for f in origin.HELD for r in families[f]}
        where = ",".join("?" for _ in old900)
        srcs = dict(
            db.execute(f"select text_sha,source_db from samples where text_sha in ({where})", tuple(old900))
        )
        for f in origin.HELD:
            for digest, t, b, _, _ in families[f]:
                add("previous900", t, 1, b, f, FLOW[srcs[digest]])
        blocked_batches = {r[2] for f in origin.HELD for r in families[f]}
        blocked_batches.update(r["batch"] for r in archive)
        blocked_batches.update(g.split("|", 1)[1] for g in c.groups[c.sets["source"]])
        protected.update(occupied)
        protected.update(base.template(r["text"]) for r in docrows)
        q = """select s.text_sha,s.text,s.generator_model,s.batch_ref,s.source_db
             from samples s join synth_batches b on b.batch_pk=s.batch_ref
             where s.split='train' and s.is_eval_frozen=0 and s.origin_type='confirmed_synth_ai'
               and s.source_db in ('db3_synth_r01_150k','db4_synth_v04_250k')
               and b.terminal='ok' and b.prompt_sha256 is not null and s.text_len>=4
               and coalesce(s.tier_reason,'') not in ('plan_b_synth_pipeline_dump_purged','plan_b_synth_stripped_too_short')"""
        pool = defaultdict(list)
        for digest, raw, model, batch, source in db.execute(q):
            f = origin.family(model) if model else None
            if not f or batch in blocked_batches or base.reserve_source_batch(model, batch):
                continue
            pool[f, FLOW[source]].append((base.hnum("r4-recorded|" + digest), raw, batch))
        for (f, flow), items in sorted(pool.items()):
            role = (
                "fit_positive"
                if f in ("deepseek", "glm")
                else "dev_positive"
                if f == "ling"
                else "fresh_positive"
            )
            target = {"fit_positive": 2800, "dev_positive": 850, "fresh_positive": 350}[role]
            cap = {"fit_positive": 28, "dev_positive": 18, "fresh_positive": 16}[role]
            counts = Counter()
            for _, raw, batch in sorted(items):
                if counts[batch] >= cap:
                    continue
                t = base.normalize(raw)[:128]
                key = base.template(t)
                if len(t) < 4 or key in protected:
                    continue
                protected.add(key)
                counts[batch] += 1
                add(role, t, 1, batch, f, flow)
                if sum(counts.values()) >= target:
                    break
    roles = defaultdict(list)
    for r in docrows:
        roles[r["role"]].append(r)

    def group_set(name):
        return {r["group"] for r in roles[name]}

    for names in (
        ("fit_positive", "dev_positive", "fresh_positive", "previous900", "archive393"),
        ("fit_negative", "scale_negative", "dev_negative", "calibration", "test_negative"),
    ):
        for i, a in enumerate(names):
            for b in names[:i]:
                assert group_set(a).isdisjoint(group_set(b)), (a, b)
    assert (
        len(roles["calibration"]) == 4202
        and len(roles["crossed200"]) == 200
        and len(roles["historical717"]) == 717
    )
    assert set(r["family"] for r in roles["dev_positive"]) == {"ling"}
    data = b"".join(
        (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in docrows
    )
    output.write_bytes(gzip.compress(data, mtime=0))
    meta = dict(
        snapshot=SNAP_SHA,
        sha256=sha(data),
        rows={k: len(v) for k, v in roles.items()},
        groups={k: len(group_set(k)) for k in roles},
        positive_cells={
            k: dict(Counter(r["family"] + "/" + r["flow"] for r in v))
            for k, v in roles.items()
            if v[0]["y"] == 1
        },
    )
    base.write_json(WORK / "cohort.json", meta)
    return meta


if __name__ == "__main__":
    result = prepare()
    print(json.dumps(result, ensure_ascii=False), flush=True)
