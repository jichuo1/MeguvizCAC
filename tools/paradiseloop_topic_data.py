"""Freeze topic, prompt, video and visible-template partitions for the R7 source experiment."""

from collections import Counter, defaultdict
import gzip
import json
import random
from pathlib import Path
import struct
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac.paradiseloop_recall import visible_source_text
from tools.native_paradiseloop.training_io import write_pack
from tools.paradiseloop_crossed_generate import BLOCKS, WORK as ROUND3, read, sha
from tools.paradiseloop_crossed_study import TOPIC_PAIRS
from tools.paradiseloop_native_train import WORK as NATIVE, digest
from tools.paradiseloop_precision_holdout import WORK as R5
from tools.paradiseloop_recall_data import SNAP, SNAP_SHA
from tools.paradiseloop_recheck import hnum, open_db, reserve_source_batch, template, write_json
from tools.paradiseloop_weighted_study import WORK as R6, cohorts, load_rows, PANELS

WORK = ROOT / "scratch/paradiseloop-topic-r7/locked-background"
NOVEL = tuple(b[3][1] for b in BLOCKS)
KIMI = "moonshotai/Kimi-K3.1-Pro"
# The snapshot contains a coarse old taxonomy and a partition/scene taxonomy.
ALIASES = {new.split("/")[-1]: old for old, new in TOPIC_PAIRS}
ALIASES.update(
    {
        "流体力学居家实验": "科普实验",
        "现场Live与录音室对比": "录音对比",
        "旧物翻新除胶技巧": "省钱改造",
        "独立肉鸽构筑思路": "独立游戏试玩",
        "牛排煎制美拉德反应": "厨房实测",
        "微观生物显微观察": "野外观察",
        "翻唱混音人声修整对比": "音乐制作",
        "手机影像夜景算法评测": "摄影教程",
        "Python多线程与进程选型": "代码教程",
        "Rust异步工程调试实录": "代码教程",
        "前端打包与首屏提速": "代码教程",
        "SQL慢查询索引优化": "代码教程",
        "本地量化模型部署对比": "模型测评",
    }
)


def topic_name(name):
    leaf = name.split("/")[-1]
    return ALIASES.get(leaf, leaf)


def locked_rows(path, rows):
    raw = b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in rows)
    checksum = sha(raw)
    if path.exists():
        if sha(gzip.decompress(path.read_bytes())) != checksum:
            raise ValueError(f"frozen records disagree: {path.name}")
    else:
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / "rows"
            stage.write_bytes(gzip.compress(raw, mtime=0))
            stage.replace(path)
    return checksum


def restore_rows(name, manifest):
    raw = gzip.decompress((WORK / (name + ".jsonl.gz")).read_bytes())
    if sha(raw) != manifest["files"][name]:
        raise ValueError(f"frozen input changed: {name}")
    return [json.loads(line) for line in raw.splitlines()]


def pack_records(path):
    data = path.read_bytes()
    magic, n, width = struct.unpack_from("<8sII", data)
    if magic != b"PLTRN002" or width != 56:
        raise ValueError("expected canonical source row pack")
    records, cursor = [], 16
    view = memoryview(data)
    for _ in range(n):
        size = struct.unpack_from("<I", data, cursor + 12)[0]
        end = cursor + 16 + 4 * (size + width)
        records.append(view[cursor:end])
        cursor = end
    if cursor != len(data):
        raise ValueError("bad source record boundaries")
    return records


def write_records(path, records):
    with path.open("wb") as f:
        f.write(struct.pack("<8sII", b"PLTRN002", len(records), 56))
        f.writelines(records)


def freeze():
    WORK.mkdir(parents=True, exist_ok=True)
    dbpath = SNAP / "master.sqlite3"
    source = NATIVE / "source.train"
    if (
        digest(dbpath) != SNAP_SHA
        or digest(source) != read(source.with_suffix(".train.json"))["input_sha256"]
    ):
        raise ValueError("snapshot or source pack mismatch")
    old = cohorts()
    native_order = [r for r in old if r["role"] in ("fit_negative", "fit_positive")]
    native_order += [r for r in old if r["role"] in ("scale_negative", "calibration")]
    records = pack_records(source)
    for r, record in zip(native_order, records, strict=True):
        size = struct.unpack_from("<I", record, 12)[0]
        if bytes(record[16 : 16 + 4 * size]).decode("utf-32-le") != r["text"]:
            raise ValueError("row provenance order differs from native pack")
    cross_info = read(ROOT / "docs/evidence/paradiseloop-v1.4.0-round3-crossed.json")["locked_new_evaluation"]
    cross_blob = gzip.decompress((ROUND3 / cross_info["file"]).read_bytes())
    if sha(cross_blob) != cross_info["uncompressed_sha256"]:
        raise ValueError("controlled panel checksum mismatch")
    crossed = [json.loads(s) for s in cross_blob.splitlines()]
    controls = []
    old_roles = list(old)
    for name in PANELS:
        panel = load_rows(R5, name, "digest")
        old_roles.extend(panel)
        if name == "calibrated-evaluation":
            controls.extend(dict(r, panel="r5") for r in panel)
    for name in ("fresh", "confirm"):
        panel = load_rows(R6, name, "digest")
        old_roles.extend(panel)
        controls.extend(dict(r, panel="r6-" + name) for r in panel)
    previous = {template(r["text"]) for r in old_roles}
    human = SNAP / "scratch/paradiseloop-review-600"
    review_groups = {v["group_sha"] for v in read(human / "coordinator-key.json")["cases"].values()}
    with zipfile.ZipFile(human / "paradiseloop-review-600.zip") as z:
        review_texts = {
            template(visible_source_text(json.loads(s)["text"]))
            for s in z.read("review-A.jsonl").splitlines()
        }
    seen = set(review_texts) | {template(r["text"]) for r in native_order + crossed}
    known_synth_eval = {r["group"] for r in old_roles if r.get("y") and r["role"] != "fit_positive"}
    batch_topics = defaultdict(set)
    batch_prompt = {}
    with open_db(dbpath) as db:
        # Inspect all labeled scenes in each prompt, including rows outside the usable training sample.
        query = """select distinct s.batch_ref,b.prompt_sha256,s.topic from samples s join synth_batches b
                 on s.batch_ref=b.batch_pk where s.topic is not null and b.prompt_sha256 is not null"""
        for batch, prompt, topic in db.execute(query):
            batch_prompt[batch] = prompt
            batch_topics[prompt].add(topic_name(topic))
        titles = dict(db.execute("select video_id,title from videos"))
        query = """select s.text_sha,s.text,s.generator_model,s.source_db,s.topic,s.batch_ref,b.prompt_sha256
                 from samples s join synth_batches b on s.batch_ref=b.batch_pk where s.origin_type='confirmed_synth_ai'
                 and s.split='train' and s.is_eval_frozen=0 and b.terminal='ok' and b.prompt_sha256 is not null
                 and s.topic is not null and coalesce(s.tier_reason,'') not in
                 ('plan_b_synth_pipeline_dump_purged','plan_b_synth_stripped_too_short')
                 and (s.generator_model=? or (s.text_len between 4 and 21 and
                 (lower(s.generator_model) like '%deepseek%' or s.generator_model='glm-5.3' or s.generator_model='inclusionai/ling-3.1-flash')))"""
        eligible = []
        for key, raw, m, src, topic, batch, prompt in db.execute(query, (KIMI,)):
            if reserve_source_batch(m, batch) or sha(("s:" + m + "|" + batch).encode()) in review_groups:
                continue
            if m != KIMI and (batch in known_synth_eval or batch_topics[prompt].intersection(NOVEL)):
                continue
            eligible.append((hnum("r7-draw|" + key), key, raw, m, src, topic_name(topic), batch, prompt))
    kimi_prompts = sorted({r[-1] for r in eligible if r[3] == KIMI})
    coverage = defaultdict(Counter)
    for _, _, _, m, _, t, _, p in eligible:
        if m == KIMI:
            coverage[p][t] += 1
    topics = sorted({r[5] for r in eligible if r[3] == KIMI})
    # Balance multi-topic requests before scoring; a hash split alone can omit an entire rare topic.
    split = None
    best = None
    for seed in range(192):
        shuffled = kimi_prompts.copy()
        random.Random(140700 + seed).shuffle(shuffled)
        grouping = {p: ("adapt", "select", "audit")[i % 3] for i, p in enumerate(shuffled)}
        support = Counter()
        for p, group in grouping.items():
            for t in coverage[p]:
                support[group, t] += 1
        rank = sorted(support[g, t] for g in ("adapt", "select", "audit") for t in topics)
        if best is None or rank > best:
            best, split = rank, grouping
    if len(topics) != 24 or set(topics).intersection(NOVEL):
        raise ValueError("unexpected Kimi topic registry")
    extra = []
    counts = Counter()
    for _, key, raw, m, src, t, batch, prompt in sorted(eligible):
        role = split[prompt] if m == KIMI else "short"
        visible = visible_source_text(raw)
        k = template(visible)
        if len(visible) < 4 or k in seen or (role in ("adapt", "short") and k in previous):
            continue
        if role == "short" and len(visible) > 18:
            continue
        if counts[role, t, prompt] >= (10 if role in ("select", "audit") else 12):
            continue
        counts[role, t, prompt] += 1
        seen.add(k)
        extra.append(
            dict(
                role=role,
                topic=t,
                group=batch,
                prompt=prompt,
                text=visible,
                text_sha=key,
                prior=k in previous,
                model=m,
                y=1,
            )
        )
    for name in ("adapt", "select", "audit"):
        if {r["topic"] for r in extra if r["role"] == name} != set(topics):
            raise ValueError(f"missing Kimi topic in {name}")
    key_terms = set(topics) | set(NOVEL) | set(ALIASES)
    negative_roles = {
        "fit_negative",
        "scale_negative",
        "calibration",
        "dev_negative",
        "test_negative",
        "historical717",
        "old_risk_dev",
    }
    blocked_videos = set()
    for r in old:
        if r["role"] in negative_roles:
            title = titles.get(r["group"].removeprefix("v:")) or ""
            if any(t in title or t in r["text"] for t in key_terms):
                blocked_videos.add(r["group"])
    source_meta = []
    for i, r in enumerate(native_order):
        g = r["group"]
        if r["y"] and g not in batch_prompt:
            raise ValueError("unattributed training positive")
        if g not in blocked_videos:
            source_meta.append(dict(index=i, role=r["role"], group=g, prompt=batch_prompt.get(g, "")))
    cal_missing = 4202 - sum(r["role"] == "calibration" for r in source_meta)
    reserve = sorted(
        (r for r in old if r["role"] == "dev_negative" and r["group"] not in blocked_videos),
        key=lambda r: (hnum("r7-cal-video|" + r["group"]), hnum("r7-cal-row|" + r["text"])),
    )[:cal_missing]
    move = {r["group"] for r in reserve}
    additions = [r for r in extra if r["role"] in ("adapt", "short")] + [
        dict(r, role="cal_refill", prompt="", topic="") for r in reserve
    ]
    write_pack(
        WORK / "additional.train",
        [r["text"] for r in additions],
        [r["y"] for r in additions],
        [4 if r["role"] == "cal_refill" else hnum("r5-group-oof|" + r["group"]) % 3 for r in additions],
        with_style=True,
    )
    dev_neg = [
        r
        for r in old
        if r["role"] in ("dev_negative", "test_negative", "historical717", "old_risk_dev")
        and r["group"] not in move
        and r["group"] not in blocked_videos
    ]
    held_prompt = {r["prompt"] for r in extra if r["role"] in ("select", "audit")}
    train_prompt = {r["prompt"] for r in source_meta + additions if r["prompt"]}
    if held_prompt & train_prompt:
        raise ValueError("Kimi fit/selection prompt overlap")
    train_groups = {r["group"] for r in source_meta + additions}
    if train_groups.intersection({r["group"] for r in dev_neg}):
        raise ValueError("negative development group overlap")
    if len({r["text_sha"] for r in controls}) != len(controls):
        raise ValueError("duplicate regression text")
    prompt_ids = {r["prompt"] for r in source_meta + extra if r["prompt"]}
    payloads = dict(
        source=source_meta,
        additional=additions,
        kimi=[r for r in extra if r["role"] in ("select", "audit")],
        dev_negative=dev_neg,
        crossed=crossed,
        regression=controls,
    )
    hashes = {k: locked_rows(WORK / (k + ".jsonl.gz"), v) for k, v in payloads.items()}
    doc = dict(
        snapshot=SNAP_SHA,
        source_sha=digest(source),
        extra_sha=digest(WORK / "additional.train"),
        files=hashes,
        topics=topics,
        novel=list(NOVEL),
        aliases=ALIASES,
        prompt_topics={p: sorted(batch_topics[p]) for p in sorted(prompt_ids)},
        negative_screen=dict(
            blocked_videos=len(blocked_videos),
            cal_refill=len(reserve),
            refill_videos=len(move),
            retained=dict(Counter(r["role"] for r in source_meta)),
        ),
        kimi_partitions={
            n: dict(
                rows=sum(r["role"] == n for r in extra),
                groups=len({r["prompt"] for r in extra if r["role"] == n}),
                per_topic=dict(Counter(r["topic"] for r in extra if r["role"] == n)),
            )
            for n in ("adapt", "select", "audit", "short")
        },
    )
    path = WORK / "freeze.json"
    if path.exists() and read(path) != doc:
        raise ValueError("R7 freeze disagrees with previous run")
    write_json(path, doc)
    print(
        "frozen",
        doc["negative_screen"],
        {
            k: (v["rows"], v["groups"], min(v["per_topic"].values()))
            for k, v in doc["kimi_partitions"].items()
        },
        flush=True,
    )


if __name__ == "__main__":
    freeze()
