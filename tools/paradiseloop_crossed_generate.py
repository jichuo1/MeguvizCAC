"""Prepare and collect the paired ParadiseLoop origin challenge using the configured text-only routes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bili_round01_generate import generate
from bili_synthetic_scale import ROUTES, error_category

WORK = ROOT / "scratch/paradiseloop-round3-20261127"
REV = "a6508dc79e04a89d6c3ddc88cc5089870ef789fc"
FAMILIES = {"kimi": "river-kimi", "qwen": "qwen", "step": "step"}
QUOTA = 7
KEEP = 5

# Each block contains two newly written fictional scene cards. Their facts are identical across workflows and models.
BLOCKS = (
    (
        "reaction",
        "auto_comment_concise_insight",
        (
            "科技数码",
            "显卡实测",
            "两份同场回放都开了帧时图，换风扇曲线后温度低三度，进门处的尖峰还在",
            "这次换曲线后进门还会抖吗",
        ),
        (
            "历史人文",
            "宋代书法行草墨迹放大",
            "同一页翻拍用了侧光和正光，侧光下折痕更深，末行的淡笔在两张里都能辨出",
            "末行那一笔是不是纸的折痕",
        ),
    ),
    (
        "reply",
        "auto_reply_plugin_thread",
        (
            "科技数码",
            "键盘测评",
            "同一副卫星轴先后装两块空格键帽，左端杂音跟着帽子走，普通字母键一直安静",
            "还得重新调卫星轴吗",
        ),
        (
            "运动户外",
            "羽毛球启动步与杀球发力",
            "同一落点发了两筐球，第二轮把分腿垫步推迟一拍，再看慢镜时右脚先落地",
            "右脚先落是因为准备晚了吗",
        ),
    ),
    (
        "brief",
        "auto_comment_ultra_short",
        (
            "动画",
            "动画分镜",
            "楼梯转角有两张草稿，后一张把栏杆移开了一格，人物抬手的轮廓才显出来",
            "调整的是栏杆还是手的位置",
        ),
        (
            "知识科普",
            "语言学词源演变考",
            "两段方言录音念同一个旧地名，老录音首音更轻，村志注音的韵尾和两段都对得上",
            "韵尾是不是一直没变",
        ),
    ),
    (
        "recap",
        "summary_plugin_casual",
        (
            "美食",
            "烘焙",
            "一个面团分成两盘，第二盘进炉前多醒了十分钟，出炉上色接近，放凉后只有第二盘回弹",
            "回弹差别是醒发时间造成的吗",
        ),
        (
            "职场财经",
            "职场汇报结构化拆解",
            "同一份周报改了两次，第二稿把延期原因提到首页，附表数字没改，会上先问的是补救日期",
            "为什么附表没动也能少解释一遍",
        ),
    ),
    (
        "long_digest",
        "deep_review_long",
        (
            "运动户外",
            "骑行记录",
            "同一段河堤往返骑了两遍，回程有侧风，桥头补水点关门了，码表暂停的两分钟没进移动均速",
            "返程慢是不是因为那次停表",
        ),
        (
            "汽车出行",
            "山路底盘侧倾与刹车热衰",
            "封闭测试场的同一弯道跑了两圈，第二圈入弯速度相同，胎温高四度，镜头支架也比首圈低了一格",
            "画面倾斜能直接说明侧倾变大吗",
        ),
    ),
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path, obj):
    """Publish a complete new file, preserving any earlier outcome."""
    payload = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(payload)
    staged = Path(tmp.name)
    if path.exists():
        raise FileExistsError(path)
    staged.rename(path)


def historical_factory(name, relative):
    path = WORK / "factories" / (name + ".py")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        source = subprocess.check_output(["git", "show", f"{REV}:{relative}"], cwd=ROOT)
        with path.open("xb") as stream:
            stream.write(source)
    module_name = "paradise_frozen_" + name
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module, sha(path.read_bytes())


def prepare():
    path = WORK / "protocol.json"
    if path.exists():
        return read(path)
    old, old_sha = historical_factory("old", "bili_synthetic_scale.py")
    new, new_sha = historical_factory("new", "meguviz_cac/v04_synth_250k.py")
    # With target five both historical factories emit one final scene line after the fixed instructions and rules.
    headers = {
        flow: mod.make_prompt(14003, 5)[0].rsplit("\n", 1)[0] for flow, mod in (("old", old), ("new", new))
    }
    scenes = {s[0] for s in old.SCENES}
    route_by_name = {r.name: r for r in ROUTES}
    jobs = []
    for block, (old_style, new_mode, seen, unseen) in enumerate(BLOCKS, 1):
        assert seen[1] in scenes and unseen[1] not in scenes
        for novelty, (partition, topic, facts, parent) in (("seen", seen), ("unseen", unseen)):
            for flow in ("old", "new"):
                if flow == "old":
                    role = ("刚点进来", "针对原楼的语气接话", "长期观众", "认真核对", "补充背景")[block - 1]
                    extra = " / 原楼 " + parent + "？" if old_style == "reply" else ""
                    line = f"1 写{QUOTA}条 · {old_style} · {topic} · {role} · 视频表现：{facts}{extra}"
                else:
                    _, low, high, _ = new.PLUGIN_MODES[new_mode]
                    voice = (
                        "理性评测口吻",
                        "温和建议口吻",
                        "轻松搭话口吻",
                        "课代表汇总口吻",
                        "严谨考据口吻",
                    )[block - 1]
                    extra = " | 原楼：" + parent if new_mode == "auto_reply_plugin_thread" else ""
                    if new_mode == "auto_comment_concise_insight":
                        extra = " | 禁用破折号"
                    line = f"1 生成{QUOTA}条 | 分区:{partition} | 主题:{topic} | 模式:{new_mode} | 建议长度:{low}-{high}字 | {voice} | 视频要点:{facts}{extra}"
                prompt = headers[flow] + "\n" + line
                for family, route_name in FAMILIES.items():
                    route = route_by_name[route_name]
                    jobs.append(
                        dict(
                            id=f"{family}-{block}-{flow}-{novelty}",
                            family=family,
                            block=block,
                            flow=flow,
                            novelty=novelty,
                            topic=topic,
                            facts_sha256=sha(facts.encode()),
                            prompt=prompt,
                            prompt_sha256=sha(prompt.encode()),
                            model=route.model,
                            selection=dict(
                                providerId=route.provider,
                                modelId=route.model,
                                options={"reasoningLevel": route.reasoning},
                            ),
                        )
                    )
    random.Random(143027).shuffle(jobs)
    protocol = dict(
        version=1,
        snapshot=read(WORK / "snapshot/manifest.json")["sha256"],
        factory_revision=REV,
        factory_sha256={"old": old_sha, "new": new_sha},
        quota=QUOTA,
        keep=KEEP,
        jobs=jobs,
        threshold="higher quantile .99 on 4202 teacher negatives",
        primary="matched recorded-origin head, detection counts and paired block mean differences",
        uncertainty="individual block results and all 5^5 paired block bootstrap resamples",
        quality="first five valid in response order, max 128 normalized characters for scoring, same four cells per block",
        length_sensitivity="overlapping length bins <=16, 17-32, 33-64, 65-128 across four cells within family",
        alternatives=[
            "matched teacher-positive",
            "typography",
            "recorded origin after technical quarantine exclusion",
            "single recorded-origin and style heads; joint supervised shared bottleneck",
        ],
    )
    publish(path, protocol)
    return protocol


def dispatch(job):
    folder = WORK / "receipts"
    path = folder / (job["id"] + ".json")
    result = read(path) if path.exists() else None
    if result:
        assert result["prompt_sha256"] == job["prompt_sha256"] and result["model"] == job["model"]
        if result["status"] == "ok":
            return "ok"
    other_dirs = [
        WORK / "followup-receipts",
        WORK / "qwen-api-receipts",
        *sorted((WORK / "attempts").glob("*")),
    ]
    for other in other_dirs:
        completed = other / (job["id"] + ".json")
        if completed.is_file():
            earlier = read(completed)
            assert earlier["prompt_sha256"] == job["prompt_sha256"]
            if earlier["status"] == "ok":
                return "ok"
            if earlier["status"] in {"unverified", "timeout", "unexpected_cost"}:
                return "unresolved"
        elif completed.with_suffix(".started").exists():
            return "unresolved"
    if result:
        return result["status"]
    marker = folder / (job["id"] + ".started")
    if marker.exists():
        return "unresolved"
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(job["prompt_sha256"])
    receipt = dict(
        id=job["id"],
        model=job["model"],
        prompt_sha256=job["prompt_sha256"],
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    try:
        result = generate(
            job["selection"],
            job["prompt"],
            "r3-" + job["id"],
            4096,
            timeout_seconds=180,
            runtime_root=WORK / "runtime",
            runtime_slot=job["family"],
        )
        returned = result["selection"]
        assert (
            returned["modelId"] == job["model"] and returned["providerId"] == job["selection"]["providerId"]
        )
        raw = result["text"]
        usage = {k: v for k, v in (result.get("usage") or {}).items() if isinstance(v, (int, float))}
        receipt.update(
            status="ok",
            returned_model=returned["modelId"],
            returned_provider=returned["providerId"],
            finish_reason=result.get("finishReason"),
            usage=usage,
            text=raw,
            response_sha256=sha(raw.encode()),
        )
    except (RuntimeError, OSError) as exc:
        message = re.sub(r"https?://\S+|(?i:Bearer)\s+\S+|\bsk-[\w-]+", "[redacted]", str(exc))
        receipt.update(status=error_category(message), error_detail=message[:220])
    receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
    publish(path, receipt)
    return receipt["status"]


def collect(protocol, family):
    counts = Counter()
    for job in (j for j in protocol["jobs"] if j["family"] == family):
        status = dispatch(job)
        counts[status] += 1
        print(job["id"], status, flush=True)
        if status in {"auth", "quota", "model", "unresolved"} or (status != "ok" and counts[status] >= 2):
            break
    return dict(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "collect"))
    args = p.parse_args()
    protocol = prepare()
    if args.action == "collect":
        (WORK / "receipts").mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=len(FAMILIES)) as executor:
            futures = [executor.submit(collect, protocol, family) for family in FAMILIES]
            counts = [f.result() for f in futures]
            print(counts, flush=True)
            if sum(group.get("ok", 0) for group in counts) != len(protocol["jobs"]):
                sys.exit(1)
    else:
        print(len(protocol["jobs"]), sha((WORK / "protocol.json").read_bytes()))
