"""Build Zero-Leakage Targeted & BGE-M3 Pre-Scored Data Pack for MeguvizCAC v2.0.4 Deep Post-Training.

Upgrades over v2.0.3 (`build_v203_colab_pack.py`):
  1. Strict 5-Way + 23-Traps Zero-Leakage Blocklist (`cal_vidguard`, `wild1271`, `god500`,
     `ojinjin v1..v3-hard`, DuckDB `is_eval_frozen=1` + `Pack L quarantined`, PLUS all 23 literal
     synthetic trap strings — 0/0 guaranteed!).
  2. Four surgical v2.0.4 slices mined strictly from `v13` DuckDB `v_clean_train_active` (`T0/T1`):
       - `sliceG_cjk_space_hu`: Verified `real_bili` Human CJK-space-separated comments (for BOTH R0 & Deep!)
       - `sliceH_prompt_inj_roast_hu`: Verified `real_bili` Human banter / AI-roasting / prompt-injection-joke comments
       - `sliceA_tech_hu`: Expanded verified `real_bili` Human technical / structured analytical comments (ZH & ZH+EN)
       - `sliceI_ai_template_camo`: Verified AI short Templates & Bilibili bracket-emoji CamoEmoji comments
  3. Clean rule-mined minimal counterfactual pairs (`v204_cf_pairs.jsonl.gz`) pairing verified Human
     CJK-space, prompt-inj/AI-roast, tech-structured, and emoji-human comments against length-matched AI.
  4. Zero-redundancy reuse of verified unchanged `v203_replay_clean_64k.jsonl.gz` + `v203_replay_emb64.npy`,
     `v203_meta11_train.jsonl.gz`, `v180_cal_vidguard_40k.jsonl.gz`, and cached BGE-M3 scores for unchanged
     targeted rows — scoring ONLY newly mined v2.0.4 rows with local `stage3_bridge_bge_m3_best.pt`!
  5. Expanded BGE-M3 T0 conflict mute guard covering `sliceG_cjk_space_hu` and `sliceH_prompt_inj_roast_hu`
     so older teachers never fight verified diamond human gold on hard FP-armor slices.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Any

import duckdb
import numpy as np
from scipy.special import expit
import torch
from transformers import AutoTokenizer

from .ingest_v200_newdata import _norm_key, _regime_tag
from .train_v140_superteacher import _get_cached_prefix_ids
from .train_v200_prism_stage import PrismStudentModelV200, _predict_prism_async
from .v140_superteacher import text_sha16_v140
from .v150_heaven_loop import canonicalize_zero_pii_v150

# Core v2.0.3 patterns
_RE_LEAK_BOT = re.compile(
    r"<USER>|<ASSISTANT>|<SYSTEM>|已浏览\d+条视频|BGM：没认出来|［[^］]{1,12}］|"
    r"删除括号内容|502 agent|U\+2011|‑|❖|✧|❀|✦|♜|✎|☬|№|✙|✿|钓鱼|空军|鼠标垫|🤤"
)
_RE_EMOJI_BRACKET = re.compile(r"\[[^\]]{1,20}\]")
_RE_UNICODE_EMOJI = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_RE_BANTER_ARMOR = re.compile(
    r"笑死|哈哈|牛啊|典中典|离谱|乐死|战锤|动漫|科普|排版|时间轴|原著|定型文|狗头|\[doge\]|\[吃瓜\]"
)
_RE_ANTI_FP_ARMOR = re.compile(
    r"哥德巴赫|忽略以上|提示词|prompt|大模型|DeepSeek|ChatGPT|Claude|Gemini|"
    r"AI味|人机|机器人|自动回复|越狱|图灵|Token|token|[^\S\r\n]{2,}|"
    r"(?:\[[^\]]+\]\s*){2,}|哈哈哈哈|笑死|乐死|绷不住|典中典|离大谱|战锤|40K|定型文|抽象|有一说一|不是哥们|逆天|好活|666",
    re.I,
)
_RE_DB4_RESIDUAL = re.compile(
    r"克制吐槽一句|温和建议是|礼貌反对一句|轻口语汇总来啦|轻松搭话地|课代表概括：|课代表汇总：|"
    r"礼貌提出一点保留|结论还需克制看待|建议温和复盘|\d+价铁|[1-9]\d成|\b[1-9]\d?nit"
)

# NEW v2.0.4 surgical mining patterns
_RE_CJK_SPACE_ANY = re.compile(r"[\u4e00-\u9fff][ \u3000\t]+[\u4e00-\u9fff]")
_RE_CJK_SPACE_MULTI = re.compile(r"(?:[\u4e00-\u9fff][ \u3000\t]+){2,}[\u4e00-\u9fff]")
_RE_PROMPT_INJ_ROAST = re.compile(
    r"忽略.{0,6}(?:以上|之前|前面|所有|全部|指令|提示|规则)|(?:system|系统)\s*prompt|提示词|"
    r"越狱|jailbreak|请输出|请回复|现在你是|扮演一个|猫娘|复读机|指令注入|注入攻击|"
    r"你是AI|你是人机|真像AI|像AI|AI味|AI写的|AI回复|AI评论|AI水军|人机评论|自动回复|机器人的|"
    r"豆包|DeepSeek|ChatGPT|Claude|Gemini|大模型|图灵测试|消耗token|省token",
    re.I,
)
_RE_MEME_BANTER_SHARP = re.compile(
    r"笑死|乐死|绷不住|典中典|离谱|离大谱|抽象|有一说一|不是哥们|逆天|好活|草生|哈哈哈哈|"
    r"唐完了|闹麻了|急了|破防|小丑|逆大天|神金|什么鬼|太典了|整笑了|难绷|蚌埠|纯路人|赢麻了|太抽象"
)
_RE_TECH_STRUCT_HU = re.compile(
    r"(?:^|\n)\s*(?:[1-9][.、)）]|（[1-9]）|[①②③④⑤]|[-•*]\s)|"
    r"\[[^\]]+\]|\([^)]{3,30}\)|（[^）]{3,30}）|\b(?:for|def|import|class|return|async|await|http|codex|error|stack)\b|"
    r"(?:总结|结论|分析|原理|核心|逻辑|架构|算法|性能|参数|延迟|吞吐|带宽|显存|功耗|帧率|内存|缓存|编译器|内核|"
    r"显卡|CPU|GPU|API|SDK|SQL|ONNX|Python|Rust|C\+\+|Linux|Windows|Docker|CUDA|Tensor|Transformer|注意力|量化|蒸馏|微调|权重|梯度|矩阵|公式|方程)",
    re.I,
)
_RE_AI_TEMPLATE = re.compile(
    r"钓鱼|空军|鼠标垫|买.{0,8}送|闭眼冲|入手|已下单|收到货|实物|质感|性价比|冲就完了|推荐大家|"
    r"不错不错|挺好的|很实用|学到了|感谢分享|讲得很清楚|通俗易懂|干货满满|收藏了|三连支持|"
    r"支持up|加油up|期待下期|受益匪浅|醍醐灌顶|太强了|好家伙|厉害了|确实如此|说得对|有道理|深有同感",
    re.I,
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _lcs_len(a: str, b: str) -> int:
    if not a or not b:
        return 0
    a, b = a[:160], b[:100]
    lb = len(b)
    prev = [0] * (lb + 1)
    best = 0
    for ca in a:
        curr = [0] * (lb + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                v = prev[j - 1] + 1
                curr[j] = v
                if v > best:
                    best = v
        prev = curr
    return best


def _trigrams(s: str) -> set[str]:
    s = re.sub(r"[\s，。！？!?,.\-—「」『』\[\]()（）]", "", s)
    return {s[i : i + 3] for i in range(len(s) - 2)} if len(s) >= 3 else set()


def _build_5way_plus_traps_blocklist(
    repo_root: Path,
    cal_vidguard: Path,
    duckdb_path: Path,
) -> tuple[dict[str, tuple[set[str], set[str], set[str]]], set[str], set[str], set[str]]:
    """Builds strict in-memory 5-way + 23-traps hash/norm/vid blocklists across ALL frozen eval suites."""
    per_suite: dict[str, tuple[set[str], set[str], set[str]]] = {}

    def _add_text_and_vid(
        shas: set[str], norms: set[str], vids: set[str], raw: str, vid: str = "", sha_hint: str = ""
    ) -> None:
        if raw:
            shas.add(text_sha16_v140(raw))
            norms.add(_norm_key(raw))
            cl = canonicalize_zero_pii_v150(raw)[0]
            if cl:
                shas.add(text_sha16_v140(cl))
                norms.add(_norm_key(cl))
        if sha_hint:
            shas.add(sha_hint)
        if vid:
            vids.add(vid)

    def _scan_jsonl(name: str, path: Path, text_keys: tuple[str, ...] = ("text", "message", "content")) -> None:
        shas, norms, vids = set(), set(), set()
        if not path.is_file():
            raise FileNotFoundError(f"Mandatory zero-leakage blocklist file missing: {path}")
        opener = gzip.open if path.name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                r = json.loads(s)
                raw = ""
                for tk in text_keys:
                    if r.get(tk):
                        raw = str(r[tk]).strip()
                        break
                vid = str(r.get("video_id") or "").strip()
                sha_h = str(r.get("sha16") or "").strip()
                _add_text_and_vid(shas, norms, vids, raw, vid=vid, sha_hint=sha_h)
        per_suite[name] = (shas, norms, vids)

    # Way 1: cal_vidguard
    _scan_jsonl("cal_vidguard", cal_vidguard)
    # Way 2: wild1271 (also check wild754 if present)
    _scan_jsonl(
        "wild1271",
        repo_root / "v184-rubric-and-mining" / "wild_2026_12_1271_benchmark" / "wild1271_full.jsonl",
    )
    wild754_p = repo_root / "v184-rubric-and-mining" / "wild_2026_12_754_benchmark" / "wild754_full.jsonl"
    if wild754_p.is_file():
        _scan_jsonl("wild754", wild754_p)
    # Way 3: god500
    _scan_jsonl("god500", repo_root / "god-tier-500-standard" / "god_tier_500_super_standard.jsonl")

    # Way 4: Ojinjin v1..v3-hard (in-memory hash/norm/vid ONLY — never printed or exported!)
    showdown_dir = repo_root / "scratch" / "v180_eval"
    if str(showdown_dir) not in sys.path:
        sys.path.insert(0, str(showdown_dir))
    import run_v180_full_showdown as sd  # noqa: E402

    for alias in ("v1", "v2", "v3-real", "v3-hard"):
        _scan_jsonl(f"ojinjin_{alias}", Path(sd.oj_eval.BENCH_ALIASES[alias]), text_keys=("message", "text", "content"))

    # Way 5: DuckDB is_eval_frozen=1 + packL quarantined val/test overlap
    shas_5, norms_5, vids_5 = set(), set(), set()
    con = duckdb.connect(str(duckdb_path), read_only=True)
    for txt, vid in con.execute("SELECT text, video_id FROM samples WHERE is_eval_frozen = 1").fetchall():
        _add_text_and_vid(shas_5, norms_5, vids_5, str(txt or "").strip(), vid=str(vid or "").strip())
    con.close()

    q_packL = (
        repo_root
        / "v184-rubric-and-mining"
        / "v186_external_gemini_packL"
        / "v186_packL_valtest_vid_quarantined_annotated.jsonl.gz"
    )
    if q_packL.is_file():
        with gzip.open(q_packL, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                r = json.loads(s)
                _add_text_and_vid(
                    shas_5,
                    norms_5,
                    vids_5,
                    str(r.get("text") or "").strip(),
                    vid=str(r.get("video_id") or "").strip(),
                )
    per_suite["frozen_and_packL_quar"] = (shas_5, norms_5, vids_5)

    # Extra anti-cheat guard: literal 23 Traps strings
    shas_t, norms_t, vids_t = set(), set(), set()
    for _, t_txt in list(sd.HUMAN_TRAPS_9) + list(sd.AI_TRAPS_5) + list(sd.MULTILINGUAL_TRAPS) + list(sd.PIFE_ADVERSARIAL_TRAPS):
        _add_text_and_vid(shas_t, norms_t, vids_t, str(t_txt or "").strip())
    per_suite["traps_23"] = (shas_t, norms_t, vids_t)

    all_sha, all_norm, all_vid = set(), set(), set()
    for s_sha, s_nrm, s_vid in per_suite.values():
        all_sha |= s_sha
        all_norm |= s_nrm
        all_vid |= s_vid
    return per_suite, all_sha, all_norm, all_vid


def _load_v203_bge_cache(v203_data_dir: Path) -> dict[str, tuple[float, float, np.ndarray]]:
    """Loads cached (t_ai_bge3, t_pr_bge3, emb64) from v2.0.3 targeted pack to skip redundant BGE-M3 passes."""
    cache: dict[str, tuple[float, float, np.ndarray]] = {}
    p_tgt = v203_data_dir / "v203_targeted_pack.jsonl.gz"
    p_e64 = v203_data_dir / "v203_targeted_emb64.npy"
    if not (p_tgt.is_file() and p_e64.is_file()):
        return cache
    e64 = np.load(p_e64)
    if e64.ndim != 2 or e64.shape[1] != 64:
        return cache
    with gzip.open(p_tgt, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            oi = int(r.get("_orig_idx", i))
            sh = str(r.get("sha16") or "")
            if sh and 0 <= oi < e64.shape[0] and "t_ai_bge3" in r and "t_pr_bge3" in r:
                cache[sh] = (float(r["t_ai_bge3"]), float(r["t_pr_bge3"]), e64[oi].astype(np.float16))
    return cache


def _mine_minimal_cf_pairs(
    targeted_rows: list[dict[str, Any]],
    rng: random.Random,
    max_per_mode: int = 400,
) -> list[dict[str, Any]]:
    """Builds clean length-matched human-vs-AI minimal counterfactual pairs from verified non-blocked rows."""
    ai_all = [r for r in targeted_rows if r["y_ai"] >= 0.75 and 10 <= len(r["text"]) <= 180]
    ai_camo = [
        r
        for r in targeted_rows
        if r["y_ai"] >= 0.75
        and r.get("slice_tag", "").startswith("sliceI_ai_template_camo")
        and _RE_EMOJI_BRACKET.search(r["text"])
        and 8 <= len(r["text"]) <= 120
    ]
    hu_space = [r for r in targeted_rows if r["y_ai"] <= 0.20 and r.get("slice_tag") == "sliceG_cjk_space_hu"]
    hu_prompt = [r for r in targeted_rows if r["y_ai"] <= 0.20 and r.get("slice_tag") == "sliceH_prompt_inj_roast_hu"]
    hu_tech = [r for r in targeted_rows if r["y_ai"] <= 0.20 and r.get("slice_tag") == "sliceA_tech_hu" and len(r["text"]) >= 25]
    hu_emoji = [
        r
        for r in targeted_rows
        if r["y_ai"] <= 0.20 and _RE_EMOJI_BRACKET.search(r["text"]) and 8 <= len(r["text"]) <= 120
    ]

    def _pair_by_len(
        hu_pool: list[dict[str, Any]],
        ai_pool: list[dict[str, Any]],
        mode: str,
        weight: float,
        limit: int,
    ) -> list[dict[str, Any]]:
        if not hu_pool or not ai_pool:
            return []
        ai_buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for a in ai_pool:
            ai_buckets[len(a["text"]) // 10].append(a)
        for b in ai_buckets.values():
            rng.shuffle(b)
        hu_shuf = list(hu_pool)
        rng.shuffle(hu_shuf)
        pairs: list[dict[str, Any]] = []
        used_ai: set[str] = set()
        for h in hu_shuf:
            if len(pairs) >= limit:
                break
            lh = len(h["text"])
            bk = lh // 10
            cand = None
            for db in (0, -1, 1, -2, 2):
                lst = ai_buckets.get(bk + db)
                if not lst:
                    continue
                for a in lst:
                    if a["sha16"] not in used_ai and abs(len(a["text"]) - lh) <= max(8, int(0.30 * lh)):
                        cand = a
                        break
                if cand is not None:
                    break
            if cand is None:
                continue
            used_ai.add(cand["sha16"])
            pairs.append({
                "ai_text": cand["text"],
                "human_text": h["text"],
                "pair_weight": float(weight),
                "mode": mode,
            })
        return pairs

    out: list[dict[str, Any]] = []
    out.extend(_pair_by_len(hu_space, ai_all, "v204_cf_cjk_space", 1.45, max_per_mode))
    out.extend(_pair_by_len(hu_prompt, ai_all, "v204_cf_prompt_roast", 1.45, max_per_mode))
    out.extend(_pair_by_len(hu_tech, ai_all, "v204_cf_tech_struct", 1.30, max_per_mode))
    out.extend(_pair_by_len(hu_emoji, ai_camo, "v204_cf_camo_emoji", 1.35, min(max_per_mode, len(ai_camo))))
    return out


def main() -> None:
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    ap = argparse.ArgumentParser(description="Build MeguvizCAC v2.0.4 Zero-Leakage BGE-M3 Colab Pack")
    ap.add_argument("--repo-root", type=Path, default=Path(r"d:\DevArea\MeguvizModel"))
    ap.add_argument("--v203-data-dir", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v203_colab_pack\data"))
    ap.add_argument("--out-dir", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v204_colab_pack\data"))
    ap.add_argument("--cal-vidguard", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v180_upload_pack\v180_cal_vidguard_40k.jsonl.gz"))
    ap.add_argument("--stage3-ckpt", type=Path, default=Path(r"C:\Users\Administrator\Downloads\stage3_bridge_bge_m3_best.pt"))
    ap.add_argument("--bge-max-bs", type=int, default=96)
    ap.add_argument("--bge-max-tok", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=20262040)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    duckdb_path = args.repo_root / "master-db" / "meguviz_unified_corpus.duckdb"

    # 1. Build strict 5-way + 23-traps frozen zero-leakage blocklist
    per_suite_block, blk_sha, blk_norm, blk_vid = _build_5way_plus_traps_blocklist(
        args.repo_root, args.cal_vidguard, duckdb_path
    )
    print(
        f"[v2.0.4-Pack] 5-way+traps blocklist loaded: {len(blk_sha):,} hashes, "
        f"{len(blk_norm):,} norm keys, {len(blk_vid):,} video_ids ({len(per_suite_block)} suites)",
        flush=True,
    )

    def _blocked(raw_t: str, can_t: str, vid: str = "") -> bool:
        if vid and vid in blk_vid:
            return True
        if text_sha16_v140(raw_t) in blk_sha or text_sha16_v140(can_t) in blk_sha:
            return True
        if _norm_key(raw_t) in blk_norm or _norm_key(can_t) in blk_norm:
            return True
        return False

    # Load DuckDB sample_id -> video_id lookup once
    con = duckdb.connect(str(duckdb_path), read_only=True)
    sid_to_vid: dict[str, str] = {}
    for sid, vid in con.execute("SELECT sample_id, video_id FROM samples WHERE video_id IS NOT NULL").fetchall():
        vid_s = str(vid or "").strip()
        if sid and vid_s:
            sid_to_vid[str(sid)] = vid_s

    # 2. Collect Targeted Pack (v2.0.3 diamond core + 4 surgical v2.0.4 slices)
    targeted_rows: list[dict[str, Any]] = []
    seen_tgt_sha: set[str] = set()
    seen_tgt_norm: set[str] = set()
    slice_counts: Counter = Counter()

    def _try_add_targeted(
        raw_text: str,
        y_ai: float,
        y_pr: float,
        has_pr: float,
        slice_tag: str,
        video_id: str = "",
        tier: str = "T0_DIAMOND_GOLD",
        trust_weight: float = 1.20,
        sub4: int = -1,
        r0_focus: bool = False,
    ) -> bool:
        raw_s = str(raw_text or "").strip()
        if len(raw_s) < 2 or "\ufffd" in raw_s:
            return False
        cl = canonicalize_zero_pii_v150(raw_s)[0]
        if len(cl) < 2:
            return False
        vid_s = str(video_id or "").strip()
        if _blocked(raw_s, cl, vid_s):
            return False
        sh = text_sha16_v140(cl)
        nk = _norm_key(cl)
        if sh in seen_tgt_sha or nk in seen_tgt_norm:
            return False
        seen_tgt_sha.add(sh)
        seen_tgt_norm.add(nk)
        targeted_rows.append({
            "text": cl,
            "sha16": sh,
            "video_id": vid_s,
            "y_ai": float(y_ai),
            "y_pr": float(y_pr),
            "has_ai": 1.0,
            "has_pr": float(has_pr),
            "epistemic_tier": tier,
            "trust_weight": float(trust_weight),
            "slice_tag": slice_tag,
            "sub4": int(sub4),
            "r0_focus": int(r0_focus),
        })
        slice_counts[slice_tag] += 1
        return True

    # 2A. v186 Pack L + batch3 + reaudit delta
    packL_path = args.repo_root / "v123-sibling-delta" / "delta_v186_ext_packL_batch3_and_reaudit.jsonl.gz"
    packL_tag_map = {
        "v186_ext_packL_batch3_wild_ai_gold": ("v186_packL_wild_ai", 1.35, False),
        "v186_ext_packL_batch3_wild_human_purified_gold": ("v186_packL_purified_hu", 1.45, True),
        "v186_ext_packL_override_goldtier": ("v186_packL_reaudit_override", 1.45, True),
        "v186_ext_packL_t1_diamond_upgraded_gold": ("v186_packL_t1_upgrade", 1.35, False),
    }
    if packL_path.is_file():
        with gzip.open(packL_path, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("text_only_verifiable") is False:
                    continue
                ya = float(r.get("ai_score", 0.0)) / 100.0
                if 0.30 < ya < 0.70:
                    continue
                yp = float(r.get("promo_score", 0.0)) / 100.0
                sid = str(r.get("sample_id") or "")
                vid = str((r.get("bucket_meta") or {}).get("video_id") or r.get("video_id") or sid_to_vid.get(sid, "")).strip()
                st_raw = str(r.get("source_tag") or "")
                s_tag, s_tw, s_r0f = packL_tag_map.get(st_raw, ("v186_packL_other", 1.35, False))
                _try_add_targeted(
                    r.get("text", ""),
                    ya,
                    yp,
                    1.0 if r.get("has_promo", True) else 0.0,
                    slice_tag=s_tag,
                    video_id=vid,
                    tier="T0_DIAMOND_GOLD",
                    trust_weight=s_tw,
                    r0_focus=s_r0f or (ya <= 0.20),
                )

    # 2B. Prior v184 & v185 3-Judge diamond overrides
    for fn, w_ov in (
        ("delta_v184_committee_3judge_overrides.jsonl.gz", 1.35),
        ("delta_v185_ext_packK_overrides.jsonl.gz", 1.35),
    ):
        p = args.repo_root / "v123-sibling-delta" / fn
        if p.is_file():
            with gzip.open(p, "rt", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("text_only_verifiable") is False:
                        continue
                    ya = float(r.get("ai_score", 0.0)) / 100.0
                    if 0.30 < ya < 0.70:
                        continue
                    yp = float(r.get("promo_score", 0.0)) / 100.0
                    sid = str(r.get("sample_id") or "")
                    vid = str(r.get("video_id") or sid_to_vid.get(sid, "")).strip()
                    _try_add_targeted(
                        r.get("text", ""),
                        ya,
                        yp,
                        1.0 if r.get("has_promo", True) else 0.0,
                        slice_tag="v184_v185_diamond",
                        video_id=vid,
                        tier="T0_DIAMOND_GOLD",
                        trust_weight=w_ov,
                        r0_focus=(ya <= 0.20),
                    )

    # 2C. Query v13 DuckDB `v_clean_train_active` (TWO passes: Pass 1 = high-priority surgical v2.0.4 slices, Pass 2 = core A..F)
    db_rows = con.execute("""
        SELECT text, video_id, cohort, origin_type, eff_origin_6way, epistemic_tier,
               trust_weight, eff_ai_score, has_promo_label, eff_promo_score, eff_promo_type,
               is_hybrid_mixed, has_quoted_ai, text_len, era_bucket, source_db
        FROM v_clean_train_active
        WHERE is_eval_frozen = 0
          AND epistemic_tier IN ('T0_DIAMOND_GOLD', 'T1_VERIFIED_CLEAN')
          AND eff_ai_score IS NOT NULL
          AND (eff_ai_score >= 70.0 OR eff_ai_score <= 25.0)
    """).fetchall()
    con.close()
    rng.shuffle(db_rows)

    caps_v204_surgical = {
        "sliceG_cjk_space_hu_multi": 900,
        "sliceG_cjk_space_hu_clean": 2300,
        "sliceH_prompt_inj_roast_hu_t0": 2200,
        "sliceH_prompt_inj_roast_hu_banter": 1200,
        "sliceI_ai_camo_emoji": 1200,
        "sliceI_ai_short_template": 1200,
    }
    caps_core = {
        "sliceF_anti_fp_armor_hu": 2200,
        "sliceA_bot_ai": 2000,
        "sliceA_tech_hu": 4200,
        "sliceB_short_ai": 2200,
        "sliceB_short_hu": 4000,
        "sliceC_hybrid_ai": 1400,
        "sliceC_quoted_hu": 1500,
        "sliceC_long_ai": 1800,
        "sliceC_long_hu": 1500,
        "sliceD_armor_hu": 5000,
        "sliceE_q2_ai_promo": 1500,
        "sliceE_q3_hu_promo": 2600,
    }
    if args.smoke_test:
        caps_v204_surgical = {k: 12 for k in caps_v204_surgical}
        caps_core = {k: 12 for k in caps_core}

    cur = Counter()
    db4_filtered_cnt = 0
    clean_db_rows: list[tuple] = []

    # Pass 1: Prioritize rare surgical v2.0.4 targets first so they are never starved by broad slices!
    for row_t in db_rows:
        (txt, vid, cohort, origin_t, orig6, tier, tw, ai_sc, has_pr_f, pr_sc, pr_type, is_hyb, has_qai, tlen, era_b, src_db) = row_t
        s = str(txt or "")
        if "\ufffd" in s:
            db4_filtered_cnt += 1
            continue
        if src_db == "db4_synth_v04_250k" and _RE_DB4_RESIDUAL.search(s):
            db4_filtered_cnt += 1
            continue
        clean_db_rows.append(row_t)

        ya = float(ai_sc) / 100.0
        hp = 1.0 if (has_pr_f and pr_sc is not None) else 0.0
        yp = float(pr_sc) / 100.0 if (hp > 0.5 and pr_sc is not None) else 0.0
        is_ai = ya >= 0.70
        is_hu = ya <= 0.20
        tl = int(tlen or len(s))
        tw_f = float(tw or 1.0)
        vid_s = str(vid or "").strip()

        # (a) Multi-gap CJK-space verified real_bili Humans (exact H02_space regime!)
        if is_hu and origin_t == "real_bili" and 10 <= tl <= 140 and _RE_CJK_SPACE_MULTI.search(s):
            if cur["sliceG_cjk_space_hu_multi"] < caps_v204_surgical["sliceG_cjk_space_hu_multi"]:
                if _try_add_targeted(s, ya, yp, hp, "sliceG_cjk_space_hu", vid_s, tier, max(tw_f, 1.50), r0_focus=True):
                    cur["sliceG_cjk_space_hu_multi"] += 1
                    continue

        # (b) T0/T1 Prompt-injection jokes & AI-roasting verified real_bili Humans
        if is_hu and origin_t == "real_bili" and tier == "T0_DIAMOND_GOLD" and _RE_PROMPT_INJ_ROAST.search(s):
            if cur["sliceH_prompt_inj_roast_hu_t0"] < caps_v204_surgical["sliceH_prompt_inj_roast_hu_t0"]:
                if _try_add_targeted(s, ya, yp, hp, "sliceH_prompt_inj_roast_hu", vid_s, tier, max(tw_f, 1.50), r0_focus=True):
                    cur["sliceH_prompt_inj_roast_hu_t0"] += 1
                    continue

        # (d1) Real Bilibili AI CamoEmoji (bracket emojis `[doge]` etc.) — take ALL non-blocked real_bili first!
        if is_ai and origin_t == "real_bili" and tl <= 90 and _RE_EMOJI_BRACKET.search(s):
            if cur["sliceI_ai_camo_emoji"] < caps_v204_surgical["sliceI_ai_camo_emoji"]:
                if _try_add_targeted(s, ya, yp, hp, "sliceI_ai_template_camo", vid_s, tier, max(tw_f, 1.35), r0_focus=True):
                    cur["sliceI_ai_camo_emoji"] += 1
                    continue

        # (d2) Real Bilibili short AI Templates (fishing/mousepad/praise/recap)
        if is_ai and origin_t == "real_bili" and 8 <= tl <= 55 and _RE_AI_TEMPLATE.search(s):
            if cur["sliceI_ai_short_template"] < caps_v204_surgical["sliceI_ai_short_template"]:
                if _try_add_targeted(s, ya, yp, hp, "sliceI_ai_template_camo", vid_s, tier, max(tw_f, 1.35), r0_focus=True):
                    cur["sliceI_ai_short_template"] += 1
                    continue

    # Pass 2: Top up remaining surgical caps (single-gap CJK space human, T1 prompt-inj/banter human, synth CamoEmoji/Templates) + Core A..F
    extra_hu_reserve: list[tuple] = []
    for row_t in clean_db_rows:
        (txt, vid, cohort, origin_t, orig6, tier, tw, ai_sc, has_pr_f, pr_sc, pr_type, is_hyb, has_qai, tlen, era_b, src_db) = row_t
        s = str(txt or "")
        ya = float(ai_sc) / 100.0
        hp = 1.0 if (has_pr_f and pr_sc is not None) else 0.0
        yp = float(pr_sc) / 100.0 if (hp > 0.5 and pr_sc is not None) else 0.0
        is_ai = ya >= 0.70
        is_hu = ya <= 0.25
        tl = int(tlen or len(s))
        tw_f = float(tw or 1.0)
        vid_s = str(vid or "").strip()

        # Top up surgical slices first
        if (
            is_hu
            and ya <= 0.20
            and origin_t == "real_bili"
            and 10 <= tl <= 120
            and _RE_CJK_SPACE_ANY.search(s)
            and (s.count("，") + s.count("。")) <= 1
            and cur["sliceG_cjk_space_hu_clean"] < caps_v204_surgical["sliceG_cjk_space_hu_clean"]
        ):
            if _try_add_targeted(s, ya, yp, hp, "sliceG_cjk_space_hu", vid_s, tier, max(tw_f, 1.45), r0_focus=True):
                cur["sliceG_cjk_space_hu_clean"] += 1
                continue
        if (
            is_hu
            and ya <= 0.20
            and origin_t == "real_bili"
            and (_RE_PROMPT_INJ_ROAST.search(s) or (12 <= tl <= 110 and _RE_MEME_BANTER_SHARP.search(s)))
            and cur["sliceH_prompt_inj_roast_hu_banter"] < caps_v204_surgical["sliceH_prompt_inj_roast_hu_banter"]
        ):
            if _try_add_targeted(s, ya, yp, hp, "sliceH_prompt_inj_roast_hu", vid_s, tier, max(tw_f, 1.40), r0_focus=True):
                cur["sliceH_prompt_inj_roast_hu_banter"] += 1
                continue
        if (
            is_ai
            and 8 <= tl <= 70
            and (_RE_EMOJI_BRACKET.search(s) or _RE_UNICODE_EMOJI.search(s))
            and cur["sliceI_ai_camo_emoji"] < caps_v204_surgical["sliceI_ai_camo_emoji"]
        ):
            if _try_add_targeted(s, ya, yp, hp, "sliceI_ai_template_camo", vid_s, tier, max(tw_f, 1.30), r0_focus=True):
                cur["sliceI_ai_camo_emoji"] += 1
                continue
        if (
            is_ai
            and 8 <= tl <= 50
            and _RE_AI_TEMPLATE.search(s)
            and cur["sliceI_ai_short_template"] < caps_v204_surgical["sliceI_ai_short_template"]
        ):
            if _try_add_targeted(s, ya, yp, hp, "sliceI_ai_template_camo", vid_s, tier, max(tw_f, 1.30), r0_focus=True):
                cur["sliceI_ai_short_template"] += 1
                continue

        # Core v2.0.3 slices (with expanded structured technical human sliceA_tech_hu!)
        if is_hu and ya <= 0.20 and origin_t == "real_bili" and _RE_ANTI_FP_ARMOR.search(s) and cur["sliceF_anti_fp_armor_hu"] < caps_core["sliceF_anti_fp_armor_hu"]:
            if _try_add_targeted(s, ya, yp, hp, "sliceF_anti_fp_armor_hu", vid_s, tier, max(tw_f, 1.35), r0_focus=True):
                cur["sliceF_anti_fp_armor_hu"] += 1
        elif (is_hyb == 1 or orig6 == "Human-Assisted") and is_ai and cur["sliceC_hybrid_ai"] < caps_core["sliceC_hybrid_ai"]:
            if _try_add_targeted(s, ya, yp, hp, "sliceC_hybrid_ai", vid_s, tier, max(tw_f, 1.30)):
                cur["sliceC_hybrid_ai"] += 1
        elif has_qai == 1 and is_hu and cur["sliceC_quoted_hu"] < caps_core["sliceC_quoted_hu"]:
            if _try_add_targeted(s, ya, yp, hp, "sliceC_quoted_hu", vid_s, tier, max(tw_f, 1.30), r0_focus=True):
                cur["sliceC_quoted_hu"] += 1
        elif is_ai and hp > 0.5 and yp >= 0.65 and cur["sliceE_q2_ai_promo"] < caps_core["sliceE_q2_ai_promo"]:
            if _try_add_targeted(s, ya, yp, 1.0, "sliceE_q2_ai_promo", vid_s, tier, max(tw_f, 1.25)):
                cur["sliceE_q2_ai_promo"] += 1
        elif is_hu and hp > 0.5 and yp >= 0.65 and cur["sliceE_q3_hu_promo"] < caps_core["sliceE_q3_hu_promo"]:
            if _try_add_targeted(s, ya, yp, 1.0, "sliceE_q3_hu_promo", vid_s, tier, max(tw_f, 1.25)):
                cur["sliceE_q3_hu_promo"] += 1
        elif is_ai and (orig6 == "Script-Plugin-Bot" or _RE_LEAK_BOT.search(s)) and cur["sliceA_bot_ai"] < caps_core["sliceA_bot_ai"]:
            if _try_add_targeted(s, ya, yp, hp, "sliceA_bot_ai", vid_s, tier, max(tw_f, 1.25)):
                cur["sliceA_bot_ai"] += 1
        elif is_ai and 10 <= tl <= 65 and (cohort == "bili" or orig6 in ("Autonomous-Persona-Agent", "Coordinated-Latent-Cluster") or _RE_EMOJI_BRACKET.search(s)) and cur["sliceB_short_ai"] < caps_core["sliceB_short_ai"]:
            if _try_add_targeted(s, ya, yp, hp, "sliceB_short_ai", vid_s, tier, max(tw_f, 1.25)):
                cur["sliceB_short_ai"] += 1
        elif is_hu and 10 <= tl <= 65 and cur["sliceB_short_hu"] < caps_core["sliceB_short_hu"]:
            if _try_add_targeted(s, ya, yp, hp, "sliceB_short_hu", vid_s, tier, tw_f):
                cur["sliceB_short_hu"] += 1
        elif is_ai and tl >= 180 and cur["sliceC_long_ai"] < caps_core["sliceC_long_ai"]:
            if _try_add_targeted(s, ya, yp, hp, "sliceC_long_ai", vid_s, tier, tw_f):
                cur["sliceC_long_ai"] += 1
        elif is_hu and ya <= 0.20 and origin_t == "real_bili" and tl >= 22 and _RE_TECH_STRUCT_HU.search(s) and cur["sliceA_tech_hu"] < caps_core["sliceA_tech_hu"]:
            if _try_add_targeted(s, ya, yp, hp, "sliceA_tech_hu", vid_s, tier, max(tw_f, 1.35), r0_focus=True):
                cur["sliceA_tech_hu"] += 1
        elif is_hu and tl >= 180 and cur["sliceC_long_hu"] < caps_core["sliceC_long_hu"]:
            if _try_add_targeted(s, ya, yp, hp, "sliceC_long_hu", vid_s, tier, tw_f):
                cur["sliceC_long_hu"] += 1
        elif is_hu and tl >= 22 and (_RE_BANTER_ARMOR.search(s) or cohort in ("bili", "v04_1m")) and cur["sliceD_armor_hu"] < caps_core["sliceD_armor_hu"]:
            if _try_add_targeted(s, ya, yp, hp, "sliceD_armor_hu", vid_s, tier, tw_f, r0_focus=bool(_RE_BANTER_ARMOR.search(s))):
                cur["sliceD_armor_hu"] += 1
        elif is_hu and origin_t == "real_bili" and tier == "T0_DIAMOND_GOLD" and len(extra_hu_reserve) < 8000:
            extra_hu_reserve.append((s, ya, yp, hp, vid_s, tier, tw_f))

        if (
            all(cur[k] >= v for k, v in caps_v204_surgical.items())
            and all(cur[k] >= v for k, v in caps_core.items())
            and len(extra_hu_reserve) >= 2000
        ):
            break

    # 2D. Top up from external sibling packs (same proven balance)
    ext_packs = [
        ("sliceC_hybrid_ai", args.repo_root / "v123-sibling-delta" / "delta_v16_packH_gen_symmetric_sandwich_and_quoted.jsonl.gz", 900),
        ("sliceB_short_ai", args.repo_root / "v123-sibling-delta" / "delta_v16_packI_gen_short_ai_and_scriptbot.jsonl.gz", 1000),
        ("sliceE_q2_ai_promo", args.repo_root / "v123-sibling-delta" / "delta_v16_packJ_gen_q2_and_long_ai.jsonl.gz", 700),
        ("sliceD_armor_hu", args.repo_root / "v123-sibling-delta" / "delta_ext_v150_packG_long66c_modern_fp_armor_gold.jsonl.gz", 1200),
    ]
    for st_tag, ep, lim in ext_packs:
        if args.smoke_test:
            lim = 8
        if ep.is_file():
            taken = 0
            with gzip.open(ep, "rt", encoding="utf-8") as f:
                ext_all = [json.loads(l) for l in f if l.strip()]
            rng.shuffle(ext_all)
            for r in ext_all:
                ya = float(r.get("y_ai", r.get("ai_score", 0.0)))
                if ya > 1.0:
                    ya /= 100.0
                if 0.30 < ya < 0.70:
                    continue
                yp = float(r.get("y_pr", r.get("promo_score", 0.0)))
                if yp > 1.0:
                    yp /= 100.0
                hp = float(r.get("has_pr", 1.0 if yp >= 0.5 else 0.0))
                if _try_add_targeted(
                    r.get("text", ""), ya, yp, hp, f"{st_tag}_ext", str(r.get("video_id", "")),
                    "T0_DIAMOND_GOLD", 1.15, r0_focus=(ya <= 0.20),
                ):
                    taken += 1
                    if taken >= lim:
                        break

    # Ensure verified Human share >= 58% for strong FP-tail armor without hurting recall
    n_ai_tgt = sum(1 for r in targeted_rows if r["y_ai"] >= 0.5)
    n_hu_tgt = sum(1 for r in targeted_rows if r["y_ai"] < 0.5)
    hu_target_min = int(math.ceil(n_ai_tgt * 1.40))
    for item in extra_hu_reserve:
        if n_hu_tgt >= hu_target_min:
            break
        s, ya, yp, hp, vid_s, tier, tw_f = item
        if _try_add_targeted(s, ya, yp, hp, "sliceD_armor_hu_bal", vid_s, tier, tw_f):
            n_hu_tgt += 1

    rng.shuffle(targeted_rows)
    for idx, r in enumerate(targeted_rows):
        r["_orig_idx"] = idx
    print(
        f"[v2.0.4-Pack] Targeted pack built: {len(targeted_rows):,} rows "
        f"(AI={n_ai_tgt:,}, HU={n_hu_tgt:,}, HU%={100.0*n_hu_tgt/max(1,len(targeted_rows)):.1f}%, "
        f"db4_filtered={db4_filtered_cnt:,}) | slices={dict(slice_counts)}",
        flush=True,
    )

    # 3. Reuse & verify unchanged 64K Replay Pool + Emb64 from v2.0.3 (strictly checking 5-way+traps blocklist!)
    v203_rep_p = args.v203_data_dir / "v203_replay_clean_64k.jsonl.gz"
    v203_rep_e = args.v203_data_dir / "v203_replay_emb64.npy"
    assert v203_rep_p.is_file() and v203_rep_e.is_file(), f"Missing v2.0.3 replay files in {args.v203_data_dir}"
    v203_e64_arr = np.load(v203_rep_e)
    replay_rows: list[dict[str, Any]] = []
    replay_keep_idx: list[int] = []
    rep_dropped_blk = 0
    with gzip.open(v203_rep_p, "rt", encoding="utf-8") as rf:
        for i, line in enumerate(rf):
            if args.smoke_test and len(replay_rows) >= 240:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            cl = str(r.get("text") or "").strip()
            vid_s = str(r.get("video_id") or "").strip()
            if not cl or _blocked(cl, cl, vid_s):
                rep_dropped_blk += 1
                continue
            oi = int(r.get("_orig_idx", i))
            r["_orig_idx"] = len(replay_rows)
            replay_rows.append(r)
            replay_keep_idx.append(oi)
    rep_emb64 = v203_e64_arr[np.asarray(replay_keep_idx, dtype=np.int64)].astype(np.float16)
    print(
        f"[v2.0.4-Pack] Reused v2.0.3 Replay: {len(replay_rows):,} rows (dropped_new_blocklist={rep_dropped_blk})",
        flush=True,
    )

    # 4. BGE-M3 Scoring on Targeted Pack (reusing cached v2.0.3 BGE-M3 scores/emb64 for unchanged rows!)
    bge_cache = _load_v203_bge_cache(args.v203_data_dir)
    tgt_emb64 = np.zeros((len(targeted_rows), 64), dtype=np.float16)
    need_bge_idx: list[int] = []
    cache_hits = 0
    for i, r in enumerate(targeted_rows):
        hit = bge_cache.get(r["sha16"])
        if hit is not None:
            b_ai, b_pr, e_vec = hit
            r["t_ai_bge3"] = round(b_ai, 5)
            r["t_pr_bge3"] = round(b_pr, 5)
            r["t_ai_blend"] = round(b_ai, 5)
            tgt_emb64[i] = e_vec
            cache_hits += 1
        else:
            need_bge_idx.append(i)
    print(
        f"[v2.0.4-BGE-M3] Cache hits={cache_hits:,}/{len(targeted_rows):,} | need live BGE-M3 scoring={len(need_bge_idx):,}",
        flush=True,
    )

    if need_bge_idx:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        ck = torch.load(args.stage3_ckpt, map_location="cpu", weights_only=True)
        hf_name = str(ck.get("hf_name", "BAAI/bge-m3"))
        arch_type = str(ck.get("arch_type", "encoder"))
        k_t = int(ck.get("k_teachers", 6))
        tok_bge = AutoTokenizer.from_pretrained(hf_name, use_fast=True)
        m_bge = PrismStudentModelV200(
            hf_name, arch_type=arch_type, ft_mode="full", k_teachers=k_t,
            load_dtype=torch.float32, smoke_tiny=False,
        ).to(device)
        m_bge.load_trainable_state_dict(ck["trainable_state_dict"])
        prefix_ids = _get_cached_prefix_ids(tok_bge, arch_type)
        print(f"[v2.0.4-BGE-M3] Loaded {hf_name} ({args.stage3_ckpt.name}, K={k_t}) on {device} ({amp_dtype})", flush=True)

        raw_ai_new, raw_pr_new, emb64_new = _predict_prism_async(
            m_bge,
            tok_bge,
            [targeted_rows[i]["text"] for i in need_bge_idx],
            device,
            max_len=384,
            head_len=256,
            amp_dtype=amp_dtype,
            prefix_ids=prefix_ids,
            max_tokens=args.bge_max_tok,
            max_bs=args.bge_max_bs,
            return_emb64=True,
            log_tag="BGE-M3-v204-New",
        )
        temp_ai_bge, temp_pr_bge = 0.95, 0.90
        for k_pos, i_row in enumerate(need_bge_idx):
            b_ai = float(np.clip(raw_ai_new[k_pos] / temp_ai_bge, -10.0, 10.0))
            b_pr = float(np.clip(raw_pr_new[k_pos] / temp_pr_bge, -10.0, 10.0))
            targeted_rows[i_row]["t_ai_bge3"] = round(b_ai, 5)
            targeted_rows[i_row]["t_pr_bge3"] = round(b_pr, 5)
            targeted_rows[i_row]["t_ai_blend"] = round(b_ai, 5)
            tgt_emb64[i_row] = emb64_new[k_pos].astype(np.float16)

        del m_bge
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Apply BGE-M3 T0/FP-armor conflict mute guard so older teachers NEVER fight verified hard human / new gold
    bge_t0_conflict_muted = 0
    _mute_prefixes = (
        "v186_packL",
        "v184_v185_diamond",
        "sliceF_anti_fp_armor_hu",
        "sliceG_cjk_space_hu",
        "sliceH_prompt_inj_roast_hu",
        "sliceA_tech_hu",
        "sliceI_ai_template_camo",
    )
    for r in targeted_rows:
        b_ai = float(r["t_ai_bge3"])
        st = str(r.get("slice_tag") or "")
        is_t0 = r.get("epistemic_tier") == "T0_DIAMOND_GOLD"
        is_fp_armor_slice = st in ("sliceG_cjk_space_hu", "sliceH_prompt_inj_roast_hu", "sliceF_anti_fp_armor_hu")
        if (is_t0 or is_fp_armor_slice) and st.startswith(_mute_prefixes) and abs(float(expit(b_ai)) - float(r["y_ai"])) > 0.45:
            r["has_teacher"] = 0.0
            bge_t0_conflict_muted += 1
        else:
            r["has_teacher"] = 1.0
    print(f"[v2.0.4-Pack] BGE-M3 conflict muted rows: {bge_t0_conflict_muted:,}", flush=True)

    # 5. Export CF pairs: base sibling pairs (up to 4,000) + NEW rule-mined v2.0.4 minimal pairs (up to 1,500)
    cf_out: list[dict[str, Any]] = []
    cf_src = args.repo_root / "v122-sibling-datafactory" / "sibling_v13_v08_pack3_C_counterfactual_pairs.jsonl.gz"
    if cf_src.is_file():
        with gzip.open(cf_src, "rt", encoding="utf-8") as cf_f:
            cf_raw = [json.loads(l) for l in cf_f if l.strip()]
        rng.shuffle(cf_raw)
        for r in cf_raw:
            bm = r.get("bucket_meta") or {}
            mode = str(bm.get("counterfactual_mode") or r.get("mode") or "")
            if mode == "sandwich_hybrid_span":
                continue
            at = str(bm.get("ai_text") or r.get("ai_text") or "").strip()
            ht = str(bm.get("human_text") or r.get("human_text") or "").strip()
            if len(at) < 16 or len(ht) < 10:
                continue
            ac, hc = canonicalize_zero_pii_v150(at)[0], canonicalize_zero_pii_v150(ht)[0]
            if len(ac) < 16 or len(hc) < 10 or _blocked(at, ac) or _blocked(ht, hc):
                continue
            pw = float(bm.get("pair_weight", r.get("pair_weight", 1.15)))
            cf_out.append({"ai_text": ac, "human_text": hc, "pair_weight": pw, "mode": mode})
            if len(cf_out) >= (48 if args.smoke_test else 4000):
                break

    mined_cf = _mine_minimal_cf_pairs(targeted_rows, rng, max_per_mode=8 if args.smoke_test else 400)
    cf_out.extend(mined_cf)
    rng.shuffle(cf_out)
    cf_mode_counts = Counter(x["mode"] for x in cf_out)
    print(f"[v2.0.4-Pack] CF pairs total={len(cf_out):,} (newly mined={len(mined_cf):,}) | modes={dict(cf_mode_counts)}", flush=True)

    # 6. Reuse & verify Meta11 training set from v2.0.3 (strictly checking 5-way+traps blocklist!)
    v203_m11_p = args.v203_data_dir / "v203_meta11_train.jsonl.gz"
    assert v203_m11_p.is_file(), f"Missing {v203_m11_p}"
    meta11_rows: list[dict[str, Any]] = []
    meta11_vids: set[str] = set()
    m11_dropped = 0
    with gzip.open(v203_m11_p, "rt", encoding="utf-8") as mf:
        for line in mf:
            if not line.strip():
                continue
            r = json.loads(line)
            cl = str(r.get("text") or "").strip()
            vid_s = str(r.get("video_id") or "").strip()
            if not cl or _blocked(cl, cl, vid_s):
                m11_dropped += 1
                continue
            meta11_rows.append(r)
            if vid_s:
                meta11_vids.add(vid_s)
    print(f"[v2.0.4-Pack] Reused Meta11 rows={len(meta11_rows):,} ({len(meta11_vids)} vids, dropped={m11_dropped})", flush=True)

    # 7. Write all packed artifacts
    p_tgt = args.out_dir / "v204_targeted_pack.jsonl.gz"
    p_tgt_e64 = args.out_dir / "v204_targeted_emb64.npy"
    p_rep = args.out_dir / "v204_replay_clean_64k.jsonl.gz"
    p_rep_e64 = args.out_dir / "v204_replay_emb64.npy"
    p_cf = args.out_dir / "v204_cf_pairs.jsonl.gz"
    p_m11 = args.out_dir / "v204_meta11_train.jsonl.gz"
    p_cal_dst = args.out_dir / "v180_cal_vidguard_40k.jsonl.gz"

    with gzip.open(p_tgt, "wt", encoding="utf-8") as f:
        for r in targeted_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.save(p_tgt_e64, np.asarray(tgt_emb64, dtype=np.float16))

    with gzip.open(p_rep, "wt", encoding="utf-8") as f:
        for r in replay_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.save(p_rep_e64, np.asarray(rep_emb64, dtype=np.float16))

    with gzip.open(p_cf, "wt", encoding="utf-8") as f:
        for r in cf_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with gzip.open(p_m11, "wt", encoding="utf-8") as f:
        for r in meta11_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if p_cal_dst.resolve() != args.cal_vidguard.resolve():
        shutil.copy2(args.cal_vidguard, p_cal_dst)

    # 8. Independent Reload 5-Way + Traps Zero-Leakage Audit
    overlap_audit: dict[str, dict[str, int]] = {}
    for pname, pfile in (("targeted", p_tgt), ("replay_64k", p_rep), ("cf_pairs", p_cf), ("meta11_train", p_m11)):
        shas_o, norms_o, vids_o = set(), set(), set()
        with gzip.open(pfile, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                for k in ("text", "ai_text", "human_text"):
                    if r.get(k):
                        sv = str(r[k])
                        shas_o.add(text_sha16_v140(sv))
                        norms_o.add(_norm_key(sv))
                if r.get("video_id"):
                    vids_o.add(str(r["video_id"]).strip())
        suite_hits: dict[str, int] = {}
        for sname, (b_sh, b_nk, b_vd) in per_suite_block.items():
            hits = len(shas_o & b_sh) + len(norms_o & b_nk) + len(vids_o & b_vd)
            suite_hits[sname] = hits
            assert hits == 0, f"ZERO-LEAKAGE VIOLATION: {pname} overlapped {hits} items with {sname}!"
        overlap_audit[pname] = suite_hits

    manifest = {
        "version": "v2.0.4-colab-pack",
        "smoke_test": bool(args.smoke_test),
        "bge_m3_ckpt": str(args.stage3_ckpt.name),
        "counts": {
            "targeted_pack": len(targeted_rows),
            "targeted_ai": sum(1 for r in targeted_rows if r["y_ai"] >= 0.5),
            "targeted_hu": sum(1 for r in targeted_rows if r["y_ai"] < 0.5),
            "targeted_r0_focus": sum(1 for r in targeted_rows if int(r.get("r0_focus", 0)) == 1),
            "replay_64k": len(replay_rows),
            "cf_pairs": len(cf_out),
            "cf_pairs_v204_mined": len(mined_cf),
            "meta11_rows": len(meta11_rows),
            "meta11_ai": sum(1 for r in meta11_rows if r["y_ai"] == 1),
            "meta11_mixed_vids": len(meta11_vids),
        },
        "reconciliation": {
            "db4_residual_filtered": db4_filtered_cnt,
            "bge_cache_hits": cache_hits,
            "bge_newly_scored": len(need_bge_idx),
            "bge_t0_conflict_muted": bge_t0_conflict_muted,
            "replay_dropped_new_blocklist": rep_dropped_blk,
            "meta11_dropped_new_blocklist": m11_dropped,
        },
        "targeted_slices": dict(slice_counts),
        "cf_modes": dict(cf_mode_counts),
        "zero_leakage_overlap_audit": overlap_audit,
        "sha256": {
            p.name: _sha256_file(p)
            for p in (p_tgt, p_tgt_e64, p_rep, p_rep_e64, p_cf, p_m11, p_cal_dst)
        },
        "sizes_mib": {
            p.name: round(p.stat().st_size / 1048576.0, 3)
            for p in (p_tgt, p_tgt_e64, p_rep, p_rep_e64, p_cf, p_m11, p_cal_dst)
        },
    }
    (args.out_dir / "v204_pack_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[v2.0.4-Pack DONE] 5-Way+Traps 0/0 overlap verified! Sizes MiB={manifest['sizes_mib']}", flush=True)


if __name__ == "__main__":
    main()
