"""Build Zero-Leakage Targeted & BGE-M3 Pre-Scored Data Pack for MeguvizCAC v2.0.3 Deep Post-Training.

Incorporates:
  - Newly mined sibling `v186 Pack L` (`delta_v186_ext_packL_batch3_and_reaudit.jsonl.gz`)
  - Updated `v13` DuckDB active corpus & residual db4 artifact suppression (`deep_db_audit_v13_report.json`)
  - FP-Armor counterfactual rebalancing (`sliceF_anti_fp_armor_hu` + >=50% verified Human balance)
  - Strict 5-Way Zero-Leakage Blocklist (`cal_vidguard`, `wild1271`, `god500`, `ojinjin v1..v3-hard`,
    plus DuckDB `is_eval_frozen=1` & `v186_packL_valtest_vid_quarantined`)
  - DuckDB-reconciled Stage-4B 64K replay pool (drops newly demoted T2/T3/frozen rows; syncs T0 flips)
  - BGE-M3 T0 conflict mute guard (`bge_t0_conflict_muted`) so older teachers never fight new diamond gold
  - Updated 5-Way Zero-Leakage Refreshed `Meta11` training set
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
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

_RE_LEAK_BOT = re.compile(
    r"<USER>|<ASSISTANT>|<SYSTEM>|已浏览\d+条视频|BGM：没认出来|［[^］]{1,12}］|"
    r"删除括号内容|502 agent|U\+2011|‑|❖|✧|❀|✦|♜|✎|☬|№|✙|✿|钓鱼|空军|鼠标垫|🤤"
)
_RE_TECH_BRACKET = re.compile(r"\[[^\]]+\]|\([^)]{3,30}\)|（[^）]{3,30}）|for |def |import |http|codex|error|stack")
_RE_EMOJI_BRACKET = re.compile(r"\[[^\]]{1,20}\]")
_RE_BANTER_ARMOR = re.compile(r"笑死|哈哈|牛啊|典中典|离谱|乐死|战锤|动漫|科普|排版|时间轴|原著|定型文|狗头|\[doge\]|\[吃瓜\]")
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


def _build_5way_blocklist(
    repo_root: Path,
    cal_vidguard: Path,
    duckdb_path: Path,
) -> tuple[dict[str, tuple[set[str], set[str], set[str]]], set[str], set[str], set[str]]:
    """Builds strict in-memory 5-way hash/norm/vid blocklists across ALL frozen eval suites + DuckDB frozen."""
    per_suite: dict[str, tuple[set[str], set[str], set[str]]] = {}

    def _add_text_and_vid(shas: set[str], norms: set[str], vids: set[str], raw: str, vid: str = "", sha_hint: str = "") -> None:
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

    _scan_jsonl("cal_vidguard", cal_vidguard)
    _scan_jsonl(
        "wild1271",
        repo_root / "v184-rubric-and-mining" / "wild_2026_12_1271_benchmark" / "wild1271_full.jsonl",
    )
    _scan_jsonl("god500", repo_root / "god-tier-500-standard" / "god_tier_500_super_standard.jsonl")

    showdown_dir = repo_root / "scratch" / "v180_eval"
    if str(showdown_dir) not in sys.path:
        sys.path.insert(0, str(showdown_dir))
    import run_v180_full_showdown as sd  # noqa: E402

    for alias in ("v1", "v2", "v3-real", "v3-hard"):
        _scan_jsonl(f"ojinjin_{alias}", Path(sd.oj_eval.BENCH_ALIASES[alias]), text_keys=("message", "text", "content"))

    # 5th way: DuckDB is_eval_frozen=1 + packL quarantined val/test overlap
    shas_5, norms_5, vids_5 = set(), set(), set()
    con = duckdb.connect(str(duckdb_path), read_only=True)
    for txt, vid in con.execute("SELECT text, video_id FROM samples WHERE is_eval_frozen = 1").fetchall():
        _add_text_and_vid(shas_5, norms_5, vids_5, str(txt or "").strip(), vid=str(vid or "").strip())
    con.close()

    q_packL = repo_root / "v184-rubric-and-mining" / "v186_external_gemini_packL" / "v186_packL_valtest_vid_quarantined_annotated.jsonl.gz"
    if q_packL.is_file():
        with gzip.open(q_packL, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                r = json.loads(s)
                _add_text_and_vid(
                    shas_5, norms_5, vids_5,
                    str(r.get("text") or "").strip(),
                    vid=str(r.get("video_id") or "").strip(),
                )
    per_suite["frozen_and_packL_quar"] = (shas_5, norms_5, vids_5)

    all_sha, all_norm, all_vid = set(), set(), set()
    for s_sha, s_nrm, s_vid in per_suite.values():
        all_sha |= s_sha
        all_norm |= s_nrm
        all_vid |= s_vid
    return per_suite, all_sha, all_norm, all_vid


def main() -> None:
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    ap = argparse.ArgumentParser(description="Build MeguvizCAC v2.0.3 Zero-Leakage BGE-M3 Colab Pack")
    ap.add_argument("--repo-root", type=Path, default=Path(r"d:\DevArea\MeguvizModel"))
    ap.add_argument("--out-dir", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v203_colab_pack\data"))
    ap.add_argument("--cal-vidguard", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v180_upload_pack\v180_cal_vidguard_40k.jsonl.gz"))
    ap.add_argument("--stage4b-pool", type=Path, default=Path(r"C:\Users\Administrator\Downloads\stage4b_bridge_mmbert_140m_pool.jsonl.gz"))
    ap.add_argument("--stage3-ckpt", type=Path, default=Path(r"C:\Users\Administrator\Downloads\stage3_bridge_bge_m3_best.pt"))
    ap.add_argument("--replay-target", type=int, default=64000)
    ap.add_argument("--bge-max-bs", type=int, default=96)
    ap.add_argument("--bge-max-tok", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=20262030)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    duckdb_path = args.repo_root / "master-db" / "meguviz_unified_corpus.duckdb"

    # 1. Build 5-way strict frozen zero-leakage blocklist
    per_suite_block, blk_sha, blk_norm, blk_vid = _build_5way_blocklist(args.repo_root, args.cal_vidguard, duckdb_path)
    print(f"[v2.0.3-Pack] 5-way blocklist loaded: {len(blk_sha):,} hashes, {len(blk_norm):,} norm keys, {len(blk_vid):,} video_ids", flush=True)

    def _blocked(raw_t: str, can_t: str, vid: str = "") -> bool:
        if vid and vid in blk_vid:
            return True
        if text_sha16_v140(raw_t) in blk_sha or text_sha16_v140(can_t) in blk_sha:
            return True
        if _norm_key(raw_t) in blk_norm or _norm_key(can_t) in blk_norm:
            return True
        return False

    # Load DuckDB sample lookups once: sid->vid & canonical/raw sha->latest status for Replay reconciliation
    con = duckdb.connect(str(duckdb_path), read_only=True)
    sid_to_vid: dict[str, str] = {}
    db_reconcile: dict[str, tuple[str, float | None, float | None, int, int, str]] = {}
    for sid, txt, vid, tier, ai_sc, pr_sc, has_pr_f, frz in con.execute(
        "SELECT sample_id, text, video_id, epistemic_tier, eff_ai_score, eff_promo_score, has_promo_label, is_eval_frozen FROM samples"
    ).fetchall():
        vid_s = str(vid or "").strip()
        if sid and vid_s:
            sid_to_vid[str(sid)] = vid_s
        raw_t = str(txt or "").strip()
        if raw_t:
            sh_r = text_sha16_v140(raw_t)
            rec = (
                str(tier or ""),
                float(ai_sc) if ai_sc is not None else None,
                float(pr_sc) if pr_sc is not None else None,
                1 if has_pr_f else 0,
                int(frz or 0),
                vid_s,
            )
            db_reconcile[sh_r] = rec
            cl_t = canonicalize_zero_pii_v150(raw_t)[0]
            if cl_t:
                db_reconcile[text_sha16_v140(cl_t)] = rec

    # 2. Collect Targeted Pack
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
        })
        slice_counts[slice_tag] += 1
        return True

    # 2A. Newly produced v186 Pack L + batch3 + reaudit delta (with DuckDB video_id join)
    packL_path = args.repo_root / "v123-sibling-delta" / "delta_v186_ext_packL_batch3_and_reaudit.jsonl.gz"
    packL_tag_map = {
        "v186_ext_packL_batch3_wild_ai_gold": ("v186_packL_wild_ai", 1.35),
        "v186_ext_packL_batch3_wild_human_purified_gold": ("v186_packL_purified_hu", 1.45),
        "v186_ext_packL_override_goldtier": ("v186_packL_reaudit_override", 1.45),
        "v186_ext_packL_t1_diamond_upgraded_gold": ("v186_packL_t1_upgrade", 1.35),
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
                s_tag, s_tw = packL_tag_map.get(st_raw, ("v186_packL_other", 1.35))
                _try_add_targeted(
                    r.get("text", ""), ya, yp, 1.0 if r.get("has_promo", True) else 0.0,
                    slice_tag=s_tag, video_id=vid, tier="T0_DIAMOND_GOLD", trust_weight=s_tw,
                )

    # 2B. Prior v184 & v185 3-Judge diamond overrides
    for fn, w_ov in (("delta_v184_committee_3judge_overrides.jsonl.gz", 1.35), ("delta_v185_ext_packK_overrides.jsonl.gz", 1.35)):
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
                        r.get("text", ""), ya, yp, 1.0 if r.get("has_promo", True) else 0.0,
                        slice_tag="v184_v185_diamond", video_id=vid, tier="T0_DIAMOND_GOLD", trust_weight=w_ov,
                    )

    # 2C. Query updated DuckDB `v_clean_train_active` for Slices A..F (with residual db4 artifact filter)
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
    rng.shuffle(db_rows)

    caps = {
        "sliceF_anti_fp_armor_hu": 2500,
        "sliceA_bot_ai": 2200,
        "sliceA_tech_hu": 3200,
        "sliceB_short_ai": 2500,
        "sliceB_short_hu": 4500,
        "sliceC_hybrid_ai": 1500,
        "sliceC_quoted_hu": 1500,
        "sliceC_long_ai": 2000,
        "sliceC_long_hu": 1500,
        "sliceD_armor_hu": 6000,
        "sliceE_q2_ai_promo": 1500,
        "sliceE_q3_hu_promo": 2800,
    }
    if args.smoke_test:
        caps = {k: 16 for k in caps}

    cur = Counter()
    extra_hu_reserve: list[tuple] = []
    db4_filtered_cnt = 0
    for row_t in db_rows:
        (txt, vid, cohort, origin_t, orig6, tier, tw, ai_sc, has_pr_f, pr_sc, pr_type, is_hyb, has_qai, tlen, era_b, src_db) = row_t
        s = str(txt or "")
        if "\ufffd" in s:
            db4_filtered_cnt += 1
            continue
        if src_db == "db4_synth_v04_250k" and _RE_DB4_RESIDUAL.search(s):
            db4_filtered_cnt += 1
            continue

        ya = float(ai_sc) / 100.0
        hp = 1.0 if (has_pr_f and pr_sc is not None) else 0.0
        yp = float(pr_sc) / 100.0 if (hp > 0.5 and pr_sc is not None) else 0.0
        is_ai = ya >= 0.70
        is_hu = ya <= 0.25
        tl = int(tlen or len(s))
        tw_f = float(tw or 1.0)
        vid_s = str(vid or "").strip()

        added = False
        if is_hu and ya <= 0.20 and origin_t == "real_bili" and _RE_ANTI_FP_ARMOR.search(s) and cur["sliceF_anti_fp_armor_hu"] < caps["sliceF_anti_fp_armor_hu"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceF_anti_fp_armor_hu", vid_s, tier, max(tw_f, 1.35))
            if added: cur["sliceF_anti_fp_armor_hu"] += 1
        elif (is_hyb == 1 or orig6 == "Human-Assisted") and is_ai and cur["sliceC_hybrid_ai"] < caps["sliceC_hybrid_ai"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceC_hybrid_ai", vid_s, tier, max(tw_f, 1.30))
            if added: cur["sliceC_hybrid_ai"] += 1
        elif has_qai == 1 and is_hu and cur["sliceC_quoted_hu"] < caps["sliceC_quoted_hu"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceC_quoted_hu", vid_s, tier, max(tw_f, 1.30))
            if added: cur["sliceC_quoted_hu"] += 1
        elif is_ai and hp > 0.5 and yp >= 0.65 and cur["sliceE_q2_ai_promo"] < caps["sliceE_q2_ai_promo"]:
            added = _try_add_targeted(s, ya, yp, 1.0, "sliceE_q2_ai_promo", vid_s, tier, max(tw_f, 1.25))
            if added: cur["sliceE_q2_ai_promo"] += 1
        elif is_hu and hp > 0.5 and yp >= 0.65 and cur["sliceE_q3_hu_promo"] < caps["sliceE_q3_hu_promo"]:
            added = _try_add_targeted(s, ya, yp, 1.0, "sliceE_q3_hu_promo", vid_s, tier, max(tw_f, 1.25))
            if added: cur["sliceE_q3_hu_promo"] += 1
        elif is_ai and (orig6 == "Script-Plugin-Bot" or _RE_LEAK_BOT.search(s)) and cur["sliceA_bot_ai"] < caps["sliceA_bot_ai"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceA_bot_ai", vid_s, tier, max(tw_f, 1.25))
            if added: cur["sliceA_bot_ai"] += 1
        elif is_ai and 10 <= tl <= 65 and (cohort == "bili" or orig6 in ("Autonomous-Persona-Agent", "Coordinated-Latent-Cluster") or _RE_EMOJI_BRACKET.search(s)) and cur["sliceB_short_ai"] < caps["sliceB_short_ai"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceB_short_ai", vid_s, tier, max(tw_f, 1.25))
            if added: cur["sliceB_short_ai"] += 1
        elif is_hu and 10 <= tl <= 65 and cur["sliceB_short_hu"] < caps["sliceB_short_hu"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceB_short_hu", vid_s, tier, tw_f)
            if added: cur["sliceB_short_hu"] += 1
        elif is_ai and tl >= 180 and cur["sliceC_long_ai"] < caps["sliceC_long_ai"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceC_long_ai", vid_s, tier, tw_f)
            if added: cur["sliceC_long_ai"] += 1
        elif is_hu and _RE_TECH_BRACKET.search(s) and cur["sliceA_tech_hu"] < caps["sliceA_tech_hu"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceA_tech_hu", vid_s, tier, tw_f)
            if added: cur["sliceA_tech_hu"] += 1
        elif is_hu and tl >= 180 and cur["sliceC_long_hu"] < caps["sliceC_long_hu"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceC_long_hu", vid_s, tier, tw_f)
            if added: cur["sliceC_long_hu"] += 1
        elif is_hu and tl >= 22 and (_RE_BANTER_ARMOR.search(s) or cohort in ("bili", "v04_1m")) and cur["sliceD_armor_hu"] < caps["sliceD_armor_hu"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceD_armor_hu", vid_s, tier, tw_f)
            if added: cur["sliceD_armor_hu"] += 1
        elif is_hu and origin_t == "real_bili" and tier == "T0_DIAMOND_GOLD" and len(extra_hu_reserve) < 8000:
            extra_hu_reserve.append((s, ya, yp, hp, vid_s, tier, tw_f))

        if all(cur[k] >= v for k, v in caps.items()) and len(extra_hu_reserve) >= 2000:
            break

    # 2D. Top up from external packs
    ext_packs = [
        ("sliceC_hybrid_ai", args.repo_root / "v123-sibling-delta" / "delta_v16_packH_gen_symmetric_sandwich_and_quoted.jsonl.gz", 1000),
        ("sliceB_short_ai", args.repo_root / "v123-sibling-delta" / "delta_v16_packI_gen_short_ai_and_scriptbot.jsonl.gz", 1200),
        ("sliceE_q2_ai_promo", args.repo_root / "v123-sibling-delta" / "delta_v16_packJ_gen_q2_and_long_ai.jsonl.gz", 800),
        ("sliceD_armor_hu", args.repo_root / "v123-sibling-delta" / "delta_ext_v150_packG_long66c_modern_fp_armor_gold.jsonl.gz", 1200),
    ]
    for st_tag, ep, lim in ext_packs:
        if args.smoke_test:
            lim = 12
        if ep.is_file():
            taken = 0
            with gzip.open(ep, "rt", encoding="utf-8") as f:
                ext_all = [json.loads(l) for l in f if l.strip()]
            rng.shuffle(ext_all)
            for r in ext_all:
                ya = float(r.get("y_ai", r.get("ai_score", 0.0)))
                if ya > 1.0: ya /= 100.0
                if 0.30 < ya < 0.70:
                    continue
                yp = float(r.get("y_pr", r.get("promo_score", 0.0)))
                if yp > 1.0: yp /= 100.0
                hp = float(r.get("has_pr", 1.0 if yp >= 0.5 else 0.0))
                if _try_add_targeted(r.get("text", ""), ya, yp, hp, f"{st_tag}_ext", str(r.get("video_id", "")), "T0_DIAMOND_GOLD", 1.15):
                    taken += 1
                    if taken >= lim:
                        break

    # Ensure verified Human share >= 50%
    n_ai_tgt = sum(1 for r in targeted_rows if r["y_ai"] >= 0.5)
    n_hu_tgt = sum(1 for r in targeted_rows if r["y_ai"] < 0.5)
    for item in extra_hu_reserve:
        if n_hu_tgt >= n_ai_tgt:
            break
        s, ya, yp, hp, vid_s, tier, tw_f = item
        if _try_add_targeted(s, ya, yp, hp, "sliceD_armor_hu_bal", vid_s, tier, tw_f):
            n_hu_tgt += 1

    rng.shuffle(targeted_rows)
    for idx, r in enumerate(targeted_rows):
        r["_orig_idx"] = idx
    print(f"[v2.0.3-Pack] Targeted pack built: {len(targeted_rows):,} rows (AI={n_ai_tgt:,}, HU={n_hu_tgt:,}, db4_filtered={db4_filtered_cnt:,}) | slices={dict(slice_counts)}", flush=True)

    # 3. DuckDB-Reconciled 64K Replay from Stage-4B pool
    n_rep_tgt = 240 if args.smoke_test else int(args.replay_target)
    rep_pos, rep_pr, rep_sh_ml, rep_nat = [], [], [], []
    rep_dropped_t2_t3 = 0
    rep_flipped_labels = 0

    with gzip.open(args.stage4b_pool, "rt", encoding="utf-8") as pf:
        for i, line in enumerate(pf):
            if args.smoke_test and i >= 800:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            raw_t = str(r.get("text", "") or "").strip()
            if len(raw_t) < 2 or "\ufffd" in raw_t:
                continue
            cl = canonicalize_zero_pii_v150(raw_t)[0]
            if len(cl) < 2:
                continue
            sh = text_sha16_v140(cl)
            nk = _norm_key(cl)
            vid_s = str(r.get("video_id") or "").strip()

            # Check DuckDB updated reconciliation first
            rec = db_reconcile.get(sh) or db_reconcile.get(text_sha16_v140(raw_t))
            y_ai_val = float(r.get("y_ai", 0.0))
            y_pr_val = float(r.get("y_pr", 0.0))
            has_pr_val = float(r.get("has_pr", 0.0))
            tier_val = str(r.get("tier", "T1"))
            tw_val = float(r.get("trust_weight", 1.0))
            has_teacher_val = 1.0

            if rec is not None:
                db_tier, db_ai, db_pr, db_has_pr, db_frz, db_vid = rec
                if db_vid and not vid_s:
                    vid_s = db_vid
                if db_frz == 1 or db_tier in ("T2_SOFT_MIDBAND", "T3_QUARANTINE"):
                    rep_dropped_t2_t3 += 1
                    continue
                if db_tier == "T0_DIAMOND_GOLD" and db_ai is not None:
                    db_ya = db_ai / 100.0
                    db_yp = (db_pr / 100.0) if (db_has_pr and db_pr is not None) else y_pr_val
                    ai_flipped = abs(db_ya - y_ai_val) >= 0.35
                    pr_flipped = bool(db_has_pr and db_pr is not None and abs(db_yp - y_pr_val) >= 0.35)
                    if ai_flipped or pr_flipped:
                        y_ai_val = db_ya
                        if db_has_pr and db_pr is not None:
                            has_pr_val = 1.0
                            y_pr_val = db_yp
                        tier_val = db_tier
                        tw_val = max(tw_val, 1.35)
                        has_teacher_val = 0.0
                        rep_flipped_labels += 1

            if _blocked(raw_t, cl, vid_s):
                continue
            if sh in seen_tgt_sha or nk in seen_tgt_norm:
                continue

            r_clean = {
                "text": cl,
                "sha16": sh,
                "video_id": vid_s,
                "y_ai": float(y_ai_val),
                "y_pr": float(y_pr_val),
                "has_ai": float(r.get("has_ai", 1.0)),
                "has_pr": float(has_pr_val),
                "has_teacher": float(has_teacher_val),
                "hard_w": float(r["hard_w"]) if ("hard_w" in r and r["hard_w"] is not None) else 0.5,
                "trust_weight": float(tw_val),
                "tier": tier_val,
                "era5": int(r.get("era5", -1)),
                "sub4": int(r.get("sub4", -1)),
                "h7_delta_t": float(r.get("h7_delta_t", 0.0)),
                "teacher_disagree": float(r.get("teacher_disagree", 0.0)),
                "t_ai_mmbert": float(r.get("t_ai_stage4b_bridge_mmbert_140m", r.get("t_ai_ens", 0.0))),
                "t_ai_ens": float(r.get("t_ai_ens", 0.0)),
                "t_pr_ens": float(r.get("t_pr_ens", 0.0)),
            }
            reg = _regime_tag(cl)
            if r_clean["has_pr"] > 0.5 and r_clean["y_pr"] >= 0.5:
                rep_pr.append(r_clean)
            elif r_clean["y_ai"] >= 0.70:
                rep_pos.append(r_clean)
            elif reg in ("ZH_short", "Multilingual"):
                rep_sh_ml.append(r_clean)
            else:
                rep_nat.append(r_clean)

    for grp in (rep_pos, rep_pr, rep_sh_ml, rep_nat):
        rng.shuffle(grp)
    rep_sel_map: dict[str, dict[str, Any]] = {}
    for grp, quota in (
        (rep_pos, n_rep_tgt // 4),
        (rep_pr, n_rep_tgt // 8),
        (rep_sh_ml, n_rep_tgt // 3),
        (rep_nat, n_rep_tgt),
        (rep_pos + rep_pr + rep_sh_ml, n_rep_tgt),
    ):
        taken = 0
        for item in grp:
            if len(rep_sel_map) >= n_rep_tgt or taken >= quota:
                break
            if item["sha16"] not in rep_sel_map:
                rep_sel_map[item["sha16"]] = item
                taken += 1
    replay_rows = list(rep_sel_map.values())
    rng.shuffle(replay_rows)
    for idx, r in enumerate(replay_rows):
        r["_orig_idx"] = idx
    print(f"[v2.0.3-Pack] Replay sample built: {len(replay_rows):,} rows (dropped_t2_t3={rep_dropped_t2_t3:,}, flipped_labels={rep_flipped_labels:,})", flush=True)

    # 4. Run Local 571M Stage-3 BGE-M3 Forward Pass (`t_ai_bge3`, `t_pr_bge3`, `64-d emb64`) on BOTH packs!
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
    print(f"[v2.0.3-BGE-M3] Loaded {hf_name} ({args.stage3_ckpt.name}, K={k_t}) on {device} ({amp_dtype})", flush=True)

    tgt_raw_ai, tgt_raw_pr, tgt_emb64 = _predict_prism_async(
        m_bge, tok_bge, [r["text"] for r in targeted_rows], device,
        max_len=384, head_len=256, amp_dtype=amp_dtype, prefix_ids=prefix_ids,
        max_tokens=args.bge_max_tok, max_bs=args.bge_max_bs, return_emb64=True, log_tag="BGE-M3-Targeted",
    )
    rep_raw_ai, rep_raw_pr, rep_emb64 = _predict_prism_async(
        m_bge, tok_bge, [r["text"] for r in replay_rows], device,
        max_len=384, head_len=256, amp_dtype=amp_dtype, prefix_ids=prefix_ids,
        max_tokens=args.bge_max_tok, max_bs=args.bge_max_bs, return_emb64=True, log_tag="BGE-M3-Replay",
    )

    temp_ai_bge, temp_pr_bge = 0.95, 0.90
    bge_t0_conflict_muted = 0
    for i, r in enumerate(targeted_rows):
        b_ai = float(np.clip(tgt_raw_ai[i] / temp_ai_bge, -10.0, 10.0))
        b_pr = float(np.clip(tgt_raw_pr[i] / temp_pr_bge, -10.0, 10.0))
        r["t_ai_bge3"] = round(b_ai, 5)
        r["t_pr_bge3"] = round(b_pr, 5)
        r["t_ai_blend"] = round(b_ai, 5)
        if (
            r.get("epistemic_tier") == "T0_DIAMOND_GOLD"
            and r.get("slice_tag", "").startswith(("v186_packL", "v184_v185_diamond", "sliceF_anti_fp_armor_hu"))
            and abs(float(expit(b_ai)) - float(r["y_ai"])) > 0.45
        ):
            r["has_teacher"] = 0.0
            bge_t0_conflict_muted += 1
        else:
            r["has_teacher"] = 1.0

    for i, r in enumerate(replay_rows):
        b_ai = float(np.clip(rep_raw_ai[i] / temp_ai_bge, -10.0, 10.0))
        b_pr = float(np.clip(rep_raw_pr[i] / temp_pr_bge, -10.0, 10.0))
        mm_ai = float(r["t_ai_mmbert"])
        is_short = len(r["text"]) < 45
        blend = (0.65 * b_ai + 0.35 * mm_ai) if is_short else (0.50 * b_ai + 0.50 * mm_ai)
        r["t_ai_bge3"] = round(b_ai, 5)
        r["t_pr_bge3"] = round(b_pr, 5)
        r["t_ai_blend"] = round(float(blend), 5)

    del m_bge
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[v2.0.3-Pack] BGE-M3 T0 conflict muted rows: {bge_t0_conflict_muted:,}", flush=True)

    # 5. Export CF pairs (up to 4,000 non-blocked)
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
            if len(cf_out) >= (64 if args.smoke_test else 4000):
                break

    # 6. Refreshed Zero-PII Meta11 Training Dataset from updated DuckDB mixed videos
    parent_set = {r[0] for r in con.execute("SELECT DISTINCT parent_id FROM samples WHERE parent_id IS NOT NULL").fetchall()}
    m_rows = con.execute("""
        SELECT s.sample_id, s.text, s.video_id, s.comment_level, s.posted_ts,
               v.pubdate, v.title, s.eff_ai_score, s.epistemic_tier
        FROM v_clean_train_active s
        JOIN videos v ON s.video_id = v.video_id
        WHERE s.is_eval_frozen = 0
          AND s.posted_ts > 1000000000
          AND v.pubdate > 1000000000
          AND v.title IS NOT NULL
          AND s.eff_ai_score IS NOT NULL
          AND (s.eff_ai_score >= 70.0 OR s.eff_ai_score <= 25.0)
    """).fetchall()
    con.close()

    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    norm_vids: dict[str, set[str]] = defaultdict(set)
    for sid, txt, vid, clvl, pts, pub, title, ai_sc, tier in m_rows:
        raw_t = str(txt or "").strip()
        vid_s = str(vid or "").strip()
        if not raw_t or not vid_s:
            continue
        cl = canonicalize_zero_pii_v150(raw_t)[0]
        if len(cl) < 2 or _blocked(raw_t, cl, vid_s):
            continue
        y_i = 1 if float(ai_sc) >= 70.0 else 0
        dt_post = datetime.fromtimestamp(int(pts), tz=timezone(timedelta(hours=8)))
        lag_h = (int(pts) - int(pub)) / 3600.0
        tnorm = re.sub(r"\s+", "", cl)
        if len(tnorm) >= 4:
            norm_vids[tnorm].add(vid_s)
        by_vid[vid_s].append({
            "sample_id": sid,
            "text": cl,
            "sha16": text_sha16_v140(cl),
            "video_id": vid_s,
            "y_ai": y_i,
            "title": str(title or ""),
            "minute": dt_post.minute,
            "hour": dt_post.hour,
            "lag_h": lag_h,
            "is_top": (str(clvl or "").lower() == "top"),
            "loaded_rep_zero": (str(clvl or "").lower() == "top") and (sid not in parent_set),
            "tris": _trigrams(cl),
            "tnorm": tnorm,
        })

    meta11_rows: list[dict[str, Any]] = []
    mixed_vid_ids = [v for v, lst in by_vid.items() if any(x["y_ai"] == 1 for x in lst) and any(x["y_ai"] == 0 for x in lst)]
    rng.shuffle(mixed_vid_ids)
    for vid_s in mixed_vid_ids:
        lst = by_vid[vid_s]
        ai_items = [x for x in lst if x["y_ai"] == 1]
        hu_items = [x for x in lst if x["y_ai"] == 0]
        rng.shuffle(hu_items)
        kept_hu = hu_items[: max(5, min(len(hu_items), 5 * len(ai_items)))]
        pool_v = ai_items + kept_hu
        ref_v = (ai_items + hu_items)[:400]
        for x in pool_v:
            best_j = 0.0
            tx = x["tris"]
            if tx:
                for y in ref_v:
                    if y["sample_id"] == x["sample_id"] or not y["tris"]:
                        continue
                    inter = len(tx & y["tris"])
                    if inter >= 3:
                        j = inter / len(tx | y["tris"])
                        if j > best_j:
                            best_j = j
            m = x["minute"]
            h = x["hour"]
            lag = x["lag_h"]
            lcs = _lcs_len(x["text"], x["title"])
            cdup = len(norm_vids.get(x["tnorm"], set())) if len(x["tnorm"]) >= 4 else 1
            meta11_rows.append({
                "text": x["text"],
                "sha16": x["sha16"],
                "video_id": x["video_id"],
                "y_ai": int(x["y_ai"]),
                "meta_features": {
                    "cron_01_02": (m in (1, 2)),
                    "cron_00_04": (0 <= m <= 4),
                    "cron_top_half": ((0 <= m <= 4) or (30 <= m <= 34)),
                    "pub_lag_h": round(lag, 2),
                    "night_cst": (0 <= h <= 5),
                    "is_top": x["is_top"],
                    "loaded_rep_zero": x["loaded_rep_zero"],
                    "title_lcs": int(lcs),
                    "same_vid_max_3gram_jaccard": round(float(best_j), 4),
                    "cross_vid_exact_dup_cnt": int(cdup),
                },
            })

    # 7. Write all packed artifacts
    p_tgt = args.out_dir / "v203_targeted_pack.jsonl.gz"
    p_tgt_e64 = args.out_dir / "v203_targeted_emb64.npy"
    p_rep = args.out_dir / "v203_replay_clean_64k.jsonl.gz"
    p_rep_e64 = args.out_dir / "v203_replay_emb64.npy"
    p_cf = args.out_dir / "v203_cf_pairs.jsonl.gz"
    p_m11 = args.out_dir / "v203_meta11_train.jsonl.gz"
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

    # 8. Independent Reload 5-Way Zero-Leakage Audit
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
        "version": "v2.0.3-colab-pack",
        "smoke_test": bool(args.smoke_test),
        "bge_m3_ckpt": str(args.stage3_ckpt.name),
        "counts": {
            "targeted_pack": len(targeted_rows),
            "targeted_ai": sum(1 for r in targeted_rows if r["y_ai"] >= 0.5),
            "targeted_hu": sum(1 for r in targeted_rows if r["y_ai"] < 0.5),
            "replay_64k": len(replay_rows),
            "cf_pairs": len(cf_out),
            "meta11_rows": len(meta11_rows),
            "meta11_ai": sum(1 for r in meta11_rows if r["y_ai"] == 1),
            "meta11_mixed_vids": len(mixed_vid_ids),
        },
        "reconciliation": {
            "db4_residual_filtered": db4_filtered_cnt,
            "replay_dropped_t2_t3_frozen": rep_dropped_t2_t3,
            "replay_flipped_labels_t0": rep_flipped_labels,
            "bge_t0_conflict_muted": bge_t0_conflict_muted,
        },
        "targeted_slices": dict(slice_counts),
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
    (args.out_dir / "v203_pack_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[v2.0.3-Pack DONE] 5-Way 0/0 overlap verified! Sizes MiB={manifest['sizes_mib']}", flush=True)


if __name__ == "__main__":
    main()
