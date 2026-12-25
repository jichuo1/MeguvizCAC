"""Build Zero-Leakage Targeted & BGE-M3 Pre-Scored Data Pack for MeguvizCAC v2.0.2 Colab Deep Post-Training.

Generates under `--out-dir` (default `scratch/v202_colab_pack/data`):
  1. `v202_targeted_pack.jsonl.gz`  (~20K-25K balanced Slice A-E + v184/v185 diamond overrides)
  2. `v202_targeted_emb64.npy`      (FP16 64-d BGE-M3 manifold aligned row-for-row with targeted pack)
  3. `v202_replay_clean_64k.jsonl.gz` (64K stratified replay from Stage-4B pool, zero collision/leakage)
  4. `v202_replay_emb64.npy`        (FP16 64-d BGE-M3 manifold aligned row-for-row with replay 64K)
  5. `v202_cf_pairs.jsonl.gz`       (up to 4,000 counterfactual mirror pairs)
  6. `v202_meta11_train.jsonl.gz`   (Zero-PII 11-feature behavioral dataset from non-blocked mixed DuckDB videos)
  7. `v180_cal_vidguard_40k.jsonl.gz` (self-contained authoritative calibration/cert guard split)
  8. `v202_pack_manifest.json`      (counts, SHA256s, strict 0-overlap verification across all 4 frozen eval suites)

STRICT ZERO-LEAKAGE: Never prints, logs, or stores any raw text from OjinjinBench / God500 / Wild754 / cal_vidguard.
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
import torch
from transformers import AutoTokenizer

from .ingest_v200_newdata import _norm_key, _regime_tag
from .train_v140_superteacher import _get_cached_prefix_ids
from .train_v200_prism_stage import PrismStudentModelV200, _predict_prism_async
from .v140_superteacher import text_sha16_v140
from .v150_heaven_loop import canonicalize_zero_pii_v150

# Reuse regex definitions for Slice A/B/D targeting aligned with Wild-754 archetypes
_RE_LEAK_BOT = re.compile(
    r"<USER>|<ASSISTANT>|<SYSTEM>|已浏览\d+条视频|BGM：没认出来|［[^］]{1,12}］|"
    r"删除括号内容|502 agent|U\+2011|‑|❖|✧|❀|✦|♜|✎|☬|№|✙|✿|钓鱼|空军|鼠标垫|🤤"
)
_RE_TECH_BRACKET = re.compile(r"\[[^\]]+\]|\([^)]{3,30}\)|（[^）]{3,30}）|for |def |import |http|codex|error|stack")
_RE_EMOJI_BRACKET = re.compile(r"\[[^\]]{1,20}\]")
_RE_BANTER_ARMOR = re.compile(r"笑死|哈哈|牛啊|典中典|离谱|乐死|战锤|动漫|科普|排版|时间轴|原著|定型文|狗头|\[doge\]|\[吃瓜\]")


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


def _build_4way_blocklist(repo_root: Path, cal_vidguard: Path) -> tuple[dict[str, tuple[set[str], set[str], set[str]]], set[str], set[str], set[str]]:
    """Builds strict in-memory hash/norm/vid blocklists across ALL 4 frozen suites without printing/storing raw text."""
    per_suite: dict[str, tuple[set[str], set[str], set[str]]] = {}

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
                if raw:
                    shas.add(text_sha16_v140(raw))
                    norms.add(_norm_key(raw))
                    cl = canonicalize_zero_pii_v150(raw)[0]
                    if cl:
                        shas.add(text_sha16_v140(cl))
                        norms.add(_norm_key(cl))
                if r.get("sha16"):
                    shas.add(str(r["sha16"]))
                if r.get("video_id"):
                    vids.add(str(r["video_id"]).strip())
        per_suite[name] = (shas, norms, vids)

    _scan_jsonl("cal_vidguard", cal_vidguard)
    _scan_jsonl("wild754", repo_root / "v184-rubric-and-mining" / "wild_2026_12_754_benchmark" / "wild754_full.jsonl")
    _scan_jsonl("god500", repo_root / "god-tier-500-standard" / "god_tier_500_super_standard.jsonl")

    # Resolve OjinjinBench files without printing/logging any content
    showdown_dir = repo_root / "scratch" / "v180_eval"
    if str(showdown_dir) not in sys.path:
        sys.path.insert(0, str(showdown_dir))
    import run_v180_full_showdown as sd  # noqa: E402

    for alias in ("v1", "v2", "v3-real", "v3-hard"):
        _scan_jsonl(f"ojinjin_{alias}", Path(sd.oj_eval.BENCH_ALIASES[alias]), text_keys=("message", "text", "content"))

    all_sha, all_norm, all_vid = set(), set(), set()
    for s_sha, s_nrm, s_vid in per_suite.values():
        all_sha |= s_sha
        all_norm |= s_nrm
        all_vid |= s_vid
    return per_suite, all_sha, all_norm, all_vid


def main() -> None:
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    ap = argparse.ArgumentParser(description="Build MeguvizCAC v2.0.2 Zero-Leakage BGE-M3 Colab Pack")
    ap.add_argument("--repo-root", type=Path, default=Path(r"d:\DevArea\MeguvizModel"))
    ap.add_argument("--out-dir", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v202_colab_pack\data"))
    ap.add_argument("--cal-vidguard", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v180_upload_pack\v180_cal_vidguard_40k.jsonl.gz"))
    ap.add_argument("--stage4b-pool", type=Path, default=Path(r"C:\Users\Administrator\Downloads\stage4b_bridge_mmbert_140m_pool.jsonl.gz"))
    ap.add_argument("--stage3-ckpt", type=Path, default=Path(r"C:\Users\Administrator\Downloads\stage3_bridge_bge_m3_best.pt"))
    ap.add_argument("--replay-target", type=int, default=64000)
    ap.add_argument("--bge-max-bs", type=int, default=96)
    ap.add_argument("--bge-max-tok", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=20262020)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--cf-only", action="store_true", help="Only rebuild v202_cf_pairs.jsonl.gz and refresh manifest & 0-leak audit")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build 4-way frozen zero-leakage blocklist
    per_suite_block, blk_sha, blk_norm, blk_vid = _build_4way_blocklist(args.repo_root, args.cal_vidguard)
    print(f"[v2.0.2-Pack] 4-way blocklist loaded: {len(blk_sha):,} hashes, {len(blk_norm):,} norm keys, {len(blk_vid):,} video_ids", flush=True)

    def _blocked(raw_t: str, can_t: str, vid: str = "") -> bool:
        if vid and vid in blk_vid:
            return True
        if text_sha16_v140(raw_t) in blk_sha or text_sha16_v140(can_t) in blk_sha:
            return True
        if _norm_key(raw_t) in blk_norm or _norm_key(can_t) in blk_norm:
            return True
        return False

    def _build_cf_pairs() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cf_src = args.repo_root / "v122-sibling-datafactory" / "sibling_v13_v08_pack3_C_counterfactual_pairs.jsonl.gz"
        if not cf_src.is_file():
            return out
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
            out.append({"ai_text": ac, "human_text": hc, "pair_weight": pw, "mode": mode})
            if len(out) >= (64 if args.smoke_test else 4000):
                break
        return out

    def _run_overlap_audit(files_map: tuple[tuple[str, Path], ...]) -> dict[str, dict[str, int]]:
        overlap: dict[str, dict[str, int]] = {}
        for pname, pfile in files_map:
            shas_o, norms_o, vids_o = set(), set(), set()
            with gzip.open(pfile, "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    for k in ("text", "ai_text", "human_text"):
                        if r.get(k):
                            s_v = str(r[k])
                            shas_o.add(text_sha16_v140(s_v))
                            norms_o.add(_norm_key(s_v))
                    if r.get("video_id"):
                        vids_o.add(str(r["video_id"]).strip())
            suite_hits: dict[str, int] = {}
            for sname, (b_sh, b_nk, b_vd) in per_suite_block.items():
                hits = len(shas_o & b_sh) + len(norms_o & b_nk) + len(vids_o & b_vd)
                suite_hits[sname] = hits
                assert hits == 0, f"ZERO-LEAKAGE VIOLATION: {pname} overlapped {hits} items with {sname}!"
            overlap[pname] = suite_hits
        return overlap

    if args.cf_only:
        cf_out = _build_cf_pairs()
        p_tgt = args.out_dir / "v202_targeted_pack.jsonl.gz"
        p_rep = args.out_dir / "v202_replay_clean_64k.jsonl.gz"
        p_cf = args.out_dir / "v202_cf_pairs.jsonl.gz"
        p_m11 = args.out_dir / "v202_meta11_train.jsonl.gz"
        with gzip.open(p_cf, "wt", encoding="utf-8") as f:
            for r in cf_out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        overlap_audit = _run_overlap_audit((("targeted", p_tgt), ("replay_64k", p_rep), ("cf_pairs", p_cf), ("meta11_train", p_m11)))
        mf_path = args.out_dir / "v202_pack_manifest.json"
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
        manifest["counts"]["cf_pairs"] = len(cf_out)
        manifest["zero_leakage_overlap_audit"] = overlap_audit
        manifest["sha256"]["v202_cf_pairs.jsonl.gz"] = _sha256_file(p_cf)
        manifest["sizes_mib"]["v202_cf_pairs.jsonl.gz"] = round(p_cf.stat().st_size / 1048576.0, 3)
        mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[v2.0.2-Pack CF-Only DONE] cf_pairs={len(cf_out):,} ({manifest['sizes_mib']['v202_cf_pairs.jsonl.gz']} MiB), 0/0 overlap verified!", flush=True)
        return

    # 2. Collect Targeted Pack (~20K-25K rows)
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
        if len(raw_s) < 2:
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

    # 2A. All non-blocked verifiable rows from v184 & v185 3-Judge diamond overrides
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
                    _try_add_targeted(
                        r.get("text", ""), ya, yp, 1.0 if r.get("has_promo", True) else 0.0,
                        slice_tag="v184_v185_diamond", tier="T0_DIAMOND_GOLD", trust_weight=w_ov,
                    )

    # 2B. Query DuckDB `v_clean_train_active` for Slices A..E
    con = duckdb.connect(str(args.repo_root / "master-db" / "meguviz_unified_corpus.duckdb"), read_only=True)
    db_rows = con.execute("""
        SELECT text, video_id, cohort, origin_type, eff_origin_6way, epistemic_tier,
               trust_weight, eff_ai_score, has_promo_label, eff_promo_score, eff_promo_type,
               is_hybrid_mixed, has_quoted_ai, text_len, era_bucket
        FROM v_clean_train_active
        WHERE is_eval_frozen = 0
          AND epistemic_tier IN ('T0_DIAMOND_GOLD', 'T1_VERIFIED_CLEAN')
          AND eff_ai_score IS NOT NULL
          AND (eff_ai_score >= 70.0 OR eff_ai_score <= 25.0)
    """).fetchall()
    con.close()
    rng.shuffle(db_rows)

    caps = {
        "sliceA_bot_ai": 2600,
        "sliceA_tech_hu": 2000,
        "sliceB_short_ai": 3500,
        "sliceB_short_hu": 2800,
        "sliceC_hybrid_ai": 1500,
        "sliceC_quoted_hu": 1500,
        "sliceC_long_ai": 2400,
        "sliceC_long_hu": 1500,
        "sliceD_armor_hu": 3500,
        "sliceE_q2_ai_promo": 1500,
        "sliceE_q3_hu_promo": 2000,
    }
    if args.smoke_test:
        caps = {k: 20 for k in caps}

    cur = Counter()
    for (txt, vid, cohort, origin_t, orig6, tier, tw, ai_sc, has_pr_f, pr_sc, pr_type, is_hyb, has_qai, tlen, era_b) in db_rows:
        ya = float(ai_sc) / 100.0
        hp = 1.0 if (has_pr_f and pr_sc is not None) else 0.0
        yp = float(pr_sc) / 100.0 if (hp > 0.5 and pr_sc is not None) else 0.0
        is_ai = ya >= 0.70
        is_hu = ya <= 0.25
        tl = int(tlen or len(str(txt)))
        tw_f = float(tw or 1.0)
        s = str(txt or "")

        added = False
        if (is_hyb == 1 or orig6 == "Human-Assisted") and is_ai and cur["sliceC_hybrid_ai"] < caps["sliceC_hybrid_ai"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceC_hybrid_ai", vid or "", tier, max(tw_f, 1.30))
            if added: cur["sliceC_hybrid_ai"] += 1
        elif has_qai == 1 and is_hu and cur["sliceC_quoted_hu"] < caps["sliceC_quoted_hu"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceC_quoted_hu", vid or "", tier, max(tw_f, 1.30))
            if added: cur["sliceC_quoted_hu"] += 1
        elif is_ai and hp > 0.5 and yp >= 0.65 and cur["sliceE_q2_ai_promo"] < caps["sliceE_q2_ai_promo"]:
            added = _try_add_targeted(s, ya, yp, 1.0, "sliceE_q2_ai_promo", vid or "", tier, max(tw_f, 1.25))
            if added: cur["sliceE_q2_ai_promo"] += 1
        elif is_hu and hp > 0.5 and yp >= 0.65 and cur["sliceE_q3_hu_promo"] < caps["sliceE_q3_hu_promo"]:
            added = _try_add_targeted(s, ya, yp, 1.0, "sliceE_q3_hu_promo", vid or "", tier, max(tw_f, 1.25))
            if added: cur["sliceE_q3_hu_promo"] += 1
        elif is_ai and (orig6 == "Script-Plugin-Bot" or _RE_LEAK_BOT.search(s)) and cur["sliceA_bot_ai"] < caps["sliceA_bot_ai"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceA_bot_ai", vid or "", tier, max(tw_f, 1.25))
            if added: cur["sliceA_bot_ai"] += 1
        elif is_ai and 10 <= tl <= 65 and (cohort == "bili" or orig6 in ("Autonomous-Persona-Agent", "Coordinated-Latent-Cluster") or _RE_EMOJI_BRACKET.search(s)) and cur["sliceB_short_ai"] < caps["sliceB_short_ai"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceB_short_ai", vid or "", tier, max(tw_f, 1.25))
            if added: cur["sliceB_short_ai"] += 1
        elif is_hu and 10 <= tl <= 65 and cur["sliceB_short_hu"] < caps["sliceB_short_hu"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceB_short_hu", vid or "", tier, tw_f)
            if added: cur["sliceB_short_hu"] += 1
        elif is_ai and tl >= 180 and cur["sliceC_long_ai"] < caps["sliceC_long_ai"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceC_long_ai", vid or "", tier, tw_f)
            if added: cur["sliceC_long_ai"] += 1
        elif is_hu and _RE_TECH_BRACKET.search(s) and cur["sliceA_tech_hu"] < caps["sliceA_tech_hu"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceA_tech_hu", vid or "", tier, tw_f)
            if added: cur["sliceA_tech_hu"] += 1
        elif is_hu and tl >= 180 and cur["sliceC_long_hu"] < caps["sliceC_long_hu"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceC_long_hu", vid or "", tier, tw_f)
            if added: cur["sliceC_long_hu"] += 1
        elif is_hu and tl >= 22 and (_RE_BANTER_ARMOR.search(s) or cohort in ("bili", "v04_1m")) and cur["sliceD_armor_hu"] < caps["sliceD_armor_hu"]:
            added = _try_add_targeted(s, ya, yp, hp, "sliceD_armor_hu", vid or "", tier, tw_f)
            if added: cur["sliceD_armor_hu"] += 1

        if all(cur[k] >= v for k, v in caps.items()):
            break

    # 2C. Top up hybrid/short/script/q2 slices from v16 generated external packs if still under budget
    ext_packs = [
        ("sliceC_hybrid_ai", args.repo_root / "v123-sibling-delta" / "delta_v16_packH_gen_symmetric_sandwich_and_quoted.jsonl.gz", 1200),
        ("sliceB_short_ai", args.repo_root / "v123-sibling-delta" / "delta_v16_packI_gen_short_ai_and_scriptbot.jsonl.gz", 1500),
        ("sliceE_q2_ai_promo", args.repo_root / "v123-sibling-delta" / "delta_v16_packJ_gen_q2_and_long_ai.jsonl.gz", 1000),
        ("sliceD_armor_hu", args.repo_root / "v123-sibling-delta" / "delta_ext_v150_packG_long66c_modern_fp_armor_gold.jsonl.gz", 800),
    ]
    for st_tag, ep, lim in ext_packs:
        if args.smoke_test:
            lim = 15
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

    rng.shuffle(targeted_rows)
    for idx, r in enumerate(targeted_rows):
        r["_orig_idx"] = idx
    print(f"[v2.0.2-Pack] Targeted pack built: {len(targeted_rows):,} rows | slices={dict(slice_counts)}", flush=True)

    # 3. Stratified clean 64K replay from Stage-4B pool (0 collision with targeted pack or 4-way blocklist)
    n_rep_tgt = 240 if args.smoke_test else int(args.replay_target)
    rep_pos, rep_pr, rep_sh_ml, rep_nat = [], [], [], []
    with gzip.open(args.stage4b_pool, "rt", encoding="utf-8") as pf:
        for i, line in enumerate(pf):
            if args.smoke_test and i >= 800:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            raw_t = str(r.get("text", "") or "").strip()
            if len(raw_t) < 2:
                continue
            cl = canonicalize_zero_pii_v150(raw_t)[0]
            if len(cl) < 2:
                continue
            vid_s = str(r.get("video_id") or "").strip()
            if _blocked(raw_t, cl, vid_s):
                continue
            sh = text_sha16_v140(cl)
            nk = _norm_key(cl)
            if sh in seen_tgt_sha or nk in seen_tgt_norm:
                continue
            r_clean = {
                "text": cl,
                "sha16": sh,
                "video_id": vid_s,
                "y_ai": float(r.get("y_ai", 0.0)),
                "y_pr": float(r.get("y_pr", 0.0)),
                "has_ai": float(r.get("has_ai", 1.0)),
                "has_pr": float(r.get("has_pr", 0.0)),
                "hard_w": float(r["hard_w"]) if ("hard_w" in r and r["hard_w"] is not None) else 0.5,
                "trust_weight": float(r.get("trust_weight", 1.0)),
                "tier": str(r.get("tier", "T1")),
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
    print(f"[v2.0.2-Pack] Replay sample built: {len(replay_rows):,} rows", flush=True)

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
    print(f"[v2.0.2-BGE-M3] Loaded {hf_name} ({args.stage3_ckpt.name}, K={k_t}) on {device} ({amp_dtype})", flush=True)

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
    for i, r in enumerate(targeted_rows):
        b_ai = float(np.clip(tgt_raw_ai[i] / temp_ai_bge, -10.0, 10.0))
        b_pr = float(np.clip(tgt_raw_pr[i] / temp_pr_bge, -10.0, 10.0))
        r["t_ai_bge3"] = round(b_ai, 5)
        r["t_pr_bge3"] = round(b_pr, 5)
        r["t_ai_blend"] = round(b_ai, 5)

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

    # 5. Export CF pairs (up to 4,000 non-blocked)
    cf_out = _build_cf_pairs()

    # 6. Build Zero-PII Meta11 Training Dataset from non-blocked DuckDB mixed videos (strictly NO like_count / UID!)
    con = duckdb.connect(str(args.repo_root / "master-db" / "meguviz_unified_corpus.duckdb"), read_only=True)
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
        # Compute 3-gram convergence within video (cap scan size per huge video to 400 for fast exact O(N^2))
        ai_items = [x for x in lst if x["y_ai"] == 1]
        hu_items = [x for x in lst if x["y_ai"] == 0]
        rng.shuffle(hu_items)
        kept_hu = hu_items[: max(5, min(len(hu_items), 5 * len(ai_items)))]
        pool_v = ai_items + kept_hu
        # Build neighbor trigrams list from up to 400 comments in the video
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
            meta_dict = {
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
            }
            meta11_rows.append({
                "text": x["text"],
                "sha16": x["sha16"],
                "video_id": x["video_id"],
                "y_ai": int(x["y_ai"]),
                "meta_features": meta_dict,
            })

    # 7. Write all packed artifacts
    p_tgt = args.out_dir / "v202_targeted_pack.jsonl.gz"
    p_tgt_e64 = args.out_dir / "v202_targeted_emb64.npy"
    p_rep = args.out_dir / "v202_replay_clean_64k.jsonl.gz"
    p_rep_e64 = args.out_dir / "v202_replay_emb64.npy"
    p_cf = args.out_dir / "v202_cf_pairs.jsonl.gz"
    p_m11 = args.out_dir / "v202_meta11_train.jsonl.gz"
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

    # 8. Independent Reload 0-Leakage Audit across all 4 frozen eval suites
    overlap_audit = _run_overlap_audit((("targeted", p_tgt), ("replay_64k", p_rep), ("cf_pairs", p_cf), ("meta11_train", p_m11)))

    manifest = {
        "version": "v2.0.2-colab-pack",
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
    (args.out_dir / "v202_pack_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[v2.0.2-Pack DONE] Zero-leakage 0/0 overlap verified! Sizes MiB={manifest['sizes_mib']}", flush=True)


if __name__ == "__main__":
    main()
