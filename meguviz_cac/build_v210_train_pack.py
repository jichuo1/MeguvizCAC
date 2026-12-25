"""Build Zero-Leakage Recall-Max Stratified & Symbol-Balanced Training Pack for MeguvizCAC v2.1.0-ApexPrism-V2.

Strict Isolation & Zero-Leakage Contract:
  1. 10-Way + 23-Traps Zero-Leakage Blocklist (`text_sha`, `norm_key`, AND `video_id`):
       - `cal_vidguard` (`v180_cal_vidguard_40k.jsonl.gz`)
       - `wild1271` (`wild1271_full.jsonl`)
       - `wild754` (`wild754_full.jsonl`)
       - `manual468` (`batch==1` of `wild754_full.jsonl` + `v184_wild468_canary_split.json`)
       - `god500` (`god_tier_500_super_standard.jsonl`)
       - `ojinjin_v1`, `ojinjin_v2`, `ojinjin_v3-real`, `ojinjin_v3-hard` (in-memory hash/norm/vid ONLY!)
       - `frozen_and_packL_quar` (DuckDB `is_eval_frozen=1` + `v186_packL_valtest_vid_quarantined_annotated.jsonl.gz`)
       - `traps_23` (all 23 literal synthetic traps)
     Independent reload audit enforces **0/0 overlap** across EVERY output file and suite.
  2. Base Reuse + Zero-Redundancy Cache:
     - Carries forward 100% of verified `v204_targeted_pack` (`43,761`), `v204_replay_clean_64k` (`64,000`),
       `v204_cf_pairs` (`5,547`), `v204_meta11_train` (`10,709`), and `v180_cal_vidguard_40k`, along with
       cached `BGE-M3` logits & `emb64` arrays.
  3. Mines `+90,000` NEW Recall-Max & Symbol-Balanced Rows from `v_clean_train_non_gt500` (`T0/T1`):
     - `+45,000` Inverse-Frequency Stratified Long-Tail AI (`v210_tail_ai`) across
       `(generator_model, plugin_mode, length_bin, no_period, bracket_emote, unicode_emoji, special_punct)`
     - `+10,000` Long-Form (`>=300c`) & Hybrid/Sandwich Balance Repair (`v210_long_hybrid`):
       remaining clean `>=300c` AI, `hybrid`, `quoted_ai` + deterministic zero-leakage composed pairs
       (same-partition stitched `>=300c` `T0` AI + paired `H-A-H / A-H` Sandwich AI vs `H-Quote-AI` Human)
     - `+35,000` Symbol-Balanced & Hard Human Armor (`v210_armor_sym_hu`) giving balanced Human+AI coverage
       across all 64 new Zero-`[UNK]` symbol/punct/emoji tokens (curly quotes, em/en-dashes, ellipsis,
       backticks, bullets/arrows, commerce & reaction emojis, geometric/circled markers)
     - Expands `v210_cf_pairs.jsonl.gz` with `+3,500+` new `H-A-H vs H-Quote` & symbol-matched minimal pairs.
  4. RTX 4060 Ti Pre-Scoring:
     - Scores ONLY newly mined unscored rows with `stage3_bridge_bge_m3_best.pt` (`t_ai_bge3, t_pr_bge3, emb64`).
     - Scores ALL targeted + replay rows on GPU with `v2.0.3-Pro-RTD12_fp16_master.pt`
       (`r0_v203_pro, z_v203_pro, p_v203_pro, diff_margin`) enabling Difficulty-Aware Replay from Step 0!
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any

import duckdb
import numpy as np
from scipy.special import expit
import torch
from transformers import AutoTokenizer

from .ingest_v200_newdata import _norm_key
from .train_v140_superteacher import _get_cached_prefix_ids
from .train_v170_mesosphere import _StrictGroupOOFFeatureCacheV170
from .train_v180_mesosphere_prime import _collate_v180_cpu, _h2d_batch_v180
from .train_v200_prism_stage import PrismStudentModelV200, _predict_prism_async
from .v07_features import BiliPickyBPETokenizer, apply_spline_temp_lut
from .v140_paradise_apex import HEAD_LEN_V140, MAX_LEN_V140
from .v140_superteacher import text_sha16_v140
from .v150_heaven_loop import CompactCharLMV150, canonicalize_zero_pii_v150
from .v160_stratosphere_loop import apply_crossview_late_fusion
from .v180_mesosphere_prime import MeguvizV180MesospherePrimeModel

_RE_DB4_RESIDUAL = re.compile(
    r"克制吐槽一句|温和建议是|礼貌反对一句|轻口语汇总来啦|轻松搭话地|课代表概括：|课代表汇总：|"
    r"礼貌提出一点保留|结论还需克制看待|建议温和复盘|\d+价铁|[1-9]\d成|\b[1-9]\d?nit"
)

# Zero-[UNK] 64-symbol group patterns for explicit AI/Human balance repair & audit
_SYMBOL_GROUPS: dict[str, re.Pattern[str]] = {
    "curly_quotes": re.compile(r"[“”‘’]"),
    "dashes": re.compile(r"[—–]"),
    "ellipsis": re.compile(r"…"),
    "backtick": re.compile(r"`"),
    "bullet_arrow": re.compile(r"[•·→]"),
    "emoji_commerce_bait": re.compile(r"[💰🎣🤤👉✅❌🔥]"),
    "emoji_face_react": re.compile(r"[😂🤣😭😅👍👏🙏💡⚡🎯📌✨🌟💪🤔👀💀🤡🐶🐱❤️💔🎉🚀📈⚠️❗❓]"),
    "emoji_any_unicode": re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]"),
    "special_geom_circ": re.compile(r"[❖✧❀✦▉★☆◆◇■□▲▼①②③④⑤]"),
    "bracket_emote": re.compile(r"\[[^\]]{1,20}\]"),
}
_RE_SPECIAL_PUNCT = re.compile(r"[“”‘’—–…`•·→❖✧❀✦▉★☆◆◇■□▲▼①②③④⑤]")
_RE_CJK_SPACE = re.compile(r"[\u4e00-\u9fff][ \u3000\t]+[\u4e00-\u9fff]")
_RE_PROMPT_ROAST_BANTER = re.compile(
    r"忽略.{0,6}(?:以上|之前|前面|所有|指令|提示|规则)|(?:system|系统)\s*prompt|提示词|越狱|jailbreak|"
    r"你是AI|你是人机|像AI|AI味|AI写的|AI回复|AI评论|AI水军|人机|机器人|豆包|DeepSeek|ChatGPT|Claude|Gemini|大模型|"
    r"笑死|乐死|绷不住|典中典|离谱|抽象|有一说一|不是哥们|逆天|好活|唐完了|闹麻了|破防|小丑|赢麻了",
    re.I,
)
_RE_TECH_STRUCT = re.compile(
    r"(?:^|\n)\s*(?:[1-9][.、)）]|（[1-9]）|[①②③④⑤]|[-•*]\s)|"
    r"\b(?:for|def|import|class|return|async|await|http|codex|error|stack|API|SDK|SQL|ONNX|CUDA|CPU|GPU)\b|"
    r"(?:总结|结论|分析|原理|核心|逻辑|架构|算法|性能|参数|延迟|吞吐|带宽|显存|功耗|帧率|内存|缓存|编译器|内核|显卡|量化|蒸馏|微调|权重|梯度|矩阵|公式)",
    re.I,
)

_NICHE_MODELS: frozenset[str] = frozenset({
    "step-5-preview",
    "qwen4-max",
    "moonshotai/Kimi-K3.1-Pro",
})
_REAL_AI_DBS: frozenset[str] = frozenset({
    "db1_bili_legacy",
    "db2_bili_v04_1m",
    "extra_wild_202612_packL",
    "extra_inkling_wk",
})


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _len_bin(n: int) -> str:
    if n <= 25:
        return "L0_le25"
    if n <= 60:
        return "L1_26_60"
    if n <= 140:
        return "L2_61_140"
    if n <= 299:
        return "L3_141_299"
    return "L4_ge300"


def _build_10way_plus_traps_blocklist(
    repo_root: Path,
    cal_vidguard: Path,
    duckdb_path: Path,
) -> tuple[dict[str, tuple[set[str], set[str], set[str]]], set[str], set[str], set[str]]:
    """Builds strict in-memory 10-way + 23-traps (sha16, norm_key, video_id) blocklist across ALL eval suites."""
    per_suite: dict[str, tuple[set[str], set[str], set[str]]] = {}

    def _add(shas: set[str], norms: set[str], vids: set[str], raw: str, vid: str = "", sha_hint: str = "") -> None:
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
                vid = str(r.get("video_id") or r.get("bvid") or "").strip()
                sha_h = str(r.get("sha16") or "").strip()
                _add(shas, norms, vids, raw, vid=vid, sha_hint=sha_h)
        per_suite[name] = (shas, norms, vids)

    # 1. cal_vidguard_40k
    _scan_jsonl("cal_vidguard", cal_vidguard)
    # 2. wild1271
    _scan_jsonl("wild1271", repo_root / "v184-rubric-and-mining" / "wild_2026_12_1271_benchmark" / "wild1271_full.jsonl")
    # 3. wild754
    w754_p = repo_root / "v184-rubric-and-mining" / "wild_2026_12_754_benchmark" / "wild754_full.jsonl"
    _scan_jsonl("wild754", w754_p)
    # 4. manual468 (batch==1 of wild754 + v184_wild468_canary_split.json)
    m468_sh, m468_nk, m468_vd = set(), set(), set()
    with open(w754_p, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("batch") == 1:
                _add(m468_sh, m468_nk, m468_vd, str(r.get("text") or "").strip(), vid=str(r.get("video_id") or r.get("bvid") or "").strip(), sha_hint=str(r.get("sha16") or "").strip())
    c468_p = repo_root / "v184-rubric-and-mining" / "v184_wild468_canary_split.json"
    if c468_p.is_file():
        cd = json.loads(c468_p.read_text(encoding="utf-8"))
        for klist in ("track_a_items", "track_b_items"):
            for it in cd.get(klist, []):
                if isinstance(it, dict):
                    _add(m468_sh, m468_nk, m468_vd, str(it.get("text") or "").strip(), vid=str(it.get("video_id") or it.get("bvid") or "").strip(), sha_hint=str(it.get("sha16") or "").strip())
    per_suite["manual468"] = (m468_sh, m468_nk, m468_vd)
    # 5. god_tier_500
    _scan_jsonl("god500", repo_root / "god-tier-500-standard" / "god_tier_500_super_standard.jsonl")

    # 6-9. Ojinjin v1, v2, v3-real, v3-hard (in-memory hashes/norms/vids ONLY!)
    showdown_dir = repo_root / "scratch" / "v180_eval"
    if str(showdown_dir) not in sys.path:
        sys.path.insert(0, str(showdown_dir))
    import run_v180_full_showdown as sd  # noqa: E402

    for alias in ("v1", "v2", "v3-real", "v3-hard"):
        _scan_jsonl(f"ojinjin_{alias}", Path(sd.oj_eval.BENCH_ALIASES[alias]), text_keys=("message", "text", "content"))

    # 10. DuckDB is_eval_frozen=1 + Pack L quarantined
    sh5, nk5, vd5 = set(), set(), set()
    con = duckdb.connect(str(duckdb_path), read_only=True)
    for txt, vid in con.execute("SELECT text, video_id FROM samples WHERE is_eval_frozen = 1").fetchall():
        _add(sh5, nk5, vd5, str(txt or "").strip(), vid=str(vid or "").strip())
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
                if not line.strip():
                    continue
                r = json.loads(line)
                _add(sh5, nk5, vd5, str(r.get("text") or "").strip(), vid=str(r.get("video_id") or "").strip())
    per_suite["frozen_and_packL_quar"] = (sh5, nk5, vd5)

    # + 23 Traps literal strings
    sh_t, nk_t, vd_t = set(), set(), set()
    for _, t_txt in list(sd.HUMAN_TRAPS_9) + list(sd.AI_TRAPS_5) + list(sd.MULTILINGUAL_TRAPS) + list(sd.PIFE_ADVERSARIAL_TRAPS):
        _add(sh_t, nk_t, vd_t, str(t_txt or "").strip())
    per_suite["traps_23"] = (sh_t, nk_t, vd_t)

    all_sha, all_norm, all_vid = set(), set(), set()
    for s_sh, s_nk, s_vd in per_suite.values():
        all_sha |= s_sh
        all_norm |= s_nk
        all_vid |= s_vd
    return per_suite, all_sha, all_norm, all_vid


@torch.no_grad()
def _score_v203_pro_gpu(
    texts: list[str],
    v203_pro_dir: Path,
    device: torch.device,
    batch_size: int = 384,
    outer_steps: int = 4,
    log_tag: str = "v2.0.3-Pro",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast length-sorted streaming GPU forward of v2.0.3-Pro-RTD12 returning (r0_lg, z_fused, p_cal)."""
    n = len(texts)
    if n == 0:
        return np.zeros((0,), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.float32)

    mf = json.loads((v203_pro_dir / "manifest.json").read_text(encoding="utf-8"))
    tok = BiliPickyBPETokenizer(v203_pro_dir / "bili_picky_bpe_12k.json")
    clm_p = v203_pro_dir / "charlm_v180.bin"
    clm = CompactCharLMV150.load(clm_p) if clm_p.is_file() else None

    model = MeguvizV180MesospherePrimeModel(
        arch=str(mf.get("arch", "pro_rtd12")),
        vocab_size=tok.vocab_size,
        max_len=int(mf.get("max_len", MAX_LEN_V140)),
        head_len=int(mf.get("head_len", HEAD_LEN_V140)),
        use_discourse_ops=bool(mf.get("use_discourse_ops", True)),
        use_ar_uloop=bool(mf.get("use_ar_uloop", True)),
        use_step_lora=bool(mf.get("use_step_lora", True)),
        step_lora_r=int(mf.get("step_lora_r", 8)),
        use_delta_rule=bool(mf.get("use_delta_rule", True)),
        use_b2b_hopfield=bool(mf.get("use_b2b_hopfield", True)),
        use_m6_ph=bool(mf.get("use_m6_ph", True)),
        use_m7_cnma_uisr=bool(mf.get("use_m7_cnma_uisr", True)),
        lardo_w8_core=bool(mf.get("lardo_w8_core", True)),
        pnbr_protect_tau=float(mf.get("pnbr_protect_tau", 3.0)),
        rtd_w8_top_layers=int(mf.get("rtd_w8_top_layers", 4)),
    ).to(device)
    ckpt_p = v203_pro_dir / "v2.0.3-Pro-RTD12_fp16_master.pt"
    sd_raw = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in sd_raw.items()}, strict=True)
    model.eval()

    fcache = _StrictGroupOOFFeatureCacheV170(
        tok,
        max_len=model.max_len,
        head_len=model.head_len,
        engram_buckets=model.engram_buckets,
        r0_b2=model.r0_b2,
        r0_b3=model.r0_b3,
        use_local_charlm=True,
        use_rust=True,
    )
    if clm is not None:
        fcache.set_group_oof_charlm([], {}, clm)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"

    r0_out = np.zeros((n,), dtype=np.float32)
    t4_out = np.zeros((n,), dtype=np.float32)
    order = sorted(range(n), key=lambda i: len(texts[i]))

    t0 = time.time()
    log_every = max(batch_size * 40, 16384)
    next_log = log_every
    for st in range(0, n, batch_size):
        idxs = order[st : st + batch_size]
        sub_rows = [{"text": texts[i]} for i in idxs]
        bk = _h2d_batch_v180(
            _collate_v180_cpu(
                sub_rows,
                fcache,
                include_meta=False,
                use_oof_charlm=False,
                need_quote_scope=model.use_discourse_ops,
            ),
            device,
        )
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            res = model(
                bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                outer_steps=outer_steps,
            )
        r0_np = res["logit_ai_r0"].float().cpu().numpy()
        t4_np = res[f"logit_ai_t{outer_steps}"].float().cpu().numpy()
        idxs_np = np.asarray(idxs, dtype=np.int64)
        r0_out[idxs_np] = r0_np
        t4_out[idxs_np] = t4_np
        done = st + len(idxs)
        if done >= next_log or done == n:
            dt = max(1e-3, time.time() - t0)
            rps = done / dt
            eta = (n - done) / max(1e-3, rps)
            print(f"  [{log_tag}] {done:,}/{n:,} ({100.0*done/n:.1f}%) | {rps:.0f} rows/s | ETA={eta:.1f}s", flush=True)
            next_log += log_every

    cv_fusion = mf.get("crossview_late_fusion") or {}
    t_ai = max(0.05, float(mf.get("temp_ai", 1.0)))
    lut_ai = mf.get("lut_ai_full")
    z_fused = apply_crossview_late_fusion(r0_out, t4_out, cv_fusion).astype(np.float32)
    p_raw = expit(np.clip(z_fused.astype(np.float64) / t_ai, -30.0, 30.0))
    p_cal = apply_spline_temp_lut(p_raw, lut_ai).astype(np.float32) if lut_ai is not None else p_raw.astype(np.float32)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return r0_out, z_fused, p_cal


def _symbol_balance_audit(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Computes AI vs Human counts & ratios across all Zero-[UNK] symbol groups."""
    ai_c, hu_c = Counter(), Counter()
    for r in rows:
        s = str(r.get("text") or "")
        is_ai = float(r.get("y_ai", 0.0)) >= 0.5
        for gname, rgx in _SYMBOL_GROUPS.items():
            if rgx.search(s):
                if is_ai:
                    ai_c[gname] += 1
                else:
                    hu_c[gname] += 1
    out: dict[str, dict[str, Any]] = {}
    for gname in _SYMBOL_GROUPS:
        a, h = int(ai_c[gname]), int(hu_c[gname])
        tot = a + h
        out[gname] = {
            "ai": a,
            "hu": h,
            "total": tot,
            "ai_share": round(a / float(max(1, tot)), 4),
            "ai_to_hu_ratio": round(a / float(max(1, h)), 3),
        }
    return out


def _build_symbol_cf_pairs(
    targeted_rows: list[dict[str, Any]],
    rng: random.Random,
    max_per_mode: int = 400,
) -> list[dict[str, Any]]:
    """Mines length-matched symbol-balanced minimal counterfactual pairs from verified targeted rows."""
    specs = [
        ("v210_cf_sym_curly", _SYMBOL_GROUPS["curly_quotes"], 1.35),
        ("v210_cf_sym_dash", _SYMBOL_GROUPS["dashes"], 1.40),
        ("v210_cf_sym_emoji", _SYMBOL_GROUPS["emoji_any_unicode"], 1.35),
        ("v210_cf_sym_bullet_spec", re.compile(r"[•·→❖✧❀✦▉★☆◆◇■□▲▼①②③④⑤]"), 1.40),
    ]
    pairs: list[dict[str, Any]] = []
    for mode, rgx, pw in specs:
        hu_p = [r for r in targeted_rows if r["y_ai"] <= 0.20 and 10 <= len(r["text"]) <= 220 and rgx.search(r["text"])]
        ai_p = [r for r in targeted_rows if r["y_ai"] >= 0.75 and 10 <= len(r["text"]) <= 220 and rgx.search(r["text"])]
        if not hu_p or not ai_p:
            continue
        ai_bk: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for a in ai_p:
            ai_bk[len(a["text"]) // 12].append(a)
        for lst in ai_bk.values():
            rng.shuffle(lst)
        rng.shuffle(hu_p)
        used_ai: set[str] = set()
        taken = 0
        for h in hu_p:
            if taken >= max_per_mode:
                break
            lh = len(h["text"])
            bk = lh // 12
            cand = None
            for db in (0, -1, 1, -2, 2):
                for a in ai_bk.get(bk + db, ()):
                    if a["sha16"] not in used_ai and abs(len(a["text"]) - lh) <= max(10, int(0.30 * lh)):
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
                "pair_weight": float(pw),
                "mode": mode,
            })
            taken += 1
    return pairs


def main() -> None:
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    t_all = time.time()

    ap = argparse.ArgumentParser(description="Build MeguvizCAC v2.1.0 Recall-Max Zero-Leakage Training Pack")
    ap.add_argument("--repo-root", type=Path, default=Path(r"d:\DevArea\MeguvizModel"))
    ap.add_argument("--v204-data-dir", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v204_colab_pack\data"))
    ap.add_argument("--v203-pro-dir", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v203_colab_release\stage5_edge\v2.0.3-Pro-RTD12"))
    ap.add_argument("--out-dir", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v210_train_pack\data"))
    ap.add_argument("--cal-vidguard", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v180_upload_pack\v180_cal_vidguard_40k.jsonl.gz"))
    ap.add_argument("--stage3-ckpt", type=Path, default=Path(r"C:\Users\Administrator\Downloads\stage3_bridge_bge_m3_best.pt"))
    ap.add_argument("--target-tail-ai", type=int, default=45000)
    ap.add_argument("--target-long-hybrid", type=int, default=10000)
    ap.add_argument("--target-armor-hu", type=int, default=35000)
    ap.add_argument("--bge-max-bs", type=int, default=96)
    ap.add_argument("--bge-max-tok", type=int, default=16384)
    ap.add_argument("--pro-bs", type=int, default=384)
    ap.add_argument("--seed", type=int, default=20262100)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    duckdb_path = args.repo_root / "master-db" / "meguviz_unified_corpus.duckdb"

    n_tgt_tail_ai = 120 if args.smoke_test else int(args.target_tail_ai)
    n_tgt_long_hyb = 60 if args.smoke_test else int(args.target_long_hybrid)
    n_tgt_armor_hu = 100 if args.smoke_test else int(args.target_armor_hu)

    # -----------------------------------------------------------------------
    # 1. Strict 10-Way + 23-Traps Zero-Leakage Blocklist
    # -----------------------------------------------------------------------
    per_suite_block, blk_sha, blk_norm, blk_vid = _build_10way_plus_traps_blocklist(
        args.repo_root, args.cal_vidguard, duckdb_path
    )
    print(
        f"[v2.1.0-Pack] 10-way+traps blocklist loaded: {len(blk_sha):,} hashes, "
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

    # -----------------------------------------------------------------------
    # 2. Carry Forward 100% of Verified v2.0.4 Targeted, Replay, CF, Meta11
    # -----------------------------------------------------------------------
    v204_tgt_p = args.v204_data_dir / "v204_targeted_pack.jsonl.gz"
    v204_tgt_e = args.v204_data_dir / "v204_targeted_emb64.npy"
    v204_rep_p = args.v204_data_dir / "v204_replay_clean_64k.jsonl.gz"
    v204_rep_e = args.v204_data_dir / "v204_replay_emb64.npy"
    v204_cf_p = args.v204_data_dir / "v204_cf_pairs.jsonl.gz"
    v204_m11_p = args.v204_data_dir / "v204_meta11_train.jsonl.gz"
    for p_req in (v204_tgt_p, v204_tgt_e, v204_rep_p, v204_rep_e, v204_cf_p, v204_m11_p):
        assert p_req.is_file(), f"Missing required v2.0.4 base file: {p_req}"

    v204_tgt_e64_arr = np.load(v204_tgt_e)
    v204_rep_e64_arr = np.load(v204_rep_e)

    targeted_rows: list[dict[str, Any]] = []
    targeted_emb64_list: list[np.ndarray] = []
    seen_all_sha: set[str] = set()
    seen_all_norm: set[str] = set()
    slice_counts: Counter = Counter()

    # Load carried-forward v2.0.4 targeted rows first (re-checking 10-way blocklist)
    v204_tgt_dropped = 0
    with gzip.open(v204_tgt_p, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if args.smoke_test and len(targeted_rows) >= 160:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            cl = str(r.get("text") or "").strip()
            vid = str(r.get("video_id") or "").strip()
            if not cl or _blocked(cl, cl, vid):
                v204_tgt_dropped += 1
                continue
            sh = str(r.get("sha16") or text_sha16_v140(cl))
            nk = _norm_key(cl)
            if sh in seen_all_sha or nk in seen_all_norm:
                continue
            oi = int(r.get("_orig_idx", i))
            seen_all_sha.add(sh)
            seen_all_norm.add(nk)
            r["sha16"] = sh
            r.setdefault("is_hybrid_mixed", 1 if "hybrid" in str(r.get("slice_tag", "")) else 0)
            r.setdefault("has_quoted_ai", 1 if "quoted" in str(r.get("slice_tag", "")) else 0)
            r["v210_source"] = "v204_carry"
            targeted_rows.append(r)
            targeted_emb64_list.append(v204_tgt_e64_arr[oi].astype(np.float16))
            slice_counts[str(r.get("slice_tag") or "v204_carry")] += 1

    # Load carried-forward v2.0.4 replay 64K (also mark seen so new targeted rows never duplicate replay!)
    replay_rows: list[dict[str, Any]] = []
    replay_keep_idx: list[int] = []
    rep_dropped = 0
    with gzip.open(v204_rep_p, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if args.smoke_test and len(replay_rows) >= 240:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            cl = str(r.get("text") or "").strip()
            vid = str(r.get("video_id") or "").strip()
            if not cl or _blocked(cl, cl, vid):
                rep_dropped += 1
                continue
            sh = str(r.get("sha16") or text_sha16_v140(cl))
            nk = _norm_key(cl)
            seen_all_sha.add(sh)
            seen_all_norm.add(nk)
            oi = int(r.get("_orig_idx", i))
            r["_orig_idx"] = len(replay_rows)
            r["sha16"] = sh
            replay_rows.append(r)
            replay_keep_idx.append(oi)
    rep_emb64 = v204_rep_e64_arr[np.asarray(replay_keep_idx, dtype=np.int64)].astype(np.float16)

    print(
        f"[v2.1.0-Pack] Carried v2.0.4 base: targeted={len(targeted_rows):,} (dropped={v204_tgt_dropped}) | "
        f"replay={len(replay_rows):,} (dropped={rep_dropped})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 3. Query v13 DuckDB `v_clean_train_non_gt500` (T0/T1) for +90,000 NEW Rows
    # -----------------------------------------------------------------------
    con = duckdb.connect(str(duckdb_path), read_only=True)
    db_rows = con.execute("""
        SELECT text, video_id, topic, origin_type, source_db, generator_model, plugin_mode,
               eff_origin_6way, epistemic_tier, trust_weight, eff_ai_score,
               has_promo_label, eff_promo_score, is_hybrid_mixed, has_quoted_ai, text_len
        FROM v_clean_train_non_gt500
        WHERE is_eval_frozen = 0
          AND epistemic_tier IN ('T0_DIAMOND_GOLD', 'T1_VERIFIED_CLEAN')
          AND eff_ai_score IS NOT NULL
          AND (eff_ai_score >= 70.0 OR eff_ai_score <= 25.0)
    """).fetchall()
    con.close()
    rng.shuffle(db_rows)

    new_rows: list[dict[str, Any]] = []

    def _try_add_new(
        raw_text: str,
        y_ai: float,
        y_pr: float,
        has_pr: float,
        slice_tag: str,
        video_id: str = "",
        tier: str = "T0_DIAMOND_GOLD",
        trust_weight: float = 1.25,
        is_hybrid_mixed: int = 0,
        has_quoted_ai: int = 0,
        r0_focus: int = 0,
        generator_model: str = "",
        plugin_mode: str = "",
        v210_source: str = "v210_mined",
    ) -> dict[str, Any] | None:
        raw_s = str(raw_text or "").strip()
        if len(raw_s) < 2 or "\ufffd" in raw_s:
            return None
        cl = canonicalize_zero_pii_v150(raw_s)[0]
        if len(cl) < 2:
            return None
        vid_s = str(video_id or "").strip()
        if _blocked(raw_s, cl, vid_s):
            return None
        sh = text_sha16_v140(cl)
        nk = _norm_key(cl)
        if sh in seen_all_sha or nk in seen_all_norm:
            return None
        seen_all_sha.add(sh)
        seen_all_norm.add(nk)
        rec = {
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
            "sub4": -1,
            "r0_focus": int(r0_focus),
            "is_hybrid_mixed": int(is_hybrid_mixed),
            "has_quoted_ai": int(has_quoted_ai),
            "generator_model": str(generator_model or ""),
            "plugin_mode": str(plugin_mode or ""),
            "v210_source": v210_source,
        }
        new_rows.append(rec)
        slice_counts[slice_tag] += 1
        return rec

    # Pre-filter clean non-blocked candidates into AI & Human pools (plus T0 pools for composed H-A-H / H-Quote)
    ai_candidates: list[dict[str, Any]] = []
    hu_candidates: list[dict[str, Any]] = []
    t0_ai_comp_pool: list[tuple[str, str, str, str]] = []  # (cl, vid, topic, gen)
    t0_hu_comp_pool: list[tuple[str, str, str]] = []       # (cl, vid, topic)
    db4_filtered = 0

    for row_t in db_rows:
        (
            txt, vid, topic, origin_t, src_db, gen_m, plug_m, orig6,
            tier, tw, ai_sc, has_pr_f, pr_sc, is_hyb, has_qai, tlen
        ) = row_t
        raw_s = str(txt or "").strip()
        if len(raw_s) < 2 or "\ufffd" in raw_s:
            continue
        if src_db == "db4_synth_v04_250k" and _RE_DB4_RESIDUAL.search(raw_s):
            db4_filtered += 1
            continue
        cl = canonicalize_zero_pii_v150(raw_s)[0]
        if len(cl) < 2:
            continue
        vid_s = str(vid or "").strip()
        if _blocked(raw_s, cl, vid_s):
            continue

        ya = float(ai_sc) / 100.0
        hp = 1.0 if (has_pr_f and pr_sc is not None) else 0.0
        yp = float(pr_sc) / 100.0 if (hp > 0.5 and pr_sc is not None) else 0.0
        tl = len(cl)
        gen_s = str(gen_m or "")
        plug_s = str(plug_m or orig6 or "")
        top_s = str(topic or "")

        # Collect verified T0 components for zero-leakage composed Long / Sandwich / Quote rows
        if tier == "T0_DIAMOND_GOLD":
            if ya >= 0.80 and 55 <= tl <= 260 and len(t0_ai_comp_pool) < 18000:
                if origin_t == "real_bili" or gen_s in _NICHE_MODELS or len(t0_ai_comp_pool) < 12000:
                    t0_ai_comp_pool.append((cl, vid_s, top_s, gen_s or src_db))
            elif ya <= 0.15 and origin_t == "real_bili" and 12 <= tl <= 95 and len(t0_hu_comp_pool) < 24000:
                t0_hu_comp_pool.append((cl, vid_s, top_s))

        sh = text_sha16_v140(cl)
        nk = _norm_key(cl)
        if sh in seen_all_sha or nk in seen_all_norm:
            continue

        item = {
            "raw": raw_s, "cl": cl, "sh": sh, "nk": nk, "vid": vid_s, "topic": top_s,
            "origin": str(origin_t or ""), "src_db": str(src_db or ""), "gen": gen_s,
            "plug": plug_s, "orig6": str(orig6 or ""), "tier": str(tier or ""),
            "tw": float(tw or 1.0), "ya": ya, "yp": yp, "hp": hp,
            "is_hyb": int(is_hyb or 0), "has_qai": int(has_qai or 0), "tl": tl,
        }
        if ya >= 0.70:
            ai_candidates.append(item)
        elif ya <= 0.25:
            hu_candidates.append(item)

    print(
        f"[v2.1.0-Pack] Unseen clean candidates: AI={len(ai_candidates):,}, HU={len(hu_candidates):,} "
        f"(db4_filtered={db4_filtered:,}, t0_comp_ai={len(t0_ai_comp_pool):,}, t0_comp_hu={len(t0_hu_comp_pool):,})",
        flush=True,
    )

    # --- 3A. `+10,000` Long-Form (>=300c) & Hybrid/Sandwich Balance Repair (`v210_long_hybrid`) ---
    lh_added = 0
    real_lh_cap = 20 if args.smoke_test else n_tgt_long_hyb
    # Step 3A-1: ALL remaining clean non-frozen >=300c AI, hybrid AI, and quoted-AI Humans
    for it in ai_candidates:
        if lh_added >= real_lh_cap:
            break
        if it["tl"] >= 300:
            if _try_add_new(
                it["cl"], it["ya"], it["yp"], it["hp"], "v210_long_ai_real",
                video_id=it["vid"], tier=it["tier"], trust_weight=max(it["tw"], 1.35),
                is_hybrid_mixed=it["is_hyb"], generator_model=it["gen"], plugin_mode=it["plug"],
            ):
                lh_added += 1
        elif it["is_hyb"] == 1 or it["orig6"] == "Human-Assisted":
            if _try_add_new(
                it["cl"], it["ya"], it["yp"], it["hp"], "v210_hybrid_ai_real",
                video_id=it["vid"], tier=it["tier"], trust_weight=max(it["tw"], 1.40),
                is_hybrid_mixed=1, generator_model=it["gen"], plugin_mode=it["plug"],
            ):
                lh_added += 1

    for it in hu_candidates:
        if lh_added >= real_lh_cap:
            break
        if it["has_qai"] == 1 and it["ya"] <= 0.20:
            if _try_add_new(
                it["cl"], it["ya"], it["yp"], it["hp"], "v210_quoted_hu_real",
                video_id=it["vid"], tier=it["tier"], trust_weight=max(it["tw"], 1.40),
                has_quoted_ai=1, r0_focus=1,
            ):
                lh_added += 1

    # Step 3A-2: Deterministic Zero-Leakage Composed Pairs (Stitched >=300c T0 AI + Paired H-A-H vs H-Quote-AI!)
    rem_lh = max(0, n_tgt_long_hyb - lh_added)
    n_stitch_tgt = rem_lh // 3
    n_pair_tgt = (rem_lh - n_stitch_tgt) // 2

    rng.shuffle(t0_ai_comp_pool)
    rng.shuffle(t0_hu_comp_pool)

    # (i) Stitched Long >=300c T0 AI (disjoint video_id & topic)
    ai_seps = ("\n\n", "\n另外，", "\n其次，", "\n此外，", "\n补充一点：")
    stitched_cnt = 0
    cursor_a = 0
    max_attempts = max(200, n_stitch_tgt * 6)
    for _ in range(max_attempts):
        if stitched_cnt >= n_stitch_tgt or len(t0_ai_comp_pool) < 3:
            break
        parts: list[str] = []
        used_v, used_t = set(), set()
        tot_len = 0
        for _k in range(4):
            a_txt, a_vid, a_top, _ = t0_ai_comp_pool[cursor_a % len(t0_ai_comp_pool)]
            cursor_a += 1
            if (a_vid and a_vid in used_v) or (a_top and a_top in used_t):
                continue
            parts.append(a_txt)
            if a_vid:
                used_v.add(a_vid)
            if a_top:
                used_t.add(a_top)
            tot_len += len(a_txt)
            if tot_len >= 325 and len(parts) >= 2:
                break
        if len(parts) < 2 or tot_len < 305:
            continue
        sep = rng.choice(ai_seps)
        stitched_txt = sep.join(parts)
        if len(stitched_txt) < 305 or len(stitched_txt) > 1200:
            continue
        if _try_add_new(
            stitched_txt, 1.0, 0.0, 0.0, "v210_stitched_long_ai",
            video_id="", tier="T0_DIAMOND_GOLD", trust_weight=1.30,
            is_hybrid_mixed=0, v210_source="v210_composed_long",
        ):
            stitched_cnt += 1
            lh_added += 1

    # (ii) Paired H-A-H / A-H Sandwich AI (y_ai=1, is_hybrid_mixed=1) + H-Quote-AI Human (y_ai=0, has_quoted_ai=1)
    quote_templates = (
        lambda h1, aq, h2: f"评论区有人发了这么一段：“{aq}” 笑死，{h2}",
        lambda h1, aq, h2: f"{h1}\n> {aq}\n这明显是AI味拉满的回复吧，{h2}",
        lambda h1, aq, h2: f"前面有个评论写着「{aq}」，我真绷不住了，{h2}",
        lambda h1, aq, h2: f"刚拿去问了一嘴大模型它给我回：“{aq}”——{h2}",
        lambda h1, aq, h2: f"{h1}，原话是『{aq}』，搁这糊弄谁呢，{h2}",
        lambda h1, aq, h2: f"引用楼上那句：“{aq}”。说实话，{h2}",
    )
    hah_vs_quote_cf: list[dict[str, Any]] = []
    pair_cnt = 0
    cur_pa = len(t0_ai_comp_pool) // 3
    cur_ph = 0
    max_p_att = max(200, n_pair_tgt * 5)
    for pi in range(max_p_att):
        if pair_cnt >= n_pair_tgt or not t0_ai_comp_pool or len(t0_hu_comp_pool) < 2:
            break
        a_txt, a_vid, a_top, _ = t0_ai_comp_pool[cur_pa % len(t0_ai_comp_pool)]
        cur_pa += 1
        h1_txt, h1_vid, _ = t0_hu_comp_pool[cur_ph % len(t0_hu_comp_pool)]
        h2_txt, h2_vid, _ = t0_hu_comp_pool[(cur_ph + 1) % len(t0_hu_comp_pool)]
        cur_ph += 2
        if h1_txt == h2_txt:
            continue

        # Build Sandwich AI (55% H-A-H, 25% H-A, 20% A-H)
        mod_r = pi % 20
        if mod_r < 11:
            sand_txt = f"{h1_txt}\n{a_txt}\n{h2_txt}"
        elif mod_r < 16:
            sand_txt = f"{h1_txt}\n{a_txt}"
        else:
            sand_txt = f"{a_txt}\n{h2_txt}"

        # Build Paired H-Quote-AI Human sharing the same AI core
        a_q = a_txt[:160].rstrip(" \n")
        q_txt = quote_templates[pi % len(quote_templates)](h1_txt, a_q, h2_txt)

        rec_s = _try_add_new(
            sand_txt, 1.0, 0.0, 0.0, "v210_sandwich_hah_ai",
            video_id="", tier="T0_DIAMOND_GOLD", trust_weight=1.35,
            is_hybrid_mixed=1, v210_source="v210_composed_sandwich",
        )
        rec_q = _try_add_new(
            q_txt, 0.0, 0.0, 0.0, "v210_quoted_ai_hu",
            video_id="", tier="T0_DIAMOND_GOLD", trust_weight=1.40,
            has_quoted_ai=1, r0_focus=1, v210_source="v210_composed_quote",
        )
        if rec_s is not None and rec_q is not None:
            pair_cnt += 1
            lh_added += 2
            if len(hah_vs_quote_cf) < (24 if args.smoke_test else 2200):
                hah_vs_quote_cf.append({
                    "ai_text": rec_s["text"],
                    "human_text": rec_q["text"],
                    "pair_weight": 1.45,
                    "mode": "v210_cf_hah_vs_quote",
                })
        elif rec_s is not None or rec_q is not None:
            lh_added += 1

    print(
        f"[v2.1.0-Pack] 3A Long/Hybrid built: total={lh_added:,} "
        f"(stitched_long_ai={stitched_cnt:,}, sandwich_quote_pairs={pair_cnt:,}, cf_pairs={len(hah_vs_quote_cf):,})",
        flush=True,
    )

    # --- 3B. `+45,000` Inverse-Frequency Stratified Long-Tail AI (`v210_tail_ai`) ---
    tail_ai_added = 0
    # Priority 1: Take ALL remaining clean rare/niche AI (real_bili AI, niche generators, rare AI symbols/emotes)
    rare_ai_prio: list[dict[str, Any]] = []
    strat_ai_buckets: dict[tuple[str, str, str, int, int, int], list[dict[str, Any]]] = defaultdict(list)

    for it in ai_candidates:
        if it["sh"] in seen_all_sha or it["nk"] in seen_all_norm:
            continue
        cl = it["cl"]
        has_be = 1 if _SYMBOL_GROUPS["bracket_emote"].search(cl) else 0
        has_ue = 1 if _SYMBOL_GROUPS["emoji_any_unicode"].search(cl) else 0
        has_sp = 1 if _RE_SPECIAL_PUNCT.search(cl) else 0
        no_per = 1 if ("。" not in cl) else 0
        is_rare_sym = bool(
            _SYMBOL_GROUPS["emoji_commerce_bait"].search(cl)
            or _SYMBOL_GROUPS["emoji_face_react"].search(cl)
            or _SYMBOL_GROUPS["ellipsis"].search(cl)
            or _SYMBOL_GROUPS["backtick"].search(cl)
            or has_be
        )
        is_rare_src = (it["origin"] == "real_bili") or (it["src_db"] in _REAL_AI_DBS) or (it["gen"] in _NICHE_MODELS)
        if is_rare_src or is_rare_sym:
            rare_ai_prio.append(it)
        else:
            gb = it["gen"] if it["gen"] else it["src_db"]
            pb = it["plug"] if it["plug"] else "unknown"
            sk = (gb, pb, _len_bin(it["tl"]), no_per, has_be or has_ue, has_sp)
            strat_ai_buckets[sk].append(it)

    rng.shuffle(rare_ai_prio)
    for it in rare_ai_prio:
        if tail_ai_added >= n_tgt_tail_ai:
            break
        st_tag = "v210_tail_ai_real_niche" if ((it["origin"] == "real_bili") or (it["src_db"] in _REAL_AI_DBS) or (it["gen"] in _NICHE_MODELS)) else "v210_tail_ai_sym"
        if _try_add_new(
            it["cl"], it["ya"], it["yp"], it["hp"], st_tag,
            video_id=it["vid"], tier=it["tier"], trust_weight=max(it["tw"], 1.30),
            is_hybrid_mixed=it["is_hyb"], r0_focus=1 if it["tl"] <= 65 else 0,
            generator_model=it["gen"], plugin_mode=it["plug"],
        ):
            tail_ai_added += 1

    # Priority 2: Inverse-Frequency Round-Robin Stratified sampling across ALL `(gen, plugin, len_bin, no_period, emote/emoji, special_punct)` buckets!
    bucket_keys = list(strat_ai_buckets.keys())
    for bk in bucket_keys:
        rng.shuffle(strat_ai_buckets[bk])
    bucket_ptrs = {bk: 0 for bk in bucket_keys}
    active_bks = list(bucket_keys)
    while tail_ai_added < n_tgt_tail_ai and active_bks:
        rng.shuffle(active_bks)
        next_active: list[tuple[str, str, str, int, int, int]] = []
        for bk in active_bks:
            if tail_ai_added >= n_tgt_tail_ai:
                break
            lst = strat_ai_buckets[bk]
            ptr = bucket_ptrs[bk]
            added_one = False
            while ptr < len(lst):
                it = lst[ptr]
                ptr += 1
                if _try_add_new(
                    it["cl"], it["ya"], it["yp"], it["hp"], "v210_tail_ai_strat",
                    video_id=it["vid"], tier=it["tier"], trust_weight=max(it["tw"], 1.20),
                    is_hybrid_mixed=it["is_hyb"], r0_focus=1 if it["tl"] <= 65 else 0,
                    generator_model=it["gen"], plugin_mode=it["plug"],
                ):
                    tail_ai_added += 1
                    added_one = True
                    break
            bucket_ptrs[bk] = ptr
            if ptr < len(lst) and added_one:
                next_active.append(bk)
        active_bks = next_active

    print(
        f"[v2.1.0-Pack] 3B Stratified Long-Tail AI built: {tail_ai_added:,}/{n_tgt_tail_ai:,} "
        f"(rare_prio_pool={len(rare_ai_prio):,}, strata_buckets={len(bucket_keys):,})",
        flush=True,
    )

    # --- 3C. `+35,000` Symbol-Balanced & Hard Human Armor (`v210_armor_sym_hu`) ---
    hu_added = 0
    hu_quotas = {
        "v210_hu_long300": 4000,
        "v210_hu_sym_dash": 1900,
        "v210_hu_sym_geom": 750,
        "v210_hu_sym_backtick": 1600,
        "v210_hu_sym_comm_emoji": 700,
        "v210_hu_sym_bullet": 2800,
        "v210_hu_sym_curly": 4200,
        "v210_hu_sym_ellipsis": 3000,
        "v210_hu_sym_unicode_emoji": 5000,
        "v210_hu_cjk_space": 3500,
        "v210_hu_prompt_roast": 3500,
        "v210_hu_tech_struct": 4500,
    }
    if args.smoke_test:
        hu_quotas = {k: 8 for k in hu_quotas}
    hu_cur = Counter()

    # Pass 1 on hu_candidates: prioritize verified real_bili Humans for rare symbol groups + long300 first!
    for it in hu_candidates:
        if hu_added >= n_tgt_armor_hu:
            break
        if it["ya"] > 0.20 or it["origin"] != "real_bili":
            continue
        cl = it["cl"]
        tag = None
        tw_b = 1.35
        if it["tl"] >= 300 and hu_cur["v210_hu_long300"] < hu_quotas["v210_hu_long300"]:
            tag, tw_b = "v210_hu_long300", 1.35
        elif _SYMBOL_GROUPS["dashes"].search(cl) and hu_cur["v210_hu_sym_dash"] < hu_quotas["v210_hu_sym_dash"]:
            tag, tw_b = "v210_hu_sym_dash", 1.45
        elif _SYMBOL_GROUPS["special_geom_circ"].search(cl) and hu_cur["v210_hu_sym_geom"] < hu_quotas["v210_hu_sym_geom"]:
            tag, tw_b = "v210_hu_sym_geom", 1.45
        elif _SYMBOL_GROUPS["backtick"].search(cl) and hu_cur["v210_hu_sym_backtick"] < hu_quotas["v210_hu_sym_backtick"]:
            tag, tw_b = "v210_hu_sym_backtick", 1.40
        elif _SYMBOL_GROUPS["emoji_commerce_bait"].search(cl) and hu_cur["v210_hu_sym_comm_emoji"] < hu_quotas["v210_hu_sym_comm_emoji"]:
            tag, tw_b = "v210_hu_sym_comm_emoji", 1.40
        elif _SYMBOL_GROUPS["bullet_arrow"].search(cl) and hu_cur["v210_hu_sym_bullet"] < hu_quotas["v210_hu_sym_bullet"]:
            tag, tw_b = "v210_hu_sym_bullet", 1.40
        elif _SYMBOL_GROUPS["curly_quotes"].search(cl) and hu_cur["v210_hu_sym_curly"] < hu_quotas["v210_hu_sym_curly"]:
            tag, tw_b = "v210_hu_sym_curly", 1.35
        elif _SYMBOL_GROUPS["ellipsis"].search(cl) and hu_cur["v210_hu_sym_ellipsis"] < hu_quotas["v210_hu_sym_ellipsis"]:
            tag, tw_b = "v210_hu_sym_ellipsis", 1.35
        elif (_SYMBOL_GROUPS["emoji_face_react"].search(cl) or _SYMBOL_GROUPS["emoji_any_unicode"].search(cl)) and hu_cur["v210_hu_sym_unicode_emoji"] < hu_quotas["v210_hu_sym_unicode_emoji"]:
            tag, tw_b = "v210_hu_sym_unicode_emoji", 1.35

        if tag is not None:
            if _try_add_new(
                cl, it["ya"], it["yp"], it["hp"], tag,
                video_id=it["vid"], tier=it["tier"], trust_weight=max(it["tw"], tw_b), r0_focus=1,
            ):
                hu_cur[tag] += 1
                hu_added += 1

    # Pass 2 on hu_candidates: hard human armor (CJK-space, prompt-roast/banter, tech/structured) + stratified top-up
    hu_general_reserve: list[dict[str, Any]] = []
    for it in hu_candidates:
        if hu_added >= n_tgt_armor_hu:
            break
        if it["sh"] in seen_all_sha or it["nk"] in seen_all_norm:
            continue
        if it["ya"] > 0.20 or it["origin"] != "real_bili":
            continue
        cl = it["cl"]
        tag = None
        if _RE_CJK_SPACE.search(cl) and 10 <= it["tl"] <= 140 and hu_cur["v210_hu_cjk_space"] < hu_quotas["v210_hu_cjk_space"]:
            tag = "v210_hu_cjk_space"
        elif _RE_PROMPT_ROAST_BANTER.search(cl) and hu_cur["v210_hu_prompt_roast"] < hu_quotas["v210_hu_prompt_roast"]:
            tag = "v210_hu_prompt_roast"
        elif _RE_TECH_STRUCT.search(cl) and it["tl"] >= 24 and hu_cur["v210_hu_tech_struct"] < hu_quotas["v210_hu_tech_struct"]:
            tag = "v210_hu_tech_struct"
        elif len(hu_general_reserve) < 25000:
            hu_general_reserve.append(it)
            continue

        if tag is not None:
            if _try_add_new(
                cl, it["ya"], it["yp"], it["hp"], tag,
                video_id=it["vid"], tier=it["tier"], trust_weight=max(it["tw"], 1.35), r0_focus=1,
            ):
                hu_cur[tag] += 1
                hu_added += 1

    # Top up remaining quota to exact n_tgt_armor_hu from verified real_bili Humans (preferring T0)
    hu_general_reserve.sort(key=lambda x: 0 if x["tier"] == "T0_DIAMOND_GOLD" else 1)
    for it in hu_general_reserve:
        if hu_added >= n_tgt_armor_hu:
            break
        if _try_add_new(
            it["cl"], it["ya"], it["yp"], it["hp"], "v210_hu_armor_diverse",
            video_id=it["vid"], tier=it["tier"], trust_weight=max(it["tw"], 1.20), r0_focus=0,
        ):
            hu_added += 1

    print(
        f"[v2.1.0-Pack] 3C Symbol-Balanced & Hard Human Armor built: {hu_added:,}/{n_tgt_armor_hu:,} | breakdown={dict(hu_cur)}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 4A. RTX 4060 Ti BGE-M3 Scoring on ONLY Newly Mined Rows (`new_rows`)
    # -----------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    new_emb64 = np.zeros((len(new_rows), 64), dtype=np.float16)

    if new_rows:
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
        print(
            f"[v2.1.0-BGE-M3] Loaded {hf_name} ({args.stage3_ckpt.name}, K={k_t}) on {device} ({amp_dtype}) "
            f"for {len(new_rows):,} newly mined rows",
            flush=True,
        )
        raw_ai_new, raw_pr_new, emb64_new = _predict_prism_async(
            m_bge,
            tok_bge,
            [r["text"] for r in new_rows],
            device,
            max_len=384,
            head_len=256,
            amp_dtype=amp_dtype,
            prefix_ids=prefix_ids,
            max_tokens=args.bge_max_tok,
            max_bs=args.bge_max_bs,
            return_emb64=True,
            log_tag="BGE-M3-v210-New",
        )
        temp_ai_bge, temp_pr_bge = 0.95, 0.90
        bge_conflict_muted = 0
        for i, r in enumerate(new_rows):
            b_ai = float(np.clip(raw_ai_new[i] / temp_ai_bge, -10.0, 10.0))
            b_pr = float(np.clip(raw_pr_new[i] / temp_pr_bge, -10.0, 10.0))
            r["t_ai_bge3"] = round(b_ai, 5)
            r["t_pr_bge3"] = round(b_pr, 5)
            r["t_ai_blend"] = round(b_ai, 5)
            new_emb64[i] = emb64_new[i].astype(np.float16)
            is_composed = str(r.get("v210_source", "")).startswith("v210_composed")
            is_t0_or_sym = (r.get("epistemic_tier") == "T0_DIAMOND_GOLD") or str(r.get("slice_tag", "")).startswith("v210_hu_")
            if (is_composed or is_t0_or_sym) and abs(float(expit(b_ai)) - float(r["y_ai"])) > 0.45:
                r["has_teacher"] = 0.0
                bge_conflict_muted += 1
            else:
                r["has_teacher"] = 1.0
        del m_bge
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[v2.1.0-BGE-M3] Done scoring {len(new_rows):,} new rows (conflict_muted={bge_conflict_muted:,})", flush=True)
    else:
        bge_conflict_muted = 0

    # Combine carried v2.0.4 targeted + newly mined rows, shuffle cleanly while keeping emb64 aligned!
    all_tgt_rows = targeted_rows + new_rows
    all_tgt_e64 = np.concatenate(
        [np.stack(targeted_emb64_list, axis=0), new_emb64] if targeted_emb64_list else [new_emb64],
        axis=0,
    ).astype(np.float16)
    perm = list(range(len(all_tgt_rows)))
    rng.shuffle(perm)
    all_tgt_rows = [all_tgt_rows[i] for i in perm]
    all_tgt_e64 = all_tgt_e64[np.asarray(perm, dtype=np.int64)]
    for idx, r in enumerate(all_tgt_rows):
        r["_orig_idx"] = idx

    # -----------------------------------------------------------------------
    # 4B. RTX 4060 Ti `v2.0.3-Pro-RTD12` Hard-Margin Pre-Scoring on ALL Targeted + Replay!
    # -----------------------------------------------------------------------
    print(
        f"[v2.1.0-ProScore] Scoring ALL targeted ({len(all_tgt_rows):,}) + replay ({len(replay_rows):,}) "
        f"with {args.v203_pro_dir.name} on {device}...",
        flush=True,
    )
    all_score_texts = [r["text"] for r in all_tgt_rows] + [r["text"] for r in replay_rows]
    r0_all, z_all, p_all = _score_v203_pro_gpu(
        all_score_texts, args.v203_pro_dir, device, batch_size=args.pro_bs, outer_steps=4, log_tag="v2.0.3-Pro-RTD12"
    )
    n_t = len(all_tgt_rows)
    tgt_margins: list[float] = []
    for i, r in enumerate(all_tgt_rows):
        y_bin = 1.0 if float(r.get("y_ai", 0.0)) >= 0.5 else 0.0
        dm = abs(y_bin - float(p_all[i]))
        r["r0_v203_pro"] = round(float(r0_all[i]), 4)
        r["z_v203_pro"] = round(float(z_all[i]), 4)
        r["p_v203_pro"] = round(float(p_all[i]), 5)
        r["diff_margin"] = round(float(dm), 5)
        tgt_margins.append(dm)

    rep_margins: list[float] = []
    for j, r in enumerate(replay_rows):
        k = n_t + j
        y_bin = 1.0 if float(r.get("y_ai", 0.0)) >= 0.5 else 0.0
        dm = abs(y_bin - float(p_all[k]))
        r["r0_v203_pro"] = round(float(r0_all[k]), 4)
        r["z_v203_pro"] = round(float(z_all[k]), 4)
        r["p_v203_pro"] = round(float(p_all[k]), 5)
        r["diff_margin"] = round(float(dm), 5)
        rep_margins.append(dm)

    print(
        f"[v2.1.0-ProScore] Targeted diff_margin mean={np.mean(tgt_margins):.4f} hard(>0.30)={np.mean(np.array(tgt_margins)>0.30)*100:.1f}% | "
        f"Replay diff_margin mean={np.mean(rep_margins):.4f} hard(>0.30)={np.mean(np.array(rep_margins)>0.30)*100:.1f}%",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 5. Expand CF Pairs (`v204_cf` + `H-A-H vs H-Quote` + Symbol-Matched Minimal Pairs)
    # -----------------------------------------------------------------------
    cf_out: list[dict[str, Any]] = []
    cf_dropped = 0
    with gzip.open(v204_cf_p, "rt", encoding="utf-8") as cf_f:
        for line in cf_f:
            if args.smoke_test and len(cf_out) >= 48:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            at, ht = str(r.get("ai_text") or "").strip(), str(r.get("human_text") or "").strip()
            if not at or not ht or _blocked(at, at) or _blocked(ht, ht):
                cf_dropped += 1
                continue
            cf_out.append(r)

    sym_cf = _build_symbol_cf_pairs(all_tgt_rows, rng, max_per_mode=8 if args.smoke_test else 400)
    cf_out.extend(hah_vs_quote_cf)
    cf_out.extend(sym_cf)
    rng.shuffle(cf_out)
    cf_mode_counts = Counter(str(x.get("mode", "")) for x in cf_out)
    print(
        f"[v2.1.0-Pack] CF pairs total={len(cf_out):,} (carried_dropped={cf_dropped}, "
        f"new_hah_quote={len(hah_vs_quote_cf):,}, new_sym={len(sym_cf):,}) | modes={dict(cf_mode_counts)}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 6. Reuse & 10-Way Verify Meta11 Training Set
    # -----------------------------------------------------------------------
    meta11_rows: list[dict[str, Any]] = []
    meta11_vids: set[str] = set()
    m11_dropped = 0
    with gzip.open(v204_m11_p, "rt", encoding="utf-8") as mf:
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

    # -----------------------------------------------------------------------
    # 7. Write All Packed Artifacts
    # -----------------------------------------------------------------------
    p_tgt = args.out_dir / "v210_targeted_pack.jsonl.gz"
    p_tgt_e64 = args.out_dir / "v210_targeted_emb64.npy"
    p_rep = args.out_dir / "v210_replay_clean_64k.jsonl.gz"
    p_rep_e64 = args.out_dir / "v210_replay_emb64.npy"
    p_cf = args.out_dir / "v210_cf_pairs.jsonl.gz"
    p_m11 = args.out_dir / "v210_meta11_train.jsonl.gz"
    p_cal_dst = args.out_dir / "v180_cal_vidguard_40k.jsonl.gz"

    with gzip.open(p_tgt, "wt", encoding="utf-8") as f:
        for r in all_tgt_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.save(p_tgt_e64, np.asarray(all_tgt_e64, dtype=np.float16))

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

    # -----------------------------------------------------------------------
    # 8. Independent Reload 10-Way + 23-Traps Zero-Leakage Audit & Symbol Audit
    # -----------------------------------------------------------------------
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

    sym_audit_tgt = _symbol_balance_audit(all_tgt_rows)
    sym_audit_all = _symbol_balance_audit(all_tgt_rows + replay_rows)

    n_tgt_ai = sum(1 for r in all_tgt_rows if float(r["y_ai"]) >= 0.5)
    n_tgt_hu = len(all_tgt_rows) - n_tgt_ai
    n_tgt_long_ai = sum(1 for r in all_tgt_rows if float(r["y_ai"]) >= 0.5 and len(r["text"]) >= 300)
    n_tgt_long_hu = sum(1 for r in all_tgt_rows if float(r["y_ai"]) < 0.5 and len(r["text"]) >= 300)
    n_tgt_hyb = sum(1 for r in all_tgt_rows if int(r.get("is_hybrid_mixed", 0)) == 1)
    n_tgt_qai = sum(1 for r in all_tgt_rows if int(r.get("has_quoted_ai", 0)) == 1)

    manifest = {
        "version": "v2.1.0-train-pack",
        "smoke_test": bool(args.smoke_test),
        "bge_m3_ckpt": str(args.stage3_ckpt.name),
        "v203_pro_scorer": str(args.v203_pro_dir.name),
        "counts": {
            "targeted_total": len(all_tgt_rows),
            "targeted_carried_v204": len(targeted_rows),
            "targeted_newly_mined": len(new_rows),
            "targeted_ai": n_tgt_ai,
            "targeted_hu": n_tgt_hu,
            "targeted_long300_ai": n_tgt_long_ai,
            "targeted_long300_hu": n_tgt_long_hu,
            "targeted_hybrid_ai": n_tgt_hyb,
            "targeted_quoted_hu": n_tgt_qai,
            "new_tail_ai": tail_ai_added,
            "new_long_hybrid": lh_added,
            "new_armor_sym_hu": hu_added,
            "replay_64k": len(replay_rows),
            "cf_pairs": len(cf_out),
            "cf_pairs_new_hah_quote": len(hah_vs_quote_cf),
            "cf_pairs_new_symbol": len(sym_cf),
            "meta11_rows": len(meta11_rows),
            "meta11_ai": sum(1 for r in meta11_rows if r["y_ai"] == 1),
            "meta11_mixed_vids": len(meta11_vids),
        },
        "reconciliation": {
            "db4_residual_filtered": db4_filtered,
            "bge_new_conflict_muted": bge_conflict_muted,
            "v204_tgt_dropped_10way": v204_tgt_dropped,
            "replay_dropped_10way": rep_dropped,
            "cf_dropped_10way": cf_dropped,
            "meta11_dropped_10way": m11_dropped,
        },
        "v203_pro_difficulty_stats": {
            "targeted_mean_margin": round(float(np.mean(tgt_margins)), 5),
            "targeted_hard_gt030_frac": round(float(np.mean(np.asarray(tgt_margins) > 0.30)), 4),
            "targeted_hard_gt050_frac": round(float(np.mean(np.asarray(tgt_margins) > 0.50)), 4),
            "replay_mean_margin": round(float(np.mean(rep_margins)), 5),
            "replay_hard_gt030_frac": round(float(np.mean(np.asarray(rep_margins) > 0.30)), 4),
            "replay_hard_gt050_frac": round(float(np.mean(np.asarray(rep_margins) > 0.50)), 4),
        },
        "targeted_slices": dict(slice_counts),
        "cf_modes": dict(cf_mode_counts),
        "symbol_balance_targeted": sym_audit_tgt,
        "symbol_balance_targeted_plus_replay": sym_audit_all,
        "zero_leakage_overlap_audit": overlap_audit,
        "sha256": {
            p.name: _sha256_file(p)
            for p in (p_tgt, p_tgt_e64, p_rep, p_rep_e64, p_cf, p_m11, p_cal_dst)
        },
        "sizes_mib": {
            p.name: round(p.stat().st_size / 1048576.0, 3)
            for p in (p_tgt, p_tgt_e64, p_rep, p_rep_e64, p_cf, p_m11, p_cal_dst)
        },
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    (args.out_dir / "v210_pack_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[v2.1.0-Pack DONE] elapsed={manifest['elapsed_seconds']}s | 10-Way+Traps 0/0 verified! "
        f"Targeted={len(all_tgt_rows):,} (AI={n_tgt_ai:,}, HU={n_tgt_hu:,}, LongAI={n_tgt_long_ai:,}, LongHU={n_tgt_long_hu:,}) | "
        f"Sizes MiB={manifest['sizes_mib']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
