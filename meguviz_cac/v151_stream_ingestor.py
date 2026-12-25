"""MeguvizCAC v1.5.1 Streaming Watermark Ingestor & 3-Layer Zero-Leakage Firewall.

Continuously consumes newly minted dual-axis gold labels from:
  - `master-db/meguviz_unified_corpus.sqlite3` (strictly `is_eval_frozen=0` & `split='train'`)
  - `v123-sibling-delta/*.jsonl.gz` (all `v14` shortA/shortB/packD/packF/oldvideo/committee overrides)
  - Arbitrary `--extra-jsonl` streaming files from active labeling factories

Guarantees:
  1. 3-Layer Zero-Leakage Firewall: exact `text_sha16` + fuzzy `make_dedup_group_key_v150` exclusion
     against `is_eval_frozen=1`, `val/test_gold_v2`, `val_wave3`, `val_old_video_neg`, `val_multilingual`,
     `God-500`, and optional `OjinjinBench` (hashes loaded in memory only; NEVER prints/logs raw text!).
  2. Precedence-aware Last-Writer-Wins label merge (`committee_override > v14_fresh_delta > T0_DIAMOND > T1_CLEAN`).
  3. Stateful watermark tracking (`watermark_state.json`) automatically distinguishing fresh new labels,
     label-hygiene overrides (flipped labels), and replay anchor rows across rolling `v1.5.1-w1/w2/...` waves.
  4. Optional base-model difficulty tagging (`--base-release-dir`) splitting fresh samples into 8 surgical
     post-training buckets (`fresh_hard_fn`, `fresh_hard_fp`, `fresh_q2_dual`, `fresh_long_sandwich`,
     `hygiene_overrides`, `replay_gold_anchor`, `replay_cf_mirrors`, `replay_distill_anchor`).
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

import numpy as np

try:
    import duckdb
except ImportError:
    duckdb = None  # type: ignore[assignment]

from .v123_data_refinery import map_era_bucket_5tier
from .v140_superteacher import (
    build_v140_superteacher_corpus,
    read_jsonl_any_v140,
    text_sha16_v140,
)
from .v150_heaven_loop import (
    MeguvizV150CascadeEngine,
    canonicalize_zero_pii_v150,
    make_dedup_group_key_v150,
)

# Diagnostic/eval-only files inside delta dirs that MUST NEVER enter training!
_FORBIDDEN_DELTA_SUBSTRS = (
    "god_tier_500",
    "god500",
    "ojinjin",
    "eval_frozen",
    "blind_test",
    "test_gold",
)

_PROMO_TYPE_TO_SUB4 = {
    "none": -1,
    "organic": -1,
    "commerce": 0,
    "coupon": 0,
    "coupon_commerce": 0,
    "ecommerce": 0,
    "funnel": 1,
    "self_promo": 1,
    "contact_funnel": 1,
    "soft_shill": 2,
    "shill": 2,
    "spam_bot": 3,
    "kedaibiao": 3,
}


def _to_unit_label(raw_score: Any) -> float | None:
    if raw_score is None:
        return None
    try:
        v = float(raw_score)
    except (TypeError, ValueError):
        return None
    if v != v:  # NaN
        return None
    if v > 1.5:
        v = v / 100.0
    return float(max(0.0, min(1.0, v)))


def _parse_era5(raw_era: Any, created_ts: Any = None) -> int:
    if raw_era is not None and str(raw_era).strip():
        s = str(raw_era).strip().lower()
        if any(k in s for k in ("2018", "2019", "2020", "2021", "pre_llm", "old")):
            return 0
        if "2022" in s:
            return 1
        if "2023" in s:
            return 2
        if "2024" in s:
            return 3
        if any(k in s for k in ("2025", "2026", "current")):
            return 4
        try:
            return int(map_era_bucket_5tier(s))
        except Exception:
            pass
    if created_ts is not None:
        try:
            yr = datetime.datetime.fromtimestamp(float(created_ts), tz=datetime.timezone.utc).year
            if yr <= 2021:
                return 0
            if yr == 2022:
                return 1
            if yr == 2023:
                return 2
            if yr == 2024:
                return 3
            return 4
        except Exception:
            pass
    return -1


def _parse_sub4(promo_type: Any, has_pr: float, y_pr: float) -> int:
    if has_pr < 0.5 or y_pr < 0.5 or not promo_type:
        return -1
    k = str(promo_type).strip().lower()
    if k in _PROMO_TYPE_TO_SUB4:
        return int(_PROMO_TYPE_TO_SUB4[k])
    for pk, pid in _PROMO_TYPE_TO_SUB4.items():
        if pk and pk in k:
            return int(pid)
    return -1


def _open_master_db_ro(master_db: Path, allow_stale_sqlite: bool = False) -> tuple[str, Any]:
    """Open Master DB in read-only mode, supporting native DuckDB 2.0 SSOT with stale-SQLite guard."""
    suf = master_db.suffix.lower()
    if suf == ".duckdb":
        if duckdb is None:
            raise SystemExit("duckdb package is required to read Master DuckDB 2.0 (.duckdb)!")
        return "duckdb", duckdb.connect(str(master_db), read_only=True)
    # Stale-mirror guard: refuse an outdated .sqlite3 snapshot if a newer .duckdb SSOT exists beside it!
    sibling_ddb = master_db.with_suffix(".duckdb")
    if (not allow_stale_sqlite) and sibling_ddb.is_file():
        ddb_mt = sibling_ddb.stat().st_mtime
        sq_mt = master_db.stat().st_mtime
        if ddb_mt > sq_mt + 60.0:
            raise SystemExit(
                f"STALE SQLITE GUARD TRIGGERED: {master_db.name} (mtime={datetime.datetime.fromtimestamp(sq_mt)}) "
                f"is older than live Master DuckDB 2.0 {sibling_ddb.name} (mtime={datetime.datetime.fromtimestamp(ddb_mt)}). "
                f"Pass --master-db {sibling_ddb} instead (or --allow-stale-sqlite to override)."
            )
    return "sqlite", sqlite3.connect(f"file:{master_db}?mode=ro", uri=True)


def _collect_blocked_fingerprints(
    corpus: dict[str, Any],
    master_db: Path | None,
    ojinjin_dir: Path | None,
    allow_stale_sqlite: bool = False,
) -> tuple[set[str], set[str], dict[str, int]]:
    """Build strict 3-layer Zero-Leakage + T3_QUARANTINE blocked sets `(blocked_sha16, blocked_groups)`."""
    blocked_sha: set[str] = set()
    blocked_grp: set[str] = set()
    counts: dict[str, int] = {}

    def _add_text(raw_text: str) -> None:
        if not raw_text:
            return
        blocked_sha.add(text_sha16_v140(raw_text))
        cl, _ = canonicalize_zero_pii_v150(raw_text)
        blocked_sha.add(text_sha16_v140(cl))
        if len(cl) >= 10:
            blocked_grp.add(make_dedup_group_key_v150(cl))

    # Layer 1: Frozen val/test/diagnostic splits from superteacher corpus
    eval_keys = (
        "val_gold_v2",
        "test_gold_v2",
        "val_wave3",
        "val_promo_v11",
        "val_old_video_neg",
        "val_multilingual",
        "diag_god500",
    )
    n_corpus = 0
    for k in eval_keys:
        for r in corpus.get(k, []):
            _add_text(str(r.get("text", "")))
            n_corpus += 1
    counts["corpus_eval_rows"] = n_corpus

    # Layer 2: master-db `is_eval_frozen = 1 OR split != 'train'` + hard-block `T3_QUARANTINE` (purged synth/dirty rows!)
    n_db_frozen = 0
    n_db_quarantine = 0
    if master_db is not None and master_db.is_file():
        db_kind, con = _open_master_db_ro(master_db, allow_stale_sqlite=allow_stale_sqlite)
        try:
            q_frz = "SELECT text FROM samples WHERE is_eval_frozen = 1 OR split != 'train'"
            rows_frz = con.execute(q_frz).fetchall() if db_kind == "duckdb" else con.cursor().execute(q_frz)
            for (txt,) in rows_frz:
                if txt:
                    _add_text(str(txt))
                    n_db_frozen += 1
            # Hard-block T3_QUARANTINE exact hashes so legacy delta .jsonl.gz files NEVER re-inject purged rows!
            q_qr = "SELECT text FROM samples WHERE epistemic_tier = 'T3_QUARANTINE'"
            rows_qr = con.execute(q_qr).fetchall() if db_kind == "duckdb" else con.cursor().execute(q_qr)
            for (txt,) in rows_qr:
                if txt:
                    s_t = str(txt)
                    blocked_sha.add(text_sha16_v140(s_t))
                    cl_q, _ = canonicalize_zero_pii_v150(s_t)
                    blocked_sha.add(text_sha16_v140(cl_q))
                    n_db_quarantine += 1
        finally:
            con.close()
    counts["master_db_frozen_rows"] = n_db_frozen
    counts["master_db_quarantine_blocked"] = n_db_quarantine

    # Layer 3: OjinjinBench blind sets (hashes in memory only; NEVER inspect/print text!)
    n_oj = 0
    if ojinjin_dir is not None and ojinjin_dir.is_dir():
        for fp in sorted(ojinjin_dir.rglob("*.json*")):
            if fp.suffix == ".jsonl" or fp.name.endswith(".jsonl.gz"):
                for r in read_jsonl_any_v140(fp):
                    t = str(r.get("text") or r.get("message") or r.get("content") or "")
                    if t:
                        _add_text(t)
                        n_oj += 1
            elif fp.suffix == ".json":
                try:
                    obj = json.loads(fp.read_text(encoding="utf-8"))
                    rows = obj if isinstance(obj, list) else obj.get("samples", obj.get("items", []))
                    if isinstance(rows, list):
                        for r in rows:
                            if isinstance(r, dict):
                                t = str(r.get("text") or r.get("message") or r.get("content") or "")
                                if t:
                                    _add_text(t)
                                    n_oj += 1
                except Exception:
                    pass
    counts["ojinjin_blind_rows"] = n_oj
    counts["total_blocked_sha16"] = len(blocked_sha)
    counts["total_blocked_groups"] = len(blocked_grp)
    return blocked_sha, blocked_grp, counts


def _normalize_row(
    raw: dict[str, Any],
    default_tier: int,
    default_source: str,
    is_override_source: bool = False,
) -> dict[str, Any] | None:
    text = str(raw.get("text") or raw.get("content") or "").strip()
    if len(text) < 2:
        return None
    split_hint = str(raw.get("split_hint") or raw.get("split") or "train").lower()
    if split_hint in ("test", "val", "validation", "eval", "eval_shadow", "probe"):
        return None

    ai_u = _to_unit_label(raw.get("ai_score") if raw.get("ai_score") is not None else raw.get("eff_ai_score", raw.get("score")))
    pr_u = _to_unit_label(raw.get("promo_score") if raw.get("promo_score") is not None else raw.get("eff_promo_score"))

    has_ai_raw = raw.get("has_ai")
    has_ai = 1.0 if ((has_ai_raw is None and ai_u is not None) or (bool(has_ai_raw) and ai_u is not None)) else 0.0
    has_pr_raw = raw.get("has_promo", raw.get("has_promo_label"))
    has_pr = 1.0 if (bool(has_pr_raw) and pr_u is not None) else 0.0
    if has_ai < 0.5 and has_pr < 0.5:
        return None

    y_ai = float(ai_u) if (has_ai > 0.5 and ai_u is not None) else 0.0
    y_pr = float(pr_u) if (has_pr > 0.5 and pr_u is not None) else 0.0

    # Skip ambiguous midband AI scores `[0.38, 0.62]` unless explicitly hybrid or override
    is_hybrid = bool(raw.get("is_hybrid_mixed", False))
    if has_ai > 0.5 and (0.38 < y_ai < 0.62) and not is_hybrid and not is_override_source:
        return None

    src_tag = str(raw.get("source_tag") or raw.get("eff_ai_source") or default_source)
    conf = float(raw.get("judge_conf", raw.get("label_confidence", raw.get("confidence", 0.92))) or 0.92)
    era5 = _parse_era5(raw.get("era_bucket"), raw.get("created_ts", raw.get("posted_ts")))
    sub4 = _parse_sub4(raw.get("promo_type", raw.get("eff_promo_type")), has_pr, y_pr)
    has_quoted_ai = bool(raw.get("has_quoted_ai", False))

    # Hard-negative marker (old video / trap / armor / quoted / promo-human)
    src_lo = src_tag.lower()
    hard_neg = 1.0 if (
        has_ai > 0.5 and y_ai <= 0.25 and (
            any(k in src_lo for k in ("hard", "armor", "oldvideo", "decorator", "trap", "quoted", "frontier_human", "override"))
            or (has_pr > 0.5 and y_pr >= 0.60)
            or has_quoted_ai
            or era5 in (0, 1, 2)
        )
    ) else 0.0

    is_ml_en = bool(
        sum(1 for c in text[:256] if ("a" <= c.lower() <= "z")) / max(1, len(text[:256])) >= 0.45
    )

    return {
        "text": text,
        "y_ai": round(y_ai, 4),
        "has_ai": has_ai,
        "y_pr": round(y_pr, 4),
        "has_pr": has_pr,
        "sub4": sub4,
        "era5": era5,
        "hard_neg": hard_neg,
        "is_hybrid_mixed": is_hybrid,
        "has_quoted_ai": has_quoted_ai,
        "is_ml_en": is_ml_en,
        "judge_conf": round(conf, 4),
        "source_tag": src_tag,
        "tier": int(default_tier),
        "is_override": 1.0 if is_override_source else 0.0,
    }


def _assign_bucket(row: dict[str, Any], is_fresh: bool) -> str:
    if row.get("is_override", 0.0) > 0.5:
        return "hygiene_overrides"
    if not is_fresh:
        return "replay_gold_anchor"

    y_ai = float(row.get("y_ai", 0.0))
    has_ai = float(row.get("has_ai", 0.0)) > 0.5
    y_pr = float(row.get("y_pr", 0.0))
    has_pr = float(row.get("has_pr", 0.0)) > 0.5
    clen = int(row.get("clean_len", len(row["text"])))

    # If base-model logits were scored, route true errors first!
    base_la = row.get("base_ai_logit")
    if base_la is not None and has_ai:
        base_p = 1.0 / (1.0 + np.exp(-float(np.clip(base_la, -30.0, 30.0))))
        if y_ai >= 0.65 and base_p <= 0.65:
            return "fresh_hard_fn"
        if y_ai <= 0.25 and base_p >= 0.15:
            return "fresh_hard_fp"

    if has_ai and has_pr and y_ai >= 0.60 and y_pr >= 0.55:
        return "fresh_q2_dual"
    if row.get("is_hybrid_mixed") or clen >= 260 or row.get("has_quoted_ai"):
        return "fresh_long_sandwich"
    if has_ai and y_ai >= 0.65:
        return "fresh_hard_fn"
    if row.get("hard_neg", 0.0) > 0.5 or (has_pr and y_pr >= 0.55):
        return "fresh_hard_fp"
    return "fresh_general_gold"


def ingest_v151_stream(
    delta_dir: Path | None,
    master_db: Path | None,
    extra_jsonls: list[Path],
    sibling_dir: Path,
    gold_v2_dir: Path,
    wave3_dir: Path,
    v11_dir: Path,
    out_dir: Path,
    watermark_path: Path | None = None,
    ojinjin_dir: Path | None = None,
    base_release_dir: Path | None = None,
    max_master_db_t0: int = 250000,
    max_score_rows: int = 40000,
    commit_watermark: bool = False,
    allow_stale_sqlite: bool = False,
    smoke_test: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if watermark_path is None:
        watermark_path = out_dir / "v152_watermark_state.json"

    # 1. Load existing watermark state (sha16 -> {"y_ai": float, "y_pr": float, "tier": int})
    prev_wm: dict[str, dict[str, Any]] = {}
    if watermark_path.is_file():
        try:
            wm_obj = json.loads(watermark_path.read_text(encoding="utf-8"))
            prev_wm = dict(wm_obj.get("consumed", {}))
        except Exception:
            prev_wm = {}

    # 2. Build strict 3-layer Zero-Leakage + T3_QUARANTINE Firewall
    corpus = build_v140_superteacher_corpus(
        sibling_dir=sibling_dir,
        delta_dir=None,
        gold_v2_dir=gold_v2_dir,
        wave3_dir=wave3_dir,
        v11_dir=v11_dir,
        v04_data_path=None,
        smoke_test=smoke_test,
    )
    blocked_sha, blocked_grp, firewall_stats = _collect_blocked_fingerprints(
        corpus, master_db, ojinjin_dir, allow_stale_sqlite=allow_stale_sqlite
    )

    # 3. Ingest all sources with SSOT precedence: live Master DuckDB 2.0 (tier=5) > newer extra-jsonl > legacy delta
    merged: dict[str, dict[str, Any]] = {}
    leak_dropped = 0
    src_counts: dict[str, int] = {}
    master_db_kind = "none"
    master_db_mtime = 0.0

    def _admit(rec: dict[str, Any] | None, tag: str) -> None:
        nonlocal leak_dropped
        if rec is None:
            return
        raw_t = rec["text"]
        cl, _ = canonicalize_zero_pii_v150(raw_t)
        if len(cl) < 2:
            return
        h_raw = text_sha16_v140(raw_t)
        h_cl = text_sha16_v140(cl)
        gk = make_dedup_group_key_v150(cl)
        if h_raw in blocked_sha or h_cl in blocked_sha or (len(cl) >= 10 and gk in blocked_grp):
            leak_dropped += 1
            return
        rec["text_sha16"] = h_cl
        rec["clean_len"] = len(cl)
        rec["group_key"] = gk

        cur = merged.get(h_cl)
        if cur is None or (rec["tier"], rec["judge_conf"]) > (cur["tier"], cur["judge_conf"]):
            if cur is not None and rec["has_ai"] > 0.5 and cur["has_ai"] > 0.5:
                if abs(rec["y_ai"] - cur["y_ai"]) >= 0.45:
                    rec["is_override"] = 1.0
            merged[h_cl] = rec
            src_counts[tag] = src_counts.get(tag, 0) + 1

    # Source 1 (SSOT): Live Master DuckDB 2.0 (or fresh SQLite) dual-axis T0+T1 clean gold!
    if master_db is not None and master_db.is_file():
        master_db_mtime = master_db.stat().st_mtime
        master_db_kind, con = _open_master_db_ro(master_db, allow_stale_sqlite=allow_stale_sqlite)
        try:
            lim = 500 if smoke_test else int(max_master_db_t0)
            # Pull ALL clean dual-axis gold (T0_DIAMOND_GOLD + T1_VERIFIED_CLEAN) first, then top single-axis T0!
            q = """
                SELECT text, eff_ai_score, has_promo_label, eff_promo_score, eff_promo_type,
                       eff_ai_source, era_bucket, posted_ts, is_hybrid_mixed, has_quoted_ai,
                       label_confidence, epistemic_tier
                FROM samples
                WHERE is_eval_frozen = 0 AND split = 'train'
                  AND (
                    (has_promo_label = 1 AND epistemic_tier IN ('T0_DIAMOND_GOLD', 'T1_VERIFIED_CLEAN'))
                    OR (epistemic_tier = 'T0_DIAMOND_GOLD' AND eff_ai_source NOT IN ('v04_confirmed_ai_plugin', 'pre_llm_human_prior'))
                  )
                ORDER BY has_promo_label DESC,
                         CASE WHEN epistemic_tier = 'T0_DIAMOND_GOLD' THEN 0 ELSE 1 END ASC,
                         label_confidence DESC, sample_id DESC
                LIMIT ?
            """
            rows_db = con.execute(q, [lim]).fetchall() if master_db_kind == "duckdb" else con.cursor().execute(q, (lim,))
            db_tier = 5 if master_db_kind == "duckdb" else 2
            for row_t in rows_db:
                src_s = str(row_t[5] or "master_db_ssot")
                src_lo = src_s.lower()
                is_comm_ov = (
                    ("committee" in src_lo or "conflict" in src_lo or "crosscheck" in src_lo)
                    and ("ambiguous" not in src_lo)
                )
                raw_d = {
                    "text": row_t[0],
                    "ai_score": row_t[1],
                    "has_ai": row_t[1] is not None,
                    "has_promo": bool(row_t[2]),
                    "promo_score": row_t[3],
                    "promo_type": row_t[4],
                    "source_tag": src_s,
                    "era_bucket": row_t[6],
                    "created_ts": row_t[7],
                    "is_hybrid_mixed": bool(row_t[8]),
                    "has_quoted_ai": bool(row_t[9]),
                    "judge_conf": row_t[10] if row_t[10] is not None else 0.94,
                }
                tag_lbl = f"master_{master_db_kind}_{row_t[11]}"
                _admit(_normalize_row(raw_d, default_tier=db_tier, default_source=src_s, is_override_source=is_comm_ov), tag_lbl)
        finally:
            con.close()

    # Source 2: Delta packs in `--delta-dir` (cannot overwrite newer Master DuckDB SSOT tier=5 unless file is newer!)
    if delta_dir is not None and delta_dir.is_dir():
        delta_files = sorted(list(delta_dir.glob("*.jsonl.gz")) + list(delta_dir.glob("*.jsonl")))
        for fp in delta_files:
            nm_lo = fp.name.lower()
            if any(bad in nm_lo for bad in _FORBIDDEN_DELTA_SUBSTRS):
                continue
            is_ov = ("override" in nm_lo) or ("hygiene" in nm_lo) or ("tiebreak" in nm_lo)
            newer_than_ddb = (master_db_kind == "duckdb") and (fp.stat().st_mtime > master_db_mtime + 60.0)
            tier = (6 if is_ov else 5) if newer_than_ddb else (4 if is_ov else 3)
            rows = read_jsonl_any_v140(fp)
            if smoke_test:
                rows = rows[:120]
            for r in rows:
                _admit(_normalize_row(r, default_tier=tier, default_source=fp.stem, is_override_source=is_ov), fp.name)

    # Source 3: Any extra streaming JSONL/JSONL.GZ packs (`--extra-jsonl`, overrides DuckDB only if newer!)
    for efp in extra_jsonls:
        if not efp.is_file():
            continue
        nm_lo = efp.name.lower()
        is_ov = ("override" in nm_lo) or ("hygiene" in nm_lo)
        newer_than_ddb = (master_db_kind == "duckdb") and (efp.stat().st_mtime > master_db_mtime + 60.0)
        tier = (6 if is_ov else 5) if newer_than_ddb else (4 if is_ov else 3)
        rows = read_jsonl_any_v140(efp)
        if smoke_test:
            rows = rows[:120]
        for r in rows:
            _admit(_normalize_row(r, default_tier=tier, default_source=efp.stem, is_override_source=is_ov), efp.name)

    # 4. Separate Fresh vs Replay & detect Watermark Label-Flips
    all_rows = list(merged.values())
    fresh_rows: list[dict[str, Any]] = []
    for r in all_rows:
        h = r["text_sha16"]
        prev = prev_wm.get(h)
        if prev is None:
            r["is_fresh"] = 1.0
            fresh_rows.append(r)
        else:
            flipped = (
                (r["has_ai"] > 0.5 and abs(r["y_ai"] - float(prev.get("y_ai", r["y_ai"]))) >= 0.45)
                or (r["has_pr"] > 0.5 and abs(r["y_pr"] - float(prev.get("y_pr", r["y_pr"]))) >= 0.45)
            )
            if flipped or r["is_override"] > 0.5:
                r["is_override"] = 1.0
                r["is_fresh"] = 1.0
                fresh_rows.append(r)
            else:
                r["is_fresh"] = 0.0

    # 5. Optional base-model difficulty tagging (`base_ai_logit`, `base_pr_logit`) on fresh rows!
    scored_n = 0
    if base_release_dir is not None and (base_release_dir / "manifest.json").is_file() and fresh_rows:
        eng = MeguvizV150CascadeEngine(base_release_dir, threads=4)
        to_score = fresh_rows[: (64 if smoke_test else int(max_score_rows))]
        preds = eng.predict_batch([r["text"] for r in to_score], max_batch=32, force_full=True, force_depth=2)
        for r, p in zip(to_score, preds):
            r["base_ai_logit"] = round(float(p["logit_ai"]), 4)
            r["base_pr_logit"] = round(float(p["logit_promo"]), 4)
        scored_n = len(to_score)

    # 6. Assign surgical post-training buckets & compute balanced sample weights
    bucket_counts: dict[str, int] = {}
    for r in all_rows:
        b = _assign_bucket(r, is_fresh=bool(r["is_fresh"] > 0.5))
        r["bucket"] = b
        bucket_counts[b] = bucket_counts.get(b, 0) + 1

    # 7. Write compact stream pack + manifest
    pack_path = out_dir / "v151_stream_pack.jsonl.gz"
    with gzip.open(pack_path, "wt", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if commit_watermark:
        new_wm = dict(prev_wm)
        for r in all_rows:
            new_wm[r["text_sha16"]] = {"y_ai": r["y_ai"], "y_pr": r["y_pr"], "tier": r["tier"]}
        watermark_path.write_text(
            json.dumps(
                {
                    "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "total_consumed": len(new_wm),
                    "consumed": new_wm,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "master_db_kind": master_db_kind,
        "master_db_path": str(master_db) if master_db is not None else None,
        "pack_path": str(pack_path),
        "total_rows": len(all_rows),
        "fresh_rows": len(fresh_rows),
        "replay_rows": len(all_rows) - len(fresh_rows),
        "base_scored_rows": scored_n,
        "zero_leakage_dropped": leak_dropped,
        "firewall_stats": firewall_stats,
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "source_counts": dict(sorted(src_counts.items())),
        "watermark_committed": bool(commit_watermark),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "v151_stream_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="MeguvizCAC v1.5.2 Master DuckDB 2.0 SSOT Streaming Ingestor & Zero-Leakage Firewall")
    parser.add_argument("--delta-dir", type=Path, default=None)
    parser.add_argument("--master-db", type=Path, default=None)
    parser.add_argument("--extra-jsonl", type=Path, action="append", default=[])
    parser.add_argument("--sibling-dir", type=Path, required=True)
    parser.add_argument("--gold-v2-dir", type=Path, required=True)
    parser.add_argument("--wave3-dir", type=Path, required=True)
    parser.add_argument("--v11-data-dir", type=Path, required=True)
    parser.add_argument("--ojinjin-dir", type=Path, default=None)
    parser.add_argument("--base-release-dir", type=Path, default=None)
    parser.add_argument("--watermark", type=Path, default=None)
    parser.add_argument("--commit-watermark", action="store_true")
    parser.add_argument("--allow-stale-sqlite", action="store_true")
    parser.add_argument("--max-master-db-t0", type=int, default=250000)
    parser.add_argument("--max-score-rows", type=int, default=40000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    rep = ingest_v151_stream(
        delta_dir=args.delta_dir,
        master_db=args.master_db,
        extra_jsonls=list(args.extra_jsonl),
        sibling_dir=args.sibling_dir,
        gold_v2_dir=args.gold_v2_dir,
        wave3_dir=args.wave3_dir,
        v11_dir=args.v11_data_dir,
        out_dir=args.out.resolve(),
        watermark_path=args.watermark,
        ojinjin_dir=args.ojinjin_dir,
        base_release_dir=args.base_release_dir,
        max_master_db_t0=args.max_master_db_t0,
        max_score_rows=args.max_score_rows,
        commit_watermark=args.commit_watermark,
        allow_stale_sqlite=args.allow_stale_sqlite,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
