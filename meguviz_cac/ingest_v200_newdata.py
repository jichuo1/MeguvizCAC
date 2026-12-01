"""MeguvizCAC v2.0-ApexPrism Stage -1: Zero-Leakage New-Data Ingestion & Refinery Gate.

Safely ingests arbitrary newly produced labeled & unlabeled datasets ("隔壁新数据") into the
v2.0-ApexPrism B300 pipeline WITHOUT losing any existing 14-Teacher scores or leaking a single
row/video from `cal_fit_v180` / `cal_cert_v180` (and NEVER touching `OjinjinBench`!).

Features:
  - Supports `.jsonl`, `.jsonl.gz`, `.csv`, `.parquet` files or directories (multiple paths allowed).
  - Auto-maps flexible column schemas (`text/content/message/comment`, `y_ai/label_ai/is_ai/label`,
    `y_pr/label_promo/is_promo`, `video_id/aid/bvid/oid`, `tier/origin_type/source/trust_weight`).
  - Strict `canonicalize_zero_pii_v150` Zero-PII canonicalization + `C1 === 0.0` assertion.
  - 3-way anti-leakage exclusion against `cal_vidguard_40k` (`sha16`, normalized text, `video_id`).
  - Smart collision merge: if a newly labeled higher-tier gold row matches an existing base-pool row,
    preserves ALL 14 existing Super-Teacher scores while upgrading hard supervision metadata!
  - Separates unlabeled wild comments cleanly into `v200_unlabeled_candidates.jsonl.gz` (`hard_w=0.0`)
    for Stage-1 Ultra high-speed active mining.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Iterator

from .v140_superteacher import text_sha16_v140
from .v150_heaven_loop import canonicalize_zero_pii_v150


_TEXT_KEYS = ("text", "content", "message", "comment", "body", "raw_text")
_AI_KEYS = ("y_ai", "label_ai", "is_ai", "ai_label", "label")
_PR_KEYS = ("y_pr", "label_promo", "is_promo", "promo_label", "y_promo")
_VID_KEYS = ("video_id", "aid", "bvid", "oid", "group_id")

_TIER_RANK = {
    "T0_DIAMOND_GOLD": 4,
    "T0_GOLD": 3,
    "T1_REAL": 2,
    "T1": 1,
    "T2_UNLABELED": 0,
}


def _norm_key(text: str) -> str:
    return " ".join(str(text or "").lower().split())


def _parse_binary_label(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        fv = float(val)
        if 0.0 <= fv <= 1.0:
            return fv
        return None
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "ai", "bot", "llm", "pos", "positive", "promo", "ad"):
        return 1.0
    if s in ("0", "false", "no", "human", "hu", "neg", "negative", "organic"):
        return 0.0
    try:
        fv = float(s)
        return fv if (0.0 <= fv <= 1.0) else None
    except Exception:
        return None


def _extract_first(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in row and row[k] is not None and row[k] != "":
            return row[k]
    return None


def _expand_paths(inputs: list[Path] | None) -> list[Path]:
    if not inputs:
        return []
    files: list[Path] = []
    for p in inputs:
        if p.is_dir():
            for ext in ("*.jsonl.gz", "*.jsonl", "*.parquet", "*.csv"):
                files.extend(sorted(p.glob(ext)))
        elif p.is_file():
            files.append(p)
        else:
            # Allow glob strings via parent
            matched = sorted(p.parent.glob(p.name)) if p.parent.is_dir() else []
            files.extend(m for m in matched if m.is_file())
    # Deduplicate preserving order
    seen: set[Path] = set()
    out: list[Path] = []
    for f in files:
        rf = f.resolve()
        if rf not in seen:
            seen.add(rf)
            out.append(f)
    return out


def _iter_records(path: Path) -> Iterator[dict[str, Any]]:
    suf = path.name.lower()
    if suf.endswith(".jsonl.gz") or suf.endswith(".jsonl"):
        opener = gzip.open if suf.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        yield obj
                except Exception:
                    continue
    elif suf.endswith(".csv"):
        with open(path, "rt", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                yield dict(row)
    elif suf.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=32768):
                for row in batch.to_pylist():
                    if isinstance(row, dict):
                        yield row
        except ImportError:
            import pandas as pd
            df = pd.read_parquet(path)
            for row in df.to_dict(orient="records"):
                yield row
    else:
        raise ValueError(f"Unsupported input format for Stage -1 ingest: {path}")


def _regime_tag(clean_text: str) -> str:
    n = len(clean_text)
    if n == 0:
        return "ZH_short"
    n_kana = sum(1 for c in clean_text if "\u3040" <= c <= "\u30ff")
    n_lat = sum(1 for c in clean_text if ("a" <= c <= "z") or ("A" <= c <= "Z"))
    n_cjk = sum(1 for c in clean_text if "\u4e00" <= c <= "\u9fff")
    if n_kana >= 3 or (n_lat >= 10 and n_lat / max(1, n) >= 0.42) or (n_cjk == 0 and n_lat >= 4):
        return "Multilingual"
    if n < 50:
        return "ZH_short"
    if n < 180:
        return "ZH_med"
    return "ZH_long"


def _assert_zero_pii_invariance() -> None:
    a = canonicalize_zero_pii_v150("回复 @短名 : 请加微信号 abc123456789 领资料")[0]
    b = canonicalize_zero_pii_v150("回复 @VeryLongUserName9999999999 : 请加微信号 xyz987654321 领资料")[0]
    assert a == b, f"Stage -1 C1 Zero-PII canonicalization invariant broken: {a!r} != {b!r}"


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v2.0-ApexPrism Stage -1 Zero-Leakage New-Data Refinery")
    ap.add_argument("--base-pool", type=Path, required=True, help="Existing 14T base distill pool (v182_superteacher_14t_mined_pool.jsonl.gz)")
    ap.add_argument("--cal-vidguard", type=Path, required=True, help="Authoritative video-guarded calibration/cert pack (v180_cal_vidguard_40k.jsonl.gz)")
    ap.add_argument("--new-labeled", type=Path, nargs="*", default=[], help="Optional newly produced labeled file(s) or dir(s)")
    ap.add_argument("--new-unlabeled", type=Path, nargs="*", default=[], help="Optional newly produced unlabeled comment file(s) or dir(s)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--default-new-tier", type=str, default="T0_DIAMOND_GOLD", help="Default tier for newly ingested labeled rows if unspecified")
    ap.add_argument("--default-new-origin", type=str, default="real_bili", help="Default origin_type for newly ingested rows if unspecified")
    ap.add_argument("--default-new-source", type=str, default="v200_neighbor_new_gold", help="Default eff_ai_source tag for new labeled rows")
    ap.add_argument("--max-unlabeled-keep", type=int, default=1500000, help="Hard cap on unlabeled candidate rows emitted for Stage-1 Ultra scanning")
    ap.add_argument("--min-chars", type=int, default=2)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    _assert_zero_pii_invariance()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_master = args.out_dir / "v200_master_pool.jsonl.gz"
    out_unlab = args.out_dir / "v200_unlabeled_candidates.jsonl.gz"

    # 1. Build 3-way anti-leakage blocklist from authoritative cal_fit / cal_cert
    blocked_sha: set[str] = set()
    blocked_norm: set[str] = set()
    blocked_vid: set[str] = set()
    n_cal = 0
    for r in _iter_records(args.cal_vidguard):
        n_cal += 1
        txt = str(_extract_first(r, _TEXT_KEYS) or "").strip()
        if not txt:
            continue
        cl = canonicalize_zero_pii_v150(txt)[0]
        blocked_sha.add(str(r.get("sha16") or text_sha16_v140(txt)))
        blocked_sha.add(text_sha16_v140(cl))
        blocked_norm.add(_norm_key(cl))
        vid = str(_extract_first(r, _VID_KEYS) or "").strip()
        if vid:
            blocked_vid.add(vid)

    print(
        f"[v2.0-Ingest] Loaded cal_vidguard={n_cal:,} | blocked_sha={len(blocked_sha):,} blocked_vid={len(blocked_vid):,}",
        flush=True,
    )

    # 2. Load existing 14T base pool (preserving ALL 14 individual teacher columns + H7 signals 100% intact!)
    master_rows: list[dict[str, Any]] = []
    sha_to_idx: dict[str, int] = {}
    norm_to_idx: dict[str, int] = {}
    stats: dict[str, int] = {
        "base_read": 0,
        "base_kept": 0,
        "base_blocked_leak": 0,
        "base_dedup": 0,
        "new_labeled_read": 0,
        "new_labeled_added": 0,
        "new_labeled_upgraded_existing": 0,
        "new_labeled_blocked_leak": 0,
        "new_labeled_skipped_invalid": 0,
        "new_unlabeled_read": 0,
        "new_unlabeled_kept": 0,
        "new_unlabeled_blocked_leak": 0,
        "new_unlabeled_dedup": 0,
    }
    regime_counts: dict[str, int] = {"ZH_short": 0, "ZH_med": 0, "ZH_long": 0, "Multilingual": 0}

    max_base = 256 if args.smoke_test else 10**12
    for r in _iter_records(args.base_pool):
        if stats["base_read"] >= max_base:
            break
        stats["base_read"] += 1
        txt = str(_extract_first(r, _TEXT_KEYS) or "").strip()
        if len(txt) < args.min_chars:
            continue
        cl = canonicalize_zero_pii_v150(txt)[0]
        sh = str(r.get("sha16") or text_sha16_v140(cl))
        nk = _norm_key(cl)
        vid = str(_extract_first(r, _VID_KEYS) or "").strip()
        if sh in blocked_sha or nk in blocked_norm or (vid and vid in blocked_vid):
            stats["base_blocked_leak"] += 1
            continue
        if sh in sha_to_idx or nk in norm_to_idx:
            stats["base_dedup"] += 1
            continue
        rec = dict(r)
        rec["text"] = cl
        rec["sha16"] = sh
        rec["regime"] = _regime_tag(cl)
        rec.setdefault("data_wave", "v182_14t_base")
        idx = len(master_rows)
        master_rows.append(rec)
        sha_to_idx[sh] = idx
        norm_to_idx[nk] = idx
        stats["base_kept"] += 1
        regime_counts[rec["regime"]] += 1

    # 3. Ingest newly produced labeled datasets (flexible schema, zero leakage, non-destructive collision upgrade)
    labeled_files = _expand_paths(args.new_labeled)
    for lf in labeled_files:
        for r in _iter_records(lf):
            stats["new_labeled_read"] += 1
            txt = str(_extract_first(r, _TEXT_KEYS) or "").strip()
            if len(txt) < args.min_chars:
                stats["new_labeled_skipped_invalid"] += 1
                continue
            cl = canonicalize_zero_pii_v150(txt)[0]
            if len(cl) < args.min_chars:
                stats["new_labeled_skipped_invalid"] += 1
                continue
            sh = text_sha16_v140(cl)
            nk = _norm_key(cl)
            vid = str(_extract_first(r, _VID_KEYS) or "").strip()
            if sh in blocked_sha or nk in blocked_norm or (vid and vid in blocked_vid):
                stats["new_labeled_blocked_leak"] += 1
                continue

            ya = _parse_binary_label(_extract_first(r, _AI_KEYS))
            yp = _parse_binary_label(_extract_first(r, _PR_KEYS))
            if ya is None and yp is None:
                stats["new_labeled_skipped_invalid"] += 1
                continue

            tier = str(r.get("tier") or args.default_new_tier)
            origin = str(r.get("origin_type") or args.default_new_origin)
            src = str(r.get("eff_ai_source") or r.get("source") or f"{args.default_new_source}:{lf.stem}")
            tw = float(r.get("trust_weight", 1.15 if tier == "T0_DIAMOND_GOLD" else 1.0))
            hw = float(r["hard_w"]) if ("hard_w" in r and r["hard_w"] is not None) else 1.0

            existing_idx = sha_to_idx.get(sh, norm_to_idx.get(nk, -1))
            if existing_idx >= 0:
                old = master_rows[existing_idx]
                old_rank = _TIER_RANK.get(str(old.get("tier", "T1")), 1)
                new_rank = _TIER_RANK.get(tier, 1)
                if new_rank >= old_rank:
                    # Preserve ALL existing 14-teacher `t_ai_*` / `t_pr_*` / `h7_*` columns while upgrading gold label!
                    if ya is not None:
                        old["y_ai"] = ya
                        old["has_ai"] = 1.0
                    if yp is not None:
                        old["y_pr"] = yp
                        old["has_pr"] = 1.0
                    old["tier"] = tier
                    old["trust_weight"] = max(float(old.get("trust_weight", 1.0)), tw)
                    old["hard_w"] = hw
                    old["upgraded_by_v200"] = src
                    stats["new_labeled_upgraded_existing"] += 1
                continue

            rec = {
                "text": cl,
                "sha16": sh,
                "video_id": vid,
                "y_ai": ya if ya is not None else 0.0,
                "has_ai": 1.0 if ya is not None else 0.0,
                "y_pr": yp if yp is not None else 0.0,
                "has_pr": 1.0 if yp is not None else 0.0,
                "tier": tier,
                "origin_type": origin,
                "eff_ai_source": src,
                "trust_weight": tw,
                "hard_w": hw,
                "era5": int(r.get("era5", -1)),
                "sub4": int(r.get("sub4", -1)),
                "regime": _regime_tag(cl),
                "data_wave": "v200_new_labeled",
            }
            # Preserve any optional pre-computed teacher logits if present
            for k, v in r.items():
                if (k.startswith("t_ai_") or k.startswith("t_pr_") or k.startswith("h7_")) and v is not None:
                    rec[k] = v
            idx = len(master_rows)
            master_rows.append(rec)
            sha_to_idx[sh] = idx
            norm_to_idx[nk] = idx
            stats["new_labeled_added"] += 1
            regime_counts[rec["regime"]] += 1
            if args.smoke_test and stats["new_labeled_added"] >= 64:
                break

    # 4. Write merged v200_master_pool.jsonl.gz
    with gzip.open(out_master, "wt", encoding="utf-8", compresslevel=2) as gf:
        for rec in master_rows:
            gf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 5. Stream & deduplicate optional newly produced unlabeled wild comments (`hard_w=0.0` for Stage-1 Ultra scanning)
    unlab_files = _expand_paths(args.new_unlabeled)
    unlab_seen_sha: set[str] = set(sha_to_idx.keys())
    unlab_seen_norm: set[str] = set(norm_to_idx.keys())
    max_unlab = 128 if args.smoke_test else int(args.max_unlabeled_keep)

    if unlab_files:
        with gzip.open(out_unlab, "wt", encoding="utf-8", compresslevel=2) as uf:
            for ufp in unlab_files:
                for r in _iter_records(ufp):
                    if stats["new_unlabeled_kept"] >= max_unlab:
                        break
                    stats["new_unlabeled_read"] += 1
                    txt = str(_extract_first(r, _TEXT_KEYS) or "").strip()
                    if len(txt) < max(4, args.min_chars):
                        continue
                    cl = canonicalize_zero_pii_v150(txt)[0]
                    if len(cl) < max(4, args.min_chars):
                        continue
                    sh = text_sha16_v140(cl)
                    nk = _norm_key(cl)
                    vid = str(_extract_first(r, _VID_KEYS) or "").strip()
                    if sh in blocked_sha or nk in blocked_norm or (vid and vid in blocked_vid):
                        stats["new_unlabeled_blocked_leak"] += 1
                        continue
                    if sh in unlab_seen_sha or nk in unlab_seen_norm:
                        stats["new_unlabeled_dedup"] += 1
                        continue
                    unlab_seen_sha.add(sh)
                    unlab_seen_norm.add(nk)
                    urec = {
                        "text": cl,
                        "sha16": sh,
                        "video_id": vid,
                        "y_ai": 0.0,
                        "has_ai": 0.0,
                        "y_pr": 0.0,
                        "has_pr": 0.0,
                        "hard_w": 0.0,
                        "tier": "T2_UNLABELED",
                        "origin_type": "real_bili_unlabeled",
                        "eff_ai_source": f"v200_unlabeled:{ufp.stem}",
                        "trust_weight": 0.85,
                        "regime": _regime_tag(cl),
                        "data_wave": "v200_new_unlabeled",
                    }
                    uf.write(json.dumps(urec, ensure_ascii=False) + "\n")
                    stats["new_unlabeled_kept"] += 1

    # Fingerprint for reproducibility & resume validation
    fp = hashlib.sha256(f"{len(master_rows)}|{stats['new_labeled_added']}|{stats['new_unlabeled_kept']}".encode()).hexdigest()[:16]
    report = {
        "version": "v2.0.0-stage-neg1-ingest",
        "fingerprint": fp,
        "c1_zero_pii_verified": True,
        "zero_leakage_cal_vidguard_verified": True,
        "labeled_files": [str(p) for p in labeled_files],
        "unlabeled_files": [str(p) for p in unlab_files],
        "stats": stats,
        "master_total_rows": len(master_rows),
        "master_regime_counts": regime_counts,
        "out_master_pool": str(out_master),
        "out_unlabeled_pool": str(out_unlab) if unlab_files else None,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (args.out_dir / "metrics-v2.0.0-ingest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
