"""Standalone Zero-Leakage Dataset Builder for MeguvizCAC v2.1.0 Zero-PII `Meta-V2.1`.

Builds `v210_meta_v2_train.jsonl.gz` strictly excluded from all 10+1 frozen/canary suites
(`cal_vidguard`, `wild1271`, `wild754`, `manual468`, `god500`, `ojinjin v1..v3-hard`,
DuckDB `is_eval_frozen=1` + Pack L quarantined, and `traps_23`), retaining:
  - ALL non-blocked mixed videos (AI + Humans for within-video cohort contrasts), PLUS
  - 100 clean Pure-Human videos (`>=15` comments each, `is_pure_hu_vid=True`) for Clean-Section Guard.

Also scans `scratch/downloads_archive/bili_v04_chunks/*.jsonl` for true pre-dedup
`cross_vid_exact_dup_cnt` counts, writes strictly Zero-PII schema rows, verifies 0/0 overlap,
and updates `v210_pack_manifest.json` without touching any other packed arrays.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

import duckdb

from .build_v210_train_pack import _build_10way_plus_traps_blocklist, _sha256_file
from .ingest_v200_newdata import _norm_key
from .v140_superteacher import text_sha16_v140
from .v150_heaven_loop import canonicalize_zero_pii_v150


def build_meta_v2_dataset(
    repo_root: Path,
    out_dir: Path,
    cal_vidguard: Path,
    n_pure_hu_vids: int = 100,
    seed: int = 20262100,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    per_suite_block, all_sha, all_norm, all_vid = _build_10way_plus_traps_blocklist(
        repo_root,
        cal_vidguard,
        repo_root / "master-db" / "meguviz_unified_corpus.duckdb",
    )

    def _blocked(raw_t: str, cl: str, vid: str) -> bool:
        if vid and vid in all_vid:
            return True
        if raw_t and (text_sha16_v140(raw_t) in all_sha or _norm_key(raw_t) in all_norm):
            return True
        if cl and (text_sha16_v140(cl) in all_sha or _norm_key(cl) in all_norm):
            return True
        return False

    # Pre-dedup cross-video exact duplicate map from bili_v04_chunks (best-effort if present)
    xvid_map: dict[str, int] = {}
    chunks_dir = repo_root / "scratch" / "downloads_archive" / "bili_v04_chunks"
    if chunks_dir.is_dir():
        norm_vids_raw: dict[str, set[str]] = defaultdict(set)
        for cp in sorted(chunks_dir.glob("*.jsonl")):
            with cp.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    bvid = str(obj.get("bvid") or "").strip()
                    txt = str(obj.get("text") or "").strip()
                    if not bvid or len(txt) < 4:
                        continue
                    tn = re.sub(r"\s+", "", txt)
                    if len(tn) >= 4:
                        norm_vids_raw[tn].add(bvid)
        xvid_map = {k: len(v) for k, v in norm_vids_raw.items() if len(v) >= 2}
        del norm_vids_raw

    con = duckdb.connect(str(repo_root / "master-db" / "meguviz_unified_corpus.duckdb"), read_only=True)
    q_rows = con.execute("""
        SELECT s.text, s.video_id, s.comment_level, s.posted_ts,
               v.pubdate, v.title, s.eff_ai_score
        FROM v_clean_train_non_gt500 s
        JOIN videos v ON s.video_id = v.video_id
        WHERE s.origin_type = 'real_bili'
          AND s.is_eval_frozen = 0
          AND s.posted_ts > 1000000000
          AND v.pubdate > 1000000000
          AND v.title IS NOT NULL
          AND s.eff_ai_score IS NOT NULL
          AND (s.eff_ai_score >= 70.0 OR s.eff_ai_score <= 25.0)
    """).fetchall()
    con.close()

    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_vid_sha: set[tuple[str, str]] = set()
    for txt, vid, clvl, pts, pub, title, ai_sc in q_rows:
        raw_t = str(txt or "").strip()
        vid_s = str(vid or "").strip()
        if not raw_t or not vid_s:
            continue
        cl = canonicalize_zero_pii_v150(raw_t)[0]
        if len(cl) < 2 or _blocked(raw_t, cl, vid_s):
            continue
        sh = text_sha16_v140(cl)
        if (vid_s, sh) in seen_vid_sha:
            continue
        seen_vid_sha.add((vid_s, sh))
        tn = re.sub(r"\s+", "", raw_t)
        by_vid[vid_s].append({
            "text": cl,
            "sha16": sh,
            "video_id": vid_s,
            "y_ai": 1 if float(ai_sc) >= 70.0 else 0,
            "posted_ts": int(pts),
            "pubdate": int(pub),
            "video_title": str(title or ""),
            "is_top": (str(clvl or "").lower() == "top"),
            "cross_vid_exact_dup_cnt": int(xvid_map.get(tn, 1)),
            "is_pure_hu_vid": False,
        })

    mixed_vids = sorted([v for v, lst in by_vid.items() if any(x["y_ai"] == 1 for x in lst) and any(x["y_ai"] == 0 for x in lst)])
    pure_hu_vids = sorted([v for v, lst in by_vid.items() if all(x["y_ai"] == 0 for x in lst) and len(lst) >= 15])
    rng.shuffle(pure_hu_vids)
    kept_pure_vids = pure_hu_vids[: int(n_pure_hu_vids)]

    out_rows: list[dict[str, Any]] = []
    for v in mixed_vids:
        lst = by_vid[v]
        ais = [x for x in lst if x["y_ai"] == 1]
        hus = [x for x in lst if x["y_ai"] == 0]
        rng.shuffle(hus)
        keep_h = hus[: max(15, min(len(hus), max(6 * len(ais), 25)))]
        out_rows.extend(ais + keep_h)
    for v in kept_pure_vids:
        lst = list(by_vid[v])
        rng.shuffle(lst)
        for x in lst[:30]:
            x_copy = dict(x)
            x_copy["is_pure_hu_vid"] = True
            out_rows.append(x_copy)

    out_p = out_dir / "v210_meta_v2_train.jsonl.gz"
    with gzip.open(out_p, "wt", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Independent reload 10-way + traps zero-leakage verification
    sh_o, nk_o, vd_o = set(), set(), set()
    n_reload = 0
    n_ai = 0
    n_pure_rows = 0
    n_xdup_ge2 = 0
    with gzip.open(out_p, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            n_reload += 1
            n_ai += int(r["y_ai"] == 1)
            n_pure_rows += int(bool(r.get("is_pure_hu_vid", False)))
            n_xdup_ge2 += int(int(r.get("cross_vid_exact_dup_cnt", 1)) >= 2)
            sv = str(r["text"])
            sh_o.add(text_sha16_v140(sv))
            nk_o.add(_norm_key(sv))
            vd_o.add(str(r["video_id"]))

    suite_hits: dict[str, int] = {}
    for sname, (b_sh, b_nk, b_vd) in per_suite_block.items():
        hits = len(sh_o & b_sh) + len(nk_o & b_nk) + len(vd_o & b_vd)
        suite_hits[sname] = hits
        assert hits == 0, f"ZERO-LEAKAGE VIOLATION in meta_v2_train against {sname}: {hits}"

    man_p = out_dir / "v210_pack_manifest.json"
    if man_p.is_file():
        man = json.loads(man_p.read_text(encoding="utf-8"))
        man.setdefault("counts", {})
        man["counts"]["meta_v2_rows"] = n_reload
        man["counts"]["meta_v2_ai"] = n_ai
        man["counts"]["meta_v2_pure_hu_rows"] = n_pure_rows
        man["counts"]["meta_v2_mixed_vids"] = len(mixed_vids)
        man["counts"]["meta_v2_pure_hu_vids"] = len(kept_pure_vids)
        man["counts"]["meta_v2_xvid_dup_ge2"] = n_xdup_ge2
        man.setdefault("zero_leakage_overlap_audit", {})["meta_v2_train"] = suite_hits
        man.setdefault("sha256", {})[out_p.name] = _sha256_file(out_p)
        man_p.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rep = {
        "out_file": str(out_p),
        "bytes": int(out_p.stat().st_size),
        "rows": n_reload,
        "ai": n_ai,
        "hu": n_reload - n_ai,
        "mixed_vids": len(mixed_vids),
        "pure_hu_vids": len(kept_pure_vids),
        "pure_hu_rows": n_pure_rows,
        "xvid_dup_ge2": n_xdup_ge2,
        "overlap_audit": suite_hits,
    }
    print(f"[v2.1.0-MetaV2-Pack] {json.dumps(rep, ensure_ascii=False)}", flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Zero-Leakage MeguvizCAC v2.1.0 Meta-V2.1 Dataset")
    ap.add_argument("--repo-root", type=Path, default=Path(r"d:\DevArea\MeguvizModel"))
    ap.add_argument("--out-dir", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v210_train_pack\data"))
    ap.add_argument("--cal-vidguard", type=Path, default=Path(r"d:\DevArea\MeguvizModel\scratch\v180_upload_pack\v180_cal_vidguard_40k.jsonl.gz"))
    ap.add_argument("--n-pure-hu-vids", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20262100)
    args = ap.parse_args()
    build_meta_v2_dataset(args.repo_root, args.out_dir, args.cal_vidguard, n_pure_hu_vids=args.n_pure_hu_vids, seed=args.seed)


if __name__ == "__main__":
    main()
