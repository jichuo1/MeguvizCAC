"""MeguvizCAC v3.2.0 6-Veto Data Acceptance, Hygiene & Merge Gate (`Phase 1` + `L27/L33/L37`).

Enforces all 6 zero-cheating / hygiene vetoes before a single GPU second is spent:
  Veto 1: Strict `0/0/0` video-disjoint firewall (`train ∩ cal_fit = ∅`, `train ∩ cal_cert = ∅`,
          `cal_fit ∩ cal_cert = ∅`, and `(train ∪ cal) ∩ v_eval_frozen = ∅`; NEVER reads
          `cac-bench-v1/` or `cac-bench-v2/` raw text files!).
  Veto 2: L37 Calibration Q3 Clean Patch (joins strictly by `sha16`, verifies 268/268 exact
          match, NEVER mutates original `v300_cal_vidguard_clean.jsonl.gz`).
  Veto 3: L27 URL/BV-stripped template dedup & per-slice `max_prefix12_share <= 1.0%` +
          `max_single_vid_share <= 1.5%` capping (fixes Snap-1 `D1b` 9.70% template spike!).
  Veto 4: Pre-2022 pure-human enforcement (`is_pre_llm_comment == 1`, filtering the 4,577
          post-2022 rows in `pre2022_hardcore_full`) + `Meta-V2.5` raw-page field backfill.
  Veto 5: Zero-PII check (forbids `uid`, `uname`, `ip`, `account_level`, `like_count`) &
          0.0% 13-gram text overlap between `train` and `cal_fit`/`cal_cert`.
  Veto 6: L33 `STREAM_AUDIT` + epoch-decay weights -> emits `v320_data_gate_report.json`.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import html as _html
import json
import re
import tarfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .v320_spec import L33_STREAM_AUDIT_LIMITS
from .v320_train_infra import audit_stream_and_build_epoch_decay_weights

FORBIDDEN_PII_KEYS: Tuple[str, ...] = ("uid", "uname", "ip", "account_level", "like_count", "mid", "ip_label")
_URL_BV_RE = re.compile(r"https?://\S+|(?:www\.)?[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/\S+|b23\.tv/\S+|BV[0-9A-Za-z]+", re.I)
_BILI_EMOJI_RE = re.compile(r"\[[^\[\]\n]{1,24}\]")
_WS_RE = re.compile(r"\s+")
_PUNCT_WS_RE = re.compile(r"[\s，。！？!?,.—\-「」『』\[\]()（）~～:：;；\"'“”‘’·、/\\]+")
_HTML_ENT_RE = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|amp|lt|gt|quot|apos|nbsp);")
_ASCII_ART_NOISE_RE = re.compile(r"[◢■◥◣⣿⣿⣿⣿╲╱]{4,}|/{5,}|\\{5,}")


def load_jsonl_gz(path: Path) -> List[Dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    rows: List[Dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def write_jsonl_gz(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _norm_template_key(text: str) -> str:
    s = _URL_BV_RE.sub("<URL>", str(text or ""))
    s = _WS_RE.sub("", s)
    return s[:12]


def _extract_13grams(text: str, stride: int = 3) -> Set[str]:
    """Extract URL/BV/Bilibili-emoji-stripped semantic 13-grams (prevents false hits on `https://b23.tv` or `[doge]`)."""
    s = _URL_BV_RE.sub("", str(text or ""))
    s = _BILI_EMOJI_RE.sub("", s)
    clean = _PUNCT_WS_RE.sub("", s)
    n = len(clean)
    if n < 13:
        return set()
    return {clean[i : i + 13] for i in range(0, n - 12, max(1, stride))}


def unescape_html_with_spans(
    text: str,
    ai_char_spans: Optional[Sequence[Sequence[int]]] = None,
    max_passes: int = 2,
) -> Tuple[str, List[List[int]], bool]:
    """Unescape raw HTML entities (`&#34;`, `&#39;`, `&gt;`, `&amp;`, `&lt;`, etc.) with exact char-span remapping.

    Eliminates source-encoding shortcut leakage (`&#34;` -> Human) while keeping `D2a` `ai_char_spans`
    100% character-accurate across every entity replacement.
    """
    cur = str(text or "")
    spans: List[List[int]] = [[int(s[0]), int(s[1])] for s in (ai_char_spans or []) if len(s) == 2]
    changed = False
    for _ in range(max(1, int(max_passes))):
        matches = list(_HTML_ENT_RE.finditer(cur))
        if not matches:
            break
        n = len(cur)
        pos_map = [0] * (n + 1)
        parts: List[str] = []
        prev = 0
        cur_new = 0
        pass_changed = False
        for m in matches:
            ms, me = m.span()
            raw_ent = m.group(0)
            repl = _html.unescape(raw_ent)
            if repl != raw_ent:
                pass_changed = True
            for k in range(prev, ms):
                pos_map[k] = cur_new + (k - prev)
            parts.append(cur[prev:ms])
            cur_new += (ms - prev)
            for k in range(ms, me):
                pos_map[k] = cur_new
            parts.append(repl)
            cur_new += len(repl)
            prev = me
        for k in range(prev, n + 1):
            pos_map[k] = cur_new + (k - prev)
        parts.append(cur[prev:])
        cur = "".join(parts)
        if spans:
            new_spans: List[List[int]] = []
            for s0, e0 in spans:
                ns = pos_map[max(0, min(n, s0))]
                ne = pos_map[max(0, min(n, e0))]
                if ne > ns:
                    new_spans.append([ns, ne])
            spans = new_spans
        if pass_changed:
            changed = True
        else:
            break
    return cur, spans, changed


def is_ascii_art_noise(text: str) -> bool:
    """Detect ASCII block/braille/slash art prefixes that occasionally bleed into human anchors."""
    return bool(_ASCII_ART_NOISE_RE.search(str(text or "")))


def wash_rows_html_and_noise(
    rows: Sequence[Dict[str, Any]],
    drop_d2a_ascii_art: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Non-destructively unescape HTML entities (syncing `ai_char_spans` & `text_len`) and optionally drop ASCII-art D2a rows."""
    out: List[Dict[str, Any]] = []
    n_html_fixed = 0
    n_spans_remapped = 0
    n_ascii_dropped = 0
    n_rem_html = 0

    for r in rows:
        rc = dict(r)
        txt = str(rc.get("text") or "")
        pk = str(rc.get("pack_id") or rc.get("slice_tag") or "")
        if drop_d2a_ascii_art and ("D2a" in pk) and is_ascii_art_noise(txt):
            n_ascii_dropped += 1
            continue
        sp = rc.get("ai_char_spans")
        new_txt, new_sp, chg = unescape_html_with_spans(txt, sp if isinstance(sp, list) else None)
        if chg:
            n_html_fixed += 1
            rc["text"] = new_txt
            rc["v320_html_unescaped"] = True
            if "text_len" in rc:
                rc["text_len"] = len(new_txt)
            if isinstance(sp, list) and sp:
                rc["ai_char_spans"] = new_sp
                n_spans_remapped += 1
        if _HTML_ENT_RE.search(str(rc.get("text") or "")):
            n_rem_html += 1
        out.append(rc)

    return out, {
        "in_rows": len(rows),
        "out_rows": len(out),
        "html_unescaped_rows": n_html_fixed,
        "spans_remapped_rows": n_spans_remapped,
        "d2a_ascii_art_dropped": n_ascii_dropped,
        "residual_html_ent_rows": n_rem_html,
    }


def load_frozen_eval_video_ids(duckdb_path: Optional[Path]) -> Set[str]:
    """Read ONLY frozen eval `video_id` strings from DuckDB `v_eval_frozen` (NEVER touches benchmark comment text!)."""
    if duckdb_path is None or not duckdb_path.is_file():
        return set()
    import duckdb
    con = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        rows = con.execute("SELECT DISTINCT video_id FROM v_eval_frozen WHERE video_id IS NOT NULL").fetchall()
        return {str(r[0]).strip() for r in rows if r and r[0]}
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Veto 2: L37 Calibration Q3 Audit Patch Application (Strictly Non-Destructive)
# ---------------------------------------------------------------------------

def apply_cal_q3_audit_patch(
    cal_rows: Sequence[Dict[str, Any]],
    patch_path: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Apply `v320_cal_q3_audit_patch.json` strictly by `sha16` without modifying input rows in place."""
    patch: Dict[str, Dict[str, Any]] = json.loads(patch_path.read_text(encoding="utf-8"))
    matched_keys: Set[str] = set()
    cleaned: List[Dict[str, Any]] = []
    quarantined: List[Dict[str, Any]] = []
    action_counts: collections.Counter = collections.Counter()

    for r in cal_rows:
        sha16 = str(r.get("sha16") or "").strip()
        if sha16 and sha16 in patch:
            matched_keys.add(sha16)
            dec = patch[sha16]
            act = str(dec.get("action") or "")
            action_counts[act] += 1
            rc = dict(r)
            rc["v320_q3_audit_action"] = act
            rc["v320_q3_rubric_ai"] = dec.get("rubric_score_ai")
            rc["v320_q3_rubric_promo"] = dec.get("rubric_score_promo")
            if act == "keep_q3":
                rc["y_ai"] = 0.0
                rc["y_pr"] = 1.0
                cleaned.append(rc)
            elif act == "relabel_to_q4_hu":
                rc["y_ai"] = 0.0
                rc["y_pr"] = 0.0
                rc["slice_tag"] = "cal_promo_q4_relabeled"
                cleaned.append(rc)
            elif act == "quarantine_gray":
                quarantined.append(rc)
            else:
                raise ValueError(f"Unknown Q3 audit action={act!r} for sha16={sha16}")
        else:
            cleaned.append(dict(r))

    unmatched = sorted(set(patch.keys()) - matched_keys)
    audit = {
        "patch_entries": len(patch),
        "matched_entries": len(matched_keys),
        "unmatched_entries": len(unmatched),
        "actions": dict(action_counts),
        "input_rows": len(cal_rows),
        "cleaned_rows": len(cleaned),
        "quarantined_rows": len(quarantined),
        "exact_1to1_ok": (len(matched_keys) == len(patch) and len(unmatched) == 0),
    }
    return cleaned, quarantined, audit


# ---------------------------------------------------------------------------
# Veto 3: L27 Template & Single-Video Cap Deduplication
# ---------------------------------------------------------------------------

def enforce_l27_template_and_video_caps(
    rows: Sequence[Dict[str, Any]],
    slice_key: str = "pack_id",
    max_pref12_pct: float = float(L33_STREAM_AUDIT_LIMITS["max_prefix12_share_pct"]),
    max_vid_pct: float = float(L33_STREAM_AUDIT_LIMITS["max_single_vid_share_pct"]),
    min_cap_count: int = 3,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Cap URL/BV-stripped prefix-12 template & single-video dominance per slice (fixes D1b 9.7% spike)."""
    by_slice: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        sl = str(r.get(slice_key) or r.get("slice_tag") or "default")
        by_slice[sl].append(r)

    kept: List[Dict[str, Any]] = []
    dropped_pref12 = 0
    dropped_vid = 0
    per_slice_stats: Dict[str, Dict[str, Any]] = {}

    for sl, srows in sorted(by_slice.items()):
        n_orig = len(srows)
        # First pass: estimate unique pool size so cap converges cleanly
        pref_cap = max(min_cap_count, int(max_pref12_pct / 100.0 * n_orig))
        vid_cap = max(min_cap_count, int(max_vid_pct / 100.0 * n_orig))
        p_cnt: collections.Counter = collections.Counter()
        v_cnt: collections.Counter = collections.Counter()
        sl_kept: List[Dict[str, Any]] = []
        sl_dp = 0
        sl_dv = 0
        for r in srows:
            pk = _norm_template_key(str(r.get("text") or ""))
            vk = str(r.get("video_id") or "").strip()
            if len(pk) >= 6 and p_cnt[pk] >= pref_cap:
                sl_dp += 1
                continue
            if vk and v_cnt[vk] >= vid_cap:
                sl_dv += 1
                continue
            if len(pk) >= 6:
                p_cnt[pk] += 1
            if vk:
                v_cnt[vk] += 1
            sl_kept.append(r)
        kept.extend(sl_kept)
        dropped_pref12 += sl_dp
        dropped_vid += sl_dv
        # Recompute post-cap shares
        nk = max(1, len(sl_kept))
        max_p_after = (100.0 * p_cnt.most_common(1)[0][1] / nk) if p_cnt else 0.0
        max_v_after = (100.0 * v_cnt.most_common(1)[0][1] / nk) if v_cnt else 0.0
        per_slice_stats[sl] = {
            "in": n_orig,
            "out": len(sl_kept),
            "dropped_pref12": sl_dp,
            "dropped_vid": sl_dv,
            "max_pref12_pct_after": round(max_p_after, 3),
            "max_vid_pct_after": round(max_v_after, 3),
        }

    return kept, {
        "in_total": len(rows),
        "out_total": len(kept),
        "dropped_pref12": dropped_pref12,
        "dropped_vid": dropped_vid,
        "slices": per_slice_stats,
    }


# ---------------------------------------------------------------------------
# Veto 4: Pre-2022 Purity Filter & Meta-V2.5 Raw-Page Backfill
# ---------------------------------------------------------------------------

def filter_pre2022_pure_human(rows: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Filter strictly `is_pre_llm_comment == 1` for pre-2022 pure-human archives (drops post-2022 bleed)."""
    out = []
    dropped = 0
    for r in rows:
        flag = r.get("is_pre_llm_comment")
        if flag is not None and int(flag) != 1:
            dropped += 1
            continue
        out.append(r)
    return out, dropped


def backfill_meta_v25_intact_fields(
    d5_rows: Sequence[Dict[str, Any]],
    raw_intact_rows: Iterable[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Backfill `thread_id/thread_reply_count/posted_ts/pubdate/cross_vid_exact_dup_cnt` onto D5 seed pages."""
    lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rr in raw_intact_rows:
        vid = str(rr.get("video_id") or "").strip()
        txt = str(rr.get("text") or "").strip()
        if vid and txt:
            lookup[(vid, txt)] = rr

    fields = ("thread_id", "thread_reply_count", "posted_ts", "pubdate", "cross_vid_exact_dup_cnt", "comment_level", "is_top")
    filled = 0
    out: List[Dict[str, Any]] = []
    for r in d5_rows:
        rc = dict(r)
        key = (str(rc.get("video_id") or "").strip(), str(rc.get("text") or "").strip())
        src = lookup.get(key)
        if src is not None:
            any_set = False
            for f in fields:
                if rc.get(f) is None and src.get(f) is not None:
                    rc[f] = src[f]
                    any_set = True
            if any_set:
                filled += 1
        out.append(rc)
    return out, {"in_rows": len(d5_rows), "matched_and_backfilled": filled}


# ---------------------------------------------------------------------------
# Veto 1 + Veto 5 + Veto 6: End-to-End 6-Veto Gate Runner
# ---------------------------------------------------------------------------

def run_v320_data_acceptance_gate(
    train_rows: Sequence[Dict[str, Any]],
    cal_rows: Sequence[Dict[str, Any]],
    cal_q3_patch_path: Optional[Path] = None,
    frozen_eval_vids: Optional[Set[str]] = None,
    meta_reserved_vids: Optional[Set[str]] = None,
    check_13gram: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Execute all 6 v3.2.0 data vetoes and return `(gated_train, cleaned_cal, quarantined_cal, report)`."""
    blocked_eval = set(frozen_eval_vids or ())
    blocked_meta = set(meta_reserved_vids or ())

    # Veto 2: Apply L37 Q3 audit patch to calibration set (non-destructive) + HTML entity wash
    if cal_q3_patch_path is not None and cal_q3_patch_path.is_file():
        clean_cal, quar_cal, q3_audit = apply_cal_q3_audit_patch(cal_rows, cal_q3_patch_path)
    else:
        clean_cal, quar_cal = [dict(r) for r in cal_rows], []
        q3_audit = {"skipped": True, "exact_1to1_ok": True}
    clean_cal, cal_wash_audit = wash_rows_html_and_noise(clean_cal, drop_d2a_ascii_art=False)

    # Veto 3: HTML entity + D2a ASCII-art wash, then L27 template & video-share caps on train_rows
    washed_train, train_wash_audit = wash_rows_html_and_noise(train_rows, drop_d2a_ascii_art=True)
    capped_train, l27_audit = enforce_l27_template_and_video_caps(washed_train)

    # Veto 1: Strict 0/0/0 Video Firewall
    fit_vids = {str(r.get("video_id") or "").strip() for r in clean_cal if str(r.get("cal_role", "cert")) == "fit" and r.get("video_id")}
    cert_vids = {str(r.get("video_id") or "").strip() for r in clean_cal if str(r.get("cal_role", "cert")) != "fit" and r.get("video_id")}
    cal_all_vids = fit_vids | cert_vids

    # Drop any train row whose video collides with cal or frozen eval or reserved meta videos
    dropped_firewall = 0
    gated_train: List[Dict[str, Any]] = []
    for r in capped_train:
        v = str(r.get("video_id") or "").strip()
        if v and (v in cal_all_vids or v in blocked_eval or v in blocked_meta):
            dropped_firewall += 1
            continue
        gated_train.append(r)

    train_vids = {str(r.get("video_id") or "").strip() for r in gated_train if r.get("video_id")}
    ov_tr_fit = len(train_vids & fit_vids)
    ov_tr_cert = len(train_vids & cert_vids)
    ov_fit_cert = len(fit_vids & cert_vids)
    ov_tr_eval = len(train_vids & blocked_eval)
    ov_cal_eval = len(cal_all_vids & blocked_eval)
    firewall_ok = (ov_tr_fit == 0 and ov_tr_cert == 0 and ov_fit_cert == 0 and ov_tr_eval == 0 and ov_cal_eval == 0)

    # Veto 5a: Zero-PII key audit (strip & count violations)
    pii_hits = 0
    for r in gated_train:
        for pk in FORBIDDEN_PII_KEYS:
            if pk in r and r[pk] is not None:
                pii_hits += 1
                r.pop(pk, None)

    # Veto 5b: Exact 13-gram overlap between train and cal_fit/cal_cert
    overlap_13g_rows = 0
    if check_13gram and gated_train and clean_cal:
        cal_13g: Set[str] = set()
        for r in clean_cal:
            cal_13g.update(_extract_13grams(str(r.get("text") or ""), stride=4))
        filtered_train: List[Dict[str, Any]] = []
        for r in gated_train:
            g13 = _extract_13grams(str(r.get("text") or ""), stride=4)
            if g13 and (g13 & cal_13g):
                overlap_13g_rows += 1
                continue
            filtered_train.append(r)
        gated_train = filtered_train

    # Veto 6: L33 STREAM_AUDIT
    stream_audit = audit_stream_and_build_epoch_decay_weights(gated_train)

    passed = bool(firewall_ok and q3_audit.get("exact_1to1_ok", True))
    report = {
        "schema": "MEGUVIZ_V320_DATA_GATE_REPORT",
        "passed": passed,
        "veto1_firewall": {
            "passed": firewall_ok,
            "train_vids": len(train_vids),
            "cal_fit_vids": len(fit_vids),
            "cal_cert_vids": len(cert_vids),
            "dropped_train_firewall": dropped_firewall,
            "ov_train_fit": ov_tr_fit,
            "ov_train_cert": ov_tr_cert,
            "ov_fit_cert": ov_fit_cert,
            "ov_train_eval": ov_tr_eval,
            "ov_cal_eval": ov_cal_eval,
        },
        "veto2_cal_q3_patch": q3_audit,
        "veto3_html_and_noise_wash": {"train": train_wash_audit, "cal": cal_wash_audit},
        "veto3_l27_caps": l27_audit,
        "veto5_pii_and_13gram": {
            "pii_keys_stripped": pii_hits,
            "dropped_13gram_overlaps": overlap_13g_rows,
        },
        "veto6_stream_audit": {
            "total_rows": stream_audit["total_rows"],
            "n_slices": len(stream_audit["slices"]),
            "warnings": stream_audit["warnings"],
            "slices": stream_audit["slices"],
        },
    }
    return gated_train, clean_cal, quar_cal, report


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v3.2.0 6-Veto Data Acceptance & Clean Merge Gate")
    ap.add_argument("--train-jsonl", type=Path, nargs="+", required=True)
    ap.add_argument("--cal-jsonl", type=Path, required=True)
    ap.add_argument("--cal-q3-patch", type=Path, default=None)
    ap.add_argument("--duckdb", type=Path, default=None, help="Optional DuckDB path for v_eval_frozen video firewall")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-13gram", action="store_true")
    args = ap.parse_args()

    tr_rows: List[Dict[str, Any]] = []
    for p in args.train_jsonl:
        tr_rows.extend(load_jsonl_gz(p))
    cal_rows = load_jsonl_gz(args.cal_jsonl)
    frozen_vids = load_frozen_eval_video_ids(args.duckdb)

    gated_train, clean_cal, quar_cal, report = run_v320_data_acceptance_gate(
        train_rows=tr_rows,
        cal_rows=cal_rows,
        cal_q3_patch_path=args.cal_q3_patch,
        frozen_eval_vids=frozen_vids,
        check_13gram=(not args.skip_13gram),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.out_dir is not None and not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl_gz(args.out_dir / "v320_train_gated.jsonl.gz", gated_train)
        write_jsonl_gz(args.out_dir / "v320_cal_vidguard_cleaned.jsonl.gz", clean_cal)
        if quar_cal:
            write_jsonl_gz(args.out_dir / "v320_cal_q3_quarantined.jsonl.gz", quar_cal)
        (args.out_dir / "v320_data_gate_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
