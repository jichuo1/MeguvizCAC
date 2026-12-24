#!/usr/bin/env python3
"""MeguvizCAC v4.0 Distributed Video Metadata & Sponsor-Signal Collector Hub.

Loopback-only HTTP + SQLite WAL coordinator designed to run on sv-cn2 alongside
meguviz-hub without touching any existing services or frozen evaluation videos.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA busy_timeout=15000;

CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    seed_tier TEXT NOT NULL DEFAULT 'S3_MODERN_GENERAL',
    priority INTEGER NOT NULL DEFAULT 50,
    seed_source TEXT NOT NULL DEFAULT '',
    seed_track TEXT NOT NULL DEFAULT '',
    seed_partition TEXT NOT NULL DEFAULT '',
    seed_title TEXT NOT NULL DEFAULT '',
    seed_pubdate INTEGER NOT NULL DEFAULT 0,
    seed_has_pinned INTEGER NOT NULL DEFAULT 0,
    seed_pinned_promo INTEGER NOT NULL DEFAULT 0,
    seed_pinned_snippet TEXT NOT NULL DEFAULT '',
    seed_hn_hint TEXT NOT NULL DEFAULT '',
    bsb_segments_json TEXT NOT NULL DEFAULT '',
    bsb_full_sponsor INTEGER NOT NULL DEFAULT 0,

    status TEXT NOT NULL DEFAULT 'pending',
    owner_worker TEXT NOT NULL DEFAULT '',
    lease_expires_at INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '',

    aid INTEGER NOT NULL DEFAULT 0,
    cid INTEGER NOT NULL DEFAULT 0,
    up_mid INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL DEFAULT '',
    tname TEXT NOT NULL DEFAULT '',
    tid INTEGER NOT NULL DEFAULT 0,
    pubdate INTEGER NOT NULL DEFAULT 0,
    duration INTEGER NOT NULL DEFAULT 0,
    pages_cnt INTEGER NOT NULL DEFAULT 1,
    view_cnt INTEGER NOT NULL DEFAULT 0,
    dm_cnt_stat INTEGER NOT NULL DEFAULT 0,
    reply_cnt INTEGER NOT NULL DEFAULT 0,
    like_cnt INTEGER NOT NULL DEFAULT 0,
    coin_cnt INTEGER NOT NULL DEFAULT 0,
    desc_len INTEGER NOT NULL DEFAULT 0,
    desc_has_link INTEGER NOT NULL DEFAULT 0,
    desc_has_promo_cue INTEGER NOT NULL DEFAULT 0,

    vshot_available INTEGER NOT NULL DEFAULT 0,
    vshot_img_cnt INTEGER NOT NULL DEFAULT 0,
    vshot_cell_w INTEGER NOT NULL DEFAULT 0,
    vshot_cell_h INTEGER NOT NULL DEFAULT 0,
    vshot_idx_cnt INTEGER NOT NULL DEFAULT 0,
    vshot_meta_json TEXT NOT NULL DEFAULT '',

    dm_total INTEGER NOT NULL DEFAULT 0,
    dm_alert_cnt INTEGER NOT NULL DEFAULT 0,
    dm_airborne_cnt INTEGER NOT NULL DEFAULT 0,
    dm_cluster_cnt INTEGER NOT NULL DEFAULT 0,
    dm_burst_cnt INTEGER NOT NULL DEFAULT 0,
    dm_est_start_s REAL,
    dm_est_end_s REAL,
    dm_confidence REAL NOT NULL DEFAULT 0.0,
    dm_signal_grade TEXT NOT NULL DEFAULT 'NONE',
    dm_evidence_json TEXT NOT NULL DEFAULT '',

    live_pinned_promo INTEGER NOT NULL DEFAULT 0,
    live_pinned_snippet TEXT NOT NULL DEFAULT '',
    triage_label TEXT NOT NULL DEFAULT 'UNTRIAGED',
    media_status TEXT NOT NULL DEFAULT 'none',
    media_worker TEXT NOT NULL DEFAULT '',

    created_ts INTEGER NOT NULL DEFAULT 0,
    collected_ts INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_videos_status_prio ON videos(status, priority, video_id);
CREATE INDEX IF NOT EXISTS idx_videos_up_mid ON videos(up_mid);
CREATE INDEX IF NOT EXISTS idx_videos_triage ON videos(triage_label);
CREATE INDEX IF NOT EXISTS idx_videos_dm_grade ON videos(dm_signal_grade);

CREATE TABLE IF NOT EXISTS workers (
    worker_id TEXT PRIMARY KEY,
    hostname TEXT NOT NULL DEFAULT '',
    last_heartbeat_ts INTEGER NOT NULL DEFAULT 0,
    started_ts INTEGER NOT NULL DEFAULT 0,
    done_total INTEGER NOT NULL DEFAULT 0,
    failed_total INTEGER NOT NULL DEFAULT 0,
    gone_total INTEGER NOT NULL DEFAULT 0,
    disk_free_gb REAL NOT NULL DEFAULT 0.0,
    mem_avail_mb REAL NOT NULL DEFAULT 0.0,
    last_bvid TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS meta_kv (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);
"""


def compute_triage_label(rec: Dict[str, Any], seed_row: Dict[str, Any]) -> str:
    bsb_json = seed_row.get("bsb_segments_json") or ""
    pin_promo = int(seed_row.get("seed_pinned_promo") or 0) or int(rec.get("live_pinned_promo") or 0)
    desc_promo = int(rec.get("desc_has_promo_cue") or 0)
    dm_grade = str(rec.get("dm_signal_grade") or "NONE")
    hn_hint = str(seed_row.get("seed_hn_hint") or "")
    seed_tier = str(seed_row.get("seed_tier") or "")

    if bsb_json:
        if int(seed_row.get("bsb_full_sponsor") or 0) == 1:
            return "BSB_FULL_SPONSOR"
        try:
            segs = json.loads(bsb_json)
        except Exception:
            segs = []
        dur = max(1, int(rec.get("duration") or 0))
        live_cid = str(rec.get("cid") or "")

        # Separate sponsor vs interaction/selfpromo BSB seeds
        sp_segs = [s for s in segs if str(s.get("cat", "")).lower() == "sponsor"]
        if sp_segs:
            # 1. Verify multi-P cid alignment with P1 main cid
            cid_mismatch = any(s.get("cid") and live_cid and str(s["cid"]) != live_cid for s in sp_segs)
            if cid_mismatch:
                return "BSB_MULTIP_CID_MISMATCH"
            # 2. Guard against hidden full-video sponsor or out-of-bounds timestamps
            sp_dur = sum(max(0.0, float(s.get("end", 0)) - float(s.get("start", 0))) for s in sp_segs)
            max_end = max(float(s.get("end", 0)) for s in sp_segs)
            if max_end > dur + 5.0:
                return "BSB_OOB_TIMESTAMP"
            if sp_dur / float(dur) > 0.60:
                return "BSB_FULL_SPONSOR"
            if pin_promo or dm_grade in ("STRONG_CONSENSUS", "MODERATE_ALERT"):
                return "BSB_GOLD_CROSS_VERIFIED"
            return "BSB_GOLD_CONSENSUS" if seed_tier == "S0_BSB_GOLD" else "BSB_SEED_VERIFIED"
        else:
            # Pure interaction/selfpromo HN-4 candidate: guard against PU unlabelled sponsors!
            if pin_promo or desc_promo or dm_grade in ("STRONG_CONSENSUS", "MODERATE_ALERT"):
                return "AMBIGUOUS_GRAY"
            return "HN_CANDIDATE_HN4_INTERACTION"

    if pin_promo and dm_grade in ("STRONG_CONSENSUS", "MODERATE_ALERT"):
        return "SPONSOR_DOUBLE_LOCKED"
    if dm_grade == "STRONG_CONSENSUS":
        return "SPONSOR_DM_STRONG"
    if pin_promo and dm_grade in ("NONE", "WEAK_SIGNAL"):
        return "SPONSOR_PINNED_STEALTH"
    if desc_promo and dm_grade == "MODERATE_ALERT":
        return "SPONSOR_DESC_DM"
    if dm_grade == "MODERATE_ALERT":
        return "SPONSOR_DM_MODERATE"
    if hn_hint and not pin_promo and not desc_promo and dm_grade == "NONE":
        return f"HN_CANDIDATE_{hn_hint}"
    if not pin_promo and not desc_promo and dm_grade == "NONE":
        return "CLEAN_CONTROL_CANDIDATE"
    return "AMBIGUOUS_GRAY"


class VideoCollectorStore:
    def __init__(self, db_path: Path, firewall_path: Path):
        self.db_path = db_path
        self.firewall_path = firewall_path
        self.lock = threading.Lock()
        self.firewall: set[str] = set()
        if firewall_path.is_file():
            self.firewall = set(json.loads(firewall_path.read_text(encoding="utf-8")))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA_SQL)
        # Zero-downtime column migration for redacted `desc_snippet` (brand clustering for unseen_brand >= 30%)
        cols = {r[1] for r in self.con.execute("PRAGMA table_info(videos)").fetchall()}
        if "desc_snippet" not in cols:
            self.con.execute("ALTER TABLE videos ADD COLUMN desc_snippet TEXT NOT NULL DEFAULT ''")
        self.con.execute(
            "INSERT OR REPLACE INTO meta_kv(k, v) VALUES ('firewall_size', ?)",
            (str(len(self.firewall)),),
        )
        self.con.commit()

    def reload_firewall(self) -> int:
        with self.lock:
            if self.firewall_path.is_file():
                self.firewall = set(json.loads(self.firewall_path.read_text(encoding="utf-8")))
                # Immediately purge ANY rows (including done!) that match updated firewall
                if self.firewall:
                    cur = self.con.execute("SELECT video_id FROM videos")
                    bad = [r[0] for r in cur.fetchall() if r[0] in self.firewall]
                    if bad:
                        self.con.executemany("DELETE FROM videos WHERE video_id=?", [(b,) for b in bad])
                        self.con.commit()
            return len(self.firewall)

    def enqueue_items(self, items: List[Dict[str, Any]]) -> Dict[str, int]:
        now = int(time.time())
        inserted = 0
        updated_bsb = 0
        blocked_fw = 0
        skipped_dup = 0
        with self.lock:
            for it in items:
                vid = str(it.get("video_id") or "").strip()
                if not vid.startswith("BV"):
                    continue
                if vid in self.firewall:
                    blocked_fw += 1
                    continue
                bsb_json = str(it.get("bsb_segments_json") or "")
                bsb_full = int(it.get("bsb_full_sponsor") or 0)
                row = self.con.execute(
                    "SELECT video_id, priority, bsb_segments_json FROM videos WHERE video_id=?",
                    (vid,),
                ).fetchone()
                if row is not None:
                    # Upgrade priority / attach BSB ground-truth if newly provided
                    new_prio = int(it.get("priority", 50))
                    if bsb_json and not row["bsb_segments_json"]:
                        self.con.execute(
                            "UPDATE videos SET bsb_segments_json=?, bsb_full_sponsor=?, priority=MIN(priority, ?), seed_tier=CASE WHEN ? < priority THEN ? ELSE seed_tier END WHERE video_id=?",
                            (bsb_json, bsb_full, new_prio, new_prio, str(it.get("seed_tier", "S0_BSB")), vid),
                        )
                        # Recompute triage_label immediately if row is already 'done'!
                        full_row = self.con.execute("SELECT * FROM videos WHERE video_id=?", (vid,)).fetchone()
                        if full_row is not None and full_row["status"] == "done":
                            rd = dict(full_row)
                            new_tr = compute_triage_label(rd, rd)
                            self.con.execute("UPDATE videos SET triage_label=? WHERE video_id=?", (new_tr, vid))
                        updated_bsb += 1
                    else:
                        skipped_dup += 1
                    continue
                self.con.execute(
                    """
                    INSERT INTO videos(
                        video_id, seed_tier, priority, seed_source, seed_track, seed_partition,
                        seed_title, seed_pubdate, seed_has_pinned, seed_pinned_promo,
                        seed_pinned_snippet, seed_hn_hint, bsb_segments_json, bsb_full_sponsor,
                        status, created_ts
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'pending',?)
                    """,
                    (
                        vid,
                        str(it.get("seed_tier", "S3_MODERN_GENERAL")),
                        int(it.get("priority", 50)),
                        str(it.get("seed_source", "")),
                        str(it.get("seed_track", "")),
                        str(it.get("seed_partition", "")),
                        str(it.get("seed_title", ""))[:240],
                        int(it.get("seed_pubdate", 0) or 0),
                        int(it.get("seed_has_pinned", 0) or 0),
                        int(it.get("seed_pinned_promo", 0) or 0),
                        str(it.get("seed_pinned_snippet", ""))[:240],
                        str(it.get("seed_hn_hint", "")),
                        bsb_json,
                        bsb_full,
                        now,
                    ),
                )
                inserted += 1
            self.con.commit()
        return {
            "inserted": inserted,
            "updated_bsb": updated_bsb,
            "blocked_firewall": blocked_fw,
            "skipped_dup": skipped_dup,
        }

    def lease_batch(self, worker_id: str, hostname: str, batch_size: int = 20, lease_sec: int = 1200) -> List[Dict[str, Any]]:
        now = int(time.time())
        batch_size = max(1, min(50, int(batch_size)))
        with self.lock:
            # Reclaim expired leases (cap exhausted attempts cleanly to 'failed' so queue always drains!)
            self.con.execute(
                "UPDATE videos SET status=CASE WHEN attempts >= 4 THEN 'failed' ELSE 'pending' END, owner_worker='', lease_expires_at=0 WHERE status='leased' AND lease_expires_at < ?",
                (now,),
            )
            rows = self.con.execute(
                """
                SELECT video_id, seed_tier, seed_has_pinned, seed_pinned_promo, seed_hn_hint, bsb_segments_json
                FROM videos
                WHERE status='pending' AND attempts < 4
                ORDER BY priority ASC, created_ts ASC, video_id ASC
                LIMIT ?
                """,
                (batch_size,),
            ).fetchall()
            out = []
            exp = now + lease_sec
            for r in rows:
                vid = r["video_id"]
                if vid in self.firewall:
                    self.con.execute("DELETE FROM videos WHERE video_id=?", (vid,))
                    continue
                self.con.execute(
                    "UPDATE videos SET status='leased', owner_worker=?, lease_expires_at=?, attempts=attempts+1 WHERE video_id=?",
                    (worker_id, exp, vid),
                )
                out.append(dict(r))
            self.con.execute(
                """
                INSERT INTO workers(worker_id, hostname, last_heartbeat_ts, started_ts)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(worker_id) DO UPDATE SET hostname=excluded.hostname, last_heartbeat_ts=excluded.last_heartbeat_ts
                """,
                (worker_id, hostname, now, now),
            )
            self.con.commit()
            return out

    def report_results(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        now = int(time.time())
        worker_id = str(payload.get("worker_id") or "unknown")
        hostname = str(payload.get("hostname") or "")
        disk_free_gb = float(payload.get("disk_free_gb") or 0.0)
        mem_avail_mb = float(payload.get("mem_avail_mb") or 0.0)
        results = payload.get("results") or []
        done_inc = 0
        failed_inc = 0
        gone_inc = 0
        last_bvid = ""

        with self.lock:
            for rec in results:
                vid = str(rec.get("video_id") or "")
                if not vid or vid in self.firewall:
                    continue
                last_bvid = vid
                st = str(rec.get("status") or "done")
                if st == "gone":
                    gone_inc += 1
                    self.con.execute(
                        "UPDATE videos SET status='gone', owner_worker=?, last_error=?, collected_ts=? WHERE video_id=?",
                        (worker_id, str(rec.get("error") or "")[:160], now, vid),
                    )
                    continue
                if st == "retry":
                    failed_inc += 1
                    self.con.execute(
                        "UPDATE videos SET status=CASE WHEN attempts >= 4 THEN 'failed' ELSE 'pending' END, owner_worker='', lease_expires_at=0, last_error=? WHERE video_id=?",
                        (str(rec.get("error") or "")[:160], vid),
                    )
                    continue

                seed_row = self.con.execute(
                    "SELECT seed_tier, seed_pinned_promo, seed_hn_hint, bsb_segments_json, bsb_full_sponsor FROM videos WHERE video_id=?",
                    (vid,),
                ).fetchone()
                if seed_row is None:
                    continue
                triage = compute_triage_label(rec, dict(seed_row))
                done_inc += 1
                self.con.execute(
                    """
                    UPDATE videos SET
                        status='done', owner_worker=?, lease_expires_at=0, last_error='',
                        aid=?, cid=?, up_mid=?, title=?, tname=?, tid=?, pubdate=?, duration=?, pages_cnt=?,
                        view_cnt=?, dm_cnt_stat=?, reply_cnt=?, like_cnt=?, coin_cnt=?,
                        desc_len=?, desc_has_link=?, desc_has_promo_cue=?, desc_snippet=?,
                        vshot_available=?, vshot_img_cnt=?, vshot_cell_w=?, vshot_cell_h=?, vshot_idx_cnt=?, vshot_meta_json=?,
                        dm_total=?, dm_alert_cnt=?, dm_airborne_cnt=?, dm_cluster_cnt=?, dm_burst_cnt=?,
                        dm_est_start_s=?, dm_est_end_s=?, dm_confidence=?, dm_signal_grade=?, dm_evidence_json=?,
                        live_pinned_promo=?, live_pinned_snippet=?, triage_label=?, collected_ts=?
                    WHERE video_id=?
                    """,
                    (
                        worker_id,
                        int(rec.get("aid") or 0),
                        int(rec.get("cid") or 0),
                        int(rec.get("up_mid") or 0),
                        str(rec.get("title") or "")[:240],
                        str(rec.get("tname") or "")[:64],
                        int(rec.get("tid") or 0),
                        int(rec.get("pubdate") or 0),
                        int(rec.get("duration") or 0),
                        int(rec.get("pages_cnt") or 1),
                        int(rec.get("view_cnt") or 0),
                        int(rec.get("dm_cnt_stat") or 0),
                        int(rec.get("reply_cnt") or 0),
                        int(rec.get("like_cnt") or 0),
                        int(rec.get("coin_cnt") or 0),
                        int(rec.get("desc_len") or 0),
                        int(rec.get("desc_has_link") or 0),
                        int(rec.get("desc_has_promo_cue") or 0),
                        str(rec.get("desc_snippet") or "")[:400],
                        int(rec.get("vshot_available") or 0),
                        int(rec.get("vshot_img_cnt") or 0),
                        int(rec.get("vshot_cell_w") or 0),
                        int(rec.get("vshot_cell_h") or 0),
                        int(rec.get("vshot_idx_cnt") or 0),
                        json.dumps(rec.get("vshot_meta") or {}, ensure_ascii=False),
                        int(rec.get("dm_total") or 0),
                        int(rec.get("dm_alert_cnt") or 0),
                        int(rec.get("dm_airborne_cnt") or 0),
                        int(rec.get("dm_cluster_cnt") or 0),
                        int(rec.get("dm_burst_cnt") or 0),
                        rec.get("dm_est_start_s"),
                        rec.get("dm_est_end_s"),
                        float(rec.get("dm_confidence") or 0.0),
                        str(rec.get("dm_signal_grade") or "NONE"),
                        json.dumps(rec.get("dm_evidence") or [], ensure_ascii=False),
                        int(rec.get("live_pinned_promo") or 0),
                        str(rec.get("live_pinned_snippet") or "")[:240],
                        triage,
                        now,
                        vid,
                    ),
                )

            self.con.execute(
                """
                INSERT INTO workers(worker_id, hostname, last_heartbeat_ts, started_ts, done_total, failed_total, gone_total, disk_free_gb, mem_avail_mb, last_bvid, note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(worker_id) DO UPDATE SET
                    hostname=excluded.hostname,
                    last_heartbeat_ts=excluded.last_heartbeat_ts,
                    done_total=workers.done_total + excluded.done_total,
                    failed_total=workers.failed_total + excluded.failed_total,
                    gone_total=workers.gone_total + excluded.gone_total,
                    disk_free_gb=excluded.disk_free_gb,
                    mem_avail_mb=excluded.mem_avail_mb,
                    last_bvid=CASE WHEN excluded.last_bvid != '' THEN excluded.last_bvid ELSE workers.last_bvid END,
                    note=excluded.note
                """,
                (
                    worker_id, hostname, now, now, done_inc, failed_inc, gone_inc,
                    disk_free_gb, mem_avail_mb, last_bvid, str(payload.get("note") or "")[:120],
                ),
            )
            self.con.commit()
        return {"ok": True, "done": done_inc, "failed": failed_inc, "gone": gone_inc}

    def get_status(self) -> Dict[str, Any]:
        now = int(time.time())
        with self.lock:
            by_status = dict(self.con.execute("SELECT status, COUNT(*) FROM videos GROUP BY status").fetchall())
            actionable_pending = self.con.execute("SELECT COUNT(*) FROM videos WHERE status='pending' AND attempts < 4").fetchone()[0]
            by_tier = dict(self.con.execute("SELECT seed_tier, COUNT(*) FROM videos GROUP BY seed_tier ORDER BY MIN(priority)").fetchall())
            by_triage = dict(self.con.execute("SELECT triage_label, COUNT(*) FROM videos WHERE status='done' GROUP BY triage_label ORDER BY COUNT(*) DESC").fetchall())
            by_dm = dict(self.con.execute("SELECT dm_signal_grade, COUNT(*) FROM videos WHERE status='done' GROUP BY dm_signal_grade").fetchall())
            uniq_up_all = self.con.execute("SELECT COUNT(DISTINCT up_mid) FROM videos WHERE status='done' AND up_mid > 0").fetchone()[0]
            uniq_up_sponsor = self.con.execute(
                "SELECT COUNT(DISTINCT up_mid) FROM videos WHERE status='done' AND up_mid > 0 AND (triage_label LIKE 'SPONSOR_%' OR triage_label LIKE 'BSB_%')"
            ).fetchone()[0]
            vshot_hd = self.con.execute("SELECT COUNT(*) FROM videos WHERE status='done' AND vshot_available=1").fetchone()[0]
            recent_10m = self.con.execute("SELECT COUNT(*) FROM videos WHERE status='done' AND collected_ts >= ?", (now - 600,)).fetchone()[0]
            workers = [dict(r) for r in self.con.execute("SELECT * FROM workers ORDER BY worker_id").fetchall()]
            for w in workers:
                w["age_sec"] = now - int(w.get("last_heartbeat_ts") or 0)
        return {
            "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "firewall_size": len(self.firewall),
            "by_status": by_status,
            "actionable_pending": actionable_pending,
            "by_tier": by_tier,
            "by_triage_done": by_triage,
            "by_dm_grade_done": by_dm,
            "unique_up_mid_done": uniq_up_all,
            "unique_up_mid_sponsor_cand": uniq_up_sponsor,
            "vshot_available_done": vshot_hd,
            "rate_per_hour_10m": recent_10m * 6,
            "workers": workers,
        }


def make_handler(store: VideoCollectorStore, token: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            blob = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def _authed(self) -> bool:
            auth = self.headers.get("Authorization", "")
            return auth == f"Bearer {token}"

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"ok": True})
                return
            if not self._authed():
                self._send_json(401, {"error": "unauthorized"})
                return
            if self.path == "/status":
                self._send_json(200, store.get_status())
                return
            if self.path.startswith("/wave2-manifest/"):
                name = self.path.split("/wave2-manifest/", 1)[1]
                if re.fullmatch(r"v403_w2_manifest_(sv-cn2|sv|la|gc)\.json", name):
                    w2_dir = store.db_path.parent / "curated_splits_v403_wave2"
                    if (w2_dir / "READY.flag").is_file() and (w2_dir / name).is_file():
                        blob = (w2_dir / name).read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                        self.send_header("Content-Length", str(len(blob)))
                        self.end_headers()
                        self.wfile.write(blob)
                        return
                self._send_json(404, {"error": "wave2_manifest_not_ready"})
                return
            if self.path.startswith("/v405-manifest/"):
                name = self.path.split("/v405-manifest/", 1)[1]
                if re.fullmatch(r"v405_manifest_(sv-cn2|sv|la|gc)\.json", name):
                    v5_dir = store.db_path.parent / "curated_splits_v405"
                    if (v5_dir / "READY.flag").is_file() and (v5_dir / name).is_file():
                        blob = (v5_dir / name).read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                        self.send_header("Content-Length", str(len(blob)))
                        self.end_headers()
                        self.wfile.write(blob)
                        return
                self._send_json(404, {"error": "v405_manifest_not_ready"})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if not self._authed():
                self._send_json(401, {"error": "unauthorized"})
                return
            ln = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(ln) if ln > 0 else b"{}"
            try:
                data = json.loads(body.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": f"bad_json: {e}"})
                return

            if self.path == "/lease":
                items = store.lease_batch(
                    worker_id=str(data.get("worker_id") or "worker"),
                    hostname=str(data.get("hostname") or ""),
                    batch_size=int(data.get("batch_size") or 15),
                )
                self._send_json(200, {"items": items})
                return
            if self.path == "/report":
                res = store.report_results(data)
                self._send_json(200, res)
                return
            if self.path == "/enqueue":
                res = store.enqueue_items(data.get("items") or [])
                self._send_json(200, res)
                return
            if self.path == "/reload-firewall":
                n = store.reload_firewall()
                self._send_json(200, {"firewall_size": n})
                return
            self._send_json(404, {"error": "not_found"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/srv/meguviz-video-collector")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18899)
    ap.add_argument("--firewall", default="/srv/meguviz-video-collector/v400_frozen_vid_firewall.json")
    ap.add_argument("--token-file", default="/srv/meguviz-video-collector/hub.token")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    tok_p = Path(args.token_file)
    if not tok_p.is_file():
        tok = secrets.token_hex(32)
        tok_p.write_text(tok + "\n", encoding="utf-8")
        os.chmod(tok_p, 0o600)
    token = tok_p.read_text(encoding="utf-8").strip()

    store = VideoCollectorStore(data_dir / "video_collector.sqlite3", Path(args.firewall))
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(store, token))
    print(f"[video-hub] Listening on http://{args.host}:{args.port} | firewall={len(store.firewall)}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
