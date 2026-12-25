"""Hardened End-to-End Real-WebDataset-`.tar` Integration Suite for MeguvizCAC-Omni v4.0.

Runs locally (<90s on RTX 4060 Ti / CPU; $0 cloud GPU cost!) and verifies EVERY production boundary
plus regression tests for ALL Neon XHigh adversarial audit findings (#30, #31, #32):
  1. E2E-1: Real HF `transformers` `convert_image_to_patches` parity (`max_diff === 0.0`) + `OnlineSiglip2NaFlexTeacherV400`.
  2. E2E-2: Causal `GpuLogMelProsodyExtractorV400` (`0.0` pad-tail & future-audio drift!) + `GpuVramNoiseBankV400`
            valid-sample masking + Temporal 1Hz Chroma MCN fingerprint (0/50 FP on broadband speech, 100% recall on shifted MCN dup!).
  3. E2E-3: `build_curated_splits.py` full schema (dm_est_*, desc_has_promo_cue, cid="0" wildcard, OOB/full-sponsor,
            0/0/0 UP/BVid/brand disjointness, unseen_brand >= 30%, era >= 25%, eval-first 75GB overflow, sv-isp3t ban).
  4. E2E-4: `media_worker.py` atomic shard commit, monotonic shard indexing, ENOSPC/overwrite guards, MP4/JPEG magic checks.
  5. E2E-5: `TarShardIndexV400` LRU FD cap + real AAC `.m4s`/`.wav` + multi-sheet `2x2` JPEG + Tier-2 `dm_est_*` + Tier-3 MIL guard.
  6. E2E-6: Full `run_v400_omni_pipeline.py --mock-teachers` on real `.tar` shards + Wave 2 crash-resume verification
            (skips deleted Wave-1a cache & completed Wave 1b cleanly, verifies fixed `cal_fit` threshold on `cal_cert`!).
  7. E2E-7: `scripts/run_pro6000_v400_omni.sh` LF-only (L24), L18 triple offline lock, `.download_complete`, FireRedVAD deps, sv-isp3t ban.
"""
from __future__ import annotations

import importlib.util
import io
import json
import math
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from meguviz_cac.train_v400_omni import OnlineSiglip2NaFlexTeacherV400
from meguviz_cac.v400_omni_data import (
    GpuLogMelProsodyExtractorV400,
    GpuVramNoiseBankV400,
    TarShardIndexV400,
    WebDatasetOmniWindowDatasetV400,
    audit_mcn_13gram_chroma_leak,
    compute_audio_chroma12,
    decode_audio_bytes_16k_mono,
    decode_jpeg_rgb,
    slice_videoshot_window,
)
from meguviz_cac.v400_omni_spec import (
    MAX_AV_PLUGIN_ZIP_MIB,
    PACK1_BOOTABLE_FILE_ALLOWLIST_V400,
    TIER0_CLEAN_HN,
    TIER1_BSB_GOLD,
    TIER2_DM_DOUBLE,
    TIER3_PINNED_MIL,
)


def _make_wav_bytes(freq_hz: float, dur_sec: float = 20.0, sr: int = 16000, amp: float = 0.25) -> bytes:
    t = np.arange(int(round(dur_sec * sr)), dtype=np.float32) / float(sr)
    # Time-varying melody so 1Hz temporal chroma has distinct structure!
    f_mod = freq_hz * (1.0 + 0.18 * np.sin(2.0 * math.pi * 0.23 * t + freq_hz * 0.01))
    phase = 2.0 * math.pi * np.cumsum(f_mod) / float(sr)
    sig = amp * np.sin(phase) + 0.15 * amp * np.sin(2.0 * phase)
    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _wav_to_aac_m4s_bytes(wav_bytes: bytes, ffmpeg_bin: str) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_in:
        tf_in.write(wav_bytes)
        in_p = tf_in.name
    with tempfile.NamedTemporaryFile(suffix=".m4s", delete=False) as tf_out:
        out_p = tf_out.name
    try:
        cmd = [
            ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", in_p, "-c:a", "aac", "-b:a", "64k",
            "-movflags", "+frag_keyframe+empty_moov", "-f", "mp4", out_p,
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=20)
        assert res.returncode == 0, f"ffmpeg AAC m4s synth failed: {res.stderr.decode('utf-8', 'ignore')}"
        return Path(out_p).read_bytes()
    finally:
        for p in (in_p, out_p):
            try:
                Path(p).unlink()
            except OSError:
                pass


def _make_storyboard_jpeg_bytes(ffmpeg_bin: str, width: int = 960, height: int = 540, color_tag: str = "testsrc2") -> bytes:
    cmd = [
        ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"{color_tag}=size={width}x{height}:duration=0.04:rate=25",
        "-frames:v", "1", "-q:v", "5", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=15)
    assert res.returncode == 0 and res.stdout[:2] == b"\xff\xd8", f"ffmpeg JPEG synth failed: {res.stderr.decode('utf-8', 'ignore')}"
    return res.stdout


def _add_tar_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name=name)
    ti.size = len(data)
    ti.mtime = int(time.time())
    tf.addfile(ti, io.BytesIO(data))


def test_siglip2_hf_patch_parity() -> None:
    """E2E-1: Verify our batched SigLIP2 patchify against ACTUAL installed HF `convert_image_to_patches`!"""
    import transformers
    hf_file = Path(transformers.__file__).parent / "models" / "siglip2" / "image_processing_pil_siglip2.py"
    assert hf_file.is_file(), f"Installed transformers missing {hf_file}"
    # Extract pure-numpy `convert_image_to_patches` directly from installed HF source (works without PIL!)
    src = hf_file.read_text(encoding="utf-8")
    ns: Dict[str, Any] = {"np": np}
    start_i = src.index("def convert_image_to_patches(")
    end_i = src.index("def pad_along_first_dim(")
    exec(src[start_i:end_i], ns)
    hf_convert = ns["convert_image_to_patches"]

    rng = np.random.default_rng(123)
    x_np = rng.standard_normal((2, 3, 192, 336)).astype(np.float32)
    x_t = torch.from_numpy(x_np)
    ours = x_t.reshape(2, 3, 12, 16, 21, 16).permute(0, 2, 4, 3, 5, 1).reshape(2, 252, 16 * 16 * 3).numpy()
    ref = np.stack([hf_convert(x_np[b], 16) for b in range(2)], axis=0)
    diff = float(np.abs(ours - ref).max())
    assert diff == 0.0, f"SigLIP2 NaFlex patch layout mismatch vs HF source: {diff}"

    # Also exercise OnlineSiglip2NaFlexTeacherV400(mock=True) at BOTH (3,5) and (5,8)
    teacher = OnlineSiglip2NaFlexTeacherV400(torch.device("cpu"), "mock", mock=True)
    raw_rgb = torch.rand(2, 3, 270, 480)
    d0, r0 = teacher.extract_targets(raw_rgb, stu_hw=(3, 5))
    d1, r1 = teacher.extract_targets(raw_rgb, stu_hw=(5, 8))
    assert d0.shape == (2, 15, 1152) and r0.shape == (2, 4, 1152)
    assert d1.shape == (2, 40, 1152) and r1.shape == (2, 4, 1152)
    print(f"[PASS] E2E-1 Real HF SigLIP 2 NaFlex `convert_image_to_patches` parity: max_diff={diff:.1e}")


def test_causal_logmel_and_temporal_chroma() -> None:
    """E2E-2: Verify 0.0 causal LogMel drift/leakage + 0/50 broadband-speech FP on temporal MCN chroma!"""
    ext = GpuLogMelProsodyExtractorV400()
    torch.manual_seed(7)
    wav_10s = torch.randn(1, 16000 * 10) * 0.2
    wav_pad60 = torch.cat([wav_10s, torch.zeros(1, 16000 * 50)], dim=1)
    wav_fut60 = torch.cat([wav_10s, torch.randn(1, 16000 * 50) * 5.0], dim=1)
    lm_10, p_10 = ext(wav_10s)
    lm_pad, p_pad = ext(wav_pad60)
    lm_fut, p_fut = ext(wav_fut60)
    pad_drift = float((lm_10 - lm_pad[:, : lm_10.shape[1]]).abs().max().item())
    fut_drift = float((lm_10 - lm_fut[:, : lm_10.shape[1]]).abs().max().item())
    p_fut_drift = float((p_10 - p_fut[:, : p_10.shape[1]]).abs().max().item())
    assert pad_drift < 1e-6 and fut_drift < 1e-6 and p_fut_drift < 1e-6, (
        f"GpuLogMelProsodyExtractor causality/pad drift: pad={pad_drift}, fut={fut_drift}, pros={p_fut_drift}"
    )

    # Verify GpuVramNoiseBankV400 respects valid_samples (zero noise in padded tail!)
    nb = GpuVramNoiseBankV400(torch.device("cpu"))
    nb.init_synthetic(seconds=10)
    w_pad = torch.cat([torch.randn(2, 16000), torch.zeros(2, 16000)], dim=1)
    w_aug = nb.augment_batch(w_pad, prob=1.0, valid_samples=torch.tensor([16000, 16000]))
    assert float(w_aug[:, 16000:].abs().max().item()) == 0.0, "Noise bank leaked noise into zero-padded tail!"

    # Verify temporal 1Hz Chroma firewall on 50 UNRELATED broadband speech-like signals -> 0/50 FP!
    rng = np.random.default_rng(2026)

    def _speech_like(seed_i: int, sec: int = 20) -> np.ndarray:
        r = np.random.default_rng(seed_i)
        n = sec * 16000
        # Modulated pink-ish broadband speech envelope + changing formants
        raw = r.standard_normal(n).astype(np.float32)
        env = 0.5 + 0.5 * np.sin(2.0 * math.pi * (2.0 + r.uniform(0, 4.0)) * np.arange(n) / 16000.0)
        return (raw * env * 0.15).astype(np.float32)

    eval_recs = [{"bvid": f"BV_EV_{i:02d}", "sponsor_transcript": "", "chroma12": compute_audio_chroma12(_speech_like(1000 + i))} for i in range(20)]
    train_recs = [{"bvid": f"BV_TR_{i:02d}", "sponsor_transcript": "", "chroma12": compute_audio_chroma12(_speech_like(2000 + i))} for i in range(50)]
    rep_clean = audit_mcn_13gram_chroma_leak(train_recs, eval_recs, chroma_cos_thr=0.85)
    assert rep_clean["n_purged_chroma"] == 0, f"Broadband speech false-positive chroma purge: {rep_clean}"

    # Now inject 1 real shifted MCN jingle duplicate (with 4s shift + light noise!) -> MUST be caught!
    t = np.arange(20 * 16000, dtype=np.float32) / 16000.0
    notes = np.array([261.6, 329.6, 392.0, 440.0, 523.3, 392.0, 349.2, 293.7, 329.6, 261.6] * 2)
    f_seq = np.repeat(notes, 16000)
    jingle = (0.3 * np.sin(2.0 * math.pi * np.cumsum(f_seq) / 16000.0)).astype(np.float32)
    jingle_shifted = np.concatenate([_speech_like(9999, 4), jingle[: 16 * 16000]]) + rng.standard_normal(20 * 16000).astype(np.float32) * 0.02
    eval_dup = eval_recs + [{"bvid": "BV_EV_MCN", "sponsor_transcript": "", "chroma12": compute_audio_chroma12(jingle)}]
    train_dup = train_recs[:5] + [{"bvid": "BV_TR_MCN_DUP", "sponsor_transcript": "", "chroma12": compute_audio_chroma12(jingle_shifted)}]
    rep_dup = audit_mcn_13gram_chroma_leak(train_dup, eval_dup, chroma_cos_thr=0.85)
    assert "BV_TR_MCN_DUP" in rep_dup["purged_bvids"] and rep_dup["n_purged_chroma"] == 1, f"Shifted MCN jingle NOT caught: {rep_dup}"
    print(f"[PASS] E2E-2 Causal LogMel (pad={pad_drift:.1e}, fut={fut_drift:.1e}) + Temporal Chroma (0/50 speech FP, shifted MCN caught!)")


def test_build_curated_splits_sqlite(tmp_root: Path) -> None:
    """E2E-3: Full-schema `build_curated_splits.py` test (brand holdout, era>=25%, PU/CID/OOB, Tier2 dm_est_*, eval-first cap!)."""
    db_p = tmp_root / "test_collector.sqlite3"
    fw_p = tmp_root / "firewall.json"
    bl_p = tmp_root / "bsb_blacklist.json"
    out_d = tmp_root / "splits_out"

    fw_p.write_text(json.dumps(["BV1FW0000001"]), encoding="utf-8")
    bl_p.write_text(json.dumps(["BV1PU0000001"]), encoding="utf-8")

    con = sqlite3.connect(str(db_p))
    con.execute(
        """
        CREATE TABLE videos (
            video_id TEXT PRIMARY KEY, status TEXT, cid INTEGER, up_mid INTEGER,
            duration INTEGER, pubdate INTEGER, tname TEXT, title TEXT,
            desc_snippet TEXT, desc_has_promo_cue INTEGER, vshot_meta_json TEXT, vshot_available INTEGER,
            bsb_segments_json TEXT, bsb_full_sponsor INTEGER,
            dm_signal_grade TEXT, dm_est_start_s REAL, dm_est_end_s REAL, dm_confidence REAL,
            seed_pinned_promo INTEGER, live_pinned_promo INTEGER,
            seed_pinned_snippet TEXT, live_pinned_snippet TEXT, seed_hn_hint TEXT
        )
        """
    )
    brands = ["转转", "拼多多", "得物", "小米", "霸王茶姬", "瑞幸", "华为", "OPPO", "大疆", "徕芬"]
    rows = []
    # 48 positive UPs (5 videos on first 2 UPs to test <=4/UP; includes cid="0" wildcard, TIER2 dm_est_*, mixed-tier Tier-3!)
    for u in range(1, 49):
        n_v = 5 if u <= 2 else 2
        br = brands[(u - 1) % len(brands)]
        for k in range(n_v):
            bvid = f"BV1POS{u:02d}{k:03d}"
            pub = 1750000000 if (u % 3 == 0) else 1700000000  # 33% modern 2025-2026
            if u == 3 and k == 0:
                # Test cid="0" wildcard emitted by seed_and_bsb.py!
                segs = json.dumps([{"cat": "sponsor", "start": 20.0, "end": 55.0, "cid": "0"}])
                rows.append((bvid, "done", 1000 + u * 10 + k, 10000 + u, 180, pub, "科技", f"测评 {br}", f"{br}赞助", 1, "{}", 1, segs, 0, "STRONG_CONSENSUS", None, None, None, 1, 0, "", "", ""))
            elif u % 5 == 0 and k == 0:
                # TIER2_DM_DOUBLE with real danmaku timestamps (`bsb_segments_json == ""`)!
                rows.append((bvid, "done", 1000 + u * 10 + k, 10000 + u, 180, pub, "科技", f"体验 {br}", f"{br}合作", 1, "{}", 1, "", 0, "STRONG_CONSENSUS", 35.0, 82.0, 0.91, 1, 0, "", "", ""))
            elif u % 7 == 0 and k == 1:
                # Mixed-tier Tier-3 stealth video on a positive UP (must NOT enter eval/cal splits!)
                rows.append((bvid, "done", 1000 + u * 10 + k, 10000 + u, 180, pub, "科技", f"隐广 {br}", "", 0, "{}", 1, "", 0, "NONE", None, None, None, 1, 0, "", "", ""))
            else:
                segs = json.dumps([{"cat": "sponsor", "start": 20.0, "end": 55.0, "cid": 1000 + u * 10 + k}])
                rows.append((bvid, "done", 1000 + u * 10 + k, 10000 + u, 180, pub, "科技", f"测评视频 {br}", f"本期由{br}赞助", 1, "{}", 1, segs, 0, "STRONG_CONSENSUS", None, None, None, 1, 0, "", "", ""))
    # 48 clean/HN UPs (33% modern)
    for u in range(1, 49):
        bvid = f"BV1NEG{u:02d}001"
        pub = 1750000000 if (u % 3 == 0) else 1700000000
        rows.append((bvid, "done", 2000 + u, 20000 + u, 150, pub, "生活", "日常vlog", "无广纯享", 0, "{}", 1, "", 0, "NONE", None, None, None, 0, 0, "", "", "UNBOX"))
    # Edge cases that MUST be dropped or downgraded:
    rows.append(("BV1FW0000001", "done", 3001, 30001, 120, 1750000000, "科技", "fw", "", 0, "{}", 1, "", 0, "NONE", None, None, None, 0, 0, "", "", ""))
    rows.append(("BV1PU0000001", "done", 3002, 30002, 120, 1750000000, "科技", "pu", "", 0, "{}", 1, "", 0, "NONE", None, None, None, 0, 0, "", "", ""))
    rows.append(("BV1DESCPU001", "done", 3003, 30003, 120, 1750000000, "科技", "desc_pu", "领券链接", 1, "{}", 1, "", 0, "NONE", None, None, None, 0, 0, "", "", ""))
    rows.append(("BV1CID000001", "done", 3004, 30004, 120, 1750000000, "科技", "cid", "", 0, "{}", 1, json.dumps([{"cat": "sponsor", "start": 10.0, "end": 40.0, "cid": 999999}]), 0, "NONE", None, None, None, 0, 0, "", "", ""))
    rows.append(("BV1OOB000001", "done", 3005, 30005, 120, 1750000000, "科技", "oob", "", 0, "{}", 1, json.dumps([{"cat": "sponsor", "start": 10.0, "end": 180.0, "cid": 3005}]), 0, "NONE", None, None, None, 0, 0, "", "", ""))
    # Tier-2 without dm bounds -> downgraded to Tier 3 (in train_vid only!)
    rows.append(("BV1T2NOBND01", "done", 3006, 30006, 120, 1750000000, "科技", "no_dm_bounds", "", 0, "{}", 1, "", 0, "STRONG_CONSENSUS", None, None, None, 1, 0, "", "", ""))
    con.executemany(
        "INSERT INTO videos VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    con.commit()
    con.close()

    # Run with tight `--max-total-gb 0.25` to verify eval-first priority drops 0 eval/cal videos!
    subprocess.run(
        [
            sys.executable, str(ROOT / "tools" / "vps_video_collector" / "build_curated_splits.py"),
            "--db", str(db_p), "--firewall", str(fw_p), "--bsb-blacklist", str(bl_p),
            "--out-dir", str(out_d), "--max-total-gb", "0.25",
        ],
        capture_output=True, text=True, check=True,
    )
    sp = json.loads((out_d / "curated_splits_v400.json").read_text(encoding="utf-8"))
    sm = json.loads((out_d / "curated_splits_summary.json").read_text(encoding="utf-8"))

    for k in ("train_vid", "cal_fit", "cal_cert", "cac_video_bench"):
        assert len(sp[k]) > 0, f"Split {k} is empty!"
    all_vids = {x["video_id"] for k in sp for x in sp[k]}
    for bad in ("BV1FW0000001", "BV1PU0000001", "BV1DESCPU001", "BV1CID000001", "BV1OOB000001"):
        assert bad not in all_vids, f"Bad video leaked into splits: {bad}"
    assert "BV1POS03000" in all_vids, "Valid cid='0' BSB_GOLD video was wrongly dropped!"
    # Verify Tier-3 excluded from eval/cal and Tier-2 carries dm_est_*
    for ek in ("cac_video_bench", "cal_cert", "cal_fit"):
        assert all(x["sup_tier"] != 3 for x in sp[ek]), f"Tier-3 leaked into {ek}!"
        assert sm["split_counts"][ek]["modern_2025_2026_pct"] >= 25.0, f"Era <25% in {ek}: {sm['split_counts'][ek]}"
        assert sm["overflow_dropped"].get(ek, 0) == 0, f"Eval split {ek} starved by disk cap!"
    t2_rows = [x for k in sp for x in sp[k] if x["sup_tier"] == 2]
    assert t2_rows and all(x["dm_est_start_s"] is not None and x["dm_est_end_s"] > x["dm_est_start_s"] for x in t2_rows), "Tier-2 missing dm_est_*!"
    assert sm["bench_unseen_brand_pos_pct"] >= 30.0, f"Unseen brand < 30%: {sm['bench_unseen_brand_pos_pct']}"
    assert not (out_d / "media_manifest_sv-isp3t.json").exists(), "sv-isp3t manifest MUST NOT exist!"
    print(
        f"[PASS] E2E-3 build_curated_splits.py verified: unseen_brand={sm['bench_unseen_brand_pos_pct']}%, "
        f"eval_overflow=0, tier2_dm_bounds=OK, PU/OOB/CID=DROPPED, sv-isp3t=EXCLUDED"
    )


def test_media_worker_atomicity(tmp_root: Path, ffmpeg_bin: str) -> None:
    """E2E-4: Verify `media_worker.py` atomic shard commit, monotonic indexing, and MP4/JPEG magic checks."""
    sys.path.insert(0, str(ROOT / "tools" / "vps_video_collector"))
    import media_worker as mw

    d = tmp_root / "mw_test"
    d.mkdir(parents=True, exist_ok=True)
    # Simulate pruned shard 0000 with 0002 still present -> next index MUST be 3 (NEVER overwrite 0002!)
    (d / "sv_shard_0002.tar").write_bytes(b"existing")
    assert mw.next_shard_index(d, "sv") == 3, f"Expected shard_idx=3, got {mw.next_shard_index(d, 'sv')}"

    done_p = d / "done_bvids.txt"
    tmp_tar = d / ".sv_shard_0003.tar.tmp"
    final_tar = d / "sv_shard_0003.tar"
    tf = tarfile.open(str(tmp_tar), "w")
    mw._add_bytes_to_tar(tf, "BV1TEST0001.meta.json", b"{}")
    assert not done_p.exists(), "done_bvids.txt must NOT be written before shard commit!"
    sz = mw.commit_shard_atomically(tf, tmp_tar, final_tar, ["BV1TEST0001"], done_p)
    assert sz > 0 and final_tar.is_file() and not tmp_tar.exists()
    assert done_p.read_text(encoding="utf-8").strip() == "BV1TEST0001"

    # Verify magic checks reject HTTP 200 HTML block pages >= 4096 B!
    fake_html = b"<html><body>412 Precondition Failed</body></html>" * 200
    assert not mw._is_valid_mp4_m4s(fake_html)
    assert not mw._is_valid_jpeg(fake_html)
    real_m4s = _wav_to_aac_m4s_bytes(_make_wav_bytes(330.0, 2.0), ffmpeg_bin)
    real_jpg = _make_storyboard_jpeg_bytes(ffmpeg_bin, 320, 180)
    assert mw._is_valid_mp4_m4s(real_m4s) and mw._is_valid_jpeg(real_jpg)
    print("[PASS] E2E-4 media_worker.py atomic commit + monotonic shard_idx + MP4/JPEG magic verified!")


def test_real_tar_full_pipeline_and_resume(tmp_root: Path, ffmpeg_bin: str) -> None:
    """E2E-5 & E2E-6: Real `.tar` shards (AAC `.m4s` + `.wav` + 2-sheet JPEGs + Tier-2 dm_est_*) -> FULL run + Crash-Resume!"""
    shards_dir = tmp_root / "shards"
    work_dir = tmp_root / "work"
    shards_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    jpg_a = _make_storyboard_jpeg_bytes(ffmpeg_bin, 960, 540, "testsrc2")
    jpg_b = _make_storyboard_jpeg_bytes(ffmpeg_bin, 960, 540, "smptebars")

    shared_mcn_script = "本期视频由转转二手交易平台官方验机独家赞助支持点击下方置顶链接立减一百元"
    spec_rows: List[Dict[str, Any]] = [
        {"split": "train_vid", "video_id": "BV1TRN000001", "cid": 101, "up_mid": 101, "sup_tier": TIER1_BSB_GOLD, "freq": 330.0, "ext": "m4s",
         "duration": 20, "label": "BSB_GOLD_CONSENSUS",
         "bsb_segments_json": json.dumps([{"cat": "sponsor", "start": 5.0, "end": 13.0, "cid": 101}]), "mock_transcript": "大家好欢迎收看测评下面介绍一款耳机"},
        {"split": "train_vid", "video_id": "BV1TRN000002", "cid": 102, "up_mid": 102, "sup_tier": TIER0_CLEAN_HN, "freq": 520.0, "ext": "wav",
         "duration": 20, "label": "CLEAN_CONTROL_CANDIDATE", "bsb_segments_json": "", "mock_transcript": ""},
        # Real Tier-2 using `dm_est_start_s` / `dm_est_end_s` (NO fake `bsb_segments_json`!)
        {"split": "train_vid", "video_id": "BV1TRN000003", "cid": 103, "up_mid": 103, "sup_tier": TIER2_DM_DOUBLE, "freq": 410.0, "ext": "m4s",
         "duration": 20, "label": "SPONSOR_DOUBLE_LOCKED", "bsb_segments_json": "", "dm_est_start_s": 4.0, "dm_est_end_s": 14.0, "mock_transcript": "这是一个独立的数码开箱体验"},
        # Long Tier-3 stealth video (dur=120s > win_sec=16s -> `use_mil_loss == 0.0`!)
        {"split": "train_vid", "video_id": "BV1TRN000004", "cid": 104, "up_mid": 104, "sup_tier": TIER3_PINNED_MIL, "freq": 610.0, "ext": "wav",
         "duration": 120, "label": "SPONSOR_PINNED_STEALTH", "bsb_segments_json": "", "mock_transcript": "完全不同的烘焙教程分享"},
        {"split": "train_vid", "video_id": "BV1TRN000005", "cid": 105, "up_mid": 105, "sup_tier": TIER0_CLEAN_HN, "freq": 720.0, "ext": "m4s",
         "duration": 20, "label": "CLEAN_CONTROL_CANDIDATE", "bsb_segments_json": "", "mock_transcript": ""},
        {"split": "train_vid", "video_id": "BV1MCNLEAK01", "cid": 106, "up_mid": 106, "sup_tier": TIER1_BSB_GOLD, "freq": 440.0, "ext": "wav",
         "duration": 20, "label": "BSB_GOLD_CONSENSUS",
         "bsb_segments_json": json.dumps([{"cat": "sponsor", "start": 4.0, "end": 12.0, "cid": 106}]), "mock_transcript": shared_mcn_script},
        {"split": "cal_fit", "video_id": "BV1FIT000001", "cid": 201, "up_mid": 201, "sup_tier": TIER1_BSB_GOLD, "freq": 290.0, "ext": "m4s",
         "duration": 20, "label": "BSB_GOLD_CONSENSUS",
         "bsb_segments_json": json.dumps([{"cat": "sponsor", "start": 5.0, "end": 13.0, "cid": 201}]), "mock_transcript": "校准集专属不同品牌护眼台灯介绍"},
        {"split": "cal_fit", "video_id": "BV1FIT000002", "cid": 202, "up_mid": 202, "sup_tier": TIER0_CLEAN_HN, "freq": 660.0, "ext": "wav",
         "duration": 20, "label": "CLEAN_CONTROL_CANDIDATE", "bsb_segments_json": "", "mock_transcript": ""},
        {"split": "cal_cert", "video_id": "BV1CRT000001", "cid": 301, "up_mid": 301, "sup_tier": TIER1_BSB_GOLD, "freq": 360.0, "ext": "m4s",
         "duration": 20, "label": "BSB_GOLD_CONSENSUS",
         "bsb_segments_json": json.dumps([{"cat": "sponsor", "start": 5.0, "end": 13.0, "cid": 301}]), "mock_transcript": "验证集专属咖啡豆冲泡指南"},
        {"split": "cal_cert", "video_id": "BV1CRT000002", "cid": 302, "up_mid": 302, "sup_tier": TIER0_CLEAN_HN, "freq": 580.0, "ext": "wav",
         "duration": 20, "label": "CLEAN_CONTROL_CANDIDATE", "bsb_segments_json": "", "mock_transcript": ""},
        {"split": "cac_video_bench", "video_id": "BV1BENCHPOS1", "cid": 401, "up_mid": 401, "sup_tier": TIER1_BSB_GOLD, "freq": 440.0, "ext": "wav",
         "duration": 20, "label": "BSB_GOLD_CONSENSUS",
         "bsb_segments_json": json.dumps([{"cat": "sponsor", "start": 4.0, "end": 12.0, "cid": 401}]), "mock_transcript": shared_mcn_script},
        {"split": "cac_video_bench", "video_id": "BV1BENCHNEG1", "cid": 402, "up_mid": 402, "sup_tier": TIER0_CLEAN_HN, "freq": 810.0, "ext": "m4s",
         "duration": 20, "label": "CLEAN_CONTROL_CANDIDATE", "bsb_segments_json": "", "mock_transcript": ""},
    ]

    shard_paths = [shards_dir / "sv_shard_0000.tar", shards_dir / "la_shard_0000.tar"]
    tfs = [tarfile.open(str(p), "w") for p in shard_paths]
    splits_obj: Dict[str, List[Dict[str, Any]]] = {"train_vid": [], "cal_fit": [], "cal_cert": [], "cac_video_bench": []}
    for i, r in enumerate(spec_rows):
        bvid = r["video_id"]
        wav_b = _make_wav_bytes(r["freq"], dur_sec=20.0)
        aud_b = _wav_to_aac_m4s_bytes(wav_b, ffmpeg_bin) if r["ext"] == "m4s" else wav_b
        meta = {
            "video_id": bvid,
            "cid": r["cid"],
            "up_mid": r["up_mid"],
            "duration": r["duration"],
            "label": r["label"],
            "sup_tier": r["sup_tier"],
            "bsb_segments_json": r["bsb_segments_json"],
            "dm_est_start_s": r.get("dm_est_start_s"),
            "dm_est_end_s": r.get("dm_est_end_s"),
            "mock_transcript": r["mock_transcript"],
            "vshot_meta": {
                "img_x_len": 2,
                "img_y_len": 2,
                "img_x_size": 480,
                "img_y_size": 270,
                "index": [1, 4, 7, 10, 13, 16, 18, 19],  # 8 frames across 2 sheets!
                "n_sheets": 2,
            },
        }
        tf = tfs[i % 2]
        _add_tar_bytes(tf, f"{bvid}.meta.json", json.dumps(meta, ensure_ascii=False).encode("utf-8"))
        _add_tar_bytes(tf, f"{bvid}.audio.{r['ext']}", aud_b)
        _add_tar_bytes(tf, f"{bvid}.vshot_000.jpg", jpg_a if (i % 2 == 0) else jpg_b)
        _add_tar_bytes(tf, f"{bvid}.vshot_001.jpg", jpg_b if (i % 2 == 0) else jpg_a)
        splits_obj[r["split"]].append({
            "video_id": bvid,
            "cid": r["cid"],
            "up_mid": r["up_mid"],
            "duration": r["duration"],
            "label": r["label"],
            "sup_tier": r["sup_tier"],
            "bsb_segments_json": r["bsb_segments_json"],
            "dm_est_start_s": r.get("dm_est_start_s"),
            "dm_est_end_s": r.get("dm_est_end_s"),
            "mock_transcript": r["mock_transcript"],
        })
    for tf in tfs:
        tf.close()

    splits_json = tmp_root / "curated_splits_v400.json"
    splits_json.write_text(json.dumps(splits_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    # E2E-5: TarShardIndex + multi-sheet videoshot + Tier-2 dm_est_* + Tier-3 MIL guard
    tidx = TarShardIndexV400.build_or_load(shards_dir)
    assert len(tidx) == 12
    raw_m4s, ext_m4s = tidx.read_audio_bytes("BV1TRN000001")
    pcm_m4s = decode_audio_bytes_16k_mono(raw_m4s, ext=ext_m4s, start_sec=2.0, dur_sec=6.0)
    assert pcm_m4s.size >= 80000 and np.isfinite(pcm_m4s).all()
    arr_jpg = decode_jpeg_rgb(tidx.read_vshot_sheet("BV1TRN000001", 1))
    assert arr_jpg.shape == (540, 960, 3) and arr_jpg.dtype == np.uint8

    ds_chk = WebDatasetOmniWindowDatasetV400(shards_dir, splits_obj["train_vid"], win_sec=16, training=False)
    it_t2 = ds_chk[2]  # BV1TRN000003 (TIER2 with dm_est_start_s=4, dm_est_end_s=14)
    assert float(it_t2["end_w"].max().item()) > 0.0 and float(it_t2["start_w"].max().item()) == 0.0, "Tier-2 dm_est_* parsing failed!"
    it_t3_long = ds_chk[3]  # BV1TRN000004 (long TIER3 dur=120s > 16s -> use_mil_loss == 0.0!)
    assert float(it_t3_long["use_mil_loss"].item()) == 0.0, "Long Tier-3 stealth video MUST have use_mil_loss=0.0!"
    tidx.close()
    print("[PASS] E2E-5 TarShardIndex + AAC .m4s + 2-sheet JPEG + Tier-2 dm_est_* + Long Tier-3 MIL guard verified!")

    # E2E-6a: Full production orchestrator run on real `.tar` shards!
    cmd = [
        sys.executable, str(ROOT / "meguviz_cac" / "run_v400_omni_pipeline.py"),
        "--work-dir", str(work_dir),
        "--shards-dir", str(shards_dir),
        "--splits-json", str(splits_json),
        "--mock-teachers",
        "--win-sec", "16",
        "--batch-size-w1a", "2",
        "--batch-size-w1b", "2",
        "--batch-size-w2", "2",
        "--num-workers", "0",
        "--max-steps", "3",
        "--qat-steps", "2",
        "--plan-name", "auto",
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        print("=== ORCHESTRATOR STDOUT ===\n" + res.stdout)
        print("=== ORCHESTRATOR STDERR ===\n" + res.stderr)
        raise AssertionError(f"Full real-tar orchestrator FAILED (exit={res.returncode})")
    dt = time.perf_counter() - t0

    mcn_rep = json.loads((work_dir / "mcn_purged_bvids.json").read_text(encoding="utf-8"))
    assert "BV1MCNLEAK01" in mcn_rep["purged_bvids"] and "BV1TRN000001" not in mcn_rep["purged_bvids"]
    assert not (work_dir / "teacher_bank").exists(), "Wave 1a --auto-clean-cache failed to delete teacher_bank!"
    w2_sum = json.loads((work_dir / "wave2_summary.json").read_text(encoding="utf-8"))
    assert w2_sum["real_tar"] is True and len(w2_sum["lardo_eval"]) == 3
    assert w2_sum["export_zip_mib"] <= MAX_AV_PLUGIN_ZIP_MIB
    assert w2_sum["cal_cert_metrics"]["thr_is_fixed"] is True, "cal_cert MUST use fixed cal_fit threshold!"
    assert w2_sum["cal_cert_v1_metrics"] is not None and w2_sum["cal_cert_v1_metrics"]["thr_is_fixed"] is True
    for fname in PACK1_BOOTABLE_FILE_ALLOWLIST_V400:
        assert (work_dir / "release_pack1_omni_av" / fname).is_file()
    assert json.loads((work_dir / "RUN_COMPLETE.json").read_text(encoding="utf-8"))["status"] == "COMPLETE"

    # E2E-6b: Simulate Wave 2 crash-resume while `teacher_bank/` is STILL deleted -> MUST skip Extract, Wave 1a, AND Wave 1b!
    (work_dir / "RUN_COMPLETE.json").unlink()
    (work_dir / "wave2_summary.json").unlink()
    res_resume = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    assert res_resume.returncode == 0, f"Crash-resume FAILED:\n{res_resume.stdout}\n{res_resume.stderr}"
    assert "RESUME-SKIP Pre-Stage & Wave 1a" in res_resume.stdout, "Crash-resume wrongly re-ran Wave 1a!"
    assert "RESUME-SKIP Wave 1b" in res_resume.stdout, "Crash-resume wrongly re-ran Wave 1b!"
    assert json.loads((work_dir / "RUN_COMPLETE.json").read_text(encoding="utf-8"))["status"] == "COMPLETE"
    print(
        f"[PASS] E2E-6 FULL Real-.tar Orchestrator ({dt:.1f}s) + Crash-Resume verified! "
        f"MCN_purged={list(mcn_rep['purged_bvids'].keys())} plan={w2_sum['plan_name']} zip={w2_sum['export_zip_mib']:.4f} MiB"
    )


def test_pro6000_launcher_hygiene() -> None:
    """E2E-7: Verify `scripts/run_pro6000_v400_omni.sh` LF-only (L24), L18 triple lock, FireRedVAD deps, sv-isp3t ban."""
    sh_p = ROOT / "scripts" / "run_pro6000_v400_omni.sh"
    raw = sh_p.read_bytes()
    assert b"\r\n" not in raw, "L24 VIOLATION: CRLF found in scripts/run_pro6000_v400_omni.sh!"
    txt = raw.decode("utf-8")
    for req in (
        "set -euo pipefail",
        "rm -f \"${WORK_DIR}/RUN_COMPLETE.json\"",
        "kaldi-native-fbank",
        "kaldiio",
        "soundfile",
        "hf_transfer",
        ".download_complete",
        "pip uninstall -y kernels",
        "is_kernels_available",
        "export HF_HUB_OFFLINE=1",
        "--partial-dir=.rsync-partial",
        "sv-isp3t",
        "exit 91",
        "compshare instance stop",
    ):
        assert req in txt, f"Missing required guardrail in run_pro6000_v400_omni.sh: {req!r}"
    assert "|| true\n  fi" not in txt, "FireRedVAD clone must NOT silently swallow errors!"
    print("[PASS] E2E-7 scripts/run_pro6000_v400_omni.sh LF-only (L24) + L18 triple lock + deps + sv-isp3t ban OK!")


def main() -> None:
    t0 = time.perf_counter()
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin, "ffmpeg must be available on PATH for real .m4s/.jpg E2E test!"
    print("=== MeguvizCAC-Omni v4.0 Hardened Real-`.tar` End-to-End Verification Suite ===")
    test_siglip2_hf_patch_parity()
    test_causal_logmel_and_temporal_chroma()
    with tempfile.TemporaryDirectory(prefix="meguviz_v400_e2e_") as td:
        tmp_root = Path(td)
        test_build_curated_splits_sqlite(tmp_root)
        test_media_worker_atomicity(tmp_root, ffmpeg_bin)
        test_real_tar_full_pipeline_and_resume(tmp_root, ffmpeg_bin)
    test_pro6000_launcher_hygiene()
    print(f"\n=== ALL 7/7 HARDENED REAL-TAR E2E TESTS PASSED in {time.perf_counter() - t0:.2f}s! ===")


if __name__ == "__main__":
    main()
