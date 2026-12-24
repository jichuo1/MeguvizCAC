"""MeguvizCAC-Omni v4.0.2 Preload Context-Aware Cut-Point Engine (`PCCE v4.0.2`).

Pure-NumPy, zero-PyTorch module designed for 1:1 float64 parity with the Browser Extension JS Worker:
  1. Right-edge-trimmed multi-window weighted consensus (prevents right-edge lookahead vote poisoning!).
  2. Exact O(T) 2-state Semi-Markov Viterbi-DP combining `(promo, core, start, end, dt_end)` with `min_dur >= 8s`
     and `gap_merge <= 4s` (fixes v4.0.1 `Event-F1@0.5 = 0.0` segment shattering!).
  3. Event-Level UP-deduped Clopper-Pearson EVT (`L25 / L27`) anchored on `core_logit` (immune to 1s glitches!).
  4. Zero-Double-Backtrack Discrete Asymmetric Bayes-Risk Cut-Point refinement strictly inside neural probability
     support (`rho = 10 / 5 / 1.65` 3-tier UX slider), verified via 5-fold UP-disjoint CV on `cal_fit` ONLY
     with hard anti-theft veto gates on both Hard-Cut & Soft-Segue strata (`Q11` safe fallback!).
  5. Sub-second host acoustic micro-snapping using corrected 3-ch sigmoid `vad_probs`
     (`p_non_vocal = 1 - max(p_speech, p_singing)`) + 100Hz relative dB + jump-cut "去气口" micro-notch.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class CutPointDecoderCfg:
    model_is_bidir: bool = True
    r_left: float = 6.0
    r_right: float = 12.0
    trim_right_non_eof_s: int = 12   # Drop rightmost 12s of non-EOF 60s windows (lacks +12s Fusion lookahead!)
    trim_left_non_bof_s: int = 4     # Drop leftmost 4s of non-BOF windows
    w_core: float = 0.35             # Emission mix: (1 - w_core) * promo + w_core * core
    b_emit: float = 2.0              # Viterbi sponsor emission bias (tuned on cal_fit CV!)
    c_open: float = 4.0              # 0 -> 1 transition open cost
    c_close: float = 3.0             # 1 -> 0 transition close cost
    alpha_s: float = 0.0             # Q11 CV-gated start_logit entry bonus (0.0 fallback!)
    alpha_e: float = 0.0             # Q11 CV-gated end_logit exit bonus (0.0 fallback!)
    min_dur_s: int = 8               # 0/4495 Tier-1 BSB segments < 8s!
    gap_merge_s: int = 4             # Bridge tiny <=4s dips inside long ads
    theta_floor: float = 0.5         # Zero-Double-Backtrack support floor for neural cut refinement
    theta_core: float = 2.5          # Contiguous core sub-interval anchor threshold
    theta_auto: float = 3.5          # Event-level CP UCB threshold on S_seg (<= 2-5% full-vid UP-FPR)
    theta_cons: float = 4.5          # Conservative 2.5% UCB threshold
    theta_prompt: float = 2.5        # Lower Pack-0 / prompt-chip threshold
    theta_exit: float = 1.0          # Progressive `ARMED_NO_END` resume threshold
    snap_radius_s: int = 2           # Bounded +-2s neural start/end alignment inside probability support
    use_dt_end: bool = True          # Apply sub-second `dt_end_t` on resume point
    # Stage 3 host acoustic micro-snap defaults
    dip_db: float = -12.0
    pause_vad_thr: float = 0.65      # p_non_vocal = 1 - max(p_speech, p_singing)
    min_pause_ms: int = 120
    tau_micro: float = 1.8

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CutPointDecoderCfg":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def style_params(kappa: float = 0.33) -> Tuple[float, float, float]:
    """Single monotonic UX slider `kappa in [0, 1]` -> `(rho, snap_left_s, snap_right_s)`.

    Presets:
      - `kappa = 0.00` (保守不误切): `rho = 10.0`, `q_st = 0.909`, `snap = [-0.25s, +0.60s]`
      - `kappa = 0.33` (智能转折点): `rho =  5.0`, `q_st = 0.833`, `snap = [-0.50s, +0.40s]`
      - `kappa = 0.85` (激进早切):   `rho = 1.65`, `q_st = 0.623`, `snap = [-0.80s, +0.25s]`
    """
    k = float(np.clip(kappa, 0.0, 1.0))
    rho = 10.0 * (0.12 ** k)
    snap_l = 0.25 + 0.65 * k
    snap_r = max(0.20, 0.60 - 0.40 * k)
    return float(rho), float(snap_l), float(snap_r)


def _sig_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _binom_cdf_le(n: int, p: float, k: int) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    q = 1.0 - p
    acc = 0.0
    for i in range(k + 1):
        acc += math.comb(n, i) * (p ** i) * (q ** (n - i))
    return float(min(1.0, max(0.0, acc)))


def clopper_pearson_event_thr(
    neg_up_scores: Sequence[float],
    target_fpr: float = 0.05,
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """Exact Clopper-Pearson order-statistic threshold (`L25 / L27`) on UP-deduped event scores."""
    vals = sorted((float(x) for x in neg_up_scores if math.isfinite(float(x))), reverse=True)
    n = len(vals)
    if n == 0:
        return {"thr": 3.5, "n": 0, "k_exceed": 0, "q_eff": 1.0 - target_fpr, "conf_true_le_target": 0.0}
    k_max = 0
    for k in range(n):
        if _binom_cdf_le(n, target_fpr, k) <= (1.0 - confidence):
            k_max = k
        else:
            break
    if k_max == 0:
        thr = float(vals[0]) + 1e-3
    elif k_max < n:
        thr = 0.5 * (float(vals[k_max - 1]) + float(vals[k_max]))
    else:
        thr = float(vals[-1])
    # Never let empty-event floor (-20.0) drag threshold below sane minimum 0.5
    thr = max(0.5, float(thr))
    return {
        "thr": round(thr, 4),
        "n": n,
        "k_exceed": int(k_max),
        "q_eff": round(1.0 - float(k_max) / float(n), 5),
        "conf_true_le_target": round(1.0 - _binom_cdf_le(n, target_fpr, k_max), 5),
    }


def merge_window_consensus(
    windows: Sequence[Dict[str, Any]],
    total_sec: int,
    cfg: CutPointDecoderCfg,
) -> Dict[str, np.ndarray]:
    """Right-edge-trimmed weighted trimmed-mean/median consensus across overlapping 60s windows.

    Each item in `windows` has: `ws` (float start sec), `lp`, `lc`, `ls`, `le`, `dt_e`, `m1` (each `[60]`),
    and optional `is_eof` (bool: True for final window touching video end!).
    """
    T = max(1, int(total_sec))
    bk_p: List[List[Tuple[float, float]]] = [[] for _ in range(T)]
    bk_c: List[List[Tuple[float, float]]] = [[] for _ in range(T)]
    bk_s: List[List[Tuple[float, float]]] = [[] for _ in range(T)]
    bk_e: List[List[Tuple[float, float]]] = [[] for _ in range(T)]
    bk_d: List[List[Tuple[float, float]]] = [[] for _ in range(T)]
    valid = np.zeros((T,), dtype=bool)

    n_wins = len(windows)
    for wi, w in enumerate(windows):
        ws_i = int(round(float(w["ws"])))
        lp = np.asarray(w["lp"], dtype=np.float64)
        lc = np.asarray(w.get("lc", lp), dtype=np.float64)
        ls = np.asarray(w["ls"], dtype=np.float64)
        le = np.asarray(w["le"], dtype=np.float64)
        dt_e = np.asarray(w.get("dt_e", np.zeros_like(lp)), dtype=np.float64)
        m1 = np.asarray(w["m1"], dtype=np.float64)
        is_bof = ws_i <= 0
        is_eof = bool(w.get("is_eof", (wi == n_wins - 1) or (ws_i + len(lp) >= T)))

        # Hard right-edge trim on non-EOF windows when multi-window overlap exists (kills lookahead-blind votes!)
        lo_tau = 0 if (is_bof or n_wins == 1) else min(cfg.trim_left_non_bof_s, len(lp) // 4)
        hi_tau = len(lp) if (is_eof or n_wins == 1 or not cfg.model_is_bidir) else max(lo_tau + 1, len(lp) - cfg.trim_right_non_eof_s)

        for tau in range(lo_tau, hi_tau):
            t = ws_i + tau
            if 0 <= t < T and m1[tau] > 0.5:
                w_l = 1.0 if is_bof else min(1.0, (tau + 1.0) / max(1.0, cfg.r_left))
                w_r = 1.0 if (is_eof or not cfg.model_is_bidir) else min(1.0, (len(lp) - tau) / max(1.0, cfg.r_right))
                wt = float(max(0.25, min(w_l, w_r)))
                bk_p[t].append((float(lp[tau]), wt))
                bk_c[t].append((float(lc[tau]), wt))
                bk_s[t].append((float(ls[tau]), wt))
                bk_e[t].append((float(le[tau]), wt))
                bk_d[t].append((float(dt_e[tau]), wt))
                valid[t] = True

    def _agg(items: List[Tuple[float, float]], default: float) -> float:
        if not items:
            return default
        if len(items) == 1:
            return items[0][0]
        items_s = sorted(items, key=lambda z: z[0])
        if len(items_s) >= 3:
            # v4.0.4 P0-7: Exact 3+-vote weighted median (replaces dead len>=4 trimmed mean at stride=15s!)
            half_w = 0.5 * sum(w for _, w in items_s)
            acc = 0.0
            for v, w in items_s:
                acc += w
                if acc >= half_w:
                    return float(v)
            return float(items_s[-1][0])
        sw = sum(w for _, w in items_s)
        return float(sum(v * w for v, w in items_s) / max(sw, 1e-9))

    return {
        "lp": np.array([_agg(b, -20.0) for b in bk_p], dtype=np.float64),
        "lc": np.array([_agg(b, -20.0) for b in bk_c], dtype=np.float64),
        "ls": np.array([_agg(b, -20.0) for b in bk_s], dtype=np.float64),
        "le": np.array([_agg(b, -20.0) for b in bk_e], dtype=np.float64),
        "dt_e": np.array([_agg(b, 0.0) for b in bk_d], dtype=np.float64),
        "valid": valid,
    }


def decode_viterbi_events(
    lp: np.ndarray,
    lc: np.ndarray,
    ls: np.ndarray,
    le: np.ndarray,
    dt_e: Optional[np.ndarray],
    valid: np.ndarray,
    cfg: CutPointDecoderCfg,
    kappa: float = 0.33,
) -> List[Dict[str, Any]]:
    """Exact O(T) 2-state Viterbi-DP + Zero-Double-Backtrack neural Bayes-risk boundary alignment."""
    T = int(len(lp))
    if T == 0 or not bool(np.any(valid)):
        return []
    em_sig = (1.0 - cfg.w_core) * lp + cfg.w_core * lc
    ps = _sig_np(ls)
    pe = _sig_np(le)
    dte = np.zeros(T, dtype=np.float64) if dt_e is None else np.asarray(dt_e, dtype=np.float64)

    dp0 = np.full(T, -1e18, dtype=np.float64)
    dp1 = np.full(T, -1e18, dtype=np.float64)
    bk0 = np.zeros(T, dtype=np.int8)
    bk1 = np.zeros(T, dtype=np.int8)

    dp0[0] = 0.0
    if valid[0]:
        dp1[0] = (em_sig[0] - cfg.b_emit) - cfg.c_open + cfg.alpha_s * ps[0]
    for t in range(1, T):
        if not valid[t]:
            dp0[t], bk0[t] = dp0[t - 1], 0
            dp1[t], bk1[t] = -1e18, 0
            continue
        e1 = em_sig[t] - cfg.b_emit
        c00 = dp0[t - 1]
        c10 = dp1[t - 1] - cfg.c_close + cfg.alpha_e * pe[t]
        if c00 >= c10:
            dp0[t], bk0[t] = c00, 0
        else:
            dp0[t], bk0[t] = c10, 1
        c11 = dp1[t - 1] + e1
        c01 = dp0[t - 1] + e1 - cfg.c_open + cfg.alpha_s * ps[t]
        if c11 >= c01:
            dp1[t], bk1[t] = c11, 1
        else:
            dp1[t], bk1[t] = c01, 0

    state = np.zeros(T, dtype=np.int8)
    state[T - 1] = 1 if dp1[T - 1] > dp0[T - 1] else 0
    for t in range(T - 2, -1, -1):
        state[t] = bk1[t + 1] if state[t + 1] == 1 else bk0[t + 1]

    raw_segs: List[List[int]] = []
    t = 0
    while t < T:
        if state[t] == 1:
            t0 = t
            while t < T and state[t] == 1:
                t += 1
            raw_segs.append([t0, t])
        else:
            t += 1

    # Merge tiny <= gap_merge_s dips inside a sponsor segment
    merged: List[List[int]] = []
    for a, b in raw_segs:
        if merged and (a - merged[-1][1]) <= cfg.gap_merge_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    rho, _, _ = style_params(kappa)
    events: List[Dict[str, Any]] = []
    for a, b in merged:
        if (b - a) < cfg.min_dur_s:
            continue
        # Event-level core score `S_seg` = top-50% mean of `core_logit` (immune to 1s glitches AND segue sag!)
        c_vals = np.sort(lc[a:b])
        s_seg_core = float(np.mean(c_vals[len(c_vals) // 2 :]))
        p_vals = np.sort(lp[a:b])
        s_seg_promo = float(np.mean(p_vals[len(p_vals) // 2 :]))
        s_seg = float(0.65 * s_seg_core + 0.35 * s_seg_promo)

        # Locate contiguous core anchor `[core_st, core_ed)` inside `[a, b)`
        best_c = (a, min(b, a + 4))
        cur = None
        for u in range(a, b + 1):
            if u < b and lc[u] >= cfg.theta_core:
                cur = u if cur is None else cur
            elif cur is not None:
                if (u - cur) > (best_c[1] - best_c[0]) and (u - cur) >= 4:
                    best_c = (cur, u)
                cur = None
        core_st, core_ed = int(best_c[0]), int(best_c[1])

        # Zero-Double-Backtrack bounded start refinement: strictly inside `[a - r, min(core_st, a + r)]`
        # AND strictly gated by neural support `lp[u] >= theta_floor` (NEVER steps into clean negative content!)
        r = max(0, int(cfg.snap_radius_s))
        s_lo = max(0, a - r)
        s_hi = min(T - 1, min(core_st, a + r))
        cands = [u for u in range(s_lo, s_hi + 1) if (u >= a or lp[u] >= cfg.theta_floor)]
        if len(cands) > 1:
            # Discrete Bayes-risk cut point over neural boundary distribution (v4.0.3: clamped lp diff so ls isn't drowned out!)
            scores = np.array(
                [ls[u] + 0.25 * float(np.clip(lp[min(T - 1, u + 1)] - lp[max(0, u - 1)], -8.0, 8.0)) for u in cands],
                dtype=np.float64,
            )
            z = scores - np.max(scores)
            probs = np.exp(z)
            probs /= max(float(np.sum(probs)), 1e-12)
            grid = np.array(cands, dtype=np.float64)
            best_t, best_risk = float(a), 1e18
            for u_try in grid:
                diff = u_try - grid  # <0 early (rho x), >=0 late (1x)
                early = np.maximum(0.0, -diff)
                late = np.maximum(0.0, diff)
                risk = float(np.sum(probs * (rho * (early + 0.25 * np.maximum(0.0, early - 1.0) ** 2) + late)))
                if risk < best_risk:
                    best_risk, best_t = risk, float(u_try)
            t_start = best_t
        else:
            t_start = float(a)

        # Resume boundary `t_end` + sub-second `dt_end_t` (`e_jit` is 2.2x tighter than `s_jit`!)
        e_lo = max(int(t_start) + cfg.min_dur_s, b - 2)
        e_hi = min(T, b + 2)
        e_cands = list(range(e_lo, min(T, e_hi + 1)))
        if e_cands:
            e_scores = np.array(
                [le[u] + 0.4 * (lp[max(0, u - 1)] - lp[min(T - 1, u)]) for u in e_cands],
                dtype=np.float64,
            )
            e_idx = int(e_cands[int(np.argmax(e_scores))])
            dt_off = float(np.clip(dte[e_idx], -0.5, 0.5)) if cfg.use_dt_end else 0.0
            # Note: bin `e_idx` has center `e_idx + 0.5`, so `ed = e_idx + 0.5 + dt_off`
            t_end = float(np.clip(e_idx + 0.5 + dt_off, t_start + float(cfg.min_dur_s), float(T)))
        else:
            t_end = float(b)

        events.append(
            {
                "start_s": round(t_start, 3),
                "end_s": round(t_end, 3),
                "dp_start_s": int(a),
                "dp_end_s": int(b),
                "core_start_s": core_st,
                "core_end_s": core_ed,
                "s_seg": round(s_seg, 4),
                "s_seg_core": round(s_seg_core, 4),
                "s_seg_promo": round(s_seg_promo, 4),
                "peak_promo": round(float(lp[a:b].max()), 4),
                "peak_core": round(float(lc[a:b].max()), 4),
            }
        )
    return events


def micro_snap_cutpoint_host(
    t_cand: float,
    pcm_16k: np.ndarray,
    vad_12p5: Optional[np.ndarray],
    is_start: bool,
    kappa: float = 0.33,
    cfg: Optional[CutPointDecoderCfg] = None,
    hard_max_s: Optional[float] = None,
) -> float:
    """Host-side sub-second acoustic micro-snapping (`±0.25–0.8s`, 0 model bytes, handles jump-cut '去气口' UPs!).

    Uses corrected 3-ch sigmoid `vad_probs` (`p_non_vocal = 1 - max(p_speech, p_singing)`) + `100 Hz`
    local-relative dB + `±5ms` PCM zero-crossing to eliminate jarring mid-word clicks without ever stealing content!
    """
    cfg = cfg or CutPointDecoderCfg()
    _, snap_l, snap_r = style_params(kappa)
    if not is_start:
        snap_l, snap_r = 0.60, 0.40
    n_pcm = int(len(pcm_16k))
    if n_pcm < 1600:
        return float(t_cand)
    dur_s = n_pcm / 16000.0
    lo_s = max(0.0, float(t_cand) - snap_l)
    hi_s = min(dur_s, float(t_cand) + snap_r)
    if hard_max_s is not None:
        hi_s = min(hi_s, float(hard_max_s))
    if hi_s <= lo_s + 0.12:
        return float(t_cand)

    # Local 100 Hz (10ms) RMS dB over `[lo_s - 2s, hi_s + 2s]`
    ctx_lo = max(0, int((lo_s - 2.0) * 16000))
    ctx_hi = min(n_pcm, int((hi_s + 2.0) * 16000))
    seg_ctx = pcm_16k[ctx_lo:ctx_hi].astype(np.float32)
    n_f = len(seg_ctx) // 160
    if n_f < 20:
        return float(t_cand)
    frames = seg_ctx[: n_f * 160].reshape(n_f, 160)
    e_db = 10.0 * np.log10(np.mean(frames * frames, axis=1) + 1e-7)
    med_db = float(np.median(e_db))
    e_rel = e_db - med_db
    f_t0 = ctx_lo / 16000.0

    i0 = max(0, int(round((lo_s - f_t0) * 100)))
    i1 = min(n_f, int(round((hi_s - f_t0) * 100)))
    if i1 <= i0 + 8:
        return float(t_cand)

    # Tier 1: True non-vocal pause (`>= 120ms`) using corrected sigmoid `p_non_vocal = 1 - max(speech, singing)`
    if vad_12p5 is not None and len(vad_12p5) > 2:
        t_arr = f_t0 + (np.arange(i0, i1, dtype=np.float64) / 100.0)
        idx12 = np.clip(t_arr * 12.5, 0.0, len(vad_12p5) - 1.001)
        k0 = np.floor(idx12).astype(np.int32)
        fr = idx12 - k0
        p_sp = vad_12p5[k0, 0] * (1.0 - fr) + vad_12p5[k0 + 1, 0] * fr
        p_si = vad_12p5[k0, 1] * (1.0 - fr) + vad_12p5[k0 + 1, 1] * fr
        p_nv = 1.0 - np.maximum(p_sp, p_si)
        quiet = (p_nv >= cfg.pause_vad_thr) & (e_rel[i0:i1] <= cfg.dip_db)
    else:
        quiet = e_rel[i0:i1] <= cfg.dip_db

    min_f = max(1, cfg.min_pause_ms // 10)
    best_p, best_sc, k = None, 1e9, 0
    while k < len(quiet):
        if quiet[k]:
            ks = k
            while k < len(quiet) and quiet[k]:
                k += 1
            if (k - ks) >= min_f:
                ps = f_t0 + (i0 + ks) / 100.0
                pe = f_t0 + (i0 + k) / 100.0
                pd = pe - ps
                sc = abs(0.5 * (ps + pe) - t_cand) - 0.6 * min(pd, 0.5)
                if sc < best_sc:
                    best_sc, best_p = sc, (ps, pe, pd)
        else:
            k += 1
    if best_p is not None:
        ps, pe, pd = best_p
        return float(ps + min(0.060, 0.25 * pd)) if is_start else float(pe - min(0.110, 0.45 * pd))

    # Tier 2/3 Fallback (handles jump-cut "去气口" fast-talking UPs strictly within `±0.30s`!):
    r_lo = max(i0, int(round((t_cand - 0.30 - f_t0) * 100)))
    r_hi = min(i1, int(round((t_cand + 0.30 - f_t0) * 100)))
    if r_hi <= r_lo:
        return float(t_cand)
    n_min = r_lo + int(np.argmin(e_rel[r_lo:r_hi]))
    t_snap = f_t0 + n_min / 100.0
    s_ctr = int(round(t_snap * 16000))
    s0, s1 = max(1, s_ctr - 80), min(n_pcm - 1, s_ctr + 80)
    seg = pcm_16k[s0:s1]
    zc = np.where((seg[:-1] * seg[1:]) <= 0)[0]
    if len(zc) > 0:
        return float((s0 + int(zc[int(np.argmin(np.abs(zc - (s_ctr - s0))))])) / 16000.0)
    return float(t_snap)


def evaluate_full_video_events(
    video_timelines: Sequence[Dict[str, Any]],
    cfg: CutPointDecoderCfg,
    thr: float,
    kappa: float = 0.33,
    predecoded_events: Optional[Sequence[List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Evaluate full-video Event-F1@0.5, IoU, FP/hr, full-vid FPR, out-of-GT FP, duration Recall & Cut-Point UX!

    Each entry in `video_timelines` has:
      `video_id`, `up_mid`, `tier`, `label`, `hn4_subkind`, `dur_s`, `gt_segs` ([(st, ed, sj, ej)...]),
      `lp`, `lc`, `ls`, `le`, `dt_e`, `valid`, `brand_clusters` (optional).
    """
    tp = fp = fn = 0
    neg_hours = 0.0
    neg_fp_events = 0
    neg_vids = 0
    neg_vids_hit = 0
    out_of_gt_pos_vids = 0
    out_of_gt_pos_fp = 0
    pos_oog_fp_events = 0
    pos_iou_lt05_fp_events = 0
    pos_dup_split_fp_events = 0
    neg_up_max: Dict[int, float] = {}
    slice_stats: Dict[str, Dict[str, Any]] = {}
    dur_stats: Dict[str, Dict[str, int]] = {
        "short_le15s": {"n_gt": 0, "tp": 0},
        "mid_15_60s": {"n_gt": 0, "tp": 0},
        "long_ge60s": {"n_gt": 0, "tp": 0},
    }

    ious: List[float] = []
    start_errs_all: List[float] = []
    start_errs_hard: List[float] = []
    start_errs_soft: List[float] = []
    end_errs_all: List[float] = []
    ttds: List[float] = []

    for rec_i, rec in enumerate(video_timelines):
        tier = int(rec["tier"])
        up_mid = int(rec["up_mid"])
        dur_s = float(rec["dur_s"])
        gt_segs = rec.get("gt_segs") or []
        if predecoded_events is not None:
            evs = predecoded_events[rec_i]
        else:
            evs = decode_viterbi_events(rec["lp"], rec["lc"], rec["ls"], rec["le"], rec.get("dt_e"), rec["valid"], cfg, kappa=kappa)
        fired = [e for e in evs if float(e["s_seg"]) > float(thr)]

        if tier == 0:
            neg_vids += 1
            neg_hours += dur_s / 3600.0
            max_sc = max((float(e["s_seg"]) for e in evs), default=-20.0)
            neg_up_max[up_mid] = max(neg_up_max.get(up_mid, -20.0), max_sc)
            if fired:
                neg_vids_hit += 1
                neg_fp_events += len(fired)
                fp += len(fired)

            lab = str(rec.get("label") or "").upper()
            h_sub = int(rec.get("hn4_subkind", 0))
            if lab.startswith("HN4"):
                sk = "HN4_SELFPROMO" if h_sub == 2 else "HN4_INTERACTION"
            elif lab.startswith("HN"):
                sk = "HN_OTHER"
            else:
                sk = "CLEAN"
            st_d = slice_stats.setdefault(sk, {"n_vids": 0, "n_hit": 0, "n_fp": 0, "hours": 0.0, "up_max": {}})
            st_d["n_vids"] += 1
            st_d["hours"] += dur_s / 3600.0
            st_d["up_max"][up_mid] = max(st_d["up_max"].get(up_mid, -20.0), max_sc)
            if fired:
                st_d["n_hit"] += 1
                st_d["n_fp"] += len(fired)
        elif tier == 1 and gt_segs:
            out_of_gt_pos_vids += 1
            used_pred = set()
            for (gst, ged, gsj, gej) in gt_segs:
                g_dur = max(0.0, float(ged) - float(gst))
                d_key = "short_le15s" if g_dur <= 15.0 else ("long_ge60s" if g_dur >= 60.0 else "mid_15_60s")
                dur_stats[d_key]["n_gt"] += 1
                best_iou, best_j = 0.0, -1
                for j, pe in enumerate(fired):
                    if j in used_pred:
                        continue
                    inter = max(0.0, min(ged, pe["end_s"]) - max(gst, pe["start_s"]))
                    union = max(ged, pe["end_s"]) - min(gst, pe["start_s"])
                    iou = inter / max(union, 1e-6)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= 0.5 and best_j >= 0:
                    tp += 1
                    dur_stats[d_key]["tp"] += 1
                    used_pred.add(best_j)
                    ious.append(best_iou)
                    pe = fired[best_j]
                    serr = float(pe["start_s"] - gst)
                    eerr = float(pe["end_s"] - ged)
                    start_errs_all.append(serr)
                    end_errs_all.append(eerr)
                    ttds.append(max(0.0, serr))
                    if gsj < 0.5 and gej < 0.5:
                        start_errs_hard.append(serr)
                    elif gsj > 1.5 and gej < 0.5:
                        start_errs_soft.append(serr)
                else:
                    fn += 1
            # Count any extra fired event: classify into out-of-GT vs IoU<0.5 vs duplicate split!
            has_oog = False
            matched_gt_indices = set()
            for gi_m, (gst, ged, _, _) in enumerate(gt_segs):
                for j in used_pred:
                    pe = fired[j]
                    if min(ged, pe["end_s"]) > max(gst, pe["start_s"]):
                        matched_gt_indices.add(gi_m)
            for j, pe in enumerate(fired):
                if j in used_pred:
                    continue
                fp += 1
                ov_gts = [gi_m for gi_m, (gst, ged, _, _) in enumerate(gt_segs) if min(ged, pe["end_s"]) > max(gst, pe["start_s"])]
                if not ov_gts:
                    has_oog = True
                    pos_oog_fp_events += 1
                elif any(gi_m in matched_gt_indices for gi_m in ov_gts):
                    pos_dup_split_fp_events += 1
                else:
                    pos_iou_lt05_fp_events += 1
            if has_oog:
                out_of_gt_pos_fp += 1

    prec = tp / max(1, tp + fp)
    rec_e = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec_e / max(1e-9, prec + rec_e)
    up_fpr = float(np.mean([v > thr for v in neg_up_max.values()])) if neg_up_max else 0.0

    def _cut_stats(errs: List[float]) -> Dict[str, Any]:
        if not errs:
            return {"n": 0}
        a = np.asarray(errs, dtype=np.float64)
        eco = np.maximum(0.0, -a)
        lle = np.maximum(0.0, a)
        return {
            "n": int(len(a)),
            "p25": round(float(np.percentile(a, 25)), 3),
            "p50": round(float(np.median(a)), 3),
            "p75": round(float(np.percentile(a, 75)), 3),
            "eco_mean": round(float(eco.mean()), 3),
            "lle_mean": round(float(lle.mean()), 3),
            "ape_5": round(float((5.0 * eco + lle).mean()), 3),
            "steal_gt3s_rate": round(float((a < -3.0).mean()), 4),
            "within_m1_p2": round(float(((a >= -1.0) & (a <= 2.0)).mean()), 4),
        }

    slices_out: Dict[str, Any] = {}
    for sk, sd in slice_stats.items():
        slices_out[sk] = {
            "n_vids": sd["n_vids"],
            "n_hit": sd["n_hit"],
            "n_ups": len(sd["up_max"]),
            "full_vid_fpr": round(sd["n_hit"] / max(1, sd["n_vids"]), 5),
            "up_dedup_fpr": round(float(np.mean([v > thr for v in sd["up_max"].values()])), 5) if sd["up_max"] else 0.0,
            "fp_per_hr": round(sd["n_fp"] / max(1e-4, sd["hours"]), 4),
        }

    dur_slices_out: Dict[str, Any] = {
        dk: {
            "n_gt": dv["n_gt"],
            "tp": dv["tp"],
            "event_rec_0p5": round(dv["tp"] / max(1, dv["n_gt"]), 5) if dv["n_gt"] > 0 else None,
        }
        for dk, dv in dur_stats.items()
    }

    return {
        "thr": round(float(thr), 4),
        "event_f1_0p5": round(float(f1), 5),
        "event_prec_0p5": round(float(prec), 5),
        "event_rec_0p5": round(float(rec_e), 5),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "iou_med": round(float(np.median(ious)), 4) if ious else 0.0,
        "full_vid_fpr": round(neg_vids_hit / max(1, neg_vids), 5),
        "up_dedup_fpr": round(up_fpr, 5),
        "fp_per_hr": round(neg_fp_events / max(1e-4, neg_hours), 4),
        "neg_hours": round(neg_hours, 2),
        "out_of_gt_pos_fp_rate": round(out_of_gt_pos_fp / max(1, out_of_gt_pos_vids), 5),
        "fp_breakdown": {
            "neg_vid_fp": int(neg_fp_events),
            "pos_oog_fp": int(pos_oog_fp_events),
            "pos_iou_lt05_fp": int(pos_iou_lt05_fp_events),
            "pos_dup_split_fp": int(pos_dup_split_fp_events),
        },
        "duration_slices": dur_slices_out,
        "cutpoint_all": _cut_stats(start_errs_all),
        "cutpoint_hard_cut": _cut_stats(start_errs_hard),
        "cutpoint_soft_segue": _cut_stats(start_errs_soft),
        "end_abs_med": round(float(np.median(np.abs(end_errs_all))), 3) if end_errs_all else None,
        "neg_slices": slices_out,
    }


def _decode_chunk_worker(args: Tuple[List[Dict[str, Any]], Dict[str, Any], float]) -> List[List[Dict[str, Any]]]:
    chunk, cfg_d, kappa = args
    cfg = CutPointDecoderCfg.from_dict(cfg_d)
    return [
        decode_viterbi_events(r["lp"], r["lc"], r["ls"], r["le"], r.get("dt_e"), r["valid"], cfg, kappa=kappa)
        for r in chunk
    ]


def _predecode_all_timelines(
    timelines: Sequence[Dict[str, Any]],
    cfg: CutPointDecoderCfg,
    kappa: float = 0.33,
    pool: Optional[concurrent.futures.ProcessPoolExecutor] = None,
) -> List[List[Dict[str, Any]]]:
    n = len(timelines)
    if pool is None or n < 64:
        return [
            decode_viterbi_events(r["lp"], r["lc"], r["ls"], r["le"], r.get("dt_e"), r["valid"], cfg, kappa=kappa)
            for r in timelines
        ]
    n_chunks = min(10, max(1, n // 24))
    step = max(1, (n + n_chunks - 1) // n_chunks)
    cfg_d = cfg.to_dict()
    tasks = []
    for st in range(0, n, step):
        sub = [
            {
                "lp": r["lp"],
                "lc": r["lc"],
                "ls": r["ls"],
                "le": r["le"],
                "dt_e": r.get("dt_e"),
                "valid": r["valid"],
            }
            for r in timelines[st : st + step]
        ]
        tasks.append((sub, cfg_d, kappa))
    out: List[List[Dict[str, Any]]] = []
    for part in pool.map(_decode_chunk_worker, tasks):
        out.extend(part)
    return out


def fit_evt_only_for_fixed_cfg(
    cal_fit_timelines: Sequence[Dict[str, Any]],
    fixed_cfg: CutPointDecoderCfg,
) -> Tuple[CutPointDecoderCfg, Dict[str, Any]]:
    """Refit ONLY Clopper-Pearson Event-EVT thresholds on `cal_fit` for a fixed `CutPointDecoderCfg` (Arm A0a)."""
    cfg = CutPointDecoderCfg.from_dict(fixed_cfg.to_dict())
    decoded = _predecode_all_timelines(cal_fit_timelines, cfg)
    neg_up_all: Dict[int, float] = {}
    for r, evs in zip(cal_fit_timelines, decoded):
        if int(r["tier"]) == 0:
            mx = max((float(e["s_seg"]) for e in evs), default=-20.0)
            u = int(r["up_mid"])
            neg_up_all[u] = max(neg_up_all.get(u, -20.0), mx)
    cp_5 = clopper_pearson_event_thr(list(neg_up_all.values()), target_fpr=0.05, confidence=0.95)
    cp_2p5 = clopper_pearson_event_thr(list(neg_up_all.values()), target_fpr=0.025, confidence=0.95)
    vals_sorted = sorted(neg_up_all.values(), reverse=True)
    idx_nom = max(0, min(len(vals_sorted) - 1, int(math.floor(len(vals_sorted) * 0.05)))) if vals_sorted else 0
    thr_nom = max(0.5, float(vals_sorted[idx_nom])) if vals_sorted else 2.5
    cfg.theta_auto = float(cp_5["thr"])
    cfg.theta_cons = float(cp_2p5["thr"])
    cfg.theta_prompt = round(min(float(cp_5["thr"]), max(1.0, float(thr_nom))), 4)
    fit_rep = evaluate_full_video_events(cal_fit_timelines, cfg, thr=cfg.theta_auto, predecoded_events=decoded)
    return cfg, {
        "best_cfg": cfg.to_dict(),
        "thr_5fpr_ucb": float(cp_5["thr"]),
        "thr_2p5fpr_ucb": float(cp_2p5["thr"]),
        "cp_5fpr_ucb": cp_5,
        "cp_2p5fpr_ucb": cp_2p5,
        "thr_5fpr_nominal": round(thr_nom, 4),
        "cal_fit_event_eval": fit_rep,
    }


def fit_cutpoint_decoder_and_evt_on_cal_fit(
    cal_fit_timelines: Sequence[Dict[str, Any]],
    model_is_bidir: bool = True,
    num_workers: int = 10,
) -> Tuple[CutPointDecoderCfg, Dict[str, Any]]:
    """5-fold UP-disjoint CV on `cal_fit` ONLY (`v4.0.4` 18-combo grid + Step-1a anti-theft & short-ad floor + pre-decoded Pool!)."""
    n_tl = len(cal_fit_timelines)
    unique_ups = sorted({int(r["up_mid"]) for r in cal_fit_timelines})
    up_to_fold = {u: (i % 5) for i, u in enumerate(unique_ups)}
    fold_indices = [
        (
            [i for i, r in enumerate(cal_fit_timelines) if up_to_fold[int(r["up_mid"])] != f],
            [i for i, r in enumerate(cal_fit_timelines) if up_to_fold[int(r["up_mid"])] == f],
        )
        for f in range(5)
    ]

    def _check_anti_theft(vrs: List[Dict[str, Any]]) -> bool:
        for vr in vrs:
            for key_c, max_steal, min_p50, min_p25 in (
                ("cutpoint_all", 0.05, -0.5, -2.0),
                ("cutpoint_hard_cut", 0.03, -0.5, -1.5),
                ("cutpoint_soft_segue", 0.08, -1.0, -2.5),
            ):
                cs = vr.get(key_c) or {}
                if cs.get("n", 0) >= 5 and (cs["steal_gt3s_rate"] > max_steal or cs["p50"] < min_p50 or cs["p25"] < min_p25):
                    return False
        return True

    def _short_ad_recall(vrs: List[Dict[str, Any]]) -> Tuple[int, float]:
        tot_gt = sum(int((vr.get("duration_slices") or {}).get("short_le15s", {}).get("n_gt", 0)) for vr in vrs)
        tot_tp = sum(int((vr.get("duration_slices") or {}).get("short_le15s", {}).get("tp", 0)) for vr in vrs)
        return tot_gt, float(tot_tp / max(1, tot_gt))

    eff_pool_w = min(int(num_workers), max(1, (os.cpu_count() or 1) - 1)) if (n_tl >= 64 and num_workers > 1) else 0
    pool_ctx: Any = (
        concurrent.futures.ProcessPoolExecutor(max_workers=eff_pool_w)
        if eff_pool_w > 1
        else None
    )

    try:
        def _eval_5fold(cand: CutPointDecoderCfg) -> Tuple[List[float], List[Dict[str, Any]]]:
            all_evs = _predecode_all_timelines(cal_fit_timelines, cand, pool=pool_ctx)
            f1s: List[float] = []
            vrs: List[Dict[str, Any]] = []
            for tr_idx, va_idx in fold_indices:
                neg_up: Dict[int, float] = {}
                for ii in tr_idx:
                    r = cal_fit_timelines[ii]
                    if int(r["tier"]) == 0:
                        mx = max((float(e["s_seg"]) for e in all_evs[ii]), default=-20.0)
                        u = int(r["up_mid"])
                        neg_up[u] = max(neg_up.get(u, -20.0), mx)
                cp = clopper_pearson_event_thr(list(neg_up.values()), target_fpr=0.05, confidence=0.95)
                va_t = [cal_fit_timelines[ii] for ii in va_idx]
                va_evs = [all_evs[ii] for ii in va_idx]
                vr = evaluate_full_video_events(va_t, cand, thr=cp["thr"], predecoded_events=va_evs)
                f1s.append(float(vr["event_f1_0p5"]))
                vrs.append(vr)
            return f1s, vrs

        # Reference baseline short-ad recall floor (b_emit=0.0, c_open=6.0, w_core=0.30)
        trim_r = 12 if model_is_bidir else 0
        ref_cfg = CutPointDecoderCfg(
            model_is_bidir=model_is_bidir,
            trim_right_non_eof_s=trim_r,
            b_emit=0.0,
            c_open=6.0,
            c_close=5.0,
            w_core=0.30,
            alpha_s=0.0,
            alpha_e=0.0,
        )
        _, ref_vrs = _eval_5fold(ref_cfg)
        n_short_ref, base_short_rec = _short_ad_recall(ref_vrs)

        # Step 1a: Pre-registered 18-combo grid (`b_emit in {-1.0,-0.5,0.0}`, `c_open in {6,8,10}`, `w_core in {0.30,0.50}`)
        # with inline `_check_anti_theft` + `short_ad(<=15s)` recall floor! (P0-7)
        best_safe_cfg: Optional[CutPointDecoderCfg] = None
        best_safe_f1 = -1.0
        best_any_cfg = ref_cfg
        best_any_f1 = -1.0
        grid_log: List[Dict[str, Any]] = []

        for b_emit in (-1.0, -0.5, 0.0):
            for c_open in (6.0, 8.0, 10.0):
                for w_core in (0.30, 0.50):
                    cand = CutPointDecoderCfg(
                        model_is_bidir=model_is_bidir,
                        trim_right_non_eof_s=trim_r,
                        b_emit=b_emit,
                        c_open=c_open,
                        c_close=max(2.0, c_open - 1.0),
                        w_core=w_core,
                        alpha_s=0.0,
                        alpha_e=0.0,
                    )
                    fold_f1s, vrs = _eval_5fold(cand)
                    mean_f1 = float(np.mean(fold_f1s))
                    steal_ok = _check_anti_theft(vrs)
                    _, sh_rec = _short_ad_recall(vrs)
                    short_ok = (n_short_ref < 10) or (sh_rec >= base_short_rec - 0.03)
                    grid_log.append({
                        "b": b_emit, "co": c_open, "wc": w_core,
                        "f1": round(mean_f1, 4), "ok": bool(steal_ok and short_ok),
                    })
                    if mean_f1 > best_any_f1:
                        best_any_f1 = mean_f1
                        best_any_cfg = cand
                    if steal_ok and short_ok and mean_f1 > best_safe_f1:
                        best_safe_f1 = mean_f1
                        best_safe_cfg = cand

        if best_safe_cfg is not None:
            best_cfg, best_cv_f1 = best_safe_cfg, best_safe_f1
        else:
            best_cfg, best_cv_f1 = best_any_cfg, best_any_f1

        # Step 1b: Refine `(c_close, gap_merge_s)` around Step 1a winner (with anti-theft & short-ad guard!)
        refine_log: List[Dict[str, Any]] = []
        c_open_win = best_cfg.c_open
        for c_close in sorted({max(2.0, c_open_win - 2.0), max(2.0, c_open_win - 1.0), c_open_win}):
            for gap_m in (4, 6, 8):
                cand = CutPointDecoderCfg.from_dict({**best_cfg.to_dict(), "c_close": c_close, "gap_merge_s": gap_m})
                fold_f1s, vrs = _eval_5fold(cand)
                mean_f1 = float(np.mean(fold_f1s))
                steal_ok = _check_anti_theft(vrs)
                _, sh_rec = _short_ad_recall(vrs)
                short_ok = (n_short_ref < 10) or (sh_rec >= base_short_rec - 0.03)
                refine_log.append({"cc": c_close, "gm": gap_m, "f1": round(mean_f1, 4), "ok": bool(steal_ok and short_ok)})
                if steal_ok and short_ok and mean_f1 > best_cv_f1 + 1e-4:
                    best_cv_f1 = mean_f1
                    best_cfg = cand

        # Step 2: CV-gated `alpha_e` ONLY (`alpha_s` dropped from Viterbi per P0-7 -> locked 0.0!)
        base_fold_f1, base_vrs = _eval_5fold(best_cfg)
        base_cv_iou = float(np.mean([float(v.get("iou_med") or 0.0) for v in base_vrs]))
        base_cv_within = float(np.mean([float((v.get("cutpoint_all") or {}).get("within_m1_p2") or 0.0) for v in base_vrs]))
        bnd_cv_log: List[Dict[str, Any]] = []

        best_e_cfg = best_cfg
        best_e_f1 = best_cv_f1
        for ae in (1.0, 2.0, 3.0):
            cand = CutPointDecoderCfg.from_dict({**best_cfg.to_dict(), "alpha_s": 0.0, "alpha_e": ae})
            f1s, vrs = _eval_5fold(cand)
            mean_f1 = float(np.mean(f1s))
            wins = sum(1 for f_i in range(5) if f1s[f_i] > base_fold_f1[f_i] + 0.001)
            worst_drop = min(f1s[f_i] - base_fold_f1[f_i] for f_i in range(5))
            steal_ok = _check_anti_theft(vrs)
            accepted = bool(wins >= 3 and worst_drop >= -0.003 and steal_ok and mean_f1 > best_e_f1 + 0.0015)
            bnd_cv_log.append({
                "ae": ae, "wins": wins, "wd": round(worst_drop, 4),
                "f1": round(mean_f1, 4), "ok": steal_ok, "acc": accepted,
            })
            if accepted:
                best_e_cfg, best_e_f1 = cand, mean_f1
        best_cfg, best_cv_f1 = best_e_cfg, best_e_f1

        # Finalize CV summary metrics for chosen cfg (used by Bootstrap Promotion Gate!)
        final_fold_f1s, final_vrs = _eval_5fold(best_cfg)
        cv_iou_med = float(np.mean([float(v.get("iou_med") or 0.0) for v in final_vrs]))
        cv_within_m1_p2 = float(np.mean([float((v.get("cutpoint_all") or {}).get("within_m1_p2") or 0.0) for v in final_vrs]))

        # Step 3: Fit final Event-Level Clopper-Pearson thresholds on FULL `cal_fit` negative UPs
        final_evs = _predecode_all_timelines(cal_fit_timelines, best_cfg, pool=pool_ctx)
        neg_up_all: Dict[int, float] = {}
        for r, evs in zip(cal_fit_timelines, final_evs):
            if int(r["tier"]) == 0:
                mx = max((float(e["s_seg"]) for e in evs), default=-20.0)
                u = int(r["up_mid"])
                neg_up_all[u] = max(neg_up_all.get(u, -20.0), mx)
        cp_5 = clopper_pearson_event_thr(list(neg_up_all.values()), target_fpr=0.05, confidence=0.95)
        cp_2p5 = clopper_pearson_event_thr(list(neg_up_all.values()), target_fpr=0.025, confidence=0.95)
        vals_sorted = sorted(neg_up_all.values(), reverse=True)
        idx_nom = max(0, min(len(vals_sorted) - 1, int(math.floor(len(vals_sorted) * 0.05)))) if vals_sorted else 0
        thr_nom = max(0.5, float(vals_sorted[idx_nom])) if vals_sorted else 2.5

        best_cfg.theta_auto = float(cp_5["thr"])
        best_cfg.theta_cons = float(cp_2p5["thr"])
        best_cfg.theta_prompt = round(min(float(cp_5["thr"]), max(1.0, float(thr_nom))), 4)

        fit_rep = evaluate_full_video_events(cal_fit_timelines, best_cfg, thr=best_cfg.theta_auto, predecoded_events=final_evs)
        report = {
            "best_cfg": best_cfg.to_dict(),
            "best_cv_f1": round(float(np.mean(final_fold_f1s)), 5),
            "cv_iou_med": round(cv_iou_med, 4),
            "cv_within_m1_p2": round(cv_within_m1_p2, 4),
            "base_short_rec_floor": round(base_short_rec, 4),
            "thr_5fpr_ucb": float(cp_5["thr"]),
            "thr_2p5fpr_ucb": float(cp_2p5["thr"]),
            "cp_5fpr_ucb": cp_5,
            "cp_2p5fpr_ucb": cp_2p5,
            "thr_5fpr_nominal": round(thr_nom, 4),
            "n_grid_tried": len(grid_log),
            "bnd_cv_log": bnd_cv_log,
            "cal_fit_event_eval": fit_rep,
        }
        return best_cfg, report
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)


# ---------------------------------------------------------------------------
# v4.0.4 Timeline `.npz` Persistence & UP-Clustered 10,000-Resample Bootstrap (P0-8)
# ---------------------------------------------------------------------------

def save_timelines_npz(path: Path, timelines: Sequence[Dict[str, Any]]) -> Path:
    """Persist full-video 1Hz timelines compactly (`float16` logits + JSON meta) for fast 10s Bootstrap & Arm A0."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_list: List[Dict[str, Any]] = []
    offsets: List[int] = [0]
    lps, lcs, lss, les, dts, vals = [], [], [], [], [], []
    for r in timelines:
        lp = np.asarray(r["lp"], dtype=np.float16)
        T = int(lp.shape[0])
        lps.append(lp)
        lcs.append(np.asarray(r.get("lc", lp), dtype=np.float16))
        lss.append(np.asarray(r["ls"], dtype=np.float16))
        les.append(np.asarray(r["le"], dtype=np.float16))
        dts.append(np.asarray(r.get("dt_e", np.zeros(T)), dtype=np.float16))
        vals.append(np.asarray(r["valid"], dtype=np.uint8))
        offsets.append(offsets[-1] + T)
        meta_list.append({
            "video_id": str(r["video_id"]),
            "up_mid": int(r["up_mid"]),
            "tier": int(r["tier"]),
            "label": str(r.get("label") or ""),
            "hn4_subkind": int(r.get("hn4_subkind", 0)),
            "dur_s": float(r["dur_s"]),
            "gt_segs": [[float(x) for x in g] for g in (r.get("gt_segs") or [])],
            "brand_clusters": list(r.get("brand_clusters") or []),
            "brand_seen": r.get("brand_seen"),
        })
    np.savez_compressed(
        str(path),
        meta_json=np.array(json.dumps(meta_list, ensure_ascii=False)),
        offsets=np.asarray(offsets, dtype=np.int64),
        lp=np.concatenate(lps) if lps else np.zeros((0,), dtype=np.float16),
        lc=np.concatenate(lcs) if lcs else np.zeros((0,), dtype=np.float16),
        ls=np.concatenate(lss) if lss else np.zeros((0,), dtype=np.float16),
        le=np.concatenate(les) if les else np.zeros((0,), dtype=np.float16),
        dt_e=np.concatenate(dts) if dts else np.zeros((0,), dtype=np.float16),
        valid=np.concatenate(vals) if vals else np.zeros((0,), dtype=np.uint8),
    )
    return path


def load_timelines_npz(path: Path) -> List[Dict[str, Any]]:
    """Reload full-video 1Hz timelines saved by `save_timelines_npz()`."""
    z = np.load(str(path), allow_pickle=False)
    meta_list = json.loads(str(z["meta_json"].item()))
    offsets = z["offsets"]
    lp_all = z["lp"].astype(np.float64)
    lc_all = z["lc"].astype(np.float64)
    ls_all = z["ls"].astype(np.float64)
    le_all = z["le"].astype(np.float64)
    dt_all = z["dt_e"].astype(np.float64)
    val_all = z["valid"].astype(bool)
    out: List[Dict[str, Any]] = []
    for i, m in enumerate(meta_list):
        a, b = int(offsets[i]), int(offsets[i + 1])
        out.append({
            **m,
            "gt_segs": [tuple(float(x) for x in g) for g in m["gt_segs"]],
            "lp": lp_all[a:b],
            "lc": lc_all[a:b],
            "ls": ls_all[a:b],
            "le": le_all[a:b],
            "dt_e": dt_all[a:b],
            "valid": val_all[a:b],
        })
    return out


def _per_video_stats_for_bootstrap(
    timelines: Sequence[Dict[str, Any]],
    cfg: CutPointDecoderCfg,
    thr: float,
    kappa: float = 0.33,
) -> Dict[str, Dict[str, Any]]:
    by_vid: Dict[str, Dict[str, Any]] = {}
    for rec in timelines:
        vid = str(rec["video_id"])
        tier = int(rec["tier"])
        up_mid = int(rec["up_mid"])
        gt_segs = rec.get("gt_segs") or []
        evs = decode_viterbi_events(rec["lp"], rec["lc"], rec["ls"], rec["le"], rec.get("dt_e"), rec["valid"], cfg, kappa=kappa)
        fired = [e for e in evs if float(e["s_seg"]) > float(thr)]
        tp = fp = fn = 0
        neg_hit = 0
        hn4_hit = 0
        short_gt = short_tp = 0
        ious_v: List[float] = []
        steal_all = n_all = steal_hard = n_hard = within_all = 0
        if tier == 0:
            if fired:
                neg_hit = 1
                fp = len(fired)
                lab = str(rec.get("label") or "").upper()
                if lab.startswith("HN4"):
                    hn4_hit = 1
        elif tier == 1 and gt_segs:
            used = set()
            for (gst, ged, gsj, gej) in gt_segs:
                is_sh = (float(ged) - float(gst)) <= 15.0
                if is_sh:
                    short_gt += 1
                best_iou, best_j = 0.0, -1
                for j, pe in enumerate(fired):
                    if j in used:
                        continue
                    inter = max(0.0, min(ged, pe["end_s"]) - max(gst, pe["start_s"]))
                    uni = max(ged, pe["end_s"]) - min(gst, pe["start_s"])
                    iou = inter / max(uni, 1e-6)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= 0.5 and best_j >= 0:
                    tp += 1
                    if is_sh:
                        short_tp += 1
                    used.add(best_j)
                    ious_v.append(best_iou)
                    serr = float(fired[best_j]["start_s"] - gst)
                    n_all += 1
                    if serr < -3.0:
                        steal_all += 1
                    if -1.0 <= serr <= 2.0:
                        within_all += 1
                    if gsj < 0.5 and gej < 0.5:
                        n_hard += 1
                        if serr < -3.0:
                            steal_hard += 1
                else:
                    fn += 1
            fp += max(0, len(fired) - len(used))
        by_vid[vid] = {
            "up_mid": up_mid,
            "tier": tier,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "neg_hit": neg_hit,
            "hn4_hit": hn4_hit,
            "short_gt": short_gt,
            "short_tp": short_tp,
            "iou_sum": float(sum(ious_v)),
            "iou_n": len(ious_v),
            "steal_all": steal_all,
            "n_all": n_all,
            "steal_hard": steal_hard,
            "n_hard": n_hard,
            "within_all": within_all,
        }
    return by_vid


def up_clustered_paired_bootstrap(
    tls_base: Sequence[Dict[str, Any]],
    cfg_base: CutPointDecoderCfg,
    thr_base: float,
    tls_cand: Sequence[Dict[str, Any]],
    cfg_cand: CutPointDecoderCfg,
    thr_cand: float,
    n_resamples: int = 10000,
    seed: int = 404,
) -> Dict[str, Any]:
    """P0-8 Exact 10,000-resample UP-clustered paired bootstrap comparing `cand` vs `base` on `cal_cert`."""
    sb = _per_video_stats_for_bootstrap(tls_base, cfg_base, thr_base)
    sc = _per_video_stats_for_bootstrap(tls_cand, cfg_cand, thr_cand)
    common_vids = sorted(set(sb.keys()) & set(sc.keys()))
    if not common_vids:
        return {"error": "no_common_videos", "n_common_vids": 0}

    # Aggregate into UP clusters (1 cluster = 1 unique `up_mid`)
    up_groups: Dict[int, List[str]] = {}
    for vid in common_vids:
        up_groups.setdefault(int(sb[vid]["up_mid"]), []).append(vid)
    ups = sorted(up_groups.keys())
    n_up = len(ups)

    def _pack(st_map: Dict[str, Dict[str, Any]]) -> np.ndarray:
        # cols: [tp, fp, fn, neg_up_hit, has_neg, hn4_hit, short_tp, short_gt, iou_sum, iou_n, steal_all, n_all, steal_hard, n_hard, within_all]
        mat = np.zeros((n_up, 15), dtype=np.float64)
        for ui, u in enumerate(ups):
            neg_hit_any = 0
            has_neg_any = 0
            for vid in up_groups[u]:
                r = st_map[vid]
                mat[ui, 0] += r["tp"]
                mat[ui, 1] += r["fp"]
                mat[ui, 2] += r["fn"]
                if r["tier"] == 0:
                    has_neg_any = 1
                    if r["neg_hit"] > 0:
                        neg_hit_any = 1
                mat[ui, 5] += r["hn4_hit"]
                mat[ui, 6] += r["short_tp"]
                mat[ui, 7] += r["short_gt"]
                mat[ui, 8] += r["iou_sum"]
                mat[ui, 9] += r["iou_n"]
                mat[ui, 10] += r["steal_all"]
                mat[ui, 11] += r["n_all"]
                mat[ui, 12] += r["steal_hard"]
                mat[ui, 13] += r["n_hard"]
                mat[ui, 14] += r["within_all"]
            mat[ui, 3] = float(neg_hit_any)
            mat[ui, 4] = float(has_neg_any)
        return mat

    mb = _pack(sb)
    mc = _pack(sc)

    def _point_metrics(m: np.ndarray) -> Dict[str, float]:
        s = m.sum(axis=0)
        f1 = (2.0 * s[0]) / max(1.0, 2.0 * s[0] + s[1] + s[2])
        up_fpr = s[3] / max(1.0, s[4])
        sh_rec = s[6] / max(1.0, s[7])
        iou_m = s[8] / max(1.0, s[9])
        st_all = s[10] / max(1.0, s[11])
        st_hard = s[12] / max(1.0, s[13])
        w_m1p2 = s[14] / max(1.0, s[11])
        return {
            "event_f1_0p5": float(f1),
            "up_dedup_fpr": float(up_fpr),
            "hn4_pooled_hit_vids": float(s[5]),
            "short_ad_rec": float(sh_rec),
            "iou_mean": float(iou_m),
            "steal_gt3s_all": float(st_all),
            "steal_gt3s_hard": float(st_hard),
            "within_m1_p2": float(w_m1p2),
        }

    pb_pt = _point_metrics(mb)
    pc_pt = _point_metrics(mc)

    rng = np.random.default_rng(int(seed))
    # Chunked vectorized multinomial/index resample for low RAM & <0.5s runtime
    df1_parts: List[np.ndarray] = []
    chunk_sz = 1000
    for st_r in range(0, int(n_resamples), chunk_sz):
        cur_k = min(chunk_sz, int(n_resamples) - st_r)
        idx = rng.integers(0, n_up, size=(cur_k, n_up))
        tb = mb[idx, :3].sum(axis=1)  # [cur_k, 3]
        tc = mc[idx, :3].sum(axis=1)
        f1_b = (2.0 * tb[:, 0]) / np.maximum(1.0, 2.0 * tb[:, 0] + tb[:, 1] + tb[:, 2])
        f1_c = (2.0 * tc[:, 0]) / np.maximum(1.0, 2.0 * tc[:, 0] + tc[:, 1] + tc[:, 2])
        df1_parts.append(f1_c - f1_b)
    df1 = np.concatenate(df1_parts)

    prob_gt0 = float(np.mean(df1 > 0.0))
    d_f1_pt = pc_pt["event_f1_0p5"] - pb_pt["event_f1_0p5"]
    d_up_fpr = pc_pt["up_dedup_fpr"] - pb_pt["up_dedup_fpr"]
    d_steal_all = pc_pt["steal_gt3s_all"] - pb_pt["steal_gt3s_all"]
    d_steal_hard = pc_pt["steal_gt3s_hard"] - pb_pt["steal_gt3s_hard"]
    d_hn4_vids = pc_pt["hn4_pooled_hit_vids"] - pb_pt["hn4_pooled_hit_vids"]
    d_short_rec = pc_pt["short_ad_rec"] - pb_pt["short_ad_rec"]
    d_iou = pc_pt["iou_mean"] - pb_pt["iou_mean"]
    d_within = pc_pt["within_m1_p2"] - pb_pt["within_m1_p2"]

    guardrails_ok = bool(
        (d_up_fpr <= 0.005)
        and (d_steal_all <= 0.005)
        and (d_steal_hard <= 0.005)
        and (d_hn4_vids <= 1.0)
        and (d_short_rec >= -0.010)
    )
    strong_win = bool(prob_gt0 >= 0.95 and d_f1_pt >= 0.015)
    consistent_win = bool(prob_gt0 >= 0.95 and d_f1_pt >= 0.010 and d_iou > 0.0 and d_within > 0.0)

    return {
        "n_common_vids": len(common_vids),
        "n_up_clusters": n_up,
        "n_resamples": int(n_resamples),
        "base": {k: round(v, 5) for k, v in pb_pt.items()},
        "cand": {k: round(v, 5) for k, v in pc_pt.items()},
        "delta": {
            "event_f1_0p5": round(d_f1_pt, 5),
            "up_dedup_fpr": round(d_up_fpr, 5),
            "steal_gt3s_all": round(d_steal_all, 5),
            "steal_gt3s_hard": round(d_steal_hard, 5),
            "hn4_pooled_hit_vids": round(d_hn4_vids, 1),
            "short_ad_rec": round(d_short_rec, 5),
            "iou_mean": round(d_iou, 5),
            "within_m1_p2": round(d_within, 5),
        },
        "p_df1_gt_0": round(prob_gt0, 5),
        "df1_ci95": [round(float(np.percentile(df1, 2.5)), 5), round(float(np.percentile(df1, 97.5)), 5)],
        "guardrails_ok": guardrails_ok,
        "promoted": bool(guardrails_ok and (strong_win or consistent_win)),
    }
