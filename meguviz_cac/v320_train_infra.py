"""MeguvizCAC v3.2.0 Training Paradigms & Zero-Rework Immune System (Train-1/2/4, WS-2, L28-L37).

Clean, modular, zero-bloat implementations designed to plug into `train_v230_prism_hybrid.py`
with 100% TensorLeap (`sm_89` / `sm_120`) compatibility:
  - L28: `CanaryEarlyStopperV320` (Step-800/1600 auto-fuse against baseline curve)
  - L29 + Train-2: `audit_teacher_consensus_v320` + `EvidentialTeacherRouterV320`
  - L30: `run_e1_contract_suite` (frozen 8-category E1 canonicalizer + aug non-identity check)
  - L33: `audit_stream_and_build_epoch_decay_weights` (STREAM_AUDIT + scarce-pool epoch decay)
  - L34: `Pareto8AxisGuardV320` (8-axis telemetry + Pareto non-regression gate)
  - Train-1: `DualTierShieldLossV320` (asymmetric Tier-1 shield + tail thermostat + PI controller)
             + `ShieldPCGradV320` (module-group orthogonal gradient projection every K=8 steps)
  - Arch-3+: `compute_block_jepa_aux_loss` (stop-grad Block-JEPA self-supervised + seam alignment)
  - WS-2: `QuantScaleNoiseInjectorV320` (4-bit step-matched forward weight noise)
          + `QatBoxAwpHelperV320` (1-step 4-bit box-constrained AWP on Tier-1 shield samples)
  - Train-4: `DCFreeQatProjectorV320` (orthogonal projection removing mu_x DC drift during QAT)
  - L37: `robust_evt_q3_threshold_v320` (trimmed EVT order-stat + `z_thr - q_ood_raw <= 0.75` guard)
"""
from __future__ import annotations

import collections
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .v320_spec import (
    E1_CONTRACT_CASES,
    L28_CANARY_CONFIG,
    L33_STREAM_AUDIT_LIMITS,
    L34_PARETO_AXES,
    L37_CALIBRATION_LIMITS,
    classify_tensor_soup_group,
)


# ---------------------------------------------------------------------------
# L28: Step-800 / Step-1600 Canary Early-Stop Fuse
# ---------------------------------------------------------------------------

class CanaryEarlyStopperV320:
    """Aborts aggressive/poisoned runs within the first 15% steps instead of burning GPU hours."""

    def __init__(
        self,
        baseline_curve: Optional[Dict[int, Dict[str, float]]] = None,
        max_roc_drop: float = float(L28_CANARY_CONFIG["max_roc_drop"]),
        max_promo_pr_drop: float = float(L28_CANARY_CONFIG["max_promo_pr_drop"]),
        min_e1_stability: float = float(L28_CANARY_CONFIG["min_e1_stability"]),
    ):
        self.baseline_curve: Dict[int, Dict[str, float]] = {int(k): dict(v) for k, v in (baseline_curve or {}).items()}
        self.max_roc_drop = float(max_roc_drop)
        self.max_promo_pr_drop = float(max_promo_pr_drop)
        self.min_e1_stability = float(min_e1_stability)
        self.history: List[Dict[str, Any]] = []

    def check(self, step: int, metrics: Dict[str, float]) -> Tuple[bool, str]:
        """Return `(should_abort, reason)` at canary checkpoints."""
        rec = {"step": int(step), **{k: float(v) for k, v in metrics.items()}}
        self.history.append(rec)
        e1 = float(metrics.get("e1_sc", 1.0))
        if e1 < self.min_e1_stability:
            return True, f"[L28 CANARY TRIP @ step {step}] e1_sc={e1:.4f} < {self.min_e1_stability:.4f}"
        if not self.baseline_curve:
            return False, "ok(no_baseline_curve)"
        # Match nearest baseline checkpoint <= step (within 200 steps)
        matched_k = None
        for bk in sorted(self.baseline_curve.keys()):
            if abs(bk - step) <= 200:
                matched_k = bk
        if matched_k is None:
            return False, "ok(no_matching_step)"
        ref = self.baseline_curve[matched_k]
        roc_now = float(metrics.get("roc_auc", 1.0))
        roc_ref = float(ref.get("roc_auc", 0.0))
        pr_now = float(metrics.get("pr_sc", 1.0))
        pr_ref = float(ref.get("pr_sc", 0.0))
        if roc_ref > 0.0 and (roc_ref - roc_now) > self.max_roc_drop:
            return True, f"[L28 CANARY TRIP @ step {step}] roc_auc={roc_now:.5f} lags ref={roc_ref:.5f} by >{self.max_roc_drop}"
        if pr_ref > 0.0 and (pr_ref - pr_now) > self.max_promo_pr_drop:
            return True, f"[L28 CANARY TRIP @ step {step}] promo_pr={pr_now:.5f} lags ref={pr_ref:.5f} by >{self.max_promo_pr_drop}"
        return False, "ok"


# ---------------------------------------------------------------------------
# L29 + Train-2: Multi-Head Independent Teacher Consensus & Evidential Routing
# ---------------------------------------------------------------------------

def audit_teacher_consensus_v320(
    teacher_ai_cal_scores: Dict[str, float],
    ensemble_ai_cal_score: float,
    teacher_pr_cal_scores: Dict[str, float],
    ensemble_pr_cal_score: float,
    prev_student_pr_cal: float = 0.0,
    min_pr_margin: float = 0.05,
    tol: float = 1e-4,
) -> Dict[str, Any]:
    """L29 hard pre-train assertion: each head's teacher consensus must beat single teachers & avoid self-distill dilution."""
    best_single_ai = max(teacher_ai_cal_scores.values()) if teacher_ai_cal_scores else 0.0
    best_single_pr = max(teacher_pr_cal_scores.values()) if teacher_pr_cal_scores else 0.0
    ai_ok = ensemble_ai_cal_score >= best_single_ai - tol
    pr_ok = ensemble_pr_cal_score >= best_single_pr - tol
    pr_above_student = (prev_student_pr_cal <= 0.0) or (ensemble_pr_cal_score >= prev_student_pr_cal + min_pr_margin)
    passed = bool(ai_ok and pr_ok and pr_above_student)
    report = {
        "passed": passed,
        "ai_consensus": round(ensemble_ai_cal_score, 6),
        "ai_best_single": round(best_single_ai, 6),
        "ai_ok": ai_ok,
        "pr_consensus": round(ensemble_pr_cal_score, 6),
        "pr_best_single": round(best_single_pr, 6),
        "pr_ok": pr_ok,
        "prev_student_pr_cal": round(prev_student_pr_cal, 6),
        "pr_above_student_ok": pr_above_student,
    }
    if not passed:
        raise AssertionError(f"[L29 Teacher Consensus Guard FAILED] {report}")
    return report


class EvidentialTeacherRouterV320:
    """Train-2: Per-sample 7-LLM variance -> adaptive KD temperature & margin-rank weight.

    - Low disagreement (high consensus): sharper T (~1.15) & stronger margin/TopPush weight (~1.25x).
    - High disagreement (ambiguous sample): softer T (~2.60) & zero hard-margin push (protects ECE & 0.5% FPR!).
    """

    def __init__(
        self,
        t_sharp: float = 1.15,
        t_soft: float = 2.60,
        var_scale: float = 0.08,
        max_rank_boost: float = 1.30,
    ):
        self.t_sharp = float(t_sharp)
        self.t_soft = float(t_soft)
        self.var_scale = max(1e-4, float(var_scale))
        self.max_rank_boost = float(max_rank_boost)

    def compute_sample_schedule(self, teacher_probs_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Given `[N, M]` probabilities from M independent teachers, return `(uncertainty_u, kd_temp, rank_weight)`."""
        p = np.asarray(teacher_probs_matrix, dtype=np.float32)
        if p.ndim == 1:
            var = np.zeros_like(p)
        else:
            var = np.var(p, axis=1)
        u = np.clip(var / self.var_scale, 0.0, 1.0)
        kd_temp = self.t_sharp + u * (self.t_soft - self.t_sharp)
        # High consensus -> boosted rank weight; high disagreement -> smoothly damped to 0!
        rank_w = self.max_rank_boost * np.maximum(0.0, 1.0 - 1.35 * u)
        return u.astype(np.float32), kd_temp.astype(np.float32), rank_w.astype(np.float32)


# ---------------------------------------------------------------------------
# L30: Frozen E1 Contract Suite
# ---------------------------------------------------------------------------

def run_e1_contract_suite(
    canonicalize_fn: Callable[[str], str],
    aug_fn: Optional[Callable[[str], str]] = None,
    min_non_identity_rate: float = 0.96,
) -> Dict[str, Any]:
    """L30 hard contract check across all 8 frozen E1 perturbation classes + augmentation non-identity rate."""
    failures: List[str] = []
    for case in E1_CONTRACT_CASES:
        cb = canonicalize_fn(case["base"])
        cp = canonicalize_fn(case["pert"])
        if case.get("expect_equal") and cb != cp:
            failures.append(f"{case['name']}: '{cb}' != '{cp}'")
        if "must_contain" in case and case["must_contain"] not in cp:
            failures.append(f"{case['name']}: missing '{case['must_contain']}' in '{cp}'")
        if case.get("must_not_be_empty") and not cp.strip():
            failures.append(f"{case['name']}: collapsed to empty string")

    non_id_rate = None
    if aug_fn is not None:
        probe_texts = [
            f"第{i}条正常中文评论测试样本，包含标点符号、口语表达和一点点日常吐槽，长度刚好合适。"
            for i in range(100)
        ]
        changed = 0
        for t in probe_texts:
            c0 = canonicalize_fn(t)
            c1 = canonicalize_fn(aug_fn(t))
            if c0 != c1:
                changed += 1
        non_id_rate = changed / float(len(probe_texts))
        if non_id_rate < min_non_identity_rate:
            failures.append(f"aug_non_identity_rate={non_id_rate:.3f} < {min_non_identity_rate:.3f}")

    rep = {
        "passed": len(failures) == 0,
        "cases_checked": len(E1_CONTRACT_CASES),
        "aug_non_identity_rate": non_id_rate,
        "failures": failures,
    }
    if failures:
        raise AssertionError(f"[L30 E1 Contract FAILED] {failures}")
    return rep


# ---------------------------------------------------------------------------
# L33: STREAM_AUDIT + Anti-Exhaustion Epoch-Decay Sampler
# ---------------------------------------------------------------------------

def audit_stream_and_build_epoch_decay_weights(
    rows: Sequence[Dict[str, Any]],
    planned_draws_per_slice: Optional[Dict[str, int]] = None,
    slice_key: str = "pack_id",
) -> Dict[str, Any]:
    """L33 mandatory STREAM_AUDIT checking unique videos, max video share, prefix-12 cap, and scarce-slice epoch decay."""
    by_slice_vids: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    by_slice_pref12: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    by_slice_cnt: collections.Counter = collections.Counter()

    for r in rows:
        sl = str(r.get(slice_key) or r.get("slice_tag") or "default")
        v = str(r.get("video_id") or "")
        txt = re.sub(r"\s+", "", str(r.get("text") or ""))
        by_slice_cnt[sl] += 1
        if v:
            by_slice_vids[sl][v] += 1
        by_slice_pref12[sl][txt[:12]] += 1

    decay_start = float(L33_STREAM_AUDIT_LIMITS["epoch_decay_start"])
    max_eff_ep = float(L33_STREAM_AUDIT_LIMITS["max_effective_epochs"])
    slice_reports: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []

    for sl, cnt in sorted(by_slice_cnt.items()):
        vc = by_slice_vids[sl]
        pc = by_slice_pref12[sl]
        uv = len(vc)
        max_v_pct = (100.0 * vc.most_common(1)[0][1] / cnt) if vc else 0.0
        max_p_pct = (100.0 * pc.most_common(1)[0][1] / cnt) if pc else 0.0
        draws = int((planned_draws_per_slice or {}).get(sl, cnt))
        eff_ep = float(draws) / max(1.0, float(cnt))
        # Smooth epoch-decay multiplier once a scarce slice crosses `epoch_decay_start` (1.5 epochs)
        if eff_ep <= decay_start:
            decay_mult = 1.0
        else:
            decay_mult = float(math.exp(-0.45 * (eff_ep - decay_start)))
        if max_v_pct > float(L33_STREAM_AUDIT_LIMITS["max_single_vid_share_pct"]):
            warnings.append(f"{sl}: max_vid_pct={max_v_pct:.2f}% > 1.5%")
        if max_p_pct > float(L33_STREAM_AUDIT_LIMITS["max_prefix12_share_pct"]):
            warnings.append(f"{sl}: max_pref12_pct={max_p_pct:.2f}% > 1.0%")
        if eff_ep > max_eff_ep:
            warnings.append(f"{sl}: eff_epochs={eff_ep:.2f} > {max_eff_ep:.1f} (decay_mult={decay_mult:.3f})")
        slice_reports[sl] = {
            "count": cnt,
            "unique_vids": uv,
            "max_vid_pct": round(max_v_pct, 3),
            "max_pref12_pct": round(max_p_pct, 3),
            "planned_draws": draws,
            "eff_epochs": round(eff_ep, 3),
            "epoch_decay_mult": round(decay_mult, 4),
        }

    return {"total_rows": len(rows), "slices": slice_reports, "warnings": warnings}


# ---------------------------------------------------------------------------
# L34: 8-Axis Unified Telemetry & Pareto Non-Regression Guard
# ---------------------------------------------------------------------------

class Pareto8AxisGuardV320:
    """Blocks adoption of any candidate checkpoint that improves 1 axis by sacrificing another beyond tolerance."""

    def __init__(self, tolerances: Optional[Dict[str, float]] = None):
        # Default max tolerated drop per axis (for q4_fpr, lower is better so sign is flipped internally)
        self.tolerances = {
            "core_r1": 0.004,
            "core_r05": 0.006,
            "long_sc": 0.008,
            "smooth_sc": 0.004,
            "pr_sc": 0.008,
            "q4_fpr": 0.010,   # max allowed increase in Q4 FPR
            "e1_sc": 0.003,
            "q3_safe": 0.015,
        }
        if tolerances:
            self.tolerances.update(tolerances)

    def format_panel(self, m: Dict[str, float]) -> str:
        parts = [f"{ax}={float(m.get(ax, 0.0)):.4f}" for ax in L34_PARETO_AXES]
        return "[8-Axis] " + " | ".join(parts)

    def check_adoptable(self, cand: Dict[str, float], base: Dict[str, float]) -> Tuple[bool, List[str]]:
        violations: List[str] = []
        for ax in L34_PARETO_AXES:
            if ax not in cand or ax not in base:
                continue
            tol = float(self.tolerances.get(ax, 0.01))
            c, b = float(cand[ax]), float(base[ax])
            if ax == "q4_fpr":
                if (c - b) > tol:
                    violations.append(f"{ax}: {b:.4f} -> {c:.4f} (+{c - b:.4f} > tol {tol:.4f})")
            else:
                if (b - c) > tol:
                    violations.append(f"{ax}: {b:.4f} -> {c:.4f} (-{b - c:.4f} > tol {tol:.4f})")
        return (len(violations) == 0), violations


# ---------------------------------------------------------------------------
# Train-1: Dual-Tier Functional Shield + Tail Spike Thermostat + PI Controller + Shield-PCGrad
# ---------------------------------------------------------------------------

class DualTierShieldLossV320:
    """Asymmetric Tier-1 Shield (upward-only penalty + mean/p95/max thermostat + PI weight) & Tier-2 Frontier."""

    def __init__(
        self,
        lambda_init: float = 0.25,
        lambda_min: float = 0.05,
        lambda_max: float = 2.00,
        target_spike: float = 0.08,
        kp: float = 0.30,
        ki: float = 0.05,
        margin: float = 0.05,
    ):
        self.lam = float(lambda_init)
        self.lam_min = float(lambda_min)
        self.lam_max = float(lambda_max)
        self.target_spike = float(target_spike)
        self.kp = float(kp)
        self.ki = float(ki)
        self.margin = float(margin)
        self.int_err = 0.0

    def compute_tier1_shield_loss(
        self,
        student_logits: torch.Tensor,
        anchor_logits: torch.Tensor,
        shield_mask: torch.Tensor,
        update_pi: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Penalize ONLY upward drift toward false positives on Tier-1 shield slices (CleanHU / Q3 / Q4 / E1)."""
        m = shield_mask.bool().reshape(-1)
        if not bool(m.any()):
            return student_logits.new_tensor(0.0), {"lam": self.lam, "thermostat": 0.0}
        diff = (student_logits.float().reshape(-1)[m] - anchor_logits.detach().float().reshape(-1)[m] - self.margin)
        up = F.relu(diff)  # Asymmetric: pushing clean humans cleaner has ZERO penalty!
        up2 = up * up
        mean_v = up2.mean()
        n = int(up2.numel())
        k95 = max(1, int(math.ceil(0.05 * n)))
        p95_v = torch.topk(up2, k=k95, largest=True).values.amin()
        max_v = up2.amax()
        thermostat = mean_v + 0.35 * p95_v + 0.05 * max_v

        if update_pi:
            err = float(thermostat.detach().item()) - self.target_spike
            self.int_err = float(min(5.0, max(-2.0, self.int_err + err)))
            self.lam = float(min(self.lam_max, max(self.lam_min, self.lam + self.kp * err + self.ki * self.int_err)))

        return self.lam * thermostat, {
            "lam": round(self.lam, 4),
            "thermostat": round(float(thermostat.detach().item()), 5),
            "max_up": round(float(up.detach().amax().item()), 4),
        }


class ShieldPCGradV320:
    """Module-level PCGrad projecting task gradients orthogonal to conflicting Tier-1 Shield gradients."""

    @staticmethod
    def project_task_onto_shield(
        named_params: Sequence[Tuple[str, nn.Parameter]],
        task_grads: Dict[str, torch.Tensor],
        shield_grads: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
        """In each of the 5 functional groups, remove negative-dot task gradient components against shield grads."""
        groups: Dict[str, List[str]] = collections.defaultdict(list)
        for name, p in named_params:
            if name in task_grads and name in shield_grads and p.requires_grad:
                grp = classify_tensor_soup_group(name)
                groups[grp].append(name)

        merged: Dict[str, torch.Tensor] = {}
        conflicts: Dict[str, int] = {}
        for name, g_t in task_grads.items():
            merged[name] = g_t.clone()

        for grp, names in groups.items():
            dot = 0.0
            sh_norm2 = 0.0
            for n in names:
                gt = task_grads[n].float()
                gs = shield_grads[n].float()
                dot += float((gt * gs).sum().item())
                sh_norm2 += float((gs * gs).sum().item())
            if dot < 0.0 and sh_norm2 > 1e-12:
                coeff = dot / (sh_norm2 + 1e-12)
                for n in names:
                    merged[n] = (task_grads[n].float() - coeff * shield_grads[n].float()).to(task_grads[n].dtype)
                conflicts[grp] = 1
            else:
                conflicts[grp] = 0
            # Add shield gradient after projection
            for n in names:
                merged[n] = merged[n] + shield_grads[n].to(merged[n].dtype)

        return merged, conflicts


# ---------------------------------------------------------------------------
# Arch-3+: Auxiliary Bidirectional Block-JEPA Training Loss (0 deployed bytes)
# ---------------------------------------------------------------------------

def compute_block_jepa_aux_loss(
    out_dict: Dict[str, torch.Tensor],
    span_mask: Optional[torch.Tensor] = None,
    has_span: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Self-supervised Block-JEPA regularization + H-A-H splice-seam contrast alignment (training only)."""
    if "jepa_e1" not in out_dict or "jepa_e2" not in out_dict:
        return out_dict["logit_ai_deep"].new_tensor(0.0)
    e1 = out_dict["jepa_e1"].float()  # [B, 7]
    e2 = out_dict["jepa_e2"].float()  # [B, 6]
    # Base predictability regularization on homogeneous spans (keeps predictors calibrated!)
    loss = 0.10 * (F.smooth_l1_loss(e1, torch.zeros_like(e1)) + 0.5 * F.smooth_l1_loss(e2, torch.zeros_like(e2)))

    # If exact ai_char_spans / token span_mask is present, push JEPA error higher at true H<->AI seam transitions!
    if span_mask is not None and has_span is not None and "w_blk" in out_dict:
        hs = has_span.bool().reshape(-1)
        if bool(hs.any()):
            w_blk = out_dict["w_blk"][hs].float()  # [Bh, 8, L]
            y_blk = torch.bmm(w_blk, span_mask[hs].float().unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)  # [Bh, 8]
            seam_strength = (y_blk[:, 1:] - y_blk[:, :-1]).abs()  # [Bh, 7] in [0, 1]
            has_seam = seam_strength.amax(dim=-1) > 0.25
            if bool(has_seam.any()):
                e1_h = e1[hs][has_seam]
                sm_h = seam_strength[has_seam]
                # Seam blocks should exceed non-seam blocks by margin 0.35
                seam_w = (sm_h > 0.25).float()
                non_seam_w = (sm_h <= 0.15).float()
                seam_mean = (e1_h * seam_w).sum(dim=-1) / seam_w.sum(dim=-1).clamp(min=1.0)
                non_mean = (e1_h * non_seam_w).sum(dim=-1) / non_seam_w.sum(dim=-1).clamp(min=1.0)
                loss = loss + 0.35 * F.relu(0.35 - (seam_mean - non_mean)).mean()
    return loss


# ---------------------------------------------------------------------------
# WS-2: Q-Noise Flat Basin Injector + 1-Step 4-Bit Box-Constrained Q-AWP
# ---------------------------------------------------------------------------

class QuantScaleNoiseInjectorV320:
    """WS-2: Injects 4-bit group-step matched uniform noise `U(-kappa*Delta, +kappa*Delta)` during forward only."""

    def __init__(self, gs: int = 64):
        self.gs = int(gs)
        self._saved: List[Tuple[nn.Parameter, torch.Tensor]] = []

    @torch.no_grad()
    def inject(self, model: nn.Module, kappa: float = 0.35, target_substrings: Tuple[str, ...] = (".ffn_up.", ".ffn_down.")) -> int:
        self._saved.clear()
        if kappa <= 0.0:
            return 0
        n_inj = 0
        for name, p in model.named_parameters():
            if not name.endswith(".weight") or p.ndim != 2 or p.numel() < 4096:
                continue
            if not any(s in name for s in target_substrings):
                continue
            flat = p.data.reshape(-1)
            n = flat.numel()
            pad = (-n) % self.gs
            g = F.pad(flat, (0, pad)).view(-1, self.gs) if pad else flat.view(-1, self.gs)
            # True 4-bit U4 step size: absmax / 7.0
            delta = (g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0)
            noise = (torch.rand_like(g) * 2.0 - 1.0) * (float(kappa) * delta)
            noise_flat = noise.reshape(-1)[:n].view_as(p.data)
            self._saved.append((p, noise_flat))
            p.data.add_(noise_flat)
            n_inj += 1
        return n_inj

    @torch.no_grad()
    def restore(self) -> None:
        for p, noise in self._saved:
            p.data.sub_(noise)
        self._saved.clear()


class QatBoxAwpHelperV320:
    """WS-2: 1-Step 4-bit step-box-constrained AWP (`|delta| <= box_ratio * Delta_q`) for Stage 3a QAT Tier-1 Shield."""

    def __init__(self, box_ratio: float = 0.35, gs: int = 64):
        self.box_ratio = float(box_ratio)
        self.gs = int(gs)
        self._deltas: List[Tuple[nn.Parameter, torch.Tensor]] = []

    @torch.no_grad()
    def perturb(self, model: nn.Module, target_substrings: Tuple[str, ...] = (".ffn_up.", ".ffn_down.")) -> int:
        self._deltas.clear()
        if self.box_ratio <= 0.0:
            return 0
        n_p = 0
        for name, p in model.named_parameters():
            if p.grad is None or not name.endswith(".weight") or p.ndim != 2 or p.numel() < 4096:
                continue
            if not any(s in name for s in target_substrings):
                continue
            flat = p.data.reshape(-1)
            n = flat.numel()
            pad = (-n) % self.gs
            g = F.pad(flat, (0, pad)).view(-1, self.gs) if pad else flat.view(-1, self.gs)
            lim = (g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0) * self.box_ratio
            lim_full = lim.expand_as(g).reshape(-1)[:n].view_as(p.data)
            delta = (torch.sign(p.grad.detach()) * lim_full).to(dtype=p.dtype)
            p.data.add_(delta)
            self._deltas.append((p, delta))
            n_p += 1
        return n_p

    @torch.no_grad()
    def restore(self) -> None:
        for p, d in self._deltas:
            p.data.sub_(d)
        self._deltas.clear()


# ---------------------------------------------------------------------------
# Train-4: DC-Free QAT Orthogonal Gradient Projector
# ---------------------------------------------------------------------------

class DCFreeQatProjectorV320:
    """Projects weight gradients orthogonal to cached layer input mean `mu_x` so QAT updates induce 0 DC drift."""

    def __init__(self, mu_x_by_weight_key: Dict[str, torch.Tensor]):
        self.u_hat: Dict[str, torch.Tensor] = {}
        for k, mu in mu_x_by_weight_key.items():
            v = mu.detach().float().reshape(-1)
            nrm = float(v.norm().item())
            if nrm > 1e-6:
                self.u_hat[k] = v / nrm

    @torch.no_grad()
    def project_grads_inplace(self, model: nn.Module) -> int:
        """For each 2D weight `[d_out, d_in]`, remove component `(g @ u) u^T` along `u = mu_x / ||mu_x||`."""
        n_proj = 0
        for name, p in model.named_parameters():
            if p.grad is None or name not in self.u_hat or p.ndim != 2:
                continue
            u = self.u_hat[name].to(device=p.grad.device, dtype=torch.float32)
            if u.numel() != p.grad.shape[1]:
                continue
            gf = p.grad.detach().float()
            proj = torch.mv(gf, u)  # [d_out]
            gf.sub_(torch.outer(proj, u))
            p.grad.copy_(gf.to(dtype=p.grad.dtype))
            n_proj += 1
        return n_proj


# ---------------------------------------------------------------------------
# L37: Robust EVT Trimmed Q3 Threshold + `z_thr - q_ood_raw <= 0.75` Guard
# ---------------------------------------------------------------------------

def robust_evt_q3_threshold_v320(
    z_q3_sorted_desc: np.ndarray,
    q_ood_raw: float,
    q3_fpr_cap: float = float(L37_CALIBRATION_LIMITS["q3_fpr_cap"]),
    max_gap_over_ood: float = float(L37_CALIBRATION_LIMITS["max_z_thr_minus_q_ood"]),
    q3_shas_sorted_desc: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """L37 robust EVT Q3 threshold preventing 1-2 isolated outliers from hijacking z_thr (as in Apex-Prime 4.032)."""
    z = np.asarray(z_q3_sorted_desc, dtype=np.float64).reshape(-1)
    n = int(len(z))
    if n < 10:
        return {
            "q3_safe_thr": -30.0,
            "q3_n": n,
            "z_thr_minus_q_ood": 0.0,
            "l37_gap_ok": True,
            "suspect_outliers": [],
        }

    k_allow = int(math.floor(n * q3_fpr_cap))
    idx = min(k_allow, n - 1)
    exact_stat = float(z[idx]) + 1e-4

    # Detect isolated extreme top outliers via robust IQR/MAD jump over order statistic
    med = float(np.median(z))
    mad = max(0.15, float(np.median(np.abs(z - med))) * 1.4826)
    gap_top = float(z[0] - z[idx]) if idx > 0 else (float(z[0] - z[1]) if n >= 2 else 0.0)
    suspect_outliers: List[Dict[str, Any]] = []
    for i in range(min(5, n)):
        if float(z[i] - med) > 4.0 * mad and float(z[i] - q_ood_raw) > max_gap_over_ood:
            suspect_outliers.append(
                {
                    "rank": i,
                    "z": round(float(z[i]), 4),
                    "sha16": str(q3_shas_sorted_desc[i]) if (q3_shas_sorted_desc and i < len(q3_shas_sorted_desc)) else "",
                }
            )

    if idx > 0 and gap_top > 1.0:
        q3_safe_thr = exact_stat + 0.18
    elif idx == 0 and n >= 2 and gap_top > 1.1:
        q3_safe_thr = float(z[1]) + 0.28
    else:
        tail_gap = float(z[idx] - z[min(idx + 3, n - 1)])
        evd_pad = min(0.35, max(0.15, 0.35 * tail_gap)) if q3_fpr_cap <= 0.01 else 0.0
        q3_safe_thr = exact_stat + evd_pad

    z_thr_eff = max(float(q_ood_raw), float(q3_safe_thr))
    gap_over_ood = float(z_thr_eff - float(q_ood_raw))
    return {
        "q3_safe_thr": round(float(q3_safe_thr), 4),
        "z_thr_eff": round(float(z_thr_eff), 4),
        "q_ood_raw": round(float(q_ood_raw), 4),
        "z_thr_minus_q_ood": round(gap_over_ood, 4),
        "l37_gap_ok": bool(gap_over_ood <= max_gap_over_ood + 1e-6),
        "q3_n": n,
        "k_allow": k_allow,
        "suspect_outliers": suspect_outliers,
    }
