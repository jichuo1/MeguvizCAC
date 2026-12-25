# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.3.0 P1 Zero-Poisoning Heterogeneous Dual-Bridge Trainer & OOF Exporter.

Supports both heterogeneous Bridge families seamlessly (Local RTX 4060 Ti 16GB & Colab L4 24GB):
  1. `jhu-clsp/mmBERT-base` (307M, 22L H=768 ModernBERT RoPE, 1800+ langs, max_len=512)
  2. `BAAI/bge-m3`          (568M, 24L H=1024 XLM-RoBERTa, 100+ langs, max_len=512)

Core Zero-Poisoning Scientific Mechanisms:
  - Starts from CLEAN pretrained HF backbone (zero stale pre-Pack-K..Q head/emb64 poison!).
  - LP-FT (Phase 1 frozen-backbone warmup -> Phase 2 LLRD Full-FT + L2-SP anchor to theta_0).
  - 5-Head Disentangled Architecture:
      (1) AI Head (3-Stat Pool + Span-Peak MIL stats -> calibrated AI logit)
      (2) Promo Head (disentangled u_pr -> Promo logit) + Conditional U-HSIC (u_ai perp u_pr | y_ai)
      (3) 8-Class Auxiliary Subtype Head (`y_sub8 in 0..7`) -> breaks binary DKD/RLD degeneracy!
      (4) Clean 128-d L2-Normalized Semantic Manifold (`emb128`) trained via DeTeCtive multi-level contrastive loss!
      (5) H7 Deliberation Head aligned to SenseNova-Loop-9B `h7_delta_t` on detox-verified replay rows ONLY.
  - Detox-Gated Replay Anchor: consumes Stage 0 (Hunyuan-80B + Qwen3.5-35B) + Stage 1B (8B) + Stage 2 (2B)
    logits STRICTLY on verified non-flipped pre-v1.8.4 rows (`has_st == 1`), with One-Way Margin-Preserving Gate!
  - Online E1 Anti-Shortcut Perturbation + Online Synthetic H-A / H-A-H Hybrid Splice Augmentation!
  - Strict 2-Fold Video-Grouped OOF Mode (`--oof-split 0|1|both`) so EVERY training row receives
    100% Out-Of-Fold calibrated logits, sub8 probabilities, and clean 128-d semantic embeddings!
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import gc
import gzip
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

# Avoid tokenizer thread deadlocks on Windows/Linux
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _ddp_info() -> Tuple[bool, int, int, int]:
    if dist.is_available() and dist.is_initialized():
        return True, dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", 0))
    return False, 0, 1, 0

_REPLY_PREFIXES = ("@路人甲 ", "@网友B ", "@某用户：", "@UP主 ")
_TRAILING_MENTIONS = (" @好友", " @路人", " @UP主")
_DOGE_TAGS = ("[doge]", "[吃瓜]", "[笑哭]", "[捂脸]", "[思考]")

# Exact v3.0.0 cleaning actions where ground-truth y_ai or y_pr changed relative to clean336k.
# Used by BOTH bridge training (force has_st=0) and student training (mask legacy 28B OOF caches)
# so stale pre-cleaning logits can NEVER pull Rubric v3.0 corrected samples backward!
V300_FLIPPED_ACTIONS = frozenset(
    {
        "flipped_ai_to_human",
        "flipped_hu_to_ai",
        "flipped_q2_to_pure_ai",
        "flipped_q3_to_human",
        "flipped_to_q2_ai_promo",
        "reassigned_ai_to_non_ai_promo_H5",
        "reassigned_ai_to_non_ai_promo_H6",
    }
)


def resolve_dataset_file(data_dir: Path, v300_name: str, v230_name: str, explicit: str = "") -> Path:
    """Resolve explicit path -> v300 clean filename -> legacy v230 filename."""
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            cand = data_dir / p
            p = cand if cand.is_file() else p
        assert p.is_file(), f"Explicit dataset file not found: {p}"
        return p
    p3 = data_dir / v300_name
    if p3.is_file():
        return p3
    return data_dir / v230_name


_SINGLE_EMOJIS_V310 = ("😊", "🐧", "✨", "🔥", "🎉", "💡", "👍", "😂")
_ALL_PUNCT_SPACE_RE = re.compile(r"[，,。！？!?;；：:、]+")


def apply_e1_aug(text: str, rng: random.Random) -> str:
    """v3.1.0-Apex-Prime Rubric v3.0 / E1-v2 strengthened perturbation (>=96% post-canonicalize non-identity!):
    - Zero stripped dead-gradient (Q7/Ch3.1)
    - Explicit 24% `all_punct_to_space` + 18% `comma_to_space` + 26% terminal punct + 16% `append_single_emoji`
      + 10% `append_doge` + 6% trailing mention!
    """
    t = text
    r = rng.random()
    if r < 0.26:
        if len(t) > 6 and t[-1] in ("。", ".", "！", "!", "？", "?"):
            t = t[:-1]
        elif len(t) > 3:
            t = t + "。"
        else:
            t = t + rng.choice(_DOGE_TAGS)
    elif r < 0.50:
        t_sp = re.sub(r" {2,}", " ", _ALL_PUNCT_SPACE_RE.sub(" ", t)).strip()
        if t_sp != t and len(t_sp) >= 3:
            t = t_sp
        elif len(t) > 3:
            t = t + "。"
        else:
            t = t + rng.choice(_DOGE_TAGS)
    elif r < 0.68:
        if "，" in t or "," in t:
            t = re.sub(r" {2,}", " ", t.replace("，", " ", 6).replace(",", " ", 6)).strip()
        elif len(t) > 6 and t[-1] in ("。", ".", "！", "!", "？", "?"):
            t = t[:-1]
        elif len(t) > 3:
            t = t + "。"
        else:
            t = t + rng.choice(_DOGE_TAGS)
    elif r < 0.84:
        sep = " " if rng.random() < 0.5 else ""
        t = t.rstrip() + sep + rng.choice(_SINGLE_EMOJIS_V310)
    elif r < 0.94:
        t = t + rng.choice(_DOGE_TAGS)
    else:
        t = t + rng.choice(_TRAILING_MENTIONS)
    return t


def load_jsonl_gz(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_binary_metrics(scores: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    order = np.argsort(-scores)
    y = labels[order]
    n_pos = int((y >= 0.5).sum())
    n_neg = int((y < 0.5).sum())
    if n_pos == 0 or n_neg == 0:
        return {"roc_auc": 0.0, "pr_auc": 0.0, "r_at_fpr1pct": 0.0, "r_at_fpr05pct": 0.0}
    tp = np.cumsum(y >= 0.5)
    fp = np.cumsum(y < 0.5)
    tpr = tp / float(n_pos)
    fpr = fp / float(n_neg)
    prec = tp / np.maximum(1, tp + fp)
    roc_auc = float(np.trapezoid(tpr, fpr))
    # PR-AUC
    pr_auc = float(np.sum(np.diff(np.concatenate([[0.0], tpr])) * prec))
    idx1 = np.searchsorted(fpr, 0.01, side="right") - 1
    r1 = float(tpr[max(0, min(len(tpr) - 1, idx1))]) if idx1 >= 0 else 0.0
    idx05 = np.searchsorted(fpr, 0.005, side="right") - 1
    r05 = float(tpr[max(0, min(len(tpr) - 1, idx05))]) if idx05 >= 0 else 0.0
    return {
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "r_at_fpr1pct": round(r1, 5),
        "r_at_fpr05pct": round(r05, 5),
    }


def unbiased_hsic_linear(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Centered linear cross-covariance proxy for conditional HSIC (safe for mini-batches, zero NaN)."""
    if u.shape[0] < 6:
        return u.new_tensor(0.0)
    u_c = u - u.mean(dim=0, keepdim=True)
    v_c = v - v.mean(dim=0, keepdim=True)
    u_n = F.normalize(u_c, dim=-1, eps=1e-6)
    v_n = F.normalize(v_c, dim=-1, eps=1e-6)
    cov = (u_n.transpose(0, 1) @ v_n) / float(u.shape[0])
    return (cov * cov).mean()


def detective_multilevel_contrastive(emb: torch.Tensor, y_sub8: torch.Tensor, y_ai_bin: torch.Tensor, temp: float = 0.12) -> torch.Tensor:
    """DeTeCtive (NeurIPS 2024) 2-level hierarchical SupCon loss on L2-normalized emb128:
      Level 1: Exact subtype match (y_sub8 == y_sub8, excluding T2=7)
      Level 2: Binary class match (AI vs Human, excluding T2=7)
    """
    valid = y_sub8 != 7
    if int(valid.sum().item()) < 8:
        return emb.new_tensor(0.0)
    z = emb[valid]
    s8 = y_sub8[valid]
    yb = y_ai_bin[valid]
    B = z.shape[0]
    sim = (z @ z.transpose(0, 1)) / temp
    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    sim_masked = sim.masked_fill(eye, -1e4)
    log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)

    loss_total = emb.new_tensor(0.0)
    # Level 1: exact subtype
    m1 = (s8.unsqueeze(0) == s8.unsqueeze(1)) & (~eye)
    cnt1 = m1.sum(dim=1)
    has1 = cnt1 > 0
    if bool(has1.any()):
        l1 = -(log_prob[has1] * m1[has1].float()).sum(dim=1) / cnt1[has1].float()
        loss_total = loss_total + 0.65 * l1.mean()

    # Level 2: binary AI vs Human
    m2 = (yb.unsqueeze(0) == yb.unsqueeze(1)) & (~eye)
    cnt2 = m2.sum(dim=1)
    has2 = cnt2 > 0
    if bool(has2.any()):
        l2 = -(log_prob[has2] * m2[has2].float()).sum(dim=1) / cnt2[has2].float()
        loss_total = loss_total + 0.35 * l2.mean()
    return loss_total


def _procrustes_rotation_fit(src_fit: np.ndarray, ref_fit: np.ndarray) -> np.ndarray:
    """Zero-leakage Orthogonal Procrustes rotation Q (128x128) mapping src_fit -> ref_fit strictly on cal_fit.
    Solves min_{Q^T Q = I} ||src_fit @ Q - ref_fit||_F via SVD of (src_fit^T @ ref_fit).
    """
    a = np.asarray(src_fit, dtype=np.float64)
    b = np.asarray(ref_fit, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape or a.shape[0] < 16:
        return np.eye(a.shape[-1] if a.ndim == 2 else 128, dtype=np.float32)
    m = a.T @ b
    u, _, vt = np.linalg.svd(m, full_matrices=False)
    q = (u @ vt).astype(np.float32)
    return q


def _apply_procrustes_fp16(emb: np.ndarray, q: np.ndarray) -> np.ndarray:
    out = emb.astype(np.float32) @ q
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    out = out / np.maximum(norms, 1e-6)
    return out.astype(np.float16)


def _atomic_savez_compressed(path: Path, **arrays: Any) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _backbone_text_config(backbone: nn.Module) -> Any:
    cfg = getattr(backbone, "config", None)
    return getattr(cfg, "text_config", cfg)


def _infer_backbone_devices(backbone: nn.Module, fallback: torch.device) -> Tuple[torch.device, torch.device]:
    """Return (input_embed_device, last_output_device) for single-GPU or multi-GPU device_map='balanced'."""
    dmap = getattr(backbone, "hf_device_map", None)
    if not isinstance(dmap, dict) or not dmap:
        try:
            p0 = next(backbone.parameters())
            return p0.device, p0.device
        except StopIteration:
            return fallback, fallback

    def _to_dev(v: Any) -> Optional[torch.device]:
        if isinstance(v, int):
            return torch.device(f"cuda:{v}")
        if isinstance(v, torch.device):
            return v
        if isinstance(v, str) and v not in ("cpu", "disk", "meta"):
            return torch.device(f"cuda:{v}" if v.isdigit() else v)
        return None

    # Find embedding device
    emb_dev = None
    for k, v in dmap.items():
        if any(t in k for t in ("embed_tokens", "tok_embeddings", "embeddings", "wte")):
            d = _to_dev(v)
            if d is not None:
                emb_dev = d
                break
    # Find last layer / final norm device
    head_dev = None
    for k, v in dmap.items():
        if k.endswith(("norm", "final_layernorm", "ln_f", "hyper_connection_mixer")) or k in ("norm", "final_layernorm", "hyper_connection_mixer"):
            d = _to_dev(v)
            if d is not None:
                head_dev = d
    if head_dev is None:
        gpu_devs = [_to_dev(v) for v in dmap.values() if _to_dev(v) is not None]
        if gpu_devs:
            head_dev = gpu_devs[-1]
    if emb_dev is None:
        gpu_devs = [_to_dev(v) for v in dmap.values() if _to_dev(v) is not None]
        emb_dev = gpu_devs[0] if gpu_devs else fallback
    return emb_dev, (head_dev or fallback)


class PrismBridgeV230(nn.Module):
    def __init__(
        self,
        model_name: str,
        emb_dim: int = 128,
        grad_ckpt: bool = True,
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        load_in_4bit: bool = False,
        trust_remote_code: bool = False,
        attn_impl: str = "auto",
        fp32: bool = False,
        device_map: str = "none",
        max_gpu_gib: int = 41,
        revision: str = "",
        gte_no_unpad: bool = False,
    ):
        super().__init__()
        self.model_name = model_name
        self.use_lora = bool(use_lora)
        self.load_in_4bit = bool(load_in_4bit)
        self.fp32 = bool(fp32)
        self.device_map_mode = str(device_map or "none")
        if self.load_in_4bit:
            assert self.use_lora, "--load-in-4bit requires --use-lora"
        ml = model_name.lower()
        self.is_causal = any(k in ml for k in ("qwen", "llama", "mistral", "gemma", "deepseek", "glm", "internlm", "minicpm", "hunyuan"))

        cfg_kw: Dict[str, Any] = {"trust_remote_code": bool(trust_remote_code)}
        if revision:
            cfg_kw["revision"] = revision
        cfg = AutoConfig.from_pretrained(model_name, **cfg_kw)
        if gte_no_unpad:
            if hasattr(cfg, "unpad_inputs"):
                cfg.unpad_inputs = False
            if hasattr(cfg, "use_memory_efficient_attention"):
                cfg.use_memory_efficient_attention = False

        load_kw: Dict[str, Any] = {"trust_remote_code": bool(trust_remote_code), "config": cfg, "use_kernels": False}
        if revision:
            load_kw["revision"] = revision

        # Resolve optimal model-specific attention backend
        resolved_attn = attn_impl
        if resolved_attn == "auto":
            if "deberta" in ml or self.fp32:
                resolved_attn = "eager"
            elif "gemma2" in ml or "gemma-2" in ml:
                try:
                    import flash_attn  # noqa: F401
                    resolved_attn = "flash_attention_2"
                except Exception:
                    resolved_attn = "eager"
            else:
                resolved_attn = "sdpa"
        if torch.cuda.is_available() and resolved_attn and resolved_attn != "default":
            load_kw["attn_implementation"] = resolved_attn

        if self.load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            load_kw["device_map"] = {"": 0}
        elif self.device_map_mode == "balanced" and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            load_kw["dtype"] = torch.float32 if self.fp32 else torch.bfloat16
            if getattr(cfg, "model_type", "") == "qwen4_moe":
                from accelerate import init_empty_weights
                n_gpus = torch.cuda.device_count()
                with init_empty_weights():
                    _tmp_m = AutoModel.from_config(cfg, trust_remote_code=bool(trust_remote_code))
                dmap_q4: Dict[str, Any] = {}
                for rn, _ in _tmp_m.named_children():
                    if rn != "language_model":
                        dmap_q4[rn] = "cpu"
                lm_m = _tmp_m.language_model
                n_ly = len(lm_m.layers)
                for cn, _ in lm_m.named_children():
                    if cn == "layers":
                        continue
                    dmap_q4[f"language_model.{cn}"] = (n_gpus - 1) if ("mixer" in cn or "norm" in cn) else 0
                for li, lyr in enumerate(lm_m.layers):
                    dev_i = min(n_gpus - 1, (li * n_gpus) // max(1, n_ly))
                    if hasattr(lyr, "ple"):
                        for ln, lsub in lyr.named_children():
                            if ln == "ple":
                                for pn, psub in lsub.named_children():
                                    if "embedding" in pn and hasattr(psub, "ngram_embedding"):
                                        dmap_q4[f"language_model.layers.{li}.ple.{pn}.ngram_embedding"] = "cpu"
                                        for gn, _ in psub.named_children():
                                            if gn != "ngram_embedding":
                                                dmap_q4[f"language_model.layers.{li}.ple.{pn}.{gn}"] = dev_i
                                        for bn, _ in psub.named_buffers(recurse=False):
                                            dmap_q4[f"language_model.layers.{li}.ple.{pn}.{bn}"] = dev_i
                                    else:
                                        dmap_q4[f"language_model.layers.{li}.ple.{pn}"] = "cpu" if "embedding" in pn else dev_i
                            else:
                                dmap_q4[f"language_model.layers.{li}.{ln}"] = dev_i
                    else:
                        dmap_q4[f"language_model.layers.{li}"] = dev_i
                del _tmp_m
                load_kw["device_map"] = dmap_q4
                load_kw["low_cpu_mem_usage"] = True
                print(
                    f"[PrismBridge-Qwen4Map] Explicit {n_gpus}-GPU balanced map: 100% of {n_ly} layers on CUDA, ONLY PLE embedding table on CPU!",
                    flush=True,
                )
            else:
                load_kw["device_map"] = "balanced"
                mm: Dict[Any, str] = {i: f"{int(max_gpu_gib)}GiB" for i in range(torch.cuda.device_count())}
                mm["cpu"] = "160GiB"
                load_kw["max_memory"] = mm
                load_kw["low_cpu_mem_usage"] = True
        elif self.use_lora and torch.cuda.is_available() and (not self.fp32):
            load_kw["dtype"] = torch.bfloat16
        elif self.fp32:
            load_kw["dtype"] = torch.float32

        def _load_backbone(kw: Dict[str, Any]) -> nn.Module:
            try:
                return AutoModel.from_pretrained(model_name, **kw)
            except (TypeError, ValueError) as exc:
                kw2 = dict(kw)
                if "use_kernels" in str(exc):
                    kw2.pop("use_kernels", None)
                if "dtype" in kw2:
                    kw2["torch_dtype"] = kw2.pop("dtype")
                try:
                    return AutoModel.from_pretrained(model_name, **kw2)
                except (TypeError, ValueError):
                    kw2.pop("use_kernels", None)
                    if kw2.get("attn_implementation") == "flash_attention_2":
                        kw2["attn_implementation"] = "eager"
                        return AutoModel.from_pretrained(model_name, **kw2)
                    kw2.pop("attn_implementation", None)
                    return AutoModel.from_pretrained(model_name, **kw2)
            except ImportError:
                if kw.get("attn_implementation") == "flash_attention_2":
                    kw2 = dict(kw)
                    kw2["attn_implementation"] = "eager"
                    return _load_backbone(kw2)
                raise

        loaded = _load_backbone(load_kw)
        # Hard-disable transformers >=5.x hub_kernels remote xet downloads on .train()/.eval()!
        if hasattr(loaded, "_use_kernels"):
            loaded._use_kernels = False
        if hasattr(loaded, "language_model") and hasattr(loaded.language_model, "_use_kernels"):
            loaded.language_model._use_kernels = False
        # Unwrap native multimodal containers (e.g. Qwen3.5-35B-A3B / Qwen4-35B-A3B) to pure text backbone!
        if hasattr(loaded, "language_model") and isinstance(loaded.language_model, nn.Module):
            dmap_full = getattr(loaded, "hf_device_map", None)
            if hasattr(loaded, "visual"):
                delattr(loaded, "visual")
            if hasattr(loaded, "vision_tower"):
                delattr(loaded, "vision_tower")
            self.backbone = loaded.language_model
            if isinstance(dmap_full, dict) and not getattr(self.backbone, "hf_device_map", None):
                sub_map = {}
                for k, v in dmap_full.items():
                    if k.startswith("language_model."):
                        sub_map[k[len("language_model."):]] = v
                    elif not k.startswith(("visual", "vision_tower")):
                        sub_map[k] = v
                self.backbone.hf_device_map = sub_map
            del loaded
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[PrismBridge-TextUnwrap] Extracted pure .language_model backbone from multimodal {model_name} (dropped vision tower)", flush=True)
        else:
            self.backbone = loaded

        # Materialize Qwen4 PLE ngram_embedding permanently on real CPU RAM & strip accelerate's GPU-onload hook!
        # modeling_qwen4_moe.py natively executes `ngram_embedding(ngram_ids.to(cpu)).to(cuda)` with 0 GiB GPU VRAM!
        if getattr(cfg, "model_type", "") == "qwen4_moe":
            from accelerate.hooks import remove_hook_from_module
            from accelerate.utils.modeling import set_module_tensor_to_device

            n_ple_cpu = 0
            for mn, mm_sub in list(self.backbone.named_modules()):
                if "ngram_embedding" in mn:
                    hk = getattr(mm_sub, "_hf_hook", None)
                    if hk is not None and getattr(hk, "weights_map", None) is not None:
                        wmap = hk.weights_map
                        pref = getattr(wmap, "prefix", "")
                        for k_w in list(wmap.keys()):
                            k_local = k_w[len(pref):] if (pref and k_w.startswith(pref)) else k_w
                            w_cpu = wmap[k_local]
                            if w_cpu.device.type != "cpu":
                                w_cpu = w_cpu.to("cpu")
                            set_module_tensor_to_device(mm_sub, k_local, "cpu", value=w_cpu)
                            n_ple_cpu += 1
                    if hk is not None:
                        remove_hook_from_module(mm_sub, recurse=False)
                    # Also ensure any non-meta params/buffers directly on ngram_embedding live on CPU
                    for pn_sub, p_sub in list(mm_sub.named_parameters(recurse=False)):
                        if p_sub.device.type == "cuda":
                            set_module_tensor_to_device(mm_sub, pn_sub, "cpu", value=p_sub.detach().cpu())
                elif "ple_embedding" in mn:
                    # Keep ple_embedding's tiny hash buffers on GPU 0 alongside input_ids
                    for bn_sub, b_sub in list(mm_sub.named_buffers(recurse=False)):
                        if b_sub.device.type != "cuda" and torch.cuda.is_available():
                            mm_sub.register_buffer(bn_sub, b_sub.to("cuda:0"))
            print(
                f"[PrismBridge-Qwen4PLE] Materialized {n_ple_cpu} PLE ngram_embedding tensor(s) permanently on CPU RAM (0 GiB GPU VRAM)!",
                flush=True,
            )

        tcfg = _backbone_text_config(self.backbone)
        if hasattr(self.backbone.config, "use_cache"):
            self.backbone.config.use_cache = False
        if hasattr(tcfg, "use_cache"):
            tcfg.use_cache = False
        if self.load_in_4bit:
            from peft import prepare_model_for_kbit_training

            self.backbone = prepare_model_for_kbit_training(self.backbone, use_gradient_checkpointing=bool(grad_ckpt))
        elif grad_ckpt and hasattr(self.backbone, "gradient_checkpointing_enable"):
            try:
                self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.backbone.gradient_checkpointing_enable()
        if self.use_lora:
            from peft import LoraConfig, get_peft_model

            if hasattr(self.backbone, "enable_input_require_grads"):
                self.backbone.enable_input_require_grads()
            # Auto-detect exact Linear leaf names across Qwen3, Qwen3.5/Qwen4 (Gated DeltaNet + QSA + Shared Expert), Gemma2, GLM4!
            # Deliberately EXCLUDES MoE router gates ("gate", "shared_expert_gate") and 3D fused routed experts!
            cand_mods = (
                "q_proj", "k_proj", "v_proj", "o_proj",
                "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
                "gate_proj", "up_proj", "down_proj", "gate_up_proj", "qkv_proj",
                "query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h",
            )
            # Only exclude CPU-offloaded modules (e.g. Qwen4 PLE table) when hf_device_map has already placed layers on CUDA;
            # on single-GPU loads (device_map=None), the entire backbone starts on CPU before .to(device) after __init__!
            has_cuda_map = bool(getattr(self.backbone, "hf_device_map", None)) and any(
                p.device.type == "cuda" for p in self.backbone.parameters()
            )
            leaf_names = {
                n.split(".")[-1]
                for n, m in self.backbone.named_modules()
                if (isinstance(m, nn.Linear) or m.__class__.__name__ in ("Linear4bit", "Linear8bitLt"))
                and (
                    (not has_cuda_map)
                    or all(p.device.type == "cuda" for p in m.parameters(recurse=False))
                )
            }
            matched_mods = [c for c in cand_mods if c in leaf_names]
            assert matched_mods, f"No matching LoRA Linear target modules found in {model_name}; leaves={sorted(leaf_names)[:30]}"
            lcfg = LoraConfig(
                r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                target_modules=matched_mods,
                bias="none",
            )
            self.backbone = get_peft_model(self.backbone, lcfg)
            n_tr = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
            n_all = sum(p.numel() for p in self.backbone.parameters())
            print(
                f"[PrismBridge-LoRA] attn={resolved_attn} dmap={self.device_map_mode} 4bit={self.load_in_4bit} r={lora_r} alpha={lora_alpha} "
                f"targets={matched_mods} trainable_bb={n_tr:,}/{n_all:,} ({100.0*n_tr/max(1,n_all):.2f}%)",
                flush=True,
            )
        H = int(getattr(tcfg, "hidden_size"))
        self.hidden_size = H
        self.num_hidden_layers = int(getattr(tcfg, "num_hidden_layers", 24))
        self.is_sharded = bool(self.load_in_4bit or (self.device_map_mode == "balanced" and getattr(self.backbone, "hf_device_map", None)))
        self.emb_dev, self.head_dev = _infer_backbone_devices(self.backbone, torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))

        self.ln_cls = nn.LayerNorm(H)
        self.ln_mean = nn.LayerNorm(H)
        self.ln_attn = nn.LayerNorm(H)
        self.attn_pool_w = nn.Linear(H, 1)

        # Span-level MIL probe on token states (detects AI core inside hybrid/long comments!)
        self.span_dw = nn.Conv1d(H, H // 4, kernel_size=7, padding=3)
        self.span_logit = nn.Linear(H // 4, 1)

        # Orthogonal dual-axis projections (subspace disentanglement for Q2/Q3!)
        self.proj_ai = nn.Linear(3 * H, 384)
        self.proj_pr = nn.Linear(3 * H, 256)

        self.ai_head = nn.Sequential(
            nn.LayerNorm(384 + 3),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(384 + 3, 1),
        )
        self.pr_head = nn.Sequential(
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 1),
        )
        self.sub8_head = nn.Sequential(
            nn.LayerNorm(3 * H),
            nn.Linear(3 * H, 384),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(384, 8),
        )
        self.emb128_head = nn.Sequential(
            nn.LayerNorm(3 * H),
            nn.Linear(3 * H, 384),
            nn.GELU(),
            nn.Linear(384, emb_dim),
        )
        self.h7_head = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, freeze_backbone: bool = False) -> Dict[str, torch.Tensor]:
        # Pass use_cache=False, output_hidden_states=False so 40-layer MoE/LLM models never waste VRAM on KV or hidden stacks!
        bb_kw: Dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
        if self.is_causal:
            bb_kw["use_cache"] = False
            bb_kw["output_hidden_states"] = False
        if freeze_backbone:
            with torch.no_grad():
                try:
                    out = self.backbone(**bb_kw)
                except TypeError:
                    out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            h = out.last_hidden_state.detach()
        else:
            try:
                out = self.backbone(**bb_kw)
            except TypeError:
                out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            h = out.last_hidden_state  # [B, L, H]
        head_dev = self.ln_cls.weight.device
        if h.device != head_dev:
            h = h.to(head_dev)
        if attention_mask.device != head_dev:
            attention_mask = attention_mask.to(head_dev)
        if not torch.is_autocast_enabled():
            h = h.to(self.ln_cls.weight.dtype)
        m = attention_mask.unsqueeze(-1).to(h.dtype)  # [B, L, 1]
        denom = m.sum(dim=1).clamp(min=1.0)

        if self.is_causal:
            last_idx = (attention_mask.sum(dim=1) - 1).clamp(min=0)
            h_cls = self.ln_cls(h[torch.arange(h.size(0), device=h.device), last_idx])
        else:
            h_cls = self.ln_cls(h[:, 0, :])
        h_mean = self.ln_mean((h * m).sum(dim=1) / denom)
        a_logits = self.attn_pool_w(h) + (1.0 - m) * (-1e4)
        a_w = F.softmax(a_logits, dim=1) * m
        h_attn = self.ln_attn((a_w * h).sum(dim=1))
        pooled = torch.cat([h_cls, h_mean, h_attn], dim=-1)  # [B, 3H]

        # Span MIL stats: length-normalized LogSumExp + peak + spread
        sp = F.silu(self.span_dw((h * m).transpose(1, 2)).transpose(1, 2)) * m
        z_j = self.span_logit(sp).squeeze(-1)  # [B, L]
        m1 = attention_mask.to(h.dtype)
        tau = 0.8
        zm = (z_j / tau) + (1.0 - m1) * (-1e4)
        zmax = zm.amax(dim=1, keepdim=True)
        z_lse = tau * (zmax + torch.log(((torch.exp(zm - zmax) * m1).sum(dim=1, keepdim=True) / denom).clamp(min=1e-6)))
        z_peak = (z_j + (1.0 - m1) * (-1e4)).amax(dim=1, keepdim=True)
        z_min = (z_j + (1.0 - m1) * (1e4)).amin(dim=1, keepdim=True)
        z_spread = (z_peak - z_min).clamp(0.0, 20.0)
        span_stats = torch.cat([z_lse, z_peak, z_spread], dim=-1)

        u_ai = self.proj_ai(pooled)
        u_pr = self.proj_pr(pooled)
        logit_ai = self.ai_head(torch.cat([u_ai, span_stats], dim=-1)).squeeze(-1)
        logit_pr = self.pr_head(u_pr).squeeze(-1)
        logit_sub8 = self.sub8_head(pooled)
        emb128 = F.normalize(self.emb128_head(pooled).float(), dim=-1, eps=1e-6)
        pred_h7 = self.h7_head(u_ai).squeeze(-1)

        return {
            "logit_ai": logit_ai,
            "logit_pr": logit_pr,
            "logit_sub8": logit_sub8,
            "emb128": emb128,
            "pred_h7": pred_h7,
            "u_ai": u_ai,
            "u_pr": u_pr,
            "z_span": z_j,
        }


class BridgeDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        train: bool = True,
        e1_aug_p: float = 0.22,
        splice_p: float = 0.08,
        seed: int = 2026230,
    ):
        self.rows = rows
        self.train = train
        self.e1_aug_p = e1_aug_p
        self.splice_p = splice_p
        self.rng = random.Random(seed)
        # Pre-index clean human & stealth/AI pools (expanded [15, 420] for dual-regime short+long splicing!)
        if self.train:
            self.hu_idx = [i for i, r in enumerate(rows) if int(r.get("is_soft_t2", 0)) == 0 and float(r.get("y_ai", 0.0)) < 0.5 and 15 <= len(r["text"]) <= 420]
            self.hu_short_idx = [i for i in self.hu_idx if 15 <= len(rows[i]["text"]) <= 95] or self.hu_idx
            self.hu_long_idx = [i for i in self.hu_idx if 140 <= len(rows[i]["text"]) <= 420] or self.hu_idx
            self.ai_idx = [i for i, r in enumerate(rows) if int(r.get("is_soft_t2", 0)) == 0 and float(r.get("y_ai", 0.0)) >= 0.5 and 35 <= len(r["text"]) <= 380]
        else:
            self.hu_idx = []
            self.hu_short_idx = []
            self.hu_long_idx = []
            self.ai_idx = []

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        text = r["text"]
        y_ai = float(r.get("y_ai", 0.0))
        is_soft = int(r.get("is_soft_t2", 0))
        has_pr = int(r.get("has_pr", 0))
        y_pr = float(r.get("y_pr", 0.0))
        sub8 = int(r.get("y_sub8", 0))
        has_st = int(r.get("has_st", 0))
        # v3.0.0 Rubric purity guard: NEVER replay stale pre-cleaning t_ai_s012 / t_pr_s012 on flipped rows!
        if str(r.get("v300_clean_action", "")) in V300_FLIPPED_ACTIONS:
            has_st = 0
        t_ai = float(r.get("t_ai_s012", 0.0))
        t_pr = float(r.get("t_pr_s012", 0.0))
        h7 = float(r.get("h7_delta_t", 0.0))
        is_q3 = 1 if (has_pr == 1 and y_pr >= 0.5 and y_ai < 0.5 and is_soft == 0) else 0
        is_q2 = 1 if (has_pr == 1 and y_pr >= 0.5 and y_ai >= 0.5 and is_soft == 0) else 0

        if self.train:
            # v2.4.0 Length-Aware Bucket-Preserving Splicing (ZERO padding explosion on short buckets -> 5x faster!)
            if self.splice_p > 0 and is_soft == 0 and has_pr == 0 and self.hu_idx and self.ai_idx:
                orig_len = len(text)
                if orig_len >= 150 and self.rng.random() < min(0.48, self.splice_p * 3.2):
                    # Long bucket only: Regime B (H-G-H 350-800c) or Regime C (Long H-H Placebo)
                    if self.rng.random() < 0.65:
                        h1 = self.rows[self.rng.choice(self.hu_long_idx)]["text"][:280]
                        a1 = self.rows[self.rng.choice(self.ai_idx)]["text"][:170]
                        h2 = self.rows[self.rng.choice(self.hu_long_idx)]["text"][:260]
                        text = f"{h1}\n{a1}\n{h2}"
                        y_ai = 1.0
                        sub8 = 5
                        has_st = 0
                    else:
                        h1 = self.rows[self.rng.choice(self.hu_long_idx)]["text"][:260]
                        h2 = self.rows[self.rng.choice(self.hu_idx)]["text"][:260]
                        text = f"{h1}\n{h2}"
                        y_ai = 0.0
                        sub8 = 1
                        has_st = 0
                elif 65 <= orig_len < 150 and self.rng.random() < min(0.32, self.splice_p * 2.2):
                    # Medium bucket only: Regime A (Short-Seam 100-220c) or Medium H-H Placebo
                    if self.rng.random() < 0.72:
                        h1 = self.rows[self.rng.choice(self.hu_short_idx)]["text"][:65]
                        a1 = self.rows[self.rng.choice(self.ai_idx)]["text"][:145]
                        text = f"{h1}\n{a1}"
                        y_ai = 1.0
                        sub8 = 5
                        has_st = 0
                    else:
                        h1 = self.rows[self.rng.choice(self.hu_short_idx)]["text"][:95]
                        h2 = self.rows[self.rng.choice(self.hu_short_idx)]["text"][:95]
                        text = f"{h1}\n{h2}"
                        y_ai = 0.0
                        sub8 = 1
                        has_st = 0
            # Online E1 anti-shortcut perturbation
            if self.e1_aug_p > 0 and self.rng.random() < self.e1_aug_p:
                text = apply_e1_aug(text, self.rng)

        return {
            "text": text,
            "y_ai": y_ai,
            "is_soft": is_soft,
            "has_pr": has_pr,
            "y_pr": y_pr,
            "sub8": sub8,
            "has_st": has_st,
            "t_ai": t_ai,
            "t_pr": t_pr,
            "h7": h7,
            "is_q3": is_q3,
            "is_q2": is_q2,
        }


class _BridgeCollate:
    """Picklable Head+Tail collator supporting multi-worker DataLoader with pinned memory & causal EOS preservation."""

    def __init__(self, tokenizer, max_len: int, append_eos: bool = False):
        self.tokenizer = tokenizer
        self.max_len = int(max_len)
        self.head_max = int(self.max_len * 0.68)
        self.tail_max = self.max_len - self.head_max
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.eos_id = tokenizer.eos_token_id if append_eos else None

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts = [b["text"] for b in batch]
        enc = self.tokenizer(texts, add_special_tokens=True, truncation=False, padding=False)
        ids_list = []
        for ids in enc["input_ids"]:
            if len(ids) > self.max_len:
                ids = ids[: self.head_max] + ids[-self.tail_max :]
            elif not ids:
                ids = [self.pad_id]
            if self.eos_id is not None and ids[-1] != self.eos_id:
                if len(ids) >= self.max_len:
                    ids = ids[:-1] + [self.eos_id]
                else:
                    ids = ids + [self.eos_id]
            ids_list.append(ids)
        ml = max(len(x) for x in ids_list)
        ml = min(self.max_len, max(8, ((ml + 7) // 8) * 8))
        out_ids = torch.full((len(ids_list), ml), self.pad_id, dtype=torch.long)
        out_mask = torch.zeros((len(ids_list), ml), dtype=torch.long)
        for i, ids in enumerate(ids_list):
            L = min(len(ids), ml)
            out_ids[i, :L] = torch.tensor(ids[:L], dtype=torch.long)
            out_mask[i, :L] = 1
        return {
            "input_ids": out_ids,
            "attention_mask": out_mask,
            "y_ai": torch.tensor([b["y_ai"] for b in batch], dtype=torch.float32),
            "is_soft": torch.tensor([b["is_soft"] for b in batch], dtype=torch.float32),
            "has_pr": torch.tensor([b["has_pr"] for b in batch], dtype=torch.float32),
            "y_pr": torch.tensor([b["y_pr"] for b in batch], dtype=torch.float32),
            "sub8": torch.tensor([b["sub8"] for b in batch], dtype=torch.long),
            "has_st": torch.tensor([b["has_st"] for b in batch], dtype=torch.float32),
            "t_ai": torch.tensor([b["t_ai"] for b in batch], dtype=torch.float32),
            "t_pr": torch.tensor([b["t_pr"] for b in batch], dtype=torch.float32),
            "h7": torch.tensor([b["h7"] for b in batch], dtype=torch.float32),
            "is_q3": torch.tensor([b["is_q3"] for b in batch], dtype=torch.float32),
            "is_q2": torch.tensor([b["is_q2"] for b in batch], dtype=torch.float32),
        }


def make_collate(tokenizer, max_len: int, append_eos: bool = False):
    return _BridgeCollate(tokenizer, max_len, append_eos=append_eos)


def _make_bridge_adamw(params, lr: float = 1e-4, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    # Enable fused=True ONLY when all trainable params sit on a single CUDA device (multi-GPU device_map="balanced" crashes fused AdamW!)
    if torch.cuda.is_available():
        devs = set()
        if isinstance(params, list) and params and isinstance(params[0], dict):
            for pg in params:
                for p in pg["params"]:
                    devs.add(p.device)
        else:
            for p in params:
                devs.add(p.device)
        if len(devs) == 1 and next(iter(devs)).type == "cuda":
            try:
                return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
            except Exception:
                pass
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, foreach=True)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def build_llrd_param_groups(model: PrismBridgeV230, base_lr: float, head_lr: float, llrd: float = 0.92, wd: float = 0.01):
    no_decay = ("bias", "LayerNorm", "layer_norm", "norm", "ln_")
    groups: Dict[Tuple[float, float, str], List[nn.Parameter]] = {}

    # Detect exact number of layers (supports multimodal text_config!)
    n_layers = int(getattr(model, "num_hidden_layers", getattr(_backbone_text_config(model.backbone), "num_hidden_layers", 24)))

    def _layer_idx(name: str) -> int:
        m = re.search(r"(?:layers|layer)\.(\d+)\.", name)
        if m:
            return int(m.group(1))
        if "embeddings" in name or "tok_embeddings" in name or "embed_tokens" in name:
            return -1
        return n_layers

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = any(nd in name for nd in no_decay)
        w = 0.0 if is_nd else wd
        if name.startswith("backbone."):
            li = _layer_idx(name)
            depth_from_top = max(0, n_layers - 1 - li)
            lr = base_lr * (llrd ** depth_from_top)
        else:
            lr = head_lr
        # Include str(p.device) in group key so multi-GPU device_map='balanced' NEVER mixes devices in a param group!
        key = (round(lr, 10), w, str(p.device))
        groups.setdefault(key, []).append(p)

    return [{"params": ps, "lr": lr, "weight_decay": w} for (lr, w, _dev), ps in groups.items()]


@torch.no_grad()
def score_rows(
    model: PrismBridgeV230,
    tokenizer,
    rows: List[Dict[str, Any]],
    max_len: int,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
    append_eos: bool = False,
    fp32: bool = False,
) -> Dict[str, np.ndarray]:
    model.eval()
    # Sort by length for 2-3x faster inference, then restore original order!
    order = np.argsort([len(r["text"]) for r in rows])
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))

    sorted_rows = [rows[i] for i in order]
    is_ddp, rank, world_size, _ = _ddp_info()
    use_sharded = bool(is_ddp and len(sorted_rows) >= world_size)
    my_rows = sorted_rows[rank::world_size] if use_sharded else sorted_rows
    ds = BridgeDataset(my_rows, train=False, e1_aug_p=0.0, splice_p=0.0)
    nw = int(num_workers) if (os.name != "nt" and num_workers > 0) else 0
    in_dev = getattr(model, "emb_dev", device) if getattr(model, "is_sharded", False) else device
    head_dev = getattr(model, "head_dev", device) if getattr(model, "is_sharded", False) else device
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=(in_dev.type == "cuda"),
        collate_fn=make_collate(tokenizer, max_len, append_eos=append_eos),
    )

    ai_list, pr_list, s8_list, emb_list = [], [], [], []
    use_amp = (head_dev.type == "cuda") and (not bool(fp32))
    for batch in loader:
        ids = batch["input_ids"].to(in_dev, non_blocking=True)
        mask = batch["attention_mask"].to(in_dev, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            out = model(ids, mask, freeze_backbone=True)
        ai_list.append(out["logit_ai"].float().cpu().numpy())
        pr_list.append(out["logit_pr"].float().cpu().numpy())
        s8_list.append(out["logit_sub8"].float().cpu().numpy().astype(np.float16))
        emb_list.append(out["emb128"].float().cpu().numpy().astype(np.float16))

    loc_ai = np.concatenate(ai_list).astype(np.float32)
    loc_pr = np.concatenate(pr_list).astype(np.float32)
    loc_s8 = np.concatenate(s8_list).astype(np.float16)
    loc_emb = np.concatenate(emb_list).astype(np.float16)
    if use_sharded:
        n_tot = len(sorted_rows)
        gathered: List[Any] = [None] * world_size
        dist.all_gather_object(gathered, {"ai": loc_ai, "pr": loc_pr, "s8": loc_s8, "emb": loc_emb})
        full_ai = np.empty(n_tot, dtype=np.float32)
        full_pr = np.empty(n_tot, dtype=np.float32)
        full_s8 = np.empty((n_tot, loc_s8.shape[1]), dtype=np.float16)
        full_emb = np.empty((n_tot, loc_emb.shape[1]), dtype=np.float16)
        for r in range(world_size):
            full_ai[r::world_size] = gathered[r]["ai"]
            full_pr[r::world_size] = gathered[r]["pr"]
            full_s8[r::world_size] = gathered[r]["s8"]
            full_emb[r::world_size] = gathered[r]["emb"]
        logit_ai = full_ai[inv_order]
        logit_pr = full_pr[inv_order]
        logit_sub8 = full_s8[inv_order]
        emb128 = full_emb[inv_order]
    else:
        logit_ai = loc_ai[inv_order]
        logit_pr = loc_pr[inv_order]
        logit_sub8 = loc_s8[inv_order]
        emb128 = loc_emb[inv_order]
    return {"logit_ai": logit_ai, "logit_pr": logit_pr, "logit_sub8": logit_sub8, "emb128": emb128}


def compute_cal_eval_from_preds(preds: Dict[str, np.ndarray], cal_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    la = preds["logit_ai"]
    lp = preds["logit_pr"]
    res = {}
    for role in ("fit", "cert"):
        idx = np.array([i for i, r in enumerate(cal_rows) if str(r.get("cal_role", r.get("role", "cert"))) == role], dtype=np.int64)
        y_ai = np.array([float(cal_rows[i]["y_ai"]) for i in idx], dtype=np.float32)
        m_ai = compute_binary_metrics(la[idx], y_ai) if len(idx) > 0 else {}
        p_idx = np.array([i for i in idx if int(cal_rows[i].get("has_pr", 0)) == 1], dtype=np.int64)
        if len(p_idx) > 20:
            y_pr = np.array([float(cal_rows[i]["y_pr"]) for i in p_idx], dtype=np.float32)
            m_pr = compute_binary_metrics(lp[p_idx], y_pr)
        else:
            m_pr = {}
        q3_idx = np.array(
            [i for i in idx if int(cal_rows[i].get("has_pr", 0)) == 1 and float(cal_rows[i].get("y_pr", 0)) >= 0.5 and float(cal_rows[i].get("y_ai", 0)) < 0.5],
            dtype=np.int64,
        )
        q3_fp0 = float((la[q3_idx] > 0.0).mean()) if len(q3_idx) else 0.0
        res[role] = {"ai": m_ai, "promo": m_pr, "q3_n": int(len(q3_idx)), "q3_ai_gt0": round(q3_fp0, 4)}
    return res


def evaluate_on_cal(
    model: PrismBridgeV230,
    tokenizer,
    cal_rows: List[Dict[str, Any]],
    max_len: int,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
    append_eos: bool = False,
    fp32: bool = False,
) -> Dict[str, Any]:
    preds = score_rows(
        model, tokenizer, cal_rows, max_len=max_len, batch_size=batch_size,
        device=device, num_workers=num_workers, append_eos=append_eos, fp32=fp32,
    )
    return compute_cal_eval_from_preds(preds, cal_rows)


def train_one_split(
    args: argparse.Namespace,
    split_tag: str,
    train_rows: List[Dict[str, Any]],
    oof_rows: List[Dict[str, Any]],
    cal_rows: List[Dict[str, Any]],
    tokenizer,
    out_dir: Path,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    is_ddp, rank, world_size, local_rank = _ddp_info()
    is_main = (rank == 0)
    t0 = time.time()
    torch.manual_seed(args.seed + (0 if split_tag == "split0" else 17))
    np.random.seed(args.seed + (0 if split_tag == "split0" else 17))

    model = PrismBridgeV230(
        args.model_name,
        emb_dim=128,
        grad_ckpt=args.grad_ckpt,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        load_in_4bit=args.load_in_4bit,
        trust_remote_code=args.trust_remote_code,
        attn_impl=args.attn_impl,
        fp32=args.fp32,
        device_map=args.device_map,
        max_gpu_gib=args.max_gpu_gib,
        revision=args.revision,
        gte_no_unpad=args.gte_no_unpad,
    )
    if model.is_sharded:
        # Backbone is already sharded across GPU(s) (4bit or 2-GPU balanced BF16, plus Qwen4 CPU PLE table!);
        # NEVER call model.to(device) — move ONLY non-backbone heads to the last backbone shard device!
        in_dev = model.emb_dev
        head_dev = model.head_dev
        for name_c, mod_c in model.named_children():
            if name_c != "backbone":
                mod_c.to(head_dev)
        print(f"[{split_tag}] Sharded device placement: emb_dev={in_dev} -> head_dev={head_dev}", flush=True)
    else:
        model = model.to(device)
        in_dev = device
        head_dev = device
    # Snapshot initial backbone weights on CPU ONLY for full-FT (LoRA already anchors base weights frozen!)
    init_snap = (
        {}
        if args.use_lora
        else {k: v.detach().cpu().clone() for k, v in model.backbone.named_parameters() if v.ndim >= 2}
    )

    # Build class-mass-normalized sample weights (56% HU / 37% AI / 7% SOFT) + v2.4.0 full metadata slices!
    raw_w = np.ones(len(train_rows), dtype=np.float64)
    cls_id = np.zeros(len(train_rows), dtype=np.int32)  # 0=HU, 1=AI, 2=SOFT
    for i, r in enumerate(train_rows):
        s8 = int(r["y_sub8"])
        w = 1.0
        if s8 == 2:  # Q3 human promo
            w = 3.5
        elif s8 == 6:  # Q2 bot promo
            w = 2.6
        elif s8 == 5:  # Long/Hybrid/Human-Assisted AI
            w = 2.4
        elif s8 == 4:  # Modern wild stealth AI (Pack A..Q)
            w = 1.5
        elif s8 == 7:  # T2 soft midband
            w = 1.0
        elif s8 == 1:  # Hard/modern human
            w = 1.45
        if int(r.get("hard_neg", 0)) == 1:
            w = max(w, 2.8)
        orig6 = str(r.get("eff_origin_6way", ""))
        if orig6 == "Script-Plugin-Bot":
            w = max(w, 3.6)
        elif orig6 == "Human-Assisted":
            w = max(w, 4.5)
        if int(r.get("is_hybrid", 0)) == 1:
            w = max(w, 3.0)
        if int(r.get("has_quoted_ai", 0)) == 1:
            w = max(w, 4.0)
        if len(r["text"]) > 300 and int(r.get("is_soft_t2", 0)) == 0:
            w = min(6.5, w * 2.6)
        if int(r.get("is_targeted_v215", 0)) == 1:
            w *= 1.20
        raw_w[i] = w
        if int(r.get("is_soft_t2", 0)) == 1:
            cls_id[i] = 2
        elif float(r["y_ai"]) >= 0.5:
            cls_id[i] = 1
        else:
            cls_id[i] = 0
    tgt_mass = {0: 0.56, 1: 0.37, 2: 0.07}
    for c, m_val in tgt_mass.items():
        cm = cls_id == c
        if bool(cm.any()):
            raw_w[cm] = raw_w[cm] / raw_w[cm].sum() * m_val
    weights = (raw_w / raw_w.sum() * len(train_rows)).tolist()

    # Mega-Batch Length-Bucketed Sampler (DDP-sharded across world_size ranks with exact step alignment!)
    class LengthBucketedWeightedBatchSampler:
        def __init__(self, weights_list, lengths_list, num_samples, batch_size, seed_base, rank_i=0, world_sz=1, grad_acc=1):
            self.w = torch.tensor(weights_list, dtype=torch.double)
            self.lengths = lengths_list
            self.num_samples = int(num_samples)
            self.bs = int(batch_size)
            self.seed = int(seed_base)
            self.rank = int(rank_i)
            self.world_size = max(1, int(world_sz))
            self.grad_acc = max(1, int(grad_acc))
            self.ep = 0

        def _total_batches_aligned(self) -> int:
            n_raw = self.num_samples // self.bs
            unit = self.world_size * self.grad_acc
            return (n_raw // unit) * unit

        def __len__(self):
            return self._total_batches_aligned() // self.world_size

        def __iter__(self):
            g = torch.Generator()
            g.manual_seed(self.seed + self.ep * 997)
            self.ep += 1
            idx = torch.multinomial(self.w, self.num_samples, replacement=True, generator=g).tolist()
            mega = self.bs * 48
            batches = []
            for st in range(0, len(idx) - self.bs + 1, mega):
                chunk = idx[st : st + mega]
                chunk.sort(key=lambda i: self.lengths[i])
                for j in range(0, len(chunk) - self.bs + 1, self.bs):
                    batches.append(chunk[j : j + self.bs])
            rr = random.Random(self.seed + self.ep * 313)
            rr.shuffle(batches)
            unit = self.world_size * self.grad_acc
            n_keep = (len(batches) // unit) * unit
            for b in batches[self.rank : n_keep : self.world_size]:
                yield b

    lengths_tr = [len(r["text"]) for r in train_rows]
    batch_sampler = LengthBucketedWeightedBatchSampler(
        weights, lengths_tr, min(len(train_rows), args.samples_per_epoch), args.batch_size,
        args.seed + (0 if split_tag == "split0" else 17),
        rank_i=rank, world_sz=world_size, grad_acc=args.grad_accum,
    )
    ds = BridgeDataset(train_rows, train=True, e1_aug_p=args.e1_aug_p, splice_p=args.splice_p, seed=args.seed + rank * 1009)
    collate = make_collate(tokenizer, args.max_len, append_eos=bool(args.append_eos))
    nw = int(args.num_workers) if (os.name != "nt" and int(args.num_workers) > 0) else 0
    loader_kw: Dict[str, Any] = {
        "batch_sampler": batch_sampler,
        "num_workers": nw,
        "pin_memory": (in_dev.type == "cuda"),
        "collate_fn": collate,
    }
    if nw > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 3
    loader = DataLoader(ds, **loader_kw)

    steps_per_ep = len(loader) // args.grad_accum
    total_opt_steps = steps_per_ep * args.epochs
    if int(args.max_steps) > 0:
        total_opt_steps = min(total_opt_steps, int(args.max_steps))
    lp_steps = min(args.lp_steps, max(1 if int(args.max_steps) > 0 else 40, int(total_opt_steps * 0.08)))
    if is_main:
        print(
            f"[{split_tag}] model={args.model_name} ddp={is_ddp}(ws={world_size}) lora={args.use_lora}(r={args.lora_r}) fp32={args.fp32} dmap={args.device_map} "
            f"train={len(train_rows):,} oof={len(oof_rows):,} steps={total_opt_steps} (LP={lp_steps}) "
            f"bs={args.batch_size}x{args.grad_accum}x{world_size} eval_bs={args.eval_bs} nw={nw} max_len={args.max_len} eos={args.append_eos}",
            flush=True,
        )

    # Phase 1: Freeze backbone (LP-FT!)
    for p in model.backbone.parameters():
        p.requires_grad = False
    opt = _make_bridge_adamw([p for p in model.parameters() if p.requires_grad], lr=args.head_lr, weight_decay=0.01)
    run_model: nn.Module = (
        DDP(model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False, find_unused_parameters=False)
        if is_ddp
        else model
    )

    def _snap_trainable() -> Dict[str, torch.Tensor]:
        if args.use_lora:
            return {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if ("lora_" in k) or (not k.startswith("backbone."))
            }
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    opt_step = 0
    last_eval_step = -1
    best_sel = -1.0
    best_state = None
    unfrozen = False
    running_loss = 0.0
    t_log = time.time()
    use_amp = (head_dev.type == "cuda") and (not bool(args.fp32))

    for ep in range(args.epochs):
        if int(args.max_steps) > 0 and opt_step >= int(args.max_steps):
            break
        run_model.train()
        opt.zero_grad(set_to_none=True)
        for bi, batch in enumerate(loader):
            if int(args.max_steps) > 0 and opt_step >= int(args.max_steps):
                break
            # Transition from Phase 1 LP -> Phase 2 Full-FT (or LoRA-FT!) with LLRD!
            if (not unfrozen) and opt_step >= lp_steps:
                unfrozen = True
                if args.use_lora:
                    for n_b, p_b in model.backbone.named_parameters():
                        p_b.requires_grad = ("lora_" in n_b)
                else:
                    for p_b in model.backbone.parameters():
                        p_b.requires_grad = True
                param_groups = build_llrd_param_groups(model, base_lr=args.backbone_lr, head_lr=args.head_lr * 0.6, llrd=args.llrd, wd=0.01)
                opt = _make_bridge_adamw(param_groups)
                opt.zero_grad(set_to_none=True)
                if is_ddp:
                    run_model = DDP(
                        model, device_ids=[local_rank], output_device=local_rank,
                        broadcast_buffers=False, find_unused_parameters=False,
                    )
                    run_model.train()
                n_act = sum(p.numel() for p in model.parameters() if p.requires_grad)
                if is_main:
                    print(f"[{split_tag}] Step {opt_step}: Unfroze {'LoRA' if args.use_lora else 'backbone'} (active_params={n_act:,}, LLRD={args.llrd}, lr={args.backbone_lr})", flush=True)

            # Cosine LR schedule after unfreezing
            if unfrozen:
                prog = min(1.0, max(0.0, (opt_step - lp_steps) / max(1, total_opt_steps - lp_steps)))
                warm = min(1.0, (opt_step - lp_steps + 1) / max(1, int(float(args.warmup_frac) * total_opt_steps)))
                mult = warm * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    if "base_lr" not in pg:
                        pg["base_lr"] = pg["lr"]
                    pg["lr"] = pg["base_lr"] * mult

            ids = batch["input_ids"].to(in_dev, non_blocking=True)
            mask = batch["attention_mask"].to(in_dev, non_blocking=True)
            y_ai = batch["y_ai"].to(head_dev, non_blocking=True)
            is_soft = batch["is_soft"].to(head_dev, non_blocking=True)
            has_pr = batch["has_pr"].to(head_dev, non_blocking=True)
            y_pr = batch["y_pr"].to(head_dev, non_blocking=True)
            sub8 = batch["sub8"].to(head_dev, non_blocking=True)
            has_st = batch["has_st"].to(head_dev, non_blocking=True)
            t_ai = batch["t_ai"].to(head_dev, non_blocking=True)
            t_pr = batch["t_pr"].to(head_dev, non_blocking=True)
            h7 = batch["h7"].to(head_dev, non_blocking=True)
            is_q3 = batch["is_q3"].to(head_dev, non_blocking=True)
            is_q2 = batch["is_q2"].to(head_dev, non_blocking=True)

            sync_ctx = run_model.no_sync() if (is_ddp and (bi + 1) % args.grad_accum != 0) else contextlib.nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                    out = run_model(ids, mask, freeze_backbone=(not unfrozen))
                    la = out["logit_ai"]
                    lp = out["logit_pr"]
                    ls8 = out["logit_sub8"]
                    emb = out["emb128"]
                    ph7 = out["pred_h7"]

                    # 1. Clean T0 + T2 AI BCE (exact continuous soft BCE on T2_SOFT_MIDBAND!)
                    w_ai = torch.where(is_soft > 0.5, torch.full_like(y_ai, 0.85), torch.ones_like(y_ai))
                    w_ai = w_ai + 1.2 * is_q3 + 0.8 * is_q2
                    loss_ai = (F.binary_cross_entropy_with_logits(la, y_ai, reduction="none") * w_ai).mean()

                    # Bounded Q3 AI-FP safety barrier (keeps Q3 human promo strictly < 0.5!)
                    if bool((is_q3 > 0.5).any()):
                        loss_q3 = (F.softplus(1.1 + la.clamp(-6.0, 6.0)) * is_q3).sum() / (is_q3.sum() + 1e-6)
                    else:
                        loss_q3 = la.new_tensor(0.0)

                    # 2. Clean Promo BCE (only where has_pr == 1)
                    if bool((has_pr > 0.5).any()):
                        w_pr = has_pr * (1.0 + 1.5 * y_pr)
                        loss_pr = (F.binary_cross_entropy_with_logits(lp, y_pr, reduction="none") * w_pr).sum() / (w_pr.sum() + 1e-6)
                    else:
                        loss_pr = la.new_tensor(0.0)

                    # 3. 8-Class Auxiliary Subtype CE (breaks binary DKD/RLD degeneracy!)
                    loss_sub8 = F.cross_entropy(ls8, sub8, label_smoothing=0.03)

                    # 4. DeTeCtive Multi-Level Contrastive Loss on Clean emb128!
                    loss_con = detective_multilevel_contrastive(emb, sub8, (y_ai >= 0.5).long(), temp=0.14)

                    # 5. Quadrant-Balanced Conditional U-HSIC (within y_ai==0 and y_ai==1 separately!)
                    m0 = (is_soft < 0.5) & (y_ai < 0.5)
                    m1 = (is_soft < 0.5) & (y_ai >= 0.5)
                    loss_hsic = 0.5 * (
                        unbiased_hsic_linear(out["u_ai"][m0].float(), out["u_pr"][m0].float())
                        + unbiased_hsic_linear(out["u_ai"][m1].float(), out["u_pr"][m1].float())
                    )

                    # 6. Detox-Gated Stage 0/1B/2 Replay KD + One-Way Margin-Preserving Gate (ONLY on has_st == 1!)
                    if bool((has_st > 0.5).any()):
                        st_p = torch.sigmoid(t_ai / 1.5)
                        # One-way gate: mute if student already beats teacher on T0 gold!
                        st_bce = F.binary_cross_entropy_with_logits(t_ai, y_ai, reduction="none")
                        stu_bce = F.binary_cross_entropy_with_logits(la.detach(), y_ai, reduction="none")
                        ow_gate = (st_bce <= stu_bce + 0.08).float() * has_st
                        loss_st_ai = (F.binary_cross_entropy_with_logits(la / 1.5, st_p, reduction="none") * (1.5 * 1.5) * ow_gate).sum() / (has_st.sum() + 1e-6)
                        loss_h7 = (F.smooth_l1_loss(ph7, h7.clamp(-3.0, 3.0), reduction="none") * has_st).sum() / (has_st.sum() + 1e-6)
                        # Promo replay where both has_st and has_pr
                        st_pr_m = has_st * has_pr
                        if bool((st_pr_m > 0.5).any()):
                            loss_st_pr = (F.binary_cross_entropy_with_logits(lp / 1.5, torch.sigmoid(t_pr / 1.5), reduction="none") * (1.5 * 1.5) * st_pr_m).sum() / (st_pr_m.sum() + 1e-6)
                        else:
                            loss_st_pr = la.new_tensor(0.0)
                    else:
                        loss_st_ai = la.new_tensor(0.0)
                        loss_st_pr = la.new_tensor(0.0)
                        loss_h7 = la.new_tensor(0.0)

                    # DDP unused-param zero-anchor guarantees 100% of heads stay in autograd graph on every rank!
                    ddp_anchor = 0.0 * (
                        la.sum() + lp.sum() + ls8.sum() + emb.sum() + ph7.sum()
                        + out["u_ai"].sum() + out["u_pr"].sum()
                    )
                    loss = (
                        loss_ai
                        + 0.25 * loss_q3
                        + 0.65 * loss_pr
                        + 0.22 * loss_sub8
                        + 0.12 * loss_con
                        + 0.08 * loss_hsic
                        + 0.25 * loss_st_ai
                        + 0.15 * loss_st_pr
                        + 0.05 * loss_h7
                        + ddp_anchor
                    ) / float(args.grad_accum)

                loss.backward()
            running_loss += float(loss.item()) * args.grad_accum

            if (bi + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                # Light L2-SP anchor every 20 steps to preserve pretrained multilingual semantic geometry
                if unfrozen and (opt_step % 20 == 0) and args.l2sp > 0:
                    with torch.no_grad():
                        for k, p in model.backbone.named_parameters():
                            if k in init_snap:
                                p.add_(init_snap[k].to(p.device, dtype=p.dtype) - p, alpha=args.l2sp)
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % args.log_every == 0:
                    avg_l = running_loss / max(1, args.log_every * args.grad_accum)
                    running_loss = 0.0
                    dt = time.time() - t_log
                    t_log = time.time()
                    if is_main:
                        print(f"[{split_tag} ep={ep+1}/{args.epochs} step={opt_step}/{total_opt_steps}] loss={avg_l:.4f} dt={dt:.1f}s", flush=True)

                if opt_step % args.eval_every == 0 or opt_step == total_opt_steps:
                    cal_eval_rows = cal_rows[:64] if int(args.max_steps) > 0 else cal_rows
                    ev = evaluate_on_cal(
                        model, tokenizer, cal_eval_rows, max_len=args.max_len, batch_size=args.eval_bs,
                        device=device, num_workers=nw, append_eos=bool(args.append_eos), fp32=bool(args.fp32),
                    )
                    last_eval_step = opt_step
                    sel = 0.45 * ev["fit"]["ai"].get("r_at_fpr1pct", 0.0) + 0.35 * ev["fit"]["ai"].get("r_at_fpr05pct", 0.0) + 0.20 * ev["fit"]["promo"].get("pr_auc", 0.0)
                    if is_main:
                        print(
                            f"[{split_tag} EVAL step={opt_step}] sel={sel:.5f} | "
                            f"FIT AI AUC={ev['fit']['ai'].get('roc_auc',0)} R@1%={ev['fit']['ai'].get('r_at_fpr1pct',0)} R@0.5%={ev['fit']['ai'].get('r_at_fpr05pct',0)} "
                            f"PrPR={ev['fit']['promo'].get('pr_auc',0)} Q3_gt0={ev['fit']['q3_ai_gt0']} | "
                            f"CERT AI AUC={ev['cert']['ai'].get('roc_auc',0)} R@1%={ev['cert']['ai'].get('r_at_fpr1pct',0)} R@0.5%={ev['cert']['ai'].get('r_at_fpr05pct',0)} Q3_gt0={ev['cert']['q3_ai_gt0']}",
                            flush=True,
                        )
                    if sel > best_sel:
                        best_sel = sel
                        best_state = _snap_trainable()
                    run_model.train()

    if last_eval_step != opt_step and opt_step > 0:
        cal_eval_rows = cal_rows[:64] if int(args.max_steps) > 0 else cal_rows
        ev = evaluate_on_cal(
            model, tokenizer, cal_eval_rows, max_len=args.max_len, batch_size=args.eval_bs,
            device=device, num_workers=nw, append_eos=bool(args.append_eos), fp32=bool(args.fp32),
        )
        sel = 0.45 * ev["fit"]["ai"].get("r_at_fpr1pct", 0.0) + 0.35 * ev["fit"]["ai"].get("r_at_fpr05pct", 0.0) + 0.20 * ev["fit"]["promo"].get("pr_auc", 0.0)
        if is_main:
            print(f"[{split_tag} FINAL-EVAL step={opt_step}] sel={sel:.5f} | FIT={ev['fit']['ai']} | CERT={ev['cert']['ai']}", flush=True)
        if sel > best_sel:
            best_sel = sel
            best_state = _snap_trainable()

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)

    if int(args.max_steps) > 0:
        final_ev = evaluate_on_cal(
            model, tokenizer, cal_rows[:64], max_len=args.max_len, batch_size=args.eval_bs,
            device=device, num_workers=nw, append_eos=bool(args.append_eos), fp32=bool(args.fp32),
        )
        if is_main:
            print(f"[{split_tag}] Smoke --max-steps={args.max_steps} complete (elapsed={time.time()-t0:.1f}s)! Skipping full 343K OOF scoring.", flush=True)
        empty = {"logit_ai": np.zeros(len(oof_rows), dtype=np.float32), "logit_pr": np.zeros(len(oof_rows), dtype=np.float32), "logit_sub8": np.zeros((len(oof_rows), 8), dtype=np.float16), "emb128": np.zeros((len(oof_rows), 128), dtype=np.float16)}
        empty_c = {"logit_ai": np.zeros(len(cal_rows), dtype=np.float32), "logit_pr": np.zeros(len(cal_rows), dtype=np.float32), "logit_sub8": np.zeros((len(cal_rows), 8), dtype=np.float16), "emb128": np.zeros((len(cal_rows), 128), dtype=np.float16)}
        return final_ev, empty, empty_c

    # Strict OOF scoring on held-out folds + single pass scoring on cal_vidguard (sharded across DDP GPUs!)
    if is_main:
        print(f"[{split_tag}] Scoring {len(oof_rows):,} strict-OOF rows + {len(cal_rows):,} cal rows (eval_bs={args.eval_bs}, ws={world_size})...", flush=True)
    oof_preds = score_rows(
        model, tokenizer, oof_rows, max_len=args.max_len, batch_size=args.eval_bs,
        device=device, num_workers=nw, append_eos=bool(args.append_eos), fp32=bool(args.fp32),
    )
    cal_preds = score_rows(
        model, tokenizer, cal_rows, max_len=args.max_len, batch_size=args.eval_bs,
        device=device, num_workers=nw, append_eos=bool(args.append_eos), fp32=bool(args.fp32),
    )
    final_ev = compute_cal_eval_from_preds(cal_preds, cal_rows)
    if is_main:
        ckpt_p = out_dir / f"{args.tag}_{split_tag}_best.pt"
        save_sd = {k: (v.half() if v.is_floating_point() else v) for k, v in _snap_trainable().items()}
        torch.save({"model_name": args.model_name, "use_lora": args.use_lora, "lora_r": args.lora_r, "state_dict": save_sd, "eval": final_ev}, ckpt_p)
        print(f"[{split_tag}] Saved best ckpt -> {ckpt_p} ({ckpt_p.stat().st_size/1e6:.1f} MB, best_sel={best_sel:.5f}, elapsed={time.time()-t0:.1f}s)", flush=True)
    if is_ddp:
        dist.barrier()
    return final_ev, oof_preds, cal_preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", type=str, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-bs", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--samples-per-epoch", type=int, default=96000)
    ap.add_argument("--backbone-lr", type=float, default=2.2e-5)
    ap.add_argument("--head-lr", type=float, default=2.5e-4)
    ap.add_argument("--llrd", type=float, default=0.92)
    ap.add_argument("--l2sp", type=float, default=1.5e-4)
    ap.add_argument("--lp-steps", type=int, default=180)
    ap.add_argument("--e1-aug-p", type=float, default=0.22)
    ap.add_argument("--splice-p", type=float, default=0.08)
    ap.add_argument("--grad-ckpt", action="store_true", default=True)
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=600)
    ap.add_argument("--seed", type=int, default=2026230)
    ap.add_argument("--oof-mode", type=str, choices=("2fold", "single"), default="2fold")
    ap.add_argument("--use-lora", action="store_true", help="Enable PEFT BF16 LoRA for 7B/8B bridges (zero OOM on A100/G4!)")
    ap.add_argument("--load-in-4bit", action="store_true", help="Enable 4-bit NF4 QLoRA (requires --use-lora + bitsandbytes; fits 8B-9B on 16GB/24GB GPUs!)")
    ap.add_argument("--trust-remote-code", action="store_true", help="Pass trust_remote_code=True to AutoModel/AutoTokenizer when required by backbone")
    ap.add_argument("--attn-impl", type=str, choices=("auto", "sdpa", "eager", "flash_attention_2", "default"), default="auto")
    ap.add_argument("--fp32", action="store_true", help="Run FP32+TF32 without BF16 autocast (required for mDeBERTa-v3 stability!)")
    ap.add_argument("--no-fast-tokenizer", action="store_true", help="Use slow SentencePiece tokenizer (required for mDeBERTa-v3 CJK/emoji byte-fallback!)")
    ap.add_argument("--device-map", type=str, choices=("none", "balanced"), default="none", help="Use 'balanced' to shard 35B-A3B BF16 across 2x48GB GPUs")
    ap.add_argument("--max-gpu-gib", type=int, default=41, help="Per-GPU VRAM cap (GiB) when --device-map balanced is active")
    ap.add_argument("--append-eos", action="store_true", help="Append eos_token_id after head+tail truncation for causal embedding/LLM models")
    ap.add_argument("--revision", type=str, default="", help="Optional HF model git revision")
    ap.add_argument("--gte-no-unpad", action="store_true", help="Disable GTE unpad_inputs / xformers fallback on older transformers")
    ap.add_argument("--warmup-frac", type=float, default=0.06, help="Cosine warmup fraction after LP unfreeze (0.10 recommended for DeBERTa-v3)")
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, run quick N-step remote smoke test (skips full 343K OOF scoring)")
    ap.add_argument("--train-file", type=str, default="", help="Optional explicit train jsonl.gz path (auto-detects v300_master_train_clean.jsonl.gz first!)")
    ap.add_argument("--cal-file", type=str, default="", help="Optional explicit cal jsonl.gz path (auto-detects v300_cal_vidguard_clean.jsonl.gz first!)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--split-only", type=str, choices=("both", "0", "1", "merge"), default="both")
    ap.add_argument("--part-dir", type=str, default="", help="Optional dir to save/resume split0/split1 .npz parts (crash-proof!)")
    ap.add_argument("--expect-rows", type=int, default=0, help="If >0, assert len(master_rows) == expect_rows (kills 280K vs 336K mismatch!)")
    args = ap.parse_args()

    use_ddp = (int(os.environ.get("WORLD_SIZE", "1")) > 1) and ("LOCAL_RANK" in os.environ) and torch.cuda.is_available()
    if use_ddp:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
        device = torch.device(f"cuda:{local_rank}")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rank = 0
        world_size = 1
    is_main = (rank == 0)

    try:
        _run_main_body(args, device, use_ddp, is_main, world_size)
    finally:
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


def _run_main_body(args: argparse.Namespace, device: torch.device, use_ddp: bool, is_main: bool, world_size: int) -> None:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        if is_main:
            print(
                f"[v2.4.0-BridgeTurbo] CUDA={torch.cuda.get_device_name(device)} | DDP={use_ddp}(ws={world_size}) | TF32=ON | SDPA=ON | FusedAdamW=ON | BF16=ON | LoRA={args.use_lora}(r={args.lora_r}) | nw={args.num_workers}",
                flush=True,
            )
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    part_dir = Path(args.part_dir) if args.part_dir else out_dir
    part_dir.mkdir(parents=True, exist_ok=True)

    if is_main:
        print(f"[v3.0.0-Bridge] Loading master dataset from {data_dir} on {device}...", flush=True)
    tr_path = resolve_dataset_file(data_dir, "v300_master_train_clean.jsonl.gz", "v230_master_train.jsonl.gz", args.train_file)
    cal_path = resolve_dataset_file(data_dir, "v300_cal_vidguard_clean.jsonl.gz", "v230_cal_vidguard.jsonl.gz", args.cal_file)
    master_rows = load_jsonl_gz(tr_path)
    if int(args.expect_rows) > 0:
        assert len(master_rows) == int(args.expect_rows), (
            f"DATASET MISMATCH: {tr_path} has {len(master_rows):,} rows, "
            f"expected {int(args.expect_rows):,}!"
        )
    cal_rows = load_jsonl_gz(cal_path)
    n_v300_flipped = sum(1 for r in master_rows if str(r.get("v300_clean_action", "")) in V300_FLIPPED_ACTIONS)
    print(f"[v3.0.0-Bridge] train={tr_path.name} ({len(master_rows):,}, v300_flipped_has_st_muted={n_v300_flipped}) | cal={cal_path.name} ({len(cal_rows):,})", flush=True)
    tokenizer = None
    if args.split_only != "merge":
        tok_kw: Dict[str, Any] = {
            "trust_remote_code": bool(args.trust_remote_code),
            "use_fast": (not bool(args.no_fast_tokenizer)),
        }
        if args.revision:
            tok_kw["revision"] = args.revision
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, **tok_kw)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token if isinstance(tokenizer.eos_token, str) else "<|endoftext|>"

    N = len(master_rows)
    sha16s = np.array([r["sha16"] for r in master_rows], dtype="<U16")
    cal_sha16s = np.array([r["sha16"] for r in cal_rows], dtype="<U16")
    oof_ai = np.zeros(N, dtype=np.float32)
    oof_pr = np.zeros(N, dtype=np.float32)
    oof_sub8 = np.zeros((N, 8), dtype=np.float16)
    oof_emb128 = np.zeros((N, 128), dtype=np.float16)

    if args.oof_mode == "2fold":
        idx_a = [i for i, r in enumerate(master_rows) if int(r["fold"]) in (0, 1, 2)]
        idx_b = [i for i, r in enumerate(master_rows) if int(r["fold"]) in (3, 4)]
        sha_a = sha16s[idx_a]
        sha_b = sha16s[idx_b]
        p0_path = part_dir / f"{args.tag}_split0_part.npz"
        p1_path = part_dir / f"{args.tag}_split1_part.npz"

        ev0, p_b, cal0 = None, None, None
        if args.split_only in ("both", "0", "merge"):
            if p0_path.is_file() and args.split_only in ("both", "merge"):
                z0 = np.load(p0_path, allow_pickle=False)
                if "oof_sha16" in z0.files:
                    assert np.array_equal(z0["oof_sha16"], sha_b), f"[split0] oof_sha16 mismatch in {p0_path}!"
                if "cal_sha16" in z0.files:
                    assert np.array_equal(z0["cal_sha16"], cal_sha16s), f"[split0] cal_sha16 mismatch in {p0_path}!"
                p_b = {"logit_ai": z0["oof_ai"], "logit_pr": z0["oof_pr"], "logit_sub8": z0["oof_sub8"], "emb128": z0["oof_emb128"]}
                cal0 = {"logit_ai": z0["cal_ai"], "logit_pr": z0["cal_pr"], "logit_sub8": z0["cal_sub8"], "emb128": z0["cal_emb128"]}
                ev0 = {"resumed_from": str(p0_path)}
                print(f"[split0] Resumed verified OOF part from {p0_path}", flush=True)
            else:
                assert args.split_only != "merge", f"Missing split0 part for merge: {p0_path}"
                ev0, p_b, cal0 = train_one_split(
                    args, "split0", [master_rows[i] for i in idx_a], [master_rows[i] for i in idx_b], cal_rows, tokenizer, out_dir, device
                )
                if int(args.max_steps) > 0:
                    if is_main:
                        print(f"[split0] Smoke --max-steps={args.max_steps} PASSED cleanly! Exiting without writing partial OOF.", flush=True)
                    return
                if is_main:
                    _atomic_savez_compressed(
                        p0_path,
                        oof_sha16=sha_b, cal_sha16=cal_sha16s,
                        oof_ai=p_b["logit_ai"], oof_pr=p_b["logit_pr"], oof_sub8=p_b["logit_sub8"], oof_emb128=p_b["emb128"],
                        cal_ai=cal0["logit_ai"], cal_pr=cal0["logit_pr"], cal_sub8=cal0["logit_sub8"], cal_emb128=cal0["emb128"],
                    )
                    print(f"[split0] Atomically saved verified part -> {p0_path}", flush=True)
                if use_ddp:
                    dist.barrier()
            if args.split_only == "0":
                return

        ev1, p_a, cal1 = None, None, None
        if args.split_only in ("both", "1", "merge"):
            if p1_path.is_file() and args.split_only in ("both", "merge"):
                z1 = np.load(p1_path, allow_pickle=False)
                if "oof_sha16" in z1.files:
                    assert np.array_equal(z1["oof_sha16"], sha_a), f"[split1] oof_sha16 mismatch in {p1_path}!"
                if "cal_sha16" in z1.files:
                    assert np.array_equal(z1["cal_sha16"], cal_sha16s), f"[split1] cal_sha16 mismatch in {p1_path}!"
                p_a = {"logit_ai": z1["oof_ai"], "logit_pr": z1["oof_pr"], "logit_sub8": z1["oof_sub8"], "emb128": z1["oof_emb128"]}
                cal1 = {"logit_ai": z1["cal_ai"], "logit_pr": z1["cal_pr"], "logit_sub8": z1["cal_sub8"], "emb128": z1["cal_emb128"]}
                ev1 = {"resumed_from": str(p1_path)}
                print(f"[split1] Resumed verified OOF part from {p1_path}", flush=True)
            else:
                assert args.split_only != "merge", f"Missing split1 part for merge: {p1_path}"
                ev1, p_a, cal1 = train_one_split(
                    args, "split1", [master_rows[i] for i in idx_b], [master_rows[i] for i in idx_a], cal_rows, tokenizer, out_dir, device
                )
                if int(args.max_steps) > 0:
                    if is_main:
                        print(f"[split1] Smoke --max-steps={args.max_steps} PASSED cleanly! Exiting without writing partial OOF.", flush=True)
                    return
                if is_main:
                    _atomic_savez_compressed(
                        p1_path,
                        oof_sha16=sha_a, cal_sha16=cal_sha16s,
                        oof_ai=p_a["logit_ai"], oof_pr=p_a["logit_pr"], oof_sub8=p_a["logit_sub8"], oof_emb128=p_a["emb128"],
                        cal_ai=cal1["logit_ai"], cal_pr=cal1["logit_pr"], cal_sub8=cal1["logit_sub8"], cal_emb128=cal1["emb128"],
                    )
                    print(f"[split1] Atomically saved verified part -> {p1_path}", flush=True)
                if use_ddp:
                    dist.barrier()
            if args.split_only == "1":
                return

        assert p_b is not None and p_a is not None and cal0 is not None and cal1 is not None
        # Zero-Leakage Orthogonal Procrustes Alignment of split1 emb128 -> split0 frame strictly on cal_fit!
        fit_cal_mask = np.array([str(r.get("cal_role", r.get("role", "cert"))) == "fit" for r in cal_rows], dtype=bool)
        if int(fit_cal_mask.sum()) >= 16:
            q_rot = _procrustes_rotation_fit(cal1["emb128"][fit_cal_mask], cal0["emb128"][fit_cal_mask])
            pre_cos = float((cal0["emb128"][fit_cal_mask].astype(np.float32) * cal1["emb128"][fit_cal_mask].astype(np.float32)).sum(axis=-1).mean())
            cal1_emb_aligned = _apply_procrustes_fp16(cal1["emb128"], q_rot)
            pa_emb_aligned = _apply_procrustes_fp16(p_a["emb128"], q_rot)
            post_cos = float((cal0["emb128"][fit_cal_mask].astype(np.float32) * cal1_emb_aligned[fit_cal_mask].astype(np.float32)).sum(axis=-1).mean())
            print(f"[v3.0.0-Procrustes] Aligned split1->split0 emb128 on cal_fit: mean_cos {pre_cos:.4f} -> {post_cos:.4f}", flush=True)
        else:
            cal1_emb_aligned = cal1["emb128"]
            pa_emb_aligned = p_a["emb128"]

        oof_ai[idx_b] = p_b["logit_ai"]
        oof_pr[idx_b] = p_b["logit_pr"]
        oof_sub8[idx_b] = p_b["logit_sub8"]
        oof_emb128[idx_b] = p_b["emb128"]
        oof_ai[idx_a] = p_a["logit_ai"]
        oof_pr[idx_a] = p_a["logit_pr"]
        oof_sub8[idx_a] = p_a["logit_sub8"]
        oof_emb128[idx_a] = pa_emb_aligned

        cal_ai = 0.5 * (cal0["logit_ai"] + cal1["logit_ai"])
        cal_pr = 0.5 * (cal0["logit_pr"] + cal1["logit_pr"])
        cal_sub8 = (0.5 * (cal0["logit_sub8"].astype(np.float32) + cal1["logit_sub8"].astype(np.float32))).astype(np.float16)
        cal_emb128 = F.normalize(
            torch.from_numpy(cal0["emb128"].astype(np.float32) + cal1_emb_aligned.astype(np.float32)), dim=-1
        ).numpy().astype(np.float16)
        summary = {"split0": ev0, "split1": ev1}
    else:
        ev0, p_all, cal0 = train_one_split(args, "full", master_rows, master_rows, cal_rows, tokenizer, out_dir, device)
        if int(args.max_steps) > 0:
            print(f"[full] Smoke --max-steps={args.max_steps} PASSED cleanly!", flush=True)
            return
        oof_ai[:] = p_all["logit_ai"]
        oof_pr[:] = p_all["logit_pr"]
        oof_sub8[:] = p_all["logit_sub8"]
        oof_emb128[:] = p_all["emb128"]
        cal_ai, cal_pr, cal_sub8, cal_emb128 = cal0["logit_ai"], cal0["logit_pr"], cal0["logit_sub8"], cal0["emb128"]
        summary = {"full": ev0}

    # Evaluate ensemble cal metrics
    ens_cal = {}
    for role in ("fit", "cert"):
        idx = np.array([i for i, r in enumerate(cal_rows) if str(r.get("cal_role", r.get("role", "cert"))) == role], dtype=np.int64)
        y_ai = np.array([float(cal_rows[i]["y_ai"]) for i in idx], dtype=np.float32)
        p_idx = np.array([i for i in idx if int(cal_rows[i].get("has_pr", 0)) == 1], dtype=np.int64)
        y_pr = np.array([float(cal_rows[i]["y_pr"]) for i in p_idx], dtype=np.float32)
        q3_idx = np.array(
            [i for i in idx if int(cal_rows[i].get("has_pr", 0)) == 1 and float(cal_rows[i].get("y_pr", 0)) >= 0.5 and float(cal_rows[i].get("y_ai", 0)) < 0.5],
            dtype=np.int64,
        )
        ens_cal[role] = {
            "ai": compute_binary_metrics(cal_ai[idx], y_ai),
            "promo": compute_binary_metrics(cal_pr[p_idx], y_pr) if len(p_idx) > 20 else {},
            "q3_ai_gt0": round(float((cal_ai[q3_idx] > 0.0).mean()), 4) if len(q3_idx) else 0.0,
        }
    summary["ensemble_cal"] = ens_cal

    npz_path = out_dir / f"{args.tag}_oof_bridge_cache.npz"
    _atomic_savez_compressed(
        npz_path,
        sha16=sha16s,
        logit_ai=oof_ai,
        logit_pr=oof_pr,
        logit_sub8=oof_sub8,
        emb128=oof_emb128,
        cal_sha16=cal_sha16s,
        cal_logit_ai=cal_ai,
        cal_logit_pr=cal_pr,
        cal_logit_sub8=cal_sub8,
        cal_emb128=cal_emb128,
    )
    (out_dir / f"{args.tag}_bridge_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v2.3.0-Bridge] DONE! Saved OOF cache -> {npz_path} ({npz_path.stat().st_size / 1e6:.1f} MB)")
    print(json.dumps(ens_cal, indent=2))


if __name__ == "__main__":
    main()
