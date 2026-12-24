"""MeguvizCAC-Omni v4.0 Production 2-Wave Sequential PRO 6000 Blackwell Pipeline.

Supports BOTH:
  - Full production WebDataset `.tar` + real 2026 Apache-2.0 Teachers (`Qwen3-ASR-1.7B AuT 26:25 -> 12.5 Hz`,
    `FireRedVAD`, online frozen `google/siglip2-so400m-patch16-naflex`, Stage-2 13-gram/Chroma MCN firewall)
  - Fast local `--smoke-test` (synthetic) and `--mock-teachers` (real `.tar` E2E test without downloading 5GB teachers!)

Enforces ALL Neon XHigh Red-Team Contracts (GO-4..GO-7, AQ-1..AQ-6, L1..L37):
  - Pure PyTorch BF16 (ZERO dynamic FP8; ZERO custom Rust bridge churn; tensorleap_py 0.2.0 untouched)
  - Strict Sequential Stages: `audit-mcn-leak` -> `extract-teachers` -> `wave1a-audio` (+ rm cache) ->
    `wave1b-vision` (+ mixed-res BN recal + L8 `fuse_bn_inplace`) -> `wave2-e2e` (BN-free + 0.10x MNv4 LR +
    L2-SP + 3-tier asymmetric onset + video-peak pAUC + Multi-EMA Soup + 3-tier LARDO + pure-BF16 FP16-anchored
    Guarded STE-QAT + 2D/4D SAM + L13 roundtrip gate + UP-deduped EVT + right-truncated <2s eval + Pack-1 export).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from meguviz_cac.tensorleap_backbone import (
    QatTailSamHelper,
    VramHardNegBankPaucV320,
    VramMultiEmaSoupV320,
)
from meguviz_cac.v230_prism_hybrid import (
    apply_mgvz12_roundtrip_inplace,
    set_v230_qat_mode,
)
from meguviz_cac.v400_omni_data import (
    GpuLogMelProsodyExtractorV400,
    GpuVramNoiseBankV400,
    NvmeInt8FeatureBankV400,
    SyntheticOmniSmokeDatasetV400,
    TarShardIndexV400,
    VariancePreservingPcaCodecV400,
    WebDatasetAudioBankDatasetV400,
    WebDatasetOmniWindowDatasetV400,
    WebDatasetVisionFrameDatasetV400,
    audit_mcn_13gram_chroma_leak,
    collate_audio_bank_v400,
    compute_audio_chroma12,
    decode_audio_bytes_16k_mono,
    decode_jpeg_rgb,
    merge_prosody5_with_vad3,
    preprocess_rgb_to_tensor,
    slice_videoshot_window,
)
from meguviz_cac.v400_omni_model import (
    MeguvizOmniV400Model,
    build_2d_coord_grid,
    export_v400_av_plugin_bundle,
)
from meguviz_cac.v400_omni_spec import (
    AUDIO_QFORMER_CHUNK,
    AUDIO_QFORMER_QUERIES,
    AUDIO_SUBSAMPLE_STRIDE,
    MAX_AV_LARDO_TARGET_MIB,
    MAX_AV_PLUGIN_ZIP_MIB,
    PACK1_NON_MGVZ_OVERHEAD_MIB,
    TIER0_CLEAN_HN,
    TIER1_BSB_GOLD,
    TIER2_DM_DOUBLE,
    TIER3_PINNED_MIL,
    TMROPE_TICK_HZ,
    V400_OMNI_ARCH,
    V400_SPLIT_CONTRACT,
    V400_TEACHER_SPEC,
    V400_WAVE_CONFIG,
    align_qwen3_aut_13hz_to_12p5hz,
    build_v400_lardo_plans,
)
from meguviz_cac.v402_cutpoint_decoder import (
    CutPointDecoderCfg,
    decode_viterbi_events,
    evaluate_full_video_events,
    fit_cutpoint_decoder_and_evt_on_cal_fit,
    fit_evt_only_for_fixed_cfg,
    merge_window_consensus,
    save_timelines_npz,
)


def _progress(tag: str, step: int, total: int, t_start: float, extra: str = "") -> None:
    """Uniform `steps/s` + ETA progress line for stages that otherwise log nothing."""
    el = max(time.perf_counter() - t_start, 1e-9)
    rate = step / el
    eta_m = (total - step) / max(rate, 1e-9) / 60.0
    print(f"  [{tag}] {step}/{total} steps ({step / max(1, total) * 100:.1f}%) | {rate:.2f} steps/s | ETA={eta_m:.1f}m{extra}", flush=True)


# ---------------------------------------------------------------------------
# 1. 2026 Apache-2.0 Teacher Wrappers (Qwen3-ASR AuT, FireRedVAD, Online SigLIP 2 NaFlex)
# ---------------------------------------------------------------------------

def pool_siglip2_grid_to_targets(
    patch_grid: torch.Tensor,
    stu_hw: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pool SigLIP 2 NaFlex 16:9 spatial grid `[B, D_t, Hg, Wg]` into dense + 4 semantic region targets.

    Regions directly supervise `Static4QuerySpatialPoolV400`:
      0: global (full frame mean)
      1: center_product (rows 25%..75%, cols 20%..80%)
      2: subtitle_bottom_25pct (rows 75%..100%)
      3: top_corners (rows 0%..25%, left 25% U right 25% — "广告/购物/品牌" badges!)
    """
    B, Dt, Hg, Wg = patch_grid.shape
    dense = F.adaptive_avg_pool2d(patch_grid.float(), stu_hw).flatten(2).transpose(1, 2)  # [B, Hf*Wf, Dt]

    r25 = max(1, Hg // 4)
    r75 = max(r25 + 1, (3 * Hg) // 4)
    c20 = max(1, Wg // 5)
    c80 = max(c20 + 1, (4 * Wg) // 5)
    c25 = max(1, Wg // 4)
    c75 = max(c25 + 1, (3 * Wg) // 4)

    reg_global = patch_grid.float().mean(dim=(2, 3))
    reg_center = patch_grid[:, :, r25:r75, c20:c80].float().mean(dim=(2, 3))
    reg_sub = patch_grid[:, :, r75:, :].float().mean(dim=(2, 3))
    tl = patch_grid[:, :, :r25, :c25].float().mean(dim=(2, 3))
    tr = patch_grid[:, :, :r25, c75:].float().mean(dim=(2, 3))
    reg_corners = 0.5 * (tl + tr)
    regions = torch.stack([reg_global, reg_center, reg_sub, reg_corners], dim=1)  # [B, 4, Dt]
    return dense, regions


class OnlineSiglip2NaFlexTeacherV400:
    """Online frozen BF16 `google/siglip2-so400m-patch16-naflex` teacher (0 GB disk cache!)."""

    def __init__(self, device: torch.device, model_dir_or_id: str, mock: bool = False):
        self.device = device
        self.mock = bool(mock)
        self.out_dim = 1152
        if self.mock:
            torch.manual_seed(2026)
            self._mock_net = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=16, stride=16),
                nn.GELU(),
                nn.Conv2d(64, 1152, kernel_size=1),
            ).to(device).eval()
            for p in self._mock_net.parameters():
                p.requires_grad_(False)
            self.model = None
            return

        try:
            from transformers import Siglip2VisionModel as _SigCls
        except ImportError:
            from transformers import AutoModel as _SigCls

        self.model = _SigCls.from_pretrained(
            model_dir_or_id,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="sdpa",
            use_kernels=False,
            local_files_only=bool(os.environ.get("HF_HUB_OFFLINE") == "1" or Path(model_dir_or_id).is_dir()),
        ).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        vis_cfg = getattr(self.model.config, "vision_config", self.model.config)
        self.out_dim = int(getattr(vis_cfg, "hidden_size", 1152))

    @torch.no_grad()
    def extract_targets(self, raw_rgb_01: torch.Tensor, stu_hw: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert `[B, 3, 270, 480]` RGB in `[0, 1]` -> `(tgt_dense [B, Hf*Wf, D], tgt_regions [B, 4, D])`."""
        if self.mock:
            # 12x21 = 252 patches at 192x336 (exact patch16 NaFlex 16:9 geometry!)
            x = F.interpolate(raw_rgb_01.to(self.device), size=(192, 336), mode="bilinear", align_corners=False)
            grid = self._mock_net(x)  # [B, 1152, 12, 21]
            return pool_siglip2_grid_to_targets(grid, stu_hw)

        # Standard SigLIP2 NaFlex native 16:9 grid: 12x21 patches = 252 <= 256 (patch16 -> 192x336!)
        x = F.interpolate(raw_rgb_01.to(self.device), size=(192, 336), mode="bilinear", align_corners=False)
        x = (x - 0.5) / 0.5  # SigLIP2 [-1, 1] normalization
        B = x.shape[0]
        vis_mod = getattr(self.model, "vision_model", self.model)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        with torch.amp.autocast(self.device.type, dtype=dtype, enabled=(self.device.type == "cuda")):
            try:
                # EXACT HF `Siglip2ImageProcessor.convert_image_to_patches` layout:
                # (B, C, Hp, ph, Wp, pw) -> permute(0, 2, 4, 3, 5, 1) -> (B, Hp*Wp, ph*pw*C) (HWC inside patch!)
                patches = (
                    x.reshape(B, 3, 12, 16, 21, 16)
                    .permute(0, 2, 4, 3, 5, 1)
                    .reshape(B, 252, 16 * 16 * 3)
                    .contiguous()
                )
                spatial_shapes = torch.tensor([[12, 21]], device=self.device, dtype=torch.long).expand(B, -1)
                attn_mask = torch.ones((B, 252), device=self.device, dtype=torch.long)
                out = vis_mod(pixel_values=patches, pixel_attention_mask=attn_mask, spatial_shapes=spatial_shapes)
            except TypeError:
                out = vis_mod(pixel_values=x)
            tokens = out.last_hidden_state  # [B, 252, D]
        grid = tokens[:, :252, :].transpose(1, 2).reshape(B, -1, 12, 21)
        return pool_siglip2_grid_to_targets(grid, stu_hw)


class Qwen3AsrAuTTeacherV400:
    """Frozen BF16 `Qwen/Qwen3-ASR-1.7B-hf` AuT encoder-only extractor (`26:25 -> 12.5 Hz`) + optional sponsor ASR."""

    def __init__(self, device: torch.device, model_dir_or_id: str, mock: bool = False):
        self.device = device
        self.mock = bool(mock)
        self.post_proj_dim = 2048
        if self.mock:
            self.mel_128 = GpuLogMelProsodyExtractorV400(n_mels=80).to(device)
            torch.manual_seed(303)
            self._mock_proj = nn.Linear(80, 2048, bias=False).to(device).eval()
            for p in self._mock_proj.parameters():
                p.requires_grad_(False)
            self.model = None
            self.processor = None
            return

        from transformers import AutoProcessor
        try:
            from transformers import Qwen3ASRForConditionalGeneration as _Q3Cls
        except ImportError:
            try:
                from transformers import AutoModelForMultimodalLM as _Q3Cls
            except ImportError:
                from transformers import AutoModel as _Q3Cls

        offline = bool(os.environ.get("HF_HUB_OFFLINE") == "1" or Path(model_dir_or_id).is_dir())
        self.processor = AutoProcessor.from_pretrained(model_dir_or_id, local_files_only=offline, trust_remote_code=True)
        self.model = _Q3Cls.from_pretrained(
            model_dir_or_id,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="sdpa",
            use_kernels=False,
            local_files_only=offline,
            trust_remote_code=True,
        ).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        aud_cfg = getattr(self.model.config, "audio_config", self.model.config)
        self.post_proj_dim = int(getattr(aud_cfg, "output_dim", getattr(aud_cfg, "d_model", 2048)))

    @torch.no_grad()
    def extract_12p5hz_batch(self, wavs_16k: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Batched `12.5 Hz` (`ceil(T_mel/8)`) post-projector extraction `[T_12p5, post_proj_dim]` per clip."""
        if not wavs_16k:
            return []
        if self.mock:
            return [self.extract_12p5hz_features(w) for w in wavs_16k]

        n_mels = [max(8, len(w) // 160) for w in wavs_16k]
        exp_t12s = [int(math.ceil(nm / float(AUDIO_SUBSAMPLE_STRIDE))) for nm in n_mels]
        fe = getattr(self.processor, "feature_extractor", self.processor)
        fe_kwargs: Dict[str, Any] = {
            "sampling_rate": 16000,
            "padding": True,
            "return_attention_mask": True,
            "return_tensors": "pt",
        }
        if self.device.type == "cuda":
            fe_kwargs["device"] = str(self.device)
        try:
            fe_out = fe([w.astype(np.float32) for w in wavs_16k], **fe_kwargs)
        except TypeError:
            fe_kwargs.pop("device", None)
            fe_out = fe([w.astype(np.float32) for w in wavs_16k], **fe_kwargs)

        feats = fe_out["input_features"].to(self.device)
        feat_mask = fe_out.get("input_features_mask", fe_out.get("attention_mask")).to(self.device, dtype=torch.long)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        with torch.amp.autocast(self.device.type, dtype=dtype, enabled=(self.device.type == "cuda")):
            if hasattr(self.model, "get_audio_features"):
                out = self.model.get_audio_features(
                    input_features=feats.to(dtype),
                    input_features_mask=feat_mask,
                )
                h_aut = getattr(out, "pooler_output", None)
                if h_aut is None:
                    h_aut = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            else:
                enc = getattr(self.model, "audio_tower", getattr(self.model, "audio_encoder", self.model))
                out = enc(input_features=feats.to(dtype), input_features_mask=feat_mask)
                h_aut = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                proj = getattr(self.model, "multi_modal_projector", None)
                if proj is not None:
                    h_aut = proj(h_aut)

        results: List[np.ndarray] = []
        if h_aut.ndim == 2:
            # Flat packed sequence across batch — split via exact `Qwen3ASR` per-item token counts!
            mel_lens = feat_mask.sum(dim=-1)
            if hasattr(self.processor, "_get_audio_token_length"):
                tok_lens = [int(x) for x in self.processor._get_audio_token_length(mel_lens)]
            else:
                tok_lens = [
                    (int(ml) // 100) * 13 + (int(math.ceil((int(ml) % 100) / 8.0)) if (int(ml) % 100) > 0 else 0)
                    for ml in mel_lens.tolist()
                ]
            off = 0
            for nm, exp_t12, tl in zip(n_mels, exp_t12s, tok_lens):
                hi = h_aut[off : off + tl]
                off += tl
                aligned = align_qwen3_aut_13hz_to_12p5hz(hi, nm)
                assert aligned.shape[0] == exp_t12, f"Qwen3-ASR alignment mismatch: {aligned.shape[0]} != {exp_t12}"
                results.append(aligned.cpu().float().numpy())
        else:
            for i, (nm, exp_t12) in enumerate(zip(n_mels, exp_t12s)):
                aligned = align_qwen3_aut_13hz_to_12p5hz(h_aut[i], nm)
                assert aligned.shape[0] == exp_t12, f"Qwen3-ASR alignment mismatch: {aligned.shape[0]} != {exp_t12}"
                results.append(aligned.cpu().float().numpy())
        return results

    @torch.no_grad()
    def extract_12p5hz_features(self, wav_16k: np.ndarray) -> np.ndarray:
        """Extract exact `12.5 Hz` (`ceil(T_mel/8)`) post-projector features `[T_12p5, post_proj_dim]` float32."""
        n_mel = max(8, len(wav_16k) // 160)
        exp_t12 = int(math.ceil(n_mel / float(AUDIO_SUBSAMPLE_STRIDE)))

        if self.mock:
            wt = torch.from_numpy(wav_16k.astype(np.float32)).unsqueeze(0).to(self.device)
            lm, _ = self.mel_128(wt)  # [1, T_mel, 80]
            # Simulate exact Qwen3-ASR 100-Mel chunk -> 13-token (13.0 Hz) output and pass through real 26:25 aligner!
            n_chunks = int(math.ceil(n_mel / 100.0))
            aut_chunks = []
            for ci in range(n_chunks):
                seg = lm[:, ci * 100 : (ci + 1) * 100, :]
                tok13 = seg[:, 0::8, :]  # exact ceil(len/8) -> 13 for full 100-Mel chunk!
                aut_chunks.append(self._mock_proj(tok13))
            h_aut = torch.cat(aut_chunks, dim=1)  # [1, T_aut, 2048]
            aligned = align_qwen3_aut_13hz_to_12p5hz(h_aut.squeeze(0), n_mel)
            assert aligned.shape[0] == exp_t12, f"Aligned len {aligned.shape[0]} != {exp_t12}"
            return aligned.cpu().float().numpy()

        return self.extract_12p5hz_batch([wav_16k])[0]

    @torch.no_grad()
    def transcribe_sponsor_batch(self, wavs_16k: Sequence[np.ndarray]) -> List[str]:
        """Batched BF16-safe sponsor transcription for Stage-2 MCN 13-gram leak audit."""
        if not wavs_16k:
            return []
        if self.mock or self.model is None or not hasattr(self.model, "generate"):
            return ["" for _ in wavs_16k]
        m_dtype = next(self.model.parameters()).dtype
        audio_list = [w.astype(np.float32) for w in wavs_16k]
        if hasattr(self.processor, "apply_transcription_request"):
            inputs = self.processor.apply_transcription_request(
                audio=audio_list,
                language=["Chinese"] * len(audio_list),
                return_tensors="pt",
            )
            inputs = {
                k: (v.to(device=self.device, dtype=m_dtype) if (torch.is_tensor(v) and v.is_floating_point()) else (v.to(self.device) if torch.is_tensor(v) else v))
                for k, v in inputs.items()
            }
            with torch.amp.autocast(self.device.type, dtype=m_dtype, enabled=(self.device.type == "cuda")):
                out_ids = self.model.generate(**inputs, max_new_tokens=192)
            gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
            return [str(self.processor.decode(gen_ids[i], return_format="transcription_only")) for i in range(len(audio_list))]
        inputs = self.processor(audio=audio_list, sampling_rate=16000, padding=True, return_tensors="pt")
        inputs = {
            k: (v.to(device=self.device, dtype=m_dtype) if (torch.is_tensor(v) and v.is_floating_point()) else (v.to(self.device) if torch.is_tensor(v) else v))
            for k, v in inputs.items()
        }
        with torch.amp.autocast(self.device.type, dtype=m_dtype, enabled=(self.device.type == "cuda")):
            gen_ids = self.model.generate(**inputs, max_new_tokens=192)
        return [str(t) for t in self.processor.batch_decode(gen_ids, skip_special_tokens=True)]

    @torch.no_grad()
    def transcribe_sponsor_clip(self, wav_16k: np.ndarray) -> str:
        """Sponsor-only transcription for Stage-2 MCN 13-gram leak audit."""
        return self.transcribe_sponsor_batch([wav_16k])[0]


class FireRedVadTeacherV400:
    """Frame-level 3-way `(p_speech, p_singing, p_music)` teacher at 12.5 Hz.

    Backend priority:
      1. Official `FireRedAed` Python API (`fireredasr2s.fireredvad` or `fireredvad`) on `model_dir` / `model_dir/AED`
      2. Real ONNX Runtime session (`*aed*.onnx` / `*.onnx` in `model_dir`)
      3. Explicit acoustic energy/ZCR fallback ONLY when `allow_acoustic_fallback=True` (mock/smoke tests!)
    """

    def __init__(self, model_dir: Optional[Path] = None, allow_acoustic_fallback: bool = False):
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.allow_fallback = bool(allow_acoustic_fallback)
        self._aed = None
        self._ort_sess = None
        self._mel_cpu = GpuLogMelProsodyExtractorV400(n_mels=80)
        load_errors: List[str] = []

        if self.model_dir is not None and self.model_dir.exists():
            # 1. Try official FireRedAed Python API first (exact 3-way speech/singing/music!)
            aed_dir = (self.model_dir / "AED") if (self.model_dir / "AED").is_dir() else self.model_dir
            if (aed_dir / "model.pth.tar").exists() or (aed_dir / "cmvn.ark").exists():
                for mod_name in ("fireredasr2s.fireredvad", "fireredvad"):
                    try:
                        mod = __import__(mod_name, fromlist=["FireRedAed", "FireRedAedConfig"])
                        cfg = mod.FireRedAedConfig(use_gpu=torch.cuda.is_available())
                        self._aed = mod.FireRedAed.from_pretrained(str(aed_dir), cfg)
                        break
                    except Exception as exc:
                        load_errors.append(f"{mod_name}: {type(exc).__name__}: {exc}")

            # 2. Fallback to ONNX Runtime if ONNX weights are provided
            if self._aed is None:
                onnx_cands = sorted(self.model_dir.rglob("*.onnx"), key=lambda p: (0 if "aed" in p.name.lower() else 1, p.name))
                if onnx_cands:
                    try:
                        import onnxruntime as ort
                        provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
                        self._ort_sess = ort.InferenceSession(str(onnx_cands[0]), providers=provs)
                    except Exception as exc:
                        load_errors.append(f"onnx({onnx_cands[0].name}): {type(exc).__name__}: {exc}")

        if self._aed is None and self._ort_sess is None and not self.allow_fallback:
            err_detail = "; ".join(load_errors) if load_errors else "no AED weights or .onnx found"
            raise RuntimeError(
                f"FireRedVAD/AED model not loadable from {model_dir} ({err_detail}). "
                "Ensure `soundfile`, `kaldiio`, `kaldi-native-fbank`, and `fireredvad` are installed "
                "and --firered-vad-dir points to FireRedVAD weights, or pass --mock-teachers for local tests."
            )

    @staticmethod
    def _pool_100hz_to_12p5hz(probs_100hz: np.ndarray, t12: int) -> np.ndarray:
        """Average-pool 100 Hz `[T, 3]` probabilities by 8x to exact 12.5 Hz `[t12, 3]`."""
        p = np.asarray(probs_100hz, dtype=np.float32)
        if p.ndim == 1:
            p = np.stack([p, np.zeros_like(p), np.zeros_like(p)], axis=-1)
        elif p.shape[-1] == 1:
            p = np.concatenate([p, np.zeros((p.shape[0], 2), dtype=np.float32)], axis=-1)
        elif p.shape[-1] > 3:
            p = p[:, :3]
        need = t12 * AUDIO_SUBSAMPLE_STRIDE
        if p.shape[0] < need:
            p = np.pad(p, ((0, need - p.shape[0]), (0, 0)), mode="edge" if p.shape[0] > 0 else "constant")
        else:
            p = p[:need]
        return np.clip(p.reshape(t12, AUDIO_SUBSAMPLE_STRIDE, 3).mean(axis=1), 0.0, 1.0).astype(np.float32)

    def extract_12p5hz_vad3(self, wav_16k: np.ndarray) -> np.ndarray:
        """Return `[T_12p5, 3]` float32 probabilities `(p_speech, p_singing, p_music)` in `[0, 1]`."""
        n_mel = max(8, len(wav_16k) // 160)
        t12 = int(math.ceil(n_mel / float(AUDIO_SUBSAMPLE_STRIDE)))

        # 1. Official FireRedAed 3-way `(speech, singing, music)` — in-memory PCM16 first (zero temp WAV I/O!)
        if self._aed is not None:
            pcm16 = np.clip(np.round(wav_16k.astype(np.float32) * 32767.0), -32768, 32767).astype(np.int16)
            try:
                _, probs = self._aed.detect(pcm16)
            except (TypeError, ValueError):
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tmp_wav = tf.name
                try:
                    with wave.open(tmp_wav, "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(16000)
                        wf.writeframes(pcm16.tobytes())
                    _, probs = self._aed.detect(tmp_wav)
                finally:
                    try:
                        os.unlink(tmp_wav)
                    except OSError:
                        pass
            if torch.is_tensor(probs):
                p_np = probs.detach().cpu().float().numpy()
            else:
                p_np = np.asarray(probs, dtype=np.float32)
            return self._pool_100hz_to_12p5hz(p_np, t12)

        # 2. Real ONNX Runtime backend (`*aed*.onnx` / `*vad*.onnx`)
        if self._ort_sess is not None:
            with torch.no_grad():
                lm, _ = self._mel_cpu(torch.from_numpy(wav_16k.astype(np.float32)).unsqueeze(0))
            feat = lm.numpy().astype(np.float32)  # [1, T_100hz, 80]
            in_meta = self._ort_sess.get_inputs()
            feeds: Dict[str, Any] = {}
            for inp in in_meta:
                nm = inp.name
                shp = inp.shape
                if "len" in nm.lower():
                    feeds[nm] = np.array([feat.shape[1]], dtype=np.int64)
                elif "cache" in nm.lower():
                    c_shp = [d if isinstance(d, int) and d > 0 else 1 for d in shp]
                    feeds[nm] = np.zeros(c_shp, dtype=np.float32)
                else:
                    feeds[nm] = feat
            outs = self._ort_sess.run(None, feeds)
            p = np.asarray(outs[0], dtype=np.float32)
            if p.ndim == 3:
                p = p[0]
            return self._pool_100hz_to_12p5hz(p, t12)

        # 3. Explicit acoustic energy / ZCR fallback (ONLY reachable when allow_acoustic_fallback=True!)
        frame_samp = 1280  # 80 ms @ 16 kHz
        pad_n = max(0, t12 * frame_samp - len(wav_16k))
        w = np.pad(wav_16k.astype(np.float32), (0, pad_n))[: t12 * frame_samp].reshape(t12, frame_samp)
        rms = np.sqrt(np.mean(w * w, axis=1) + 1e-8)
        zcr = np.mean((w[:, 1:] * w[:, :-1]) < 0.0, axis=1)
        act = np.clip((np.log10(rms + 1e-6) + 3.2) / 2.2, 0.0, 1.0)
        p_speech = np.clip(act * np.clip(1.0 - np.abs(zcr - 0.12) * 3.0, 0.1, 1.0), 0.0, 1.0)
        p_music = np.clip(act * np.clip(1.0 - zcr * 4.0, 0.0, 1.0) * 0.7, 0.0, 1.0)
        p_sing = np.clip(act * 0.25 * p_speech * p_music * 2.0, 0.0, 1.0)
        return np.stack([p_speech, p_sing, p_music], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Losses: Wave 1a (Audio), Wave 1b (Vision), Wave 2 (3-Tier Asymmetric + Video-Peak pAUC)
# ---------------------------------------------------------------------------

def compute_wave1a_audio_loss(
    pred_sem512: torch.Tensor,
    tgt_sem512: torch.Tensor,
    vad_logits: torch.Tensor,
    tgt_vad3: torch.Tensor,
    mask_12p5: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Cosine + SmoothL1 in variance-preserving PCA space + 1s InfoNCE + 3-way FireRedVAD BCE."""
    m = mask_12p5.float()
    denom = m.sum().clamp(min=1.0)

    cos = 1.0 - F.cosine_similarity(pred_sem512.float(), tgt_sem512.float(), dim=-1, eps=1e-6)
    sl1 = F.smooth_l1_loss(pred_sem512.float(), tgt_sem512.float(), reduction="none").mean(dim=-1)
    loss_sem = ((0.6 * cos + 0.4 * sl1) * m).sum() / denom

    B, T, D = pred_sem512.shape
    n_sec = T // 12
    if n_sec >= 2:
        t_use = n_sec * 12
        m_s = m[:, :t_use].reshape(B * n_sec, 12)
        valid_s = m_s.sum(dim=1) > 6.0
        if int(valid_s.sum().item()) >= 4:
            # Mask padded frames BEFORE averaging so `train_aux_aud_sem_proj.bias` cannot pollute partial 1s chunks!
            mw = m_s[valid_s].unsqueeze(-1)  # [N_val, 12, 1]
            mw_sum = mw.sum(dim=1).clamp(min=1.0)
            p_raw = (pred_sem512[:, :t_use].float().reshape(B * n_sec, 12, D)[valid_s] * mw).sum(dim=1) / mw_sum
            t_raw = (tgt_sem512[:, :t_use].float().reshape(B * n_sec, 12, D)[valid_s] * mw).sum(dim=1) / mw_sum
            p_s = F.normalize(p_raw, dim=-1)
            t_s = F.normalize(t_raw, dim=-1)
            logits_nce = torch.matmul(p_s, t_s.transpose(0, 1)) / 0.07
            lbl = torch.arange(p_s.shape[0], device=p_s.device)
            loss_nce = 0.5 * (F.cross_entropy(logits_nce, lbl) + F.cross_entropy(logits_nce.t(), lbl))
        else:
            loss_nce = pred_sem512.new_tensor(0.0, dtype=torch.float32)
    else:
        loss_nce = pred_sem512.new_tensor(0.0, dtype=torch.float32)

    vad_bce = F.binary_cross_entropy_with_logits(vad_logits.float(), tgt_vad3.float(), reduction="none").mean(dim=-1)
    loss_vad = (vad_bce * m).sum() / denom

    w_cfg = V400_WAVE_CONFIG["wave1a_audio"]["loss_weights"]
    total = w_cfg["cos_l1"] * loss_sem + w_cfg["infonce_1s"] * loss_nce + w_cfg["vad_bce"] * loss_vad
    return {"loss": total, "loss_sem": loss_sem.detach(), "loss_nce": loss_nce.detach(), "loss_vad": loss_vad.detach()}


def compute_wave1b_vision_loss(
    pred_dense: torch.Tensor,
    tgt_dense: torch.Tensor,
    pred_regions: torch.Tensor,
    tgt_regions: torch.Tensor,
    vis_mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Dense patch-grid + 4-region SigLIP 2 NaFlex distillation loss (strictly masked by vis_mask)."""
    m = vis_mask.float().clamp(0.0, 1.0)
    denom = m.sum().clamp(min=1.0)
    d_cos = (1.0 - F.cosine_similarity(pred_dense.float(), tgt_dense.float(), dim=-1, eps=1e-6)).mean(dim=-1)
    d_sl1 = F.smooth_l1_loss(pred_dense.float(), tgt_dense.float(), reduction="none").mean(dim=(-1, -2))
    r_cos = (1.0 - F.cosine_similarity(pred_regions.float(), tgt_regions.float(), dim=-1, eps=1e-6)).mean(dim=-1)
    r_sl1 = F.smooth_l1_loss(pred_regions.float(), tgt_regions.float(), reduction="none").mean(dim=(-1, -2))
    loss_d = ((0.7 * d_cos + 0.3 * d_sl1) * m).sum() / denom
    loss_r = ((0.7 * r_cos + 0.3 * r_sl1) * m).sum() / denom
    total = 0.5 * loss_d + 0.5 * loss_r
    return {"loss": total, "loss_dense": loss_d.detach(), "loss_reg": loss_r.detach()}


def _gaussian_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    beta: float = 2.0,
    gamma: float = 1.5,
) -> torch.Tensor:
    """v4.0.2 CenterNet-style Gaussian focal loss (`beta=2.0, gamma=1.5`, zero-sync safe denominator)."""
    probs = torch.sigmoid(logits.float()).clamp(1e-5, 1.0 - 1e-5)
    w = weights.float()
    pos_m = targets >= 0.99
    neg_w = torch.pow((1.0 - targets).clamp(min=0.0), float(beta))
    pos_loss = -torch.pow(1.0 - probs, float(gamma)) * torch.log(probs)
    neg_loss = -neg_w * torch.pow(probs, float(gamma)) * torch.log(1.0 - probs)
    elem = torch.where(pos_m, pos_loss, neg_loss)
    n_pos = (pos_m & (w > 0.0)).float().sum()
    denom = torch.where(n_pos > 0.0, n_pos.clamp(min=4.0), w.sum().clamp(min=1.0))
    return (elem * w).sum() / denom


def compute_wave2_multimodal_loss(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    pauc_bank: Optional[VramHardNegBankPaucV320] = None,
    pauc_weight: float = 0.20,
    pauc_push_only: bool = False,
    onset_pauc_weight: float = 0.0,
    onset_pauc_margin: float = 0.5,
    vis_aux_weight: float = 0.20,
    va_1hz_aux_weight: float = 0.15,
    core_loss_weight: float = 0.80,
    dice_loss_weight: float = 0.40,
    asym_start_weight: float = 0.15,
    dt_end_weight: float = 0.20,
    z_hinge_bound: float = 8.0,
    z_loss_hinge_weight: float = 2e-3,
    z_loss_l2_weight: float = 1e-4,
    label_smoothing: float = 0.02,
    intra_up_ls_eps: float = 0.05,
    per_sample_dice: bool = False,
    hn4_sp_aux_weight: float = 0.0,
    hn4_sp_aux_margin: float = 1.0,
    bwd_hit_weight: float = 0.0,
    temporal_lookahead_sec: int = 60,
    loop_deep_sup_w0: float = 0.0,
    loop_stage_b_kl_w: float = 0.0,
    is_vod_full: bool = True,
) -> Dict[str, torch.Tensor]:
    """v4.0.4-FINAL Hardened Preload-Bidirectional & Partial-Loop Multimodal Loss."""
    lp = out["logit_promo_t"].float()
    lc = out["logit_core_t"].float() if "logit_core_t" in out else lp
    ls = out["logit_start_t"].float()
    le = out["logit_end_t"].float()
    dt_e = out["dt_end_t"].float() if "dt_end_t" in out else torch.zeros_like(lp)
    m1 = out["mask_1hz"].float()
    zero = lp.new_tensor(0.0)

    aud_keep = batch["aud_keep"].float() if "aud_keep" in batch else torch.ones((lp.shape[0],), device=lp.device, dtype=torch.float32)
    use_fl = batch["use_frame_loss"].float().unsqueeze(-1)
    ls_eps = max(0.0, min(0.1, float(label_smoothing)))
    intra_eps = max(ls_eps, min(0.15, float(intra_up_ls_eps)))

    py = batch["promo_y"].float()
    cy = batch["core_y"].float() if "core_y" in batch else py
    base_pw = batch["promo_w"].float() * m1 * use_fl
    base_cw = (batch["core_w"].float() if "core_w" in batch else batch["promo_w"].float()) * m1 * use_fl
    pw = base_pw
    cw = base_cw
    if "first_in_seg_vis_sec" in batch:
        sec_idx = torch.arange(lp.shape[1], device=lp.device, dtype=torch.float32).unsqueeze(0)
        pre_vis_p = (
            (aud_keep.unsqueeze(-1) < 0.5)
            & (py > 0.5)
            & (sec_idx < torch.floor(batch["first_in_seg_vis_sec"].float()).unsqueeze(-1))
        )
        pre_vis_c = (
            (aud_keep.unsqueeze(-1) < 0.5)
            & (cy > 0.5)
            & (sec_idx < torch.floor(batch["first_in_seg_vis_sec"].float()).unsqueeze(-1))
        )
        pw = torch.where(pre_vis_p, torch.zeros_like(pw), pw)
        cw = torch.where(pre_vis_c, torch.zeros_like(cw), cw)

    # P0-4: Per-sample negative label smoothing (`ls_intra=0.05` on `is_intra_up_neg`, `ls_eps=0.01` elsewhere)
    if "is_intra_up_neg" in batch:
        is_intra = (batch["is_intra_up_neg"].float() > 0.5).unsqueeze(-1)
        neg_ls = torch.where(is_intra, torch.full_like(py, intra_eps), torch.full_like(py, ls_eps))
    else:
        neg_ls = torch.full_like(py, ls_eps)
    py_sm = torch.where(py > 0.5, torch.full_like(py, 1.0 - 0.5 * ls_eps), neg_ls)
    cy_sm = torch.where(cy > 0.5, torch.full_like(cy, 1.0 - 0.5 * ls_eps), neg_ls)

    bce_p = F.binary_cross_entropy_with_logits(lp, py_sm, reduction="none")
    pw_sum = pw.sum()
    loss_promo = torch.where(pw_sum > 0.0, (bce_p * pw).sum() / pw_sum.clamp(min=1.0), zero)

    bce_c = F.binary_cross_entropy_with_logits(lc, cy_sm, reduction="none")
    cw_sum = cw.sum()
    loss_core = torch.where(cw_sum > 0.0, (bce_c * cw).sum() / cw_sum.clamp(min=1.0), zero)

    def _compute_soft_dice(logits_x: torch.Tensor, y_x: torch.Tensor, m_x: torch.Tensor) -> torch.Tensor:
        prob_x = torch.sigmoid(logits_x) * m_x
        y_m = y_x * m_x
        if per_sample_dice:
            # P0-7: Per-Sample Soft-Dice with `valid_d = (y_m.sum(1) >= 3.0)` & `clamp(len/10, max=1.0)`!
            y_len = y_m.sum(dim=1)
            valid_d = (y_len >= 3.0).float()
            w_len = torch.clamp(y_len / 10.0, max=1.0) * valid_d
            inter = (prob_x * y_m).sum(dim=1)
            denom = prob_x.sum(dim=1) + y_len
            d_i = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
            w_sum = w_len.sum()
            return torch.where(w_sum > 0.0, (d_i * w_len).sum() / w_sum.clamp(min=1.0), zero)
        inter = (prob_x * y_m).sum()
        denom = prob_x.sum() + y_m.sum()
        return torch.where(y_m.sum() > 0.5, 1.0 - (2.0 * inter + 1.0) / (denom + 1.0), zero)

    # Tier-1 Segment Soft-Dice on BOTH `promo` and `core` (skip `aud_keep==0`!)
    loss_dice = zero
    if dice_loss_weight > 0.0:
        t1_pos = ((batch["tier"] == TIER1_BSB_GOLD) & (batch["use_frame_loss"].float() > 0.5) & (aud_keep > 0.5)).float().unsqueeze(-1)
        mp_d = (pw > 0.0).float() * t1_pos
        mc_d = (cw > 0.0).float() * t1_pos
        dice_p = _compute_soft_dice(lp, py, mp_d)
        dice_c = _compute_soft_dice(lc, cy, mc_d)
        loss_dice = 0.5 * dice_p + 0.5 * dice_c

    sy = batch["start_y"].float()
    sw = batch["start_w"].float() * m1 * aud_keep.unsqueeze(-1)
    ey = batch["end_y"].float()
    ew = batch["end_w"].float() * m1 * aud_keep.unsqueeze(-1)
    loss_start = torch.where(sw.sum() > 0.0, _gaussian_focal_loss(ls, sy, sw, beta=2.0, gamma=1.5), zero)
    loss_end = torch.where(ew.sum() > 0.0, _gaussian_focal_loss(le, ey, ew, beta=2.0, gamma=1.5), zero)

    # v4.0.4 P0-7 Asymmetric early-cut brake (<=0.20 + 0.5x soft-segue brake, ZERO grad into `logit_start_t`!)
    def _compute_asym_brake(lp_in: torch.Tensor, lc_in: Optional[torch.Tensor]) -> torch.Tensor:
        if asym_start_weight <= 0.0 or not ("seg_starts_s" in batch and "seg_valid" in batch and "win_start" in batch):
            return zero
        t_abs = batch["win_start"].float().unsqueeze(1) + torch.arange(lp_in.shape[1], device=lp_in.device, dtype=torch.float32).unsqueeze(0) + 0.5
        s_st = batch["seg_starts_s"].float().unsqueeze(-1)
        s_sj = batch["seg_sjits_s"].float().unsqueeze(-1)
        base_va = (batch["seg_valid"].float().unsqueeze(-1) > 0.5) & (batch["tier"] == TIER1_BSB_GOLD).view(-1, 1, 1) & (aud_keep > 0.5).view(-1, 1, 1)
        clean_neg_m = m1 * (py < 0.5).float() * (pw > 0.0).float()

        va_hc = base_va & (s_sj <= 2.0)
        ign_pad = torch.clamp(0.75 * s_sj, min=2.5)
        pre_hc = (va_hc & (t_abs.unsqueeze(1) >= (s_st - 6.0)) & (t_abs.unsqueeze(1) < (s_st - ign_pad))).any(dim=1).float() * clean_neg_m

        va_ss = base_va & (s_sj > 2.0) & (s_sj <= 7.0)
        ss_hi = torch.clamp(0.75 * s_sj, max=6.0)
        ss_lo = torch.clamp(torch.clamp(0.75 * s_sj, min=6.0), max=10.0)
        pre_ss = (va_ss & (t_abs.unsqueeze(1) >= (s_st - ss_lo)) & (t_abs.unsqueeze(1) < (s_st - ss_hi))).any(dim=1).float() * clean_neg_m

        w_pre = 1.5 * pre_hc + 0.75 * pre_ss
        pre_sum = (pre_hc + 0.5 * pre_ss).sum()
        early_p = F.binary_cross_entropy_with_logits(lp_in, torch.full_like(lp_in, ls_eps), reduction="none")
        if lc_in is not None:
            early_c = F.binary_cross_entropy_with_logits(lc_in, torch.full_like(lc_in, ls_eps), reduction="none")
            early_comb = 0.5 * (early_p + early_c)
        else:
            early_comb = early_p
        return torch.where(pre_sum > 0.0, (w_pre * early_comb).sum() / pre_sum.clamp(min=1.0), zero)

    loss_asym_start = _compute_asym_brake(lp, lc)

    # Sub-second `dt_end` regression (`[-0.5, +0.5]s` on sharp Tier-1 ends `e_jit<=0.8s`)
    loss_dt_end = zero
    if dt_end_weight > 0.0 and "dt_end_y" in batch and "dt_end_w" in batch:
        dtw = batch["dt_end_w"].float() * m1 * aud_keep.unsqueeze(-1)
        dtw_sum = dtw.sum()
        sl1 = F.smooth_l1_loss(dt_e, batch["dt_end_y"].float(), beta=0.05, reduction="none")
        loss_dt_end = torch.where(dtw_sum > 0.0, (sl1 * dtw).sum() / dtw_sum.clamp(min=1.0), zero)

    # P0-3 Leak-free `L_bwd_hit`: independent FP32 `bwd_pb_aux` targeting true `future_core_y_mask` (zero `head_core` grad!)
    loss_bwd_hit = zero
    if (
        bwd_hit_weight > 0.0
        and ("bwd_pb_aux" in out)
        and int(temporal_lookahead_sec) >= 1
        and ("seg_starts_s" in batch and "seg_valid" in batch and "win_start" in batch)
    ):
        pb_aux = out["bwd_pb_aux"].float()  # [B, 60, 61]
        T_s = lp.shape[1]
        sec_g = torch.arange(T_s, device=lp.device, dtype=torch.long)
        delta_s = sec_g.unsqueeze(0) - sec_g.unsqueeze(1)  # [60, 60] = k - t
        max_bwd = min(20, int(temporal_lookahead_sec))
        fut_win = (delta_s >= 1) & (delta_s <= max_bwd)
        fut_core_y = fut_win.unsqueeze(0) & ((cy > 0.5) & (m1 > 0.5)).unsqueeze(1)
        has_fut_core = fut_core_y.any(dim=-1).float()

        t_abs_b = batch["win_start"].float().unsqueeze(1) + sec_g.float().unsqueeze(0) + 0.5
        s_st_b = batch["seg_starts_s"].float().unsqueeze(-1)
        s_va_b = (batch["seg_valid"].float().unsqueeze(-1) > 0.5) & (batch["tier"] == TIER1_BSB_GOLD).view(-1, 1, 1)
        onset_band = (s_va_b & (t_abs_b.unsqueeze(1) >= (s_st_b - 2.0)) & (t_abs_b.unsqueeze(1) <= (s_st_b + 2.0))).any(dim=1).float()
        bwd_m = m1 * onset_band * has_fut_core * (aud_keep > 0.5).float().unsqueeze(-1)
        bwd_sum = bwd_m.sum()
        mass = (pb_aux[:, :, 1:] * fut_core_y.float()).sum(dim=-1)
        nll_bwd = -torch.log(mass.clamp(min=1e-4))
        loss_bwd_hit = torch.where(bwd_sum > 0.0, (nll_bwd * bwd_m).sum() / bwd_sum.clamp(min=1.0), zero)

    # Softened MIL (`0.25*max + 0.75*lse(1.5)`): eliminates single-spike reward, enforces sustained body!
    tau_mil = 1.5
    valid_secs = m1.sum(dim=1).clamp(min=1.0)
    lc_masked = torch.where(m1 > 0.5, lc, torch.full_like(lc, -30.0))
    lp_masked = torch.where(m1 > 0.5, lp, torch.full_like(lp, -30.0))
    core_lse = (torch.logsumexp(lc_masked * tau_mil, dim=1) - torch.log(valid_secs)) / tau_mil
    core_max = lc_masked.max(dim=1).values
    vid_core_logit = 0.25 * core_max + 0.75 * core_lse
    promo_lse = (torch.logsumexp(lp_masked * tau_mil, dim=1) - torch.log(valid_secs)) / tau_mil
    promo_max = lp_masked.max(dim=1).values
    vid_promo_logit = 0.25 * promo_max + 0.75 * promo_lse

    # P0-7: Zero-sync bounded `HN4_SELFPROMO` auxiliary ranking loss (`0.08 * softplus(lc_max - 1.0)`)
    loss_hn4_sp = zero
    if hn4_sp_aux_weight > 0.0 and "hn4_subkind" in batch:
        is_hn4sp = ((batch["tier"] == TIER0_CLEAN_HN) & (batch["hn4_subkind"] == 2) & (aud_keep > 0.5)).float()
        n_sp = is_hn4sp.sum()
        loss_hn4_sp = torch.where(
            n_sp > 0.0,
            (F.softplus(core_max - float(hn4_sp_aux_margin)) * is_hn4sp).sum() / n_sp.clamp(min=1.0),
            zero,
        )

    mil_w = batch["use_mil_loss"].float() if "use_mil_loss" in batch else torch.ones_like(vid_core_logit)
    mil_y = batch["video_mil_y"].float()
    mil_sum = mil_w.sum()
    bce_mil_c = F.binary_cross_entropy_with_logits(vid_core_logit, mil_y, reduction="none")
    bce_mil_p = F.binary_cross_entropy_with_logits(vid_promo_logit, mil_y, reduction="none")
    loss_mil = torch.where(mil_sum > 0.0, (0.5 * (bce_mil_c + bce_mil_p) * mil_w).sum() / mil_sum.clamp(min=1.0), zero)

    # Core-anchored pAUC bank STRICTLY gated by `pauc_eligible > 0.5` (excludes INTRA_UP_NEG & HN4_SELFPROMO!)
    loss_pauc = zero
    pauc_elig = batch["pauc_eligible"].float() if "pauc_eligible" in batch else torch.ones_like(mil_w)
    if pauc_bank is not None:
        active_pauc = (mil_w > 0.5) & (aud_keep > 0.5) & (pauc_elig > 0.5)
        if bool(active_pauc.any()):
            is_clean_neg = batch["tier"][active_pauc] == TIER0_CLEAN_HN
            if pauc_push_only:
                pauc_bank.push_only(vid_core_logit[active_pauc], mil_y[active_pauc], is_clean_neg)
            elif pauc_weight > 0.0:
                loss_pauc = pauc_bank.compute_loss(vid_core_logit[active_pauc], mil_y[active_pauc], is_clean_neg)

    # Optional legacy Onset-pAUC (disabled in v4.0.2 by default: `onset_pauc_weight=0.0`)
    loss_onset_pauc = zero
    if onset_pauc_weight > 0.0 and "onset_seg_mask" in batch and "onset_seg_valid" in batch:
        osm = batch["onset_seg_mask"].float() * m1.unsqueeze(1) * aud_keep.view(-1, 1, 1)
        seg_cnt = osm.sum(dim=-1)
        seg_act = (batch["onset_seg_valid"].float() > 0.5) & (seg_cnt > 0.5) & (aud_keep.unsqueeze(-1) > 0.5)
        neg_m = (batch["tier"] == TIER0_CLEAN_HN) & (aud_keep > 0.5) & (pauc_elig > 0.5)
        if bool(seg_act.any()) and bool(neg_m.any()):
            lp_exp = lp.unsqueeze(1).expand_as(osm)
            lp_osm = torch.where(osm > 0.5, lp_exp, torch.full_like(lp_exp, -30.0))
            seg_max = lp_osm.max(dim=-1).values
            seg_lse = (torch.logsumexp(lp_osm * 2.0, dim=-1) - torch.log(seg_cnt.clamp(min=1.0))) / 2.0
            seg_score = 0.7 * seg_max + 0.3 * seg_lse
            neg_v = promo_max[neg_m]
            if pauc_bank is not None and pauc_bank.filled >= pauc_bank.min_fill:
                tau_onset = lp.new_tensor(pauc_bank.current_tau())
            else:
                tau_onset = torch.quantile(neg_v.detach(), 0.90).clamp(-4.0, 9.0)
            pos_pen = F.softplus(tau_onset + float(onset_pauc_margin) - seg_score[seg_act]).mean()
            nk = min(int(neg_v.numel()), max(2, int(math.ceil(0.25 * int(neg_v.numel())))))
            hard_neg_v = torch.topk(neg_v, k=nk, largest=True, sorted=False).values
            neg_pen = F.softplus(hard_neg_v - (tau_onset - 0.5 * float(onset_pauc_margin))).mean()
            loss_onset_pauc = 0.5 * pos_pen + 0.5 * neg_pen

    # Local 1Hz V/A Arbiter Auxiliary Supervision (keeps `aud_1hz_head` & `vis_1hz_head` calibrated!)
    loss_va_1hz = zero
    if va_1hz_aux_weight > 0.0 and "logit_a_1hz" in out and "logit_v_1hz" in out:
        la1 = out["logit_a_1hz"].float()
        lv1 = out["logit_v_1hz"].float()
        vp1 = out["vis_1hz_pres"].float()
        wa1 = cw * aud_keep.unsqueeze(-1)
        wv1 = base_cw * vp1
        la1_l = torch.where(wa1.sum() > 0.0, (F.binary_cross_entropy_with_logits(la1, cy_sm, reduction="none") * wa1).sum() / wa1.sum().clamp(min=1.0), zero)
        lv1_l = torch.where(wv1.sum() > 0.0, (F.binary_cross_entropy_with_logits(lv1, cy_sm, reduction="none") * wv1).sum() / wv1.sum().clamp(min=1.0), zero)
        loss_va_1hz = 0.5 * la1_l + 0.5 * lv1_l

    # Per-frame 4Q Visual Auxiliary Head (`vis_in_win & in_bounds & use_frame_loss`, 0 deployed bytes!)
    loss_vis_aux = zero
    if vis_aux_weight > 0.0 and "vis_aux_logits" in out:
        vl = out["vis_aux_logits"].float()
        v_pos = batch["vis_frame_pos"]
        v_in_win = batch["vis_in_win"].float() if "vis_in_win" in batch else batch["vis_frame_mask"].float()
        v_sec = torch.div(v_pos, 50, rounding_mode="trunc")
        in_bounds = (v_pos >= 0) & (v_sec >= 0) & (v_sec < lp.shape[1])
        v_sec_clamped = v_sec.clamp(0, lp.shape[1] - 1)
        v_y = torch.gather(cy_sm, 1, v_sec_clamped)
        v_pw = torch.gather(base_cw, 1, v_sec_clamped)
        v_w = v_pw * batch["vis_frame_mask"].float() * v_in_win * in_bounds.float()
        vw_sum = v_w.sum()
        bce_v = F.binary_cross_entropy_with_logits(vl, v_y, reduction="none")
        loss_vis_aux = torch.where(vw_sum > 0.0, (bce_v * v_w).sum() / vw_sum.clamp(min=1.0), zero)

    # v4.0.2 Frame-Normalized Peak Hinge Z-Loss (`[-8, +8]`, divided by `m1.sum()`, kills 70x batch-sum brake!)
    zb = float(z_hinge_bound)
    m1_denom = m1.sum().clamp(min=1.0)
    hinge_excess = 0.5 * (F.relu(lp.abs() - zb).square() + F.relu(lc.abs() - zb).square()) * m1
    loss_z_hinge = hinge_excess.sum() / m1_denom
    loss_z_l2 = (0.5 * (lp.square() + lc.square()) * m1).sum() / m1_denom
    loss_z = float(z_loss_hinge_weight) * loss_z_hinge + float(z_loss_l2_weight) * loss_z_l2

    # Loop Deep Supervision (`w0=0.35 / w1=0.65`) + Stage-B VOD-only `promo` Depth-Distill (NEVER touches `core`!)
    promo_bnd_final = (
        loss_promo
        + float(dice_loss_weight) * loss_dice
        + 0.50 * loss_start
        + 0.50 * loss_end
        + float(asym_start_weight) * loss_asym_start
        + float(dt_end_weight) * loss_dt_end
    )
    loss_loop_kl = zero
    if "logit_promo_k0" in out and float(loop_deep_sup_w0) > 0.0:
        lp0 = out["logit_promo_k0"].float()
        ls0 = out["logit_start_k0"].float()
        le0 = out["logit_end_k0"].float()
        dte0 = out["dt_end_k0"].float()
        l_prm0 = torch.where(pw_sum > 0.0, (F.binary_cross_entropy_with_logits(lp0, py_sm, reduction="none") * pw).sum() / pw_sum.clamp(min=1.0), zero)
        l_dice0 = zero
        if dice_loss_weight > 0.0:
            t1_pos = ((batch["tier"] == TIER1_BSB_GOLD) & (batch["use_frame_loss"].float() > 0.5) & (aud_keep > 0.5)).float().unsqueeze(-1)
            mp_d0 = (pw > 0.0).float() * t1_pos
            mc_d0 = (cw > 0.0).float() * t1_pos
            l_dice0 = 0.5 * _compute_soft_dice(lp0, py, mp_d0) + 0.5 * _compute_soft_dice(lc, cy, mc_d0)
        l_st0 = torch.where(sw.sum() > 0.0, _gaussian_focal_loss(ls0, sy, sw, beta=2.0, gamma=1.5), zero)
        l_ed0 = torch.where(ew.sum() > 0.0, _gaussian_focal_loss(le0, ey, ew, beta=2.0, gamma=1.5), zero)
        l_as0 = _compute_asym_brake(lp0, None)
        l_dt0 = zero
        if dt_end_weight > 0.0 and "dt_end_y" in batch and "dt_end_w" in batch:
            dtw = batch["dt_end_w"].float() * m1 * aud_keep.unsqueeze(-1)
            dtw_sum = dtw.sum()
            l_dt0 = torch.where(dtw_sum > 0.0, (F.smooth_l1_loss(dte0, batch["dt_end_y"].float(), beta=0.05, reduction="none") * dtw).sum() / dtw_sum.clamp(min=1.0), zero)
        promo_bnd_k0 = (
            l_prm0
            + float(dice_loss_weight) * l_dice0
            + 0.50 * l_st0
            + 0.50 * l_ed0
            + float(asym_start_weight) * l_as0
            + float(dt_end_weight) * l_dt0
        )
        w0 = max(0.0, min(0.5, float(loop_deep_sup_w0)))
        promo_bnd_term = w0 * promo_bnd_k0 + (1.0 - w0) * promo_bnd_final
        if float(loop_stage_b_kl_w) > 0.0 and is_vod_full:
            p_tgt = torch.sigmoid(lp.detach()).clamp(1e-5, 1.0 - 1e-5)
            kl_el = F.binary_cross_entropy_with_logits(lp0, p_tgt, reduction="none") - (
                -(p_tgt * torch.log(p_tgt) + (1.0 - p_tgt) * torch.log(1.0 - p_tgt))
            )
            kl_m = (pw > 0.0).float() * m1
            kl_sum = kl_m.sum()
            loss_loop_kl = torch.where(kl_sum > 0.0, (kl_el.clamp(min=0.0) * kl_m).sum() / kl_sum.clamp(min=1.0), zero)
    else:
        promo_bnd_term = promo_bnd_final

    total = (
        promo_bnd_term
        + float(core_loss_weight) * loss_core
        + float(bwd_hit_weight) * loss_bwd_hit
        + float(hn4_sp_aux_weight) * loss_hn4_sp
        + float(loop_stage_b_kl_w) * loss_loop_kl
        + 0.25 * loss_mil
        + float(pauc_weight) * loss_pauc
        + float(onset_pauc_weight) * loss_onset_pauc
        + float(va_1hz_aux_weight) * loss_va_1hz
        + float(vis_aux_weight) * loss_vis_aux
        + loss_z
    )

    with torch.no_grad():
        pos_bins = (cy > 0.5) & (cw > 0.0)
        pos_body_p50 = torch.median(lc[pos_bins]) if bool(pos_bins.any()) else zero
        neg_rows = (batch["tier"] == TIER0_CLEAN_HN) & (aud_keep > 0.5) & (pauc_elig > 0.5)
        neg_max_p95 = torch.quantile(core_max[neg_rows], 0.95) if bool(neg_rows.any()) else zero

    return {
        "loss": total,
        "loss_promo": loss_promo.detach(),
        "loss_core": loss_core.detach(),
        "loss_dice": loss_dice.detach(),
        "loss_start": loss_start.detach(),
        "loss_end": loss_end.detach(),
        "loss_asym_start": loss_asym_start.detach(),
        "loss_dt_end": loss_dt_end.detach(),
        "loss_bwd_hit": loss_bwd_hit.detach(),
        "loss_hn4_sp": loss_hn4_sp.detach(),
        "loss_loop_kl": loss_loop_kl.detach(),
        "loss_va_1hz": loss_va_1hz.detach(),
        "loss_mil": loss_mil.detach(),
        "loss_pauc": loss_pauc.detach(),
        "loss_onset_pauc": loss_onset_pauc.detach(),
        "loss_vis_aux": loss_vis_aux.detach(),
        "loss_z": loss_z.detach(),
        "vid_logit": vid_core_logit.detach(),
        "pos_body_p50": pos_body_p50.detach(),
        "neg_max_p95": neg_max_p95.detach(),
    }


# ---------------------------------------------------------------------------
# 3. Unified Forward Helper (v4.0.2 Pre/Post-AGC Aug + 80/15/5 VOD-Seek-Live!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _augment_wav_pre_agc_v402(
    wav: torch.Tensor,
    valid_samples: Optional[torch.Tensor],
    noise_bank: Optional[GpuVramNoiseBankV400],
    aud_keep: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """v4.0.2 Pre-AGC `+-12 dB` gain + soft-clip + 3-band FFT EQ + real BGM bank, plus post-AGC `+-3 dB` jitter."""
    B_w, N_w = wav.shape
    dev = wav.device
    active = (aud_keep > 0.5) if aud_keep is not None else torch.ones((B_w,), device=dev, dtype=torch.bool)
    x = wav.float()

    # 1. Pre-AGC wide gain (`+-12 dB`)
    gain_db = torch.empty((B_w, 1), device=dev, dtype=torch.float32).uniform_(-12.0, 12.0)
    gain = torch.where(active.view(B_w, 1), torch.pow(10.0, gain_db / 20.0), torch.ones((B_w, 1), device=dev))
    x = x * gain

    # 2. Soft-clip saturation (`p=0.25`, simulates loud/hot Bilibili mic clipping)
    clip_m = (torch.rand(B_w, device=dev) < 0.25) & active
    if bool(clip_m.any()):
        drive = torch.empty((B_w, 1), device=dev, dtype=torch.float32).uniform_(1.5, 4.0)
        x_sc = torch.tanh(x * drive) / torch.tanh(drive)
        x = torch.where(clip_m.view(B_w, 1), x_sc, x)

    # 3. 3-band smooth FFT tilt EQ (`p=0.40`, `+-4 dB` low/mid/high)
    eq_m = (torch.rand(B_w, device=dev) < 0.40) & active
    if bool(eq_m.any()) and N_w >= 512:
        idx_eq = torch.nonzero(eq_m, as_tuple=False).squeeze(-1)
        x_sub = x[idx_eq]
        spec = torch.fft.rfft(x_sub, dim=-1)
        n_bins = spec.shape[-1]
        k = int(idx_eq.numel())
        g_pts = torch.pow(10.0, torch.empty((k, 1, 3), device=dev, dtype=torch.float32).uniform_(-4.0, 4.0) / 20.0)
        curve = F.interpolate(g_pts, size=n_bins, mode="linear", align_corners=True).squeeze(1)
        x_eq = torch.fft.irfft(spec * curve, n=N_w, dim=-1)
        x = x.clone()
        x[idx_eq] = x_eq

    # 4. Real in-domain Bilibili CLEAN BGM / room-tone bank (`p=0.50`, `SNR 8-25 dB`)
    if noise_bank is not None:
        x = noise_bank.augment_batch(
            x,
            prob=0.50,
            snr_db_range=(8.0, 25.0),
            valid_samples=valid_samples,
            active_mask=aud_keep,
        )

    # 5. Post-AGC residual gain jitter (`+-3 dB`, applied inside `mel_ext` AFTER causal AGC!)
    post_db = torch.empty((B_w, 1), device=dev, dtype=torch.float32).uniform_(-3.0, 3.0)
    post_gain = torch.where(active.view(B_w, 1), torch.pow(10.0, post_db / 20.0), torch.ones((B_w, 1), device=dev))
    return x.to(wav.dtype), post_gain


def _apply_right_trunc_seek_batch(b_dev: Dict[str, torch.Tensor], trunc_sec: int) -> Dict[str, torch.Tensor]:
    """Simulate a `15s` seek preload probe by cleanly right-truncating masks at `trunc_sec` without corrupting MIL labels."""
    out = dict(b_dev)
    t_mel = int(trunc_sec) * 100
    t_pros = int(trunc_sec) * 2
    t_tick = int(trunc_sec) * 50

    if "mel_mask" in out:
        mm = out["mel_mask"].clone()
        if t_mel < mm.shape[1]:
            mm[:, t_mel:] = 0.0
        out["mel_mask"] = mm
    if "pros_mask" in out:
        pm = out["pros_mask"].clone()
        if t_pros < pm.shape[1]:
            pm[:, t_pros:] = 0.0
        out["pros_mask"] = pm
    if "vis_frame_mask" in out and "vis_frame_pos" in out:
        vm = out["vis_frame_mask"].clone()
        vm = vm * (out["vis_frame_pos"] < t_tick).to(vm.dtype)
        out["vis_frame_mask"] = vm
    if "use_mil_loss" in out and "promo_y" in out and "tier" in out:
        py = out["promo_y"].float()
        has_pos_trunc = (py[:, : min(py.shape[1], int(trunc_sec))].max(dim=1).values > 0.5)
        is_seg_pos = (out["tier"] == TIER1_BSB_GOLD) | (out["tier"] == TIER2_DM_DOUBLE)
        drop_mil = is_seg_pos & (out["video_mil_y"].float() > 0.5) & (~has_pos_trunc)
        out["use_mil_loss"] = torch.where(drop_mil, torch.zeros_like(out["use_mil_loss"]), out["use_mil_loss"])
    return out


def _run_model_on_window_batch(
    model: MeguvizOmniV400Model,
    b_dev: Dict[str, torch.Tensor],
    mel_ext: Optional[GpuLogMelProsodyExtractorV400],
    noise_bank: Optional[GpuVramNoiseBankV400] = None,
    training: bool = False,
    return_vis_aux: bool = False,
    lookahead_ticks: Optional[int] = None,
    temporal_lookahead_sec: Optional[int] = None,
    return_backbone_feats: bool = False,
    return_aux_override: Optional[bool] = None,
) -> Dict[str, torch.Tensor]:
    """Run MeguvizOmniV400Model on precomputed `mel` (smoke) or raw `wav` (real `.tar` shards!) with v4.0.2 dual-mode lookahead."""
    aud_keep = b_dev["aud_keep"].float() if "aud_keep" in b_dev else None
    dev = b_dev["vis_images"].device

    if lookahead_ticks is None or temporal_lookahead_sec is None:
        la_t = int(V400_OMNI_ARCH["fusion_lookahead_ticks"]) if lookahead_ticks is None else int(lookahead_ticks)
        t_la = int(V400_OMNI_ARCH["temporal_lookahead_sec"]) if temporal_lookahead_sec is None else int(temporal_lookahead_sec)
    else:
        la_t = int(lookahead_ticks)
        t_la = int(temporal_lookahead_sec)

    if "mel" in b_dev and "pros_feat" in b_dev:
        mel = b_dev["mel"]
        aud_out = model.forward_audio(mel, b_dev["mel_mask"], b_dev["aud_pos_ids"], return_aux=False)
        pros8 = b_dev["pros_feat"]
    else:
        assert mel_ext is not None, "Real WAV batch requires GpuLogMelProsodyExtractorV400!"
        wav = b_dev["wav"]
        post_gain: Optional[torch.Tensor] = None
        if training:
            wav, post_gain = _augment_wav_pre_agc_v402(
                wav, b_dev.get("valid_samples"), noise_bank=noise_bank, aud_keep=aud_keep
            )
        mel, pros5 = mel_ext(wav, post_agc_gain=post_gain)  # [B, T_mel, 80], [B, T_2hz, 5]
        if training:
            # v4.0.2 SpecAugment (`p=0.40`, 2 time masks <=300ms + 2 freq masks <=10 bins, `aud_keep>0.5` only!)
            B_m, T_m, F_m = mel.shape
            sa_mask = torch.rand(B_m, device=mel.device) < 0.40
            if aud_keep is not None:
                sa_mask = sa_mask & (aud_keep > 0.5)
            if bool(sa_mask.any()):
                mel = mel.clone()
                for i_sa in torch.nonzero(sa_mask, as_tuple=False).squeeze(-1).tolist():
                    for _ in range(2):
                        t_len = int(torch.randint(4, min(31, max(5, T_m)), (1,), device=mel.device).item())
                        t_st = int(torch.randint(0, max(1, T_m - t_len), (1,), device=mel.device).item())
                        mel[i_sa, t_st : t_st + t_len, :] = 0.0
                    for _ in range(2):
                        f_len = int(torch.randint(2, min(11, max(3, F_m)), (1,), device=mel.device).item())
                        f_st = int(torch.randint(0, max(1, F_m - f_len), (1,), device=mel.device).item())
                        mel[i_sa, :, f_st : f_st + f_len] = 0.0
        # Run Audio first so its 3-way `vad_probs` cleanly populate `pros_feat[:, :, 5:8]`!
        aud_out = model.forward_audio(mel, b_dev["mel_mask"], b_dev["aud_pos_ids"], return_aux=False)
        pros8 = merge_prosody5_with_vad3(pros5, aud_out["vad_probs"])

    # V1: Zero `q_aud` on `aud_keep == 0` rows (wipes out silent-mel constant signature while keeping `q_mask` active for Vision cross-attn!)
    q_aud = aud_out["q_aud"]
    if aud_keep is not None:
        q_aud = q_aud * aud_keep.to(q_aud.dtype).view(-1, 1, 1)

    B, Nf, C, H, W = b_dev["vis_images"].shape
    q4, _ = model.vision(
        b_dev["vis_images"].reshape(B * Nf, C, H, W),
        b_dev["vis_coords_2d"].reshape(B * Nf, -1, 2),
        b_dev["vis_res_tier_id"].reshape(B * Nf),
        b_dev["vis_frame_mask"].reshape(B * Nf),
        return_dense=False,
    )
    n_q = q4.shape[1]
    vis_tok = q4.reshape(B, Nf * n_q, model.cfg["dim"])
    vis_tok_mask = b_dev["vis_frame_mask"].unsqueeze(-1).expand(-1, -1, n_q).reshape(B, Nf * n_q)
    vis_tok_pos = b_dev["vis_frame_pos"].unsqueeze(-1).expand(-1, -1, n_q).reshape(B, Nf * n_q)

    la_t_tensor = torch.tensor([la_t], device=dev, dtype=torch.long)
    t_la_tensor = torch.tensor([t_la], device=dev, dtype=torch.long)
    ft = model.forward_fusion_temporal(
        q_aud, aud_out["q_mask"], b_dev["q_aud_pos"],
        vis_tok, vis_tok_mask, vis_tok_pos,
        pros8, b_dev["pros_mask"], b_dev["pros_pos"],
        lookahead_ticks=la_t_tensor,
        temporal_lookahead_sec=t_la_tensor,
        return_aux=(bool(training) if return_aux_override is None else bool(return_aux_override)),
    )
    ft["vad_logits"] = aud_out["vad_logits"]
    ft["vad_probs"] = aud_out["vad_probs"]
    if return_vis_aux:
        ft["vis_aux_logits"] = model.predict_vis_aux_logits(q4.reshape(B, Nf, n_q, -1))
    if return_backbone_feats:
        ft["_q_aud"] = q_aud
        ft["_q_mask"] = aud_out["q_mask"]
        ft["_vis_tok"] = vis_tok
        ft["_vis_tok_mask"] = vis_tok_mask
        ft["_vis_tok_pos"] = vis_tok_pos
        ft["_pros8"] = pros8
    return ft


# ---------------------------------------------------------------------------
# 4. Right-Truncated <2s Causal Streaming Evaluator & UP-Deduped EVT Calibration
# ---------------------------------------------------------------------------

def _auroc_pr_simple(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    s = np.asarray(scores, dtype=np.float64)
    y = (np.asarray(labels, dtype=np.float64) > 0.5).astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord)
    fp = np.cumsum(1 - y_ord)
    tpr = tp / float(n_pos)
    fpr = fp / float(n_neg)
    _trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    roc = float(_trap(tpr, fpr))
    prec = tp / np.maximum(1.0, tp + fp)
    ap = float((prec * y_ord).sum() / float(n_pos))
    return roc, ap


def _binom_cdf_le(n: int, p: float, k: int) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lg_n1 = math.lgamma(n + 1)
    acc = 0.0
    for j in range(k + 1):
        lp_j = lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        acc += math.exp(lp_j)
    return min(1.0, acc)


def _clopper_pearson_order_thr(neg_peaks: Sequence[float], target_fpr: float, confidence: float = 0.95) -> Dict[str, Any]:
    """Exact Clopper-Pearson one-sided UCB order-statistic threshold for strict `score > thr` firing."""
    arr = np.sort(np.asarray(neg_peaks, dtype=np.float64).reshape(-1))
    if arr.size == 0:
        return {"thr": 0.0, "n": 0, "k_exceed": 0, "q_eff": 1.0, "conf_true_le_target": 1.0}
    n = int(arr.size)
    alpha = max(1e-6, 1.0 - float(confidence))
    best_k = 0
    for k in range(n):
        if _binom_cdf_le(n, float(target_fpr), k) <= alpha:
            best_k = k
        else:
            break
    idx = max(0, min(n - 1, n - 1 - best_k))
    thr = float(arr[idx])
    conf = 1.0 - _binom_cdf_le(n, float(target_fpr), best_k)
    q_eff = float(idx) / float(max(1, n - 1)) if n > 1 else 1.0
    return {
        "thr": round(thr, 4),
        "n": n,
        "k_exceed": int(best_k),
        "q_eff": round(q_eff, 5),
        "conf_true_le_target": round(conf, 5),
    }


def _pot_gpd_quantile_check(neg_peaks: Sequence[float], target_fprs: Sequence[float] = (0.05, 0.025)) -> Dict[str, Any]:
    """Peaks-Over-Threshold GPD tail cross-check (Method of Moments, zero scipy dependency)."""
    arr = np.sort(np.asarray(neg_peaks, dtype=np.float64))
    n = int(arr.size)
    m = min(max(20, int(round(0.15 * n))), max(1, n - 1))
    if n < 30 or m < 10:
        return {"fitted": False, "n": n}
    u = float(arr[n - 1 - m])
    exc = arr[n - m :] - u
    exc = exc[exc >= 0.0]
    mean_e = float(np.mean(exc))
    var_e = float(np.var(exc))
    if mean_e <= 1e-6 or var_e <= 1e-9:
        return {"fitted": False, "n": n, "u": round(u, 4)}
    xi = float(np.clip(0.5 * (1.0 - (mean_e * mean_e) / var_e), -0.35, 0.35))
    beta = float(max(1e-4, 0.5 * mean_e * (1.0 + (mean_e * mean_e) / var_e)))
    p_u = float(m) / float(n)
    out: Dict[str, Any] = {"fitted": True, "n": n, "m_tail": m, "u": round(u, 4), "xi": round(xi, 4), "beta": round(beta, 4)}
    for tfpr in target_fprs:
        ratio = max(1e-6, p_u / float(tfpr))
        if abs(xi) < 1e-4:
            q_val = u + beta * math.log(ratio)
        else:
            q_val = u + (beta / xi) * (math.pow(ratio, xi) - 1.0)
        out[f"gpd_thr_{tfpr:.3f}"] = round(float(q_val), 4)
    return out


def _extract_strict_causal_onset_peaks(
    score_1hz: np.ndarray,
    valid_1hz: np.ndarray,
    win_start: float,
    seg_starts: np.ndarray,
    seg_ends: np.ndarray,
    seg_sjits: np.ndarray,
    seg_valid: np.ndarray,
    window_sec: float = 2.0,
) -> List[Tuple[float, float]]:
    """Return list of `(peak_score, s_jit)` strictly inside `st < win_start + k + 1.0 <= min(st + window_sec, ed)`."""
    hits: List[Tuple[float, float]] = []
    n_bins = int(score_1hz.shape[0])
    bin_ends = float(win_start) + np.arange(n_bins, dtype=np.float64) + 1.0
    for si in range(int(seg_valid.shape[0])):
        if float(seg_valid[si]) < 0.5:
            continue
        st = float(seg_starts[si])
        ed = float(seg_ends[si])
        sj = float(seg_sjits[si])
        hi = min(st + float(window_sec), ed)
        m_on = valid_1hz & (bin_ends > st) & (bin_ends <= hi)
        if np.any(m_on):
            hits.append((float(score_1hz[m_on].max()), sj))
    return hits


@torch.no_grad()
def evaluate_causal_streaming_split(
    model: MeguvizOmniV400Model,
    loader: Any,
    device: torch.device,
    mel_ext: Optional[GpuLogMelProsodyExtractorV400] = None,
    use_bf16: bool = False,
    fixed_thr_logit: Optional[float] = None,
    start_alpha: float = 0.0,
    collect_cross_diag: bool = False,
    return_raw: bool = False,
    lookahead_ticks: Optional[int] = None,
    temporal_lookahead_sec: Optional[int] = None,
    use_k0_aux: bool = False,
) -> Tuple[float, Dict[str, Any]]:
    was_train = model.training
    model.eval()
    vid_scores: List[float] = []
    vid_labels: List[float] = []
    vid_ups: List[int] = []
    vid_tiers: List[int] = []
    onset_2s_all: List[float] = []
    onset_2s_lowjit: List[float] = []
    neg_up_peaks: Dict[int, List[float]] = {}
    neg_vid_peaks: List[float] = []

    raw_lp: List[np.ndarray] = []
    raw_lc: List[np.ndarray] = []
    raw_ls: List[np.ndarray] = []
    raw_le: List[np.ndarray] = []
    raw_dte: List[np.ndarray] = []
    raw_m1: List[np.ndarray] = []
    raw_ws: List[float] = []
    raw_seg_st: List[np.ndarray] = []
    raw_seg_ed: List[np.ndarray] = []
    raw_seg_sj: List[np.ndarray] = []
    raw_seg_va: List[np.ndarray] = []

    diag_acc: Dict[str, Dict[str, List[float]]] = {}
    if collect_cross_diag and hasattr(model, "set_cross_diag_enabled"):
        model.set_cross_diag_enabled(True)

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.amp.autocast("cpu", enabled=False)
    )
    try:
        for b in loader:
            b_dev = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
            with amp_ctx:
                out = _run_model_on_window_batch(
                    model, b_dev, mel_ext=mel_ext, noise_bank=None, training=False,
                    lookahead_ticks=lookahead_ticks, temporal_lookahead_sec=temporal_lookahead_sec,
                    return_aux_override=bool(use_k0_aux),
                )
            if collect_cross_diag and hasattr(model, "get_cross_diag"):
                for lname, dvals in model.get_cross_diag().items():
                    slot = diag_acc.setdefault(lname, {k: [] for k in dvals})
                    for dk, dv in dvals.items():
                        slot[dk].append(float(dv))

            lp_t = out["logit_promo_k0"] if (use_k0_aux and "logit_promo_k0" in out) else out["logit_promo_t"]
            ls_t = out["logit_start_k0"] if (use_k0_aux and "logit_start_k0" in out) else out["logit_start_t"]
            le_t = out["logit_end_k0"] if (use_k0_aux and "logit_end_k0" in out) else out["logit_end_t"]
            dte_t = out["dt_end_k0"] if (use_k0_aux and "dt_end_k0" in out) else (out["dt_end_t"] if "dt_end_t" in out else torch.zeros_like(lp_t))
            lp = lp_t.float().cpu().numpy()
            lc = out["logit_core_t"].float().cpu().numpy() if "logit_core_t" in out else lp
            ls = ls_t.float().cpu().numpy()
            le = le_t.float().cpu().numpy()
            dt_e = dte_t.float().cpu().numpy()
            m1 = out["mask_1hz"].float().cpu().numpy()
            mil_y = b["video_mil_y"].numpy()
            tiers = b["tier"].numpy()
            ups = b["up_mid"].numpy()
            has_seg = "seg_valid" in b and "win_start" in b
            ws_arr = b["win_start"].numpy() if has_seg else None
            sst_arr = b["seg_starts_s"].numpy() if has_seg else None
            sed_arr = b["seg_ends_s"].numpy() if has_seg else None
            ssj_arr = b["seg_sjits_s"].numpy() if has_seg else None
            sva_arr = b["seg_valid"].numpy() if has_seg else None
            sy = b["start_y"].numpy() if not has_seg else None

            # Use balanced `0.5*(lp + lc)` peak score (aligns with v4.0.2 core-anchored body + promo segue!)
            base_mat = 0.5 * lp + 0.5 * lc
            if float(start_alpha) != 0.0:
                score_mat = base_mat + float(start_alpha) * (1.0 / (1.0 + np.exp(-np.clip(ls, -30.0, 30.0))))
            else:
                score_mat = base_mat

            for i in range(lp.shape[0]):
                valid = m1[i] > 0.5
                pk = float(score_mat[i, valid].max()) if np.any(valid) else -20.0
                vid_scores.append(pk)
                vid_labels.append(float(mil_y[i]))
                vid_ups.append(int(ups[i]))
                vid_tiers.append(int(tiers[i]))
                raw_lp.append(lp[i])
                raw_ls.append(ls[i])
                raw_m1.append(m1[i])
                raw_lc.append(lc[i])
                raw_le.append(le[i])
                raw_dte.append(dt_e[i])
                raw_ws.append(float(ws_arr[i]) if ws_arr is not None else 0.0)
                raw_seg_st.append(sst_arr[i] if sst_arr is not None else np.full((4,), -1.0, np.float32))
                raw_seg_ed.append(sed_arr[i] if sed_arr is not None else np.full((4,), -1.0, np.float32))
                raw_seg_sj.append(ssj_arr[i] if ssj_arr is not None else np.full((4,), 99.0, np.float32))
                raw_seg_va.append(sva_arr[i] if sva_arr is not None else np.zeros((4,), np.float32))

                if int(tiers[i]) == TIER0_CLEAN_HN:
                    neg_up_peaks.setdefault(int(ups[i]), []).append(pk)
                    neg_vid_peaks.append(pk)
                elif int(tiers[i]) == TIER1_BSB_GOLD:
                    if has_seg:
                        seg_hits = _extract_strict_causal_onset_peaks(
                            score_mat[i], valid, float(ws_arr[i]),
                            sst_arr[i], sed_arr[i], ssj_arr[i], sva_arr[i], window_sec=2.0,
                        )
                        for h_sc, sj in seg_hits:
                            onset_2s_all.append(h_sc)
                            if sj <= 2.0:
                                onset_2s_lowjit.append(h_sc)
                    elif sy is not None and float(sy[i].max()) > 0.5:
                        st_idx = int(np.argmax(sy[i]))
                        w_end = min(int(lp.shape[1]), st_idx + 2)
                        seg_v = valid[st_idx:w_end]
                        if np.any(seg_v):
                            val_h = float(score_mat[i, st_idx:w_end][seg_v].max())
                            onset_2s_all.append(val_h)
                            onset_2s_lowjit.append(val_h)
    finally:
        if collect_cross_diag and hasattr(model, "set_cross_diag_enabled"):
            model.set_cross_diag_enabled(False)
        if was_train:
            model.train()

    up_bucket: Dict[Tuple[int, int], List[float]] = {}
    for sc, lb, up in zip(vid_scores, vid_labels, vid_ups):
        up_bucket.setdefault((up, int(lb > 0.5)), []).append(sc)
    dedup_sc = np.array([float(np.mean(v)) for v in up_bucket.values()], dtype=np.float64)
    dedup_lb = np.array([float(k[1]) for k in up_bucket.keys()], dtype=np.float64)

    roc, pr = _auroc_pr_simple(dedup_sc, dedup_lb)
    dedup_neg_peaks = [float(np.max(v)) for v in neg_up_peaks.values()]
    neg_arr = np.sort(np.asarray(dedup_neg_peaks, dtype=np.float64)) if dedup_neg_peaks else np.array([0.0], dtype=np.float64)

    if fixed_thr_logit is not None:
        thr_used = float(fixed_thr_logit)
    else:
        n_neg = int(neg_arr.size)
        k_nom = int(math.floor(0.05 * n_neg))
        thr_used = float(neg_arr[max(0, min(n_neg - 1, n_neg - 1 - k_nom))]) if dedup_neg_peaks else 0.0

    # Strict `score > thr` firing rule matches exact Clopper-Pearson order statistics!
    fpr_up = float(np.mean([p > thr_used for p in dedup_neg_peaks])) if dedup_neg_peaks else 0.0
    fpr_vid = float(np.mean([p > thr_used for p in neg_vid_peaks])) if neg_vid_peaks else 0.0
    rec_2s_all = float(np.mean([h > thr_used for h in onset_2s_all])) if onset_2s_all else 0.0
    rec_2s_lowjit = float(np.mean([h > thr_used for h in onset_2s_lowjit])) if onset_2s_lowjit else 0.0

    # V11: Multi-quantile `onset_pauc_2s` suppresses single-point q=0.95 selection noise!
    if fixed_thr_logit is None and dedup_neg_peaks and onset_2s_all:
        q_recs = []
        for q_v in (0.93, 0.95, 0.975):
            tq = float(np.quantile(neg_arr, q_v))
            q_recs.append(float(np.mean([h > tq for h in onset_2s_all])))
        onset_pauc_2s = float(np.mean(q_recs))
    else:
        onset_pauc_2s = rec_2s_all

    # v4.0.2: Fast O(T) window-level Viterbi Event-F1@0.5 & IoU_med (stops Soup/QAT from rewarding spiky collapsed models!)
    win_tp = win_fp = win_fn = 0
    win_ious: List[float] = []
    if raw_lp:
        is_bidir_ev = (temporal_lookahead_sec is None) or (int(temporal_lookahead_sec) > 0)
        v_cfg = CutPointDecoderCfg(model_is_bidir=is_bidir_ev, trim_right_non_eof_s=(12 if is_bidir_ev else 0), min_dur_s=(4 if raw_lp[0].shape[0] < 30 else 8))
        # Calibrate quick window-event threshold on Tier-0 negatives (or use fixed_thr_logit if supplied)
        neg_ev_by_up: Dict[int, float] = {}
        cached_evs: List[List[Dict[str, Any]]] = []
        for idx_r in range(len(raw_lp)):
            evs = decode_viterbi_events(
                raw_lp[idx_r], raw_lc[idx_r], raw_ls[idx_r], raw_le[idx_r],
                raw_dte[idx_r], raw_m1[idx_r] > 0.5, v_cfg,
            )
            cached_evs.append(evs)
            if vid_tiers[idx_r] == TIER0_CLEAN_HN:
                mx_e = max((float(e["s_seg"]) for e in evs), default=-20.0)
                u_id = vid_ups[idx_r]
                if u_id not in neg_ev_by_up or mx_e > neg_ev_by_up[u_id]:
                    neg_ev_by_up[u_id] = mx_e
        if fixed_thr_logit is not None:
            ev_thr = float(fixed_thr_logit)
        elif neg_ev_by_up:
            ev_arr = np.sort(np.asarray(list(neg_ev_by_up.values()), dtype=np.float64))
            k_ev = int(math.floor(0.05 * ev_arr.size))
            ev_thr = float(ev_arr[max(0, min(ev_arr.size - 1, ev_arr.size - 1 - k_ev))])
        else:
            ev_thr = 0.0

        for idx_r, evs in enumerate(cached_evs):
            fired = [e for e in evs if float(e["s_seg"]) > ev_thr]
            t_r = vid_tiers[idx_r]
            if t_r == TIER0_CLEAN_HN:
                win_fp += len(fired)
            elif t_r == TIER1_BSB_GOLD:
                ws_r = raw_ws[idx_r]
                win_len_r = float(raw_lp[idx_r].shape[0])
                gts_rel: List[Tuple[float, float]] = []
                for si in range(int(raw_seg_va[idx_r].shape[0])):
                    if float(raw_seg_va[idx_r][si]) > 0.5:
                        a = max(0.0, float(raw_seg_st[idx_r][si]) - ws_r)
                        b_e = min(win_len_r, float(raw_seg_ed[idx_r][si]) - ws_r)
                        if b_e - a >= 3.0:
                            gts_rel.append((a, b_e))
                matched_g: Set[int] = set()
                for pe in fired:
                    best_iou, best_gi = 0.0, -1
                    for gi, (ga, gb) in enumerate(gts_rel):
                        if gi in matched_g:
                            continue
                        inter = max(0.0, min(float(pe["end_s"]), gb) - max(float(pe["start_s"]), ga))
                        uni = max(1e-6, max(float(pe["end_s"]), gb) - min(float(pe["start_s"]), ga))
                        iou = inter / uni
                        if iou > best_iou:
                            best_iou, best_gi = iou, gi
                    if best_gi >= 0 and best_iou >= 0.50:
                        win_tp += 1
                        matched_g.add(best_gi)
                        win_ious.append(best_iou)
                    else:
                        win_fp += 1
                win_fn += max(0, len(gts_rel) - len(matched_g))

    win_ev_f1 = float((2.0 * win_tp) / max(1, 2 * win_tp + win_fp + win_fn))
    win_iou_med = float(np.median(win_ious)) if win_ious else 0.0

    sel_score = 0.35 * pr + 0.25 * roc + 0.25 * win_ev_f1 + 0.15 * onset_pauc_2s
    metrics: Dict[str, Any] = {
        "sel_score": round(sel_score, 6),
        "tf_score": round(0.55 * pr + 0.45 * roc, 6),
        "win_event_f1_05": round(win_ev_f1, 6),
        "win_iou_med": round(win_iou_med, 6),
        "up_dedup_roc": round(roc, 6),
        "up_dedup_pr": round(pr, 6),
        "onset_pauc_2s": round(onset_pauc_2s, 6),
        "onset_2s_rec_at_thr": round(rec_2s_all, 6),
        "onset_2s_lowjit_rec_at_thr": round(rec_2s_lowjit, 6),
        "up_dedup_fpr_at_thr": round(fpr_up, 6),
        "per_vid_fpr_at_thr": round(fpr_vid, 6),
        "thr_5fpr_logit": round(thr_used, 4),
        "thr_is_fixed": fixed_thr_logit is not None,
        "start_alpha": round(float(start_alpha), 4),
        "n_unique_up_pairs": len(up_bucket),
        "n_neg_ups": len(dedup_neg_peaks),
        "n_neg_vids": len(neg_vid_peaks),
        "n_onset_segs_all": len(onset_2s_all),
        "n_onset_segs_lowjit": len(onset_2s_lowjit),
    }
    if diag_acc:
        metrics["cross_diag"] = {
            lname: {dk: round(float(np.mean(dv)), 5) for dk, dv in dslot.items()}
            for lname, dslot in diag_acc.items()
        }
    if return_raw:
        metrics["_raw"] = {
            "vid_scores": np.asarray(vid_scores, dtype=np.float64),
            "vid_labels": np.asarray(vid_labels, dtype=np.float64),
            "vid_ups": np.asarray(vid_ups, dtype=np.int64),
            "vid_tiers": np.asarray(vid_tiers, dtype=np.int64),
            "lp": np.stack(raw_lp, axis=0) if raw_lp else np.zeros((0, 60), np.float32),
            "lc": np.stack(raw_lc, axis=0) if raw_lc else np.zeros((0, 60), np.float32),
            "ls": np.stack(raw_ls, axis=0) if raw_ls else np.zeros((0, 60), np.float32),
            "le": np.stack(raw_le, axis=0) if raw_le else np.zeros((0, 60), np.float32),
            "dt_e": np.stack(raw_dte, axis=0) if raw_dte else np.zeros((0, 60), np.float32),
            "m1": np.stack(raw_m1, axis=0) if raw_m1 else np.zeros((0, 60), np.float32),
            "win_start": np.asarray(raw_ws, dtype=np.float32),
            "seg_starts_s": np.stack(raw_seg_st, axis=0) if raw_seg_st else np.zeros((0, 4), np.float32),
            "seg_ends_s": np.stack(raw_seg_ed, axis=0) if raw_seg_ed else np.zeros((0, 4), np.float32),
            "seg_sjits_s": np.stack(raw_seg_sj, axis=0) if raw_seg_sj else np.zeros((0, 4), np.float32),
            "seg_valid": np.stack(raw_seg_va, axis=0) if raw_seg_va else np.zeros((0, 4), np.float32),
        }
    return sel_score, metrics


@torch.no_grad()
def fit_up_dedup_evt_calibration(
    model: MeguvizOmniV400Model,
    cal_fit_loader: Any,
    device: torch.device,
    mel_ext: Optional[GpuLogMelProsodyExtractorV400] = None,
    use_bf16: bool = False,
) -> Dict[str, Any]:
    """Single-pass Pure-FP32 Clopper-Pearson EVT + POT/GPD + UP-Weighted Temp + 5-Fold CV `start_alpha` strictly on `cal_fit`."""
    _, met_raw = evaluate_causal_streaming_split(
        model, cal_fit_loader, device=device, mel_ext=mel_ext,
        use_bf16=use_bf16, start_alpha=0.0, collect_cross_diag=True, return_raw=True,
    )
    raw = met_raw.pop("_raw")
    lp = raw["lp"]
    lc = raw.get("lc", lp)
    ls = raw["ls"]
    m1 = raw["m1"]
    labels = raw["vid_labels"]
    ups = raw["vid_ups"]
    tiers = raw["vid_tiers"]
    ws = raw["win_start"]
    seg_st = raw["seg_starts_s"]
    seg_ed = raw["seg_ends_s"]
    seg_sj = raw["seg_sjits_s"]
    seg_va = raw["seg_valid"]
    n_vids = int(lp.shape[0])
    sig_ls = 1.0 / (1.0 + np.exp(-np.clip(ls.astype(np.float64), -30.0, 30.0)))
    base_combo = 0.5 * lp.astype(np.float64) + 0.5 * lc.astype(np.float64)

    def _scores_for_alpha(alpha_val: float) -> Tuple[np.ndarray, Dict[int, List[float]], List[Tuple[int, float]]]:
        sc_mat = base_combo + float(alpha_val) * sig_ls if alpha_val != 0.0 else base_combo
        v_pks = np.empty((n_vids,), dtype=np.float64)
        neg_by_up: Dict[int, List[float]] = {}
        onset_by_up: List[Tuple[int, float]] = []
        for i in range(n_vids):
            val = m1[i] > 0.5
            pk = float(sc_mat[i, val].max()) if np.any(val) else -20.0
            v_pks[i] = pk
            if int(tiers[i]) == TIER0_CLEAN_HN:
                neg_by_up.setdefault(int(ups[i]), []).append(pk)
            elif int(tiers[i]) == TIER1_BSB_GOLD:
                for h_sc, _sj in _extract_strict_causal_onset_peaks(
                    sc_mat[i], val, float(ws[i]), seg_st[i], seg_ed[i], seg_sj[i], seg_va[i], window_sec=2.0
                ):
                    onset_by_up.append((int(ups[i]), h_sc))
        return v_pks, neg_by_up, onset_by_up

    # 1. 5-fold UP-disjoint CV on `cal_fit` for bounded `alpha * sigmoid(logit_start_t)` (V11)
    uniq_ups = sorted(set(int(u) for u in ups.tolist()))
    up_to_fold = {u: (idx % 5) for idx, u in enumerate(uniq_ups)}
    adopted_alpha = 0.0
    alpha_cv_report: List[Dict[str, Any]] = []
    if len(uniq_ups) >= 25:
        base_v_pks, base_neg_up, base_onsets = _scores_for_alpha(0.0)
        base_fold_recs: List[float] = []
        base_fold_fprs: List[float] = []
        for f in range(5):
            tr_negs = [max(v) for u, v in base_neg_up.items() if up_to_fold[u] != f]
            va_negs = [max(v) for u, v in base_neg_up.items() if up_to_fold[u] == f]
            va_ons = [h for u, h in base_onsets if up_to_fold[u] == f]
            thr_f = _clopper_pearson_order_thr(tr_negs, 0.05, 0.95)["thr"]
            base_fold_recs.append(float(np.mean([h > thr_f for h in va_ons])) if va_ons else 0.0)
            base_fold_fprs.append(float(np.mean([p > thr_f for p in va_negs])) if va_negs else 0.0)

        best_gain = 0.0
        for cand_a in (0.25, 0.5, 0.75, 1.0, 1.5):
            _, c_neg_up, c_onsets = _scores_for_alpha(cand_a)
            wins = 0
            gains: List[float] = []
            fprs: List[float] = []
            fpr_deltas: List[float] = []
            for f in range(5):
                tr_negs = [max(v) for u, v in c_neg_up.items() if up_to_fold[u] != f]
                va_negs = [max(v) for u, v in c_neg_up.items() if up_to_fold[u] == f]
                va_ons = [h for u, h in c_onsets if up_to_fold[u] == f]
                thr_f = _clopper_pearson_order_thr(tr_negs, 0.05, 0.95)["thr"]
                rec_f = float(np.mean([h > thr_f for h in va_ons])) if va_ons else 0.0
                fpr_f = float(np.mean([p > thr_f for p in va_negs])) if va_negs else 0.0
                d_rec = rec_f - base_fold_recs[f]
                gains.append(d_rec)
                fprs.append(fpr_f)
                fpr_deltas.append(fpr_f - base_fold_fprs[f])
                if d_rec >= 0.025:
                    wins += 1
            mean_gain = float(np.mean(gains))
            mean_fpr = float(np.mean(fprs))
            max_fpr_delta = float(np.max(fpr_deltas))
            alpha_cv_report.append({
                "alpha": cand_a,
                "fold_wins_ge_2p5": wins,
                "mean_rec2s_gain": round(mean_gain, 5),
                "mean_val_fpr": round(mean_fpr, 5),
                "max_fold_fpr_delta": round(max_fpr_delta, 5),
            })
            if wins >= 4 and mean_fpr <= 0.055 and max_fpr_delta <= 0.03 and mean_gain > best_gain:
                best_gain = mean_gain
                adopted_alpha = float(cand_a)

    # 2. Exact Clopper-Pearson order statistics + POT/GPD tail check using adopted `start_alpha`
    fin_v_pks, fin_neg_up, fin_onsets = _scores_for_alpha(adopted_alpha)
    dedup_neg_peaks = [float(max(v)) for v in fin_neg_up.values()]
    neg_sorted = np.sort(np.asarray(dedup_neg_peaks, dtype=np.float64)) if dedup_neg_peaks else np.array([0.0], dtype=np.float64)
    n_neg = int(neg_sorted.size)
    k_nom = int(math.floor(0.05 * n_neg))
    thr_5fpr_nominal = round(float(neg_sorted[max(0, min(n_neg - 1, n_neg - 1 - k_nom))]), 4) if dedup_neg_peaks else 0.0
    cp_5_ucb = _clopper_pearson_order_thr(dedup_neg_peaks, target_fpr=0.05, confidence=0.95)
    cp_2p5_ucb = _clopper_pearson_order_thr(dedup_neg_peaks, target_fpr=0.025, confidence=0.95)
    gpd_check = _pot_gpd_quantile_check(dedup_neg_peaks, target_fprs=(0.05, 0.025))

    # 3. UP-weighted 1D NLL temperature on `cal_fit` video peaks (prevents prolific UPs skewing T!)
    best_t = 1.0
    if n_vids >= 4 and len(set(int(x > 0.5) for x in labels.tolist())) >= 2:
        pair_counts: Dict[Tuple[int, int], int] = {}
        for u, lb in zip(ups.tolist(), labels.tolist()):
            key = (int(u), int(lb > 0.5))
            pair_counts[key] = pair_counts.get(key, 0) + 1
        sample_w = torch.tensor(
            [1.0 / float(pair_counts[(int(u), int(lb > 0.5))]) for u, lb in zip(ups.tolist(), labels.tolist())],
            dtype=torch.float32,
        )
        sample_w = sample_w / sample_w.sum().clamp(min=1e-6)
        lt = torch.tensor(fin_v_pks, dtype=torch.float32)
        yt = torch.tensor(labels, dtype=torch.float32)
        best_nll = float("inf")
        for cand_t in np.linspace(0.5, 3.0, 51):
            nll = float((F.binary_cross_entropy_with_logits(lt / float(cand_t), yt, reduction="none") * sample_w).sum().item())
            if nll < best_nll:
                best_nll = nll
                best_t = round(float(cand_t), 3)

    return {
        "temperature_promo": best_t,
        "start_alpha": adopted_alpha,
        "start_alpha_cv": alpha_cv_report,
        "thr_5fpr_nominal": thr_5fpr_nominal,
        "thr_5fpr_ucb": cp_5_ucb["thr"],
        "thr_2p5fpr_ucb": cp_2p5_ucb["thr"],
        "thr_5fpr_logit": cp_5_ucb["thr"],  # Primary shipping threshold = Clopper-Pearson 5% UCB!
        "clopper_pearson_5fpr_ucb": cp_5_ucb,
        "clopper_pearson_2p5fpr_ucb": cp_2p5_ucb,
        "pot_gpd_check": gpd_check,
        "cal_fit_metrics": met_raw,
    }


def apply_modality_dropout(batch: Dict[str, torch.Tensor], cfg: Dict[str, float]) -> Dict[str, torch.Tensor]:
    """v4.0.1 V1-hardened modality dropout returning explicit `aud_keep/vis_keep/pros_keep`.

    Prevents silent-wav poisoning:
      - `aud_drop` triggers ONLY when `vis_keep==1` AND the window has real in-window visual frames
        (and for sponsor videos, at least 1 in-segment visual frame via `has_vis_in_seg`).
      - Zeroes `pros_mask` whenever `aud_keep==0` so acoustic prosody/VAD never leaks or poisons!
    """
    out = dict(batch)
    ref = out["mel"] if "mel" in out else out["wav"]
    B = ref.shape[0]
    dev = ref.device
    vis_keep = (torch.rand(B, device=dev) >= float(cfg["vis_drop"])).float()
    pro_keep = (torch.rand(B, device=dev) >= float(cfg["prosody_drop"])).float()

    has_vis = out["vis_frame_mask"].sum(dim=1) > 0.5
    has_vis_seg = (out["has_vis_in_seg"].float() > 0.5) if "has_vis_in_seg" in out else has_vis
    can_drop_aud = (vis_keep > 0.5) & has_vis & has_vis_seg
    aud_drop = (torch.rand(B, device=dev) < float(cfg["aud_drop"])) & can_drop_aud
    aud_keep = (~aud_drop).float()

    out["vis_frame_mask"] = out["vis_frame_mask"] * vis_keep.unsqueeze(-1)
    out["pros_mask"] = out["pros_mask"] * (pro_keep * aud_keep).unsqueeze(-1)
    if "mel" in out:
        out["mel"] = out["mel"] * aud_keep.view(B, 1, 1)
    else:
        out["wav"] = out["wav"] * aud_keep.view(B, 1)
    out["aud_keep"] = aud_keep
    out["vis_keep"] = vis_keep
    out["pros_keep"] = pro_keep * aud_keep
    return out


def _collect_dw_param_ids(model: nn.Module) -> Set[int]:
    dw_ids: Set[int] = set()
    for mod in model.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d)) and getattr(mod, "groups", 1) > 1:
            if getattr(mod, "weight", None) is not None:
                dw_ids.add(id(mod.weight))
    return dw_ids


def _is_matrix_weight(name: str, p: torch.Tensor, dw_ids: Optional[Set[int]] = None) -> bool:
    """True ONLY for dense 2D linear / pointwise conv weights (excludes norms, biases, emb, gates, k_null, queries, DW)."""
    if not name.endswith(".weight"):
        return False
    if p.ndim < 2:
        return False
    if "emb" in name:
        return False
    if dw_ids is not None and id(p) in dw_ids:
        return False
    return True


def build_wave2_param_groups(
    model: MeguvizOmniV400Model,
    lr_main: float,
    mnv4_lr_mult: float,
    include_vis_aux: bool = False,
    aud_pre_lr_mult: float = 1.0,
    weight_decay: float = 2.0e-2,
    loop_gate_lr_mult: float = 30.0,
    req_lr_mult: float = 5.0,
    split_af_anchor: bool = False,
    return_af_anchor: bool = False,
) -> Any:
    """v4.0.4-FINAL P0-1 & P0-6 param groups with explicit `loop_*`/`req_*` LR mults and split L2-SP anchor."""
    dw_ids = _collect_dw_param_ids(model)
    mnv4_p: List[torch.Tensor] = []
    vis_head_d, vis_head_nd = [], []
    aud_qf_d, aud_qf_nd = [], []
    aud_pre_d, aud_pre_nd = [], []
    fuse_d, fuse_nd = [], []
    loop_gate_p: List[torch.Tensor] = []
    loop_norm_p: List[torch.Tensor] = []
    req_d, req_nd = [], []
    vis_aux_d, vis_aux_nd = [], []
    mnv4_anchor: Dict[str, torch.Tensor] = {}
    af_anchor: Dict[str, torch.Tensor] = {}

    frozen_stat_names = {"prosody.in_mean", "prosody.in_inv_std"}
    for name, p in model.named_parameters():
        if name in frozen_stat_names:
            p.requires_grad_(False)
            continue
        if name.startswith("train_aux_vis_promo_head."):
            if include_vis_aux:
                p.requires_grad_(True)
                (vis_aux_d if _is_matrix_weight(name, p, dw_ids) else vis_aux_nd).append(p)
            else:
                p.requires_grad_(False)
            continue
        if name.startswith("train_aux_"):
            p.requires_grad_(False)
            continue

        p.requires_grad_(True)
        is_mat = _is_matrix_weight(name, p, dw_ids)
        if name.startswith(("temporal.loop_gate.", "temporal.loop_inj.")):
            loop_gate_p.append(p)
        elif name.startswith("temporal.loop_h_norms."):
            loop_norm_p.append(p)
        elif name.startswith("temporal.req_"):
            (req_d if is_mat else req_nd).append(p)
        elif name.startswith("vision.backbone."):
            mnv4_p.append(p)
            mnv4_anchor[name] = p.detach().clone()
        elif name.startswith("vision."):
            (vis_head_d if is_mat else vis_head_nd).append(p)
            if split_af_anchor and is_mat:
                af_anchor[name] = p.detach().clone()
        elif name.startswith("audio.qformer."):
            (aud_qf_d if is_mat else aud_qf_nd).append(p)
            if split_af_anchor and is_mat:
                af_anchor[name] = p.detach().clone()
        elif name.startswith("audio."):
            (aud_pre_d if is_mat else aud_pre_nd).append(p)
            if split_af_anchor and is_mat:
                af_anchor[name] = p.detach().clone()
        elif name.startswith(("prosody.", "fusion.", "temporal.")):
            (fuse_d if is_mat else fuse_nd).append(p)
            if split_af_anchor and is_mat:
                af_anchor[name] = p.detach().clone()
        else:
            raise AssertionError(f"Q5 orphan trainable parameter in MeguvizOmniV400Model: {name}")

    all_lists = [
        mnv4_p, vis_head_d, vis_head_nd, aud_qf_d, aud_qf_nd,
        aud_pre_d, aud_pre_nd, fuse_d, fuse_nd,
        loop_gate_p, loop_norm_p, req_d, req_nd,
        vis_aux_d, vis_aux_nd,
    ]
    covered = {id(p) for grp in all_lists for p in grp}
    expected = {
        id(p)
        for n, p in model.named_parameters()
        if (n not in frozen_stat_names)
        and ((not n.startswith("train_aux_")) or (include_vis_aux and n.startswith("train_aux_vis_promo_head.")))
    }
    assert covered == expected, f"Q5 coverage mismatch: {len(covered)} vs {len(expected)}"

    wd = float(weight_decay)
    wd_anchored = 0.0 if split_af_anchor else wd
    raw_groups = [
        {"params": mnv4_p, "lr": lr_main * mnv4_lr_mult, "weight_decay": 0.0, "name": "mnv4_folded", "sched_kind": "default"},
        {"params": vis_head_d, "lr": lr_main, "weight_decay": wd_anchored, "name": "vision_head_decay", "sched_kind": "default"},
        {"params": vis_head_nd, "lr": lr_main, "weight_decay": 0.0, "name": "vision_head_nodecay", "sched_kind": "default"},
        {"params": aud_qf_d, "lr": lr_main, "weight_decay": wd_anchored, "name": "audio_qformer_decay", "sched_kind": "default"},
        {"params": aud_qf_nd, "lr": lr_main, "weight_decay": 0.0, "name": "audio_qformer_nodecay", "sched_kind": "default"},
        {"params": aud_pre_d, "lr": lr_main * aud_pre_lr_mult, "weight_decay": wd_anchored, "name": "audio_pretrained_decay", "sched_kind": "audio_pretrained"},
        {"params": aud_pre_nd, "lr": lr_main * aud_pre_lr_mult, "weight_decay": 0.0, "name": "audio_pretrained_nodecay", "sched_kind": "audio_pretrained"},
        {"params": fuse_d, "lr": lr_main, "weight_decay": wd_anchored, "name": "fusion_prosody_temporal_decay", "sched_kind": "default"},
        {"params": fuse_nd, "lr": lr_main, "weight_decay": 0.0, "name": "fusion_prosody_temporal_nodecay", "sched_kind": "default"},
        {"params": loop_gate_p, "lr": lr_main * float(loop_gate_lr_mult), "weight_decay": 0.0, "name": "temporal_loop_gate_inj", "sched_kind": "default"},
        {"params": loop_norm_p, "lr": lr_main * float(req_lr_mult), "weight_decay": 0.0, "name": "temporal_loop_norms", "sched_kind": "default"},
        {"params": req_d, "lr": lr_main * float(req_lr_mult), "weight_decay": wd, "name": "temporal_req_decay", "sched_kind": "default"},
        {"params": req_nd, "lr": lr_main * float(req_lr_mult), "weight_decay": 0.0, "name": "temporal_req_nodecay", "sched_kind": "default"},
        {"params": vis_aux_d, "lr": lr_main, "weight_decay": wd, "name": "vis_aux_decay", "sched_kind": "default"},
        {"params": vis_aux_nd, "lr": lr_main, "weight_decay": 0.0, "name": "vis_aux_nodecay", "sched_kind": "default"},
    ]
    groups = [g for g in raw_groups if g["params"]]
    if return_af_anchor:
        return groups, mnv4_anchor, af_anchor
    return groups, mnv4_anchor


def compute_l2sp_penalty(model: MeguvizOmniV400Model, anchor: Dict[str, torch.Tensor]) -> torch.Tensor:
    acc: Optional[torch.Tensor] = None
    pmap = dict(model.named_parameters())
    for name, ref in anchor.items():
        p = pmap[name]
        term = (p.float() - ref.float()).square().sum()
        acc = term if acc is None else acc + term
    return acc if acc is not None else torch.tensor(0.0)


# ---------------------------------------------------------------------------
# 5. Stage Implementations (Production `.tar` + 2026 Teachers AND Smoke/Mock Modes!)
# ---------------------------------------------------------------------------

def stage_extract_teachers(
    work_dir: Path,
    shards_dir: Optional[Path],
    splits_json: Optional[Path],
    device: torch.device,
    qwen3_asr_dir: str = V400_TEACHER_SPEC["audio_semantic"]["repo_id"],
    firered_vad_dir: Optional[Path] = None,
    max_hours: float = 400.0,
    clip_sec: float = 30.0,
    smoke_test: bool = False,
    mock_teachers: bool = False,
) -> Dict[str, Any]:
    """Pre-Stage: Extract Qwen3-ASR-1.7B AuT (26:25 -> 12.5Hz, variance-preserving 512-d PCA int8) + FireRedVAD to NVMe."""
    t0 = time.perf_counter()
    bank_dir = work_dir / "teacher_bank"
    bank_dir.mkdir(parents=True, exist_ok=True)
    if smoke_test and shards_dir is None:
        rng = np.random.default_rng(400)
        raw_2048 = rng.standard_normal((256, 2048)).astype(np.float32)
        raw_2048[:, :4] *= 25.0
        codec = VariancePreservingPcaCodecV400(2048, 512)
        fit_rep = codec.fit(raw_2048)
        q8 = codec.encode_int8(raw_2048)
        rec = codec.decode_float32(q8)
        z_true = (raw_2048 - codec.mean[None, :]) @ codec.proj
        cos = float(np.mean(np.sum(rec * z_true, axis=1) / (np.linalg.norm(rec, axis=1) * np.linalg.norm(z_true, axis=1) + 1e-8)))
        assert cos > 0.999, f"Variance-preserving PCA int8 codec cosine too low: {cos}"
        codec.save(bank_dir / "pca_codec.npz")
        return {"mode": "smoke", "pca_int8_cos": round(cos, 6), **fit_rep}

    assert shards_dir is not None and shards_dir.exists(), "Real extraction requires --shards-dir!"
    tar_idx = TarShardIndexV400.build_or_load(shards_dir)
    purge_p = work_dir / "mcn_purged_bvids.json"
    purged: Set[str] = set()
    if purge_p.is_file():
        purged = set(json.loads(purge_p.read_text(encoding="utf-8")).get("purged_bvids", {}).keys())
    if splits_json is not None and splits_json.is_file():
        sp_data = json.loads(splits_json.read_text(encoding="utf-8"))
        train_bvids = [
            str(r["video_id"]) for r in sp_data.get("train_vid", [])
            if str(r["video_id"]) in tar_idx.entries and str(r["video_id"]) not in purged
        ]
    else:
        train_bvids = [b for b in tar_idx.bvids() if b not in purged]

    # Build curated clip list across the ENTIRE video (sponsor onsets + strided clean regions, up to 4 clips/video!)
    split_rec_map: Dict[str, Dict[str, Any]] = {}
    if splits_json is not None and splits_json.is_file():
        for r in sp_data.get("train_vid", []):
            split_rec_map[str(r["video_id"])] = r

    clips: List[Dict[str, Any]] = []
    tot_sec = 0.0
    max_sec = max_hours * 3600.0
    for bvid in train_bvids:
        if tot_sec >= max_sec:
            break
        meta = tar_idx.read_meta(bvid)
        rec_ref = split_rec_map.get(bvid, meta)
        dur = max(4.0, float(rec_ref.get("duration") or meta.get("duration") or clip_sec))
        segs = WebDatasetOmniWindowDatasetV400._parse_bsb_segments(rec_ref)
        starts: List[float] = []
        # 1. Always cover sponsor onset windows (mid-roll / late-roll) first!
        for (st_s, _, _, _) in segs[:2]:
            s0 = max(0.0, min(dur - 2.0, st_s - 5.0))
            if all(abs(s0 - x) >= clip_sec * 0.7 for x in starts):
                starts.append(s0)
        # 2. Fill remaining quota (up to 4 clips/video) evenly across the full duration!
        need = max(0, 4 - len(starts))
        if need > 0:
            if dur <= clip_sec:
                cands = [0.0]
            else:
                cands = list(np.linspace(0.0, max(0.0, dur - clip_sec), num=min(4, max(1, int(math.ceil(dur / clip_sec))))))
            for s0 in cands:
                if len(starts) >= 4:
                    break
                if all(abs(float(s0) - x) >= clip_sec * 0.7 for x in starts):
                    starts.append(float(s0))
        starts.sort()
        for st in starts:
            if tot_sec >= max_sec:
                break
            cdur = min(clip_sec, dur - st)
            if cdur >= 2.0:
                clips.append({"bvid": bvid, "start_sec": round(st, 2), "dur_sec": round(cdur, 2)})
                tot_sec += cdur

    aut_teacher = Qwen3AsrAuTTeacherV400(device=device, model_dir_or_id=qwen3_asr_dir, mock=mock_teachers)
    vad_teacher = FireRedVadTeacherV400(model_dir=firered_vad_dir, allow_acoustic_fallback=mock_teachers)
    high_vram = (device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= 60 * 1024**3)
    ext_bs = 64 if (high_vram and not mock_teachers) else (32 if (device.type == "cuda" and not mock_teachers) else 4)
    io_workers = 10 if (device.type == "cuda" and not mock_teachers) else 1

    def _decode_chunk_parallel(chunk: Sequence[Dict[str, Any]], pool: Optional[concurrent.futures.ThreadPoolExecutor]) -> List[np.ndarray]:
        # Group reads per unique bvid within chunk to avoid duplicate `.tar` reads for clips from the same video
        uniq_bvids = list(dict.fromkeys(c["bvid"] for c in chunk))
        if pool is not None and len(uniq_bvids) > 1:
            raw_map = dict(zip(uniq_bvids, pool.map(tar_idx.read_audio_bytes, uniq_bvids)))
        else:
            raw_map = {b: tar_idx.read_audio_bytes(b) for b in uniq_bvids}

        def _dec_one(c: Dict[str, Any]) -> np.ndarray:
            raw_aud, ext = raw_map[c["bvid"]]
            wav = decode_audio_bytes_16k_mono(raw_aud, ext=ext, start_sec=c["start_sec"], dur_sec=c["dur_sec"])
            n_samp = max(1280, int(round(c["dur_sec"] * 16000)))
            return np.pad(wav, (0, n_samp - wav.size)) if wav.size < n_samp else wav[:n_samp]

        if pool is not None and len(chunk) > 1:
            return list(pool.map(_dec_one, chunk))
        return [_dec_one(c) for c in chunk]

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=io_workers) if io_workers > 1 else None
    try:
        # Pass 1: Fit variance-preserving orthonormal PCA (2048 -> 512) on strided warmup subset across ALL videos!
        warmup_feats: List[np.ndarray] = []
        n_warm = min(len(clips), 500)
        warm_idxs = np.linspace(0, max(0, len(clips) - 1), num=n_warm).round().astype(int).tolist() if n_warm > 0 else []
        warm_clips = [clips[i] for i in warm_idxs]
        warm_chunks = [warm_clips[b_st : b_st + ext_bs] for b_st in range(0, len(warm_clips), ext_bs)]
        print(f"[extract-teachers] Pass 1 PCA warmup: {len(warm_clips)} clips (bs={ext_bs}, io_workers={io_workers})", flush=True)
        for chunk in warm_chunks:
            wavs = _decode_chunk_parallel(chunk, pool)
            hs = aut_teacher.extract_12p5hz_batch(wavs)
            for h in hs:
                warmup_feats.append(h[:: max(1, len(h) // 16)])
        warm_mat = np.concatenate(warmup_feats, axis=0)
        codec = VariancePreservingPcaCodecV400(in_dim=warm_mat.shape[1], out_dim=512)
        fit_rep = codec.fit(warm_mat)
        codec.save(bank_dir / "pca_codec.npz")
        print(f"[extract-teachers] Pass 1 PCA done in {time.perf_counter() - t0:.1f}s (var_retained={fit_rep.get('var_retained')})", flush=True)

        # Pass 2: Double-buffered batched extraction streamed directly into NVMe memmap files (ZERO `/dev/shm` bloat!)
        est_frames = sum(int(math.ceil(max(8, int(round(c["dur_sec"] * 16000)) // 160) / float(AUDIO_SUBSAMPLE_STRIDE))) for c in clips)
        sem_mm = np.memmap(str(bank_dir / "aut_pca512.i8"), dtype=np.int8, mode="w+", shape=(est_frames, 512))
        vad_mm = np.memmap(str(bank_dir / "firered_vad3.u8"), dtype=np.uint8, mode="w+", shape=(est_frames, 3))

        cursor = 0
        written_clips: List[Dict[str, Any]] = []
        p2_t0 = time.perf_counter()
        all_chunks = [clips[b_st : b_st + ext_bs] for b_st in range(0, len(clips), ext_bs)]
        print(f"[extract-teachers] Pass 2 extraction: {len(clips)} clips ({tot_sec/3600.0:.1f}h, {est_frames} frames, bs={ext_bs})", flush=True)

        prefetch_ex = concurrent.futures.ThreadPoolExecutor(max_workers=1) if pool is not None else None
        try:
            next_fut = prefetch_ex.submit(_decode_chunk_parallel, all_chunks[0], pool) if (prefetch_ex and all_chunks) else None
            for ci, chunk in enumerate(all_chunks):
                wavs = next_fut.result() if next_fut is not None else _decode_chunk_parallel(chunk, pool)
                if prefetch_ex is not None and ci + 1 < len(all_chunks):
                    next_fut = prefetch_ex.submit(_decode_chunk_parallel, all_chunks[ci + 1], pool)
                else:
                    next_fut = None
                hs = aut_teacher.extract_12p5hz_batch(wavs)
                for c, wav, h in zip(chunk, wavs, hs):
                    v3 = vad_teacher.extract_12p5hz_vad3(wav)
                    ln = min(len(h), len(v3), est_frames - cursor)
                    if ln <= 0:
                        break
                    sem_mm[cursor : cursor + ln] = codec.encode_int8(h[:ln])
                    vad_mm[cursor : cursor + ln] = np.clip(np.round(v3[:ln] * 255.0), 0, 255).astype(np.uint8)
                    written_clips.append({**c, "offset": cursor, "frames": ln})
                    cursor += ln
                done_n = len(written_clips)
                if (ci + 1) % 32 == 0 or ci + 1 == len(all_chunks):
                    el = max(0.1, time.perf_counter() - p2_t0)
                    rate = done_n / el
                    eta_m = (len(clips) - done_n) / max(0.01, rate) / 60.0
                    print(f"  [extract-teachers] {done_n}/{len(clips)} clips ({done_n/max(1,len(clips))*100:.1f}%) | {rate:.1f} clips/s | ETA={eta_m:.1f}m", flush=True)
        finally:
            if prefetch_ex is not None:
                prefetch_ex.shutdown(wait=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    sem_mm.flush()
    vad_mm.flush()
    del sem_mm, vad_mm
    tar_idx.close()

    idx_obj = {
        "total_frames": est_frames,
        "used_frames": cursor,
        "pca_dim": 512,
        "hours": round(tot_sec / 3600.0, 3),
        "n_clips": len(written_clips),
        "fit_report": fit_rep,
        "clips": written_clips,
    }
    (bank_dir / "index.json").write_text(json.dumps(idx_obj, separators=(",", ":")), encoding="utf-8")
    return {
        "mode": "mock" if mock_teachers else "real",
        "n_clips": len(written_clips),
        "used_frames": cursor,
        "hours": idx_obj["hours"],
        "var_retained": round(fit_rep["var_retained"], 5),
        "sec": round(time.perf_counter() - t0, 2),
    }


def stage_audit_mcn_leak(
    work_dir: Path,
    shards_dir: Path,
    splits_json: Path,
    device: torch.device,
    qwen3_asr_dir: str = V400_TEACHER_SPEC["audio_semantic"]["repo_id"],
    mock_teachers: bool = False,
    prior_mcn_json: Optional[Path] = None,
    prior_splits_json: Optional[Path] = None,
    eval_cache_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Stage-2 Post-ASR MCN Leak Firewall (v4.0.3 Incremental + Vectorized <8 min!).

    When `prior_mcn_json` + `prior_splits_json` are provided, skips already-audited baseline train BVids,
    transcribes ONLY delta sponsor videos (+ cached/fresh eval refs), runs vectorized 13-gram & GPU Chroma scan,
    and merges the union with `prior_mcn_json["purged_bvids"]` -> strict 0/0/0 zero-leakage!
    """
    t0 = time.perf_counter()
    tar_idx = TarShardIndexV400.build_or_load(shards_dir, max_open_fds=256)
    sp_data = json.loads(splits_json.read_text(encoding="utf-8"))

    prior_purged: Dict[str, str] = {}
    prior_train_bvids: Set[str] = set()
    if prior_mcn_json is not None and prior_mcn_json.is_file():
        prior_purged = dict(json.loads(prior_mcn_json.read_text(encoding="utf-8")).get("purged_bvids", {}))
        print(f"[audit-mcn-leak] Loaded {len(prior_purged)} prior MCN-purged BVids from {prior_mcn_json}", flush=True)
    if prior_splits_json is not None and prior_splits_json.is_file():
        p_sp = json.loads(prior_splits_json.read_text(encoding="utf-8"))
        prior_train_bvids = {str(r["video_id"]) for r in p_sp.get("train_vid", [])}
        print(f"[audit-mcn-leak] Incremental mode: skipping {len(prior_train_bvids)} already-audited baseline train_vid BVids", flush=True)

    raw_train_list = list(sp_data.get("train_vid", []))
    if prior_train_bvids:
        target_train_list = [r for r in raw_train_list if str(r["video_id"]) not in prior_train_bvids]
    else:
        target_train_list = raw_train_list

    eval_split_recs = (
        list(sp_data.get("cal_fit", []))
        + list(sp_data.get("cal_cert", []))
        + list(sp_data.get("cac_video_bench", []))
    )

    cached_eval_recs: Optional[List[Dict[str, Any]]] = None
    if eval_cache_json is not None and eval_cache_json.is_file():
        try:
            ec = json.loads(eval_cache_json.read_text(encoding="utf-8"))
            req_eval_bvids = {
                str(r["video_id"]) for r in eval_split_recs
                if str(r["video_id"]) in tar_idx.entries and int(r.get("sup_tier", 0)) != TIER0_CLEAN_HN
            }
            got_eval_bvids = {str(x["bvid"]) for x in ec.get("eval_records", [])}
            if req_eval_bvids and req_eval_bvids.issubset(got_eval_bvids):
                cached_eval_recs = [
                    {
                        "bvid": str(x["bvid"]),
                        "sponsor_transcript": str(x.get("sponsor_transcript", "")),
                        "chroma12": np.asarray(x["chroma12"], dtype=np.float32) if x.get("chroma12") is not None else None,
                    }
                    for x in ec["eval_records"]
                    if str(x["bvid"]) in req_eval_bvids
                ]
                print(f"[audit-mcn-leak] Reused cached eval_sponsor_transcripts ({len(cached_eval_recs)} refs) from {eval_cache_json}", flush=True)
        except Exception as exc:
            print(f"[audit-mcn-leak] Eval cache unusable ({exc}); recomputing.", flush=True)

    aut_teacher = Qwen3AsrAuTTeacherV400(device=device, model_dir_or_id=qwen3_asr_dir, mock=mock_teachers)

    def _collect(recs: Sequence[Dict[str, Any]], tag: str) -> List[Dict[str, Any]]:
        valid_recs = [
            r for r in recs
            if str(r["video_id"]) in tar_idx.entries and int(r.get("sup_tier", 0)) != TIER0_CLEAN_HN
        ]
        high_vram = (device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= 60 * 1024**3)
        tx_bs = 64 if (high_vram and not mock_teachers) else (32 if (device.type == "cuda" and not mock_teachers) else 4)
        io_workers = min(10, os.cpu_count() or 8) if (device.type == "cuda" and not mock_teachers) else 1
        out: List[Dict[str, Any]] = []
        t_col = time.perf_counter()
        print(f"[audit-mcn-leak] Collecting {tag}: {len(valid_recs)} sponsor videos (bs={tx_bs}, io_workers={io_workers})", flush=True)

        def _prep_one(r: Dict[str, Any]) -> Tuple[str, np.ndarray, np.ndarray, str]:
            bvid = str(r["video_id"])
            segs = WebDatasetOmniWindowDatasetV400._parse_bsb_segments(r)
            st, ed = (segs[0][0], min(segs[0][1], segs[0][0] + 45.0)) if segs else (0.0, 45.0)
            raw_aud, ext = tar_idx.read_audio_bytes(bvid)
            wav = decode_audio_bytes_16k_mono(raw_aud, ext=ext, start_sec=st, dur_sec=max(4.0, ed - st))
            ch12 = compute_audio_chroma12(wav)
            return bvid, wav, ch12, str(r.get("mock_transcript", ""))

        chunks = [valid_recs[i : i + tx_bs] for i in range(0, len(valid_recs), tx_bs)]
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=io_workers) if io_workers > 1 else None
        prefetch_ex = concurrent.futures.ThreadPoolExecutor(max_workers=1) if pool is not None else None
        try:
            def _prep_chunk(ch: Sequence[Dict[str, Any]]) -> List[Tuple[str, np.ndarray, np.ndarray, str]]:
                return list(pool.map(_prep_one, ch)) if pool is not None else [_prep_one(r) for r in ch]

            next_fut = prefetch_ex.submit(_prep_chunk, chunks[0]) if (prefetch_ex and chunks) else None
            for ci, ch in enumerate(chunks):
                prepped = next_fut.result() if next_fut is not None else _prep_chunk(ch)
                if prefetch_ex is not None and ci + 1 < len(chunks):
                    next_fut = prefetch_ex.submit(_prep_chunk, chunks[ci + 1])
                else:
                    next_fut = None
                wavs = [x[1] for x in prepped]
                txs = (
                    aut_teacher.transcribe_sponsor_batch(wavs)
                    if not mock_teachers
                    else [x[3] for x in prepped]
                )
                for (bv, _, ch12, _), tx in zip(prepped, txs):
                    out.append({"bvid": bv, "sponsor_transcript": tx, "chroma12": ch12})
                if (ci + 1) % 4 == 0 or ci + 1 == len(chunks):
                    el = max(0.1, time.perf_counter() - t_col)
                    rate = len(out) / el
                    eta_m = (len(valid_recs) - len(out)) / max(0.01, rate) / 60.0
                    print(
                        f"  [audit-mcn-leak:{tag}] {len(out)}/{len(valid_recs)} "
                        f"({len(out) / max(1, len(valid_recs)) * 100:.1f}%) | {rate:.1f} vid/s | ETA={eta_m:.1f}m",
                        flush=True,
                    )
        finally:
            if prefetch_ex is not None:
                prefetch_ex.shutdown(wait=True)
            if pool is not None:
                pool.shutdown(wait=True)
        return out

    train_recs = _collect(target_train_list, "train_vid_delta" if prior_train_bvids else "train_vid")
    if cached_eval_recs is not None:
        eval_recs = cached_eval_recs
    else:
        eval_recs = _collect(eval_split_recs, "eval_splits")
        if eval_cache_json is not None and not mock_teachers:
            eval_cache_json.parent.mkdir(parents=True, exist_ok=True)
            ser = [
                {
                    "bvid": x["bvid"],
                    "sponsor_transcript": x["sponsor_transcript"],
                    "chroma12": np.round(x["chroma12"], 4).tolist() if x.get("chroma12") is not None else None,
                }
                for x in eval_recs
            ]
            eval_cache_json.write_text(json.dumps({"eval_records": ser}, ensure_ascii=False), encoding="utf-8")
            print(f"[audit-mcn-leak] Saved reusable eval_sponsor_transcripts cache ({len(ser)} refs) -> {eval_cache_json}", flush=True)
    tar_idx.close()
    del aut_teacher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    t_scan = time.perf_counter()
    rep = audit_mcn_13gram_chroma_leak(
        train_recs,
        eval_recs,
        jaccard_thr=V400_SPLIT_CONTRACT["mcn_transcript_13gram_jaccard_purge"],
        chroma_cos_thr=V400_SPLIT_CONTRACT["mcn_audio_chroma_cos_purge"],
        device=device,
    )
    print(
        f"[audit-mcn-leak] Vectorized scan finished in {time.perf_counter() - t_scan:.2f}s: "
        f"new_purged={rep['n_purged']} (13gram={rep['n_purged_13gram']}, chroma={rep['n_purged_chroma']})",
        flush=True,
    )

    # Merge union with prior_purged so v4.0.3 firewall covers 100% of v4.0.0 + Wave-1 + Wave-2!
    merged_purged = dict(prior_purged)
    new_only = dict(rep["purged_bvids"])
    merged_purged.update(new_only)
    rep["n_prior_purged"] = len(prior_purged)
    rep["n_new_purged"] = len(new_only)
    rep["n_new_purged_13gram"] = rep["n_purged_13gram"]
    rep["n_new_purged_chroma"] = rep["n_purged_chroma"]
    rep["n_purged"] = len(merged_purged)
    rep["purged_bvids"] = merged_purged
    rep["sec"] = round(time.perf_counter() - t0, 2)
    (work_dir / "mcn_purged_bvids.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def stage_wave1a_audio(
    work_dir: Path,
    device: torch.device,
    shards_dir: Optional[Path] = None,
    musan_npy: Optional[Path] = None,
    max_steps: Optional[int] = None,
    batch_size: int = 16,
    num_workers: int = 0,
    smoke_test: bool = False,
    auto_clean_cache: bool = False,
) -> Tuple[Path, Dict[str, Any]]:
    """Wave 1a: Pure-BF16 Audio Semantic + FireRedVAD Distillation (Real NVMe Bank OR Smoke)."""
    t0 = time.perf_counter()
    model = MeguvizOmniV400Model(use_bn=True).to(device)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(("audio.", "train_aux_aud_sem_proj.")))

    mel_ext = GpuLogMelProsodyExtractorV400().to(device)
    noise_bank = GpuVramNoiseBankV400(device)
    if musan_npy is not None and musan_npy.exists():
        noise_bank.load_from_npy_or_dir(musan_npy)
    elif smoke_test:
        noise_bank.init_synthetic(seconds=8)

    bank_dir = work_dir / "teacher_bank"
    use_real_tar = (shards_dir is not None) and (bank_dir / "index.json").is_file()
    if not use_real_tar and not smoke_test:
        raise FileNotFoundError(
            f"Wave 1a production run requires --shards-dir AND {bank_dir / 'index.json'} (pass --smoke-test for synthetic runs)!"
        )
    if use_real_tar:
        ds = WebDatasetAudioBankDatasetV400(shards_dir, bank_dir)
        loader = DataLoader(
            ds,
            batch_size=min(batch_size, max(1, len(ds))),
            shuffle=True,
            collate_fn=collate_audio_bank_v400,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )
    else:
        ds = SyntheticOmniSmokeDatasetV400(n_samples=16, win_sec=16, seed=401)
        loader = DataLoader(ds, batch_size=4, shuffle=True)

    n_steps = max_steps if max_steps is not None else (4 if smoke_test else max(200, len(loader) * V400_WAVE_CONFIG["wave1a_audio"]["epochs"]))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=V400_WAVE_CONFIG["wave1a_audio"]["lr"], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=1e-5)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False)

    step = 0
    last_loss = 0.0
    model.train()
    loop_t0 = time.perf_counter()
    while step < n_steps:
        for b in loader:
            if step >= n_steps:
                break
            if "wav" in b:
                vs = b["valid_samples"].to(device) if "valid_samples" in b else None
                wav = noise_bank.augment_batch(b["wav"].to(device), prob=0.5, valid_samples=vs)
                mel, _ = mel_ext(wav)
            else:
                mel = b["mel"].to(device)
            mel_mask = b["mel_mask"].to(device)
            aud_pos = b["aud_pos_ids"].to(device)
            sem512 = b["sem512"].to(device)
            vad3 = b["vad3"].to(device)

            opt.zero_grad(set_to_none=True)
            with amp_ctx:
                ao = model.forward_audio(mel, mel_mask, aud_pos, return_aux=True)
                ld = compute_wave1a_audio_loss(ao["pred_aud_sem512"], sem512, ao["vad_logits"], vad3, ao["mask_12p5"])
            ld["loss"].backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            last_loss = float(ld["loss"].item())
            assert math.isfinite(last_loss), f"Wave 1a non-finite loss at step {step}"
            step += 1
            if step % 200 == 0 or step == n_steps:
                _progress("wave1a-audio", step, n_steps, loop_t0, f" | loss={last_loss:.4f}")

    ckpt_path = work_dir / "wave1a_audio.pt"
    torch.save({"audio": model.audio.state_dict(), "step": step, "loss": last_loss}, ckpt_path)
    if hasattr(ds, "close"):
        ds.close()
    del loader, ds
    gc.collect()
    if auto_clean_cache and bank_dir.exists():
        shutil.rmtree(bank_dir)
    return ckpt_path, {"real_tar": use_real_tar, "steps": step, "last_loss": round(last_loss, 5), "sec": round(time.perf_counter() - t0, 2)}


class _ResTaggedVisionDataset(torch.utils.data.Dataset):
    """Worker-safe wrapper allowing parallel DataLoader decoding with uniform per-batch 60/40 resolution."""

    def __init__(self, base: WebDatasetVisionFrameDatasetV400):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, spec: Tuple[int, int, int]) -> Dict[str, torch.Tensor]:
        idx, tier_id, step_seed = spec
        return self.base.get_frame_at_res(int(idx), tier_id=int(tier_id), step_seed=int(step_seed))


class _MixedResStepBatchSampler:
    """Yields `n_steps` uniform-resolution batches (60% Tier-V0 / 40% Tier-V1) for parallel DataLoader workers."""

    def __init__(self, n_items: int, batch_size: int, n_steps: int, seed: int = 402, step_offset: int = 0):
        self.n_items = max(1, int(n_items))
        self.batch_size = max(1, int(batch_size))
        self.n_steps = max(1, int(n_steps))
        self.seed = int(seed)
        self.step_offset = int(step_offset)

    def __len__(self) -> int:
        return self.n_steps

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        v0_cut = int(round(max(0.0, min(1.0, self.v0_prob)) * 20))
        for s in range(self.n_steps):
            tid = 0 if ((s + self.step_offset) % 20 < v0_cut) else 1
            picks = rng.integers(0, self.n_items, size=self.batch_size)
            yield [(int(i), tid, self.step_offset + s) for i in picks]


class _StratifiedMixedResStepBatchSampler:
    """V8: Epoch-shuffled without-replacement stratified sampler (60% Tier-V0 / 40% Tier-V1 per batch).

    Target composition at bs=32: `12 CLEAN + 5 HN(proportional!) + 13 TIER1 + 2 (TIER2 + live TIER3)`.
    Eliminates dead-TIER3 waste and prevents L8 HN1/HN2 overfitting!
    """

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        batch_size: int,
        n_steps: int,
        seed: int = 410,
        step_offset: int = 0,
        ratios_override: Optional[Dict[str, float]] = None,
        v0_prob: float = 0.60,
    ):
        self.batch_size = max(1, int(batch_size))
        self.n_steps = max(1, int(n_steps))
        self.seed = int(seed)
        self.step_offset = int(step_offset)
        self.v0_prob = float(v0_prob)

        w2_s = V400_WAVE_CONFIG["wave2_e2e"]
        self.up_sqrt_weighting = bool(w2_s.get("up_sqrt_weighting", True))

        buckets: Dict[str, List[int]] = {"clean": [], "hn": [], "tier1": [], "tier23": []}
        for idx, rec in enumerate(records):
            tier = int(rec.get("sup_tier", TIER0_CLEAN_HN))
            lab = str(rec.get("label") or "").upper()
            if tier == TIER0_CLEAN_HN:
                if lab.startswith("HN"):
                    buckets["hn"].append(idx)
                else:
                    buckets["clean"].append(idx)
            elif tier == TIER1_BSB_GOLD:
                buckets["tier1"].append(idx)
            else:
                buckets["tier23"].append(idx)

        self.buckets = {k: np.asarray(v, dtype=np.int64) for k, v in buckets.items() if len(v) > 0}
        assert self.buckets, "Empty training records passed to _StratifiedMixedResStepBatchSampler!"

        # Mild per-bucket UP-sqrt dampening weights `w_i = 1 / sqrt(n_up_in_bucket)` (L8-safe without-replacement!)
        self.bucket_weights: Dict[str, np.ndarray] = {}
        for bk, arr in self.buckets.items():
            if self.up_sqrt_weighting:
                up_cnts: Dict[int, int] = {}
                for r_i in arr.tolist():
                    u = int(records[r_i].get("up_mid") or 0)
                    up_cnts[u] = up_cnts.get(u, 0) + 1
                ws = np.array([1.0 / math.sqrt(max(1, up_cnts.get(int(records[r_i].get("up_mid") or 0), 1))) for r_i in arr.tolist()], dtype=np.float64)
                self.bucket_weights[bk] = ws
            else:
                self.bucket_weights[bk] = np.ones((len(arr),), dtype=np.float64)

        # Compute exact integer per-batch quotas matching SSOT `sampler_base_ratios` (9, 8, 14, 1) / 32!
        base_ratios = dict(ratios_override) if ratios_override is not None else dict(
            w2_s.get("sampler_base_ratios", {"clean": 9.0, "hn": 8.0, "tier1": 14.0, "tier23": 1.0})
        )
        active_keys = [k for k in ("clean", "hn", "tier1", "tier23") if k in self.buckets]
        total_r = sum(base_ratios[k] for k in active_keys)
        raw_q = {k: self.batch_size * (base_ratios[k] / total_r) for k in active_keys}
        quotas = {k: int(math.floor(raw_q[k])) for k in active_keys}
        rem = self.batch_size - sum(quotas.values())
        for k in sorted(active_keys, key=lambda x: -(raw_q[x] - quotas[x]))[:rem]:
            quotas[k] += 1
        self.quotas = quotas

    def __len__(self) -> int:
        return self.n_steps

    def _next_perm(self, rng: np.random.Generator, bkey: str) -> np.ndarray:
        arr = self.buckets[bkey]
        if not self.up_sqrt_weighting or len(arr) <= 1:
            return rng.permutation(arr)
        # Efraimidis-Spirakis weighted without-replacement epoch order (gentle UP-sqrt dampening!)
        w = self.bucket_weights[bkey]
        u = rng.uniform(1e-12, 1.0, size=len(arr))
        keys = np.log(u) / w
        return arr[np.argsort(-keys)]

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        perms: Dict[str, np.ndarray] = {k: self._next_perm(rng, k) for k in self.buckets}
        ptrs: Dict[str, int] = {k: 0 for k in self.buckets}

        def _draw(bkey: str, count: int) -> List[int]:
            out_idx: List[int] = []
            while len(out_idx) < count:
                p = ptrs[bkey]
                perm = perms[bkey]
                avail = len(perm) - p
                if avail <= 0:
                    perm = self._next_perm(rng, bkey)
                    perms[bkey] = perm
                    ptrs[bkey] = 0
                    p = 0
                    avail = len(perm)
                take = min(count - len(out_idx), avail)
                out_idx.extend(perm[p : p + take].tolist())
                ptrs[bkey] = p + take
            return out_idx

        v0_cut = int(round(max(0.0, min(1.0, self.v0_prob)) * 20))
        for s in range(self.n_steps):
            tid = 0 if ((s + self.step_offset) % 20 < v0_cut) else 1
            picks: List[int] = []
            for bk, q in self.quotas.items():
                if q > 0:
                    picks.extend(_draw(bk, q))
            yield [(int(i), tid, self.step_offset + s) for i in picks]


class _ResTaggedWindowDataset(torch.utils.data.Dataset):
    """Worker-safe wrapper for uniform-per-batch 60/40 Tier-V0/V1 Wave-2 training."""

    def __init__(self, base: WebDatasetOmniWindowDatasetV400):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, spec: Tuple[int, int, int]) -> Dict[str, Any]:
        idx, tier_id, step_seed = spec
        return self.base.get_item_at_res(int(idx), res_tier=int(tier_id), step_seed=int(step_seed))


def stage_wave1b_vision(
    work_dir: Path,
    device: torch.device,
    shards_dir: Optional[Path] = None,
    splits_json: Optional[Path] = None,
    siglip2_dir: str = V400_TEACHER_SPEC["vision_dense"]["repo_id"],
    max_steps: Optional[int] = None,
    batch_size: int = 32,
    num_workers: int = 0,
    smoke_test: bool = False,
    mock_teachers: bool = False,
) -> Tuple[Path, Dict[str, Any]]:
    """Wave 1b: Active-Frame BN Vision + Online Frozen SigLIP 2 NaFlex (0 GB Cache!) -> Mandatory L8 `fuse_bn_inplace()`."""
    t0 = time.perf_counter()
    model = MeguvizOmniV400Model(use_bn=True).to(device)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(("vision.", "train_aux_vis_")))

    use_real_tar = shards_dir is not None and shards_dir.exists()
    if not use_real_tar and not smoke_test:
        raise FileNotFoundError("Wave 1b production run requires --shards-dir (pass --smoke-test for synthetic runs)!")
    teacher: Optional[OnlineSiglip2NaFlexTeacherV400] = None
    if use_real_tar:
        tar_idx = TarShardIndexV400.build_or_load(shards_dir)
        purge_p = work_dir / "mcn_purged_bvids.json"
        purged: Set[str] = set()
        if purge_p.is_file():
            purged = set(json.loads(purge_p.read_text(encoding="utf-8")).get("purged_bvids", {}).keys())
        if splits_json is not None and splits_json.is_file():
            sp_data = json.loads(splits_json.read_text(encoding="utf-8"))
            bvids = [
                str(r["video_id"]) for r in sp_data.get("train_vid", [])
                if str(r["video_id"]) in tar_idx.entries and str(r["video_id"]) not in purged
            ]
        else:
            bvids = [b for b in tar_idx.bvids() if b not in purged]
        tar_idx.close()
        vds = WebDatasetVisionFrameDatasetV400(shards_dir, bvids)
        teacher = OnlineSiglip2NaFlexTeacherV400(device=device, model_dir_or_id=siglip2_dir, mock=mock_teachers)
        bs = min(batch_size, max(2, len(vds)))
        # Each video contains 20-100 keyframes; ensure from-scratch MNv4 gets >= 2000 updates on production!
        frames_per_vid_eff = 16
        n_steps = (
            max_steps
            if max_steps is not None
            else (6 if smoke_test else max(2000, ((len(vds) * frames_per_vid_eff) // bs) * V400_WAVE_CONFIG["wave1b_vision"]["epochs"]))
        )
    else:
        ds = SyntheticOmniSmokeDatasetV400(n_samples=16, win_sec=16, seed=402)
        loader = DataLoader(ds, batch_size=4, shuffle=True)
        n_steps = max_steps if max_steps is not None else (4 if smoke_test else 400)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=V400_WAVE_CONFIG["wave1b_vision"]["lr"], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=1e-5)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False)

    step = 0
    last_loss = 0.0
    model.train()

    if use_real_tar:
        assert teacher is not None
        vis_train_loader = DataLoader(
            _ResTaggedVisionDataset(vds),
            batch_sampler=_MixedResStepBatchSampler(len(vds), bs, n_steps, seed=402, step_offset=0),
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )
        loop_t0 = time.perf_counter()
        for batch in vis_train_loader:
            raw_rgb = batch["raw_rgb"].to(device, non_blocking=True)
            imgs = batch["image"].to(device, non_blocking=True)
            crds = batch["coords_2d"].to(device, non_blocking=True)
            tiers = batch["res_tier_id"].to(device, non_blocking=True)
            vmsk = batch["vis_mask"].to(device, non_blocking=True)
            stu_hw = (3, 5) if int(tiers[0].item()) == 0 else (5, 8)
            # Online frozen SigLIP 2 NaFlex dense + 4-region targets (0 GB cache!)
            tgt_dense, tgt_reg = teacher.extract_targets(raw_rgb, stu_hw=stu_hw)

            opt.zero_grad(set_to_none=True)
            with amp_ctx:
                vo = model.forward_vision(imgs, crds, tiers, vmsk, return_aux=True)
                ld = compute_wave1b_vision_loss(vo["pred_vis_dense"], tgt_dense, vo["pred_vis_regions"], tgt_reg, vmsk)
            ld["loss"].backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            last_loss = float(ld["loss"].item())
            assert math.isfinite(last_loss), f"Wave 1b non-finite loss at step {step}"
            step += 1
            if step % 200 == 0 or step == n_steps:
                _progress("wave1b-vision", step, n_steps, loop_t0, f" | loss={last_loss:.4f}")

        # Mandatory Mixed-Res BN Recalibration (exact cumulative average across balanced 60% 160x90 + 40% 256x144;
        # uses `has_real_frame` mask so missing-vshot black frames NEVER corrupt BN running stats!)
        n_recal = 5 if (smoke_test or mock_teachers) else V400_WAVE_CONFIG["wave1b_vision"]["bn_recal_batches"]
        recal_t0 = time.perf_counter()
        recal_loader = DataLoader(
            _ResTaggedVisionDataset(vds),
            batch_sampler=_MixedResStepBatchSampler(len(vds), bs, n_recal, seed=9402, step_offset=9000),
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )
        saved_bn_mom: List[Tuple[nn.BatchNorm2d, Optional[float]]] = []
        for m in model.vision.modules():
            if isinstance(m, nn.BatchNorm2d):
                saved_bn_mom.append((m, m.momentum))
                m.reset_running_stats()
                m.momentum = None  # exact cumulative mean/var across balanced 60/40 recal batches!
        try:
            with torch.no_grad():
                for _ri, batch in enumerate(recal_loader):
                    if (_ri + 1) % 20 == 0 or _ri + 1 == n_recal:
                        _progress("wave1b-bn-recal", _ri + 1, n_recal, recal_t0)
                    imgs = batch["image"].to(device, non_blocking=True)
                    crds = batch["coords_2d"].to(device, non_blocking=True)
                    tiers = batch["res_tier_id"].to(device, non_blocking=True)
                    vmsk = batch["has_real_frame"].to(device, non_blocking=True)
                    if float(vmsk.sum().item()) > 0.0:
                        _ = model.forward_vision(imgs, crds, tiers, vmsk, return_aux=False)
        finally:
            for m, orig_mom in saved_bn_mom:
                m.momentum = orig_mom
    else:
        while step < n_steps:
            for b in loader:
                if step >= n_steps:
                    break
                imgs = b["vis_images"][:, 0].to(device)
                crds = b["vis_coords_2d"][:, 0].to(device)
                tier = b["vis_res_tier_id"][:, 0].to(device)
                vmsk = b["vis_frame_mask"][:, 0].to(device)
                if step % 2 == 1:
                    vmsk = vmsk.clone()
                    vmsk[0] = 0.0
                td = b["vis_dense_1152"].to(device)
                tr = b["vis_reg_1152"].to(device)

                opt.zero_grad(set_to_none=True)
                with amp_ctx:
                    vo = model.forward_vision(imgs, crds, tier, vmsk, return_aux=True)
                    ld = compute_wave1b_vision_loss(vo["pred_vis_dense"], td, vo["pred_vis_regions"], tr, vmsk)
                ld["loss"].backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                last_loss = float(ld["loss"].item())
                assert math.isfinite(last_loss), f"Wave 1b non-finite loss at step {step}"
                step += 1

    # Mandatory L8 Algebraic `fuse_bn_inplace()` Verification (<1e-5 in exact FP32!)
    model.eval()
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            x_v0 = torch.randn(2, 3, 90, 160, device=device)
            c_v0 = build_2d_coord_grid(3, 5, device).expand(2, -1, -1)
            x_v1 = torch.randn(2, 3, 144, 256, device=device)
            c_v1 = build_2d_coord_grid(5, 8, device).expand(2, -1, -1)
            pre_v0 = model.forward_vision(x_v0, c_v0, torch.zeros(2, dtype=torch.long, device=device), torch.ones(2, device=device))["vis_q4"]
            pre_v1 = model.forward_vision(x_v1, c_v1, torch.ones(2, dtype=torch.long, device=device), torch.ones(2, device=device))["vis_q4"]

        n_fused = model.fuse_bn_inplace()
        assert not any(isinstance(m, nn.BatchNorm2d) for m in model.vision.modules()), "BatchNorm2d remained after fuse_bn_inplace!"
        with torch.no_grad():
            post_v0 = model.forward_vision(x_v0, c_v0, torch.zeros(2, dtype=torch.long, device=device), torch.ones(2, device=device))["vis_q4"]
            post_v1 = model.forward_vision(x_v1, c_v1, torch.ones(2, dtype=torch.long, device=device), torch.ones(2, device=device))["vis_q4"]
        fold_diff = max((pre_v0 - post_v0).abs().max().item(), (pre_v1 - post_v1).abs().max().item())
        assert fold_diff < 1e-5, f"Wave 1b L8 BN-fold drift too high: {fold_diff}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cn

    ckpt_path = work_dir / "wave1b_vision_bn_folded.pt"
    torch.save({"vision": model.vision.state_dict(), "n_fused": n_fused, "fold_diff": fold_diff}, ckpt_path)
    return ckpt_path, {
        "real_tar": use_real_tar,
        "steps": step,
        "last_loss": round(last_loss, 5),
        "n_fused": n_fused,
        "fold_diff": fold_diff,
        "sec": round(time.perf_counter() - t0, 2),
    }


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(str(tmp), str(path))


@torch.no_grad()
def fit_prosody_input_stats_on_train(
    model: MeguvizOmniV400Model,
    train_ds: Any,
    mel_ext: GpuLogMelProsodyExtractorV400,
    device: torch.device,
    max_videos: int = 256,
    batch_size: int = 32,
    num_workers: int = 0,
) -> Dict[str, List[float]]:
    """V3: Fit per-channel ProsodyEncoderV400 `in_mean` / `in_inv_std` strictly on `train_vid` (zero cal/bench leak!)."""
    n_use = min(int(max_videos), len(train_ds))
    if n_use <= 0:
        return {"mean": model.prosody.in_mean.tolist(), "std": (1.0 / model.prosody.in_inv_std).tolist()}
    rng_pr = np.random.default_rng(4031)
    pick_idxs = rng_pr.choice(len(train_ds), size=n_use, replace=False).tolist() if n_use < len(train_ds) else list(range(n_use))
    sub = torch.utils.data.Subset(train_ds, pick_idxs)
    loader = DataLoader(sub, batch_size=min(batch_size, n_use), shuffle=False, num_workers=num_workers)
    was_train = model.training
    model.eval()
    sum_x = torch.zeros((8,), dtype=torch.float64)
    sum_x2 = torch.zeros((8,), dtype=torch.float64)
    cnt = 0
    for b in loader:
        b_dev = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
        if "pros_feat" in b_dev:
            p8 = b_dev["pros_feat"].float()
        else:
            mel, pros5 = mel_ext(b_dev["wav"])
            aud_out = model.forward_audio(mel, b_dev["mel_mask"], b_dev["aud_pos_ids"], return_aux=False)
            p8 = merge_prosody5_with_vad3(pros5, aud_out["vad_probs"]).float()
        pm = b_dev["pros_mask"].float() > 0.5
        if bool(pm.any()):
            vals = p8[pm].detach().cpu().to(torch.float64)
            sum_x += vals.sum(dim=0)
            sum_x2 += vals.square().sum(dim=0)
            cnt += int(vals.shape[0])
    del loader
    if was_train:
        model.train()
    if cnt >= 16:
        mean = (sum_x / float(cnt)).to(torch.float32)
        var = (sum_x2 / float(cnt) - mean.to(torch.float64).square()).clamp(min=1e-6)
        std = torch.sqrt(var).to(torch.float32).clamp(min=0.05)
        model.prosody.set_input_stats(mean, std)
        print(f"  [prosody-stats] fitted on {n_use} train_vid ({cnt} frames): mean={np.round(mean.numpy(), 3).tolist()} std={np.round(std.numpy(), 3).tolist()}", flush=True)
        return {"mean": [round(float(x), 4) for x in mean.tolist()], "std": [round(float(x), 4) for x in std.tolist()]}
    return {"mean": model.prosody.in_mean.tolist(), "std": (1.0 / model.prosody.in_inv_std).tolist()}


def _materialize_eval_batches(ds: Any, batch_size: int, num_workers: int, tag: str) -> List[Dict[str, torch.Tensor]]:
    """Decode an eval split ONCE into private CPU heap RAM (`.clone()` -> 0 shared FDs & 0 /dev/shm!)."""
    t0 = time.perf_counter()
    loader = DataLoader(ds, batch_size=min(batch_size, max(1, len(ds))), shuffle=False, num_workers=num_workers, pin_memory=False)
    batches: List[Dict[str, torch.Tensor]] = [
        {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
        for b in loader
    ]
    del loader
    gc.collect()
    total_mb = sum(
        sum(v.element_size() * v.nelement() for v in b.values() if torch.is_tensor(v))
        for b in batches
    ) / (1024.0 * 1024.0)
    print(f"  [ram-cache] {tag}: {len(ds)} vids ({len(batches)} batches, {total_mb:.1f} MiB RAM) decoded in {time.perf_counter() - t0:.1f}s", flush=True)
    return batches


class _FullVideoDecodeDataset(torch.utils.data.Dataset):
    """Multi-process picklable single-decode video dataset (eliminates Python GIL in PyAV audio decoding -> 16x faster!)."""

    def __init__(
        self,
        shards_dir: Path,
        records: Sequence[Dict[str, Any]],
        win_sec: int = 60,
        stride_sec: int = 15,
        out_h: int = 90,
        out_w: int = 160,
        max_vis_frames: int = 24,
    ):
        self.shards_dir = Path(shards_dir)
        self.records = list(records)
        self.win_sec = int(win_sec)
        self.stride_sec = int(stride_sec)
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.max_vis_frames = int(max_vis_frames)
        self._tar_idx: Optional[TarShardIndexV400] = None

    def _get_tar(self) -> TarShardIndexV400:
        if self._tar_idx is None:
            self._tar_idx = TarShardIndexV400.build_or_load(self.shards_dir)
        return self._tar_idx

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        tar_idx = self._get_tar()
        bvid = str(rec["video_id"])
        meta = tar_idx.read_meta(bvid)
        raw_aud, ext = tar_idx.read_audio_bytes(bvid)
        wav_full = decode_audio_bytes_16k_mono(raw_aud, ext=ext, start_sec=0.0, dur_sec=1800.0, sample_rate=16000)
        dur = min(1800.0, max(float(rec.get("duration") or meta.get("duration") or 0.0), float(len(wav_full)) / 16000.0, 1.0))
        gt_segs = WebDatasetOmniWindowDatasetV400._parse_bsb_segments(rec)
        _, hn4_subkind = WebDatasetOmniWindowDatasetV400._parse_hn4_segments(rec)

        ws_list: List[float] = []
        if dur <= float(self.win_sec) + 1e-3:
            ws_list = [0.0]
        else:
            cur = 0.0
            while cur + float(self.win_sec) < dur - 1e-3:
                ws_list.append(cur)
                cur += float(self.stride_sec)
            last_ws = max(0.0, dur - float(self.win_sec))
            if not ws_list or abs(last_ws - ws_list[-1]) >= 1.0:
                ws_list.append(last_ws)

        vshot_meta = meta.get("vshot_meta") or {}
        x_len = max(1, int(vshot_meta.get("img_x_len") or vshot_meta.get("x_len") or 10))
        y_len = max(1, int(vshot_meta.get("img_y_len") or vshot_meta.get("y_len") or 10))
        per_sheet = x_len * y_len
        idxs = [float(x) for x in (vshot_meta.get("index") or [])]

        win_cands: List[List[int]] = []
        needed_fis: Set[int] = set()
        for ws in ws_list:
            we = ws + float(self.win_sec)
            cands = [i for i, ts in enumerate(idxs) if ws <= ts <= we]
            if not cands and idxs:
                before = [i for i, ts in enumerate(idxs) if ts <= we]
                if before:
                    cands = [before[-1]]
            if len(cands) > self.max_vis_frames:
                pick = np.linspace(0, len(cands) - 1, self.max_vis_frames).round().astype(int)
                cands = [cands[j] for j in pick]
            win_cands.append(cands)
            needed_fis.update(cands)

        sheet_rgb_cache: Dict[int, Optional[np.ndarray]] = {}
        fi_to_local: Dict[int, int] = {}
        uniq_imgs: List[torch.Tensor] = []
        for fi in sorted(needed_fis):
            s_idx = fi // per_sheet
            local = fi % per_sheet
            if s_idx not in sheet_rgb_cache:
                raw_jpg = tar_idx.read_vshot_sheet(bvid, s_idx)
                sheet_rgb_cache[s_idx] = decode_jpeg_rgb(raw_jpg) if raw_jpg else None
            sheet = sheet_rgb_cache[s_idx]
            if sheet is None:
                continue
            sh, sw, _ = sheet.shape
            cell_h = max(1, sh // y_len)
            cell_w = max(1, sw // x_len)
            r = local // x_len
            c = local % x_len
            crop = sheet[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            if crop.size == 0:
                continue
            fi_to_local[fi] = len(uniq_imgs)
            uniq_imgs.append(preprocess_rgb_to_tensor(crop, self.out_h, self.out_w))

        win_meta: List[Tuple[float, bool]] = []
        v_idx_list: List[np.ndarray] = []
        v_msk_list: List[np.ndarray] = []
        v_pos_list: List[np.ndarray] = []
        n_w = len(ws_list)
        for wi, (ws, cands) in enumerate(zip(ws_list, win_cands)):
            v_idx = np.full((self.max_vis_frames,), -1, dtype=np.int64)
            v_msk = np.zeros((self.max_vis_frames,), dtype=np.float32)
            v_pos = np.zeros((self.max_vis_frames,), dtype=np.int64)
            slot = 0
            for fi in cands:
                if slot >= self.max_vis_frames:
                    break
                loc_i = fi_to_local.get(fi)
                if loc_i is None:
                    continue
                v_idx[slot] = loc_i
                v_msk[slot] = 1.0
                v_pos[slot] = int(round(max(0.0, idxs[fi] - ws) * TMROPE_TICK_HZ))
                slot += 1
            win_meta.append((float(ws), bool(wi == n_w - 1)))
            v_idx_list.append(v_idx)
            v_msk_list.append(v_msk)
            v_pos_list.append(v_pos)

        uniq_np = (
            np.stack([t.numpy() for t in uniq_imgs], axis=0).astype(np.float32)
            if uniq_imgs
            else np.zeros((0, 3, self.out_h, self.out_w), dtype=np.float32)
        )
        return {
            "video_id": bvid,
            "up_mid": int(rec.get("up_mid") or meta.get("up_mid") or 0),
            "tier": int(rec.get("sup_tier", TIER0_CLEAN_HN)),
            "label": str(rec.get("label") or ""),
            "hn4_subkind": int(hn4_subkind),
            "dur_s": float(dur),
            "gt_segs": gt_segs,
            "brand_clusters": rec.get("brand_clusters") or rec.get("brands") or [],
            "brand_seen": rec.get("brand_seen"),
            "wav_full": wav_full.astype(np.float32, copy=False),
            "uniq_imgs_np": uniq_np,
            "win_meta": win_meta,
            "vis_local_idx": np.stack(v_idx_list, axis=0),
            "vis_frame_mask": np.stack(v_msk_list, axis=0),
            "vis_frame_pos": np.stack(v_pos_list, axis=0),
        }


def _collate_identity_list(batch: List[Any]) -> List[Any]:
    return batch


@torch.no_grad()
def run_full_video_sliding_eval_multimode(
    model: MeguvizOmniV400Model,
    shards_dir: Path,
    records: Sequence[Dict[str, Any]],
    device: torch.device,
    mel_ext: GpuLogMelProsodyExtractorV400,
    modes: Sequence[str] = ("av",),
    win_sec: int = 60,
    stride_sec: int = 15,
    res_tier: int = 0,
    max_vis_frames: int = 24,
    gpu_batch_size: int = 64,
    num_workers: int = 16,
    consensus_cfg: Optional[CutPointDecoderCfg] = None,
    tag: str = "full_video",
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """v4.0.2 Ultra-Fast Multi-Process Single-Decode, Single-CNN, Multi-Mode Full-Video `stride=15s` Evaluator."""
    t0 = time.perf_counter()
    was_train = model.training
    model.eval()
    modes_t = tuple(str(m) for m in modes)
    dim = int(model.cfg["dim"])
    n_q = int(model.cfg["vision_n_queries"])

    tar_idx = TarShardIndexV400.build_or_load(Path(shards_dir))
    avail_recs = [r for r in records if str(r.get("video_id", "")) in tar_idx.entries]
    tar_idx.close()
    n_missing = len(records) - len(avail_recs)
    if n_missing > 0:
        print(f"  [full-vid:{tag}] avail={len(avail_recs)}/{len(records)} (missing_in_tar={n_missing})", flush=True)

    has_v1_joint = ("av_v1" in modes_t)
    need_v0_vis = any(m in ("av", "v_only", "live_0_0") for m in modes_t)
    if has_v1_joint:
        out_h, out_w, fh, fw, rt = 144, 256, 5, 8, 1
    else:
        out_h, out_w, fh, fw, rt = (144, 256, 5, 8, 1) if int(res_tier) == 1 else (90, 160, 3, 5, 0)
    vis_crd_1 = build_2d_coord_grid(fh, fw, torch.device("cpu"))  # [1, fh*fw, 2]
    vis_crd_v0 = build_2d_coord_grid(3, 5, torch.device("cpu"))   # [1, 15, 2]

    t_12 = int(math.ceil((win_sec * 100) / float(AUDIO_SUBSAMPLE_STRIDE)))
    n_chunks = int(math.ceil(t_12 / float(AUDIO_QFORMER_CHUNK)))
    t_q = n_chunks * AUDIO_QFORMER_QUERIES
    aud_pos_const = torch.arange(t_12, dtype=torch.long) * 4
    q_pos_const = torch.arange(t_q, dtype=torch.long) * 8
    n_pros = win_sec * 2
    pros_pos_const = (torch.arange(n_pros, dtype=torch.long) + 1) * 25

    cfg_bidir = consensus_cfg if consensus_cfg is not None else CutPointDecoderCfg(model_is_bidir=True)
    cfg_live = CutPointDecoderCfg.from_dict({**cfg_bidir.to_dict(), "model_is_bidir": False, "trim_right_non_eof_s": 0})
    la_vod = torch.tensor([int(V400_OMNI_ARCH["fusion_lookahead_ticks"])], device=device, dtype=torch.long)
    tla_vod = torch.tensor([int(V400_OMNI_ARCH["temporal_lookahead_sec"])], device=device, dtype=torch.long)
    la_zero = torch.tensor([0], device=device, dtype=torch.long)
    tla_zero = torch.tensor([0], device=device, dtype=torch.long)

    out_timelines: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes_t}
    total_windows = 0
    total_uniq_frames = 0
    zero_q4 = torch.zeros((1, n_q, dim), device=device, dtype=torch.float32)

    target_samp = win_sec * 16000

    def _process_video_chunk(dec_list: List[Dict[str, Any]]) -> None:
        nonlocal total_windows, total_uniq_frames
        if not dec_list:
            return
        frame_offsets: List[int] = []
        img_chunks: List[torch.Tensor] = []
        cur_off = 0
        for dv in dec_list:
            frame_offsets.append(cur_off)
            u_np = dv["uniq_imgs_np"]
            if u_np.shape[0] > 0:
                img_chunks.append(torch.from_numpy(u_np))
                cur_off += int(u_np.shape[0])
        total_uniq_frames += cur_off

        q4_pool_v1: Optional[torch.Tensor] = None
        if cur_off > 0:
            all_imgs = torch.cat(img_chunks, dim=0)
            q4_parts: List[torch.Tensor] = []
            q4_parts_v0: List[torch.Tensor] = []
            vis_bs = 256
            for st_f in range(0, cur_off, vis_bs):
                sub_im = all_imgs[st_f : st_f + vis_bs].to(device, non_blocking=True)
                nf_c = int(sub_im.shape[0])
                q4_c, _ = model.vision(
                    sub_im,
                    vis_crd_1.expand(nf_c, -1, -1).to(device, non_blocking=True),
                    torch.full((nf_c,), rt, device=device, dtype=torch.long),
                    torch.ones((nf_c,), device=device, dtype=torch.float32),
                    return_dense=False,
                )
                q4_parts.append(q4_c)
                if has_v1_joint and need_v0_vis:
                    sub_v0 = F.interpolate(
                        sub_im.float(), size=(90, 160), mode="bilinear", align_corners=False, antialias=True
                    ).to(sub_im.dtype)
                    q4_v0_c, _ = model.vision(
                        sub_v0,
                        vis_crd_v0.expand(nf_c, -1, -1).to(device, non_blocking=True),
                        torch.zeros((nf_c,), device=device, dtype=torch.long),
                        torch.ones((nf_c,), device=device, dtype=torch.float32),
                        return_dense=False,
                    )
                    q4_parts_v0.append(q4_v0_c)
            if has_v1_joint:
                q4_pool_v1 = torch.cat([zero_q4] + q4_parts, dim=0)
                q4_pool = torch.cat([zero_q4] + q4_parts_v0, dim=0) if need_v0_vis else q4_pool_v1
            else:
                q4_pool = torch.cat([zero_q4] + q4_parts, dim=0)
        else:
            q4_pool = zero_q4
            q4_pool_v1 = zero_q4 if has_v1_joint else None

        flat_wins: List[Tuple[int, int, float, bool, int]] = []
        for vi, dv in enumerate(dec_list):
            off_v = frame_offsets[vi]
            for wi, (ws, is_eof) in enumerate(dv["win_meta"]):
                flat_wins.append((vi, wi, ws, is_eof, off_v))

        per_mode_vid_outs: Dict[str, List[List[Optional[Dict[str, Any]]]]] = {
            m: [[None] * len(dv["win_meta"]) for dv in dec_list] for m in modes_t
        }
        need_aud = any(m != "v_only" for m in modes_t)

        for st_b in range(0, len(flat_wins), gpu_batch_size):
            chunk = flat_wins[st_b : st_b + gpu_batch_size]
            B_c = len(chunk)
            total_windows += B_c

            wav_np = np.zeros((B_c, target_samp), dtype=np.float32)
            mel_m_np = np.zeros((B_c, win_sec * 100), dtype=np.float32)
            pros_m_np = np.zeros((B_c, n_pros), dtype=np.float32)
            g_idx_np = np.zeros((B_c, max_vis_frames), dtype=np.int64)
            v_fmask_np = np.zeros((B_c, max_vis_frames), dtype=np.float32)
            v_fpos_np = np.zeros((B_c, max_vis_frames), dtype=np.int64)

            for bi, (vi, wi, ws, _is_eof, off_v) in enumerate(chunk):
                dv = dec_list[vi]
                wf = dv["wav_full"]
                st_i = int(round(ws * 16000.0))
                ed_i = min(len(wf), st_i + target_samp)
                seg_w = wf[st_i:ed_i] if st_i < len(wf) else wf[:0]
                raw_len = len(seg_w)
                if raw_len > 0:
                    wav_np[bi, :raw_len] = seg_w
                valid_mel = min(win_sec * 100, max(8, raw_len // 160))
                mel_m_np[bi, :valid_mel] = 1.0
                valid_pros = min(n_pros, max(1, int(math.ceil(valid_mel / 50.0))))
                pros_m_np[bi, :valid_pros] = 1.0
                loc = dv["vis_local_idx"][wi]
                g_idx_np[bi] = np.where(loc >= 0, loc + off_v + 1, 0)
                v_fmask_np[bi] = dv["vis_frame_mask"][wi]
                v_fpos_np[bi] = dv["vis_frame_pos"][wi]

            mel_m = torch.from_numpy(mel_m_np).to(device, non_blocking=True)
            aud_p = aud_pos_const.unsqueeze(0).expand(B_c, -1).to(device, non_blocking=True)
            q_p = q_pos_const.unsqueeze(0).expand(B_c, -1).to(device, non_blocking=True)
            p_m = torch.from_numpy(pros_m_np).to(device, non_blocking=True)
            p_p = pros_pos_const.unsqueeze(0).expand(B_c, -1).to(device, non_blocking=True)

            if need_aud:
                wav_b = torch.from_numpy(wav_np).to(device, non_blocking=True)
                mel_b, pros5_b = mel_ext(wav_b)
                aud_out = model.forward_audio(mel_b, mel_m, aud_p, return_aux=False)
                q_aud = aud_out["q_aud"]
                q_mask = aud_out["q_mask"]
                pros8 = merge_prosody5_with_vad3(pros5_b, aud_out["vad_probs"])
            else:
                q_aud = torch.zeros((B_c, t_q, dim), device=device, dtype=torch.float32)
                q_mask = F.max_pool1d(mel_m.unsqueeze(1), kernel_size=64, stride=64, ceil_mode=True).squeeze(1)
                q_mask = q_mask.repeat_interleave(AUDIO_QFORMER_QUERIES, dim=1)[:, :t_q]
                pros8 = torch.zeros((B_c, n_pros, 8), device=device, dtype=torch.float32)

            g_idx = torch.from_numpy(g_idx_np).to(device, non_blocking=True)
            vis_tok = q4_pool[g_idx].reshape(B_c, max_vis_frames * n_q, dim)
            vis_tok_v1 = q4_pool_v1[g_idx].reshape(B_c, max_vis_frames * n_q, dim) if (has_v1_joint and q4_pool_v1 is not None) else vis_tok
            v_fmask = torch.from_numpy(v_fmask_np).to(device, non_blocking=True)
            v_fpos = torch.from_numpy(v_fpos_np).to(device, non_blocking=True)
            vis_tok_mask = v_fmask.unsqueeze(-1).expand(-1, -1, n_q).reshape(B_c, max_vis_frames * n_q)
            vis_tok_pos = v_fpos.unsqueeze(-1).expand(-1, -1, n_q).reshape(B_c, max_vis_frames * n_q)

            for m_name in modes_t:
                vt_use = vis_tok_v1 if m_name == "av_v1" else vis_tok
                if m_name in ("av", "av_v1"):
                    qa_m, vm_m, pm_m, la_m, tla_m = q_aud, vis_tok_mask, p_m, la_vod, tla_vod
                elif m_name == "a_only":
                    qa_m, vm_m, pm_m, la_m, tla_m = q_aud, torch.zeros_like(vis_tok_mask), p_m, la_vod, tla_vod
                elif m_name == "v_only":
                    qa_m, vm_m, pm_m, la_m, tla_m = torch.zeros_like(q_aud), vis_tok_mask, torch.zeros_like(p_m), la_vod, tla_vod
                elif m_name == "live_0_0":
                    qa_m, vm_m, pm_m, la_m, tla_m = q_aud, vis_tok_mask, p_m, la_zero, tla_zero
                else:
                    raise ValueError(f"Unknown full-video eval mode: {m_name}")

                ft = model.forward_fusion_temporal(
                    qa_m, q_mask, q_p,
                    vt_use, vm_m, vis_tok_pos,
                    pros8, pm_m, p_p,
                    lookahead_ticks=la_m,
                    temporal_lookahead_sec=tla_m,
                    return_aux=False,
                )
                lp_np = ft["logit_promo_t"].float().cpu().numpy()
                lc_np = ft["logit_core_t"].float().cpu().numpy()
                ls_np = ft["logit_start_t"].float().cpu().numpy()
                le_np = ft["logit_end_t"].float().cpu().numpy()
                dte_np = ft["dt_end_t"].float().cpu().numpy()
                m1_np = ft["mask_1hz"].float().cpu().numpy()
                for bi, (vi, wi, ws, is_eof, _off) in enumerate(chunk):
                    per_mode_vid_outs[m_name][vi][wi] = {
                        "ws": ws,
                        "is_eof": is_eof,
                        "lp": lp_np[bi],
                        "lc": lc_np[bi],
                        "ls": ls_np[bi],
                        "le": le_np[bi],
                        "dt_e": dte_np[bi],
                        "m1": m1_np[bi],
                    }

        for m_name in modes_t:
            c_use = cfg_live if m_name == "live_0_0" else cfg_bidir
            for vi, dv in enumerate(dec_list):
                w_preds = [wp for wp in per_mode_vid_outs[m_name][vi] if wp is not None]
                merged = merge_window_consensus(w_preds, total_sec=int(math.ceil(dv["dur_s"])), cfg=c_use)
                out_timelines[m_name].append({
                    "video_id": dv["video_id"],
                    "up_mid": dv["up_mid"],
                    "tier": dv["tier"],
                    "label": dv["label"],
                    "hn4_subkind": dv["hn4_subkind"],
                    "dur_s": dv["dur_s"],
                    "gt_segs": dv["gt_segs"],
                    "brand_clusters": dv["brand_clusters"],
                    "brand_seen": dv["brand_seen"],
                    "lp": merged["lp"],
                    "lc": merged["lc"],
                    "ls": merged["ls"],
                    "le": merged["le"],
                    "dt_e": merged["dt_e"],
                    "valid": merged["valid"],
                })

    try:
        fv_ds = _FullVideoDecodeDataset(
            shards_dir, avail_recs, win_sec=win_sec, stride_sec=stride_sec,
            out_h=out_h, out_w=out_w, max_vis_frames=max_vis_frames,
        )
        eff_w = max(0, min(8, int(num_workers)))
        fv_loader = DataLoader(
            fv_ds,
            batch_size=4,
            shuffle=False,
            num_workers=eff_w,
            collate_fn=_collate_identity_list,
            prefetch_factor=(1 if eff_w > 0 else None),
            persistent_workers=False,
        )
        done_v = 0
        for dec_list in fv_loader:
            _process_video_chunk(dec_list)
            done_v += len(dec_list)
            if done_v % 24 == 0 or done_v == len(avail_recs):
                el_cur = max(time.perf_counter() - t0, 1e-6)
                print(
                    f"  [full-vid:{tag}] {done_v}/{len(avail_recs)} vids ({total_windows} wins, {total_uniq_frames} uniq frames, modes={list(modes_t)}) | {done_v / el_cur:.1f} vid/s",
                    flush=True,
                )
        del fv_loader
    finally:
        if was_train:
            model.train()

    el = time.perf_counter() - t0
    stats = {
        "n_videos": len(avail_recs),
        "n_missing_in_tar": int(n_missing),
        "n_windows": int(total_windows),
        "n_unique_vis_frames": int(total_uniq_frames),
        "stride_sec": int(stride_sec),
        "res_tier": int(res_tier),
        "modes": list(modes_t),
        "sec": round(el, 2),
        "vids_per_sec": round(len(avail_recs) / max(el, 1e-6), 2),
    }
    return out_timelines, stats


@torch.no_grad()
def run_full_video_sliding_eval(
    model: MeguvizOmniV400Model,
    shards_dir: Path,
    records: Sequence[Dict[str, Any]],
    device: torch.device,
    mel_ext: GpuLogMelProsodyExtractorV400,
    win_sec: int = 60,
    stride_sec: int = 15,
    res_tier: int = 0,
    max_vis_frames: int = 24,
    gpu_batch_size: int = 64,
    num_workers: int = 12,
    lookahead_ticks: Optional[int] = None,
    temporal_lookahead_sec: Optional[int] = None,
    consensus_cfg: Optional[CutPointDecoderCfg] = None,
    modality: str = "av",
    tag: str = "full_video",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Backward-compatible single-mode wrapper over `run_full_video_sliding_eval_multimode`."""
    m_key = "live_0_0" if (lookahead_ticks == 0 and temporal_lookahead_sec == 0) else str(modality)
    tls_map, st = run_full_video_sliding_eval_multimode(
        model, shards_dir, records, device=device, mel_ext=mel_ext,
        modes=(m_key,), win_sec=win_sec, stride_sec=stride_sec, res_tier=res_tier,
        max_vis_frames=max_vis_frames, gpu_batch_size=gpu_batch_size,
        num_workers=num_workers, consensus_cfg=consensus_cfg, tag=tag,
    )
    return tls_map[m_key], st


@torch.no_grad()
def _soft_mask_intra_up_neg_with_teacher(
    teacher: MeguvizOmniV400Model,
    b_dev: Dict[str, torch.Tensor],
    mel_ext: Optional[GpuLogMelProsodyExtractorV400],
    p_core_thr: float = 0.92,
    min_run_s: int = 10,
) -> Tuple[Dict[str, torch.Tensor], int, int]:
    """P0-4: Forward frozen `v4.0.3` teacher ONLY on `~6` `INTRA_UP_NEG` clips/batch (<0.5ms).
    If `p_core > 0.92` sustains `>= 10s`, soft-zero `promo_w=core_w=use_mil_loss=0` without resampling.
    """
    if "is_intra_up_neg" not in b_dev:
        return b_dev, 0, 0
    idx_t = torch.nonzero(b_dev["is_intra_up_neg"].float() > 0.5, as_tuple=False).squeeze(-1)
    n_tot = int(idx_t.numel())
    if n_tot == 0:
        return b_dev, 0, 0
    B_all = int(b_dev["is_intra_up_neg"].shape[0])
    sub = {
        k: (v[idx_t] if (torch.is_tensor(v) and v.ndim >= 1 and int(v.shape[0]) == B_all) else v)
        for k, v in b_dev.items()
    }
    sub.pop("aud_keep", None)
    out_t = _run_model_on_window_batch(teacher, sub, mel_ext=mel_ext, noise_bank=None, training=False)
    p_core = torch.sigmoid(out_t["logit_core_t"].float()) * out_t["mask_1hz"].float()
    hi = (p_core > float(p_core_thr)).float().unsqueeze(1)
    if hi.shape[-1] >= int(min_run_s):
        run_cnt = F.avg_pool1d(hi, kernel_size=int(min_run_s), stride=1) * float(min_run_s)
        hit_mask = run_cnt.squeeze(1).max(dim=-1).values >= (float(min_run_s) - 1e-3)
    else:
        hit_mask = torch.zeros((n_tot,), dtype=torch.bool, device=p_core.device)
    n_masked = int(hit_mask.sum().item())
    if n_masked == 0:
        return b_dev, n_tot, 0
    out_b = dict(b_dev)
    bad_rows = idx_t[hit_mask]
    pw = out_b["promo_w"].clone()
    cw = out_b["core_w"].clone()
    mw = out_b["use_mil_loss"].clone()
    pw[bad_rows] = 0.0
    cw[bad_rows] = 0.0
    mw[bad_rows] = 0.0
    out_b["promo_w"] = pw
    out_b["core_w"] = cw
    out_b["use_mil_loss"] = mw
    return out_b, n_tot, n_masked


def stage_wave2_e2e(
    work_dir: Path,
    device: torch.device,
    wave1a_ckpt: Optional[Path],
    wave1b_ckpt: Optional[Path],
    shards_dir: Optional[Path] = None,
    splits_json: Optional[Path] = None,
    musan_npy: Optional[Path] = None,
    mcn_purged_json: Optional[Path] = None,
    resume_from_soup: Optional[Path] = None,
    plan_name: str = "auto",
    max_main_steps: Optional[int] = None,
    max_qat_steps: Optional[int] = None,
    batch_size: int = 64,
    win_sec: int = 60,
    num_workers: int = 0,
    smoke_test: bool = False,
    milestone_dir: Optional[Path] = None,
    v404_mode: bool = False,
    arm_name: str = "v404",
    loop_k: int = 1,
    use_p1b_requery: bool = False,
    warmstart_ckpt: Optional[Path] = None,
    v403_teacher_ckpt: Optional[Path] = None,
    resume_from_ckpt: Optional[Path] = None,
    a0_diag_only: bool = False,
    a0_old_cfg_json: Optional[Path] = None,
    skip_inline_cal_cert: bool = False,
    save_timelines_dir: Optional[Path] = None,
    kill_switch_ref_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Wave 2 (v4.0.4-FINAL): Warm-Start Post-Training + Optional Partial Loop (P1a/P1b) + Guarded W8 QAT + Resumable Drive Ckpts."""
    t0 = time.perf_counter()

    def _mirror_to_milestone(src: Path, rel_name: Optional[str] = None) -> None:
        if milestone_dir is None or smoke_test or not src.exists():
            return
        try:
            milestone_dir.mkdir(parents=True, exist_ok=True)
            dst = milestone_dir / (rel_name or src.name)
            if src.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
                for p_s in src.rglob("*"):
                    rel_p = p_s.relative_to(src)
                    dst_p = dst / rel_p
                    if p_s.is_dir():
                        dst_p.mkdir(parents=True, exist_ok=True)
                    else:
                        dst_p.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(str(p_s), str(dst_p))
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(str(src), str(dst))
            print(f"  [milestone-sync] mirrored {src.name} -> {dst}", flush=True)
        except Exception as exc:
            print(f"  [WARN][milestone-sync] failed mirroring {src.name}: {exc}", flush=True)

    model_cfg = dict(V400_OMNI_ARCH)
    model_cfg["temporal_loop_k"] = max(1, int(loop_k))
    model_cfg["temporal_use_p1b_requery"] = bool(use_p1b_requery) and (int(loop_k) >= 2)
    model = MeguvizOmniV400Model(cfg=model_cfg, use_bn=False).to(device)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in model.modules()), "Wave 2 must be 100% BN-free!"

    prosody_preserved_from_warmstart = False
    prosody_stats: Dict[str, Any] = {}
    if warmstart_ckpt is not None and warmstart_ckpt.is_file() and resume_from_soup is None:
        ck_ws = torch.load(warmstart_ckpt, map_location="cpu", weights_only=True)
        sd_ws = ck_ws["model"] if (isinstance(ck_ws, dict) and "model" in ck_ws) else ck_ws
        res_ws = model.load_state_dict(sd_ws, strict=False)
        bad_unexp = [k for k in res_ws.unexpected_keys if not k.startswith("train_aux_")]
        bad_miss = [k for k in res_ws.missing_keys if not k.startswith(("temporal.loop_", "temporal.req_"))]
        assert not bad_unexp, f"Warm-start unexpected keys: {bad_unexp[:8]}"
        assert not bad_miss, f"Warm-start missing non-loop/req keys: {bad_miss[:8]}"
        assert ("prosody.in_mean" in sd_ws) and ("prosody.in_inv_std" in sd_ws), "Warm-start ckpt missing frozen prosody stats!"
        model.prosody.in_mean.requires_grad_(False)
        model.prosody.in_inv_std.requires_grad_(False)
        prosody_preserved_from_warmstart = True
        prosody_stats = {
            "mean": model.prosody.in_mean.detach().cpu().tolist(),
            "std": (1.0 / model.prosody.in_inv_std.detach().cpu()).tolist(),
            "preserved_from_warmstart": True,
        }
        print(
            f"  [wave2-warmstart:{arm_name}] loaded {warmstart_ckpt.name} "
            f"(loop_k={model.temporal.loop_k}, p1b={model.temporal.use_p1b_requery}, "
            f"missing_new_keys={len(res_ws.missing_keys)}, preserved_prosody=True)",
            flush=True,
        )
    else:
        if wave1a_ckpt is not None and wave1a_ckpt.exists() and resume_from_soup is None:
            sd_a = torch.load(wave1a_ckpt, map_location="cpu", weights_only=True)
            model.audio.load_state_dict(sd_a["audio"], strict=True)
            print(f"  [wave2-init] loaded Wave-1a audio (strict=True) from {wave1a_ckpt}", flush=True)
        if wave1b_ckpt is not None and wave1b_ckpt.exists() and resume_from_soup is None:
            sd_v = torch.load(wave1b_ckpt, map_location="cpu", weights_only=True)
            model.vision.load_state_dict(sd_v["vision"], strict=True)
            print(f"  [wave2-init] loaded Wave-1b vision BN-folded (strict=True) from {wave1b_ckpt}", flush=True)

    intra_teacher: Optional[MeguvizOmniV400Model] = None
    if v404_mode and (not a0_diag_only) and (v403_teacher_ckpt is not None) and v403_teacher_ckpt.is_file():
        t_cfg = dict(V400_OMNI_ARCH)
        t_cfg["temporal_loop_k"] = 1
        t_cfg["temporal_use_p1b_requery"] = False
        intra_teacher = MeguvizOmniV400Model(cfg=t_cfg, use_bn=False).to(device).eval()
        ck_t = torch.load(v403_teacher_ckpt, map_location="cpu", weights_only=True)
        sd_t = ck_t["model"] if (isinstance(ck_t, dict) and "model" in ck_t) else ck_t
        intra_teacher.load_state_dict(sd_t, strict=True)
        for p_t in intra_teacher.parameters():
            p_t.requires_grad_(False)
        print(f"  [wave2-intra-teacher] loaded frozen v4.0.3 teacher w/ exact prosody_stats from {v403_teacher_ckpt.name}", flush=True)

    mel_ext = GpuLogMelProsodyExtractorV400(
        apply_causal_agc=True,
        agc_target_rms=float(V400_OMNI_ARCH["causal_agc_target_rms"]),
    ).to(device)
    noise_bank = GpuVramNoiseBankV400(device)

    w2_cfg = V400_WAVE_CONFIG["wave2_posttrain_v404"] if v404_mode else V400_WAVE_CONFIG["wave2_e2e"]
    main_steps = max_main_steps if max_main_steps is not None else (6 if smoke_test else (w2_cfg["warm_steps"] + w2_cfg["main_steps"]))
    qat_steps = max_qat_steps if max_qat_steps is not None else (4 if smoke_test else w2_cfg["qat_steps"])
    max_vis_f = int(w2_cfg.get("max_vis_frames", 24))
    pf_val = int(w2_cfg.get("prefetch_factor", 2 if v404_mode else 3))

    use_real_tar = shards_dir is not None and splits_json is not None and splits_json.is_file()
    if not use_real_tar and not smoke_test:
        raise FileNotFoundError("Wave 2 production run requires --shards-dir AND --splits-json (pass --smoke-test for synthetic runs)!")

    n_skipped_dead_tier3 = 0
    n_quarantined_tier2 = 0
    slice_counts_audit: Dict[str, int] = {}
    eff_workers = 0 if smoke_test else int(num_workers)
    sp_data: Dict[str, Any] = {}
    cal_cert_ds = None
    cal_cert_v1_ds = None
    if use_real_tar:
        sp_data = json.loads(splits_json.read_text(encoding="utf-8"))
        purge_p = mcn_purged_json if (mcn_purged_json is not None and mcn_purged_json.is_file()) else (work_dir / "mcn_purged_bvids.json")
        purged: Set[str] = set()
        if purge_p.is_file():
            purged = set(json.loads(purge_p.read_text(encoding="utf-8")).get("purged_bvids", {}).keys())
            print(f"  [wave2-data] loaded {len(purged)} MCN-purged BVids from {purge_p}", flush=True)

        live_train_recs: List[Dict[str, Any]] = []
        clean_train_recs: List[Dict[str, Any]] = []
        for r in sp_data["train_vid"]:
            tier_r = int(r.get("sup_tier", TIER0_CLEAN_HN))
            lab_r = str(r.get("label") or "")
            dur_r = float(r.get("duration") or 0.0)
            if tier_r == TIER3_PINNED_MIL and (lab_r != "BSB_FULL_SPONSOR") and (dur_r > float(win_sec) + 2.0):
                n_skipped_dead_tier3 += 1
                continue
            if tier_r == TIER2_DM_DOUBLE and WebDatasetOmniWindowDatasetV400.is_tier2_quarantined(r):
                n_quarantined_tier2 += 1
                continue
            live_train_recs.append(r)
            if tier_r == TIER0_CLEAN_HN and (not lab_r.upper().startswith("HN")) and (str(r.get("video_id", "")) not in purged):
                clean_train_recs.append(r)

        if a0_diag_only:
            print(f"  [Arm-A0] Zero-Retrain Diagnostic (`{plan_name}` roundtrip, A0a vs A0b) ...", flush=True)
            plans_a0 = dict(build_v400_lardo_plans(model))
            a0_plan = plan_name if plan_name in plans_a0 else "av_145_w8"
            m_a0 = copy.deepcopy(model).eval()
            rrep_a0 = apply_mgvz12_roundtrip_inplace(m_a0, tensor_codec_overrides=plans_a0[a0_plan], gs=64)
            est_zip_a0 = float(rrep_a0["mgvz_zip_mib"]) + PACK1_NON_MGVZ_OVERHEAD_MIB
            cf_tls_a0, cf_st_a0 = run_full_video_sliding_eval_multimode(
                m_a0, shards_dir, sp_data["cal_fit"], device=device, mel_ext=mel_ext,
                modes=("av", "live_0_0"), win_sec=win_sec, stride_sec=15, res_tier=0, max_vis_frames=max_vis_f,
                gpu_batch_size=min(48, max(batch_size, 32)), num_workers=min(8, eff_workers), tag="a0_cal_fit",
            )
            cc_tls_a0, cc_st_a0 = run_full_video_sliding_eval_multimode(
                m_a0, shards_dir, sp_data["cal_cert"], device=device, mel_ext=mel_ext,
                modes=("av", "a_only", "live_0_0"), win_sec=win_sec, stride_sec=15, res_tier=0, max_vis_frames=max_vis_f,
                gpu_batch_size=min(48, max(batch_size, 32)), num_workers=min(8, eff_workers), tag="a0_cal_cert",
            )
            if save_timelines_dir is not None:
                save_timelines_npz(save_timelines_dir / "a0_cal_fit_av.npz", cf_tls_a0["av"])
                save_timelines_npz(save_timelines_dir / "a0_cal_fit_live.npz", cf_tls_a0["live_0_0"])
                save_timelines_npz(save_timelines_dir / "a0_cal_cert_av.npz", cc_tls_a0["av"])
                save_timelines_npz(save_timelines_dir / "a0_cal_cert_live.npz", cc_tls_a0["live_0_0"])
                save_timelines_npz(save_timelines_dir / "a0_cal_cert_aonly.npz", cc_tls_a0["a_only"])

            old_vod_cfg = CutPointDecoderCfg(model_is_bidir=True, trim_right_non_eof_s=12, b_emit=0.0, c_open=6.0, c_close=4.5, gap_merge_s=6, w_core=0.30, alpha_s=0.0, alpha_e=0.0)
            old_live_cfg = CutPointDecoderCfg(model_is_bidir=False, trim_right_non_eof_s=0, b_emit=0.5, c_open=8.0, c_close=8.0, gap_merge_s=8, w_core=0.30, alpha_s=0.0, alpha_e=0.0)
            if a0_old_cfg_json is not None and a0_old_cfg_json.is_file():
                ocj = json.loads(a0_old_cfg_json.read_text(encoding="utf-8"))
                if "fixed_cal_fit_event_thresholds" in ocj and "cutpoint_decoder_cfg" in ocj["fixed_cal_fit_event_thresholds"]:
                    old_vod_cfg = CutPointDecoderCfg.from_dict(ocj["fixed_cal_fit_event_thresholds"]["cutpoint_decoder_cfg"])
                elif "cutpoint_decoder_cfg" in ocj:
                    old_vod_cfg = CutPointDecoderCfg.from_dict(ocj["cutpoint_decoder_cfg"])
                if "fixed_cal_fit_live_event_thresholds" in ocj and "cutpoint_decoder_cfg" in ocj["fixed_cal_fit_live_event_thresholds"]:
                    old_live_cfg = CutPointDecoderCfg.from_dict(ocj["fixed_cal_fit_live_event_thresholds"]["cutpoint_decoder_cfg"])
                elif "live_cutpoint_decoder_cfg" in ocj and ocj["live_cutpoint_decoder_cfg"]:
                    old_live_cfg = CutPointDecoderCfg.from_dict(ocj["live_cutpoint_decoder_cfg"])

            a0a_vod_cfg, a0a_vod_evt = fit_evt_only_for_fixed_cfg(cf_tls_a0["av"], old_vod_cfg)
            a0a_live_cfg, a0a_live_evt = fit_evt_only_for_fixed_cfg(cf_tls_a0["live_0_0"], old_live_cfg)
            a0b_vod_cfg, a0b_vod_evt = fit_cutpoint_decoder_and_evt_on_cal_fit(cf_tls_a0["av"], model_is_bidir=True)
            a0b_live_cfg, a0b_live_evt = fit_cutpoint_decoder_and_evt_on_cal_fit(cf_tls_a0["live_0_0"], model_is_bidir=False)

            a0_rep = {
                "plan_name": a0_plan,
                "est_zip_mib": round(est_zip_a0, 4),
                "cal_fit_stats": cf_st_a0,
                "cal_cert_stats": cc_st_a0,
                "A0a_old_cfg_refit_evt": {
                    "vod_cfg": a0a_vod_cfg.to_dict(),
                    "vod_thr_5ucb": a0a_vod_evt["thr_5fpr_ucb"],
                    "cal_cert_av": evaluate_full_video_events(cc_tls_a0["av"], a0a_vod_cfg, thr=a0a_vod_evt["thr_5fpr_ucb"]),
                    "cal_cert_aonly": evaluate_full_video_events(cc_tls_a0["a_only"], a0a_vod_cfg, thr=a0a_vod_evt["thr_5fpr_ucb"]),
                    "live_cfg": a0a_live_cfg.to_dict(),
                    "live_thr_5ucb": a0a_live_evt["thr_5fpr_ucb"],
                    "cal_cert_live": evaluate_full_video_events(cc_tls_a0["live_0_0"], a0a_live_cfg, thr=a0a_live_evt["thr_5fpr_ucb"]),
                },
                "A0b_new_18grid_evt": {
                    "vod_cfg": a0b_vod_cfg.to_dict(),
                    "vod_thr_5ucb": a0b_vod_evt["thr_5fpr_ucb"],
                    "cal_cert_av": evaluate_full_video_events(cc_tls_a0["av"], a0b_vod_cfg, thr=a0b_vod_evt["thr_5fpr_ucb"]),
                    "cal_cert_aonly": evaluate_full_video_events(cc_tls_a0["a_only"], a0b_vod_cfg, thr=a0b_vod_evt["thr_5fpr_ucb"]),
                    "live_cfg": a0b_live_cfg.to_dict(),
                    "live_thr_5ucb": a0b_live_evt["thr_5fpr_ucb"],
                    "cal_cert_live": evaluate_full_video_events(cc_tls_a0["live_0_0"], a0b_live_cfg, thr=a0b_live_evt["thr_5fpr_ucb"]),
                },
                "sec": round(time.perf_counter() - t0, 2),
            }
            (work_dir / "a0_diag_report.json").write_text(json.dumps(a0_rep, indent=2, ensure_ascii=False), encoding="utf-8")
            _mirror_to_milestone(work_dir / "a0_diag_report.json")
            print(
                f"  [Arm-A0 DONE] A0a VOD F1={a0_rep['A0a_old_cfg_refit_evt']['cal_cert_av']['event_f1_0p5']} "
                f"Live F1={a0_rep['A0a_old_cfg_refit_evt']['cal_cert_live']['event_f1_0p5']} | "
                f"A0b VOD F1={a0_rep['A0b_new_18grid_evt']['cal_cert_av']['event_f1_0p5']} "
                f"Live F1={a0_rep['A0b_new_18grid_evt']['cal_cert_live']['event_f1_0p5']} ({a0_rep['sec']}s)",
                flush=True,
            )
            return a0_rep

        if musan_npy is not None and musan_npy.exists():
            noise_bank.load_from_npy_or_dir(musan_npy)
        elif not smoke_test:
            noise_bank.init_from_clean_shards(shards_dir, clean_train_recs, n_clips=120, clip_sec=8.0, seed=402)
        else:
            noise_bank.init_synthetic(seconds=8)

        train_ds = WebDatasetOmniWindowDatasetV400(
            shards_dir,
            live_train_recs,
            win_sec=win_sec,
            max_vis_frames=max_vis_f,
            training=True,
            purged_bvids=purged,
            intra_up_neg_prob=float(w2_cfg["intra_up_neg_prob"]),
            intra_up_neg_frame_weight=float(w2_cfg.get("intra_up_neg_frame_weight", 0.55 if v404_mode else 0.40)),
            long_seg_interior_crop_prob=float(w2_cfg.get("long_seg_interior_crop_prob", 0.25 if v404_mode else 0.0)),
            long_seg_min_dur_s=float(w2_cfg.get("long_seg_min_dur_s", 55.0)),
            hn4_center_prob=float(w2_cfg["hn4_center_prob"]),
            hn4_selfpromo_neg_weight=float(w2_cfg.get("hn4_selfpromo_neg_weight", 0.75)),
            seed=410,
        )
        for r in train_ds.records:
            tr = int(r.get("sup_tier", TIER0_CLEAN_HN))
            lb = str(r.get("label") or "").upper()
            if tr == TIER0_CLEAN_HN:
                if lb.startswith("HN4"):
                    _, sk = WebDatasetOmniWindowDatasetV400._parse_hn4_segments(r)
                    k_sl = "HN4_SELFPROMO" if sk == 2 else "HN4_INTERACTION"
                elif lb.startswith("HN"):
                    k_sl = lb.split("_")[0]
                else:
                    k_sl = "CLEAN"
            elif tr == TIER1_BSB_GOLD:
                k_sl = "TIER1_BSB_GOLD"
            elif tr == TIER2_DM_DOUBLE:
                k_sl = "TIER2_DM_DOUBLE"
            else:
                k_sl = "TIER3_PINNED_MIL"
            slice_counts_audit[k_sl] = slice_counts_audit.get(k_sl, 0) + 1

        cal_fit_ds = WebDatasetOmniWindowDatasetV400(shards_dir, sp_data["cal_fit"], win_sec=win_sec, max_vis_frames=max_vis_f, training=False, res_tier=0, seed=420)
        cal_cert_ds = WebDatasetOmniWindowDatasetV400(shards_dir, sp_data["cal_cert"], win_sec=win_sec, max_vis_frames=max_vis_f, training=False, res_tier=0, seed=430)
        cal_cert_v1_ds = WebDatasetOmniWindowDatasetV400(shards_dir, sp_data["cal_cert"], win_sec=win_sec, max_vis_frames=max_vis_f, training=False, res_tier=1, seed=431)
        bs = min(batch_size, max(1, len(train_ds)))
        print(
            f"  [wave2-data:{arm_name}] live train_vid={len(train_ds)} (dead_tier3={n_skipped_dead_tier3}, quarantined_tier2={n_quarantined_tier2}), "
            f"slices={slice_counts_audit}, cal_fit={len(cal_fit_ds)}, cal_cert={len(cal_cert_ds)}, bs={bs}, workers={eff_workers}, pf={pf_val}, max_vis_f={max_vis_f}",
            flush=True,
        )
        cal_fit_eval_src: Any = _materialize_eval_batches(cal_fit_ds, batch_size=bs, num_workers=eff_workers, tag="cal_fit")
    else:
        noise_bank.init_synthetic(seconds=8)
        train_ds = SyntheticOmniSmokeDatasetV400(n_samples=24, win_sec=16, seed=410)
        cal_fit_ds = SyntheticOmniSmokeDatasetV400(n_samples=16, win_sec=16, seed=420)
        cal_cert_ds = SyntheticOmniSmokeDatasetV400(n_samples=16, win_sec=16, seed=430)
        bs = 4
        cal_fit_eval_src = DataLoader(cal_fit_ds, batch_size=4, shuffle=False)

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False)
    fp16_master_path = work_dir / "post_soup_fp16_master.pt"
    canary_log: List[Dict[str, Any]] = []
    tau_clamp_pair = (float(w2_cfg["pauc_tau_clamp"][0]), float(w2_cfg["pauc_tau_clamp"][1]))
    ema_reset_step = int(w2_cfg.get("ema_reset_step", 150 if v404_mode else 1000))
    intra_mask_tot = 0
    intra_mask_hit = 0

    if resume_from_soup is not None and resume_from_soup.is_file():
        print(f"  [wave2-resume] skipping Phase 2A -> loading Soup master from {resume_from_soup}", flush=True)
        ck = torch.load(resume_from_soup, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"], strict=True)
        soup_rep = ck.get("soup_report", {"winner": "resumed_soup"})
        prosody_stats = ck.get("prosody_stats", prosody_stats)
        if resume_from_soup.resolve() != fp16_master_path.resolve():
            _atomic_torch_save({"model": model.state_dict(), "soup_report": soup_rep, "prosody_stats": prosody_stats}, fp16_master_path)
    else:
        if not prosody_preserved_from_warmstart:
            prosody_stats = fit_prosody_input_stats_on_train(
                model, train_ds, mel_ext, device=device, max_videos=(16 if smoke_test else int(w2_cfg.get("prosody_fit_videos", 512))), batch_size=bs, num_workers=eff_workers
            )

        param_groups, mnv4_anchor, af_anchor = build_wave2_param_groups(
            model,
            w2_cfg["lr_main"],
            w2_cfg["mnv4_folded_lr_mult"],
            include_vis_aux=True,
            aud_pre_lr_mult=1.0,
            weight_decay=float(w2_cfg["weight_decay"]),
            loop_gate_lr_mult=float(w2_cfg.get("loop_gate_lr_mult", 30.0)),
            req_lr_mult=float(w2_cfg.get("req_lr_mult", 5.0)),
            split_af_anchor=bool(v404_mode),
            return_af_anchor=True,
        )
        try:
            opt = torch.optim.AdamW(param_groups, fused=(device.type == "cuda"))
        except (TypeError, RuntimeError):
            opt = torch.optim.AdamW(param_groups)

        pauc_bank = VramHardNegBankPaucV320(
            device=device,
            bank_cap=512 if smoke_test else int(w2_cfg["pauc_bank_cap"]),
            margin=float(w2_cfg["pauc_margin"]),
            neg_margin=float(w2_cfg["pauc_neg_margin"]),
            top_q=float(w2_cfg["pauc_top_q"]),
            min_fill=16 if smoke_test else int(w2_cfg["pauc_min_fill"]),
            hard_neg_topk_frac=0.25,
            tau_clamp=tau_clamp_pair,
            read_before_push=True,
            bank_clamp=25.0,
        )
        ema_soup = VramMultiEmaSoupV320(
            model, decays=(0.985, 0.993, 0.997), max_snapshots=8, exclude_prefixes=("train_aux_",)
        )

        warm_steps = min(int(w2_cfg["warm_steps"]), max(1, main_steps // 6)) if main_steps >= 6 else 0
        aud_freeze_end = min(int(w2_cfg["audio_freeze_steps"]), max(1, main_steps // 8))
        aud_ramp_end = min(int(w2_cfg["audio_ramp_end_step"]), max(aud_freeze_end + 1, main_steps // 3))
        aud_warm_mult = float(w2_cfg["audio_pretrained_warm_mult"])
        aud_target_mult = float(w2_cfg["audio_pretrained_target_mult"])
        lr_min_ratio = float(w2_cfg.get("lr_min_ratio", 0.05))

        def _default_lr_lambda(cur_step: int) -> float:
            if warm_steps > 0 and cur_step < warm_steps:
                return float(cur_step + 1) / float(warm_steps)
            prog = float(max(0, cur_step - warm_steps)) / float(max(1, main_steps - warm_steps))
            return lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        def _audio_pre_lr_lambda(cur_step: int) -> float:
            if cur_step < aud_freeze_end:
                return aud_warm_mult
            if cur_step < aud_ramp_end:
                frac = float(cur_step - aud_freeze_end) / float(max(1, aud_ramp_end - aud_freeze_end))
                return aud_warm_mult + (aud_target_mult - aud_warm_mult) * frac
            prog = float(max(0, cur_step - aud_ramp_end)) / float(max(1, main_steps - aud_ramp_end))
            return aud_target_mult * (lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

        sched_lambdas = [
            _audio_pre_lr_lambda if g.get("sched_kind") == "audio_pretrained" else _default_lr_lambda
            for g in param_groups
        ]
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=sched_lambdas)

        rng_mode = np.random.default_rng(4020)
        start_step = 0
        if resume_from_ckpt is not None and resume_from_ckpt.is_file():
            rck = torch.load(resume_from_ckpt, map_location=device, weights_only=False)
            start_step = int(rck.get("step", 0))
            model.load_state_dict(rck["model"], strict=True)
            opt.load_state_dict(rck["opt"])
            sched.load_state_dict(rck["sched"])
            ema_soup.load_state_dict(rck.get("ema_soup", {}), device=device)
            pauc_bank.load_state_dict(rck.get("pauc_bank", {}))
            if rck.get("prosody_stats"):
                prosody_stats = rck["prosody_stats"]
            if rck.get("rng_mode_state") is not None:
                rng_mode.bit_generator.state = rck["rng_mode_state"]
            canary_log = list(rck.get("canary_log", []))
            print(f"  [wave2-resume-ckpt] resumed `{arm_name}` cleanly from step {start_step}/{main_steps} ({resume_from_ckpt})", flush=True)

        rem_steps = max(1, main_steps - start_step)
        if use_real_tar:
            train_sampler = _StratifiedMixedResStepBatchSampler(
                train_ds.records, bs, rem_steps, seed=410, step_offset=start_step,
                ratios_override=w2_cfg.get("sampler_base_ratios"),
                v0_prob=float(w2_cfg.get("v0_prob", 0.55 if v404_mode else 0.60)),
            )
            print(f"  [wave2-sampler:{arm_name}] stratified quotas={train_sampler.quotas} v0_prob={train_sampler.v0_prob} start_step={start_step}", flush=True)
            train_loader = DataLoader(
                _ResTaggedWindowDataset(train_ds),
                batch_sampler=train_sampler,
                num_workers=eff_workers,
                pin_memory=(device.type == "cuda"),
                persistent_workers=(eff_workers > 0),
                prefetch_factor=(pf_val if eff_workers > 0 else None),
            )
        else:
            train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)

        pauc_push_start = 0 if smoke_test else int(w2_cfg["pauc_push_start_step"])
        pauc_active_step = 2 if smoke_test else int(w2_cfg["pauc_active_step"])
        snap_steps = (3, 5) if smoke_test else tuple(int(s) for s in w2_cfg["snapshot_steps"] if int(s) < main_steps)
        vod_full_p = float(w2_cfg["vod_full_prob"])
        vod_seek_p = float(w2_cfg["vod_seek15_prob"])
        ckpt_interval = int(w2_cfg.get("ckpt_interval", 350))
        vod_live_kd_w = float(w2_cfg.get("vod_live_kd_weight", 0.20 if v404_mode else 0.0))
        v0_v1_cons_w = float(w2_cfg.get("v0_v1_cons_weight", 0.10 if v404_mode else 0.0))
        v0_v1_cons_p = float(w2_cfg.get("v0_v1_cons_prob", 0.44))
        bwd_hit_w = float(w2_cfg.get("bwd_hit_weight", 0.05 if v404_mode else 0.0))
        hn4_sp_w = float(w2_cfg.get("hn4_sp_aux_weight", 0.08 if v404_mode else 0.0))
        hn4_sp_m = float(w2_cfg.get("hn4_sp_aux_margin", 1.0))
        intra_ls_v = float(w2_cfg.get("intra_up_ls_eps", 0.05))
        af_l2sp_w = float(w2_cfg.get("af_l2sp_weight", 1.5e-5 if v404_mode else 0.0))
        loop_w0 = float((w2_cfg.get("loop_deep_sup_weights") or (0.35, 0.65))[0]) if model.temporal.loop_k >= 2 else 0.0
        stage_b_start = int(round(float(w2_cfg.get("loop_stage_b_start_frac", 0.70)) * main_steps))
        stage_b_kl_w_cfg = float(w2_cfg.get("loop_stage_b_kl_weight", 0.12))
        stage_b_kl_active = False

        ref_sel_600: Optional[float] = None
        if kill_switch_ref_json is not None and kill_switch_ref_json.is_file():
            try:
                ks_j = json.loads(kill_switch_ref_json.read_text(encoding="utf-8"))
                for c_row in ks_j.get("l28_canaries") or []:
                    if int(c_row.get("step", -1)) == 600:
                        ref_sel_600 = float(c_row["sel_score"])
                        break
                print(f"  [kill-switch] loaded Arm-A ref@600 sel={ref_sel_600} from {kill_switch_ref_json.name}", flush=True)
            except Exception as exc:
                print(f"  [WARN][kill-switch] failed reading {kill_switch_ref_json}: {exc}", flush=True)

        main_t0 = time.perf_counter()
        step = start_step
        last_loop_inj_grad_max = 0.0
        killed_at_600_rep: Optional[Dict[str, Any]] = None
        model.train()
        while step < main_steps:
            for b in train_loader:
                if step >= main_steps:
                    break
                b_dev = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
                if intra_teacher is not None:
                    b_dev, n_it, n_im = _soft_mask_intra_up_neg_with_teacher(
                        intra_teacher, b_dev, mel_ext=mel_ext,
                        p_core_thr=float(w2_cfg.get("intra_up_teacher_p_core_thr", 0.92)),
                        min_run_s=int(w2_cfg.get("intra_up_teacher_min_run_s", 10)),
                    )
                    intra_mask_tot += n_it
                    intra_mask_hit += n_im
                b_dev = apply_modality_dropout(b_dev, w2_cfg["modality_dropout"])

                mode_u = float(rng_mode.random())
                is_seek = False
                is_live = False
                if mode_u < vod_full_p:
                    la_t_s = int(V400_OMNI_ARCH["fusion_lookahead_ticks"])
                    t_la_s = int(V400_OMNI_ARCH["temporal_lookahead_sec"])
                elif mode_u < (vod_full_p + vod_seek_p):
                    is_seek = True
                    la_t_s = int(V400_OMNI_ARCH["fusion_lookahead_ticks"])
                    t_la_s = int(V400_OMNI_ARCH["temporal_lookahead_sec"])
                    trunc_s = int(rng_mode.integers(14, min(25, max(15, win_sec)))) if win_sec >= 24 else max(8, win_sec - 4)
                    b_dev = _apply_right_trunc_seek_batch(b_dev, trunc_s)
                else:
                    is_live = True
                    la_t_s = 0
                    t_la_s = 0
                is_vod_full = (not is_seek) and (not is_live)

                do_vod_live_kd = bool(v404_mode and is_live and (vod_live_kd_w > 0.0))
                do_v1_v0_cons = bool(
                    v404_mode
                    and is_vod_full
                    and (v0_v1_cons_w > 0.0)
                    and (int(b_dev["vis_images"].shape[-2]) == 144)
                    and (float(rng_mode.random()) < v0_v1_cons_p)
                )
                need_bb_feats = bool(do_vod_live_kd or do_v1_v0_cons)

                opt.zero_grad(set_to_none=True)
                allow_pauc_now = (not (is_seek or is_live)) if v404_mode else True
                use_pauc_bank = pauc_bank if (allow_pauc_now and step >= pauc_push_start) else None
                push_only_now = (step >= pauc_push_start) and (step < pauc_active_step)

                with amp_ctx:
                    out = _run_model_on_window_batch(
                        model,
                        b_dev,
                        mel_ext=mel_ext,
                        noise_bank=noise_bank,
                        training=True,
                        return_vis_aux=True,
                        lookahead_ticks=la_t_s,
                        temporal_lookahead_sec=t_la_s,
                        return_backbone_feats=need_bb_feats,
                    )
                    ld = compute_wave2_multimodal_loss(
                        out,
                        b_dev,
                        pauc_bank=use_pauc_bank,
                        pauc_weight=(float(w2_cfg.get("pauc_weight", 0.12)) if (allow_pauc_now and step >= pauc_active_step) else 0.0),
                        pauc_push_only=push_only_now,
                        onset_pauc_weight=float(w2_cfg["onset_pauc_weight"]),
                        onset_pauc_margin=float(w2_cfg["onset_pauc_margin"]),
                        vis_aux_weight=float(w2_cfg["vis_aux_weight"]),
                        va_1hz_aux_weight=float(w2_cfg["va_1hz_aux_weight"]),
                        core_loss_weight=float(w2_cfg["core_loss_weight"]),
                        dice_loss_weight=float(w2_cfg["dice_loss_weight"]),
                        asym_start_weight=float(w2_cfg["asym_start_weight"]),
                        dt_end_weight=float(w2_cfg["dt_end_weight"]),
                        z_hinge_bound=float(w2_cfg["z_hinge_bound"]),
                        z_loss_hinge_weight=float(w2_cfg["z_loss_hinge_weight"]),
                        z_loss_l2_weight=float(w2_cfg["z_loss_l2_weight"]),
                        label_smoothing=float(w2_cfg["label_smoothing"]),
                        intra_up_ls_eps=intra_ls_v,
                        per_sample_dice=bool(v404_mode),
                        hn4_sp_aux_weight=hn4_sp_w,
                        hn4_sp_aux_margin=hn4_sp_m,
                        bwd_hit_weight=bwd_hit_w,
                        temporal_lookahead_sec=t_la_s,
                        loop_deep_sup_w0=loop_w0,
                        loop_stage_b_kl_w=(stage_b_kl_w_cfg if (stage_b_kl_active and step >= stage_b_start) else 0.0),
                        is_vod_full=is_vod_full,
                    )
                    loss_extra = out["logit_promo_t"].new_tensor(0.0, dtype=torch.float32)

                    if do_vod_live_kd:
                        with torch.no_grad():
                            model.eval()
                            ft_vod_t = model.forward_fusion_temporal(
                                out["_q_aud"].detach(), out["_q_mask"].detach(), b_dev["q_aud_pos"],
                                out["_vis_tok"].detach(), out["_vis_tok_mask"].detach(), out["_vis_tok_pos"].detach(),
                                out["_pros8"].detach(), b_dev["pros_mask"], b_dev["pros_pos"],
                                lookahead_ticks=torch.tensor([int(V400_OMNI_ARCH["fusion_lookahead_ticks"])], device=device, dtype=torch.long),
                                temporal_lookahead_sec=torch.tensor([int(V400_OMNI_ARCH["temporal_lookahead_sec"])], device=device, dtype=torch.long),
                                return_aux=False,
                            )
                            model.train()
                        m1_k = out["mask_1hz"].float()
                        sec_k = torch.arange(m1_k.shape[1], device=device, dtype=torch.float32).unsqueeze(0)
                        kd_m = m1_k * (sec_k < 48.0).float()
                        if "seg_starts_s" in b_dev and "seg_valid" in b_dev and "win_start" in b_dev:
                            t_abs_k = b_dev["win_start"].float().unsqueeze(1) + sec_k + 0.5
                            s_st_k = b_dev["seg_starts_s"].float().unsqueeze(-1)
                            s_va_k = b_dev["seg_valid"].float().unsqueeze(-1) > 0.5
                            in_onset = (s_va_k & (t_abs_k.unsqueeze(1) >= (s_st_k - 1.0)) & (t_abs_k.unsqueeze(1) <= (s_st_k + 2.0))).any(dim=1)
                            kd_m = kd_m * (~in_onset).float()
                        kd_den = kd_m.sum().clamp(min=1.0)
                        l_vl_p = (F.smooth_l1_loss(out["logit_promo_t"].float(), ft_vod_t["logit_promo_t"].float().detach(), reduction="none") * kd_m).sum() / kd_den
                        l_vl_c = (F.smooth_l1_loss(out["logit_core_t"].float(), ft_vod_t["logit_core_t"].float().detach(), reduction="none") * kd_m).sum() / kd_den
                        loss_extra = loss_extra + vod_live_kd_w * (0.5 * l_vl_p + 0.5 * l_vl_c)

                    if do_v1_v0_cons:
                        with torch.no_grad():
                            B_v, Nf_v, C_v, H_v, W_v = b_dev["vis_images"].shape
                            v0_imgs = F.interpolate(
                                b_dev["vis_images"].reshape(B_v * Nf_v, C_v, H_v, W_v).float(),
                                size=(90, 160), mode="bilinear", align_corners=False, antialias=True,
                            ).to(b_dev["vis_images"].dtype)
                            v0_crd = build_2d_coord_grid(3, 5, device).expand(B_v * Nf_v, -1, -1)
                            v0_tier = torch.zeros((B_v * Nf_v,), device=device, dtype=torch.long)
                            v0_msk = b_dev["vis_frame_mask"].reshape(B_v * Nf_v)
                            model.eval()
                            q4_v0, _ = model.vision(v0_imgs, v0_crd, v0_tier, v0_msk, return_dense=False)
                            vis_tok_v0 = q4_v0.reshape(B_v, Nf_v * q4_v0.shape[1], model.cfg["dim"])
                            ft_v0 = model.forward_fusion_temporal(
                                out["_q_aud"].detach(), out["_q_mask"].detach(), b_dev["q_aud_pos"],
                                vis_tok_v0, out["_vis_tok_mask"].detach(), out["_vis_tok_pos"].detach(),
                                out["_pros8"].detach(), b_dev["pros_mask"], b_dev["pros_pos"],
                                lookahead_ticks=torch.tensor([la_t_s], device=device, dtype=torch.long),
                                temporal_lookahead_sec=torch.tensor([t_la_s], device=device, dtype=torch.long),
                                return_aux=False,
                            )
                            model.train()
                        m1_v = out["mask_1hz"].float()
                        v_den = m1_v.sum().clamp(min=1.0)
                        l_c_p = (F.smooth_l1_loss(out["logit_promo_t"].float(), ft_v0["logit_promo_t"].float().detach(), reduction="none") * m1_v).sum() / v_den
                        l_c_c = (F.smooth_l1_loss(out["logit_core_t"].float(), ft_v0["logit_core_t"].float().detach(), reduction="none") * m1_v).sum() / v_den
                        loss_extra = loss_extra + v0_v1_cons_w * (0.5 * l_c_p + 0.5 * l_c_c)

                    l2sp = compute_l2sp_penalty(model, mnv4_anchor) * float(w2_cfg["mnv4_l2sp_weight"])
                    if af_l2sp_w > 0.0 and af_anchor:
                        l2sp = l2sp + compute_l2sp_penalty(model, af_anchor) * af_l2sp_w
                    total_loss = ld["loss"] + loss_extra + l2sp
                total_loss.backward()
                if model.temporal.loop_k >= 2:
                    g_vals = [float(p.grad.detach().abs().max().item()) for p in model.temporal.loop_inj if p.grad is not None]
                    last_loop_inj_grad_max = max(g_vals) if g_vals else 0.0
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                step += 1

                if (not smoke_test) and (step == ema_reset_step) and (ema_reset_step < main_steps):
                    with torch.no_grad():
                        pmap_now = dict(model.named_parameters())
                        for trk in ema_soup.tracks:
                            for k_p, buf_p in trk.items():
                                if k_p in pmap_now:
                                    buf_p.copy_(pmap_now[k_p].detach())
                    print(f"  [wave2-ema] reset all EMA tracks cleanly at step {step} (clears cold warmup lag)", flush=True)
                else:
                    ema_soup.update(model)

                if step % 20 == 0 or step == main_steps:
                    extra_s = ""
                    if model.temporal.loop_k >= 2:
                        a_str = ",".join(f"{float(0.5 * torch.sigmoid(g.detach().float()).item()):.4f}" for g in model.temporal.loop_gate)
                        extra_s += f" a=[{a_str}] g_inj={last_loop_inj_grad_max:.2e}"
                    if intra_mask_tot > 0:
                        extra_s += f" intra_msk={100.0 * intra_mask_hit / intra_mask_tot:.1f}%"
                    _progress(
                        f"wave2-main:{arm_name}", step, main_steps, main_t0,
                        f" | loss={float(total_loss.item()):.4f} prm={float(ld['loss_promo'].item()):.3f} "
                        f"core={float(ld['loss_core'].item()):.3f} dice={float(ld['loss_dice'].item()):.3f} "
                        f"bwd={float(ld['loss_bwd_hit'].item()):.3f} sp={float(ld['loss_hn4_sp'].item()):.3f} "
                        f"mil={float(ld['loss_mil'].item()):.3f} pauc={float(ld['loss_pauc'].item()):.3f} "
                        f"p50={float(ld['pos_body_p50'].item()):.2f} n95={float(ld['neg_max_p95'].item()):.2f} "
                        f"tau={pauc_bank.current_tau():.2f}{extra_s}",
                    )

                if (not smoke_test) and step in w2_cfg["l28_canary_steps"]:
                    c_sc, c_met = evaluate_causal_streaming_split(
                        model, cal_fit_eval_src, device=device, mel_ext=mel_ext,
                        use_bf16=False, collect_cross_diag=True,
                    )
                    k0_note = ""
                    if model.temporal.loop_k >= 2:
                        k0_sc, _ = evaluate_causal_streaming_split(
                            model, cal_fit_eval_src, device=device, mel_ext=mel_ext,
                            use_bf16=False, use_k0_aux=True,
                        )
                        c_met["cal_fit_sel_k0"] = round(float(k0_sc), 6)
                        if step >= stage_b_start:
                            stage_b_kl_active = bool(c_sc > k0_sc)
                        k0_note = f" k0_sel={k0_sc:.4f} stageB_kl={stage_b_kl_active}"
                    canary_log.append({"step": step, **c_met})
                    print(
                        f"  [canary@{step}:{arm_name}] sel={c_sc:.4f}{k0_note} pr={c_met['up_dedup_pr']:.4f} roc={c_met['up_dedup_roc']:.4f} "
                        f"wf1={c_met['win_event_f1_05']:.4f} wiou={c_met['win_iou_med']:.3f} "
                        f"on2s={c_met['onset_2s_rec_at_thr']:.4f} thr={c_met['thr_5fpr_logit']:.2f} cross={c_met.get('cross_diag')}",
                        flush=True,
                    )
                    model.train()

                    if (step == 600) and (model.temporal.loop_k >= 2):
                        max_alpha_600 = max(float(0.5 * torch.sigmoid(g.detach().float()).item()) for g in model.temporal.loop_gate)
                        kill_reason = ""
                        if last_loop_inj_grad_max == 0.0:
                            kill_reason = "dead_loop_inj_grad_zero"
                        elif (ref_sel_600 is not None) and (max_alpha_600 < 0.03) and (c_sc <= ref_sel_600):
                            kill_reason = f"loop_asleep(alpha={max_alpha_600:.4f}<0.03 & sel={c_sc:.4f}<=ref={ref_sel_600:.4f})"
                        elif (ref_sel_600 is not None) and (c_sc < ref_sel_600 - 0.012):
                            kill_reason = f"trailing_armA(sel={c_sc:.4f}<ref={ref_sel_600:.4f}-0.012)"
                        if kill_reason:
                            print(f"  [KILL-SWITCH@600:{arm_name}] ABORTING ARM -> {kill_reason}!", flush=True)
                            killed_at_600_rep = {
                                "arm_name": arm_name,
                                "killed_at_600": True,
                                "kill_reason": kill_reason,
                                "step_600_sel": round(float(c_sc), 6),
                                "ref_sel_600": ref_sel_600,
                                "max_alpha_600": round(max_alpha_600, 5),
                                "grad_loop_inj_max": last_loop_inj_grad_max,
                                "l28_canaries": canary_log,
                                "sec": round(time.perf_counter() - t0, 2),
                            }
                            break

                if step in snap_steps:
                    ema_soup.capture_snapshot(model, f"step_{step}")

                if (not smoke_test) and (step % ckpt_interval == 0 or step == main_steps):
                    ckpt_p = work_dir / f"{arm_name}_resume_ckpt.pt"
                    _atomic_torch_save(
                        {
                            "step": step,
                            "model": model.state_dict(),
                            "opt": opt.state_dict(),
                            "sched": sched.state_dict(),
                            "ema_soup": ema_soup.state_dict(),
                            "pauc_bank": pauc_bank.state_dict(),
                            "prosody_stats": prosody_stats,
                            "rng_mode_state": rng_mode.bit_generator.state,
                            "canary_log": canary_log,
                        },
                        ckpt_p,
                    )
                    _mirror_to_milestone(ckpt_p)
            if killed_at_600_rep is not None:
                break

        del train_loader
        if intra_teacher is not None:
            del intra_teacher
            intra_teacher = None
        gc.collect()

        if killed_at_600_rep is not None:
            (work_dir / "wave2_summary.json").write_text(json.dumps(killed_at_600_rep, indent=2), encoding="utf-8")
            _mirror_to_milestone(work_dir / "wave2_summary.json")
            return killed_at_600_rep

        if intra_mask_tot > 0:
            print(f"  [wave2-intra-mask:{arm_name}] masked {intra_mask_hit}/{intra_mask_tot} ({100.0 * intra_mask_hit / intra_mask_tot:.2f}%) INTRA_UP_NEG clips", flush=True)

        print(f"  [wave2-soup:{arm_name}] selecting best EMA / snapshot soup on RAM-cached cal_fit (pure FP32) ...", flush=True)
        soup_rep = ema_soup.select_best_on_cal_fit(
            model,
            lambda m: evaluate_causal_streaming_split(m, cal_fit_eval_src, device=device, mel_ext=mel_ext, use_bf16=False),
            prefer_ema_tol=float(w2_cfg.get("ema_prefer_tol", 0.001 if v404_mode else 0.0)),
        )
        print(f"  [wave2-soup:{arm_name}] winner={soup_rep['winner']} scores={soup_rep.get('candidates')}", flush=True)
        _atomic_torch_save({"model": model.state_dict(), "soup_report": soup_rep, "prosody_stats": prosody_stats}, fp16_master_path)
        _mirror_to_milestone(fp16_master_path)

    # --- Phase 2B: LARDO Sweep in Pure FP32 strictly on `cal_fit` ---
    plans = build_v400_lardo_plans(model)
    plan_map = dict(plans)
    cand_list = [(plan_name, plan_map[plan_name])] if plan_name in plan_map else plans

    lardo_eval: List[Dict[str, Any]] = []
    lardo_details: Dict[str, Tuple[Dict[str, str], Dict[str, Any], float, Dict[str, Any], float]] = {}
    for pname, pov in cand_list:
        print(f"  [wave2-lardo:{arm_name}] evaluating plan {pname} (pure FP32) ...", flush=True)
        m_rt = copy.deepcopy(model).eval()
        rrep = apply_mgvz12_roundtrip_inplace(m_rt, tensor_codec_overrides=pov, gs=64)
        est_zip = float(rrep["mgvz_zip_mib"]) + PACK1_NON_MGVZ_OVERHEAD_MIB
        sc, met = evaluate_causal_streaming_split(m_rt, cal_fit_eval_src, device=device, mel_ext=mel_ext, use_bf16=False)
        del m_rt
        row = {
            "plan": pname,
            "est_zip_mib": round(est_zip, 4),
            "raw_mib": round(float(rrep.get("raw_mib", 0.0)), 4),
            "tf_score": met["tf_score"],
            "win_event_f1_05": met["win_event_f1_05"],
            "cal_fit_sel": round(sc, 6),
            "up_dedup_roc": met["up_dedup_roc"],
            "up_dedup_pr": met["up_dedup_pr"],
            "onset_pauc_2s": met["onset_pauc_2s"],
            "onset_2s_rec_at_thr": met["onset_2s_rec_at_thr"],
            "thr_5fpr_logit": met["thr_5fpr_logit"],
        }
        lardo_eval.append(row)
        lardo_details[pname] = (pov, rrep, sc, met, est_zip)
        print(f"    -> {row}", flush=True)

    eligible = [r for r in lardo_eval if r["est_zip_mib"] <= MAX_AV_LARDO_TARGET_MIB]
    if not eligible:
        eligible = [r for r in lardo_eval if r["est_zip_mib"] <= MAX_AV_PLUGIN_ZIP_MIB]
    assert eligible, f"ALL Pack-1 LARDO plans exceeded {MAX_AV_PLUGIN_ZIP_MIB} MiB budget! {lardo_eval}"
    best_sel = max(r["cal_fit_sel"] for r in eligible)
    sel_pool = [r for r in eligible if r["cal_fit_sel"] >= best_sel - 0.0005]
    best_wf1 = max(r["win_event_f1_05"] for r in sel_pool)
    tie_pool = [r for r in sel_pool if r["win_event_f1_05"] >= best_wf1 - 0.002]
    chosen_row = min(tie_pool, key=lambda r: (r["est_zip_mib"], -r["cal_fit_sel"], -r["win_event_f1_05"]))
    chosen_plan = chosen_row["plan"]
    chosen_ov, rt_base_rep, ptq_fit_sel, ptq_fit_met, _ = lardo_details[chosen_plan]
    m_rt_live_ptq = copy.deepcopy(model).eval()
    apply_mgvz12_roundtrip_inplace(m_rt_live_ptq, tensor_codec_overrides=chosen_ov, gs=64)
    _, ptq_live_met = evaluate_causal_streaming_split(
        m_rt_live_ptq, cal_fit_eval_src, device=device, mel_ext=mel_ext, use_bf16=False,
        lookahead_ticks=0, temporal_lookahead_sec=0,
    )
    del m_rt_live_ptq
    ptq_live_wf1 = float(ptq_live_met["win_event_f1_05"])
    print(
        f"  [wave2-lardo:{arm_name}] CHOSEN={chosen_plan} (est_zip={chosen_row['est_zip_mib']} MiB <= {MAX_AV_LARDO_TARGET_MIB}, "
        f"sel={ptq_fit_sel:.5f}, wf1={ptq_fit_met['win_event_f1_05']:.4f}, live_wf1={ptq_live_wf1:.4f})",
        flush=True,
    )

    # --- Phase 2C: Pure-BF16 Post-Soup-Anchored Guarded STE-QAT + q100 `deepcopy` Eval + Tightened L13 Gate ---
    fp16_ref = copy.deepcopy(model).eval()
    for p in fp16_ref.parameters():
        p.requires_grad_(False)

    for mn, mod in model.named_modules():
        wkey = f"{mn}.weight"
        if wkey in chosen_ov and hasattr(mod, "quant_mode"):
            mod.quant_mode = chosen_ov[wkey]
    set_v230_qat_mode(model, True)
    model.eval()

    qat_lr_v = float(w2_cfg.get("qat_lr", 2.0e-5 if v404_mode else 6.5e-5))
    qat_eta_min_v = float(w2_cfg.get("qat_eta_min", 2.0e-6 if v404_mode else 6.5e-6))
    qat_pauc_w = float(w2_cfg.get("qat_pauc_weight", 0.10))
    qat_live_p = float(w2_cfg.get("qat_live_prob", 0.25 if v404_mode else 0.12))
    qat_task_w = float(w2_cfg.get("qat_task_weight", 0.35 if v404_mode else 0.40))
    qat_kd_w = float(w2_cfg.get("qat_kd_weight", 0.65 if v404_mode else 0.60))
    qat_l2sp_w = float(w2_cfg.get("qat_l2sp_weight", 1.0e-4 if v404_mode else float(w2_cfg["mnv4_l2sp_weight"])))
    qat_eval_every = int(w2_cfg.get("qat_eval_interval", 100))

    qat_groups, qat_mnv4_anchor = build_wave2_param_groups(
        model,
        qat_lr_v,
        w2_cfg["mnv4_folded_lr_mult"],
        include_vis_aux=False,
        aud_pre_lr_mult=0.35,
        weight_decay=(0.0 if v404_mode else float(w2_cfg["weight_decay"])),
        loop_gate_lr_mult=5.0,
        req_lr_mult=2.0,
    )
    qat_anchor: Dict[str, torch.Tensor] = (
        {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad and not n.startswith("train_aux_")}
        if v404_mode
        else qat_mnv4_anchor
    )
    try:
        qat_opt = torch.optim.AdamW(qat_groups, fused=(device.type == "cuda"))
    except (TypeError, RuntimeError):
        qat_opt = torch.optim.AdamW(qat_groups)
    qat_sched = torch.optim.lr_scheduler.CosineAnnealingLR(qat_opt, T_max=max(1, qat_steps), eta_min=qat_eta_min_v)
    dw_ids = _collect_dw_param_ids(model)
    sam_2d4d_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and (not n.startswith("train_aux_")) and _is_matrix_weight(n, p, dw_ids)
    ]
    sam_helper = QatTailSamHelper(rho=0.02)
    print(f"  [wave2-qat:{arm_name}] starting {qat_steps} steps @ bs={bs}, lr={qat_lr_v}->{qat_eta_min_v}, live_p={qat_live_p}, dense-matrix SAM={len(sam_2d4d_params)}", flush=True)

    if use_real_tar:
        qat_sampler = _StratifiedMixedResStepBatchSampler(
            train_ds.records, bs, qat_steps + 16, seed=4410, step_offset=50000,
            ratios_override=w2_cfg.get("sampler_base_ratios"),
            v0_prob=float(w2_cfg.get("v0_prob", 0.55 if v404_mode else 0.60)),
        )
        qat_loader = DataLoader(
            _ResTaggedWindowDataset(train_ds),
            batch_sampler=qat_sampler,
            num_workers=eff_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(eff_workers > 0),
            prefetch_factor=(pf_val if eff_workers > 0 else None),
        )
    else:
        qat_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)

    qat_pauc_bank = VramHardNegBankPaucV320(
        device=device,
        bank_cap=512 if smoke_test else int(w2_cfg.get("qat_bank_cap", 3072)),
        margin=float(w2_cfg["pauc_margin"]),
        neg_margin=float(w2_cfg["pauc_neg_margin"]),
        top_q=float(w2_cfg["pauc_top_q"]),
        min_fill=16 if smoke_test else 128,
        hard_neg_topk_frac=0.25,
        tau_clamp=tau_clamp_pair,
        read_before_push=True,
        bank_clamp=25.0,
    )

    qat_t0 = time.perf_counter()
    q_step = 0
    warm_pauc_batches = 0 if smoke_test else int(w2_cfg.get("qat_warm_pauc_batches", 8))
    rng_qat_mode = np.random.default_rng(4039)
    q_iter = iter(qat_loader)
    for _ in range(warm_pauc_batches):
        try:
            wb = next(q_iter)
        except StopIteration:
            q_iter = iter(qat_loader)
            wb = next(q_iter)
        wb_dev = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in wb.items()}
        with torch.no_grad(), amp_ctx:
            w_out = _run_model_on_window_batch(fp16_ref, wb_dev, mel_ext=mel_ext, noise_bank=None, training=False)
            w_lc = w_out["logit_core_t"].float()
            w_m1 = w_out["mask_1hz"].float()
            w_lc_m = torch.where(w_m1 > 0.5, w_lc, torch.full_like(w_lc, -30.0))
            w_vl = 0.25 * w_lc_m.max(dim=1).values + 0.75 * ((torch.logsumexp(w_lc_m * 1.5, dim=1) - torch.log(w_m1.sum(dim=1).clamp(min=1.0))) / 1.5)
            w_elig = (wb_dev["pauc_eligible"].float() > 0.5) if "pauc_eligible" in wb_dev else torch.ones_like(w_vl, dtype=torch.bool)
            if bool(w_elig.any()):
                qat_pauc_bank.push_only(w_vl[w_elig], wb_dev["video_mil_y"][w_elig], wb_dev["tier"][w_elig] == TIER0_CLEAN_HN)

    best_qat_sd_cpu: Optional[Dict[str, torch.Tensor]] = None
    best_qat_sel = -1e9
    best_qat_met: Optional[Dict[str, Any]] = None
    best_qat_live_wf1 = -1e9

    def _eval_qat_deepcopy(tag_q: str) -> Tuple[float, Dict[str, Any], float]:
        m_q_rt = copy.deepcopy(model).eval()
        set_v230_qat_mode(m_q_rt, False)
        apply_mgvz12_roundtrip_inplace(m_q_rt, tensor_codec_overrides=chosen_ov, gs=64)
        q_sc, q_met = evaluate_causal_streaming_split(m_q_rt, cal_fit_eval_src, device=device, mel_ext=mel_ext, use_bf16=False)
        _, q_lmet = evaluate_causal_streaming_split(
            m_q_rt, cal_fit_eval_src, device=device, mel_ext=mel_ext, use_bf16=False,
            lookahead_ticks=0, temporal_lookahead_sec=0,
        )
        del m_q_rt
        q_lwf1 = float(q_lmet["win_event_f1_05"])
        print(
            f"    [qat-eval@{tag_q}] sel={q_sc:.5f} (ptq={ptq_fit_sel:.5f}) "
            f"wf1={q_met['win_event_f1_05']:.4f} (ptq={ptq_fit_met['win_event_f1_05']:.4f}) "
            f"live_wf1={q_lwf1:.4f} (ptq={ptq_live_wf1:.4f})",
            flush=True,
        )
        return float(q_sc), q_met, q_lwf1

    while q_step < qat_steps:
        try:
            b = next(q_iter)
        except StopIteration:
            q_iter = iter(qat_loader)
            b = next(q_iter)
        b_dev = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
        is_live_q = bool(float(rng_qat_mode.random()) < qat_live_p)
        q_la = 0 if is_live_q else int(V400_OMNI_ARCH["fusion_lookahead_ticks"])
        q_tla = 0 if is_live_q else int(V400_OMNI_ARCH["temporal_lookahead_sec"])
        with torch.no_grad(), amp_ctx:
            ref_out = _run_model_on_window_batch(
                fp16_ref, b_dev, mel_ext=mel_ext, noise_bank=None, training=False,
                lookahead_ticks=q_la, temporal_lookahead_sec=q_tla,
            )

        def _qat_loss_pass(update_bank: bool = True) -> torch.Tensor:
            with amp_ctx:
                out = _run_model_on_window_batch(
                    model, b_dev, mel_ext=mel_ext, noise_bank=None, training=False,
                    lookahead_ticks=q_la, temporal_lookahead_sec=q_tla,
                )
                task_l = compute_wave2_multimodal_loss(
                    out,
                    b_dev,
                    pauc_bank=(qat_pauc_bank if (update_bank and not is_live_q) else None),
                    pauc_weight=(qat_pauc_w if (update_bank and not is_live_q) else 0.0),
                    onset_pauc_weight=0.0,
                    vis_aux_weight=0.0,
                    va_1hz_aux_weight=0.0,
                    core_loss_weight=float(w2_cfg["core_loss_weight"]),
                    dice_loss_weight=float(w2_cfg["dice_loss_weight"]),
                    asym_start_weight=float(w2_cfg["asym_start_weight"]),
                    dt_end_weight=float(w2_cfg["dt_end_weight"]),
                    z_hinge_bound=float(w2_cfg["z_hinge_bound"]),
                    z_loss_hinge_weight=float(w2_cfg["z_loss_hinge_weight"]),
                    z_loss_l2_weight=float(w2_cfg["z_loss_l2_weight"]),
                    label_smoothing=float(w2_cfg["label_smoothing"]),
                    intra_up_ls_eps=float(w2_cfg.get("intra_up_ls_eps", 0.05)),
                    per_sample_dice=bool(v404_mode),
                    hn4_sp_aux_weight=(float(w2_cfg.get("hn4_sp_aux_weight", 0.08)) if v404_mode else 0.0),
                    temporal_lookahead_sec=q_tla,
                )["loss"]
                m1 = out["mask_1hz"].float()
                ref_p = ref_out["logit_promo_t"].float()
                ref_c = ref_out["logit_core_t"].float()
                ref_s = ref_out["logit_start_t"].float()
                ref_e = ref_out["logit_end_t"].float()
                ref_d = ref_out["dt_end_t"].float()
                kd_w = m1 * (1.0 + 1.0 * ((ref_p > 0.0) | (ref_c > 0.0)).float())
                kd_p = (F.smooth_l1_loss(out["logit_promo_t"].float(), ref_p, reduction="none") * kd_w).sum() / kd_w.sum().clamp(min=1.0)
                kd_c = (F.smooth_l1_loss(out["logit_core_t"].float(), ref_c, reduction="none") * kd_w).sum() / kd_w.sum().clamp(min=1.0)
                kd_s = (F.smooth_l1_loss(out["logit_start_t"].float(), ref_s, reduction="none") * m1).sum() / m1.sum().clamp(min=1.0)
                kd_e = (F.smooth_l1_loss(out["logit_end_t"].float(), ref_e, reduction="none") * m1).sum() / m1.sum().clamp(min=1.0)
                kd_d = (F.smooth_l1_loss(out["dt_end_t"].float(), ref_d, beta=0.05, reduction="none") * m1).sum() / m1.sum().clamp(min=1.0)
                kd_total = kd_p + 0.80 * kd_c + 0.30 * kd_s + 0.30 * kd_e + 0.20 * kd_d
                l2sp_q = compute_l2sp_penalty(model, qat_anchor) * qat_l2sp_w
                return qat_task_w * task_l + qat_kd_w * kd_total + l2sp_q

        qat_opt.zero_grad(set_to_none=True)
        _qat_loss_pass(update_bank=True).backward()
        if q_step >= qat_steps // 2:
            sam_helper.perturb(sam_2d4d_params)
            qat_opt.zero_grad(set_to_none=True)
            _qat_loss_pass(update_bank=False).backward()
            sam_helper.restore()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        qat_opt.step()
        qat_sched.step()
        q_step += 1
        if q_step % 20 == 0 or q_step == qat_steps:
            _progress(f"wave2-qat:{arm_name}", q_step, qat_steps, qat_t0, f" | tau={qat_pauc_bank.current_tau():.2f}")

        if (not smoke_test) and qat_eval_every > 0 and (q_step % qat_eval_every == 0 or q_step == qat_steps):
            q_sc, q_met, q_lwf1 = _eval_qat_deepcopy(f"q{q_step}")
            passes_l13_i = bool(
                (q_sc >= ptq_fit_sel - 0.0005)
                and (q_met["up_dedup_pr"] >= ptq_fit_met["up_dedup_pr"] - 0.002)
                and (q_met["win_event_f1_05"] >= ptq_fit_met["win_event_f1_05"] - 0.003)
                and (q_lwf1 >= ptq_live_wf1 - 0.003)
            )
            if passes_l13_i and (q_sc > best_qat_sel):
                best_qat_sel = q_sc
                best_qat_met = q_met
                best_qat_live_wf1 = q_lwf1
                best_qat_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    del q_iter, qat_loader, fp16_ref
    gc.collect()
    set_v230_qat_mode(model, False)

    if best_qat_sd_cpu is not None and best_qat_met is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_qat_sd_cpu.items()}, strict=True)
        post_qat_fit_sel = best_qat_sel
        post_qat_fit_met = best_qat_met
        post_qat_live_wf1 = best_qat_live_wf1
        qat_adopted = True
    else:
        post_qat_fit_sel, post_qat_fit_met, post_qat_live_wf1 = _eval_qat_deepcopy("final")
        qat_adopted = bool(
            (post_qat_fit_sel >= ptq_fit_sel - (0.0005 if v404_mode else 0.0))
            and (post_qat_fit_met["up_dedup_pr"] >= ptq_fit_met["up_dedup_pr"] - 0.002)
            and (post_qat_fit_met["win_event_f1_05"] >= ptq_fit_met["win_event_f1_05"] - (0.003 if v404_mode else 0.01))
            and ((not v404_mode) or (post_qat_live_wf1 >= ptq_live_wf1 - 0.003))
        )
    print(
        f"  [wave2-qat-gate:{arm_name}] ptq_sel={ptq_fit_sel:.5f} (pr={ptq_fit_met['up_dedup_pr']:.4f}, wf1={ptq_fit_met['win_event_f1_05']:.4f}, live={ptq_live_wf1:.4f}) "
        f"vs post_qat_sel={post_qat_fit_sel:.5f} (pr={post_qat_fit_met['up_dedup_pr']:.4f}, wf1={post_qat_fit_met['win_event_f1_05']:.4f}, live={post_qat_live_wf1:.4f}) "
        f"-> adopted={qat_adopted}",
        flush=True,
    )
    post_qat_master_path = work_dir / "post_qat_fp16_master.pt"
    _atomic_torch_save(
        {
            "model": model.state_dict(),
            "plan_name": chosen_plan,
            "qat_adopted": qat_adopted,
            "ptq_fit_sel": round(float(ptq_fit_sel), 6),
            "post_qat_fit_sel": round(float(post_qat_fit_sel), 6),
            "ptq_live_wf1": round(float(ptq_live_wf1), 6),
            "post_qat_live_wf1": round(float(post_qat_live_wf1), 6),
            "soup_report": soup_rep,
            "prosody_stats": prosody_stats,
        },
        post_qat_master_path,
    )
    _mirror_to_milestone(post_qat_master_path)

    if not qat_adopted:
        model.load_state_dict(torch.load(fp16_master_path, map_location=device, weights_only=True)["model"], strict=True)

    # --- Phase 2D: Pure-FP32 Calibration (60s EVT + Full-Video `stride=15s` VOD & Live Dual Event-EVT) ON QUANTIZED WEIGHTS! ---
    m_quant = copy.deepcopy(model).eval()
    apply_mgvz12_roundtrip_inplace(m_quant, tensor_codec_overrides=chosen_ov, gs=64)
    cal_rep = fit_up_dedup_evt_calibration(m_quant, cal_fit_eval_src, device=device, mel_ext=mel_ext, use_bf16=False)
    del cal_fit_eval_src
    gc.collect()
    cal_thr = float(cal_rep["thr_5fpr_ucb"])
    cal_alpha = float(cal_rep["start_alpha"])
    print(
        f"  [wave2-evt-60s] T={cal_rep['temperature_promo']} alpha={cal_alpha} "
        f"thr_nom={cal_rep['thr_5fpr_nominal']} thr_5ucb={cal_thr} thr_2p5ucb={cal_rep['thr_2p5fpr_ucb']}",
        flush=True,
    )

    live_dec_cfg: Optional[CutPointDecoderCfg] = None
    live_ev_cal_rep: Optional[Dict[str, Any]] = None
    cert_full_ev_met: Optional[Dict[str, Any]] = None
    if use_real_tar:
        cal_fit_tls, cal_fit_fv_stats = run_full_video_sliding_eval_multimode(
            m_quant, shards_dir, sp_data["cal_fit"], device=device, mel_ext=mel_ext,
            modes=("av", "live_0_0"), win_sec=win_sec, stride_sec=15, res_tier=0, max_vis_frames=max_vis_f,
            gpu_batch_size=min(48, max(bs, 32)), num_workers=min(8, eff_workers), tag=f"{arm_name}_cal_fit_dual",
        )
        if save_timelines_dir is not None:
            save_timelines_npz(save_timelines_dir / f"{arm_name}_cal_fit_av.npz", cal_fit_tls["av"])
            save_timelines_npz(save_timelines_dir / f"{arm_name}_cal_fit_live.npz", cal_fit_tls["live_0_0"])
        dec_cfg, ev_cal_rep = fit_cutpoint_decoder_and_evt_on_cal_fit(cal_fit_tls["av"], model_is_bidir=True)
        ev_cal_rep["full_vid_stats"] = cal_fit_fv_stats
        live_dec_cfg, live_ev_cal_rep = fit_cutpoint_decoder_and_evt_on_cal_fit(cal_fit_tls["live_0_0"], model_is_bidir=False)
        live_ev_cal_rep["full_vid_stats"] = cal_fit_fv_stats
        print(
            f"  [wave2-live-evt] thr_5ucb={live_ev_cal_rep['thr_5fpr_ucb']} thr_2p5ucb={live_ev_cal_rep['thr_2p5fpr_ucb']} "
            f"cfg=(b={live_dec_cfg.b_emit}, open={live_dec_cfg.c_open}, wc={live_dec_cfg.w_core}, as={live_dec_cfg.alpha_s}, ae={live_dec_cfg.alpha_e})",
            flush=True,
        )
        del cal_fit_tls
        if not skip_inline_cal_cert:
            cal_cert_tl, cal_cert_fv_stats = run_full_video_sliding_eval(
                m_quant, shards_dir, sp_data["cal_cert"], device=device, mel_ext=mel_ext,
                win_sec=win_sec, stride_sec=15, res_tier=0, max_vis_frames=max_vis_f,
                gpu_batch_size=min(48, max(bs, 32)), num_workers=min(8, eff_workers), tag=f"{arm_name}_cal_cert",
            )
            cert_full_ev_met = evaluate_full_video_events(cal_cert_tl, dec_cfg, thr=float(ev_cal_rep["thr_5fpr_ucb"]))
            cert_full_ev_met["full_vid_stats"] = cal_cert_fv_stats
            del cal_cert_tl
    else:
        sm_loader = DataLoader(cal_fit_ds, batch_size=4, shuffle=False)
        _, sm_cf = evaluate_causal_streaming_split(m_quant, sm_loader, device=device, mel_ext=mel_ext, use_bf16=False, return_raw=True)
        raw_cf = sm_cf.pop("_raw")
        sm_tl = []
        for idx_s in range(len(raw_cf["lp"])):
            gts = [
                (float(raw_cf["seg_starts_s"][idx_s, k]), float(raw_cf["seg_ends_s"][idx_s, k]), float(raw_cf["seg_sjits_s"][idx_s, k]), 0.5)
                for k in range(4) if float(raw_cf["seg_valid"][idx_s, k]) > 0.5
            ]
            sm_tl.append({
                "video_id": f"sm_{idx_s}",
                "up_mid": int(raw_cf["vid_ups"][idx_s]),
                "tier": int(raw_cf["vid_tiers"][idx_s]),
                "label": "CLEAN" if int(raw_cf["vid_tiers"][idx_s]) == TIER0_CLEAN_HN else "TIER1",
                "hn4_subkind": 0,
                "dur_s": float(raw_cf["lp"][idx_s].shape[0]),
                "gt_segs": gts,
                "lp": raw_cf["lp"][idx_s],
                "lc": raw_cf["lc"][idx_s],
                "ls": raw_cf["ls"][idx_s],
                "le": raw_cf["le"][idx_s],
                "dt_e": raw_cf["dt_e"][idx_s],
                "valid": raw_cf["m1"][idx_s] > 0.5,
            })
        dec_cfg, ev_cal_rep = fit_cutpoint_decoder_and_evt_on_cal_fit(sm_tl, model_is_bidir=True, num_workers=1)
        live_dec_cfg, live_ev_cal_rep = fit_cutpoint_decoder_and_evt_on_cal_fit(sm_tl, model_is_bidir=False, num_workers=1)
        cert_full_ev_met = evaluate_full_video_events(sm_tl, dec_cfg, thr=float(ev_cal_rep["thr_5fpr_ucb"]))

    print(
        f"  [wave2-event-evt] thr_5ucb={ev_cal_rep['thr_5fpr_ucb']} thr_2p5ucb={ev_cal_rep['thr_2p5fpr_ucb']} "
        f"cfg=(b={dec_cfg.b_emit}, open={dec_cfg.c_open}, close={dec_cfg.c_close}, gap={dec_cfg.gap_merge_s}, wc={dec_cfg.w_core}, as={dec_cfg.alpha_s}, ae={dec_cfg.alpha_e}) | "
        f"cal_cert_inline={cert_full_ev_met['event_f1_0p5'] if cert_full_ev_met else 'deferred_to_eval_v404'}",
        flush=True,
    )

    cert_met: Optional[Dict[str, Any]] = None
    cert_v1_met: Optional[Dict[str, Any]] = None
    if not skip_inline_cal_cert:
        cal_cert_loader = DataLoader(cal_cert_ds, batch_size=min(bs, max(1, len(cal_cert_ds))), shuffle=False, num_workers=min(6, eff_workers), pin_memory=(device.type == "cuda"))
        _, cert_met = evaluate_causal_streaming_split(
            m_quant, cal_cert_loader, device=device, mel_ext=mel_ext, use_bf16=False,
            fixed_thr_logit=cal_thr, start_alpha=cal_alpha, collect_cross_diag=True,
        )
        del cal_cert_loader
        if cal_cert_v1_ds is not None:
            cal_cert_v1_loader = DataLoader(cal_cert_v1_ds, batch_size=min(bs, max(1, len(cal_cert_v1_ds))), shuffle=False, num_workers=min(6, eff_workers), pin_memory=(device.type == "cuda"))
            _, cert_v1_met = evaluate_causal_streaming_split(
                m_quant, cal_cert_v1_loader, device=device, mel_ext=mel_ext, use_bf16=False,
                fixed_thr_logit=cal_thr, start_alpha=cal_alpha, collect_cross_diag=False,
            )
            del cal_cert_v1_loader
    del m_quant
    gc.collect()

    lean_ev_cal = {
        k: v for k, v in ev_cal_rep.items()
        if k in ("best_cfg", "best_cv_f1", "cv_iou_med", "cv_within_m1_p2", "thr_5fpr_ucb", "thr_2p5fpr_ucb", "thr_5fpr_nominal", "cp_5fpr_ucb", "cp_2p5fpr_ucb")
    }
    lean_live_ev_cal = (
        {
            k: v for k, v in live_ev_cal_rep.items()
            if k in ("best_cfg", "best_cv_f1", "cv_iou_med", "cv_within_m1_p2", "thr_5fpr_ucb", "thr_2p5fpr_ucb", "thr_5fpr_nominal", "cp_5fpr_ucb", "cp_2p5fpr_ucb")
        }
        if live_ev_cal_rep is not None
        else None
    )
    lean_cal = {k: v for k, v in cal_rep.items() if k != "cal_fit_metrics"}

    export_dir = work_dir / "release_pack1_omni_av"
    exp_rep = export_v400_av_plugin_bundle(
        model,
        out_dir=export_dir,
        manifest={
            "arm_name": arm_name,
            "soup_winner": soup_rep.get("winner"),
            "soup_best_score": soup_rep.get("best_score"),
            "calibration": lean_cal,
            "cutpoint_decoder_cfg": dec_cfg.to_dict(),
            "event_calibration": lean_ev_cal,
            "live_cutpoint_decoder_cfg": live_dec_cfg.to_dict() if live_dec_cfg is not None else None,
            "live_event_calibration": lean_live_ev_cal,
            "ptq_fit_sel": round(ptq_fit_sel, 6),
            "post_qat_fit_sel": round(post_qat_fit_sel, 6),
            "ptq_live_wf1": round(ptq_live_wf1, 6),
            "post_qat_live_wf1": round(post_qat_live_wf1, 6),
            "qat_adopted": qat_adopted,
            "prosody_stats": prosody_stats,
        },
        tensor_codec_overrides=chosen_ov,
        plan_name=chosen_plan,
        max_zip_mib=MAX_AV_PLUGIN_ZIP_MIB,
        verify_rehydrate=True,
    )
    assert exp_rep["all_ci_pass"], f"Pack-1 Export CI gate FAILED: {exp_rep}"

    summary = {
        "arm_name": arm_name,
        "temporal_loop_k": int(model.temporal.loop_k),
        "temporal_use_p1b_requery": bool(model.temporal.use_p1b_requery),
        "real_tar": use_real_tar,
        "plan_name": chosen_plan,
        "lardo_eval": lardo_eval,
        "soup_winner": soup_rep["winner"],
        "soup_report": soup_rep,
        "ptq_fit_sel": round(ptq_fit_sel, 6),
        "post_qat_fit_sel": round(post_qat_fit_sel, 6),
        "ptq_live_wf1": round(ptq_live_wf1, 6),
        "post_qat_live_wf1": round(post_qat_live_wf1, 6),
        "qat_adopted": qat_adopted,
        "n_skipped_dead_tier3": n_skipped_dead_tier3,
        "n_quarantined_tier2": n_quarantined_tier2,
        "intra_mask_stats": {"hit": intra_mask_hit, "total": intra_mask_tot},
        "train_slice_counts": slice_counts_audit,
        "calibration": lean_cal,
        "cutpoint_decoder_cfg": dec_cfg.to_dict(),
        "event_calibration": ev_cal_rep,
        "live_cutpoint_decoder_cfg": live_dec_cfg.to_dict() if live_dec_cfg is not None else None,
        "live_event_calibration": live_ev_cal_rep,
        "cal_cert_metrics": cert_met,
        "cal_cert_v1_metrics": cert_v1_met,
        "cal_cert_full_video": cert_full_ev_met,
        "l28_canaries": canary_log,
        "export_zip_mib": exp_rep["zip_mib"],
        "export_non_mgvz_zip_mib": exp_rep.get("non_mgvz_zip_mib"),
        "export_binding": exp_rep.get("binding"),
        "mgvz_zip_mib_est": rt_base_rep.get("mgvz_zip_mib", 0.0),
        "sec": round(time.perf_counter() - t0, 2),
    }
    (work_dir / "wave2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _mirror_to_milestone(export_dir)
    _mirror_to_milestone(work_dir / "wave2_summary.json")
    return summary


def main() -> None:
    if os.name != "nt":
        try:
            torch.multiprocessing.set_sharing_strategy("file_system")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="MeguvizCAC-Omni v4.0 2-Wave Sequential Training Pipeline")
    ap.add_argument("--stage", choices=["extract-teachers", "audit-mcn-leak", "wave1a-audio", "wave1b-vision", "wave2-e2e", "all"], required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--splits-json", type=Path, default=None)
    ap.add_argument("--musan-npy", type=Path, default=None)
    ap.add_argument("--wave1a-ckpt", type=Path, default=None)
    ap.add_argument("--wave1b-ckpt", type=Path, default=None)
    ap.add_argument("--mcn-purged-json", type=Path, default=None)
    ap.add_argument("--prior-mcn-json", type=Path, default=None)
    ap.add_argument("--prior-splits-json", type=Path, default=None)
    ap.add_argument("--eval-mcn-cache", type=Path, default=None)
    ap.add_argument("--milestone-dir", type=Path, default=None)
    ap.add_argument("--resume-from-soup", type=Path, default=None)
    ap.add_argument("--v404-mode", action="store_true")
    ap.add_argument("--arm-name", type=str, default="v404")
    ap.add_argument("--loop-k", type=int, default=1)
    ap.add_argument("--use-p1b", action="store_true")
    ap.add_argument("--warmstart-ckpt", type=Path, default=None)
    ap.add_argument("--v403-teacher-ckpt", type=Path, default=None)
    ap.add_argument("--resume-from-ckpt", type=Path, default=None)
    ap.add_argument("--a0-diag-only", action="store_true")
    ap.add_argument("--a0-old-cfg-json", type=Path, default=None)
    ap.add_argument("--skip-inline-cal-cert", action="store_true")
    ap.add_argument("--save-timelines-dir", type=Path, default=None)
    ap.add_argument("--kill-switch-ref-json", type=Path, default=None)
    ap.add_argument("--qwen3-asr-dir", type=str, default=V400_TEACHER_SPEC["audio_semantic"]["repo_id"])
    ap.add_argument("--firered-vad-dir", type=Path, default=None)
    ap.add_argument("--siglip2-dir", type=str, default=V400_TEACHER_SPEC["vision_dense"]["repo_id"])
    ap.add_argument("--plan-name", type=str, default="auto")
    ap.add_argument("--max-hours", type=float, default=400.0)
    ap.add_argument("--win-sec", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=(0 if os.name == "nt" else min(8, os.cpu_count() or 4)))
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--qat-steps", type=int, default=None)
    ap.add_argument("--auto-clean-cache", action="store_true")
    ap.add_argument("--mock-teachers", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.stage == "extract-teachers":
        rep = stage_extract_teachers(
            args.work_dir, args.shards_dir, args.splits_json, device=device,
            qwen3_asr_dir=args.qwen3_asr_dir, firered_vad_dir=args.firered_vad_dir,
            max_hours=args.max_hours, smoke_test=args.smoke_test, mock_teachers=args.mock_teachers,
        )
        print(f"[extract-teachers] DONE: {json.dumps(rep)}")
    elif args.stage == "audit-mcn-leak":
        assert args.shards_dir is not None and args.splits_json is not None
        rep = stage_audit_mcn_leak(
            args.work_dir, args.shards_dir, args.splits_json, device=device,
            qwen3_asr_dir=args.qwen3_asr_dir, mock_teachers=args.mock_teachers,
            prior_mcn_json=args.prior_mcn_json,
            prior_splits_json=args.prior_splits_json,
            eval_cache_json=args.eval_mcn_cache,
        )
        print(f"[audit-mcn-leak] DONE: {json.dumps(rep, ensure_ascii=False)}")
    elif args.stage == "wave1a-audio":
        _, rep = stage_wave1a_audio(
            args.work_dir, device=device, shards_dir=args.shards_dir, musan_npy=args.musan_npy,
            max_steps=args.max_steps, batch_size=args.batch_size, num_workers=args.num_workers,
            smoke_test=args.smoke_test, auto_clean_cache=args.auto_clean_cache,
        )
        print(f"[wave1a-audio] DONE: {json.dumps(rep)}")
    elif args.stage == "wave1b-vision":
        _, rep = stage_wave1b_vision(
            args.work_dir, device=device, shards_dir=args.shards_dir, splits_json=args.splits_json,
            siglip2_dir=args.siglip2_dir, max_steps=args.max_steps, batch_size=args.batch_size,
            num_workers=args.num_workers, smoke_test=args.smoke_test, mock_teachers=args.mock_teachers,
        )
        print(f"[wave1b-vision] DONE: {json.dumps(rep)}")
    elif args.stage == "wave2-e2e":
        w1a = args.wave1a_ckpt if args.wave1a_ckpt is not None else (args.work_dir / "wave1a_audio.pt")
        w1b = args.wave1b_ckpt if args.wave1b_ckpt is not None else (args.work_dir / "wave1b_vision_bn_folded.pt")
        rep = stage_wave2_e2e(
            args.work_dir, device=device, wave1a_ckpt=w1a, wave1b_ckpt=w1b,
            shards_dir=args.shards_dir, splits_json=args.splits_json, musan_npy=args.musan_npy,
            mcn_purged_json=args.mcn_purged_json, resume_from_soup=args.resume_from_soup,
            plan_name=args.plan_name, max_main_steps=args.max_steps,
            max_qat_steps=(args.qat_steps if args.qat_steps is not None else (args.max_steps if args.max_steps is not None and args.max_steps <= 20 else None)),
            batch_size=args.batch_size, win_sec=args.win_sec, num_workers=args.num_workers,
            smoke_test=args.smoke_test, milestone_dir=args.milestone_dir,
            v404_mode=args.v404_mode, arm_name=args.arm_name,
            loop_k=args.loop_k, use_p1b_requery=args.use_p1b,
            warmstart_ckpt=args.warmstart_ckpt, v403_teacher_ckpt=args.v403_teacher_ckpt,
            resume_from_ckpt=args.resume_from_ckpt, a0_diag_only=args.a0_diag_only,
            a0_old_cfg_json=args.a0_old_cfg_json, skip_inline_cal_cert=args.skip_inline_cal_cert,
            save_timelines_dir=args.save_timelines_dir, kill_switch_ref_json=args.kill_switch_ref_json,
        )
        print(f"[wave2-e2e] DONE: {json.dumps(rep)}")
    else:
        # Strict anti-leakage order: Stage-2 MCN Audit runs BEFORE teacher extraction / Wave 1a / Wave 1b / Wave 2!
        mcn_rep = (
            stage_audit_mcn_leak(
                args.work_dir, args.shards_dir, args.splits_json, device=device,
                qwen3_asr_dir=args.qwen3_asr_dir, mock_teachers=args.mock_teachers,
            )
            if (args.shards_dir is not None and args.splits_json is not None and args.splits_json.is_file())
            else {"skipped": True}
        )
        ext_rep = stage_extract_teachers(
            args.work_dir, args.shards_dir, args.splits_json, device=device,
            qwen3_asr_dir=args.qwen3_asr_dir, firered_vad_dir=args.firered_vad_dir,
            max_hours=args.max_hours, smoke_test=args.smoke_test, mock_teachers=args.mock_teachers,
        )
        w1a_p, w1a_rep = stage_wave1a_audio(
            args.work_dir, device=device, shards_dir=args.shards_dir, musan_npy=args.musan_npy,
            max_steps=args.max_steps, batch_size=args.batch_size, num_workers=args.num_workers,
            smoke_test=args.smoke_test, auto_clean_cache=True,
        )
        w1b_p, w1b_rep = stage_wave1b_vision(
            args.work_dir, device=device, shards_dir=args.shards_dir, splits_json=args.splits_json,
            siglip2_dir=args.siglip2_dir, max_steps=args.max_steps, batch_size=args.batch_size,
            num_workers=args.num_workers, smoke_test=args.smoke_test, mock_teachers=args.mock_teachers,
        )
        w2_rep = stage_wave2_e2e(
            args.work_dir, device=device, wave1a_ckpt=w1a_p, wave1b_ckpt=w1b_p,
            shards_dir=args.shards_dir, splits_json=args.splits_json, musan_npy=args.musan_npy,
            plan_name=args.plan_name, max_main_steps=args.max_steps,
            max_qat_steps=(args.qat_steps if args.qat_steps is not None else (args.max_steps if args.max_steps is not None and args.max_steps <= 20 else None)),
            batch_size=args.batch_size, win_sec=args.win_sec, num_workers=args.num_workers,
            smoke_test=args.smoke_test,
        )
        print(json.dumps({"mcn_audit": mcn_rep, "extract": ext_rep, "wave1a": w1a_rep, "wave1b": w1b_rep, "wave2": w2_rep}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
