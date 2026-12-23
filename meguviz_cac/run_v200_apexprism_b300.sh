#!/usr/bin/env bash
# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

# MeguvizCAC v2.0-ApexPrism (NVIDIA B300 288GB Blackwell Ultra) Zero-Idle Turbo 6-Stage Pipeline
# Plan B: 16T 340B+ -> 35B-A3B + 8B Full-FT -> 1.8B DeltaNet -> 568M Bidir -> 102M+140M -> Parallel 5MB Nano & 9.5MB Pro12
#
# B300 Maximum-Efficiency Engineering:
#   1. Overlapped Background HF Prefetching (`hf_transfer` saturates 10Gbps NIC while GPU trains previous stage!)
#   2. Blackwell CuDNN SDPA + TF32 + BF16 Reduced-Precision Reduction + Zero `grad_ckpt` up to 36B MoE / 8B Full-FT
#   3. Triton `flash-linear-attention` (fla) + `causal-conv1d` acceleration for Qwen3.5 DeltaNet (3x-5x faster!)
#   4. 4-Worker Pinned-Memory Async CPU Prefetch + `torch.compile(dynamic=True)` on standard encoders
#   5. Auto-Build Rust `_meguviz_rs` v4 + Parallel Dual-Process Stage 5B (Nano) & 5C (Pro12) on B300
#   6. Automatic Post-Stage HF Cache Pruning (`PRUNE_HF_CACHE=1`) -> peak disk ~220 GB!
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORK_DIR="${WORK_DIR:-/workspace/v200_apexprism}"
DATA_DIR="${DATA_DIR:-${WORK_DIR}/inputs}"
HF_CACHE="${HF_CACHE:-/workspace/hf_cache}"

# --- Required Minimum Inputs (~110 MB from Drive + optional 18 MB 14T .npz + neighbor new data!) ---
BASE_POOL="${BASE_POOL:-${DATA_DIR}/v182_superteacher_14t_mined_pool.jsonl.gz}"
CAL_VIDGUARD="${CAL_VIDGUARD:-${DATA_DIR}/v180_cal_vidguard_40k.jsonl.gz}"
CHARLM_CACHE="${CHARLM_CACHE:-${DATA_DIR}/shared_oof_charlm_v161.pkl}"
OLD_14T_NPZ_DIR="${OLD_14T_NPZ_DIR:-${DATA_DIR}/old_14t_npz}"
NEW_LABELED_DIR="${NEW_LABELED_DIR:-${DATA_DIR}/new_labeled}"
OVERRIDE_VERDICTS_DIR="${OVERRIDE_VERDICTS_DIR:-${DATA_DIR}/override_verdicts}"
NEW_UNLABELED_DIR="${NEW_UNLABELED_DIR:-${DATA_DIR}/new_unlabeled}"

SIBLING_DIR="${SIBLING_DIR:-${DATA_DIR}/sibling_data}"
GOLD_V2_DIR="${GOLD_V2_DIR:-${DATA_DIR}/gold_v2}"
WAVE3_DIR="${WAVE3_DIR:-${DATA_DIR}/wave3}"
V11_DATA_DIR="${V11_DATA_DIR:-${DATA_DIR}/v11_data}"
V07_TOK="${V07_TOK:-${REPO_DIR}/models/bili_picky_bpe_12k.json}"

# --- Feature & Performance Toggles ---
RUN_STAGE0_NEW_MOES="${RUN_STAGE0_NEW_MOES:-1}"             # 1: Train 18T 447B+ (Hunyuan-80B + Qwen3.5-35B + Qwen3-Next-80B + Qwen3.8-27B)
RUN_STAGE0_QWEN3_NEXT_80B="${RUN_STAGE0_QWEN3_NEXT_80B:-1}" # 1: Stage 0C Qwen/Qwen3-Next-80B-A3B-Instruct (80B/3B-act)
RUN_STAGE0_QWEN38_27B="${RUN_STAGE0_QWEN38_27B:-1}"         # 1: Stage 0D Qwen/Qwen3.8-27B (27B Dense -> 18-Teacher Array!)
RUN_STAGE1_MOE35B="${RUN_STAGE1_MOE35B:-1}"                 # 1: Stage 1A Qwen3.5-35B-A3B hybrid_moe Ultra-Server
RUN_STAGE4_MMBERT="${RUN_STAGE4_MMBERT:-1}"       # 1: Stage 4B mmBERT-small 140M multilingual light bridge
BUILD_PRO_RTD12="${BUILD_PRO_RTD12:-1}"           # 1: Build v2.0.0-Pro-RTD12 (<= 9.50 MiB) in PARALLEL with Nano!
PRUNE_HF_CACHE="${PRUNE_HF_CACHE:-1}"             # 1: Free 161GB/72GB/16GB HF caches right after each giant stage!
ASYNC_PREFETCH_HF="${ASYNC_PREFETCH_HF:-1}"       # 1: Download Stage k+1 weights in background while GPU trains Stage k!
ENABLE_COMPILE="${ENABLE_COMPILE:-1}"             # 1: Enable torch.compile(dynamic=True) on standard encoders + Stage 5
PARALLEL_STAGE5="${PARALLEL_STAGE5:-1}"           # 1: Run Nano + Pro12 simultaneously on B300 (2x Stage-5 speedup!)
PY="${PY:-python3}"

export HF_HOME="${HF_CACHE}"
export HF_HUB_CACHE="${HF_CACHE}/hub"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p "${WORK_DIR}" "${HF_CACHE}"
cd "${REPO_DIR}"

# ------------------------------------------------------------------------------
# 0. Fast Dependency Bootstrap (transformers>=5.22, hf_transfer, fla DeltaNet, Rust v4)
# ------------------------------------------------------------------------------
if ! "${PY}" -c "
import onnx, onnxruntime, onnxscript, tokenizers, scipy, sklearn, transformers
v = tuple(int(x) for x in transformers.__version__.split('.')[:2])
assert v >= (5, 22), f'Need transformers >= 5.22, got {transformers.__version__}'
" >/dev/null 2>&1; then
  echo "[v2.0-B300-Boot] Installing/upgrading transformers>=5.22, hf_transfer, onnx, onnxruntime, tokenizers..."
  pip install -q -U "transformers>=5.22.0" hf_transfer accelerate safetensors onnx onnxruntime onnxscript tokenizers scipy scikit-learn
fi

# Optional Triton Gated-DeltaNet (`INSTALL_FLA=1` only on Hopper/Triton>=3.5; disabled by default on B300 sm_103a where fla 0.4.2 NaNs and fla 0.6.0 requires Triton>=3.5!)
INSTALL_FLA="${INSTALL_FLA:-0}"
if [[ "${INSTALL_FLA}" == "1" ]] && ! "${PY}" -c "import fla" >/dev/null 2>&1; then
  echo "[v2.0-B300-Boot] Installing flash-linear-attention..."
  pip install -q --no-build-isolation flash-linear-attention >/dev/null 2>&1 || pip install -q flash-linear-attention >/dev/null 2>&1 || true
fi
if ! "${PY}" -c "import causal_conv1d" >/dev/null 2>&1; then
  pip install -q --only-binary=:all: causal-conv1d >/dev/null 2>&1 || true
fi

# Best-effort Rust `_meguviz_rs` v4 build (5x faster Stage 5 CPU feature extraction!)
if ! "${PY}" -c "import _meguviz_rs; assert hasattr(_meguviz_rs, 'extract_v170_uisr_and_surf_batch_rs')" >/dev/null 2>&1; then
  if [[ -d "${REPO_DIR}/meguviz_native" ]] && command -v cargo >/dev/null 2>&1; then
    echo "[v2.0-B300-Boot] Building Rust _meguviz_rs v4 native frontend..."
    pip install -q maturin >/dev/null 2>&1 || true
    (cd "${REPO_DIR}/meguviz_native" && maturin build --release --interpreter "${PY}" -o "${WORK_DIR}/wheels" >/dev/null 2>&1 && pip install -q --force-reinstall "${WORK_DIR}"/wheels/*.whl) || true
  fi
fi

# Async HF Prefetch & Cache Prune Helpers (Overlap NIC 10Gbps downloads with B300 Tensor-Core compute!)
PREFETCH_PIDS=()
_prefetch_hf_bg() {
  if [[ "${ASYNC_PREFETCH_HF}" != "1" ]]; then
    return
  fi
  local repos=("$@")
  (
    "${PY}" - "${repos[@]}" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
for repo in sys.argv[1:]:
    try:
        snapshot_download(repo_id=repo, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*"])
        print(f"[v2.0-Prefetch DONE] {repo}", flush=True)
    except Exception as e:
        print(f"[v2.0-Prefetch WARN] {repo}: {e}", flush=True)
PYEOF
  ) > "${WORK_DIR}/prefetch_$(date +%s).log" 2>&1 &
  PREFETCH_PIDS+=("$!")
  echo "[v2.0-Prefetch] Launched background HF prefetch PID=$! for: ${repos[*]}"
}

_wait_all_prefetch() {
  if [[ ${#PREFETCH_PIDS[@]} -gt 0 ]]; then
    for pid in "${PREFETCH_PIDS[@]}"; do
      wait "${pid}" 2>/dev/null || true
    done
    PREFETCH_PIDS=()
  fi
}

_prune_hf_repo() {
  local repo_dir_name="$1"
  if [[ "${PRUNE_HF_CACHE}" == "1" ]]; then
    if [[ -d "${HF_HUB_CACHE}/${repo_dir_name}" ]]; then
      echo "[v2.0-DiskGuard] Pruning finished HF cache ${repo_dir_name} + orphaned hub/blobs..."
      rm -rf "${HF_HUB_CACHE}/${repo_dir_name}"
    fi
    # Modern huggingface_hub/xet stores shards in shared hub/blobs/<2hex>/ referenced by symlinks;
    # garbage-collect any unreferenced blobs by (st_dev, st_ino) so deleting models--* actually frees disk!
    "${PY}" - "${HF_HUB_CACHE}" <<'PYEOF' || true
import sys
from pathlib import Path
hub = Path(sys.argv[1])
blobs = hub / "blobs"
if blobs.is_dir():
    active_inodes = set()
    for repo in hub.glob("models--*"):
        for p in repo.rglob("*"):
            try:
                if p.is_symlink() or p.is_file():
                    st = p.stat()
                    active_inodes.add((st.st_dev, st.st_ino))
            except Exception:
                pass
    freed_b = freed_n = 0
    for b in blobs.rglob("*"):
        if not b.is_file():
            continue
        try:
            st = b.stat()
            if (st.st_dev, st.st_ino) not in active_inodes:
                b.unlink()
                freed_b += st.st_size
                freed_n += 1
        except Exception:
            pass
    if freed_n > 0:
        print(f"[v2.0-DiskGuard] Reclaimed {freed_n} orphaned blobs ({freed_b/1e9:.2f} GB)", flush=True)
PYEOF
  fi
}

trap '_wait_all_prefetch' EXIT

echo "================================================================================"
echo "[v2.0-ApexPrism B300 TURBO] Hardware & Kernel Preflight"
echo "================================================================================"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h "${WORK_DIR}" "${HF_CACHE}" | uniq
"${PY}" -c "
import importlib.util, torch, transformers, onnxruntime
p = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| BF16:', torch.cuda.is_bf16_supported() if p else False)
if p:
    print(f'GPU: {p.name} | VRAM: {p.total_memory/1e9:.1f} GB | CC: sm_{p.major}{p.minor}')
print('Transformers:', transformers.__version__, '| ORT:', onnxruntime.__version__)
print('Accelerators -> fla(DeltaNet):', bool(importlib.util.find_spec('fla')), '| causal_conv1d:', bool(importlib.util.find_spec('causal_conv1d')), '| hf_transfer:', bool(importlib.util.find_spec('hf_transfer')), '| _meguviz_rs:', bool(importlib.util.find_spec('_meguviz_rs')))
"

for req_f in "${BASE_POOL}" "${CAL_VIDGUARD}"; do
  if [[ ! -f "${req_f}" ]]; then
    echo "ERROR: Missing required input file: ${req_f}" >&2
    exit 1
  fi
done

COMPILE_ARGS=()
if [[ "${ENABLE_COMPILE}" == "1" ]]; then
  COMPILE_ARGS=(--compile)
fi

# ------------------------------------------------------------------------------
# Stage -1: Zero-Leakage New-Data Refinery (merges existing 14T pool + neighbor new data)
# ------------------------------------------------------------------------------
echo "================================================================================"
echo "[Stage -1] Zero-Leakage New-Data Ingestion & Refinery"
echo "================================================================================"
S_NEG1="${WORK_DIR}/stage_neg1"
INGEST_ARGS=(
  --base-pool "${BASE_POOL}"
  --cal-vidguard "${CAL_VIDGUARD}"
  --out-dir "${S_NEG1}"
)
if [[ -d "${NEW_LABELED_DIR}" ]] && [[ -n "$(ls -A "${NEW_LABELED_DIR}" 2>/dev/null || true)" ]]; then
  INGEST_ARGS+=(--new-labeled "${NEW_LABELED_DIR}")
fi
if [[ -d "${OVERRIDE_VERDICTS_DIR}" ]] && [[ -n "$(ls -A "${OVERRIDE_VERDICTS_DIR}" 2>/dev/null || true)" ]]; then
  INGEST_ARGS+=(--override-verdicts "${OVERRIDE_VERDICTS_DIR}")
fi
if [[ -d "${NEW_UNLABELED_DIR}" ]] && [[ -n "$(ls -A "${NEW_UNLABELED_DIR}" 2>/dev/null || true)" ]]; then
  INGEST_ARGS+=(--new-unlabeled "${NEW_UNLABELED_DIR}")
fi
if [[ ! -f "${S_NEG1}/v200_master_pool.jsonl.gz" ]]; then
  "${PY}" -m meguviz_cac.ingest_v200_newdata "${INGEST_ARGS[@]}"
else
  echo "[Stage -1 RESUME HIT] Using existing ${S_NEG1}/v200_master_pool.jsonl.gz"
fi
MASTER_POOL="${S_NEG1}/v200_master_pool.jsonl.gz"
UNLAB_POOL="${S_NEG1}/v200_unlabeled_candidates.jsonl.gz"

# ------------------------------------------------------------------------------
# Stage 0: 16-Teacher Super-Array (~340B+) + 4-Regime Video-Grouped OOF Fusion
# ------------------------------------------------------------------------------
echo "================================================================================"
echo "[Stage 0] B300 Frontier MoE Super-Teachers + 4-Regime 16T OOF Fusion"
echo "================================================================================"
S0_DIR="${WORK_DIR}/stage0"
S0_CKPT="${S0_DIR}/ckpts"
mkdir -p "${S0_CKPT}"

if [[ "${RUN_STAGE0_NEW_MOES}" == "1" ]]; then
  # Stage 0A: Hunyuan-A13B (80.4B/13B-act). While it runs, prefetch Qwen3.5-35B-A3B (72GB) in background!
  if [[ ! -f "${S0_CKPT}/v180_scores_hunyuan_a13b_moe.npz" ]]; then
    _prefetch_hf_bg "Qwen/Qwen3.5-35B-A3B"
  fi
  "${PY}" -m meguviz_cac.train_v180_superteacher \
    --master-train-pool "${MASTER_POOL}" \
    --cal-vidguard "${CAL_VIDGUARD}" \
    --out-dir "${S0_DIR}" \
    --ckpt-dir "${S0_CKPT}" \
    --teachers "hunyuan_a13b_moe" \
    --epochs 1 --epoch-size 96000 --max-len 384 --head-len 256 \
    --resume --skip-export-pool
  # Immediately free 161 GB Hunyuan-80B cache BEFORE downloading Qwen3-Next-80B!
  _prune_hf_repo "models--tencent--Hunyuan-A13B-Instruct"

  # Stage 0B: Qwen3.5-35B-A3B (already prefetched -> 0s wait!).
  # While Qwen3.5-35B trains, prefetch Qwen3-Next-80B-A3B (160GB) in background (72+160=232GB <= 350GB)!
  _wait_all_prefetch
  if [[ "${RUN_STAGE0_QWEN3_NEXT_80B}" == "1" && ! -f "${S0_CKPT}/v180_scores_qwen3_next_80b_a3b.npz" ]]; then
    _prefetch_hf_bg "Qwen/Qwen3-Next-80B-A3B-Instruct"
  else
    _prefetch_hf_bg "Qwen/Qwen3-Embedding-8B" "Qwen/Qwen3.5-2B"
  fi
  "${PY}" -m meguviz_cac.train_v180_superteacher \
    --master-train-pool "${MASTER_POOL}" \
    --cal-vidguard "${CAL_VIDGUARD}" \
    --out-dir "${S0_DIR}" \
    --ckpt-dir "${S0_CKPT}" \
    --teachers "qwen35_35b_a3b" \
    --epochs 1 --epoch-size 96000 --max-len 384 --head-len 256 \
    --resume --skip-export-pool
  if [[ "${RUN_STAGE1_MOE35B}" != "1" ]]; then
    _prune_hf_repo "models--Qwen--Qwen3.5-35B-A3B"
  fi

  # Stage 0C: Qwen3-Next-80B-A3B-Instruct (Dual-80B Supreme Super-Teacher Array with Hunyuan-80B!)
  if [[ "${RUN_STAGE0_QWEN3_NEXT_80B}" == "1" ]]; then
    _wait_all_prefetch
    "${PY}" -m meguviz_cac.train_v180_superteacher \
      --master-train-pool "${MASTER_POOL}" \
      --cal-vidguard "${CAL_VIDGUARD}" \
      --out-dir "${S0_DIR}" \
      --ckpt-dir "${S0_CKPT}" \
      --teachers "qwen3_next_80b_a3b" \
      --epochs 1 --epoch-size 96000 --max-len 384 --head-len 256 \
      --resume --skip-export-pool
    # Immediately free 160 GB Qwen3-Next-80B cache + orphaned blobs BEFORE pulling Qwen3.8-27B!
    _prune_hf_repo "models--Qwen--Qwen3-Next-80B-A3B-Instruct"
  fi

  # Stage 0D: Qwen3.8-27B Dense (18-Teacher ~447B+ Supreme Array: Dual-80B + 35B + 27B + 14T!)
  if [[ "${RUN_STAGE0_QWEN38_27B}" == "1" ]]; then
    _prefetch_hf_bg "Qwen/Qwen3-Embedding-8B" "Qwen/Qwen3.5-2B"
    "${PY}" -m meguviz_cac.train_v180_superteacher \
      --master-train-pool "${MASTER_POOL}" \
      --cal-vidguard "${CAL_VIDGUARD}" \
      --out-dir "${S0_DIR}" \
      --ckpt-dir "${S0_CKPT}" \
      --teachers "qwen38_27b" \
      --epochs 1 --epoch-size 96000 --max-len 384 --head-len 256 \
      --resume --skip-export-pool
    _prune_hf_repo "models--Qwen--Qwen3.8-27B"
  else
    _prefetch_hf_bg "Qwen/Qwen3-Embedding-8B" "Qwen/Qwen3.5-2B"
  fi
fi

CKPT_DIRS_ARGS=(--ckpt-dirs "${S0_CKPT}")
if [[ -d "${OLD_14T_NPZ_DIR}" ]]; then
  CKPT_DIRS_ARGS+=("${OLD_14T_NPZ_DIR}")
fi

if [[ ! -f "${S0_DIR}/v200_stage0_16t_pool.jsonl.gz" ]]; then
  "${PY}" -m meguviz_cac.build_v200_regime_16t_pool \
    --master-pool "${MASTER_POOL}" \
    --cal-vidguard "${CAL_VIDGUARD}" \
    "${CKPT_DIRS_ARGS[@]}" \
    --out-dir "${S0_DIR}"
else
  echo "[Stage 0 RESUME HIT] Using existing ${S0_DIR}/v200_stage0_16t_pool.jsonl.gz"
fi
S0_POOL="${S0_DIR}/v200_stage0_16t_pool.jsonl.gz"
S0_ZMAT="${S0_DIR}/v200_stage0_z_matrix.npz"

# ------------------------------------------------------------------------------
# Stage 1: MeguvizCAC-Ultra Dual-Nucleus Flagships (35B-A3B MoE + 8B Full-FT)
# ------------------------------------------------------------------------------
echo "================================================================================"
echo "[Stage 1] MeguvizCAC-Ultra Flagships (35B-A3B MoE + 7.57B Full-FT)"
echo "================================================================================"
S1_DIR="${WORK_DIR}/stage1_ultra"
S1_ANCHORS=()
S1B_IN_POOL="${S0_POOL}"
S1B_IN_EMB_ARGS=()

if [[ "${RUN_STAGE1_MOE35B}" == "1" ]]; then
  # Use gradient checkpointing for pure-PyTorch DeltaNet on B300 (keeps VRAM ~100GB instead of >280GB!)
  "${PY}" -m meguviz_cac.train_v200_prism_stage \
    --stage-name "stage1a_ultra_35b_a3b" \
    --backbone "qwen35_35b_a3b" \
    --ft-mode "hybrid_moe" --lora-r 128 --grad-ckpt --prefetch-workers 4 \
    --in-pool "${S0_POOL}" \
    --cal-vidguard "${CAL_VIDGUARD}" \
    --stage0-z-matrix "${S0_ZMAT}" \
    --out-dir "${S1_DIR}" \
    --epochs 1 --epoch-size 0 --max-len 384 --head-len 256 \
    --min-anchor-w 0.50 --max-stage-beta 0.50 --resume
  S1_ANCHORS+=("${S1_DIR}/stage1a_ultra_35b_a3b_scores.npz")
  S1B_IN_POOL="${S1_DIR}/stage1a_ultra_35b_a3b_pool.jsonl.gz"
  S1B_IN_EMB_ARGS=(--in-emb64-npy "${S1_DIR}/stage1a_ultra_35b_a3b_emb64.npy")
  _prune_hf_repo "models--Qwen--Qwen3.5-35B-A3B"
fi

# Wait for 8B/2B prefetch, then prefetch ALL lightweight bridges & ELECTRA-Small while 8B Full-FT runs!
_wait_all_prefetch
_prefetch_hf_bg "BAAI/bge-m3" "hfl/chinese-electra-180g-base-discriminator" "jhu-clsp/mmBERT-small" "hfl/chinese-electra-180g-small-discriminator"

S1B_MINE_ARGS=()
if [[ -f "${UNLAB_POOL}" ]]; then
  S1B_MINE_ARGS=(--mine-unlabeled-pool "${UNLAB_POOL}" --max-mined-easy-humans 100000)
fi
S1B_ANC_ARGS=()
if [[ ${#S1_ANCHORS[@]} -gt 0 ]]; then
  S1B_ANC_ARGS=(--anchor-scores-npz "${S1_ANCHORS[@]}")
fi

# 7.59B Full-FT needs gradient checkpointing on single B300 268 GiB (without it, 36L x 24k tok activations hit 266 GiB OOM!)
"${PY}" -m meguviz_cac.train_v200_prism_stage \
  --stage-name "stage1b_ultra_qwen3_emb_8b" \
  --backbone "qwen3_embedding_8b" \
  --ft-mode "full" --backbone-lr 1.6e-5 --head-lr 2.0e-4 --llrd 0.92 --grad-ckpt \
  --prefetch-workers 4 \
  --in-pool "${S1B_IN_POOL}" \
  --cal-vidguard "${CAL_VIDGUARD}" \
  --stage0-z-matrix "${S0_ZMAT}" \
  "${S1B_IN_EMB_ARGS[@]}" \
  "${S1B_ANC_ARGS[@]}" \
  "${S1B_MINE_ARGS[@]}" \
  --out-dir "${S1_DIR}" \
  --epochs 1 --epoch-size 0 --max-len 384 --head-len 256 \
  --min-anchor-w 0.45 --max-stage-beta 0.55 --resume

S1_POOL="${S1_DIR}/stage1b_ultra_qwen3_emb_8b_pool.jsonl.gz"
S1_EMB="${S1_DIR}/stage1b_ultra_qwen3_emb_8b_emb64.npy"
S1_ANCHORS+=("${S1_DIR}/stage1b_ultra_qwen3_emb_8b_scores.npz")
_prune_hf_repo "models--Qwen--Qwen3-Embedding-8B"

# ------------------------------------------------------------------------------
# Stage 2: Bridge-L (~1.80B Full-FT Hybrid DeltaNet: Qwen/Qwen3.5-2B)
# ------------------------------------------------------------------------------
echo "================================================================================"
echo "[Stage 2] Bridge-L (1.80B Full-FT Qwen3.5-2B, 4.2x Smoothing Hop)"
echo "================================================================================"
S2_DIR="${WORK_DIR}/stage2_bridge_2b"
"${PY}" -m meguviz_cac.train_v200_prism_stage \
  --stage-name "stage2_bridge_qwen35_2b" \
  --backbone "qwen35_2b" \
  --ft-mode "full" --backbone-lr 2.2e-5 --head-lr 2.5e-4 --llrd 0.92 --grad-ckpt --prefetch-workers 4 \
  --in-pool "${S1_POOL}" \
  --cal-vidguard "${CAL_VIDGUARD}" \
  --stage0-z-matrix "${S0_ZMAT}" \
  --in-emb64-npy "${S1_EMB}" \
  --anchor-scores-npz "${S1_ANCHORS[@]}" \
  --out-dir "${S2_DIR}" \
  --epochs 1 --epoch-size 0 --max-len 384 --head-len 256 \
  --min-anchor-w 0.55 --min-stage-beta 0.12 --max-stage-beta 0.35 --resume

S2_POOL="${S2_DIR}/stage2_bridge_qwen35_2b_pool.jsonl.gz"
S2_EMB="${S2_DIR}/stage2_bridge_qwen35_2b_emb64.npy"
S2_SC="${S2_DIR}/stage2_bridge_qwen35_2b_scores.npz"
_prune_hf_repo "models--Qwen--Qwen3.5-2B"

# ------------------------------------------------------------------------------
# Stage 3: Bridge-M (568M Full-FT True Bidirectional Multilingual: BAAI/bge-m3)
# ------------------------------------------------------------------------------
echo "================================================================================"
echo "[Stage 3] Bridge-M (568M Full-FT BAAI/bge-m3 True Bidirectional Paradigm Translator)"
echo "================================================================================"
_wait_all_prefetch
S3_DIR="${WORK_DIR}/stage3_bridge_bge_m3"
"${PY}" -m meguviz_cac.train_v200_prism_stage \
  --stage-name "stage3_bridge_bge_m3" \
  --backbone "bge_m3" \
  --ft-mode "full" --backbone-lr 2.2e-5 --head-lr 2.5e-4 --llrd 0.90 --no-grad-ckpt \
  --prefetch-workers 4 "${COMPILE_ARGS[@]}" \
  --in-pool "${S2_POOL}" \
  --cal-vidguard "${CAL_VIDGUARD}" \
  --stage0-z-matrix "${S0_ZMAT}" \
  --in-emb64-npy "${S2_EMB}" \
  --anchor-scores-npz "${S1_ANCHORS[@]}" "${S2_SC}" \
  --out-dir "${S3_DIR}" \
  --epochs 1 --epoch-size 0 --max-len 384 --head-len 256 \
  --min-anchor-w 0.55 --min-stage-beta 0.15 --max-stage-beta 0.30 --resume

S3_POOL="${S3_DIR}/stage3_bridge_bge_m3_pool.jsonl.gz"
S3_EMB="${S3_DIR}/stage3_bridge_bge_m3_emb64.npy"
S3_SC="${S3_DIR}/stage3_bridge_bge_m3_scores.npz"

# ------------------------------------------------------------------------------
# Stage 4: Bridge-S Dual Homologous Light Bridges (102M ELECTRA-Base + 140M mmBERT-small)
# ------------------------------------------------------------------------------
echo "================================================================================"
echo "[Stage 4] Bridge-S Dual Homologous Light Bridges (102M ELECTRA + 140M mmBERT-small)"
echo "================================================================================"
S4_DIR="${WORK_DIR}/stage4_bridge_light"
"${PY}" -m meguviz_cac.train_v200_prism_stage \
  --stage-name "stage4a_bridge_electra_102m" \
  --backbone "electra_base" \
  --ft-mode "full" --backbone-lr 3.5e-5 --head-lr 2.5e-4 --llrd 0.90 --no-grad-ckpt \
  --prefetch-workers 4 "${COMPILE_ARGS[@]}" \
  --in-pool "${S3_POOL}" \
  --cal-vidguard "${CAL_VIDGUARD}" \
  --stage0-z-matrix "${S0_ZMAT}" \
  --in-emb64-npy "${S3_EMB}" \
  --anchor-scores-npz "${S1_ANCHORS[@]}" "${S3_SC}" \
  --out-dir "${S4_DIR}" \
  --epochs 2 --epoch-size 0 --max-len 384 --head-len 256 \
  --min-anchor-w 0.55 --min-stage-beta 0.15 --max-stage-beta 0.30 --resume

FINAL_DISTILL_POOL="${S4_DIR}/stage4a_bridge_electra_102m_pool.jsonl.gz"
FINAL_EMB64="${S4_DIR}/stage4a_bridge_electra_102m_emb64.npy"

if [[ "${RUN_STAGE4_MMBERT}" == "1" ]]; then
  "${PY}" -m meguviz_cac.train_v200_prism_stage \
    --stage-name "stage4b_bridge_mmbert_140m" \
    --backbone "mmbert_small" \
    --ft-mode "full" --backbone-lr 4.0e-5 --head-lr 2.5e-4 --llrd 0.92 --no-grad-ckpt \
    --prefetch-workers 4 "${COMPILE_ARGS[@]}" \
    --in-pool "${FINAL_DISTILL_POOL}" \
    --cal-vidguard "${CAL_VIDGUARD}" \
    --stage0-z-matrix "${S0_ZMAT}" \
    --in-emb64-npy "${S3_EMB}" \
    --merge-sibling-emb64-npy "${S4_DIR}/stage4a_bridge_electra_102m_emb64.npy" \
    --anchor-scores-npz "${S1_ANCHORS[@]}" "${S3_SC}" "${S4_DIR}/stage4a_bridge_electra_102m_scores.npz" \
    --out-dir "${S4_DIR}" \
    --epochs 2 --epoch-size 0 --max-len 384 --head-len 256 \
    --min-anchor-w 0.55 --min-stage-beta 0.10 --max-stage-beta 0.25 --resume
  FINAL_DISTILL_POOL="${S4_DIR}/stage4b_bridge_mmbert_140m_pool.jsonl.gz"
  FINAL_EMB64="${S4_DIR}/stage4b_bridge_mmbert_140m_emb64.npy"
fi

# ------------------------------------------------------------------------------
# Stage 5: Edge Final Champions (Parallel Nano <= 5.00 MiB & Pro12 <= 9.50 MiB, 28/28 CI!)
# ------------------------------------------------------------------------------
echo "================================================================================"
echo "[Stage 5] Edge Final Distillation (Zero-Byte 64-d Manifold + Parallel Nano & Pro12)"
echo "================================================================================"
S5_DIR="${WORK_DIR}/stage5_edge"
mkdir -p "${S5_DIR}"
SHARED_R0="${S5_DIR}/shared_r0_v2.0.0_turbo.pt"

COMMON_S5_ARGS=(
  --v180-distill-pool "${FINAL_DISTILL_POOL}"
  --v180-cal-pack "${CAL_VIDGUARD}"
  --ultra-emb64-npy "${FINAL_EMB64}"
  --ultra-feat-weight 0.15
  --adaptive-kd-temp
  --rtd-freeze-steps 200
  --rtd-lr-mult 0.30
  --rtd-llrd 0.85
  --real-ai-upsample 1
  --short-real-ai-upsample 2
  --en-synth-reserve 1500
  --deep-natural-frac 0.65
  --eba-min-w-r0 0.35
  --eba-min-w-deep 0.40
  --batch-size 256
  --eval-batch-size 1024
  --prefetch-workers 4
  --p1-steps 4000
  --p2-steps 6000
  --p2-lr 5.0e-4
  --p3-qat-steps 450
  --qat-lr 2.0e-5
)
if [[ "${ENABLE_COMPILE}" == "1" ]]; then
  COMMON_S5_ARGS+=(--compile)
fi
if [[ -d "${SIBLING_DIR}" && -d "${GOLD_V2_DIR}" && -d "${WAVE3_DIR}" && -d "${V11_DATA_DIR}" ]]; then
  COMMON_S5_ARGS+=(
    --sibling-dir "${SIBLING_DIR}"
    --gold-v2-dir "${GOLD_V2_DIR}"
    --wave3-dir "${WAVE3_DIR}"
    --v11-data-dir "${V11_DATA_DIR}"
  )
fi
if [[ -f "${V07_TOK}" ]]; then
  COMMON_S5_ARGS+=(--v07-tokenizer "${V07_TOK}")
fi
if [[ -f "${CHARLM_CACHE}" ]]; then
  COMMON_S5_ARGS+=(--charlm-cache "${CHARLM_CACHE}")
fi

# 5A. Train Shared Full 48K/32K R0-Turbo v2 with Zero-Byte 64-d Manifold Alignment
if [[ ! -f "${SHARED_R0}" ]]; then
  "${PY}" -m meguviz_cac.train_v180_mesosphere_prime \
    "${COMMON_S5_ARGS[@]}" \
    --arch rtd6pro --rtd-vocab-size 6000 --max-bootable-mib 5.0 \
    --version "v2.0.0-R0Shared" \
    --out "${S5_DIR}/r0_shared_work" \
    --save-r0-ckpt "${SHARED_R0}" \
    --p1-only
fi

# 5B + 5C. Launch Nano (<= 5.00 MiB) & Pro12 (<= 9.50 MiB) simultaneously on B300 (each uses <8 GB of 288 GB!)
if [[ "${BUILD_PRO_RTD12}" == "1" && "${PARALLEL_STAGE5}" == "1" ]]; then
  echo "[Stage 5 PARALLEL] Launching v2.0.0-Nano-RTD6-Pro & v2.0.0-Pro-RTD12 concurrently on B300!"
  "${PY}" -m meguviz_cac.train_v180_mesosphere_prime \
    "${COMMON_S5_ARGS[@]}" \
    --arch rtd6pro --rtd-vocab-size 6000 --max-bootable-mib 5.0 \
    --version "v2.0.0-Nano-RTD6-Pro" \
    --init-r0-ckpt "${SHARED_R0}" --freeze-r0 \
    --out "${S5_DIR}/v2.0.0-Nano-RTD6-Pro" \
    > "${S5_DIR}/log_nano.txt" 2>&1 &
  PID_NANO=$!

  "${PY}" -m meguviz_cac.train_v180_mesosphere_prime \
    "${COMMON_S5_ARGS[@]}" \
    --arch pro_rtd12 --rtd-vocab-size 8192 --max-bootable-mib 9.5 \
    --version "v2.0.0-Pro-RTD12" \
    --init-r0-ckpt "${SHARED_R0}" --freeze-r0 \
    --out "${S5_DIR}/v2.0.0-Pro-RTD12" \
    > "${S5_DIR}/log_pro12.txt" 2>&1 &
  PID_PRO=$!

  echo "  -> Nano PID=${PID_NANO} (log: ${S5_DIR}/log_nano.txt) | Pro12 PID=${PID_PRO} (log: ${S5_DIR}/log_pro12.txt)"
  RC_NANO=0; wait "${PID_NANO}" || RC_NANO=$?
  RC_PRO=0;  wait "${PID_PRO}"  || RC_PRO=$?
  echo "  -> Parallel Stage 5 finished: RC_NANO=${RC_NANO}, RC_PRO=${RC_PRO}"
  tail -n 12 "${S5_DIR}/log_nano.txt" || true
  tail -n 12 "${S5_DIR}/log_pro12.txt" || true
  if [[ "${RC_NANO}" != "0" || "${RC_PRO}" != "0" ]]; then
    echo "ERROR: Parallel Stage 5 failed (RC_NANO=${RC_NANO}, RC_PRO=${RC_PRO})" >&2
    exit 1
  fi
else
  "${PY}" -m meguviz_cac.train_v180_mesosphere_prime \
    "${COMMON_S5_ARGS[@]}" \
    --arch rtd6pro --rtd-vocab-size 6000 --max-bootable-mib 5.0 \
    --version "v2.0.0-Nano-RTD6-Pro" \
    --init-r0-ckpt "${SHARED_R0}" --freeze-r0 \
    --out "${S5_DIR}/v2.0.0-Nano-RTD6-Pro"
  if [[ "${BUILD_PRO_RTD12}" == "1" ]]; then
    "${PY}" -m meguviz_cac.train_v180_mesosphere_prime \
      "${COMMON_S5_ARGS[@]}" \
      --arch pro_rtd12 --rtd-vocab-size 8192 --max-bootable-mib 9.5 \
      --version "v2.0.0-Pro-RTD12" \
      --init-r0-ckpt "${SHARED_R0}" --freeze-r0 \
      --out "${S5_DIR}/v2.0.0-Pro-RTD12"
  fi
fi

# ------------------------------------------------------------------------------
# Final Packaging (Lightweight downloadable release + FP16 Masters for $0 local post-training!)
# ------------------------------------------------------------------------------
REL_DIR="${WORK_DIR}/release_download"
mkdir -p "${REL_DIR}"
"${PY}" - "${WORK_DIR}" "${REL_DIR}" <<'PYEOF'
import sys, zipfile
from pathlib import Path
work, rel = Path(sys.argv[1]), Path(sys.argv[2])
out_z = rel / "meguvizcac-v2.0.0-ApexPrism-EdgeAndMetrics.zip"
with zipfile.ZipFile(out_z, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for p in sorted(work.rglob("metrics-*.json")):
        zf.write(p, p.relative_to(work).as_posix())
    r0_p = work / "stage5_edge" / "shared_r0_v2.0.0_turbo.pt"
    if r0_p.is_file():
        zf.write(r0_p, r0_p.relative_to(work).as_posix())
    for edge_sub in ("v2.0.0-Nano-RTD6-Pro", "v2.0.0-Pro-RTD12"):
        ed = work / "stage5_edge" / edge_sub
        if ed.is_dir():
            for fp in sorted(ed.iterdir()):
                if fp.is_file() and (fp.suffix in (".zip", ".json", ".onnx", ".mgvz", ".bin", ".pt")):
                    zf.write(fp, fp.relative_to(work).as_posix())
print(f"[v2.0-ApexPrism DONE] Downloadable Edge+FP16Master+Metrics Bundle -> {out_z} ({out_z.stat().st_size/1e6:.2f} MB)")
PYEOF

echo "================================================================================"
echo "[v2.0-ApexPrism B300 TURBO ALL 6 STAGES COMPLETE!]"
echo "  1. Downloadable Edge+FP16Master+Metrics: ${REL_DIR}/meguvizcac-v2.0.0-ApexPrism-EdgeAndMetrics.zip"
echo "  2. Local Tier-P1 Replay & 64-d Index   : ${FINAL_DISTILL_POOL} & ${FINAL_EMB64}"
echo "  3. Standalone Ultra Checkpoints (BF16) : ${S1_DIR}/stage1b_ultra_qwen3_emb_8b_best.pt"
echo "  4. Standalone Bridge Checkpoints       : ${S2_DIR}, ${S3_DIR}, ${S4_DIR}"
echo "================================================================================"
