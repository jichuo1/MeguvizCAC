#!/usr/bin/env bash
# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

# MeguvizCAC v1.8.0 Dual-Loop Super-Teacher Runner on Colab G4 (RTX PRO 6000 Blackwell 96 GB)
#
#   Stage 1: `SenseNova-Loop-9B v2` (9B Dense 2-Pass Looped Hybrid mHC, LoRA r=48, L=512, live H7 Layer-27)
#   Stage 2: `Inkling-2-Mini v2`    (26.4B / 5.4B active 3-Pass Looped 128-Expert MoE, LoRA r=32, L=512)
#   Stage 3: Dual-Loop calibration on `cal_fit_v180`, audit on `cal_cert_v180`, export `442K` distill pool!
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/MeguvizCAC}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/MeguvizCAC}"
V180_DATA_DIR="${V180_DATA_DIR:-$DRIVE_ROOT/v180_data}"
V180_ST_DRIVE="${V180_ST_DRIVE:-$DRIVE_ROOT/v180_superteacher}"
WORK_ROOT="${WORK_ROOT:-/content/out_v180_superteacher}"
LOG_FILE="${LOG_FILE:-$WORK_ROOT/log_v180_superteacher.txt}"

TEACHERS="${TEACHERS:-sensenova_loop_9b,inkling2_mini,embeddinggemma_2,mmbert_base}"
EPOCHS="${EPOCHS:-1}"
EPOCH_SIZE="${EPOCH_SIZE:-84000}"
V04_CAP="${V04_CAP:-5000}"
MAX_LEN="${MAX_LEN:-384}"
HEAD_LEN="${HEAD_LEN:-256}"

mkdir -p "$WORK_ROOT" "$V180_ST_DRIVE/checkpoints"
cd "$REPO_DIR"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_XET_HIGH_PERFORMANCE=1
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

# Ensure transformers >= 5.24 (native Inkling2LoopTextModel + NVFP4/MXFP8 dequant) & runtime deps!
if ! python3 -c "import transformers, accelerate, sentencepiece, scipy, sklearn, onnx, onnxruntime, tokenizers; from transformers.models.inkling2_loop import modeling_inkling2_loop" >/dev/null 2>&1; then
  echo "[$(date +%H:%M:%S)] Installing/upgrading transformers (>=5.24), onnx, onnxruntime, tokenizers & deps..." | tee -a "$LOG_FILE"
  pip install -q -U "transformers>=5.24.0" accelerate sentencepiece protobuf scipy scikit-learn onnx onnxruntime onnxscript tokenizers
fi
# Optional fast CUDA/Triton kernels: causal-conv1d (9B + Inkling-2-Mini) & flash-linear-attention (3-5x faster 9B Gated-DeltaNet + 5x lower VRAM!)
if ! python3 -c "import fla" >/dev/null 2>&1; then
  echo "[$(date +%H:%M:%S)] Installing flash-linear-attention (pure Triton -> 3-5x faster SenseNova-Loop-9B)..." | tee -a "$LOG_FILE"
  pip install -q flash-linear-attention 2>/dev/null || true
fi
if ! python3 -c "import causal_conv1d" >/dev/null 2>&1; then
  pip install -q causal-conv1d --no-build-isolation 2>/dev/null || true
fi

MASTER_POOL="/content/v180_master_train_pool.jsonl.gz"
CAL_VG="/content/v180_cal_vidguard_40k.jsonl.gz"
if [ -f "$V180_DATA_DIR/v180_master_train_pool.jsonl.gz" ]; then cp -u "$V180_DATA_DIR/v180_master_train_pool.jsonl.gz" "$MASTER_POOL"; fi
if [ -f "$V180_DATA_DIR/v180_cal_vidguard_40k.jsonl.gz" ]; then cp -u "$V180_DATA_DIR/v180_cal_vidguard_40k.jsonl.gz" "$CAL_VG"; fi

echo "[$(date +%H:%M:%S)] === Launching v1.8.0 Multi-Teacher Super-Teacher Array ($TEACHERS) ===" | tee -a "$LOG_FILE"
python3 -u -m meguviz_cac.train_v180_superteacher \
  --master-train-pool "$MASTER_POOL" \
  --cal-vidguard "$CAL_VG" \
  --out-dir "$WORK_ROOT" \
  --ckpt-dir "$V180_ST_DRIVE/checkpoints" \
  --teachers "$TEACHERS" \
  --epochs "$EPOCHS" \
  --epoch-size "$EPOCH_SIZE" \
  --v04-cap "$V04_CAP" \
  --max-len "$MAX_LEN" \
  --head-len "$HEAD_LEN" \
  --resume 2>&1 | tee -a "$LOG_FILE"

cp -f "$WORK_ROOT/v180_superteacher_distill_pool.jsonl.gz" "$V180_ST_DRIVE/"
cp -f "$WORK_ROOT/metrics-v1.8.0-superteacher.json" "$V180_ST_DRIVE/"
cp -f "$LOG_FILE" "$V180_ST_DRIVE/"
(cd "$V180_ST_DRIVE" && sha256sum v180_superteacher_distill_pool.jsonl.gz metrics-v1.8.0-superteacher.json > SHA256SUMS.txt && cat SHA256SUMS.txt)
touch "$V180_ST_DRIVE/.synced_ok" && sync
echo "[$(date +%H:%M:%S)] === [ALL DONE] v1.8.0 Dual-Loop Super-Teacher Synced to $V180_ST_DRIVE ===" | tee -a "$LOG_FILE"
