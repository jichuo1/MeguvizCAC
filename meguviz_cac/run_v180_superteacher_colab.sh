#!/usr/bin/env bash
# MeguvizCAC v1.8.0 Asymmetric 2-Paradigm Super-Teacher Runner on Colab G4 (RTX PRO 6000 Blackwell 96 GB)
#
#   Trains `SenseNova-Loop-9B v2` (LoRA r=48, L=512, H7 Layer-27 live consistency) + `BGE-M3 v2` (L=512),
#   calibrates on `cal_fit_v180`, verifies on `cal_cert_v180`, and streams `500K` `v180_superteacher_distill_pool.jsonl.gz`.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/MeguvizCAC}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/MeguvizCAC}"
V180_DATA_DIR="${V180_DATA_DIR:-$DRIVE_ROOT/v180_data}"
V180_ST_DRIVE="${V180_ST_DRIVE:-$DRIVE_ROOT/v180_superteacher}"
WORK_ROOT="${WORK_ROOT:-/content/out_v180_superteacher}"
LOG_FILE="${LOG_FILE:-$WORK_ROOT/log_v180_superteacher.txt}"

EPOCHS="${EPOCHS:-2}"
EPOCH_SIZE="${EPOCH_SIZE:-160000}"
V04_CAP="${V04_CAP:-14000}"
MAX_LEN="${MAX_LEN:-512}"
HEAD_LEN="${HEAD_LEN:-320}"

mkdir -p "$WORK_ROOT" "$V180_ST_DRIVE"
cd "$REPO_DIR"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

if ! python3 -c "import transformers, accelerate, sentencepiece, scipy, sklearn" >/dev/null 2>&1; then
  echo "[$(date +%H:%M:%S)] Installing missing Super-Teacher deps..." | tee -a "$LOG_FILE"
  pip install -q transformers accelerate sentencepiece protobuf scipy scikit-learn
fi

MASTER_POOL="/content/v180_master_train_pool.jsonl.gz"
CAL_VG="/content/v180_cal_vidguard_40k.jsonl.gz"
[ ! -f "$MASTER_POOL" ] && cp -f "$V180_DATA_DIR/v180_master_train_pool.jsonl.gz" "$MASTER_POOL"
[ ! -f "$CAL_VG" ] && cp -f "$V180_DATA_DIR/v180_cal_vidguard_40k.jsonl.gz" "$CAL_VG"

echo "[$(date +%H:%M:%S)] === Launching v1.8.0 Super-Teacher (SenseNova-Loop-9B v2 + BGE-M3 v2) ===" | tee -a "$LOG_FILE"
python3 -u -m meguviz_cac.train_v180_superteacher \
  --master-train-pool "$MASTER_POOL" \
  --cal-vidguard "$CAL_VG" \
  --out-dir "$WORK_ROOT" \
  --ckpt-dir "$V180_ST_DRIVE/checkpoints" \
  --epochs "$EPOCHS" \
  --epoch-size "$EPOCH_SIZE" \
  --v04-cap "$V04_CAP" \
  --max-len "$MAX_LEN" \
  --head-len "$HEAD_LEN" 2>&1 | tee -a "$LOG_FILE"

cp -f "$WORK_ROOT/v180_superteacher_distill_pool.jsonl.gz" "$V180_ST_DRIVE/"
cp -f "$WORK_ROOT/metrics-v1.8.0-superteacher.json" "$V180_ST_DRIVE/"
cp -f "$LOG_FILE" "$V180_ST_DRIVE/"
(cd "$V180_ST_DRIVE" && sha256sum v180_superteacher_distill_pool.jsonl.gz metrics-v1.8.0-superteacher.json > SHA256SUMS.txt && cat SHA256SUMS.txt)
touch "$V180_ST_DRIVE/.synced_ok" && sync
echo "[$(date +%H:%M:%S)] === [ALL DONE] v1.8.0 Super-Teacher Synced to $V180_ST_DRIVE ===" | tee -a "$LOG_FILE"
