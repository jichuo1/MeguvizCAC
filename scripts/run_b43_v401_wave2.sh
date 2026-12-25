#!/usr/bin/env bash
set -euo pipefail

# MeguvizCAC-Omni v4.0.1 PRO 6000 Single-Shot Wave-2 + Comprehensive Eval Launcher
# Reuses SHA-256-verified Wave-1a / Wave-1b / MCN-purge assets (ZERO re-run of upstream 7h stages!).

ulimit -n 65536 2>/dev/null || true
export PATH="/root/miniconda3/bin:/usr/local/bin:${PATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

REPO_DIR="${REPO_DIR:-/root/autodl-fs/v400_omni/repo}"
SHARDS_DIR="${SHARDS_DIR:-/root/autodl-fs/v400_omni/shards}"
SPLITS_JSON="${SPLITS_JSON:-/root/autodl-fs/v400_omni/curated_splits_v400.json}"
CKPT_DIR="${CKPT_DIR:-/root/autodl-fs/v400_omni/checkpoints_v400}"
WORK_DIR="${WORK_DIR:-/root/autodl-tmp/v401_omni_run}"
DELIV_DIR="${DELIV_DIR:-/root/autodl-fs/v400_omni/deliverables_v401}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-16}"
SKIP_STEP0="${SKIP_STEP0:-0}"

cd "${REPO_DIR}"
mkdir -p "${WORK_DIR}" "${DELIV_DIR}"

echo "=== [v4.0.1] Environment & Asset Verification ==="
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "CPU cores: $(nproc) | ulimit -n: $(ulimit -n) | free RAM:"
free -h | head -n 2

for req in \
  "${CKPT_DIR}/wave1a_audio.pt" \
  "${CKPT_DIR}/wave1b_vision_bn_folded.pt" \
  "${CKPT_DIR}/mcn_purged_bvids.json" \
  "${SPLITS_JSON}"; do
  if [[ ! -f "${req}" ]]; then
    echo "[FATAL] Missing required asset: ${req}" >&2
    exit 1
  fi
done

if [[ "${SKIP_STEP0}" != "1" ]]; then
  echo "=== [Step 0] 13/13 Pre-Flight Audit Gate + 15s E2E Smoke Test ==="
  python -u meguviz_cac/preflight_audit_v400_omni.py
  rm -rf /tmp/v401_smoke_gate
  python -u meguviz_cac/train_v400_omni.py \
    --stage wave2-e2e \
    --work-dir /tmp/v401_smoke_gate \
    --smoke-test
  rm -rf /tmp/v401_smoke_gate
  echo "=== [Step 0] PASS ==="
fi

echo "=== [Step 1] Wave 2 E2E (v4.0.1 Anti-Collapse + Stratified + Soup + LARDO + QAT + EVT + Export) ==="
python -u meguviz_cac/train_v400_omni.py \
  --stage wave2-e2e \
  --work-dir "${WORK_DIR}" \
  --shards-dir "${SHARDS_DIR}" \
  --splits-json "${SPLITS_JSON}" \
  --wave1a-ckpt "${CKPT_DIR}/wave1a_audio.pt" \
  --wave1b-ckpt "${CKPT_DIR}/wave1b_vision_bn_folded.pt" \
  --mcn-purged-json "${CKPT_DIR}/mcn_purged_bvids.json" \
  --plan-name auto \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --win-sec 60 \
  "$@"

echo "=== [Step 1 -> Mirror] Persisting Wave 2 Deliverables to ${DELIV_DIR} ==="
rm -rf "${DELIV_DIR}/release_pack1_omni_av"
cp -a "${WORK_DIR}/release_pack1_omni_av" "${DELIV_DIR}/release_pack1_omni_av"
cp -f "${WORK_DIR}/post_soup_fp16_master.pt" "${DELIV_DIR}/post_soup_fp16_master.pt"
cp -f "${WORK_DIR}/post_qat_fp16_master.pt" "${DELIV_DIR}/post_qat_fp16_master.pt"
cp -f "${WORK_DIR}/wave2_summary.json" "${DELIV_DIR}/wave2_summary.json"

SHIP_ZIP="$(ls -1 "${WORK_DIR}"/release_pack1_omni_av/meguviz_omni_av_*.zip | head -n 1)"
if [[ ! -f "${SHIP_ZIP}" ]]; then
  echo "[FATAL] Shipped Pack-1 ZIP not found under ${WORK_DIR}/release_pack1_omni_av/" >&2
  exit 1
fi

echo "=== [Step 2] Comprehensive Single-Decode Eval + 32-Vid Real ORT Parity + 1T CPU Latency ==="
python -u meguviz_cac/eval_v401_comprehensive.py \
  --zip-path "${SHIP_ZIP}" \
  --shards-dir "${SHARDS_DIR}" \
  --splits-json "${SPLITS_JSON}" \
  --out-json "${WORK_DIR}/eval_v401_comprehensive.json" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --win-sec 60 \
  --n-ort-videos 32

cp -f "${WORK_DIR}/eval_v401_comprehensive.json" "${DELIV_DIR}/eval_v401_comprehensive.json"
if [[ -f "${WORK_DIR}/train_v401_omni.log" ]]; then
  cp -f "${WORK_DIR}/train_v401_omni.log" "${DELIV_DIR}/train_v401_omni.log"
fi

echo "=== [DONE] Deliverables SHA-256 Summary (${DELIV_DIR}) ==="
(
  cd "${DELIV_DIR}"
  sha256sum \
    release_pack1_omni_av/meguviz_omni_av_*.zip \
    post_soup_fp16_master.pt \
    post_qat_fp16_master.pt \
    wave2_summary.json \
    eval_v401_comprehensive.json | tee SHA256SUMS.txt
)
date -u
echo "=== [v4.0.1 ALL STAGES COMPLETE] ==="
