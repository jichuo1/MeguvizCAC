#!/usr/bin/env bash
set -euo pipefail

# MeguvizCAC-Omni v4.0.2 PRO 6000 Single-Shot Wave-2 + Full-Video Comprehensive Eval Launcher
# Reuses SHA-256-verified Wave-1a / Wave-1b / MCN-purge assets (ZERO re-run of upstream 7h stages!).
# Hardened against L24 (LF only), L26 (awk instead of head under pipefail), and cold NFS tar I/O stalls.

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
WORK_DIR="${WORK_DIR:-/root/autodl-tmp/v402_omni_run}"
DELIV_DIR="${DELIV_DIR:-/root/autodl-fs/v400_omni/deliverables_v402}"
BATCH_SIZE="${BATCH_SIZE:-32}"
GPU_EVAL_BS="${GPU_EVAL_BS:-48}"
NUM_WORKERS="${NUM_WORKERS:-16}"
SKIP_STEP0="${SKIP_STEP0:-0}"
WARM_PAGE_CACHE="${WARM_PAGE_CACHE:-1}"

cd "${REPO_DIR}"
mkdir -p "${WORK_DIR}" "${DELIV_DIR}"

echo "=== [v4.0.2] Environment & Asset Verification ==="
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "CPU cores: $(nproc) | ulimit -n: $(ulimit -n) | Memory:"
free -h | awk 'NR<=2'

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

if [[ "${WARM_PAGE_CACHE}" == "1" ]]; then
  AVAIL_MB="$(free -m | awk '/^Mem:/ {print $7}')"
  SHARD_MB="$(du -sm "${SHARDS_DIR}" | awk '{print $1}')"
  echo "=== [IO-Warm] shards=${SHARD_MB} MiB vs avail_RAM=${AVAIL_MB} MiB ==="
  if [[ -n "${AVAIL_MB}" && -n "${SHARD_MB}" && $(( AVAIL_MB - SHARD_MB )) -gt 24000 ]]; then
    echo "  -> Pre-warming tar shards sequentially into OS page cache (8 streams) to eliminate step 0-200 NFS stall ..."
    find "${SHARDS_DIR}" -maxdepth 1 -name '*.tar' -print0 | xargs -0 -P 8 -I{} sh -c 'cat "$1" > /dev/null' _ {}
    echo "  -> OS page cache pre-warm COMPLETE!"
  else
    echo "  -> Skipping full page-cache pre-warm (RAM headroom < 24 GiB); workers will stream on demand."
  fi
fi

if [[ "${SKIP_STEP0}" != "1" ]]; then
  echo "=== [Step 0] 15/15 Pre-Flight Audit Gate (incl. real Wave-1a/1b strict=True!) + 15s E2E Smoke Test ==="
  python -u meguviz_cac/preflight_audit_v402_omni.py \
    --wave1a-ckpt "${CKPT_DIR}/wave1a_audio.pt" \
    --wave1b-ckpt "${CKPT_DIR}/wave1b_vision_bn_folded.pt"
  rm -rf /tmp/v402_smoke_gate
  python -u meguviz_cac/train_v400_omni.py \
    --stage wave2-e2e \
    --work-dir /tmp/v402_smoke_gate \
    --smoke-test
  rm -rf /tmp/v402_smoke_gate
  echo "=== [Step 0] PASS ==="
fi

echo "=== [Step 1] Wave 2 E2E (v4.0.2 Preload-Bidir Option A + Core bwd_xattn + Causal AGC + Real BGM + Soft-Dice + Event-EVT) ==="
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

SHIP_ZIP="$(find "${WORK_DIR}/release_pack1_omni_av" -maxdepth 1 -name 'meguviz_omni_av_*.zip' | sort | awk 'NR==1')"
if [[ -z "${SHIP_ZIP}" || ! -f "${SHIP_ZIP}" ]]; then
  echo "[FATAL] Shipped Pack-1 ZIP not found under ${WORK_DIR}/release_pack1_omni_av/" >&2
  exit 1
fi

echo "=== [Step 2] Full-Video stride=15s Comprehensive Eval (cal_cert + cac_video_bench + 32-Vid VOD/Live ORT Parity + 1T Latency) ==="
python -u meguviz_cac/eval_v402_comprehensive.py \
  --zip-path "${SHIP_ZIP}" \
  --shards-dir "${SHARDS_DIR}" \
  --splits-json "${SPLITS_JSON}" \
  --out-json "${WORK_DIR}/eval_v402_comprehensive.json" \
  --gpu-batch-size "${GPU_EVAL_BS}" \
  --num-workers 8 \
  --n-ort-vids 32 \
  --stride-sec 15

cp -f "${WORK_DIR}/eval_v402_comprehensive.json" "${DELIV_DIR}/eval_v402_comprehensive.json"
if [[ -f "${WORK_DIR}/train_v402_omni.log" ]]; then
  cp -f "${WORK_DIR}/train_v402_omni.log" "${DELIV_DIR}/train_v402_omni.log"
fi

echo "=== [DONE] Deliverables SHA-256 Summary (${DELIV_DIR}) ==="
(
  cd "${DELIV_DIR}"
  sha256sum \
    release_pack1_omni_av/meguviz_omni_av_*.zip \
    post_soup_fp16_master.pt \
    post_qat_fp16_master.pt \
    wave2_summary.json \
    eval_v402_comprehensive.json | tee SHA256SUMS.txt
)
date -u
echo "=== [v4.0.2 ALL STAGES COMPLETE] ==="
