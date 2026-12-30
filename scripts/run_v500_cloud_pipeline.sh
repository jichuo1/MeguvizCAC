#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
# MeguvizCAC v5.0.0 (OmniPrism-V5) Foreground Single-GPU Cloud Pipeline Runner
# Target: Single-GPU RTX PRO 6000 Blackwell (96GB, sm_120) [Primary]
#         Single-GPU NVIDIA A100 (80GB / 40GB, sm_80) [Secondary]
# Zero multi-GPU / zero distributed launcher / strict LF / zero SIGPIPE pipes.
set -euo pipefail

# Never overwrite this script while it is actively executing.
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORK_DIR="${WORK_DIR:-${REPO_DIR}/work_v500}"
SHARDS_DIR="${SHARDS_DIR:-${WORK_DIR}/shards_v405}"
ASSETS_DIR="${ASSETS_DIR:-${WORK_DIR}/assets_v500}"
SPLITS_JSON="${SPLITS_JSON:-${ASSETS_DIR}/curated_splits_v500_clean.json.gz}"
VOCAB_JSON="${VOCAB_JSON:-${ASSETS_DIR}/bili_zero_unk_wp_v500_12k.json}"
CHARLM_BIN="${CHARLM_BIN:-${ASSETS_DIR}/charlm_v500.bin}"
VIDEO_META_BACKFILL="${VIDEO_META_BACKFILL:-${ASSETS_DIR}/v500_all_video_metadata_backfill.jsonl.gz}"
TEXT_V320_DIR="${TEXT_V320_DIR:-${WORK_DIR}/text_v320}"
TEXT_TRAIN_JSONL="${TEXT_TRAIN_JSONL:-${TEXT_V320_DIR}/v320_master_train_512k_clean.jsonl.gz}"
TEXT_CAL_JSONL="${TEXT_CAL_JSONL:-${TEXT_V320_DIR}/v320_cal_clean.jsonl.gz}"
TEXT_CF_JSONL="${TEXT_CF_JSONL:-${TEXT_V320_DIR}/v320_cf_pairs_21k_clean.jsonl.gz}"
TEXT_META_JSONL="${TEXT_META_JSONL:-${TEXT_V320_DIR}/v320_meta_v25_train_unseen_clean.jsonl.gz}"
TEACHER_CACHE_DIR="${TEACHER_CACHE_DIR:-${WORK_DIR}/teacher_cache_v500}"
TEACHER_NPZ_DIR="${TEACHER_NPZ_DIR:-}"
ZCA_REF_CKPT="${ZCA_REF_CKPT:-}"
M3A_REF_CKPT="${M3A_REF_CKPT:-}"
ZCA_ALIGN_RECEIPT="${ZCA_ALIGN_RECEIPT:-}"
LARDO_PLAN="${LARDO_PLAN:-opt2_v500_z5}"
OUT_BUNDLE_DIR="${OUT_BUNDLE_DIR:-${WORK_DIR}/release_v500}"
DRIVE_RUN_DIR="${DRIVE_RUN_DIR:-/content/drive/MyDrive/MeguvizOmni_Data/v500_run}"
ENABLE_DRIVE_SYNC="${ENABLE_DRIVE_SYNC:-1}"
CALIB_OOF_NPZ="${CALIB_OOF_NPZ:-}"
CAL_CERT_JSON="${CAL_CERT_JSON:-}"
CACBENCH_SRC="${CACBENCH_SRC:-}"
CACBENCH_V2_SRC="${CACBENCH_V2_SRC:-}"
CACBENCH_ID_HOLDOUT="${CACBENCH_ID_HOLDOUT:-}"
TEXT_TRAIN_VIDS="${TEXT_TRAIN_VIDS:-}"
REF_BY_UP_JSON="${REF_BY_UP_JSON:-}"
MAX_EVAL_ITEMS="${MAX_EVAL_ITEMS:-0}"
EVAL_BACKEND="${EVAL_BACKEND:-both}"
EVAL_EVERY="${EVAL_EVERY:-250}"
NUM_WORKERS="${NUM_WORKERS:-8}"
BATCH_SIZE="${BATCH_SIZE:-128}"
M1_BATCH_SIZE="${M1_BATCH_SIZE:-}"
STEPS="${STEPS:-}"
SPECIALIST_STEPS="${SPECIALIST_STEPS:-1000}"
QAT_STEPS="${QAT_STEPS:-}"
LR="${LR:-}"
INIT_CKPT="${INIT_CKPT:-}"
WARM_START="${WARM_START:-0}"
FRESH_TEXT_BASIN="${FRESH_TEXT_BASIN:-0}"
RESET_TOK_SIDE_8_19="${RESET_TOK_SIDE_8_19:-0}"
RESET_OMNI_LORA="${RESET_OMNI_LORA:-}"
M3A_FLOOR_SEL="${M3A_FLOOR_SEL:-0.0}"
M3A_MAX_STEPS="${M3A_MAX_STEPS:-2200}"
TEXT_ONLY_OOF="${TEXT_ONLY_OOF:-0}"
OCR_ADAPTER_ONLY="${OCR_ADAPTER_ONLY:-0}"
M2B_OCR_COS_THR="${M2B_OCR_COS_THR:-0.98}"
M2B_OCR_STEPS="${M2B_OCR_STEPS:-150}"
SKIP_STAGE0="${SKIP_STAGE0:-0}"
SKIP_M1="${SKIP_M1:-0}"
SKIP_R0="${SKIP_R0:-0}"
SKIP_M2B="${SKIP_M2B:-0}"
EXPLICIT_SKIP_M2B="${SKIP_M2B}"
REBUILD_CHARLM="${REBUILD_CHARLM:-0}"
RESUME="${RESUME:-0}"
SENTINEL_DIR="${WORK_DIR}/sentinels"
SHM_STAGE_DIR="/dev/shm/mvz_v500_stage"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_QWEN3ASR="${VENV_QWEN3ASR:-${WORK_DIR}/venvs/qwen3asr}"
VENV_FIRERED="${VENV_FIRERED:-${WORK_DIR}/venvs/firered}"
MMBERT_DIR="${MMBERT_DIR:-${ASSETS_DIR}/models/mmbert_small}"
RADIO_V4_DIR="${RADIO_V4_DIR:-${ASSETS_DIR}/models/c_radio_v4}"
SIGLIP2_DIR="${SIGLIP2_DIR:-${ASSETS_DIR}/models/siglip2_so400m}"
COT_EMBEDDER_DIR="${COT_EMBEDDER_DIR:-${ASSETS_DIR}/models/cot_embedder}"
VAD_MODEL_DIR="${VAD_MODEL_DIR:-${ASSETS_DIR}/models/firered_vad}"
QWEN3_ASR_DIR="${QWEN3_ASR_DIR:-${ASSETS_DIR}/models/qwen3_asr_1p7b}"
FIRERED_ASR_DIR="${FIRERED_ASR_DIR:-${ASSETS_DIR}/models/fireredasr2_aed}"
FIRERED_ENCODER_MODULE="${FIRERED_ENCODER_MODULE:-}"
PPOCR_DIR="${PPOCR_DIR:-${ASSETS_DIR}/models/ppocr_v6}"
QWEN35_FP8_DIR="${QWEN35_FP8_DIR:-${ASSETS_DIR}/models/qwen35_35b_a3b_fp8}"
QWEN3_OMNI_DIR="${QWEN3_OMNI_DIR:-${ASSETS_DIR}/models/qwen3_omni_30b_a3b}"
GEMMA4_DIR="${GEMMA4_DIR:-${ASSETS_DIR}/models/gemma4_12b_it}"
MIN_SAVE_STEP="${MIN_SAVE_STEP:-200}"
EXPECTED_V405_TARS="${EXPECTED_V405_TARS:-95}"
SKIP_SHARD_PULL="${SKIP_SHARD_PULL:-0}"
SKIP_MATURIN="${SKIP_MATURIN:-0}"
SKIP_TEACHERS="${SKIP_TEACHERS:-0}"
SMOKE_ONLY="${SMOKE_ONLY:-0}"
DRY_RUN="${DRY_RUN:-0}"
COMPSHARE_INSTANCE_ID="${COMPSHARE_INSTANCE_ID:-}"

V405_VPS_HOSTS="${V405_VPS_HOSTS:-}"
V405_REMOTE_DIR="${V405_REMOTE_DIR:-/data/v405_shards}"
V405_MANIFEST_SHA="${V405_MANIFEST_SHA:-}"

mkdir -p "${WORK_DIR}" "${SENTINEL_DIR}" "${SHARDS_DIR}" "${TEACHER_CACHE_DIR}" "${OUT_BUNDLE_DIR}"

export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export TENSORLEAP_CUBIN_CACHE="${TENSORLEAP_CUBIN_CACHE:-${WORK_DIR}/cubin_cache}"
mkdir -p "${TENSORLEAP_CUBIN_CACHE}"

log() {
  printf '[%sZ] %s\n' "$(date -u +%H:%M:%S)" "$*"
}

die() {
  log "ERROR: $*"
  exit 1
}

run_cmd() {
  log "CMD: $*"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  "$@"
}

clean_shm_stage() {
  local tag="$1"
  if [[ -d "${SHM_STAGE_DIR}" ]]; then
    log "Cleaning /dev/shm stage cache after ${tag}: ${SHM_STAGE_DIR}"
    if [[ "${DRY_RUN}" != "1" ]]; then
      find "${SHM_STAGE_DIR}" -mindepth 1 -maxdepth 3 -delete 2>/dev/null || true
    fi
  fi
}

stage_done() {
  local name="$1"
  [[ -f "${SENTINEL_DIR}/${name}.done" ]]
}

mark_done() {
  local name="$1"
  if [[ "${DRY_RUN}" != "1" ]]; then
    date -u +%Y-%m-%dT%H:%M:%SZ > "${SENTINEL_DIR}/${name}.done"
  fi
  log "STAGE COMPLETE: ${name}"
  sync_to_drive "${name}"
}

atomic_copy_file() {
  local src="$1"
  local dst="$2"
  [[ -f "${src}" ]] || return 0
  mkdir -p "$(dirname "${dst}")"
  local tmp="${dst}.tmp.$$"
  cp -f "${src}" "${tmp}"
  mv -f "${tmp}" "${dst}"
}

sync_to_drive() {
  local tag="$1"
  [[ "${ENABLE_DRIVE_SYNC}" == "1" && "${DRY_RUN}" != "1" ]] || return 0
  local drive_parent
  drive_parent="$(dirname "${DRIVE_RUN_DIR}")"
  [[ -d "${drive_parent}" ]] || return 0
  mkdir -p "${DRIVE_RUN_DIR}/sentinels" "${DRIVE_RUN_DIR}/release_v500"
  log "Syncing artifacts atomically to Drive (${tag}): ${DRIVE_RUN_DIR}"
  local f
  for f in "${SENTINEL_DIR}"/*.done; do
    if [[ -f "${f}" ]]; then
      atomic_copy_file "${f}" "${DRIVE_RUN_DIR}/sentinels/$(basename "${f}")"
    fi
  done
  for f in "${WORK_DIR}"/handoff_*.pt "${WORK_DIR}"/*_fp16_master.pt "${WORK_DIR}"/m1a_resume_ckpt.pt "${WORK_DIR}"/bridge_8t_aligned_*.npz "${WORK_DIR}"/bridge_8t_aligned_*.audit.json "${WORK_DIR}"/e_old_zca_basis.pt "${WORK_DIR}"/zca_align_receipt.json "${WORK_DIR}"/charlm_v500_rebuilt.bin "${WORK_DIR}"/calib_oof_v500.npz "${WORK_DIR}"/r0_routing.json "${WORK_DIR}"/sys2_gate.json "${WORK_DIR}"/oof_mgvz_sha256.txt "${WORK_DIR}"/handoff_meta.json "${WORK_DIR}"/RUN_COMPLETE.json; do
    if [[ -f "${f}" ]]; then
      atomic_copy_file "${f}" "${DRIVE_RUN_DIR}/$(basename "${f}")"
    fi
  done
  for f in "${OUT_BUNDLE_DIR}"/meguviz_cac_v500_bootable.zip "${OUT_BUNDLE_DIR}"/eval_v500_comprehensive.json "${OUT_BUNDLE_DIR}"/manifest_v500.json; do
    if [[ -f "${f}" ]]; then
      atomic_copy_file "${f}" "${DRIVE_RUN_DIR}/release_v500/$(basename "${f}")"
    fi
  done
  return 0
}

restore_from_drive() {
  [[ "${RESUME}" == "1" && "${ENABLE_DRIVE_SYNC}" == "1" && "${DRY_RUN}" != "1" ]] || return 0
  [[ -d "${DRIVE_RUN_DIR}" ]] || return 0
  log "Restoring existing sentinels/checkpoints/release artifacts from Drive: ${DRIVE_RUN_DIR}"
  local f dst
  for f in "${DRIVE_RUN_DIR}/sentinels"/*.done; do
    [[ -f "${f}" ]] || continue
    dst="${SENTINEL_DIR}/$(basename "${f}")"
    [[ -f "${dst}" ]] || atomic_copy_file "${f}" "${dst}"
  done
  for f in "${DRIVE_RUN_DIR}"/handoff_*.pt "${DRIVE_RUN_DIR}"/*_fp16_master.pt "${DRIVE_RUN_DIR}"/m1a_resume_ckpt.pt "${DRIVE_RUN_DIR}"/bridge_8t_aligned_*.npz "${DRIVE_RUN_DIR}"/bridge_8t_aligned_*.audit.json "${DRIVE_RUN_DIR}"/e_old_zca_basis.pt "${DRIVE_RUN_DIR}"/zca_align_receipt.json "${DRIVE_RUN_DIR}"/charlm_v500_rebuilt.bin "${DRIVE_RUN_DIR}"/calib_oof_v500.npz "${DRIVE_RUN_DIR}"/r0_routing.json "${DRIVE_RUN_DIR}"/sys2_gate.json "${DRIVE_RUN_DIR}"/oof_mgvz_sha256.txt "${DRIVE_RUN_DIR}"/handoff_meta.json; do
    [[ -f "${f}" ]] || continue
    dst="${WORK_DIR}/$(basename "${f}")"
    [[ -f "${dst}" ]] || atomic_copy_file "${f}" "${dst}"
  done
  if [[ -d "${DRIVE_RUN_DIR}/release_v500" ]]; then
    mkdir -p "${OUT_BUNDLE_DIR}"
    for f in "${DRIVE_RUN_DIR}/release_v500"/meguviz_cac_v500_bootable.zip "${DRIVE_RUN_DIR}/release_v500"/eval_v500_comprehensive.json "${DRIVE_RUN_DIR}/release_v500"/manifest_v500.json; do
      [[ -f "${f}" ]] || continue
      dst="${OUT_BUNDLE_DIR}/$(basename "${f}")"
      [[ -f "${dst}" ]] || atomic_copy_file "${f}" "${dst}"
    done
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --work-dir) WORK_DIR="$2"; SENTINEL_DIR="${WORK_DIR}/sentinels"; mkdir -p "${WORK_DIR}" "${SENTINEL_DIR}"; shift 2 ;;
    --shards-dir) SHARDS_DIR="$2"; shift 2 ;;
    --splits-json) SPLITS_JSON="$2"; shift 2 ;;
    --vocab-path) VOCAB_JSON="$2"; shift 2 ;;
    --charlm-path) CHARLM_BIN="$2"; shift 2 ;;
    --video-meta-backfill) VIDEO_META_BACKFILL="$2"; shift 2 ;;
    --text-train-jsonl) TEXT_TRAIN_JSONL="$2"; shift 2 ;;
    --text-cal-jsonl) TEXT_CAL_JSONL="$2"; shift 2 ;;
    --text-cf-jsonl) TEXT_CF_JSONL="$2"; shift 2 ;;
    --text-meta-jsonl) TEXT_META_JSONL="$2"; shift 2 ;;
    --mmbert-dir) MMBERT_DIR="$2"; shift 2 ;;
    --radio-v4-dir) RADIO_V4_DIR="$2"; shift 2 ;;
    --siglip2-dir) SIGLIP2_DIR="$2"; shift 2 ;;
    --cot-embedder-dir) COT_EMBEDDER_DIR="$2"; shift 2 ;;
    --vad-model-dir) VAD_MODEL_DIR="$2"; shift 2 ;;
    --firered-encoder-module) FIRERED_ENCODER_MODULE="$2"; shift 2 ;;
    --eval-every) EVAL_EVERY="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --m1-batch-size) M1_BATCH_SIZE="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --specialist-steps) SPECIALIST_STEPS="$2"; shift 2 ;;
    --qat-steps) QAT_STEPS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --init-ckpt) INIT_CKPT="$2"; shift 2 ;;
    --zca-ref-ckpt) ZCA_REF_CKPT="$2"; shift 2 ;;
    --m3a-ref-ckpt) M3A_REF_CKPT="$2"; shift 2 ;;
    --zca-align-receipt) ZCA_ALIGN_RECEIPT="$2"; shift 2 ;;
    --lardo-plan) LARDO_PLAN="$2"; shift 2 ;;
    --teacher-npz-dir) TEACHER_NPZ_DIR="$2"; shift 2 ;;
    --cacbench-id-holdout) CACBENCH_ID_HOLDOUT="$2"; shift 2 ;;
    --warm-start) WARM_START=1; shift ;;
    --fresh-text-basin) FRESH_TEXT_BASIN=1; shift ;;
    --engram-drop) ENGRAM_DROP="$2"; shift 2 ;;
    --freeze-promo-g4) FREEZE_PROMO_G4=1; shift ;;
    --dual-kd-ckpt) DUAL_KD_CKPT="$2"; shift 2 ;;
    --reset-tok-side-8-19) RESET_TOK_SIDE_8_19=1; shift ;;
    --reset-omni-lora) RESET_OMNI_LORA=1; shift ;;
    --no-reset-omni-lora) RESET_OMNI_LORA=0; shift ;;
    --m3a-floor-sel) M3A_FLOOR_SEL="$2"; shift 2 ;;
    --m3a-max-steps) M3A_MAX_STEPS="$2"; shift 2 ;;
    --text-only-oof) TEXT_ONLY_OOF=1; shift ;;
    --ocr-adapter-only) OCR_ADAPTER_ONLY=1; shift ;;
    --m2b-ocr-cos-thr) M2B_OCR_COS_THR="$2"; shift 2 ;;
    --skip-stage0) SKIP_STAGE0=1; shift ;;
    --skip-m1) SKIP_M1=1; shift ;;
    --skip-r0) SKIP_R0=1; shift ;;
    --skip-m2b) SKIP_M2B=1; EXPLICIT_SKIP_M2B=1; shift ;;
    --rebuild-charlm) REBUILD_CHARLM=1; shift ;;
    --resume) RESUME=1; shift ;;
    --drive-run-dir) DRIVE_RUN_DIR="$2"; shift 2 ;;
    --text-train-vids) TEXT_TRAIN_VIDS="$2"; shift 2 ;;
    --ref-by-up-json) REF_BY_UP_JSON="$2"; shift 2 ;;
    --max-eval-items) MAX_EVAL_ITEMS="$2"; shift 2 ;;
    --teacher-cache-dir) TEACHER_CACHE_DIR="$2"; shift 2 ;;
    --out-bundle-dir) OUT_BUNDLE_DIR="$2"; shift 2 ;;
    --calib-oof-npz) CALIB_OOF_NPZ="$2"; shift 2 ;;
    --cal-cert) CAL_CERT_JSON="$2"; shift 2 ;;
    --cacbench-src) CACBENCH_SRC="$2"; shift 2 ;;
    --cacbench-v2-src) CACBENCH_V2_SRC="$2"; shift 2 ;;
    --skip-shard-pull) SKIP_SHARD_PULL=1; shift ;;
    --skip-maturin) SKIP_MATURIN=1; shift ;;
    --skip-teachers) SKIP_TEACHERS=1; shift ;;
    --smoke-only) SMOKE_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: scripts/run_v500_cloud_pipeline.sh [options]
  --work-dir DIR            Working root (default: <repo>/work_v500)
  --shards-dir DIR          v4.0.5 tar shard root
  --splits-json FILE        G0-verified splits (.json or .json.gz)
  --vocab-path FILE         bili_zero_unk_wp_v500_12k.json
  --charlm-path FILE        charlm_v500.bin (MGLM140)
  --video-meta-backfill F   v500_all_video_metadata_backfill.jsonl.gz
  --text-train-jsonl FILE   v320 master train .jsonl.gz
  --text-cal-jsonl FILE     v320 cal .jsonl.gz (strictly fit/cert split by role)
  --text-cf-jsonl FILE      Optional counterfactual text .jsonl.gz
  --text-meta-jsonl FILE    Optional text meta .jsonl.gz
  --mmbert-dir DIR          Offline jhu-clsp/mmBERT-small directory
  --radio-v4-dir DIR        Offline C-RADIOv4 directory
  --siglip2-dir DIR         Offline SigLIP2 SO400M directory
  --cot-embedder-dir DIR    Offline semantic embedder for M3 256-d CoT
  --vad-model-dir DIR       Optional offline FireRedVAD model path
  --firered-encoder-module M Optional pkg.mod:factory for real FireRedASR2 encoder
  --eval-every N            Periodic cal_fit evaluation interval (default: 500)
  --num-workers N           DataLoader worker count (default: 8)
  --batch-size N            Training batch size override (default: 128)
  --steps N                 Training step count override
  --specialist-steps N      Same-basin specialist steps for m1b/m1c (default: 1200)
  --qat-steps N             QAT step count override
  --lr RATE                 Learning rate override
  --init-ckpt FILE          Warm-start checkpoint (.zip/.mgvz/.pt) consumed strictly once
  --zca-ref-ckpt FILE       Immutable ZCA reference checkpoint (e.g. tpv3 bootable ZIP)
  --m3a-ref-ckpt FILE       Baseline checkpoint (e.g. tpv3 ZIP) for m3a cal_fit_v5 floor
  --zca-align-receipt FILE  Optional path to zca_align_receipt.json for conditional m2b OCR
  --lardo-plan NAME         SSOT LARDO codec plan (default: opt2_v500_z5)
  --teacher-npz-dir CSV     Single dir or comma-separated dirs/zips of approved Teacher NPZ bridges (cb6 vetoed)
  --cacbench-id-holdout CSV Comma-separated ID-only CACBench v1/v2 pack_cert JSONs (0 text reads)
  --warm-start              Enable Peak warm-start defaults (skip stage0/m2b, default RESET_OMNI_LORA=1)
  --reset-tok-side-8-19     Explicitly zero tok_side_fc1[:, 8:20] on warm-start (default: 0)
  --reset-omni-lora         Re-initialize Omni-LoRA adapters cleanly at m3a-omni start (auto 1 on WARM_START=1)
  --no-reset-omni-lora      Keep existing Omni-LoRA weights even when WARM_START=1
  --m3a-floor-sel FLOAT     cal_fit_v5 composite floor triggering m3a auto-extend
  --m3a-max-steps N         Max m3a-omni steps if auto-extend triggers (default: 2200)
  --text-only-oof           Phase-A pure-text mode (skip shards/m2a..m4a; m3b --text-only-oof -> m4b -> text/ONNX/CACBench eval)
  --ocr-adapter-only        Run m2b-vision strictly on OCR adapters (freeze QARepVgg stem/s1..s4)
  --m2b-ocr-cos-thr FLOAT   Auto-trigger m2b --ocr-adapter-only if zca cos_after < thr (default: 0.98)
  --skip-stage0             Skip stage0-pretrain (auto-enabled on Peak --init-ckpt warm-start)
  --skip-m1                 Skip m1-text (e.g. Phase-B branching from Phase-A/handoff_r0-distill.pt)
  --skip-r0                 Skip r0-distill (e.g. Phase-B branching from Phase-A/handoff_r0-distill.pt)
  --skip-m2b                Explicitly skip m2b-vision (disables conditional OCR auto-trigger unless --ocr-adapter-only)
  --rebuild-charlm          Rebuild high-capacity charlm_v500.bin (~450 KB) from quarantined train
  --resume                  Resume stage from latest checkpoint
  --drive-run-dir DIR       Atomic Google Drive resume/sync directory
  --text-train-vids FILE    Optional t_tr video ID list for clean/overlap stratification
  --ref-by-up-json FILE     Optional baseline UP scores JSON for paired bootstrap
  --max-eval-items N        Optional cap for final eval items (default: 0 = all)
  --teacher-cache-dir DIR   Teacher cache root
  --out-bundle-dir DIR      Output bundle & eval directory
  --calib-oof-npz FILE      Real OOF/calibration .npz required for non-smoke m4b-calib-meta
  --cal-cert FILE           Optional cal_cert JSON for final eval
  --cacbench-src DIR        Optional read-only CACBench v1.0 root (-> /tmp/cacbench_ro)
  --cacbench-v2-src DIR     Optional read-only CACBench v2.0 root (-> /tmp/cacbench_v2_ro)
  --skip-shard-pull         Skip 4-VPS v4.0.5 shard pull/verify
  --skip-maturin            Skip tensorleap_py maturin build
  --skip-teachers           Skip M0/M2a teacher extraction stages
  --smoke-only              Run Step-0 verification + smoke tests only
  --dry-run                 Print commands without executing
EOF
      exit 0
      ;;
    *) die "Unknown argument: $1" ;;
  esac
done

# ---------------------------------------------------------------------------
# Detect Single-GPU Hardware Profile (EOF-draining awk avoids pipefail SIGPIPE 141!)
# ---------------------------------------------------------------------------
command -v "${PYTHON_BIN}" >/dev/null 2>&1 || die "Python not found: ${PYTHON_BIN}"
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found (GPU instance required)"

GPU_CSV="$(nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader | awk 'NR==1{line=$0} END{if (line!="") print line}')"
[[ -n "${GPU_CSV}" ]] || die "Empty nvidia-smi output"
GPU_NAME="$(printf '%s' "${GPU_CSV}" | awk -F',' '{gsub(/^ +| +$/, "", $1); print $1}')"
GPU_CC="$(printf '%s' "${GPU_CSV}" | awk -F',' '{gsub(/^ +| +$/, "", $2); print $2}')"
GPU_MEM_MIB="$(printf '%s' "${GPU_CSV}" | awk -F',' '{gsub(/[^0-9]/, "", $3); print $3}')"
GPU_DRIVER="$(printf '%s' "${GPU_CSV}" | awk -F',' '{gsub(/^ +| +$/, "", $4); print $4}')"
GPU_SM="sm_$(printf '%s' "${GPU_CC}" | tr -d '.')"
DISK_AVAIL_GIB="$(df -BG "${WORK_DIR}" | awk 'NR==2{gsub(/[^0-9]/, "", $4); print $4}')"
RAM_AVAIL_GIB="$(awk '/^MemAvailable:/{printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 0)"

log "Hardware: name='${GPU_NAME}' cc=${GPU_CC} (${GPU_SM}) vram_mib=${GPU_MEM_MIB} driver=${GPU_DRIVER} disk_free_gib=${DISK_AVAIL_GIB} ram_free_gib=${RAM_AVAIL_GIB}"

case "${GPU_SM}" in
  sm_120|sm_121)
    export TENSORLEAP_PREFER_CUDA12="${TENSORLEAP_PREFER_CUDA12:-1}"
    if command -v modinfo >/dev/null 2>&1; then
      NV_LIC="$(modinfo nvidia 2>/dev/null | awk -F':' '/^license:/{if (line=="") {gsub(/^ +| +$/, "", $2); line=$2}} END{if (line!="") print line}' || true)"
      log "Blackwell kernel module license: ${NV_LIC:-unknown}"
      if [[ -n "${NV_LIC}" && "${NV_LIC}" != *MIT* && "${NV_LIC}" != *GPL* ]]; then
        die "Blackwell ${GPU_SM} requires open-source NVIDIA kernel module (nvidia-driver-570-open+), got license='${NV_LIC}'"
      fi
    fi
    ;;
  sm_80)
    # Only prefer CUDA 12 if libcublasLt.so.12 actually exists; Colab A100 uses CUDA 13.0 (sm_80 is unaffected by Blackwell #7165099).
    if [[ -z "${TENSORLEAP_PREFER_CUDA12:-}" ]]; then
      if [[ -f /usr/local/cuda/lib64/libcublasLt.so.12 || -f /usr/lib/x86_64-linux-gnu/libcublasLt.so.12 ]]; then
        export TENSORLEAP_PREFER_CUDA12=1
      else
        export TENSORLEAP_PREFER_CUDA12=0
        export TENSORLEAP_PREFER_CUDA13=1
        if [[ -z "${TENSORLEAP_CUBLAS_DIR:-}" && -d /usr/local/cuda/lib64 ]]; then
          export TENSORLEAP_CUBLAS_DIR=/usr/local/cuda/lib64
        fi
      fi
    fi
    unset TENSORLEAP_ENABLE_FP8 || true
    log "A100 ${GPU_SM} detected: BF16-only mode (FP8 disabled, prefer_cu12=${TENSORLEAP_PREFER_CUDA12}, cublas_dir=${TENSORLEAP_CUBLAS_DIR:-auto})."
    ;;
  *)
    log "WARN: Non-primary SM '${GPU_SM}' detected (primary=sm_120, secondary=sm_80). Proceeding with auto profile."
    ;;
esac

MIN_DISK_GIB="${MIN_DISK_GIB:-150}"
if [[ "${TEXT_ONLY_OOF}" == "1" || ( "${SKIP_SHARD_PULL}" == "1" && "${SKIP_TEACHERS}" == "1" ) ]]; then
  MIN_DISK_GIB=30
fi
if [[ "${DRY_RUN}" != "1" && "${SMOKE_ONLY}" != "1" && "${DISK_AVAIL_GIB}" -lt "${MIN_DISK_GIB}" ]]; then
  die "Insufficient free disk (${DISK_AVAIL_GIB} GiB < ${MIN_DISK_GIB} GiB required)."
fi

# Verify L18 offline guard: forbidden `kernels` package must not be present.
if [[ "${DRY_RUN}" != "1" ]]; then
  "${PYTHON_BIN}" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('kernels') is None else 1)" \
    || die "L18 violation: package 'kernels' is installed. Run: pip uninstall -y kernels"
fi

# ---------------------------------------------------------------------------
# Step-0: Build tensorleap_py + GPU Canaries + Bridge Parity + Preflight + Smoke
# ---------------------------------------------------------------------------
step0_build_and_verify() {
  if stage_done "step0_verify" && [[ "${SMOKE_ONLY}" != "1" ]]; then
    log "Skipping already-completed step0_verify"
    return 0
  fi

  if [[ "${SKIP_MATURIN}" != "1" ]]; then
    command -v maturin >/dev/null 2>&1 || die "maturin not found in PATH"
    mkdir -p "${WORK_DIR}/wheels"
    run_cmd maturin build --release --locked --manifest-path "${REPO_DIR}/tensorleap/py/Cargo.toml" -o "${WORK_DIR}/wheels"
    WHEEL_PATH="$(ls -1t "${WORK_DIR}/wheels"/tensorleap_py-*.whl 2>/dev/null | awk 'NR==1{line=$0} END{if (line!="") print line}' || true)"
    if [[ "${DRY_RUN}" != "1" ]]; then
      [[ -n "${WHEEL_PATH}" && -s "${WHEEL_PATH}" ]] || die "maturin produced no tensorleap_py wheel"
      run_cmd "${PYTHON_BIN}" -m pip install --force-reinstall --no-deps "${WHEEL_PATH}"
    fi
  fi

  # GPU #7165099 BF16 bias=316.0 large-gemm regression canary + profile printout
  log "Running #7165099 BF16 canary (bias=316.0, 4608x3584, M=32, corr>=0.80)..."
  HAS_NATIVE_BRIDGE="0"
  if [[ "${DRY_RUN}" != "1" ]]; then
    "${PYTHON_BIN}" - <<'PY'
import torch
from meguviz_cac.tensorleap_backbone import auto_configure_backbone_for_gpu, configure_blackwell_sm120_safety
assert torch.cuda.is_available(), "CUDA unavailable"
props = torch.cuda.get_device_properties(0)
sm_safety = configure_blackwell_sm120_safety(torch.device("cuda:0"))
hw = auto_configure_backbone_for_gpu(torch.device("cuda:0"))
print(
    f"[step0] GPU={props.name} sm_{props.major}{props.minor} "
    f"backend={hw.get('backend')} precision={hw.get('precision')} "
    f"supports_native_bridge={hw.get('supports_native_bridge')} "
    f"hw_micro_bs={hw.get('micro_bs')} sm120_safety={sm_safety}"
)
try:
    import tensorleap_py as tl
    if hasattr(tl, "detect_gpu_profile"):
        print(f"[step0] tensorleap_py.detect_gpu_profile(0)={tl.detect_gpu_profile(0)}")
except Exception as exc:
    print(f"[step0] tensorleap_py profile note: {exc}")
torch.manual_seed(0)
x = torch.randn(32, 3584, device="cuda:0", dtype=torch.bfloat16)
w = torch.randn(4608, 3584, device="cuda:0", dtype=torch.bfloat16)
b = torch.full((4608,), 316.0, device="cuda:0", dtype=torch.bfloat16)
y_bf16 = torch.nn.functional.linear(x, w, b).float()
y_fp32 = torch.nn.functional.linear(x.float(), w.float(), b.float())
diff_bf16 = (y_bf16 - b.float()).flatten()
diff_fp32 = (y_fp32 - b.float()).flatten()
corr = torch.corrcoef(torch.stack([diff_bf16, diff_fp32]))[0, 1].item()
print(f"[step0] #7165099 BF16 bias=316.0 corr={corr:.6f}")
assert corr >= 0.80 and torch.isfinite(y_bf16).all(), f"#7165099 canary failed: corr={corr}"
PY
    HAS_NATIVE_BRIDGE="$("${PYTHON_BIN}" -c "import torch; from meguviz_cac.tensorleap_backbone import auto_configure_backbone_for_gpu; print('1' if auto_configure_backbone_for_gpu(torch.device('cuda:0')).get('supports_native_bridge') else '0')" || echo 0)"
  else
    HAS_NATIVE_BRIDGE="1"
  fi

  # cuBLASLt Split-K dW canary on sm_120 (15s watchdog; fallback disables Split-K)
  if [[ "${GPU_SM}" == "sm_120" || "${GPU_SM}" == "sm_121" ]]; then
    unset TENSORLEAP_DISABLE_SPLITK || true
    if [[ "${DRY_RUN}" != "1" ]]; then
      OUT_DEF="$(timeout 15 "${PYTHON_BIN}" "${REPO_DIR}/tensorleap/scripts/test_preln_bridge_parity.py" --splitk-probe 2>/dev/null || true)"
      OUT_OFF="$(timeout 15 env TENSORLEAP_DISABLE_SPLITK=1 "${PYTHON_BIN}" "${REPO_DIR}/tensorleap/scripts/test_preln_bridge_parity.py" --splitk-probe 2>/dev/null || true)"
      if ! "${PYTHON_BIN}" - "${OUT_DEF}" "${OUT_OFF}" <<'PY'
import sys
od, oo = sys.argv[1], sys.argv[2]
assert "SPLITK_OK:" in od and "SPLITK_OK:" in oo, f"splitk probe incomplete: def={od!r} off={oo!r}"
nd = float(od.split("SPLITK_OK:", 1)[1].strip().splitlines()[0])
no = float(oo.split("SPLITK_OK:", 1)[1].strip().splitlines()[0])
rel = abs(nd - no) / max(abs(no), 1e-8)
print(f"[step0] Split-K dW probe rel={rel:.2e} (def={nd:.8f}, off={no:.8f})")
assert rel <= 1e-3, f"Split-K dW mismatch rel={rel:.2e}"
PY
      then
        export TENSORLEAP_DISABLE_SPLITK=1
        log "WARN: Split-K dW probe failed/timed out/diverged; exported TENSORLEAP_DISABLE_SPLITK=1"
      else
        log "Split-K dW canary PASS"
      fi
    fi
  fi

  # Native TensorLeap Pre-LN bridge parity gate (mandatory on supported SM; skip on T4/V100 fallback)
  if [[ "${HAS_NATIVE_BRIDGE}" == "1" ]]; then
    run_cmd "${PYTHON_BIN}" "${REPO_DIR}/tensorleap/scripts/test_preln_bridge_parity.py" --require-bridge
  else
    log "Skipping --require-bridge (supports_native_bridge=False on ${GPU_SM})"
  fi

  # Preflight audit (<5s fast + full L32 strict pack verification)
  run_cmd "${PYTHON_BIN}" -m meguviz_cac.preflight_audit_v500_omni --with-l32

  # Lightweight end-to-end smoke checks (<10s each)
  run_cmd env NVIDIA_TF32_OVERRIDE=0 "${PYTHON_BIN}" -m meguviz_cac.train_v500_omni --smoke-test
  run_cmd env NVIDIA_TF32_OVERRIDE=0 "${PYTHON_BIN}" -m meguviz_cac.eval_v500_comprehensive --smoke-test

  # Fail-fast offline asset & runtime dependency checks before full cloud run (#638 §4)
  if [[ "${DRY_RUN}" != "1" && "${SMOKE_ONLY}" != "1" ]]; then
    for req_f in "${VOCAB_JSON}" "${SPLITS_JSON}" "${TEXT_TRAIN_JSONL}" "${TEXT_CAL_JSONL}"; do
      [[ -f "${req_f}" ]] || die "Missing required offline asset: ${req_f}"
    done
    if [[ "${TEXT_ONLY_OOF}" != "1" ]]; then
      [[ -f "${VIDEO_META_BACKFILL}" ]] || die "Missing required offline asset: ${VIDEO_META_BACKFILL}"
    fi
    if [[ "${REBUILD_CHARLM}" != "1" ]]; then
      [[ -f "${CHARLM_BIN}" ]] || die "Missing required offline asset: ${CHARLM_BIN}"
    fi
    if [[ "${TEXT_ONLY_OOF}" != "1" ]]; then
      command -v ffmpeg >/dev/null 2>&1 || die "ffmpeg binary not found in PATH (needed for audio fallback)"
      "${PYTHON_BIN}" -c "import PIL, av" >/dev/null 2>&1 || die "Missing required Python packages: Pillow (PIL) / PyAV (av)"
    fi
    if [[ "${SKIP_TEACHERS}" != "1" && "${TEXT_ONLY_OOF}" != "1" ]]; then
      "${PYTHON_BIN}" -c "import rapidocr, vllm" >/dev/null 2>&1 || die "Missing teacher packages (rapidocr / vllm); set SKIP_TEACHERS=1 if pre-cached"
      if [[ -z "${FIRERED_ENCODER_MODULE}" ]]; then
        log "WARN: FIRERED_ENCODER_MODULE unset; relying on built-in fireredasr2 loader inside v500_teacher_factory"
      fi
    fi
  fi

  mark_done "step0_verify"
}

# ---------------------------------------------------------------------------
# Pull & Verify 4-VPS v4.0.5 Tar Shards (95 tars expected)
# ---------------------------------------------------------------------------
pull_and_verify_v405_shards() {
  if [[ "${SKIP_SHARD_PULL}" == "1" || "${TEXT_ONLY_OOF}" == "1" ]] || stage_done "v405_shards"; then
    log "Skipping v4.0.5 shard pull (SKIP_SHARD_PULL=${SKIP_SHARD_PULL}, TEXT_ONLY_OOF=${TEXT_ONLY_OOF})"
    return 0
  fi

  if [[ -n "${V405_VPS_HOSTS}" ]]; then
    IFS=',' read -r -a HOSTS <<< "${V405_VPS_HOSTS}"
    for h in "${HOSTS[@]}"; do
      h_trim="$(printf '%s' "${h}" | awk '{gsub(/^ +| +$/, "", $0); print}')"
      [[ -n "${h_trim}" ]] || continue
      run_cmd rsync -av --partial --protect-args "${h_trim}:${V405_REMOTE_DIR}/" "${SHARDS_DIR}/"
    done
  else
    log "V405_VPS_HOSTS unset; verifying pre-staged shards in ${SHARDS_DIR}"
  fi

  if [[ "${DRY_RUN}" != "1" ]]; then
    TAR_CNT="$(find "${SHARDS_DIR}" -type f -name '*.tar' | wc -l | awk '{print $1}')"
    log "Found ${TAR_CNT} v4.0.5 .tar shards (expected >= ${EXPECTED_V405_TARS})"
    [[ "${TAR_CNT}" -ge "${EXPECTED_V405_TARS}" ]] || die "Shard count mismatch: ${TAR_CNT} < ${EXPECTED_V405_TARS}"
    if [[ -n "${V405_MANIFEST_SHA}" && -f "${V405_MANIFEST_SHA}" ]]; then
      (cd "${SHARDS_DIR}" && sha256sum -c "${V405_MANIFEST_SHA}")
    fi
  fi
  mark_done "v405_shards"
}

# ---------------------------------------------------------------------------
# M2a 2-Venv Isolated Audio Teacher Extraction + M0/M3 Sequential Teachers
# ---------------------------------------------------------------------------
run_teachers() {
  if [[ "${SKIP_TEACHERS}" == "1" || "${TEXT_ONLY_OOF}" == "1" ]]; then
    log "Skipping teacher factory (SKIP_TEACHERS=${SKIP_TEACHERS}, TEXT_ONLY_OOF=${TEXT_ONLY_OOF})"
    return 0
  fi

  if ! stage_done "teacher_m2a"; then
    PY_QWEN="${VENV_QWEN3ASR}/bin/python"
    PY_FIRERED="${VENV_FIRERED}/bin/python"
    if [[ "${DRY_RUN}" != "1" ]]; then
      if [[ ! -x "${PY_QWEN}" ]]; then
        [[ "${ALLOW_SINGLE_VENV:-0}" == "1" ]] || die "Missing isolated M2a venv Python: ${PY_QWEN} (set ALLOW_SINGLE_VENV=1 to override)"
        PY_QWEN="${PYTHON_BIN}"
      fi
      if [[ ! -x "${PY_FIRERED}" ]]; then
        [[ "${ALLOW_SINGLE_VENV:-0}" == "1" ]] || die "Missing isolated M2a venv Python: ${PY_FIRERED} (set ALLOW_SINGLE_VENV=1 to override)"
        PY_FIRERED="${PYTHON_BIN}"
      fi
    fi
    local gpu_maj="${GPU_CC%%.*}"
    local gpu_min="${GPU_CC#*.}"
    local gpu_gib="$(( (GPU_MEM_MIB + 512) / 1024 ))"
    log "M2a 2-venv runner: qwen3asr='${PY_QWEN}' firered='${PY_FIRERED}'"
    local -a t_meta_arg=()
    [[ -f "${VIDEO_META_BACKFILL}" ]] && t_meta_arg+=(--video-meta-backfill "${VIDEO_META_BACKFILL}")
    local -a fr_mod_arg=()
    [[ -n "${FIRERED_ENCODER_MODULE}" ]] && fr_mod_arg+=(--firered-encoder-module "${FIRERED_ENCODER_MODULE}")
    run_cmd env NVIDIA_TF32_OVERRIDE=0 "${PY_QWEN}" -m meguviz_cac.v500_teacher_factory \
      --mode m2a-qwen3asr --shards-dir "${SHARDS_DIR}" --splits-json "${SPLITS_JSON}" \
      --vocab-path "${VOCAB_JSON}" ${t_meta_arg[@]+"${t_meta_arg[@]}"} \
      --vad-model-path "${VAD_MODEL_DIR}" \
      --model-path "${QWEN3_ASR_DIR}" \
      --vram-gib "${gpu_gib}" --sm-major "${gpu_maj}" --sm-minor "${gpu_min}" \
      --out-dir "${TEACHER_CACHE_DIR}/m2a_qwen3asr"
    clean_shm_stage "m2a-qwen3asr"

    run_cmd env NVIDIA_TF32_OVERRIDE=0 "${PY_FIRERED}" -m meguviz_cac.v500_teacher_factory \
      --mode m2a-firered --shards-dir "${SHARDS_DIR}" --splits-json "${SPLITS_JSON}" \
      --vocab-path "${VOCAB_JSON}" ${t_meta_arg[@]+"${t_meta_arg[@]}"} \
      --model-path "${FIRERED_ASR_DIR}" \
      ${fr_mod_arg[@]+"${fr_mod_arg[@]}"} \
      --vram-gib "${gpu_gib}" --sm-major "${gpu_maj}" --sm-minor "${gpu_min}" \
      --out-dir "${TEACHER_CACHE_DIR}/m2a_firered"
    clean_shm_stage "m2a-firered"
    mark_done "teacher_m2a"
  fi

  local gpu_maj="${GPU_CC%%.*}"
  local gpu_min="${GPU_CC#*.}"
  local gpu_gib="$(( (GPU_MEM_MIB + 512) / 1024 ))"
  local -a t_meta_arg=()
  [[ -f "${VIDEO_META_BACKFILL}" ]] && t_meta_arg+=(--video-meta-backfill "${VIDEO_META_BACKFILL}")
  for tstage in m0-ocr m3-qwen35-fp8 m3-omni m3-gemma4; do
    if stage_done "teacher_${tstage}"; then
      continue
    fi
    local t_subdir="${tstage//-/_}"
    local t_model=""
    local -a t_extra_args=()
    case "${tstage}" in
      m0-ocr) t_model="${PPOCR_DIR}" ;;
      m3-qwen35-fp8) t_model="${QWEN35_FP8_DIR}"; t_extra_args+=(--cot-embedder-path "${COT_EMBEDDER_DIR}") ;;
      m3-omni) t_model="${QWEN3_OMNI_DIR}"; t_extra_args+=(--cot-embedder-path "${COT_EMBEDDER_DIR}") ;;
      m3-gemma4) t_model="${GEMMA4_DIR}"; t_extra_args+=(--cot-embedder-path "${COT_EMBEDDER_DIR}") ;;
    esac
    run_cmd env NVIDIA_TF32_OVERRIDE=0 "${PYTHON_BIN}" -m meguviz_cac.v500_teacher_factory \
      --mode "${tstage}" --shards-dir "${SHARDS_DIR}" --splits-json "${SPLITS_JSON}" \
      --vocab-path "${VOCAB_JSON}" ${t_meta_arg[@]+"${t_meta_arg[@]}"} \
      --model-path "${t_model}" \
      --vram-gib "${gpu_gib}" --sm-major "${gpu_maj}" --sm-minor "${gpu_min}" \
      --out-dir "${TEACHER_CACHE_DIR}/${t_subdir}" \
      ${t_extra_args[@]+"${t_extra_args[@]}"}
    clean_shm_stage "${tstage}"
    mark_done "teacher_${tstage}"
  done
}

# ---------------------------------------------------------------------------
# Sequential Single-GPU Training Stages (stage0 -> m4b)
# ---------------------------------------------------------------------------
run_train_stage() {
  local stg="$1"
  local tf32_flag="$2"
  local stg_steps="${3:-}"
  local stg_qat_steps="${4:-}"
  local stg_lr="${5:-}"
  local explicit_init="${6:-}"
  local done_tag="train_${stg}"
  if [[ "${TEXT_ONLY_OOF}" == "1" && ( "${stg}" == "m3b-sys2" || "${stg}" == "m4b-calib-meta" ) ]]; then
    done_tag="train_${stg}_text_only"
  fi
  if stage_done "${done_tag}"; then
    # Consume global INIT_CKPT even when skipping a completed stage so resume NEVER wipes upstream handoff_*.pt!
    if [[ -z "${explicit_init}" && -n "${INIT_CKPT}" ]]; then
      log "Clearing global INIT_CKPT on already-completed ${done_tag}; downstream stages chain via handoff_*.pt"
      INIT_CKPT=""
    fi
    log "Skipping already-completed ${done_tag}"
    return 0
  fi
  # Consume global INIT_CKPT STRICTLY ONCE on the first executed stage so downstream
  # stages chain via handoff_*.pt instead of wiping upstream weights!
  local stg_init="${explicit_init}"
  local used_global_init="0"
  if [[ -z "${stg_init}" && -n "${INIT_CKPT}" ]]; then
    stg_init="${INIT_CKPT}"
    used_global_init="1"
  fi
  local stg_bs="${BATCH_SIZE}"
  if [[ "${stg}" == "stage0-pretrain" && "${FRESH_TEXT_BASIN}" == "1" ]]; then
    if [[ -n "${STAGE0_BATCH_SIZE:-}" ]]; then
      stg_bs="${STAGE0_BATCH_SIZE}"
    elif [[ "${GPU_MEM_MIB}" -ge 75000 ]]; then
      stg_bs="256"
    fi
  elif [[ "${stg}" == "m1-text" ]]; then
    if [[ -n "${M1_BATCH_SIZE}" ]]; then
      stg_bs="${M1_BATCH_SIZE}"
    elif [[ "${GPU_MEM_MIB}" -ge 75000 ]]; then
      stg_bs="256"
    elif [[ "${GPU_MEM_MIB}" -ge 38000 && "${BATCH_SIZE}" -lt 128 ]]; then
      # Keep micro_bs=128 default (with grad_accum=2 -> eff_bs=256) to stay OOM-safe across 4 concurrent L=512 graphs
      stg_bs="128"
    fi
  fi
  local -a extra_train_args=()
  extra_train_args+=(--lardo-plan "${LARDO_PLAN}")
  # Forward Gap-B CACBench ID holdout to ALL stages (m1, r0, m3a, m3b cal+meta OOF!)
  if [[ -n "${CACBENCH_ID_HOLDOUT}" ]]; then
    extra_train_args+=(--cacbench-id-holdout "${CACBENCH_ID_HOLDOUT}")
  fi
  if [[ -n "${ZCA_REF_CKPT}" && ( "${stg}" == "stage0-pretrain" || "${stg}" == "m1-text" || "${stg}" == "m2a-audio" || "${stg}" == "m2b-vision" ) ]]; then
    if [[ "${DRY_RUN}" != "1" && ! -f "${ZCA_REF_CKPT}" ]]; then
      die "ZCA_REF_CKPT not found: ${ZCA_REF_CKPT}"
    fi
    extra_train_args+=(--zca-ref-ckpt "${ZCA_REF_CKPT}")
  fi
  if [[ "${FRESH_TEXT_BASIN}" == "1" && ( "${stg}" == "stage0-pretrain" || "${stg}" == "m1-text" ) ]]; then
    extra_train_args+=(--fresh-text-basin)
  fi
  if [[ -n "${ENGRAM_DROP:-}" && "${stg}" == "m1-text" ]]; then
    extra_train_args+=(--engram-drop "${ENGRAM_DROP}")
  fi
  if [[ "${FREEZE_PROMO_G4:-0}" == "1" && "${stg}" == "m1-text" ]]; then
    extra_train_args+=(--freeze-promo-g4)
  fi
  if [[ -n "${DUAL_KD_CKPT:-}" && "${stg}" == "m1-text" ]]; then
    if [[ "${DRY_RUN}" != "1" && ! -f "${DUAL_KD_CKPT}" ]]; then
      die "DUAL_KD_CKPT not found: ${DUAL_KD_CKPT}"
    fi
    extra_train_args+=(--dual-kd-ckpt "${DUAL_KD_CKPT}")
  fi
  if [[ "${stg}" == "stage0-pretrain" || "${stg}" == "m1-text" ]]; then
    if [[ -n "${TEACHER_NPZ_DIR}" ]]; then
      if [[ "${DRY_RUN}" != "1" ]]; then
        local -a _tdirs=()
        local _td _td_trim _tdir_cnt=0
        IFS=',' read -r -a _tdirs <<< "${TEACHER_NPZ_DIR}"
        for _td in "${_tdirs[@]}"; do
          _td_trim="$(printf '%s' "${_td}" | awk '{gsub(/^ +| +$/, "", $0); print}')"
          [[ -n "${_td_trim}" ]] || continue
          if [[ ! -d "${_td_trim}" && ! -f "${_td_trim}" ]]; then
            die "TEACHER_NPZ_DIR entry not found: ${_td_trim} (from '${TEACHER_NPZ_DIR}'; refusing silent teacher bridge drop!)"
          fi
          _tdir_cnt=$((_tdir_cnt + 1))
        done
        [[ "${_tdir_cnt}" -gt 0 ]] || die "TEACHER_NPZ_DIR is empty after comma split: '${TEACHER_NPZ_DIR}'"
      fi
      extra_train_args+=(--teacher-npz-dir "${TEACHER_NPZ_DIR}")
    fi
  fi
  if [[ "${stg}" == "m1-text" ]]; then
    extra_train_args+=(--specialist-steps "${SPECIALIST_STEPS}")
    if [[ "${RESET_TOK_SIDE_8_19}" == "1" ]]; then
      extra_train_args+=(--reset-tok-side-8-19)
    fi
    if [[ -n "${M1A_CKPT_EVERY:-}" ]]; then
      extra_train_args+=(--m1a-ckpt-every "${M1A_CKPT_EVERY}")
    fi
    if [[ -n "${M1A_CHUNK_STEPS:-}" && "${M1A_CHUNK_STEPS}" != "0" ]]; then
      extra_train_args+=(--m1a-chunk-steps "${M1A_CHUNK_STEPS}")
    fi
    if [[ "${ENABLE_DRIVE_SYNC}" == "1" && "${DRY_RUN}" != "1" ]]; then
      extra_train_args+=(--drive-sync-dir "${DRIVE_RUN_DIR}")
    fi
  fi
  if [[ "${stg}" == "m2b-vision" && "${OCR_ADAPTER_ONLY}" == "1" ]]; then
    extra_train_args+=(--ocr-adapter-only)
  fi
  if [[ "${stg}" == "m3a-omni" ]]; then
    if [[ "${RESET_OMNI_LORA}" == "1" ]]; then
      extra_train_args+=(--reset-omni-lora)
    fi
    if [[ -n "${M3A_REF_CKPT}" ]]; then
      if [[ "${DRY_RUN}" != "1" && ! -f "${M3A_REF_CKPT}" ]]; then
        die "M3A_REF_CKPT not found: ${M3A_REF_CKPT}"
      fi
      extra_train_args+=(--m3a-ref-ckpt "${M3A_REF_CKPT}")
    fi
    if [[ -n "${M3A_REF_CKPT}" || ( "${M3A_FLOOR_SEL}" != "0" && "${M3A_FLOOR_SEL}" != "0.0" ) ]]; then
      extra_train_args+=(--m3a-floor-sel "${M3A_FLOOR_SEL}" --m3a-max-steps "${M3A_MAX_STEPS}")
    fi
  fi
  if [[ "${stg}" == "m3b-sys2" && "${TEXT_ONLY_OOF}" == "1" ]]; then
    extra_train_args+=(--text-only-oof)
  fi
  if [[ "${WARM_START}" == "1" ]]; then
    extra_train_args+=(--warm-start)
  fi
  if [[ "${stg}" == "m4b-calib-meta" ]]; then
    extra_train_args+=(--calib-oof-npz "${CALIB_OOF_NPZ:-${WORK_DIR}/calib_oof_v500.npz}")
  fi
  if [[ -n "${stg_init}" ]]; then
    extra_train_args+=(--init-ckpt "${stg_init}")
  fi
  if [[ -n "${stg_steps}" ]]; then
    extra_train_args+=(--steps "${stg_steps}")
  fi
  if [[ -n "${stg_qat_steps}" ]]; then
    extra_train_args+=(--qat-steps "${stg_qat_steps}")
  fi
  if [[ -n "${stg_lr}" ]]; then
    extra_train_args+=(--lr "${stg_lr}")
  fi
  if [[ "${RESUME}" == "1" ]]; then
    extra_train_args+=(--resume)
  fi
  if [[ -n "${TEXT_CF_JSONL}" && -f "${TEXT_CF_JSONL}" ]]; then
    extra_train_args+=(--text-cf-jsonl "${TEXT_CF_JSONL}")
  fi
  if [[ -n "${TEXT_META_JSONL}" && -f "${TEXT_META_JSONL}" ]]; then
    extra_train_args+=(--text-meta-jsonl "${TEXT_META_JSONL}")
  fi
  if [[ -f "${VIDEO_META_BACKFILL}" ]]; then
    extra_train_args+=(--video-meta-backfill "${VIDEO_META_BACKFILL}")
  fi
  local drive_env_val=""
  if [[ "${ENABLE_DRIVE_SYNC}" == "1" && "${DRY_RUN}" != "1" ]]; then
    drive_env_val="${DRIVE_RUN_DIR}"
  fi
  local stg_rc=0
  run_cmd env "NVIDIA_TF32_OVERRIDE=${tf32_flag}" "MEGUVIZ_DRIVE_SYNC_DIR=${drive_env_val}" "${PYTHON_BIN}" -m meguviz_cac.train_v500_omni \
    --stage "${stg}" \
    --work-dir "${WORK_DIR}" \
    --shards-dir "${SHARDS_DIR}" \
    --splits-json "${SPLITS_JSON}" \
    --text-train-jsonl "${TEXT_TRAIN_JSONL}" \
    --text-cal-jsonl "${TEXT_CAL_JSONL}" \
    --vocab-path "${VOCAB_JSON}" \
    --charlm-path "${CHARLM_BIN}" \
    --mmbert-dir "${MMBERT_DIR}" \
    --radio-v4-dir "${RADIO_V4_DIR}" \
    --siglip2-dir "${SIGLIP2_DIR}" \
    --eval-every "${EVAL_EVERY}" \
    --batch-size "${stg_bs}" \
    --num-workers "${NUM_WORKERS}" \
    --teacher-cache-dir "${TEACHER_CACHE_DIR}" \
    --out-dir "${OUT_BUNDLE_DIR}" \
    --min-save-step "${MIN_SAVE_STEP}" \
    ${extra_train_args[@]+"${extra_train_args[@]}"} || stg_rc=$?
  if [[ "${stg_rc}" -eq 42 ]]; then
    if [[ "${ENABLE_DRIVE_SYNC}" == "1" && "${DRY_RUN}" != "1" ]]; then
      for f_br in "${WORK_DIR}"/bridge_8t_aligned_*.npz "${WORK_DIR}"/bridge_8t_aligned_*.audit.json; do
        if [[ -f "${f_br}" && ! -f "${DRIVE_RUN_DIR}/$(basename "${f_br}")" ]]; then
          atomic_copy_file "${f_br}" "${DRIVE_RUN_DIR}/$(basename "${f_br}")"
        fi
      done
    fi
    log "Chunk checkpoint saved cleanly (rc=42) for ${stg}; exiting 42 for fresh foreground token renewal"
    exit 42
  fi
  if [[ "${stg_rc}" -ne 0 ]]; then
    exit "${stg_rc}"
  fi
  if [[ "${used_global_init}" == "1" ]]; then
    log "Global INIT_CKPT consumed by ${stg}; downstream stages will chain via handoff_*.pt"
    INIT_CKPT=""
  fi
  clean_shm_stage "${done_tag}"
  mark_done "${done_tag}"
  if [[ -n "${STOP_AFTER_STAGE:-}" && "${stg}" == "${STOP_AFTER_STAGE}" ]]; then
    log "STOP_AFTER_STAGE=${STOP_AFTER_STAGE} reached cleanly; exiting 0 for next foreground chunk"
    exit 0
  fi
}

# ---------------------------------------------------------------------------
# Final Comprehensive Release Evaluation (FP32, Atomic /tmp/cacbench_ro)
# ---------------------------------------------------------------------------
run_final_eval() {
  local eval_tag="eval_final"
  if [[ "${TEXT_ONLY_OOF}" == "1" ]]; then
    eval_tag="eval_final_text_only"
  fi
  if stage_done "${eval_tag}"; then
    log "Skipping already-completed ${eval_tag}"
    return 0
  fi
  local zip_path="${OUT_BUNDLE_DIR}/meguviz_cac_v500_bootable.zip"
  local out_json="${OUT_BUNDLE_DIR}/eval_v500_comprehensive.json"
  local -a extra_args=()
  if [[ "${TEXT_ONLY_OOF}" != "1" ]]; then
    extra_args+=(--video-shards-dir "${SHARDS_DIR}" --video-splits-json "${SPLITS_JSON}")
  else
    log "Phase-A pure-text eval (TEXT_ONLY_OOF=1): omitting --video-shards-dir (certifying 18-file ZIP, 6/6 ONNX, cal_cert, dual CACBench v1+v2)"
  fi
  [[ -n "${CAL_CERT_JSON}" ]] && extra_args+=(--cal-cert "${CAL_CERT_JSON}")
  [[ -n "${TEXT_CAL_JSONL}" && -f "${TEXT_CAL_JSONL}" ]] && extra_args+=(--text-cal-jsonl "${TEXT_CAL_JSONL}")
  [[ -f "${VIDEO_META_BACKFILL}" ]] && extra_args+=(--video-meta-backfill "${VIDEO_META_BACKFILL}")
  [[ -n "${TEXT_TRAIN_VIDS}" && -f "${TEXT_TRAIN_VIDS}" ]] && extra_args+=(--text-train-vids "${TEXT_TRAIN_VIDS}")
  [[ -n "${REF_BY_UP_JSON}" && -f "${REF_BY_UP_JSON}" ]] && extra_args+=(--ref-by-up-json "${REF_BY_UP_JSON}")
  if [[ -n "${CACBENCH_SRC}" ]]; then
    if [[ "${DRY_RUN}" != "1" && ! -d "${CACBENCH_SRC}" ]]; then
      die "CACBENCH_SRC directory not found: ${CACBENCH_SRC}"
    fi
    extra_args+=(--cacbench-src "${CACBENCH_SRC}")
  fi
  if [[ -n "${CACBENCH_V2_SRC}" ]]; then
    if [[ "${DRY_RUN}" != "1" && ! -d "${CACBENCH_V2_SRC}" ]]; then
      die "CACBENCH_V2_SRC directory not found: ${CACBENCH_V2_SRC}"
    fi
    extra_args+=(--cacbench-v2-src "${CACBENCH_V2_SRC}")
  fi
  # Omit --vocab-path / --charlm-path so eval_v500_comprehensive validates the self-contained
  # bili_zero_unk_wp_v500_12k.json & charlm_v500.bin actually packed inside the bootable ZIP!
  run_cmd env NVIDIA_TF32_OVERRIDE=0 "${PYTHON_BIN}" -m meguviz_cac.eval_v500_comprehensive \
    --zip-path "${zip_path}" \
    --max-eval-items "${MAX_EVAL_ITEMS}" \
    --backend "${EVAL_BACKEND}" \
    --out-json "${out_json}" \
    ${extra_args[@]+"${extra_args[@]}"}
  mark_done "${eval_tag}"
}

write_completion_receipt() {
  local receipt="${WORK_DIR}/RUN_COMPLETE.json"
  local zip_path="${OUT_BUNDLE_DIR}/meguviz_cac_v500_bootable.zip"
  local eval_json="${OUT_BUNDLE_DIR}/eval_v500_comprehensive.json"
  if [[ "${DRY_RUN}" != "1" ]]; then
    "${PYTHON_BIN}" - "${receipt}" "${zip_path}" "${eval_json}" "${GPU_SM}" "${GPU_NAME}" "${GPU_DRIVER}" "${SMOKE_ONLY}" <<'PY'
import hashlib, json, pathlib, sys, time
receipt_p, zip_p, eval_p, sm, gname, drv, smoke = sys.argv[1:8]
def sha256_file(p):
    fp = pathlib.Path(p)
    if not fp.is_file():
        return None
    h = hashlib.sha256()
    with fp.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()
data = {
    "pipeline": "meguviz_cac_v500_omni_cloud",
    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "gpu_name": gname,
    "gpu_sm": sm,
    "driver_version": drv,
    "smoke_only": smoke == "1",
    "bundle_zip_sha256": sha256_file(zip_p),
    "eval_json_sha256": sha256_file(eval_p),
    "sentinels_dir": str(pathlib.Path(receipt_p).parent / "sentinels"),
}
pathlib.Path(receipt_p).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
print(f"[done] Wrote {receipt_p}")
PY
  fi
  clean_shm_stage "final"
  sync_to_drive "final"
  log "=== RUN_COMPLETE ==="
  log "IMPORTANT (L24): Download & verify deliverables locally, then IMMEDIATELY stop the GPU instance:"
  if [[ -n "${COMPSHARE_INSTANCE_ID}" ]]; then
    log "  compshare --json instance stop --id ${COMPSHARE_INSTANCE_ID}"
  else
    log "  compshare --json instance stop --id <INSTANCE_ID>"
  fi
}

# ---------------------------------------------------------------------------
# Main Foreground Execution
# ---------------------------------------------------------------------------
log "Starting MeguvizCAC v5.0.0 Cloud Pipeline (repo=${REPO_DIR}, work=${WORK_DIR}, drive=${DRIVE_RUN_DIR}, smoke_only=${SMOKE_ONLY}, dry_run=${DRY_RUN})"
restore_from_drive
step0_build_and_verify

if [[ "${SMOKE_ONLY}" == "1" ]]; then
  write_completion_receipt
  exit 0
fi

pull_and_verify_v405_shards
run_teachers

# Auto-enable Plan-B warm-start guards when --init-ckpt, --warm-start, or --zca-ref-ckpt is active ([ARB-3], #790, [P0-OMNI-B8-1]):
# - Under FRESH_TEXT_BASIN=1 + ZCA_REF_CKPT=tpv3.zip, b1_text runs fresh stage0+m1 (SKIP_STAGE0=0) while b2..b5 are
#   warm-grafted from tpv3 ([P0-NEON-1]), locking SKIP_M2B=1 (auto-triggering 150st m2b --ocr-adapter-only), RESET_OMNI_LORA=1, m2a=250st, m3a=1200st!
if [[ -n "${INIT_CKPT}" || "${WARM_START}" == "1" || -n "${ZCA_REF_CKPT}" ]]; then
  WARM_START="1"
  if [[ "${FRESH_TEXT_BASIN}" != "1" ]]; then
    [[ "${SKIP_STAGE0}" == "0" ]] && SKIP_STAGE0="1"
  fi
  [[ "${SKIP_M2B}" == "0" ]] && SKIP_M2B="1"
  [[ -z "${RESET_OMNI_LORA}" ]] && RESET_OMNI_LORA="1"
  log "Plan-B warm-start active (init='${INIT_CKPT}'): WARM_START=1 FRESH_TEXT_BASIN=${FRESH_TEXT_BASIN} SKIP_STAGE0=${SKIP_STAGE0} SKIP_M2B=${SKIP_M2B} RESET_TOK_SIDE_8_19=${RESET_TOK_SIDE_8_19} RESET_OMNI_LORA=${RESET_OMNI_LORA} TEXT_ONLY_OOF=${TEXT_ONLY_OOF} LARDO_PLAN=${LARDO_PLAN}"
fi
[[ -z "${RESET_OMNI_LORA}" ]] && RESET_OMNI_LORA="0"

# Optional remote rebuild of high-capacity charlm_v500.bin (~490 KB < 1024 KiB) strictly from quarantined train corpus
if [[ "${REBUILD_CHARLM}" == "1" ]]; then
  local_charlm_out="${WORK_DIR}/charlm_v500_rebuilt.bin"
  if ! stage_done "rebuild_charlm" || [[ "${DRY_RUN}" != "1" && ! -s "${local_charlm_out}" ]]; then
    local_cb_arg=()
    [[ -n "${CACBENCH_ID_HOLDOUT}" ]] && local_cb_arg+=(--cacbench-id-holdout "${CACBENCH_ID_HOLDOUT}")
    run_cmd "${PYTHON_BIN}" -m meguviz_cac.v500_firewall_and_data \
      --rebuild-charlm \
      --text-train-jsonl "${TEXT_TRAIN_JSONL}" \
      --splits-json "${SPLITS_JSON}" \
      --video-meta-backfill "${VIDEO_META_BACKFILL}" \
      ${local_cb_arg[@]+"${local_cb_arg[@]}"} \
      --out-charlm "${local_charlm_out}"
    if [[ "${DRY_RUN}" != "1" && ! -s "${local_charlm_out}" ]]; then
      die "rebuild_charlm failed: output file missing or empty (${local_charlm_out})"
    fi
    mark_done "rebuild_charlm"
  fi
  if [[ "${DRY_RUN}" == "1" || -s "${local_charlm_out}" ]]; then
    CHARLM_BIN="${local_charlm_out}"
    log "Using rebuilt high-capacity CharLM: ${CHARLM_BIN}"
  fi
fi

# Precompute warm-start polish defaults cleanly (zero nested quotes)
m2a_def_steps=""
m3a_def_steps=""
if [[ "${WARM_START}" == "1" ]]; then
  m2a_def_steps="250"
  m3a_def_steps="1200"
fi

# Strict zero-drift stage order:
#   stage0-pretrain -> m1-text -> r0-distill -> m2a-audio -> m2b-vision (skipped on Peak warm-start)
#   -> m3a-omni -> m4a-lardo-qat -> m3b-sys2 -> m4b-calib-meta (TF32=0) -> eval+cacbench(v1+v2)
# Never broadcast global STEPS/QAT_STEPS/LR/INIT_CKPT blindly across heterogeneous stages.
if [[ "${SKIP_STAGE0}" != "1" ]]; then
  if [[ "${FRESH_TEXT_BASIN}" == "1" ]]; then
    run_train_stage "stage0-pretrain" "1" "${STAGE0_STEPS:-3200}" "" "${STAGE0_LR:-3.0e-4}" "${STAGE0_INIT_CKPT:-}"
  else
    run_train_stage "stage0-pretrain" "1" "${STAGE0_STEPS:-}" "" "${STAGE0_LR:-}" "${STAGE0_INIT_CKPT:-}"
  fi
else
  log "Skipping stage0-pretrain (SKIP_STAGE0=1; warm-starting directly into m1-text)"
fi
if [[ "${SKIP_M1}" != "1" ]]; then
  if [[ "${FRESH_TEXT_BASIN}" == "1" ]]; then
    run_train_stage "m1-text" "1" "${M1_STEPS:-${STEPS:-7200}}" "${M1_QAT_STEPS:-800}" "${M1_LR:-${LR:-1.4e-4}}" "${M1_INIT_CKPT:-}"
  else
    run_train_stage "m1-text" "1" "${M1_STEPS:-${STEPS:-4000}}" "${M1_QAT_STEPS:-800}" "${M1_LR:-${LR:-5.5e-5}}" "${M1_INIT_CKPT:-}"
  fi
else
  log "Skipping m1-text (SKIP_M1=1)"
fi
if [[ "${SKIP_R0}" != "1" ]]; then
  run_train_stage "r0-distill" "1" "${R0_STEPS:-800}" "" "${R0_LR:-}" "${R0_INIT_CKPT:-}"
else
  log "Skipping r0-distill (SKIP_R0=1)"
fi
if [[ "${TEXT_ONLY_OOF}" != "1" ]]; then
  run_train_stage "m2a-audio" "1" "${M2A_STEPS:-${m2a_def_steps}}" "" "${M2A_LR:-}" "${M2A_INIT_CKPT:-}"
  # Conditional m2b-vision (#790):
  # - Explicit --ocr-adapter-only always runs m2b-vision --ocr-adapter-only (freezing QARepVgg stem/s1..s4)
  # - On warm-start (auto SKIP_M2B=1, unless explicit --skip-m2b), inspect zca_align_receipt.json:
  #   if procrustes_mean_cos_after < M2B_OCR_COS_THR (0.98), auto-trigger m2b --ocr-adapter-only (150st)
  run_m2b_ocr_auto="0"
  if [[ "${OCR_ADAPTER_ONLY}" != "1" && "${SKIP_M2B}" == "1" && "${EXPLICIT_SKIP_M2B}" != "1" ]]; then
    zca_rcpt="${ZCA_ALIGN_RECEIPT:-${WORK_DIR}/zca_align_receipt.json}"
    if [[ "${DRY_RUN}" != "1" && -f "${zca_rcpt}" ]]; then
      zca_check_out="$("${PYTHON_BIN}" - "${zca_rcpt}" "${M2B_OCR_COS_THR}" <<'PY'
import json, sys
p, thr = sys.argv[1], float(sys.argv[2])
try:
    d = json.loads(open(p, encoding="utf-8").read())
    cos = float(d.get("procrustes_mean_cos_after", d.get("cos_after", 1.0)))
    print(f"{'1' if cos < thr else '0'} {cos:.6f}")
except Exception:
    print("0 1.000000")
PY
)"
      run_m2b_ocr_auto="$(printf '%s' "${zca_check_out}" | awk '{print $1}')"
      zca_cos_val="$(printf '%s' "${zca_check_out}" | awk '{print $2}')"
      if [[ "${run_m2b_ocr_auto}" == "1" ]]; then
        log "ZCA receipt (${zca_rcpt}) procrustes_mean_cos_after=${zca_cos_val} < ${M2B_OCR_COS_THR}; auto-triggering m2b-vision --ocr-adapter-only"
      else
        log "ZCA receipt (${zca_rcpt}) procrustes_mean_cos_after=${zca_cos_val} >= ${M2B_OCR_COS_THR}; skipping m2b-vision OCR adapt"
      fi
    fi
  fi
  if [[ "${OCR_ADAPTER_ONLY}" == "1" || "${run_m2b_ocr_auto}" == "1" ]]; then
    prev_ocr_flag="${OCR_ADAPTER_ONLY}"
    OCR_ADAPTER_ONLY="1"
    run_train_stage "m2b-vision" "1" "${M2B_STEPS:-${M2B_OCR_STEPS}}" "" "${M2B_LR:-}" "${M2B_INIT_CKPT:-}"
    OCR_ADAPTER_ONLY="${prev_ocr_flag}"
  elif [[ "${SKIP_M2B}" != "1" ]]; then
    run_train_stage "m2b-vision" "1" "${M2B_STEPS:-}" "" "${M2B_LR:-}" "${M2B_INIT_CKPT:-}"
  else
    log "Skipping m2b-vision (SKIP_M2B=1; preserving Peak IEEE-FP32 folded QARepVgg, avoiding iREPA dead-grad)"
  fi
  run_train_stage "m3a-omni" "1" "${M3A_STEPS:-${m3a_def_steps}}" "" "${M3A_LR:-}" "${M3A_INIT_CKPT:-}"
  run_train_stage "m4a-lardo-qat" "1" "${M4A_STEPS:-}" "${M4A_QAT_STEPS:-${QAT_STEPS:-400}}" "${M4A_LR:-}" "${M4A_INIT_CKPT:-}"
else
  log "Phase-A pure-text mode (TEXT_ONLY_OOF=1): skipping m2a-audio, m2b-vision, m3a-omni, m4a-lardo-qat"
fi
# Strict FP32 / TF32=0 for m3b-sys2 OOF cache & m4b BN-fold/calib/Meta/export CUDA==ONNX parity!
run_train_stage "m3b-sys2" "0" "${M3B_STEPS:-}" "" "${M3B_LR:-}" "${M3B_INIT_CKPT:-}"
run_train_stage "m4b-calib-meta" "0" "" "" "" "${M4B_INIT_CKPT:-}"

run_final_eval
write_completion_receipt
