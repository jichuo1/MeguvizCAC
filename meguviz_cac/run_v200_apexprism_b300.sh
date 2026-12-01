#!/usr/bin/env bash
# MeguvizCAC v2.0-ApexPrism (NVIDIA B300 288GB) End-to-End 6-Stage Geometric Smoothing Prism Pipeline
# Plan B (Extreme-Ceiling 16T 340B+ -> 35B MoE + 8B Full-FT -> 1.8B -> 568M Bidir -> 102M+140M -> 5MB Nano & 9.5MB Pro)
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORK_DIR="${WORK_DIR:-/workspace/v200_apexprism}"
DATA_DIR="${DATA_DIR:-${WORK_DIR}/inputs}"
HF_CACHE="${HF_CACHE:-/workspace/hf_cache}"

# --- Required Minimum Inputs (~150 MB from Drive + optional 18 MB 14T .npz + neighbor new data!) ---
BASE_POOL="${BASE_POOL:-${DATA_DIR}/v182_superteacher_14t_mined_pool.jsonl.gz}"
CAL_VIDGUARD="${CAL_VIDGUARD:-${DATA_DIR}/v180_cal_vidguard_40k.jsonl.gz}"
CHARLM_CACHE="${CHARLM_CACHE:-${DATA_DIR}/shared_oof_charlm_v161.pkl}"
OLD_14T_NPZ_DIR="${OLD_14T_NPZ_DIR:-${DATA_DIR}/old_14t_npz}"
NEW_LABELED_DIR="${NEW_LABELED_DIR:-${DATA_DIR}/new_labeled}"
NEW_UNLABELED_DIR="${NEW_UNLABELED_DIR:-${DATA_DIR}/new_unlabeled}"

# Stage 5 local legacy corpus dirs (inside repo or DATA_DIR; falls back cleanly to REPO_DIR/data)
SIBLING_DIR="${SIBLING_DIR:-${DATA_DIR}/sibling_data}"
GOLD_V2_DIR="${GOLD_V2_DIR:-${DATA_DIR}/gold_v2}"
WAVE3_DIR="${WAVE3_DIR:-${DATA_DIR}/wave3}"
V11_DATA_DIR="${V11_DATA_DIR:-${DATA_DIR}/v11_data}"
V07_TOK="${V07_TOK:-${REPO_DIR}/models/bili_picky_bpe_12k.json}"

# --- Feature Toggles ---
RUN_STAGE0_NEW_MOES="${RUN_STAGE0_NEW_MOES:-1}"   # 1: Train Hunyuan-A13B (80B) + Qwen3.5-35B-A3B -> 16T 340B+
RUN_STAGE1_MOE35B="${RUN_STAGE1_MOE35B:-1}"       # 1: Stage 1A Qwen3.5-35B-A3B hybrid_moe Ultra-Server
RUN_STAGE4_MMBERT="${RUN_STAGE4_MMBERT:-1}"       # 1: Stage 4B mmBERT-small 140M multilingual light bridge
BUILD_PRO_RTD12="${BUILD_PRO_RTD12:-1}"           # 1: Also build v2.0.0-Pro-RTD12 (<= 9.50 MiB, 12L ELECTRA)
PRUNE_HF_CACHE="${PRUNE_HF_CACHE:-1}"             # 1: Free 161GB/72GB/16GB HF hub caches right after each giant stage finishes!
PY="${PY:-python3}"

export HF_HOME="${HF_CACHE}"
export HF_HUB_CACHE="${HF_CACHE}/hub"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "${WORK_DIR}" "${HF_CACHE}"
cd "${REPO_DIR}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

# Auto-install/upgrade lightweight deps + transformers >= 5.22 + hf_transfer on external rented Linux B300 containers
if ! "${PY}" -c "
import onnx, onnxruntime, onnxscript, tokenizers, scipy, sklearn, transformers
v = tuple(int(x) for x in transformers.__version__.split('.')[:2])
assert v >= (5, 22), f'Need transformers >= 5.22, got {transformers.__version__}'
" >/dev/null 2>&1; then
  echo "[v2.0-ApexPrism] Installing/upgrading transformers>=5.22, hf_transfer, onnx, onnxruntime, tokenizers..."
  pip install -q -U "transformers>=5.22.0" hf_transfer accelerate safetensors onnx onnxruntime onnxscript tokenizers scipy scikit-learn
fi

_prune_hf_repo() {
  local repo_dir_name="$1"
  if [[ "${PRUNE_HF_CACHE}" == "1" ]] && [[ -d "${HF_HUB_CACHE}/${repo_dir_name}" ]]; then
    echo "[v2.0-DiskGuard] Pruning finished HF cache ${repo_dir_name}..."
    rm -rf "${HF_HUB_CACHE}/${repo_dir_name}"
  fi
}

echo "================================================================================"
echo "[v2.0-ApexPrism B300] Environment & Hardware Preflight"
echo "================================================================================"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h "${WORK_DIR}" "${HF_CACHE}" | uniq
"${PY}" -c "
import torch, transformers, onnxruntime
print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| BF16:', torch.cuda.is_bf16_supported())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | VRAM: {p.total_memory/1e9:.1f} GB | CC: sm_{p.major}{p.minor}')
print('Transformers:', transformers.__version__, '| ORT:', onnxruntime.__version__)
"

for req_f in "${BASE_POOL}" "${CAL_VIDGUARD}"; do
  if [[ ! -f "${req_f}" ]]; then
    echo "ERROR: Missing required input file: ${req_f}" >&2
    exit 1
  fi
done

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
  "${PY}" -m meguviz_cac.train_v180_superteacher \
    --master-train-pool "${MASTER_POOL}" \
    --cal-vidguard "${CAL_VIDGUARD}" \
    --out-dir "${S0_DIR}" \
    --ckpt-dir "${S0_CKPT}" \
    --teachers "hunyuan_a13b_moe,qwen35_35b_a3b" \
    --epochs 1 --epoch-size 96000 --max-len 384 --head-len 256 \
    --resume --skip-export-pool
  # Hunyuan-80B (~161 GB) is no longer needed after Stage 0 .npz scores are saved!
  _prune_hf_repo "models--tencent--Hunyuan-A13B-Instruct"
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
  "${PY}" -m meguviz_cac.train_v200_prism_stage \
    --stage-name "stage1a_ultra_35b_a3b" \
    --backbone "qwen35_35b_a3b" \
    --ft-mode "hybrid_moe" --lora-r 128 \
    --in-pool "${S0_POOL}" \
    --cal-vidguard "${CAL_VIDGUARD}" \
    --stage0-z-matrix "${S0_ZMAT}" \
    --out-dir "${S1_DIR}" \
    --epochs 1 --epoch-size 0 --max-len 384 --head-len 256 \
    --min-anchor-w 0.50 --max-stage-beta 0.50 --resume
  S1_ANCHORS+=("${S1_DIR}/stage1a_ultra_35b_a3b_scores.npz")
  S1B_IN_POOL="${S1_DIR}/stage1a_ultra_35b_a3b_pool.jsonl.gz"
  S1B_IN_EMB_ARGS=(--in-emb64-npy "${S1_DIR}/stage1a_ultra_35b_a3b_emb64.npy")
  # Free 72 GB Qwen3.5-35B-A3B HF cache before loading 8B Full-FT
  _prune_hf_repo "models--Qwen--Qwen3.5-35B-A3B"
fi

S1B_MINE_ARGS=()
if [[ -f "${UNLAB_POOL}" ]]; then
  S1B_MINE_ARGS=(--mine-unlabeled-pool "${UNLAB_POOL}" --max-mined-easy-humans 100000)
fi
S1B_ANC_ARGS=()
if [[ ${#S1_ANCHORS[@]} -gt 0 ]]; then
  S1B_ANC_ARGS=(--anchor-scores-npz "${S1_ANCHORS[@]}")
fi

"${PY}" -m meguviz_cac.train_v200_prism_stage \
  --stage-name "stage1b_ultra_qwen3_emb_8b" \
  --backbone "qwen3_embedding_8b" \
  --ft-mode "full" --backbone-lr 1.6e-5 --head-lr 2.0e-4 --llrd 0.92 --no-grad-ckpt \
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
  --ft-mode "full" --backbone-lr 2.2e-5 --head-lr 2.5e-4 --llrd 0.92 --no-grad-ckpt \
  --in-pool "${S1_POOL}" \
  --cal-vidguard "${CAL_VIDGUARD}" \
  --stage0-z-matrix "${S0_ZMAT}" \
  --in-emb64-npy "${S1_EMB}" \
  --anchor-scores-npz "${S1_ANCHORS[@]}" \
  --out-dir "${S2_DIR}" \
  --epochs 1 --epoch-size 0 --max-len 384 --head-len 256 \
  --min-anchor-w 0.55 --max-stage-beta 0.35 --resume

S2_POOL="${S2_DIR}/stage2_bridge_qwen35_2b_pool.jsonl.gz"
S2_EMB="${S2_DIR}/stage2_bridge_qwen35_2b_emb64.npy"
S2_SC="${S2_DIR}/stage2_bridge_qwen35_2b_scores.npz"

# ------------------------------------------------------------------------------
# Stage 3: Bridge-M (568M Full-FT True Bidirectional Multilingual: BAAI/bge-m3)
# ------------------------------------------------------------------------------
echo "================================================================================"
echo "[Stage 3] Bridge-M (568M Full-FT BAAI/bge-m3 True Bidirectional Paradigm Translator)"
echo "================================================================================"
S3_DIR="${WORK_DIR}/stage3_bridge_bge_m3"
"${PY}" -m meguviz_cac.train_v200_prism_stage \
  --stage-name "stage3_bridge_bge_m3" \
  --backbone "bge_m3" \
  --ft-mode "full" --backbone-lr 2.2e-5 --head-lr 2.5e-4 --llrd 0.90 --no-grad-ckpt \
  --in-pool "${S2_POOL}" \
  --cal-vidguard "${CAL_VIDGUARD}" \
  --stage0-z-matrix "${S0_ZMAT}" \
  --in-emb64-npy "${S2_EMB}" \
  --anchor-scores-npz "${S1_ANCHORS[@]}" "${S2_SC}" \
  --out-dir "${S3_DIR}" \
  --epochs 1 --epoch-size 0 --max-len 384 --head-len 256 \
  --min-anchor-w 0.55 --max-stage-beta 0.30 --resume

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
  --in-pool "${S3_POOL}" \
  --cal-vidguard "${CAL_VIDGUARD}" \
  --stage0-z-matrix "${S0_ZMAT}" \
  --in-emb64-npy "${S3_EMB}" \
  --anchor-scores-npz "${S1_ANCHORS[@]}" "${S3_SC}" \
  --out-dir "${S4_DIR}" \
  --epochs 2 --epoch-size 0 --max-len 384 --head-len 256 \
  --min-anchor-w 0.55 --max-stage-beta 0.30 --resume

FINAL_DISTILL_POOL="${S4_DIR}/stage4a_bridge_electra_102m_pool.jsonl.gz"
FINAL_EMB64="${S4_DIR}/stage4a_bridge_electra_102m_emb64.npy"

if [[ "${RUN_STAGE4_MMBERT}" == "1" ]]; then
  "${PY}" -m meguviz_cac.train_v200_prism_stage \
    --stage-name "stage4b_bridge_mmbert_140m" \
    --backbone "mmbert_small" \
    --ft-mode "full" --backbone-lr 4.0e-5 --head-lr 2.5e-4 --llrd 0.92 --no-grad-ckpt \
    --in-pool "${FINAL_DISTILL_POOL}" \
    --cal-vidguard "${CAL_VIDGUARD}" \
    --stage0-z-matrix "${S0_ZMAT}" \
    --in-emb64-npy "${FINAL_EMB64}" \
    --anchor-scores-npz "${S1_ANCHORS[@]}" "${S3_SC}" "${S4_DIR}/stage4a_bridge_electra_102m_scores.npz" \
    --out-dir "${S4_DIR}" \
    --epochs 2 --epoch-size 0 --max-len 384 --head-len 256 \
    --min-anchor-w 0.55 --max-stage-beta 0.25 --resume
  FINAL_DISTILL_POOL="${S4_DIR}/stage4b_bridge_mmbert_140m_pool.jsonl.gz"
  FINAL_EMB64="${S4_DIR}/stage4b_bridge_mmbert_140m_emb64.npy"
fi

# ------------------------------------------------------------------------------
# Stage 5: Edge Final Champions (Nano <= 5.00 MiB + Optional Pro <= 9.50 MiB, 28/28 CI!)
# ------------------------------------------------------------------------------
echo "================================================================================"
echo "[Stage 5] Edge Final Distillation (Zero-Byte 64-d Manifold + 28/28 CI)"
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
  --p1-steps 4000
  --p2-steps 6000
  --p2-lr 5.0e-4
  --p3-qat-steps 450
  --qat-lr 2.0e-5
)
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

# 5B. Flagship Nano: v2.0.0-Nano-RTD6-Pro (<= 5.00 MiB, 28/28 CI)
"${PY}" -m meguviz_cac.train_v180_mesosphere_prime \
  "${COMMON_S5_ARGS[@]}" \
  --arch rtd6pro --rtd-vocab-size 6000 --max-bootable-mib 5.0 \
  --version "v2.0.0-Nano-RTD6-Pro" \
  --init-r0-ckpt "${SHARED_R0}" --freeze-r0 \
  --out "${S5_DIR}/v2.0.0-Nano-RTD6-Pro"

# 5C. Optional Edge-Pro: v2.0.0-Pro-RTD12 (12/12 Full ELECTRA-Small, <= 9.50 MiB, 28/28 CI)
if [[ "${BUILD_PRO_RTD12}" == "1" ]]; then
  "${PY}" -m meguviz_cac.train_v180_mesosphere_prime \
    "${COMMON_S5_ARGS[@]}" \
    --arch pro_rtd12 --rtd-vocab-size 8192 --max-bootable-mib 9.5 \
    --version "v2.0.0-Pro-RTD12" \
    --init-r0-ckpt "${SHARED_R0}" --freeze-r0 \
    --out "${S5_DIR}/v2.0.0-Pro-RTD12"
fi

# ------------------------------------------------------------------------------
# Final Packaging (Lightweight downloadable release bundle!)
# ------------------------------------------------------------------------------
REL_DIR="${WORK_DIR}/release_download"
mkdir -p "${REL_DIR}"
"${PY}" - "${WORK_DIR}" "${REL_DIR}" <<'PYEOF'
import sys, zipfile
from pathlib import Path
work, rel = Path(sys.argv[1]), Path(sys.argv[2])
# Pack Edge Nano + Pro + FP16 Master Checkpoints (for $0 local 4060 Ti continual post-training!) + All Stage Metrics!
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
echo "[v2.0-ApexPrism B300 ALL 6 STAGES COMPLETE!]"
echo "  - Downloadable Edge+Metrics ZIP: ${REL_DIR}/meguvizcac-v2.0.0-ApexPrism-EdgeAndMetrics.zip"
echo "  - Standalone Ultra Checkpoints : ${S1_DIR}/stage1b_ultra_qwen3_emb_8b_best.pt (+ stage1a_ultra_35b_a3b_best.pt)"
echo "  - Standalone Bridge Checkpoints: ${S2_DIR}, ${S3_DIR}, ${S4_DIR}"
echo "================================================================================"
