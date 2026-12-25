#!/usr/bin/env bash
set -euo pipefail
# MeguvizCAC v1.5.1 One-Click Continual Post-Training Driver (Colab G4 / Linux)

BASE_RELEASE_DIR="${1:-/content/out_v150_r1}"
VERSION="${2:-v1.5.1-w1-posttrain}"
MODE="${3:-fast}"
REPO_DIR="${REPO_DIR:-/content/MeguvizCAC}"
OUT_ROOT="${OUT_ROOT:-/content/out_v151_runs/${VERSION}}"
DRIVE_SYNC_DIR="${DRIVE_SYNC_DIR:-/content/drive/MyDrive/MeguvizCAC/v151_posttrain}"
WATERMARK="${WATERMARK:-${DRIVE_SYNC_DIR}/v151_watermark_state.json}"

mkdir -p "${OUT_ROOT}/stream_ingest" "${OUT_ROOT}/release" "${DRIVE_SYNC_DIR}"
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"

echo "=== [v1.5.1 One-Click Linux/Colab] version=${VERSION} mode=${MODE} base=${BASE_RELEASE_DIR} ==="

python3 -u -m meguviz_cac.v151_stream_ingestor \
  --delta-dir /content/v123_bundle/delta \
  --sibling-dir /content/v123_bundle/sibling \
  --gold-v2-dir /content/v123_bundle/gold_v2_w3 \
  --wave3-dir /content/v123_bundle/gold_v2_w3 \
  --v11-data-dir /content/v11_data \
  --base-release-dir "${BASE_RELEASE_DIR}" \
  --watermark "${WATERMARK}" \
  --commit-watermark \
  --out "${OUT_ROOT}/stream_ingest" | tee "${OUT_ROOT}/log_ingest.txt"

EXTRA_ARGS=""
if [[ -f "/content/out_v140_superteacher/v140_superteacher_soft_distill_pool.jsonl.gz" ]]; then
  EXTRA_ARGS="${EXTRA_ARGS} --distill-pool /content/out_v140_superteacher/v140_superteacher_soft_distill_pool.jsonl.gz"
fi
if [[ "${MODE}" == "major" && -f "/content/out_v150_process/v150_sensenova_process_deltas.npz" ]]; then
  EXTRA_ARGS="${EXTRA_ARGS} --process-deltas /content/out_v150_process/v150_sensenova_process_deltas.npz"
fi

python3 -u -m meguviz_cac.posttrain_v151_heaven_loop \
  --base-release-dir "${BASE_RELEASE_DIR}" \
  --stream-pack "${OUT_ROOT}/stream_ingest/v151_stream_pack.jsonl.gz" \
  --sibling-dir /content/v123_bundle/sibling \
  --gold-v2-dir /content/v123_bundle/gold_v2_w3 \
  --wave3-dir /content/v123_bundle/gold_v2_w3 \
  --v11-data-dir /content/v11_data \
  --out "${OUT_ROOT}/release" \
  --version "${VERSION}" \
  --mode "${MODE}" \
  --batch-size 128 \
  ${EXTRA_ARGS} | tee "${OUT_ROOT}/log_posttrain.txt"

# Sync release artifacts to Google Drive
cp -f "${OUT_ROOT}/release/meguvizcac-${VERSION}-bootable-v9-heavenloop.zip" "${DRIVE_SYNC_DIR}/" || true
cp -f "${OUT_ROOT}/release/${VERSION}_fp16_master.pt" "${DRIVE_SYNC_DIR}/" || true
cp -f "${OUT_ROOT}/release/metrics-${VERSION}.json" "${DRIVE_SYNC_DIR}/" || true
echo "=== [DONE] Synced ${VERSION} to ${DRIVE_SYNC_DIR} ==="
