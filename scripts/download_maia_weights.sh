#!/usr/bin/env bash
# Download band-matched Maia human-behavior weights locally into models/maia/.
# Keep downloaded weights strictly local (models/maia/ is gitignored).
#
# Quick one-liner to run from repo root:
#   bash scripts/download_maia_weights.sh
#
# Notes:
# - Official CSSLab Maia releases publish Leela Chess Zero (.pb.gz) weights
#   on GitHub (https://github.com/CSSLab/maia-chess/releases).
# - To score directly with onnxruntime inside src/v25_features.py, place
#   converted ONNX weights at models/maia/maia-{1300,1500,1700,1900}.onnx
#   (e.g., using lc0/tf2onnx or community ONNX exports) and install
#   `onnxruntime` in .venv (ask first before updating requirements.txt).

set -euo pipefail

DEST_DIR="models/maia"
mkdir -p "${DEST_DIR}"

BASE_URL="https://github.com/CSSLab/maia-chess/releases/download/v1.0"
for ELO in 1100 1300 1500 1700 1900; do
  OUT_FILE="${DEST_DIR}/maia-${ELO}.pb.gz"
  if [[ -f "${OUT_FILE}" ]]; then
    echo "[skip] ${OUT_FILE} already exists."
  else
    echo "[download] ${BASE_URL}/maia-${ELO}.pb.gz -> ${OUT_FILE}"
    curl -fsSL "${BASE_URL}/maia-${ELO}.pb.gz" -o "${OUT_FILE}"
  fi
done

echo ""
echo "Done. Files in ${DEST_DIR}:"
ls -lh "${DEST_DIR}"
echo ""
echo "Reminder: MaiaDivergenceScorer expects ONNX files named:"
echo "  models/maia/maia-1300.onnx"
echo "  models/maia/maia-1500.onnx"
echo "  models/maia/maia-1700.onnx"
echo "  models/maia/maia-1900.onnx"
echo "Convert .pb.gz -> .onnx (or place pre-converted .onnx files there) and"
echo "install onnxruntime in .venv before running live Maia ONNX inference."
