#!/usr/bin/env bash
# Dedicated Linux aarch64 installer for NVIDIA DGX Spark / RTX Spark GB10 (sm_121a, Unified LPDDR5X).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/mweinbach/swift-qwen-engine/main/installers/linux-arm64-dgx-spark/install-dgx-spark-linux-arm64.sh | bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)"

if [[ -n "${SCRIPT_DIR}" && -f "${SCRIPT_DIR}/install.sh" ]]; then
    exec bash "${SCRIPT_DIR}/install.sh" --profile dgx-spark-arm64 "$@"
elif [[ -n "${SCRIPT_DIR}" && -f "${SCRIPT_DIR}/../../install.sh" ]]; then
    exec bash "${SCRIPT_DIR}/../../install.sh" --profile dgx-spark-arm64 "$@"
else
    TMP_SCRIPT="$(mktemp)"
    trap 'rm -f "${TMP_SCRIPT}"' EXIT
    curl -fsSL "https://raw.githubusercontent.com/mweinbach/swift-qwen-engine/main/install.sh" -o "${TMP_SCRIPT}"
    exec bash "${TMP_SCRIPT}" --profile dgx-spark-arm64 "$@"
fi
