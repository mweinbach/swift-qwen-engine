#!/usr/bin/env bash
# Dedicated Linux x86_64 installer for NVIDIA GeForce RTX 5090 (sm_120a, 32 GiB GDDR7).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/mweinbach/swift-qwen-engine/main/installers/linux-x64-rtx5090/install-rtx5090-linux-x64.sh | bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)"

if [[ -n "${SCRIPT_DIR}" && -f "${SCRIPT_DIR}/install.sh" ]]; then
    exec bash "${SCRIPT_DIR}/install.sh" --profile rtx5090-x64 "$@"
elif [[ -n "${SCRIPT_DIR}" && -f "${SCRIPT_DIR}/../../install.sh" ]]; then
    exec bash "${SCRIPT_DIR}/../../install.sh" --profile rtx5090-x64 "$@"
else
    TMP_SCRIPT="$(mktemp)"
    trap 'rm -f "${TMP_SCRIPT}"' EXIT
    curl -fsSL "https://raw.githubusercontent.com/mweinbach/swift-qwen-engine/main/install.sh" -o "${TMP_SCRIPT}"
    exec bash "${TMP_SCRIPT}" --profile rtx5090-x64 "$@"
fi
