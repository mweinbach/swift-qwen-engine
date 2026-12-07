#!/usr/bin/env bash
# Packages a standalone Linux release tarball (.tar.gz) for:
#   - rtx5090-x64     (Linux x86_64  + NVIDIA RTX 5090, sm_120a)
#   - dgx-spark-arm64 (Linux aarch64 + NVIDIA DGX Spark / GB10, sm_121a)
set -euo pipefail

PROFILE="auto"
OUT_DIR=""
SKIP_BUILD=0
WITH_STUDIO=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile)     PROFILE="$2"; shift 2 ;;
        --out-dir)     OUT_DIR="$2"; shift 2 ;;
        --skip-build)  SKIP_BUILD=1; shift ;;
        --with-studio) WITH_STUDIO=1; shift ;;
        *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
[[ -z "${OUT_DIR}" ]] && OUT_DIR="${REPO_DIR}/dist"

UNAME_M="$(uname -m)"
if [[ "${PROFILE}" == "auto" ]]; then
    if [[ "${UNAME_M}" == "aarch64" || "${UNAME_M}" == "arm64" ]]; then
        PROFILE="dgx-spark-arm64"
    else
        PROFILE="rtx5090-x64"
    fi
fi

case "${PROFILE}" in
    rtx5090-x64)     BUNDLE_NAME="qwen-engine-linux-x64-rtx5090" ;;
    dgx-spark-arm64) BUNDLE_NAME="qwen-engine-linux-arm64-dgx-spark" ;;
    *) echo "[ERROR] Invalid profile: ${PROFILE}" >&2; exit 1 ;;
esac

pushd "${REPO_DIR}" >/dev/null
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    echo "[*] Building release qwen-engine for ${PROFILE}..."
    swift build -c release --product qwen-engine
    if [[ "${WITH_STUDIO}" -eq 1 && -f "${REPO_DIR}/Vendor/swift-rune/Package.swift" ]]; then
        echo "[*] Building release qwen-studio for ${PROFILE}..."
        swift build -c release --product qwen-studio
    fi
fi

REL_DIR="$(swift build -c release --show-bin-path)"
STAGE_DIR="${OUT_DIR}/stage-${BUNDLE_NAME}"
rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}"

cp -a "${REL_DIR}/qwen-engine" "${STAGE_DIR}/qwen-engine"
cp -a "${REPO_DIR}/Sources/QwenCUDA/Kernels/qwen4_kernels.cu" "${STAGE_DIR}/qwen4_kernels.cu"
cp -a "${REPO_DIR}/install.sh" "${STAGE_DIR}/install.sh"
cp -a "${REPO_DIR}/README.md" "${STAGE_DIR}/README.md"

for res in "${REL_DIR}"/QwenEngine_QwenCUDA.resources "${REL_DIR}"/QwenEngine_QwenCUDA.bundle; do
    [[ -d "${res}" ]] && cp -a "${res}" "${STAGE_DIR}/"
done

if [[ -x "${REL_DIR}/qwen-studio" ]]; then
    cp -a "${REL_DIR}/qwen-studio" "${STAGE_DIR}/qwen-studio"
    for res in "${REL_DIR}"/swift-rune_*.resources "${REL_DIR}"/swift-rune_*.bundle; do
        [[ -d "${res}" ]] && cp -a "${res}" "${STAGE_DIR}/"
    done
fi

TAR_PATH="${OUT_DIR}/${BUNDLE_NAME}.tar.gz"
tar -czf "${TAR_PATH}" -C "${STAGE_DIR}" .
echo "[OK] Created ${TAR_PATH}"
popd >/dev/null
