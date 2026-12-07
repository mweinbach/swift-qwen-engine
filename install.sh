#!/usr/bin/env bash
# Universal Linux installer for Qwen4 Blackwell Swift Engine & Qwen Studio.
# Supports:
#   - Linux x86_64  with NVIDIA RTX 5090 (sm_120a, 32 GiB GDDR7)
#   - Linux aarch64 with NVIDIA DGX Spark / RTX Spark GB10 (sm_121a, Unified LPDDR5X)
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/mweinbach/swift-qwen-engine/main/install.sh | bash
#   ./install.sh --profile rtx5090-x64 [--with-studio] [--download-models] [--from-source]
#   ./install.sh --profile dgx-spark-arm64 [--with-studio] [--download-models] [--from-source]
#   ./install.sh --uninstall

set -euo pipefail

PROFILE="auto"
PREFIX="${HOME}/.local"
REPO_URL="https://github.com/mweinbach/swift-qwen-engine.git"
RELEASE_TAG="latest"
WITH_STUDIO=0
FROM_SOURCE=0
DOWNLOAD_MODELS=0
SKIP_VERIFY=0
UNINSTALL=0
REMOVE_MODELS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile)        PROFILE="$2"; shift 2 ;;
        --prefix)         PREFIX="$2"; shift 2 ;;
        --repo-url)       REPO_URL="$2"; shift 2 ;;
        --release-tag)    RELEASE_TAG="$2"; shift 2 ;;
        --with-studio)    WITH_STUDIO=1; shift ;;
        --from-source)    FROM_SOURCE=1; shift ;;
        --download-models) DOWNLOAD_MODELS=1; shift ;;
        --skip-verify)    SKIP_VERIFY=1; shift ;;
        --uninstall)      UNINSTALL=1; shift ;;
        --remove-models)  REMOVE_MODELS=1; shift ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

INSTALL_LIB="${PREFIX}/lib/qwen-engine"
INSTALL_BIN="${PREFIX}/bin"
MODELS_CACHE="${XDG_CACHE_HOME:-${HOME}/.cache}/qwen-engine/models"

if [[ "${UNINSTALL}" -eq 1 ]]; then
    echo "============================================================"
    echo "  Uninstalling Qwen4 Blackwell Engine"
    echo "============================================================"
    rm -f "${INSTALL_BIN}/qwen-engine" "${INSTALL_BIN}/qwen-studio"
    rm -rf "${INSTALL_LIB}"
    if [[ "${REMOVE_MODELS}" -eq 1 ]]; then
        rm -rf "${MODELS_CACHE}"
        echo "[OK] Removed binaries and cached models (${MODELS_CACHE})"
    else
        echo "[OK] Removed binaries (preserved cached models at ${MODELS_CACHE}; pass --remove-models to delete)"
    fi
    exit 0
fi

UNAME_M="$(uname -m)"
if [[ "${UNAME_M}" == "aarch64" || "${UNAME_M}" == "arm64" ]]; then
    NORM_ARCH="arm64"
else
    NORM_ARCH="x64"
fi

if [[ "${PROFILE}" == "auto" ]]; then
    if [[ "${NORM_ARCH}" == "arm64" ]]; then
        PROFILE="dgx-spark-arm64"
    else
        PROFILE="rtx5090-x64"
    fi
fi

case "${PROFILE}" in
    rtx5090-x64)
        TARGET_LABEL="Linux x86_64 + NVIDIA RTX 5090 (sm_120a)"
        EXPECTED_ARCH="x64"
        EXPECTED_SM="sm_120a"
        ASSET_TGZ="qwen-engine-linux-x64-rtx5090.tar.gz"
        ;;
    dgx-spark-arm64|rtx-spark-arm64)
        PROFILE="dgx-spark-arm64"
        TARGET_LABEL="Linux aarch64 + NVIDIA DGX Spark / GB10 (sm_121a)"
        EXPECTED_ARCH="arm64"
        EXPECTED_SM="sm_121a"
        ASSET_TGZ="qwen-engine-linux-arm64-dgx-spark.tar.gz"
        ;;
    *)
        echo "[ERROR] Unsupported profile '${PROFILE}'. Expected: auto, rtx5090-x64, or dgx-spark-arm64." >&2
        exit 1
        ;;
esac

echo "============================================================"
echo "  Qwen4 Blackwell Engine Installer (Linux)"
echo "============================================================"
echo "  Target Profile : ${PROFILE} (${TARGET_LABEL})"
echo "  Host CPU Arch  : ${UNAME_M} (${NORM_ARCH})"
echo "  Install Prefix : ${PREFIX}"
echo "  Models Cache   : ${MODELS_CACHE} (auto-downloaded at runtime)"

if [[ "${NORM_ARCH}" != "${EXPECTED_ARCH}" ]]; then
    echo "[WARN] Host arch is '${NORM_ARCH}', but profile '${PROFILE}' expects '${EXPECTED_ARCH}'."
fi

# 1. Probe NVIDIA GPU & CUDA shared libraries
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_LINE="$(nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n1 || true)"
    if [[ -n "${GPU_LINE}" ]]; then
        echo "[OK] GPU Detected: ${GPU_LINE}"
    fi
else
    echo "[WARN] nvidia-smi not found. Ensure the NVIDIA Blackwell driver is installed."
fi

FOUND_CUDA=0
for d in "${CUDA_HOME:-}/lib64" "${CUDA_PATH:-}/lib64" /usr/local/cuda/lib64 /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.1/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda-12.9/lib64 /usr/local/cuda-12.8/lib64 /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu; do
    if [[ -n "${d}" && -d "${d}" ]]; then
        if (ls "${d}"/libnvrtc.so* >/dev/null 2>&1) && (ls "${d}"/libcublas.so* >/dev/null 2>&1); then
            echo "[OK] CUDA NVRTC + cuBLAS found in: ${d}"
            FOUND_CUDA=1
            break
        fi
    fi
done
if [[ "${FOUND_CUDA}" -eq 0 ]]; then
    echo "[WARN] libnvrtc.so / libcublas.so (CUDA 12.8-13.x) not detected in standard paths."
    echo "       Install NVIDIA CUDA Toolkit 12.8+ / 13.x or export CUDA_HOME=/usr/local/cuda"
fi

mkdir -p "${INSTALL_LIB}" "${INSTALL_BIN}"

# 2. Check local prebuilt tarball dir or GitHub Releases
INSTALLED_PREBUILT=0
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || pwd)"

if [[ "${FROM_SOURCE}" -eq 0 && -x "${SCRIPT_DIR}/qwen-engine" && ! -f "${SCRIPT_DIR}/Package.swift" ]]; then
    echo "[*] Installing from local prebuilt package at ${SCRIPT_DIR}..."
    cp -a "${SCRIPT_DIR}/qwen-engine" "${INSTALL_LIB}/qwen-engine"
    [[ -x "${SCRIPT_DIR}/qwen-studio" ]] && cp -a "${SCRIPT_DIR}/qwen-studio" "${INSTALL_LIB}/qwen-studio"
    [[ -f "${SCRIPT_DIR}/qwen4_kernels.cu" ]] && cp -a "${SCRIPT_DIR}/qwen4_kernels.cu" "${INSTALL_LIB}/qwen4_kernels.cu"
    for res in "${SCRIPT_DIR}"/*.resources "${SCRIPT_DIR}"/*.bundle; do
        [[ -d "${res}" ]] && cp -a "${res}" "${INSTALL_LIB}/"
    done
    INSTALLED_PREBUILT=1
    echo "[OK] Copied prebuilt binaries to ${INSTALL_LIB}"
fi

if [[ "${FROM_SOURCE}" -eq 0 && "${INSTALLED_PREBUILT}" -eq 0 ]] && command -v curl >/dev/null 2>&1; then
    if [[ "${RELEASE_TAG}" == "latest" ]]; then
        API_URL="https://api.github.com/repos/mweinbach/swift-qwen-engine/releases/latest"
    else
        API_URL="https://api.github.com/repos/mweinbach/swift-qwen-engine/releases/tags/${RELEASE_TAG}"
    fi
    echo "[*] Checking GitHub Releases for ${ASSET_TGZ}..."
    DL_URL="$(curl -fsSL -H "User-Agent: qwen-engine-installer" "${API_URL}" 2>/dev/null \
        | grep -oE "https://[^\"]+/${ASSET_TGZ}" | head -n1 || true)"
    if [[ -n "${DL_URL}" ]]; then
        TMP_DIR="$(mktemp -d)"
        trap 'rm -rf "${TMP_DIR}"' EXIT
        echo "[*] Downloading prebuilt release ${ASSET_TGZ}..."
        curl -fL --retry 3 -o "${TMP_DIR}/${ASSET_TGZ}" "${DL_URL}"
        tar -xzf "${TMP_DIR}/${ASSET_TGZ}" -C "${INSTALL_LIB}"
        INSTALLED_PREBUILT=1
        echo "[OK] Installed prebuilt release into ${INSTALL_LIB}"
    else
        echo "  No prebuilt asset '${ASSET_TGZ}' published yet; building cleanly from source."
    fi
fi

# 3. Build from source fallback
if [[ "${INSTALLED_PREBUILT}" -eq 0 ]]; then
    REPO_DIR=""
    for cand in "${SCRIPT_DIR}" "$(dirname "${SCRIPT_DIR}")" "$(dirname "$(dirname "${SCRIPT_DIR}")")" "$(pwd)"; do
        if [[ -f "${cand}/Package.swift" && -f "${cand}/Sources/QwenCUDA/Kernels/qwen4_kernels.cu" ]]; then
            REPO_DIR="${cand}"
            break
        fi
    done

    if [[ -z "${REPO_DIR}" ]]; then
        command -v git >/dev/null 2>&1 || { echo "[ERROR] git is required to clone swift-qwen-engine." >&2; exit 1; }
        REPO_DIR="${INSTALL_LIB}/src"
        if [[ -d "${REPO_DIR}/.git" ]]; then
            echo "[*] Updating source checkout at ${REPO_DIR}..."
            git -C "${REPO_DIR}" pull --ff-only
        else
            echo "[*] Cloning ${REPO_URL} into ${REPO_DIR}..."
            git clone --depth 1 "${REPO_URL}" "${REPO_DIR}"
        fi
    else
        echo "[OK] Using local repository checkout: ${REPO_DIR}"
    fi

    if ! command -v swift >/dev/null 2>&1; then
        echo "[ERROR] Swift 6.4+ toolchain is required to build from source." >&2
        echo "        Install via swiftly: https://www.swift.org/install/linux/" >&2
        exit 1
    fi
    echo "[OK] Found $(swift --version | head -n1)"

    if [[ "${WITH_STUDIO}" -eq 1 && ! -f "${REPO_DIR}/Vendor/swift-rune/Package.swift" ]]; then
        echo "[*] Cloning mweinbach/swift-rune into Vendor/swift-rune..."
        mkdir -p "${REPO_DIR}/Vendor"
        git clone --depth 1 https://github.com/mweinbach/swift-rune.git "${REPO_DIR}/Vendor/swift-rune" || WITH_STUDIO=0
    fi

    pushd "${REPO_DIR}" >/dev/null
    echo "[*] Building release qwen-engine (${EXPECTED_SM})..."
    swift build -c release --product qwen-engine
    REL_DIR="$(swift build -c release --show-bin-path)"
    cp -a "${REL_DIR}/qwen-engine" "${INSTALL_LIB}/qwen-engine"
    cp -a "${REPO_DIR}/Sources/QwenCUDA/Kernels/qwen4_kernels.cu" "${INSTALL_LIB}/qwen4_kernels.cu"
    for res in "${REL_DIR}"/QwenEngine_QwenCUDA.resources "${REL_DIR}"/QwenEngine_QwenCUDA.bundle; do
        [[ -d "${res}" ]] && cp -a "${res}" "${INSTALL_LIB}/"
    done

    if [[ "${WITH_STUDIO}" -eq 1 ]]; then
        echo "[*] Building release qwen-studio..."
        if swift build -c release --product qwen-studio; then
            cp -a "${REL_DIR}/qwen-studio" "${INSTALL_LIB}/qwen-studio"
            for res in "${REL_DIR}"/swift-rune_*.resources "${REL_DIR}"/swift-rune_*.bundle; do
                [[ -d "${res}" ]] && cp -a "${res}" "${INSTALL_LIB}/"
            done
        else
            echo "[WARN] qwen-studio build failed; continuing with qwen-engine installed."
        fi
    fi
    popd >/dev/null
fi

chmod +x "${INSTALL_LIB}/qwen-engine"
ln -sf "${INSTALL_LIB}/qwen-engine" "${INSTALL_BIN}/qwen-engine"
if [[ -f "${INSTALL_LIB}/qwen-studio" ]]; then
    chmod +x "${INSTALL_LIB}/qwen-studio"
    ln -sf "${INSTALL_LIB}/qwen-studio" "${INSTALL_BIN}/qwen-studio"
fi

# 4. Verify Blackwell CUDA kernels
if [[ "${SKIP_VERIFY}" -eq 0 ]]; then
    echo "[*] Verifying Blackwell CUDA kernels (qwen-engine selftest --gpu-only)..."
    if "${INSTALL_BIN}/qwen-engine" selftest --gpu-only; then
        echo "[OK] Blackwell GPU kernel self-test PASSED!"
    else
        echo "[WARN] GPU self-test failed. Check NVIDIA driver and CUDA NVRTC/cuBLAS libraries."
    fi
fi

# 5. Optional model download
if [[ "${DOWNLOAD_MODELS}" -eq 1 ]]; then
    echo "[*] Downloading RadixArk/Qwen4-35B-A3B-NVFP4 + DFlash2 from Hugging Face..."
    "${INSTALL_BIN}/qwen-engine" download
fi

echo ""
echo "============================================================"
echo "  Installation Complete (${PROFILE})"
echo "============================================================"
echo "  CLI binary : ${INSTALL_BIN}/qwen-engine"
[[ -x "${INSTALL_BIN}/qwen-studio" ]] && echo "  Desktop UI : ${INSTALL_BIN}/qwen-studio"
if [[ ":${PATH}:" != *":${INSTALL_BIN}:"* ]]; then
    echo ""
    echo "  Add to your shell profile:"
    echo "    export PATH=\"${INSTALL_BIN}:\$PATH\""
fi
echo ""
echo "  Quick Start (models auto-download from Hugging Face on first run):"
echo "    qwen-engine run --prompt \"Explain Blackwell NVFP4 MoE in 3 bullets.\""
echo "    qwen-engine serve --host 127.0.0.1 --port 8080"
echo "    qwen-engine download"
echo ""
