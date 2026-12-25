#!/usr/bin/env bash
set -euo pipefail

BACKEND="auto"
DRY_RUN=0
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUTPUT_DIR="${PKG_DIR}/dist/linux-x86_64"
BUILD_CONFIG="release"
TARGET_TRIPLE="x86_64-swift-linux-musl"
DOCKER_IMAGE="swift:6.4-jammy"
COLAB_SESSION="photon-w13"

usage() {
  cat <<'EOF'
usage: build_linux_x86_64.sh [--backend auto|static-sdk|docker|colab-remote] [--config debug|release] [--output-dir path] [--colab-session name] [--dry-run]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --config) BUILD_CONFIG="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --colab-session) COLAB_SESSION="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown flag: $1" >&2; usage; exit 2 ;;
  esac
done

case "${BACKEND}" in
  auto|static-sdk|docker|colab-remote) ;;
  *) echo "invalid backend: ${BACKEND}" >&2; exit 2 ;;
esac

case "${BUILD_CONFIG}" in
  debug|release) ;;
  *) echo "invalid config: ${BUILD_CONFIG}" >&2; exit 2 ;;
esac

if [[ ! "${COLAB_SESSION}" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "invalid colab session: ${COLAB_SESSION}" >&2
  exit 2
fi

has_static_sdk() {
  command -v swift >/dev/null 2>&1 && swift sdk list 2>/dev/null | grep -E "static-linux" | grep -qE "x86_64|static-linux"
}

has_docker() {
  command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1
}

select_backend() {
  if [[ "${BACKEND}" != "auto" ]]; then
    echo "${BACKEND}"
    return 0
  fi
  if has_static_sdk; then
    echo "static-sdk"
  elif has_docker; then
    echo "docker"
  elif command -v colab >/dev/null 2>&1; then
    echo "colab-remote"
  else
    echo "none"
  fi
}

CHOSEN="$(select_backend)"
if [[ "${CHOSEN}" == "none" ]]; then
  echo "error: no Linux x86_64 build backend available (install Swift Static Linux SDK, start Docker, or configure colab CLI)" >&2
  exit 1
fi

echo "[build] backend=${CHOSEN} config=${BUILD_CONFIG} triple=${TARGET_TRIPLE} pkg=${PKG_DIR} out=${OUTPUT_DIR}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] would compile BasaltColabTrainerCLI for Ubuntu x86_64 via ${CHOSEN}"
  echo "[dry-run] would verify ELF x86-64 header, self-check (docker/colab-remote), and emit ${OUTPUT_DIR}/manifest.sha256"
  exit 0
fi

mkdir -p "${OUTPUT_DIR}"
BIN_OUT="${OUTPUT_DIR}/basalt-colab-trainer"

verify_elf_and_manifest() {
  local bin_path="$1"
  [[ -f "${bin_path}" ]] || { echo "error: missing binary ${bin_path}" >&2; exit 1; }
  local info
  info="$(file "${bin_path}")"
  echo "[verify] ${info}"
  if [[ "${info}" != *"ELF 64-bit"* || "${info}" != *"x86-64"* ]]; then
    echo "error: output binary is not ELF 64-bit x86-64" >&2
    exit 1
  fi
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${bin_path}" > "${OUTPUT_DIR}/manifest.sha256"
  else
    sha256sum "${bin_path}" > "${OUTPUT_DIR}/manifest.sha256"
  fi
  echo "[verify] wrote ${OUTPUT_DIR}/manifest.sha256"
}

case "${CHOSEN}" in
  static-sdk)
    SDK_ID="$(swift sdk list | grep -E "static-linux" | grep -E "x86_64" | head -n 1 || true)"
    if [[ -z "${SDK_ID}" ]]; then
      SDK_ID="$(swift sdk list | grep -E "static-linux" | head -n 1 || true)"
    fi
    [[ -n "${SDK_ID}" ]] || { echo "error: no static-linux Swift SDK installed" >&2; exit 1; }
    swift build --package-path "${PKG_DIR}" -c "${BUILD_CONFIG}" --swift-sdk "${SDK_ID}" --triple "${TARGET_TRIPLE}" --product basalt-colab-trainer -Xswiftc -warnings-as-errors
    BIN_DIR="$(swift build --package-path "${PKG_DIR}" -c "${BUILD_CONFIG}" --swift-sdk "${SDK_ID}" --triple "${TARGET_TRIPLE}" --show-bin-path)"
    cp "${BIN_DIR}/basalt-colab-trainer" "${BIN_OUT}"
    ;;
  docker)
    echo "[warn] docker ELF links dynamically against Swift runtime libs unless static-sdk is used; verify target Colab VM has matching libs" >&2
    docker run --rm --platform linux/amd64 \
      -v "${PKG_DIR}:/workspace:ro" \
      -v "${OUTPUT_DIR}:/out" \
      -w /workspace \
      "${DOCKER_IMAGE}" \
      bash -lc "set -euo pipefail; SCRATCH=/tmp/basalt-linux-build; rm -rf \"\${SCRATCH}\"; swift build --scratch-path \"\${SCRATCH}\" -c ${BUILD_CONFIG} --product basalt-colab-trainer -Xswiftc -warnings-as-errors; BIN_DIR=\"\$(swift build --scratch-path \"\${SCRATCH}\" -c ${BUILD_CONFIG} --show-bin-path)\"; cp \"\${BIN_DIR}/basalt-colab-trainer\" /out/basalt-colab-trainer; chmod +x /out/basalt-colab-trainer; /out/basalt-colab-trainer self-check"
    ;;
  colab-remote)
    echo "[warn] colab-remote ELF links dynamically against the remote VM Swift runtime" >&2
    TMP_DIR="$(mktemp -d -t basalt-swift-trainer.XXXXXX)"
    trap 'rm -rf "${TMP_DIR}"' EXIT
    TAR_PATH="${TMP_DIR}/trainer.tar.gz"
    tar -czf "${TAR_PATH}" -C "${PKG_DIR}" Package.swift Sources Tests configs
    colab upload -s "${COLAB_SESSION}" "${TAR_PATH}" /content/basalt-swift-trainer.tar.gz
    colab exec -s "${COLAB_SESSION}" --timeout 180 <<EOF
import subprocess
script = """
set -euo pipefail
rm -rf /content/basalt_swift_build && mkdir -p /content/basalt_swift_build
tar -xzf /content/basalt-swift-trainer.tar.gz -C /content/basalt_swift_build
if ! command -v swift >/dev/null 2>&1; then
  echo "error: swift toolchain not installed on remote Colab VM" >&2
  exit 1
fi
cd /content/basalt_swift_build
swift build -c ${BUILD_CONFIG} --product basalt-colab-trainer -Xswiftc -warnings-as-errors
BIN_DIR="\$(swift build -c ${BUILD_CONFIG} --show-bin-path)"
cp "\${BIN_DIR}/basalt-colab-trainer" /content/basalt-colab-trainer-linux-x86_64
chmod +x /content/basalt-colab-trainer-linux-x86_64
/content/basalt-colab-trainer-linux-x86_64 self-check
"""
subprocess.check_call(["bash", "-lc", script])
EOF
    colab download -s "${COLAB_SESSION}" /content/basalt-colab-trainer-linux-x86_64 "${BIN_OUT}"
    ;;
esac

chmod +x "${BIN_OUT}"
verify_elf_and_manifest "${BIN_OUT}"
