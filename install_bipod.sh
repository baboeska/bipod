#!/usr/bin/env bash
set -euo pipefail

# =================================================
# BIPOD SUITE LINUX INSTALLER (RTX + OPENVINO + RKNN + VULKAN)
# Covers: bipod-image, bipod-video, and bipod-live
#
# Usage:
#   ./install_bipod.sh          -> autodetect + prompt user to confirm/choose
#   ./install_bipod.sh --auto   -> autodetect without prompting
#   ./install_bipod.sh --rtx    -> force RTX
#   ./install_bipod.sh --ov     -> force OpenVINO
#   ./install_bipod.sh --rknn   -> force RKNN
#   ./install_bipod.sh --vulkan -> force Vulkan (NCNN)
# =================================================

MODE_FLAG="${1:-}"
NON_INTERACTIVE=0
FORCED_BACKEND=""

case "${MODE_FLAG}" in
  "") ;;
  --auto) NON_INTERACTIVE=1 ;;
  --rtx) FORCED_BACKEND="rtx"; NON_INTERACTIVE=1 ;;
  --ov) FORCED_BACKEND="ov"; NON_INTERACTIVE=1 ;;
  --rknn) FORCED_BACKEND="rknn"; NON_INTERACTIVE=1 ;;
  --vulkan) FORCED_BACKEND="vulkan"; NON_INTERACTIVE=1 ;;
  -h|--help) sed -n '3,14p' "$0"; exit 0 ;;
  *) echo "Unknown option: ${MODE_FLAG}" >&2; exit 2 ;;
esac

detect_hardware_backend() {
  # 1. NVIDIA GPU
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
    echo "rtx"; return 0
  fi

  # 2. Rockchip NPU
  if compgen -G "/dev/rknpu*" >/dev/null 2>&1 || [[ -e /dev/galcore ]]; then
    echo "rknn"; return 0
  fi
  if [[ -r /proc/device-tree/compatible ]] && grep -qiE "rockchip|rk356[68]|rk3588|rv11" /proc/device-tree/compatible 2>/dev/null; then
    echo "rknn"; return 0
  fi

  # 3. Vulkan (check for vulkaninfo and a non-NVIDIA GPU)
  if command -v vulkaninfo >/dev/null 2>&1; then
    if vulkaninfo --summary 2>/dev/null | grep -qi "deviceName"; then
      echo "vulkan"; return 0
    fi
  fi

  # 4. Default to OpenVINO
  echo "ov"
}

choose_backend() {
  local detected="$1"
  if [[ -n "${FORCED_BACKEND}" ]]; then echo "${FORCED_BACKEND}"; return 0; fi
  if [[ "${NON_INTERACTIVE}" -eq 1 ]] || [[ ! -t 0 ]]; then echo "${detected}"; return 0; fi

  echo ""
  echo "================================================="
  echo "BIPOD LINUX BACKEND SELECTION"
  echo "================================================="
  echo "Autodetected capability: ${detected}"
  echo ""
  echo "  1) RTX / TensorRT + RF-DETR"
  echo "  2) OpenVINO + YOLO26s"
  echo "  3) RKNN / Rockchip NPU"
  echo "  4) Vulkan / NCNN + YOLO (AMD/Intel GPU)"
  echo ""

  local default_num="2"
  [[ "${detected}" == "rtx" ]] && default_num="1"
  [[ "${detected}" == "rknn" ]] && default_num="3"
  [[ "${detected}" == "vulkan" ]] && default_num="4"

  while true; do
    read -r -p "Enter choice [1-4] (default ${default_num} [${detected}]): " reply
    reply="${reply:-${default_num}}"
    case "${reply}" in
      1|rtx) echo "rtx"; return 0 ;;
      2|ov) echo "ov"; return 0 ;;
      3|rknn) echo "rknn"; return 0 ;;
      4|vulkan) echo "vulkan"; return 0 ;;
      *) echo "Invalid selection." >&2 ;;
    esac
  done
}

install_common_apt_base() {
  echo "==> Updating apt and installing base dependencies..."
  sudo apt-get update
  sudo apt-get install -y python3-full python3-venv python3-pip libgl1 libglib2.0-0
}

install_rtx_linux() {
  local venv_dir="${HOME}/bipod-rtx-env"
  echo "STARTING LINUX RTX INSTALL"
  install_common_apt_base
  sudo apt-get install -y python3-pycuda || true

  python3 -m venv --system-site-packages "${venv_dir}"
  source "${venv_dir}/bin/activate"

  pip install --upgrade pip wheel
  pip install numpy pillow tqdm opencv-python supervision av trackers PyYAML psutil mutagen
  pip install "inference-models[trt10]" "rfdetr[tensorrt]"
  pip uninstall -y torch torchvision
  pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

  python -c "import torch, rfdetr, cv2, supervision, av, trackers, yaml, psutil, mutagen; print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'CUDA not available'"

  mkdir -p "${HOME}/rfdetr_trt_model"
  python -c "from rfdetr import RFDETRLarge; m = RFDETRLarge(); print(m.export(format='trt', output_dir='${HOME}/rfdetr_trt_model'))"

  echo "LINUX RTX INSTALL COMPLETE"
  echo "Activate with: source ${venv_dir}/bin/activate"
}

install_ov_linux() {
  local venv_dir="${HOME}/bipod-ov-env"
  echo "STARTING LINUX OPENVINO INSTALL"
  install_common_apt_base

  python3 -m venv "${venv_dir}"
  source "${venv_dir}/bin/activate"

  pip install --upgrade pip wheel
  pip install ultralytics openvino numpy pillow tqdm opencv-python supervision av trackers PyYAML psutil mutagen

  python -c "import openvino as ov, ultralytics, cv2, supervision, av, trackers, yaml, psutil, mutagen; print('OpenVINO:', ov.__version__)"

  python -c "from ultralytics import YOLO; YOLO('yolo26s.pt').export(format='openvino', imgsz=640, nms=False)"

  echo "LINUX OPENVINO INSTALL COMPLETE"
  echo "Activate with: source ${venv_dir}/bin/activate"
}

install_rknn_linux() {
  local venv_dir="${HOME}/bipod-rknn-env"
  echo "STARTING LINUX RKNN NPU INSTALL"
  echo "Skipping model export for RKNN target. Provide your own .rknn model."
  install_common_apt_base

  python3 -m venv "${venv_dir}"
  source "${venv_dir}/bin/activate"

  pip install --upgrade pip wheel
  pip install numpy pillow tqdm opencv-python supervision av trackers PyYAML psutil mutagen

  if ! pip install rknn-toolkit-lite2; then
    echo "WARNING: Could not pip-install rknn-toolkit-lite2 automatically." >&2
    echo "Install your board/SDK's wheel inside ${venv_dir} before running inference." >&2
  fi

  python -c "import cv2, supervision, av, trackers, yaml, psutil, numpy, mutagen; print('RKNN base imports OK')"

  echo "LINUX RKNN INSTALL COMPLETE"
  echo "Activate with: source ${venv_dir}/bin/activate"
}

install_vulkan_linux() {
  local venv_dir="${HOME}/bipod-vulkan-env"
  echo "STARTING LINUX VULKAN (NCNN) INSTALL"
  install_common_apt_base
  sudo apt-get install -y vulkan-tools libvulkan1 mesa-vulkan-drivers || true

  python3 -m venv "${venv_dir}"
  source "${venv_dir}/bin/activate"

  pip install --upgrade pip wheel
  pip install ultralytics opencv-python tqdm supervision av trackers mutagen pyyaml psutil

  python -c "from ultralytics import YOLO; YOLO('yolo26s.pt').export(format='ncnn')"

  echo "LINUX VULKAN INSTALL COMPLETE"
  echo "Activate with: source ${venv_dir}/bin/activate"
}

DETECTED_BACKEND="$(detect_hardware_backend)"
SELECTED_BACKEND="$(choose_backend "${DETECTED_BACKEND}")"

case "${SELECTED_BACKEND}" in
  rtx) install_rtx_linux ;;
  ov) install_ov_linux ;;
  rknn) install_rknn_linux ;;
  vulkan) install_vulkan_linux ;;
  *) echo "Unexpected backend: ${SELECTED_BACKEND}" >&2; exit 1 ;;
esac
