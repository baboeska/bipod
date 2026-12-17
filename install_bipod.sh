#!/usr/bin/env bash
set -euo pipefail

# =================================================
# BIPOD SUITE LINUX INSTALLER (RTX + OPENVINO + RKNN)
# Covers: bipod-image, bipod-video, and bipod-live
#
# Usage:
#   ./install_bipod.sh          -> autodetect + prompt user to confirm/choose (if interactive)
#   ./install_bipod.sh --auto   -> autodetect without prompting (defaults to ov if unsure)
#   ./install_bipod.sh --rtx    -> force RTX (TensorRT + RF-DETR + engine export)
#   ./install_bipod.sh --ov     -> force OpenVINO (YOLO26s + OpenVINO export)
#   ./install_bipod.sh --rknn   -> force RKNN (Rockchip NPU base setup, no model export)
# =================================================

MODE_FLAG="${1:-}"
NON_INTERACTIVE=0
FORCED_BACKEND=""

case "${MODE_FLAG}" in
  "")
    ;;
  --auto)
    NON_INTERACTIVE=1
    ;;
  --rtx)
    FORCED_BACKEND="rtx"
    NON_INTERACTIVE=1
    ;;
  --ov)
    FORCED_BACKEND="ov"
    NON_INTERACTIVE=1
    ;;
  --rknn)
    FORCED_BACKEND="rknn"
    NON_INTERACTIVE=1
    ;;
  -h|--help)
    sed -n '3,14p' "$0"
    exit 0
    ;;
  *)
    echo "Unknown option: ${MODE_FLAG}" >&2
    echo "Use --auto, --rtx, --ov, --rknn, or run without flags for interactive selection." >&2
    exit 2
    ;;
esac

detect_hardware_backend() {
  # 1. Check NVIDIA GPU via nvidia-smi
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
    echo "rtx"
    return 0
  fi

  # 2. Check Rockchip NPU device nodes or SoC/device-tree strings
  if compgen -G "/dev/rknpu*" >/dev/null 2>&1 || [[ -e /dev/galcore ]]; then
    echo "rknn"
    return 0
  fi

  if [[ -r /proc/device-tree/compatible ]] && grep -qiE "rockchip|rk356[68]|rk3588|rv11" /proc/device-tree/compatible 2>/dev/null; then
    echo "rknn"
    return 0
  fi

  # 3. Default to OpenVINO for x86_64/ARM64 CPU/Intel GPU/NPU without NVIDIA or RKNN NPU
  echo "ov"
}

choose_backend() {
  local detected="$1"

  if [[ -n "${FORCED_BACKEND}" ]]; then
    echo "${FORCED_BACKEND}"
    return 0
  fi

  if [[ "${NON_INTERACTIVE}" -eq 1 ]] || [[ ! -t 0 ]]; then
    echo "${detected}"
    return 0
  fi

  echo ""
  echo "================================================="
  echo "BIPOD LINUX BACKEND SELECTION"
  echo "================================================="
  case "${detected}" in
    rtx)  echo "Autodetected capability : NVIDIA GPU (rtx -> RF-DETR + TensorRT)" ;;
    rknn) echo "Autodetected capability : Rockchip NPU (rknn -> RKNN NPU base)" ;;
    ov)   echo "Autodetected capability : General CPU/GPU/NPU (ov -> OpenVINO + YOLO26s)" ;;
  esac
  echo ""
  echo "Choose which backend environment to install:"
  echo "  1) RTX / TensorRT + RF-DETR (downloads & exports RF-DETR TRT engine)"
  echo "  2) OpenVINO + YOLO26s       (downloads & exports yolo26s OpenVINO model)"
  echo "  3) RKNN / Rockchip NPU      (installs NVR stack; provide your own .rknn model)"
  echo ""

  local default_num="2"
  [[ "${detected}" == "rtx" ]] && default_num="1"
  [[ "${detected}" == "rknn" ]] && default_num="3"

  while true; do
    read -r -p "Enter choice [1-3] (default ${default_num} [${detected}]): " reply
    reply="${reply:-${default_num}}"
    case "${reply}" in
      1|rtx|RTX)
        echo "rtx"
        return 0
        ;;
      2|ov|OV|openvino)
        echo "ov"
        return 0
        ;;
      3|rknn|RKNN)
        echo "rknn"
        return 0
        ;;
      *)
        echo "Invalid selection '${reply}'. Please enter 1, 2, or 3." >&2
        ;;
    esac
  done
}

install_common_apt_base() {
  echo "==> Updating apt and installing base Python/OpenCV system dependencies..."
  sudo apt-get update
  sudo apt-get install -y \
    python3-full \
    python3-venv \
    python3-pip \
    tzdata \
    libgl1 \
    libglib2.0-0
}

install_rtx_linux() {
  local venv_dir="${HOME}/bipod-rtx-env"
  local torch_version="2.5.1"
  local torchvision_version="0.20.1"
  local cuda_url="https://pytorch.org"
  local model_dir="${PWD}/rfdetr_trt_model"

  echo "================================================="
  echo "STARTING LINUX RTX (RF-DETR + TENSORRT) INSTALL"
  echo "================================================="

  install_common_apt_base
  sudo apt-get install -y python3-pycuda || true

  echo "==> Creating virtual environment at ${venv_dir}..."
  python3 -m venv --system-site-packages "${venv_dir}"
  # shellcheck disable=SC1091
  source "${venv_dir}/bin/activate"

  python -m pip install --upgrade pip wheel
  pip install numpy pillow tqdm opencv-python supervision av trackers mutagen PyYAML psutil flask tzdata
  pip install "inference-models[trt10]" "rfdetr[tensorrt]"
  pip uninstall -y torch torchvision
  pip install "torch==${torch_version}" "torchvision==${torchvision_version}" --index-url "${cuda_url}"

  echo "==> Verifying RTX / CUDA / NVR imports..."
  python -c "import torch, rfdetr, cv2, PIL, supervision, av, trackers, yaml, psutil, flask; from zoneinfo import ZoneInfo; ZoneInfo('Pacific/Auckland'); print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'CUDA not available'"

  echo "==> Downloading and exporting RF-DETR TensorRT engine to ${model_dir}..."
  mkdir -p "${model_dir}"
  python -c "from rfdetr import RFDETRLarge; m = RFDETRLarge(); print(m.export(format='trt', output_dir='${model_dir}'))"

  echo ""
  echo "================================================="
  echo "LINUX RTX INSTALL COMPLETE"
  echo "================================================="
  echo "Activate with: source ${venv_dir}/bin/activate"
  echo "Run sorter : python bipod_image.py --backend rtx -m ${model_dir}/rfdetr-large_fp16.trt -i ~/Pictures -o ~/Pictures_Sorted"
}

install_ov_linux() {
  local venv_dir="${HOME}/bipod-ov-env"
  local work_dir="${PWD}"

  echo "================================================="
  echo "STARTING LINUX OPENVINO (YOLO26S) INSTALL"
  echo "================================================="

  install_common_apt_base

  echo "==> Creating virtual environment at ${venv_dir}..."
  python3 -m venv "${venv_dir}"
  # shellcheck disable=SC1091
  source "${venv_dir}/bin/activate"

  python -m pip install --upgrade pip wheel
  pip install ultralytics openvino numpy pillow tqdm opencv-python supervision av trackers mutagen PyYAML psutil flask tzdata

  echo "==> Verifying OpenVINO / Ultralytics / NVR imports..."
  python -c "import openvino as ov, ultralytics, cv2, PIL, supervision, av, trackers, yaml, psutil, flask; from zoneinfo import ZoneInfo; ZoneInfo('Pacific/Auckland'); print('OpenVINO:', ov.__version__, 'Ultralytics:', ultralytics.__version__)"

  echo "==> Downloading and converting YOLO26s to OpenVINO format in ${work_dir}..."
  cd "${work_dir}"
  python -c "from ultralytics import YOLO; YOLO('yolo26s.pt').export(format='openvino', imgsz=640, nms=False)"

  echo ""
  echo "================================================="
  echo "LINUX OPENVINO INSTALL COMPLETE"
  echo "================================================="
  echo "Activate with: source ${venv_dir}/bin/activate"
  echo "Run sorter : python bipod_image.py --backend ov --device AUTO -m ${work_dir}/yolo26s_openvino_model -i ~/Pictures -o ~/Pictures_Sorted"
}

install_rknn_linux() {
  local venv_dir="${HOME}/bipod-rknn-env"

  echo "================================================="
  echo "STARTING LINUX RKNN NPU INSTALL"
  echo "================================================="
  echo "Skipping RF-DETR and YOLO26s export for RKNN target."

  install_common_apt_base

  echo "==> Creating virtual environment at ${venv_dir}..."
  python3 -m venv "${venv_dir}"
  # shellcheck disable=SC1091
  source "${venv_dir}/bin/activate"

  python -m pip install --upgrade pip wheel
  pip install numpy pillow tqdm opencv-python supervision av trackers mutagen PyYAML psutil flask tzdata

  # Install rknn-toolkit-lite2 if available in the active Python index; otherwise remind user.
  if ! pip install rknn-toolkit-lite2; then
    echo "WARNING: Could not pip-install rknn-toolkit-lite2 automatically." >&2
    echo "Install your board/SDK's rknn-toolkit-lite2 wheel inside ${venv_dir} before running RKNN inference." >&2
  fi

  echo "==> Verifying NVR base imports..."
  python -c "import cv2, PIL, supervision, av, trackers, yaml, psutil, numpy, flask; from zoneinfo import ZoneInfo; ZoneInfo('Pacific/Auckland'); print('RKNN base NVR imports OK')"

  if compgen -G "/dev/rknpu*" >/dev/null 2>&1; then
    local npu_group
    npu_group="$(stat -c '%G' /dev/rknpu* | head -n 1)"
    if [[ -n "${npu_group}" && "${npu_group}" != "root" ]] && ! id -nG "${USER}" | tr ' ' '\n' | grep -qx "${npu_group}"; then
      echo "NOTE: Add ${USER} to group '${npu_group}' for non-root NPU access:"
      echo "      sudo usermod -aG ${npu_group} ${USER}  (then log out and back in)"
    fi
  fi

  echo ""
  echo "================================================="
  echo "LINUX RKNN INSTALL COMPLETE"
  echo "================================================="
  echo "Activate with: source ${venv_dir}/bin/activate"
  echo "Run sorter : python bipod_image.py --backend rknn -m /path/to/model.rknn -i ~/Pictures -o ~/Pictures_Sorted"
}

DETECTED_BACKEND="$(detect_hardware_backend)"
SELECTED_BACKEND="$(choose_backend "${DETECTED_BACKEND}")"

case "${SELECTED_BACKEND}" in
  rtx)
    install_rtx_linux
    ;;
  ov)
    install_ov_linux
    ;;
  rknn)
    install_rknn_linux
    ;;
  *)
    echo "Unexpected backend selection: ${SELECTED_BACKEND}" >&2
    exit 1
    ;;
esac
