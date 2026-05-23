#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
PYTHON_BIN="${PYTHON:-python3}"

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

VENV_PYTHON="${VENV_DIR}/bin/python"
VENV_PIP="${VENV_DIR}/bin/pip"

if ! "${VENV_PYTHON}" -c "import numpy, torch, transformers, huggingface_hub" >/dev/null 2>&1; then
  "${VENV_PIP}" install -r "${ROOT_DIR}/requirements.txt"
fi

exec "${VENV_PYTHON}" "${ROOT_DIR}/Tensor Parallelism Inference/tensor_parallel_inference.py" "$@"
