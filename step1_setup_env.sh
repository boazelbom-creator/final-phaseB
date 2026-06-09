#!/usr/bin/env bash
# STEP 1 — one-time environment setup for LOCAL LoRA training (WSL + RTX 5060 / Blackwell).
# Creates train_venv, installs Blackwell-compatible PyTorch + kohya sd-scripts, downloads
# the SD 1.5 base model. Run once before run_phase2.sh.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

echo ">>> [1/4] Python 3.12 venv"
python3.12 -m venv train_venv
./train_venv/bin/pip install -q --upgrade pip

echo ">>> [2/4] PyTorch + torchvision (CUDA 12.8 build for Blackwell sm_120)"
./train_venv/bin/pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
./train_venv/bin/python -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))"

echo ">>> [3/4] kohya sd-scripts + deps (torch already installed; not overridden)"
[ -d sd-scripts ] || git clone --depth 1 https://github.com/kohya-ss/sd-scripts.git
grep -vE '^\s*#|^\s*-e\s|^\s*$' sd-scripts/requirements.txt > /tmp/kohya_reqs.txt
./train_venv/bin/pip install -q -r /tmp/kohya_reqs.txt
./train_venv/bin/pip install -q -e ./sd-scripts --no-deps
./train_venv/bin/pip install -q matplotlib

echo ">>> [4/4] SD 1.5 base model"
mkdir -p models
./train_venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
               filename="v1-5-pruned-emaonly.safetensors", local_dir="models")
PY

echo ">>> environment setup complete. Next: bash run_phase2.sh"
