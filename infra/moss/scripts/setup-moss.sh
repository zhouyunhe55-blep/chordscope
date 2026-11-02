#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/chordscope
source /root/miniconda3/etc/profile.d/conda.sh
if [[ ! -x /root/miniconda3/envs/moss-music/bin/python ]]; then
  conda create -n moss-music python=3.12 ffmpeg=7 pip -y --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
fi
conda activate moss-music
export PIP_NO_CACHE_DIR=1
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
cd "$ROOT/MOSS-Music"
cuda_wheels=()
for wheel in "$ROOT"/cache/wheels/nvidia*.whl; do [[ ! -f "$wheel" ]] || cuda_wheels+=("$wheel"); done
python -m pip install --find-links "$ROOT/cache/wheels" -i https://pypi.tuna.tsinghua.edu.cn/simple -e . torch==2.9.1 torchaudio==2.9.1 transformers==4.57.1 'huggingface_hub==0.36.2' gradio==6.9.0 accelerate "${cuda_wheels[@]}"
cd "$ROOT/MOSS-Music/sglang"
python -m pip install -e python torchvision==0.24.1 'nvidia-cutlass-dsl==4.3.4' -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip check > "$ROOT/reports/pip-check-before-cudnn.txt" 2>&1
python -m pip install nvidia-cudnn-cu12==9.16.0.29 -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip check > "$ROOT/reports/pip-check.txt" 2>&1 || true
python "$ROOT/scripts/check-runtime.py"
python -m pip freeze > "$ROOT/reports/requirements.freeze.txt"
conda env export --no-builds > "$ROOT/reports/environment.yml"
echo SETUP_COMPLETE
