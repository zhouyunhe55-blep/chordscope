# Source this file before manual inference.
source /root/miniconda3/etc/profile.d/conda.sh
conda activate moss-music
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/chordscope/cache/huggingface
export XDG_CACHE_HOME=/root/autodl-tmp/chordscope/cache
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=8
