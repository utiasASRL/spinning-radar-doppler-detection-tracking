#!/usr/bin/env bash
# Build the `rafd` conda env (torch 2.x, cu121). Idempotent-ish.
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda create -y -n rafd python=3.10
conda activate rafd
pip install --no-input torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install --no-input numpy==1.26.4 opencv-python shapely==2.0.7 einops pyyaml tqdm tensorboard matplotlib scipy
python -c "import torch; print('TORCH', torch.__version__, 'CUDA', torch.cuda.is_available(), 'NGPU', torch.cuda.device_count())"
echo "RAFD_ENV_BUILD_DONE"
