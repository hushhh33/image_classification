#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -J ich8
#SBATCH --mem=20G
#SBATCH -t 01:00:00
#SBATCH -o run-%j.log
set -euo pipefail
umask 077
export ICH_ROOT="${ICH_ROOT:?Set ICH_ROOT}"
export PYTHONPATH="${DINOV3_PARENT:?Set DINOV3_PARENT}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u "$@"
