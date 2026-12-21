#!/bin/bash
#SBATCH -p cpu
#SBATCH -c 10
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -J ichenc
#SBATCH -o enc-%j.log
set -euo pipefail
umask 077
export PYTHONPATH=${DINOV3_PARENT:?Set DINOV3_PARENT to the parent of the dinov3 package}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
python -u encode.py
