#!/bin/bash
#SBATCH -J ichview
#SBATCH -t 01:00:00
#SBATCH --mem=16G
#SBATCH -o view-%j.log
set -euo pipefail
umask 077
export ICH_ROOT="${ICH_ROOT:?Set ICH_ROOT}"
export PYTHONPATH="${DINOV3_PARENT:?Set DINOV3_PARENT}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u encode.py "$1"
