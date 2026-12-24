#!/bin/bash
#SBATCH -p defq

#SBATCH -c 1
#SBATCH -J ich6meta
#SBATCH --mem=6G
#SBATCH -t 00:45:00
#SBATCH -o meta-%j.log
set -euo pipefail
umask 077
export ICH_ROOT="${ICH_ROOT:?Set ICH_ROOT}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u fusion.py "$1"
