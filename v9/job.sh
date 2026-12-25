#!/bin/bash
#SBATCH -p cpu
#SBATCH -c 12
#SBATCH --mem=24G
#SBATCH -t 00:45:00
#SBATCH -J ich9
#SBATCH -o run-%j.log
set -euo pipefail
umask 077
export ICH_ROOT="${ICH_ROOT:?Set ICH_ROOT}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u "$@"
