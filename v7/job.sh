#!/bin/bash
#SBATCH -p defq

#SBATCH -c 12
#SBATCH --mem=24G
#SBATCH -t 00:40:00
#SBATCH -J ich7
#SBATCH -o run-%j.log
set -euo pipefail
umask 077
export ICH_ROOT="${ICH_ROOT:?Set ICH_ROOT}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u "$@"
