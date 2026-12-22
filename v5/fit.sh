#!/bin/bash
#SBATCH -p cpu
#SBATCH -J ich5fit
#SBATCH -c 6
#SBATCH --mem=20G
#SBATCH -t 00:50:00
#SBATCH -o fit-%j.log
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ICH_ROOT="${ICH_ROOT:?Set ICH_ROOT}"
python -u fit.py "$1"
