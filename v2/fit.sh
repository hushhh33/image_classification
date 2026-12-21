#!/bin/bash
#SBATCH -p cpu
#SBATCH -c 6
#SBATCH --mem=12G
#SBATCH -t 00:30:00
#SBATCH -J ichfit
#SBATCH -o fit-%j.log
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u fit.py "$1"
