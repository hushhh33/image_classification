#!/bin/bash
#SBATCH -p cpu
#SBATCH -c 2
#SBATCH --mem=6G
#SBATCH -t 00:10:00
#SBATCH -J ichcheck
#SBATCH -o check-%j.log
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
python -u replay.py "$1" "$2"
