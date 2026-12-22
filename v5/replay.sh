#!/bin/bash
#SBATCH -p cpu
#SBATCH -J ich5chk
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:50:00
#SBATCH -o check-%j.log
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ICH_ROOT="${ICH_ROOT:?Set ICH_ROOT}"
python -u replay.py "$1" "$2"
