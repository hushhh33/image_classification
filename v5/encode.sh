#!/bin/bash
#SBATCH -J ich5vol
#SBATCH -o vol-%j.log
#SBATCH --mem=32G
#SBATCH -t 02:00:00
set -euo pipefail
umask 077
export ICH_ROOT="${ICH_ROOT:?Set ICH_ROOT}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
(cd "$ICH_ROOT/v5" && sha256sum -c vision.sha256)
python -u encode.py "$1"
