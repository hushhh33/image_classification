#!/bin/bash
#SBATCH -p defq

#SBATCH -c 3
#SBATCH -J ich6cv
#SBATCH --mem=14G
#SBATCH -t 00:45:00
#SBATCH -o base-%j.log
set -euo pipefail
umask 077
export ICH_ROOT="${ICH_ROOT:?Set ICH_ROOT}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u base.py
