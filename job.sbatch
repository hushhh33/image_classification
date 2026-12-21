#!/bin/bash
#SBATCH -p cpu
#SBATCH -c 6
#SBATCH --mem=12G
#SBATCH -t 00:40:00
#SBATCH -J ich
#SBATCH -o ich-%j.log
set -euo pipefail
umask 077
cd $HOME/ich_course
root=${ICH_ROOT:-$HOME/ich_course}
py=python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ${1:-full} == full ]]; then
  (cd "$root" && sha256sum --quiet -c "$HOME/ich_course/checksums.txt")
  "$py" -u extract.py "$root"
fi
"$py" -u classify.py "$root" "$root/run_$SLURM_JOB_ID"
