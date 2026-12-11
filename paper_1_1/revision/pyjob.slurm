#!/bin/bash
#SBATCH --job-name=pyjob
#SBATCH --output=slurm_logs/o.%x_%j
#SBATCH --error=slurm_logs/e.%x_%j
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# Short analysis job: runs one script of this directory with the given arguments; --ncpu is set from the allocation.
# usage: sbatch --job-name=NAME --export=ALL,CMD="cross_cov_wazp.py" pyjob.slurm
#        sbatch --job-name=NAME --export=ALL,CMD="lss_cross_wazp.py --k 20" pyjob.slurm
# Sizes (2026-12-11): cross_cov_wazp.py 15 s, lss_cross_wazp.py --k 20 ~25 min on 32 cores; both hold the Y6 source table
# (~5 GB, shared by the forked workers).  Keep the defaults lean: raise --mem/--time on the sbatch line only if needed.
# Submit from paper_1_1/revision (mkdir -p slurm_logs).  Site settings: account/partition via sbatch options or SBATCH_ACCOUNT /
# SBATCH_PARTITION in the submitting shell; Python environment and data locations in site_env.sh (see site_env.example.sh).
set -euo pipefail
trap 'f=/sys/fs/cgroup/memory/slurm/uid_$(id -u)/job_${SLURM_JOB_ID}/memory.max_usage_in_bytes; if [ -r "$f" ]; then echo "CGROUP_PEAK_MEM_GB $(awk '"'"'{printf "%.1f", $1/1073741824}'"'"' "$f")"; fi' EXIT
cd "$SLURM_SUBMIT_DIR"
if [ -f site_env.sh ]; then source site_env.sh; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -W ignore -u $CMD --ncpu $SLURM_CPUS_PER_TASK
echo ALL_DONE
