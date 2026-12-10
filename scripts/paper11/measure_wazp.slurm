#!/bin/bash
#SBATCH --job-name=measwazp
#SBATCH --output=slurm_logs/o.%x_%j
#SBATCH --error=slurm_logs/e.%x_%j
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
# WaZP Y6 measurement: clusters + random points (measure_y6.py); the randoms give the LSS covariance L(z) (lss_cov_wazp.py).
# The sample file comes from wazp_sample_y6.py (writes $OUT/wazp_sample_y6.fits).
# usage: sbatch --time=HH:MM:SS --export=ALL,TAG=wazp,ARGS="--nrand 10 [--first 50]" measure_wazp.slurm
# Submit from scripts/paper11 (mkdir -p slurm_logs).  Site settings: account/partition via sbatch options or SBATCH_ACCOUNT /
# SBATCH_PARTITION in the submitting shell; Python environment and data locations in site_env.sh (see site_env.example.sh).
set -euo pipefail
# true peak memory at exit (cgroup v1; sacct MaxRSS adds up pages shared by forked workers)
trap 'f=/sys/fs/cgroup/memory/slurm/uid_$(id -u)/job_${SLURM_JOB_ID}/memory.max_usage_in_bytes; if [ -r "$f" ]; then echo "CGROUP_PEAK_MEM_GB $(awk '"'"'{printf "%.1f", $1/1073741824}'"'"' "$f")"; fi' EXIT
cd "$SLURM_SUBMIT_DIR"
if [ -f site_env.sh ]; then source site_env.sh; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=${DESTACKING_DATA:-$HOME/destacking_data}
OUT=${OUT:-$D/output/paper11_y6/cov}
cd ../y6
python -W ignore -u measure_y6.py $OUT/wazp_sample_y6.fits --tag $TAG --margin b --ncpu $SLURM_CPUS_PER_TASK --out $OUT $ARGS
echo ALL_DONE
