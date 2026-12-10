#!/bin/bash
#SBATCH --job-name=nautsim
#SBATCH --output=slurm_logs/o.%x_%j
#SBATCH --error=slurm_logs/e.%x_%j
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=240G
# usage: sbatch --time=48:00:00 --export=ALL,SIM=...npz,OUTP=.../naut_1,ARGS="" nautilus_sim_y6.slurm   (resumes from OUTP_checkpoint.hdf5)
# Submit from paper_1_1/revision (mkdir -p slurm_logs).  Site settings: account/partition via sbatch options or SBATCH_ACCOUNT /
# SBATCH_PARTITION in the submitting shell; Python environment and data locations in site_env.sh (see site_env.example.sh).
set -euo pipefail
# true peak memory at exit (cgroup v1; sacct MaxRSS adds up pages shared by forked workers)
trap 'f=/sys/fs/cgroup/memory/slurm/uid_$(id -u)/job_${SLURM_JOB_ID}/memory.max_usage_in_bytes; if [ -r "$f" ]; then echo "CGROUP_PEAK_MEM_GB $(awk '"'"'{printf "%.1f", $1/1073741824}'"'"' "$f")"; fi' EXIT
cd "$SLURM_SUBMIT_DIR"
if [ -f site_env.sh ]; then source site_env.sh; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -W ignore -u nautilus_sim_y6.py $SIM $OUTP --ncpu $SLURM_CPUS_PER_TASK $ARGS
echo ALL_DONE
