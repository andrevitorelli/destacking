#!/bin/bash
#SBATCH --job-name=simfit
#SBATCH --output=slurm_logs/o.%x_%j
#SBATCH --error=slurm_logs/e.%x_%j
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=37
#SBATCH --mem=64G
# One realisation end to end: [population] -> lensing -> fit.
# usage: sbatch --time=04:00:00 --export=ALL,OUTD=...,SEED=2,GAMMA=0.1,POP=1,PARGS="",LARGS="",TAG="",FARGS="" simfit.slurm
#   PARGS go to the population stage (e.g. "--orient-eps 1 --paired-rng").
# Measured 2026-12-11 (full-covariance fit, ~15,800 clusters): 1.5-1.9 h, peak 51 GB, CPU efficiency 81-94%.
# Simulated-redshift populations (2026-12-11, 5 fits): 2.6-3.3 h (2,600-3,500 calls; Hessian ~35 min), peak 49-51 GB.
# With --time=04:00:00 pass FARGS="--fit-budget 10800" so the optimiser stops in time for the Hessian.
#   POP=1 draws the population (pop_SEED.npz); TAG must match the lensing flags (e.g. _sph_exactz); FARGS go to the fit.
# Submit from paper_1_1/revision (mkdir -p slurm_logs).  Site settings: account/partition via sbatch options or SBATCH_ACCOUNT /
# SBATCH_PARTITION in the submitting shell; Python environment and data locations in site_env.sh (see site_env.example.sh).
set -euo pipefail
# true peak memory at exit (cgroup v1; sacct MaxRSS adds up pages shared by forked workers)
trap 'f=/sys/fs/cgroup/memory/slurm/uid_$(id -u)/job_${SLURM_JOB_ID}/memory.max_usage_in_bytes; if [ -r "$f" ]; then echo "CGROUP_PEAK_MEM_GB $(awk '"'"'{printf "%.1f", $1/1073741824}'"'"' "$f")"; fi' EXIT
cd "$SLURM_SUBMIT_DIR"
if [ -f site_env.sh ]; then source site_env.sh; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "${POP:-0}" = "1" ]; then python -W ignore -u sim_y6.py population $OUTD $SEED --gamma $GAMMA ${TRUTHF:+--truth $TRUTHF} ${PARGS:-}; fi
python -W ignore -u sim_y6.py lensing $OUTD $SEED --ncpu $SLURM_CPUS_PER_TASK ${LARGS:-}
python -W ignore -u fit_sim_y6.py $OUTD/sim_${SEED}${TAG:-}.npz $OUTD/fit_${SEED}${TAG:-}${FTAG:-}.json --ncpu $SLURM_CPUS_PER_TASK ${FARGS:-}
echo ALL_DONE
