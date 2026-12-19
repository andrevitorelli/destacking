#!/bin/bash
#SBATCH --job-name=fity6
#SBATCH --output=slurm_logs/o.%x_%j
#SBATCH --error=slurm_logs/e.%x_%j
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=37
#SBATCH --mem=64G
# usage: sbatch --time=HH:MM:SS --export=ALL,SIM=...npz,OUTJ=...json,ARGS="" fit_sim_y6.slurm
# Chained fit (fits longer than one job): add CHAIN=1 [MAXSEG=8].  Python runs with --chain and a deadline 3 h before the
# job's end (FIT_MARGIN); when it exits with code 99 the next segment is submitted with the same resources and resumes.
# ARGS must not contain commas (sbatch --export splits on them; e.g. pass --fix lists another way).
# Submit from paper_1_1/revision (mkdir -p slurm_logs).  Site settings: account/partition via sbatch options or SBATCH_ACCOUNT /
# SBATCH_PARTITION in the submitting shell; Python environment and data locations in site_env.sh (see site_env.example.sh).
set -euo pipefail
# true peak memory at exit (cgroup v1; sacct MaxRSS adds up pages shared by forked workers)
trap 'f=/sys/fs/cgroup/memory/slurm/uid_$(id -u)/job_${SLURM_JOB_ID}/memory.max_usage_in_bytes; if [ -r "$f" ]; then echo "CGROUP_PEAK_MEM_GB $(awk '"'"'{printf "%.1f", $1/1073741824}'"'"' "$f")"; fi' EXIT
cd "$SLURM_SUBMIT_DIR"
if [ -f site_env.sh ]; then source site_env.sh; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "${CHAIN:-0}" = "1" ]; then
    SEG=${SEG:-1}; MAXSEG=${MAXSEG:-8}
    export FIT_DEADLINE=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)
    echo "chain segment $SEG of at most $MAXSEG; job ends $(date -d @"$FIT_DEADLINE")"
    rc=0; python -W ignore -u fit_sim_y6.py $SIM $OUTJ --ncpu $SLURM_CPUS_PER_TASK --chain $ARGS || rc=$?
    if [ "$rc" = "99" ]; then
        if [ "$SEG" -ge "$MAXSEG" ]; then echo "CHAIN_STOP: reached MAXSEG=$MAXSEG"; exit 1; fi
        read -r TL MEM <<< "$(squeue -h -j "$SLURM_JOB_ID" -o '%l %m')"
        NEXT=$(sbatch --parsable --job-name="$SLURM_JOB_NAME" --time="$TL" --mem="$MEM" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
               --account="$SLURM_JOB_ACCOUNT" --partition="$SLURM_JOB_PARTITION" \
               --export=ALL,SIM="$SIM",OUTJ="$OUTJ",ARGS="$ARGS",CHAIN=1,SEG=$((SEG + 1)),MAXSEG="$MAXSEG" fit_sim_y6.slurm)
        echo "CHAIN_NEXT $NEXT (segment $((SEG + 1)))"; exit 0
    fi
    [ "$rc" = "0" ] || exit "$rc"
else
    python -W ignore -u fit_sim_y6.py $SIM $OUTJ --ncpu $SLURM_CPUS_PER_TASK $ARGS
fi
echo ALL_DONE
