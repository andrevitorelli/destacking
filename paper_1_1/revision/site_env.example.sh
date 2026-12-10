# Site settings sourced by the paper 1.1 revision job scripts (*.slurm).  Copy to site_env.sh (not tracked) and edit.
# Slurm account/partition are read by sbatch at submission, so export them in the submitting shell (or pass
# --account/--partition to sbatch), e.g.  export SBATCH_ACCOUNT=myaccount SBATCH_PARTITION=mypartition
#
# Python environment with destacking, xlensing and their dependencies (pyproject.toml):
#   source /path/to/venv/bin/activate        # or: conda activate destacking
#   export PYTHONPATH=/path/to/xlensing:/path/to/destacking
#
# Data locations (destacking/paths.py):
#   export DESTACKING_DATA=/path/to/data              # default ~/destacking_data
#   export DES_Y6_RELEASE=/path/to/des_y6_release     # DES Y6 public files; default $DESTACKING_DATA/des_y6
#   export DES_Y6_PRODUCTS=/path/to/des_y6_products   # tables built from them; default $DESTACKING_DATA/des_y6_products
#   export WAZP_CAT=/path/to/wazp_clusters_with_delta_m.fits   # default $DESTACKING_DATA/real_data/...
