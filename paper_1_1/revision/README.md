# Paper 1.1 revision: runbook

This folder holds the scripts of the revised analysis of paper 1.1 (DES Y6 sources, WaZP clusters, the latent-variable
joint likelihood, and the stacked comparison). This file lists, in order, the commands that take the public catalogues
to every number of the revision. The model itself is described in `docs/MANUAL.md` §10 and in the docstrings of
`destacking/latent.py`; each script's docstring gives its equations and options.

## 0. Set-up

Install the package and its dependencies (`pyproject.toml`), plus `xlensing` (not on PyPI):

```
pip install -e ".[y6]"          # from the repository root
pip install -e /path/to/xlensing
```

All file locations come from `destacking/paths.py`:

| Variable | Meaning | Default |
|---|---|---|
| `DESTACKING_DATA` | root of all data and outputs | `~/destacking_data` |
| `DES_Y6_RELEASE` | DES Y6 public files (metadetect catalogue, gold, joint mask) | `$DESTACKING_DATA/des_y6` |
| `DES_Y6_PRODUCTS` | tables built from them (step 1) | `$DESTACKING_DATA/des_y6_products` |
| `WAZP_CAT` | WaZP catalogue with magnitude gaps | `$DESTACKING_DATA/real_data/wazp_clusters_with_delta_m.fits` |

Below, `OUT` stands for `$DESTACKING_DATA/output/paper11_y6`. Every script runs on a workstation, but steps 1, 3, 5 and 7
hold the Y6 source table (about 5 GB) or need tens of cores for hours, so they are written as Slurm jobs. To use them:
copy `site_env.example.sh` to `site_env.sh` and edit it (Python environment, data variables), export
`SBATCH_ACCOUNT`/`SBATCH_PARTITION` if your site needs them, `mkdir -p slurm_logs`, and submit from this folder. Each job
prints `ALL_DONE` at the end and its true peak memory (`CGROUP_PEAK_MEM_GB`). Without Slurm, run the `python` line inside
the `.slurm` file directly.

Check the installation with the fast tests (about a minute):

```
pytest                     # from the repository root; the slow end-to-end tests are skipped by default
pytest -m slow             # likelihood bias on mocks from its own generative model (> 30 min)
```

Run both after any change to `destacking/latent.py`.

## 1. DES Y6 source tables (`y6/`)

```
cd y6
python mdet_weights.py                 # shear weights of the metadetect catalogue
python match_gold.py                   # DNF photo-z from Y6 gold, per source
python build_sources.py                # source tables (noshear, 1p, 1m, 2p, 2m) in DES_Y6_PRODUCTS
python y6_footprint_map.py             # coverage map; y6_footprint.py applies the 80% coverage cut
cd ..
```

## 2. WaZP sample and selection model

```
python wazp_sample_y6.py               # -> OUT/cov/wazp_sample_y6.fits (NGALS > 25, z < 0.7, Delta m > 0)
python snr_selection.py FIGDIR         # truncated fit of the S/N >= 3 selection -> FIGDIR/snr_selection.json
```

The fit parameters (`"fit"` → `"params"`) are copied into `wazp_snr_model.json` (committed, with the functional form
and the catalogue version), which the simulations and the likelihood read.

## 3. Measurement on the real clusters and the covariance ingredients

```
sbatch --time=12:00:00 --export=ALL,TAG=wazp_dz,ARGS="--nrand 10" measure_wazp.slurm
#   y6/measure_y6.py on the clusters and 10 random points each -> OUT/cov/wazp_dz/{sums,lenses}.npz
python lss_cov_wazp.py OUT/cov/wazp_dz OUT/cov/lss_wazp      # large-scale-structure covariance L(z) from the randoms
python intrinsic_wazp.py OUT/cov/intrinsic_wazp.npz           # halo-shape and correlated-halo covariance tables
```

The likelihood and the simulations read `OUT/cov/lss_wazp/lss_cov_wazp.json` and `OUT/cov/intrinsic_wazp.npz` by
default. `cross_cov_wazp.py` and `cross_cov_impact.py` measure the covariance between clusters and show that it can be
neglected (report of 2026-12-10).

## 4. Real-data input of the likelihood

```
python y6/lens_area_y6.py OUT/cov/wazp_dz --ncpu 8
python real_y6.py OUT/cov/wazp_dz OUT/cov/wazp_sample_y6.fits OUT/real/real_y6_barea.npz --boost-area
```

This applies the shear response, subtracts the random-point signal and corrects for the boost per stack, and writes the
per-cluster profiles, variances and source-redshift responses in the same format as a simulated realisation. The boost
is a ratio of densities: weighted sources per unit unmasked area around the clusters over the same around their random
points (`--boost-area`). `lens_area_y6.py` measures the unmasked area of every lens's radial bins on the full-resolution
Y6 joint mask; clusters and random points are masked differently (about 6% more unmasked area within 0.3 Mpc of
clusters, 1.5% less at 3-4 Mpc), so a ratio of counts per lens would mix the mask into the boost. The boost curve is
fitted as in the submitted paper (GLS against the full cluster-bootstrap covariance). The earlier input
`real_y6_bnorm.npz` (`--boost-norm`, counts per lens relative to the outer level) is superseded.

## 5. Triaxiality correction

```
python triax_profile_calib.py OUT/triax_calib --ndraw 20000 --ncpu 12
```

This gives the shifts a spherical-NFW fit makes on triaxial haloes: Δa = +0.0155, Δc0 = −0.0155 for the paper set-up.
The correction is applied after the fit, to the real-data result only (a → a − 0.0155, c0 → c0 + 0.0155), and the
results are reported with and without it.

## 6. DES-like simulations and the γ_cm scan

One realisation is two stages: `population` draws the clusters, `lensing` shears synthetic source fields. `simfit.slurm`
runs both and then the maximum-likelihood fit:

```
sbatch --time=04:30:00 --export=ALL,OUTD=OUT/sims_y6_scan/g3,SEED=301,GAMMA=0.0833333,POP=1,FARGS="--fit-budget 10800" simfit.slurm
```

The scan uses seven values γ_cm = n/36 (n = 0, …, 6), in folders `g{n}`, with seeds 1–12 for n = 0 and 100n+1 to
100n+12 otherwise (84 realisations). Each produces `pop_SEED.npz`, `sim_SEED.npz` (the likelihood input) and
`fit_SEED.json` (best fit, errors from the Hessian, convergence checks).

Plots and summaries of the scan:

```
python plot_scan_summary.py OUT/sims_y6_scan OUT/figs/scan_summary
python plot_gamma_offset.py OUT/sims_y6_scan OUT/figs/gamma_offset
python plot_pulls.py OUT/figs/pulls "DES-like scan" OUT/sims_y6_scan/g*/fit_*.json
```

## 7. Nested sampling: one simulation and the real data

```
sbatch --time=12:00:00 --cpus-per-task=64 --mem=128G --export=ALL,SIM=OUT/sims_y6_scan/g0/sim_4.npz,OUTP=OUT/naut/naut_4,ARGS="" nautilus_sim_y6.slurm
sbatch --time=12:00:00 --cpus-per-task=64 --mem=128G --export=ALL,SIM=OUT/real/real_y6_barea.npz,OUTP=OUT/real/naut_barea,ARGS="" nautilus_sim_y6.slurm
```

A run needs about 90,000 likelihood calls (about 36 hours on 64 cores). It writes a checkpoint
(`OUTP_checkpoint.hdf5`) and resumes from it, so when a job reaches its time limit, submit the same command again. The
run is complete when the log prints `DONE nautilus`; the weighted posterior samples are in `OUTP.npz` (points, log_w,
log_l, names) and the summary in `OUTP.json`. Realisation 4 is the simulation used
for this check because its maximum-likelihood fit is the closest to the truth (realisation 1 is an outlier).

Comparison with the maximum-likelihood fit of the same realisation:

```
python plot_naut_vs_ml.py OUT/naut/naut_4 OUT/sims_y6_scan/g0/fit_4.json OUT/figs/naut_vs_ml.png
python corner_naut.py     OUT/naut/naut_4 OUT/sims_y6_scan/g0/fit_4.json OUT/figs/corner_naut_4.png
```

## 8. Stacked analyses (comparison with the joint fit)

For each realisation of the scan (`stacks_y6.py` builds the stacks: 3 redshift × 4 richness bins × magnitude-gap
terciles, at least 50 clusters each, covariance from 500 bootstrap resamples of the member clusters, Hartlap factor):

```
python twostep_y6.py  OUT/sims_y6_scan/g3/sim_301.npz OUT/stacks/twostep_g3_s301.json --ncpu 12
python fit_stack_y6.py OUT/sims_y6_scan/g3/sim_301.npz OUT/stacks/forward_g3_s301.json --ncpu 12
python analyse_stack_scan.py OUT/sims_y6_scan OUT/stacks OUT/stacks/summary.json OUT/figs/gamma_three_methods
```

`twostep_y6.py` fits each stack with nautilus and regresses the stack masses and concentrations; `fit_stack_y6.py`
fits the forward-modelled stacked profiles with the joint fit's population model. The stacks do not constrain the
richness and concentration scatters, so `fit_stack_y6.py` fixes them at the simulation truth by default
(`--fix-truth`); on real data, give their values with `--fix sig_lnc=…,sig_lnlam=…`. Both fits take a few minutes on
12 cores.

On the real data the scatters are fixed at the joint fit's medians, with the simulation values as a sensitivity check:

```
python fit_stack_y6.py OUT/real/real_y6_barea.npz OUT/real/stacks/forward_jointscat.json --ncpu 12 --fix sig_lnlam=0.0786,sig_lnc=0.2709
python fit_stack_y6.py OUT/real/real_y6_barea.npz OUT/real/stacks/forward_simscat.json   --ncpu 12 --fix sig_lnlam=0.30,sig_lnc=0.35
python twostep_y6.py   OUT/real/real_y6_barea.npz OUT/real/stacks/twostep.json           --ncpu 12
```

## 9. Covariance between clusters

`pair_residual_cov.py` measures how much the product likelihood understates the errors because overlapping clusters
share sources and large-scale structure, including the clustering of clusters: it compares the sum of products of
the per-cluster score vectors over overlapping pairs with the same sum after permuting partners within redshift
slices, at the best fit (see its docstring for the inputs: the measurement, the shared-shape-noise and random-pair
LSS cross-covariances of `cross_cov_wazp.py` and `lss_cross_wazp.py`).

## 10. Systematic budget of the real-data fit

Maximum-likelihood fits of the real data, each started from the nautilus maximum-likelihood point
(`fit_sim_y6.py` accepts the real-data input and its `.json`); the budget is the shift of each variant from the baseline:

```
S="--start-from OUT/real/naut_barea_maxl.json --fit-budget 10800"
sbatch --time=04:30:00 --export=ALL,SIM=OUT/real/real_y6_barea.npz,OUTJ=OUT/real/sys/sys_base.json,ARGS="$S" fit_sim_y6.slurm
sbatch --time=04:30:00 --export=ALL,SIM=OUT/real/real_y6.npz,OUTJ=OUT/real/sys/sys_rawboost.json,ARGS="$S" fit_sim_y6.slurm
sbatch --time=04:30:00 --export=ALL,SIM=OUT/real/real_y6_barea.npz,OUTJ=OUT/real/sys/sys_dz04.json,ARGS="$S --dz-prior 0.04" fit_sim_y6.slurm
sbatch --time=04:30:00 --export=ALL,SIM=OUT/real/real_y6_barea.npz,OUTJ=OUT/real/sys/sys_drop0.json,ARGS="$S --drop-bins 0" fit_sim_y6.slurm
sbatch --time=04:30:00 --export=ALL,SIM=OUT/real/real_y6_barea.npz,OUTJ=OUT/real/sys/sys_despali.json,ARGS="$S --hmf despali16" fit_sim_y6.slurm
```

`real_y6.npz` is the input built without `--boost-norm` (raw boost). Richness–orientation coupling: paired
simulations (same random draws) without and with the coupling at the upper limit, seeds 1–5:

```
sbatch --time=04:30:00 --export=ALL,OUTD=OUT/sims_y6_sys/eps0,SEED=1,GAMMA=0.0,POP=1,PARGS="--orient-eps 0 --paired-rng",FARGS="--fit-budget 10800" simfit.slurm
sbatch --time=04:30:00 --export=ALL,OUTD=OUT/sims_y6_sys/eps1,SEED=1,GAMMA=0.0,POP=1,PARGS="--orient-eps 1 --paired-rng",FARGS="--fit-budget 10800" simfit.slurm
```

Halo-shape model of the triaxiality correction: `python triax_profile_calib.py OUT/triax_calib_dmo --shapes bon15`
(dark-matter-only shapes, against the default hydrodynamic ones).

## 11. Diemer & Joyce (2019) concentration relation

The power-law concentration relation replaced by the Diemer & Joyce (2019) model with a_0, b_0 and c_alpha free
(kappa, a_1, b_1 at the published median values) plus the magnitude-gap term (`destacking.latent`, `cmodel="diemer"`):

```
sbatch --time=05:00:00 --export=ALL,SIM=OUT/real/real_y6_barea.npz,OUTJ=OUT/real/sys/diemer_real.json,ARGS="--cmodel diemer --start-from OUT/real/naut_barea_maxl.json --fit-budget 12600" fit_sim_y6.slurm
```

## 12. LSST-like simulations

80,000 clusters, 30 sources per arcmin², 8 radial bins with centres 0.16–3.98 Mpc. The 8-bin grid needs its own
intrinsic-covariance tables and triaxiality correction:

```
python intrinsic_wazp.py OUT/cov/intrinsic_wazp_8.npz --grid 8
python triax_profile_calib.py OUT/triax_calib_g8 --ndraw 20000 --ncpu 12 --grid 8
sbatch --time=02:00:00 --export=ALL,CMD="sim_y6.py population OUT/sims_y6_lsst/g3 301 --gamma 0.0833333 --n 80000" pyjob.slurm
sbatch --time=02:00:00 --export=ALL,OUTD=OUT/sims_y6_lsst/g3,SEED=301,ARGS="--density 30 --grid 8" sim_y6.slurm
```

The lensing stage picks `intrinsic_wazp_8.npz` for the 8-bin grid and writes the fit-grid sums as `sums8`.

## Where decisions are recorded

Each choice that changed a result is stated, with its date and the reason, in the docstring of the script that
implements it: the boost normalisation (`real_y6.py`), the source-redshift response and weights (`y6/measure_y6.py`),
the synthetic source fields of the simulations (`sim_y6.py`), the quadrature settings of the likelihood
(`destacking/latent.py`), the fixed scatters of the stacked fits (`fit_stack_y6.py`) and the triaxiality correction
(`triax_profile_calib.py`).

## Other scripts

Checks used during the bias studies, kept so their results can be reproduced: `check_sim_y6.py`,
`profile_truth_check.py`, `population_truth_check.py`, `hetero_error_check.py`, `zbias_check.py`, `mock_from_sim.py`,
`mock_fullcov.py`, `recov_sim_y6.py`, `gap_mass_tests.py`, `forward_mr_checks.py`. Quadrature and speed studies:
`quad_check_y6.py`, `bench_latent_engine.py`, `bench_nautilus.py`, `shift_metric.py`, `binavg_test.py`,
`cscatter_test.py`.
