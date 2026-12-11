# Paper 1.1 revision: DES Y6 lensing and the latent-variable joint likelihood

This folder holds the scripts of the revised analysis. The likelihood itself lives in the package: `destacking/latent.py`
(per-cluster latent mass, concentration and centring; optional per-node covariance with halo-shape and correlated-halo
terms; shear-calibration and source-redshift nuisances), with `destacking/offsets.py` (miscentred NFW profiles),
`destacking/selection.py`, `destacking/lx.py` and `destacking/lss.py` (large-scale-structure covariance L(z), held
constant below the lowest measured redshift). Install with `pip install -e ".[y6]"` plus `xlensing`
(see `pyproject.toml`).

## Data and locations

All paths come from `destacking/paths.py`: `$DESTACKING_DATA` (default `~/destacking_data`), with overrides
`DES_Y6_RELEASE` (DES Y6 public files: metadetect catalogue, gold, joint mask), `DES_Y6_PRODUCTS` (tables built here)
and `WAZP_CAT` (WaZP catalogue with magnitude gaps). Batch jobs (`*.slurm`) take site settings from `site_env.sh`
(copy `site_env.example.sh`); submit from this folder after `mkdir -p slurm_logs`.

## Steps

1. **Y6 sources** (`y6/`): `mdet_weights.py` (shear weights), `match_gold.py` (DNF photo-z), `build_sources.py`
   (source tables), `y6_footprint_map.py` (coverage map; `y6_footprint.py` applies the cut).
2. **WaZP sample and selection**: `wazp_sample_y6.py` (lens list), `snr_selection.py` (S/N >= 3 model,
   `wazp_snr_model.json`).
3. **Covariance ingredients**: `measure_wazp.slurm` (`y6/measure_y6.py` on the clusters + random points),
   `lss_cov_wazp.py MEAS_DIR OUT_DIR` (large-scale-structure covariance L(z) from the random points; the fit and the
   simulations read OUT_Y6/cov/lss_wazp/lss_cov_wazp.json), `intrinsic_wazp.py` (halo-shape and correlated-halo tables,
   OUT_Y6/cov/intrinsic_wazp.npz).  The measurement also records each cluster's response to a common source-redshift
   shift (dz nuisance).
4. **Simulations**: `sim_y6.py population` then `sim_y6.py lensing` (real Y6 sources, triaxial haloes), fitted with
   `fit_sim_y6.py` (maximum likelihood + Hessian; 18 parameters with the full covariance, `--cov shape` for the
   shape-noise-only likelihood) or `nautilus_sim_y6.py`; `simfit.slurm` runs one realisation end to end.  The lensing
   stage adds large-scale-structure and correlated-halo noise (`--no-cov-noise` to switch off).
5. **Checks** used in the bias studies: `check_sim_y6.py`, `profile_truth_check.py`, `population_truth_check.py`,
   `hetero_error_check.py`, `zbias_check.py`, `mock_from_sim.py`, `quad_check_y6.py`; quadrature choices from
   `bench_latent_engine.py`, `shift_metric.py`, `binavg_test.py`, `cscatter_test.py`.

## Tests

`pytest tests/test_latent.py` (exact limits, direct evaluation) and `pytest -m slow tests/test_latent.py` (bias of the
likelihood on mocks from its own generative model, in units of the full-sample error). Run both after any change to the
likelihood.
