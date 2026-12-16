# destacking — User Manual

> **Reproducing paper 1.1:** see [`paper_1_1/README.md`](../paper_1_1/README.md). **The revision** (DES Y6, the
> latent-variable joint likelihood): §10 below and the runbook [`paper_1_1/revision/README.md`](../paper_1_1/revision/README.md).
>
> **Data location:** every script reads and writes under `$DESTACKING_DATA` (default `~/destacking_data`);
> config paths may use `~` and `$DESTACKING_DATA`.

This manual is assembled from the docstrings and inline commentary already
in the codebase (`destacking/*.py`, `scripts/*.py`, YAML config templates).
It does not introduce new behavior claims — every statement here traces to
a specific comment, docstring, or code path cited inline. Where the code
and this manual disagree, the code is authoritative; please open an issue.

## 1. What this package does

`destacking` investigates **joint (un-stacked) fitting of individual-cluster
weak-lensing ΔΣ profiles**, instead of the traditional approach of stacking
many clusters' profiles and fitting one mean model. The core idea: fit all
*N* per-cluster profiles simultaneously under a shared hierarchical
likelihood (one scaling-relation model, evaluated separately at each
cluster's own observables), which recovers scaling-relation parameters
(a mass–concentration relation, and its dependence on a magnitude-gap
observable) with tighter constraints than stacking the same data (a
prototype comparison in `CLAUDE.md` found stacking 500 clusters gives
σ(logM)≈0.06, σ(c)≈1.5, vs. σ(logM)≈0.03, σ(c)≈1.1 for the joint fit of the
same clusters — roughly 2× tighter).

Scientifically, the package targets the **mass–concentration (c–M)
relation** for galaxy clusters, and in particular whether it depends on the
magnitude gap Δm (difference in r-band magnitude between the BCG and
brightest satellite within a fixed radius) — a proxy for cluster assembly
history/dynamical state. It supports both:
- **Simulated clusters**, end-to-end, to validate the method and quantify
  biases (triaxiality, miscentering, shot noise, source density) under
  known truth.
- **Real data**, specifically WaZP cluster catalogs cross-matched against a
  DES-Y3-like metacalibration shear catalog.

The package depends on `xlensing` (https://github.com/andrevitorelli/xlensing)
for ΔΣ measurement (galaxy-level bootstrap estimators) and NFW modeling,
and `nautilus` for nested sampling.

## 2. Installation

### Declared in `pyproject.toml`
```toml
[project]
requires-python = ">=3.9"
dependencies = [
    "numpy", "scipy", "astropy", "nautilus-sampler", "colossus",
    "corner", "h5py", "multiprocess", "scikit-learn",
    "tqdm", "pyyaml", "matplotlib",
]
```
Install with `pip install -e .` (editable) or `pip install .` from the repo
root. Verified 2026-09-01 in a fresh venv: this alone resolves and installs
cleanly (every one of these names really is on PyPI).

### Two dependencies not declared: `xlensing` and `cluster_toolkit`

Neither is on PyPI, so neither can be a plain PEP 508 dependency here —
install both separately:
```
pip install git+https://github.com/andrevitorelli/xlensing
pip install git+https://github.com/tmcclintock/cluster_toolkit
```
`xlensing` is required for every simulation/measurement path
(`destacking.simulation`, `prepare_real_data.py`, `wazp_stacked_analysis.py`);
`cluster_toolkit` for the boost-correction path (`wazp_stacked_analysis.py`,
`gamma_inference.py`'s `boosts:` config key). **A package named
`cluster_toolkit` does exist on PyPI but is unrelated/empty — do NOT add
it to `pyproject.toml`'s `dependencies`, `pip install -e .` will fail
outright** ("No matching distribution found for cluster_toolkit"); this
was actually in `dependencies` until verified and fixed 2026-09-01.

**Known gap, verified 2026-09-01, not yet fixed:** a fresh
`pip install git+https://github.com/andrevitorelli/xlensing` installs but
then fails at `import xlensing` with `FileNotFoundError:
.../site-packages/xlensing/misc_NFW_radii.fits` — that repo's `setup.py`
(`packages=['xlensing']`, no `package_data`/`MANIFEST.in`) never ships its
`.fits` resource files in a built wheel/sdist. This machine's working
install is an **editable** local checkout (`pip install -e ~/github/xlensing`),
which sidesteps the bug by reading the files straight off disk — so it's
easy to not notice. Anyone following the documented git-install command on
a fresh machine will hit this. Fix belongs in the `xlensing` repo itself
(add `package_data`/`include_package_data` for the `.fits` files), not here.

(`ngmix` was previously an optional extra for `gamma_recovery_scan.py`;
that script has since been removed as superseded, so `ngmix` is no longer
a dependency of anything in this repo.)

## 3. Core concepts

**Destacking vs. stacking.** Traditional cluster weak lensing stacks many
clusters' shear signal into one mean ΔΣ(R) profile per bin (e.g. per
richness bin) and fits one model to it. Destacking instead evaluates the
model separately for every individual cluster (using its own z, richness,
Δm) and sums per-cluster Cholesky log-likelihoods
(`destacking.fitting.cholog_gaussian`) into one joint likelihood — no
information is thrown away by binning.

**gamma / gamma_cm.** The magnitude-gap slope of the mass–concentration
relation: `d log10(c) / d log10(Δm/Δm_ref)`. This is the primary science
target parameter across most of the fitting code (`forward_model`,
`forward_model_combined`, `forward_model_diemer`). In the simulation
pipeline, `gamma_true` is the truth value injected into the simulated
concentrations; `gamma_est`/`gamma_ensemble_med` is what the sampler
recovers. **For real data there is no truth** — `gamma_true` in
`prepare_real_data.py`'s output is a pure directory-naming/metadata label,
not a measured or true quantity (see its module docstring).

**alpha_cm / beta_cm / c0.** In `forward_model_combined`/
`forward_model_mc`, the mass–concentration relation is parametrized as a
power law: `log10(c) = log10(c0) + alpha_cm*(log10(M) - M_pivot_log) +
beta_cm*log10((1+z)/(1+z_ref)) + gamma_cm*log10(Δm/Δm_ref)`. `alpha_cm` is
the mass slope (Dutton & Maccio 2014 predicts ≈ -0.09 at cluster masses);
`beta_cm` is the redshift-evolution slope. `forward_model_diemer` instead
takes the Diemer & Joyce (2019) M–c relation directly from theory
(non-power-law, precomputed on a (z, log M) grid and interpolated — see
`destacking/model.py`'s `diemer19_c200m`) and only fits the magnitude-gap
slope `gamma` on top of it.

**Boost correction.** `xlensing.data.single_cluster` applies a boost
correction (B = N_obs/N_random, correcting for cluster-member/foreground
contamination of the "background" sample) that the boost-free NFW model
these scripts fit does not include. Two different, deliberately
inconsistent choices are made in two different pipelines:
- The **joint per-cluster fit** (`prepare_real_data.py` →
  `gamma_inference.py`) uses `xlensing.data.bootstrap_signal`, which
  applies **no boost**, matching its boost-free forward model exactly. An
  *optional*, separately-fit boost(R) correction can be layered on top via
  the `boosts:` config key (see §5, §6) — without it, the joint fit has no
  contamination correction at all.
- The **stacked cross-check** (`wazp_stacked_analysis.py`) uses
  `xlensing.data.stacked_signal`, which **boost-corrects internally**
  (signal and covariance both) — do not re-apply the boost to its output.

**Miscentering (FMISS / f_mis, SIGMA_OFF / sigma_off).** A fraction of
clusters `1 - f_cen` are offset from their true center by a Rayleigh-
distributed magnitude with scale `sigma_off`. The forward model's ΔΣ is a
mixture `(1-FMISS)·NFW_centered + FMISS·NFW_miscentered`. The **simulation
truth** (`f_cen`, `sigma_off_mpc_h`) and the **fit model's assumption**
(`fit_fmiss`/`f_mis`, `fit_sigma_off_mpc_h`/`sigma_off`) are independent
config knobs — a known historical bug (fixed 2026-07-17, see
`gamma_inference.py`) had the fit silently assuming 36% miscentering even
for perfectly centered simulations, biasing recovered gamma by +10%. They
now default to matching (fit assumes truth) but can be deliberately set
apart, e.g. to test model misspecification.

**Stack membership / boost(R) pipeline.** `destacking.data.assign_stack_bins`
implements one canonical binning (3 redshift × 4 richness × 2 magnitude-gap
median-split bins = up to 24 "stacks") shared by two scripts so they never
disagree: `wazp_stacked_analysis.py` fits a per-stack boost(R) power law
(`cluster_toolkit.boostfactors.boost_powerlaw_at_R`, saved to
`wazp_boost_fits.pkl`) from `xlensing.data.stacked_signal`'s stage-2
output; `prepare_real_data.py` labels each individual cluster with its
`stack_name`, so `gamma_inference.py`'s `_apply_boost_correction` can look
up and apply that cluster's stack's fitted boost(R) to its own ΔΣ vector
and covariance before the joint fit (`boosts:` config key). This is a
deterministic point-estimate correction applied once, with no boost-
uncertainty propagation.

**Simulation vs. real-data mode.** `gamma_inference.py` has two
independently toggleable phases (`simulation: true/false`,
`inference: true/false`): a full run simulates its own data and fits it in
one go; `simulation: false` requires `data_folder` pointing at
pre-existing checkpoints (either from a prior simulation-only run, or from
`prepare_real_data.py`'s real-data output) and fits those instead.

## 4. End-to-end walkthroughs

### (a) Pure simulation → inference

```
python scripts/gamma_inference.py scripts/gamma_inference_config_example.yaml
```
This is fully self-contained — no external/real data needed. Per the
config template and `gamma_inference.py`'s module docstring, for each
`gamma_true` in `linspace(*gamma_range, n_gamma)` it:
1. Generates a truth catalog and simulates `n_clusters` triaxial (or
   spherical, `triaxiality: false`) clusters via
   `destacking.simulation.simulate_lensing` (parallelized,
   `multiprocess.Pool`), injecting DES-Y3-like source density/shape
   noise/n(z), applying (optionally) miscentering.
2. Measures each cluster's ΔΣ via `xlensing.data.bootstrap_signal` (no
   boost — see §3) and checkpoints to
   `<RUN_DIR>/simulation_g{k:02d}_gamma{v:+.1f}/` (`simulated_data.npz`,
   `truth_catalog.npz`, `cluster_obs.npz`, `ols.json` — written by
   `destacking.io.save_simulation_checkpoint`).
3. Runs `N_BOOTSTRAP` nautilus fits (cluster-level bootstrap resamples, or
   the full sample once if `bootstrap: false`) via
   `destacking.fitting.run_sampler_combined`, combining posteriors into an
   equal-weight mixture; extracts `gamma_ensemble_med` and a 16–84
   `sigma_gamma`.
4. Writes `gamma_scan_results.png`, `scan_summary.json`, `progress.json`
   under `RUN_DIR` (default
   `~/destacking_data/output/run_<timestamp>`, overridable via `RUN_DIR`
   env var or resumed by pointing at an existing one — **every stage is
   checkpointed and safe to interrupt/re-run**, per the module docstring's
   "Resumability" section).

A quick smoke test: shrink `n_clusters` (e.g. 200–1000), `n_gamma` to 1–3,
and `timeout` to something small (this scales with sample size — too small
a budget truncates the nautilus sampler and produces a collapsed,
near-zero-width posterior, per the `TIMEOUT` docstring note).

### (b) Real WaZP + DES-Y3-like data

Two-stage pipeline (this needs proprietary survey catalogs an outside
reader will not have — see §9):
```
python scripts/auxiliary_scripts/prepare_real_data.py my_real_data_config.yaml   # measurement
python scripts/gamma_inference.py wazp_desy3_inference_boost_floor6.yaml  # fit
```
`prepare_real_data.py` (see its full module docstring and
`scripts/real_data_config_example.yaml`) builds (or loads a pre-built)
compact WaZP cluster catalog, pre-filters and caches a metacalibration
source catalog (HDF5, streamed in `chunk_read`-sized chunks), then for each
cluster: applies caller-side background selection
(`destacking.data.select_background`, "margin" strategy = the old
xlensing hardcoded default), measures ΔΣ via `bootstrap_signal` with an
optional shot-noise variance floor (`sigma_e`/`floor_rmax` — see §7 caveat
on why this matters), and writes a `gamma_inference.py`-compatible
checkpoint including each cluster's `stack_name` for the optional boost
correction. Both expensive stages are resumable/cached (`use_cache`,
per-cluster `.partial.npz` checkpoints every `checkpoint_every` clusters).

Then point `gamma_inference.py` at it with `simulation: false`,
`data_folder: <out_dir>`, `gamma_range: [0.0, 0.0]`, `n_gamma: 1` (there is
no truth gamma for real data — every "bias" column in the output compares
against this decorative label, not a real truth, so ignore it), and the
`fit_*_radius`/`fit_n_radii` keys set to match the radial grid
`prepare_real_data.py` measured on. Add `boosts: <path to
wazp_boost_fits.pkl>` to apply the stack-level boost correction (§3, §6).

### (c) Stacked cross-check

```
python scripts/auxiliary_scripts/wazp_stacked_analysis.py
```
Re-analyzes the same real catalogs the traditional way: bins clusters via
`assign_stack_bins`, stacks each bin with `xlensing.data.stacked_signal`
(boost-corrected internally), fits per-stack NFW+miscentering, then fits
mass–richness and mass–concentration power laws per magnitude-gap group by
bootstrap regression over stacks. Six stages, each checkpointed to
`data/wazp_stacked_*.pkl` / `data/wazp_boost_fits.pkl`, gated by
`USE_CACHE`. `notebooks/wazp_stacked_plots.ipynb` regenerates every plot
from the saved pickles with no recomputation. This is the independent
methodology the joint per-cluster fit's results were cross-checked against
(see project history in `reports/2026-07-26_boost_factors_variance_floor_alpha_cm.tex`).

## 5. Config file reference

All scripts read a YAML file (`python script.py config.yaml`) with a
uniform precedence: **YAML value > environment variable (its UPPER_CASE
name) > built-in default** (`gamma_inference.py`'s `_cfg` helper, mirrored
in `prepare_real_data.py`). Every key below is enumerated directly from
`_cfg(...)` call sites in the scripts, not inferred.

### `gamma_inference.py` (and `gamma_inference_diemer.py`, same shape)

| Key | Default | Meaning |
|---|---|---|
| `simulation` | `true` | Run the simulate+measure phase |
| `inference` | `true` | Run the bootstrap-fit phase |
| `data_folder` | — | Required when `simulation: false`; directory of checkpoints |
| `n_gamma` | 51 | Number of gamma_true grid points |
| `gamma_range` | `[-1.0, 1.0]` | `np.linspace` endpoints |
| `n_clusters` | 15000 | Clusters per simulated gamma |
| `n_bootstrap` | 1 | Bootstrap fit draws per gamma (forced to 1 if `bootstrap: false`) |
| `n_workers` | 15 | Pool size |
| `n_cov_bootstrap` | 200 | Galaxy-level bootstrap draws per cluster (data vector + cov) |
| `triaxiality` | `true` | `false` → pure spherical NFW |
| `miscentering` | `true` | `false` → all clusters perfectly centered (simulation truth) |
| `bootstrap` | `false` | Enable cluster-level bootstrap resampling in the fit |
| `f_cen` | 0.64 | Truth: correctly-centered fraction |
| `sigma_off_mpc_h` | 0.32 | Truth: Rayleigh offset scale [Mpc/h] |
| `density` | 7.5 | Source density [gal/arcmin²] (7.5 = DES-Y3-like; see §7 caveat) |
| `shape_noise` | 0.27 | Per-component intrinsic ellipticity RMS |
| `smail_alpha`/`smail_beta`/`smail_z0` | 2.0/1.5/0.4 | Source n(z) Smail-distribution params |
| `sim_log_inner_radius`/`sim_log_outer_radius`/`sim_n_radii` | -0.8/0.6/8 | Simulated radial grid `np.logspace(...)` [Mpc] |
| `fit_log_inner_radius`/`fit_log_outer_radius`/`fit_n_radii` | (= sim grid) | Fit radial grid; **required** in inference-only mode to describe `data_folder`'s grid |
| `r_min_fit` | 0.5 | Minimum radius [Mpc] entering the likelihood (bins below are measured but excluded) |
| `wild_outlier_mask` | `false` | Mask individual (cluster, bin) entries outside a value range instead of a hard radius cut — **found statistically invalid with a one-sided range in project history; if ever re-enabled, the range must be two-sided** (see §7) |
| `wild_outlier_rmax`/`wild_outlier_min`/`wild_outlier_max` | 0.5/0.0/10000.0 | Range/scope for the above |
| `likelihood` | `auto` | `auto`: per-bin Sellentin & Heavens (2016) likelihood for galaxy-bootstrap covariances, Gaussian for analytic ones; or force `sellentin_heavens` / `gaussian`. Sellentin–Heavens needs `bin_counts.npz` (source counts + floor flags) in the data folder or its parent — written by the simulation phase, or by `scripts/auxiliary_scripts/sim_bin_counts.py` for older checkpoints (see §7) |
| `boosts` | `None` | Path to a `wazp_stacked_analysis.py` Stage-2b boost_fits pickle; applies per-cluster boost(R) by `stack_name` lookup (see §3) |
| `z_cluster_range` | `[0.10, 0.60]` | Cluster redshift range (simulation) |
| `f_mis`/`sigma_off` (via `fit_params`, see below) | — | Fit-model miscentering assumption |
| `fit_params` | — | **Preferred**: full per-parameter fit control, see below |
| `fit_miscentering`, `fit_fmiss`, `fit_sigma_off_mpc_h` | `false`/derived from truth | **Legacy** alternative to `fit_params` for f_mis/sigma_off only; mutually exclusive with `fit_params` |
| `timeout` | 600 | Wall-time budget [s] per nautilus fit — scale with `n_clusters` or fits collapse |
| `sim_prefix` | derived | Override for notebook-compat sim file prefix |

**`fit_params` block** (preferred over the legacy keys): one entry per
model parameter, either `{fit: true, prior: gaussian, loc: ..., scale: ...}`
(optionally `lo`/`hi` for truncation — `f_mis`/`sigma_off` are truncated to
their physical range `[0,1]`/`[0,∞)` by default even without explicit
`lo`/`hi`), `{fit: true, prior: flat, lo: ..., hi: ...}`, or
`{fit: false, value: ...}`. All nine names must be declared:
`c0, alpha_cm, beta_cm, gamma_cm, log_M_norm, alpha_mr, beta_mr, f_mis,
sigma_off`. `gamma_cm` must have `fit: true` — it is the science target.

Environment-variable equivalents exist for most keys (their UPPER_CASE
form, e.g. `N_CLUSTERS`, `TIMEOUT`, `RUN_DIR`) — see the module docstring's
"Configuration via environment variables" section.

### `prepare_real_data.py`

See `scripts/real_data_config_example.yaml` (reproduced with inline
comments) for the full annotated list: cluster-catalog source
(`cluster_catalog_file` or `clusters_file`+`members_file` to build one),
selection cuts (`richness_min`, `z_max`, `require_bcg`,
`mag_gap_r_cut_mpc`, `delta_m_min`), source catalog (`metacal_file`,
`dnf_file`, `filtered_cache`, `chunk_read`), measurement
(`radius_mpc`, `background_strategy`/`background_strategy_kwargs`,
`log_inner_radius`/`log_outer_radius`/`n_radii` — **must match** the
`fit_*` grid later given to `gamma_inference.py`, `n_cov_bootstrap`,
`min_sources`, `sigma_e`/`floor_rmax` for the variance floor — see §7),
execution (`n_workers`, `checkpoint_every`, `use_cache`), and output
(`out_dir`, `g_idx`, `gamma_true` — decorative label only).

## 6. Output / checkpoint format

`destacking.io.save_simulation_checkpoint` / `load_simulation_checkpoint`
define the on-disk layout every downstream script expects, one directory
per gamma point (`simulation_g{k:02d}_gamma{v:+.1f}/`):
- `simulated_data.npz` — `data_vectors` (N, n_bins), `cov_matrices`
  (N, n_bins, n_bins). NaN entries mark bins with no valid measurement for
  that cluster (dropped per-cluster, per-bin, by
  `cholog_gaussian`'s masking — not treated as zero).
- `truth_catalog.npz` — `z`, `M_halo`, `concentration`, `delta_m`. For real
  data, `M_halo`/`concentration` are all-NaN placeholders (genuinely
  unknown, never read by the inference path) kept only for schema
  compatibility.
- `cluster_obs.npz` — `z`, `Lambda`, `delta_m`, and (real-data checkpoints
  only) `stack_name` for the optional boost correction.
- `ols.json` — OLS truth coefficients for simulated data (`{}` for real
  data — no truth scaling relation exists).

Per-bootstrap fit output lives under
`<subdir>/bootstrap_{b:03d}/summary.json` + `gamma_posterior.npz`
(full posterior, all `param_order` columns) + `posterior_corner.png`.
Per-gamma combined results: `ensemble_summary.json`,
`posteriors_overlay.png`, `combined_corner.png`. Scan-level:
`gamma_scan_results.png`, `scan_summary.json`, `progress.json` (live,
updated after each gamma — useful for monitoring a long-running scan).

`nautilus.Sampler.posterior()` gives raw posterior samples/weights; the
attached `sampler.param_order` is the definitive column order (see
`run_sampler_combined`'s docstring) — always read parameter identity from
this, not by position convention, since which parameters are sampled vs.
fixed varies by config.

## 7. Known caveats (from code comments, not guesses)

- **DES-Y3-like source density (7.5 gal/arcmin²) is information-poor for
  concentration.** Quantified in project history (see
  `wazp_desy3_root_cause_hypotheses` investigation, referenced in
  `gamma_inference.py`'s `wild_outlier_mask` comment): for typical WaZP
  cluster masses at this density, the NFW scale radius r_s falls inside or
  right at the edge of the radius range where per-cluster ΔΣ is even
  finitely measurable (bins below ~0.5–0.6 Mpc have finite-measurement
  fractions as low as 38% at the innermost radius). This is a genuine
  survey-depth finding, not a pipeline bug — LSST-like density
  (40 gal/arcmin²) is the intended production regime.
- **`wild_outlier_mask` with a one-sided range is statistically invalid.**
  A one-sided cut (only masking `ΔΣ ≤ min`) manufactures a fake excess
  inner signal by asymmetrically truncating noise that genuinely straddles
  zero — confirmed to bias the fit toward extreme concentration/slope
  values. If ever re-enabled, `wild_outlier_min` must be negative
  (two-sided), matching the current default range's intent.
- **Boost correction is inconsistent by design between the two real-data
  pipelines** (§3) — the joint per-cluster fit has none unless `boosts:`
  is explicitly configured; the stacked cross-check always applies one
  internally. Do not compare their raw ΔΣ data vectors directly without
  accounting for this.
- **`r_min_fit=0.5` is not an arbitrary cut** — it sits almost exactly at
  the radius where per-cluster measurement reliability sharply improves
  for this survey depth (see the finite-fraction quantification above).
  Relaxing it without also addressing data quality reproduces the
  numerical pathology the `sigma_e`/`floor_rmax` variance floor was built
  to fix (a handful of near-zero-galaxy-count bins can otherwise get an
  implausibly tiny bootstrap variance and dominate the entire joint
  likelihood — see `prepare_real_data.py`'s inline comment on
  `sigma_e`/`floor_rmax`).
- **Bootstrap covariances need the Sellentin–Heavens likelihood (2026-10-11).** With a Gaussian
  likelihood, DES-like joint fits on galaxy-bootstrap covariances are dominated by the few clusters
  whose bootstrap variance collapses in the first bin outside `floor_rmax` (down to ~1/2000 of the
  shape-noise variance): fits crash in nautilus or converge with parameter scatter several times the
  posterior widths. The per-bin Sellentin–Heavens likelihood (`likelihood: auto`, the default)
  marginalises over each estimated variance given its source count and recovers gamma_cm as well as
  the analytic covariance in the v1.1 scan (84 DES-like + 60 LSST-like realisations). Floored bins
  keep the Gaussian, since their variance is not an estimate. Analytic covariances keep the Gaussian.
- **The stack-level c–M relation from
  `notebooks/wazp_mass_richness_by_delta_m.ipynb` is flagged internally as
  unphysical** (project history, suspected DES-Y3 high-shear calibration
  at inner radii) and carries no in-notebook warning cell as of this
  writing — see §9.
- **Legacy fit-model miscentering defaulted to a value inconsistent with
  simulation truth** (fixed; see the `fit_fmiss`/`fit_params` discussion)
  — any results predating that fix need re-quoting, not re-trusting.

## 8. Where to look next

- `CLAUDE.md` — architectural summary (currently describes an April-2026
  snapshot of the package as mostly stubs; substantially out of date
  relative to the current `develop` branch — see §9).
- `reports/2026-07-26_boost_factors_variance_floor_alpha_cm.tex` — full
  writeup of the boost-factor/variance-floor/Diemer19-comparison work
  underlying the current real-data alpha_cm result.
- `notebooks/` — prototype and analysis notebooks, including
  `wazp_stacked_plots.ipynb` (regenerates every stacked-analysis plot from
  cached pickles).

---

## 9. Assessment: readiness for a 1.0 release linked in a paper

Scope: can an external reader (referee, interested colleague) clone this
repo and productively test/reproduce the pipeline? Assessed directly
against the current `develop` branch (`HEAD` at the time of writing:
`79e20cc`), not by assumption.

**Status: items 1, 2, 3, 5, 6, 7, 8 below are fixed** (2026-08-31, on
`develop`, uncommitted pending review). Item 4 is intentionally left
alone — it's discussed directly in the paper, so no in-repo caveat is
needed.

### Must fix before linking in a paper

1. ~~**Packaging does not list real dependencies.**~~ **FIXED**:
   `pyproject.toml` now declares `nautilus-sampler`, `colossus`,
   `cluster_toolkit`, `corner`, `h5py`, `multiprocess`, `scikit-learn`,
   `tqdm`, `pyyaml`, `matplotlib` as core dependencies, plus an `xlensing`
   extra pulling in `ngmix` (for `gamma_recovery_scan.py` only). `xlensing`
   itself still can't be a PEP 508 dependency (not on PyPI) — the
   `pyproject.toml` comment and README Quickstart both give the
   `pip install git+https://...` command explicitly.
2. ~~**No LICENSE file.**~~ **FIXED**: added `LICENSE` (MIT, matching the
   sibling `xlensing` repo by the same author) and `license = {file =
   "LICENSE"}` in `pyproject.toml`. Note: the repo's `.gitignore` blocks
   every extensionless file by default (`*` then allow-list by
   extension) — a bare `LICENSE` was silently untracked until a `!LICENSE`
   line was added; worth remembering if other extensionless files
   (`Makefile`, `Dockerfile`, ...) are added later.
3. ~~**`main` is 103 commits behind `develop`.**~~ **FIXED locally**:
   fast-forwarded `main` to `develop`'s `79e20cc` (`git checkout main &&
   git merge --ff-only develop`) — a pure fast-forward since `develop..main`
   was empty, nothing lost. **Not pushed to `origin/main`** — that's a
   separate, deliberate step for the user to take.
4. **The unphysical WaZP c–M result has no in-repo warning.** Left as-is
   by explicit instruction — the paper itself discusses this result, so a
   separate in-repo caveat isn't needed.
5. ~~**`CLAUDE.md` is badly stale.**~~ **FIXED**: rewritten to describe the
   actual current module/script layout, points to this manual for detail,
   and includes the no-external-data quickstart.

### Should fix — real but lower blast radius

6. ~~**Dead debug scripts/configs.**~~ **FIXED**: the 5 confirmed-dead
   `hisnr_*.yaml` configs (verified via `grep` that each points at a
   `gamma_scan_outputs/run_2026-0[5-7]-*` directory absent from both the
   repo and `~/destacking_data/output/`) and all 8 files under
   `scripts/old_scripts/` moved to `scripts/archive/` (`old_scripts/`
   subfolder preserved) with a short `scripts/archive/README.md`
   explaining why. `hisnr_tri_mis.yaml`/`hisnr_triaxial.yaml` were checked
   at the time and did **not** reference a deleted path, so were initially
   left in place — since superseded: removed 2026-08-31 as part of a
   broader `scripts/*.yaml` consolidation down to 4 working configs
   (`perf_test_des_wazp.yaml`, `perf_test_lsst.yaml`,
   `wazp_desy3_real_data_floor6.yaml` +
   `wazp_desy3_inference_boost_floor6.yaml`) plus the two documented
   `*_config_example.yaml` templates and the two Diemer19-pipeline configs.
7. ~~**No top-level pointer to this manual.**~~ **FIXED**: `README.md` now
   has a "Documentation" section linking `docs/MANUAL.md`.
8. ~~**Synthetic quickstart not flagged as the golden path.**~~ **FIXED**:
   `README.md` and `CLAUDE.md` both now lead with a "Quickstart" section
   naming `gamma_inference_config_example.yaml` explicitly as the
   no-external-data first thing to run.

### Nice to have

9. **CLI ergonomics**: all scripts are run as `python scripts/foo.py
   config.yaml`, no installed console-script entry points. Fine for a
   research codebase; a `[project.scripts]` block would be a nice-to-have
   polish, not a blocker.
10. **Tests**: 224 tests pass in ~21s (`pytest -q -m "not slow"`, run
    directly against `develop`); 9 tests are marked `slow` (full nautilus
    sampler / real multiprocess pipeline runs) and were not run to
    completion in this assessment (a naive `pytest -q` including them
    exceeded 5 minutes without finishing) — that's expected for sampler-
    based tests and not itself a problem, but consider whether CI should
    run them on a longer budget/schedule rather than leaving them
    permanently unverified.
11. **`.coverage`, `.pytest_cache`, `__pycache__`, `.ipynb_checkpoints`
    directories are committed/present in the working tree** (not
    necessarily tracked by git — not checked here — but worth a
    `.gitignore` audit before tagging so a fresh clone doesn't ship stale
    cache artifacts).

### What's already in good shape

- Core module docstrings (`gamma_inference.py`, `prepare_real_data.py`,
  `wazp_stacked_analysis.py`, `destacking/simulation.py`, `destacking/
  model.py`, `destacking/fitting.py`) are genuinely thorough — this
  manual was assembled almost entirely by reorganizing existing
  documentation, not writing new explanations from scratch.
- Config templates (`gamma_inference_config_example.yaml`,
  `real_data_config_example.yaml`) are well-commented and functional as
  quickstarts.
- Resumability/checkpointing is real and documented at every stage
  (simulation, measurement, per-bootstrap fit).
- 224 fast unit tests currently pass.

## 10. The latent-variable joint likelihood (paper 1.1 revision)

The revision of paper 1.1 replaces the per-bootstrap forward models of §§3–6 with one likelihood in which each cluster
has its own latent mass, concentration and centring. It lives in `destacking/latent.py` (class `Engine`); the scripts
that build its inputs, simulate data and fit it are in `paper_1_1/revision/`, whose `README.md` is the runbook. This
chapter gives the equations, where each piece is in the code, and how to check the numerical choices.

### 10.1 Data per cluster

Cluster $c$ has a redshift $z_c$, a measured log richness $\hat l_c = \log_{10}\hat\lambda_c$ with error $e_c$ [dex], a
magnitude gap $\Delta m_c$, and a profile $d_c$ of $\Delta\Sigma$ in $B$ radial bins with covariance $C_c$. Unmeasured
bins are NaN in $d_c$ and are dropped from that cluster's Gaussian. On real data these come from `real_y6.py`; in
simulations from `sim_y6.py lensing`; both write the same `.npz` keys (`z, l, e, dm, R, d, C, rdz`).

### 10.2 The likelihood

With $m = \log_{10}(M_{200c}/M_\odot)$,

$$
\mathcal L_c(\theta) = \int \mathrm dm\, \pi_c(m) \int \mathrm d\epsilon\, P(\epsilon)
\Big[(1-f_{\rm mis})\, \mathcal N\big(d_c;\, \mu_{\rm cen}(m,\epsilon) + \mu_{\rm 2h}(m),\, C_{ck}\big)
+ f_{\rm mis} \int \mathrm dR_{\rm off}\, \mathrm{Ray}(R_{\rm off}; \sigma_c)\,
\mathcal N\big(d_c;\, \mu_{\rm off}(m,\epsilon,R_{\rm off}) + \mu_{\rm 2h}(m),\, C_{ck}\big)\Big],
$$

and $\ln\mathcal L = \sum_c \ln\mathcal L_c$. The mass distribution of each cluster is

$$
\pi_c(m) \propto \frac{\mathrm dn}{\mathrm dm}(m, z_c)\; P(\hat l_c \mid m, z_c)\; P({\rm SNR} \ge 3 \mid m, \hat l_c, z_c)\; P(y_c \mid m, \hat l_c, z_c),
$$

normalised per cluster, so the selection on measured richness cancels (`destacking.selection`, option A). The pieces:

| Piece | Model | Parameters | Code |
|---|---|---|---|
| Mass function | Tinker et al. (2008), 200c | — | `Engine.__init__` (tabulated) |
| Richness | true $l \sim \mathcal N(a + b(m-14.3) + b_z \log_{10}[(1+z)/1.35],\ \sigma_{\ln\lambda}/\ln 10)$; measured $\hat l$ scatters about the true $l$ with $e(l) = e_c\,10^{(\hat l_c - l)/2}$, integrated over $l$ | `a, b, b_z, sig_lnlam` | `het_tables`, `log_rich_het` |
| Detection | $\log_{10}$SNR at fixed $(\hat l, z)$ normal (catalogue fit, `wazp_snr_model.json`); a fraction $\rho_{\rm snr}$ of its scatter follows the mass deviation $u$ | `rho_snr` | `snr_model=` |
| Magnitude gap | gap rank $y_c$ (standard normal among clusters of similar richness and redshift) $\sim \mathcal N(\rho_{\Delta m} u,\ 1-\rho_{\Delta m}^2)$ | `rho_dm` | `gap_y=`, `fit_sim_y6.gap_rank` |
| Concentration | $\log_{10} c = c_0 + \alpha_{cm}(m-14.3) + \beta_{cm}\log_{10}[(1+z)/1.35] + \gamma_{cm}\Delta m + \epsilon$, $\epsilon \sim \mathcal N(0, \sigma_{\ln c}/\ln 10)$ | `c0, alpha_cm, beta_cm, gamma_cm, sig_lnc` | `cscatter=` |
| Centring | fraction $f_{\rm mis}$ offset with a Rayleigh $R_{\rm off}$ of scale $\sigma_c = \sigma_{\rm off}(\hat\lambda_c/40)^{s_{\rm off}}$ Mpc | `f_mis, sigma_off, s_off` | `offset_nodes` |
| Profiles | NFW $\Delta\Sigma$ (centred analytic; offset from the table $F(\ln x, \ln y)$ of `destacking.offsets`) plus the linear two-halo term $b(M,z)\,\Delta\Sigma_{\rm lin}$, averaged over each radial bin | — | `profiles`, `nfw_centred`, `offsets.table` |
| Covariance | $C_{ck} = C_c + c_\ell\, C_{\rm rel}(c_k, r_{s,k}) \circ \mu_{{\rm cen},k}\mu_{{\rm cen},k}^T + c_{\rm corr}\, b_h(M_k, z_c)\, T(z_c)$ (halo shape and correlated haloes, Gruen et al. 2015); $C_c$ = shape noise + large-scale structure $L(z_c)$ (`destacking.lss`) | `c_ell, c_corr` | `intr=` |
| Calibration | model multiplied by $(1+m_{\rm shear})(1 + r_{cb}\,\delta z_{\rm src})$, with $r_{cb}$ each cluster's response to a common source-redshift shift | `m_shear, dz_src` | `rdz=` |

Because $C_{ck}$ depends on the mass node, the term $-\tfrac12\ln|C_{ck}|$ stays inside the sum over nodes.

### 10.3 Numerical integration

Each integral is a weighted sum over nodes. The paper configuration is the one built by
`paper_1_1/revision/fit_sim_y6.py: make_engine`:

| Integral | Option | Paper value | What it does |
|---|---|---|---|
| mass $m$ | `mass_quad="gh"`, `K=8` | 8 Gauss–Hermite nodes per cluster on the Laplace approximation of $\pi_c$, weights $\pi_c/g$ normalised | dense reference: `mass_quad="grid"` (61 nodes, 11.8–15.8) |
| concentration scatter $\epsilon$ | `cscatter="gh6"` | 6 Gauss–Hermite nodes in $\ln c$ (exact average) | `True`: first-order covariance term; `False`: none |
| offset $R_{\rm off}$ | `off_quad="split"`, `O=2` | Rayleigh integrated piecewise between the bin edges (where the profile has kinks in $R_{\rm off}$), 2 Gauss–Legendre nodes per segment, up to $6\sigma_c$ | references: `"cells"` (48 offsets, exact cell probabilities), more nodes per segment |
| radial bin average | `binavg=4` | 4 sub-radii per bin, area-weighted | `0`: profile at the bin centre |
| richness error | `rich_err="het"` | error at the true richness, integrated on a 161-point grid | `"fixed"`: error at the measured richness |

`chunk` (default 1000 clusters) bounds the memory; it does not change the result. One evaluation for about 16,000
clusters takes about 20 s on one core (19 s measured on the real-data input); the fitting scripts spread the gradient or the sampler over cores.

### 10.4 How to check the numerical choices

The accuracy of a quadrature is measured as the shift it causes in the best-fitting parameters, in units of the
full-sample posterior width:

- `paper_1_1/revision/shift_metric.py`: for each candidate quadrature, $\delta\theta = F^{-1}\nabla(\ln\mathcal L_q - \ln\mathcal L_{\rm ref})$
  on a 3,000-cluster subset, scaled to the full sample. The paper configuration shifts every parameter by less than
  0.1σ against the dense reference. Run it again after changing the radial bins, the redshift range or the source
  density.
- `quad_check_y6.py`, `binavg_test.py`, `cscatter_test.py`, `bench_latent_engine.py`: the same comparison for single
  options, and the time per call.
- `tests/test_latent.py`: exact limits (the full covariance reduces to the fixed whitening, a zero redshift response is
  neutral, the engine equals a direct Gaussian-mixture evaluation, the richness error model tends to the fixed one for
  small errors, the covariance tables are positive definite). `pytest -m slow tests/test_latent.py` fits mocks drawn
  from the likelihood's own generative model and checks the bias in units of the full-sample error.
- `tests/test_revision.py`: the estimator, boost fit, stacks, offset and Rayleigh tables against direct integration,
  and the forward-modelled stacked model against the engine's own nodes.

### 10.5 Using the engine directly

```python
import numpy as np
from destacking import latent as E

x = np.load("sim_1.npz")                       # or the real-data input of real_y6.py
eng = E.Engine(x["z"], x["l"], x["e"], x["dm"], x["R"], x["d"], x["C"],
               mass_quad="gh", K=8, off_quad="split", O=2, cscatter="gh6", binavg=4, rich_err="het")
p = dict(a=1.54, b=0.8, b_z=0.0, sig_lnlam=0.3, c0=0.6, alpha_cm=-0.1, beta_cm=-0.3, gamma_cm=0.0,
         sig_lnc=0.35, f_mis=0.35, sigma_off=0.39, s_off=0.4)
print(eng.loglike(p))                          # total ln L
lc = eng.loglike_per_cluster(p)                # (N,) per-cluster ln L_c
```

This is the shape-noise-only likelihood. The full one (as in the paper) adds the large-scale-structure covariance to
`C`, the intrinsic tables (`intr=`), the redshift responses (`rdz=`), the S/N model and the gap ranks, with the six
extra parameters `rho_snr, rho_dm, c_ell, c_corr, m_shear, dz_src`; `make_engine` in `fit_sim_y6.py` does all of this.

### 10.6 Fits

| Script | Method | Output |
|---|---|---|
| `fit_sim_y6.py SIM OUT.json` | maximum likelihood (L-BFGS-B, parallel finite-difference gradients) + Hessian errors; checks that the last Newton step is small; Laplace evidence and the Savage–Dickey Bayes factor for $\gamma_{cm}=0$ | `best, err, cov_scaled`, checks |
| `nautilus_sim_y6.py SIM OUTP` | nested sampling (nautilus, 1000 live points, 3000 effective samples), resumable | `OUTP.npz` (weighted samples), `OUTP.json` |

Priors: flat within `BOUNDS` (`fit_sim_y6.py`) for the 14 population parameters; Gaussian for $c_\ell$ (3.7 ± 1.5),
$c_{\rm corr}$ (5.0 ± 2.0), $\delta z_{\rm src}$ (0 ± 0.02) and $m_{\rm shear}$ (Y6 metadetection calibration
$(3.4 \pm 6.1)\times10^{-3}$ on real data, centred on 0 for simulations). Paper results come from nautilus; the
simulation scan uses maximum likelihood, validated against nautilus on one realisation.
