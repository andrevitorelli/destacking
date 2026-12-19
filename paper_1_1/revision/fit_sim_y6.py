"""Maximum-likelihood fit of one sim_y6.py realisation with the full destacking.latent model (paper 1.1 referee response).

Model: forward richness relation (a, b, b_z, sig_lnlam) with the halo mass function; SNR >= 3 selection with rho_snr;
gap-mass link rho_dm (gap rank among the simulated sample's own clusters of similar richness and redshift, as on real
data); concentration power law (c0, alpha_cm, beta_cm, gamma_cm) with exact log-normal scatter sig_lnc (6 Gauss-Hermite
nodes); latent miscentring (f_mis, sigma_off, s_off).  Richness error at the true richness, integrated over it
(--rich-err het, default from 2026-12-09; "fixed" = the error at the measured richness, as before).  Quadrature: 8 Gauss-Hermite mass nodes, split offset rule with 2
nodes per segment (DES-like setting of 2026-12-08).
Covariance (--cov full, default since 2026-12-10): per cluster shape noise (the sim's C) + the large-scale-structure term
L(z_c) (destacking.lss, held below its z_floor), and per (mass, concentration) node the halo-shape and correlated-halo
terms with free amplitudes c_ell, c_corr (intrinsic_wazp.npz), with the multiplicative nuisances m_shear and dz_src
(rdz from the sim).  These four have Gaussian priors (PRIORS, the eSCALE values; c_ell, c_corr truncated at 0) added to
the likelihood; the other parameters have flat priors (BOUNDS).  --cov shape: the shape-noise-only likelihood of
2026-12-09 (14 parameters).

Optimiser: L-BFGS-B on parameters scaled by WIDTH, central finite-difference gradients evaluated in parallel (one worker
per stencil point); then the Hessian by central differences at the optimum, also in parallel; errors = sqrt(diag H^-1).
Also fits the real data (input without a truth: generic start, real-data m prior).  Variants for the systematic budget
and extensions: --dz-prior SD (dz_src prior width), --hmf MODEL (colossus mass function), --drop-bins I,J (radial bins
left out), --cmodel diemer (Diemer & Joyce 2019 c-M relation with a_0, b_0, c_alpha free instead of the power law).
Segments (--chain, 2026-12-19): a fit longer than one job (LSST-like quadrature: ~2 h per iteration, ~30 h for the
Hessian) runs as a chain of jobs.  Each segment resumes from OUT.iter (the last L-BFGS-B iterate; the quasi-Newton memory
restarts), OUT.opt.json (optimiser finished: go straight to the Hessian) or OUT.hess.npz (Hessian points done so far).  A
segment stops when its budget is spent (--fit-budget seconds, or FIT_DEADLINE [epoch s] minus FIT_MARGIN [s, default
10800] from the environment, whichever is earlier): after an iteration, without starting the Hessian, or between rounds
of Hessian points, and exits with code 99 so that the job script submits the next segment.  Optimiser, stencils and
Hessian are those of a single-job fit (tested 2026-12-19: a chained fit reproduces the single-job best fit, errors and
lnL).  A segment that resumes at the optimum can end with L-BFGS-B message "ABNORMAL" (the restarted line search finds
no decrease); the Newton-step convergence check of the output decides.  "seconds" in the output is the last segment's.
usage: python fit_sim_y6.py SIM_NPZ OUT_JSON [--ncpu 37] [--fix k=v,...] [--start truth|generic] [--cov full|shape]
       [--lss JSON] [--intr NPZ] [--start-from JSON] [--fit-budget S] [--chain] [--dz-prior SD] [--hmf MODEL]
       [--drop-bins I,J] [--cmodel power|diemer]
"""
import argparse, json, os, sys, time
from types import SimpleNamespace
import multiprocessing as mp
import numpy as np
from scipy import optimize, stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from destacking import latent as E

NAMES_POP = ["a", "b", "b_z", "sig_lnlam", "rho_snr", "rho_dm", "c0", "alpha_cm", "beta_cm", "gamma_cm", "sig_lnc",
             "f_mis", "sigma_off", "s_off"]
NAMES_COV = ["c_ell", "c_corr", "m_shear", "dz_src"]
NAMES = NAMES_POP + NAMES_COV
WIDTH = dict(a=0.01, b=0.03, b_z=0.1, sig_lnlam=0.02, rho_snr=0.1, rho_dm=0.03, c0=0.02, alpha_cm=0.03, beta_cm=0.1,
             gamma_cm=0.02, sig_lnc=0.05, f_mis=0.05, sigma_off=0.03, s_off=0.1, c_ell=0.5, c_corr=0.3, m_shear=0.005, dz_src=0.01)
BOUNDS = dict(a=(0.8, 2.5), b=(0.3, 2.0), b_z=(-3, 3), sig_lnlam=(0.01, 1.0), rho_snr=(0.0, 0.95), rho_dm=(-0.95, 0.95),
              c0=(0.0, 1.2), alpha_cm=(-1, 1), beta_cm=(-3, 3), gamma_cm=(-1, 1), sig_lnc=(0.01, 1.0), f_mis=(0.01, 0.95),
              sigma_off=(0.02, 1.5), s_off=(-2, 2), c_ell=(0.0, 12.0), c_corr=(0.0, 15.0), m_shear=(-0.05, 0.05), dz_src=(-0.1, 0.1))
# Gaussian priors (mean, sd) of the covariance and calibration parameters (eSCALE fit_escale_sel.py): Gruen+15 amplitudes
# 3.7 and 5.0 with widths raised to ~40% for Delta Sigma, 200c and these masses (truncated at 0 by BOUNDS); m from the Y6
# metadetection calibration (3.4 +- 6.1) x 10^-3 at 3 sigma (Yamamoto+25) with the 3-sigma width taken as 1 sigma; dz a choice.
# The m prior is centred on the calibration for the real data, and on zero for simulations, whose injected shear has no
# residual bias (same width: it encodes the uncertainty of the residual bias).  Until 2026-12-11 the simulations were
# fitted with the real-data mean, which moved a by -0.10 sigma and every other parameter by <= 0.03 sigma.
M_SHEAR_PRIOR = dict(real=(0.0034, 0.0061), sim=(0.0, 0.0061))
PRIORS = dict(c_ell=(3.7, 1.5), c_corr=(5.0, 2.0), m_shear=M_SHEAR_PRIOR["sim"], dz_src=(0.0, 0.02))
GENERIC = dict(a=1.5, b=1.0, b_z=0.0, sig_lnlam=0.3, rho_snr=0.3, rho_dm=0.0, c0=0.6, alpha_cm=0.0, beta_cm=0.0,
               gamma_cm=0.0, sig_lnc=0.3, f_mis=0.3, sigma_off=0.3, s_off=0.0, c_ell=3.7, c_corr=5.0, m_shear=0.0034, dz_src=0.0)
# Diemer & Joyce (2019) concentration (--cmodel diemer): a_0, b_0, c_alpha free (flat priors), started at the median values
WIDTH.update(dj_a0=0.1, dj_b0=0.3, dj_calpha=0.05)
BOUNDS.update(dj_a0=(0.5, 10.0), dj_b0=(0.2, 50.0), dj_calpha=(-2.0, 2.0))
GENERIC.update(dj_a0=2.45, dj_b0=3.20, dj_calpha=0.21)
QUAD = ("gh", 8, "split", 2)
ENG = None; FIXED = {}; FREE = []; SC = None; X0 = None


class NpzDict(dict):
    """npz contents as a mutable dict with the .files attribute of np.load (so variant inputs can be built in memory)."""
    def __init__(self, z):
        super().__init__({k: z[k] for k in z.files})

    @property
    def files(self):
        return list(self.keys())


def gap_rank(z, l, dm, k=400):
    """Magnitude gap as a standard-normal rank among the k clusters nearest in (standardised log10 richness, redshift):
    y = Phi^-1(F), F the fraction of neighbours with a smaller gap (ties count half), clipped to [0.5/k, 1 - 0.5/k].
    The likelihood's gap-mass link (rho_dm) uses y; on real data and simulations alike it is computed from the sample itself."""
    from sklearn.neighbors import NearestNeighbors
    X = np.c_[(l - l.mean()) / l.std(), (z - z.mean()) / z.std()]
    idx = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X, return_distance=False)
    F = ((dm[idx] < dm[:, None]).sum(1) + 0.5 * (dm[idx] == dm[:, None]).sum(1)) / k
    return stats.norm.ppf(np.clip(F, 0.5 / k, 1 - 0.5 / k))


def theta(x):
    """Parameter dict from the scaled free vector x (x * WIDTH + start point) plus the fixed parameters."""
    th = dict(zip(FREE, x * SC + X0)); th.update(FIXED); return th


def set_priors(x):
    """Select the m prior for the input: simulation (has a truth) or real data.  Updates PRIORS and GENERIC in place."""
    kind = "sim" if "truth" in x.files else "real"
    PRIORS["m_shear"] = M_SHEAR_PRIOR[kind]; GENERIC["m_shear"] = M_SHEAR_PRIOR[kind][0]
    print(f"input is {kind} data: m_shear prior N{M_SHEAR_PRIOR[kind]}", flush=True)
    return kind


def ln_gauss_prior(th):
    """Normalised log density of the Gaussian priors of the free covariance/calibration parameters (truncation at the
    lower BOUND included in the normalisation)."""
    lp = 0.0
    for k, (mu, sd) in PRIORS.items():
        if k in FREE:
            lo = BOUNDS[k][0]
            norm = stats.norm.sf(lo, mu, sd) if k in ("c_ell", "c_corr") else 1.0
            lp += stats.norm.logpdf(th[k], mu, sd) - np.log(norm)
    return lp


def nll(x):
    """Negative log posterior at the scaled vector x: -ln L (destacking.latent) - ln(Gaussian priors of c_ell, c_corr, m_shear,
    dz_src).  The flat priors enter through the optimiser bounds."""
    th = theta(np.asarray(x))
    return -float(ENG.loglike(th)) - ln_gauss_prior(th)


NFLOG = None          # OUT.nonfinite.jsonl: one record per non-finite evaluation (set in main)


def nll_rec(x):
    """nll, and if it is not finite, a record of the point in NFLOG: the parameters and which clusters give a non-finite
    ln L (NaN or -inf; a covariance that is not positive definite sets a whole block of clusters to -inf).  Added
    2026-12-17: at LSST-like nodes (24 mass, 8 concentration, 6 offset) 7 of 10 fits met non-finite trial points."""
    v = nll(x)
    if not np.isfinite(v) and NFLOG:
        th = theta(np.asarray(x)); lc = ENG.loglike_per_cluster(th); bad = np.flatnonzero(~np.isfinite(lc))
        rec = dict(theta={k: float(t) for k, t in th.items()}, nll=str(v), n_bad=int(len(bad)), n_nan=int(np.isnan(lc).sum()),
                   n_inf=int(np.isinf(lc).sum()), bad_idx=bad[:50].tolist(), ln_prior=str(ln_gauss_prior(th)), pid=os.getpid())
        with open(NFLOG, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    return v


def prior_dist(k):
    """Prior of parameter k as a scipy distribution (for nautilus): Gaussian (PRIORS) truncated to BOUNDS, else flat."""
    lo, hi = BOUNDS[k]
    if k in PRIORS:
        mu, sd = PRIORS[k]
        return stats.truncnorm((lo - mu) / sd, (hi - mu) / sd, loc=mu, scale=sd)
    return stats.uniform(lo, hi - lo)


def make_engine(x, cov="full", lss_path=None, intr_path=None, **kw):
    """Engine for a sim_y6.py (or real-data) npz.  Returns (engine, parameter names, truth of the covariance parameters,
    L(z) model params, intrinsic tables path)."""
    if cov == "full":
        from destacking import lss
        from destacking.paths import OUT_Y6
        assert "rdz" in x.files, "input has no rdz (sims made before 2026-12-10): rerun the lensing stage, or --cov shape"
        nb = len(x["R"]); lssp = lss.load(lss_path)          # default tables of the input's grid (6 bins, or 8 for LSST-like)
        intr = intr_path or os.path.join(OUT_Y6, "cov", "intrinsic_wazp.npz" if nb == 6 else f"intrinsic_wazp_{nb}.npz")
        C = x["C"] + lss.matrix(x["z"], x["R"], **lssp)          # shape noise + L (unmeasured bins are masked by the engine)
        eng = E.Engine(x["z"], x["l"], x["e"], x["dm"], x["R"], x["d"], C, intr=intr, rdz=x["rdz"], **kw)
        tc = json.loads(str(x["truth_cov"])) if "truth_cov" in x.files else {}
        return eng, NAMES, {k: tc.get(k, PRIORS[k][0]) for k in NAMES_COV}, lssp, intr     # c_ell: no true value, prior mean
    return E.Engine(x["z"], x["l"], x["e"], x["dm"], x["R"], x["d"], x["C"], **kw), NAMES_POP, {}, None, None


def main():
    """Command-line entry point (see the module docstring for the options); writes OUT_JSON with best, err, cov_scaled,
    convergence checks, Laplace evidence and the Savage-Dickey Bayes factor for gamma_cm = 0."""
    global ENG, FIXED, FREE, SC, X0, NFLOG
    ap = argparse.ArgumentParser(); ap.add_argument("sim"); ap.add_argument("out"); ap.add_argument("--ncpu", type=int, default=37)
    ap.add_argument("--fix", default=""); ap.add_argument("--start", default="truth", choices=["truth", "generic"])
    ap.add_argument("--chunk", type=int, default=None, help="clusters per block (default 1000 at the fiducial nodes, scaled down for denser rules to keep memory constant)")
    ap.add_argument("--binavg", type=int, default=4)
    ap.add_argument("--osplit", type=int, default=2)
    ap.add_argument("--mass-nodes", type=int, default=QUAD[1], help="Gauss-Hermite mass nodes (fiducial 8; LSST-like precision needs 24)")
    ap.add_argument("--cnodes", type=int, default=6, help="Gauss-Hermite concentration-scatter nodes (fiducial 6; LSST-like 8)")
    ap.add_argument("--rich-err", default="het", choices=["het", "fixed"])   # richness error at the true richness (2026-12-09)
    ap.add_argument("--start-seed", type=int, default=None, help="seed of the random start around the truth (reproducible)")
    ap.add_argument("--start-from", default=None, help="restart L-BFGS-B from the optimum of an earlier fit json (same method)")
    ap.add_argument("--cov", default="full", choices=["full", "shape"], help="full covariance (default) or shape noise only")
    ap.add_argument("--lss", default=None, help="L(z) model json (default destacking.lss.DEFAULT)")
    ap.add_argument("--intr", default=None, help="intrinsic tables (default OUT_Y6/cov/intrinsic_wazp.npz)")
    ap.add_argument("--dz-prior", type=float, default=None, help="width of the Gaussian dz_src prior (default 0.02; systematics test)")
    ap.add_argument("--hmf", default="tinker08", help="colossus halo mass function model for the population prior (systematics test)")
    ap.add_argument("--cmodel", default="power", choices=["power", "diemer"], help="mean c-M relation: power law or Diemer & Joyce (2019)")
    ap.add_argument("--drop-bins", default="", help="comma-separated radial-bin indices to exclude (systematics test)")
    ap.add_argument("--fit-budget", type=float, default=None,
                    help="stop L-BFGS-B after this many seconds (then compute the Hessian), so a job cannot time out before writing")
    ap.add_argument("--chain", action="store_true", help="segment mode: resume from OUT.iter / OUT.opt.json / OUT.hess.npz, "
                    "stop at the segment budget without starting the Hessian, exit 99 for the next segment (module docstring)")
    a = ap.parse_args(); t0 = time.perf_counter()
    NFLOG = a.out + ".nonfinite.jsonl"
    x = NpzDict(np.load(a.sim)); truth = json.loads(str(x["truth"])) if "truth" in x.files else {}; set_priors(x)
    if not truth and a.start == "truth":
        a.start = "generic"                                       # real data: no truth to start from
    if a.dz_prior is not None:
        PRIORS["dz_src"] = (0.0, a.dz_prior)
    if a.drop_bins:
        d = np.array(x["d"], float); d[:, [int(i) for i in a.drop_bins.split(",")]] = np.nan; x["d"] = d   # masked by the engine
    gy = gap_rank(x["z"], x["l"], x["dm"])
    chunk = a.chunk or max(50, int(1000 * (8 * 2 * 6 * 4) / (a.mass_nodes * a.osplit * a.cnodes * a.binavg)))
    kw = dict(mass_quad=QUAD[0], K=a.mass_nodes, off_quad=QUAD[2], O=a.osplit, chunk=chunk, cscatter=f"gh{a.cnodes}",
              snr_model=os.path.join(HERE, "wazp_snr_model.json"), gap_y=gy, binavg=a.binavg, rich_err=a.rich_err, hmf=a.hmf, cmodel=a.cmodel)
    ENG, names, tcov, lssp, intr = make_engine(x, a.cov, a.lss, a.intr, **kw); truth.update(tcov)
    if a.cmodel == "diemer":
        names = [k for k in names if k not in ("c0", "alpha_cm", "beta_cm")] + ["dj_a0", "dj_b0", "dj_calpha"]
        for k in ("dj_a0", "dj_b0", "dj_calpha"):
            truth.setdefault(k, GENERIC[k])
    FIXED = {k: float(v) for k, v in (kv.split("=") for kv in a.fix.split(",") if kv)}
    FREE = [k for k in names if k not in FIXED]
    SC = np.array([WIDTH[k] for k in FREE]); X0 = np.array([truth[k] if a.start == "truth" else GENERIC[k] for k in FREE])
    bnds = [((BOUNDS[k][0] - x0) / w, (BOUNDS[k][1] - x0) / w) for k, x0, w in zip(FREE, X0, SC)]
    rng = np.random.default_rng(abs(hash(a.sim)) % 2 ** 31 if a.start_seed is None else a.start_seed)
    xs = np.clip(rng.normal(0, 1, len(FREE)) if a.start == "truth" else np.zeros(len(FREE)), [b[0] for b in bnds], [b[1] for b in bnds])
    if a.start_from:
        prev = json.load(open(a.start_from)); prev = prev["best"] if "best" in prev else prev["params"]   # fit json or nautilus max-L json
        xs = np.clip(np.array([(prev.get(k, x0) - x0) / w for k, x0, w in zip(FREE, X0, SC)]), [b[0] for b in bnds], [b[1] for b in bnds])
    P = len(FREE); h = 0.2; ncall = [0]; it = [0]; fbest = [np.inf]
    start_scaled = xs.copy(); opt = None; budget = a.fit_budget
    if a.chain:
        if os.environ.get("FIT_DEADLINE"):
            left = float(os.environ["FIT_DEADLINE"]) - time.time() - float(os.environ.get("FIT_MARGIN", 10800))
            budget = left if budget is None else min(budget, left)
        if os.path.exists(a.out + ".opt.json"):                 # optimiser finished in an earlier segment
            opt = json.load(open(a.out + ".opt.json")); it[0], ncall[0] = opt["nit"], opt["calls"]
            start_scaled = np.array(opt["start_scaled"])
        elif os.path.exists(a.out + ".iter"):                   # resume L-BFGS-B from the last iterate
            prev = json.load(open(a.out + ".iter")); it[0], ncall[0] = prev["iter"], prev["calls"]
            xs = np.clip(np.array([(prev["best"].get(k, x0) - x0) / w for k, x0, w in zip(FREE, X0, SC)]), [b[0] for b in bnds], [b[1] for b in bnds])
            start_scaled = np.array(prev.get("start_scaled", xs))
        print(f"chain segment: {'Hessian' if opt else f'optimiser from iter {it[0]}'}, budget {budget if budget is None else round(budget)} s", flush=True)
    stopped = [False]
    print(f"N={ENG.N}, free {FREE}, fixed {FIXED}, start {a.start}; engine ready [{time.perf_counter() - t0:.0f}s]", flush=True)
    with mp.get_context("fork").Pool(min(a.ncpu, 2 * P + 1)) as pool:
        lb, ub = np.array([b_[0] for b_ in bnds]), np.array([b_[1] for b_ in bnds])

        def fg(xx):
            # central differences, one-sided at a bound: stencil points are clipped to the bounds and the difference is
            # divided by their actual spacing (a point beyond a bound can be invalid, e.g. c_ell < 0 gives a covariance
            # that is not positive definite, lnL = -inf, and an infinite gradient that stops L-BFGS-B; found 2026-12-11)
            up = [np.minimum(xx + h * np.eye(P)[j], ub) for j in range(P)]
            dn = [np.maximum(xx - h * np.eye(P)[j], lb) for j in range(P)]
            pts = [xx] + [q for j in range(P) for q in (up[j], dn[j])]
            v = np.array(pool.map(nll_rec, pts)); ncall[0] += len(pts)
            # Non-finite values (2026-12-18): a non-finite trial point is returned as the best finite value so far + 1000
            # with zero gradient, so the line search shortens the step.  Returning inf (or 1e30) makes L-BFGS-B report
            # "CONVERGENCE: RELATIVE REDUCTION OF F" at once: this ended 7 of 10 LSST-like fits after one iteration.  A
            # non-finite stencil point is replaced by a one-sided difference on the finite side.  The likelihood is unchanged.
            if not np.isfinite(v[0]):
                print(f"WARNING: non-finite lnL at a trial point (recorded in {NFLOG}); returned as best + 1000 so the line search backs off", flush=True)
                return fbest[0] + 1e3, np.zeros(P)
            fbest[0] = min(fbest[0], v[0])
            g = np.full(P, np.nan)
            for j in range(P):
                fu, fd, du, dd = v[1 + 2 * j], v[2 + 2 * j], up[j][j] - xx[j], xx[j] - dn[j][j]
                if np.isfinite(fu) and np.isfinite(fd) and du + dd > 0:
                    g[j] = (fu - fd) / (du + dd)
                elif np.isfinite(fu) and du > 0:
                    g[j] = (fu - v[0]) / du
                elif np.isfinite(fd) and dd > 0:
                    g[j] = (v[0] - fd) / dd
            if not np.all(np.isfinite(g)):
                print(f"WARNING: no finite difference for {[FREE[j] for j in np.flatnonzero(~np.isfinite(g))]}: gradient set to 0", flush=True)
                g = np.where(np.isfinite(g), g, 0.0)
            elif not (np.all(np.isfinite(v))):
                print(f"WARNING: one-sided differences for {[FREE[j] for j in range(P) if not (np.isfinite(v[1 + 2 * j]) and np.isfinite(v[2 + 2 * j]))]}", flush=True)
            return v[0], g

        def cb(xx):
            it[0] += 1; th = theta(xx)
            print(f"iter {it[0]} calls {ncall[0]} t {time.perf_counter() - t0:.0f}s  " + " ".join(f"{k} {th[k]:+.4f}" for k in ("gamma_cm", "a", "b", "rho_dm")), flush=True)
            json.dump(dict(best=th, iter=it[0], calls=ncall[0], start_scaled=start_scaled.tolist()), open(a.out + ".iter", "w"))   # restart point
            if budget is not None and time.perf_counter() - t0 > budget:
                print(f"fit budget {budget:.0f}s reached: stopping L-BFGS-B at iter {it[0]}", flush=True)
                stopped[0] = True
                raise StopIteration

        if opt is None:
            it0 = it[0]
            r = optimize.minimize(fg, xs, jac=True, method="L-BFGS-B", bounds=bnds, callback=cb, options=dict(maxiter=400, ftol=1e-11, gtol=2e-3))
            if a.chain and stopped[0]:
                print(f"SEGMENT_END optimiser at iter {it[0]} ({ncall[0]} calls) [{time.perf_counter() - t0:.0f}s]", flush=True)
                sys.exit(99)
            r = SimpleNamespace(x=np.asarray(r.x), fun=float(r.fun), jac=np.asarray(r.jac), message=str(r.message),
                                success=bool(r.success), nit=it0 + int(r.nit))
            if a.chain:
                json.dump(dict(x=r.x.tolist(), fun=r.fun, jac=r.jac.tolist(), message=r.message, success=r.success, nit=r.nit,
                               calls=ncall[0], start_scaled=start_scaled.tolist()), open(a.out + ".opt.json", "w"))
        else:
            r = SimpleNamespace(x=np.array(opt["x"]), fun=opt["fun"], jac=np.array(opt["jac"]), message=opt["message"],
                                success=opt["success"], nit=opt["nit"])
        # Hessian (scaled parameters) by central differences at the optimum, over the parameters at least one step from
        # their bounds (a parameter on a bound has no Gaussian error; reported in near_bound_no_error with error NaN)
        hh = 0.5; xb = r.x
        inner = [i for i, b in enumerate(bnds) if xb[i] - hh > b[0] and xb[i] + hh < b[1]]
        Pf = P; P = len(inner); EYE = np.zeros((P, Pf)); EYE[np.arange(P), inner] = 1.0
        pts = [xb]
        for i in range(P):
            for s in (1, -1):
                pts.append(xb + s * hh * EYE[i])
        pairs = [(i, j) for i in range(P) for j in range(i + 1, P)]
        for i, j in pairs:
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                pts.append(xb + hh * (si * EYE[i] + sj * EYE[j]))
        print(f"L-BFGS-B ended ({r.message}); Hessian: {len(pts)} points [{time.perf_counter() - t0:.0f}s]", flush=True)
        if not a.chain:
            v = np.array(pool.map(nll_rec, pts)); ncall[0] += len(pts)
        else:                                                   # rounds of one point per worker, checkpointed
            hf = a.out + ".hess.npz"; v = np.full(len(pts), np.nan); done = np.zeros(len(pts), bool)
            if os.path.exists(hf):
                hz = np.load(hf)
                if len(hz["v"]) == len(pts) and np.allclose(hz["xb"], xb):
                    v, done = hz["v"].copy(), hz["done"].copy()
            nw = min(a.ncpu, 2 * Pf + 1); ndone0 = int(done.sum()); tround = 0.0
            print(f"Hessian: {ndone0} of {len(pts)} points from the checkpoint", flush=True)
            while not done.all():
                el = time.perf_counter() - t0
                if budget is not None and done.sum() > ndone0 and el + 1.2 * tround > budget:
                    print(f"SEGMENT_END Hessian at {int(done.sum())}/{len(pts)} points [{el:.0f}s]", flush=True)
                    sys.exit(99)
                todo = np.flatnonzero(~done)[:nw]; ts = time.perf_counter()
                v[todo] = pool.map(nll_rec, [pts[i] for i in todo]); done[todo] = True; ncall[0] += len(todo)
                tround = time.perf_counter() - ts
                np.savez(hf + ".tmp.npz", xb=xb, v=v, done=done); os.replace(hf + ".tmp.npz", hf)
                print(f"  Hessian {int(done.sum())}/{len(pts)} points, round {tround:.0f}s", flush=True)
    f0 = v[0]; H = np.zeros((P, P))
    for i in range(P):
        H[i, i] = (v[1 + 2 * i] + v[2 + 2 * i] - 2 * f0) / hh ** 2
    o = 1 + 2 * P
    for n_, (i, j) in enumerate(pairs):
        pp, pm, mp_, mm = v[o + 4 * n_: o + 4 * n_ + 4]
        H[i, j] = H[j, i] = (pp - pm - mp_ + mm) / (4 * hh ** 2)
    err = np.full(Pf, np.nan); Cs = np.full((Pf, Pf), np.nan)
    try:
        Ci = np.linalg.inv(H); posdef = bool(np.all(np.linalg.eigvalsh(H) > 0))
        Cs[np.ix_(inner, inner)] = Ci; err[inner] = np.sqrt(np.clip(np.diag(Ci), 0, None)) * SC[inner]
    except np.linalg.LinAlgError:
        posdef = False
    P = Pf
    best = theta(r.x)
    # convergence check: Newton step from the final gradient to the peak, in units of each parameter's error, and the
    # lnL still to gain (inner parameters only; bounded ones are at their constraint)
    conv = {}
    if np.all(np.isfinite(Cs[np.ix_(inner, inner)])):
        g = np.asarray(r.jac)[inner]; step = -Ci @ g                                    # scaled units (nll gradient)
        conv = dict(newton_step_over_sigma=dict(zip([FREE[i] for i in inner], (step / np.sqrt(np.diag(Ci))).tolist())),
                    max_abs_newton_step_over_sigma=float(np.max(np.abs(step / np.sqrt(np.diag(Ci))))), dlnL_to_peak=float(0.5 * g @ Ci @ g))
    # Laplace evidence with the flat priors BOUNDS (parameters within a step of a bound are left out of the Gaussian
    # integral: laplace_complete False), and the Savage-Dickey Bayes factor for gamma_cm = 0 (Gaussian marginal)
    lnprior = -sum(np.log(BOUNDS[k][1] - BOUNDS[k][0]) for k in FREE if k not in PRIORS)   # Gaussian priors are in nll
    lnZ = None
    if posdef:
        Hp = H / np.outer(SC[inner], SC[inner])
        lnZ = float(-r.fun + lnprior + 0.5 * len(inner) * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(Hp)[1])
    sd = None
    if "gamma_cm" in FREE and np.isfinite(err[FREE.index("gamma_cm")]):
        gk, sk = best["gamma_cm"], err[FREE.index("gamma_cm")]
        sd = float(-0.5 * (gk / sk) ** 2 - np.log(np.sqrt(2 * np.pi) * sk) + np.log(BOUNDS["gamma_cm"][1] - BOUNDS["gamma_cm"][0]))
    res = dict(sim=a.sim, N=int(ENG.N), free=FREE, fixed=FIXED, best=best, err=dict(zip(FREE, err.tolist())), truth=truth,
               cov=a.cov, lss_model=lssp, intr=intr, ln_gauss_prior_at_best=float(ln_gauss_prior(best)),
               cov_scaled=Cs.tolist(), scales=SC.tolist(), hessian_posdef=posdef, success=bool(r.success), message=str(r.message),
               nit=int(r.nit), calls=ncall[0], seconds=time.perf_counter() - t0, lnL=float(-r.fun - ln_gauss_prior(best)), ln_post_max=float(-r.fun), max_abs_grad_scaled=float(np.max(np.abs(r.jac))),
               on_bound=[k for k, v_, b in zip(FREE, r.x, bnds) if min(abs(v_ - b[0]), abs(v_ - b[1])) < 1e-3],
               near_bound_no_error=[FREE[i] for i in range(Pf) if i not in inner], convergence=conv, lnZ_laplace=lnZ,
               laplace_complete=bool(len(inner) == Pf), ln_B01_gamma_savage_dickey=sd, quad=[QUAD[0], a.mass_nodes, QUAD[2], a.osplit], osplit=a.osplit, binavg=a.binavg, cscatter=f"gh{a.cnodes}", rich_err=a.rich_err,
               start_from=a.start_from, start=a.start, dz_prior=a.dz_prior, hmf=a.hmf, cmodel=a.cmodel, drop_bins=a.drop_bins, start_seed=a.start_seed, priors={k: list(v) for k, v in PRIORS.items()},
               start_point={k: float(x0 + w * v) for k, x0, w, v in zip(FREE, X0, SC, start_scaled)}, chain=a.chain)
    json.dump(res, open(a.out, "w"), indent=1)
    print("  ".join(f"{k} {best[k]:+.4f}±{e:.4f} (truth {truth.get(k, np.nan):+.4f})" for k, e in zip(FREE, err)), flush=True)
    print(f"convergence: max Newton step {conv.get('max_abs_newton_step_over_sigma', float('nan')):.3f} sigma, lnL to peak "
          f"{conv.get('dlnL_to_peak', float('nan')):.4f}; lnZ (Laplace{'' if len(inner) == Pf else ', incomplete'}) {lnZ}; "
          f"ln B01(gamma_cm = 0) {sd}", flush=True)
    print(f"DONE fit N={ENG.N}: gamma_cm {best['gamma_cm']:+.4f} ± {res['err'].get('gamma_cm', float('nan')):.4f} (truth {truth.get('gamma_cm', np.nan):+.4f}); "
          f"success {r.success} ({r.message}); {ncall[0]} calls, {res['seconds'] / 60:.0f} min; Hessian pos.def. {posdef}", flush=True)


if __name__ == "__main__":
    main()
