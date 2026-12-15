"""Forward-modelled stacked fit of one sim_y6.py realisation (or the real-data input), for the comparison with the joint
fit (paper 1.1 referee response; paper 1.1 Sec. "Forward-Modelled Stacking" with the Y6 hierarchical model).

Data: the stacks of stacks_y6.build_stacks (3 z x 4 richness x 3 gap terciles, >= 50 members, the 6 radial bins of the
joint fit, bootstrap covariance over members).  Model: stacks_y6.StackModel, the members' expected profiles under the
joint fit's model, weighted as in the stacked estimator.  Likelihood: Gaussian with the Hartlap-corrected inverse
bootstrap covariance of each stack, as paper 1.1:  ln L = -1/2 sum_s r_s^T [(N_s - p_s - 2)/(N_s - 1)] C_s^-1 r_s.
Parameters and priors: those of the joint fit (fit_sim_y6.py) except the halo-shape and correlated-halo amplitudes c_ell
and c_corr, which only enter the joint fit's covariance (the stack bootstrap measures that scatter); m_shear and dz_src
with the same Gaussian priors; flat priors (fit_sim_y6.BOUNDS) on the others.  Same quadrature (8 mass nodes, 6 ln c
nodes, bin averaging S = 4).

Estimator: maximum likelihood, as the joint fits of the simulations.  Because the covariances do not depend on the
parameters, -2 ln L is a weighted sum of squares, and it is minimised with scipy.optimize.least_squares (trust-region
reflective, bounds = BOUNDS; residuals = whitened stack residuals and the Gaussian-prior pulls), with a parallel
central-difference Jacobian.  Errors: the Gauss-Newton curvature J^T J at the optimum, i.e. the Fisher matrix of the
stacked data at the best fit (positive semi-definite by construction; a first L-BFGS-B + finite-difference Hessian version
gave an indefinite Hessian on the flat directions of the stacked likelihood, 2026-12-14).
Scatters: a stack measures only its members' mean profile, so the log-normal concentration scatter sig_lnc and the richness
scatter sig_lnlam are not identified (on realisation 4 the stacked Fisher matrix has a zero eigenvalue along sig_lnc and a
near-zero one along a-sig_lnlam).  As in standard stacked analyses they are fixed: at the simulation truth for the
simulations (--fix-truth, default), which gives the stacked fit information the joint fit has to measure (a conservative
comparison), and with --fix at external values for the real data.  Convergence check: Newton step
-F^-1 J^T r in units of each error.  Savage-Dickey ratio for gamma_cm = 0 from the Gaussian marginal, as the joint fits.
usage: python fit_stack_y6.py SIM_NPZ OUT_JSON [--ncpu 12] [--fix k=v,...] [--start truth|generic] [--nboot 500]
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np
from scipy import linalg, optimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_sim_y6 as F                                      # noqa: E402  (names, bounds, widths, priors, gap rank)
import stacks_y6 as SY                                      # noqa: E402
from destacking import latent as E                          # noqa: E402

NAMES = F.NAMES_POP + ["m_shear", "dz_src"]
SM = None; WH = None; ST = None; FIXED = {}; FREE = []; SC = None; X0 = None
H_JAC = 0.1                                                 # Jacobian step, in units of WIDTH


def theta(x):
    """Parameter dict from the scaled free vector x (x * WIDTH + start point) plus the fixed parameters."""
    th = dict(zip(FREE, x * SC + X0)); th.update(FIXED); return th


def residuals(x):
    """Whitened residuals of every stack bin (sum of squares = -2 ln L + const) and the Gaussian-prior pulls."""
    th = theta(np.asarray(x)); mod = SM.model(th)
    r = [U.T @ (ST["d"][s][ok] - mod[s][ok]) for s, (ok, U) in enumerate(WH)]
    r += [np.array([(th[k] - F.PRIORS[k][0]) / F.PRIORS[k][1]]) for k in FREE if k in F.PRIORS]
    out = np.concatenate(r)
    return out if np.all(np.isfinite(out)) else np.full(len(out), 1e6)


def main():
    """Command-line entry point (module docstring); writes OUT_JSON with best, err (Fisher), cov_scaled, the constrained-free
    Newton step and the parameters near a bound."""
    global SM, WH, ST, FIXED, FREE, SC, X0
    ap = argparse.ArgumentParser(); ap.add_argument("sim"); ap.add_argument("out"); ap.add_argument("--ncpu", type=int, default=12)
    ap.add_argument("--fix", default=""); ap.add_argument("--start", default=None, choices=["truth", "generic"])
    ap.add_argument("--nboot", type=int, default=SY.NBOOT); ap.add_argument("--start-seed", type=int, default=None)
    ap.add_argument("--fix-truth", default="sig_lnc,sig_lnlam",
                    help="parameters fixed at the simulation truth (default: the concentration and richness scatters, which the "
                         "stacks do not constrain; empty string: none)")
    a = ap.parse_args(); t0 = time.perf_counter()
    x = np.load(a.sim); kind = F.set_priors(x)
    truth = json.loads(str(x["truth"])) if kind == "sim" else {}
    truth.update({k: 0.0 for k in ("m_shear", "dz_src")} if kind == "sim" else {})
    start = a.start or ("truth" if kind == "sim" else "generic")
    ST = SY.build_stacks(x, nboot=a.nboot)
    WH = [(ok, linalg.cholesky(Ci, lower=True)) for ok, Ci in SY.hartlap_inverses(ST)]     # Ci = U U^T: r^T Ci r = |U^T r|^2
    gy = F.gap_rank(x["z"], x["l"], x["dm"]); N = len(x["z"])
    eng = E.Engine(x["z"], x["l"], x["e"], x["dm"], x["R"], np.zeros((N, len(x["R"]))), np.tile(np.eye(len(x["R"])), (N, 1, 1)),
                   mass_quad=F.QUAD[0], K=F.QUAD[1], chunk=1000, snr_model=os.path.join(HERE, "wazp_snr_model.json"), gap_y=gy,
                   binavg=4, rich_err="het")
    SM = SY.StackModel(eng, ST, x["rdz"])
    FIXED = {k: float(v) for k, v in (kv.split("=") for kv in a.fix.split(",") if kv)}
    if kind == "sim":
        FIXED.update({k: float(truth[k]) for k in a.fix_truth.split(",") if k and k not in FIXED})
    FREE = [k for k in NAMES if k not in FIXED]
    SC = np.array([F.WIDTH[k] for k in FREE]); X0 = np.array([truth[k] if start == "truth" else F.GENERIC[k] for k in FREE])
    lb = np.array([(F.BOUNDS[k][0] - x0) / w for k, x0, w in zip(FREE, X0, SC)]); ub = np.array([(F.BOUNDS[k][1] - x0) / w for k, x0, w in zip(FREE, X0, SC)])
    rng = np.random.default_rng(abs(hash(a.sim)) % 2 ** 31 if a.start_seed is None else a.start_seed)
    xs = np.clip(rng.normal(0, 1, len(FREE)) if start == "truth" else np.zeros(len(FREE)), lb + 1e-6, ub - 1e-6)
    P = len(FREE); ncall = [0]; it = [0]
    nbins = sum(len(o) for o, _ in WH)
    print(f"N={N}, {len(ST['n'])} stacks ({ST['n'].sum()} members, {nbins} bins), free {FREE}, fixed {FIXED}, start {start} "
          f"[{time.perf_counter() - t0:.0f}s]", flush=True)
    with mp.get_context("fork").Pool(min(a.ncpu, 2 * P + 1)) as pool:

        def jac(xx):
            # central differences, one-sided at a bound (stencil clipped, divided by the actual spacing)
            up = [np.minimum(xx + H_JAC * np.eye(P)[j], ub) for j in range(P)]
            dn = [np.maximum(xx - H_JAC * np.eye(P)[j], lb) for j in range(P)]
            v = pool.map(residuals, [q for j in range(P) for q in (up[j], dn[j])]); ncall[0] += 2 * P
            it[0] += 1; th = theta(xx)
            print(f"jac {it[0]} calls {ncall[0]} t {time.perf_counter() - t0:.0f}s  " + " ".join(f"{k} {th[k]:+.4f}" for k in ("gamma_cm", "a", "b", "c0")), flush=True)
            return np.stack([(v[2 * j] - v[2 * j + 1]) / (up[j][j] - dn[j][j]) for j in range(P)], 1)

        def fun(xx):
            ncall[0] += 1; return residuals(xx)

        r = optimize.least_squares(fun, xs, jac=jac, bounds=(lb, ub), method="trf", x_scale=1.0, ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=200)
        J = jac(r.x)
    res_v = residuals(r.x); chi2 = float(np.sum(res_v[:nbins] ** 2)); best = theta(r.x)
    Fm = J.T @ J; err = np.full(P, np.nan); Cs = np.full((P, P), np.nan); conv = {}
    try:
        Ci = np.linalg.inv(Fm); posdef = bool(np.all(np.linalg.eigvalsh(Fm) > 0))
        Cs = Ci; err = np.sqrt(np.clip(np.diag(Ci), 0, None)) * SC
        step = -Ci @ (J.T @ res_v); sd_ = np.sqrt(np.diag(Ci))
        conv = dict(newton_step_over_sigma=dict(zip(FREE, (step / sd_).tolist())), max_abs_newton_step_over_sigma=float(np.max(np.abs(step / sd_))))
    except np.linalg.LinAlgError:
        posdef = False
    near = [k for k, v_, l_, u_ in zip(FREE, r.x, lb, ub) if min(v_ - l_, u_ - v_) < 0.5]     # within half a WIDTH of a bound
    sd = None
    if "gamma_cm" in FREE and np.isfinite(err[FREE.index("gamma_cm")]):
        gk, sk = best["gamma_cm"], err[FREE.index("gamma_cm")]
        sd = float(-0.5 * (gk / sk) ** 2 - np.log(np.sqrt(2 * np.pi) * sk) + np.log(F.BOUNDS["gamma_cm"][1] - F.BOUNDS["gamma_cm"][0]))
    out = dict(method="forward_stack", optimizer="least_squares trf; errors from J^T J", sim=a.sim, N=int(N), n_stacks=int(len(ST["n"])),
               n_members=int(ST["n"].sum()), n_bins=int(nbins), chi2=chi2, free=FREE, fixed=FIXED, best=best,
               err=dict(zip(FREE, err.tolist())), truth=truth, cov_scaled=np.asarray(Cs).tolist(), scales=SC.tolist(), fisher_posdef=posdef,
               success=bool(r.success), status=int(r.status), message=str(r.message), nfev=int(r.nfev), njev=int(r.njev), calls=ncall[0],
               seconds=time.perf_counter() - t0, near_bound=near, convergence=conv, ln_B01_gamma_savage_dickey=sd, nboot=a.nboot,
               min_n=SY.MIN_N, start=start, start_seed=a.start_seed, priors={k: list(v) for k, v in F.PRIORS.items() if k in FREE},
               start_point={k: float(x0 + w * v) for k, x0, w, v in zip(FREE, X0, SC, xs)})
    json.dump(out, open(a.out, "w"), indent=1)
    print("  ".join(f"{k} {best[k]:+.4f}±{e:.4f}" + (f" (truth {truth[k]:+.4f})" if k in truth else "") for k, e in zip(FREE, err)), flush=True)
    print(f"DONE forward stack: gamma_cm {best['gamma_cm']:+.4f} ± {out['err'].get('gamma_cm', float('nan')):.4f}; chi2 {chi2:.1f}/{nbins}; "
          f"max Newton step {conv.get('max_abs_newton_step_over_sigma', float('nan')):.3f} sigma; near bound {near}; {ncall[0]} calls, "
          f"{out['seconds'] / 60:.1f} min; {r.message}", flush=True)


if __name__ == "__main__":
    main()
