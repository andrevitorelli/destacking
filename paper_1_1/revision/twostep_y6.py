"""Two-step stacked analysis of one sim_y6.py realisation (or the real-data input), for the comparison with the joint and
forward-modelled stacked fits (paper 1.1 referee response; paper 1.1 App. "Two-step versus forward-modelled stacking",
twostep_sims_v11.py, ported to the Y6 data and stacks).

Step 1: each stack of stacks_y6.build_stacks (>= 50 members, 6 radial bins, bootstrap covariance with the Hartlap factor)
is fitted on its own with one halo at the stack's mean redshift: bin-averaged NFW, miscentring as a fraction f_mis with
the Rayleigh-averaged offset profile of width sigma_off (stacks_y6.rayleigh_table), and the two-halo term; log10 M200c,
log10 c, f_mis and sigma_off free with flat priors (13-16, -0.3-1.7, 0-1, 0.01-1.5 Mpc), sampled with nautilus
(n_live 600, n_eff 1500, as paper 1.1); median and half the 16-84% range of log M and log c.
Step 2: weighted least squares of the per-stack values on the stacks' mean observables,
    log M = log M0 + alpha_Ml log10(<NGALS>/40) + beta_Ml log10[(1 + <z>)/1.35],
    log c = c0 + alpha_cm (log M - 14.3) + beta_cm log10[(1 + <z>)/1.35] + gamma_cm <Delta m>,
with the fitted log M as the regressor of the second relation (the classic two-step method).  c0, alpha_cm, beta_cm and
gamma_cm are defined as in the joint fit (log10 c at log M = 14.3, z = 0.35, Delta m = 0).  The mass-richness relation is
the inverse one (mass at fixed richness); for reference its zero-scatter inversion to the joint fit's forward parameters
is also written: b = 1/alpha_Ml, b_z = -beta_Ml/alpha_Ml, a = log10 40 + (14.3 - log M0)/alpha_Ml.
usage: python twostep_y6.py SIM_NPZ OUT_JSON [--ncpu 12] [--nboot 500]
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stacks_y6 as SY                                      # noqa: E402
from destacking import latent as E                          # noqa: E402

PRI = dict(logM=(13.0, 16.0), logc=(-0.3, 1.7), f_mis=(0.0, 1.0), sigma_off=(0.01, 1.5))
ENG = None; ST = None; INV = None; G = None


def stack_model(s, P):
    """(n, B) model of stack s for parameter rows P = [log M, log c, f_mis, sigma_off] (n, 4)."""
    m, lc, f, so = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    c = 10 ** lc; M = 10 ** m
    r200 = (3 * M / (4 * np.pi * 200 * ENG.rho_c[s])) ** (1 / 3); rs = r200 / c
    amp = M / (4 * np.pi * rs ** 2 * (np.log1p(c) - c / (1 + c))) / 1e12
    x = ENG.Rp[None, :] / rs[:, None]
    one = ((1 - f)[:, None] * E.nfw_centred(x) + f[:, None] * G(np.log(x), np.log(so / rs)[:, None])) * amp[:, None]
    one = (one.reshape(len(P), ENG.B, ENG.S) * ENG.Wavg).sum(-1)
    return one + ENG.bias(np.full(len(P), ENG.z[s]), m)[:, None] * ENG.dsl[s][None, :]


def fit_stack(s):
    """Step 1 for stack s: nautilus posterior of (log M, log c, f_mis, sigma_off) with the stack's Hartlap-corrected
    covariance; returns (s, {parameter: [16, 50, 84 percentiles]})."""
    from nautilus import Prior, Sampler
    ok, Ci = INV[s]; d = ST["d"][s][ok]
    pr = Prior()
    for k, b in PRI.items():
        pr.add_parameter(k, dist=b)

    def ll(P):
        P = np.atleast_2d(P); r = d[None, :] - stack_model(s, P)[:, ok]
        out = -0.5 * np.einsum("ni,ij,nj->n", r, Ci, r); return np.where(np.isfinite(out), out, -1e30)
    smp = Sampler(pr, ll, n_live=600, vectorized=True, pass_dict=False, seed=1)
    smp.run(verbose=False, n_eff=1500)
    X, lw, _ = smp.posterior(); w = np.exp(lw - lw.max()); w /= w.sum()
    q = {}
    for j, k in enumerate(PRI):
        o = np.argsort(X[:, j]); q[k] = np.interp([0.16, 0.5, 0.84], np.cumsum(w[o]), X[o, j]).tolist()
    return s, q


def wls(y, e, cols):
    """Weighted least squares of y (errors e) on an intercept plus the columns cols.  Returns (coefficients, their errors,
    covariance, chi^2, degrees of freedom)."""
    X = np.column_stack([np.ones(len(y))] + cols); W = 1 / e ** 2
    cov = np.linalg.inv(X.T @ (X * W[:, None])); b = cov @ X.T @ (W * y)
    return b, np.sqrt(np.diag(cov)), cov, float(np.sum(W * (y - X @ b) ** 2)), len(y) - X.shape[1]


def main():
    """Command-line entry point: build the stacks, fit each (step 1), regress (step 2), write OUT_JSON."""
    global ENG, ST, INV, G
    ap = argparse.ArgumentParser(); ap.add_argument("sim"); ap.add_argument("out"); ap.add_argument("--ncpu", type=int, default=12)
    ap.add_argument("--nboot", type=int, default=SY.NBOOT)
    a = ap.parse_args(); t0 = time.perf_counter()
    x = np.load(a.sim); truth = json.loads(str(x["truth"])) if "truth" in x.files else {}
    ST = SY.build_stacks(x, nboot=a.nboot); INV = SY.hartlap_inverses(ST); S = len(ST["n"]); B = len(x["R"])
    ENG = E.Engine(ST["z_mean"], ST["l_mean"], np.full(S, 0.05), ST["dm_mean"], x["R"], np.zeros((S, B)), np.tile(np.eye(B), (S, 1, 1)), binavg=4)
    lx_, ls, Gt = SY.rayleigh_table(); G = E.Bilinear(lx_, ls, Gt)
    print(f"{S} stacks ({ST['n'].sum()} members) [{time.perf_counter() - t0:.0f}s]", flush=True)
    with mp.get_context("fork").Pool(min(a.ncpu, S)) as pool:
        res = dict(pool.map(fit_stack, range(S)))
    q = [res[s] for s in range(S)]
    logM = np.array([r["logM"][1] for r in q]); eM = np.array([(r["logM"][2] - r["logM"][0]) / 2 for r in q])
    logc = np.array([r["logc"][1] for r in q]); ec = np.array([(r["logc"][2] - r["logc"][0]) / 2 for r in q])
    lz = np.log10((1 + ST["z_mean"]) / 1.35)
    bM, sM, CM, chiM, dofM = wls(logM, eM, [np.log10(ST["ngals_mean"] / 40), lz])
    bc, sc, _, chic, dofc = wls(logc, ec, [logM - E.MP, lz, ST["dm_mean"]])
    # zero-scatter inversion of the mass-richness relation to the forward parameters (errors by linear propagation)
    M0, al, be = bM; J = np.array([[-1 / al, -(E.MP - M0) / al ** 2, 0.0], [0.0, -1 / al ** 2, 0.0], [0.0, be / al ** 2, -1 / al]])
    fw = np.array([np.log10(40) + (E.MP - M0) / al, 1 / al, -be / al]); fe = np.sqrt(np.diag(J @ CM @ J.T))
    out = dict(method="two_step", sim=a.sim, n_stacks=S, n_members=int(ST["n"].sum()), seconds=time.perf_counter() - t0,
               stacks=[dict(name=[int(v) for v in ST["names"][s]], n=int(ST["n"][s]), z=float(ST["z_mean"][s]), ngals=float(ST["ngals_mean"][s]),
                            dm=float(ST["dm_mean"][s]), **q[s]) for s in range(S)],
               best=dict(logM0=bM[0], alpha_Ml=bM[1], beta_Ml=bM[2], c0=bc[0], alpha_cm=bc[1], beta_cm=bc[2], gamma_cm=bc[3],
                         a_inv=fw[0], b_inv=fw[1], b_z_inv=fw[2]),
               err=dict(logM0=sM[0], alpha_Ml=sM[1], beta_Ml=sM[2], c0=sc[0], alpha_cm=sc[1], beta_cm=sc[2], gamma_cm=sc[3],
                        a_inv=fe[0], b_inv=fe[1], b_z_inv=fe[2]),
               chi2=dict(mass=[chiM, dofM], conc=[chic, dofc]), truth=truth, nboot=a.nboot, min_n=SY.MIN_N, priors_step1=PRI)
    out["best"] = {k: float(v) for k, v in out["best"].items()}; out["err"] = {k: float(v) for k, v in out["err"].items()}
    json.dump(out, open(a.out, "w"), indent=1)
    print("  ".join(f"{k} {out['best'][k]:+.4f}±{out['err'][k]:.4f}" + (f" (truth {truth[k]:+.4f})" if k in truth else "")
                    for k in ("c0", "alpha_cm", "beta_cm", "gamma_cm", "a_inv", "b_inv", "b_z_inv")), flush=True)
    print(f"DONE two-step: gamma_cm {bc[3]:+.4f} ± {sc[3]:.4f}; chi2 mass {chiM:.1f}/{dofM}, conc {chic:.1f}/{dofc}; "
          f"{out['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
