"""Full nautilus run on one sim_y6.py realisation (or the real data in the same format), same likelihood and settings
as fit_sim_y6.py (paper 1.1 referee response; user decision 2026-12-09: ML + Hessian for the simulation scan, nautilus
once on a simulation to show nothing changes, and for the real data).

Priors: as fit_sim_y6.py (prior_dist): flat on BOUNDS for the population parameters, the Gaussian PRIORS (truncated to
BOUNDS) for c_ell, c_corr, m_shear, dz_src; the m prior is centred on 0 for simulations and on the Y6
calibration for the real data (fit_sim_y6.set_priors).  Covariance: --cov full (default since 2026-12-10) or shape, as fit_sim_y6.py.
Sampler: nautilus, n_live 1000, n_eff 3000 (as the eSCALE fits), seed 1, multiprocessing pool; checkpoint file so a
time-limited job can resume.
Output: OUT_PREFIX.npz (points, log weights, log likelihoods), OUT_PREFIX.json (log Z, median and 16/84% per parameter,
posterior mean and covariance, n_like, time).
usage: python nautilus_sim_y6.py SIM_NPZ OUT_PREFIX [--ncpu 96] [--fix k=v,...] [--rich-err het|fixed] [--cov full|shape]
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_sim_y6 as F

ENG = None; FREE = []; FIXED = {}


def loglike(th):
    """ln L of destacking.latent at the free parameters th (dict) plus the fixed ones; -1e300 if not finite (nautilus
    needs a finite value)."""
    p = dict(th); p.update(FIXED)
    v = ENG.loglike(p)
    return v if np.isfinite(v) else -1e300


def main():
    """Command-line entry point: nested sampling of the same likelihood and priors as fit_sim_y6.py (flat priors on
    BOUNDS, Gaussian priors on c_ell, c_corr, m_shear, dz_src), with a checkpoint file so a timed-out job resumes."""
    global ENG, FREE, FIXED
    from nautilus import Prior, Sampler
    ap = argparse.ArgumentParser(); ap.add_argument("sim"); ap.add_argument("out"); ap.add_argument("--ncpu", type=int, default=96)
    ap.add_argument("--fix", default=""); ap.add_argument("--binavg", type=int, default=4); ap.add_argument("--osplit", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--rich-err", default="het", choices=["het", "fixed"])   # as fit_sim_y6 (default het since 2026-12-09)
    ap.add_argument("--cov", default="full", choices=["full", "shape"]); ap.add_argument("--lss", default=None); ap.add_argument("--intr", default=None)
    a = ap.parse_args(); t0 = time.perf_counter()
    x = np.load(a.sim); truth = json.loads(str(x["truth"])) if "truth" in x else None
    F.set_priors(x)
    gy = F.gap_rank(x["z"], x["l"], x["dm"])
    ENG, names, tcov, lssp, intr = F.make_engine(x, a.cov, a.lss, a.intr, mass_quad=F.QUAD[0], K=F.QUAD[1], off_quad=F.QUAD[2],
                                                 O=a.osplit, chunk=a.chunk, cscatter="gh6", snr_model=os.path.join(HERE, "wazp_snr_model.json"),
                                                 gap_y=gy, binavg=a.binavg, rich_err=a.rich_err)
    if truth is not None:
        truth.update(tcov)
    FIXED = {k: float(v) for k, v in (kv.split("=") for kv in a.fix.split(",") if kv)}
    FREE = [k for k in names if k not in FIXED]
    pr = Prior()
    for k in FREE:
        pr.add_parameter(k, dist=F.prior_dist(k))
    print(f"N={ENG.N}, free {FREE}, fixed {FIXED}; engine ready [{time.perf_counter() - t0:.0f}s]", flush=True)
    smp = Sampler(pr, loglike, n_live=1000, pool=a.ncpu, seed=1, filepath=f"{a.out}_checkpoint.hdf5", resume=True)
    smp.run(verbose=True, n_eff=3000)
    pts, lw, ll = smp.posterior()
    w = np.exp(lw - lw.max()); w /= w.sum()
    q = {}
    for j, k in enumerate(FREE):
        o = np.argsort(pts[:, j]); c = np.cumsum(w[o])
        q[k] = [float(np.interp(t, c, pts[o, j])) for t in (0.16, 0.5, 0.84)]
    mean = (w[:, None] * pts).sum(0); pcov = np.cov(pts.T, aweights=w)
    np.savez(f"{a.out}.npz", points=pts, log_w=lw, log_l=ll, names=np.array(FREE))
    res = dict(sim=a.sim, N=int(ENG.N), free=FREE, fixed=FIXED, log_z=float(smp.log_z), n_like=int(smp.n_like), n_eff=float(smp.n_eff),
               quantiles_16_50_84=q, mean=dict(zip(FREE, mean.tolist())), post_cov=pcov.tolist(), truth=truth,
               seconds=time.perf_counter() - t0, binavg=a.binavg, osplit=a.osplit, quad=F.QUAD, cscatter="gh6",
               priors={k: (["gauss_trunc", *F.PRIORS[k], *F.BOUNDS[k]] if k in F.PRIORS else ["flat", *F.BOUNDS[k]]) for k in FREE},
               rich_err=a.rich_err, cov=a.cov, lss_model=lssp, intr=intr)
    json.dump(res, open(f"{a.out}.json", "w"), indent=1)
    print("  ".join(f"{k} {q[k][1]:+.4f} (+{q[k][2] - q[k][1]:.4f}/-{q[k][1] - q[k][0]:.4f})" + (f" [truth {truth[k]:+.4f}]" if truth and k in truth else "") for k in FREE), flush=True)
    print(f"DONE nautilus: log Z {smp.log_z:.2f}, {smp.n_like} calls, n_eff {smp.n_eff:.0f}, {res['seconds'] / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
