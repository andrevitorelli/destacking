"""Measured vs model profile at each cluster's TRUE mass, concentration and offset (2026-12-09 mass-deficit study).

For a sim_y6.py realisation (best a noiseless or shape-free one), evaluates the likelihood's own model profile
(destacking.latent, bin-averaged, two-halo included) at the true log M, true log c (with scatter) and the true centring state
and R_off of every cluster, and compares it with the measured profile:
  ratio per bin = sum_c w_cb d_cb / sum_c w_cb mu_cb,   w = 1/var (the fit's own weighting),
split by centring state and redshift, plus the mass shift this implies: d ln(DS)/d log M ~ 0.7 ln 10 at fixed R.
No fit, no population model: a pure measurement-vs-profile-model consistency test.
usage: python profile_truth_check.py SIM_NPZ [SIM_NPZ ...]
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from destacking import latent as E


def model_at_truth(x):
    N = len(x["z"])
    eng = E.Engine(x["z"], x["l"], x["e"], x["lc"], x["R"], x["d"], x["C"], mass_quad="gh", K=4, off_quad="split", O=2, binavg=4)
    p = dict(c0=0.0, alpha_cm=0.0, beta_cm=0.0, gamma_cm=1.0)        # log10 c = "dm" = the true log10 c of each cluster
    mu = np.empty((N, len(x["R"])))
    for i in range(0, N, 2000):
        sl = slice(i, min(i + 2000, N))
        m = x["logM"][sl][:, None]
        roff = np.maximum(x["roff"][sl], 1e-6)[:, None]
        prof, _ = eng.profiles(p, m, sl, roff)                       # (n, 1, 2, B): centred, offset by the true R_off
        mis = x["mis"][sl].astype(bool)
        mu[sl] = np.where(mis[:, None], prof[:, 0, 1], prof[:, 0, 0])
    return mu


def summary(x, mu):
    d = x["d"]; var = np.diagonal(x["C"], axis1=1, axis2=2); w = np.where(np.isfinite(d), 1 / var, 0.0); d0 = np.nan_to_num(d)
    z = x["z"]; mis = x["mis"].astype(bool)
    out = {}
    def rat(k):
        return [float((w[k, b] * d0[k, b]).sum() / (w[k, b] * mu[k, b]).sum()) for b in range(d.shape[1])]
    def tot(k):
        return float((w[k] * d0[k]).sum() / (w[k] * mu[k]).sum())
    for name, k in [("all", np.ones(len(z), bool)), ("centred", ~mis), ("miscentred", mis)]:
        out[name] = dict(n=int(k.sum()), per_bin=rat(k), total=tot(k))
    for lo, hi in [(0, 0.3), (0.3, 0.45), (0.45, 0.55), (0.55, 0.7)]:
        k = (z >= lo) & (z < hi)
        out[f"z{lo}-{hi}"] = dict(n=int(k.sum()), per_bin=rat(k), total=tot(k))
    for lo, hi in [(13.0, 14.0), (14.0, 14.2), (14.2, 14.4), (14.4, 16.0)]:
        k = (x["logM"] >= lo) & (x["logM"] < hi)
        out[f"logM{lo}-{hi}"] = dict(n=int(k.sum()), per_bin=rat(k), total=tot(k))
    # implied mass shift, if the whole ratio were read as mass: log M shift = ln(ratio) / (0.7 ln 10)
    out["implied_dlogM_all"] = float(np.log(out["all"]["total"]) / (0.7 * np.log(10)))
    return out


if __name__ == "__main__":
    for f in sys.argv[1:]:
        x = dict(np.load(f, allow_pickle=True))
        mu = model_at_truth(x)
        s = summary(x, mu)
        json.dump(s, open(f.replace(".npz", "_truthcheck.json"), "w"), indent=1)
        print(os.path.basename(f))
        for k, v in s.items():
            if isinstance(v, dict):
                print(f"  {k:12s} N {v['n']:6d}  total {v['total']:.4f}  per bin " + " ".join(f"{r:.4f}" for r in v["per_bin"]))
        print(f"  implied d log M (all) {s['implied_dlogM_all']:+.4f}")
