"""Data-vector mocks built on a sim_y6.py realisation (same clusters, truth and covariances; no catalogue step), to
separate the likelihood/inference from the catalogue-level effects.

  centre : d = the likelihood's own model at the bin centres (centred NFW or the offset table at the true R_off,
           + two-halo) + N(0, C)            -> what the fit should recover without bias;
  binavg : the same model averaged over each bin with area weights (what a uniform source density measures) + the
           SAME noise draw                  -> isolates the bin-centre approximation.
Spherical halos, exact redshifts, no shape-noise realisation effects beyond C.
usage: python mock_from_sim.py SIM_NPZ OUT_PREFIX   -> OUT_PREFIX_centre.npz, OUT_PREFIX_binavg.npz
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from destacking import latent as E

x = dict(np.load(sys.argv[1])); out = sys.argv[2]
R, z, m, c, roff, mis = x["R"], x["z"], x["logM"], 10 ** x["lc"], x["roff"], x["mis"]
N = len(z); rng = np.random.default_rng(99)
rho = E.COSMO.critical_density(z).to_value("Msun/Mpc3")
M = 10 ** m; rs = (3 * M / (4 * np.pi * 200 * rho)) ** (1 / 3) / c
amp = M / (4 * np.pi * rs ** 2 * (np.log1p(c) - c / (1 + c))) / 1e12
lx_, ly, F = E.op.table(); f64 = E.Bilinear(lx_, ly, F, np.float64)


def model(r):                       # r: (B',) radii -> (N, B') model
    cen = E.nfw_centred((r[None, :] / rs[:, None]).ravel()).reshape(N, len(r)) * amp[:, None]
    off = f64(np.log(r[None, :] / rs[:, None]), np.log(np.maximum(roff, 1e-6) / rs)[:, None]) * amp[:, None]
    two = x["bias"][:, None] * (E.xm.Delta_Sigma_l(z, r) / 1e12).reshape(N, len(r))
    return np.where(mis[:, None], off, cen) + two


mc = model(R)
h = np.log10(R[1] / R[0]) / 2; t = np.linspace(-h, h, 21)
sub = 10 ** (np.log10(R)[:, None] + t[None, :])                            # (B, 21)
ms = model(sub.ravel()).reshape(N, len(R), len(t))
wgt = sub ** 2                                                              # area weights in ln R
ma = np.trapz(ms * wgt[None], np.log(sub)[None], axis=2) / np.trapz(wgt, np.log(sub), axis=1)[None]
ok = np.isfinite(x["d"]); C = x["C"]
noise = np.zeros((N, len(R)))
for i in range(N):
    k = np.flatnonzero(ok[i])
    if len(k):
        noise[i, k] = rng.multivariate_normal(np.zeros(len(k)), C[i][np.ix_(k, k)])
for name, mu in (("centre", mc), ("binavg", ma)):
    y = dict(x); y["d"] = np.where(ok, mu + noise, np.nan)
    np.savez(f"{out}_{name}.npz", **y)
print("bin-centre / bin-average model, median per bin:", np.round(np.median(mc / ma, 0), 4))
print("DONE mocks", out)
