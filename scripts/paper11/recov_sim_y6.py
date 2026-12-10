"""Rebuild a sim_y6.py covariance from shear-free shape noise (2026-12-09 fix): var_b = sigma_e^2 sum((w S^-1)^2) / sum(W)^2,
sigma_e^2 = the catalogue's (w^2-weighted) <|e|^2/2>, instead of the sheared per-source |e|^2 (which correlates the variance
with the noise and biases inverse-variance-weighted fits low where bins hold few sources).
usage: python recov_sim_y6.py SIM_NPZ [SIGMA_E2]   -> SIM_NPZ with suffix _sn.npz"""
import sys, numpy as np
f = sys.argv[1]; s2 = float(sys.argv[2]) if len(sys.argv) > 2 else None
if s2 is None:
    import h5py
    from destacking.paths import Y6_PRODUCTS
    with h5py.File(f"{Y6_PRODUCTS}/sources_noshear.h5", "r") as h:
        i = np.sort(np.random.default_rng(2).choice(len(h["w"]), 4000000, replace=False))
        e2 = (h["e1"][:][i].astype(float) ** 2 + h["e2"][:][i].astype(float) ** 2) / 2; w = h["w"][:][i].astype(float)
    s2 = float((w ** 2 * e2).sum() / (w ** 2).sum())
x = dict(np.load(f)); S = x["sums6"]; ok = np.isfinite(x["d"])
var = s2 * S[:, 4] / S[:, 1] ** 2
C = np.zeros_like(x["C"]); B = C.shape[1]; C[:, np.arange(B), np.arange(B)] = np.where(ok, var, 1.0); x["C"] = C
x["sigma_e2"] = s2
np.savez(f.replace(".npz", "_sn.npz"), **x); print(f"sigma_e^2 = {s2:.5f}; new/old variance median per bin:",
      np.round(np.nanmedian(np.where(ok, var / np.diagonal(np.load(f)["C"], axis1=1, axis2=2), np.nan), 0), 3))
