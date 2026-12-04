"""Response of each cluster's measured Delta Sigma to a common shift of the source redshifts (2026-12-04).

The estimator is DS_meas = sum w S_a e_t / sum w S_a^2, with S_a = <Sigma_crit^-1> from the DNF photo-z PDF (measure_y6.py)
and e_t = DS_true S_true.  If every source truly lies at z + dz, S_true = S(z_eff + dz), so to first order
    DS_meas = DS_true (1 + r_cb dz),   r_cb = sum_bin w S_a dS/dz(z_eff) / sum_bin w S_a^2,
where z_eff is the point redshift with Sigma_crit^-1(z_l, z_eff) = S_a (the PDF average replaced by its effective redshift).
The fit models the measured profile as (1 + m)(1 + r_cb dz) x the model, with m and dz nuisance parameters.
usage: python dz_response.py STAKES.pkl SAMPLE.fits JOINT6.npz OUT.npz
"""
import pickle
import sys

import numpy as np
from astropy.table import Table

STK, SAMPLE, J6, OUT = sys.argv[1:5]
H0, OM, CLIGHT, FAC = 70.0, 0.3, 299792.458, 1.6625e18 / 1e12          # as measure_y6.py
ZG = np.linspace(0, 5, 5001)
_e = 1 / np.sqrt(OM * (1 + ZG) ** 3 + 1 - OM)
DCG = np.r_[0, np.cumsum(0.5 * (_e[1:] + _e[:-1]) * np.diff(ZG))] * CLIGHT / H0
dc = lambda z: np.interp(z, ZG, DCG)


def sig_inv(zl, z):
    dl, ds, dls = dc(zl) / (1 + zl), dc(z) / (1 + z), (dc(z) - dc(zl)) / (1 + z)
    return np.where(z > zl, dl * dls / np.maximum(ds, 1e-9) / FAC, 0.0)


cat = Table.read(SAMPLE); j6 = np.load(J6)
edges = np.r_[j6["bin_limits"][:, 0], j6["bin_limits"][-1, 1]]
assert np.all(np.asarray(cat["ID"]) == j6["ids"])
stk = pickle.load(open(STK, "rb"))
zq = np.linspace(0.0, 4.5, 4501)
r = np.full((len(cat), len(edges) - 1), np.nan); zeff_med = np.full(len(cat), np.nan)
for c, (cid, zl) in enumerate(zip(np.asarray(cat["ID"]), np.asarray(cat["Z"], float))):
    st = stk.get(int(cid))
    if st is None:
        continue
    Sa = 1.0 / st[0].astype(float); w = st[3].astype(float); R = st[4].astype(float)
    sq = sig_inv(zl, zq); m = zq > zl
    zeff = np.interp(Sa, sq[m], zq[m], left=np.nan, right=np.nan)          # S(z) increases monotonically above z_l
    dS = np.gradient(sq, zq)
    dSz = np.interp(zeff, zq, dS)
    ok = np.isfinite(zeff)
    b = np.digitize(R, edges) - 1
    for k in range(len(edges) - 1):
        sel = ok & (b == k)
        if sel.sum() >= 2:
            r[c, k] = np.sum(w[sel] * Sa[sel] * dSz[sel]) / np.sum(w[sel] * Sa[sel] ** 2)
    zeff_med[c] = np.nanmedian(zeff)
print(f"clusters with stakes: {np.isfinite(r).any(1).sum()} of {len(cat)}; sources beyond the inversion range are dropped")
z = np.asarray(cat["Z"], float)
for lo, hi in ((0.08, 0.12), (0.12, 0.16), (0.16, 0.20), (0.20, 0.25)):
    m = (z >= lo) & (z < hi)
    print(f"  z {lo:.2f}-{hi:.2f} ({m.sum()} clusters): median r per bin {np.round(np.nanmedian(r[m], 0), 3)}, median z_eff {np.nanmedian(zeff_med[m]):.2f}")
np.savez(OUT, ids=np.asarray(cat["ID"]), r=r, z=z, zeff_median=zeff_med,
         note="DS_meas = DS_true (1 + r dz) for a common shift dz of the true source redshifts relative to DNF")
print("wrote", OUT)
