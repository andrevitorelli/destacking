"""Large-scale-structure covariance of individual Delta Sigma profiles, measured empirically from the random points (2026-12-04).

Each random point (20 per cluster, at the cluster's redshift, same source selection and weights W = w <Sigma_crit^-1>^2)
has profiles ds_t = sum(w Sinv e_t) / (R sum W) and ds_x (cross component) on the 6-bin joint-fit grid.  Both carry the same
shape noise; only the tangential one carries the lensing by large-scale structure (the cross component has no E-mode signal).
So, in redshift bins,
    L(z) = Cov[ds_t](z) - Cov[ds_x](z)
with no assumed ellipticity dispersion.  Errors: bootstrap over parent clusters (the 20 randoms of a cluster share its
NSIDE-8 cell and can share sources).  Compared with the clusters' own shape noise N_c (galaxy bootstrap, diagonal) at the
same redshifts.  R: one response from all clusters (all bins); the randoms have no sheared-variant sums.
usage: python lss_cov_randoms.py MEAS_DIR FITREADY_DIR OUT_DIR [--nz 4] [--nboot 200]
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("meas"); ap.add_argument("fitready"); ap.add_argument("out")
ap.add_argument("--nz", type=int, default=4); ap.add_argument("--nboot", type=int, default=200)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

S = np.load(f"{a.meas}/sums.npz"); Lz = np.load(f"{a.meas}/lenses.npz")
J = np.load(f"{a.fitready}/joint6.npz")
rnd = Lz["type"] == 1
nsh = S["s6_noshear"][rnd]                                  # (Nr, 5, 6): n, sum W, sum w Sinv e_t, sum w Sinv e_x, sum (w Sinv)^2
def tot(v):                                                 # randoms have no sheared-variant sums: response from the clusters
    x = S[f"s6_{v}"][~rnd].sum(axis=(0, 2)); return x[1] / x[0]
R = 0.5 * ((tot("1p") - tot("1m")) + (tot("2p") - tot("2m"))) / 0.02
with np.errstate(invalid="ignore", divide="ignore"):
    dst = nsh[:, 2] / (R * nsh[:, 1]); dsx = nsh[:, 3] / (R * nsh[:, 1])
ok = np.all(np.isfinite(dst) & np.isfinite(dsx) & (nsh[:, 0] >= 2), 1)
z = Lz["z"][rnd]; par = Lz["parent"][rnd]
print(f"randoms: {rnd.sum()}, with all 6 bins measured: {ok.sum()}; response R = {R:.4f}")

# clusters' own shape noise (galaxy bootstrap, before boost), matched by redshift
cid = np.asarray(Lz["id"])[~rnd]; zc_of = dict(zip(cid, Lz["z"][~rnd]))
zc = np.array([zc_of[i] for i in J["ids"]]); Nc = np.array([np.diag(c) for c in J["cov_matrices"]])

edges = np.quantile(z[ok], np.linspace(0, 1, a.nz + 1)); edges[-1] += 1e-9
rng = np.random.default_rng(1)
res = []
for i in range(a.nz):
    m = ok & (z >= edges[i]) & (z < edges[i + 1])
    t, x, p = dst[m], dsx[m], par[m]
    L = np.cov(t.T) - np.cov(x.T)
    up = np.unique(p); idx = {u: np.flatnonzero(p == u) for u in up}
    Lb = []
    for _ in range(a.nboot):
        pick = np.concatenate([idx[u] for u in rng.choice(up, len(up))])
        Lb.append(np.cov(t[pick].T) - np.cov(x[pick].T))
    Lb = np.array(Lb)
    mc = (zc >= edges[i]) & (zc < edges[i + 1])
    r = dict(z_lo=float(edges[i]), z_hi=float(edges[i + 1]), z_med=float(np.median(z[m])), n_rand=int(m.sum()), n_parent=int(len(up)),
             L=L.tolist(), L_err=Lb.std(0).tolist(), mean_t=t.mean(0).tolist(), mean_t_err=(t.std(0) / np.sqrt(len(up))).tolist(),
             var_x=np.diag(np.cov(x.T)).tolist(), n_clusters=int(mc.sum()), Nc_median=np.nanmedian(Nc[mc], 0).tolist())
    res.append(r)
    d = np.diag(L); e = np.sqrt(np.diag(Lb.std(0) ** 2))
    print(f"\nz {edges[i]:.3f}-{edges[i+1]:.3f}: {m.sum()} randoms ({len(up)} parents), {mc.sum()} clusters")
    print("  bin   L_bb (+-err)        Var_x(rand)   median N_c   L_bb/N_c   mean ds_t (+-err)")
    for b in range(6):
        print(f"  {b}  {d[b]:9.3g} ({e[b]:8.2g})  {r['var_x'][b]:10.3g}  {r['Nc_median'][b]:10.3g}  {d[b] / r['Nc_median'][b]:8.3f}"
              f"   {r['mean_t'][b]:+8.3g} ({r['mean_t_err'][b]:.2g})")
    k = d > 2 * e                                            # correlations only among bins where L is detected
    if k.sum() > 1:
        sd = np.sqrt(d[k]); print(f"  correlation of L in bins {np.flatnonzero(k).tolist()} (L > 2 sigma):\n"
                                   + np.array2string(L[np.ix_(k, k)] / np.outer(sd, sd), precision=2, suppress_small=True))
json.dump(dict(R=float(R), radii=J["radii"].tolist(), bin_limits=J["bin_limits"].tolist(), zbins=res), open(f"{a.out}/lss_cov_randoms.json", "w"), indent=1)
print("\nwrote", f"{a.out}/lss_cov_randoms.json")
