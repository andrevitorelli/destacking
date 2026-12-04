"""Covariance BETWEEN the Delta Sigma profiles of different lenses, measured from pairs of random points (2026-12-04).

The joint likelihood treats clusters as independent.  Two lenses whose apertures (R < 5.3 Mpc) overlap share source
galaxies (shape noise) and the large-scale structure behind them (lensing), so their profiles covary.  The random points
(20 per cluster, at the cluster's redshift, same estimator and weights) measure this directly:

    C_ij,bb' = < (ds_i,b - <ds_b>(z_i)) (ds_j,b' - <ds_b'>(z_j)) >   over random pairs,

binned in the aperture-overlap variable s = theta_ij / (theta_ap,i + theta_ap,j) (s < 1: the apertures overlap) and in
|z_i - z_j|; both the tangential (shape noise + lensing) and the cross component (shape noise only) are measured.  Errors:
bootstrap over parent clusters (the parent of the first member of each pair).
Impact on the real sample: the cross-covariance of every real cluster pair is read off the measured table at its (s, |dz|),
and for each radial bin the variance of the inverse-variance-weighted mean profile with the cross terms is compared with the
variance without them,
    F_b = sum_ij w_i w_j C_ij,b / sum_i w_i^2 C_ii,b,   w_i = 1 / C_ii,b,
with C_ii,b the cluster's own variance (galaxy-bootstrap shape noise + L, before boost).  F_b = 1: independence is exact.
usage: python cluster_pair_cov.py MEAS_DIR FITREADY_DIR OUT_DIR [--nboot 100]
"""
import argparse
import json
import os

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("meas"); ap.add_argument("fitready"); ap.add_argument("out"); ap.add_argument("--nboot", type=int, default=100)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
COS = FlatLambdaCDM(70, 0.3); RMAX = 5.3
S = np.load(f"{a.meas}/sums.npz"); Lz = np.load(f"{a.meas}/lenses.npz"); J = np.load(f"{a.fitready}/joint6.npz")
rnd = Lz["type"] == 1
def tot(v):
    x = S[f"s6_{v}"][~rnd].sum(axis=(0, 2)); return x[1] / x[0]
Rsp = 0.5 * ((tot("1p") - tot("1m")) + (tot("2p") - tot("2m"))) / 0.02
nsh = S["s6_noshear"]
with np.errstate(invalid="ignore", divide="ignore"):
    dst = nsh[:, 2] / (Rsp * nsh[:, 1]); dsx = nsh[:, 3] / (Rsp * nsh[:, 1])
B = dst.shape[1]


def unitvec(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


# ── random pairs ─────────────────────────────────────────────────────────────
ok = rnd & np.all(np.isfinite(dst) & np.isfinite(dsx) & (nsh[:, 0] >= 2), 1)
ir = np.flatnonzero(ok); z = Lz["z"][ir]; par = Lz["parent"][ir]
th_ap = RMAX / COS.angular_diameter_distance(z).value                            # aperture radius [rad]
zb = np.quantile(z, np.linspace(0, 1, 9)); zb[-1] += 1e-9; zi = np.digitize(z, zb) - 1
res_t = dst[ir].copy(); res_x = dsx[ir].copy()
for k in range(8):                                                                # residuals about the mean in z bins
    m = zi == k; res_t[m] -= res_t[m].mean(0); res_x[m] -= res_x[m].mean(0)
tree = cKDTree(unitvec(Lz["ra"][ir], Lz["dec"][ir]))
pairs = tree.query_pairs(2 * np.sin(th_ap.max()), output_type="ndarray")        # chord for the largest double aperture
i, j = pairs[:, 0], pairs[:, 1]
cosang = np.clip(np.sum(unitvec(Lz["ra"][ir][i], Lz["dec"][ir][i]) * unitvec(Lz["ra"][ir][j], Lz["dec"][ir][j]), 1), -1, 1)
s = np.arccos(cosang) / (th_ap[i] + th_ap[j]); dz = np.abs(z[i] - z[j])
keep = s < 1.5; i, j, s, dz = i[keep], j[keep], s[keep], dz[keep]
SB = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5])
DZB = np.array([0, 0.005, 0.02, 0.05, 0.2])
si = np.digitize(s, SB) - 1; di = np.clip(np.digitize(dz, DZB) - 1, 0, len(DZB) - 2)
print(f"randoms used: {len(ir)}; pairs with s < 1.5: {len(i)} ({np.mean(dz < 0.005):.2f} at |dz| < 0.005)", flush=True)
var_t = np.mean(res_t ** 2, 0); var_x = np.mean(res_x ** 2, 0)
prod = lambda r: (0.5 * (r[i][:, :, None] * r[j][:, None, :] + r[j][:, :, None] * r[i][:, None, :])).reshape(len(i), -1).astype(np.float32)
Pt, Px = prod(res_t), prod(res_x)                                                 # (P, B*B) symmetrised products
nS, nD = len(SB) - 1, len(DZB) - 1
cell = np.where((si >= 0) & (si < nS), si * nD + di, nS * nD)                     # pairs outside the s bins -> overflow cell


def table(P, w=None):
    w = np.ones(len(cell)) if w is None else w
    n = np.bincount(cell, w, minlength=nS * nD + 1)[:-1]
    sums = np.array([np.bincount(cell, w * P[:, e], minlength=nS * nD + 1)[:-1] for e in range(B * B)]).T   # (cells, B*B)
    with np.errstate(invalid="ignore", divide="ignore"):
        Ct = np.where(n[:, None] >= 20, sums / n[:, None], np.nan)
    return Ct.reshape(nS, nD, B, B), n.reshape(nS, nD).astype(int)


Ct, npair = table(Pt); Cx, _ = table(Px)
rng = np.random.default_rng(3); up = np.unique(par)
pid = {u: k for k, u in enumerate(up)}; pi_ = np.array([pid[p] for p in par[i]])
boot_t, boot_x = [], []
for _ in range(a.nboot):
    cnt = np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up)); w = cnt[pi_].astype(float)
    boot_t.append(table(Pt, w)[0]); boot_x.append(table(Px, w)[0])
Et, Ex = np.nanstd(boot_t, 0), np.nanstd(boot_x, 0)
norm = np.sqrt(np.outer(var_t, var_t))
print("\ncorrelation between the profiles of two lenses, same radial bin (diag), tangential [cross], by overlap s and |dz|:")
for d_ in range(nD):
    print(f" |dz| {DZB[d_]:.3f}-{DZB[d_ + 1]:.3f}")
    for a_ in range(nS):
        if npair[a_, d_] < 20:
            continue
        rt = np.diag(Ct[a_, d_]) / var_t; et = np.diag(Et[a_, d_]) / var_t; rx = np.diag(Cx[a_, d_]) / var_x
        print(f"   s {SB[a_]:.2f}-{SB[a_ + 1]:.2f} ({npair[a_, d_]:6d} pairs): r_t = {np.array2string(rt, precision=3, suppress_small=True)}"
              f" +- {np.array2string(et, precision=3)}  r_x = {np.array2string(rx, precision=3, suppress_small=True)}")

# ── impact on the real sample ────────────────────────────────────────────────
cat = Table.read(f"{a.fitready}/sample.fits")
L = json.load(open(os.path.join(os.path.dirname(a.out.rstrip("/")), "lss_cov", "lss_cov_model.json")))["params_f0"]
Rb = J["radii"]; v = np.array([np.diag(c) for c in J["cov_matrices"]])
zc = np.asarray(cat["Z"], float)
Lb = np.exp(L["lnA"]) * ((1 + zc[:, None]) / 1.18) ** L["q"] * (Rb[None, :] / 1.5) ** L["s"]
Cii = v + Lb
thc = RMAX / COS.angular_diameter_distance(zc).value
U = unitvec(np.asarray(cat["RA"], float), np.asarray(cat["DEC"], float))
Cfill = np.where(np.isfinite(Ct), Ct, 0.0)                                       # unmeasured cells: no correlation
out = {}
for sub in ("P95", "ALL"):
    m = np.ones(len(cat), bool) if sub == "ALL" else np.asarray(cat[sub], bool)
    idx = np.flatnonzero(m); tr = cKDTree(U[idx])
    pp = tr.query_pairs(2 * np.sin(thc[idx].max() * 2 * 1.5), output_type="ndarray")
    ci, cj = idx[pp[:, 0]], idx[pp[:, 1]]
    ss = np.arccos(np.clip(np.sum(U[ci] * U[cj], 1), -1, 1)) / (thc[ci] + thc[cj]); dd = np.abs(zc[ci] - zc[cj])
    k_ = ss < 1.5; ci, cj, ss, dd = ci[k_], cj[k_], ss[k_], dd[k_]
    a_i = np.digitize(ss, SB) - 1; d_i = np.clip(np.digitize(dd, DZB) - 1, 0, nD - 2 + 1)
    F = []
    for b in range(B):
        w = 1 / Cii[:, b]; good = np.isfinite(w)
        num_diag = np.nansum((w[idx] ** 2) * Cii[idx, b])
        cross = Cfill[a_i, d_i, b, b] * w[ci] * w[cj]
        F.append(float((num_diag + 2 * np.nansum(cross)) / num_diag))
    out[sub] = dict(n_clusters=int(m.sum()), n_pairs_overlapping=int((ss < 1).sum()), n_pairs_s_lt_1p5=int(len(ss)),
                    frac_pairs_dz_lt_0p005=float(np.mean(dd < 0.005)) if len(dd) else 0.0, F=F)
    print(f"\n{sub}: {m.sum()} clusters, {int((ss < 1).sum())} pairs with overlapping apertures ({np.mean(dd[ss < 1] < 0.005):.2f} at |dz| < 0.005); "
          f"variance inflation of the weighted mean profile per bin F_b = {np.round(F, 3)}")
json.dump(dict(s_edges=SB.tolist(), dz_edges=DZB.tolist(), radii=Rb.tolist(), C_t=np.nan_to_num(Ct).tolist(), C_t_err=np.nan_to_num(Et).tolist(),
               C_x=np.nan_to_num(Cx).tolist(), n_pairs=npair.tolist(), var_t=var_t.tolist(), var_x=var_x.tolist(), impact=out,
               note="C in (M_sun/pc^2)^2 before boost; r = C_bb / var_b"), open(f"{a.out}/cluster_pair_cov.json", "w"), indent=1)
print("\nwrote", f"{a.out}/cluster_pair_cov.json")
