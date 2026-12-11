"""Cross-cluster shape-noise covariance of the real WaZP profiles from shared sources (paper 1.1 revision, 2026-12-11).

The likelihood treats clusters as independent.  Clusters whose 5.3-Mpc discs overlap share source galaxies, so their
profiles have correlated shape noise.  For each overlapping pair (i, j) and radial bins (a, b), with the measurement's
own estimator (measure_y6.py: Delta Sigma_a = sum_a(w <S^-1> e_t) / sum_a W):

    Cov(DS_ia, DS_jb) = sigma_e^2 X_ab / (sum_a W_i  sum_b W_j),
    X_ab = sum over sources in bin a of i AND bin b of j of  (w <S^-1>_i)(w <S^-1>_j) cos 2(theta_i - theta_j),

theta_i the position angle of the source about lens i (e_t of one galaxy about two centres: Cov = sigma_e^2 cos 2 dtheta
for isotropic shape noise of per-component variance sigma_e^2).  The auto variance is sigma_e^2 sum_a (w <S^-1>)^2 /
(sum_a W)^2 (the measurement's sums rows 4 and 1).  <S^-1>_i uses lens i's redshift (margin-b weight table).
Flat-sky angle convention (position angles measured at each lens; frame rotation between lenses < 0.02 rad at 1 deg).

Inputs: the real measurement (OUT_Y6/cov/wazp/{lenses,sums}.npz), the Y6 source table (build_sources.py).
Output: OUT/cross_sn.npz: i, j (cluster indices in the measurement's cluster order), X (P, 6, 6), n_shared (P, 6, 6),
        sumW (Nc, 6), suma2 (Nc, 6), sigma_e2, edges.
usage: python cross_cov_wazp.py [--meas DIR] [--out DIR] [--ncpu 32] [--first N]
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

import h5py
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "y6")); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import measure_y6 as M  # noqa: E402
from destacking.paths import OUT_Y6  # noqa: E402

G = {}


def unit(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]


def overlapping_pairs(ra, dec, z):
    """(P, 2) index pairs of clusters whose RMAX discs overlap (angular separation < rad_i + rad_j)."""
    rad = M.RMAX / M.da(np.asarray(z, float)); xyz = unit(ra, dec)
    pr = cKDTree(xyz).query_pairs(2 * np.sin(rad.max()), output_type="ndarray")
    ang = 2 * np.arcsin(np.linalg.norm(xyz[pr[:, 0]] - xyz[pr[:, 1]], axis=1) / 2)
    return pr[ang < rad[pr[:, 0]] + rad[pr[:, 1]]]


def task(i):
    J = G["nb"][i]
    if len(J) == 0:
        return i, []
    S = M.G["src"]["noshear"]; ra, dec, zl = G["ra"][i], G["dec"][i], G["z"][i]
    rad = M.RMAX / M.da(zl); rows = M.query("noshear", ra, dec, rad)
    if len(rows) == 0:
        return i, []
    ra_s, dec_s = np.radians(S["ra"][rows]), np.radians(S["dec"][rows])
    p = M.xd.equatorial_to_polar(ra_s, dec_s, np.radians(ra), np.radians(dec))
    sep, th = np.asarray(p["sep"]), np.asarray(p["theta"])
    xq = np.c_[S["z"][rows], np.log(np.clip(S["zsig"][rows], np.exp(M.LSG[0]), np.exp(M.LSG[-1])))]
    inv = G["T"][i](xq); bi = np.digitize(sep * M.da(zl), M.E6) - 1
    k = (sep < rad) & (inv > 0) & (bi >= 0) & (bi < 6)
    ra_s, dec_s, th, xq, bi = ra_s[k], dec_s[k], th[k], xq[k], bi[k]
    w = S["w"][rows][k].astype(float); ai = w * inv[k]
    out = []
    for j in J:
        zj = G["z"][j]; radj = M.RMAX / M.da(zj)
        q = M.xd.equatorial_to_polar(ra_s, dec_s, np.radians(G["ra"][j]), np.radians(G["dec"][j]))
        sj, tj = np.asarray(q["sep"]), np.asarray(q["theta"])
        bj = np.digitize(sj * M.da(zj), M.E6) - 1
        m = np.flatnonzero((sj < radj) & (bj >= 0) & (bj < 6))
        if len(m) == 0:
            continue
        ivj = G["T"][j](xq[m]); m = m[ivj > 0]; ivj = ivj[ivj > 0]
        if len(m) == 0:
            continue
        X = np.zeros((6, 6)); n = np.zeros((6, 6), np.int64)
        np.add.at(X, (bi[m], bj[m]), ai[m] * w[m] * ivj * np.cos(2 * (th[m] - tj[m])))
        np.add.at(n, (bi[m], bj[m]), 1)
        out.append((j, X, n))
    return i, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meas", default=os.path.join(OUT_Y6, "cov", "wazp")); ap.add_argument("--out", default=os.path.join(OUT_Y6, "cov", "cross"))
    ap.add_argument("--ncpu", type=int, default=32); ap.add_argument("--first", type=int, default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    import sim_y6
    L = np.load(f"{a.meas}/lenses.npz"); S6 = np.load(f"{a.meas}/sums.npz")["s6_noshear"]; c = L["type"] == 0
    ra, dec, z = L["ra"][c].astype(float), L["dec"][c].astype(float), L["z"][c].astype(float)
    sumW, suma2 = S6[c][:, 1], S6[c][:, 4]
    Nc = len(z); pr = overlapping_pairs(ra, dec, z)
    nb = [[] for _ in range(Nc)]
    for i, j in pr:
        nb[min(i, j)].append(max(i, j))
    todo = np.argsort([-len(x) for x in nb])
    if a.first:
        todo = todo[:a.first]
    print(f"{Nc} clusters, {len(pr)} overlapping pairs (discs of 5.3 Mpc) [{time.time() - t0:.0f}s]", flush=True)
    zs_u, idx = np.unique(np.round(z, 3), return_inverse=True)
    tabs = sim_y6.inv_tables(M, zs_u, a.ncpu)
    G.update(ra=ra, dec=dec, z=z, nb=nb, T=[tabs[k][0] for k in idx])
    with h5py.File(f"{M.PROD}/sources_noshear.h5", "r") as f:
        M.G["src"] = {"noshear": {k: f[k][:] for k in ["ra", "dec", "w", "z", "zsig", "pix_start", "e1", "e2"]}}
    src = M.G["src"]["noshear"]
    ii = np.sort(np.random.default_rng(2).choice(len(src["w"]), 4000000, replace=False))     # as sim_y6 / the fits
    ww = src["w"][ii].astype(float); s2 = float((ww ** 2 * (src["e1"][ii].astype(float) ** 2 + src["e2"][ii].astype(float) ** 2) / 2).sum() / (ww ** 2).sum())
    del src["e1"], src["e2"]
    print(f"sources loaded, sigma_e^2 {s2:.4f} [{time.time() - t0:.0f}s]", flush=True)
    I, Jl, Xl, Nl = [], [], [], []; done = 0
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        for i, res in pool.imap_unordered(task, todo, chunksize=8):
            for j, X, n in res:
                I.append(i); Jl.append(j); Xl.append(X); Nl.append(n)
            done += 1
            if done % 1000 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} clusters, {len(I)} pairs with shared sources [{(time.time() - t0) / 60:.1f} min]", flush=True)
    np.savez(f"{a.out}/cross_sn.npz", i=np.array(I), j=np.array(Jl), X=np.array(Xl).reshape(-1, 6, 6), n_shared=np.array(Nl).reshape(-1, 6, 6),
             sumW=sumW, suma2=suma2, sigma_e2=s2, edges=M.E6, z=z, ra=ra, dec=dec)
    print(f"DONE cross_cov_wazp: {len(I)} pairs [{(time.time() - t0) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
