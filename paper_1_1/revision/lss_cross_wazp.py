"""Large-scale-structure cross-covariance between overlapping WaZP cluster profiles, from random-point pairs
(paper 1.1 revision, 2026-12-11).

For every pair (i, j) of real clusters whose 5.3-Mpc discs overlap (cross_cov_wazp.overlapping_pairs), K random pairs
(A, B) with the same angular separation: A uniform over the footprint in cluster i's NSIDE-8 cell (as measure_y6's
randoms), B at the pair's separation in a random direction; both must pass the clusters' coverage cut (>= 80% of a 3-Mpc
disc).  A is measured at z_i and B at z_j on the real Y6 sources with measure_y6.py's estimator (margin-b weights).
Random points carry no cluster signal, so the tangential profiles hold shape noise + lensing by large-scale structure,
and the cross profiles hold only the shape noise (a full-ring average of cross shear vanishes for E-mode lensing).  As for
the per-cluster term L(z) (lss_cov_wazp.py), per real pair
    C^LSS_ij = < t_A t_B^T > - < x_A x_B^T >,      t = sum(w S^-1 e_t) / (R_resp sum W),   x likewise with e_x,
which also removes the shape noise of sources the two discs share.  Averaged over the K placements; one placement is a
noisy but unbiased estimate, which is all the error calculation (cross_cov_impact.py --lss-pairs) needs, because its
cross-term sum is linear in C_ij.  The response division is applied downstream (cross_cov_impact.py).

Output: OUT/lss_cross.npz: i, j (cluster indices), A, B (P, K, 4, 6) per-bin sums (n, sum W, sum w S^-1 e_t,
        sum w S^-1 e_x), ok (P, K) placement found, theta [rad], K.
usage: python lss_cross_wazp.py [--meas DIR] [--out DIR] [--k 10] [--ncpu 32] [--first N]
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

import h5py
import healpy as hp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "y6")); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import measure_y6 as M  # noqa: E402
import y6_footprint  # noqa: E402
from cross_cov_wazp import overlapping_pairs, unit  # noqa: E402
from destacking.paths import OUT_Y6  # noqa: E402

G = {}


def dest(ra, dec, th, phi):
    """Point at angular distance th [rad] and bearing phi from (ra, dec) [deg]; returns degrees."""
    d1, r1 = np.radians(dec), np.radians(ra)
    d2 = np.arcsin(np.sin(d1) * np.cos(th) + np.cos(d1) * np.sin(th) * np.cos(phi))
    r2 = r1 + np.arctan2(np.sin(phi) * np.sin(th) * np.cos(d1), np.cos(th) - np.sin(d1) * np.sin(d2))
    return np.degrees(r2) % 360, np.degrees(d2)


def sums(ra, dec, k):
    r = M.one_lens(ra, dec, G["z"][k], G["T"][k], False)["noshear"]
    return np.zeros((4, 6)) if r is None else np.array(r["s6"][:4])


def task(p):
    i, j = G["pairs"][p]; th = G["theta"][p]; K = G["K"]
    rng = np.random.default_rng([20261211, int(i), int(j)])
    A = np.zeros((K, 4, 6)); B = np.zeros((K, 4, 6)); ok = np.zeros(K, bool); got = 0
    for _ in range(40):
        ra, dec = y6_footprint.randoms_in_cell(G["c8"][i], 8, 4 * K, rng)
        rb, db = dest(ra, dec, th, rng.uniform(0, 2 * np.pi, len(ra)))
        for x, y, u, v in zip(ra, dec, rb, db):
            if M.coverage(x, y, G["z"][i]) >= 0.8 and M.coverage(u, v, G["z"][j]) >= 0.8:
                A[got], B[got], ok[got] = sums(x, y, i), sums(u, v, j), True; got += 1
                if got == K:
                    return p, A, B, ok
    return p, A, B, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meas", default=os.path.join(OUT_Y6, "cov", "wazp")); ap.add_argument("--out", default=os.path.join(OUT_Y6, "cov", "cross"))
    ap.add_argument("--k", type=int, default=10); ap.add_argument("--ncpu", type=int, default=32); ap.add_argument("--first", type=int, default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    import sim_y6
    L = np.load(f"{a.meas}/lenses.npz"); c = L["type"] == 0
    ra, dec, z = L["ra"][c].astype(float), L["dec"][c].astype(float), L["z"][c].astype(float)
    pr = overlapping_pairs(ra, dec, z); pr = np.c_[pr.min(1), pr.max(1)]
    xyz = unit(ra, dec); theta = 2 * np.arcsin(np.linalg.norm(xyz[pr[:, 0]] - xyz[pr[:, 1]], axis=1) / 2)
    if a.first:
        pr, theta = pr[:a.first], theta[:a.first]
    zs_u, idx = np.unique(np.round(z, 3), return_inverse=True)
    tabs = sim_y6.inv_tables(M, zs_u, a.ncpu)
    G.update(pairs=pr, theta=theta, z=z, K=a.k, T=[tabs[k] for k in idx], c8=hp.ang2pix(8, ra, dec, lonlat=True, nest=True))
    M.G["foot"] = y6_footprint
    with h5py.File(f"{M.PROD}/sources_noshear.h5", "r") as f:
        M.G["src"] = {"noshear": {k: f[k][:] for k in ["ra", "dec", "e1", "e2", "w", "z", "zsig", "pix_start"]}}
    print(f"{len(pr)} overlapping pairs x {a.k} random placements; sources loaded [{time.time() - t0:.0f}s]", flush=True)
    P = len(pr); A = np.zeros((P, a.k, 4, 6)); B = np.zeros((P, a.k, 4, 6)); OK = np.zeros((P, a.k), bool); done = 0
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        for p, Ap, Bp, okp in pool.imap_unordered(task, range(P), chunksize=16):
            A[p], B[p], OK[p] = Ap, Bp, okp; done += 1
            if done % 2000 == 0 or done == P:
                print(f"  {done}/{P} pairs [{(time.time() - t0) / 60:.1f} min]", flush=True)
    np.savez(f"{a.out}/lss_cross.npz", i=pr[:, 0], j=pr[:, 1], A=A, B=B, ok=OK, theta=theta, K=a.k, edges=M.E6)
    print(f"DONE lss_cross_wazp: {P} pairs, placements found {OK.mean():.3f} [{(time.time() - t0) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
