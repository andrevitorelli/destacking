"""Consistency check of xlensing's metacal_cluster_lensing convention on DES Y6 metadetect sources (2026-12-04).

xlensing uses theta = azimuth from the source to the cluster (from North through East) + pi/2 and
e_t = -e1 cos 2theta - e2 sin 2theta, e_x = -e1 sin 2theta + e2 cos 2theta.  The Y6 data prefer (zredraw_test.py)
e_t = -e1 cos 2phi + e2 sin 2phi with phi = atan2(dDec, dRA cos dec) ("convention C").  Here both are computed for the
same sources around the clusters of zredraw_clusters.csv and compared object by object, and the stacked signal is
recomputed from the xlensing output.
usage: python check_xlensing_convention.py clusters.csv
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mdet_weights import SRC
from zredraw_test import comoving, cones, EDGES

import xlensing.data as xd


def main():
    tab = np.genfromtxt(sys.argv[1], delimiter=",", names=True)
    c = {k: np.atleast_1d(tab[k]) for k in ("cid", "ra", "dec", "z")}
    c["da"] = comoving(c["z"]) / (1 + c["z"])
    md = h5py.File(SRC, "r")["noshear"]; N = md["ra"].shape[0]; S = {k: [] for k in ("ra", "dec", "e1", "e2")}
    for s in range(0, N, 20_000_000):
        e = min(s + 20_000_000, N); ra = md["ra"][s:e]; dec = md["dec"][s:e]; m = cones(ra, dec, c, None)
        if m.any():
            S["ra"].append(ra[m]); S["dec"].append(dec[m]); S["e1"].append(md["gauss_g_1"][s:e][m]); S["e2"].append(md["gauss_g_2"][s:e][m])
    S = {k: np.concatenate(v) for k, v in S.items()}
    print(f"{len(S['ra'])} sources in {len(c['ra'])} cones")
    stack_xl = np.zeros(len(EDGES) - 1); stack_c = np.zeros(len(EDGES) - 1); cnt = np.zeros(len(EDGES) - 1)
    worst_t = worst_x = 0.0; ntot = 0
    for k in range(len(c["ra"])):
        dra = ((S["ra"] - c["ra"][k] + 180) % 360 - 180) * np.cos(np.radians(c["dec"][k])); ddec = S["dec"] - c["dec"][k]
        sel = np.flatnonzero(np.radians(np.hypot(dra, ddec)) * c["da"][k] < 4.5)     # pre-select within 4.5 Mpc (flat sky)
        n = len(sel); one, zero = np.ones(n), np.zeros(n); zs = np.full(n, c["z"][k] + 0.6)
        src = (np.radians(S["ra"][sel]), np.radians(S["dec"][sel]), zs, S["e1"][sel], S["e2"][sel], one, one, zero, zero, one)
        bg = xd.metacal_cluster_lensing((np.radians(c["ra"][k]), np.radians(c["dec"][k]), c["z"][k]), src, radius=6.0)  # keeps all
        phi = np.arctan2(ddec[sel], dra[sel])
        etC = -S["e1"][sel] * np.cos(2 * phi) + S["e2"][sel] * np.sin(2 * phi); exC = -S["e1"][sel] * np.sin(2 * phi) - S["e2"][sel] * np.cos(2 * phi)
        R = bg["Radial Distance"]; et_xl = bg["Tangential Shear"]; ex_xl = bg["Cross Shear"]
        if len(et_xl) != n:
            print(f"cluster {int(c['cid'][k])}: xlensing kept {len(et_xl)} of {n}"); continue
        sel = np.arange(n)
        dt = et_xl - etC[sel]; dx = ex_xl - exC[sel]
        worst_t = max(worst_t, np.max(np.abs(dt))); worst_x = max(worst_x, np.max(np.abs(dx))); ntot += len(sel)
        print(f"cluster {int(c['cid'][k])}: N {len(sel)}, corr(e_t xl, e_t C) {np.corrcoef(et_xl, etC[sel])[0, 1]:+.5f}, "
              f"max |diff| e_t {np.max(np.abs(dt)):.2e}, e_x corr {np.corrcoef(ex_xl, exC[sel])[0, 1]:+.5f}, max |diff| {np.max(np.abs(dx)):.2e}")
        b = np.digitize(R, EDGES) - 1
        for i in range(len(EDGES) - 1):
            m = b == i; stack_xl[i] += et_xl[m].sum(); stack_c[i] += etC[sel][m].sum(); cnt[i] += m.sum()
    print(f"\nall clusters: {ntot} objects; worst |e_t(xl) - e_t(C)| = {worst_t:.2e}, worst |e_x(xl) - e_x(C)| = {worst_x:.2e}")
    print("mean e_t per bin, xlensing:", np.round(stack_xl / np.maximum(cnt, 1), 5))
    print("mean e_t per bin, conv. C :", np.round(stack_c / np.maximum(cnt, 1), 5))


if __name__ == "__main__":
    main()
