"""Does redrawing the source redshifts (DNF_Z, DNF_ZSIGMA) change the stacked cluster lensing signal? (2026-12-04)

For a handful of clusters: take the metadetect noshear sources in a cone, match them to gold by position (1 arcsec; gold flags
FLAGS_GOLD == 0, FLAGS_FOOTPRINT == 1, FLAGS_FOREGROUND == 0), keep sources with DNF_Z > 1.1 z_l + 0.2 (the Y3 cut), and measure
the stacked Delta Sigma in 6 radial bins with weights w (rebuilt grid) and the global response.  Then redraw z' = DNF_Z +
scale * DNF_ZSIGMA * N(0,1) for every source independently (selection and Sigma_crit follow the draw), n_draw times, and compare
the scatter and mean shift of the stacked signal over the draws with the shape-noise error.
No additive-bias, boost-factor or random-point corrections: only the variation matters here.

usage: python zredraw_test.py clusters.csv [--ndraw 40]
"""
import argparse
import os
import sys
import time

import h5py
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mdet_weights import SRC, cell_index

GOLD = "/scratch/andrezvitorelli/github/DESY6/gold_2024-11-07.hdf5"
GRID = "/scratch/andrezvitorelli/data/des_y6_products/mdet_weight_grid.npz"
RMAX = 5.3                                   # Mpc, cone radius
EDGES = 10 ** (-0.6 - 0.12 + 0.24 * np.arange(7))     # 6 radial bins (Mpc), as the joint fit
H0, OM = 70.0, 0.3
CLIGHT = 299792.458
SIGCRIT_FAC = 1.6625e18 / 1e12               # c^2 / (4 pi G) [Msun/Mpc] -> Msun/pc^2 per (Mpc/Mpc/Mpc) of D_s/(D_l D_ls) -> Msun/Mpc^2 /1e12


def comoving(z):
    zz = np.linspace(0, 4, 4001)
    e = 1 / np.sqrt(OM * (1 + zz) ** 3 + (1 - OM))
    dc = np.r_[0, np.cumsum(0.5 * (e[1:] + e[:-1]) * np.diff(zz))] * CLIGHT / H0
    return np.interp(z, zz, dc)


def sigcrit(zl, zs):
    dl, ds = comoving(zl) / (1 + zl), comoving(zs) / (1 + zs)
    dls = (comoving(zs) - comoving(zl)) / (1 + zs)
    return SIGCRIT_FAC * ds / (dl * dls)           # Msun / pc^2


def cones(ra, dec, c, chunk_cols):
    """boolean mask of rows inside any cluster cone (box prefilter, generous)."""
    m = np.zeros(len(ra), bool)
    for k in range(len(c["ra"])):
        th = np.degrees(RMAX / c["da"][k]) * 1.02
        dra = (ra - c["ra"][k] + 180) % 360 - 180
        m |= (np.abs(dec - c["dec"][k]) < th) & (np.abs(dra) * np.cos(np.radians(c["dec"][k])) < th)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clusters"); ap.add_argument("--ndraw", type=int, default=40)
    a = ap.parse_args()
    t0 = time.time()
    tab = np.genfromtxt(a.clusters, delimiter=",", names=True)
    c = {k: np.atleast_1d(tab[k]) for k in ("cid", "ra", "dec", "z")}
    c["da"] = comoving(c["z"]) / (1 + c["z"])
    W = np.load(GRID)["w"].ravel()

    # --- metadetect noshear sources in the cones
    md = h5py.File(SRC, "r")["noshear"]; N = md["ra"].shape[0]; S = {k: [] for k in ("ra", "dec", "e1", "e2", "s2n", "tr")}
    for s in range(0, N, 20_000_000):
        e = min(s + 20_000_000, N); ra = md["ra"][s:e]; dec = md["dec"][s:e]; m = cones(ra, dec, c, None)
        if m.any():
            S["ra"].append(ra[m]); S["dec"].append(dec[m]); S["e1"].append(md["gauss_g_1"][s:e][m]); S["e2"].append(md["gauss_g_2"][s:e][m])
            S["s2n"].append(md["gauss_s2n"][s:e][m]); S["tr"].append(md["gauss_T_ratio"][s:e][m])
    S = {k: np.concatenate(v) for k, v in S.items()}
    print(f"metadetect: {len(S['ra'])} sources in {len(c['ra'])} cones [{time.time() - t0:.0f}s]", flush=True)

    # --- gold objects in the cones
    gd = h5py.File(GOLD, "r")["gold"]; N = gd["RA"].shape[0]; Gd = {k: [] for k in ("ra", "dec", "z", "zs")}
    for s in range(0, N, 50_000_000):
        e = min(s + 50_000_000, N); ra = gd["RA"][s:e]; dec = gd["DEC"][s:e]; m = cones(ra, dec, c, None)
        if m.any():
            ok = m & (gd["FLAGS_GOLD"][s:e] == 0) & (gd["FLAGS_FOOTPRINT"][s:e] == 1) & (gd["FLAGS_FOREGROUND"][s:e] == 0)
            Gd["ra"].append(ra[ok]); Gd["dec"].append(dec[ok]); Gd["z"].append(gd["DNF_Z"][s:e][ok]); Gd["zs"].append(gd["DNF_ZSIGMA"][s:e][ok])
    Gd = {k: np.concatenate(v) for k, v in Gd.items()}
    print(f"gold: {len(Gd['ra'])} clean objects in the cones [{time.time() - t0:.0f}s]", flush=True)
    vec = lambda r, d: np.c_[np.cos(np.radians(d)) * np.cos(np.radians(r)), np.cos(np.radians(d)) * np.sin(np.radians(r)), np.sin(np.radians(d))]
    dist, j = cKDTree(vec(Gd["ra"], Gd["dec"])).query(vec(S["ra"], S["dec"]))
    ok = np.degrees(2 * np.arcsin(dist / 2)) * 3600 < 1.0
    print(f"matched within 1 arcsec to a clean gold object: {100 * ok.mean():.1f}%", flush=True)
    for k in S:
        S[k] = S[k][ok]
    zs, zsig = Gd["z"][j[ok]], Gd["zs"][j[ok]]
    w = W[cell_index(S["s2n"], S["tr"])]; Rglob = 0.8274; sige = 0.239

    # --- per-cluster geometry
    rng = np.random.default_rng(1)
    nb = len(EDGES) - 1
    geo = []
    for k in range(len(c["ra"])):
        dra = ((S["ra"] - c["ra"][k] + 180) % 360 - 180) * np.cos(np.radians(c["dec"][k])); ddec = S["dec"] - c["dec"][k]
        th = np.radians(np.hypot(dra, ddec)); R = th * c["da"][k]; phi = np.arctan2(ddec, dra)
        etA = -(S["e1"] * np.cos(2 * phi) + S["e2"] * np.sin(2 * phi))          # (e1, e2) in the (East, North) frame
        etB = -(-S["e1"] * np.cos(2 * phi) + S["e2"] * np.sin(2 * phi))         # e1 sign flipped only (kept as a null test)
        etC = -S["e1"] * np.cos(2 * phi) + S["e2"] * np.sin(2 * phi)            # RA increasing to the LEFT (x = -dRA cos dec): phi -> pi - phi
        exA = S["e1"] * np.sin(2 * phi) - S["e2"] * np.cos(2 * phi)
        exB = -S["e1"] * np.sin(2 * phi) - S["e2"] * np.cos(2 * phi)
        exC = -S["e1"] * np.sin(2 * phi) - S["e2"] * np.cos(2 * phi)
        geo.append([R, {"A": etA, "B": etB, "C": etC, "xA": exA, "xB": exB, "xC": exC}, (R > EDGES[0]) & (R < EDGES[-1])])
    CONV = ["A"]

    def stack(zdraw):
        num = np.zeros(nb); den = np.zeros(nb); var = np.zeros(nb); nsrc = np.zeros(nb)
        sel_all = []
        for k, (R, ets, inR) in enumerate(geo):
            et = ets[CONV[0]]
            sel = inR & (zdraw > 1.1 * c["z"][k] + 0.2)
            sc = sigcrit(c["z"][k], np.where(sel, zdraw, c["z"][k] + 1.0))
            b = np.digitize(R, EDGES) - 1
            for i in range(nb):
                m = sel & (b == i)
                num[i] += np.sum(w[m] * et[m] / sc[m]); den[i] += np.sum(w[m] / sc[m] ** 2)
                var[i] += np.sum((w[m] / sc[m]) ** 2) * sige ** 2; nsrc[i] += m.sum()
            sel_all.append(sel)
        ds = num / Rglob / den; err = np.sqrt(var) / Rglob / den
        return ds, err, nsrc, sel_all

    print("\nshear convention check (z = DNF_Z, cut z_s > 1.1 z_l + 0.2): stacked DeltaSigma for each convention and the cross components")
    best, bestsn = "A", -1e9
    for cv in ("A", "B", "C", "xA", "xC"):
        CONV[0] = cv; d_, e_, n_, _ = stack(zs)
        print(f"  convention {cv:2s}: DeltaSigma {np.round(d_, 1)}  | S/N per bin {np.round(d_ / e_, 1)}  | total S/N {np.sum(d_ / e_) / np.sqrt(nb):+.1f}")
        if cv in ("A", "C") and np.sum(d_ / e_) > bestsn:
            best, bestsn = cv, np.sum(d_ / e_)
    CONV[0] = best
    print(f"using convention {best} for the redraw test (A: East-North frame, C: RA to the left; the one with the larger positive signal)")
    ds0, err0, n0, sel0 = stack(zs)
    print("\nbaseline stack (z = DNF_Z, cut z_s > 1.1 z_l + 0.2):")
    print("R_edges [Mpc]  :", np.round(EDGES, 2)); print("N sources      :", n0.astype(int))
    print("DeltaSigma     :", np.round(ds0, 2), "Msun/pc^2"); print("shape-noise err:", np.round(err0, 2))
    for scale in (1.0, 2.0):
        D = []; changed = []
        for _ in range(a.ndraw):
            zd = np.abs(zs + scale * zsig * rng.standard_normal(len(zs)))
            d, _, _, sel = stack(zd); D.append(d)
            changed.append(np.mean([np.mean(s != s0) for s, s0 in zip(sel, sel0)]))
        D = np.array(D)
        print(f"\nredraws with {scale:g} x DNF_ZSIGMA ({a.ndraw} draws; fraction of sources changing selection status {100 * np.mean(changed):.1f}%):")
        print("mean shift  (draws - baseline) :", np.round(D.mean(0) - ds0, 2))
        print("std over draws                 :", np.round(D.std(0), 3))
        print("std / shape-noise err          :", np.round(D.std(0) / err0, 3))
        print("shift / shape-noise err        :", np.round((D.mean(0) - ds0) / err0, 3))
    print(f"\nmedian DNF_ZSIGMA of the selected sources (first cluster): {np.median(zsig[sel0[0]]):.3f}; median z_s {np.median(zs[sel0[0]]):.2f}")
    print(f"done [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
