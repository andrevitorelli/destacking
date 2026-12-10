"""DES Y6 metadetect: selection, per-cell shear weights and global response from the notomo file (2026-12-04).

Recipe of Yamamoto et al. (arXiv:2501.05665, Sec. 4.1, 4.4, 4.5; the paper's reference list):
  * selection (applied identically to noshear, 1p, 1m, 2p, 2m): mdet_flags == 0, gauss_s2n > 10, gauss_T_ratio > 0.5,
    gauss_T < 20, g,r < 26.5, i < 24.7, z < 25.6 (mag = 30 - 2.5 log10 flux, pgauss fluxes), |g-r|, |r-i|, |i-z| < 5,
    mfrac < 0.1, junk cuts (kept: pgauss_T < 1.6 - 3.1 pgauss_T_err and (T gauss_T_err < 1 or T/gauss_T_err > 10));
    the KP notomo file already satisfies all of them (every cut passes 100% in a test on 8M rows per variant);
  * grid: 20 log bins in gauss_s2n (10-1000) x 20 log bins in gauss_T_ratio (0.5-5), out-of-range objects in the end bins;
  * per-cell response R = 0.5 (R11 + R22), R_ii = (<e_i>(+) - <e_i>(-)) / 0.02, from the sheared catalogues (cell of each
    object from its own measured s2n and T_ratio, so the selection response is included), grid smoothed with a Gaussian
    (sigma = 2 cells);
  * per-cell variance sigma_e^2 = 0.5 [ <e1^2> + <e2^2> ] from the noshear catalogue;  w(cell) = R(cell)^2 / sigma_e^2(cell);
  * global response = weighted means with these weights (check: paper <R> = 0.817 for the full catalogue).
The file has no `w` column (that is in the tomographic file), so w is rebuilt here.

usage: python mdet_weights.py [--nmax N] [--out FILE]      (nmax: only the first N rows of each variant, for tests)
"""
import argparse
import os
import time

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter
from destacking.paths import Y6_PRODUCTS, Y6_RELEASE

SRC = os.path.join(Y6_RELEASE, "metadetect_notomo2024-11-07.hdf5")   # DES Y6 release ($DES_Y6_RELEASE)
VARIANTS = ["noshear", "1p", "1m", "2p", "2m"]
NB = 20
SN_EDGES = np.logspace(1, 3, NB + 1)
TR_EDGES = np.logspace(np.log10(0.5), np.log10(5.0), NB + 1)
COLS = ["gauss_g_1", "gauss_g_2", "gauss_s2n", "gauss_T_ratio", "gauss_T_err", "psfrec_T", "pgauss_T", "pgauss_T_err",
        "mdet_flags", "mfrac"] + [f"pgauss_band_flux_{b}" for b in "griz"]
MAGLIM = dict(g=26.5, r=26.5, i=24.7, z=25.6)


def select(d):
    """Boolean selection mask for a chunk of columns (dict of arrays); returns mask and per-cut pass counts."""
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = {b: 30.0 - 2.5 * np.log10(d[f"pgauss_band_flux_{b}"]) for b in "griz"}
        T = d["gauss_T_ratio"] * d["psfrec_T"]
        cuts = {
            "mdet_flags==0": d["mdet_flags"] == 0,
            "s2n>10": d["gauss_s2n"] > 10,
            "T_ratio>0.5": d["gauss_T_ratio"] > 0.5,
            "T<20": T < 20,
            "mag g,r,i,z": (mag["g"] < MAGLIM["g"]) & (mag["r"] < MAGLIM["r"]) & (mag["i"] < MAGLIM["i"]) & (mag["z"] < MAGLIM["z"]),
            "colours<5": (np.abs(mag["g"] - mag["r"]) < 5) & (np.abs(mag["r"] - mag["i"]) < 5) & (np.abs(mag["i"] - mag["z"]) < 5),
            "mfrac<0.1": d["mfrac"] < 0.1,
            "junk": (d["pgauss_T"] < 1.6 - 3.1 * d["pgauss_T_err"])         # keep-conditions (checked: the KP file already satisfies them)
                    & ((T * d["gauss_T_err"] < 1) | (T / d["gauss_T_err"] > 10)),
        }
    m = np.ones(len(T), bool)
    for v in cuts.values():
        m &= v
    return m, {k: int(v.sum()) for k, v in cuts.items()}


def cell_index(s2n, tr):
    i = np.clip(np.digitize(s2n, SN_EDGES) - 1, 0, NB - 1)
    j = np.clip(np.digitize(tr, TR_EDGES) - 1, 0, NB - 1)
    return i * NB + j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nmax", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(Y6_PRODUCTS, "mdet_weight_grid.npz"))
    ap.add_argument("--chunk", type=int, default=8_000_000)
    a = ap.parse_args()
    f = h5py.File(SRC, "r")
    acc = {}
    t0 = time.time()
    for v in VARIANTS:
        g = f[v]; N = len(g["ra"]) if a.nmax is None else min(a.nmax, len(g["ra"]))
        S = np.zeros((5, NB * NB))      # N, sum e1, sum e2, sum e1^2, sum e2^2 per cell
        npass = 0; cutcount = {}
        for s in range(0, N, a.chunk):
            e = min(s + a.chunk, N)
            d = {c: g[c][s:e] for c in COLS}
            m, cc = select(d)
            for k, x in cc.items():
                cutcount[k] = cutcount.get(k, 0) + x
            npass += int(m.sum())
            ci = cell_index(d["gauss_s2n"][m], d["gauss_T_ratio"][m]); e1 = d["gauss_g_1"][m]; e2 = d["gauss_g_2"][m]
            S[0] += np.bincount(ci, minlength=NB * NB); S[1] += np.bincount(ci, e1, NB * NB); S[2] += np.bincount(ci, e2, NB * NB)
            S[3] += np.bincount(ci, e1 ** 2, NB * NB); S[4] += np.bincount(ci, e2 ** 2, NB * NB)
        acc[v] = S
        print(f"{v}: {N} rows, {npass} pass ({100 * npass / N:.1f}%); individual cuts: "
              + ", ".join(f"{k} {100 * x / N:.1f}%" for k, x in cutcount.items()) + f"  [{time.time() - t0:.0f}s]", flush=True)

    Sn = acc["noshear"]; n = np.maximum(Sn[0], 1)
    var_e = 0.5 * (Sn[3] / n + Sn[4] / n)                       # sigma_e^2 per cell, noshear
    def mean(v, k):
        return acc[v][k] / np.maximum(acc[v][0], 1)
    R11 = (mean("1p", 1) - mean("1m", 1)) / 0.02
    R22 = (mean("2p", 2) - mean("2m", 2)) / 0.02
    ok = (acc["1p"][0] > 50) & (acc["1m"][0] > 50) & (acc["2p"][0] > 50) & (acc["2m"][0] > 50) & (Sn[0] > 50)
    R = np.where(ok, 0.5 * (R11 + R22), np.nan).reshape(NB, NB)
    # smooth with a Gaussian (sigma = 2 cells), treating empty cells as missing (normalised convolution)
    good = np.isfinite(R).astype(float); Rs = gaussian_filter(np.nan_to_num(R) * good, 2.0, mode="nearest") / np.maximum(gaussian_filter(good, 2.0, mode="nearest"), 1e-9)
    Rs = np.where(np.isfinite(R), Rs, np.nan)
    w = (Rs ** 2 / var_e.reshape(NB, NB)).ravel()
    w = np.where(ok, w, 0.0)
    # global weighted response (weights constant in each cell: weighted means from the per-cell sums)
    def wmean(v, k):
        return np.sum(w * acc[v][k]) / np.sum(w * acc[v][0])
    Rg1 = (wmean("1p", 1) - wmean("1m", 1)) / 0.02; Rg2 = (wmean("2p", 2) - wmean("2m", 2)) / 0.02
    Ru1 = (np.sum(acc["1p"][1]) / np.sum(acc["1p"][0]) - np.sum(acc["1m"][1]) / np.sum(acc["1m"][0])) / 0.02
    Ru2 = (np.sum(acc["2p"][2]) / np.sum(acc["2p"][0]) - np.sum(acc["2m"][2]) / np.sum(acc["2m"][0])) / 0.02
    print(f"global response: weighted R11 {Rg1:.4f}, R22 {Rg2:.4f}, mean {0.5 * (Rg1 + Rg2):.4f} | unweighted mean {0.5 * (Ru1 + Ru2):.4f} (paper: 0.817)")
    print(f"sigma_e (weighted): {np.sqrt(np.sum(w * 0 + var_e * Sn[0] * (w > 0)) / np.sum(Sn[0] * (w > 0))):.3f} ; cells used {int(ok.sum())} of {NB * NB}")
    if a.out:
        import os
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        np.savez(a.out, sn_edges=SN_EDGES, tr_edges=TR_EDGES, w=w.reshape(NB, NB), R=R, R_smooth=Rs, var_e=var_e.reshape(NB, NB),
                 sums=np.array([acc[v] for v in VARIANTS]), variants=np.array(VARIANTS), nmax=-1 if a.nmax is None else a.nmax,
                 R_global_weighted=0.5 * (Rg1 + Rg2), R_global_unweighted=0.5 * (Ru1 + Ru2))
        print("saved", a.out)


if __name__ == "__main__":
    main()
