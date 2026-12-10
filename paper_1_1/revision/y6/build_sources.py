"""DES Y6 source tables for cluster lensing (2026-12-04): one HDF5 per metadetect variant, sorted by HEALPix pixel.

Inputs: the notomo metadetect file (shapes, S/N, size ratio), the gold match of each variant (match_gold.py) and the
rebuilt weight grid (mdet_weights.py).  Kept: objects matched to a gold object (within 1") with FLAGS_GOLD == 0,
FLAGS_FOOTPRINT == 1, FLAGS_FOREGROUND == 0 and a finite DNF_Z with DNF_ZSIGMA > 0.
Columns: ra, dec (f8), e1, e2 (gauss_g_1/2), w (shear weight from the grid cell of the object's own S/N and size ratio),
z (DNF_Z), zsig (DNF_ZSIGMA), gold_row (to tie per-galaxy draws across variants); plus pix_start (NSIDE 64, nested):
rows of pixel p are pix_start[p]:pix_start[p+1].
The same cuts in every variant, so the response of any sample built from these tables includes the detection part of
the selection response (DNF_Z is a gold property: its own response cannot be measured).

usage: python build_sources.py [--variants noshear 1p 1m 2p 2m]
"""
import argparse
import os
import sys
import time

import h5py
import healpy as hp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mdet_weights import SRC, cell_index
from destacking.paths import Y6_PRODUCTS

PROD = Y6_PRODUCTS                      # $DES_Y6_PRODUCTS
NSIDE = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["noshear", "1p", "1m", "2p", "2m"])
    a = ap.parse_args()
    W = np.load(f"{PROD}/mdet_weight_grid.npz")["w"].ravel()
    md = h5py.File(SRC, "r")
    t0 = time.time()
    for v in a.variants:
        mt = h5py.File(f"{PROD}/mdet_gold_match_{v}.h5", "r")
        assert mt.attrs["complete"] == 1, f"match file for {v} is a partial (test) run"
        g = md[v]; N = g["ra"].shape[0]
        ok = (mt["gold_row"][:] >= 0) & (mt["flags_gold"][:] == 0) & (mt["flags_footprint"][:] == 1) & (mt["flags_foreground"][:] == 0)
        z = mt["dnf_z"][:]; zs = mt["dnf_zsigma"][:]
        ok &= np.isfinite(z) & np.isfinite(zs) & (zs > 0)
        idx = np.flatnonzero(ok)
        ra = g["ra"][:][idx]; dec = g["dec"][:][idx]
        pix = hp.ang2pix(NSIDE, ra, dec, lonlat=True, nest=True)
        o = np.argsort(pix, kind="stable"); idx, ra, dec, pix = idx[o], ra[o], dec[o], pix[o]
        start = np.r_[0, np.cumsum(np.bincount(pix, minlength=hp.nside2npix(NSIDE)))]
        cols = dict(ra=ra, dec=dec,
                    e1=g["gauss_g_1"][:][idx].astype(np.float32), e2=g["gauss_g_2"][:][idx].astype(np.float32),
                    w=W[cell_index(g["gauss_s2n"][:][idx], g["gauss_T_ratio"][:][idx])].astype(np.float32),
                    z=z[idx].astype(np.float32), zsig=zs[idx].astype(np.float32), gold_row=mt["gold_row"][:][idx])
        fn = f"{PROD}/sources_{v}.h5"
        with h5py.File(fn, "w") as f:
            for k, x in cols.items():
                f.create_dataset(k, data=x)
            f.create_dataset("pix_start", data=start)
            f.attrs.update(nside=NSIDE, nest=1, variant=v, n_input=N, n_kept=len(idx),
                           cuts="gold match <1 arcsec; FLAGS_GOLD==0; FLAGS_FOOTPRINT==1; FLAGS_FOREGROUND==0; finite DNF_Z, DNF_ZSIGMA>0")
        print(f"{v}: kept {len(idx)} of {N} ({100 * len(idx) / N:.1f}%) -> {fn} [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
