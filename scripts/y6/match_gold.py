"""Match every object of the DES Y6 metadetect notomo file (all five shear variants) to the Y6 gold catalogue by position
(2026-12-04).  There is no common object ID between metadetect (own detection on cell coadds) and gold; the nearest gold
object within 1 arcsec is taken (99% of the objects match within 1" in a test on one tile).

Output, one HDF5 file per variant, in the row order of the notomo variant (this is the "index" between the two catalogues):
  gold_row (int64, -1 = no match within MAXSEP), sep_arcsec, sep2_arcsec (distance to the second-nearest gold object, to
  flag ambiguous matches), coadd_object_id, dnf_z, dnf_zsigma, flags_gold, flags_footprint, flags_foreground, ext_mash.
DNF_Z comes from the gold photometry of the unsheared images, so it is the same galaxy property in all five variants; the
sheared catalogues therefore capture the detection part of the selection response, not the response of the redshift itself.

Method: gold sorted by HEALPix pixel (nested, NSIDE 64, ~0.9 deg); for each pixel a KD-tree of the gold objects of the pixel
and its 8 neighbours is queried with the metadetect objects of the pixel; pixels are processed in parallel (fork).

usage: python match_gold.py [--variants noshear 1p ...] [--pixels N (test: first N pixels)] [--ncpu 16] [--tag test]
"""
import argparse
import multiprocessing as mp
import os
import time

import h5py
import healpy as hp
import numpy as np
from scipy.spatial import cKDTree

MD = "/scratch/andrezvitorelli/github/DESY6/metadetect_notomo2024-11-07.hdf5"
GOLD = "/scratch/andrezvitorelli/github/DESY6/gold_2024-11-07.hdf5"
OUT = "/scratch/andrezvitorelli/data/des_y6_products"
NSIDE = 64
MAXSEP = 1.0                                  # arcsec
CHORD = 2 * np.sin(np.radians(MAXSEP / 3600) / 2)
G = {}                                        # globals shared with the forked workers


def vec(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]


def read_chunked(ds, dtype=None, step=50_000_000):
    out = np.empty(ds.shape[0], dtype or ds.dtype)
    for s in range(0, ds.shape[0], step):
        out[s:s + step] = ds[s:s + step]
    return out


def work(p):
    """Match the metadetect objects of pixel p; returns (indices, gold rows, sep, sep2)."""
    s, e = G["md_start"][p], G["md_start"][p + 1]
    idx = G["md_order"][s:e]
    if len(idx) == 0:
        return idx, np.empty(0, np.int64), np.empty(0, np.float32), np.empty(0, np.float32)
    nb = [p] + [q for q in hp.get_all_neighbours(NSIDE, p, nest=True) if q >= 0]
    rows = np.concatenate([G["gold_order"][G["gold_start"][q]:G["gold_start"][q + 1]] for q in nb])
    tree = cKDTree(vec(G["gra"][rows], G["gdec"][rows]))
    dist, j = tree.query(vec(G["mra"][idx], G["mdec"][idx]), k=2)
    grow = np.where(dist[:, 0] <= CHORD, rows[np.minimum(j[:, 0], len(rows) - 1)], -1)
    arc = lambda x: np.degrees(2 * np.arcsin(np.minimum(x, 2) / 2)) * 3600
    return idx, grow.astype(np.int64), arc(dist[:, 0]).astype(np.float32), arc(dist[:, 1]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["noshear", "1p", "1m", "2p", "2m"])
    ap.add_argument("--pixels", type=int, default=None)
    ap.add_argument("--ncpu", type=int, default=16)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time(); npix = hp.nside2npix(NSIDE)
    gold = h5py.File(GOLD, "r")["gold"]
    G["gra"] = read_chunked(gold["RA"]); G["gdec"] = read_chunked(gold["DEC"])
    gpix = hp.ang2pix(NSIDE, G["gra"], G["gdec"], lonlat=True, nest=True)
    G["gold_order"] = np.argsort(gpix, kind="stable")
    G["gold_start"] = np.r_[0, np.cumsum(np.bincount(gpix, minlength=npix))]
    del gpix
    print(f"gold: {len(G['gra'])} objects loaded and sorted by pixel [{time.time() - t0:.0f}s]", flush=True)
    cols = {"coadd_object_id": ("COADD_OBJECT_ID", np.int64), "dnf_z": ("DNF_Z", np.float32), "dnf_zsigma": ("DNF_ZSIGMA", np.float32),
            "flags_gold": ("FLAGS_GOLD", np.int16), "flags_footprint": ("FLAGS_FOOTPRINT", np.int8),
            "flags_foreground": ("FLAGS_FOREGROUND", np.int8), "ext_mash": ("EXT_MASH", np.int8)}
    gcols = {k: read_chunked(gold[c], dt) for k, (c, dt) in cols.items()}
    print(f"gold columns loaded [{time.time() - t0:.0f}s]", flush=True)
    md = h5py.File(MD, "r")
    os.makedirs(OUT, exist_ok=True)
    for v in a.variants:
        t1 = time.time()
        G["mra"] = read_chunked(md[v]["ra"]); G["mdec"] = read_chunked(md[v]["dec"]); N = len(G["mra"])
        mpix = hp.ang2pix(NSIDE, G["mra"], G["mdec"], lonlat=True, nest=True)
        G["md_order"] = np.argsort(mpix, kind="stable"); G["md_start"] = np.r_[0, np.cumsum(np.bincount(mpix, minlength=npix))]
        pixels = np.flatnonzero(np.diff(G["md_start"]) > 0)
        if a.pixels:
            pixels = pixels[:a.pixels]
        grow = np.full(N, -1, np.int64); sep = np.full(N, np.nan, np.float32); sep2 = np.full(N, np.nan, np.float32)
        with mp.get_context("fork").Pool(a.ncpu) as pool:
            for idx, gr, s1, s2 in pool.imap_unordered(work, pixels, chunksize=4):
                grow[idx] = gr; sep[idx] = s1; sep2[idx] = s2
        done = np.isfinite(sep)
        ok = grow >= 0
        print(f"{v}: {N} objects, {done.sum()} processed, {ok.sum()} matched ({100 * ok.sum() / max(done.sum(), 1):.2f}% of processed); "
              f"sep median {np.nanmedian(sep):.3f}\" 99% {np.nanpercentile(sep[done], 99):.3f}\"; ambiguous (2nd neighbour < 1\") "
              f"{100 * np.mean(sep2[ok] < 1.0):.2f}% [{time.time() - t1:.0f}s]", flush=True)
        fn = f"{OUT}/mdet_gold_match_{v}{a.tag}.h5"
        with h5py.File(fn, "w") as f:
            f.create_dataset("gold_row", data=grow, compression="gzip", compression_opts=1)
            f.create_dataset("sep_arcsec", data=sep, compression="gzip", compression_opts=1)
            f.create_dataset("sep2_arcsec", data=sep2, compression="gzip", compression_opts=1)
            sel = np.where(ok, grow, 0)
            for k, arr in gcols.items():
                x = arr[sel]
                if k == "dnf_z" or k == "dnf_zsigma":
                    x = np.where(ok, x, np.nan).astype(np.float32)
                elif k.startswith("flags") or k == "ext_mash":
                    x = np.where(ok, x, -9).astype(arr.dtype)
                f.create_dataset(k, data=x, compression="gzip", compression_opts=1)
            f.attrs.update(source_metadetect=MD, source_gold=GOLD, nside=NSIDE, maxsep_arcsec=MAXSEP, variant=v,
                           processed_pixels=int(len(pixels)), complete=int(a.pixels is None))
        print("saved", fn, flush=True)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
