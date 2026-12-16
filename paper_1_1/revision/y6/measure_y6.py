"""DES Y6 cluster lensing measurement: probability-weighted sources, random points, sheared-catalogue sums (2026-12-04).

Lenses: the clusters of a sample FITS (ID, RA, DEC, Z) plus N_RAND random points per cluster, drawn uniformly over
the Y6 footprint (nside-512 occupancy, y6_footprint.py: the clusters' own definition, so masked holes on cluster
centres are matched) within the cluster's NSIDE-8 HEALPix cell (local footprint and depth) and given the cluster's
redshift; randoms pass the clusters' coverage cut (>= 80% of a 3 Mpc disc).  Every lens records that coverage.

Sources (build_sources.py tables), for each lens within RMAX = 5.3 Mpc:
  * Gaussian G(z) from (DNF_Z, DNF_ZSIGMA); effective inverse critical density
        <Sigma_crit^-1>_i = int_{z > z_min} G(z) Sigma_crit^-1(z_l, z) dz / int G(z) dz,
    z_min = 1.1 z_l + 0.2 (--margin b, main analysis) or z_l (--margin a, comparison);  sources with <Sigma_crit^-1> = 0 drop;
  * response <Sigma_crit^-1>_full,i: the same integral over z > z_l (FIX 2026-12-09). A source whose true redshift lies in
    z_l < z < z_min is still lensed, so its expected e_t is DeltaSigma <Sigma_crit^-1>_full, not <Sigma_crit^-1>; using the
    margin-b value as the response biased DeltaSigma high by 4-10%, growing with z_l (paper11/zbias_check.py on a sim_y6
    realisation: +4.6% at z < 0.3 to +9.9% at z 0.55-0.7). The margin-b value stays the numerator weight (down-weights
    sources near the lens); for --margin a the two are identical;
  * estimator weight W_i = w_i <Sigma_crit^-1>_i <Sigma_crit^-1>_full,i (w: rebuilt metadetect shear weight): the
    denominator, so DeltaSigma = sum(w <S^-1> e_t) / sum W is unbiased;
  * e_t, e_x with xlensing's convention (verified on Y6: check_xlensing_convention.py).
Outputs (OUT/<tag>/):
  stakes.pkl   {cluster ID: (6, N) float32: Sigma_crit_eff = 1/<Sigma_crit^-1> (margin weight, NOT the response), e_t, e_x, w, R [Mpc], M = 0} (noshear)
  sums.npz     per lens and radial bin, on the 6-bin (joint) and 16-bin (stack) grids:
                 noshear: n, sum W, sum w <S^-1> e_t, sum w <S^-1> e_x, sum (w <S^-1>)^2,
                          sum w <S^-1> d<S^-1>_full/dz                                           [clusters and randoms]
                 (last row, 2026-12-10: response to a common source-redshift shift, r_cb = row5 / row1)
                 1p, 1m: sum W, sum W e1;  2p, 2m: sum W, sum W e2                               [clusters only]
               -> stack DeltaSigma = sum(w S^-1 e_t) / (R sum W), response R per bin = 0.5 [(We1/W)_1p - (We1/W)_1m
                  + (We2/W)_2p - (We2/W)_2m] / 0.02, boost = (sum W / N)_clusters / (sum W / N)_randoms.
  lenses.npz   type (0 cluster, 1 random), parent cluster index, id, ra, dec, z, coverage, n_src
No response is applied here (metadetect has no per-object response): apply the stack response downstream.

usage: python measure_y6.py SAMPLE.fits [--tag T] [--margin b] [--nrand 20] [--ncpu 16] [--first N (test)]
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import time

import h5py
import healpy as hp
import numpy as np
from astropy.table import Table
from scipy.interpolate import RegularGridInterpolator

import xlensing.data as xd
from destacking.paths import Y6_PRODUCTS

trapz = getattr(np, "trapezoid", None) or np.trapz      # numpy 2 removed np.trapz

PROD = Y6_PRODUCTS                      # build_sources.py tables ($DES_Y6_PRODUCTS)
NSIDE = 64
RMAX = 5.3
COVER_R = 3.0
DZ_STEP = 0.01                          # step of the source-redshift derivative (dz response row)
H0, OM, CLIGHT = 70.0, 0.3, 299792.458
FAC = 1.6625e18 / 1e12          # c^2/(4 pi G) in Msun/Mpc, and Mpc^2 -> pc^2: Sigma_crit [Msun/pc^2] = FAC * D_s/(D_l D_ls) [1/Mpc]


def bins(log_in, log_out, n):
    r = np.logspace(log_in, log_out, n); d = np.diff(np.log10(r))[0]
    return np.logspace(np.log10(r[0]) - d / 2, np.log10(r[-1]) + d / 2, n + 1)


E6, E16 = bins(-0.6, 0.6, 6), bins(-0.8, 0.6, 16)
E8 = bins(-0.8, 0.6, 8)            # LSST-like fit grid (8 bins, centres 0.16-3.98 Mpc; paper 1.1 LSST-like configuration)
ZG = np.linspace(0, 5, 5001)
_e = 1 / np.sqrt(OM * (1 + ZG) ** 3 + 1 - OM)
DCG = np.r_[0, np.cumsum(0.5 * (_e[1:] + _e[:-1]) * np.diff(ZG))] * CLIGHT / H0
MU = np.linspace(-0.3, 3.5, 381); LSG = np.linspace(np.log(0.004), np.log(1.0), 60); ZQ = np.linspace(0, 4.5, 1801)
G = {}


def dc(z):
    return np.interp(z, ZG, DCG)


def da(z):
    return dc(z) / (1 + z)


def sig_inv(zl, z):
    """Sigma_crit^-1 [pc^2/Msun]; 0 for z <= zl."""
    dl, ds, dls = da(zl), dc(z) / (1 + z), (dc(z) - dc(zl)) / (1 + z)
    return np.where(z > zl, dl * dls / np.maximum(ds, 1e-9) / FAC, 0.0)


def inv_table(zl, zmin):
    """<Sigma_crit^-1>(mu, log sigma) for a Gaussian G(z) on z >= 0, integrated above zmin."""
    s = sig_inv(zl, ZQ) * (ZQ > zmin)
    T = np.empty((len(MU), len(LSG)))
    for j, ls in enumerate(LSG):
        sg = np.exp(ls); p = np.exp(-0.5 * ((ZQ[None, :] - MU[:, None]) / sg) ** 2)
        T[:, j] = trapz(p * s[None, :], ZQ, axis=1) / np.maximum(trapz(p, ZQ, axis=1), 1e-300)
    return RegularGridInterpolator((MU, LSG), T, bounds_error=False, fill_value=None)


def query(v, ra, dec, rad):
    pix = hp.query_disc(NSIDE, hp.ang2vec(ra, dec, lonlat=True), rad, inclusive=True, nest=True)
    st = G["src"][v]["pix_start"]
    rows = [np.arange(st[p], st[p + 1]) for p in pix if st[p + 1] > st[p]]
    return np.concatenate(rows) if rows else np.empty(0, int)


def coverage(ra, dec, z, rng=None):
    """Y6 joint-mask coverage of a COVER_R disc (y6_footprint.py: the cut used for the sample and the randoms pool)."""
    return float(G["foot"].coverage(ra, dec, np.degrees(COVER_R / da(z)))[0])


def binsum(R, vals, edges):
    b = np.digitize(R, edges) - 1; ok = (b >= 0) & (b < len(edges) - 1)
    return [np.bincount(b[ok], v[ok], minlength=len(edges) - 1) for v in vals]


def one_lens(ra, dec, zl, T, full):
    """T = (weight table above z_min, response table above z_l)."""
    rad = RMAX / da(zl); out = {}; Tw, Tr = T
    for v in (["noshear", "1p", "1m", "2p", "2m"] if full else ["noshear"]):
        S = G["src"][v]; rows = query(v, ra, dec, rad)
        if len(rows) == 0:
            out[v] = None; continue
        p = xd.equatorial_to_polar(np.radians(S["ra"][rows]), np.radians(S["dec"][rows]), np.radians(ra), np.radians(dec))
        sep, th = np.asarray(p["sep"]), np.asarray(p["theta"]) + np.pi / 2
        xq = np.c_[S["z"][rows], np.log(np.clip(S["zsig"][rows], np.exp(LSG[0]), np.exp(LSG[-1])))]
        inv = Tw(xq); k = (sep < rad) & (inv > 0)
        R = sep[k] * da(zl); w = S["w"][rows][k]; iv = inv[k]; W = w * iv * Tr(xq[k])
        if v == "noshear":
            e1, e2 = S["e1"][rows][k], S["e2"][rows][k]; t = th[k]
            et = -e1 * np.cos(2 * t) - e2 * np.sin(2 * t); ex = -e1 * np.sin(2 * t) + e2 * np.cos(2 * t)
            # last row: response of the profile to a common shift dz of all source redshifts (the response table
            # evaluated at mu +- DZ_STEP), r_cb = sum(w Sinv dSfull/dz) / sum W (eSCALE's dz response)
            xp, xm = xq[k].copy(), xq[k].copy(); xp[:, 0] += DZ_STEP; xm[:, 0] -= DZ_STEP
            dTr = (Tr(xp) - Tr(xm)) / (2 * DZ_STEP)
            vals = [np.ones_like(W), W, w * iv * et, w * iv * ex, (w * iv) ** 2, w * iv * dTr]
            out[v] = dict(s6=binsum(R, vals, E6), s16=binsum(R, vals, E16),
                          stake=np.array([np.minimum(1 / iv, 1e30), et, ex, w, R, np.zeros_like(R)], np.float32) if full else None, n=int(k.sum()))
        else:
            e = S["e1" if v[0] == "1" else "e2"][rows][k]
            out[v] = dict(s6=binsum(R, [W, W * e], E6), s16=binsum(R, [W, W * e], E16))
    return out


def task(k):
    """Cluster k and its randoms (same redshift: one table)."""
    zl = G["z"][k]; Tr = inv_table(zl, zl); T = (inv_table(zl, 1.1 * zl + 0.2) if G["margin"] == "b" else Tr, Tr)
    res = []
    for i in np.flatnonzero(G["parent"] == k):
        res.append((i, G["cov"][i], one_lens(G["ra"][i], G["dec"][i], zl, T, G["type"][i] == 0)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample"); ap.add_argument("--tag", default="main"); ap.add_argument("--margin", default="b", choices=["a", "b"])
    ap.add_argument("--nrand", type=int, default=20); ap.add_argument("--ncpu", type=int, default=16); ap.add_argument("--first", type=int, default=None)
    ap.add_argument("--out", default=f"{PROD}/measurement")
    a = ap.parse_args()
    t0 = time.time(); out = f"{a.out}/{a.tag}"; os.makedirs(out, exist_ok=True)
    cat = Table.read(a.sample)
    if a.first:
        cat = cat[:a.first]
    nc = len(cat)
    # --- lenses: clusters + randoms (Y6 footprint: y6_footprint.py)
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import y6_footprint
    G["foot"] = y6_footprint; rng = np.random.default_rng(20261204)
    print(f"mask loaded [{time.time() - t0:.0f}s]", flush=True)
    L = dict(type=[], parent=[], id=[], ra=[], dec=[], z=[], cov=[])
    for k in range(nc):
        ra, dec, z = float(cat["RA"][k]), float(cat["DEC"][k]), float(cat["Z"][k])
        L["type"].append(0); L["parent"].append(k); L["id"].append(int(cat["ID"][k])); L["ra"].append(ra); L["dec"].append(dec); L["z"].append(z)
        L["cov"].append(coverage(ra, dec, z, rng))
        c8 = hp.ang2pix(8, ra, dec, lonlat=True, nest=True)
        rr, dd = y6_footprint.randoms_in_cell(c8, 8, 3 * a.nrand, rng); got = 0
        for x, y in zip(rr, dd):
            cv = coverage(x, y, z, rng)
            if cv >= 0.8:
                L["type"].append(1); L["parent"].append(k); L["id"].append(-1); L["ra"].append(float(x)); L["dec"].append(float(y)); L["z"].append(z)
                L["cov"].append(cv); got += 1
            if got == a.nrand:
                break
    for kk in L:
        L[kk] = np.asarray(L[kk])
    G.update(type=L["type"], parent=L["parent"], ra=L["ra"], dec=L["dec"], cov=L["cov"], z=np.asarray(cat["Z"], float), margin=a.margin)
    nl = len(L["ra"])
    print(f"lenses: {nc} clusters, {int((L['type'] == 1).sum())} randoms [{time.time() - t0:.0f}s]", flush=True)
    # --- source tables (shared with the forked workers)
    need = {"noshear": ["ra", "dec", "e1", "e2", "w", "z", "zsig"], "1p": ["ra", "dec", "e1", "w", "z", "zsig"], "1m": ["ra", "dec", "e1", "w", "z", "zsig"],
            "2p": ["ra", "dec", "e2", "w", "z", "zsig"], "2m": ["ra", "dec", "e2", "w", "z", "zsig"]}
    G["src"] = {}
    for v, cols in need.items():
        with h5py.File(f"{PROD}/sources_{v}.h5", "r") as f:
            G["src"][v] = {c: f[c][:] for c in cols + ["pix_start"]}
        print(f"  sources {v}: {len(G['src'][v]['ra'])} [{time.time() - t0:.0f}s]", flush=True)
    # --- measure
    S6 = {k: np.zeros((nl, 6 if k == "noshear" else 2, 6)) for k in ["noshear", "1p", "1m", "2p", "2m"]}
    S16 = {k: np.zeros((nl, 6 if k == "noshear" else 2, 16)) for k in S6}
    nsrc = np.zeros(nl, int); stakes = {}; done = 0
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        for res in pool.imap_unordered(task, range(nc)):
            for i, cv, o in res:
                for v, r in o.items():
                    if r is None:
                        continue
                    S6[v][i] = np.array(r["s6"]); S16[v][i] = np.array(r["s16"])
                    if v == "noshear":
                        nsrc[i] = r["n"]
                        if r["stake"] is not None:
                            stakes[int(L["id"][i])] = r["stake"]
            done += 1
            if done % 100 == 0 or done == nc:
                print(f"  {done}/{nc} clusters (+ randoms) [{(time.time() - t0) / 60:.1f} min]", flush=True)
    pickle.dump(stakes, open(f"{out}/stakes.pkl", "wb"), protocol=4)
    np.savez(f"{out}/sums.npz", edges6=E6, edges16=E16, **{f"s6_{k}": v for k, v in S6.items()}, **{f"s16_{k}": v for k, v in S16.items()},
             noshear_rows="n, sum W, sum w Sinv e_t, sum w Sinv e_x, sum (w Sinv)^2, sum w Sinv dSfull/dz", sheared_rows="sum W, sum W e")
    np.savez(f"{out}/lenses.npz", n_src=nsrc, **L)
    json.dump(dict(sample=a.sample, margin=a.margin, z_min="1.1 z_l + 0.2" if a.margin == "b" else "z_l", nrand_per_cluster=a.nrand, rmax_mpc=RMAX,
                   cover_r_mpc=COVER_R, cosmology="flat LCDM 70/0.3", weights="W = w <Sigma_crit^-1>^2", response="not applied (stack level)",
                   n_clusters=nc, n_randoms=int((L["type"] == 1).sum())), open(f"{out}/meta.json", "w"), indent=1)
    print(f"done: {len(stakes)} cluster stakes, {nl} lenses [{(time.time() - t0) / 60:.1f} min]")


if __name__ == "__main__":
    main()
