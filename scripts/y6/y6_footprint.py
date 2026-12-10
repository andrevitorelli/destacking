"""DES Y6 footprint and coverage cuts for clusters, random points and the eSCALE randoms pool (2026-12-04).

One definition everywhere (replaces the DES Y3 source-count map, same criterion): footprint occupancy at nside 512 —
an nside-512 pixel (0.013 deg2) is in the footprint if any part of it is inside the Y6 joint mask (from the nside-4096
coverage-fraction map of y6_footprint_map.py).  inside(ra, dec): the position's nside-512 pixel is occupied.
coverage(ra, dec, r_deg): fraction of the nside-512 pixels within r_deg that are occupied.  Cut: inside and coverage of a
3 Mpc disc >= 0.8, i.e. the disc lies within the survey (edges), NOT that 80% of it is unmasked: the masked fraction
inside the survey is ~0.86 (star/foreground holes, which the random-point boost accounts for), and the foreground mask
can sit on a cluster centre.  Checked 2026-12-04: occupancy keeps 1561 of 3111 z-cut clusters, the exact masked
fraction >= 0.8 only 1141.
The map is looked for in $Y6_FOOTPRINT, then the Y6 products folder (destacking.paths.Y6_PRODUCTS), then DATA_ROOT/lx_splus_erosita_des.
"""
import os

import healpy as hp
import numpy as np
from destacking.paths import DATA_ROOT, Y6_PRODUCTS

NAME = "y6_jointmask_frac_nside4096.npz"
CANDIDATES = [os.environ.get("Y6_FOOTPRINT", ""), os.path.join(Y6_PRODUCTS, NAME), os.path.join(DATA_ROOT, "lx_splus_erosita_des", NAME)]
R_CHECK, MIN_COVER, NSIDE_OCC = 3.0, 0.8, 512
_M = {}


def _load():
    if not _M:
        path = next(p for p in CANDIDATES if p and os.path.exists(p))
        d = np.load(path); ns = int(d["nside"])
        full = np.zeros(hp.nside2npix(ns), np.float32); full[d["pix"]] = d["frac"]
        r = (ns // NSIDE_OCC) ** 2                                   # nested: r sub-pixels per nside-512 pixel
        _M.update(occ=full.reshape(-1, r).max(1) > 0, nside=NSIDE_OCC, path=path)
    return _M


def inside(ra, dec):
    m = _load()
    return m["occ"][hp.ang2pix(m["nside"], ra, dec, lonlat=True, nest=True)]


def coverage(ra, dec, r_deg):
    """Occupied fraction of the nside-512 pixels within r_deg [deg] of each (ra, dec) [deg]; scalars or arrays."""
    m = _load(); ra, dec, r = np.broadcast_arrays(np.atleast_1d(ra), np.atleast_1d(dec), np.atleast_1d(r_deg))
    vec = hp.ang2vec(ra, dec, lonlat=True)
    out = np.array([m["occ"][hp.query_disc(m["nside"], v, np.radians(rr), nest=True)].mean() for v, rr in zip(vec, r)])
    return out


def randoms_in_cell(cell, nside_cell, n, rng):
    """n points uniform over the occupied nside-512 pixels of HEALPix cell `cell` (nested, nside_cell): the same
    footprint definition as the clusters, so masked holes on cluster centres are matched (positions: centres of random
    nside-131072 sub-pixels, equal area)."""
    m = _load(); r = (NSIDE_OCC // nside_cell) ** 2
    sub = cell * r + np.flatnonzero(m["occ"][cell * r:(cell + 1) * r])
    if len(sub) == 0:
        return np.empty(0), np.empty(0)
    k = (131072 // NSIDE_OCC) ** 2
    pix = rng.choice(sub, n) * k + rng.integers(0, k, n)
    return hp.pix2ang(131072, pix, nest=True, lonlat=True)


def footprint_cut(ra, dec, da_mpc):
    """(passes, coverage) for the standard cut: inside and >= 80% of a 3 Mpc disc covered."""
    cov = coverage(ra, dec, np.degrees(R_CHECK / np.asarray(da_mpc)))
    return inside(ra, dec) & (cov >= MIN_COVER), cov
