"""DES Y6 footprint and coverage cuts for clusters, random points and the eSCALE randoms pool (2026-12-04).

One definition everywhere (replaces the DES Y3 source-count map): the joint-mask coverage fraction at nside 4096
(y6_footprint_map.py).  inside(ra, dec): the pixel of the position has frac > 0.  coverage(ra, dec, r_deg): mean frac
over the nside-4096 pixels whose centres lie within r_deg.  Cut: inside and coverage of a 3 Mpc disc >= 0.8.
The map is looked for in $Y6_FOOTPRINT, then the Hypatia products folder, then ~/destacking_data/lx_splus_erosita_des.
"""
import os

import healpy as hp
import numpy as np

NAME = "y6_jointmask_frac_nside4096.npz"
CANDIDATES = [os.environ.get("Y6_FOOTPRINT", ""), f"/scratch/andrezvitorelli/data/des_y6_products/{NAME}",
              os.path.expanduser(f"~/destacking_data/lx_splus_erosita_des/{NAME}")]
R_CHECK, MIN_COVER = 3.0, 0.8
_M = {}


def _load():
    if not _M:
        path = next(p for p in CANDIDATES if p and os.path.exists(p))
        d = np.load(path); ns = int(d["nside"])
        full = np.zeros(hp.nside2npix(ns), np.float32); full[d["pix"]] = d["frac"]
        _M.update(frac=full, nside=ns, path=path)
    return _M


def inside(ra, dec):
    m = _load()
    return m["frac"][hp.ang2pix(m["nside"], ra, dec, lonlat=True, nest=True)] > 0


def coverage(ra, dec, r_deg):
    """Mean coverage fraction within r_deg [deg] of each (ra, dec) [deg]; scalars or arrays."""
    m = _load(); ra, dec, r = np.broadcast_arrays(np.atleast_1d(ra), np.atleast_1d(dec), np.atleast_1d(r_deg))
    vec = hp.ang2vec(ra, dec, lonlat=True)
    out = np.array([m["frac"][hp.query_disc(m["nside"], v, np.radians(rr), nest=True)].mean() for v, rr in zip(vec, r)])
    return out


def footprint_cut(ra, dec, da_mpc):
    """(passes, coverage) for the standard cut: inside and >= 80% of a 3 Mpc disc covered."""
    cov = coverage(ra, dec, np.degrees(R_CHECK / np.asarray(da_mpc)))
    return inside(ra, dec) & (cov >= MIN_COVER), cov
