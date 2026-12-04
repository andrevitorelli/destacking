"""DES Y6 joint footprint mask (jointmask_DESY6_2024-06-04.hsp: bit-packed boolean HealSparse map, nside 131072):
evaluated only at positions (listing its ~2e10 valid pixels is impossible).  Coverage of a disc = fraction of uniformly
sampled points inside the mask; random points = uniform points in a HEALPix cell that fall inside the mask (2026-12-04)."""
import healpy as hp
import healsparse as hs
import numpy as np

MASK = "/scratch/andrezvitorelli/github/DESY6/jointmask_DESY6_2024-06-04.hsp"


def cap_points(ra, dec, r_deg, n, rng):
    """n points uniform on the sphere within r_deg of (ra, dec) [deg]."""
    ct = rng.uniform(np.cos(np.radians(r_deg)), 1.0, n); st = np.sqrt(1 - ct ** 2); ph = rng.uniform(0, 2 * np.pi, n)
    e3 = hp.ang2vec(ra, dec, lonlat=True)
    a = np.array([0.0, 0.0, 1.0]) if abs(e3[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, e3); e1 /= np.linalg.norm(e1); e2 = np.cross(e3, e1)
    v = (st * np.cos(ph))[:, None] * e1 + (st * np.sin(ph))[:, None] * e2 + ct[:, None] * e3
    r, d = hp.vec2ang(v, lonlat=True)
    return r, d


class Y6Mask:
    def __init__(self, path=MASK):
        self.m = hs.HealSparseMap.read(path)

    def inside(self, ra, dec):
        return np.asarray(self.m.get_values_pos(np.atleast_1d(ra), np.atleast_1d(dec), lonlat=True), bool)

    def coverage(self, ra, dec, r_deg, rng, n=2000):
        r, d = cap_points(ra, dec, r_deg, n, rng)
        return float(self.inside(r, d).mean())

    def randoms_in_cell(self, cell, nside_cell, n, rng, max_batches=50):
        """n uniform points inside the mask within HEALPix cell `cell` (nested, nside_cell)."""
        cra, cdec = hp.pix2ang(nside_cell, cell, lonlat=True, nest=True)
        bv = hp.boundaries(nside_cell, cell, step=4, nest=True).T
        r_deg = np.degrees(np.max(np.arccos(np.clip(bv @ hp.ang2vec(cra, cdec, lonlat=True), -1, 1)))) * 1.01
        out_r, out_d = [], []; got = 0
        for _ in range(max_batches):
            r, d = cap_points(cra, cdec, r_deg, 20 * n + 100, rng)
            k = (hp.ang2pix(nside_cell, r, d, lonlat=True, nest=True) == cell) & self.inside(r, d)
            out_r.append(r[k]); out_d.append(d[k]); got += int(k.sum())
            if got >= n:
                break
        r, d = np.concatenate(out_r)[:n], np.concatenate(out_d)[:n]
        return r, d
