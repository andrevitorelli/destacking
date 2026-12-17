"""Unmasked area of every lens's radial bins (paper 1.1 revision, 2026-12-16), for the density boost of real_y6.py.

Sources exist only inside the Y6 joint mask, so the number of sources in a radial bin scales with the bin's unmasked
area.  Around WaZP clusters that area differs from the area around the random points: measured on the 15,825 clusters
and 3 randoms each, clusters have 3-4% MORE unmasked area within 0.5 Mpc and 1.5% LESS at 2.5-4 Mpc (2026-12-16).  A
boost built from counts per lens, (sum W / N)_clusters / (sum W / N)_randoms, then mixes the mask geometry into the
dilution.  real_y6.py --boost-area divides by these areas instead: weighted sources per unit unmasked area.

For each lens of a measurement (lenses.npz: clusters and random points), the unmasked area [Mpc^2] of each bin of the
16-bin (stacks, boost) and 6-bin (fit) grids, from the full-resolution Y6 joint mask (nside 131072, 1.6 arcsec pixels):
the fraction of NPT points, uniform in area within the annulus, that fall inside the mask, times the annulus area.
The nside-4096 fraction map (y6_footprint.py, 0.86 arcmin pixels) is NOT used: its pixels are as large as the inner
annuli (0.16-0.3 Mpc), and its cluster/random area ratio there scatters by +-4% about the full-resolution value.
usage: python lens_area_y6.py MEAS_DIR [--npt 1000] [--ncpu 2]   (writes MEAS_DIR/area.npz: a16 (N_lens, 16), a6 (N_lens, 6))
"""
import argparse, os, sys, time
import multiprocessing as mp
import numpy as np
import healsparse as hs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
import measure_y6 as M  # noqa: E402
from destacking.paths import Y6_RELEASE  # noqa: E402

MASK = os.path.join(Y6_RELEASE, "jointmask_DESY6_2024-06-04.hsp")

G = {}


def frac_in_annuli(mask, ra0, dec0, da, E, npt, rng):
    """Unmasked fraction of each annulus (edges E [Mpc]) around (ra0, dec0) [deg] at angular-diameter distance da [Mpc]."""
    ra0, dec0 = np.radians(ra0), np.radians(dec0)
    r = np.sqrt(rng.uniform(E[:-1, None] ** 2, E[1:, None] ** 2, (len(E) - 1, npt))) / da          # radians
    phi = rng.uniform(0, 2 * np.pi, r.shape)
    dec = np.arcsin(np.sin(dec0) * np.cos(r) + np.cos(dec0) * np.sin(r) * np.cos(phi))
    ra = ra0 + np.arctan2(np.sin(phi) * np.sin(r) * np.cos(dec0), np.cos(r) - np.sin(dec0) * np.sin(dec))
    v = mask.get_values_pos(np.degrees(ra).ravel(), np.degrees(dec).ravel(), lonlat=True)
    return np.asarray(v, float).reshape(r.shape).mean(1)


def one(k):
    """Unmasked area per 16- and 6-bin annulus of lens k [Mpc^2]."""
    da = M.da(float(G["z"][k])); rng = np.random.default_rng([G["seed"], k]); out = []
    for E in (M.E16, M.E6):
        out.append(frac_in_annuli(G["mask"], float(G["ra"][k]), float(G["dec"][k]), da, E, G["npt"], rng) * np.pi * np.diff(E ** 2))
    return k, out[0], out[1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("meas"); ap.add_argument("--ncpu", type=int, default=2)
    ap.add_argument("--npt", type=int, default=1000, help="points per annulus"); ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args(); t0 = time.time()
    L = dict(np.load(f"{a.meas}/lenses.npz"))
    G.update(ra=L["ra"], dec=L["dec"], z=L["z"], mask=hs.HealSparseMap.read(MASK), npt=a.npt, seed=a.seed)
    print(f"mask read [{time.time() - t0:.0f} s]", flush=True)
    n = len(L["ra"]); a16 = np.zeros((n, len(M.E16) - 1)); a6 = np.zeros((n, len(M.E6) - 1)); done = 0
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        for k, x16, x6 in pool.imap_unordered(one, range(n), chunksize=64):
            a16[k], a6[k] = x16, x6; done += 1
            if done % 20000 == 0 or done == n:
                print(f"  {done}/{n} lenses [{(time.time() - t0) / 60:.1f} min]", flush=True)
    np.savez(f"{a.meas}/area.npz", a16=a16, a6=a6, edges16=M.E16, edges6=M.E6, mask=os.path.basename(MASK), npt=a.npt)
    t = L["type"]
    print("mean unmasked fraction per 16-bin, clusters / randoms:",
          np.round((a16[t == 0] / (np.pi * np.diff(M.E16 ** 2))).mean(0) / (a16[t == 1] / (np.pi * np.diff(M.E16 ** 2))).mean(0), 4).tolist())
    print(f"DONE lens areas: {n} lenses [{(time.time() - t0) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
