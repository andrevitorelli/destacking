"""Source-redshift normalisation bias of the margin-b estimator, measured on one sim_y6.py realisation (2026-12-09).

The estimator (measure_y6.py, margin b) uses per source
    s_b = <Sigma_crit^-1> = int_{z > z_min} G(z) Sigma_crit^-1(z_l, z) dz / int G(z) dz,   z_min = 1.1 z_l + 0.2,
as both weight and response:  DS_hat = sum(w s_b e_t) / sum(w s_b^2).
A source whose true redshift lies in z_l < z < z_min is still sheared (in the simulation, and on the sky), so its expected
tangential shear is DS * s_a, with s_a the same integral over z > z_l. The expected measured/true ratio per bin is then
    F = sum(w s_b s_a) / sum(w s_b^2)       (>= 1),
independent of shape noise. This script computes F for every cluster and bin of a realisation (same sources, same
coverage cut, same binning as sim_y6.py lensing), and the redshift trend it implies.
usage: python zbias_check.py OUT_DIR SEED [--ncpu 32]
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "y6"))
G = {}


def tabs(zz):
    import measure_y6 as M
    return M.inv_table(zz, 1.1 * zz + 0.2), M.inv_table(zz, zz)


def one(k):
    import measure_y6 as M
    P = G["pop"]; ra, dec, zl = float(P["ra"][k]), float(P["dec"][k]), float(P["z"][k])
    if M.coverage(ra, dec, zl) < 0.8:
        return k, None
    S = M.G["src"]["noshear"]; rad = M.RMAX / M.da(zl); rows = M.query("noshear", ra, dec, rad)
    if len(rows) == 0:
        return k, None
    pol = M.xd.equatorial_to_polar(np.radians(S["ra"][rows]), np.radians(S["dec"][rows]), np.radians(ra), np.radians(dec))
    sep = np.asarray(pol["sep"]); keep = sep < rad; rows, sep = rows[keep], sep[keep]
    x = np.c_[S["z"][rows].astype(float), np.log(np.clip(S["zsig"][rows].astype(float), np.exp(M.LSG[0]), np.exp(M.LSG[-1])))]
    Tb, Ta = G["T"][G["ti"][k]]
    sb = Tb(x); sa = Ta(x); keep = sb > 0
    R = sep[keep] * M.da(zl); w = S["w"][rows][keep].astype(float); sb, sa = sb[keep], sa[keep]
    s = np.array(M.binsum(R, [np.ones(len(R)), w * sb ** 2, w * sb * sa], M.E6))     # (3, 6)
    return k, s


def main():
    import multiprocessing as mp
    import h5py
    import measure_y6 as M
    import y6_footprint
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("seed", type=int); ap.add_argument("--ncpu", type=int, default=32)
    a = ap.parse_args(); t0 = time.time()
    P = dict(np.load(f"{a.out}/pop_{a.seed}.npz")); N = len(P["z"])
    zs_u, ti = np.unique(np.round(P["z"], 3), return_inverse=True)
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        T = pool.map(tabs, zs_u)
    G.update(pop=P, T=T, ti=ti)
    print(f"{len(zs_u)} redshift tables [{time.time() - t0:.0f}s]", flush=True)
    M.G["foot"] = y6_footprint; M.G["src"] = {}
    with h5py.File(f"{M.PROD}/sources_noshear.h5", "r") as f:
        M.G["src"]["noshear"] = {c: f[c][:] for c in ["ra", "dec", "e1", "e2", "w", "z", "zsig", "pix_start"]}
    print(f"sources loaded [{time.time() - t0:.0f}s]", flush=True)
    S3 = np.full((N, 3, 6), np.nan); done = 0
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        for k, s in pool.imap_unordered(one, range(N), chunksize=8):
            if s is not None:
                S3[k] = s
            done += 1
            if done % 2000 == 0:
                print(f"  {done}/{N} [{time.time() - t0:.0f}s]", flush=True)
    n, W, WF = S3[:, 0], S3[:, 1], S3[:, 2]
    ok = np.isfinite(n) & (n >= 10)                  # sim_y6 MIN_SRC: bins with fewer sources are unmeasured
    F = np.where(ok, WF / W, np.nan)
    z = P["z"]; lzz = np.log10((1 + z) / 1.35)
    # per-cluster factor: bins combined with the estimator's own weights (sum W), the inverse shape-noise variance up to sigma_e^2
    Wc = np.where(ok, W, 0.0); Fc = np.nansum(np.where(ok, F, 0) * Wc, 1) / np.maximum(Wc.sum(1), 1e-300)
    good = Wc.sum(1) > 0
    res = dict(seed=a.seed, N=int(N), n_clusters=int(good.sum()), R=M.E6.tolist() if hasattr(M.E6, "tolist") else None)
    zb = [(0.0, 0.3), (0.3, 0.45), (0.45, 0.55), (0.55, 0.7)]
    tab = {}
    for lo, hi in zb:
        kk = good & (z >= lo) & (z < hi)
        perbin = [float(np.nansum(F[kk, b] * Wc[kk, b]) / max(Wc[kk, b].sum(), 1e-300)) for b in range(6)]
        tab[f"{lo}-{hi}"] = dict(n=int(kk.sum()), F_per_bin=perbin, F_cluster_median=float(np.median(Fc[kk])))
    res["by_z"] = tab
    sl = np.polyfit(lzz[good], np.log10(Fc[good]), 1)
    res["dlog10F_dlog10(1+z)"] = float(sl[0]); res["log10F_at_pivot"] = float(sl[1])
    # rough translation: DS ~ M^0.7 at fixed R -> inferred log M shift = log10 F / 0.7; at fixed lambda_hat the fit
    # then sees m rise with z by d(log10 F/0.7)/d lzz, i.e. b_z shifted by -b times that (b = 0.8 truth)
    res["rough_bz_shift"] = float(-0.8 * sl[0] / 0.7)
    np.savez(f"{a.out}/zbias_{a.seed}.npz", n=n, W=W, WF=WF, F=F, Fc=Fc, z=z)
    json.dump(res, open(f"{a.out}/zbias_{a.seed}.json", "w"), indent=1)
    for kz, v in tab.items():
        print(f"z {kz}: N {v['n']}, cluster F median {v['F_cluster_median']:.4f}, per bin " + " ".join(f"{q:.4f}" for q in v["F_per_bin"]), flush=True)
    print(f"d log10 F / d log10(1+z) = {sl[0]:+.4f}; rough b_z shift {res['rough_bz_shift']:+.3f} [{time.time() - t0:.0f}s]", flush=True)
    print("DONE zbias", flush=True)


if __name__ == "__main__":
    main()
