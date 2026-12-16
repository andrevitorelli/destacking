"""Triaxiality correction calibrated on the halo profiles directly (2026-12-11; user decision of 9 and 11 December).

For a grid of (M200c, z), the mean Delta Sigma of triaxial NFW haloes, averaged over halo shapes and isotropic lines of
sight, is compared with the spherical NFW profile of the same M200c and c200c (Diemer & Joyce 2019):
    r(R) = < DS_triax(R) >_{shapes, orientations} / DS_sph(R),
bin-averaged (area-weighted) over the 6 radial bins of the fit (0.19-5.25 Mpc) and the 16 bins of the stacks.
Shapes: Bonamigo et al. (2015) P(s|nu), P(q|s) (DM-only, MXXL) shifted by the Henson et al. (2017) DMO -> hydro offsets,
exactly as sim_y6.py --shapes bon15hydro; orientations isotropic, not coupled to richness.  Shear of the exact triaxial NFW
(xlensing.triaxial, unit-determinant shape matrix: the triaxial halo has the volume and scale radius of the spherical one,
so the ratio isolates the shape and the projection).  Centred haloes; shear only (no reduced-shear term, as the sims).
Each mean profile is then fitted with a spherical NFW, giving the effective shifts (d log10 M200c, d log10 c200c) that a
spherical-model fit would return, and the corresponding shifts of the forward relation, d a = -b d log10 M (b = 0.8) and
d c0 = d log10 c.
usage: python triax_profile_calib.py OUT_DIR [--ndraw 20000] [--ncpu 15] [--shapes bon15hydro|bon15|uniform]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from destacking import lx  # noqa: E402

lx.set_cosmology()
import xlensing.cosmo as xc  # noqa: E402
import xlensing.sims as xs  # noqa: E402
import xlensing.triaxial as xt  # noqa: E402

xs.cosmology, xs.OmegaM = xc.cosmology, xc.OmegaM          # as sim_y6.lensing: xlensing.sims binds these at import
import sim_y6 as S  # noqa: E402  (draw_shapes, nu_table: the simulation's own shape model)


def bins(log_in, log_out, n):
    """n+1 log-spaced bin edges with the n centres between 10^log_in and 10^log_out (edges half a bin beyond the centres)."""
    r = np.logspace(log_in, log_out, n); d = np.diff(np.log10(r))[0]
    return np.logspace(np.log10(r[0]) - d / 2, np.log10(r[-1]) + d / 2, n + 1)


E6, E16 = bins(-0.6, 0.6, 6), bins(-0.8, 0.6, 16)
E8 = bins(-0.8, 0.6, 8)                                         # LSST-like fit grid
NGL, NAZ = 8, 64
B_MR = 0.8
G = {}


def nodes(edges):
    """Area-weighted Gauss-Legendre nodes in ln R per bin: R (nb, NGL) and normalised weights."""
    x, w = np.polynomial.legendre.leggauss(NGL)
    lo, hi = np.log(edges[:-1])[:, None], np.log(edges[1:])[:, None]
    lnR = 0.5 * (hi - lo) * x + 0.5 * (hi + lo); R = np.exp(lnR)
    W = w * R ** 2; return R, W / W.sum(1, keepdims=True)


def gt_profile(rs, lam1, lam2, nQn, R, W):
    """Bin-averaged tangential shear (units of 2 r_s delta_c rho_m) of one projected halo, azimuthally averaged."""
    psi = (np.arange(NAZ) + 0.5) * 2 * np.pi / NAZ
    u = (R[..., None] * np.cos(psi)).ravel(); v = (R[..., None] * np.sin(psi)).ravel()
    g1, g2, _ = xt.triaxial_nfw_shear(u, v, rs, lam1, lam2, nQn)
    ps = np.tile(psi, R.size)
    gt = -(g1 * np.cos(2 * ps) + g2 * np.sin(2 * ps))
    gt = gt.reshape(R.shape + (NAZ,)).mean(-1)
    return (gt * W).sum(1)


def sph_ds(lm200, lc200, z, R, W):
    """Bin-averaged DS [arbitrary common units] of a spherical NFW of (log M200c, log c200c), same machinery."""
    Mx, cx = lx.to_xlensing_mass(10 ** lm200, 10 ** lc200)
    rs = xs.r_vir(z, float(Mx)) / float(cx)
    fact = 2.0 * rs * xs.NFW_delta_c(float(cx)) * xs.rhoM(z)
    return fact * gt_profile(rs, 1.0, 1.0, 1.0, R, W)


def one_point(args):
    """For one (log M200c, z): stacked profile of ndraw triaxial haloes (Bonamigo+15 + hydro shapes, isotropic orientations)
    against the spherical NFW, and the spherical fit to it; returns the ratio and the fitted mass and concentration offsets."""
    lm, z, ndraw, seed = args
    xt._interpolators()
    from colossus.cosmology import cosmology as ccos
    from colossus.halo import concentration as cconc
    lc = float(np.log10(cconc.concentration(10 ** lm * ccos.getCurrent().h, "200c", z, model="diemer19")))
    nu = float(G["nu"]((z, lm)))
    rng = np.random.default_rng(seed)
    q, s, th, ph = S.draw_shapes(np.full(ndraw, nu), G.get("shapes", "bon15hydro"), rng)
    Mx, cx = lx.to_xlensing_mass(10 ** lm, 10 ** lc); rs = xs.r_vir(z, float(Mx)) / float(cx)
    fact = 2.0 * rs * xs.NFW_delta_c(float(cx)) * xs.rhoM(z)
    out = {}
    for tag, E in ((G.get("grid", "6"), {"6": E6, "8": E8}[G.get("grid", "6")]), ("16", E16)):
        R, W = nodes(E)
        sph = fact * gt_profile(rs, 1.0, 1.0, 1.0, R, W)
        prof = np.empty((ndraw, len(E) - 1))
        for k in range(ndraw):
            l1, l2, _, nQn = xt.projected_ellipse((1.0, q[k], s[k]), th[k], ph[k])
            prof[k] = fact * gt_profile(rs, l1, l2, nQn, R, W)
        mean = prof.mean(0)
        out[tag] = dict(ratio=(mean / sph).tolist(), ratio_err=(prof.std(0, ddof=1) / np.sqrt(ndraw) / sph).tolist(),
                        ratio_sd=(prof.std(0, ddof=1) / sph).tolist())
        if tag == G.get("grid", "6"):
            # effective spherical fit to the mean profile: equal weights in ln DS over the fit bins
            dm = np.arange(-0.10, 0.05001, 0.0025); dc = np.arange(-0.15, 0.15001, 0.005)
            chi = np.array([[np.sum((np.log(sph_ds(lm + a, lc + b, z, R, W)) - np.log(mean)) ** 2) for b in dc] for a in dm])
            i, j = np.unravel_index(np.argmin(chi), chi.shape)
            m_only = np.array([np.sum((np.log(sph_ds(lm + a, lc, z, R, W)) - np.log(mean)) ** 2) for a in dm])
            out["fit"] = dict(dlogM=float(dm[i]), dlogc=float(dc[j]), dlogM_fixed_c=float(dm[np.argmin(m_only)]),
                              rms_ln_resid=float(np.sqrt(chi[i, j] / (len(E) - 1))))
    out.update(logM200c=lm, z=z, log10_c200c=lc, nu=nu, mean_q=float(q.mean()), mean_s=float(s.mean()), ndraw=ndraw)
    return out


def main():
    """Command-line entry point: run one_point on the (log M, z) grid and write the calibration (Delta a, Delta c0 source)."""
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--ndraw", type=int, default=20000); ap.add_argument("--ncpu", type=int, default=15)
    ap.add_argument("--shapes", default="bon15hydro", choices=["bon15hydro", "bon15", "uniform"], help="halo-shape model (sim_y6.draw_shapes)")
    ap.add_argument("--grid", default="6", choices=["6", "8"], help="fit grid of the spherical fit: 6 bins (DES-like, real) or 8 (LSST-like)")
    a = ap.parse_args(); G["shapes"] = a.shapes; G["grid"] = a.grid; os.makedirs(a.out, exist_ok=True); t0 = time.time()
    G["nu"] = S.nu_table(); xt._interpolators()
    LM = [13.8, 14.0, 14.2, 14.4, 14.6, 14.8]; Z = [0.10, 0.25, 0.40, 0.55, 0.70]
    jobs = [(lm, z, a.ndraw, 1000 * i + j) for i, lm in enumerate(LM) for j, z in enumerate(Z)]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        res = []
        for r in pool.imap_unordered(one_point, jobs):
            res.append(r); f = r["fit"]
            print(f"logM {r['logM200c']:.1f} z {r['z']:.2f} nu {r['nu']:.2f}: ratio(fit bins) {np.round(r[a.grid]['ratio'], 3).tolist()}  "
                  f"dlogM {f['dlogM']:+.3f} dlogc {f['dlogc']:+.3f} (c fixed: dlogM {f['dlogM_fixed_c']:+.3f}) "
                  f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
    res.sort(key=lambda r: (r["logM200c"], r["z"]))
    json.dump(dict(grid=res, fit_grid=a.grid, E6=E6.tolist(), E8=E8.tolist(), E16=E16.tolist(), shapes=a.shapes,
                   b_MR=B_MR, note="ratio = <DS_triax>/DS_sph at fixed M200c, c200c (Diemer19); centred, shear only"),
              open(f"{a.out}/triax_profile_calib.json", "w"), indent=1)
    print(f"DONE [{(time.time() - t0) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
