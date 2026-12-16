"""Intrinsic covariance tables of individual Delta Sigma profiles at fixed mass and concentration, for destacking.latent's full
covariance (paper 1.1 referee response, 2026-12-10).  Gruen et al. (2015) shapes, as eSCALE's intrinsic_cov_tables.py, but
in a form that does not fix the concentration:

  Crel[c, rs, b, b']  relative covariance over halo shape and orientation (Gruen+15 Sec. 3.2.4; prolate NFW, q ~ N(0.6, 0.12)
                      truncated to [0.1, 1], cos(alpha) uniform), as a function of the concentration c200c and the scale
                      radius r_s [physical Mpc] only, since x_b = R_b / r_s.  The engine uses
                          C_ell = c_ell * Crel(c, r_s) * mu_cen,b mu_cen,b'
                      with mu_cen the model's own centred profile at each node (eSCALE: Diemer c, profile at the grid mass).
  bias[z, logM]       Tinker+10 b_h(M200c, z) (pyccl, same set-up as T), for C_corr.
  T[z, b, b']         correlated secondary haloes (Gruen+15 Sec. 3.2.3, eqs. 24-25) on a redshift grid; the engine uses
                          C_corr = c_corr * b_h(M, z) * T(z)   (b_h: Tinker+10, the engine's bias table).
  The concentration-scatter term C_conc of eSCALE is NOT built: destacking.latent marginalises the concentration scatter
  (sig_lnc, free) node by node.
usage: python intrinsic_wazp.py OUT.npz [--zmin 0.04 --zmax 0.72 --nz 18] [--grid 6|8]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
R6 = np.logspace(-0.6, 0.6, 6)
GRIDS = {6: R6, 8: np.logspace(-0.8, 0.6, 8)}     # fit-bin centres: DES-like / real (6), LSST-like (8)


def g_nfw(x):
    """Delta Sigma of an NFW halo in units of rho_s r_s (Wright & Brainerd 2000)."""
    x = np.where(np.abs(x - 1) < 1e-4, 1 + 1e-4, x)
    out = 4 / x ** 2 * np.log(x / 2) - 2 / (x ** 2 - 1)
    lo = x < 1
    s = np.sqrt(np.abs(1 - x ** 2)); t = np.sqrt(np.abs((1 - x) / (1 + x)))
    f = np.where(lo, np.arctanh(np.where(lo, t, 0)), np.arctan(np.where(lo, 0, t)))
    return out + 8 * f / (x ** 2 * s) + 4 * f / ((x ** 2 - 1) * s)


def mu(x):
    return np.log1p(x) - x / (1 + x)


def crel_table(cgrid, rsgrid, R):
    """Relative shape covariance (C, RS, B, B), same quadrature as eSCALE intrinsic_cov_tables.py."""
    qn, qw = np.polynomial.legendre.leggauss(12); qn = 0.55 + 0.45 * qn; qw = qw * np.exp(-0.5 * ((qn - 0.6) / 0.12) ** 2); qw /= qw.sum()
    an, aw = np.polynomial.legendre.leggauss(8); an = 0.5 + 0.5 * an; aw = aw / aw.sum()
    tn, tw = np.polynomial.legendre.leggauss(16); tn = 0.5 + 0.5 * tn; tw = tw / tw.sum()
    phi = (np.arange(32) + 0.5) * (np.pi / 2) / 32
    x = R[None, :] / rsgrid[:, None]                                                     # (RS, B)
    rel, w = [], []
    for q, wq in zip(qn, qw):
        q1, q3 = q ** (-2 / 3), q ** (4 / 3)
        gth = np.sqrt(q1 * (1 - tn ** 2) + q3 * tn ** 2)
        Nq = mu(cgrid) / np.sum(tw[None, :] * mu(cgrid[:, None] * gth[None, :]) / gth[None, :] ** 3, 1)   # (C,)
        for ca, wa in zip(an, aw):
            a = q1 * (1 - ca ** 2) + q3 * ca ** 2
            h = np.sqrt(q1 * np.sin(phi) ** 2 + (q1 * q3 / a) * np.cos(phi) ** 2)
            dse = g_nfw(x[..., None] * h).mean(-1) / np.sqrt(a)                          # (RS, B)
            rel.append(Nq[:, None, None] * (dse / g_nfw(x))[None]); w.append(wq * wa)      # (C, RS, B)
    rel = np.array(rel); w = np.array(w); w /= w.sum()
    m = np.einsum("q,qcrb->crb", w, rel)
    return np.einsum("q,qcrb,qcrd->crbd", w, rel, rel) - m[..., :, None] * m[..., None, :], m


def t_corr(zgrid, R, t0):
    """Correlated-halo template T(z) (Z, B, B), eSCALE's code (pyccl Tinker08 HMF, Tinker10 bias, BMO-truncated NFW)."""
    import pyccl as ccl
    from destacking import lx
    lx.set_cosmology()
    import xlensing.cosmo as xc
    cosmo = xc.cosmology
    h0 = cosmo.H0.value / 100; Om, Ob = cosmo.Om0, 0.049
    cc = ccl.Cosmology(Omega_c=Om - Ob, Omega_b=Ob, h=h0, sigma8=0.81, n_s=0.965)
    md = ccl.halos.MassDef200c
    hmf = ccl.halos.MassFuncTinker08(mass_def=md); hbf = ccl.halos.HaloBiasTinker10(mass_def=md)
    lMh = np.linspace(11.0, 15.5, 28); Mh = 10 ** lMh; dlM = lMh[1] - lMh[0]
    dcom = np.geomspace(0.002, 20.0, 600); s_grid = np.geomspace(1e-4, 60.0, 500)
    pp = np.polynomial.legendre.leggauss(256); ph_n = 0.5 * np.pi * (pp[0] + 1); ph_w = 0.5 * np.pi * pp[1]
    B = len(R); T = np.empty((len(zgrid), B, B)); lgrid = np.geomspace(1e-5, 1.0, 600)
    for iz, zz in enumerate(zgrid):
        a_ = 1 / (1 + zz)
        nM = hmf(cc, Mh, a_); bM = hbf(cc, Mh, a_)
        rr = np.geomspace(0.01, 400.0, 3000); xi = ccl.correlation_3d(cc, r=rr, a=a_)
        lg = np.geomspace(1e-3, 300.0, 1500)
        wp = np.array([2 * np.trapezoid(np.interp(np.sqrt(d ** 2 + lg ** 2), rr, xi), lg) for d in dcom])
        nu = 1.686 / ccl.sigmaM(cc, Mh, a_)
        tau = np.where(nu <= 3.7, 3.85 - 0.73 * nu, 1.15)
        ch = lx.diemer19_c200c(lMh, np.full_like(lMh, zz)); ch = np.where(np.isfinite(ch), ch, 4.0)
        rh = (3 * Mh / (4 * np.pi * 200 * cosmo.critical_density(zz).to_value("Msun/Mpc3"))) ** (1 / 3)
        dphys = dcom * a_
        DS = np.zeros((len(Mh), len(dcom), B))
        for m in range(len(Mh)):
            rs = rh[m] / ch[m]; rt = tau[m] * rh[m]
            rho = lambda r: 1 / ((r / rs) * (1 + r / rs) ** 2) * (rt ** 2 / (r ** 2 + rt ** 2)) ** 2
            rq = np.geomspace(1e-6, rh[m], 2000); m3 = np.trapezoid(4 * np.pi * rq ** 2 * rho(rq), rq)
            L = lgrid * 50 * rt
            Sig = Mh[m] / m3 * 2 * np.trapezoid(rho(np.sqrt(s_grid[:, None] ** 2 + L[None, :] ** 2)), L, axis=1)
            for ib, Rb in enumerate(R):
                d = dphys
                cosx = (s_grid[None, :] ** 2 + d[:, None] ** 2 - Rb ** 2) / (2 * s_grid[None, :] * d[:, None])
                Min = np.trapezoid(2 * np.arccos(np.clip(cosx, -1, 1)) * Sig[None, :] * s_grid[None, :], s_grid, axis=1)
                sc = np.sqrt(Rb ** 2 + d[:, None] ** 2 - 2 * Rb * d[:, None] * np.cos(ph_n)[None, :])
                Scirc = (np.interp(np.log(sc), np.log(s_grid), Sig) * ph_w[None, :]).sum(1) / np.pi
                DS[m, :, ib] = (Min / (np.pi * Rb ** 2) - Scirc) / 1e12
        wgt = (nM * bM * dlM)[:, None] * (2 * np.pi * dcom * wp)[None, :]
        T[iz] = np.trapezoid((wgt[:, :, None, None] * DS[:, :, :, None] * DS[:, :, None, :]).sum(0), dcom, axis=0)
        print(f"  T(z = {zz:.3f}) diag = {np.round(np.diag(T[iz]), 3)}  ({time.time() - t0:.0f} s)", flush=True)
    return T


def bias_table(zgrid):
    """Tinker+10 halo bias b_h(z, log10 M200c [Msun]) with the same pyccl set-up as t_corr (the bias multiplying T)."""
    import pyccl as ccl
    from destacking import lx
    lx.set_cosmology()
    import xlensing.cosmo as xc
    cosmo = xc.cosmology
    cc = ccl.Cosmology(Omega_c=cosmo.Om0 - 0.049, Omega_b=0.049, h=cosmo.H0.value / 100, sigma8=0.81, n_s=0.965)
    hbf = ccl.halos.HaloBiasTinker10(mass_def=ccl.halos.MassDef200c)
    lm = np.linspace(11.0, 16.5, 111)
    return zgrid, lm, np.array([hbf(cc, 10 ** lm, 1 / (1 + zz)) for zz in zgrid])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out")
    ap.add_argument("--zmin", type=float, default=0.04); ap.add_argument("--zmax", type=float, default=0.72); ap.add_argument("--nz", type=int, default=18)
    ap.add_argument("--grid", type=int, default=6, choices=[6, 8], help="fit grid: 6 bins (DES-like, real) or 8 (LSST-like)")
    a = ap.parse_args(); t0 = time.time(); RG = GRIDS[a.grid]; nb = len(RG)
    cgrid = np.geomspace(1.0, 30.0, 40); rsgrid = np.geomspace(0.01, 3.0, 80)
    Crel, mrel = crel_table(cgrid, rsgrid, RG)
    ev = np.linalg.eigvalsh(Crel.reshape(-1, nb, nb))
    print(f"Crel: {Crel.shape}, smallest eigenvalue/largest {ev[:, 0].min() / ev[:, -1].max():.1e}; mean ratio range "
          f"{mrel.min():.3f}-{mrel.max():.3f}; rms relative scatter per bin at c = 4, r_s = 0.3 Mpc: "
          f"{np.round(np.sqrt(np.diag(Crel[np.searchsorted(cgrid, 4.0), np.searchsorted(rsgrid, 0.3)])), 3)} ({time.time() - t0:.0f} s)", flush=True)
    zgrid = np.linspace(a.zmin, a.zmax, a.nz)
    T = t_corr(zgrid, RG, t0)
    bz, blm, bh = bias_table(zgrid)
    np.savez(a.out, lnc=np.log(cgrid), lnrs=np.log(rsgrid), Crel=Crel, mean_rel=mrel, zgrid=zgrid, T=T, radii=RG,
             bias_z=bz, bias_logM=blm, bias=bh,
             note="Crel(c200c, r_s [Mpc]) relative shape covariance; T(z) correlated-halo template [Msun/pc^2]^2; see docstring")
    print(f"wrote {a.out} ({time.time() - t0:.0f} s)")
