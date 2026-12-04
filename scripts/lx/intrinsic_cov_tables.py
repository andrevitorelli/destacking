"""Intrinsic covariance of individual Delta Sigma profiles at fixed mass, after Gruen et al. (2015), for the joint fit (step D, 2026-12-04).

For every cluster c of the sample and every mass M_k of the fit grid (fit_escale_sel.GRID, log10 M200c), on the joint-fit bins:

  C_conc[c,k]  covariance over a log-normal c200c scatter of 0.16 dex about Diemer & Joyce (2019) (Diemer & Kravtsov 2015),
               of the centred one-halo profile (same NFW code as the fit), 7 Gauss-Hermite nodes.  Amplitude fixed (c_conc = 1).
  C_ell[c,k]   covariance over halo shape and orientation (Gruen+15 Sec. 3.2.4): prolate NFW, r_e^2 = q^-2/3 (x^2+y^2) + q^4/3 z^2,
               q ~ N(0.6, 0.12) truncated to [0.1, 1], cos(alpha) uniform in [0, 1], normalised to M200c inside the sphere r200c.
               Projection of an ellipsoidal density: Sigma(X, Y) = Sigma_sph(zeta)/sqrt(a), zeta^2 = q1 Y^2 + (q1 q3/a) X^2,
               a = q1 sin^2 alpha + q3 cos^2 alpha, so the azimuthal average gives exactly
                   Delta Sigma_ell(R) = N(q, c)/sqrt(a) < Delta Sigma_sph(R h(phi)) >_phi,   h^2 = q1 sin^2 phi + (q1 q3/a) cos^2 phi.
               Computed as a relative covariance (analytic NFW, Wright & Brainerd 2000) times the fit's centred profile.
  T_corr[c]    correlated secondary haloes (Gruen+15 Sec. 3.2.3, eqs. 24-25): Poisson variance of haloes around the cluster,
                   C_corr = b(M_cl) T,  T_ij = int dM n(M) b(M) int 2 pi d dd w_p(d) DS_i(M, d) DS_j(M, d),
               with w_p the projected linear correlation function (comoving), Tinker08 n(M) and Tinker10 b(M) (200c, pyccl),
               BMO-truncated NFW haloes (tau from Gruen+15 eq. 11, in units of r200c here), DS_i(M, d) the azimuthally averaged
               Delta Sigma at bin centre R_i from a halo at projected offset d.  Tabulated on a z grid and interpolated.
  bias[c,k]    Tinker10 b(M_k, z_c), so that C_corr[c,k] = c_corr * bias[c,k] * T_corr[c].

The fit (fit_escale_sel.py --cov lssint) uses C_ck = N_c + B L B + C_conc + c_ell C_ell + c_corr bias T_corr, with c_ell and c_corr free.
The intrinsic terms are variations of the true Delta Sigma, so the boost does not multiply them (unlike L).
usage: python intrinsic_cov_tables.py [SAMPLE.fits] [JOINT6.npz] [OUT_DIR]
"""
import os
import sys
import time

import numpy as np
from astropy.table import Table
from scipy.interpolate import RegularGridInterpolator

from destacking import lx
lx.set_cosmology()
import xlensing.cosmo as xc
from destacking.model import _nfw_components

D = os.path.expanduser("~/destacking_data/lx_splus_erosita_des")
SAMPLE = sys.argv[1] if len(sys.argv) > 1 else f"{D}/y6/fitready/sample.fits"
J6 = sys.argv[2] if len(sys.argv) > 2 else f"{D}/y6/fitready/joint6.npz"
OUT = sys.argv[3] if len(sys.argv) > 3 else f"{D}/y6/intrinsic_cov"
os.makedirs(OUT, exist_ok=True)
GRID = np.linspace(11.8, 15.8, 61)          # = fit_escale_sel.GRID
SIG_LOGC = 0.16
cat = Table.read(SAMPLE); j6 = np.load(J6)
assert np.all(np.asarray(cat["ID"]) == j6["ids"]), "sample and joint6 must be in the same order"
z = np.asarray(cat["Z"], float); R = j6["radii"]; N, K, B = len(z), len(GRID), len(R)
cosmo = xc.cosmology
t0 = time.time()

# ── centred profiles (the fit's NFW code) and concentrations ────────────────
Z = np.repeat(z, K); LM = np.tile(GRID, N)
c_med = lx.diemer19_c200c(LM, Z)


def centred(c):
    Mx, cx = lx.to_xlensing_mass(10 ** LM, np.clip(c, 0.6, 39.0))
    cen, _ = _nfw_components(Z, Mx, cx, R, SIGMA_OFF=np.full(len(Z), 0.1), bin_nodes=0)
    return cen.reshape(N, K, B)


cen = centred(c_med)
xg, wg = np.polynomial.hermite_e.hermegauss(7); wg = wg / wg.sum()
P = np.array([centred(c_med * 10 ** (SIG_LOGC * x)) for x in xg])                       # (7,N,K,B)
mP = np.einsum("n,nckb->ckb", wg, P)
Cconc = np.einsum("n,nckb,nckd->ckbd", wg, P, P) - mP[..., :, None] * mP[..., None, :]
print(f"C_conc done ({time.time() - t0:.0f} s)", flush=True)

# ── halo shape and orientation: relative covariance on a (c, x) grid ─────────


def g_nfw(x):
    """Delta Sigma of an NFW halo in units of rho_s r_s (Wright & Brainerd 2000)."""
    x = np.where(np.abs(x - 1) < 1e-4, 1 + 1e-4, x)
    out = 4 / x ** 2 * np.log(x / 2) - 2 / (x ** 2 - 1)
    lo = x < 1
    s = np.sqrt(np.abs(1 - x ** 2)); t = np.sqrt(np.abs((1 - x) / (1 + x)))
    f = np.where(lo, np.arctanh(np.where(lo, t, 0)), np.arctan(np.where(lo, 0, t)))
    out += np.where(lo, 8 * f / (x ** 2 * s) + 4 * f / ((x ** 2 - 1) * s), 8 * f / (x ** 2 * s) + 4 * f / ((x ** 2 - 1) * s))
    return out


def mu(x):
    return np.log1p(x) - x / (1 + x)


qn, qw = np.polynomial.legendre.leggauss(12); qn = 0.55 + 0.45 * qn; qw = qw * np.exp(-0.5 * ((qn - 0.6) / 0.12) ** 2); qw /= qw.sum()
an, aw = np.polynomial.legendre.leggauss(8); an = 0.5 + 0.5 * an; aw = aw / aw.sum()            # cos(alpha) in [0, 1]
tn, tw = np.polynomial.legendre.leggauss(16); tn = 0.5 + 0.5 * tn; tw = tw / tw.sum()            # cos(theta) in [0, 1]
phi = (np.arange(32) + 0.5) * (np.pi / 2) / 32
cgrid = np.geomspace(1.0, 30.0, 40); lxg = np.linspace(np.log(0.01), np.log(50.0), 300)
x = np.exp(lxg)
ratios, wqa = [], []
for q, wq in zip(qn, qw):
    q1, q3 = q ** (-2 / 3), q ** (4 / 3)
    gth = np.sqrt(q1 * (1 - tn ** 2) + q3 * tn ** 2)
    Nq = mu(cgrid) / (np.sum(tw[None, :] * mu(cgrid[:, None] * gth[None, :]) / gth[None, :] ** 3, 1))    # (C,) mass in r200c sphere
    for ca, wa in zip(an, aw):
        a = q1 * (1 - ca ** 2) + q3 * ca ** 2
        h = np.sqrt(q1 * np.sin(phi) ** 2 + (q1 * q3 / a) * np.cos(phi) ** 2)
        dse = g_nfw(x[:, None] * h[None, :]).mean(1) / np.sqrt(a)                                    # (X,)
        ratios.append(Nq[:, None] * (dse / g_nfw(x))[None, :]); wqa.append(wq * wa)                 # (C,X)
ratios = np.array(ratios); wqa = np.array(wqa)                                                      # (Q,C,X)
assert abs(np.einsum("q,qcx->cx", wqa, ratios).mean() - 1) < 0.3
# q = 1 check: N = 1, a = 1, h = 1 -> ratio exactly 1
print(f"  g_nfw(1) = {g_nfw(np.array([1.0]))[0]:.4f} (exact 10/3 + 4 ln 0.5 = {10 / 3 + 4 * np.log(0.5):.4f}); "
      f"mean ratio over (q, alpha) at c = 4: {np.round(np.interp(np.log([0.1, 1, 10]), lxg, np.einsum('q,qcx->cx', wqa, ratios)[np.searchsorted(cgrid, 4.0)]), 3)}")
Mx_c = 10 ** LM
r200 = (3 * Mx_c / (4 * np.pi * 200 * cosmo.critical_density(Z).to_value("Msun/Mpc3"))) ** (1 / 3)       # physical Mpc
xs = (R[None, :] * c_med[:, None] / r200[:, None])                                                 # (NK,B) R / r_s
pts_c = np.clip(np.log(np.clip(c_med, 1.0, 30.0)), np.log(cgrid[0]), np.log(cgrid[-1]))
pts_x = np.clip(np.log(xs), lxg[0], lxg[-1])
rel = np.empty((len(wqa), N * K, B))
for i in range(len(wqa)):
    f = RegularGridInterpolator((np.log(cgrid), lxg), ratios[i])
    rel[i] = f(np.column_stack([np.repeat(pts_c, B), pts_x.ravel()])).reshape(N * K, B)
mr = np.einsum("q,qnb->nb", wqa, rel)
Crel = np.einsum("q,qnb,qnd->nbd", wqa, rel, rel) - mr[:, :, None] * mr[:, None, :]
cf = cen.reshape(N * K, B)
Cell = (Crel * cf[:, :, None] * cf[:, None, :]).reshape(N, K, B, B)
rho_s = Mx_c / (4 * np.pi * (r200 / c_med) ** 3 * mu(c_med))
ana = rho_s[:, None] * (r200 / c_med)[:, None] * g_nfw(xs) / 1e12
okc = np.isfinite(c_med)
print(f"  check: analytic NFW (200c) / fit's centred profile, median per bin: {np.round(np.nanmedian(ana[okc] / cf[okc], 0), 3)}")
print(f"C_ell done ({time.time() - t0:.0f} s)", flush=True)

# ── correlated haloes: template T(z) on a z grid ─────────────────────────────
import pyccl as ccl
h0 = cosmo.H0.value / 100; Om, Ob = cosmo.Om0, 0.049
cc = ccl.Cosmology(Omega_c=Om - Ob, Omega_b=Ob, h=h0, sigma8=0.81, n_s=0.965)
md = ccl.halos.MassDef200c
hmf = ccl.halos.MassFuncTinker08(mass_def=md); hbf = ccl.halos.HaloBiasTinker10(mass_def=md)
lMh = np.linspace(11.0, 15.5, 28); Mh = 10 ** lMh; dlM = lMh[1] - lMh[0]
zgrid = np.linspace(z.min() - 0.005, z.max() + 0.005, 6)
dcom = np.geomspace(0.002, 20.0, 600)                                  # comoving offsets [Mpc]; fine: DS(d) steps at d = R_b
s_grid = np.geomspace(1e-4, 60.0, 500)
pp = np.polynomial.legendre.leggauss(256); ph_n = 0.5 * np.pi * (pp[0] + 1); ph_w = 0.5 * np.pi * pp[1]
T = np.empty((len(zgrid), B, B))
for iz, zz in enumerate(zgrid):
    a_ = 1 / (1 + zz)
    nM = hmf(cc, Mh, a_); bM = hbf(cc, Mh, a_)                      # dn/dlog10M [Mpc^-3 comoving], bias
    rr = np.geomspace(0.01, 400.0, 3000); xi = ccl.correlation_3d(cc, r=rr, a=a_)
    lg = np.geomspace(1e-3, 300.0, 1500)
    wp = np.array([2 * np.trapezoid(np.interp(np.sqrt(d ** 2 + lg ** 2), rr, xi), lg) for d in dcom])
    nu = 1.686 / ccl.sigmaM(cc, Mh, a_)
    tau = np.where(nu <= 3.7, 3.85 - 0.73 * nu, 1.15)
    ch = lx.diemer19_c200c(lMh, np.full_like(lMh, zz)); ch = np.where(np.isfinite(ch), ch, 4.0)
    rh = (3 * Mh / (4 * np.pi * 200 * cosmo.critical_density(zz).to_value("Msun/Mpc3"))) ** (1 / 3)
    dphys = dcom * a_
    DS = np.zeros((len(Mh), len(dcom), B))
    lgrid = np.geomspace(1e-5, 1.0, 600)
    for m in range(len(Mh)):
        rs = rh[m] / ch[m]; rt = tau[m] * rh[m]
        rho = lambda r: 1 / ((r / rs) * (1 + r / rs) ** 2) * (rt ** 2 / (r ** 2 + rt ** 2)) ** 2
        rq = np.geomspace(1e-6, rh[m], 2000); m3 = np.trapezoid(4 * np.pi * rq ** 2 * rho(rq), rq)
        rho_s = Mh[m] / m3
        L = lgrid * 50 * rt
        Sig = rho_s * 2 * np.trapezoid(rho(np.sqrt(s_grid[:, None] ** 2 + L[None, :] ** 2)), L, axis=1)   # Msun/Mpc^2
        for ib, Rb in enumerate(R):
            d = dphys
            # mass of the offset halo inside the circle of radius Rb about the cluster centre
            cosx = (s_grid[None, :] ** 2 + d[:, None] ** 2 - Rb ** 2) / (2 * s_grid[None, :] * d[:, None])
            psi = np.arccos(np.clip(cosx, -1, 1))
            Min = np.trapezoid(2 * psi * Sig[None, :] * s_grid[None, :], s_grid, axis=1)
            sc = np.sqrt(Rb ** 2 + d[:, None] ** 2 - 2 * Rb * d[:, None] * np.cos(ph_n)[None, :])
            Scirc = (np.interp(np.log(sc), np.log(s_grid), Sig) * ph_w[None, :]).sum(1) / np.pi
            DS[m, :, ib] = (Min / (np.pi * Rb ** 2) - Scirc) / 1e12                               # Msun/pc^2
    wgt = (nM * bM * dlM)[:, None] * (2 * np.pi * dcom * wp)[None, :]                             # per (M, d), d in comoving
    integrand = wgt[:, :, None, None] * DS[:, :, :, None] * DS[:, :, None, :]
    T[iz] = np.trapezoid(integrand.sum(0), dcom, axis=0)
    print(f"  T(z = {zz:.3f}) diag = {np.round(np.diag(T[iz]), 3)}  ({time.time() - t0:.0f} s)", flush=True)
Tc = np.array([[np.interp(zc, zgrid, T[:, i, k]) for i in range(B) for k in range(B)] for zc in z]).reshape(N, B, B)
bias = np.array([hbf(cc, 10 ** GRID, 1 / (1 + zc)) for zc in z])                                 # (N,K)

for nm, C in (("C_conc", Cconc), ("C_ell", Cell)):
    ev = np.linalg.eigvalsh(C.reshape(-1, B, B).astype(float))
    print(f"{nm}: smallest eigenvalue / largest over all (c,k): {ev[:, 0].min() / ev[:, -1].max():.1e}")
print(f"T_corr: eigenvalues at z = {zgrid[2]:.3f}: {np.round(np.linalg.eigvalsh(T[2]), 4)}")
np.savez_compressed(f"{OUT}/intrinsic_tables.npz", ids=np.asarray(cat["ID"]), z=z, grid=GRID, radii=R,
                    C_conc=Cconc.astype(np.float32), C_ell=Cell.astype(np.float32), T_corr=Tc, bias=bias, cen=cen.astype(np.float32),
                    zgrid=zgrid, T_zgrid=T, sig_logc=SIG_LOGC,
                    note="Gruen+15 shapes in Delta Sigma [Msun/pc^2]^2; C_corr = c_corr * bias * T_corr; see module docstring")
print(f"wrote {OUT}/intrinsic_tables.npz ({time.time() - t0:.0f} s)")
