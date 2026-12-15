"""NFW Delta Sigma around a point offset from the halo centre, for the latent miscentring of the joint fit (step B, 2026-12-04).

For a halo of scale radius r_s and density rho_s, centred at projected distance R_off from the lensing centre, the
azimuthally averaged Delta Sigma at radius R is exact:
    DS(R | R_off) = M_in(R; R_off) / (pi R^2) - <Sigma>_circle(R; R_off),
    M_in = int 2 psi(s) Sigma(s) s ds   (2 psi(s): arc of the circle of radius s about the halo inside the circle of radius R),
    <Sigma>_circle = (1/pi) int_0^pi Sigma(sqrt(R^2 + R_off^2 - 2 R R_off cos phi)) dphi,
with Sigma(s) = rho_s r_s sigma(s / r_s) the projected NFW profile (Wright & Brainerd 2000).  In units of rho_s r_s this is a
function F(x, y) of x = R / r_s and y = R_off / r_s only; it is tabulated once (cached) and scaled per cluster and mass.
The masses and concentrations follow the fit (M200c, Diemer & Joyce 2019); the analytic 200c NFW reproduces the fit's
centred profiles (intrinsic_cov_tables.py check), and F(x, y -> 0) is the centred profile.

The offset grid OFFS (log-spaced) with cells bounded by geometric midpoints (first edge 0, last infinity) carries Rayleigh
weights p_o(sigma_off) = exp(-e_o^2 / 2 sigma^2) - exp(-e_{o+1}^2 / 2 sigma^2), exact in normalisation for any sigma_off.
"""
import os

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from destacking.paths import DATA_ROOT

OFFS = np.geomspace(0.005, 6.0, 48)                                            # offset nodes [Mpc]: <~1% of the centred signal vs a 300-node grid
_E = np.r_[0.0, np.sqrt(OFFS[1:] * OFFS[:-1]), np.inf]                         # cell edges
CACHE = os.environ.get("OFFSET_TABLE", os.path.join(DATA_ROOT, "cache", "offset_profile_table.npz"))   # built on first use


def rayleigh_weights(sigma):
    """Probabilities of the offset cells for a Rayleigh distribution of scale sigma (sum to 1 over the last axis):
    (O,) for a scalar sigma, (..., O) for an array of scales."""
    c = np.exp(-0.5 * (_E / np.asarray(sigma, float)[..., None]) ** 2)
    return c[..., :-1] - c[..., 1:]


def sigma_nfw(x):
    """Projected NFW density in units of rho_s r_s."""
    x = np.asarray(x, float); out = np.full_like(x, 2 / 3)
    lo, hi = x < 1 - 1e-6, x > 1 + 1e-6
    out[lo] = 2 / (x[lo] ** 2 - 1) * (1 - np.arccosh(1 / x[lo]) / np.sqrt(1 - x[lo] ** 2))
    out[hi] = 2 / (x[hi] ** 2 - 1) * (1 - np.arccos(1 / x[hi]) / np.sqrt(x[hi] ** 2 - 1))
    return out


def _build(lx_=np.linspace(np.log(0.01), np.log(300.0), 170), ly=np.linspace(np.log(1e-3), np.log(300.0), 170)):
    t = np.geomspace(1e-6, 2000.0, 6000); st = sigma_nfw(t)
    gl, gw = np.polynomial.legendre.leggauss(512); ph = 0.5 * np.pi * (gl + 1); pw = 0.5 * np.pi * gw
    F = np.empty((len(lx_), len(ly)))
    for i, X in enumerate(np.exp(lx_)):
        Y = np.exp(ly)[:, None]
        cosx = (t[None, :] ** 2 + Y ** 2 - X ** 2) / (2 * t[None, :] * Y)
        Min = np.trapezoid(2 * np.arccos(np.clip(cosx, -1, 1)) * st[None, :] * t[None, :], t, axis=1)
        sc = np.sqrt(X ** 2 + Y ** 2 - 2 * X * Y * np.cos(ph)[None, :])
        circ = (np.interp(np.log(np.maximum(sc, 1e-6)), np.log(t), st) * pw[None, :]).sum(1) / np.pi
        F[i] = Min / (np.pi * X ** 2) - circ
    return lx_, ly, F


def table():
    """The offset-profile table (ln x grid, ln y grid, F(x, y) in units of rho_s r_s), loaded from CACHE or built and cached
    on first use (a few minutes)."""
    if os.path.exists(CACHE):
        d = np.load(CACHE); return d["lx"], d["ly"], d["F"]
    lx_, ly, F = _build()
    np.savez(CACHE, lx=lx_, ly=ly, F=F)
    return lx_, ly, F


def offset_tables(M200c, c200c, rho_crit, R, offs=OFFS):
    """(O, P, B) Delta Sigma [Msun/pc^2] for P haloes (M200c [Msun], c200c, rho_crit(z) [Msun/Mpc^3]) at radii R [Mpc]
    when the lensing centre is offset by each of offs [Mpc]."""
    lx_, ly, F = table()
    f = RegularGridInterpolator((lx_, ly), F, bounds_error=False, fill_value=None)
    mu = np.log1p(c200c) - c200c / (1 + c200c)
    r200 = (3 * M200c / (4 * np.pi * 200 * rho_crit)) ** (1 / 3); rs = r200 / c200c
    rho_s = M200c / (4 * np.pi * rs ** 3 * mu)
    x = np.clip(np.log(R[None, :] / rs[:, None]), lx_[0], lx_[-1])                     # (P,B)
    out = np.empty((len(offs), len(M200c), len(R)), np.float32)
    for o, Ro in enumerate(offs):
        y = np.clip(np.log(Ro / rs), ly[0], ly[-1])[:, None] * np.ones_like(x)
        out[o] = f(np.column_stack([x.ravel(), y.ravel()])).reshape(x.shape) * (rho_s * rs)[:, None] / 1e12
    return out
