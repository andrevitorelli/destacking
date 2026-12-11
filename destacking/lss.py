"""Large-scale-structure covariance L(z) of individual Delta Sigma profiles (paper 1.1 revision).

Smooth model fitted to random points by paper_1_1/revision/lss_cov_wazp.py (eSCALE form):

    L_bb'(z) = s_b s_b' exp(-|ln R_b - ln R_b'| / lam),    s_b^2 = A [(1 + z) / 1.18]^q (R_b / 1.5 Mpc)^s,

in (Msun/pc^2)^2, response-corrected, before boost.  The redshift law is only trusted where it was measured: below
z_floor (the median redshift of the lowest measured redshift bin) L is held at its z_floor value instead of being
extrapolated (decision 2026-12-10; the WaZP fit has q ~ 5, which would fall to half the directly measured eSCALE value
at z = 0.2).
"""
import json
import os

import numpy as np

from destacking.paths import OUT_Y6

DEFAULT = os.path.join(OUT_Y6, "cov", "lss_wazp", "lss_cov_wazp.json")


def load(path=None):
    """Model parameters dict(lnA, q, s, lnlam, z_floor) from an lss_cov_wazp.py output (default: DEFAULT)."""
    J = json.load(open(path or DEFAULT))
    p = {k: float(J["params_f0"][k]) for k in ("lnA", "q", "s", "lnlam")}
    p["z_floor"] = float(J["z_floor"]) if "z_floor" in J else float(min(b["z_med"] for b in J["zbins"]))
    return p


def matrix(z, R, lnA, q, s, lnlam, z_floor=None):
    """L(z) for each lens redshift: array (N, B, B) at bin centres R (Mpc)."""
    z = np.atleast_1d(np.asarray(z, float))
    if z_floor is not None:
        z = np.maximum(z, z_floor)
    R = np.asarray(R, float)
    s2 = np.exp(lnA) * ((1 + z)[:, None] / 1.18) ** q * (R[None, :] / 1.5) ** s
    sd = np.sqrt(s2); rho = np.exp(-np.abs(np.log(R)[:, None] - np.log(R)[None, :]) / np.exp(lnlam))
    return sd[:, :, None] * sd[:, None, :] * rho[None]


def draw(z, R, params, rng):
    """One Gaussian realisation of the large-scale-structure noise per lens, (N, B)."""
    L = matrix(z, R, **params)
    return np.einsum("nab,nb->na", np.linalg.cholesky(L), rng.normal(size=(len(L), L.shape[1])))
