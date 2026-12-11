"""Effect of the neglected cross-cluster shape-noise covariance on parameter errors (paper 1.1 revision, 2026-12-11).

The likelihood treats clusters as independent (block-diagonal covariance C_bd).  For parameters entering linearly
through derivative vectors G_i (B x P per cluster), the block-diagonal estimator has assumed covariance F^-1,
F = sum_i G_i^T C_ii^-1 G_i, and true covariance F^-1 K F^-1 with

    K = F + sum_{pairs i<j} (V_i^T C_ij V_j + V_j^T C_ji V_i),   V_i = C_ii^-1 G_i,

C_ij the cross-cluster covariance (cross_cov_wazp.py, shared sources).  sqrt(diag(F^-1 K F^-1) / diag(F^-1)) is the
factor by which ignoring the cross terms understates each error.  Neglected covariance does not bias the estimator
(its mean is unchanged); it only misstates the errors.

Per-cluster covariance C_ii: shape noise (measurement sums) + LSS (destacking.lss, the WaZP random-point model), the
conservative case; --intrinsic adds c_ell C_ell + c_corr b_h T (destacking.latent tables), which enlarges the diagonal
blocks and so shrinks the relative effect.  Derivatives: the engine's centred bin-averaged NFW + two-halo profile at
each cluster's mass from the mean M-lambda relation and concentration from the c-M relation (sim_y6.TRUTH values; the
derivatives only set the weighting).  Parameters: common log M shift (normalisation), mass redshift slope (b_z-like),
common log c shift (c0), log c slope with mass (alpha_cm-like), log c slope with the gap (gamma_cm-like).
Bins with fewer than MIN_SRC sources are unmeasured, as in the analysis.

usage: python cross_cov_impact.py [--cross NPZ] [--sample FITS] [--meas DIR] [--intrinsic] [--c-ell 2.7] [--c-corr 1.4]
"""
import argparse
import os
import sys

import numpy as np
from astropy.table import Table

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from destacking import latent as E  # noqa: E402
from destacking import lss  # noqa: E402
from destacking.paths import OUT_Y6  # noqa: E402
from sim_y6 import TRUTH, MIN_SRC, ZP, DM_C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cross", default=os.path.join(OUT_Y6, "cov", "cross", "cross_sn.npz"))
ap.add_argument("--sample", default=os.path.join(OUT_Y6, "cov", "wazp_sample_y6.fits"))
ap.add_argument("--meas", default=os.path.join(OUT_Y6, "cov", "wazp"))
ap.add_argument("--lss-bound", action="store_true", help="add the perfectly-correlated LSS upper bound for overlapping pairs")
ap.add_argument("--intrinsic", action="store_true"); ap.add_argument("--c-ell", type=float, default=2.7); ap.add_argument("--c-corr", type=float, default=1.4)
a = ap.parse_args()

X = np.load(a.cross); T = Table.read(a.sample); L = np.load(f"{a.meas}/lenses.npz"); c = L["type"] == 0
assert np.all(L["id"][c] == T["ID"]), "sample and measurement cluster order differ"
S6 = np.load(f"{a.meas}/sums.npz")["s6_noshear"][c]
z = np.asarray(T["Z"], float); l = np.log10(np.asarray(T["NGALS"], float)); dm = np.asarray(T["DELTA_M_I"], float)
N = len(z); B = 6; R = np.logspace(-0.6, 0.6, 6); s2 = float(X["sigma_e2"])
meas = (S6[:, 0] >= MIN_SRC) & (S6[:, 1] > 0)
with np.errstate(invalid="ignore", divide="ignore"):
    var = s2 * S6[:, 4] / S6[:, 1] ** 2
C = np.zeros((N, B, B)); C[:, np.arange(B), np.arange(B)] = np.where(meas, var, 0.0)
C += lss.matrix(z, R, **lss.load())

# model profiles and derivatives
t = TRUTH; e = 0.81 / np.sqrt(10 ** l) / np.log(10)
eng = E.Engine(z, l, e, dm, R, np.zeros((N, B)), np.tile(np.eye(B), (N, 1, 1)), K=4, binavg=4,
               intr=os.path.join(OUT_Y6, "cov", "intrinsic_wazp.npz"))
lzz = eng.lzz
logM = E.MP + (l - t["a"] - t["b_z"] * lzz) / t["b"]
lc = t["c0"] + t["alpha_cm"] * (logM - E.MP) + t["beta_cm"] * lzz + t["gamma_cm"] * (dm - DM_C)


def prof(lm, lcc):
    p = dict(t); p["c0"] = lcc[:, None] - t["alpha_cm"] * (lm[:, None] - E.MP) - t["beta_cm"] * lzz[:, None] - t["gamma_cm"] * dm[:, None]
    mu, _ = eng.profiles(p, lm[:, None], slice(0, N), np.full((N, 1), 1e-4))
    return np.asarray(mu[:, 0, 0, :], float), eng._aux


h = 0.02
dM = (prof(logM + h, lc)[0] - prof(logM - h, lc)[0]) / (2 * h)
dC = (prof(logM, lc + h)[0] - prof(logM, lc - h)[0]) / (2 * h)
if a.intrinsic:
    _, (lnc, lnrs, cen) = prof(logM, lc)
    cr = eng.crel(lnc, lnrs).reshape(N, B, B).astype(float); cen = np.asarray(cen[:, 0], float)
    C += a.c_ell * cr * cen[:, :, None] * cen[:, None, :] + a.c_corr * eng.bh(z, logM)[:, None, None] * eng.Tc.astype(float)
names = ["logM shift", "mass z-slope", "log c shift", "log c mass slope", "log c gap slope"]
G = np.stack([dM, dM * lzz[:, None], dC, dC * (logM - E.MP)[:, None], dC * (dm - DM_C)[:, None]], axis=2)   # (N, B, P)
P = G.shape[2]

# block-diagonal Fisher and V_i on measured bins
V = np.zeros_like(G); F = np.zeros((P, P))
for i in range(N):
    m = meas[i]
    if not m.any():
        continue
    Ci = C[i][np.ix_(m, m)]; Vi = np.linalg.solve(Ci, G[i][m]); V[i][m] = Vi; F += G[i][m].T @ Vi
I, J = X["i"], X["j"]
Cij = s2 * X["X"] / (S6[I, 1][:, :, None] * S6[J, 1][:, None, :])
Cij = np.where(meas[I][:, :, None] & meas[J][:, None, :], np.nan_to_num(Cij), 0.0)
if a.lss_bound:
    # upper bound on the shared line-of-sight structure: LSS noise of every overlapping pair perfectly correlated,
    # C_ij^LSS = L_i^1/2 L_j^1/2 (symmetric square roots), on top of the shared shape noise.  Pairs of all
    # overlapping discs, also those without shared sources.
    Lm = lss.matrix(z, R, **lss.load()); w_, U = np.linalg.eigh(Lm); Lh = np.einsum("nab,nb,ncb->nac", U, np.sqrt(np.maximum(w_, 0)), U)
    from cross_cov_wazp import overlapping_pairs
    pr = overlapping_pairs(X["ra"], X["dec"], z); I, J = pr.min(1), pr.max(1)
    Csn = dict(zip(zip(X["i"], X["j"]), Cij))
    Cij = np.array([Csn.get((i, j), np.zeros((B, B))) for i, j in zip(I, J)]) + np.einsum("nab,nbc->nac", Lh[I], Lh[J])
    Cij = np.where(meas[I][:, :, None] & meas[J][:, None, :], Cij, 0.0)
Kx = np.einsum("nap,nab,nbq->pq", V[I], Cij, V[J]); K = F + Kx + Kx.T
Fi = np.linalg.inv(F); Ct = Fi @ K @ Fi
print(f"{N} clusters, {len(I)} pairs; cross terms: shared shape noise" + (" + perfectly-correlated LSS bound" if a.lss_bound else "")
      + "; per-cluster covariance: shape noise + LSS" + (f" + intrinsic (c_ell {a.c_ell}, c_corr {a.c_corr})" if a.intrinsic else ""))
print("error understatement factor sqrt(true/assumed variance), all five parameters fitted jointly:")
for k, n in enumerate(names):
    print(f"  {n:18s} {np.sqrt(Ct[k, k] / Fi[k, k]):.4f}")
print("one parameter at a time:")
for k, n in enumerate(names):
    print(f"  {n:18s} {np.sqrt(K[k, k] / F[k, k]):.4f}")
