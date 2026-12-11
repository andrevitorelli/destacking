"""Effect of the neglected cross-cluster shape-noise covariance on parameter errors (paper 1.1 revision, 2026-12-11).

The likelihood treats clusters as independent (block-diagonal covariance C_bd).  For parameters entering linearly
through derivative vectors G_i (B x P per cluster), the block-diagonal estimator has assumed covariance F^-1,
F = sum_i G_i^T C_ii^-1 G_i, and true covariance F^-1 K F^-1 with

    K = F + sum_{pairs i<j} (V_i^T C_ij V_j + V_j^T C_ji V_i),   V_i = C_ii^-1 G_i,

C_ij the cross-cluster covariance (cross_cov_wazp.py, shared sources).  sqrt(diag(F^-1 K F^-1) / diag(F^-1)) is the
factor by which ignoring the cross terms understates each error.  Neglected covariance does not bias the estimator
(its mean is unchanged); it only misstates the errors.

Cross terms: the shared-source shape noise (always); plus either an upper bound on shared large-scale structure
(--lss-bound: perfectly correlated LSS for every overlapping pair) or its measurement from random-point pairs
(--lss-pairs, lss_cross_wazp.py), with a bootstrap over the random placements.  Shape-noise terms are divided by the
square of the clusters' metadetect response, as the profiles; L and the LSS cross terms are measured response-corrected.
Per-cluster covariance C_ii: shape noise (measurement sums) + LSS (destacking.lss, the WaZP random-point model), the
conservative case; --intrinsic adds c_ell C_ell + c_corr b_h T (destacking.latent tables), which enlarges the diagonal
blocks and so shrinks the relative effect.  Derivatives: the engine's centred bin-averaged NFW + two-halo profile at
each cluster's mass from the mean M-lambda relation and concentration from the c-M relation (sim_y6.TRUTH values; the
derivatives only set the weighting).  Parameters: common log M shift (normalisation), mass redshift slope (b_z-like),
common log c shift (c0), log c slope with mass (alpha_cm-like), log c slope with the gap (gamma_cm-like).
Bins with fewer than MIN_SRC sources are unmeasured, as in the analysis.

usage: python cross_cov_impact.py [--cross NPZ] [--sample FITS] [--meas DIR] [--lss-bound | --lss-pairs NPZ [--nboot 200]]
                                  [--intrinsic] [--c-ell 2.7] [--c-corr 1.4]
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
ap.add_argument("--lss-pairs", default=None, help="lss_cross_wazp.py output: add the measured LSS cross-covariance")
ap.add_argument("--nboot", type=int, default=200, help="bootstrap over random placements (with --lss-pairs)")
ap.add_argument("--intrinsic", action="store_true"); ap.add_argument("--c-ell", type=float, default=2.7); ap.add_argument("--c-corr", type=float, default=1.4)
a = ap.parse_args()

X = np.load(a.cross); T = Table.read(a.sample); L = np.load(f"{a.meas}/lenses.npz"); c = L["type"] == 0
assert np.all(L["id"][c] == T["ID"]), "sample and measurement cluster order differ"
SS = np.load(f"{a.meas}/sums.npz"); S6 = SS["s6_noshear"][c]
# metadetect response of the clusters' sources (all clusters and bins), as lss_cov_wazp.resp: the profiles, and so the
# shape-noise terms, are divided by it; L and the LSS cross terms are measured response-corrected
tot = lambda v: SS[f"s6_{v}"][c].sum(axis=(0, 2)); rr = lambda v: tot(v)[1] / tot(v)[0]
RESP = 0.5 * ((rr("1p") - rr("1m")) + (rr("2p") - rr("2m"))) / 0.02
z = np.asarray(T["Z"], float); l = np.log10(np.asarray(T["NGALS"], float)); dm = np.asarray(T["DELTA_M_I"], float)
N = len(z); B = 6; R = np.logspace(-0.6, 0.6, 6); s2 = float(X["sigma_e2"])
meas = (S6[:, 0] >= MIN_SRC) & (S6[:, 1] > 0)
with np.errstate(invalid="ignore", divide="ignore"):
    var = s2 * S6[:, 4] / S6[:, 1] ** 2 / RESP ** 2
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
Cij = s2 * X["X"] / (S6[I, 1][:, :, None] * S6[J, 1][:, None, :]) / RESP ** 2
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
boot = None
if a.lss_pairs:
    # measured LSS cross term per overlapping pair: < t_A t_B^T > - < x_A x_B^T > over the random placements (bins with
    # >= MIN_SRC sources in both), minus the product of the global mean random profiles; added to the shared shape noise
    Q = np.load(a.lss_pairs); Ip, Jp = Q["i"], Q["j"]; Aq, Bq, okq = Q["A"], Q["B"], Q["ok"]
    mA = (Aq[:, :, 0] >= MIN_SRC) & (Aq[:, :, 1] > 0) & okq[:, :, None]; mB = (Bq[:, :, 0] >= MIN_SRC) & (Bq[:, :, 1] > 0) & okq[:, :, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        tA, xA = (np.where(mA, Aq[:, :, k] / Aq[:, :, 1], 0.0) / RESP for k in (2, 3))
        tB, xB = (np.where(mB, Bq[:, :, k] / Bq[:, :, 1], 0.0) / RESP for k in (2, 3))
    mt_b = np.array([np.r_[tA[..., b][mA[..., b]], tB[..., b][mB[..., b]]].mean() for b in range(B)])
    prod = (np.einsum("pka,pkb->pkab", tA - mt_b * mA, tB - mt_b * mB) - np.einsum("pka,pkb->pkab", xA, xB))   # (P, K, B, B)
    mm = np.einsum("pka,pkb->pkab", mA.astype(float), mB.astype(float))
    def lss_cij(wk):
        num = np.einsum("pk,pkab->pab", wk, prod); den = np.einsum("pk,pkab->pab", wk, mm)
        return np.where(den > 0, num / np.maximum(den, 1), 0.0)
    key = dict(zip(zip(X["i"], X["j"]), Cij))
    Csn_p = np.array([key.get((i, j), np.zeros((B, B))) for i, j in zip(Ip, Jp)])
    msk = meas[Ip][:, :, None] & meas[Jp][:, None, :]
    def factors(wk):
        Cx = np.where(msk, Csn_p + lss_cij(wk), 0.0)
        Kx_ = np.einsum("nap,nab,nbq->pq", V[Ip], Cx, V[Jp]); K_ = F + Kx_ + Kx_.T; Fi_ = np.linalg.inv(F); Ct_ = Fi_ @ K_ @ Fi_
        return np.sqrt(np.diag(Ct_) / np.diag(Fi_)), np.sqrt(np.diag(K_) / np.diag(F))
    w1 = np.ones(okq.shape); fj, f1 = factors(w1)
    rng = np.random.default_rng(1); Kp = okq.shape[1]
    def bw():
        wk = np.zeros(okq.shape); np.add.at(wk, (np.arange(len(Ip))[:, None], rng.integers(0, Kp, okq.shape)), 1.0); return wk
    bs = [factors(bw()) for _ in range(a.nboot)]
    boot = (np.std([b_[0] for b_ in bs], 0), np.std([b_[1] for b_ in bs], 0))
    I, J = Ip, Jp
    print(f"measured LSS cross terms: {len(Ip)} pairs x {Kp} placements ({okq.mean():.3f} found); mean random profile per bin {np.round(mt_b, 3)}")
    Kfac = (fj, f1)
else:
    Kx = np.einsum("nap,nab,nbq->pq", V[I], Cij, V[J]); K = F + Kx + Kx.T
    Fi = np.linalg.inv(F); Ct = Fi @ K @ Fi
    Kfac = (np.sqrt(np.diag(Ct) / np.diag(Fi)), np.sqrt(np.diag(K) / np.diag(F)))
print(f"{N} clusters, {len(I)} pairs; response {RESP:.4f}; cross terms: shared shape noise"
      + (" + perfectly-correlated LSS bound" if a.lss_bound else "") + (" + measured LSS (random pairs)" if a.lss_pairs else "")
      + "; per-cluster covariance: shape noise + LSS" + (f" + intrinsic (c_ell {a.c_ell}, c_corr {a.c_corr})" if a.intrinsic else ""))
for title, k_ in (("all five parameters fitted jointly", 0), ("one parameter at a time", 1)):
    print(f"error understatement factor sqrt(true/assumed variance), {title}:")
    for k, n in enumerate(names):
        print(f"  {n:18s} {Kfac[k_][k]:.4f}" + (f" +- {boot[k_][k]:.4f} (bootstrap over placements)" if boot is not None else ""))
