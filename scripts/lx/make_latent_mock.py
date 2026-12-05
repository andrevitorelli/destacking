"""Simulated p95 profiles for the miscentring model comparison (test 1, 2026-12-05).

Question: if the clusters really are a population of centred and offset haloes (latent miscentring, step B), does the
evidence prefer step B over the averaged-profile model?  And what does it give when the averaged model is the truth?

Each simulated data set keeps the real p95 clusters (redshift, flux, flux error, measured bins, shape noise, boost, L,
step-D intrinsic terms) and replaces the measured profiles by draws from the generative model of the conditional
likelihood p(DS | F_obs, detected, theta):
  1. grid mass k ~ w_ck(theta), the mass prior used by the fit (Tinker08 x L_X scatter x flux error x selection AB);
  2. truth "latent":   centred with probability 1 - f_mis, else offset R_off ~ Rayleigh(sigma_off), continuous, with the
                       exact offset profile at that R_off (offset_profiles.py), plus the two-halo term;
     truth "mean":     the averaged profile (1 - f_mis) cen + f_mis <mis>(sigma_off) + two-halo, as the --mis mean model;
  3. noise ~ N(0, C_ck), C_ck = shape noise x boost^2 + B L B + C_conc + c_ell C_ell + c_corr b T_corr (step D), in the measured
     bins only.  No shear-calibration or source-redshift shift (m = dz = 0).
The simulated profiles replace data_vectors (divided by the boost, as stored) in a copy of joint6.npz; every other input of
the fit is the real one.
usage: python make_latent_mock.py TRUTH(latent|mean) SEED OUTDIR [REAL_FITREADY]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_escale_sel as F
import offset_profiles as op
from destacking import lx

TRUTH, SEED, OUTD = sys.argv[1], int(sys.argv[2]), sys.argv[3]
REAL = sys.argv[4] if len(sys.argv) > 4 else F.M
assert TRUTH in ("latent", "mean")
# best fits of the real Y6 p95 data with the complete likelihood (report Tables stepB): latent and averaged miscentring
TRUE = {"latent": dict(alpha=-0.025, beta=1.385, gamma=0.24, sig_int=0.067, f_mis=0.80, sigma_off=0.134, c_corr=1.42, c_ell=2.60),
        "mean": dict(alpha=-0.048, beta=1.401, gamma=0.44, sig_int=0.067, f_mis=0.63, sigma_off=0.175, c_corr=1.42, c_ell=2.69)}[TRUTH]

F.OPT["lam_min"] = 5.0; F.COV["mode"] = "lssint"; F.MIS["mode"] = "mean"
data = F.load_real("p95"); J = F.Joint(data, "AB")
rng = np.random.default_rng(SEED)
w = F.weights(J.mp, J.x, TRUE); w = w / w.sum(1, keepdims=True)
k = np.array([rng.choice(len(F.GRID), p=wc) for wc in w])
N, B = J.d0.shape; c_ = np.arange(N)
if TRUTH == "latent":
    mis = rng.random(N) < TRUE["f_mis"]
    roff = TRUE["sigma_off"] * np.sqrt(-2 * np.log(rng.random(N)))
    mu = J.cen[c_, k].astype(float)
    lm = F.GRID[k]; cc = lx.diemer19_c200c(lm, J.x["z"]); rc = F.xc_cosmo().critical_density(J.x["z"]).to_value("Msun/Mpc3")
    for c in np.flatnonzero(mis):
        mu[c] = op.offset_tables(np.array([10 ** lm[c]]), np.array([cc[c]]), np.array([rc[c]]), np.asarray(data["joint"]["R"]),
                                 offs=[roff[c]])[0, 0]
    mu += J.th[c_, k]
    info = dict(miscentred=mis, r_off=np.where(mis, roff, 0.0))
else:
    mu = ((1 - TRUE["f_mis"]) * J.cen + TRUE["f_mis"] * F.mis_at(J.mis, TRUE["sigma_off"]) + J.th)[c_, k].astype(float)
    info = {}
C = J.Cb[:, 0] + J.Ic[c_, k] + TRUE["c_ell"] * J.Ie[c_, k] + TRUE["c_corr"] * J.bT[c_, k]
d = np.full((N, B), np.nan)
for c in range(N):
    m = np.flatnonzero(J.ok[c])
    d[c, m] = rng.multivariate_normal(mu[c, m], C[c][np.ix_(m, m)])

a = dict(np.load(f"{REAL}/joint6.npz", allow_pickle=True)); boost = np.load(f"{REAL}/boosts.npz")["boost6"]
idx = np.flatnonzero(data["keep"]); assert np.all(a["ids"][idx] == data["ids"])
dv = a["data_vectors"].copy()
dv[idx] = np.where(J.ok, d / boost[idx], dv[idx])
a["data_vectors"] = dv
os.makedirs(OUTD, exist_ok=True)
np.savez(f"{OUTD}/joint6.npz", **a)
for f in os.listdir(REAL):                                   # every other input: the real one
    if f != "joint6.npz" and not os.path.exists(f"{OUTD}/{f}"):
        os.symlink(os.path.join(os.path.abspath(REAL), f), f"{OUTD}/{f}")
np.savez(f"{OUTD}/truth.npz", truth=TRUTH, seed=SEED, k=k, logM=F.GRID[k], ids=data["ids"], **TRUE, **info)
print(f"{TRUTH} seed {SEED}: {N} clusters, log M median {np.median(F.GRID[k]):.2f}"
      + (f", miscentred {info['miscentred'].mean():.2f}, median R_off {np.median(info['r_off'][info['miscentred']]):.3f} Mpc" if info else "")
      + f"; chi2 of the draw about its mean / bins: {np.nansum([(d[c, J.ok[c]] - mu[c, J.ok[c]]) @ np.linalg.solve(C[c][np.ix_(np.flatnonzero(J.ok[c]), np.flatnonzero(J.ok[c]))], d[c, J.ok[c]] - mu[c, J.ok[c]]) for c in range(N)]) / J.ok.sum():.3f}")
print("wrote", OUTD)
