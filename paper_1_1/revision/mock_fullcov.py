"""Full-covariance data-vector mock on a sim_y6.py realisation (paper 1.1 revision, 2026-12-11).

Same clusters as the realisation (true mass, concentration, centring state and offset; real redshifts, richnesses,
gaps, selection, per-cluster shape noise and dz response), but the profile is the likelihood's own model and the noise
is drawn from exactly the covariance the likelihood assumes:

    d = (1 + m_shear)(1 + r_cb dz_src) mu(M, c, R_off) + N(0, C_c),
    C_c = N_c (the realisation's shape noise) + L(z_c) + c_ell C_ell(M, c) + c_corr b_h(M, z_c) T(z_c),

with mu the engine's bin-averaged one-halo + two-halo profile (destacking.latent).  A fit of this mock tests the
likelihood and the inference alone: no triaxial haloes, no catalogue-level measurement.  A bias here is a bias of the
likelihood.
usage: python mock_fullcov.py SIM_NPZ OUT_NPZ [--seed 99] [--c-ell 2.7] [--c-corr 1.4] [--m-shear 0.005] [--dz-src 0.01]
       [--lss JSON] [--intr NPZ]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from destacking import latent as E  # noqa: E402
from destacking import lss  # noqa: E402
from destacking.paths import OUT_Y6  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("sim"); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=99)
ap.add_argument("--c-ell", type=float, default=2.7); ap.add_argument("--c-corr", type=float, default=1.4)
ap.add_argument("--m-shear", type=float, default=0.005); ap.add_argument("--dz-src", type=float, default=0.01)
ap.add_argument("--lss", default=None); ap.add_argument("--intr", default=None); ap.add_argument("--binavg", type=int, default=4)
a = ap.parse_args()
x = dict(np.load(a.sim, allow_pickle=True)); N = len(x["z"]); R = x["R"]; B = len(R)
assert "rdz" in x, "realisation has no rdz (made before 2026-12-10): rerun its lensing stage"
truth = json.loads(str(x["truth"])); intr = a.intr or os.path.join(OUT_Y6, "cov", "intrinsic_wazp.npz"); lssp = lss.load(a.lss)
rng = np.random.default_rng([20261211, a.seed])

# true profile: the engine's model at each cluster's true (M, c, R_off); c0 carries the cluster's own concentration
eng = E.Engine(x["z"], x["l"], x["e"], x["dm"], R, np.zeros((N, B)), np.tile(np.eye(B), (N, 1, 1)), K=4, binavg=a.binavg, intr=intr)
p = dict(truth)
p["c0"] = x["lc"][:, None] - truth["alpha_cm"] * (x["logM"][:, None] - E.MP) - truth["beta_cm"] * eng.lzz[:, None] - truth["gamma_cm"] * x["dm"][:, None]
mu, _ = eng.profiles(p, x["logM"][:, None], slice(0, N), np.maximum(x["roff"], 1e-4)[:, None])
lnc, lnrs, cen = eng._aux
mis = x["mis"].astype(bool)
mu_t = np.where(mis[:, None], mu[:, 0, 1, :], mu[:, 0, 0, :]).astype(float)
ok = np.isfinite(x["d"])
mu_t = mu_t * (1 + a.m_shear) * (1 + x["rdz"] * a.dz_src)

# covariance at the truth (unmeasured bins: drawn but masked afterwards)
C_true = np.where(ok[:, :, None] & ok[:, None, :], x["C"], 0.0)
C_true[:, np.arange(B), np.arange(B)] = np.where(ok, x["C"][:, np.arange(B), np.arange(B)], 1.0)
C_true = C_true + lss.matrix(x["z"], R, **lssp)
cr = eng.crel(lnc, lnrs).reshape(N, B, B).astype(float); cen = cen[:, 0].astype(float)
C_true = C_true + a.c_ell * cr * cen[:, :, None] * cen[:, None, :] + a.c_corr * eng.bh(x["z"], x["logM"])[:, None, None] * eng.Tc.astype(float)
d = mu_t + np.einsum("nab,nb->na", np.linalg.cholesky(C_true), rng.normal(size=(N, B)))
x["d"] = np.where(ok, d, np.nan)
x["truth_cov"] = json.dumps(dict(c_ell=a.c_ell, c_corr=a.c_corr, m_shear=a.m_shear, dz_src=a.dz_src, noise_terms=["lss", "ell", "corr"],
                                 lss_model=lssp, intr=os.path.basename(intr), mock="mock_fullcov.py", base=os.path.basename(a.sim), seed=a.seed))
np.savez(a.out, **x)
print(f"mock {a.out}: {N} clusters, {ok.mean():.3f} bins measured; c_ell {a.c_ell}, c_corr {a.c_corr}, m {a.m_shear}, dz {a.dz_src}", flush=True)
