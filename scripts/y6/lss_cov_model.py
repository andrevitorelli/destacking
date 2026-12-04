"""Smooth model of the large-scale-structure covariance L(z) measured from the random points (lss_cov_randoms.py), 2026-12-04.

    L_bb'(z) = s_b(z) s_b'(z) rho_bb',   s_b^2(z) = A [(1+z)/1.18]^q (R_b / 1.5 Mpc)^s,   rho_bb' = f + (1 - f) exp(-|ln R_b - ln R_b'| / lam)

The exponential kernel in ln R plus a constant (a component coherent across all radii, from structure larger than the
aperture) makes L positive-definite for any lam > 0 and 0 <= f <= 1 (f = 0: the exponential alone, compared in the output).  Fitted by weighted least squares to every
independent element (b <= b') of the measured matrices in all redshift bins, with the per-element bootstrap errors (the
correlations between element errors are ignored, so the chi2 is indicative only).  Parameter errors: refits of the
bootstrap-perturbed matrices are not available, so they come from the Jacobian, scaled by sqrt(chi2/dof) when > 1.
usage: python lss_cov_model.py LSS_JSON OUT_DIR
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

J = json.load(open(sys.argv[1])); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
R = np.array(J["radii"]); lnR = np.log(R); B = len(R)
Z = np.array([zb["z_med"] for zb in J["zbins"]])
Lm = np.array([zb["L"] for zb in J["zbins"]]); Le = np.array([zb["L_err"] for zb in J["zbins"]])
iu = np.triu_indices(B)


def rho_of(lnlam, f, dx):
    return f + (1 - f) * np.exp(-dx / np.exp(lnlam))


def model(p, z):
    lnA, q, s, lnlam = p[:4]; f = p[4] if len(p) > 4 else 0.0
    sig = np.sqrt(np.exp(lnA) * ((1 + z) / 1.18) ** q * (R / 1.5) ** s)
    return np.outer(sig, sig) * rho_of(lnlam, f, np.abs(lnR[:, None] - lnR[None, :]))


def resid(p):
    return np.concatenate([((model(p, z) - Lm[i]) / Le[i])[iu] for i, z in enumerate(Z)])


fit0 = least_squares(resid, x0=[np.log(80.0), 0.0, -0.7, np.log(0.7)])
chi20 = float(np.sum(fit0.fun ** 2))
print(f"exponential only (f = 0): chi2 = {chi20:.1f} for {fit0.fun.size - 4} dof, lambda = {np.exp(fit0.x[3]):.2f}")
fit = least_squares(resid, x0=list(fit0.x) + [0.1], bounds=([-np.inf, -np.inf, -np.inf, np.log(0.05), 0.0], [np.inf, np.inf, np.inf, np.log(20.0), 1.0]))
chi2 = float(np.sum(fit.fun ** 2)); dof = fit.fun.size - 5
cov = np.linalg.inv(fit.jac.T @ fit.jac) * max(1.0, chi2 / dof); err = np.sqrt(np.diag(cov))
names = ["lnA", "q", "s", "lnlam", "f"]
p = fit.x
print(f"exponential + constant: chi2 = {chi2:.1f} for {dof} dof (element errors treated as independent), Delta chi2 = {chi20 - chi2:.1f}")
for n, v, e in zip(names, p, err):
    print(f"  {n:6s} {v:+.3f} +- {e:.3f}")
print(f"  A = {np.exp(p[0]):.1f} (M_sun/pc^2)^2 at R = 1.5 Mpc, z = 0.18;  lambda = {np.exp(p[3]):.2f} in ln R")
for i, z in enumerate(Z):
    d = np.diag(Lm[i]); e = np.diag(Le[i]); m = np.diag(model(p, z))
    print(f"  z = {z:.3f}: pull of the diagonal (data - model)/err: {np.round((d - m) / e, 1)}")
json.dump(dict(form="L_bb'(z) = s_b s_b' [f + (1-f) exp(-|lnR_b - lnR_b'|/lam)], s_b^2 = A ((1+z)/1.18)^q (R_b/1.5)^s",
               params=dict(zip(names, p.tolist())), param_cov=cov.tolist(), chi2=chi2, dof=dof,
               params_f0=dict(zip(names[:4], fit0.x.tolist()), f=0.0), chi2_f0=chi20, dof_f0=int(fit0.fun.size - 4),
               default="params_f0 (the constant floor f is consistent with zero)", radii=R.tolist(),
               units="Delta Sigma in the joint6.npz units (M_sun/pc^2), before boost", source=os.path.abspath(sys.argv[1])),
          open(f"{OUT}/lss_cov_model.json", "w"), indent=1)

# figure: diagonal vs R per redshift bin, and the correlation vs separation in ln R
BLUES = ["#9ec5f4", "#5aa0ec", "#257de0", "#0f4f99"]; INK, INK2 = "#1f1f1f", "#6b6b6b"
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
Rf = np.geomspace(R[0] * 0.9, R[-1] * 1.1, 200)
for i, (z, zb) in enumerate(zip(Z, J["zbins"])):
    d = np.diag(Lm[i]); e = np.diag(Le[i]); c = BLUES[i]; lab = f"z = {zb['z_lo']:.2f}–{zb['z_hi']:.2f} ({zb['n_rand']} randoms)"
    pos = d > 0
    ax[0].errorbar(R[pos] * (1 + 0.03 * (i - 1.5)), d[pos], e[pos], fmt="o", ms=6, color=c, mec="white", mew=1, lw=1.5, label=lab)
    up = ~pos
    ax[0].errorbar(R[up] * (1 + 0.03 * (i - 1.5)), 2 * e[up], yerr=0.3 * 2 * e[up], uplims=True, fmt="none", color=c, lw=1.5)
    ax[0].plot(Rf, np.exp(p[0]) * ((1 + z) / 1.18) ** p[1] * (Rf / 1.5) ** p[2], color=c, lw=2)
    ax[0].plot(R, zb["Nc_median"], color=c, lw=1, ls=":")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xticks([0.2, 0.5, 1, 2, 5]); ax[0].set_xticklabels(["0.2", "0.5", "1", "2", "5"]); ax[0].minorticks_off()
ax[0].set_xlabel("R [Mpc]"); ax[0].set_ylabel(r"variance of $\Delta\Sigma$ per bin [$(M_\odot\,{\rm pc}^{-2})^2$]")
ax[0].set_title("diagonal of L: points = randoms (arrows: 2σ upper limits), solid = model,\ndotted = median cluster shape noise N_c", fontsize=9, color=INK)
ax[0].legend(fontsize=8, frameon=False, loc="upper right")
dx, rr, ee = [], [], []
for i in range(len(Z)):
    d = np.diag(Lm[i]); e = np.diag(Le[i])
    for a_ in range(B):
        for b_ in range(a_ + 1, B):
            if d[a_] > 2 * e[a_] and d[b_] > 2 * e[b_]:
                s_ = np.sqrt(d[a_] * d[b_]); dx.append(abs(lnR[a_] - lnR[b_])); rr.append(Lm[i][a_, b_] / s_); ee.append(Le[i][a_, b_] / s_)
ax[1].errorbar(np.array(dx) + np.random.default_rng(0).uniform(-0.04, 0.04, len(dx)), rr, ee, fmt="o", ms=6, color=BLUES[2], mec="white", mew=1, lw=1.2,
               label="randoms, pairs of bins with L > 2σ (all z bins)")
xx = np.linspace(0, lnR[-1] - lnR[0] + 0.1, 100)
ax[1].plot(xx, rho_of(p[3], p[4], xx), color=INK, lw=2, label=f"model f + (1−f) exp(−Δ/λ): f = {p[4]:.2f}, λ = {np.exp(p[3]):.2f}")
ax[1].plot(xx, np.exp(-xx / np.exp(fit0.x[3])), color=INK2, lw=1.5, ls="--", label=f"exponential only (f = 0): λ = {np.exp(fit0.x[3]):.2f}")
ax[1].axhline(0, color=INK2, lw=0.8)
ax[1].set_xlabel(r"separation of the bins, $\Delta = |\ln R_b - \ln R_{b'}|$"); ax[1].set_ylabel("correlation of L")
ax[1].set_title("correlation between radial bins", fontsize=9, color=INK); ax[1].legend(fontsize=8, frameon=False)
for a_ in ax:
    a_.grid(alpha=0.25, lw=0.6); [s.set_visible(False) for s in (a_.spines["top"], a_.spines["right"])]
fig.suptitle(f"DES Y6 large-scale-structure covariance of individual profiles, from {sum(zb['n_rand'] for zb in J['zbins'])} random points (1518 parent clusters)",
             fontsize=10, color=INK)
fig.savefig(f"{OUT}/lss_cov_model.png", dpi=150)
print("wrote", f"{OUT}/lss_cov_model.json", f"{OUT}/lss_cov_model.png")
