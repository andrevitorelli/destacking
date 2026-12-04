"""Sanity check of the empirical LSS covariance (lss_cov_model.py) against the analytic prediction (2026-12-04).

Hoekstra (2003, eqs 13, 18-19): the covariance of the annulus-averaged tangential shear from uncorrelated large-scale
structure is  Cov(gamma_i, gamma_j) = int l dl / (2 pi) C_kappa(l) W_i(l) W_j(l),  W_i = <J_2(l theta)> averaged over annulus i
(area-weighted).  C_kappa from pyccl (halofit), flat LCDM h = 0.7, Omega_m = 0.3, sigma_8 = 0.8.  The estimator
sum(w Sinv e_t) / sum(w Sinv^2) turns a source-redshift-dependent shear into Delta Sigma_LSS = Sigma_eff * gamma_eff, with
gamma_eff the shear for the source distribution n(z) Sinv(z) and Sigma_eff = int n Sinv / int n Sinv^2.
Source n(z): ASSUMED DES-like Smail form n ~ z^2 exp[-(z/z0)^1.5], z0 = 0.45, cut at z > 1.1 z_l + 0.2 (our selection;
we have no per-source redshifts locally), so this is an order-of-magnitude check, not a calibration.
usage: python lss_cov_theory.py LSS_MODEL_JSON OUT_DIR
"""
import json
import sys

import numpy as np

trapz = getattr(np, "trapezoid", None) or np.trapz
import pyccl as ccl
from scipy.special import jv

M = json.load(open(sys.argv[1])); OUT = sys.argv[2]
BL = np.array(json.load(open(M["source"]))["bin_limits"]); R = np.array(M["radii"])
cosmo = ccl.Cosmology(Omega_c=0.255, Omega_b=0.045, h=0.7, sigma8=0.8, n_s=0.96, matter_power_spectrum="halofit")
G_over_c2 = 4.302e-9 / (2.998e5) ** 2      # Mpc / M_sun  (G/c^2 in Mpc km^2 s^-2 / M_sun  over c^2)
ell = np.geomspace(10, 2e5, 4000)
p = M["params_f0"]
out = []
for zl in (0.118, 0.160, 0.200, 0.232):
    z = np.linspace(1.1 * zl + 0.2, 3.0, 600)
    n = z ** 2 * np.exp(-(z / 0.45) ** 1.5)
    a_l = 1 / (1 + zl); Dl = ccl.angular_diameter_distance(cosmo, a_l)
    Ds = ccl.angular_diameter_distance(cosmo, 1 / (1 + z)); Dls = ccl.angular_diameter_distance(cosmo, a_l, 1 / (1 + z))
    Sinv = 4 * np.pi * G_over_c2 * Dl * Dls / Ds * 1e12    # pc^2 / M_sun (Mpc^2 -> pc^2), physical
    Seff = trapz(n * Sinv, z) / trapz(n * Sinv ** 2, z)
    tr = ccl.WeakLensingTracer(cosmo, dndz=(z, n * Sinv))
    cl = ccl.angular_cl(cosmo, tr, tr, ell)
    th = BL / Dl                                             # radians
    W = []
    for t1, t2 in th:
        tt = np.linspace(t1, t2, 64)
        W.append(trapz(jv(2, np.outer(ell, tt)) * tt, tt, axis=1) / trapz(tt, tt))
    W = np.array(W)
    # int l dl f = int l^2 f dln l
    C = Seff ** 2 * trapz((ell ** 2 * cl / (2 * np.pi))[None, None, :] * W[:, None, :] * W[None, :, :], np.log(ell), axis=2)
    emp = np.exp(p["lnA"]) * ((1 + zl) / 1.18) ** p["q"] * (R / 1.5) ** p["s"]
    sd = np.sqrt(np.diag(C)); rho = C / np.outer(sd, sd)
    print(f"z_l = {zl}: Sigma_eff = {Seff:.0f} M_sun/pc^2;  theory / empirical-model diagonal: {np.round(np.diag(C) / emp, 2)}")
    print(f"   theory diag {np.round(np.diag(C), 1)}\n   model  diag {np.round(emp, 1)}\n   theory adjacent-bin correlations {np.round(np.diag(rho, 1), 2)}")
    out.append(dict(z_l=zl, Sigma_eff=float(Seff), C=C.tolist(), model_diag=emp.tolist()))
json.dump(dict(note=__doc__, results=out), open(f"{OUT}/lss_cov_theory.json", "w"), indent=1)

# figure: measured diagonal (randoms), empirical model and theory, per lens-redshift bin
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
E = json.load(open(M["source"]))
BLUES = ["#9ec5f4", "#5aa0ec", "#257de0", "#0f4f99"]; INK = "#1f1f1f"
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True, constrained_layout=True)
for a, zb, r, c in zip(ax, E["zbins"], out, BLUES):
    d = np.diag(zb["L"]); e = np.diag(zb["L_err"]); ok = d > 0
    a.errorbar(R[ok], d[ok], e[ok], fmt="o", ms=6, color=c, mec="white", mew=1, lw=1.5, label="randoms (Cov$_t$ − Cov$_\\times$)")
    a.plot(R, r["model_diag"], color=INK, lw=2, label="empirical model")
    a.plot(R, np.diag(r["C"]), color="#f47230", lw=2, ls="--", label="theory (Hoekstra 2003)")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks([0.3, 1, 3]); a.set_xticklabels(["0.3", "1", "3"]); a.minorticks_off()
    a.set_title(f"z = {zb['z_lo']:.2f}–{zb['z_hi']:.2f}, {zb['n_rand']} randoms", fontsize=9, color=INK); a.set_xlabel("R [Mpc]")
    a.grid(alpha=0.25, lw=0.6); [s.set_visible(False) for s in (a.spines["top"], a.spines["right"])]
ax[0].set_ylabel(r"$L_{bb}$ [$(M_\odot\,{\rm pc}^{-2})^2$]"); ax[0].legend(fontsize=7.5, frameon=False, loc="lower left")
ax[0].set_ylim(20, 3000)
fig.suptitle("Large-scale-structure variance of individual DES Y6 profiles: random points vs analytic prediction (assumed DES-like source n(z))", fontsize=10, color=INK)
fig.savefig(f"{OUT}/lss_cov_theory.png", dpi=150)
print("wrote", f"{OUT}/lss_cov_theory.png")
