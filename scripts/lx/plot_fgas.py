"""Figures for the eSCALE gas-fraction report (2026-12-05), from fgas_lensing.py outputs.

1. f_gas against mass: binned means and population fit for all usable clusters and for those with well-determined masses
   (posterior sd < 0.2 dex), with the literature (Eckert et al. 2016 lensing-calibrated XXL relation; Akino et al. 2022
   HSC-XXL values as quoted by arXiv:2512.02954) and the cosmic baryon fraction.  Masses are converted from M200c to M500c with
   the NFW profile and the Diemer & Joyce concentration at z = 0.18, to compare with the literature's M500c.  Our f_gas is
   inside the L_X-based aperture r500,X, the literature's inside r500 of the total mass.
2. f_gas against redshift: binned means and population fits.
3. The redshift slope f_z of each posterior draw of the scaling relation against that draw's gamma.
usage: python plot_fgas.py FGAS_DIR OUT_DIR
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_escale_sel as F  # noqa: F401  (sets the cosmology of destacking.lx, as the fits)
from destacking import lx

FD, OUTD = sys.argv[1], sys.argv[2]; os.makedirs(OUTD, exist_ok=True)
RUNS = [("all usable clusters", FD, "#257de0", "o", "-"), ("mass posterior sd < 0.2 dex", f"{FD}/sdmax0.2", "#f47230", "s", "--")]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
FB = 0.0493 / 0.3153                                                      # Planck 2018 Omega_b / Omega_m
mu = lambda x: np.log1p(x) - x / (1 + x)


def m500_from_m200(lm200, z=0.18):
    """log M500c of an NFW halo of log M200c, Diemer & Joyce concentration (mean density inside r500 = 500 rho_c)."""
    out = []
    for lm in np.atleast_1d(lm200):
        c = float(lx.diemer19_c200c(np.array([lm]), np.array([z]))[0])
        g = lambda x: 500 / 200 * x ** 3 - mu(x * c) / mu(c)               # x = r500 / r200
        x = brentq(g, 0.2, 1.0); out.append(lm + np.log10(mu(x * c) / mu(c)))
    return np.array(out)


def style(a):
    a.grid(color=GRID, lw=0.6); a.tick_params(colors=MUTED, labelsize=9)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(MUTED)


def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]); c /= c[-1]; return np.interp(q, c, x[o])


def band(d, lm, z):
    X, w = d["pop_samples"], d["pop_weights"]
    lf = X[:, 0][:, None] + X[:, 1][:, None] * (lm[None, :] - 14.1) + X[:, 2][:, None] * np.log10((1 + z) / 1.18)
    return np.array([wq(lf[:, i], w, [0.16, 0.5, 0.84]) for i in range(lf.shape[1])]).T


# ── 1. f_gas against mass ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.4, 5.0), constrained_layout=True)
lm200 = np.linspace(13.3, 14.9, 30); lm500 = m500_from_m200(lm200)
for lab, dr, col, mk, ls in RUNS:
    d = np.load(f"{dr}/fgas_p95.npz", allow_pickle=True); j = json.load(open(f"{dr}/fgas_p95.json"))
    b = band(d, lm200, 0.18)
    ax.fill_between(10 ** lm500, 10 ** b[0], 10 ** b[2], color=col, alpha=0.15, lw=0)
    ax.plot(10 ** lm500, 10 ** b[1], ls, color=col, lw=2, label=f"{lab}: fit at z = 0.18 ({j['n_usable']} clusters)")
    for bb in j["bins"]["logM200c"]:
        x = 10 ** m500_from_m200(bb["median"])[0]; y = 10 ** np.array(bb["log10_fgas"])
        ax.errorbar(x, y[1], yerr=[[y[1] - y[0]], [y[2] - y[1]]], fmt=mk, color=col, ms=8, mec="white", mew=1.5, capsize=0, lw=2, zorder=5)
me = np.geomspace(1e13, 1e15, 50)
ax.plot(me, 0.055 * (me / 1e14) ** 0.21, ":", color="#00b894", lw=2, label="Eckert et al. 2016 (XXL, lensing-calibrated)")
ax.errorbar([10 ** 13.5, 10 ** 14.5], [0.054, 0.106], yerr=[0.010, 0.02], fmt="D", color="#f2a600", ms=7, mec="white", mew=1.2, lw=2,
            label="Akino et al. 2022 (HSC-XXL), as quoted by arXiv:2512.02954")
ax.axhline(FB, color=MUTED, lw=1.2); ax.text(1.05e13, FB * 1.03, r"cosmic $\Omega_b/\Omega_m$ (Planck 2018)", color=MUTED, fontsize=8.5, va="bottom")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e13, 1e15); ax.set_ylim(0.03, 0.25)
ax.set_yticks([0.03, 0.05, 0.1, 0.2]); ax.set_yticklabels(["0.03", "0.05", "0.1", "0.2"]); ax.minorticks_off()
ax.set_xlabel(r"$M_{500c}$ [$M_\odot$] (ours: converted from $M_{200c}$)", color=INK); ax.set_ylabel(r"$f_{\rm gas}$ inside $r_{500}$ (ours: $r_{500,X}$)", color=INK)
style(ax); ax.legend(fontsize=8, frameon=False, loc="lower right")
ax.set_title("Gas fraction against mass: eSCALE p95 with DES Y6 lensing masses (points: tertiles of mass)", fontsize=9.5, color=INK)
fig.savefig(f"{OUTD}/fgas_mass.png", dpi=160); plt.close(fig)

# ── 2. f_gas against redshift ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.0, 4.4), constrained_layout=True)
zz = np.linspace(0.08, 0.25, 30)
for lab, dr, col, mk, ls in RUNS:
    d = np.load(f"{dr}/fgas_p95.npz", allow_pickle=True); j = json.load(open(f"{dr}/fgas_p95.json"))
    X, w = d["pop_samples"], d["pop_weights"]
    lf = X[:, 0][:, None] + X[:, 2][:, None] * np.log10((1 + zz[None, :]) / 1.18)
    b = np.array([wq(lf[:, i], w, [0.16, 0.5, 0.84]) for i in range(len(zz))]).T
    ax.fill_between(zz, 10 ** b[0], 10 ** b[2], color=col, alpha=0.15, lw=0)
    ax.plot(zz, 10 ** b[1], ls, color=col, lw=2, label=f"{lab}: fit at $M_{{200c}}=10^{{14.1}}M_\\odot$ ({j['n_usable']} clusters)")
    for bb in j["bins"]["z"]:
        y = 10 ** np.array(bb["log10_fgas"])
        ax.errorbar(bb["median"], y[1], yerr=[[y[1] - y[0]], [y[2] - y[1]]], fmt=mk, color=col, ms=8, mec="white", mew=1.5, lw=2, zorder=5)
ax.set_xlabel("redshift", color=INK); ax.set_ylabel(r"$f_{\rm gas}(<r_{500,X})$", color=INK); ax.set_ylim(0.06, 0.16)
style(ax); ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("Gas fraction against redshift (points: tertiles of redshift, all masses)", fontsize=9.5, color=INK)
fig.savefig(f"{OUTD}/fgas_z.png", dpi=160); plt.close(fig)

# ── 3. f_z against gamma per draw ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
for lab, dr, col, mk, ls in RUNS:
    d = np.load(f"{dr}/fgas_p95.npz", allow_pickle=True)
    r = np.corrcoef(d["gamma_draws"], d["fz_draw_median"])[0, 1]
    ax.plot(d["gamma_draws"], d["fz_draw_median"], mk, color=col, ms=6, mec="white", mew=0.8, label=f"{lab} (r = {r:+.2f})")
ax.axhline(0, color=MUTED, lw=1)
ax.set_xlabel(r"$\gamma$ of the scaling-relation draw", color=INK); ax.set_ylabel(r"$f_z$ (median for that draw)", color=INK)
style(ax); ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("Redshift slope of the gas fraction against the evolution of the relation", fontsize=9, color=INK)
fig.savefig(f"{OUTD}/fgas_fz_gamma.png", dpi=160); plt.close(fig)
print("wrote", OUTD)
