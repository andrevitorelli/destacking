"""Figures for the eSCALE gas-fraction report (2026-12-05), from fgas_lensing.py outputs.

1. f_gas against mass: binned means and population fit for all usable clusters and for those with well-determined masses
   (posterior sd < 0.2 dex), with the literature (Eckert et al. 2016 lensing-calibrated XXL relation; Akino et al. 2022
   HSC-XXL values as quoted by arXiv:2512.02954) and the cosmic baryon fraction.  Masses are converted from M200c to M500c with
   the NFW profile and the Diemer & Joyce concentration at z = 0.18, to compare with the literature's M500c.  Our f_gas is
   inside the L_X-based aperture r500,X, the literature's inside r500 of the total mass.
2. f_gas against redshift: binned means and population fits.
3. The redshift slope f_z of each posterior draw of the scaling relation against that draw's gamma, with the eRASS1 prior on
   gamma (Pederneiras et al. 2025: 0.00 +- 0.79).
4. Redshift slopes of the gas fraction at fixed mass, f_gas ∝ (1+z)^f_z: ours (flat gamma prior of the joint fit, and the
   40 draws reweighted by the eRASS1 gamma prior; the joint fit's gamma prior is flat, so the reweighting is the ratio of
   priors) against the literature.  E(z)^x is converted to (1+z)^{0.60 x}, the mean of dlnE/dln(1+z) over 0.08 < z < 0.25.
   Values checked against the papers (2026-12-06); simulations as quoted by Akino et al. 2022, Sect. 4.3.3.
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

# ── f_z with the eRASS1 gamma prior (draws reweighted by the ratio of priors) ──
GPRI = (0.0, 0.79)
FZ = {}
for lab, dr, col, mk, ls in RUNS:
    d = np.load(f"{dr}/fgas_p95.npz", allow_pickle=True); X, w, G = d["pop_samples"], d["pop_weights"], d["gamma_draws"]; N = len(G)
    lab_ = np.minimum(((np.cumsum(w) - w) * N + 1e-9).astype(int), N - 1)   # samples are pooled in draw order, 1/N weight each
    assert np.allclose(np.bincount(lab_, w, minlength=N), 1 / N, atol=1e-6)
    a = np.exp(-0.5 * ((G - GPRI[0]) / GPRI[1]) ** 2)
    FZ[lab] = dict(flat=wq(X[:, 2], w, [0.16, 0.5, 0.84]).tolist(), erass1=wq(X[:, 2], w * a[lab_], [0.16, 0.5, 0.84]).tolist(),
                   fM_erass1=wq(X[:, 1], w * a[lab_], [0.16, 0.5, 0.84]).tolist(), f0_erass1=wq(X[:, 0], w * a[lab_], [0.16, 0.5, 0.84]).tolist(),
                   ess_draws=float(a.sum() ** 2 / (a ** 2).sum()), n=int(json.load(open(f"{dr}/fgas_p95.json"))["n_usable"]))
    print(lab, {k: np.round(v, 3).tolist() if isinstance(v, list) else round(v, 1) for k, v in FZ[lab].items()})
json.dump(FZ, open(f"{FD}/fgas_fz_gamma_prior.json", "w"), indent=1)

# ── 3. f_z against gamma per draw ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
ax.axvspan(GPRI[0] - GPRI[1], GPRI[0] + GPRI[1], color=MUTED, alpha=0.12, lw=0)
ax.text(GPRI[0], -2.35, "eRASS1 prior on $\\gamma$\n(Pederneiras+25, 68%)", ha="center", va="bottom", fontsize=7.5, color=MUTED)
for lab, dr, col, mk, ls in RUNS:
    d = np.load(f"{dr}/fgas_p95.npz", allow_pickle=True)
    r = np.corrcoef(d["gamma_draws"], d["fz_draw_median"])[0, 1]
    ax.plot(d["gamma_draws"], d["fz_draw_median"], mk, color=col, ms=6, mec="white", mew=0.8, label=f"{lab} (r = {r:+.2f})")
ax.axhline(0, color=MUTED, lw=1)
ax.set_xlabel(r"$\gamma$ of the scaling-relation draw", color=INK); ax.set_ylabel(r"$f_z$ (median for that draw)", color=INK)
style(ax); ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("Redshift slope of the gas fraction against the evolution of the relation", fontsize=9, color=INK)
fig.savefig(f"{OUTD}/fgas_fz_gamma.png", dpi=160); plt.close(fig)

# ── 4. redshift slopes: ours against the literature ──────────────────────────
CE = 0.60                                                                  # (1+z)-exponent per E(z)-exponent over 0.08<z<0.25
OBS, SIM = "#00b894", "#f2a600"
rows = []
for lab, dr, col, mk, ls in RUNS:
    nm = "all usable" if lab.startswith("all") else "mass sd < 0.2 dex"
    q = FZ[lab]
    rows.append((f"this work, {nm} ({q['n']}): flat prior on $\\gamma$", q["flat"][1], q["flat"][1] - q["flat"][0], q["flat"][2] - q["flat"][1], col, mk, "0.08–0.25"))
    rows.append((f"this work, {nm} ({q['n']}): eRASS1 prior on $\\gamma$", q["erass1"][1], q["erass1"][1] - q["erass1"][0], q["erass1"][2] - q["erass1"][1], col, mk, "0.08–0.25"))
rows += [
    ("Akino+22, HSC-XXL (136; WL)", 0.39 * CE, 0.32 * CE, 0.33 * CE, OBS, "D", "0–1"),
    ("Chiu+22, eFEDS (434; HSC WL)", 0.32, 0.61, 0.59, OBS, "D", "0.01–1.3"),
    ("Chiu+18, SPT (91; SZ)", -0.15, 0.22, 0.22, OBS, "D", "0.2–1.25"),
    ("Bulbul+19, SPT-XMM (59; SZ)", 0.18, 0.31, 0.30, OBS, "D", "0.2–1.5"),
    ("FABLE (Henden+20)*", 0.41, 0.14, 0.14, SIM, "^", ""),
    ("cosmo-OWLS (Le Brun+17)*", 0.576 * CE, 0.066 * CE, 0.066 * CE, SIM, "^", ""),
]
fig, ax = plt.subplots(figsize=(8.2, 5.0), constrained_layout=True)
yy = np.arange(len(rows))[::-1].astype(float); yy[:4] += 0.6                 # gap between our rows and the literature
ax.axvline(0, color=MUTED, lw=1)
for y, (lab, v, lo, hi, col, mk, zr) in zip(yy, rows):
    filled = "eRASS1" not in lab
    ax.errorbar(v, y, xerr=[[lo], [hi]], fmt=mk, color=col, mfc=col if filled else "white", mec=col, mew=1.8, ms=8, lw=2, capsize=0)
    ax.text(5.3, y, zr, va="center", ha="right", fontsize=8, color=MUTED)
ax.text(5.3, yy[0] + 0.75, "redshift range", va="center", ha="right", fontsize=8, color=MUTED); ax.set_ylim(yy[-1] - 0.6, yy[0] + 1.1)
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=INK); ax.set_xlim(-2.2, 5.4)
ax.set_xlabel(r"$f_z$ in $f_{\rm gas}\propto(1+z)^{f_z}$ at fixed mass", color=INK)
style(ax); ax.grid(axis="y", visible=False)
fig.suptitle("Redshift slope of the gas fraction at fixed mass (open symbols: eRASS1 prior on $\\gamma$; *simulations)", fontsize=9.5, color=INK)
fig.savefig(f"{OUTD}/fgas_fz_literature.png", dpi=160); plt.close(fig)
print("wrote", OUTD)
