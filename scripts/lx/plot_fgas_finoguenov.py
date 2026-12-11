"""Figures for fgas_finoguenov.py (eSCALE gas-fraction tests requested by A. Finoguenov and L. Doubrawa, 2026-12-11).
usage: python plot_fgas_finoguenov.py RUN_DIR FIG_DIR
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUN, FIG = sys.argv[1], sys.argv[2]; os.makedirs(FIG, exist_ok=True)
R = json.load(open(f"{RUN}/fgas_finoguenov.json")); Q = np.load(f"{RUN}/profiles.npz")
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C1, C2, C3 = "#9ec5f2", "#3f86d9", "#123f7a"                     # mass bins, light to dark (sequential: low to high mass)
ORANGE = "#f47230"
FB = 0.0493 / 0.3153


def style(a):
    a.grid(color=GRID, lw=0.6); a.tick_params(colors=MUTED, labelsize=8.5)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(MUTED)


def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]); c /= c[-1]; return np.interp(q, c, x[o])


def band(npz, lm5):
    d = np.load(npz); X, w = d["X"], d["w"]
    lf = X[:, 0][:, None] + X[:, 1][:, None] * (lm5[None, :] - 14.0)          # z = 0.18 pivot: fz term vanishes
    return np.array([wq(lf[:, i], w, [0.16, 0.5, 0.84]) for i in range(len(lm5))]).T


# ── 1. masses against the catalogue calibration ──────────────────────────────
good = Q["good"]; lcat, lm, lm0, lLx = Q["lcat"], Q["lm200_mean"], Q["lm200_prior"], Q["lLx"]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
a = ax[0]; style(a)
a.plot(lcat[good], lm[good], "o", ms=3, color=C2, alpha=0.5, mec="none", label=f"per cluster, posterior mean ({good.sum()} usable)")
lim = [12.6, 15.2]; a.plot(lim, lim, color=MUTED, lw=1); a.set_xlim(lim); a.set_ylim(lim)
a.set_xlabel(r"catalogue $\log_{10}M_{200c}$ ($L_X$-based, Planck18)", color=INK); a.set_ylabel(r"ours: $\log_{10}M_{200c}$ (lensing-calibrated joint fit)", color=INK)
a.legend(fontsize=8, frameon=False, loc="upper left")
a = ax[1]; style(a)
for y, col, mk, lab in ((lm - lcat, C2, "o", "posterior (with own lensing)"), (lm0 - lcat, ORANGE, "s", "flux-conditional prior (no own lensing)")):
    qs = np.quantile(lLx[good], np.linspace(0, 1, 6)); b = np.digitize(lLx[good], qs[1:-1])
    xm = [np.median(lLx[good][b == t]) for t in range(5)]; ym = [np.median(y[good][b == t]) for t in range(5)]
    e = [1.2533 * np.std(y[good][b == t]) / np.sqrt((b == t).sum()) for t in range(5)]
    a.errorbar(xm, ym, e, fmt=mk + "-", color=col, ms=6, lw=2, mec="white", mew=1.2, capsize=0, label=lab)
a.axhline(0, color=MUTED, lw=1)
a.set_xlabel(r"$\log_{10}L_X$ [erg s$^{-1}$] (quintiles)", color=INK); a.set_ylabel(r"ours $-$ catalogue, $\log_{10}M_{200c}$ (median)", color=INK)
a.legend(fontsize=8, frameon=False)
fig.suptitle(f"Test 1: lensing-calibrated masses against the catalogue L_X-M calibration (eSCALE p95, N = {good.sum()})", fontsize=10, color=INK)
fig.savefig(f"{FIG}/fgas_t1_masses.pdf"); fig.savefig(f"{FIG}/fgas_t1_masses.png", dpi=140); plt.close(fig)

# ── 2+3. f_gas against M500 for four apertures, with the selection check ─────
lm5 = np.linspace(13.0, 14.7, 40)
fig, axs = plt.subplots(2, 2, figsize=(10, 7.6), constrained_layout=True, sharey=True)
panels = (("r500X", r"inside $r_{500,X}$ (catalogue, $L_X$-based)"), ("r500WL", r"inside $r_{500}$ of the lensing mass"),
          ("300kpc", "inside 300 kpc"), ("500kpc", "inside 500 kpc"))
for a, (cn, title) in zip(axs.ravel(), panels):
    style(a)
    variants = [("all", C2, "-", "o")] + ([("pM500>0.84", ORANGE, "--", "s")] if cn in ("r500X", "r500WL") else [])
    for sn, col, ls, mk in variants:
        f = R["fits"][f"{cn}|{sn}"]; b = band(f"{RUN}/pop_{cn}_{sn.replace('>', 'gt')}.npz", lm5)
        lab = "all usable" if sn == "all" else r"$P(M_{500}>5\times10^{13})>0.84$"
        a.fill_between(10 ** lm5, 10 ** b[0], 10 ** b[2], color=col, alpha=0.15, lw=0)
        a.plot(10 ** lm5, 10 ** b[1], ls, color=col, lw=2, label=f"{lab}: fit at z = 0.18 ({f['n']} clusters)")
        for bb in f["bins"]:
            if bb is None:
                continue
            y = 10 ** np.array(bb["log10_fgas"])
            a.errorbar(10 ** bb["logM500_median"], y[1], yerr=[[y[1] - y[0]], [y[2] - y[1]]], fmt=mk, color=col, ms=7, mec="white", mew=1.3, lw=2, capsize=0, zorder=5)
    if cn in ("r500X", "r500WL"):
        me = np.geomspace(1e13, 5e14, 50)
        a.plot(me, 0.055 * (me / 1e14) ** 0.21, ":", color="#00b894", lw=2, label="Eckert et al. 2016 (XXL)")
        a.errorbar([10 ** 13.5, 10 ** 14.5], [0.054, 0.106], yerr=[0.010, 0.02], fmt="D", color="#f2a600", ms=6, mec="white", mew=1.1, lw=2, label="Akino et al. 2022 (HSC-XXL)")
    a.axvline(5e13, color=MUTED, lw=0.8, ls="-."); a.axhline(FB, color=MUTED, lw=1)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e13, 5e14); a.set_ylim(0.03, 0.45)
    a.set_title(title, fontsize=9.5, color=INK); a.legend(fontsize=7, frameon=False, loc="upper left")
    a.set_xlabel(r"$M_{500c}$ [$M_\odot$] (lensing-calibrated)", color=INK)
for a in axs[:, 0]:
    a.set_ylabel(r"$f_{\rm gas}=M_{\rm gas}/M_{\rm tot}$ in the aperture", color=INK)
fig.suptitle("Tests 2-3: gas fraction against mass in four apertures; points: tertiles of mass; dash-dot: M500 = 5e13 (gas masses converted to our cosmology)",
             fontsize=9.5, color=INK)
fig.savefig(f"{FIG}/fgas_t23_apertures.pdf"); fig.savefig(f"{FIG}/fgas_t23_apertures.png", dpi=140); plt.close(fig)

# ── 4. gas-mass profiles per mass bin ────────────────────────────────────────
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True, sharey=True)
for a, lab, xl in zip(axs, ("r500", "r200"), (r"$r/r_{500}$ (lensing mass)", r"$r/r_{200}$ (lensing mass)")):
    style(a)
    for t, col in enumerate((C1, C2, C3)):
        b = R["profiles"][lab][t]; x = np.array(b["x"]); m, lo, hi = (np.array(b[k], float) for k in ("median", "p16", "p84"))
        a.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        a.plot(x, m, color=col, lw=2.2, label=rf"bin {t + 1}: median $\log_{{10}}M_{{500}}$ = {b['logM500_median']:.2f} ({b['n']} clusters)")
    c200 = 4.0; mu = lambda u: np.log1p(u) - u / (1 + u)
    if lab == "r500":
        xs = np.linspace(0.3, 1, 5001); x5 = xs[np.argmin(abs(2.5 * xs ** 3 - mu(xs * c200) / mu(c200)))]; cc = c200 * x5
    else:
        cc = c200
    xx = np.geomspace(0.2, 2.0, 60)
    a.plot(xx, FB * mu(xx * cc) / mu(cc), ":", color=MUTED, lw=1.6, label=r"$\Omega_b/\Omega_m\times M_{\rm tot}(<r)$, NFW $c_{200}=4$")
    a.axvline(1.0, color=MUTED, lw=0.8, ls="-.")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.2, 2.0); a.set_ylim(0.01, 0.4)
    a.set_xticks([0.2, 0.3, 0.5, 1.0, 2.0]); a.set_xticklabels(["0.2", "0.3", "0.5", "1", "2"]); a.minorticks_off()
    a.set_xlabel(xl, color=INK)
    norm = r"M_{500}" if lab == "r500" else r"M_{200}"
    a.set_ylabel(rf"$M_{{\rm gas}}(<r)\,/\,{norm}$", color=INK)
    a.legend(fontsize=7.5, frameon=False, loc="upper left")
fig.suptitle("Test 4: gas-mass profiles per lensing-mass bin (median and 16-84% over clusters; no extrapolation; >= 20 clusters per point)",
             fontsize=9.5, color=INK)
fig.savefig(f"{FIG}/fgas_t4_profiles.pdf"); fig.savefig(f"{FIG}/fgas_t4_profiles.png", dpi=140); plt.close(fig)
print("wrote", FIG)
