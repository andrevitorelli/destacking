"""Figures for fgas_gasmass_stacks.py (stacked lensing in gas-mass tertiles, 2026-12-11).
usage: python plot_fgas_gasmass_stacks.py RUN_DIR FINOGUENOV_RUN_DIR FIG_DIR
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

RUN, FRUN, FIG = sys.argv[1:4]; os.makedirs(FIG, exist_ok=True)
J = json.load(open(f"{RUN}/gasmass_stacks.json")); A = np.load(f"{RUN}/gasmass_stacks.npz")
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
TC = ("#9ec5f2", "#3f86d9", "#123f7a")                  # tertiles, light to dark
VC = {"r500X": ("#3f86d9", "o"), "500kpc": ("#f47230", "s")}
VL = {"r500X": r"bins of $M_{\rm gas}(<r_{500,X})$", "500kpc": r"bins of $M_{\rm gas}(<500\,{\rm kpc})$"}
FB = 0.0493 / 0.3153


def style(a):
    a.grid(color=GRID, lw=0.6); a.tick_params(colors=MUTED, labelsize=8.5)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(MUTED)


# ── 1. stacked profiles ──────────────────────────────────────────────────────
R = A["R"]; keys = list(A["keys"])
fig, axs = plt.subplots(2, 3, figsize=(11, 6.4), constrained_layout=True, sharex=True, sharey=True)
for row, var in enumerate(("r500X", "500kpc")):
    for t in range(3):
        a = axs[row, t]; style(a); k = keys.index(f"{var}_t{t}"); r = J[var][t]
        d = A["ds"][k]; e = np.sqrt(np.diag(A["cov"][k])); pos = d > 0
        a.errorbar(R[pos], d[pos], e[pos], fmt="o", color=TC[t], ms=4.5, mec="white", mew=0.7, lw=1.5, capsize=0, label="stack (cluster bootstrap)")
        a.plot(R, A["model"][k], color=INK, lw=1.4, label="best fit: NFW + miscentring + two-halo")
        a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.3, 400)
        a.set_xticks([0.2, 0.5, 1.0, 2.0, 4.0]); a.set_xticklabels(["0.2", "0.5", "1", "2", "4"]); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        lo, hi = r["logMgas_edges"]
        a.set_title(rf"{VL[var]}: $\log_{{10}}M_{{\rm gas}}$ {max(lo, 11):.2f}–{hi:.2f}" + f"\nN = {r['n']}, " +
                    rf"$\log_{{10}}M_{{200c}}={r['stack_logM200c'][1]:.2f}^{{+{r['stack_logM200c'][2] - r['stack_logM200c'][1]:.2f}}}_{{-{r['stack_logM200c'][1] - r['stack_logM200c'][0]:.2f}}}$",
                    fontsize=8.5, color=INK)
        if t == 0:
            a.set_ylabel(r"$\Delta\Sigma$ [$M_\odot$ pc$^{-2}$]", color=INK)
        if row == 1:
            a.set_xlabel(r"$R$ [Mpc]", color=INK)
axs[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
fig.suptitle("Stacked DES Y6 lensing of eSCALE p95 clusters in tertiles of gas mass", fontsize=10, color=INK)
fig.savefig(f"{FIG}/gasmass_stacks_profiles.pdf"); fig.savefig(f"{FIG}/gasmass_stacks_profiles.png", dpi=140); plt.close(fig)

# ── 2. mass and gas fraction per gas-mass bin: stack against joint fit ───────
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
a = axs[0]; style(a)
for var, (col, mk) in VC.items():
    x = np.array([r["logMgas_r500X_mean"] for r in J[var]])
    y = np.array([r["stack_logM500"] for r in J[var]]); yj = np.array([r["joint_logM500_mean"] for r in J[var]])
    a.errorbar(x, y[:, 1], [y[:, 1] - y[:, 0], y[:, 2] - y[:, 1]], fmt=mk + "-", color=col, ms=7, mec="white", mew=1.2, lw=2, capsize=0,
               label=f"stacked lensing, {VL[var]}")
    a.plot(x, yj, mk + ":", color=col, ms=6, mfc="none", mew=1.5, lw=1.5, label="same clusters, joint-fit masses")
a.set_xlabel(r"$\log_{10}\langle M_{\rm gas}(<r_{500,X})\rangle$ of the bin [$M_\odot$]", color=INK)
a.set_ylabel(r"$\log_{10}M_{500c}$ [$M_\odot$]", color=INK); a.legend(fontsize=7, frameon=False, loc="upper left")
a.set_title("Mass per gas-mass tertile", fontsize=9.5, color=INK)
a = axs[1]; style(a)
d = np.load(f"{FRUN}/pop_r500WL_all.npz"); X, w = d["X"], d["w"]; lm5 = np.linspace(13.0, 14.7, 40)
lf = X[:, 0][:, None] + X[:, 1][:, None] * (lm5[None, :] - 14.0)
o = [np.argsort(lf[:, i]) for i in range(len(lm5))]
band = np.array([[np.interp(q, np.cumsum(w[oi]) / w.sum(), lf[oi, i]) for i, oi in enumerate(o)] for q in (0.16, 0.5, 0.84)])
a.fill_between(10 ** lm5, 10 ** band[0], 10 ** band[2], color=MUTED, alpha=0.15, lw=0)
a.plot(10 ** lm5, 10 ** band[1], color=MUTED, lw=1.5, label="joint fit, population model inside lensing $r_{500}$ (417 clusters)")
for var, (col, mk) in VC.items():
    y = np.array([r["stack_fgas_r500"] for r in J[var]]); xm = np.array([r["stack_logM500"][1] for r in J[var]])
    yj = np.array([r["joint_fgas_r500"] for r in J[var]]); xj = np.array([r["joint_logM500_mean"] for r in J[var]])
    a.errorbar(10 ** xm, y[:, 1], [y[:, 1] - y[:, 0], y[:, 2] - y[:, 1]], fmt=mk, color=col, ms=7, mec="white", mew=1.2, lw=2, capsize=0,
               label=f"stacked lensing, {VL[var]}")
    a.plot(10 ** xj, yj, mk, color=col, ms=6, mfc="none", mew=1.5, label="same clusters, joint-fit masses")
me = np.geomspace(1e13, 5e14, 50)
a.plot(me, 0.055 * (me / 1e14) ** 0.21, ":", color="#00b894", lw=2, label="Eckert et al. 2016 (XXL)")
a.axhline(FB, color=MUTED, lw=1)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e13, 5e14); a.set_ylim(0.03, 0.45)
a.set_xlabel(r"$M_{500c}$ [$M_\odot$]", color=INK); a.set_ylabel(r"$f_{\rm gas}(<r_{500})$", color=INK)
a.legend(fontsize=6.8, frameon=False, loc="upper left"); a.set_title(r"Gas fraction inside $r_{500}$ of the lensing mass", fontsize=9.5, color=INK)
fig.suptitle("Gas-mass tertiles: stacked lensing against the joint-fit masses of the same clusters (139 per bin)", fontsize=10, color=INK)
fig.savefig(f"{FIG}/gasmass_stacks_fgas.pdf"); fig.savefig(f"{FIG}/gasmass_stacks_fgas.png", dpi=140); plt.close(fig)
print("wrote", FIG)
