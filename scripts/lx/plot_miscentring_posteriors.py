"""Posterior of the miscentring parameters (f_mis, sigma_off) in the three miscentring models, with their priors (2026-12-05).

Y6 p95 joint fits with the complete likelihood (step D + nuisances): averaged profile (--mis mean), latent miscentring
(step B, --mis latent) and latent with the offset scale from redshift and flux error (step B', --soff-scaling; sigma_off is
then the scale at z = 0.18 and dF/F = 0.28).  Contours enclose 68% and 95% of the posterior; the priors are uniform,
f_mis ~ U(0, 1) and sigma_off ~ U(0.01, 1) Mpc, i.e. flat over the whole panel.
usage: python plot_miscentring_posteriors.py OUT.png [FIT_DIR]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

OUTP = sys.argv[1]
FD = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/destacking_data/lx_splus_erosita_des/fits_sel_y6")
RUNS = [("averaged profile", "joint_AB_p95_lssint_nuis_opt2lmin5", "#257de0", "-"),
        ("latent (step B)", "joint_AB_p95_lssint_nuis_mislat_opt2lmin5", "#f47230", "--"),
        ("latent + offset scale from z, flux error (step B$'$)", "joint_AB_p95_lssint_nuis_mislat_soffzf_opt2lmin5", "#00b894", ":")]
FR, SR = (0.0, 1.0), (0.01, 1.0)                                      # prior ranges
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load(f):
    d = np.load(f"{FD}/{f}.npz", allow_pickle=True); n = list(d["param_order"]); w = d["weights"]
    w = np.exp(w - w.max()) if w.min() < 0 else w
    return d["samples"][:, n.index("f_mis")], d["samples"][:, n.index("sigma_off")], w / w.sum(), int(d["n_clusters"])


def levels(H, probs=(0.95, 0.68)):
    h = np.sort(H.ravel())[::-1]; c = np.cumsum(h); c /= c[-1]
    return [h[np.searchsorted(c, p)] for p in probs]


fig = plt.figure(figsize=(7.6, 7.2))
gs = fig.add_gridspec(2, 2, width_ratios=[4, 1.25], height_ratios=[1.25, 4], wspace=0.05, hspace=0.05)
ax = fig.add_subplot(gs[1, 0]); axt = fig.add_subplot(gs[0, 0], sharex=ax); axr = fig.add_subplot(gs[1, 1], sharey=ax)
bf = np.linspace(*FR, 101); bs = np.linspace(*SR, 100)
ymax_t = ymax_r = 0
for lab, f, col, ls in RUNS:
    x, y, w, N = load(f)
    H, _, _ = np.histogram2d(x, y, bins=[bf, bs], weights=w, density=True); H = gaussian_filter(H, 1.6)
    ax.contour(0.5 * (bf[1:] + bf[:-1]), 0.5 * (bs[1:] + bs[:-1]), H.T, levels=levels(H), colors=col, linestyles=ls, linewidths=2)
    hx, _ = np.histogram(x, bins=bf, weights=w, density=True); hx = gaussian_filter(hx, 1.6)
    hy, _ = np.histogram(y, bins=bs, weights=w, density=True); hy = gaussian_filter(hy, 1.6)
    axt.plot(0.5 * (bf[1:] + bf[:-1]), hx, ls, color=col, lw=2, label=lab)
    axr.plot(hy, 0.5 * (bs[1:] + bs[:-1]), ls, color=col, lw=2)
    ymax_t, ymax_r = max(ymax_t, hx.max()), max(ymax_r, hy.max())
# priors: uniform densities
axt.plot(FR, [1 / (FR[1] - FR[0])] * 2, color=MUTED, lw=1.5, label="prior (uniform)")
axr.plot([1 / (SR[1] - SR[0])] * 2, SR, color=MUTED, lw=1.5)
ax.text(0.03, 0.97, r"prior: flat over the whole panel," "\n" r"$f_{\rm mis}\sim\mathcal{U}(0,1)$, $\sigma_{\rm off}\sim\mathcal{U}(0.01,1)$ Mpc",
        transform=ax.transAxes, va="top", fontsize=8.5, color=MUTED)
ax.text(0.03, 0.83, "contours: 68% and 95%", transform=ax.transAxes, va="top", fontsize=8.5, color=MUTED)
ax.set_xlim(*FR); ax.set_ylim(0, SR[1])
ax.set_xlabel(r"$f_{\rm mis}$ (miscentred fraction / probability)", color=INK)
ax.set_ylabel(r"$\sigma_{\rm off}$ [Mpc] (Rayleigh offset scale)", color=INK)
axt.set_ylim(0, ymax_t * 1.12); axr.set_xlim(0, ymax_r * 1.08)
for a in (ax, axt, axr):
    a.grid(color=GRID, lw=0.6); a.tick_params(colors=MUTED, labelsize=8.5)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(MUTED)
plt.setp(axt.get_xticklabels(), visible=False); plt.setp(axr.get_yticklabels(), visible=False)
axt.set_yticks([]); axr.set_xticks([]); axt.spines["left"].set_visible(False); axr.spines["bottom"].set_visible(False)
axt.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=2.6)
fig.suptitle(f"Miscentring parameters in the three models (DES Y6 p95, {N} clusters, complete likelihood)", fontsize=10, color=INK, y=0.95)
fig.savefig(OUTP, dpi=160, bbox_inches="tight"); print("wrote", OUTP)
