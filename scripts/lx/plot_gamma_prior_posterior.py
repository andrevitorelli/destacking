"""gamma prior vs posterior for the archival DES Y3 fits (2026-12-04): rows joint / forward-modelled stacks, columns
p95 / p90 / full; selection AB, lambda_min = 5 (opt2lmin5).  Flat prior U(-15, 15) in all panels; the p95 panels also
show the Gaussian-prior runs (N(0, 0.79), Pederneiras+25 eRASS1).
usage: python plot_gamma_prior_posterior.py [FITDIR] [OUT.png] [LABEL]   (LABEL default "DES Y3 (archival)"; e.g. "DES Y6")
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/destacking_data/lx_splus_erosita_des/fits_sel")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/destacking_data/lx_splus_erosita_des/plots/gamma_prior_posterior_y3.png")
LABEL = sys.argv[3] if len(sys.argv) > 3 else "DES Y3 (archival)"
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b"
X = np.linspace(-15, 15, 1201)


def post(f):
    d = np.load(f); names = list(d["param_order"]); g = d["samples"][:, names.index("gamma")]; w = d["weights"]
    o = np.argsort(g); lo, me, hi = np.interp([.16, .5, .84], np.cumsum(w[o]), g[o])
    kde = stats.gaussian_kde(g, weights=w, bw_method=0.15)
    return kde(X), (me, hi - me, me - lo), int(d["n_clusters"])


fig, ax = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True, constrained_layout=True)
for r, mode in enumerate(("joint", "forward")):
    for c, (sub, lab) in enumerate((("p95", "p95"), ("p90", "p90"), ("all", "full"))):
        a = ax[r, c]
        p, (me, up, dn), n = post(f"{D}/{mode}_AB_{sub}_opt2lmin5.npz")
        a.plot(X, np.full_like(X, 1 / 30), color=INK2, lw=1.5, ls="--", label="flat prior U(−15, 15)")
        a.fill_between(X, p, color=BLUE, alpha=0.18, lw=0); a.plot(X, p, color=BLUE, lw=2,
                                                                    label=f"posterior, flat prior: {me:+.1f} +{up:.1f} −{dn:.1f}")
        if sub == "p95":
            pg, (mg, ug, dg), _ = post(f"{D}/{mode}_AB_p95_gpgamma0_0.79_opt2lmin5.npz")
            a.plot(X, stats.norm(0, 0.79).pdf(X), color=INK2, lw=1.5, ls=":", label="Gaussian prior N(0, 0.79)")
            a.plot(X, pg, color=ORANGE, lw=2, label=f"posterior, Gaussian prior: {mg:+.1f} +{ug:.1f} −{dg:.1f}")
        a.set_title(f"{'joint fit' if mode == 'joint' else 'forward-modelled stacks'} — {lab}, N = {n}", fontsize=10, color=INK)
        a.legend(fontsize=7.5, frameon=False, loc="upper left")
        a.set_ylim(0, 0.82); a.set_xlim(-15, 15)
        a.grid(alpha=0.25, lw=0.6); [s.set_visible(False) for s in (a.spines["top"], a.spines["right"])]
        if c == 0:
            a.set_ylabel("probability density")
fig.supxlabel("γ  (evolution beyond self-similar: L_X ∝ [(1+z)/1.18]^γ at fixed M E(z))", fontsize=10, color=INK)
fig.suptitle(f"{LABEL}: γ prior vs posterior — selection AB, λ_min = 5", fontsize=11, color=INK)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150)
print("wrote", OUT)
