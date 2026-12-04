"""Step-D covariance terms for a typical cluster of the sample (2026-12-04): diagonal of each term against radius, and the
correlation matrix of the total intrinsic covariance.  Uses intrinsic_cov_tables.py output, the L model and joint6.npz.
usage: python plot_intrinsic_cov.py OUT.png [SUBSET (p95)] [LOGM (14.1)] [C_CORR (5.0)] [C_ELL (3.7)]
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

D = os.path.expanduser("~/destacking_data/lx_splus_erosita_des")
OUTP = sys.argv[1]; SUB = sys.argv[2] if len(sys.argv) > 2 else "p95"
LOGM = float(sys.argv[3]) if len(sys.argv) > 3 else 14.1
CC = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0; CE = float(sys.argv[5]) if len(sys.argv) > 5 else 3.7
it = np.load(f"{D}/y6/intrinsic_cov/intrinsic_tables.npz"); a = np.load(f"{D}/y6/fitready/joint6.npz"); b = np.load(f"{D}/y6/fitready/boosts.npz")
cat = Table.read(f"{D}/y6/fitready/sample.fits"); keep = np.asarray(cat[SUB.upper()], bool)
R = it["radii"]; z = it["z"]; k = int(np.argmin(np.abs(it["grid"] - LOGM)))
v = np.array([np.diag(c) for c in a["cov_matrices"]]) * b["boost6"] ** 2
J = json.load(open(f"{D}/y6/lss_cov/lss_cov_model.json")); p = J["params_f0"]
s2 = lambda zz: np.exp(p["lnA"]) * ((1 + zz) / 1.18) ** p["q"] * (R / 1.5) ** p["s"]
zs = z[keep]; c0 = np.flatnonzero(keep)[np.argmin(np.abs(zs - np.median(zs)))]              # cluster at the median redshift
terms = {"shape noise $N_c$ (median over the sample)": np.nanmedian(v[keep], 0),
         "large-scale structure $B L B$ (median)": np.nanmedian(s2(zs[:, None]) * b["boost6"][keep] ** 2, 0),
         f"correlated haloes $c_{{\\rm corr}} b T_{{\\rm corr}}$ ($c_{{\\rm corr}}$ = {CC:g})": CC * it["bias"][c0, k] * np.diag(it["T_corr"][c0]),
         f"halo shape $c_{{\\rm ell}} C_{{\\rm ell}}$ ($c_{{\\rm ell}}$ = {CE:g})": CE * np.diag(it["C_ell"][c0, k]),
         "concentration $C_{\\rm conc}$ (0.16 dex)": np.diag(it["C_conc"][c0, k])}
cols = ["#6b6b6b", "#9ec5f4", "#d1495b", "#edae49", "#00798c"]; sty = ["--", "--", "-", "-", "-"]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.35, 1]))
for (lab, y), c, ls in zip(terms.items(), cols, sty):
    ax[0].plot(R, y, ls, color=c, lw=2, marker="o", ms=5, mec="white", label=lab)
ax[0].plot(R, it["cen"][c0, k] ** 2, ":", color="#1f1f1f", lw=1.2, label=r"model signal squared, $\mu_b^2$")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xticks([0.25, 0.5, 1, 2, 4]); ax[0].set_xticklabels(["0.25", "0.5", "1", "2", "4"]); ax[0].minorticks_off()
ax[0].set_xlabel("R [Mpc]"); ax[0].set_ylabel(r"variance per bin [$(M_\odot\,{\rm pc}^{-2})^2$]")
ax[0].set_title(f"diagonal of each covariance term: log M200c = {it['grid'][k]:.2f}, z = {z[c0]:.3f}", fontsize=9)
ax[0].legend(fontsize=7.5, frameon=False, loc="lower left")
I = CC * it["bias"][c0, k] * it["T_corr"][c0] + CE * it["C_ell"][c0, k] + it["C_conc"][c0, k]
sd = np.sqrt(np.diag(I)); r = I / np.outer(sd, sd)
im = ax[1].imshow(r, vmin=-1, vmax=1, cmap="RdBu_r")
lab = [f"{x:.2g}" for x in R]; ax[1].set_xticks(range(len(R))); ax[1].set_yticks(range(len(R))); ax[1].set_xticklabels(lab); ax[1].set_yticklabels(lab)
for i in range(len(R)):
    for j in range(len(R)):
        ax[1].text(j, i, f"{r[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(r[i, j]) > 0.6 else "#1f1f1f")
ax[1].set_xlabel("R [Mpc]"); ax[1].set_ylabel("R [Mpc]"); ax[1].set_title("correlation of the total intrinsic covariance", fontsize=9)
fig.colorbar(im, ax=ax[1], shrink=0.8)
for s in ("top", "right"):
    ax[0].spines[s].set_visible(False)
ax[0].grid(alpha=0.25, lw=0.6)
fig.suptitle(f"Step D: Gruen+15 intrinsic covariance terms against the shape noise and L (DES Y6, {SUB}, {keep.sum()} clusters)", fontsize=10)
fig.savefig(OUTP, dpi=150); print("wrote", OUTP)
