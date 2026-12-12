"""Pull plot of a set of fit_sim_y6.py results: (fit - truth)/error per realisation, and the mean with its standard error.
usage: python plot_pulls.py OUT_STEM "TITLE" FIT1.json FIT2.json ...   (writes OUT_STEM.pdf/.png, OUT_STEM.json with the summary)
rho_snr is left out (often on its bound 0, where it has no error).  c_ell has no injected term in sim_y6 (halo-shape noise
comes from the triaxial haloes), so its plotted truth is only the nominal value.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

stem, title, files = sys.argv[1], sys.argv[2], sys.argv[3:]
R = [json.load(open(f)) for f in files]; n = len(R)
lab = dict(a=r"$a$", b=r"$b$", b_z=r"$b_z$", sig_lnlam=r"$\sigma_{\ln\lambda}$", rho_dm=r"$\rho_{\Delta m}$", c0=r"$c_0$",
           alpha_cm=r"$\alpha_{\rm cm}$", beta_cm=r"$\beta_{\rm cm}$", gamma_cm=r"$\gamma_{\rm cm}$", sig_lnc=r"$\sigma_{\ln c}$",
           f_mis=r"$f_{\rm mis}$", sigma_off=r"$\sigma_{\rm off}$", s_off=r"$s_{\rm off}$", c_ell=r"$c_{\rm ell}$ (nominal truth)",
           c_corr=r"$c_{\rm corr}$", m_shear=r"$m_{\rm sh}$", dz_src=r"$\delta z$")
F = [k for k in R[0]["free"] if k != "rho_snr"]
P = np.array([[(r["best"][k] - r["truth"][k]) / r["err"][k] for k in F] for r in R])
D = np.array([[r["best"][k] - r["truth"][k] for k in F] for r in R]); E = np.array([[r["err"][k] for k in F] for r in R])
m, se, sd = P.mean(0), P.std(0, ddof=1) / np.sqrt(n), P.std(0, ddof=1)
fig, ax = plt.subplots(figsize=(6.2, 6.6)); y = np.arange(len(F))[::-1]
ax.axvspan(-1, 1, color="0.93", zorder=0); ax.axvline(0, color="0.55", lw=0.8)
for i in range(n):
    ax.plot(P[i], y, "o", ms=4, color="#9db4cf", mec="white", mew=0.5, zorder=2, label="single realisation" if i == 0 else None)
ax.errorbar(m, y, xerr=se, fmt="D", ms=6, color="#1f3f6e", ecolor="#1f3f6e", elinewidth=2, capsize=0, zorder=3, label="mean ± standard error")
ax.set_yticks(y); ax.set_yticklabels([lab[k] for k in F]); ax.set_xlabel(r"pull, (fit $-$ truth) / error"); ax.set_xlim(-3.5, 3.5)
ax.set_title(title, fontsize=9); ax.legend(fontsize=8, frameon=False, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(f"{stem}.pdf"); fig.savefig(f"{stem}.png", dpi=140)
json.dump({k: dict(mean_pull=float(m[j]), se=float(se[j]), sd_pull=float(sd[j]), mean_offset=float(D[:, j].mean()),
                   se_offset=float(D[:, j].std(ddof=1) / np.sqrt(n)), median_err=float(np.median(E[:, j])), pulls=P[:, j].tolist())
           for j, k in enumerate(F)} | {"n": n, "files": files}, open(f"{stem}.json", "w"), indent=1)
print("wrote", stem)
