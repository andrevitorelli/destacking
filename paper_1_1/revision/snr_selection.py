"""WaZP detection cut SNR >= 3: how many clusters it removes, and how much it could bias masses (2026-12-08).

1. Truncated fit of log10 SNR at fixed (richness, redshift) on the WaZP Y6 catalogue (0.1 < z < 0.7, NGALS > 15),
   with mean and scatter smooth in log NGALS and z, accounting for SNR < 3 being absent.  Gives the completeness of the
   cut, C(lambda_hat, z) = P(SNR >= 3 | lambda_hat, z), and a check of the fit against the observed SNR histograms.
2. Worst-case mass bias: at fixed lambda_hat, let the SNR scatter correlate with the cluster's mass (correlation rho
   with the standardised mass deviation under its mass distribution w_c).  The cut then removes low-mass clusters
   preferentially; the mean log M of each cluster's weights shifts by delta_c.  rho = 0 means the cut cancels exactly.
   Computed for the 15,783 clusters of the analysis, at the mock relation.

Usage: python snr_selection.py FIGDIR
"""
import json, os, sys
import numpy as np
from astropy.io import fits
from scipy import optimize, stats
sys.path.insert(0, os.path.dirname(__file__))
import bench_latent_engine as B
from destacking import latent as E
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = sys.argv[1]; os.makedirs(FIG, exist_ok=True)
from destacking.paths import WAZP_CAT as CAT
L3, LP, ZC = np.log10(3.0), np.log10(40.0), 0.4
out = {}

d = fits.open(CAT)[1].data
z, lam, snr = d["ZPHOT"].astype(float), d["NGALS"].astype(float), d["SNR"].astype(float)
k = (z > 0.1) & (z < 0.7) & (lam > 15)
x, t, y = np.log10(lam[k]) - LP, z[k] - ZC, np.log10(snr[k])


def mean_sd(p, x, t):
    mu = p[0] + p[1] * x + p[2] * t + p[3] * t ** 2 + p[4] * x * t
    sd = np.exp(p[5] + p[6] * x + p[7] * t)
    return mu, sd


def nll(p):
    mu, sd = mean_sd(p, x, t)
    return -np.sum(stats.norm.logpdf(y, mu, sd) - stats.norm.logsf(L3, mu, sd))     # truncated below log10 3


p0 = np.array([0.8, 0.6, -0.5, 0.0, 0.0, np.log(0.12), 0.0, 0.0])
res = optimize.minimize(nll, p0, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000, xatol=1e-6, fatol=1e-4))
res = optimize.minimize(nll, res.x, method="BFGS")
res2 = optimize.minimize(nll, res.x, method="Powell", options=dict(maxiter=20000, xtol=1e-7, ftol=1e-10))
print("BFGS:", res.message, res.fun, "| Powell polish:", res2.success, res2.fun, "dnll", res.fun - res2.fun)
res = res2 if res2.fun < res.fun else res
P = res.x; out["fit"] = dict(params=P.tolist(), converged=bool(res.success), n=int(k.sum()), nll=float(res.fun))
print("fit:", res.success, np.round(P, 4))

# completeness for our sample (lambda > 25)
ks = (z > 0.1) & (z < 0.7) & (lam > 25)
mu_s, sd_s = mean_sd(P, np.log10(lam[ks]) - LP, z[ks] - ZC)
C = stats.norm.sf(L3, mu_s, sd_s)
out["completeness"] = dict(sample_mean=float(np.mean(C)), n_sample=int(ks.sum()),
                           missing_estimate=float(np.sum(1 / C - 1)))
zb = [(0.1, 0.3), (0.3, 0.5), (0.5, 0.6), (0.6, 0.7)]; lb = [(25, 35), (35, 55), (55, 85), (85, 1e4)]
tab = {}
for zl, zh in zb:
    for ll, lh in lb:
        s = (z[ks] > zl) & (z[ks] < zh) & (lam[ks] > ll) & (lam[ks] < lh)
        tab[f"z{zl}-{zh}_l{ll}-{int(min(lh, 999))}"] = dict(n=int(s.sum()), C=float(np.mean(C[s])) if s.any() else None)
out["completeness"]["table"] = tab
print("completeness:", out["completeness"]["sample_mean"], "missing ~", round(out["completeness"]["missing_estimate"]))

# check: observed vs predicted SNR histograms in four cells
fig, axs = plt.subplots(2, 4, figsize=(12, 5.2), sharex=True)
cells = [((0.1, 0.3), (25, 35)), ((0.1, 0.3), (55, 85)), ((0.3, 0.5), (25, 35)), ((0.3, 0.5), (55, 85)),
         ((0.5, 0.6), (25, 35)), ((0.5, 0.6), (55, 85)), ((0.6, 0.7), (25, 35)), ((0.6, 0.7), (55, 85))]
bins = np.linspace(L3, 1.6, 31); bc = 0.5 * (bins[1:] + bins[:-1])
for ax, ((zl, zh), (ll, lh)) in zip(axs.ravel(), cells):
    s = (z > zl) & (z < zh) & (lam > ll) & (lam < lh)
    yy = np.log10(snr[s]); mu, sd = mean_sd(P, np.log10(lam[s]) - LP, z[s] - ZC)
    h, _ = np.histogram(yy, bins)
    pred = np.array([np.sum((stats.norm.cdf(b1, mu, sd) - stats.norm.cdf(b0, mu, sd)) / stats.norm.sf(L3, mu, sd))
                     for b0, b1 in zip(bins[:-1], bins[1:])])
    ax.step(bc, h, where="mid", color="#2a6fdb", lw=1.5, label="WaZP")
    ax.plot(bc, pred, color="#e07b39", lw=1.5, label="truncated fit")
    ax.set_title(f"z {zl}-{zh}, NGALS {ll}-{lh}  (N={s.sum()}, C={np.mean(stats.norm.sf(L3, mu, sd)):.2f})", fontsize=8)
for ax in axs[1]:
    ax.set_xlabel(r"$\log_{10}$ SNR")
axs[0, 0].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(f"{FIG}/snr_fit_check.png", dpi=140); fig.savefig(f"{FIG}/snr_fit_check.pdf"); plt.close(fig)

# ── 2. worst-case mass bias on the analysis sample ───────────────────────────
x_m = np.load(f"{B.OUT}/mock.npz")
zc, lc, ec = x_m["z"], x_m["l"], x_m["e"]
eng = E.Engine(zc, lc, ec, x_m["dm"], B.R6, x_m["d"], x_m["C"], mass_quad="grid", off_quad="quantile", O=1)
m, lw = eng.mass_nodes(dict(B.THETA0), slice(None)); w = np.exp(lw)
mbar = (w * m).sum(1); sbar = np.sqrt((w * m ** 2).sum(1) - mbar ** 2)
mu_c, sd_c = mean_sd(P, lc - LP, zc - ZC)
Cc = stats.norm.sf(L3, mu_c, sd_c)
u = (m - mbar[:, None]) / sbar[:, None]
out["bias"] = {}
for rho in (0.3, 0.6, 1.0):
    if rho < 1:
        ps = stats.norm.sf(L3, mu_c[:, None] + sd_c[:, None] * rho * u, sd_c[:, None] * np.sqrt(1 - rho ** 2))
    else:
        ps = (mu_c[:, None] + sd_c[:, None] * u >= L3).astype(float)
    w2 = w * ps; w2 /= w2.sum(1, keepdims=True)
    dm = (w2 * m).sum(1) - mbar
    k1 = np.polyfit(lc - np.mean(lc), dm, 1)[0]                     # d(shift)/d(log lambda)
    kz = np.polyfit(eng.lzz, dm, 1)[0]
    b = B.THETA0["b"]
    out["bias"][f"rho={rho}"] = dict(mean_shift_dex=float(dm.mean()), max_shift_dex=float(dm.max()),
                                     frac_clusters_shift_gt_0p01=float(np.mean(dm > 0.01)),
                                     implied_delta_b=float(-b ** 2 * k1), implied_delta_bz_dex=float(-b * kz),
                                     implied_delta_a=float(-b * dm.mean()))
    print(f"rho={rho}:", out["bias"][f"rho={rho}"])
out["sample_completeness_analysis"] = dict(N=len(zc), mean_C=float(Cc.mean()), min_C=float(Cc.min()))
json.dump(out, open(f"{FIG}/snr_selection.json", "w"), indent=1)
print("DONE snr_selection")
