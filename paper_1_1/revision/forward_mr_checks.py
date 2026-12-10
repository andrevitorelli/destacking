"""Forward mass-richness relation: checks and figures for the explainer report (2026-12-08).

1. The engine's per-cluster mass prior pi_c (grid mode) against destacking.selection.MassPrior with richness as the
   conditioned observable and the richness cut as a stage (it must cancel), on 300 mock clusters.
2. Figure: the three factors of pi_c for one cluster (lambda_hat = 40, z = 0.4).
3. Figure: <log M | lambda_hat> minus the inverted mean relation, vs lambda_hat, for several z and scatters,
   with the power-law approximation -beta ln10 sigma_m^2.
4. Decorrelating pivots for (a, b) and the richness-redshift term from the DES-like Fisher matrix of shift_metric.py.

Usage: python forward_mr_checks.py FIGDIR
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import bench_latent_engine as B
from destacking import latent as E
from destacking.selection import Population, Relation, ObservableModel, Selection, MassPrior, hard_cut
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = sys.argv[1]; os.makedirs(FIG, exist_ok=True)
T = dict(B.THETA0); LN10 = np.log(10)
out = {}

# ── 1. engine vs MassPrior ───────────────────────────────────────────────────
x = np.load(f"{B.OUT}/mock.npz"); idx = np.sort(np.random.default_rng(11).choice(len(x["z"]), 300, replace=False))
z, l, e = x["z"][idx], x["l"][idx], x["e"][idx]
eng = E.Engine(z, l, e, x["dm"][idx], B.R6, x["d"][idx], x["C"][idx], mass_quad="grid", off_quad="quantile", O=1)
m_e, lw_e = eng.mass_nodes(T, slice(None)); w_e = np.exp(lw_e)
rel = Relation("logLam", lambda m, zz, t: t["a"] + t["b"] * (m - E.MP) + t["b_z"] * np.log10((1 + zz) / (1 + E.ZP)),
               lambda t: t["sig_lnlam"] / LN10)
mp = MassPrior(Population(1.0, (max(z.min() - 0.02, 0.01), z.max() + 0.02), tabulate=False), ObservableModel([rel]),
               Selection([hard_cut("lambda > 25", "logLam_obs", lo=np.log10(25))]), conditioned=["logLam"], logM_grid=E.GRID)
print(mp.report())
w_m = mp.weights(dict(z=z, logLam_obs=l, logLam_err=e), T)
mean = lambda w: w @ E.GRID
sd = lambda w: np.sqrt(w @ E.GRID ** 2 - mean(w) ** 2)
out["check"] = dict(n=len(z), max_abs_dmean_dex=float(np.max(np.abs(mean(w_e) - mean(w_m)))),
                    max_abs_dsd_dex=float(np.max(np.abs(sd(w_e) - sd(w_m)))), max_abs_dw=float(np.max(np.abs(w_e - w_m))),
                    stage_treatment=mp.report())
print("engine vs MassPrior:", out["check"])

# ── helpers on a fine grid ───────────────────────────────────────────────────
pop = Population(1.0, (0.05, 0.75), tabulate=False)
mg = np.linspace(12.0, 16.0, 2001)


def factors(lam, zz, th, err):
    lnn = np.log(pop._dn_dlogM_exact(mg, np.full_like(mg, zz)))
    s = np.sqrt((th["sig_lnlam"] / LN10) ** 2 + err ** 2)
    mu_l = th["a"] + th["b"] * (mg - E.MP) + th["b_z"] * np.log10((1 + zz) / (1 + E.ZP))
    lnp = -0.5 * ((np.log10(lam) - mu_l) / s) ** 2
    lw = lnn + lnp; w = np.exp(lw - lw.max()); w /= np.trapezoid(w, mg)
    inv = E.MP + (np.log10(lam) - th["a"] - th["b_z"] * np.log10((1 + zz) / (1 + E.ZP))) / th["b"]
    return lnn, lnp, w, inv, s


def err_of(lam):
    return 0.81 / np.sqrt(lam) / LN10

# ── 2. one cluster ───────────────────────────────────────────────────────────
lam0, z0 = 40.0, 0.4
lnn, lnp, w, inv, s = factors(lam0, z0, T, err_of(lam0))
mw = np.trapezoid(w * mg, mg); mode = mg[np.argmax(w)]
beta = -np.gradient(lnn, mg)[np.argmin(np.abs(mg - inv))] / LN10        # dn/dlogM propto M^-beta near the inverse mass
out["one_cluster"] = dict(lam=lam0, z=z0, inverse_logM=float(inv), posterior_mean_logM=float(mw), posterior_mode_logM=float(mode),
                          shift_mean_dex=float(mw - inv), hmf_slope_beta=float(beta), s_total_dex=float(s),
                          sigma_m_dex=float(s / T["b"]), approx_shift_dex=float(-beta * LN10 * (s / T["b"]) ** 2))
print("one cluster:", out["one_cluster"])

C = dict(blue="#2a6fdb", orange="#e07b39", grey="#555555", green="#3a9a5b")
fig, ax = plt.subplots(figsize=(6.4, 4.6))
pl = np.exp(lnp); pl /= np.trapezoid(pl, mg)
nn = np.exp(lnn - lnn.max())
ax.plot(mg, nn * w.max() * 0 + nn / nn[np.argmin(np.abs(mg - 13.5))] * pl.max() * 0.9, color=C["grey"], lw=1.5, ls="--",
        label=r"halo mass function $n(M,z)$ (arbitrary scale)")
ax.plot(mg, pl, color=C["blue"], lw=2, label=r"$P(\hat\lambda=40\,|\,M)$ as a function of $M$")
ax.plot(mg, w, color=C["orange"], lw=2, label=r"$w(M)\propto n(M,z)\,P(\hat\lambda\,|\,M)$")
ax.axvline(inv, color=C["blue"], lw=1, ls=":"); ax.axvline(mw, color=C["orange"], lw=1, ls=":")
ax.annotate("inverted\nmean relation", (inv, pl.max() * 1.02), xytext=(inv + 0.12, pl.max() * 1.05), fontsize=8, color=C["blue"])
ax.annotate(r"mean of $w$", (mw, w.max() * 1.02), xytext=(mw - 0.55, w.max() * 1.08), fontsize=8, color=C["orange"])
ax.set_xlim(13.3, 14.9); ax.set_ylim(0, max(pl.max(), w.max()) * 1.25)
ax.set_xlabel(r"$\log_{10} M_{200c}\,[M_\odot]$"); ax.set_ylabel("probability density per dex")
ax.set_title(r"one cluster: $\hat\lambda=40$, $z=0.4$, $\sigma_{\ln\lambda}=0.30$", fontsize=10)
ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
fig.tight_layout(); fig.savefig(f"{FIG}/fmr_one_cluster.pdf"); fig.savefig(f"{FIG}/fmr_one_cluster.png", dpi=150); plt.close(fig)

# ── 3. shift of the mean mass at fixed richness ──────────────────────────────
lams = np.geomspace(25, 200, 30)
fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
out["shift_vs_lambda"] = {}
for zz, col in zip((0.2, 0.4, 0.6), (C["blue"], C["orange"], C["green"])):
    sh = []; ap = []
    for lam in lams:
        lnn, lnp, w, inv, s = factors(lam, zz, T, err_of(lam))
        sh.append(np.trapezoid(w * mg, mg) - inv)
        bt = -np.gradient(lnn, mg)[np.argmin(np.abs(mg - inv))] / LN10; ap.append(-bt * LN10 * (s / T["b"]) ** 2)
    ax[0].plot(lams, sh, color=col, lw=2, label=f"z = {zz}"); ax[0].plot(lams, ap, color=col, lw=1, ls="--")
    out["shift_vs_lambda"][f"z={zz}"] = dict(lam25=float(sh[0]), lam200=float(sh[-1]))
ax[0].set_title(r"$\sigma_{\ln\lambda}=0.30$; dashed: $-\beta\ln 10\,\sigma_m^2$", fontsize=9)
for sg, col in zip((0.15, 0.30, 0.45), (C["blue"], C["orange"], C["green"])):
    th = dict(T, sig_lnlam=sg)
    sh = [np.trapezoid(factors(lam, 0.4, th, err_of(lam))[2] * mg, mg) - factors(lam, 0.4, th, err_of(lam))[3] for lam in lams]
    ax[1].plot(lams, sh, color=col, lw=2, label=rf"$\sigma_{{\ln\lambda}}={sg:.2f}$")
    out["shift_vs_lambda"][f"sig={sg}"] = dict(lam25=float(sh[0]), lam200=float(sh[-1]))
ax[1].set_title(r"$z=0.4$", fontsize=9)
for a in ax:
    a.set_xscale("log"); a.set_xticks([25, 50, 100, 200]); a.set_xticklabels(["25", "50", "100", "200"]); a.minorticks_off(); a.set_xlabel(r"measured richness $\hat\lambda$"); a.legend(fontsize=8, frameon=False); a.axhline(0, color="#999", lw=0.8)
ax[0].set_ylabel(r"$\langle\log_{10}M\,|\,\hat\lambda\rangle$ minus inverted relation [dex]")
fig.tight_layout(); fig.savefig(f"{FIG}/fmr_shift.pdf"); fig.savefig(f"{FIG}/fmr_shift.png", dpi=150); plt.close(fig)
print("shift vs lambda:", out["shift_vs_lambda"])

# ── 4. Fisher: widths, correlations, decorrelating pivots ────────────────────
F = np.load(f"{B.OUT}/fisher_gh_16_split_4.npy"); names = list(B.THETA0); N = len(x["z"])
Cf = np.linalg.inv(F * N / 3000); sg = np.sqrt(np.diag(Cf)); R = Cf / np.outer(sg, sg)
i = {k: names.index(k) for k in names}
out["fisher"] = dict(N=N, widths={k: float(sg[i[k]]) for k in ("a", "b", "b_z", "sig_lnlam")},
                     corr={f"{p}-{q}": float(R[i[p], i[q]]) for p, q in (("a", "b"), ("a", "b_z"), ("b", "sig_lnlam"), ("a", "sig_lnlam"),
                                                                        ("b", "alpha_cm"), ("a", "c0"), ("sig_lnlam", "sig_lnc"))},
                     pivot_logM_decorrelating=float(E.MP - Cf[i["a"], i["b"]] / Cf[i["b"], i["b"]]),
                     pivot_lzz_decorrelating=float(-Cf[i["a"], i["b_z"]] / Cf[i["b_z"], i["b_z"]]))
lzz_star = out["fisher"]["pivot_lzz_decorrelating"]
out["fisher"]["pivot_z_decorrelating"] = float((1 + E.ZP) * 10 ** lzz_star - 1)
out["sample"] = dict(median_z=float(np.median(x["z"])), median_logM_true=float(np.median(x["logM"])) if "logM" in x else None)
print("fisher:", out["fisher"], out["sample"])
json.dump(out, open(f"{FIG}/forward_mr_checks.json", "w"), indent=1)
print("DONE forward_mr_checks")
