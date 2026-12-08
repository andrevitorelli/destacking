"""Analysis of test 1 (2026-12-05 runs, analysed 2026-12-08): latent vs averaged miscentring, on mocks of the real p95 sample.

Mocks (make_latent_mock.py): 10 seeds with truth "latent" (each cluster centred with probability 1 - f_mis, else at an
offset R_off ~ Rayleigh(sigma_off), exact offset profile) and 10 with truth "mean" (every cluster has the averaged profile).
Each mock is fitted with both models (fit_escale_sel.py joint --cov lssint --nuisance, with and without --mis latent).

Outputs (to OUT_DIR): test1_summary.json and figures
  test1_params.png  per-seed (median - truth) / posterior half-width for each parameter, 4 truth x model combinations
  test1_dlnz.png    Delta ln Z = ln Z(latent model) - ln Z(averaged model) per seed, by truth
  test1_pmis.png    latent truth, latent model: per-cluster P(miscentred) against the true offset, and its calibration
usage: python analyse_test1.py [MOCK_DIR] [OUT_DIR]
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/destacking_data/lx_splus_erosita_des/mocks_misc")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/github/destacking/reports/figs/2026-12-08")
os.makedirs(OUT, exist_ok=True)
FIT = {"latent": "joint_AB_p95_lssint_nuis_mislat_opt2lmin5", "mean": "joint_AB_p95_lssint_nuis_opt2lmin5"}
PARS = ["alpha", "beta", "gamma", "sig_int", "f_mis", "sigma_off"]
LAB = dict(alpha=r"$\alpha$", beta=r"$\beta$", gamma=r"$\gamma$", sig_int=r"$\sigma_{\rm int}$", f_mis=r"$f_{\rm mis}$",
           sigma_off=r"$\sigma_{\rm off}$")


def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]); c /= c[-1]
    return np.interp(q, c, x[o])


res = {}
for truth in ("latent", "mean"):
    for seed in range(1, 11):
        tdir = f"{D}/{truth}_s{seed:03d}"; t = np.load(f"{tdir}/truth.npz", allow_pickle=True)
        for model, fn in FIT.items():
            f = np.load(f"{D}/fits/{truth}_s{seed:03d}/{fn}.npz", allow_pickle=True)
            names = list(f["param_order"]); X, w = f["samples"], f["weights"]
            r = dict(log_z=float(f["log_z"]))
            for p in PARS:
                lo, md, hi = wq(X[:, names.index(p)], w, [0.16, 0.5, 0.84])
                tv = float(t[p]); r[p] = dict(med=md, lo=lo, hi=hi, truth=tv,
                                             z=(md - tv) / ((hi - md) if md < tv else (md - lo)), cover=bool(lo <= tv <= hi))
            res[(truth, seed, model)] = r

# ── parameter recovery ───────────────────────────────────────────────────────
summ = {"N_clusters": 485, "n_seeds": 10, "recovery": {}, "dlnz": {}, "pmis": {}}
fig, axs = plt.subplots(1, len(PARS), figsize=(15, 3.4), sharey=True)
combos = [("latent", "latent", "C0", "o"), ("latent", "mean", "C1", "s"), ("mean", "latent", "C2", "^"), ("mean", "mean", "C3", "D")]
for j, p in enumerate(PARS):
    for i, (tr, mo, col, mk) in enumerate(combos):
        z = np.array([res[(tr, s, mo)][p]["z"] for s in range(1, 11)])
        cov = np.mean([res[(tr, s, mo)][p]["cover"] for s in range(1, 11)])
        med = np.array([res[(tr, s, mo)][p]["med"] for s in range(1, 11)]); tv = res[(tr, 1, mo)][p]["truth"]
        summ["recovery"].setdefault(f"truth={tr}, model={mo}", {})[p] = dict(
            truth=tv, mean_median=float(med.mean()), sd_median=float(med.std(ddof=1)), mean_z=float(z.mean()),
            sem_z=float(z.std(ddof=1) / np.sqrt(10)), cover68=float(cov))
        axs[j].plot(i + np.linspace(-0.25, 0.25, 10), z, mk, color=col, ms=5, alpha=0.8,
                    label=f"truth {tr}, model {mo}" if j == 0 else None)
        axs[j].errorbar(i, z.mean(), z.std(ddof=1) / np.sqrt(10), color="k", capsize=3, zorder=5)
    axs[j].axhline(0, color="0.5", lw=0.8); axs[j].axhspan(-1, 1, color="0.92", zorder=0)
    axs[j].set_title(LAB[p]); axs[j].set_xticks([])
axs[0].set_ylabel("(median $-$ truth) / half-width")
fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle("Test 1: parameter recovery, 10 mocks per truth, N = 485 clusters each (black: mean $\\pm$ s.e.)", fontsize=11)
fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(f"{OUT}/test1_params.png", dpi=150); plt.close(fig)

# ── evidence ─────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 3.5))
for i, tr in enumerate(("latent", "mean")):
    dz = np.array([res[(tr, s, "latent")]["log_z"] - res[(tr, s, "mean")]["log_z"] for s in range(1, 11)])
    summ["dlnz"][f"truth={tr}"] = dict(values=dz.round(2).tolist(), mean=float(dz.mean()), sd=float(dz.std(ddof=1)),
                                       n_prefers_true=int(np.sum(dz > 0) if tr == "latent" else np.sum(dz < 0)))
    ax.plot(np.full(10, i) + np.linspace(-0.15, 0.15, 10), dz, "o", color=["C0", "C3"][i])
ax.axhline(0, color="0.5", lw=0.8); ax.set_xticks([0, 1]); ax.set_xticklabels(["truth: latent", "truth: averaged"])
ax.set_ylabel(r"$\ln Z_{\rm latent} - \ln Z_{\rm averaged}$"); ax.set_title("Test 1: evidence, N = 485 clusters per mock", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/test1_dlnz.png", dpi=150); plt.close(fig)

# ── per-cluster P(miscentred), latent truth ──────────────────────────────────
P, ROFF, MIS = [], [], []
for s in range(1, 11):
    t = np.load(f"{D}/latent_s{s:03d}/truth.npz"); pm = np.load(f"{D}/fits/latent_s{s:03d}/{FIT['latent']}_pmis.npz")
    assert np.all(pm["ids"] == t["ids"])
    P.append(pm["p_mis"]); ROFF.append(t["r_off"]); MIS.append(t["miscentred"])
P, ROFF, MIS = map(np.concatenate, (P, ROFF, MIS))
# AUC (probability a miscentred cluster has a higher P_mis than a centred one)
from scipy.stats import rankdata
r = rankdata(P); n1, n0 = MIS.sum(), (~MIS).sum(); auc = (r[MIS].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
edges = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.5])
byoff = []
for a, b in zip(edges[:-1], edges[1:]):
    m = MIS & (ROFF >= a) & (ROFF < b)
    byoff.append(dict(r_off=[float(a), float(b)], n=int(m.sum()), mean_pmis=float(P[m].mean()) if m.any() else None))
cal_e = np.linspace(0, 1, 11); cal = []
for a, b in zip(cal_e[:-1], cal_e[1:]):
    m = (P >= a) & (P < b + (b == 1))
    cal.append(dict(p=[float(a), float(b)], n=int(m.sum()), mean_p=float(P[m].mean()) if m.any() else None,
                    frac_mis=float(MIS[m].mean()) if m.any() else None))
summ["pmis"] = dict(n=int(len(P)), auc=float(auc), mean_pmis_centred=float(P[~MIS].mean()), mean_pmis_miscentred=float(P[MIS].mean()),
                    true_frac=float(MIS.mean()), by_offset=byoff, calibration=cal)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(ROFF[MIS], P[MIS], ".", ms=2, alpha=0.3, color="C0", label="miscentred")
ax[0].plot(np.full((~MIS).sum(), 0.002) * np.exp(np.random.default_rng(0).normal(0, 0.3, (~MIS).sum())), P[~MIS], ".", ms=2,
           alpha=0.3, color="C3", label="centred (plotted at 2 kpc)")
xb = np.sqrt(edges[:-1] * edges[1:]); xb[0] = 0.03
ax[0].plot([x for x, b in zip(xb, byoff) if b["n"]], [b["mean_pmis"] for b in byoff if b["n"]], "k-o", ms=4, label="mean, miscentred")
ax[0].set_xscale("log"); ax[0].set_xlabel(r"true offset $R_{\rm off}$ [Mpc]"); ax[0].set_ylabel(r"posterior $P_{\rm mis}$")
ax[0].legend(fontsize=8, frameon=False); ax[0].set_title(f"latent truth, latent model ({len(P)} clusters, 10 mocks)", fontsize=10)
cc = [c for c in cal if c["n"]]
ax[1].plot([c["mean_p"] for c in cc], [c["frac_mis"] for c in cc], "o-", color="C0")
ax[1].plot([0, 1], [0, 1], color="0.5", lw=0.8); ax[1].set_xlabel(r"posterior $P_{\rm mis}$ (bin mean)")
ax[1].set_ylabel("true miscentred fraction"); ax[1].set_title(f"calibration (AUC = {auc:.2f})", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/test1_pmis.png", dpi=150); plt.close(fig)

json.dump(summ, open(f"{D}/test1_summary.json", "w"), indent=1)
print(json.dumps({k: summ[k] for k in ("dlnz",)}, indent=1))
for k, v in summ["recovery"].items():
    print(k, "  ".join(f"{p}: z={v[p]['mean_z']:+.2f}±{v[p]['sem_z']:.2f} cov={v[p]['cover68']:.1f}" for p in PARS))
print("P_mis: AUC %.3f, mean centred %.3f, miscentred %.3f, true frac %.3f" % (auc, summ["pmis"]["mean_pmis_centred"],
      summ["pmis"]["mean_pmis_miscentred"], summ["pmis"]["true_frac"]))
for b in byoff: print("  r_off", b)
for c in cal: print("  cal", c)
