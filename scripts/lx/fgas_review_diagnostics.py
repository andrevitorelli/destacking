"""Diagnostics for the reply to the review of the gas-fraction report (2026-12-07).

Reads the fgas_lensing.py outputs (all usable clusters and the mass-sd < 0.2 dex subset) and the fiducial joint fit, and prints:
 1. the gas-mass quality cuts, one by one, for the 485 p95 clusters;
 2. what sets the width of each cluster's mass posterior: posterior sd against the sd of the flux-conditional prior alone
    (the L_X-M relation with its scatter, the flux error and the mass function, before the cluster's own lensing), and both
    against flux S/N, L_X and z; who is in the sd < 0.2 dex subset; the low-mass tails of the faint clusters;
 3. the joint-fit relation parameters (alpha, beta, gamma, sigma_int), the derivative dlog M_tot(<r500,X)/dlog M200c, and the
    slope df_z/dgamma it implies (compared with the per-draw fit), the within-draw width of f_z and f_z at gamma ~ 0;
 4. the intrinsic scatter sigma_f: 68 and 95% upper limits, against literature scatters of M_gas at fixed mass (converted to dex);
 5. the catalogue's own gas fraction and mass scale, the projected/spherical gas-mass ratio for beta models, literature f_gas
    and the mass offset that would reconcile them, and L_X-M at our pivot against Akino+22;
 6. what sets f_z at fixed L_X: gas mass and posterior-mean aperture mass against log(1+z) at fixed L_X/E;
 7. writes a figure of the sigma_f posteriors and one of the posterior and prior widths against flux S/N.
usage: python fgas_review_diagnostics.py FGAS_DIR OUT_FIG_DIR
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_escale_sel as F
from destacking import lx

FD, OUTD = sys.argv[1], sys.argv[2]; os.makedirs(OUTD, exist_ok=True)
INK, MUTED, GRID_C = "#1f1f1f", "#6b6b6b", "#e6e6e6"
A = np.load(f"{FD}/fgas_p95.npz", allow_pickle=True); S = np.load(f"{FD}/sdmax0.2/fgas_p95.npz", allow_pickle=True)
OUT = {}


def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]); c /= c[-1]; return np.interp(q, c, x[o])


# ── 1. gas-mass cuts ─────────────────────────────────────────────────────────
sample = Table.read(F.SAMPLE); ids = A["ids"]; cid = A["cid"]
g = Table.read(os.path.expanduser("~/data/eSCALE_project/gas_mass_src_removed.fits")); grow = {int(c): k for k, c in enumerate(g["CID6722"])}
has = np.array([int(c) in grow for c in cid]); gi = np.array([grow.get(int(c), 0) for c in cid])
mg, lo, hi, r5 = (np.where(has, np.asarray(g[k], float)[gi], np.nan) for k in ("mg_r500", "mg_lo500", "mg_hi500", "r500"))
c_val = has & np.isfinite(mg) & (mg > 0) & (mg < 1e15) & np.isfinite(r5)
c_br = (lo > 0) & (lo < mg) & (hi > mg) & (hi < 1e16)
hw = (np.log10(hi) - np.log10(lo)) / 2
c_hw = hw < 0.2
cuts = dict(n=int(len(ids)), matched=int(has.sum()), value_ok=int(c_val.sum()), fail_bracket=int((c_val & ~c_br).sum()),
            fail_halfwidth_only=int((c_val & c_br & ~c_hw).sum()), usable=int((c_val & c_br & c_hw).sum()),
            halfwidth_median_usable=float(np.median(hw[c_val & c_br & c_hw])))
nb = c_val & ~c_br
cuts["bracket_examples"] = [dict(mg=float(mg[i]), lo=float(lo[i]), hi=float(hi[i])) for i in np.flatnonzero(nb)[:5]]
assert cuts["usable"] == int(A["good"].sum())
print("1. cuts:", cuts); OUT["cuts"] = cuts

# ── 2. widths of the mass posteriors ─────────────────────────────────────────
data = F.load_real("p95")
flux, eflux, lLx, z = data["x"]["flux_obs"], data["x"]["flux_err"], data["x"]["logLx_obs"], data["x"]["z"]
sn = flux / eflux
sd, sd0, mean = A["logM_sd"], A["logM_sd_prior"], A["logM_mean"]
P, grid = A["P"], A["grid"]
p_low = P[:, grid < 13.0].sum(1)                                       # posterior probability below 10^13 Msun
qs = np.percentile(sn, [25, 50, 75])
rows = []
for lo_, hi_ in ((0, qs[0]), (qs[0], qs[1]), (qs[1], qs[2]), (qs[2], np.inf)):
    m = (sn >= lo_) & (sn < hi_)
    rows.append(dict(sn=[float(lo_), float(hi_)], n=int(m.sum()), sd_post=float(np.median(sd[m])), sd_prior=float(np.median(sd0[m])),
                     ratio=float(np.median(sd[m] / sd0[m])), frac_sd_lt02=float(np.mean(sd[m] < 0.2)), p_below13=float(np.median(p_low[m]))))
sub = sd < 0.2
widths = dict(sd_post_median=float(np.median(sd)), sd_prior_median=float(np.median(sd0)), ratio_median=float(np.median(sd / sd0)),
              ratio_16_84=np.percentile(sd / sd0, [16, 84]).tolist(), by_flux_sn_quartile=rows,
              subset=dict(n=int(sub.sum()), sn_median=float(np.median(sn[sub])), sn_median_rest=float(np.median(sn[~sub])),
                          logLx_median=float(np.median(lLx[sub])), logLx_median_rest=float(np.median(lLx[~sub])),
                          z_median=float(np.median(z[sub])), z_median_rest=float(np.median(z[~sub]))),
              corr_sd_with=dict(log_sn=float(np.corrcoef(np.log10(sn), sd)[0, 1]), logLx=float(np.corrcoef(lLx, sd)[0, 1]), z=float(np.corrcoef(z, sd)[0, 1])),
              narrowest=[dict(sd=float(sd[i]), sd_prior=float(sd0[i]), sn=float(sn[i]), logLx=float(lLx[i]), z=float(z[i])) for i in np.argsort(sd)[:5]],
              n_p_below13_gt_0p16=int(np.sum(p_low > 0.16)))
print("2. widths:", json.dumps(widths, indent=1)); OUT["widths"] = widths

# ── 3. relation parameters, df_z/dgamma, f_z within draws ────────────────────
fit = np.load(f"{F.OUT}/joint_AB_p95_lssint_nuis_mislat_opt2lmin5.npz", allow_pickle=True)
w = fit["weights"]; w = np.exp(w - w.max()) if w.min() < 0 else w; w = w / w.sum(); names = list(fit["param_order"])
rel = {n: wq(fit["samples"][:, names.index(n)], w, [0.16, 0.5, 0.84]).tolist() for n in ("alpha", "beta", "gamma", "sig_int")}
# dlog M_tot(<r500,X) / dlog M200c at fixed aperture, at the median cluster
r500 = A["r500_kpc"]; c0 = np.nanargmin(np.abs(r500 - np.nanmedian(r500[A["good"]])))
lm = np.array([14.0, 14.2]); zz = np.full(2, z[c0])
cc = lx.diemer19_c200c(lm, zz); rc = F.xc_cosmo().critical_density(zz).to_value("Msun/Mpc3"); r200 = (3 * 10 ** lm / (4 * np.pi * 200 * rc)) ** (1 / 3)
mu = lambda x: np.log1p(x) - x / (1 + x)
lMt = np.log10(10 ** lm * mu(r500[c0] / 1e3 * cc / r200) / mu(cc)); dmt = float((lMt[1] - lMt[0]) / 0.2)
fz_rel = {}
for lab, d in (("all", A), ("sub", S)):
    X, ww, G = d["pop_samples"], d["pop_weights"], d["gamma_draws"]; N = len(G)
    lab_ = np.minimum(((np.cumsum(ww) - ww) * N + 1e-9).astype(int), N - 1); assert np.allclose(np.bincount(lab_, ww, minlength=N), 1 / N, atol=1e-6)
    within = [np.diff(wq(X[lab_ == j, 2], ww[lab_ == j], [0.16, 0.84]))[0] / 2 for j in range(N)]
    b = np.polyfit(G, d["fz_draw_median"], 1)
    fz_rel[lab] = dict(slope_dfz_dgamma=float(b[0]), fz_at_gamma0=float(b[1]), within_draw_halfwidth_median=float(np.median(within)),
                       between_draw_sd=float(np.std(d["fz_draw_median"])), pooled=wq(X[:, 2], ww, [0.16, 0.5, 0.84]).tolist())
pred = dmt / rel["beta"][1]
print(f"3. relation {rel}; dlogMtot(<r500,X)/dlogM200c = {dmt:.3f} -> predicted dfz/dgamma = {pred:.3f}; per draw: {fz_rel}")
OUT["relation"] = rel; OUT["dlogMtot_dlogM"] = dmt; OUT["dfz_dgamma_predicted"] = pred; OUT["fz"] = fz_rel

# ── 4. intrinsic scatter ─────────────────────────────────────────────────────
sig = {}
for lab, d in (("all", A), ("sub", S)):
    x = d["pop_samples"][:, 3]; ww = d["pop_weights"]
    sig[lab] = dict(q16_50_84=wq(x, ww, [0.16, 0.5, 0.84]).tolist(), up68=float(wq(x, ww, 0.68)), up95=float(wq(x, ww, 0.95)))
LIT = {"Chiu+22 eFEDS (ln 0.074)": 0.074, "Bulbul+19 SPT (ln 0.10)": 0.10, "Chiu+18 SPT (ln 0.11)": 0.11, "Mulroy+19 LoCuSS (0.16)": 0.16,
       "Akino+22 HSC-XXL (ln 0.39)": 0.39}
lit_dex = {k: v / np.log(10) for k, v in LIT.items()}
print("4. sigma_f:", sig, "literature in dex:", {k: round(v, 3) for k, v in lit_dex.items()}); OUT["sigma_f"] = sig; OUT["sigma_lit_dex"] = lit_dex
json.dump(OUT, open(f"{FD}/fgas_review_diagnostics.json", "w"), indent=1)
# ── 5. the catalogue's own gas fraction and mass scale (item 17) ─────────────
from scipy.integrate import quad
from scipy.optimize import brentq
good = A["good"]; rcz = F.xc_cosmo().critical_density(z).to_value("Msun/Mpc3")
M500cat = 500 * rcz * 4 / 3 * np.pi * (r500 / 1e3) ** 3                 # M500 implied by the catalogue's L_X-based r500
fcat = A["mg_r500"] / M500cat


def m200_from_m500(m5, zz):
    l_ = np.log10(m5) + 0.15
    for _ in range(30):
        c_ = float(lx.diemer19_c200c(np.array([l_]), np.array([zz]))[0])
        x_ = brentq(lambda x: 500 / 200 * x ** 3 - mu(x * c_) / mu(c_), 0.2, 1.0); l_ = np.log10(m5) - np.log10(mu(x_ * c_) / mu(c_))
    return l_


lm200r5 = np.array([m200_from_m500(M500cat[i], z[i]) if np.isfinite(M500cat[i]) else np.nan for i in range(len(z))])
srow = {int(i): k for k, i in enumerate(sample["ID"])}; lmcat = np.log10(np.array([float(sample["M200C_CAT"][srow[int(i)]]) for i in ids]))
subg = good & (sd < 0.2)
cat = dict(f_cat_median=float(np.median(fcat[good])), f_cat_16_84=np.percentile(fcat[good], [16, 84]).tolist(), f_cat_subset=float(np.median(fcat[subg])),
           ours_minus_r500mass=float(np.median((mean - lm200r5)[good])), ours_minus_r500mass_subset=float(np.median((mean - lm200r5)[subg])),
           M200C_CAT_minus_r500mass=float(np.median((lmcat - lm200r5)[good])), ours_minus_M200C_CAT=float(np.median((mean - lmcat)[good])))
proj = {}
for beta in (2 / 3, 0.8):
    for xc in (0.1, 0.2):
        rho = lambda r: (1 + (r / xc) ** 2) ** (-1.5 * beta); sph = quad(lambda r: 4 * np.pi * r ** 2 * rho(r), 0, 1)[0]
        for Rm in (2.0, 3.0):
            cyl = quad(lambda r: 4 * np.pi * r ** 2 * rho(r), 0, Rm)[0] - quad(lambda r: 4 * np.pi * r * np.sqrt(max(r * r - 1, 0)) * rho(r), 1, Rm)[0]
            proj[f"beta{beta:.2f}_rc{xc}_los{Rm}"] = cyl / sph
print("5. catalogue:", cat, "\n   projected/spherical gas mass inside r500:", {k: round(v, 2) for k, v in proj.items()})
OUT["catalogue"] = cat; OUT["projected_over_spherical"] = proj
# literature f_gas near 10^14 Msun (M500): Eckert+16 relation; Akino+22 Table 1, ln(Mg E/1e12) = 1.95 + 1.29 ln(M500 E/1e14)
lit_f = {"Eckert16_1e14": 0.055, "Eckert16_1e14.5": 0.055 * 10 ** (0.5 * 0.21), "Akino22_1e14": 1e-2 * np.exp(1.95), "Akino22_1e14.5": 1e-2 * np.exp(1.95) * 10 ** (0.5 * 0.29),
         "Akino22_1e13.5": 1e-2 * np.exp(1.95) * 10 ** (-0.5 * 0.29)}
# mass offset that would bring f_gas from ours to theirs at fixed gas mass: dlog f = -dlogMtot(<r500,X)/dlogM * dlogM
need = {k: float(np.log10(0.102 / lit_f[k]) / dmt) for k in ("Eckert16_1e14", "Akino22_1e14")}
print("   literature f_gas:", {k: round(v, 3) for k, v in lit_f.items()}, "mass offset needed [dex]:", {k: round(v, 2) for k, v in need.items()})
OUT["lit_fgas"] = lit_f; OUT["mass_offset_needed_dex"] = need
# L_X-M at our pivot L_X/E = 10^43.26: Akino+22 Table 1 (0.5-2 keV total), ln(L E^-1/1e43) = 0.29 + 1.38 ln(M500 E/1e14)
lm500_akino = 14 + (np.log(10 ** 0.26) - 0.29) / 1.38 / np.log(10)
c_p = float(lx.diemer19_c200c(np.array([14.1 + 0.025 / rel["beta"][1]]), np.array([0.18]))[0]); x_p = brentq(lambda x: 500 / 200 * x ** 3 - mu(x * c_p) / mu(c_p), 0.2, 1.0)
lm500_ours = 14.1 - rel["alpha"][1] / rel["beta"][1] + np.log10(mu(x_p * c_p) / mu(c_p))   # M E at L/E = 10^43.26, gamma term zero at z_piv
print(f"   at L_X/E = 10^43.26: log M500c E ours {lm500_ours:.2f}, Akino+22 (0.5-2 keV) {lm500_akino:.2f}, Akino if our band is 0.1-2.4 keV (x1.6) {lm500_akino - np.log10(1.6) / 1.38:.2f}")
OUT["LM_at_pivot"] = dict(ours=float(lm500_ours), akino_same_band=float(lm500_akino), akino_if_ours_0p1_2p4=float(lm500_akino - np.log10(1.6) / 1.38))

# ── 6. what sets f_z at fixed L_X (items 2, 12, 15): regressions on L_X/E and log(1+z) ──
lLx_E = lLx - np.log10(np.sqrt(0.3 * (1 + z) ** 3 + 0.7)); lz = np.log10((1 + z) / 1.18)
lMt = A["logMtot_r500"]; mt = np.log10(np.nansum(P * np.where(np.isfinite(lMt), 10 ** lMt, 0), 1))
dec = {}
for lab, m in (("all", good), ("sub", subg)):
    Xd = np.c_[np.ones(m.sum()), lLx_E[m] - 43.26, lz[m]]
    bg = np.linalg.lstsq(Xd, np.log10(A["mg_r500"][m]), rcond=None)[0]; bt = np.linalg.lstsq(Xd, mt[m], rcond=None)[0]
    dec[lab] = dict(n=int(m.sum()), dlogMgas_dlog1pz=float(bg[2]), dlogMtot_dlog1pz=float(bt[2]), difference=float(bg[2] - bt[2]))
print("6. at fixed L_X/E:", dec); OUT["fz_decomposition"] = dec
json.dump(OUT, open(f"{FD}/fgas_review_diagnostics.json", "w"), indent=1)


# ── figures ──────────────────────────────────────────────────────────────────
def style(a):
    a.grid(color=GRID_C, lw=0.6); a.tick_params(colors=MUTED, labelsize=9)
    for s_ in ("top", "right"):
        a.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        a.spines[s_].set_color(MUTED)


fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
bins = np.linspace(0, 0.18, 73)
for lab, d, col, ls, n in (("all usable clusters", A, "#257de0", "-", int(A["good"].sum())), ("mass posterior sd < 0.2 dex", S, "#f47230", "--", int(S["good"].sum()))):
    h, e = np.histogram(d["pop_samples"][:, 3], bins, weights=d["pop_weights"], density=True)
    ax.step(e[:-1], h, where="post", color=col, lw=2, ls=ls, label=f"{lab} ({n} clusters)")
for k, v in lit_dex.items():
    ax.axvline(v, color=MUTED, lw=1, ls=":")
    ax.text(v, ax.get_ylim()[1] * 0.98, k.split(" (")[0], rotation=90, va="top", ha="right", fontsize=7.5, color=MUTED)
ax.set_xlabel(r"intrinsic scatter $\sigma_f$ of $\log_{10}M_{\rm gas}$ at fixed total mass [dex]", color=INK); ax.set_ylabel("posterior density", color=INK)
style(ax); ax.legend(fontsize=8, frameon=False, loc="center right")
ax.set_title("Intrinsic scatter of the gas fraction (dotted: literature scatter of $M_{\\rm gas}$ at fixed mass)", fontsize=9, color=INK)
fig.savefig(f"{OUTD}/fgas_sigma_f.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
ax.plot(sn, sd0, "o", color="#9aa0a6", ms=4, mec="white", mew=0.5, label="flux-conditional prior alone (before the cluster's lensing)")
ax.plot(sn, sd, "o", color="#257de0", ms=4, mec="white", mew=0.5, label="posterior (with the cluster's lensing)")
ax.axhline(0.2, color=MUTED, lw=1, ls="--"); ax.text(sn.max(), 0.21, "subset cut, 0.2 dex", ha="right", va="bottom", fontsize=8, color=MUTED)
ax.set_xscale("log"); ax.set_xticks([2, 3, 4, 5, 7, 10, 15, 20]); ax.set_xticklabels(["2", "3", "4", "5", "7", "10", "15", "20"]); ax.minorticks_off()
ax.set_xlabel("X-ray flux S/N (flux / flux error)", color=INK); ax.set_ylabel(r"sd of $\log_{10}M_{200c}$ [dex]", color=INK)
style(ax); ax.legend(fontsize=8, frameon=False, loc="upper right")
ax.set_title(f"Width of each cluster's mass posterior ({len(sd)} p95 clusters)", fontsize=9.5, color=INK)
fig.savefig(f"{OUTD}/fgas_mass_widths.png", dpi=160); plt.close(fig)
print("wrote", OUTD)
