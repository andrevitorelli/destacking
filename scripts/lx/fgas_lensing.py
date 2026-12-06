"""Gas fractions of the eSCALE clusters with lensing-calibrated masses (2026-12-05).

f_gas,c = M_gas(< r500,X) / M_tot(< r500,X), inside the catalogue aperture r500,X (gas_mass_src_removed.fits; r500 [kpc] is
an exact function of the catalogue L_X, i.e. an L_X-based aperture), so gas and total mass are measured inside the same
physical radius whatever relation set it.

Total mass: the posterior of each cluster's latent mass in the fiducial joint fit (complete likelihood: step-D covariance,
m and dz nuisances, latent miscentring; Y6 p95),
    P_ck = p(M_k | DS_c, F_c, theta) ∝ w_ck(theta) [(1 - f_mis) N(d_c; mu_ck0, C_ck) + f_mis sum_o p_o N(d_c; mu_cko, C_ck)],
for each of NDRAW posterior draws of theta (their average is the per-cluster marginal), and M_tot(<r) of the NFW halo of mass M200c,k with the Diemer & Joyce
concentration (3D, spherical).  The flux-conditional prior alone, w_ck averaged over the same draws, is kept to show how
much each cluster's own lensing adds.
Gas mass: mg_r500 with its 68% interval (lo, hi) as a lognormal of width (ln hi - ln lo)/2.  Clusters with non-finite or
> 1e15 Msun gas masses, an interval that does not bracket the value, or a 68% half-width above FGAS_SMAX (0.2 dex) are
excluded: the last cut removes failed measurements 1-2 dex above the M_gas-r500 trend, all with half-widths of 0.3-0.8 dex.

Population: log10 M_gas,c = log10 f(M, z) + log10 M_tot(< r500,X,c | M) + e,  e ~ N(0, s_c^2 + sigma_f^2),
    log10 f = f0 + fM (log10 M200c - 14.1) + fz log10((1 + z) / 1.18),
marginalised over each cluster's mass posterior on the grid.  All clusters share the scaling-relation parameters, so their
masses are correlated through theta: the population model is fitted separately for each theta draw (nautilus) and the
per-draw posteriors are pooled with equal weight.  This propagates the calibration uncertainty of the masses (above all gamma,
which sets their evolution) without letting the gas data recalibrate the relation.  The mean log10 f_gas and its scatter in
tertiles of redshift and of mass are pooled the same way (grid posterior per draw).
usage: python fgas_lensing.py OUT_DIR [FIT_NPZ]
"""
import json
import os
import sys

import numpy as np
from astropy.table import Table
from scipy import stats
from scipy.special import logsumexp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_escale_sel as F
from destacking import lx

OUTD = sys.argv[1]; os.makedirs(OUTD, exist_ok=True)
FIT = sys.argv[2] if len(sys.argv) > 2 else f"{F.OUT}/joint_AB_p95_lssint_nuis_mislat_opt2lmin5.npz"
GAS = os.path.expanduser("~/data/eSCALE_project/gas_mass_src_removed.fits")
NDRAW, NS, LMPIV, ZPIV = 40, 4000, 14.1, 0.18
rng = np.random.default_rng(11)

# ── fiducial likelihood and per-cluster mass posteriors ──────────────────────
F.OPT["lam_min"] = 5.0; F.COV["mode"] = "lssint"; F.NUIS["on"] = True; F.MIS["mode"] = "latent"
data = F.load_real("p95"); J = F.Joint(data, "AB")
fit = np.load(FIT, allow_pickle=True); names = list(fit["param_order"]); X = fit["samples"]
w = fit["weights"]; w = np.exp(w - w.max()) if w.min() < 0 else w; w = w / w.sum()
P = np.zeros((J.N, len(F.GRID))); P0 = np.zeros_like(P); PJ = []; GAM = []
for i in rng.choice(len(w), NDRAW, p=w):
    p = {**dict(zip(names, X[i])), **F.FIX}; GAM.append(p["gamma"])
    wk = F.weights(J.mp, J.x, p)
    lw, A0, A1 = J._latent_terms(p, wk)
    lp = lw + np.logaddexp(A0, A1); pj = np.exp(lp - logsumexp(lp, 1, keepdims=True)); PJ.append(pj); P += pj
    P0 += wk / wk.sum(1, keepdims=True)
P /= NDRAW; P0 /= NDRAW
PJ = np.array(PJ)
sdj = np.sqrt(np.einsum("jck,k->jc", PJ, F.GRID ** 2) - np.einsum("jck,k->jc", PJ, F.GRID) ** 2)
print(f"  per-draw sd of log M200c: median {np.median(sdj):.3f} (the spread between draws is the shared calibration uncertainty)", flush=True)
lmean = P @ F.GRID; lsd = np.sqrt(P @ F.GRID ** 2 - lmean ** 2)
lmean0 = P0 @ F.GRID; lsd0 = np.sqrt(P0 @ F.GRID ** 2 - lmean0 ** 2)
print(f"mass posteriors ({J.N} clusters): sd of log M200c {np.median(lsd):.3f} median; flux-conditional prior alone {np.median(lsd0):.3f}; "
      f"ratio median {np.median(lsd / lsd0):.2f}", flush=True)

# ── gas masses inside r500,X ─────────────────────────────────────────────────
sample = Table.read(F.SAMPLE); ids = np.asarray(data["ids"])
srow = {int(i): k for k, i in enumerate(sample["ID"])}; cid = np.array([int(sample["CID"][srow[int(i)]]) for i in ids])
g = Table.read(GAS); grow = {int(c): k for k, c in enumerate(g["CID6722"])}
has = np.array([c in grow for c in cid]); gi = np.array([grow.get(c, 0) for c in cid])
mg, lo, hi, r500 = (np.where(has, np.asarray(g[k], float)[gi], np.nan) for k in ("mg_r500", "mg_lo500", "mg_hi500", "r500"))
good = has & np.isfinite(mg) & (mg > 0) & (mg < 1e15) & (lo > 0) & (lo < mg) & (hi > mg) & (hi < 1e16) & np.isfinite(r500)
SMAX = float(os.environ.get("FGAS_SMAX", "0.2"))   # gas-mass 68% half-width [dex]: the 17 failed measurements (1-2 dex above the
good &= (np.log10(hi) - np.log10(lo)) / 2 < SMAX   # M_gas-r500 trend) all have 0.3-0.8 dex; median 0.07 dex
bad200 = good & ~(np.isfinite(np.asarray(g["mg_r200"], float)[gi]) & (np.asarray(g["mg_r200"], float)[gi] < 1e15))
SDMAX = float(os.environ.get("FGAS_SDMAX", "inf"))   # sensitivity check: keep clusters whose mass posterior sd (dex) is below this
good &= lsd < SDMAX
print(f"gas masses: {has.sum()} of {J.N} matched; {good.sum()} usable at r500,X ({bad200.sum()} of these have an unusable mg_r200)", flush=True)
z = J.x["z"]
lmg = np.log10(mg); smg = (np.log10(hi) - np.log10(lo)) / 2

# ── total mass inside r500,X for every grid mass ─────────────────────────────
Z = np.repeat(z, len(F.GRID)); LM = np.tile(F.GRID, J.N)
c = lx.diemer19_c200c(LM, Z); rc = F.xc_cosmo().critical_density(Z).to_value("Msun/Mpc3")
r200 = (3 * 10 ** LM / (4 * np.pi * 200 * rc)) ** (1 / 3); mu = lambda x: np.log1p(x) - x / (1 + x)
Mt = (10 ** LM * mu(np.repeat(r500 / 1e3, len(F.GRID)) * c / r200) / mu(c)).reshape(J.N, -1)
lMt = np.log10(np.where(np.isfinite(Mt) & (Mt > 0), Mt, np.nan))

# per-cluster f_gas samples (mass from P, gas lognormal)
fg = np.full((J.N, 3), np.nan); lfs = {}
for c_ in np.flatnonzero(good):
    ok = np.isfinite(lMt[c_]); pk = np.where(ok, P[c_], 0); pk /= pk.sum()
    k = rng.choice(len(F.GRID), NS, p=pk); s = lmg[c_] + smg[c_] * rng.standard_normal(NS) - lMt[c_, k]
    fg[c_] = 10 ** np.percentile(s, [16, 50, 84]); lfs[c_] = s
print(f"f_gas(<r500,X) per cluster: median of medians {np.median(fg[good, 1]):.3f}, 16-84% of medians "
      f"{np.percentile(fg[good, 1], 16):.3f}-{np.percentile(fg[good, 1], 84):.3f}; median 68% width (dex) "
      f"{np.median(np.log10(fg[good, 2] / fg[good, 0]) / 2):.3f}", flush=True)


# ── population model, marginalised over the mass posteriors ──────────────────
G = np.flatnonzero(good); lMtG = lMt[G]; okG = np.isfinite(lMtG); lP = None
dLM = F.GRID[None, :] - LMPIV; dz = np.log10((1 + z[G]) / (1 + ZPIV))[:, None]


def loglike_pop(f0, fM, fz, sf, sel=slice(None)):
    m = f0 + fM * dLM + fz * dz + np.where(okG, lMtG, 0.0)
    v = smg[G][:, None] ** 2 + sf ** 2
    ll = -0.5 * ((lmg[G][:, None] - m) ** 2 / v + np.log(2 * np.pi * v))
    ll = np.where(okG, ll + lP, -np.inf)
    return logsumexp(ll, 1)[sel]


from nautilus import Prior, Sampler


def wq_(x, ww):
    o = np.argsort(x); cc = np.cumsum(ww[o]); cc /= cc[-1]; return float(np.interp(0.5, cc, x[o]))

pr = Prior()
for n_, d_ in (("f0", stats.uniform(-2.0, 2.0)), ("fM", stats.uniform(-2.0, 4.0)), ("fz", stats.uniform(-10.0, 20.0)), ("sigma_f", stats.uniform(0.001, 0.999))):
    pr.add_parameter(n_, dist=d_)
XS, WS = [], []
for j in range(NDRAW):   # population fit per theta draw, pooled with equal weight
    lP = np.log(np.clip(PJ[j][G], 1e-300, None))
    smp = Sampler(pr, lambda q: float(np.sum(loglike_pop(q["f0"], q["fM"], q["fz"], q["sigma_f"]))), n_live=500, seed=3 + j)
    smp.run(verbose=False, n_eff=1500)
    Xj, lwj, _ = smp.posterior(); wj = np.exp(lwj - lwj.max()); XS.append(Xj); WS.append(wj / wj.sum() / NDRAW)
Xs = np.concatenate(XS); ws = np.concatenate(WS)
lo_j = [wq_(Xj[:, 2], wj) for Xj, wj in zip(XS, WS)]
print(f"  fz per draw: median {np.median(lo_j):.2f}, spread between draws {np.std(lo_j):.2f}; correlation with the draw's gamma {np.corrcoef(lo_j, GAM)[0, 1]:+.2f}", flush=True)


def wq(x, ww, q):
    o = np.argsort(x); cc = np.cumsum(ww[o]); cc /= cc[-1]; return np.interp(q, cc, x[o])


pop = {}
for j, n_ in enumerate(("f0", "fM", "fz", "sigma_f")):
    lo_, me, hi_ = wq(Xs[:, j], ws, [0.16, 0.5, 0.84]); pop[n_] = [float(me), float(me - lo_), float(hi_ - me)]
print("population fit (log10 f = f0 + fM (log M200c - 14.1) + fz log10((1+z)/1.18), scatter sigma_f):", flush=True)
for n_, v in pop.items():
    print(f"  {n_:8s} {v[0]:+.3f} +{v[2]:.3f}/-{v[1]:.3f}", flush=True)
print(f"  -> f_gas at the pivot (M200c = 10^14.1, z = 0.18): {10 ** pop['f0'][0]:.3f}", flush=True)

# ── binned means: tertiles of z and of posterior-mean mass ───────────────────
f0g = np.linspace(-2.0, 0.0, 401); sfg = np.linspace(0.005, 0.8, 160)


def bin_mean(sel):
    global lP
    pa = np.zeros(len(f0g))
    for j in range(NDRAW):
        lP = np.log(np.clip(PJ[j][G], 1e-300, None))
        L = np.array([[np.sum(loglike_pop(a, 0.0, 0.0, b, sel)) for b in sfg] for a in f0g]); L = np.exp(L - L.max())
        pj = L.sum(1); pa += pj / pj.sum()
    pa /= pa.sum(); cc = np.cumsum(pa)
    return [float(np.interp(q, cc, f0g)) for q in (0.16, 0.5, 0.84)]


bins = {}
for lab, v in (("z", z[G]), ("logM200c", lmean[G])):
    q = np.quantile(v, [0, 1 / 3, 2 / 3, 1]); q[-1] += 1e-9; b = np.digitize(v, q) - 1
    bins[lab] = []
    for t in range(3):
        sel = b == t; r_ = bin_mean(np.flatnonzero(sel))
        bins[lab].append(dict(range=[float(q[t]), float(q[t + 1])], median=float(np.median(v[sel])), n=int(sel.sum()), log10_fgas=r_))
        print(f"  {lab} {q[t]:.3f}-{q[t + 1]:.3f} ({sel.sum()} clusters): mean log10 f_gas {r_[1]:+.3f} +{r_[2] - r_[1]:.3f}/-{r_[1] - r_[0]:.3f} "
              f"(f_gas {10 ** r_[1]:.3f})", flush=True)

np.savez(f"{OUTD}/fgas_p95.npz", ids=ids, cid=cid, z=z, good=good, P=P, P_prior=P0, grid=F.GRID, logM_mean=lmean, logM_sd=lsd,
         logM_mean_prior=lmean0, logM_sd_prior=lsd0, mg_r500=mg, mg_lo=lo, mg_hi=hi, r500_kpc=r500, logMtot_r500=lMt, fgas_16_50_84=fg,
         pop_samples=Xs, pop_weights=ws, gamma_draws=np.array(GAM), fz_draw_median=np.array(lo_j), sdmax=SDMAX)
json.dump(dict(fit=os.path.basename(FIT), sdmax=SDMAX, corr_fz_gamma=float(np.corrcoef(lo_j, GAM)[0, 1]), n_clusters=int(J.N), n_usable=int(good.sum()), population=pop, bins=bins,
               mass_sd_median=float(np.median(lsd)), mass_sd_prior_median=float(np.median(lsd0)),
               note="f_gas = M_gas(<r500,X)/M_tot(<r500,X); r500,X is the catalogue's L_X-based aperture; masses from the fiducial joint fit"),
          open(f"{OUTD}/fgas_p95.json", "w"), indent=1)
print("wrote", OUTD)
