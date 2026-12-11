"""Gas-fraction tests requested by A. Finoguenov and L. Doubrawa (eSCALE, 2026-12-11).

1. Our lensing-calibrated masses against the catalogue's L_X-based calibration (log10 M200c = 14.589 + 0.640 (log Lx - 44)
   - 1.59 log E, Planck18): per-cluster posterior mean of log M200c (fiducial joint fit) and the flux-conditional prior
   alone (the lensing-calibrated L_X-M relation without the cluster's own lensing), against the catalogue M200C_CAT.
2. Selection: low-mass detections are upscattered in their X-ray properties below M500 ~ 5e13.  Quick check: refit the
   gas-fraction population model using only clusters whose mass posterior is above that mass with probability > 0.5 and
   > 0.84.
3. Gas fractions inside other apertures: the L_X-based catalogue r500 (as before), r500 of each grid mass (the lensing
   r500, marginalised over the mass posterior), and physical 300 and 500 kpc.
4. Gas-mass profiles per mass bin (tertiles of the posterior-mean mass, as in the f_gas figure): M_gas(< x r500)/M500 against
   x = r/r500 with r500 and M500 from each grid mass, averaged over the mass posterior; median and scatter per bin.

Cosmology.  The gas masses and the profile radii (mg_r at 200, 300, ..., 1500 kpc) are Planck18; our masses are in flat
LCDM (H0 70, Om 0.3).  The same sky aperture has radius r_ours = q r_P18 with q = D_A,ours / D_A,P18 (0.968 at z ~ 0.2), and
an X-ray gas mass scales as D_A^2.5, so M_gas,ours(< r) = q^2.5 M_gas,P18(< r / q).  Applied to every gas mass here,
including the catalogue-r500 case (the earlier report used the Planck18 values unconverted).

Profile interpolation: log-log in radius; below 200 kpc with the slope of the first two points, beyond the last finite
point with the slope of the last two; the posterior weight that needs either is recorded.  Gas-mass errors: the 68%
interval of each profile point, interpolated the same way.

Population model (all apertures): log10 M_gas = log10 f + log10 M_tot(< aperture | M) + e, e ~ N(0, s^2 + sigma_f^2),
    log10 f = f0 + fM (log10 M500c - 14.0) + fz log10((1 + z)/1.18),
marginalised over each cluster's mass posterior per draw of the joint-fit parameters and pooled over 40 draws, as
fgas_lensing.py (whose draws, seed and gas cuts are reused).  Mass variable M500c here (the team's convention); the earlier
report used M200c.
usage: python fgas_finoguenov.py OUT_DIR [--ncpu 15] [--ndraw 40]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
from astropy.cosmology import Planck18
from astropy.table import Table
from scipy import stats
from scipy.special import logsumexp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_escale_sel as F  # noqa: E402
from destacking import lx  # noqa: E402

GAS = os.path.expanduser("~/data/eSCALE_project/gas_mass_src_removed.fits")
FIT = f"{F.OUT}/joint_AB_p95_lssint_nuis_mislat_opt2lmin5.npz"
RP = np.arange(200, 1600, 100).astype(float)          # profile radii [kpc, Planck18]
LM5PIV, ZPIV, M500CUT = 14.0, 0.18, np.log10(5e13)
mu = lambda x: np.log1p(x) - x / (1 + x)


def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]); c /= c[-1]; return np.interp(q, c, x[o])


# ── mass posteriors per draw (same draws as fgas_lensing.py), cached ─────────
def posteriors(out, ndraw):
    cache = f"{out}/posteriors_{ndraw}.npz"
    if os.path.exists(cache):
        return dict(np.load(cache, allow_pickle=True))
    rng = np.random.default_rng(11)
    F.OPT["lam_min"] = 5.0; F.COV["mode"] = "lssint"; F.NUIS["on"] = True; F.MIS["mode"] = "latent"
    data = F.load_real("p95"); J = F.Joint(data, "AB")
    fit = np.load(FIT, allow_pickle=True); names = list(fit["param_order"]); X = fit["samples"]
    w = fit["weights"]; w = np.exp(w - w.max()) if w.min() < 0 else w; w = w / w.sum()
    PJ, P0, TH = [], np.zeros((J.N, len(F.GRID))), []
    for i in rng.choice(len(w), ndraw, p=w):
        p = {**dict(zip(names, X[i])), **F.FIX}; TH.append([p["alpha"], p["beta"], p["gamma"], p["sig_int"]])
        wk = F.weights(J.mp, J.x, p); lw, A0, A1 = J._latent_terms(p, wk)
        lp = lw + np.logaddexp(A0, A1); PJ.append(np.exp(lp - logsumexp(lp, 1, keepdims=True)))
        P0 += wk / wk.sum(1, keepdims=True)
    d = dict(PJ=np.array(PJ), P0=P0 / ndraw, theta=np.array(TH), ids=np.asarray(data["ids"]), z=np.asarray(J.x["z"], float))
    np.savez(cache, **d)
    return d


# ── NFW helpers ──────────────────────────────────────────────────────────────
def nfw_tables(z):
    """Per cluster and grid mass: c200c, r200c [kpc], r500c [kpc], log M500c (our cosmology)."""
    N, K = len(z), len(F.GRID)
    Z = np.repeat(z, K); LM = np.tile(F.GRID, N)
    c = lx.diemer19_c200c(LM, Z); rc = F.xc_cosmo().critical_density(Z).to_value("Msun/kpc3")
    r200 = (3 * 10 ** LM / (4 * np.pi * 200 * rc)) ** (1 / 3)
    xs = np.linspace(0.3, 1.0, 2001)                       # x = r500/r200: mean density inside = 500 rho_c
    g = 500 / 200 * xs[None, :] ** 3 - mu(xs[None, :] * c[:, None]) / mu(c)[:, None]
    i = np.argmax(g > 0, axis=1); x5 = xs[i - 1] + (xs[i] - xs[i - 1]) * (-g[np.arange(len(c)), i - 1]) / (g[np.arange(len(c)), i] - g[np.arange(len(c)), i - 1])
    lm5 = LM + np.log10(mu(x5 * c) / mu(c))
    sh = lambda a: a.reshape(N, K)
    return sh(c), sh(r200), sh(x5 * r200), sh(lm5)


def mtot_inside(r_kpc, lm200, c, r200):
    """NFW mass inside radius r [kpc] (3D), arrays broadcast."""
    return 10 ** lm200 * mu(r_kpc / r200 * c) / mu(c)


# ── gas profiles ─────────────────────────────────────────────────────────────
def interp_profile(prof, r):
    """log-log interpolation of one profile (14 points, NaN beyond some radius) at radii r [kpc, Planck18].
    Returns (log10 value, flag: 0 inside, 1 below 200 kpc, 2 beyond the last finite point)."""
    ok = np.isfinite(prof) & (prof > 0) & (prof < 1e16)
    lr, lv = np.log10(RP[ok]), np.log10(prof[ok]); x = np.log10(np.asarray(r, float))
    y = np.interp(x, lr, lv)
    lo, hi = x < lr[0], x > lr[-1]
    y = np.where(lo, lv[0] + (x - lr[0]) * (lv[1] - lv[0]) / (lr[1] - lr[0]), y)
    y = np.where(hi, lv[-1] + (x - lr[-1]) * (lv[-1] - lv[-2]) / (lr[-1] - lr[-2]), y)
    return y, np.where(lo, 1, np.where(hi, 2, 0))


def gas_at(c, r_ours, q, G):
    """log10 M_gas,ours(< r_ours) and its 68% half-width [dex] for cluster c; flags as interp_profile."""
    y, fl = interp_profile(G["mg_r"][c], r_ours / q[c])
    ylo, _ = interp_profile(G["mg_lo"][c], r_ours / q[c]); yhi, _ = interp_profile(G["mg_hi"][c], r_ours / q[c])
    return y + 2.5 * np.log10(q[c]), np.clip((yhi - ylo) / 2, 0.01, None), fl


# ── population fit ───────────────────────────────────────────────────────────
W = {}


def loglike(q, lP, lMg, sMg, lMt, X5, dz, sel=slice(None)):
    f0, fM, fz, sf = q
    m = f0 + fM * (X5 - LM5PIV) + fz * dz + lMt
    v = sMg ** 2 + sf ** 2
    ll = -0.5 * ((lMg - m) ** 2 / v + np.log(2 * np.pi * v)) + lP
    return logsumexp(np.where(np.isfinite(ll), ll, -np.inf), 1)[sel]


def fit_one(args):
    case, sel, j = args
    from nautilus import Prior, Sampler
    d = W[case]; S = np.flatnonzero(sel)
    lP = np.log(np.clip(W["PJ"][j][S], 1e-300, None))
    arrs = [a[S] for a in (d["lMg"], d["sMg"], d["lMt"], W["X5"])] + [W["dz"][S]]
    pr = Prior()
    for n_, d_ in (("f0", stats.uniform(-2.0, 2.0)), ("fM", stats.uniform(-2.0, 4.0)), ("fz", stats.uniform(-10.0, 20.0)), ("sigma_f", stats.uniform(0.001, 0.999))):
        pr.add_parameter(n_, dist=d_)
    smp = Sampler(pr, lambda p: float(np.sum(loglike((p["f0"], p["fM"], p["fz"], p["sigma_f"]), lP, *arrs))), n_live=500, seed=3 + j)
    smp.run(verbose=False, n_eff=1500)
    X, lw, _ = smp.posterior(); w = np.exp(lw - lw.max())
    # mean log10 f_gas per mass bin (fM = fz = 0), grid posterior in (f0, sigma_f)
    bins = []
    f0g, sfg = np.linspace(-2.0, 0.0, 401), np.linspace(0.005, 0.6, 60)
    for t in range(3):
        bt = np.flatnonzero(W["mbin"][S] == t)
        if len(bt) == 0:
            bins.append(None); continue
        a = [x[bt] for x in arrs]; L = np.empty((len(f0g), len(sfg)))
        for ib, s_ in enumerate(sfg):
            m = a[2][None] + f0g[:, None, None]; v = a[1][None] ** 2 + s_ ** 2
            ll = -0.5 * ((a[0][None] - m) ** 2 / v + np.log(2 * np.pi * v)) + lP[bt][None]
            L[:, ib] = logsumexp(np.where(np.isfinite(ll), ll, -np.inf), 2).sum(1)
        pa = np.exp(L - L.max()).sum(1); bins.append(pa / pa.sum())
    return case, j, X, w / w.sum(), bins


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--ncpu", type=int, default=15); ap.add_argument("--ndraw", type=int, default=40)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    D = posteriors(a.out, a.ndraw); PJ, P0, z = D["PJ"], D["P0"], D["z"]; P = PJ.mean(0); N, K = P.shape
    print(f"posteriors: {N} clusters x {len(PJ)} draws [{time.time() - t0:.0f}s]", flush=True)
    base = np.load(f"{F.D}/fgas/fgas_p95.npz", allow_pickle=True)
    assert np.all(base["ids"] == D["ids"]) and (len(PJ) != 40 or np.allclose(base["P"], P)), "draws differ from fgas_lensing.py"
    good = base["good"].copy(); cid = base["cid"]
    lm_mean = P @ F.GRID; lm0 = P0 @ F.GRID
    res = dict(n_clusters=int(N), n_usable=int(good.sum()), ndraw=int(len(PJ)))

    # ── test 1: masses against the catalogue calibration ────────────────────
    cat = Table.read(F.SAMPLE); row = {int(i): k for k, i in enumerate(cat["ID"])}; ix = np.array([row[int(i)] for i in D["ids"]])
    lcat = np.log10(np.asarray(cat["M200C_CAT"], float)[ix]); lLx = np.log10(np.asarray(cat["LX"], float)[ix])
    E = Planck18.efunc(z); lform = 14.589 + 0.640 * (lLx - 44) - 1.59 * np.log10(E)
    t1 = dict(catalogue_vs_formula_max_abs_dex=float(np.nanmax(np.abs(lcat - lform))),
              median_ours_minus_cat=float(np.median(lm_mean - lcat)), median_prior_minus_cat=float(np.median(lm0 - lcat)),
              h_conversion_note="M200c in h=0.70 vs Planck18 h=0.674: same halo, rho_c differs by 7.9%; r200c-defined masses differ by ~2-3%")
    qs = np.quantile(lLx, np.linspace(0, 1, 6)); qs[-1] += 1e-9; b = np.digitize(lLx, qs) - 1
    t1["lx_quintiles"] = [dict(logLx_median=float(np.median(lLx[b == t])), n=int((b == t).sum()),
                               ours_minus_cat=float(np.median(lm_mean[b == t] - lcat[b == t])),
                               prior_minus_cat=float(np.median(lm0[b == t] - lcat[b == t]))) for t in range(5)]
    res["test1"] = t1
    print(f"test 1: ours - catalogue log M200c, median {t1['median_ours_minus_cat']:+.3f} (prior alone {t1['median_prior_minus_cat']:+.3f}); "
          f"by L_X quintile " + ", ".join(f"{q_['ours_minus_cat']:+.3f}" for q_ in t1["lx_quintiles"]), flush=True)

    # ── apertures ────────────────────────────────────────────────────────────
    g = Table.read(GAS); grow = {int(c): k for k, c in enumerate(g["CID6722"])}; gi = np.array([grow.get(int(c), -1) for c in cid])
    G = {k: np.where((gi >= 0)[:, None], np.asarray(g[k], float)[np.maximum(gi, 0)], np.nan) for k in ("mg_r", "mg_lo", "mg_hi")}
    r500X = np.where(gi >= 0, np.asarray(g["r500"], float)[np.maximum(gi, 0)], np.nan)
    q = (F.xc_cosmo().angular_diameter_distance(z) / Planck18.angular_diameter_distance(z)).value
    c200, r200, r500, lm500 = nfw_tables(z)
    res["q_DA_median"] = float(np.median(q)); res["gas_factor_median"] = float(np.median(q ** 2.5))
    cases = {}
    for name in ("r500X", "r500WL", "300kpc", "500kpc"):
        lMg = np.full((N, K), np.nan); sMg = np.full((N, K), np.nan); lMt = np.full((N, K), np.nan); fl = np.zeros((N, K), int)
        for c_ in np.flatnonzero(good):
            if name == "r500X":
                r = np.full(K, q[c_] * r500X[c_]); Mt = mtot_inside(r, F.GRID, c200[c_], r200[c_])
            elif name == "r500WL":
                r = r500[c_]; Mt = 10 ** lm500[c_]
            else:
                r = np.full(K, float(name[:3])); Mt = mtot_inside(r, F.GRID, c200[c_], r200[c_])
            lMg[c_], sMg[c_], fl[c_] = gas_at(c_, r, q, G); lMt[c_] = np.log10(Mt)
        wex = [(P[good] * (fl[good] == f)).sum(1) for f in (1, 2)]
        cases[name] = dict(lMg=lMg, sMg=sMg, lMt=lMt)
        res.setdefault("extrapolated_weight", {})[name] = dict(below_200kpc_mean=float(np.mean(wex[0])), beyond_last_point_mean=float(np.mean(wex[1])),
                                                               clusters_over_10pct=int(np.sum((wex[0] + wex[1]) > 0.1)))
        print(f"aperture {name}: mean posterior weight extrapolated below 200 kpc {np.mean(wex[0]):.3f}, beyond the profile {np.mean(wex[1]):.3f} "
              f"({np.sum((wex[0] + wex[1]) > 0.1)} clusters > 10%)", flush=True)

    # ── selections, bins, fits ───────────────────────────────────────────────
    pabove = (P * (lm500 > M500CUT)).sum(1)
    sels = {"all": good, "pM500>0.5": good & (pabove > 0.5), "pM500>0.84": good & (pabove > 0.84)}
    res["selection_counts"] = {k: int(v.sum()) for k, v in sels.items()}
    lm5_mean = (P * lm500).sum(1); qb = np.quantile(lm_mean[good], [1 / 3, 2 / 3])
    mbin = np.digitize(lm_mean, qb)                                  # tertiles of posterior-mean M200c, as the f_gas figure
    W.update(cases); W.update(PJ=PJ, X5=lm500, dz=np.log10((1 + z) / (1 + ZPIV))[:, None], mbin=mbin)
    CONF = (("r500X", "all"), ("r500WL", "all"), ("300kpc", "all"), ("500kpc", "all"),
            ("r500X", "pM500>0.5"), ("r500WL", "pM500>0.5"), ("r500X", "pM500>0.84"), ("r500WL", "pM500>0.84"))
    jobs = [(cn, sels[sn], j) for cn, sn in CONF for j in range(len(PJ))]
    print(f"population fits: {len(jobs)} ({len(CONF)} configurations x {len(PJ)} draws) on {a.ncpu} cores [{time.time() - t0:.0f}s]", flush=True)
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        outs = pool.map(fit_one, jobs, chunksize=1)
    f0g = np.linspace(-2.0, 0.0, 401); nd = len(PJ); res["fits"] = {}
    for ci, (cn, sn) in enumerate(CONF):
        o = outs[ci * nd:(ci + 1) * nd]
        X = np.concatenate([x[2] for x in o]); w = np.concatenate([x[3] / nd for x in o])
        pop = {}
        for k_, n_ in enumerate(("f0", "fM", "fz", "sigma_f")):
            lo_, me, hi_ = wq(X[:, k_], w, [0.16, 0.5, 0.84]); pop[n_] = [float(me), float(me - lo_), float(hi_ - me)]
        sel = sels[sn]; bins = []
        for t in range(3):
            pa = sum(x[4][t] for x in o if x[4][t] is not None)
            st = sel & (mbin == t)
            if np.isscalar(pa) or st.sum() == 0:
                bins.append(None); continue
            cc = np.cumsum(pa); cc /= cc[-1]
            bins.append(dict(n=int(st.sum()), logM500_median=float(np.median(lm5_mean[st])),
                             log10_fgas=[float(np.interp(q_, cc, f0g)) for q_ in (0.16, 0.5, 0.84)]))
        key = f"{cn}|{sn}"
        res["fits"][key] = dict(n=int(sel.sum()), population=pop, bins=bins)
        np.savez(f"{a.out}/pop_{cn}_{sn.replace('>', 'gt')}.npz", X=X, w=w)
        print(f"  {key:22s} N={sel.sum():3d}  f(10^14) {10 ** pop['f0'][0]:.3f}  fM {pop['fM'][0]:+.2f} +{pop['fM'][2]:.2f}/-{pop['fM'][1]:.2f}  "
              f"fz {pop['fz'][0]:+.2f}  sigma_f {pop['sigma_f'][0]:.3f}  bins " +
              ", ".join(f"{10 ** b_['log10_fgas'][1]:.3f}" if b_ else "-" for b_ in bins), flush=True)

    # ── test 4: profiles M_gas(< x r500)/M500 per mass bin ───────────────────
    xg = np.geomspace(0.2, 2.0, 25); prof = np.full((N, len(xg)), np.nan); prof200 = np.full((N, len(xg)), np.nan)
    for c_ in np.flatnonzero(good):
        for which, R, LM, outp in (("500", r500[c_], lm500[c_], prof), ("200", r200[c_], F.GRID, prof200)):
            rr = xg[:, None] * R[None, :]                                    # (x, K) radii [kpc, ours]
            y, s_, fl = gas_at(c_, rr.ravel(), q, G); y = y.reshape(rr.shape); fl = fl.reshape(rr.shape)
            ok = fl == 0                                                      # no extrapolation in the profiles
            wk = P[c_][None, :] * ok; cov_ = wk.sum(1)
            ratio = (wk * 10 ** (y - LM[None, :])).sum(1) / np.where(cov_ > 0, cov_, 1)
            outp[c_] = np.where(cov_ > 0.9, ratio, np.nan)
    pr_out = {}
    for lab, A in (("r500", prof), ("r200", prof200)):
        pr_out[lab] = []
        for t in range(3):
            st = good & (mbin == t); v = A[st]
            n_ok = np.isfinite(v).sum(0)
            med = np.where(n_ok >= 20, np.nanmedian(v, 0), np.nan)
            p16, p84 = (np.where(n_ok >= 20, np.nanpercentile(v, q_, 0), np.nan) for q_ in (16, 84))
            sc = np.where(n_ok >= 20, np.nanstd(np.log10(v), 0), np.nan)
            pr_out[lab].append(dict(n=int(st.sum()), logM500_median=float(np.median(lm5_mean[st])), x=xg.tolist(), median=med.tolist(),
                                    p16=p16.tolist(), p84=p84.tolist(), scatter_dex=sc.tolist(), n_covered=n_ok.tolist()))
    res["profiles"] = pr_out
    i1 = np.argmin(abs(xg - 1.0))
    for t in range(3):
        b_ = pr_out["r500"][t]
        print(f"  profile bin {t + 1} (N={b_['n']}, median log M500 {b_['logM500_median']:.2f}): M_gas(<r500)/M500 median {b_['median'][i1]:.3f}, "
              f"scatter {b_['scatter_dex'][i1]:.3f} dex ({b_['n_covered'][i1]} covered)", flush=True)
    np.savez(f"{a.out}/profiles.npz", x=xg, prof500=prof, prof200=prof200, mbin=mbin, good=good, lm500_mean=lm5_mean, lm200_mean=lm_mean,
             lm200_prior=lm0, lcat=lcat, lLx=lLx, z=z, pabove=pabove)
    json.dump(res, open(f"{a.out}/fgas_finoguenov.json", "w"), indent=1)
    print(f"DONE fgas_finoguenov [{(time.time() - t0) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
