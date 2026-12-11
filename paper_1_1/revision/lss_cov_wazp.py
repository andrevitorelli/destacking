"""Large-scale-structure covariance L(z) of individual WaZP Delta Sigma profiles from random points (paper 1.1 referee
response, 2026-12-10), as eSCALE's y6/lss_cov_randoms.py + y6/lss_cov_model.py, over the WaZP redshift range.

Input: a measure_y6.py output (clusters + random points; the simulator's estimator, sum(w <S^-1> e_t) / sum(w <S^-1> <S^-1>_full)).
Each random point carries the shape noise and the lensing by uncorrelated large-scale structure in its tangential profile,
and only the shape noise in its cross profile, so in lens-redshift bins
    L(z) = Cov[ds_t](z) - Cov[ds_x](z),      ds = sum(w S^-1 e) / (R_resp sum W),
with R_resp the metadetect response of the clusters' sources in the same redshift bin (randoms have no sheared sums).
A bin counts as measured if it has at least --min-src sources (default 10, the clusters' rule in the likelihood); element
(b, b') uses every random point with both bins measured (at high z the inner bins of many randoms have only a few sources,
whose noise would otherwise swamp the difference of covariances).
Errors: bootstrap over parent clusters.  Smooth model (eSCALE form, refitted):
    L_bb'(z) = s_b s_b' exp(-|ln R_b - ln R_b'| / lam),   s_b^2 = A [(1+z)/1.18]^q (R_b / 1.5 Mpc)^s,
held constant below z_floor = the median redshift of the lowest bin (written to the output; applied by destacking.lss).
Also printed: the Hoekstra (2003) analytic prediction ratio is in the referee-response report, not here.
usage: python lss_cov_wazp.py MEAS_DIR OUT_DIR [--nz 6] [--nboot 200] [--min-src 10]
"""
import argparse
import json
import os

import numpy as np
from scipy.optimize import least_squares

ap = argparse.ArgumentParser(); ap.add_argument("meas"); ap.add_argument("out")
ap.add_argument("--nz", type=int, default=6); ap.add_argument("--nboot", type=int, default=200)
ap.add_argument("--min-src", type=int, default=10, help="minimum sources for a bin to count as measured (clusters: 10)")
ap.add_argument("--compare", default=None, help="optional lss_cov_model.json of another sample (e.g. eSCALE) to compare the diagonal with")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
S = np.load(f"{a.meas}/sums.npz"); Lz = np.load(f"{a.meas}/lenses.npz")
E6 = S["edges6"]; R = np.sqrt(E6[1:] * E6[:-1]); B = len(R)
rnd = Lz["type"] == 1; z_all = Lz["z"]; par = Lz["parent"]
nsh = S["s6_noshear"]


def resp(m):
    """Metadetect response of the clusters' sources (all radial bins) for the lens mask m."""
    t = lambda v: S[f"s6_{v}"][m].sum(axis=(0, 2)); r = lambda v: t(v)[1] / t(v)[0]
    return 0.5 * ((r("1p") - r("1m")) + (r("2p") - r("2m"))) / 0.02


x = nsh[rnd]; z = z_all[rnd]; p = par[rnd]
okb = (x[:, 0] >= a.min_src) & (x[:, 1] > 0)                                  # (N, B): bin measured
ok = okb.any(1)
print(f"randoms: {rnd.sum()} ({len(np.unique(p))} parents); fraction with each bin measured (>= {a.min_src} sources): "
      f"{np.round(okb.mean(0), 3)}; clusters {(~rnd).sum()}")
edges = np.quantile(z[ok], np.linspace(0, 1, a.nz + 1)); edges[-1] += 1e-9


def pair_cov(t, xx, mb, w=None):
    """L = Cov[t] - Cov[x], element (b, b') over the rows with both bins measured (mb: (n, B) bool); w: integer
    bootstrap multiplicities per row (None = 1).  Returns (L, n_used)."""
    n, B_ = t.shape; L = np.full((B_, B_), np.nan); nu = np.zeros((B_, B_), int)
    w = np.ones(n) if w is None else w
    for i in range(B_):
        for j in range(i, B_):
            k = mb[:, i] & mb[:, j] & (w > 0); ww = w[k]; W = ww.sum()
            if W < 3:
                continue
            def cv(u):
                ui, uj = u[k, i], u[k, j]; mi, mj = np.sum(ww * ui) / W, np.sum(ww * uj) / W
                return np.sum(ww * (ui - mi) * (uj - mj)) / (W - 1)
            L[i, j] = L[j, i] = cv(t) - cv(xx); nu[i, j] = nu[j, i] = int(k.sum())
    return L, nu
rng = np.random.default_rng(1); res = []
for i in range(a.nz):
    zc = (~rnd) & (z_all >= edges[i]) & (z_all < edges[i + 1]); Rr = resp(zc)
    m = ok & (z >= edges[i]) & (z < edges[i + 1]); mb = okb[m]
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(mb, x[m, 2] / (Rr * x[m, 1]), 0.0); xx = np.where(mb, x[m, 3] / (Rr * x[m, 1]), 0.0)
    pp = p[m]
    L, nu = pair_cov(t, xx, mb)
    up, pinv_ = np.unique(pp, return_inverse=True); Lb = []
    for _ in range(a.nboot):
        cnt = np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up))
        Lb.append(pair_cov(t, xx, mb, cnt[pinv_].astype(float))[0])
    Lb = np.array(Lb)
    nb = mb.sum(0); mt = (t * mb).sum(0) / nb
    vx = np.array([np.var(xx[mb[:, b], b], ddof=1) for b in range(B)])
    st = np.array([np.std(t[mb[:, b], b], ddof=1) for b in range(B)])
    r = dict(z_lo=float(edges[i]), z_hi=float(edges[i + 1]), z_med=float(np.median(z[m])), n_rand=int(m.sum()), n_used=nu.tolist(),
             n_parent=int(len(up)), response=float(Rr), L=L.tolist(), L_err=np.nanstd(Lb, 0).tolist(), mean_t=mt.tolist(),
             mean_t_err=(st / np.sqrt(len(up))).tolist(), var_x=vx.tolist())
    res.append(r)
    d, e = np.diag(L), np.diag(np.nanstd(Lb, 0))
    print(f"z {edges[i]:.3f}-{edges[i + 1]:.3f}: {m.sum()} randoms ({len(up)} parents), response {Rr:.4f}; per bin used {np.diag(nu)}")
    print("   L_bb    " + " ".join(f"{v:8.1f}" for v in d) + "\n   +-      " + " ".join(f"{v:8.1f}" for v in e)
          + "\n   L/Var_x " + " ".join(f"{v:8.3f}" for v in d / np.array(r["var_x"])) + "\n   mean_t  " + " ".join(f"{v:+8.2f}" for v in r["mean_t"]))
Z = np.array([r["z_med"] for r in res]); Lm = np.array([r["L"] for r in res]); Le = np.array([r["L_err"] for r in res])
iu = np.triu_indices(B); lnR = np.log(R); dx = np.abs(lnR[:, None] - lnR[None, :])


def model(q, zz):
    sg = np.sqrt(np.exp(q[0]) * ((1 + zz) / 1.18) ** q[1] * (R / 1.5) ** q[2])
    return np.outer(sg, sg) * np.exp(-dx / np.exp(q[3]))


use = np.isfinite(Lm) & np.isfinite(Le) & (Le > 0)                                  # elements with data and an error
fit = least_squares(lambda q: np.concatenate([((model(q, zz) - Lm[i]) / Le[i])[iu][use[i][iu]] for i, zz in enumerate(Z)]),
                    x0=[np.log(90.0), 1.0, -0.6, np.log(0.5)])
chi2 = float(np.sum(fit.fun ** 2)); dof = fit.fun.size - 4; names = ["lnA", "q", "s", "lnlam"]
JTJ = fit.jac.T @ fit.jac
if np.linalg.matrix_rank(JTJ) < 4:
    print("WARNING: smooth-model parameters not all constrained (too few random points?); errors from the pseudo-inverse")
cov = np.linalg.pinv(JTJ) * max(1.0, chi2 / dof); err = np.sqrt(np.abs(np.diag(cov)))
print(f"smooth model: chi2 {chi2:.1f} / {dof} (element errors treated as independent)")
for n_, v, e_ in zip(names, fit.x, err):
    print(f"   {n_:6s} {v:+.3f} +- {e_:.3f}")
for i, zz in enumerate(Z):
    print(f"   z {zz:.3f}: pulls of the diagonal {np.round((np.diag(Lm[i]) - np.diag(model(fit.x, zz))) / np.diag(Le[i]), 1)}")
esc = json.load(open(a.compare))["params_f0"] if a.compare else None
if esc:
    for zz in (0.2, 0.4, 0.6):
        print(f"   WaZP model / comparison model diagonal at z = {zz}: {np.round(np.diag(model(fit.x, zz)) / np.diag(model([esc['lnA'], esc['q'], esc['s'], esc['lnlam']], zz)), 2)}")
json.dump(dict(form="L_bb'(z) = s_b s_b' exp(-|lnR_b - lnR_b'|/lam), s_b^2 = A ((1+z)/1.18)^q (R_b/1.5)^s",
               z_floor=float(Z.min()), z_floor_note="below z_floor (median z of the lowest bin) L is held constant (destacking.lss)",
               params_f0=dict(zip(names, fit.x.tolist()), f=0.0), param_cov=cov.tolist(), chi2=chi2, dof=dof, radii=R.tolist(),
               bin_limits=np.c_[E6[:-1], E6[1:]].tolist(), zbins=res, units="Delta Sigma [Msun/pc^2], response-corrected, before boost",
               source=os.path.abspath(a.meas)), open(f"{a.out}/lss_cov_wazp.json", "w"), indent=1)
print("wrote", f"{a.out}/lss_cov_wazp.json")
