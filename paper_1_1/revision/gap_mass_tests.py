"""Gap-mass term vs gap-concentration coupling: can lensing tell them apart? (2026-12-08)

Truth configurations (DES-like noise, the 15,783 analysis clusters with their real z, richness and gap):
  A  rho_dm = 0.4, gamma_cm = 0     the gap tracks mass at fixed richness, no effect on concentration
  B  rho_dm = 0,   gamma_cm = 0.05  the gap changes concentration only
  C  rho_dm = 0.4, gamma_cm = 0.05  both (combined test); also fitted with model p11 (no scatter), as is B
Models fitted to each mock (maximum likelihood, all other parameters free):
  full   rho_dm free (the revision's model)
  norho  rho_dm fixed at 0 (paper 1.1-like: the gap can only act through concentration)
Expected if the two effects are separable: A/full gives gamma_cm ~ 0; A/norho shows a spurious gamma_cm > 0;
B/full and B/norho recover gamma_cm = 0.05 with rho_dm ~ 0.

Subcommands:
  rank                      gap ranks y_c (standard normal at fixed richness and redshift) -> OUT/gap_y.npy
  mock CONFIG SEED          -> OUT/mock_CONFIG_SEED.npz
  fit CONFIG SEED MODEL     -> OUT/fit_CONFIG_SEED_MODEL.json (prints one line per iteration)
  fisher CONFIG             -> OUT/fisher_CONFIG.npy (full model, at the truth, 3,000-cluster subset)
  summary                   -> OUT/summary.json and a table on stdout
"""
import glob, json, os, sys, time
import numpy as np
from scipy import optimize, stats
sys.path.insert(0, os.path.dirname(__file__))
import bench_latent_engine as B
from destacking import latent as E

from destacking.paths import OUT_Y6
OUT = os.path.join(OUT_Y6, "gap_mass_tests"); os.makedirs(OUT, exist_ok=True)
NAMES = list(B.THETA0) + ["rho_dm"]
WID = dict(B.WIDTH, rho_dm=0.05)
TRUTH = {"A": dict(B.THETA0, gamma_cm=0.0, rho_dm=0.4), "B": dict(B.THETA0, gamma_cm=0.05, rho_dm=0.0),
         "C": dict(B.THETA0, gamma_cm=0.05, rho_dm=0.4)}
# Model "p11" (added 2026-12-08, combined test): no mass-richness scatter -- the mass is fixed by the richness, as in
# paper 1.1 (sigma_lnlam -> 0, no richness measurement error, no gap-mass term); everything else as in the full model.
BOUNDS = dict(a=(1.2, 1.9), b=(0.3, 1.5), b_z=(-2, 2), sig_lnlam=(0.02, 1.0), c0=(0.0, 1.2), alpha_cm=(-1, 1), beta_cm=(-3, 3),
              gamma_cm=(-1, 1), f_mis=(0.01, 0.99), sigma_off=(0.05, 1.5), sig_lnc=(0.01, 1.0), rho_dm=(-0.8, 0.8))
QUAD = ("gh", 8, "split", 2)   # the DES-like setting chosen by the accuracy tests


def gap_rank(z, l, dm, k=400):
    """Conditional CDF of the gap among the k nearest clusters in (log10 richness, z), mapped to a standard normal."""
    from sklearn.neighbors import NearestNeighbors
    X = np.c_[(l - l.mean()) / l.std(), (z - z.mean()) / z.std()]
    idx = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X, return_distance=False)
    F = ((dm[idx] < dm[:, None]).sum(1) + 0.5 * (dm[idx] == dm[:, None]).sum(1)) / k
    return stats.norm.ppf(np.clip(F, 0.5 / k, 1 - 0.5 / k))


def engine(x, sub=None, noscatter=False):
    i = slice(None) if sub is None else sub
    return E.Engine(x["z"][i], x["l"][i], 0.0 * x["e"][i] if noscatter else x["e"][i], x["dm"][i], B.R, x["d"][i], x["C"][i], mass_quad=QUAD[0], K=QUAD[1],
                    off_quad=QUAD[2], O=QUAD[3], cscatter=True, gap_y=np.load(f"{OUT}/gap_y.npy")[i], chunk=2000)


def make_mock(cfg, seed):
    D = B.load(); y = np.load(f"{OUT}/gap_y.npy"); p = TRUTH[cfg]; rng = np.random.default_rng(1000 + seed); N = len(D["z"])
    eng = E.Engine(D["z"], D["l"], D["e"], D["dm"], B.R, np.where(D["mask"], 0.0, np.nan), D["C"], mass_quad="grid", off_quad="quantile", O=1)
    mf = np.linspace(11.8, 15.8, 801); m = np.empty(N)
    for i in range(0, N, 2000):
        sl = slice(i, min(i + 2000, N)); z = D["z"][sl]; n = len(z)
        s = np.sqrt((p["sig_lnlam"] / E.LN10) ** 2 + D["e"][sl] ** 2)
        mu_l = p["a"] + p["b"] * (mf[None] - E.MP) + p["b_z"] * eng.lzz[sl][:, None]
        lw = eng.lnn(np.broadcast_to(z[:, None], (n, len(mf))), np.broadcast_to(mf, (n, len(mf)))) - 0.5 * ((D["l"][sl][:, None] - mu_l) / s[:, None]) ** 2
        w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        mb = (w * mf).sum(1); sb = np.sqrt((w * mf ** 2).sum(1) - mb ** 2); u = (mf[None] - mb[:, None]) / sb[:, None]
        if p["rho_dm"] != 0:     # the gap tracks the mass deviation at fixed richness
            lw = lw - 0.5 * (y[sl][:, None] - p["rho_dm"] * u) ** 2 / (1 - p["rho_dm"] ** 2)
            w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        cdf = np.cumsum(w, 1); r = rng.random(n)
        m[sl] = mf[np.minimum((cdf < r[:, None]).sum(1), len(mf) - 1)] + rng.uniform(-0.0025, 0.0025, n)
    lns = rng.normal(0, p["sig_lnc"], N)
    mis = rng.random(N) < p["f_mis"]; roff = p["sigma_off"] * np.sqrt(-2 * np.log(rng.random(N)))
    lc = p["c0"] + p["alpha_cm"] * (m - E.MP) + p["beta_cm"] * eng.lzz + p["gamma_cm"] * D["dm"] + lns / E.LN10
    c = 10 ** lc; M = 10 ** m; r200 = (3 * M / (4 * np.pi * 200 * eng.rho_c)) ** (1 / 3); rs = r200 / c
    amp = M / (4 * np.pi * rs ** 2 * (np.log1p(c) - c / (1 + c))) / 1e12
    cen = E.nfw_centred(B.R[None, :] / rs[:, None]) * amp[:, None]
    lx_, ly, F = E.op.table(); f64 = E.Bilinear(lx_, ly, F, np.float64)
    off = f64(np.log(B.R[None, :] / rs[:, None]), np.log(np.maximum(roff, 1e-6) / rs)[:, None]) * amp[:, None]
    mu1 = np.where(mis[:, None], off, cen) + eng.bias(D["z"], m)[:, None] * eng.dsl
    d = np.full((N, len(B.R)), np.nan)
    for c_ in range(N):
        k = np.flatnonzero(D["mask"][c_]); d[c_, k] = rng.multivariate_normal(mu1[c_, k], D["C"][c_][np.ix_(k, k)])
    np.savez(f"{OUT}/mock_{cfg}_{seed}.npz", d=d, logM=m, **{k: D[k] for k in ("z", "l", "e", "dm", "C")})
    # check: correlation of the gap rank with the mass deviation from the inverted relation, at fixed richness
    dev = m - (E.MP + (D["l"] - p["a"] - p["b_z"] * eng.lzz) / p["b"])
    print(f"mock {cfg} {seed}: N={N}, corr(y, mass deviation) = {np.corrcoef(y, dev)[0, 1]:+.3f}", flush=True)


def lnl(eng, x, fixed):
    th = {k: v for k, v in zip(FREE, x * SC + T0)}; th.update(fixed)
    return eng.loglike(th)


def fit(cfg, seed, model):
    global FREE, SC, T0
    x = np.load(f"{OUT}/mock_{cfg}_{seed}.npz"); eng = engine(x, noscatter=(model == "p11")); tr = TRUTH[cfg]
    fixed = {"rho_dm": 0.0} if model == "norho" else ({"rho_dm": 0.0, "sig_lnlam": 1e-3} if model == "p11" else {})
    FREE = [k for k in NAMES if k not in fixed]
    SC = np.array([WID[k] for k in FREE]); T0 = np.array([tr[k] for k in FREE])
    bnds = [((BOUNDS[k][0] - tr[k]) / WID[k], (BOUNDS[k][1] - tr[k]) / WID[k]) for k in FREE]
    rng = np.random.default_rng(seed); x0 = np.clip(rng.normal(0, 1, len(FREE)), [b[0] for b in bnds], [b[1] for b in bnds])
    h = 0.2; t0 = time.perf_counter(); it = [0]; ncall = [0]

    def fg(xx):
        f0 = -lnl(eng, xx, fixed); g = np.zeros_like(xx)
        for j in range(len(xx)):
            e = np.zeros_like(xx); e[j] = h
            g[j] = (-lnl(eng, xx + e, fixed) + lnl(eng, xx - e, fixed)) / (2 * h)
        ncall[0] += 1 + 2 * len(xx)
        return f0, g

    def cb(xx):
        it[0] += 1
        print(f"iter {it[0]} calls {ncall[0]} t {time.perf_counter() - t0:.0f}s  gamma_cm {xx[FREE.index('gamma_cm')] * SC[FREE.index('gamma_cm')] + T0[FREE.index('gamma_cm')]:+.4f}"
              + (f"  rho_dm {xx[FREE.index('rho_dm')] * SC[FREE.index('rho_dm')] + T0[FREE.index('rho_dm')]:+.3f}" if "rho_dm" in FREE else ""), flush=True)

    r = optimize.minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bnds, callback=cb, options=dict(maxiter=300, ftol=1e-10, gtol=1e-3))
    best = {k: float(v) for k, v in zip(FREE, r.x * SC + T0)}; best.update(fixed)
    res = dict(cfg=cfg, seed=seed, model=model, N=int(len(x["z"])), best=best, truth=tr, success=bool(r.success), message=str(r.message),
               nit=int(r.nit), calls=ncall[0], seconds=time.perf_counter() - t0, max_abs_grad_scaled=float(np.max(np.abs(r.jac))),
               lnL=float(-r.fun), on_bound=[k for k, v, b in zip(FREE, r.x, bnds) if min(abs(v - b[0]), abs(v - b[1])) < 1e-3])
    json.dump(res, open(f"{OUT}/fit_{cfg}_{seed}_{model}.json", "w"), indent=1)
    print(f"DONE fit {cfg} {seed} {model}: gamma_cm {best['gamma_cm']:+.4f} rho_dm {best['rho_dm']:+.3f} success {r.success} "
          f"({r.message}) {ncall[0]} calls {res['seconds']:.0f}s", flush=True)


def fisher(cfg):
    x = np.load(f"{OUT}/mock_{cfg}_1.npz"); N = len(x["z"]); sub = np.sort(np.random.default_rng(3).choice(N, 3000, replace=False))
    eng = engine(x, sub); tr = TRUTH[cfg]; P = len(NAMES); H = np.array([WID[k] for k in NAMES]); T = np.array([tr[k] for k in NAMES])
    f = lambda t: eng.loglike(dict(zip(NAMES, t)))
    L0 = f(T); Hm = np.zeros((P, P))
    for i in range(P):
        ei = np.eye(P)[i] * H[i]; Hm[i, i] = (f(T + ei) - 2 * L0 + f(T - ei)) / H[i] ** 2
        for j in range(i):
            ej = np.eye(P)[j] * H[j]
            Hm[i, j] = Hm[j, i] = (f(T + ei + ej) - f(T + ei - ej) - f(T - ei + ej) + f(T - ei - ej)) / (4 * H[i] * H[j])
        print(f"fisher {cfg} row {i + 1}/{P}", flush=True)
    np.save(f"{OUT}/fisher_{cfg}.npy", -Hm * N / len(sub)); print(f"DONE fisher {cfg}")


def summary():
    rows = {}
    for f in sorted(glob.glob(f"{OUT}/fit_*.json")):
        r = json.load(open(f)); rows.setdefault((r["cfg"], r["model"]), []).append(r)
    out = {}
    for (cfg, model), rs in sorted(rows.items()):
        F = np.load(f"{OUT}/fisher_{cfg}.npy") if os.path.exists(f"{OUT}/fisher_{cfg}.npy") else None
        drop = {"norho": {"rho_dm"}, "p11": {"rho_dm", "sig_lnlam"}}.get(model, set())
        idx = [NAMES.index(k) for k in NAMES if k not in drop]
        # Fisher of the full model at the truth; not meaningful for the misspecified p11 model
        sig = np.sqrt(np.diag(np.linalg.inv(F[np.ix_(idx, idx)]))) if (F is not None and model != "p11") else None
        names = [NAMES[i] for i in idx]; o = {}
        for j, k in enumerate(names):
            v = np.array([r["best"][k] for r in rs]); t = rs[0]["truth"][k]
            o[k] = dict(truth=t, mean=float(v.mean()), scatter=float(v.std(ddof=1)) if len(v) > 1 else None, n=len(v),
                        fisher_sigma=float(sig[j]) if sig is not None else None,
                        bias_over_sigma=float((v.mean() - t) / sig[j]) if sig is not None else None,
                        mean_minus_truth_over_sem=float((v.mean() - t) / (v.std(ddof=1) / np.sqrt(len(v)))) if len(v) > 1 else None)
        o["_fits"] = dict(n=len(rs), all_success=all(r["success"] for r in rs), on_bound=sorted({b for r in rs for b in r["on_bound"]}))
        out[f"{cfg}/{model}"] = o
        g = o["gamma_cm"]; rr = o.get("rho_dm")
        print(f"{cfg}/{model:5s} n={len(rs)}  gamma_cm truth {g['truth']:+.3f} mean {g['mean']:+.4f} scatter {g['scatter'] or 0:.4f} "
              f"fisher {g['fisher_sigma'] or 0:.4f} bias/sigma {g['bias_over_sigma'] or 0:+.2f} (mean-truth)/sem {g['mean_minus_truth_over_sem'] or 0:+.1f}"
              + (f" | rho_dm truth {rr['truth']:+.2f} mean {rr['mean']:+.3f} scatter {rr['scatter'] or 0:.3f} fisher {rr['fisher_sigma'] or 0:.3f}" if rr else "")
              + f" | success {o['_fits']['all_success']} on_bound {o['_fits']['on_bound']}")
    json.dump(out, open(f"{OUT}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "rank":
        D = B.load(); y = gap_rank(D["z"], D["l"], D["dm"]); np.save(f"{OUT}/gap_y.npy", y)
        print(f"gap ranks: N={len(y)}, mean {y.mean():+.3f}, sd {y.std():.3f}, corr with log richness {np.corrcoef(y, D['l'])[0, 1]:+.3f}, "
              f"with z {np.corrcoef(y, D['z'])[0, 1]:+.3f}; Spearman(gap, richness) = {stats.spearmanr(D['dm'], D['l'])[0]:+.3f}")
    elif w == "mock":
        make_mock(sys.argv[2], int(sys.argv[3]))
    elif w == "fit":
        fit(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif w == "fisher":
        fisher(sys.argv[2])
    elif w == "summary":
        summary()
