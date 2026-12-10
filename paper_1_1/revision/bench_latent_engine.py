"""Accuracy and speed of the latent_engine.py quadratures (paper 1.1 referee response, 2026-12-08).

Data: the paper's 15,825 WaZP clusters with Delta m > 0 (z, NGALS, Delta m) and their real 6-bin covariances (DES Y3
galaxy bootstrap, ~/destacking_data archive), with mock data vectors drawn at THETA0 from the model with CONTINUOUS
offsets (exact offset profile at each cluster's own R_off) and a mass drawn from pi_c on a fine grid; richness errors
0.81 sqrt(NGALS) (the WaZP NGALS_UNC relation).
What matters for inference is the parameter dependence of the log-likelihood, so the error of a quadrature is
  err(theta) = [lnL_q(theta) - lnL_q(theta0)] - [lnL_ref(theta) - lnL_ref(theta0)]
over parameter points scattered around THETA0 (3x rough posterior widths for N ~ 16,000).
usage: python bench_latent_engine.py {mock,refconv,accuracy,timing} [OUT_DIR]
Environment: MOCK=lsst uses mock_lsst.npz for every stage: the LSST-like 8-bin grid (0.16-3.98 Mpc) with diagonal shape-noise
covariances from the DES ones, rescaled to the 8-bin areas and to 30 vs 6.7 sources per arcmin^2.
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from destacking import latent as E

from destacking.paths import DATA_ROOT, OUT_Y6
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT_Y6, "engine_bench")
TAG = "_lsst" if os.environ.get("MOCK") == "lsst" else ""
os.makedirs(OUT, exist_ok=True)
SRC = os.environ.get("BENCH_SRC", os.path.join(DATA_ROOT, "real_data", "wazp_real_data_f12_6bin_boot", "simulation_g00_gamma+0.0"))   # paper 1.1 real-data products (noise model)
R6 = np.logspace(-0.6, 0.6, 6)                                   # DES-like grid (bin centres, 0.25-3.98 Mpc)
R8 = np.logspace(np.log10(0.16), 0.6, 8)                         # LSST-like grid (paper 1.1: 8 bins, 0.16-3.98 Mpc)
R = R8 if TAG else R6
DENS = (6.7, 30.0)                                               # paper 1.1 source densities, DES-like / LSST-like [arcmin^-2]


def bin_areas(r):
    """Annulus areas [Mpc^2] of log bins centred on r, edges half a bin beyond the first and last centres."""
    h = np.log10(r[1] / r[0]) / 2
    e = 10 ** np.r_[np.log10(r) - h, np.log10(r[-1]) + h]
    return np.pi * (e[1:] ** 2 - e[:-1] ** 2)
THETA0 = dict(a=np.log10(35.0), b=0.8, b_z=0.0, sig_lnlam=0.30, c0=np.log10(4.0), alpha_cm=-0.10, beta_cm=-0.30,
              gamma_cm=0.05, f_mis=0.35, sigma_off=0.39, sig_lnc=0.35)
WIDTH = dict(a=0.01, b=0.03, b_z=0.1, sig_lnlam=0.02, c0=0.02, alpha_cm=0.03, beta_cm=0.1, gamma_cm=0.02, f_mis=0.05,
             sigma_off=0.03, sig_lnc=0.05)


def load():
    o = np.load(f"{SRC}/cluster_obs.npz"); s = np.load(f"{SRC}/simulated_data.npz")
    keep = (o["delta_m"] > 0) & (np.isfinite(s["data_vectors"]).sum(1) > 0)
    lam = o["Lambda"][keep]
    out = dict(z=o["z"][keep], l=np.log10(lam), e=0.81 / np.sqrt(lam) / np.log(10), dm=o["delta_m"][keep],
                mask=np.isfinite(s["data_vectors"][keep]), C=s["cov_matrices"][keep])
    if TAG:   # LSST-like: per-cluster shape-noise variance per unit area from the DES 6-bin covariance (median over measured
        #       bins of var_b x A_b), rescaled to the 8-bin areas and the LSST-like density; diagonal; every bin measured
        v6 = np.diagonal(out["C"], axis1=1, axis2=2); s_c = np.nanmedian(np.where(out["mask"], v6 * bin_areas(R6), np.nan), 1)
        v8 = s_c[:, None] / bin_areas(R8)[None, :] * (DENS[0] / DENS[1])
        out["C"] = np.einsum("nb,bc->nbc", v8, np.eye(len(R8))); out["mask"] = np.ones((len(s_c), len(R8)), bool)
    return out


def make_mock(seed=1):
    D = load(); rng = np.random.default_rng(seed); N = len(D["z"])
    eng = E.Engine(D["z"], D["l"], D["e"], D["dm"], R, np.where(D["mask"], 0.0, np.nan), D["C"], mass_quad="grid", off_quad="quantile", O=1)
    p = THETA0
    mfine = np.linspace(11.8, 15.8, 801)
    lw = []
    for i in range(0, N, 2000):
        sl = slice(i, min(i + 2000, N)); z = D["z"][sl]
        s = np.sqrt((p["sig_lnlam"] / E.LN10) ** 2 + D["e"][sl] ** 2); mu = E.MP + (D["l"][sl] - p["a"]) / p["b"]
        lw.append(eng.lnn(np.broadcast_to(z[:, None], (len(z), len(mfine))), np.broadcast_to(mfine, (len(z), len(mfine))))
                  - 0.5 * ((mfine[None] - mu[:, None]) / (s / p["b"])[:, None]) ** 2)
    lw = np.concatenate(lw); w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    m = np.array([rng.choice(mfine, p=wc) for wc in w]) + rng.uniform(-0.0025, 0.0025, N)
    lns = np.log(rng.lognormal(0, p["sig_lnc"], N))                 # concentration scatter at fixed mass (truth)
    mis = rng.random(N) < p["f_mis"]; roff = p["sigma_off"] * np.sqrt(-2 * np.log(rng.random(N)))
    # exact model for each cluster at its own (M, c, R_off)
    lc = p["c0"] + p["alpha_cm"] * (m - E.MP) + p["beta_cm"] * eng.lzz + p["gamma_cm"] * D["dm"] + lns / E.LN10
    c = 10 ** lc; M = 10 ** m; r200 = (3 * M / (4 * np.pi * 200 * eng.rho_c)) ** (1 / 3); rs = r200 / c
    amp = M / (4 * np.pi * rs ** 2 * (np.log1p(c) - c / (1 + c))) / 1e12
    cen = E.nfw_centred(R[None, :] / rs[:, None]) * amp[:, None]
    lx_, ly, F = E.op.table(); f64 = E.Bilinear(lx_, ly, F, np.float64)
    off = f64(np.log(R[None, :] / rs[:, None]), np.log(np.maximum(roff, 1e-6) / rs)[:, None]) * amp[:, None]
    mu1 = np.where(mis[:, None], off, cen) + eng.bias(D["z"], m)[:, None] * eng.dsl
    d = np.full((N, len(R)), np.nan)
    for c_ in range(N):
        k = np.flatnonzero(D["mask"][c_]); d[c_, k] = rng.multivariate_normal(mu1[c_, k], D["C"][c_][np.ix_(k, k)])
    np.savez(f"{OUT}/mock{TAG}.npz", d=d, logM=m, miscentred=mis, r_off=roff, lnc_scatter=lns, **{k: D[k] for k in ("z", "l", "e", "dm", "C")})
    print(f"mock: N={N}, log M median {np.median(m):.2f} (16-84 {np.percentile(m, 16):.2f}-{np.percentile(m, 84):.2f}), "
          f"miscentred {mis.mean():.2f}; S/N per cluster median {np.median(np.sqrt(np.nansum(mu1 ** 2 / np.diagonal(D['C'], axis1=1, axis2=2), 1))):.2f}")


def engine(mq, K, oq, O, sub=None, cs=True):
    x = np.load(f"{OUT}/mock{TAG}.npz"); i = slice(None) if sub is None else sub
    return E.Engine(x["z"][i], x["l"][i], x["e"][i], x["dm"][i], R, x["d"][i], x["C"][i], mass_quad=mq, K=K, off_quad=oq, O=O, cscatter=cs,
                    chunk=int(os.environ.get("CHUNK", "2000")), snr_model=os.environ.get("SNR_MODEL"))


def thetas(n=20, seed=7):
    rng = np.random.default_rng(seed); out = [dict(THETA0)]
    for _ in range(n):
        t = {k: v + 3 * WIDTH[k] * rng.standard_normal() for k, v in THETA0.items()}
        t["f_mis"] = float(np.clip(t["f_mis"], 0.02, 0.98)); t["sigma_off"] = abs(t["sigma_off"]); t["sig_lnc"] = abs(t["sig_lnc"])
        out.append(t)
    return out


def errs(lq, lr):
    dq = lq - lq[0]; dr = lr - lr[0]; return dq - dr


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "mock":
        make_mock()
    elif what in ("refconv", "accuracy"):
        x = np.load(f"{OUT}/mock{TAG}.npz"); N = len(x["z"]); rng = np.random.default_rng(3)
        sub = np.sort(rng.choice(N, 3000, replace=False))
        TH = thetas()
        if what == "refconv":
            cands = [("grid", 61, "quantile", 256), ("gh", 24, "quantile", 256), ("gh", 40, "quantile", 256),
                     ("gh", 40, "quantile", 512), ("gh", 40, "cells", 48)]
        else:
            cands = [("gh", 40, "quantile", 256)] + [(mq, K, oq, O) for mq, K in (("gh", 8), ("gh", 12), ("gh", 16))
                                                     for oq, O in (("quantile", 8), ("quantile", 12), ("quantile", 16), ("quantile", 24),
                                                                   ("laguerre", 8), ("laguerre", 12), ("laguerre", 16))] + [("grid", 61, "cells", 48)]
        if os.environ.get("CANDS"):   # "mq,K,oq,O;mq,K,oq,O;..." (first = reference)
            cands = [(c.split(",")[0], int(c.split(",")[1]), c.split(",")[2], int(c.split(",")[3])) for c in os.environ["CANDS"].split(";")]
        res = {}
        for cnd in cands:
            cache = f"{OUT}/lnl{TAG}_{'_'.join(map(str, cnd))}.npy"      # per-cluster lnL on the subset at the TH points
            if os.path.exists(cache):
                res[cnd] = np.load(cache); print(f"{cnd}: cached", flush=True); continue
            eng = engine(*cnd, sub=sub); t0 = time.perf_counter()
            res[cnd] = np.array([eng.loglike_per_cluster(t) for t in TH]); dt = (time.perf_counter() - t0) / len(TH)
            np.save(cache, res[cnd])
            print(f"{cnd}: {dt:.2f} s/call on {len(sub)} clusters", flush=True)
        ref = res[cands[0]]; Lref = ref.sum(1)
        summ = {}
        for cnd, v in res.items():
            e_tot = errs(v.sum(1), Lref) * (N / len(sub))               # coherent-error scaling to the full sample
            e_pc = (v - v[0]) - (ref - ref[0])                            # per-cluster parameter-dependent error
            summ[str(cnd)] = dict(max_abs_err_total_scaled=float(np.max(np.abs(e_tot))), rms_err_total_scaled=float(np.sqrt(np.mean(e_tot ** 2))),
                                  per_cluster_rms=float(np.sqrt(np.mean(e_pc[1:] ** 2))), per_cluster_max=float(np.max(np.abs(e_pc))),
                                  dlnL_ref_range=float(np.ptp(Lref) * N / len(sub)))
            print(f"{str(cnd):34s} max|err| (scaled to N={N}) {summ[str(cnd)]['max_abs_err_total_scaled']:8.3f}  rms {summ[str(cnd)]['rms_err_total_scaled']:8.3f}  "
                  f"per-cluster rms {summ[str(cnd)]['per_cluster_rms']:.2e} max {summ[str(cnd)]['per_cluster_max']:.2e}")
        print("spread of the reference lnL over the theta points (scaled):", round(float(np.ptp(Lref) * N / len(sub)), 1))
        json.dump(summ, open(f"{OUT}/{what}{TAG}{os.environ.get('RUN_TAG', '')}.json", "w"), indent=1)
        print("DONE", what, TAG, flush=True)
    elif what == "timing":
        cfgs = [(c.split(",")[0], int(c.split(",")[1]), c.split(",")[2], int(c.split(",")[3])) for c in sys.argv[3:]] or [("gh", 12, "quantile", 12)]
        for cnd in cfgs:
            eng = engine(*cnd); eng.loglike(THETA0); t0 = time.perf_counter()
            for t in thetas(3):
                eng.loglike(t)
            print(f"{cnd}: {(time.perf_counter() - t0) / 4:.2f} s/call at N={eng.N} (single thread, chunk {eng.chunk})", flush=True)
