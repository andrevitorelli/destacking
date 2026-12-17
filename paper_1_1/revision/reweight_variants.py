"""Systematic shifts of the real-data posterior by importance reweighting of the nautilus samples (paper 1.1 revision,
2026-12-16).

Maximum-likelihood fits of the real data stop at different points of flat directions (the miscentring fraction and
offset, rho_snr), so differences between ML fits of variants scatter by ~1 sigma.  Instead, the nautilus posterior of
the fiducial analysis is reweighted to each variant:
    w_i' = w_i exp[ln L_var(theta_i) + ln prior_var(theta_i) - ln L_fid(theta_i) - ln prior_fid(theta_i)],
on NSAMP samples drawn from the posterior (equal weights w_i), and the variant's median and 16/84 percentiles are
compared with the fiducial ones on the same samples.  The effective sample size (sum w')^2 / sum w'^2 tells whether the
variant's posterior is covered by the fiducial one; the Monte Carlo error of each shift comes from bootstrap resamples of
the samples.  ln L_fid is recomputed at every sample (and checked against nautilus's stored value).  The likelihood values
are checkpointed (OUT.partial.npz) every 200 samples, so a job that hits its time limit resumes where it stopped, and a
rerun with a larger --nsamp (same --seed) extends the same draws.

Variants (--variant NAME labels the output): a different input (--sim VAR_NPZ), despali (--hmf despali16), drop0
(--drop-bins 0), dz04 (dz_src prior width 0.04: prior ratio only, no likelihood calls).
usage: python reweight_variants.py NAUT_NPZ FID_NPZ OUT_JSON --variant NAME [--sim VAR_NPZ] [--hmf MODEL]
       [--drop-bins I] [--dz-prior SD] [--nsamp 3000] [--ncpu 37] [--seed 1]
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import fit_sim_y6 as F  # noqa: E402

ENGS = {}; NAMES = None; PTS = None


def build(path, hmf="tinker08", drop=""):
    """Fiducial-configuration engine (fit_sim_y6.make_engine) for input PATH, with the variant's mass function and dropped bins."""
    x = F.NpzDict(np.load(path)); F.set_priors(x)
    if drop:
        d = np.array(x["d"], float); d[:, [int(i) for i in drop.split(",")]] = np.nan; x["d"] = d
    kw = dict(mass_quad=F.QUAD[0], K=F.QUAD[1], off_quad=F.QUAD[2], O=2, chunk=1000, cscatter="gh6",
              snr_model=os.path.join(HERE, "wazp_snr_model.json"), gap_y=F.gap_rank(x["z"], x["l"], x["dm"]), binavg=4,
              rich_err="het", hmf=hmf)
    return F.make_engine(x, "full", None, None, **kw)[0]


def eval_one(i):
    """ln L of every engine at sample i."""
    th = dict(zip(NAMES, PTS[i]))
    return i, {k: float(e.loglike(th)) for k, e in ENGS.items()}


def ln_dz_prior(dz, sd):
    return stats.norm.logpdf(dz, 0.0, sd)


def summary(X, w):
    """Weighted 16/50/84 percentiles per column."""
    o = np.argsort(X, 0); out = []
    for j in range(X.shape[1]):
        c = np.cumsum(w[o[:, j]]); c /= c[-1]
        out.append([float(np.interp(q, c, X[o[:, j], j])) for q in (0.16, 0.5, 0.84)])
    return np.array(out)


def main():
    global NAMES, PTS
    ap = argparse.ArgumentParser(); ap.add_argument("naut"); ap.add_argument("fid"); ap.add_argument("out")
    ap.add_argument("--variant", required=True); ap.add_argument("--sim", default=None); ap.add_argument("--hmf", default="tinker08")
    ap.add_argument("--drop-bins", default=""); ap.add_argument("--dz-prior", type=float, default=None)
    ap.add_argument("--nsamp", type=int, default=3000); ap.add_argument("--ncpu", type=int, default=37); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nboot", type=int, default=500)
    a = ap.parse_args(); t0 = time.time()
    z = np.load(a.naut); NAMES = [str(n) for n in z["names"]]
    w = np.exp(z["log_w"] - z["log_w"].max()); w /= w.sum()
    rng = np.random.default_rng(a.seed); idx = rng.choice(len(w), a.nsamp, p=w)          # equal-weight posterior draws
    PTS = np.asarray(z["points"], float)[idx]; lnl_naut = np.asarray(z["log_l"], float)[idx]
    need_like = a.sim is not None or a.hmf != "tinker08" or a.drop_bins
    if need_like:
        ENGS["fid"] = build(a.fid)
        ENGS["var"] = build(a.sim or a.fid, a.hmf, a.drop_bins)
        print(f"engines built [{time.time() - t0:.0f} s]; {a.nsamp} samples on {a.ncpu} workers", flush=True)
        # checkpoint: OUT.partial.npz holds the sample indices and the ln L computed so far; a rerun with the same seed
        # (any --nsamp: the first draws are the same) reuses them
        part = a.out + ".partial.npz"; L = np.full((a.nsamp, 2), np.nan)
        if os.path.exists(part):
            pz = np.load(part); m = min(len(pz["idx"]), a.nsamp)
            assert np.array_equal(pz["idx"][:m], idx[:m]), "checkpoint from different draws (seed)"
            L[:m] = pz["L"][:m]
        todo = np.flatnonzero(~np.isfinite(L).all(1)); done = a.nsamp - len(todo)
        print(f"{done} samples from the checkpoint, {len(todo)} to compute", flush=True)

        def save():
            np.savez(part + ".tmp.npz", idx=idx, L=L); os.replace(part + ".tmp.npz", part)
        with mp.get_context("fork").Pool(a.ncpu) as pool:
            for i, r in pool.imap_unordered(eval_one, todo):
                L[i] = r["fid"], r["var"]; done += 1
                if done % 200 == 0 or done == a.nsamp:
                    save(); print(f"  {done}/{a.nsamp} [{(time.time() - t0) / 60:.1f} min]", flush=True)
        chk = float(np.max(np.abs(L[:, 0] - lnl_naut)))
        print(f"fiducial ln L recomputed vs nautilus: max |diff| {chk:.3f}", flush=True)
        dl = L[:, 1] - L[:, 0]
    else:
        L = None; chk = None; dl = np.zeros(a.nsamp)
    if a.dz_prior is not None:
        dz = PTS[:, NAMES.index("dz_src")]
        dl = dl + ln_dz_prior(dz, a.dz_prior) - ln_dz_prior(dz, F.PRIORS["dz_src"][1])
    wv = np.exp(dl - dl.max()); wv /= wv.sum(); ess = float(1 / np.sum(wv ** 2))
    w0 = np.full(a.nsamp, 1 / a.nsamp)
    S0, S1 = summary(PTS, w0), summary(PTS, wv)
    # Monte Carlo error of the median shifts: bootstrap over the samples
    bs = []
    for _ in range(a.nboot):
        j = rng.integers(0, a.nsamp, a.nsamp); ww = wv[j] / wv[j].sum()
        bs.append(summary(PTS[j], ww)[:, 1] - summary(PTS[j], w0[j] / w0[j].sum())[:, 1])
    bsd = np.std(bs, 0)
    res = dict(variant=a.variant, nsamp=a.nsamp, ess=ess, fid_check_max_abs_dlnL=chk, sim=a.sim, hmf=a.hmf,
               drop_bins=a.drop_bins, dz_prior=a.dz_prior, names=NAMES,
               fid={k: S0[j].tolist() for j, k in enumerate(NAMES)}, var={k: S1[j].tolist() for j, k in enumerate(NAMES)},
               shift_median={k: float(S1[j, 1] - S0[j, 1]) for j, k in enumerate(NAMES)},
               shift_mc_err={k: float(bsd[j]) for j, k in enumerate(NAMES)},
               dlnL=None if L is None else dict(mean=float(dl.mean()), sd=float(dl.std())), seconds=time.time() - t0)
    json.dump(res, open(a.out, "w"), indent=1)
    sig = {k: (S0[j, 2] - S0[j, 0]) / 2 for j, k in enumerate(NAMES)}
    print("  ".join(f"{k} {res['shift_median'][k]:+.4f}±{res['shift_mc_err'][k]:.4f} ({res['shift_median'][k] / sig[k]:+.2f}σ)"
                    for k in NAMES), flush=True)
    print(f"DONE reweight {a.variant}: ESS {ess:.0f} of {a.nsamp} [{(time.time() - t0) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
