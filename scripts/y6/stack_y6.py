"""DES Y6: stacks (boost from random points, random-point subtraction, response per stack and bin) and per-cluster
data vectors, written in the format the Lx fit code reads (2026-12-04).

Input: measure_y6.py output (stakes.pkl, sums.npz, lenses.npz) and its sample FITS.
The sample (build_sample_y6.py) is already cut on the Y6 footprint; it is copied to fitready/sample.fits and every
array below follows its row order.

Per stack s (clusters in a z x L_X/E(z) bin, with their random points), per radial bin:
    response  R_s = 0.5 [ (sum W e1 / sum W)_1p - (..)_1m + (sum W e2 / sum W)_2p - (..)_2m ] / 0.02     (estimator weights W),
              one value per stack from all its sources (all radial bins, 0.13-5 Mpc): per-bin responses scatter by
              +-0.2 in the sparse inner bins and blow up the bootstrap (kept as response_bin, diagnostic only)
    DS_lens   = sum(w <S^-1> e_t) / (R_s sum W)    and DS_rand likewise from the randoms (same response)
    boost     B = (sum W / N)_clusters / (sum W / N)_randoms ;   DS = B (DS_lens - DS_rand)
covariance from cluster bootstraps (clusters resampled with their randoms); B(R) fitted with 1 + B0 (R/Rs)^alpha.
Per cluster (joint fit, 6 bins): galaxy bootstrap of the stake (200 draws) with the inner (< 0.5 Mpc) variance floored at
the analytic shape-noise variance (as paper 1.1 / measure_escale.py), divided by its stack's response, minus its stack's
DS_rand; NOT boost-corrected (the fit multiplies by boosts.npz boost6, the stack's fitted B at the 6-bin radii).

Output fitready/: sample.fits, joint6.npz, boosts.npz, stacks.pkl + weights.npz (all clusters), subset_<s>/{stacks.pkl,
weights.npz} for p95 (3x3 stacks) and p90 (3x5);  run the fits with ESCALE_SAMPLE=fitready/sample.fits ESCALE_MEAS=fitready.
usage: python stack_y6.py MEAS_DIR SAMPLE.fits [--nboot 500] [--ncpu 16]
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle

import numpy as np
from astropy.table import Table
from scipy.optimize import curve_fit

SIGMA_E = 0.239
FLOOR_RMAX = 0.5
G = {}


def assign_bins(z, logLxE, nz, nl):
    """Redshift quantiles, then L_X/E(z) quantiles within each redshift bin (as build_escale_stacks.py)."""
    z_edges = np.quantile(z, np.linspace(0, 1, nz + 1)); z_edges[0] -= 1e-9; z_edges[-1] += 1e-9
    zb = np.clip(np.searchsorted(z_edges, z, side="right") - 1, 0, nz - 1)
    lb = np.zeros(len(z), int); l_edges = {}
    for i in range(nz):
        m = zb == i
        ed = np.quantile(logLxE[m], np.linspace(0, 1, nl + 1)); ed[0] -= 1e-9; ed[-1] += 1e-9
        lb[m] = np.clip(np.searchsorted(ed, logLxE[m], side="right") - 1, 0, nl - 1); l_edges[i] = ed
    return zb, lb, z_edges, l_edges


def stack_once(cl, rnd, grid):
    """Stack quantities for cluster rows cl and random rows rnd (lens indices) on grid '6' or '16'."""
    s = G[f"s{grid}"]
    nsh_c = s["noshear"][cl].sum(0); nsh_r = s["noshear"][rnd].sum(0)
    def mean_e(v, axis=None):
        x = s[v][cl].sum(0)
        if axis is None:                                   # whole stack (all radial bins): the response used
            x = x.sum(1); return x[1] / x[0]
        return x[1] / np.where(x[0] > 0, x[0], np.nan)
    R_bin = 0.5 * ((mean_e("1p", 1) - mean_e("1m", 1)) + (mean_e("2p", 1) - mean_e("2m", 1))) / 0.02   # diagnostic only
    R = 0.5 * ((mean_e("1p") - mean_e("1m")) + (mean_e("2p") - mean_e("2m"))) / 0.02 * np.ones(len(R_bin))
    ds_l = nsh_c[2] / (R * nsh_c[1]); ds_r = nsh_r[2] / (R * nsh_r[1])
    B = (nsh_c[1] / len(cl)) / (nsh_r[1] / max(len(rnd), 1))
    return dict(R=R, R_bin=R_bin, ds_lens=ds_l, ds_rand=ds_r, B=B, ds=B * (ds_l - ds_r), dsx=nsh_c[3] / (R * nsh_c[1]))


def stack_boot(cl_rows, nboot, seed):
    """Stack + cluster bootstrap (each resampled cluster brings its randoms)."""
    rnd_of = G["rnd_of"]
    rnd = np.concatenate([rnd_of[c] for c in cl_rows])
    out = {g: stack_once(cl_rows, rnd, g) for g in ("6", "16")}
    rng = np.random.default_rng(seed); D = {g: [] for g in ("6", "16")}; Bb = []
    for _ in range(nboot):
        pick = rng.choice(cl_rows, len(cl_rows), replace=True); rr = np.concatenate([rnd_of[c] for c in pick])
        for g in ("6", "16"):
            q = stack_once(pick, rr, g); D[g].append(q["ds"])
            if g == "16":
                Bb.append(q["B"])
    for g in ("6", "16"):
        d = np.array(D[g]); ok = np.all(np.isfinite(d), 1)
        out[g]["cov"] = np.cov(d[ok].T); out[g]["nboot_ok"] = int(ok.sum())
    b = np.array(Bb); out["16"]["B_cov"] = np.cov(b[np.all(np.isfinite(b), 1)].T)
    return out


def fit_boost(R, B, C):
    try:
        e = np.sqrt(np.clip(np.diag(C), 1e-12, None))
        p, _ = curve_fit(lambda r, B0, Rs, a: 1 + B0 * (r / Rs) ** a, R, B, p0=(0.3, 1.0, -1.0), sigma=e, absolute_sigma=True,
                         bounds=((0.0, 0.01, -10.0), (20.0, 50.0, 10.0)), maxfev=20000)
        return dict(B0=float(p[0]), Rs=float(p[1]), alpha=float(p[2]), failed=False)
    except Exception as exc:
        return dict(failed=True, error=repr(exc))


def boost_at(f, R):
    return np.ones_like(R) if f["failed"] else 1 + f["B0"] * (R / f["Rs"]) ** f["alpha"]


def cluster_vector(i):
    """Per-cluster galaxy-bootstrap data vector on the 6-bin grid (raw: no response, boost or random correction)."""
    from xlensing.data import bootstrap_signal
    from destacking.data import analytic_signal
    st = G["stakes"].get(int(G["ids"][i]))
    if st is None or st.shape[1] < 20:
        return i, None
    st = st.astype(float); BL6 = G["BL6"]
    dv, cov, _, _ = bootstrap_signal(st, BL6, Nboot=200)
    _, an = analytic_signal(st, BL6, SIGMA_E, min_gal=1); an = np.diag(an); d = np.diag(cov).copy()
    inner = BL6[:, 0] < FLOOR_RMAX; ok = np.isfinite(d) & np.isfinite(an) & inner; floored = ok & (an > d)
    cov = cov.copy(); cov[np.diag_indices_from(cov)] = np.where(floored, an, d)
    nk = ((st[4][:, None] > BL6[:, 0]) & (st[4][:, None] < BL6[:, 1])).sum(0)
    return i, (dv, cov, nk, floored)


def write_stacks(path, rows, tab, nz, nl, nboot, ncpu, R16, BL16):
    """Stacks for the sample rows `rows` (indices into the kept sample); weights K for those rows."""
    z = np.asarray(tab["Z"], float)[rows]; llx = np.log10(np.asarray(tab["LX_EZ"], float))[rows]
    zb, lb, z_edges, l_edges = assign_bins(z, llx, nz, nl)
    names, jobs = [], []
    for i in range(nz):
        for j in range(nl):
            m = (zb == i) & (lb == j); names.append((f"z{i}_lx{j}", i, j, m)); jobs.append(G["lens_of"][rows[m]])
    with mp.get_context("fork").Pool(ncpu) as pool:
        res = pool.starmap(stack_boot, [(jb, nboot, 7000 + k) for k, jb in enumerate(jobs)])
    stacks, fits = {}, {}
    for (nm, i, j, m), r in zip(names, res):
        fits[nm] = fit_boost(R16, r["16"]["B"], r["16"]["B_cov"])
        stacks[nm] = dict(z_bin=i, lx_bin=j, n_stacked=int(m.sum()), ids=np.asarray(tab["ID"])[rows[m]], z_mean=float(z[m].mean()),
                          logLxE_mean=float(llx[m].mean()), sigmas=r["16"]["ds"], sigmas_cov=r["16"]["cov"], boosts=r["16"]["B"],
                          boosts_cov=r["16"]["B_cov"], response=r["16"]["R"], response_bin=r["16"]["R_bin"], ds_rand=r["16"]["ds_rand"], xigmas=r["16"]["dsx"],
                          response6=r["6"]["R"], ds_rand6=r["6"]["ds_rand"], nboot_ok=r["16"]["nboot_ok"])
    os.makedirs(path, exist_ok=True)
    pickle.dump(dict(stacks=stacks, z_edges=z_edges, lx_edges=l_edges, radii=R16, bin_limits=BL16, boost_fits=fits, nboot=nboot,
                     note="Y6: sigmas = B (DS_lens - DS_rand), response per stack and bin applied; boost from random points"),
                open(f"{path}/stacks.pkl", "wb"))
    K = G["s16"]["noshear"][G["lens_of"][rows], 1, :]
    np.savez(f"{path}/weights.npz", ids=np.asarray(tab["ID"])[rows], K=K, radii=R16, bin_limits=BL16)
    member = {}
    for nm, i, j, m in names:
        for rid in np.flatnonzero(m):
            member[int(rows[rid])] = nm
    return stacks, fits, member


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meas"); ap.add_argument("sample"); ap.add_argument("--nboot", type=int, default=500); ap.add_argument("--ncpu", type=int, default=16)
    a = ap.parse_args()
    S = np.load(f"{a.meas}/sums.npz"); L = np.load(f"{a.meas}/lenses.npz")
    tab0 = Table.read(a.sample)
    cl_lens = np.flatnonzero(L["type"] == 0)                      # lens index of each sample row (same order as the sample)
    assert np.all(L["id"][cl_lens] == np.asarray(tab0["ID"]))
    keep = np.ones(len(cl_lens), bool)        # the sample is already cut on the Y6 footprint (build_sample_y6.py)
    tab = tab0[keep]; lens_of = cl_lens[keep]
    rnd_of = {int(l): np.flatnonzero((L["type"] == 1) & (L["parent"] == L["parent"][l])) for l in lens_of}
    G.update(s6={k.split("_", 1)[1]: S[k] for k in S.files if k.startswith("s6_")}, s16={k.split("_", 1)[1]: S[k] for k in S.files if k.startswith("s16_")},
             rnd_of=rnd_of, lens_of=lens_of, ids=np.asarray(tab["ID"]))
    E6, E16 = S["edges6"], S["edges16"]
    BL6 = np.c_[E6[:-1], E6[1:]]; BL16 = np.c_[E16[:-1], E16[1:]]
    R6 = np.sqrt(E6[:-1] * E6[1:]); R16 = np.sqrt(E16[:-1] * E16[1:])
    out = f"{a.meas}/fitready"; os.makedirs(out, exist_ok=True)
    tab.write(f"{out}/sample.fits", overwrite=True)
    print(f"sample: {len(tab0)} clusters (min Y6 coverage {L['cov'][cl_lens].min():.3f}); randoms per cluster: "
          f"{np.mean([len(v) for v in rnd_of.values()]):.1f}", flush=True)
    # stacks: all (3x5), p95 (3x3), p90 (3x5)
    rows_all = np.arange(len(tab))
    st_all, fit_all, mem_all = write_stacks(out, rows_all, tab, 3, 5, a.nboot, a.ncpu, R16, BL16)
    summary = {}
    for sub, nz, nl in (("p95", 3, 3), ("p90", 3, 5)):
        rows = np.flatnonzero(np.asarray(tab[sub.upper()], bool))
        st, fits, _ = write_stacks(f"{out}/subset_{sub}", rows, tab, nz, nl, a.nboot, a.ncpu, R16, BL16)
        summary[sub] = {nm: dict(n=s["n_stacked"], R_mean=float(np.nanmean(s["response"])), B_inner=float(s["boosts"][2]),
                                 boost_fit=fits[nm]) for nm, s in st.items()}
    summary["all"] = {nm: dict(n=s["n_stacked"], R_mean=float(np.nanmean(s["response"])), B_inner=float(s["boosts"][2]),
                               boost_fit=fit_all[nm]) for nm, s in st_all.items()}
    json.dump(summary, open(f"{out}/stacks_summary.json", "w"), indent=1, default=float)
    # per-cluster data vectors (joint fit), corrected with the response and random signal of the cluster's 'all' stack
    G["stakes"] = pickle.load(open(f"{a.meas}/stakes.pkl", "rb")); G["BL6"] = BL6
    n = len(tab); DV = np.full((n, 6), np.nan); COV = np.tile(np.eye(6), (n, 1, 1)); NK = np.zeros((n, 6), int); FL = np.zeros((n, 6), bool)
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        for i, r in pool.imap_unordered(cluster_vector, range(n), chunksize=4):
            if r is None:
                continue
            s = st_all[mem_all[i]]; Rr = s["response6"]
            dv, cov, nk, fl = r
            DV[i] = dv / Rr - s["ds_rand6"]; COV[i] = cov / np.outer(Rr, Rr); NK[i] = nk; FL[i] = fl
    valid = np.isfinite(DV)
    for i in range(n):
        COV[i] = np.where(np.isfinite(COV[i]), COV[i], 0.0); bad = ~valid[i]; COV[i][bad, bad] = 1.0
    np.savez(f"{out}/joint6.npz", ids=np.asarray(tab["ID"]), data_vectors=DV, cov_matrices=COV, n_k=NK, floored=FL,
             n_src=L["n_src"][lens_of], radii=R6, bin_limits=BL6, coverage_y6=L["cov"][lens_of])
    boost6 = np.array([boost_at(fit_all[mem_all[i]], R6) for i in range(n)])
    np.savez(f"{out}/boosts.npz", ids=np.asarray(tab["ID"]), boost6=boost6, stack=np.array([mem_all[i] for i in range(n)]), radii=R6)
    print(f"done: {int(np.isfinite(DV).all(1).sum())}/{n} clusters with all 6 bins; outputs in {out}", flush=True)


if __name__ == "__main__":
    main()
