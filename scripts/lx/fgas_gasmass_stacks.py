"""Stacked lensing in tertiles of gas mass (eSCALE p95 x DES Y6; A. Finoguenov's request, 2026-12-11).

The per-cluster masses of the joint fit are mostly the lensing-calibrated L_X mass, so grouping clusters by gas mass and
averaging those masses folds the gas-L_X correlation back in.  A stacked lensing measurement per gas-mass bin measures the
mass of each group from its lensing alone.

Binning (usable gas masses, fgas_lensing.py cuts; 417 clusters), two variables:
  'r500X'  : the catalogue M_gas(< r500,X) (its L_X-based aperture), the team's quantity;
  '500kpc' : M_gas(< 500 kpc), an aperture that does not involve L_X.
Both converted to our cosmology (fgas_finoguenov.py: q = D_A,ours/D_A,P18, M_gas x q^2.5 at r/q).
Stacks: as stack_y6.py (random-point subtraction, boost from random points, one response per stack, 500 cluster
bootstraps carrying their randoms), on the 16-bin grid.  Fit: as fit_escale.fit_one_stack (NFW + two-halo, Diemer & Joyce
concentration, miscentring f_mis, sigma_off free; Sellentin-Heavens likelihood with N = members), at the members' mean
redshift.  The single-halo mass of a stack is an effective mass of the averaged profile, not the mean mass.
Gas fraction of a stack s inside r500 of its mass:  f_s = sum_c M_gas,c(< r500(M_s, z_c)) / sum_c M500(M_s, z_c);
and inside each member's r500,X:  sum_c M_gas,c(< r500,X) / sum_c M_tot(< r500,X | M_s, z_c).
Compared with the same members' joint-fit masses (posterior average of M_tot in the same apertures).
usage: python fgas_gasmass_stacks.py OUT_DIR [--nboot 500] [--ncpu 15]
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "y6"))
import fit_escale_sel as F  # noqa: E402
import fgas_finoguenov as FF  # noqa: E402
import stack_y6 as SY  # noqa: E402
from destacking import lx  # noqa: E402

MEAS = os.path.join(F.D, "y6", "meas_main_b")
VARS = {"r500X": "M_gas(< r500,X)", "500kpc": "M_gas(< 500 kpc)"}


def fit_stack(args):
    """fit_escale.fit_one_stack on an in-memory stack: posterior quantiles of log M200c, f_mis, sigma_off."""
    d, C, n, z, R, seed = args
    lx.set_cosmology()
    import xlensing.model as xm
    from nautilus import Prior, Sampler
    C = C + 1e-6 * np.eye(len(d)) * np.mean(np.diag(C)); Ci = np.linalg.inv(C)
    dsl = xm.Delta_Sigma_l(np.array([z]), R) / 1e12
    pr = Prior(); pr.add_parameter("logM", dist=(12.5, 15.5)); pr.add_parameter("f_mis", dist=(0.0, 1.0)); pr.add_parameter("sigma_off", dist=(0.01, 1.0))

    def ll(P):
        P = np.atleast_2d(P); k = len(P)
        mod = lx.nfw_profiles_lx(np.full(k, z), P[:, 0], R, f_mis=P[:, 1], sigma_off=P[:, 2], two_halo=True, ds_l=np.repeat(dsl, k, 0))
        r = d[None] - mod
        out = -0.5 * n * np.log1p(np.einsum("ni,ij,nj->n", r, Ci, r) / (n - 1))
        return np.where(np.isfinite(out), out, -1e30)

    smp = Sampler(pr, ll, n_live=1000, vectorized=True, pass_dict=False, seed=seed)
    smp.run(verbose=False, n_eff=3000)
    X, lw, _ = smp.posterior(); w = np.exp(lw - lw.max()); w /= w.sum()
    best = X[np.argmax(lw)]
    q = {nm: [float(FF.wq(X[:, j], w, qq)) for qq in (0.16, 0.5, 0.84)] for j, nm in enumerate(("logM", "f_mis", "sigma_off"))}
    mod = lx.nfw_profiles_lx(np.array([z]), np.array([best[0]]), R, f_mis=np.array([best[1]]), sigma_off=np.array([best[2]]),
                             two_halo=True, ds_l=dsl)[0]
    q["logM_samples"] = X[:, 0]; q["w"] = w; q["model_best"] = mod
    return q


def m500_r500(lm200, z):
    """M500c [Msun] and r500c [kpc] of NFW haloes of log M200c at redshifts z (Diemer & Joyce c, our cosmology)."""
    c, r200, r500, lm5 = FF.nfw_tables(np.atleast_1d(z))          # on F.GRID
    lm = np.atleast_1d(lm200)
    i = np.array([np.interp(l, F.GRID, np.arange(len(F.GRID))) for l in lm])
    pick = lambda A: np.array([np.interp(ii, np.arange(len(F.GRID)), A[k]) for k, ii in enumerate(i)])
    return 10 ** pick(lm5), pick(r500), pick(c), pick(r200)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--nboot", type=int, default=500); ap.add_argument("--ncpu", type=int, default=15)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    # measurement, as stack_y6.main
    S = np.load(f"{MEAS}/sums.npz"); L = np.load(f"{MEAS}/lenses.npz"); tab = Table.read(F.SAMPLE)
    cl_lens = np.flatnonzero(L["type"] == 0); assert np.all(L["id"][cl_lens] == np.asarray(tab["ID"]))
    rnd_of = {int(l): np.flatnonzero((L["type"] == 1) & (L["parent"] == L["parent"][l])) for l in cl_lens}
    SY.G.update(s6={k.split("_", 1)[1]: S[k] for k in S.files if k.startswith("s6_")}, s16={k.split("_", 1)[1]: S[k] for k in S.files if k.startswith("s16_")},
                rnd_of=rnd_of, lens_of=cl_lens, ids=np.asarray(tab["ID"]))
    E16 = S["edges16"]; R16 = np.sqrt(E16[:-1] * E16[1:])
    # usable gas masses and joint-fit posteriors (same draws as fgas_lensing / fgas_finoguenov)
    base = np.load(f"{F.D}/fgas/fgas_p95.npz", allow_pickle=True); good = base["good"]; ids = base["ids"]
    D = np.load(f"{F.D}/fgas/finoguenov/posteriors_40.npz"); P = D["PJ"].mean(0); z = D["z"]
    assert np.all(D["ids"] == ids)
    row = {int(i): k for k, i in enumerate(tab["ID"])}; srow = np.array([row[int(i)] for i in ids])
    g = Table.read(FF.GAS); grow = {int(c): k for k, c in enumerate(g["CID6722"])}; gi = np.array([grow.get(int(c), -1) for c in base["cid"]])
    G = {k: np.where((gi >= 0)[:, None], np.asarray(g[k], float)[np.maximum(gi, 0)], np.nan) for k in ("mg_r", "mg_lo", "mg_hi")}
    r500X = np.where(gi >= 0, np.asarray(g["r500"], float)[np.maximum(gi, 0)], np.nan)
    q = (F.xc_cosmo().angular_diameter_distance(z) / Planck18.angular_diameter_distance(z)).value
    c200, r200, r500, lm500 = FF.nfw_tables(z)
    U = np.flatnonzero(good)
    lmg = {"r500X": np.full(len(z), np.nan), "500kpc": np.full(len(z), np.nan)}
    for c_ in U:
        lmg["r500X"][c_] = FF.gas_at(c_, np.array([q[c_] * r500X[c_]]), q, G)[0][0]
        lmg["500kpc"][c_] = FF.gas_at(c_, np.array([500.0]), q, G)[0][0]
    print(f"{len(U)} usable clusters; stacks from {MEAS} [{time.time() - t0:.0f}s]", flush=True)

    res = dict(n_usable=int(len(U)), nboot=a.nboot, note="stack mass = single-halo effective mass of the averaged profile"); stacks = {}
    jobs, keys = [], []
    for var in VARS:
        edges = np.quantile(lmg[var][U], [0, 1 / 3, 2 / 3, 1]); edges[0] -= 1e-9; edges[-1] += 1e-9
        b = np.clip(np.searchsorted(edges, lmg[var][U], side="right") - 1, 0, 2)
        for t in range(3):
            m = U[b == t]
            st = SY.stack_boot(cl_lens[srow[m]], a.nboot, 9100 + 10 * list(VARS).index(var) + t)["16"]
            key = f"{var}_t{t}"; stacks[key] = dict(members=m, ds=st["ds"], cov=st["cov"], B=st["B"], R=st["R"], nboot_ok=st["nboot_ok"],
                                                     edges=[float(edges[t]), float(edges[t + 1])])
            jobs.append((st["ds"], st["cov"], len(m), float(z[m].mean()), R16, 1)); keys.append(key)
            print(f"  stack {key}: {len(m)} clusters, log M_gas {edges[t]:.2f}-{edges[t + 1]:.2f}, <z> {z[m].mean():.3f}, "
                  f"bootstraps ok {st['nboot_ok']} [{time.time() - t0:.0f}s]", flush=True)
    with mp.get_context("fork").Pool(min(a.ncpu, len(jobs))) as pool:
        fits = pool.map(fit_stack, jobs)
    for key, fq in zip(keys, fits):
        s = stacks[key]; m = s["members"]; var = key.rsplit("_", 1)[0]
        # stack gas fractions: inside r500 of the stack mass (per member z), and inside each member's r500,X
        out = {}
        for lab, LMs in (("16", fq["logM"][0]), ("50", fq["logM"][1]), ("84", fq["logM"][2])):
            M5, R5, cc, R2 = m500_r500(np.full(len(m), LMs), z[m])
            Mg5 = np.array([10 ** FF.gas_at(c_, np.array([r_]), q, G)[0][0] for c_, r_ in zip(m, R5)])
            MtX = 10 ** LMs * FF.mu(q[m] * r500X[m] / R2 * cc) / FF.mu(cc)
            out[lab] = (Mg5.sum() / M5.sum(), (10 ** lmg["r500X"][m]).sum() / MtX.sum(), float(np.log10(np.mean(M5))))
        # joint-fit masses of the same members (posterior averages)
        MtXj = np.array([np.sum(P[c_] * FF.mtot_inside(q[c_] * r500X[c_], F.GRID, c200[c_], r200[c_])) for c_ in m])
        Mg5j = np.array([np.sum(P[c_] * 10 ** FF.gas_at(c_, r500[c_], q, G)[0]) for c_ in m]); M5j = np.array([np.sum(P[c_] * 10 ** lm500[c_]) for c_ in m])
        res.setdefault(var, []).append(dict(
            n=int(len(m)), z_mean=float(z[m].mean()), logMgas_edges=s["edges"], logMgas_median=float(np.median(lmg[var][m])),
            logMgas_r500X_mean=float(np.log10(np.mean(10 ** lmg["r500X"][m]))),
            stack_logM200c=fq["logM"], stack_f_mis=fq["f_mis"], stack_sigma_off=fq["sigma_off"],
            stack_logM500=[out["16"][2], out["50"][2], out["84"][2]],
            stack_fgas_r500=[out["84"][0], out["50"][0], out["16"][0]], stack_fgas_r500X=[out["84"][1], out["50"][1], out["16"][1]],
            joint_logM500_mean=float(np.log10(np.mean(M5j))), joint_logM200c_mean=float(np.log10(np.mean(P[m] @ 10 ** F.GRID))),
            joint_fgas_r500=float(Mg5j.sum() / M5j.sum()), joint_fgas_r500X=float((10 ** lmg["r500X"][m]).sum() / MtXj.sum()),
            boost_inner=float(s["B"][2]), response=float(np.nanmean(s["R"]))))
        r = res[var][-1]
        print(f"  {key}: N={r['n']} stack log M500 {r['stack_logM500'][1]:.2f} (+{r['stack_logM500'][2] - r['stack_logM500'][1]:.2f}/-{r['stack_logM500'][1] - r['stack_logM500'][0]:.2f}) "
              f"joint {r['joint_logM500_mean']:.2f}; f_gas(<r500) stack {r['stack_fgas_r500'][1]:.3f} "
              f"(+{r['stack_fgas_r500'][2] - r['stack_fgas_r500'][1]:.3f}/-{r['stack_fgas_r500'][1] - r['stack_fgas_r500'][0]:.3f}) joint {r['joint_fgas_r500']:.3f}; "
              f"f_gas(<r500,X) stack {r['stack_fgas_r500X'][1]:.3f} joint {r['joint_fgas_r500X']:.3f}", flush=True)
    np.savez(f"{a.out}/gasmass_stacks.npz", R=R16, keys=np.array(keys), ds=np.array([stacks[k]["ds"] for k in keys]),
             cov=np.array([stacks[k]["cov"] for k in keys]), model=np.array([f["model_best"] for f in fits]),
             n=np.array([len(stacks[k]["members"]) for k in keys]))
    json.dump(res, open(f"{a.out}/gasmass_stacks.json", "w"), indent=1)
    print(f"DONE fgas_gasmass_stacks [{(time.time() - t0) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
