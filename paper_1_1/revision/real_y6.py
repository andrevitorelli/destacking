"""Real-data input for the latent likelihood: the WaZP Y6 measurement (measure_y6.py on wazp_sample_y6.fits) in the
format of a sim_y6.py realisation, so fit_sim_y6.py and nautilus_sim_y6.py read either (paper 1.1 referee response).

Per stack s (paper 1.1 stacks, destacking.data.assign_stack_bins: 3 z x 4 NGALS x 2 Delta m; the lowest z edge is lowered
to include the sample's z < 0.1 clusters), from the clusters of the stack and their random points:
  * shear response R_s = 0.5 [ (sum W e1 / sum W)_1p - (..)_1m + (sum W e2 / sum W)_2p - (..)_2m ] / 0.02, one value per
    stack from all its sources in all radial bins (per-bin values are too noisy in the sparse inner bins);
  * random-point signal DS_rand,s = sum(w <S^-1> e_t) / (R_s sum W) over the stack's randoms, per radial bin;
  * boost B_s(R) = (sum W / N)_clusters / (sum W / N)_randoms on the 16-bin grid, fitted with 1 + B0 (R / 1 Mpc)^alpha
    (cluster-bootstrap errors; B0 >= 0, alpha <= 0) and evaluated at the 6 fit radii.  With --boost-norm (the paper
    1.1 revision input, real_y6_bnorm.npz, 2026-12-14) the raw boost is first divided by the stack's outer level A, the
    inverse-variance mean of the raw boost at R >= 2.5 Mpc (fit_boost): on WaZP Y6 the raw boost settles at ~0.98, not
    1, at 2.5-4 Mpc, and the plain fit then under-corrects the inner bins.
    With --boost-area (2026-12-16, the revision's fiducial input real_y6_barea.npz) the boost is a ratio of DENSITIES:
    weighted sources per unit unmasked area, B_s(R) = (sum W / sum A)_clusters / (sum W / sum A)_randoms, with A the
    unmasked area of each lens's bin (y6/lens_area_y6.py, MEAS/area.npz).  The outer deficit above is mask geometry:
    cluster annuli are 1.5% more masked than random annuli at 2.5-4 Mpc and 3-4% less within 0.5 Mpc, so the count boost
    is low outside and high inside; the density boost removes both, with no outer normalisation.
Per cluster c in stack s and radial bin b (6 bins, 0.19-5.25 Mpc):
    d = B_s(R_b) [ sum(w <S^-1> e_t) / (R_s sum W) - DS_rand,s ],
    var = B_s(R_b)^2 sigma_e^2 sum((w <S^-1>)^2) / (R_s sum W)^2      (population sigma_e^2, as the simulations),
    rdz = (sum w <S^-1> d<S^-1>_full/dz) / sum W                         (response to a common source-redshift shift),
bins with fewer than MIN_SRC sources unmeasured; clusters below the coverage cut (< 80% of a 3 Mpc disc) dropped.
Richness error e = NGALS_UNC / NGALS / ln 10 (per cluster, catalogue); z = ZPHOT; l = log10 NGALS; dm = DELTA_M_I.
The likelihood adds the large-scale-structure covariance L(z) and the intrinsic terms (destacking.latent).

usage: python real_y6.py MEAS_DIR SAMPLE.fits OUT.npz [--nboot 200] [--boost-norm | --boost-area]
       sbatch --job-name=real_y6 --cpus-per-task=2 --export=ALL,CMD="real_y6.py MEAS_DIR SAMPLE.fits OUT.npz" pyjob.slurm
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from destacking.data import STACK_NG_EDGES, STACK_Z_EDGES, assign_stack_bins   # noqa: E402
from destacking.paths import WAZP_CAT, Y6_PRODUCTS                            # noqa: E402

MIN_SRC, COVER_MIN = 10, 0.8
R6 = np.logspace(-0.6, 0.6, 6)


def response(sh, rows):
    """Whole-stack metadetect response from the sheared sums of the cluster rows (all radial bins)."""
    m = {k: sh[k][rows].sum((0, 2)) for k in ("1p", "1m", "2p", "2m")}          # (sum W, sum W e)
    e = {k: v[1] / v[0] for k, v in m.items()}
    return 0.5 * ((e["1p"] - e["1m"]) + (e["2p"] - e["2m"])) / 0.02


def boost_curve(n16_c, n16_r, nc, nr, area_c=None, area_r=None):
    """Raw boost per radial bin from the summed rows (row 1 = sum W) of nc clusters and nr random points: counts per lens,
    (sum W / N)_clusters / (sum W / N)_randoms, or, given the summed unmasked areas of the bins (area_c, area_r),
    densities (sum W / sum A)_clusters / (sum W / sum A)_randoms."""
    if area_c is not None:
        return (n16_c[1] / area_c) / (n16_r[1] / area_r)
    return (n16_c[1] / nc) / (n16_r[1] / nr)


def fit_boost(R, B, cov, norm):
    """Fit the boost curve B(R) exactly as the submitted paper did (wazp_stacked_analysis.fit_boost_models): GLS against
    the full cluster-bootstrap covariance cov, model 1 + B0 (R / Rs)^alpha (cluster_toolkit boost_powerlaw), start
    (0.3, 1.0, -1.0), bounds B0 in [0, 20], Rs in [0.01, 50] Mpc, alpha in [-10, 10].  Returns (A, B0', alpha) with the
    applied boost 1 + B0' R^alpha, B0' = B0 Rs^-alpha.  norm=True: A = the inverse-variance mean of B at R >= 2.5 Mpc and
    the fit is to B / A; else A = 1.
    (Restored 2026-12-16.  The Y6 port had replaced it by a diagonal-error fit with alpha <= 0: the precise, bootstrap-
    correlated outer points then counted as independent and pinned 5-6 of 24 stacks to a constant boost.)"""
    sd = np.sqrt(np.diag(cov)); ok = np.isfinite(B) & (sd > 0)
    if norm:
        o = ok & (R >= 2.5); A = float(np.sum(B[o] / sd[o] ** 2) / np.sum(1 / sd[o] ** 2))
    else:
        A = 1.0
    (B0, Rs, al), _ = curve_fit(lambda r, B0, Rs, al: 1 + B0 * (r / Rs) ** al, R[ok], B[ok] / A, p0=(0.3, 1.0, -1.0),
                                sigma=cov[np.ix_(ok, ok)] / A ** 2, absolute_sigma=True,
                                bounds=((0.0, 0.01, -10.0), (20.0, 50.0, 10.0)), maxfev=20000)
    return A, float(B0 * Rs ** -al), float(al)


def cluster_profiles(x, Rs, ds_rand, B, s2):
    """Delta Sigma, its shape-noise variance and the dz response of clusters from their 6-bin sums x (n, rows, B):
    row 1 sum W (W = w <S^-1> <S_full^-1>), row 2 sum w <S^-1> e_t, row 4 sum (w <S^-1>)^2, row 5 sum w <S^-1> dS_full^-1/dz;
    stack response Rs, random-point signal ds_rand (B,), boost B (B,), population ellipticity variance s2."""
    with np.errstate(invalid="ignore", divide="ignore"):
        d = B * (x[:, 2] / (Rs * x[:, 1]) - ds_rand)
        var = B ** 2 * s2 * x[:, 4] / (Rs * x[:, 1]) ** 2
        rdz = x[:, 5] / x[:, 1]
    return d, var, rdz


def main():
    """Command-line entry point (module docstring): read the measurement and the sample, compute per-stack response, random
    signal and boost, the per-cluster profiles and variances, apply the cuts, and write OUT.npz in the sim_y6 format."""
    ap = argparse.ArgumentParser(); ap.add_argument("meas"); ap.add_argument("sample"); ap.add_argument("out")
    ap.add_argument("--nboot", type=int, default=200)
    ap.add_argument("--boost-norm", action="store_true", help="boost relative to the outer level A (mean raw boost at R >= 2.5 Mpc): fit and apply B / A")
    ap.add_argument("--boost-area", action="store_true", help="density boost: weighted sources per unit unmasked area (MEAS/area.npz)")
    ap.add_argument("--ncpu", type=int, default=1, help="ignored (single process; accepted for pyjob.slurm)")
    a = ap.parse_args()
    assert not (a.boost_area and a.boost_norm), "--boost-area replaces --boost-norm"
    S = np.load(f"{a.meas}/sums.npz"); L = np.load(f"{a.meas}/lenses.npz")
    assert "dSfull/dz" in str(S["noshear_rows"]), "measurement without the dz-response row: rerun measure_y6.py"
    E16 = S["edges16"]; R16 = np.sqrt(E16[:-1] * E16[1:])
    # lens rows are not ordered by type: 'parent' is the sample row of a cluster and of each of its random points
    ci = np.flatnonzero(L["type"] == 0); ci = ci[np.argsort(L["parent"][ci])]
    assert np.array_equal(L["parent"][ci], np.arange(len(ci))), "cluster lens rows do not cover the sample rows"
    ri = np.flatnonzero(L["type"] == 1); ri = ri[np.argsort(L["parent"][ri], kind="stable")]
    cuts = np.searchsorted(L["parent"][ri], np.arange(len(ci) + 1))
    rnd_of = {j: ri[cuts[j]:cuts[j + 1]] for j in range(len(ci))}           # sample row -> random lens rows
    n6, n16 = S["s6_noshear"], S["s16_noshear"]
    A16 = np.load(f"{a.meas}/area.npz")["a16"] if a.boost_area else None                 # (N_lens, 16) unmasked areas
    ar = (lambda rows_: A16[rows_].sum(0)) if a.boost_area else (lambda rows_: None)
    sh = {k: S[f"s6_{k}"] for k in ("1p", "1m", "2p", "2m")}

    samp = Table.read(a.sample); assert np.array_equal(np.asarray(samp["ID"]), np.asarray(L["id"][ci])), "sample/lens order differs"
    cat = fits.open(WAZP_CAT)[1].data
    pos = {i: k for k, i in enumerate(np.asarray(cat["ID"]))}; k = np.array([pos[i] for i in np.asarray(samp["ID"])])
    z = np.asarray(cat["ZPHOT"][k], float); ng = np.asarray(cat["NGALS"][k], float); ngu = np.asarray(cat["NGALS_UNC"][k], float)
    dm = np.asarray(cat["DELTA_M_I"][k], float); snr = np.asarray(cat["SNR"][k], float); incosmo = np.asarray(cat["IN_COSMO"][k])

    zed = STACK_Z_EDGES.copy(); zed[0] = min(zed[0], z.min() - 1e-6)
    zb, nb, db, _, name = assign_stack_bins(z, ng, dm, z_edges=zed, ng_edges=STACK_NG_EDGES)
    assert np.all(name != ""), "clusters without a stack"

    # population shape noise, exactly as sim_y6.lensing (4e6 sources, seed 2)
    with h5py.File(f"{Y6_PRODUCTS}/sources_noshear.h5", "r") as f:
        w_, e1, e2 = f["w"][:], f["e1"][:], f["e2"][:]
    ii = np.sort(np.random.default_rng(2).choice(len(w_), 4000000, replace=False))
    ww = w_[ii].astype(float); s2 = float((ww ** 2 * (e1[ii].astype(float) ** 2 + e2[ii].astype(float) ** 2) / 2).sum() / (ww ** 2).sum())

    N = len(ci); d = np.full((N, 6), np.nan); var = np.full((N, 6), np.nan); rdz = np.zeros((N, 6)); stacks = {}
    rng = np.random.default_rng(20261214)
    for s in np.unique(name):
        mem = np.flatnonzero(name == s); rows = ci[mem]; rr = np.concatenate([rnd_of[j] for j in mem])
        Rs = response(sh, rows)
        r6 = n6[rr].sum(0); ds_rand = r6[2] / (Rs * r6[1])
        Bc = boost_curve(n16[rows].sum(0), n16[rr].sum(0), len(rows), len(rr), ar(rows), ar(rr))
        Bb = []
        for _ in range(a.nboot):
            pk = rng.choice(len(rows), len(rows)); pr = rows[pk]; prr = np.concatenate([rnd_of[j] for j in mem[pk]])
            Bb.append(boost_curve(n16[pr].sum(0), n16[prr].sum(0), len(pr), len(prr), ar(pr), ar(prr)))
        Bb = np.array(Bb); Bsd = np.nanstd(Bb, 0); Bcov = np.cov(Bb.T)
        A, B0, al = fit_boost(R16, Bc, Bcov, a.boost_norm)         # the submitted paper's fit (fit_boost); --boost-norm: relative to the outer level A
        o = np.isfinite(Bc) & (Bsd > 0) & (R16 >= 2.5)
        A_out = float(np.sum(Bc[o] / Bsd[o] ** 2) / np.sum(1 / Bsd[o] ** 2))          # outer level of the raw curve (diagnostic)
        B6 = 1 + B0 * R6 ** al
        d[mem], var[mem], rdz[mem] = cluster_profiles(n6[rows], Rs, ds_rand, B6, s2)
        stacks[s] = dict(n=len(rows), R=float(Rs), A=float(A), A_outer=A_out, B0=float(B0), alpha=float(al), B6=B6.tolist(), ds_rand6=ds_rand.tolist(),
                         B16=Bc.tolist(), B16_sd=Bsd.tolist(), B16_cov=Bcov.tolist(), R16=R16.tolist())
        print(f"{s:14s} N {len(rows):5d}  R {Rs:.4f}  A {A:.4f}  outer {A_out:.4f}  B(R6) {np.round(B6, 3).tolist()}  DS_rand {np.round(ds_rand, 2).tolist()}", flush=True)

    nsrc_b = n6[ci][:, 0]
    cov_ok = L["cov"][ci] >= COVER_MIN
    meas = cov_ok[:, None] & (nsrc_b >= MIN_SRC) & np.isfinite(d) & np.isfinite(var)
    d = np.where(meas, d, np.nan); var = np.where(meas, var, np.nan); rdz = np.where(meas, rdz, 0.0)
    C = np.zeros((N, 6, 6)); C[:, np.arange(6), np.arange(6)] = np.where(meas, var, 1.0)
    keep = meas.any(1)
    np.savez(a.out, R=R6, d=d[keep], C=C[keep], rdz=rdz[keep], sums6=n6[ci][keep], n_src=L["n_src"][ci][keep], sigma_e2=s2,
             ID=np.asarray(samp["ID"])[keep], z=z[keep], l=np.log10(ng[keep]), e=(ngu / ng / np.log(10))[keep], dm=dm[keep],
             log10_snr=np.log10(snr[keep]), in_cosmo=incosmo[keep], stack=name[keep],
             meta=json.dumps(dict(boost_norm=bool(a.boost_norm), boost_area=bool(a.boost_area), meas=os.path.abspath(a.meas), sample=os.path.abspath(a.sample), min_src=MIN_SRC, cover_min=COVER_MIN,
                                  sigma_e2=s2, stacks=stacks, z_edges=zed.tolist(), ng_edges=STACK_NG_EDGES.tolist())))
    print(f"real data: {keep.sum()} of {N} clusters kept ({(~cov_ok).sum()} below the coverage cut); bins measured {meas[keep].mean():.3f}; "
          f"sigma_e^2 {s2:.4f}; IN_COSMO false for {(~incosmo[keep].astype(bool)).sum()} kept clusters -> {a.out}", flush=True)
    print("DONE real_y6", flush=True)


if __name__ == "__main__":
    main()
