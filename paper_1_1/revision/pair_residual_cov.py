"""Cross-cluster covariance measured on the real overlapping pairs, including the clustering of clusters (paper 1.1
revision, 2026-12-15).

cross_cov_impact.py estimates how much the independent-cluster likelihood understates the errors, from a PREDICTED
cross-covariance of overlapping pairs: the shared shape noise (exact) plus the line-of-sight structure measured around
random-point pairs.  Random points carry no clusters, so that prediction misses what the clustering of clusters adds:
structure correlated with both clusters of a pair, and each cluster's own (uncertain) mass in its neighbour's profile.
This script measures the total cross term directly on the data and compares it with the prediction.

Linearised errors, as in cross_cov_impact.py.  For directions G_j (B x P per cluster: common log M shift, mass
redshift slope, common log c shift, log c slope with mass, log c slope with the gap) and per-cluster covariance C_j,
V_j = C_j^-1 G_j, F = sum_j G_j^T V_j, and the independent-cluster estimator has true covariance F^-1 (F + K_x) F^-1 with

    K_x = sum_{pairs i<j} (V_i^T C_ij V_j + V_j^T C_ji V_i).

Each cluster's score g_j = V_j^T r_j, with r_j = d_j - E[d_j | theta] its residual from the model expectation (the
average over its mass, concentration and centring distribution, including the two-halo term and the calibration
factors), has <g_i g_j^T> = V_i^T C_ij V_j.  So

    K_emp = sum_pairs (g_i g_j^T + g_j g_i^T) - <same sum over partner-permuted pairs>

estimates K_x with every source of cross-cluster covariance included.  The permutation term (partners shuffled among
the paired clusters, within redshift slices) removes the product of the mean residuals: paired clusters may sit in
denser regions than the model's mean two-halo term assumes, which shifts their mean residual; that is a mean (bias)
effect, not a covariance.  Its scatter over permutations is the noise of K_emp.

K_pred: the cross_cov_impact.py prediction (shared shape noise + random-pair LSS) for the same pairs, the same V_j and
the real profiles' normalisation (per-stack response and boost: each pair term is scaled by kappa_ia kappa_jb,
kappa = sqrt(C_real / C_meas), the ratio of the real profiles' shape-noise variance to the unboosted, global-response
variance of the measurement sums the prediction was built on).

Output: error understatement factors sqrt(diag(F^-1 (F + K) F^-1) / diag(F^-1)) (all five directions jointly) and
sqrt(1 + K_pp / F_pp) (one at a time) for K_pred and K_emp, with the permutation scatter of the latter; the mean score
of paired clusters (in units of the per-direction error); written to OUT json.

usage: python pair_residual_cov.py PARAMS_JSON OUT_JSON [--real NPZ] [--meas DIR] [--sample FITS] [--cross NPZ]
                                   [--lss-pairs NPZ] [--nperm 300] [--intrinsic] [--chunk 1000]
PARAMS_JSON: {"params": {name: value}} or {"best": {...}} (fit_sim_y6 output) - the model expectation is taken there.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from astropy.table import Table
from numpy.polynomial.hermite import hermgauss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import fit_sim_y6 as FS  # noqa: E402
from destacking import latent as E  # noqa: E402
from destacking import lss  # noqa: E402
from destacking.paths import OUT_Y6  # noqa: E402
from sim_y6 import MIN_SRC, DM_C  # noqa: E402

NAMES = ["logM shift", "mass z-slope", "log c shift", "log c mass slope", "log c gap slope"]


def expected_profiles(eng, p):
    """E[d_c | theta]: the model profile averaged over each cluster's mass, concentration and centring nodes, with the
    two-halo term and the calibration factors, as in Engine.loglike_terms.  (N, B)."""
    out = []
    for i0 in range(0, eng.N, eng.chunk):
        sl = slice(i0, min(i0 + eng.chunk, eng.N))
        m, lw = eng.mass_nodes(p, sl); dlc = None
        if eng.cexact:
            xc, wc = hermgauss(eng.cexact); K = m.shape[1]
            dlc = np.tile(np.sqrt(2) * p["sig_lnc"] * xc / E.LN10, K)
            lw = np.repeat(lw, eng.cexact, axis=1) + np.tile(np.log(wc / np.sqrt(np.pi)), K)[None, :]
            m = np.repeat(m, eng.cexact, axis=1)
        roff, lq = eng.offset_nodes(p, sl)
        mu, _ = eng.profiles(p, m, sl, roff, dlc)
        mu = np.asarray(mu, float)
        if eng.rdz is not None:
            mu = mu * ((1 + p["m_shear"]) * (1 + eng.rdz[sl] * p["dz_src"]))[:, None, None, :]
        mix = (1 - p["f_mis"]) * mu[:, :, 0, :] + p["f_mis"] * np.einsum("no,nkob->nkb", np.exp(lq), mu[:, :, 1:, :])
        out.append(np.einsum("nk,nkb->nb", np.exp(lw), mix))
    return np.concatenate(out)


def factors(F, K):
    """Error understatement: all directions jointly, and one at a time."""
    Fi = np.linalg.inv(F); Ct = Fi @ (F + K) @ Fi
    return np.sqrt(np.diag(Ct) / np.diag(Fi)), np.sqrt(1 + np.diag(K) / np.diag(F))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("params"); ap.add_argument("out")
    ap.add_argument("--real", default=os.path.join(OUT_Y6, "real", "real_y6_barea.npz"))
    ap.add_argument("--meas", default=os.path.join(OUT_Y6, "cov", "wazp"))
    ap.add_argument("--sample", default=os.path.join(OUT_Y6, "cov", "wazp_sample_y6.fits"))
    ap.add_argument("--cross", default=os.path.join(OUT_Y6, "cov", "cross", "cross_sn.npz"))
    ap.add_argument("--lss-pairs", default=os.path.join(OUT_Y6, "cov", "cross", "lss_cross.npz"))
    ap.add_argument("--nperm", type=int, default=300); ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--intrinsic", action="store_true", help="add c_ell C_ell + c_corr b_h T (at theta) to C_j")
    a = ap.parse_args(); t0 = time.perf_counter()
    J = json.load(open(a.params)); p = J.get("params") or J.get("best"); p = {k: float(v) for k, v in p.items()}

    # ── real profiles, engine, residuals ────────────────────────────────────────
    x = np.load(a.real); FS.set_priors(x)
    gy = FS.gap_rank(x["z"], x["l"], x["dm"])
    eng, _, _, lssp, _ = FS.make_engine(x, "full", None, None, mass_quad=FS.QUAD[0], K=FS.QUAD[1], off_quad=FS.QUAD[2],
                                        O=2, chunk=a.chunk, cscatter="gh6", snr_model=os.path.join(HERE, "wazp_snr_model.json"),
                                        gap_y=gy, binavg=4, rich_err="het")
    print(f"engine ready, N = {eng.N} [{time.perf_counter() - t0:.0f}s]", flush=True)
    d = x["d"]; meas = np.isfinite(d); N, B = d.shape; z = x["z"]; R = x["R"]
    Ed = expected_profiles(eng, p)
    r = np.where(meas, d - Ed, 0.0)
    print(f"expected profiles [{time.perf_counter() - t0:.0f}s]; mean residual / sqrt(shape-noise var) per bin "
          f"{np.round([np.mean(r[meas[:, b], b] / np.sqrt(x['C'][meas[:, b], b, b])) for b in range(B)], 3)}", flush=True)

    # ── per-cluster covariance, directions, V, F, scores ────────────────────────
    C = np.where(meas[:, :, None] & meas[:, None, :], x["C"], 0.0) + lss.matrix(z, R, **lssp)
    lzz = eng.lzz; l = x["l"]; dm = x["dm"]
    logM = E.MP + (l - p["a"] - p["b_z"] * lzz) / p["b"]

    def cen(lm, dc0=0.0):
        q = dict(p); q["c0"] = p["c0"] + dc0
        mu, _ = eng.profiles(q, lm[:, None], slice(0, N), np.full((N, 1), 1e-4))
        return np.asarray(mu[:, 0, 0, :], float), eng._aux
    h = 0.02
    dM = (cen(logM + h, -p["alpha_cm"] * h)[0] - cen(logM - h, p["alpha_cm"] * h)[0]) / (2 * h)     # concentration held fixed
    dC = (cen(logM, h)[0] - cen(logM, -h)[0]) / (2 * h)
    if a.intrinsic:
        _, (lnc, lnrs, c0p) = cen(logM)
        cr = eng.crel(lnc, lnrs).reshape(N, B, B).astype(float); c0p = np.asarray(c0p[:, 0], float)
        C += (p["c_ell"] * cr * c0p[:, :, None] * c0p[:, None, :] + p["c_corr"] * eng.bh(z, logM)[:, None, None] * eng.Tc.astype(float))
    G = np.stack([dM, dM * lzz[:, None], dC, dC * (logM - E.MP)[:, None], dC * (dm - DM_C)[:, None]], axis=2)
    P = G.shape[2]; V = np.zeros_like(G); F = np.zeros((P, P))
    for i in range(N):
        mm = meas[i]
        if mm.any():
            Vi = np.linalg.solve(C[i][np.ix_(mm, mm)], G[i][mm]); V[i][mm] = Vi; F += G[i][mm].T @ Vi
    g = np.einsum("nbp,nb->np", V, r)                                                            # scores (N, P)
    sig = np.sqrt(np.diag(np.linalg.inv(F)))

    # ── pairs: measurement indices -> real-profile indices ──────────────────────
    T = Table.read(a.sample); Lm = np.load(f"{a.meas}/lenses.npz"); cl = Lm["type"] == 0
    assert np.all(Lm["id"][cl] == T["ID"]), "sample and measurement cluster order differ"
    pos = {int(i_): k for k, i_ in enumerate(x["ID"])}
    to_real = np.array([pos.get(int(i_), -1) for i_ in T["ID"]])
    Q = np.load(a.lss_pairs); Ip, Jp = to_real[Q["i"]], to_real[Q["j"]]; keep = (Ip >= 0) & (Jp >= 0)
    print(f"{keep.sum()} of {len(keep)} overlapping pairs have both clusters in the real profiles", flush=True)

    # ── predicted cross term (cross_cov_impact.py), rescaled to the real profiles' normalisation ──────────────
    SS = np.load(f"{a.meas}/sums.npz"); S6 = SS["s6_noshear"][cl]
    tot = lambda v: SS[f"s6_{v}"][cl].sum(axis=(0, 2)); rr = lambda v: tot(v)[1] / tot(v)[0]
    RESP = 0.5 * ((rr("1p") - rr("1m")) + (rr("2p") - rr("2m"))) / 0.02
    X = np.load(a.cross); s2 = float(X["sigma_e2"])
    with np.errstate(invalid="ignore", divide="ignore"):
        var_m = s2 * S6[:, 4] / S6[:, 1] ** 2 / RESP ** 2                                      # measurement order
        kap_m = np.sqrt(np.einsum("nbb->nb", x["C"])[np.maximum(to_real, 0)] / var_m)            # real / measurement
    kap_m = np.where((to_real >= 0)[:, None] & np.isfinite(kap_m), kap_m, 0.0)
    key = {}
    Cij_sn = s2 * X["X"] / (S6[X["i"], 1][:, :, None] * S6[X["j"], 1][:, None, :]) / RESP ** 2
    for (i_, j_), c_ in zip(zip(X["i"], X["j"]), np.nan_to_num(Cij_sn)):
        key[(int(i_), int(j_))] = c_
    Csn = np.array([key.get((int(i_), int(j_)), np.zeros((B, B))) for i_, j_ in zip(Q["i"], Q["j"])])
    Aq, Bq, okq = Q["A"], Q["B"], Q["ok"]
    mA = (Aq[:, :, 0] >= MIN_SRC) & (Aq[:, :, 1] > 0) & okq[:, :, None]; mB = (Bq[:, :, 0] >= MIN_SRC) & (Bq[:, :, 1] > 0) & okq[:, :, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        tA, xA = (np.where(mA, Aq[:, :, k] / Aq[:, :, 1], 0.0) / RESP for k in (2, 3))
        tB, xB = (np.where(mB, Bq[:, :, k] / Bq[:, :, 1], 0.0) / RESP for k in (2, 3))
    mt = np.array([np.r_[tA[..., b][mA[..., b]], tB[..., b][mB[..., b]]].mean() for b in range(B)])
    num = np.einsum("pka,pkb->pab", tA - mt * mA, tB - mt * mB) - np.einsum("pka,pkb->pab", xA, xB)
    den = np.einsum("pka,pkb->pab", mA.astype(float), mB.astype(float))
    Clss = np.where(den > 0, num / np.maximum(den, 1), 0.0)
    Cpred = (Csn + Clss) * kap_m[Q["i"]][:, :, None] * kap_m[Q["j"]][:, None, :]
    Ip, Jp, Cpred, Csn_ = Ip[keep], Jp[keep], Cpred[keep], (Csn * kap_m[Q["i"]][:, :, None] * kap_m[Q["j"]][:, None, :])[keep]
    msk = meas[Ip][:, :, None] & meas[Jp][:, None, :]
    Kh = lambda Cx: np.einsum("nap,nab,nbq->pq", V[Ip], np.where(msk, Cx, 0.0), V[Jp])
    Kp = Kh(Cpred); Kp = Kp + Kp.T
    Ksn = Kh(Csn_); Ksn = Ksn + Ksn.T

    # ── empirical cross term, with the partner-permutation null ─────────────────
    Kr = np.einsum("np,nq->pq", g[Ip], g[Jp]); Kr = Kr + Kr.T
    U = np.unique(np.r_[Ip, Jp]); zs = np.digitize(z[U], np.arange(0.05, 0.75, 0.05))
    rng = np.random.default_rng(1); nulls = []
    for _ in range(a.nperm):
        perm = np.arange(N)
        for s in np.unique(zs):
            u = U[zs == s]; perm[u] = rng.permutation(u)
        Kn = np.einsum("np,nq->pq", g[Ip], g[perm[Jp]]); nulls.append(Kn + Kn.T)
    nulls = np.array(nulls); Kn0 = nulls.mean(0); Ke = Kr - Kn0

    fp = factors(F, Kp); fsn = factors(F, Ksn); fe = factors(F, Ke)
    fe_s = np.array([factors(F, Ke + (k - Kn0))[0] for k in nulls]).std(0)
    fe1_s = np.array([factors(F, Ke + (k - Kn0))[1] for k in nulls]).std(0)
    Jw = np.einsum("np,nq->pq", g - g.mean(0), g - g.mean(0))
    paired = np.zeros(N, bool); paired[U] = True
    mean_pair = g[paired].sum(0) / np.sqrt(np.diag(F)) / np.sqrt(paired.sum())               # in units of its own noise
    res = dict(params=p, params_source=J.get("source", a.params), n_clusters=int(N), n_pairs=int(len(Ip)), nperm=a.nperm,
               intrinsic=bool(a.intrinsic), directions=NAMES, sigma_F=sig.tolist(),
               factor_pred_sn_only=dict(joint=fsn[0].tolist(), single=fsn[1].tolist()),
               factor_pred=dict(joint=fp[0].tolist(), single=fp[1].tolist()),
               factor_emp=dict(joint=fe[0].tolist(), single=fe[1].tolist(), joint_sd=fe_s.tolist(), single_sd=fe1_s.tolist()),
               K_over_F_pred=(np.diag(Kp) / np.diag(F)).tolist(), K_over_F_emp=(np.diag(Ke) / np.diag(F)).tolist(),
               K_over_F_emp_sd=(nulls.std(0).diagonal() / np.diag(F)).tolist(),
               perm_mean_over_F=(np.diag(Kn0) / np.diag(F)).tolist(),
               within_cluster_score_var_over_F=(np.diag(Jw) / np.diag(F)).tolist(),
               paired_mean_score_z=mean_pair.tolist())
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{N} clusters, {len(Ip)} pairs, {a.nperm} permutations; per-cluster C: shape noise + L" + (" + intrinsic" if a.intrinsic else ""))
    print("error understatement factor (all five jointly):   predicted SN | predicted SN+LSS | measured (+- permutation sd)")
    for k, n in enumerate(NAMES):
        print(f"  {n:18s} {fsn[0][k]:.4f} | {fp[0][k]:.4f} | {fe[0][k]:.4f} +- {fe_s[k]:.4f}")
    print("one direction at a time:")
    for k, n in enumerate(NAMES):
        print(f"  {n:18s} {fsn[1][k]:.4f} | {fp[1][k]:.4f} | {fe[1][k]:.4f} +- {fe1_s[k]:.4f}")
    print("score variance / F (within-cluster check, includes latent scatter):", np.round(np.diag(Jw) / np.diag(F), 3))
    print("mean score of paired clusters (z-score):", np.round(mean_pair, 2), f"[{time.perf_counter() - t0:.0f}s]")


if __name__ == "__main__":
    main()
