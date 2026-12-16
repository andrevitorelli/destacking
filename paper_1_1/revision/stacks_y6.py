"""Stacks of a sim_y6.py realisation (or of the real-data input) and the forward-modelled stacked model, for the comparison
of the joint fit with stacking (paper 1.1 referee response; the two stacked analyses of paper 1.1, Sec. "Forward-Modelled
Stacking" and App. "Two-step versus forward-modelled stacking", ported to the Y6 hierarchical model).

Stacks (as paper 1.1): 3 redshift bins (edges 0.1, 0.3, 0.5, 0.7; the lowest lowered to include every cluster), 4 richness
bins (NGALS 25, 35, 55, 85, inf), and magnitude-gap terciles within each redshift-richness cell; stacks with >= MIN_N = 50
members are used.  The radial bins are the 6 bins of the joint fit, so the stacked and joint analyses see the same data:
    d_s,b = sum_{c in s} K_cb d_cb / sum_{c in s} K_cb,      K_cb = sums6[c, 1, b] = sum_j w_j <Sigma_cr^-1>_j^2,
with d_cb the cluster's measured profile (shape noise, large-scale-structure and intrinsic-profile noise included) and
K_cb = 0 where the bin is unmeasured.  Covariance: bootstrap over the stack's members (NBOOT = 500), as paper 1.1; the
Hartlap factor is applied in the likelihood.

Forward model of a stack: the members' EXPECTED profiles under the hierarchical model of destacking.latent (latent mass
with the halo mass function, forward richness relation with scatter and heteroscedastic richness error, SNR >= 3 stage,
gap-mass link; log-normal concentration scatter; latent miscentring with sigma_off,c = sigma_off (lambda_hat/40)^s_off;
two-halo term; bin-averaged), times the calibration nuisances, averaged with the estimator's weights:
    mu_s,b = sum_c K_cb (1 + m_sh)(1 + r_cb dz) E[DS_cb | theta] / sum_c K_cb,
    E[DS_cb] = sum_k w_ck [ (1 - f_mis) DS_cen(R_b; m_k, c_k) + f_mis DS_mis(R_b; m_k, c_k, sigma_off,c) + DS_2h(R_b; m_k) ],
with the mass and ln c nodes of the joint fit (8 Gauss-Hermite mass nodes x 6 ln c nodes).  DS_mis is the NFW profile
averaged over the Rayleigh offset distribution, from a table G(ln x, ln s) of the offset table of destacking.offsets
integrated over a Rayleigh distribution of width s (both in units of r_s; rayleigh_table below).  The halo-shape and
correlated-halo terms of the joint covariance have zero mean and do not enter mu_s; the stack bootstrap measures them.
"""
import os

import numpy as np
from numpy.polynomial.hermite import hermgauss

from destacking import latent as E
from destacking import offsets as op
from destacking.paths import DATA_ROOT

Z_EDGES = np.array([0.1, 0.3, 0.5, 0.7]); NG_EDGES = np.array([25., 35., 55., 85., np.inf]); MIN_N = 50; NBOOT = 500
NC = 6                                     # ln c Gauss-Hermite nodes (as the joint fit, cscatter="gh6")
RAY_CACHE = os.path.join(DATA_ROOT, "cache", "offset_profile_rayleigh_table.npz")


# ── stacks ──────────────────────────────────────────────────────────────────
def stack_labels(z, ngals, dm, min_n=MIN_N):
    """Stack index per cluster (-1: none or stack below min_n) and the list of (iz, ing, idm) labels.  Gap terciles are
    computed within each redshift-richness cell."""
    zed = Z_EDGES.copy(); zed[0] = min(zed[0], z.min() - 1e-6); zed[-1] = max(zed[-1], z.max() + 1e-6)
    iz = np.digitize(z, zed) - 1; ing = np.digitize(ngals, NG_EDGES) - 1
    lab = np.full(len(z), -1); names = []
    for i in range(len(zed) - 1):
        for j in range(len(NG_EDGES) - 1):
            cell = np.flatnonzero((iz == i) & (ing == j))
            if len(cell) == 0:
                continue
            t = np.quantile(dm[cell], [1 / 3, 2 / 3]); k = np.digitize(dm[cell], t)
            for q in range(3):
                mem = cell[k == q]
                if len(mem) >= min_n:
                    lab[mem] = len(names); names.append((i, j, q))
    return lab, names, zed


def build_stacks(x, nboot=NBOOT, seed=0, min_n=MIN_N):
    """Stacked profiles, bootstrap covariances and member weights of a sim_y6/real npz (dict-like)."""
    z, l, dm, d = (np.asarray(x[k], float) for k in ("z", "l", "dm", "d"))
    ng = 10 ** l
    K = np.where(np.isfinite(d), np.asarray(x[f"sums{len(x['R'])}"], float)[:, 1, :], 0.0); Kd = K * np.where(np.isfinite(d), d, 0.0)
    lab, names, zed = stack_labels(z, ng, dm, min_n)
    S, B = len(names), d.shape[1]; rng = np.random.default_rng(seed)
    ds = np.full((S, B), np.nan); Cs = np.full((S, B, B), np.nan); n = np.zeros(S, int)
    zm, lm, dmm, ngm = (np.zeros(S) for _ in range(4))
    for s in range(S):
        mem = np.flatnonzero(lab == s); n[s] = len(mem)
        with np.errstate(invalid="ignore", divide="ignore"):
            ds[s] = Kd[mem].sum(0) / K[mem].sum(0)
            cnt = np.stack([np.bincount(rng.integers(0, len(mem), len(mem)), minlength=len(mem)) for _ in range(nboot)])   # (nboot, n_s)
            bs = (cnt @ Kd[mem]) / (cnt @ K[mem])
        ok = np.isfinite(ds[s]) & np.all(np.isfinite(bs), 0)
        ds[s, ~ok] = np.nan
        Cs[s][np.ix_(ok, ok)] = np.cov(bs[:, ok], rowvar=False)
        zm[s], lm[s], dmm[s], ngm[s] = z[mem].mean(), l[mem].mean(), dm[mem].mean(), ng[mem].mean()
    return dict(names=np.array(names), lab=lab, d=ds, C=Cs, n=n, z_mean=zm, l_mean=lm, dm_mean=dmm, ngals_mean=ngm,
                K=K, z_edges=zed, nboot=nboot, min_n=min_n, R=np.asarray(x["R"], float))


def hartlap_inverses(st):
    """Per stack: indices of the valid bins and the Hartlap-corrected inverse covariance (paper 1.1, Eq. stacklike)."""
    out = []
    for s in range(len(st["n"])):
        ok = np.flatnonzero(np.isfinite(st["d"][s]))
        C = st["C"][s][np.ix_(ok, ok)]; C = C + 1e-6 * np.eye(len(ok)) * np.mean(np.diag(C))
        h = (st["n"][s] - len(ok) - 2) / (st["n"][s] - 1)
        out.append((ok, h * np.linalg.inv(C)))
    return out


# ── Rayleigh-averaged offset profile ────────────────────────────────────────
def rayleigh_table():
    """G(ln x, ln s) = int dy (y / s^2) exp(-y^2 / 2 s^2) F(x, y): the NFW Delta Sigma (units rho_s r_s) at x = R / r_s
    averaged over a Rayleigh offset distribution of width s (units r_s), F the offset table of destacking.offsets.
    Integrated over 6,000 log-spaced offsets with exact Rayleigh cell probabilities (cell edges at geometric midpoints)."""
    if os.path.exists(RAY_CACHE):
        t = np.load(RAY_CACHE); return t["lx"], t["ls"], t["G"]
    lx_, ly, F = op.table()
    Fi = E.Bilinear(lx_, ly, F, np.float64)
    y = np.geomspace(1e-4, 3000.0, 6000); e = np.r_[0.0, np.sqrt(y[1:] * y[:-1]), np.inf]
    ls = np.linspace(np.log(3e-3), np.log(100.0), 160)
    c = np.exp(-0.5 * (e[None, :] / np.exp(ls)[:, None]) ** 2); P = c[:, :-1] - c[:, 1:]            # (S, Y) cell probabilities
    Fy = Fi(lx_[:, None], np.log(y)[None, :])                                                        # (X, Y); y < table: clamped (centred)
    G = Fy @ P.T                                                                                     # (X, S)
    os.makedirs(os.path.dirname(RAY_CACHE), exist_ok=True); np.savez(RAY_CACHE, lx=lx_, ls=ls, G=G)
    return lx_, ls, G


# ── forward-modelled stacked model ──────────────────────────────────────────
class StackModel:
    """mu_s(theta) of every stack (module docstring).  eng: a destacking.latent.Engine built on the same clusters with the
    joint fit's options (mass nodes, SNR stage, gap rank, richness error, bin averaging); its data are not used."""

    def __init__(self, eng, st, rdz, chunk=2000):
        self.eng, self.st, self.chunk = eng, st, chunk
        lx_, ls, G = rayleigh_table(); self.G = E.Bilinear(lx_, ls, G)
        self.rdz = np.nan_to_num(np.asarray(rdz, float))
        lab = st["lab"]; self.use = np.flatnonzero(lab >= 0); S = len(st["n"])
        self.A = np.zeros((S, len(self.use)), np.float64); self.A[lab[self.use], np.arange(len(self.use))] = 1.0
        self.Kw = st["K"][self.use]                                                                 # (n_use, B)
        self.den = self.A @ self.Kw                                                                 # (S, B)
        xc, wc = hermgauss(NC); self.xc, self.lwc = xc, np.log(wc / np.sqrt(np.pi))

    def expected(self, p, idx):
        """E[Delta Sigma] (n, B) of the clusters idx (engine indices) under theta, before the nuisances."""
        eng = self.eng; sl = idx
        m, lw = eng.mass_nodes(p, sl)                                                               # (n, K)
        K = m.shape[1]
        dlc = np.tile(np.sqrt(2) * p["sig_lnc"] * self.xc / E.LN10, K)
        lw = np.repeat(lw, NC, axis=1) + np.tile(self.lwc, K)[None, :]; m = np.repeat(m, NC, axis=1)
        z = eng.z[sl]
        lc = (p["c0"] + p["alpha_cm"] * (m - E.MP) + p["beta_cm"] * eng.lzz[sl][:, None] + p["gamma_cm"] * eng.dm[sl][:, None]) + dlc[None, :]
        c = 10 ** lc; M = 10 ** m
        r200 = (3 * M / (4 * np.pi * 200 * eng.rho_c[sl][:, None])) ** (1 / 3); rs = r200 / c
        amp = M / (4 * np.pi * rs ** 2 * (np.log1p(c) - c / (1 + c))) / 1e12                         # rho_s r_s [Msun/pc^2]
        x = eng.Rp[None, None, :] / rs[..., None]
        cen = E.nfw_centred(x)
        sig = p["sigma_off"] * 10 ** (float(p.get("s_off", 0.0)) * (eng.l[sl] - E.LP_OFF))            # (n,)
        mis = self.G(np.log(x), np.log(sig[:, None, None] / rs[..., None]))
        one = ((1 - p["f_mis"]) * cen + p["f_mis"] * mis) * amp[..., None]                            # (n, K', B*S)
        if eng.S:
            one = (one.reshape(*one.shape[:2], eng.B, eng.S) * eng.Wavg).sum(-1)
        th = eng.bias(np.broadcast_to(z[:, None], m.shape), m)[..., None] * eng.dsl[sl][:, None, :]
        return np.einsum("nk,nkb->nb", np.exp(lw), one + th)

    def model(self, p):
        """(S, B) stacked model; NaN where a stack bin has no weight."""
        num = np.zeros_like(self.den)
        for i in range(0, len(self.use), self.chunk):
            idx = self.use[i:i + self.chunk]
            Ec = self.expected(p, idx) * (1 + p.get("m_shear", 0.0)) * (1 + self.rdz[idx] * p.get("dz_src", 0.0))
            num += self.A[:, i:i + self.chunk] @ (self.Kw[i:i + self.chunk] * Ec)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / self.den
