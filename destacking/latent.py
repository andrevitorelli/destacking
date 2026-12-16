"""Joint likelihood of individual cluster lensing profiles with latent mass, concentration and centring (destacking
paper 1.1, revision of December 2026).  Class Engine evaluates ln L for N ~ 16,000 clusters
in about 20 s per call on one core (fiducial configuration below; 19 s measured on the real-data input).

The model, per cluster c (redshift z_c, measured log10 richness l_c with error e_c [dex], magnitude gap dm_c, profile
d_c on B radial bins with covariance C_c):

  L_c(theta) = int dm pi_c(m) int d eps P(eps) [ (1 - f_mis) N(d_c; mu_cen(m, eps) + mu_2h(m), C_ck)
                                  + f_mis int dR_off Rayleigh(R_off; sigma_c) N(d_c; mu_off(m, eps, R_off) + mu_2h(m), C_ck) ]

  m = log10(M200c / Msun);  pi_c(m) propto dn/dm(m, z_c) P(l_c | m, z_c) P(SNR >= 3 | m, l_c, z_c) P(y_c | m, l_c, z_c)

* Richness (forward relation): true log10 lambda ~ N(a + b (m - 14.3) + b_z log10[(1+z)/1.35], sig_lnlam / ln 10); the
  measured richness scatters about the TRUE one with error e(l) = e_c 10^((l_c - l)/2), integrated over l (rich_err="het";
  "fixed" keeps e_c at the measured richness).  A cut on the measured richness cancels (destacking.selection, option A).
* Detection (snr_model): log10 SNR at fixed (l_c, z_c) is normal (catalogue fit, wazp_snr_model.json); a fraction rho_snr
  of its scatter follows the cluster's mass deviation u; the probability of SNR >= 3 multiplies pi_c.
* Gap-mass link (gap_y): the gap rank y_c (standard normal among clusters of similar richness and redshift) is
  N(rho_dm u, 1 - rho_dm^2).
* Concentration: log10 c = c0 + alpha_cm (m - 14.3) + beta_cm log10[(1+z)/1.35] + gamma_cm dm + eps, eps ~ N(0, sig_lnc/ln 10),
  averaged exactly over Gauss-Hermite nodes in ln c (cscatter="ghN"; True = first-order rank-1 covariance term, False = none).
  With cmodel="diemer" the mean relation is instead the Diemer & Joyce (2019) model, log10 c = log10 c_DJ19(M, z; a_0, b_0,
  c_alpha) + gamma_cm dm, with dj_a0, dj_b0, dj_calpha free and kappa, a_1, b_1 at the published median values (DJ19_FIXED).
* Centring: a fraction f_mis is miscentred, with a latent offset from a Rayleigh distribution of width
  sigma_c = sigma_off (lambda_hat_c / 40)^s_off [Mpc]; the offset is integrated per cluster.
* Profiles: NFW Delta Sigma (centred: analytic; offset: table F(ln x, ln y) of destacking.offsets, bilinear), plus the
  linear two-halo term b(M, z) Delta Sigma_lin; averaged over each radial bin when binavg > 0.
* Covariance: the caller's C_c (shape noise + large-scale structure); with intr, the engine adds per node the halo-shape
  and correlated-halo terms (Gruen et al. 2015) with free amplitudes c_ell, c_corr:
      C_ck = C_c + c_ell Crel(c_k, r_s,k) o mu_cen,k mu_cen,k^T + c_corr b_h(M_k, z_c) T(z_c),
  with -1/2 ln|C_ck| inside the node sum.  With rdz, the model is multiplied by (1 + m_shear)(1 + r_cb dz_src).
  Unmeasured bins (NaN in d or C) are left out of the cluster's likelihood.

Parameters (dict p): a, b, b_z, sig_lnlam, c0, alpha_cm, beta_cm (or dj_a0, dj_b0, dj_calpha), gamma_cm, f_mis, sigma_off; optional s_off, sig_lnc,
rho_snr, rho_dm, c_ell, c_corr, m_shear, dz_src (required when the corresponding option is on).

Configuration of the paper 1.1 revision (paper_1_1/revision/fit_sim_y6.py, make_engine): mass_quad="gh", K=8,
off_quad="split", O=2, cscatter="gh6", binavg=4, rich_err="het", snr_model=wazp_snr_model.json, gap_y=gap_rank(...),
intr=intrinsic_wazp.npz, rdz from the measurement.  The quadrature choices and their accuracy are documented in the
report 2026-12-09_likelihood_and_simulations (shift metric: parameter shifts < 0.1 sigma against a dense reference) and
tested in tests/test_latent.py.

Quadrature options:
  mass_quad   "gh": K Gauss-Hermite nodes per cluster on the Laplace approximation of pi_c (weights pi_c / g normalised);
              "grid": 61 uniform nodes 11.8-15.8 (dense reference).
  off_quad    "split": the Rayleigh distribution integrated piecewise between the bin edges (where the profile has kinks
              in R_off), O Gauss-Legendre nodes per segment, up to 6 sigma_c (fiducial);
              "cells": 48 log-spaced offsets with exact cell probabilities; "quantile": O Rayleigh quantiles;
              "laguerre": Gauss-Laguerre in R_off^2 / (2 sigma^2).
Clusters are processed in chunks of `chunk` to bound memory (peak ~ chunk x K x (B+1) O x B x 4 bytes per array).
"""
import json, os, sys
from scipy.special import log_ndtr
import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.laguerre import laggauss

from destacking import offsets as op
from destacking import lx
lx.set_cosmology()
import xlensing.model as xm
from astropy.cosmology import FlatLambdaCDM

LN10 = np.log(10.0)
MP, ZP = 14.3, 0.35
LP_OFF = np.log10(40.0)   # richness pivot of the offset-width scaling
GRID = np.linspace(11.8, 15.8, 61)
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)


def nfw_centred(x):
    """Delta Sigma of a centred NFW in units of rho_s r_s (Wright & Brainerd 2000)."""
    x = np.asarray(x, np.float64)
    h = np.empty_like(x)
    lo, hi = x < 1 - 1e-5, x > 1 + 1e-5
    s = np.sqrt(np.abs(1 - x[lo] ** 2)); h[lo] = np.log(x[lo] / 2) + 2 / s * np.arctanh(np.sqrt((1 - x[lo]) / (1 + x[lo])))
    s = np.sqrt(x[hi] ** 2 - 1); h[hi] = np.log(x[hi] / 2) + 2 / s * np.arctan(np.sqrt((x[hi] - 1) / (1 + x[hi])))
    mid = ~(lo | hi); h[mid] = 1 + np.log(0.5)
    return 4 * h / x ** 2 - op.sigma_nfw(x)


# Richness measurement error that depends on the TRUE richness (2026-12-09).  The error of log10 lambda_hat is Poisson-like,
# e(lambda) = e_c (lambda_hat_c / lambda)^(1/2), i.e. e(l) = e_c 10^((l_hat - l) / 2) with e_c the catalogue error at the measured
# richness.  Then P(l_hat | m) = int N(l; mu(m), sig_int^2) N(l_hat; l, e(l)^2) dl, computed on a fixed grid in the true l around
# l_hat (trapezoid; exponentially accurate for these smooth integrands).  Treating e as fixed at l_hat (the old model) made the
# mass distributions 0.015 dex too high at the generator's truth (population_truth_check.py, hetero_error_check.py).
HET_T = np.linspace(-10.0, 6.0, 161)            # true l - l_hat in units of e_c


def het_tables(lhat, e):
    """Per-cluster grid of true log10 richness lt (n, L) and the log measurement term ln N(l_hat; lt, e(lt)^2) (n, L)."""
    lhat, e = np.asarray(lhat, float), np.asarray(e, float)
    lt = lhat[:, None] + e[:, None] * HET_T[None, :]
    el = e[:, None] * 10 ** ((lhat[:, None] - lt) / 2)
    return lt, -0.5 * ((lhat[:, None] - lt) / el) ** 2 - np.log(el)


def log_rich_het(mu_l, lt, lB, si):
    """ln P(l_hat | m) up to a per-cluster constant, for mean true log10 richness mu_l (n, J) at each mass, intrinsic scatter
    si [dex] and the tables of het_tables (n, L)."""
    A = -0.5 * ((lt[:, None, :] - mu_l[..., None]) / si) ** 2 + lB[:, None, :]
    mx = A.max(2, keepdims=True)
    return mx[..., 0] + np.log(np.exp(A - mx).sum(2)) - np.log(si)


# Diemer & Joyce (2019) c200c model, median parameters (colossus modelDiemer19); kappa, a_1, b_1 stay fixed with cmodel="diemer"
DJ19_MEDIAN = dict(kappa=0.41, a_0=2.45, a_1=1.82, b_0=3.20, b_1=2.30, c_alpha=0.21)
DJ19_FIXED = ("kappa", "a_1", "b_1")


class Bilinear:
    """f(u, v) on a regular (u, v) grid, linear in each, clamped at the edges; float32 arithmetic."""

    def __init__(self, u, v, F, dtype=np.float32):
        self.u0, self.du, self.nu = float(u[0]), float(u[1] - u[0]), len(u)
        self.v0, self.dv, self.nv = float(v[0]), float(v[1] - v[0]), len(v)
        assert np.allclose(np.diff(u), self.du) and np.allclose(np.diff(v), self.dv)
        self.F = np.ascontiguousarray(F, dtype); self.flat = self.F.ravel(); self.dt = dtype

    def __call__(self, uu, vv):
        uu, vv = np.broadcast_arrays(np.asarray(uu, self.dt), np.asarray(vv, self.dt))
        fi = np.clip((uu - self.u0) / self.du, 0, self.nu - 1.0001); fj = np.clip((vv - self.v0) / self.dv, 0, self.nv - 1.0001)
        i = fi.astype(np.int32); j = fj.astype(np.int32); t = fi - i; s = fj - j
        k = i * self.nv + j
        f00 = self.flat[k]; f01 = self.flat[k + 1]; f10 = self.flat[k + self.nv]; f11 = self.flat[k + self.nv + 1]
        return (1 - t) * ((1 - s) * f00 + s * f01) + t * ((1 - s) * f10 + s * f11)


class BilinearVec:
    """Vector-valued f(u, v) (U, V, P) on a regular grid, linear in each, clamped at the edges; returns (..., P)."""

    def __init__(self, u, v, F):
        self.u0, self.du, self.nu = float(u[0]), float(u[1] - u[0]), len(u)
        self.v0, self.dv, self.nv = float(v[0]), float(v[1] - v[0]), len(v)
        assert np.allclose(np.diff(u), self.du) and np.allclose(np.diff(v), self.dv)
        self.F = np.ascontiguousarray(F.reshape(self.nu * self.nv, -1), np.float32)

    def __call__(self, uu, vv):
        fi = np.clip((np.asarray(uu) - self.u0) / self.du, 0, self.nu - 1.0001); fj = np.clip((np.asarray(vv) - self.v0) / self.dv, 0, self.nv - 1.0001)
        i = fi.astype(np.int32); j = fj.astype(np.int32); t = (fi - i)[..., None].astype(np.float32); s = (fj - j)[..., None].astype(np.float32)
        k = i * self.nv + j; F = self.F
        return (1 - t) * ((1 - s) * F[k] + s * F[k + 1]) + t * ((1 - s) * F[k + self.nv] + s * F[k + self.nv + 1])


class Engine:
    """The joint likelihood of the module docstring for a fixed data set.

    Arguments (per-cluster arrays of length N):
      z           cluster redshifts.
      loglam      measured log10 richness (log10 NGALS for WaZP).
      loglam_err  its error e_c in dex (WaZP: NGALS_UNC / NGALS / ln 10).
      dm          magnitude gap.
      R           (B,) radial bin centres [Mpc], log-spaced (bin edges half a bin beyond the centres).
      d           (N, B) measured Delta Sigma [Msun/pc^2]; NaN for unmeasured bins.
      C           (N, B, B) fixed covariance (shape noise + large-scale structure); NaN rows/columns for unmeasured bins.
    Options:
      mass_quad, K       mass quadrature ("gh" with K nodes, or "grid"); see module docstring.  Fiducial "gh", 8.
      off_quad, O        offset quadrature; fiducial "split", 2.
      chunk              clusters per vectorised block (memory bound); 1000-2000.
      cscatter           concentration scatter: False, True (first order) or "ghN" (exact, N nodes); fiducial "gh6".
      snr_model          dict or path of the log10 SNR model (keys params, log10_lam_pivot, z_pivot, log10_snr_min);
                         None: no detection stage (rho_snr then has no effect).
      gap_y              (N,) gap rank as a standard normal (fit_sim_y6.gap_rank); None: no gap-mass link.
      binavg             S > 0: average the model over each bin with S Gauss-Legendre nodes in ln R (area weights);
                         0: model at the bin centres (paper 1.1).  Fiducial 4.
      rich_err           "het" (error at the true richness, integrated) or "fixed".
      intr               dict or path of the intrinsic-covariance tables (intrinsic_wazp.py: radii, lnc, lnrs, Crel,
                         zgrid, T, bias_z, bias_logM, bias); None: covariance C only (c_ell, c_corr unused).
      hmf                colossus halo mass function model of the population prior (default "tinker08").
      cmodel             mean concentration relation: "power" (c0, alpha_cm, beta_cm) or "diemer" (Diemer & Joyce 2019 with
                         dj_a0, dj_b0, dj_calpha free).
      rdz                (N, B) response of each bin to a common source-redshift shift (from the measurement); None: no
                         calibration nuisances.
    Main methods: loglike(p) (total, including the Gaussian normalisation), loglike_per_cluster(p) (N values without the
    constant), mass_nodes / offset_nodes / profiles (the quadrature and the model, used by stacks_y6.StackModel).
    Construction tabulates the mass function, halo bias and two-halo profiles (about a minute for N = 16,000).
    """

    def __init__(self, z, loglam, loglam_err, dm, R, d, C, mass_quad="gh", K=12, off_quad="quantile", O=12,
                 chunk=2000, cscatter=False, snr_model=None, gap_y=None, binavg=0, rich_err="fixed", intr=None, rdz=None, hmf="tinker08", cmodel="power"):
        self.z = np.asarray(z, float); self.N = len(self.z); self.R = np.asarray(R, float); self.B = len(self.R)
        self.l, self.e, self.dm = map(lambda a: np.asarray(a, float), (loglam, loglam_err, dm))
        # cscatter: False (none), True (first order: rank-1 covariance term), or "ghN": exact, the profile averaged over
        # N Gauss-Hermite nodes in ln c at each mass node (reference for the first-order term)
        self.cexact = int(cscatter[2:]) if isinstance(cscatter, str) and cscatter.startswith("gh") else 0
        if self.cexact:
            cscatter = False
        self.mass_quad, self.K, self.off_quad, self.O, self.chunk, self.cscatter = mass_quad, K, off_quad, O, chunk, cscatter
        # binavg = S > 0: the model of bin b is the area-weighted average of Delta Sigma over the bin (what a uniform source
        # density measures), by S Gauss-Legendre nodes in ln R between the bin edges (log bins, edges half a bin beyond the
        # centres); the offset quadrature then splits at the bin EDGES (where the bin-averaged profile has its kinks in R_off).
        # binavg = 0: the model at the bin centres (paper 1.1).
        self.S = int(binavg)
        if self.S:
            from numpy.polynomial.legendre import leggauss
            h = np.log(self.R[1] / self.R[0]) / 2
            xg, wg = leggauss(self.S)
            lr = np.log(self.R)[:, None] + h * xg[None, :]                                  # (B, S)
            wa = wg[None, :] * np.exp(2 * lr); wa /= wa.sum(1, keepdims=True)              # area weights r^2 d ln r
            self.Rp = np.exp(lr).ravel(); self.Wavg = wa.astype(np.float32)
            self.Rsplit = np.exp(np.r_[np.log(self.R) - h, np.log(self.R[-1]) + h])         # (B+1,) edges
        else:
            self.Rp = self.R; self.Wavg = None; self.Rsplit = self.R
        # WaZP detection cut SNR >= 3 (optional): log10 SNR at fixed (lambda_hat, z) is normal with mean/sd from the
        # catalogue fit (wazp_snr_model.json); a fraction rho_snr of its scatter tracks the cluster's mass deviation.
        # Magnitude gap as a mass indicator at fixed richness (optional): gap_y is the measured gap converted to a
        # standard-normal rank among clusters of similar (lambda_hat, z) (gap_rank.py); y = rho_dm u + sqrt(1 - rho_dm^2) v.
        self.gy = None if gap_y is None else np.asarray(gap_y, float)
        # rich_err: "fixed" (error e_c at the measured richness, Gaussian in l_hat; paper 1.1 revision until 2026-12-09) or
        # "het" (error at the true richness, integrated over it; see het_tables)
        assert rich_err in ("fixed", "het"); self.rich_err = rich_err
        if rich_err == "het":
            self.het_lt, self.het_lB = het_tables(self.l, self.e)
        self.snr = None
        if snr_model is not None:
            sm = json.load(open(snr_model)) if isinstance(snr_model, str) else snr_model
            q = np.asarray(sm["params"], float); xs = self.l - sm["log10_lam_pivot"]; ts = self.z - sm["z_pivot"]
            self.snr = dict(mu=q[0] + q[1] * xs + q[2] * ts + q[3] * ts ** 2 + q[4] * xs * ts,
                            sd=np.exp(q[5] + q[6] * xs + q[7] * ts), lmin=float(sm["log10_snr_min"]))
        if mass_quad == "grid":
            self.K = len(GRID)
        if off_quad == "cells":
            self.O = len(op.OFFS)
        # whitening: Linv_c (zero rows/columns for unmeasured bins), y_c = Linv_c d_c, normalisation
        ok = np.isfinite(d) & np.isfinite(np.diagonal(C, axis1=1, axis2=2))
        self.Linv = np.zeros((self.N, self.B, self.B)); self.lnorm = 0.0
        pats, inv = np.unique(ok, axis=0, return_inverse=True)
        for pi, pat in enumerate(pats):
            idx = np.flatnonzero(inv.ravel() == pi); m = np.flatnonzero(pat)
            if len(m) == 0:
                continue
            Cs = C[idx][:, m][:, :, m]
            L = np.linalg.cholesky(Cs); Li = np.linalg.inv(L)
            self.Linv[np.ix_(idx, m, m)] = Li
            self.lnorm -= 0.5 * (len(m) * np.log(2 * np.pi) * len(idx) + 2 * np.sum(np.log(np.diagonal(L, axis1=1, axis2=2))))
        self.y = np.einsum("ncb,nb->nc", self.Linv, np.where(ok, d, 0.0)).astype(np.float32)
        self.Linv32 = self.Linv.astype(np.float32)
        # full covariance (intrinsic terms per node; see module docstring)
        self.full = intr is not None
        self.rdz = None if rdz is None else np.where(ok, np.asarray(rdz, float), 0.0).astype(np.float32)
        if self.full:
            it = np.load(intr) if isinstance(intr, str) else intr
            assert np.allclose(it["radii"], self.R), "intrinsic tables: radii differ from the fit bins"
            self.ok = ok; okm = ok[:, :, None] & ok[:, None, :]; self.okm32 = okm.astype(np.float32)
            ix = np.arange(self.B)
            C0 = np.where(okm, C, 0.0); C0[:, ix, ix] = np.where(ok, C0[:, ix, ix], 1.0)
            self.C0 = C0; self.d0 = np.where(ok, d, 0.0).astype(np.float32)
            self.lnorm = -0.5 * np.log(2 * np.pi) * float(ok.sum())
            self.crel = BilinearVec(it["lnc"], it["lnrs"], it["Crel"])
            zg, T = np.asarray(it["zgrid"]), np.asarray(it["T"])
            assert self.z.min() >= zg[0] - 0.02 and self.z.max() <= zg[-1] + 0.02, "intrinsic tables: z grid too short"
            Tc = np.stack([np.interp(self.z, zg, T[:, i, k]) for i in range(self.B) for k in range(self.B)], 1).reshape(self.N, self.B, self.B)
            self.Tc = Tc * okm
            self.bh = Bilinear(np.asarray(it["bias_z"]), np.asarray(it["bias_logM"]), np.asarray(it["bias"]), np.float64)   # plain b_h (self.bias is the 2-halo prefactor)
            if binavg:
                print("intr: Crel and T at the bin centres (bin-averaged profiles: approximation)", flush=True)
        self.rho_c = COSMO.critical_density(self.z).to_value("Msun/Mpc3")
        self.lzz = np.log10((1 + self.z) / (1 + ZP))
        # halo mass function ln dn/dlogM on (z, logM), bias b(z, logM200c), linear two-halo shape per cluster
        from destacking.selection import Population
        pop = Population(1.0, (max(self.z.min() - 0.02, 0.01), self.z.max() + 0.02), model=hmf, tabulate=False)
        zt = np.linspace(max(self.z.min() - 0.03, 0.0), self.z.max() + 0.03, 41); mt = np.linspace(11.0, 16.5, 221)
        Zt, Mt = np.meshgrid(zt, mt, indexing="ij")
        self.lnn = Bilinear(zt, mt, np.log(pop._dn_dlogM_exact(Mt, Zt)), np.float64)
        mb = np.linspace(11.0, 16.5, 111); Zb, Mb = np.meshgrid(zt, mb, indexing="ij")
        # Diemer & Joyce c200c for the mass-definition conversion of the bias, straight from colossus (lx's table stops at z = 0.6)
        from colossus.halo import concentration as cconc
        h = COSMO.H0.value / 100
        cb = np.concatenate([cconc.concentration(10 ** mb * h, "200c", z=float(zz), model="diemer19") for zz in zt])
        assert np.all(cb > 0), "Diemer19 concentration failed on the bias grid"
        Mx, _ = lx.to_xlensing_mass(10 ** Mb.ravel(), cb)
        self.bias = Bilinear(zt, mb, np.asarray(xm.Bias(Zb.ravel(), Mx), float).reshape(Zb.shape), np.float64)
        assert cmodel in ("power", "diemer"); self.cmodel = cmodel
        if cmodel == "diemer":
            # Diemer & Joyce (2019) ingredients in the colossus cosmology: peak height nu(M, z), power-spectrum slope
            # n_eff(M, z) at kappa = 0.41, alpha_eff(z), and colossus's own table of the inverted G(c) (log10 c of (rhs, n_eff))
            from colossus.lss import peaks
            cconc.concentration(1e14, "200c", 0.3, model="diemer19")                     # builds/loads the G(c) table
            st = cconc._getStorageUser()
            self.dj_Gc = st.getStoredObject("diemer19_Gc", interpolator=True)
            self.dj_Gmin = st.getStoredObject("diemer19_Gmin", interpolator=True)
            self.dj_Gmax = st.getStoredObject("diemer19_Gmax", interpolator=True)
            md = np.linspace(11.0, 16.5, 221); nu = np.empty((len(zt), len(md))); ne = np.empty_like(nu)
            for i, zz in enumerate(zt):
                nu[i] = peaks.peakHeight(10 ** md * h, float(zz))
                ne[i] = peaks.powerSpectrumSlope(nu[i], float(zz), slope_type="sigma", scale=DJ19_MEDIAN["kappa"])
            self.dj_lnu = Bilinear(zt, md, np.log(nu), np.float64); self.dj_neff = Bilinear(zt, md, ne, np.float64)
            self.dj_aeff = np.array([cconc._diemer19_alpha_eff(float(zz)) for zz in self.z])
        dsl = np.asarray(xm.Delta_Sigma_l(self.z, self.Rp) / 1e12, float).reshape(self.N, len(self.Rp))
        if self.S:
            dsl = (dsl.reshape(self.N, self.B, self.S) * self.Wavg[None]).sum(-1)
        self.dsl = dsl.astype(np.float32)                                                 # (N, B), bin-averaged if binavg
        lx_, ly, F = op.table()
        self.F = Bilinear(lx_, ly, F)
        self.lnR = np.log(self.Rp).astype(np.float32)

    # ── quadrature ──────────────────────────────────────────────────────────
    def mass_nodes(self, p, sl):
        """log M nodes (n, K) and normalised log weights (n, K) of pi_c, for the clusters in slice sl."""
        z = self.z[sl]
        s = np.sqrt((p["sig_lnlam"] / LN10) ** 2 + self.e[sl] ** 2)
        mu = MP + (self.l[sl] - p["a"] - p["b_z"] * self.lzz[sl]) / p["b"]; sg = s / abs(p["b"])
        if self.rich_err == "het":
            lt, lB, si, lz = self.het_lt[sl], self.het_lB[sl], p["sig_lnlam"] / LN10, self.lzz[sl][:, None]
            lnpi = lambda m: (self.lnn(np.broadcast_to(z[:, None], m.shape), m)
                              + log_rich_het(p["a"] + p["b"] * (m - MP) + p["b_z"] * lz, lt, lB, si))
        else:
            lnpi = lambda m: self.lnn(np.broadcast_to(z[:, None], m.shape), m) - 0.5 * ((m - mu[:, None]) / sg[:, None]) ** 2
        if self.mass_quad == "grid":
            m = np.broadcast_to(GRID, (len(z), len(GRID))).copy(); lw = lnpi(m)
        else:
            h = 0.02
            m0 = mu.copy()
            for _ in range(3):        # Newton steps to the mode of ln pi
                f0, fp, fm = (lnpi(np.stack([m0, m0 + h, m0 - h], 1)).T)
                g1 = (fp - fm) / (2 * h); g2 = np.minimum((fp - 2 * f0 + fm) / h ** 2, -0.25 / sg ** 2)
                m0 = m0 - g1 / g2
            f0, fp, fm = (lnpi(np.stack([m0, m0 + h, m0 - h], 1)).T)
            g2 = np.minimum((fp - 2 * f0 + fm) / h ** 2, -0.25 / sg ** 2); sd = 1 / np.sqrt(-g2)
            x, w = hermgauss(self.K)
            m = m0[:, None] + np.sqrt(2) * sd[:, None] * x[None, :]
            lw = np.log(w)[None, :] + lnpi(m) + x[None, :] ** 2          # pi / g, g the Gaussian of the nodes
        lw = lw - np.logaddexp.reduce(lw, axis=1, keepdims=True)
        rho = float(p.get("rho_snr", 0.0)); rg = float(p.get("rho_dm", 0.0))
        use_snr = self.snr is not None and rho > 0; use_gap = self.gy is not None and rg != 0
        if use_snr or use_gap:
            # u: the standardised mass deviation under the cluster's mass distribution (HMF x richness)
            w = np.exp(lw); mb = (w * m).sum(1); sb = np.sqrt(np.clip((w * m ** 2).sum(1) - mb ** 2, 1e-12, None))
            u = (m - mb[:, None]) / sb[:, None]
            if use_snr:
                # P(SNR >= 3 | M, lambda_hat, z): log10 SNR = mu + sd [rho u + sqrt(1 - rho^2) v], v independent noise.
                # rho = 0: the factor is constant and cancels.
                mu, sd = self.snr["mu"][sl][:, None], self.snr["sd"][sl][:, None]
                arg = (mu + sd * rho * u - self.snr["lmin"]) / (sd * np.sqrt(max(1 - rho ** 2, 1e-6)))
                lw = lw + log_ndtr(arg)
            if use_gap:
                # P(y_c | M, lambda_hat, z) = N(y_c; rho_dm u, 1 - rho_dm^2), up to a per-cluster constant
                lw = lw - 0.5 * (self.gy[sl][:, None] - rg * u) ** 2 / (1 - rg ** 2)
            lw = lw - np.logaddexp.reduce(lw, axis=1, keepdims=True)   # conditional on (lambda_hat, gap): renormalise
        return m, lw

    def offset_nodes(self, p, sl):
        """Per-cluster offset nodes R_off (n, O') [Mpc] and log weights (n, O') of the Rayleigh distribution of width
        sigma_off,c = sigma_off (lambda_hat_c / 40)^s_off (s_off = 0: one width in Mpc for all clusters, as in paper 1.1)."""
        n = len(self.z[sl])
        sig = p["sigma_off"] * 10 ** (float(p.get("s_off", 0.0)) * (self.l[sl] - LP_OFF))            # (n,)
        if self.off_quad == "cells":
            lw = np.log(np.clip(np.stack([op.rayleigh_weights(s_) for s_ in sig]), 1e-300, None))
            return np.broadcast_to(op.OFFS, (n, len(op.OFFS))), lw
        if self.off_quad == "quantile":
            q = (np.arange(self.O) + 0.5) / self.O
            return sig[:, None] * np.sqrt(-2 * np.log1p(-q))[None, :], np.full((n, self.O), -np.log(self.O))
        if self.off_quad == "split":
            # The model is evaluated at the bin radii R_b, and Delta Sigma(R_b | R_off) has a kink at R_off = R_b: integrate
            # the Rayleigh distribution piecewise between the bin radii (up to 6 sigma_off,c), O Gauss-Legendre nodes per
            # segment, weights rescaled to each segment's exact probability.  Segments beyond 6 sigma_off,c have zero width
            # and zero weight, so every cluster has the same number of nodes, (B + 1) O.
            from numpy.polynomial.legendre import leggauss
            rmax = 6 * sig
            br = np.concatenate([np.zeros((n, 1)), np.minimum(self.Rsplit[None, :], rmax[:, None]), rmax[:, None]], 1)   # (n, nb+2)
            a, b = br[:, :-1], br[:, 1:]                                                                       # (n, B+1)
            x, w = leggauss(self.O)
            r = 0.5 * (a + b)[..., None] + 0.5 * (b - a)[..., None] * x                                        # (n, B+1, O)
            s2 = sig[:, None, None] ** 2
            ww = w * 0.5 * (b - a)[..., None] * r / s2 * np.exp(-0.5 * r ** 2 / s2)
            P = np.exp(-0.5 * a ** 2 / s2[..., 0]) - np.exp(-0.5 * b ** 2 / s2[..., 0])
            tot = ww.sum(-1, keepdims=True)
            lw = np.log(np.clip(np.where(tot > 0, ww * P[..., None] / np.where(tot > 0, tot, 1.0), 0.0), 1e-300, None))
            r = np.maximum(r, 1e-6).reshape(n, -1); lw = lw.reshape(n, -1)
            return r, lw - np.logaddexp.reduce(lw, axis=1, keepdims=True)
        u, w = laggauss(self.O)
        return sig[:, None] * np.sqrt(2 * u)[None, :], np.broadcast_to(np.log(w), (n, self.O))

    # ── model and likelihood ───────────────────────────────────────────────
    def log10c_diemer(self, p, m, sl):
        """log10 c200c of the Diemer & Joyce (2019) model at log10 M200c = m (n, K) for clusters sl, with a_0, b_0, c_alpha
        from p (dj_a0, dj_b0, dj_calpha) and kappa, a_1, b_1 at DJ19_MEDIAN (colossus _diemer19_general, the right-hand side
        clipped to the range where G(c) is invertible)."""
        zz = np.broadcast_to(self.z[sl][:, None], m.shape)
        nu = np.exp(self.dj_lnu(zz, m)); ne = self.dj_neff(zz, m)
        A = p["dj_a0"] * (1.0 + DJ19_MEDIAN["a_1"] * (ne + 3.0)); B = p["dj_b0"] * (1.0 + DJ19_MEDIAN["b_1"] * (ne + 3.0))
        C = 1.0 - p["dj_calpha"] * (1.0 - self.dj_aeff[sl])[:, None]
        rhs = np.log10(A / nu * (1.0 + nu ** 2 / B)).ravel(); nf = ne.ravel()
        rhs = np.clip(rhs, self.dj_Gmin(nf), self.dj_Gmax(nf))
        return self.dj_Gc(rhs, nf, grid=False).reshape(m.shape) + np.log10(C)

    def profiles(self, p, m, sl, roff, dlc=None):
        """(n, K, 1+O, B) centred + offset one-halo plus two-halo Delta Sigma [Msun/pc^2], and J = d mu_cen/d ln c."""
        z = self.z[sl]
        if self.cmodel == "diemer":
            lc = self.log10c_diemer(p, m, sl) + p["gamma_cm"] * self.dm[sl][:, None]
        else:
            lc = (p["c0"] + p["alpha_cm"] * (m - MP) + p["beta_cm"] * self.lzz[sl][:, None] + p["gamma_cm"] * self.dm[sl][:, None])
        if dlc is not None:
            lc = lc + dlc[None, :]                                                          # exact c scatter: offsets in log10 c per node
        c = 10 ** lc; M = 10 ** m
        r200 = (3 * M / (4 * np.pi * 200 * self.rho_c[sl][:, None])) ** (1 / 3); rs = r200 / c
        muc = np.log1p(c) - c / (1 + c)
        amp = (M / (4 * np.pi * rs ** 2 * muc) / 1e12).astype(np.float32)                # rho_s r_s [Msun/pc^2]
        x = self.Rp[None, None, :] / rs[..., None]
        cen = (nfw_centred(x) * amp[..., None]).astype(np.float32)                         # (n,K,B*S) or (n,K,B)
        lxv = (self.lnR[None, None, :] - np.log(rs)[..., None].astype(np.float32))            # (n,K,B)
        lyv = (np.log(roff)[:, None, :] - np.log(rs)[..., None]).astype(np.float32)           # (n,K,O)
        off = self.F(lxv[:, :, None, :], lyv[..., None]) * amp[..., None, None]           # (n,K,O,B*S)
        if self.S:
            cen = (cen.reshape(*cen.shape[:2], self.B, self.S) * self.Wavg).sum(-1)
            off = (off.reshape(*off.shape[:3], self.B, self.S) * self.Wavg).sum(-1)
        if self.full:          # for the per-node intrinsic covariance: ln c, ln r_s, centred one-halo profile (n, K, B)
            self._aux = (lc * LN10, np.log(rs), cen)
        th = (self.bias(np.broadcast_to(z[:, None], m.shape), m).astype(np.float32)[..., None] * self.dsl[sl][:, None, :])
        mu = np.concatenate([cen[:, :, None, :], off], axis=2) + th[:, :, None, :]
        J = None
        if self.cscatter:
            eps = 0.01; c2 = c * np.exp(eps); rs2 = r200 / c2; muc2 = np.log1p(c2) - c2 / (1 + c2)
            amp2 = M / (4 * np.pi * rs2 ** 2 * muc2) / 1e12
            c2v = nfw_centred(self.Rp[None, None, :] / rs2[..., None]) * amp2[..., None]
            if self.S:
                c2v = (c2v.reshape(*c2v.shape[:2], self.B, self.S) * self.Wavg).sum(-1)
            J = ((c2v - cen) / eps).astype(np.float32)
        return mu, J

    def loglike_terms(self, p, sl):
        """ln L_c (without the constant normalisation) for the clusters in slice sl, (n,)."""
        m, lw = self.mass_nodes(p, sl)
        dlc = None
        if self.cexact:
            # exact concentration scatter: each mass node splits into cexact nodes in ln c ~ N(mean, sig_lnc^2)
            xc, wc = hermgauss(self.cexact)
            K = m.shape[1]
            dlc = np.tile(np.sqrt(2) * p["sig_lnc"] * xc / LN10, K)
            lw = np.repeat(lw, self.cexact, axis=1) + np.tile(np.log(wc / np.sqrt(np.pi)), K)[None, :]
            m = np.repeat(m, self.cexact, axis=1)
        roff, lq = self.offset_nodes(p, sl)
        mu, J = self.profiles(p, m, sl, roff, dlc)
        if self.rdz is not None:          # measured = (1 + m)(1 + r_cb dz) x true
            mu = mu * ((1 + p["m_shear"]) * (1 + self.rdz[sl] * p["dz_src"]))[:, None, None, :].astype(np.float32)
        if self.full:
            return self._loglike_full(p, sl, m, lw, lq, mu, J)
        Li = self.Linv32[sl]
        r = self.y[sl][:, None, None, :] - np.einsum("nkob,ncb->nkoc", mu, Li, optimize=True)   # whitened residuals
        chi = np.einsum("nkoc,nkoc->nko", r, r)
        ld = 0.0
        if J is not None:
            jw = np.einsum("nkb,ncb->nkc", J, Li); s2 = p["sig_lnc"] ** 2
            jj = np.einsum("nkc,nkc->nk", jw, jw); rj = np.einsum("nkoc,nkc->nko", r, jw)
            chi = chi - s2 * rj ** 2 / (1 + s2 * jj)[..., None]; ld = np.log1p(s2 * jj)[..., None]
        A = np.empty(chi.shape, np.float64)
        A[..., 0] = np.log(max(1 - p["f_mis"], 1e-300)) - 0.5 * chi[..., 0]
        A[..., 1:] = np.log(max(p["f_mis"], 1e-300)) + lq[:, None, :] - 0.5 * chi[..., 1:]
        A = np.logaddexp.reduce(A, axis=2) - 0.5 * (ld[..., 0] if J is not None else 0.0)
        return np.logaddexp.reduce(lw + A, axis=1)                                              # (n,)

    def _loglike_full(self, p, sl, m, lw, lq, mu, J):
        """Per-node covariance C_ck (module docstring): Cholesky per node, whitened residuals of all centring states."""
        lnc, lnrs, cen = self._aux
        okm = self.okm32[sl][:, None]                                                            # (n,1,B,B)
        E = p["c_ell"] * self.crel(lnc, lnrs).reshape(*lnc.shape, self.B, self.B) * (cen[..., :, None] * cen[..., None, :])
        bh = self.bh(np.broadcast_to(self.z[sl][:, None], m.shape), m)                            # (n,K) Tinker+10 b_h
        C = self.C0[sl][:, None] + (E * okm).astype(np.float64) + p["c_corr"] * bh[..., None, None] * self.Tc[sl][:, None]
        if J is not None:
            C = C + p["sig_lnc"] ** 2 * (J[..., :, None] * J[..., None, :] * okm)
        try:
            L = np.linalg.cholesky(C)                                                           # (n,K,B,B)
        except np.linalg.LinAlgError:
            return np.full(len(self.z[sl]), -np.inf)
        Li = np.linalg.inv(L).astype(np.float32)
        ld = 2 * np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1)                              # (n,K)
        r = (self.d0[sl][:, None, None, :] - mu) * self.ok[sl][:, None, None, :]                # (n,K,S,B)
        w = np.einsum("nkcb,nksb->nksc", Li, r, optimize=True)
        chi = np.einsum("nksc,nksc->nks", w, w)
        A = np.empty(chi.shape, np.float64)
        A[..., 0] = np.log(max(1 - p["f_mis"], 1e-300)) - 0.5 * chi[..., 0]
        A[..., 1:] = np.log(max(p["f_mis"], 1e-300)) + lq[:, None, :] - 0.5 * chi[..., 1:]
        A = np.logaddexp.reduce(A, axis=2) - 0.5 * ld
        return np.logaddexp.reduce(lw + A, axis=1)

    def loglike_per_cluster(self, p):
        """ln L_c for every cluster, (N,), without the constant Gaussian normalisation (see loglike)."""
        return np.concatenate([self.loglike_terms(p, slice(i, min(i + self.chunk, self.N))) for i in range(0, self.N, self.chunk)])

    def loglike(self, p):
        """Total ln L(p) including the Gaussian normalisation; -inf if not finite (e.g. a covariance not positive definite)."""
        tot = float(np.sum(self.loglike_per_cluster(p))) + self.lnorm
        return tot if np.isfinite(tot) else -np.inf
