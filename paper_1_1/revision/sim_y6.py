"""DES-like (Y6) simulations for the paper 1.1 referee response (2026-12-09).

Catalogue-level, as paper 1.1: every simulated cluster is sheared into its own field of synthetic source galaxies and
measured with the real estimator.  What is new is the cluster population (the model of destacking/latent.py, drawn
forward) and Y6-like sources (density, photo-z and weight distribution of the DES Y6 metadetect table) instead of
DES-Y3-like ones.  Each cluster is simulated alone: no neighbours, no masks, no cross-cluster correlations.

Population (stage `population`, any machine; one realisation = one SEED):
  * redshifts (--z-model sim, default since 2026-12-11): drawn with the mass from p(z, M) ∝ dV/dz dn/dlogM over
    Z_LO < z < Z_HI (0.05-0.70), then selected as below; a rejected cluster redraws both.  N = the real sample size.
    (--z-model real: the real WaZP redshifts and positions of the paper sample, NGALS > 25, z < 0.7, Delta m > 0.)
  * log10 M200c from the halo mass function (destacking.selection.Population, Tinker+08, as the
    likelihood), redrawn until the cluster passes the selection, so the sample is exactly P(M, lambda_hat | z, selected):
      log10 lambda      = a + b (logM - 14.3) + b_z log10[(1+z)/1.35] + N(0, sig_lnlam / ln 10)
      log10 lambda_hat  = log10 lambda + N(0, e),  e = 0.81 / sqrt(lambda) / ln 10   (WaZP NGALS_UNC relation)
      cut lambda_hat > 25;
      log10 SNR         = mu(lambda_hat, z) + sd(lambda_hat, z) [rho_snr u + sqrt(1 - rho_snr^2) v]   (wazp_snr_model.json)
      cut SNR >= 3;
    u is the cluster's mass deviation standardised under its own pi_c(logM) (HMF x richness, error at the true richness
    integrated over it since 2026-12-09), as in the likelihood;
  * magnitude gap: y = rho_dm u + sqrt(1 - rho_dm^2) N(0, 1); Delta m = the Phi(y) quantile of the real gaps of the 400
    real clusters nearest in (log10 lambda_hat, z), so the gap distribution at fixed richness and redshift is the real one;
  * concentration (M200c): log10 c = c0 + alpha_cm (logM - 14.3) + beta_cm log10[(1+z)/1.35] + gamma_cm (Delta m - DM_C)
    + N(0, sig_lnc / ln 10).  The likelihood has no gap centre: its c0 truth is c0 - gamma_cm DM_C;
  * miscentring: a fraction f_mis offset by a Rayleigh R_off of scale sigma_off (lambda_hat / 40)^s_off [Mpc];
  * triaxial shapes and orientations (--shapes, drawn per halo before its richness; 2026-12-09):
      bon15hydro (default): s = c/a ~ Beta with mean mu(nu) = -0.322 log10 nu + 0.620 and log10 beta(nu) = 0.560 log10 nu
        + 0.836 (Bonamigo+15 Eqs. 7, 9; DM-only, mass tensor in the Delta_vir ellipsoid), q~ = (q - s)/(1 - s) ~ Beta(2.15,
        1.389 s^-1.685) (their Eq. 8), q = b/a; then shifted by the mean dark-matter-only -> hydro change of Henson+17
        (Table 3, within R200): s + 0.040, q + 0.031.  nu = delta_c / sigma(M_vir) (colossus, M_vir from M200c with the
        Diemer+19 concentration).
      bon15: the same without the baryon shift.   uniform: b/a ~ U(0.5, 1), c/a ~ U(0.3, b/a) (paper 1.1, before 2026-12-09).
      Line of sight isotropic.  Same axis ratios at all radii.
  * orientation-richness coupling (--orient-eps EPS, default 0): ln lambda gains EPS (ln A - <ln A>), A = (n^T Q n)^-1/2
    the line-of-sight projection amplitude of the unit-determinant ellipsoid (the factor that scales the projected density
    and so the projected galaxy count), and the Gaussian intrinsic scatter is reduced to sqrt(sig_lnlam^2 - EPS^2 var ln A),
    so the mean relation and the total scatter at fixed mass are unchanged (<.>, var: isotropic, from a pilot draw).
    Diagnostic printed and saved: the stack elongation along the line of sight, q_stack = sqrt(<n^T Q^-1 n> /
    <(tr Q^-1 - n^T Q^-1 n)/2>) over the selected clusters (1 if isotropic; Dietrich+14 find ~1.1 for lambda > 15, all four
    finders incl. WaZP, an upper limit).

Lensing (stage `lensing`, on a computing cluster: needs the Y6 source tables of build_sources.py; measured peak memory 13 GB):
  * sources (--sources synthetic, the default since 2026-12-11): a Poisson number at DENSITY = 7.9 arcmin^-2 (median of
    the Y6 table over interior pixels) uniform in the 5.3-Mpc disc of the cluster's own field; each copies (DNF_Z,
    DNF_ZSIGMA, w) from a random row of the Y6 table (no position information); Gaussian intrinsic shapes with the
    catalogue's population sigma_e^2 per component, |e| < 1;
  * (--sources y6, the 2026-12-09 to 12-11 runs, kept for reproducibility: clusters at the real WaZP positions, dropped if
    their 3-Mpc disc is < 80% inside the Y6 joint mask; the real sources within 5.3 Mpc with randomly rotated
    ellipticities.  This conditions the simulation on the real catalogue, which is why it is no longer the default.
    Since 2026-12-11 its rotation angles are drawn before the redshifts, so those runs are not bit-reproducible.)
  * a true redshift per source drawn from its photometric G(z) = N(DNF_Z, DNF_ZSIGMA), z > 0 (the distribution the
    estimator assumes);
  * shear of the exact triaxial NFW (xlensing.sims, model "exact", mass converted with lx.to_xlensing_mass) about the true
    centre, plus the linear two-halo shear b(M, z) Delta Sigma_lin (as the likelihood), for sources behind the cluster;
    no member contamination, unit shear response;
  * measured about the catalogue position with measure_y6.py's estimator and margin-b weights: per bin
      Delta Sigma = sum(w S^-1 e_t) / sum(w S^-1 S_full^-1),  var = sigma_e^2 sum((w S^-1)^2) / sum(w S^-1 S_full^-1)^2   (population sigma_e^2),
    with S^-1 the margin-b <Sigma_crit^-1> (weight) and S_full^-1 the same over z > z_l (response; fix 2026-12-09, see measure_y6),
    bins with fewer than MIN_SRC sources are unmeasured;
  * since 2026-12-10, the covariance terms the likelihood assumes beyond shape noise (destacking.latent, intr=):
    large-scale-structure noise drawn from L(z_c) (destacking.lss, the WaZP random-point model, held below its z_floor)
    and correlated-halo noise drawn from c_corr b_h(M_true, z_c) T(z_c) (intrinsic_wazp.npz), both Gaussian, independent
    between clusters; halo-shape variation is the triaxial haloes themselves (no extra term).  The saved C is shape noise
    only (as on real data; the fit adds L).  Also saved: rdz, each cluster's response to a common source-redshift shift
    (sums6 row 6 / row 1), for the dz_src nuisance; the truth of the nuisances is m_shear = dz_src = 0.

usage:
  python sim_y6.py population OUT_DIR SEED [--gamma G] [--truth truth.json] [--shapes bon15hydro|bon15|uniform] [--orient-eps EPS] [--n N]
                             [--u-model het|fixed] [--paired-rng]   (test options, 2026-12-10) [--z-model sim|real]
  python sim_y6.py lensing    OUT_DIR SEED [--ncpu 32] [--spherical] [--first N] [--test-noiseless] [--exact-z] [--shape-free]
                             [--lss JSON] [--intr NPZ] [--c-corr 1.4] [--no-cov-noise] [--sources synthetic|y6] [--density 7.9]
  -> OUT_DIR/pop_{SEED}.npz, OUT_DIR/sim_{SEED}.npz (engine inputs: z, l, e, dm, R, d, C + truth), "DONE ..." lines.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from destacking.paths import WAZP_CAT as CAT       # $WAZP_CAT, default DATA_ROOT/real_data/wazp_clusters_with_delta_m.fits
SNR_MODEL = os.path.join(HERE, "wazp_snr_model.json")
MP, ZP, LAM_MIN, LAM_PIV, SNR_MIN, DM_C, MIN_SRC = 14.3, 0.35, 25.0, 40.0, 3.0, 0.9, 10
R6 = np.logspace(-0.6, 0.6, 6)
GRIDS = {6: R6, 8: np.logspace(-0.8, 0.6, 8)}     # fit-bin centres: DES-like (6, as the real data), LSST-like (8)
TRUTH = dict(a=np.log10(35.0), b=0.8, b_z=0.0, sig_lnlam=0.30, rho_snr=0.3, rho_dm=0.0,
             c0=np.log10(4.0), alpha_cm=-0.10, beta_cm=-0.30, gamma_cm=0.0, sig_lnc=0.35,
             f_mis=0.35, sigma_off=0.39, s_off=0.4)
MGRID = np.linspace(13.0, 15.9, 1161)
Z_LO, Z_HI = 0.05, 0.70   # simulated cluster redshift range (sample cut z < 0.7; real sample minimum 0.057)
DENSITY = 7.9     # synthetic sources per arcmin^2: median over interior NSIDE-64 pixels of the Y6 source table (small masks averaged in)


def real_sample():
    """The real WaZP sample of paper 1.1 (NGALS > 25, ZPHOT < 0.7, finite Delta m > 0): RA, DEC, ZPHOT, NGALS, DELTA_M_I, ID.
    Its size sets N of a realisation; its gaps give the gap distribution at fixed richness and redshift."""
    from astropy.io import fits
    d = fits.open(CAT)[1].data
    k = (d["NGALS"] > LAM_MIN) & (d["ZPHOT"] < 0.7) & (d["DELTA_M_I"] > 0) & np.isfinite(d["DELTA_M_I"])
    return {c: np.asarray(d[c][k], float) for c in ("RA", "DEC", "ZPHOT", "NGALS", "DELTA_M_I")} | {"ID": np.asarray(d["ID"][k])}


def hmf_table(z):
    """ln dn/dlogM on a (z, MGRID) table covering the redshifts z (Tinker+08 via destacking.selection.Population, the
    likelihood's mass function).  Returns (zt, table)."""
    from destacking import lx
    lx.set_cosmology()
    from destacking.selection import Population
    pop = Population(1.0, (max(z.min() - 0.02, 0.01), z.max() + 0.02), tabulate=False)
    zt = np.linspace(max(z.min() - 0.01, 0.01), z.max() + 0.01, 70)
    Z, M = np.meshgrid(zt, MGRID, indexing="ij")
    return zt, np.log(pop._dn_dlogM_exact(M, Z))                     # (nz, nm) ln dn/dlogM


def lnn_at(zt, T, z):
    """ln dn/dlogM on MGRID at each z (linear in z)."""
    f = np.clip(np.interp(z, zt, np.arange(len(zt))), 0, len(zt) - 1.0001); i = f.astype(int); t = (f - i)[:, None]
    return (1 - t) * T[i] + t * T[i + 1]


HENSON_DS, HENSON_DQ = 0.040, 0.031     # Henson+17 Table 3, mean c/a 0.537 -> 0.576, b/a 0.701 -> 0.732 (DMO -> hydro)


def nu_table():
    """Peak height nu(log10 M200c [Msun], z) on a grid, via M_vir (Diemer+19 c), as Bonamigo+15 (Delta_vir masses)."""
    from colossus.cosmology import cosmology as ccos
    from colossus.halo import mass_adv
    from colossus.lss import peaks
    from scipy.interpolate import RegularGridInterpolator
    h = ccos.getCurrent().h; lm = np.arange(12.9, 16.01, 0.05); zz = np.arange(0.0, 0.86, 0.05)
    T = np.empty((len(zz), len(lm)))
    for i, zi in enumerate(zz):
        Mv = np.array([mass_adv.changeMassDefinitionCModel(Mi, max(zi, 1e-3), "200c", "vir", c_model="diemer19")[0]
                       for Mi in 10 ** lm * h])
        T[i] = peaks.peakHeight(Mv, max(zi, 1e-3))
    return RegularGridInterpolator((zz, lm), T, bounds_error=False, fill_value=None)


def draw_shapes(nu, kind, rng):
    """Axis ratios q = b/a, s = c/a and an isotropic line of sight (theta from the c axis, phi), see the module docstring."""
    n = len(nu)
    if kind == "uniform":
        q = rng.uniform(0.5, 1.0, n); s = rng.uniform(0.3, q)
    else:
        lnu = np.log10(nu); mu = -0.322 * lnu + 0.620; be = 10 ** (0.560 * lnu + 0.836); al = be / (1 / mu - 1)
        s = rng.beta(al, be)
        q = s + (1 - s) * rng.beta(2.15, 1.389 * s ** -1.685)
        if kind == "bon15hydro":
            q = np.minimum(q + HENSON_DQ, 1.0); s = np.minimum(s + HENSON_DS, q)
    th = np.arccos(rng.uniform(0.0, 1.0, n)); ph = rng.uniform(0.0, 2 * np.pi, n)
    return q, s, th, ph


def los_geometry(q, s, th, ph):
    """ln A = -ln(n^T Q n)/2 (line-of-sight projection amplitude, xlensing.triaxial convention: unit determinant, theta
    from the c axis) and the stack moments n^T Q^-1 n, tr Q^-1."""
    k = (q * s) ** (-1.0 / 3.0); a2, b2, c2 = k ** 2, (q * k) ** 2, (s * k) ** 2
    n1, n2, n3 = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)
    nQn = n1 ** 2 / a2 + n2 ** 2 / b2 + n3 ** 2 / c2
    return -0.5 * np.log(nQn), n1 ** 2 * a2 + n2 ** 2 * b2 + n3 ** 2 * c2, a2 + b2 + c2


class FixedStream:
    """Random draws for the redraw loop that do not depend on which clusters are still being redrawn: every call draws
    for all N clusters and returns the entries of the current `todo`, so cluster k gets the same numbers at iteration
    `it` whatever happened to the others (paired populations, e.g. --u-model het vs fixed).  Beta draws by inverse CDF."""
    def __init__(self, rng, N):
        self.rng, self.N, self.t = rng, N, None

    def random(self, n=None):
        return self.rng.random(self.N)[self.t]

    def uniform(self, low=0.0, high=1.0, size=None):
        return low + (np.asarray(high) - low) * self.random()

    def normal(self, loc=0.0, scale=1.0, size=None):
        return loc + scale * self.rng.normal(0.0, 1.0, self.N)[self.t]

    def beta(self, a, b):
        return stats.beta.ppf(self.random(), a, b)


def population(out, seed, truth, shapes="bon15hydro", eps=0.0, u_model="het", paired_rng=False, z_model="sim", n=None):
    """Stage 1: draw one realisation of the cluster population (module docstring, 'Population') with the parameters TRUTH
    updated by `truth`, and write OUT/pop_{seed}.npz (true and observed properties per cluster, shapes, offsets, truth)."""
    sys.path.insert(0, HERE)
    from destacking import latent as E
    p = dict(TRUTH, **truth); rng = np.random.default_rng([20261209, seed])
    S = real_sample(); N = len(S["ZPHOT"]) if n is None else int(n); dmg = MGRID[1] - MGRID[0]
    assert n is None or z_model == "sim", "--n needs --z-model sim (the real redshifts fix N)"
    sm = json.load(open(SNR_MODEL)); q = np.asarray(sm["params"], float)
    zsim = z_model == "sim"
    if zsim:
        # redshift drawn with the mass: p(z, M) ∝ dV/dz dn/dlogM(M, z), then the selection; a rejected cluster redraws
        # both (2026-12-11).  z marginal before selection: dV/dz x the abundance on MGRID.
        zt, T = hmf_table(np.array([Z_LO, Z_HI]))
        from destacking import lx
        zg = np.linspace(Z_LO, Z_HI, 2001); dvdz = lx.set_cosmology().differential_comoving_volume(zg).value
        pz = dvdz * np.exp(lnn_at(zt, T, zg)).sum(1); cz = np.r_[0, np.cumsum(0.5 * (pz[1:] + pz[:-1]) * np.diff(zg))]; cz /= cz[-1]
        draw_z = lambda R_, n_: np.interp(R_.random(n_), cz, zg)
        z = draw_z(rng, N)                                              # provisional (pilot draw below); redrawn in the loop
    else:
        z = S["ZPHOT"].copy()
        zt, T = hmf_table(z); LN = lnn_at(zt, T, z)                   # (N, nm)
        cdf = np.cumsum(np.exp(LN - LN.max(1, keepdims=True)), 1); cdf /= cdf[:, -1:]
    lzz = np.log10((1 + z) / (1 + ZP))
    nut = nu_table()
    # isotropic <ln A>, var ln A for the coupling, from a pilot draw at the masses of the selected haloes (log M ~ 14.2 +- 0.25)
    lA0 = los_geometry(*draw_shapes(nut(np.c_[np.tile(z, 10), 14.2 + 0.25 * rng.normal(0, 1, 10 * N)]), shapes, rng))[0]
    lA_mean, lA_var = float(lA0.mean()), float(lA0.var())
    assert eps ** 2 * lA_var < p["sig_lnlam"] ** 2, f"orient_eps {eps}: orientation scatter exceeds sig_lnlam (max eps {p['sig_lnlam'] / np.sqrt(lA_var):.2f})"
    sg = np.sqrt(p["sig_lnlam"] ** 2 - eps ** 2 * lA_var)          # Gaussian part of the intrinsic scatter (ln)
    shp = {k_: np.full(N, np.nan) for k_ in ("q", "s", "th", "ph", "lA")}
    m = np.full(N, np.nan); lt = np.full(N, np.nan); l = np.full(N, np.nan); e = np.full(N, np.nan)
    u = np.full(N, np.nan); lsnr = np.full(N, np.nan); todo = np.arange(N); n_draw = 0; it = 0
    # paired mode: the loop has its own stream, so the main rng (gap, concentration, miscentring after the loop) is the same
    FS = FixedStream(np.random.default_rng([20261209, seed, 1]), N) if paired_rng else None
    while len(todo):
        it += 1; n = len(todo); n_draw += n
        if FS is not None:
            FS.t = todo
        R = FS if FS is not None else rng
        if zsim:
            z[todo] = draw_z(R, n); lzz[todo] = np.log10((1 + z[todo]) / (1 + ZP))
            LNt = lnn_at(zt, T, z[todo]); cdft = np.cumsum(np.exp(LNt - LNt.max(1, keepdims=True)), 1); cdft /= cdft[:, -1:]
        else:
            LNt, cdft = LN[todo], cdf[todo]
        r = R.random(n); j = np.array([np.searchsorted(cdft[k], rr) for k, rr in enumerate(r)])
        mm = MGRID[np.clip(j, 0, len(MGRID) - 1)] - dmg * R.random(n)            # continuous within the cell
        qq_, ss_, th_, ph_ = draw_shapes(nut(np.c_[z[todo], mm]), shapes, R); lA = los_geometry(qq_, ss_, th_, ph_)[0]
        ltt = (p["a"] + p["b"] * (mm - MP) + p["b_z"] * lzz[todo] + eps * (lA - lA_mean) / np.log(10)
               + R.normal(0, sg / np.log(10), n))
        ee = 0.81 / np.sqrt(10 ** ltt) / np.log(10)
        ll = ltt + R.normal(0, 1, n) * ee
        ok = 10 ** ll > LAM_MIN
        # standardised mass deviation u under the likelihood's pi_c(logM) = HMF x P(l_hat | m), with the error at the TRUE
        # richness integrated over it (destacking.latent rich_err="het", 2026-12-09; before: Gaussian with e at l_hat).
        # Only for clusters that pass the richness cut (the others are redrawn anyway).
        ec = 0.81 / np.sqrt(10 ** ll) / np.log(10); uu = np.zeros(n); io = np.flatnonzero(ok)
        if u_model == "fixed":      # before 2026-12-09: Gaussian P(l_hat | m) with the error at l_hat (test option)
            sc = np.sqrt((p["sig_lnlam"] / np.log(10)) ** 2 + ec[io] ** 2)
            lw = LNt[io] - 0.5 * ((ll[io, None] - p["a"] - p["b"] * (MGRID[None] - MP) - p["b_z"] * lzz[todo[io]][:, None]) / sc[:, None]) ** 2
            w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
            mb = (w * MGRID).sum(1); sb = np.sqrt((w * MGRID ** 2).sum(1) - mb ** 2); uu[io] = (mm[io] - mb) / sb
            io = io[:0]
        for c0_ in range(0, len(io), 64):
            ii = io[c0_:c0_ + 64]; lt_, lB_ = E.het_tables(ll[ii], ec[ii])
            mu_l = p["a"] + p["b"] * (MGRID[None] - MP) + p["b_z"] * lzz[todo[ii]][:, None]
            lw = LNt[ii] + E.log_rich_het(mu_l, lt_, lB_, p["sig_lnlam"] / np.log(10))
            w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
            mb = (w * MGRID).sum(1); sb = np.sqrt((w * MGRID ** 2).sum(1) - mb ** 2); uu[ii] = (mm[ii] - mb) / sb
        xs = ll - sm["log10_lam_pivot"]; ts = z[todo] - sm["z_pivot"]
        mu = q[0] + q[1] * xs + q[2] * ts + q[3] * ts ** 2 + q[4] * xs * ts; sd = np.exp(q[5] + q[6] * xs + q[7] * ts)
        ls = mu + sd * (p["rho_snr"] * uu + np.sqrt(1 - p["rho_snr"] ** 2) * R.normal(0, 1, n))
        ok &= ls >= sm["log10_snr_min"]
        k = todo[ok]; m[k], lt[k], l[k], e[k], u[k], lsnr[k] = mm[ok], ltt[ok], ll[ok], ec[ok], uu[ok], ls[ok]
        for k_, v_ in zip(("q", "s", "th", "ph", "lA"), (qq_, ss_, th_, ph_, lA)):
            shp[k_][k] = v_[ok]
        todo = todo[~ok]
    # magnitude gap: quantile Phi(y) of the real gaps among the 400 nearest real clusters in (log10 NGALS, z)
    from sklearn.neighbors import NearestNeighbors
    lr, zr = np.log10(S["NGALS"]), S["ZPHOT"]      # reference: the REAL clusters (query: the simulated l, z)
    mu_l, sd_l, mu_z, sd_z = lr.mean(), lr.std(), zr.mean(), zr.std()
    nn = NearestNeighbors(n_neighbors=400).fit(np.c_[(lr - mu_l) / sd_l, (zr - mu_z) / sd_z])
    idx = nn.kneighbors(np.c_[(l - mu_l) / sd_l, (z - mu_z) / sd_z], return_distance=False)
    y = p["rho_dm"] * u + np.sqrt(1 - p["rho_dm"] ** 2) * rng.normal(0, 1, N)
    nb = np.sort(S["DELTA_M_I"][idx], 1); qq = np.clip(stats.norm.cdf(y) * 400 - 0.5, 0, 399)
    i0 = np.floor(qq).astype(int); i1 = np.minimum(i0 + 1, 399); t = qq - i0
    dm = (1 - t) * nb[np.arange(N), i0] + t * nb[np.arange(N), i1]
    lc = (p["c0"] + p["alpha_cm"] * (m - MP) + p["beta_cm"] * lzz + p["gamma_cm"] * (dm - DM_C)
          + rng.normal(0, p["sig_lnc"] / np.log(10), N))
    mis = rng.random(N) < p["f_mis"]
    roff = np.where(mis, p["sigma_off"] * (10 ** l / LAM_PIV) ** p["s_off"] * np.sqrt(-2 * np.log(rng.random(N))), 0.0)
    phi = rng.uniform(0, 2 * np.pi, N)
    from destacking import lx
    lx.set_cosmology()
    Mx, cx = lx.to_xlensing_mass(10 ** m, 10 ** lc)
    assert np.all(np.isfinite(cx)), "concentration outside the xlensing conversion grid"
    import xlensing.sims as xs_, xlensing.cosmo as xc_
    xs_.cosmology, xs_.OmegaM = xc_.cosmology, xc_.OmegaM     # xlensing.sims binds these at import (stale Planck18 otherwise)
    sh = dict(q_ba=shp["q"], q_ca=shp["s"], theta_los=shp["th"], phi_los=shp["ph"], lnA=shp["lA"],
              r_vir=np.array([xs_.r_vir(float(zi), float(Mi)) for zi, Mi in zip(z, Mx)]))
    _, mLOS, trQ = los_geometry(shp["q"], shp["s"], shp["th"], shp["ph"])
    q_stack = float(np.sqrt(mLOS.mean() / ((trQ - mLOS) / 2).mean()))
    cos_major = float(np.abs(np.sin(shp["th"]) * np.cos(shp["ph"])).mean())     # |cos| of major axis to LOS, 0.5 isotropic
    truth_eng = dict(p, c0=p["c0"] - p["gamma_cm"] * DM_C)            # the likelihood's parametrisation (no gap centre)
    np.savez(f"{out}/pop_{seed}.npz", ID=S["ID"] if not zsim else np.arange(N), ra=S["RA"] if not zsim else np.full(N, np.nan),
             dec=S["DEC"] if not zsim else np.full(N, np.nan), z=z, z_model=z_model, logM=m, loglam_true=lt, l=l, e=e, u=u,
             log10_snr=lsnr, y=y, dm=dm, lc=lc, mis=mis, roff=roff, phi=phi, Mx=Mx, cx=cx,
             **{f"sh_{k}": np.asarray(v) for k, v in sh.items()}, truth=json.dumps(truth_eng), truth_gen=json.dumps(p),
             shapes=dict(kind=shapes, orient_eps=eps, u_model=u_model, paired_rng=paired_rng, lnA_mean=lA_mean, lnA_var=lA_var, sig_gauss_ln=sg, q_stack=q_stack,
                         mean_abs_cos_major=cos_major).__repr__())
    lam = 10 ** l
    print(f"population seed {seed}: N={N}, {n_draw / N:.1f} draws per cluster; log M median {np.median(m):.2f} "
          f"(16-84 {np.percentile(m, 16):.2f}-{np.percentile(m, 84):.2f}); lambda_hat median {np.median(lam):.1f} vs real "
          f"{np.median(S['NGALS']):.1f}, 90th pct {np.percentile(lam, 90):.1f} vs {np.percentile(S['NGALS'], 90):.1f}; "
          f"corr(u, y) {np.corrcoef(u, y)[0, 1]:+.3f}; miscentred {mis.mean():.3f}", flush=True)
    print(f"shapes {shapes}: c/a mean {np.mean(shp['s']):.3f} (std {np.std(shp['s']):.3f}), b/a mean {np.mean(shp['q']):.3f}; "
          f"orient_eps {eps}: var ln A {lA_var:.4f}, Gaussian scatter {sg:.3f} of {p['sig_lnlam']:.3f}; selected <ln A> - iso "
          f"{np.mean(shp['lA']) - lA_mean:+.4f}; q_stack {q_stack:.3f}; <|cos major-LOS|> {cos_major:.3f}", flush=True)
    print(f"DONE population {seed}", flush=True)


# ------------------------------------------------------------------------------------------------- lensing
G = {}


def _inv_pair(zz):
    import measure_y6 as M
    return M.inv_table(zz, 1.1 * zz + 0.2).values, M.inv_table(zz, zz).values


def inv_tables(M, zs_u, ncpu):
    """Per-redshift <Sigma_crit^-1> tables (margin b weight, response above z_l), cached on disk (2026-12-10: building
    them took 381 of ~400 s per lensing job, on one core).  Cache M.PROD/inv_table_cache.npz, keyed by round(1000 z_l),
    stamped with the integration grids (MU, LSG, ZQ) and the distance scale; a stamp mismatch ignores the cache.
    Missing redshifts are built in parallel and merged into the cache (atomic replace)."""
    import multiprocessing as mp
    from scipy.interpolate import RegularGridInterpolator as RGI
    path = os.path.join(M.PROD, "inv_table_cache.npz")
    stamp = np.r_[M.MU, M.LSG, M.ZQ, M.dc(np.array([0.3, 1.0]))]

    def load():
        if not os.path.exists(path):
            return {}
        c = np.load(path)
        if c["stamp"].shape != stamp.shape or not np.allclose(c["stamp"], stamp, rtol=1e-10, atol=0):
            print("inv-table cache stale (grids or cosmology changed): ignored", flush=True)
            return {}
        return {int(k): (tw, tr) for k, tw, tr in zip(c["key"], c["Tw"], c["Tr"])}

    have = load(); keys = [int(round(1000 * float(z))) for z in zs_u]
    miss = sorted(set(k for k in keys if k not in have))
    print(f"inv tables: {len(keys) - len(miss)} cached, {len(miss)} to build", flush=True)
    if miss:
        with mp.get_context("fork").Pool(min(ncpu, len(miss))) as pool:
            new = pool.map(_inv_pair, [k / 1000 for k in miss])
        have = {**load(), **have, **dict(zip(miss, new))}      # merge with whatever other jobs wrote meanwhile
        ks = np.array(sorted(have)); tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, key=ks, Tw=np.array([have[k][0] for k in ks]), Tr=np.array([have[k][1] for k in ks]), stamp=stamp)
        os.replace(tmp, path)
    mk = lambda T: RGI((M.MU, M.LSG), T, bounds_error=False, fill_value=None)
    return [(mk(have[k][0]), mk(have[k][1])) for k in keys]


def synth_field(rng, zl):
    """Synthetic source field of one cluster (default since 2026-12-11): Poisson count at G["density"] per arcmin^2 in the
    disc of radius RMAX about (0, 0), positions uniform on the spherical cap; (DNF_Z, DNF_ZSIGMA, w) of each source copied
    from a random row of the Y6 table (the joint photo-z / weight distribution, no positions); Gaussian intrinsic shapes of
    per-component rms sqrt(sigma_e^2), |e| < 1."""
    import measure_y6 as M
    rad = M.RMAX / M.da(zl); area = 2 * np.pi * (1 - np.cos(rad)) * (180 * 60 / np.pi) ** 2
    n = rng.poisson(G["density"] * area)
    sep = np.arccos(1 - rng.uniform(0, 1, n) * (1 - np.cos(rad))); phi = rng.uniform(0, 2 * np.pi, n)
    dec_s = np.arcsin(np.sin(sep) * np.cos(phi)); ra_s = np.arctan2(np.sin(sep) * np.sin(phi), np.cos(sep))
    rows = rng.integers(0, len(G["zp"]), n)
    sd = np.sqrt(G["s2"]); e = rng.normal(0, sd, n) + 1j * rng.normal(0, sd, n); bad = np.abs(e) >= 1
    while bad.any():
        e[bad] = rng.normal(0, sd, bad.sum()) + 1j * rng.normal(0, sd, bad.sum()); bad = np.abs(e) >= 1
    return ra_s, dec_s, sep, G["zp"][rows].astype(float), G["zsig"][rows].astype(float), G["w"][rows].astype(float), e


def lens_one(k):
    """Shear and measure cluster k of the population held in the global G: draw its source field, apply the triaxial
    NFW + two-halo shear about the true centre, measure about the catalogue centre.  Returns (k, dict of the fit-grid and 16-bin
    sums in measure_y6's row convention, number of sources), or (k, None) if the cluster is dropped."""
    import measure_y6 as M
    import xlensing.sims as xs_
    P = G["pop"]; rng = np.random.default_rng([20261209, G["seed"], 7, int(k)])
    zl = float(P["z"][k])
    if G["synthetic"]:
        ra, dec = 0.0, 0.0
        ra_s, dec_s, sep, zp, zs, w, e_int = synth_field(rng, zl)
    else:
        ra, dec = float(P["ra"][k]), float(P["dec"][k])
        assert np.isfinite(ra), "--sources y6 needs real positions: population made with --z-model real"
        if M.coverage(ra, dec, zl) < 0.8:
            return k, None
        S = M.G["src"]["noshear"]; rad = M.RMAX / M.da(zl); rows = M.query("noshear", ra, dec, rad)
        if len(rows) == 0:
            return k, None
        pol = M.xd.equatorial_to_polar(np.radians(S["ra"][rows]), np.radians(S["dec"][rows]), np.radians(ra), np.radians(dec))
        sep = np.asarray(pol["sep"]); keep = sep < rad; rows, sep = rows[keep], sep[keep]
        zp, zs, w = S["z"][rows].astype(float), S["zsig"][rows].astype(float), S["w"][rows].astype(float)
        ra_s, dec_s = np.radians(S["ra"][rows]), np.radians(S["dec"][rows])
        e_int = (S["e1"][rows] + 1j * S["e2"][rows]).astype(complex) * np.exp(2j * rng.uniform(0, np.pi, len(rows)))   # random rotation
    if G["noiseless"] or G["exactz"]:   # test modes: exact redshifts (narrowest G(z) of the table)
        zs = np.full_like(zs, np.exp(M.LSG[0]))
    xq = np.c_[zp, np.log(np.clip(zs, np.exp(M.LSG[0]), np.exp(M.LSG[-1])))]
    inv = G["T"][k][0](xq); invr = G["T"][k][1](xq)
    xp, xm = xq.copy(), xq.copy(); xp[:, 0] += M.DZ_STEP; xm[:, 0] -= M.DZ_STEP
    dinvr = (G["T"][k][1](xp) - G["T"][k][1](xm)) / (2 * M.DZ_STEP)              # d S_full^-1 / dz (dz response)
    keep = inv > 0
    ra_s, dec_s, e_int = ra_s[keep], dec_s[keep], e_int[keep]
    sep, zp, zs, w, inv, invr, dinvr = sep[keep], zp[keep], zs[keep], w[keep], inv[keep], invr[keep], dinvr[keep]
    n = len(sep)
    if G["noiseless"]:
        e0 = np.zeros(n, complex); zt = zp.copy()
    elif G.get("shapefree"):      # test mode: no shape noise, but true redshifts still drawn from G(z)
        e0 = np.zeros(n, complex)
    else:
        e0 = e_int
    if G["exactz"]:
        zt = zp.copy()
    elif not G["noiseless"]:
        # G(z) truncated to z > 0 (the estimator's own assumption), by inverse CDF: no rejection loop (a source with
        # DNF_Z << 0 and a tiny DNF_ZSIGMA would never be accepted)
        from scipy.special import ndtr, ndtri
        lo = ndtr(-zp / zs); zt = zp + zs * ndtri(lo + (1 - lo) * rng.uniform(1e-12, 1 - 1e-12, n))
        zt = np.where(np.isfinite(zt) & (zt > 0), zt, np.maximum(zp, 1e-3))
    # true centre: offset R_off [Mpc] at angle phi from the catalogue position (local tangent plane)
    off = float(P["roff"][k]) / M.da(zl); ph = float(P["phi"][k])
    dec_t = np.radians(dec) + off * np.cos(ph); ra_t = np.radians(ra) + off * np.sin(ph) / np.cos(np.radians(dec))
    gal = np.c_[ra_s, dec_s, zt, e0.real, e0.imag]
    a = float(P["sh_r_vir"][k])
    b_, c_ = (a, a) if G["spherical"] else (float(P["sh_q_ba"][k]) * a, float(P["sh_q_ca"][k]) * a)
    gal = xs_.apply_triaxial_NFW_shear_region([ra_t, dec_t, zl, float(P["Mx"][k]), float(P["cx"][k]), a, b_, c_,
                                               float(P["sh_theta_los"][k]), float(P["sh_phi_los"][k])], gal, model="exact")
    # linear two-halo shear about the true centre (tangential; xlensing.sims convention gamma_t exp(2 i theta))
    s_t, th_t = xs_.equatorial_to_polar(ra_t, dec_t, gal[:, 0], gal[:, 1])
    ds2h = G["bias"][k] * np.interp(np.log(s_t * M.da(zl)), G["lnR2h"], G["ds2h"][k])          # Msun/pc^2
    g2 = np.where(zt > zl, ds2h * M.sig_inv(zl, zt), 0.0) * np.exp(2j * th_t)
    e = xs_.add_shears(gal[:, 3] + 1j * gal[:, 4], g2)
    # measurement about the catalogue position: measure_y6.one_lens's e_t convention and weights
    th = np.asarray(M.xd.equatorial_to_polar(gal[:, 0], gal[:, 1], np.radians(ra), np.radians(dec))["theta"]) + np.pi / 2
    et = -e.real * np.cos(2 * th) - e.imag * np.sin(2 * th); ex = -e.real * np.sin(2 * th) + e.imag * np.cos(2 * th)
    R = sep * M.da(zl); W = w * inv * invr; wi = w * inv
    vals = [np.ones(n), W, wi * et, wi * ex, wi ** 2, wi ** 2 * np.abs(e) ** 2 / 2, wi * dinvr]
    return k, dict(s6=np.array(M.binsum(R, vals, G["E_fit"])), s16=np.array(M.binsum(R, vals, M.E16)), n=n)


def lensing(out, seed, ncpu, spherical, first, noiseless, exactz=False, shapefree=False, lss_json=None, intr=None,
            c_corr=1.4, cov_noise=True, sources="synthetic", density=DENSITY, grid=6):
    """Stage 2: lens every cluster of OUT/pop_{seed}.npz (lens_one in a process pool), add the large-scale-structure and
    correlated-halo noise, and write OUT/sim_{seed}.npz in the engine's input format (z, l, e, dm, R, d, C, rdz, sums6,
    truth, ...)."""
    import multiprocessing as mp
    import h5py
    sys.path.insert(0, os.path.join(HERE, "y6"))
    import measure_y6 as M
    import y6_footprint
    from destacking import lx
    lx.set_cosmology()
    import xlensing.model as xm
    import xlensing.sims as xs_
    import xlensing.cosmo as xc_
    xs_.cosmology, xs_.OmegaM = xc_.cosmology, xc_.OmegaM     # xlensing.sims binds these at import: stale Planck18 r_vir otherwise (~1%)
    import xlensing.triaxial as xt
    xt._interpolators()       # load the triaxial shear table once, before forking (workers must not share the open npz)
    xs_.DA = lambda z1, z2: (M.dc(z2) - M.dc(z1)) / (1 + np.asarray(z2, float))      # fast flat 70/0.3, as measure_y6
    t0 = time.time()
    P = dict(np.load(f"{out}/pop_{seed}.npz")); N = len(P["z"]) if not first else first
    synthetic = sources == "synthetic"
    RF = GRIDS[grid]; NB = len(RF)                 # fit grid (bin centres, Mpc) and its size
    G.update(pop=P, seed=seed, spherical=spherical, noiseless=noiseless, exactz=exactz, shapefree=shapefree, synthetic=synthetic,
             density=density, E_fit=getattr(M, f"E{grid}"))
    M.G["foot"] = y6_footprint; M.G["src"] = {}
    with h5py.File(f"{M.PROD}/sources_noshear.h5", "r") as f:
        cols = ["e1", "e2", "w", "z", "zsig"] + ([] if synthetic else ["ra", "dec", "pix_start"])
        M.G["src"]["noshear"] = {c: f[c][:] for c in cols}
    src = M.G["src"]["noshear"]
    # population shape noise sigma_e^2 (w^2-weighted <|e|^2/2> of the catalogue): the synthetic shapes' variance and, in
    # both modes, the variance recipe of the measurement (see below)
    ii = np.sort(np.random.default_rng(2).choice(len(src["w"]), 4000000, replace=False))
    ww = src["w"][ii].astype(float); s2 = float((ww ** 2 * (src["e1"][ii].astype(float) ** 2 + src["e2"][ii].astype(float) ** 2) / 2).sum() / (ww ** 2).sum())
    G["s2"] = s2
    if synthetic:
        G.update(zp=src["z"], zsig=src["zsig"], w=src["w"]); del src["e1"], src["e2"]
    print(f"sources loaded ({sources}): {len(src['w']):,} rows; sigma_e^2 {s2:.4f}"
          + (f"; synthetic density {density} /arcmin^2" if synthetic else "") + f" [{time.time() - t0:.0f}s]", flush=True)
    # per-cluster <Sigma_crit^-1> tables (margin b), bias and linear Delta Sigma (as destacking.latent.Engine)
    zs_u, inv_idx = np.unique(np.round(P["z"][:N], 3), return_inverse=True)
    tabs = inv_tables(M, zs_u, ncpu)
    G["T"] = [tabs[i] for i in inv_idx]
    sys.path.insert(0, HERE)
    from destacking import latent as E
    from destacking import lss
    from destacking.paths import OUT_Y6
    intr = intr or os.path.join(OUT_Y6, "cov", "intrinsic_wazp.npz" if grid == 6 else f"intrinsic_wazp_{grid}.npz"); lssp = lss.load(lss_json)
    eng = E.Engine(P["z"][:N], P["l"][:N], P["e"][:N], P["dm"][:N], RF, np.zeros((N, NB)), np.tile(np.eye(NB), (N, 1, 1)), mass_quad="gh", K=4,
                   intr=intr)
    G["bias"] = eng.bias(P["z"][:N], P["logM"][:N])
    Rg = np.logspace(-2.5, 1.0, 120); G["lnR2h"] = np.log(Rg)
    G["ds2h"] = np.asarray(xm.Delta_Sigma_l(P["z"][:N], Rg) / 1e12, float).reshape(N, len(Rg))
    print(f"tables ready [{time.time() - t0:.0f}s]", flush=True)
    S6 = np.full((N, 7, NB), np.nan); S16 = np.full((N, 7, 16), np.nan); nsrc = np.zeros(N, int); done = 0
    with mp.get_context("fork").Pool(ncpu) as pool:
        for k, r in pool.imap_unordered(lens_one, range(N), chunksize=4):
            if r is not None:
                S6[k], S16[k], nsrc[k] = r["s6"], r["s16"], r["n"]
            done += 1
            if done % 500 == 0 or done == N:
                print(f"  {done}/{N} clusters [{(time.time() - t0) / 60:.1f} min]", flush=True)
    cov_ok = nsrc > 0
    # shape-noise variance from the catalogue's population sigma_e^2 (w^2-weighted <|e|^2/2>), NOT from each source's
    # sheared |e|^2: the latter correlates the variance with the noise and biases inverse-variance fits low in bins with
    # few sources (found 2026-12-09: beta_cm -3 sigma).  sums row 5 (per-source |e|^2) is kept for reference only.
    with np.errstate(invalid="ignore", divide="ignore"):
        d = S6[:, 2] / S6[:, 1]; var = s2 * S6[:, 4] / S6[:, 1] ** 2
    meas = cov_ok[:, None] & (S6[:, 0] >= MIN_SRC)
    # covariance noise beyond shape noise (see module docstring): LSS from L(z_c), correlated haloes at the true mass
    noise_terms = []
    if cov_noise and not (noiseless or shapefree):
        rng = np.random.default_rng([20261210, seed, 11])
        z_, m_ = P["z"][:N], P["logM"][:N]
        d = d + lss.draw(z_, RF, lssp, rng)
        Cc = c_corr * eng.bh(z_, m_)[:, None, None] * eng.Tc.astype(float)
        d = d + np.einsum("nab,nb->na", np.linalg.cholesky(Cc + 1e-9 * np.eye(NB)), rng.normal(size=(N, NB)))
        noise_terms = ["lss", "corr"]
    with np.errstate(invalid="ignore", divide="ignore"):
        rdz = S6[:, 6] / S6[:, 1]
    d = np.where(meas, d, np.nan); var = np.where(meas, var, np.nan); rdz = np.where(meas, rdz, 0.0)
    C = np.zeros((N, NB, NB)); C[:, np.arange(NB), np.arange(NB)] = np.where(meas, var, 1.0)
    keep = meas.any(1)
    tag = ("_sph" if spherical else "") + ("_noiseless" if noiseless else "") + ("_exactz" if exactz else "") + ("_shapefree" if shapefree else "") + (f"_first{first}" if first else "")
    sel = {k: P[k][:N][keep] for k in ("ID", "z", "l", "e", "dm", "logM", "lc", "mis", "roff", "u", "y", "log10_snr")}
    truth_cov = dict(c_corr=c_corr if "corr" in noise_terms else 0.0, m_shear=0.0, dz_src=0.0, noise_terms=noise_terms,
                     lss_model=lssp, intr=os.path.basename(intr), sources=sources, density=density if synthetic else None, grid=grid)
    np.savez(f"{out}/sim_{seed}{tag}.npz", R=RF, d=d[keep], C=C[keep], rdz=rdz[keep], **{f"sums{NB}": S6[keep]}, sums16=S16[keep], n_src=nsrc[keep],
             bias=G["bias"][keep], sigma_e2=s2, truth=P["truth"], truth_gen=P["truth_gen"], truth_cov=json.dumps(truth_cov), **sel)
    print(f"lensing seed {seed}{tag} ({sources} sources): {keep.sum()} of {N} clusters measured ({(~cov_ok).sum()} outside the Y6 coverage cut); "
          f"bins measured {meas[keep].mean():.3f}; median sources {np.median(nsrc[keep]):.0f} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    print(f"DONE lensing {seed}{tag}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["population", "lensing"]); ap.add_argument("out"); ap.add_argument("seed", type=int)
    ap.add_argument("--gamma", type=float, default=None); ap.add_argument("--truth", default=None)
    ap.add_argument("--ncpu", type=int, default=32); ap.add_argument("--spherical", action="store_true")
    ap.add_argument("--first", type=int, default=None); ap.add_argument("--test-noiseless", action="store_true")
    ap.add_argument("--exact-z", action="store_true"); ap.add_argument("--shape-free", action="store_true")
    ap.add_argument("--shapes", default="bon15hydro", choices=["bon15hydro", "bon15", "uniform"])
    ap.add_argument("--orient-eps", type=float, default=0.0)
    ap.add_argument("--u-model", default="het", choices=["het", "fixed"])     # test: u under the pre-2026-12-09 pi_c
    ap.add_argument("--paired-rng", action="store_true")                      # FixedStream draws (paired populations)
    ap.add_argument("--z-model", default="sim", choices=["sim", "real"],
                    help="sim: z drawn with the mass from dV/dz x HMF, then selected (default, 2026-12-11); real: the real WaZP redshifts")
    ap.add_argument("--lss", default=None, help="L(z) model json (lss_cov_wazp.py; default destacking.lss.DEFAULT)")
    ap.add_argument("--intr", default=None, help="intrinsic tables (intrinsic_wazp.py; default OUT_Y6/cov/intrinsic_wazp.npz)")
    ap.add_argument("--c-corr", type=float, default=1.4, help="amplitude of the correlated-halo noise (eSCALE fit: 1.4)")
    ap.add_argument("--no-cov-noise", action="store_true", help="test: shape noise only (no LSS / correlated-halo draws)")
    ap.add_argument("--sources", default="synthetic", choices=["synthetic", "y6"],
                    help="synthetic: one synthetic field per cluster (default, paper 1.1 scheme); y6: real Y6 sources at the real cluster positions (2026-12-09 to 12-11 runs)")
    ap.add_argument("--density", type=float, default=DENSITY, help="synthetic source density [arcmin^-2]")
    ap.add_argument("--grid", type=int, default=6, choices=[6, 8], help="fit grid: 6 bins 0.25-3.98 Mpc (DES-like) or 8 bins 0.16-3.98 Mpc (LSST-like)")
    ap.add_argument("--n", type=int, default=None, help="population size (default: the real sample's; LSST-like 80000)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.stage == "population":
        tr = json.load(open(a.truth)) if a.truth else {}
        if a.gamma is not None:
            tr["gamma_cm"] = a.gamma
        population(a.out, a.seed, tr, a.shapes, a.orient_eps, a.u_model, a.paired_rng, a.z_model, a.n)
    else:
        lensing(a.out, a.seed, a.ncpu, a.spherical, a.first, a.test_noiseless, a.exact_z, a.shape_free, a.lss, a.intr,
                a.c_corr, not a.no_cov_noise, a.sources, a.density, a.grid)
