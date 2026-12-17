"""Unit tests of the paper 1.1 revision pipeline outside the likelihood (paper_1_1/revision/): the real-data estimator and
boost factors (real_y6), the stacks and the forward-modelled stacked model (stacks_y6), the two-step regression
(twostep_y6), the gap rank (fit_sim_y6), and the miscentred-profile tables (destacking.offsets, stacks_y6.rayleigh_table).

The simulation generator (sim_y6) and the fitting drivers need the DES Y6 source tables or run for hours; they are
validated end to end instead (the 84-realisation scan and its checks; reports 2026-12-09 and 2026-12-14).
"""
import os
import sys

import numpy as np
import pytest
from scipy import integrate

pytest.importorskip("xlensing")
pytest.importorskip("colossus")
REV = os.path.join(os.path.dirname(__file__), "..", "paper_1_1", "revision")
sys.path.insert(0, REV)
from destacking import latent as E          # noqa: E402
from destacking import offsets as op        # noqa: E402

R6 = np.logspace(-0.6, 0.6, 6)


# ── real_y6: response, estimator, boost ─────────────────────────────────────
def test_response_recovers_injected_value():
    """Sheared sums with <e>_+ - <e>_- = 2 x 0.01 R in both components give back R."""
    real_y6 = pytest.importorskip("real_y6")
    R = 0.74; n, B = 5, 6; W = np.full((n, B), 3.0)
    sh = {}
    for k, sgn in (("1p", 1), ("1m", -1), ("2p", 1), ("2m", -1)):
        sh[k] = np.stack([W, W * (0.002 + sgn * 0.01 * R)], 1)              # (n, 2, B): sum W, sum W e
    assert abs(real_y6.response(sh, np.arange(n)) - R) < 1e-12


def test_cluster_profiles_recover_injected_signal():
    """If every source has e_t = R_s DS <S^-1>, the estimator returns DS (boost 1, no random signal), and the variance
    follows sigma_e^2 sum (w S^-1)^2 / (R sum W)^2."""
    real_y6 = pytest.importorskip("real_y6")
    rng = np.random.default_rng(1); Rs, s2 = 0.75, 0.056; DS = np.array([120, 80, 50, 30, 15, 7.0])
    x = np.zeros((3, 6, 6))
    for c in range(3):
        for b in range(6):
            w = rng.uniform(0.5, 1.5, 40); sinv = rng.uniform(1e-4, 4e-4, 40)          # S^-1 = S_full^-1 here
            et = Rs * DS[b] * sinv
            x[c, :, b] = [40, (w * sinv * sinv).sum(), (w * sinv * et).sum(), 0, ((w * sinv) ** 2).sum(), (w * sinv).sum()]
    d, var, rdz = real_y6.cluster_profiles(x, Rs, np.zeros(6), np.ones(6), s2)
    assert np.allclose(d, DS[None, :], rtol=1e-12)
    assert np.allclose(var, s2 * x[:, 4] / (Rs * x[:, 1]) ** 2)
    # boost and random-point signal enter as B (DS - DS_rand)
    d2, var2, _ = real_y6.cluster_profiles(x, Rs, np.full(6, 2.0), np.full(6, 1.1), s2)
    assert np.allclose(d2, 1.1 * (DS - 2.0)) and np.allclose(var2, 1.21 * var)


@pytest.mark.parametrize("A", [1.0, 0.98])
def test_fit_boost_recovers_parameters(A):
    """B(R) = A (1 + B0 R^alpha) with a negligible tail beyond 2.5 Mpc: norm=True recovers A and the boost relative to it;
    norm=False (A = 1 data) recovers B0 and alpha."""
    real_y6 = pytest.importorskip("real_y6")
    R = np.geomspace(0.16, 4.0, 16); B0, al = 0.01, -2.5; sd = np.full(16, 1e-4)
    B = A * (1 + B0 * R ** al)
    A_, B0_, al_ = real_y6.fit_boost(R, B, np.diag(sd ** 2), norm=True)
    assert abs(A_ / A - 1) < 2e-3
    assert np.max(np.abs((1 + B0_ * R ** al_) - B / A_)) < 2e-3
    if A == 1.0:
        _, B0n, aln = real_y6.fit_boost(R, B, np.diag(sd ** 2), norm=False)
        assert abs(B0n - B0) < 1e-4 and abs(aln - al) < 1e-3


def test_fit_boost_bounds_keep_boost_physical():
    """A curve that falls below 1 outward is fitted with B >= 1 (B0 >= 0) falling with radius (alpha <= 0)."""
    real_y6 = pytest.importorskip("real_y6")
    R = np.geomspace(0.16, 4.0, 16); B = 1.1 - 0.12 * np.log10(R / 0.16) / np.log10(25)
    _, B0, al = real_y6.fit_boost(R, B, np.diag(np.full(16, 0.01 ** 2)), norm=False)
    assert B0 >= 0 and al <= 0


def test_boost_curve_density_ratio():
    """--boost-area: sources in proportion to unmasked area give B = 1 whatever the masking; a per-lens count ratio
    would carry the area ratio."""
    real_y6 = pytest.importorskip("real_y6")
    area_c, area_r = np.full(16, 0.9) * 5, np.full(16, 0.8) * 30           # 5 clusters, 30 random points, different masking
    n_c, n_r = np.zeros((6, 16)), np.zeros((6, 16)); n_c[1], n_r[1] = 7.0 * area_c, 7.0 * area_r
    assert np.allclose(real_y6.boost_curve(n_c, n_r, 5, 30, area_c, area_r), 1.0)
    assert np.allclose(real_y6.boost_curve(n_c, n_r, 5, 30), 0.9 / 0.8)


# ── stacks ──────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def stack_input():
    rng = np.random.default_rng(5); N = 6000
    z = rng.uniform(0.1, 0.7, N); l = np.log10(rng.uniform(25, 60, N)); dm = rng.uniform(0, 2.5, N)
    K = rng.uniform(0.5, 2.0, (N, 6)); d = rng.normal(0, 1, (N, 6)) * 10 + 50 / R6
    d[:7, 0] = np.nan
    sums6 = np.zeros((N, 6, 6)); sums6[:, 1] = K
    return dict(z=z, l=l, dm=dm, d=d, sums6=sums6, R=R6)


def test_stack_labels_terciles(stack_input):
    import stacks_y6 as SY
    x = stack_input; lab, names, _ = SY.stack_labels(x["z"], 10 ** x["l"], x["dm"], min_n=20)
    for s in range(len(names)):
        cell = [i for i, nm in enumerate(names) if nm[:2] == names[s][:2]]
        sizes = [np.sum(lab == c) for c in cell]
        assert max(sizes) - min(sizes) <= 1                                    # terciles of the cell
    lab_big, names_big, _ = SY.stack_labels(x["z"], 10 ** x["l"], x["dm"], min_n=10 ** 6)
    assert len(names_big) == 0 and np.all(lab_big == -1)


def test_build_stacks_weighted_mean_and_bootstrap(stack_input):
    import stacks_y6 as SY
    x = stack_input; st = SY.build_stacks(x, nboot=400, min_n=20)
    K = x["sums6"][:, 1]
    for s in range(len(st["n"])):
        mem = st["lab"] == s; dd = x["d"][mem]; kk = np.where(np.isfinite(dd), K[mem], 0)
        mean = np.nansum(kk * np.nan_to_num(dd), 0) / kk.sum(0)
        assert np.allclose(st["d"][s], mean)
        # bootstrap variance of a weighted mean of iid members (sd 10) = sum K^2 100 / (sum K)^2, to the noise of a
        # variance estimate from n members and 400 resamples
        ana = (kk ** 2 * 100.0).sum(0) / kk.sum(0) ** 2
        tol = 4 * np.sqrt(2 / st["n"][s] + 2 / 400)
        assert np.all(np.abs(np.diag(st["C"][s]) / ana - 1) < tol)
    ok, Ci = SY.hartlap_inverses(st)[0]
    n = st["n"][0]; C = st["C"][0][np.ix_(ok, ok)]; C = C + 1e-6 * np.eye(len(ok)) * np.mean(np.diag(C))
    assert np.allclose(Ci, (n - len(ok) - 2) / (n - 1) * np.linalg.inv(C))


# ── miscentred profiles ────────────────────────────────────────────────────
def _direct_offset_profile(X, Y):
    """Delta Sigma (units rho_s r_s) at x = X about a point offset by y = Y from the NFW centre, by direct integration."""
    sig = lambda s: float(op.sigma_nfw(np.array([max(s, 1e-9)]))[0])
    dist = lambda r, ph: np.sqrt(r * r + Y * Y - 2 * r * Y * np.cos(ph))
    inner = lambda r: 2 * integrate.quad(lambda ph: sig(dist(r, ph)), 0, np.pi, points=[0.0], limit=200)[0] * r
    Min = integrate.quad(inner, 0, X, points=[Y] if Y < X else None, limit=200)[0]
    circ = integrate.quad(lambda ph: sig(dist(X, ph)), 0, np.pi, limit=200)[0] / np.pi
    return Min / (np.pi * X * X) - circ


@pytest.mark.parametrize("X,Y", [(1.0, 0.5), (0.3, 2.0), (3.0, 1.0)])
def test_offset_table_matches_direct_integration(X, Y):
    from scipy.interpolate import RegularGridInterpolator
    lx_, ly, F = op.table()
    f = RegularGridInterpolator((lx_, ly), F)
    tab = float(f([[np.log(X), np.log(Y)]])[0]); ref = _direct_offset_profile(X, Y)
    assert abs(tab - ref) < 0.01 * max(abs(ref), 0.05 * abs(E.nfw_centred(np.array([X]))[0]))


def test_offset_table_tends_to_centred_profile():
    lx_, ly, F = op.table()
    x = np.exp(lx_[20:150:10]); cen = E.nfw_centred(x)
    assert np.allclose(F[20:150:10, 0], cen, rtol=5e-3)


def test_rayleigh_table_is_the_rayleigh_average():
    """G(ln x, ln s) = int dy (y / s^2) exp(-y^2 / 2 s^2) F(x, y), checked at a few points by direct quadrature of the
    offset table; small s gives the centred profile."""
    import stacks_y6 as SY
    lx_, ly, F = op.table(); Fi = E.Bilinear(lx_, ly, F, np.float64)
    lxg, lsg, G = SY.rayleigh_table(); Gi = E.Bilinear(lxg, lsg, G, np.float64)
    for X, s in ((0.5, 0.3), (2.0, 1.0), (1.0, 3.0)):
        ref = integrate.quad(lambda y: y / s ** 2 * np.exp(-0.5 * y * y / s ** 2) * float(Fi(np.log(X), np.log(max(y, 1e-4)))),
                             0, 12 * s, limit=400)[0]
        assert abs(float(Gi(np.log(X), np.log(s))) - ref) < 3e-3 * abs(E.nfw_centred(np.array([X]))[0])
    x = np.exp(lxg[40:140:20])
    assert np.allclose(Gi(np.log(x), np.full_like(x, lsg[0])), E.nfw_centred(x), rtol=1e-2)


# ── forward-modelled stacked model against the joint fit's own quadrature ──
def test_stack_model_one_member_stacks_match_engine():
    """A stack of one cluster with K = 1 is that cluster's expected profile.  It must equal the same expectation built
    from the joint-fit engine's mass, ln c and offset nodes (split offset rule, 6 nodes per segment), to the accuracy of
    the Rayleigh table."""
    import stacks_y6 as SY
    rng = np.random.default_rng(2); N = 4
    z = rng.uniform(0.15, 0.6, N); l = np.log10(rng.uniform(28, 70, N)); e = 0.81 / np.sqrt(10 ** l) / np.log(10)
    dm = rng.uniform(0.2, 2.0, N)
    eng = E.Engine(z, l, e, dm, R6, np.zeros((N, 6)), np.tile(np.eye(6), (N, 1, 1)), mass_quad="gh", K=8,
                   off_quad="split", O=6, binavg=4, rich_err="het")
    p = dict(a=1.54, b=0.8, b_z=0.0, sig_lnlam=0.3, c0=0.6, alpha_cm=-0.1, beta_cm=-0.3, gamma_cm=0.05, sig_lnc=0.35,
             f_mis=0.35, sigma_off=0.39, s_off=0.4)
    st = dict(lab=np.arange(N), n=np.ones(N, int), K=np.ones((N, 6)))
    mod = SY.StackModel(eng, st, np.zeros((N, 6))).model(p)
    # reference from the engine's nodes
    sl = slice(0, N); m, lw = eng.mass_nodes(p, sl)
    xc, wc = np.polynomial.hermite.hermgauss(SY.NC); Kn = m.shape[1]
    dlc = np.tile(np.sqrt(2) * p["sig_lnc"] * xc / E.LN10, Kn)
    lw = np.repeat(lw, SY.NC, 1) + np.tile(np.log(wc / np.sqrt(np.pi)), Kn)[None, :]; m = np.repeat(m, SY.NC, 1)
    roff, lq = eng.offset_nodes(p, sl); mu, _ = eng.profiles(p, m, sl, roff, dlc)
    q = np.exp(lq)[:, None, :, None]
    ref = np.einsum("nk,nkb->nb", np.exp(lw), (1 - p["f_mis"]) * mu[:, :, 0] + p["f_mis"] * (q * mu[:, :, 1:]).sum(2))
    assert np.allclose(mod, ref, rtol=3e-3)


# ── two-step regression and gap rank ───────────────────────────────────────
def test_wls_exact_data():
    import twostep_y6 as TS
    rng = np.random.default_rng(0); x1, x2 = rng.normal(size=30), rng.normal(size=30); b = np.array([14.2, 1.1, -0.4])
    y = b[0] + b[1] * x1 + b[2] * x2
    bb, sd, cov, chi2, dof = TS.wls(y, np.full(30, 0.1), [x1, x2])
    assert np.allclose(bb, b) and chi2 < 1e-20 and dof == 27 and np.all(sd > 0)


def test_gap_rank_is_standard_normal_and_monotone():
    pytest.importorskip("sklearn")
    import fit_sim_y6 as F
    rng = np.random.default_rng(4); N = 3000
    z = rng.uniform(0.1, 0.7, N); l = np.log10(rng.uniform(25, 80, N)); dm = rng.gamma(2.0, 0.5, N)
    y = F.gap_rank(z, l, dm, k=200)
    assert abs(y.mean()) < 0.05 and abs(y.std() - 1) < 0.05
    # (almost) identical (l, z): the rank follows the gap
    z2 = 0.4 + 1e-4 * rng.normal(size=500); l2 = 1.5 + 1e-4 * rng.normal(size=500); dm2 = rng.uniform(0, 2, 500)
    y2 = F.gap_rank(z2, l2, dm2, k=200)
    assert np.corrcoef(y2, dm2)[0, 1] > 0.9
