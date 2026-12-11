"""Tests of the paper 1.1 revision likelihood (destacking.latent).

Fast tests (exact limits and a direct per-cluster evaluation) run every time.  The slow test (-m slow) is a bias test:
mocks drawn from the model's own generative process (destacking.latent_mock), score at the truth, and the implied peak
shift F^-1 grad lnL in units of the full-sample error.  Run it after every change to the likelihood.
"""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("xlensing")
pytest.importorskip("colossus")
from destacking import latent as E  # noqa: E402

REV = os.path.join(os.path.dirname(__file__), "..", "paper_1_1", "revision")
R6 = np.logspace(-0.6, 0.6, 6)
TRUTH = dict(a=np.log10(35.0), b=0.8, b_z=0.0, sig_lnlam=0.30, rho_snr=0.0, rho_dm=0.0, c0=np.log10(4.0), alpha_cm=-0.10,
             beta_cm=-0.30, gamma_cm=0.0, sig_lnc=0.35, f_mis=0.35, sigma_off=0.39, s_off=0.4,
             c_ell=2.7, c_corr=1.4, m_shear=0.01, dz_src=0.02)
FID = dict(mass_quad="gh", K=8, off_quad="split", O=2, cscatter="gh6", binavg=4, rich_err="het")


def synthetic_intr(seed=0):
    """Intrinsic tables with the right structure and plausible size (values do not matter for the exact-limit tests)."""
    rng = np.random.default_rng(seed)
    lnc, lnrs = np.log(np.geomspace(1, 30, 8)), np.log(np.geomspace(0.01, 3, 10))
    A = rng.normal(size=(8, 10, 6, 6)) * 0.03
    Crel = np.einsum("crab,crdb->crad", A, A) + 1e-4 * np.eye(6)
    zg = np.linspace(0.04, 0.72, 5); T = np.array([np.diag([80, 75, 60, 35, 15, 5.0]) * (1 + 0.3 * z) for z in zg])
    lm = np.linspace(11, 16.5, 12)
    return dict(lnc=lnc, lnrs=lnrs, Crel=Crel, zgrid=zg, T=T, radii=R6, bias_z=zg, bias_logM=lm,
                bias=np.array([1 + np.exp(lm - 14.0) * (1 + z) for z in zg]))


@pytest.fixture(scope="module")
def small():
    """200 clusters with an unmeasured bin in a few of them."""
    rng = np.random.default_rng(3); N = 200
    z = rng.uniform(0.1, 0.65, N); l = rng.uniform(1.4, 2.0, N); e = 0.81 / np.sqrt(10 ** l) / np.log(10)
    dm = rng.uniform(0.1, 2.5, N)
    C = np.zeros((N, 6, 6)); C[:, np.arange(6), np.arange(6)] = np.array([40000, 16000, 6000, 2400, 800, 280.0])
    d = rng.normal(0, 1, (N, 6)) * np.sqrt(np.diagonal(C, axis1=1, axis2=2)) + 30 / R6
    d[:5, 0] = np.nan
    return dict(z=z, l=l, e=e, dm=dm, d=d, C=C)


def test_full_reduces_to_fixed_whitening(small):
    """With c_ell = c_corr = 0 the per-node covariance path equals the fixed-whitening path."""
    s = small; args = (s["z"], s["l"], s["e"], s["dm"], R6, s["d"], s["C"])
    old = E.Engine(*args, **FID); new = E.Engine(*args, **FID, intr=synthetic_intr())
    th = dict(TRUTH, c_ell=0.0, c_corr=0.0)
    assert abs(old.loglike(th) - new.loglike(th)) < 1e-6 * abs(old.loglike(th))


def test_zero_dz_response_is_neutral(small):
    s = small; args = (s["z"], s["l"], s["e"], s["dm"], R6, s["d"], s["C"])
    a = E.Engine(*args, **FID).loglike(dict(TRUTH, m_shear=0.0))
    b = E.Engine(*args, **FID, rdz=np.ones((len(s["z"]), 6))).loglike(dict(TRUTH, m_shear=0.0, dz_src=0.0))
    assert abs(a - b) < 1e-9 * abs(a)


def test_full_matches_direct_gaussian_mixture(small):
    """Per-cluster likelihood = sum over nodes and centring states of w N(d; mu, C_ck), with C_ck assembled by hand and
    evaluated by scipy (independent of the engine's Cholesky / masking code)."""
    from scipy.stats import multivariate_normal
    s = small; intr = synthetic_intr()
    eng = E.Engine(s["z"], s["l"], s["e"], s["dm"], R6, s["d"], s["C"], **dict(FID, cscatter=False), intr=intr)
    th = dict(TRUTH, sig_lnc=0.0)
    got = eng.loglike_per_cluster(th)
    for c in (0, 7):                                  # cluster 0 has an unmeasured inner bin
        sl = slice(c, c + 1)
        m, lw = eng.mass_nodes(th, sl); roff, lq = eng.offset_nodes(th, sl)
        mu, _ = eng.profiles(th, m, sl, roff); lnc, lnrs, cen = eng._aux
        ok = np.isfinite(s["d"][c])
        tot = []
        for k in range(m.shape[1]):
            cr = eng.crel(lnc[:, k], lnrs[:, k]).reshape(6, 6)
            Ck = s["C"][c] + th["c_ell"] * cr * np.outer(cen[0, k], cen[0, k]) + th["c_corr"] * eng.bh(s["z"][c:c + 1], m[:, k])[0] * eng.Tc[c]
            Cm = Ck[np.ix_(ok, ok)]
            ls = [np.log(1 - th["f_mis"]) + multivariate_normal(mu[0, k, 0][ok], Cm).logpdf(s["d"][c][ok])]
            ls += [np.log(th["f_mis"]) + lq[0, o] + multivariate_normal(mu[0, k, 1 + o][ok], Cm).logpdf(s["d"][c][ok]) for o in range(mu.shape[2] - 1)]
            tot.append(lw[0, k] + np.logaddexp.reduce(ls))
        direct = np.logaddexp.reduce(tot) + 0.5 * ok.sum() * np.log(2 * np.pi)   # engine keeps the 2 pi constant in lnorm
        assert abs(direct - got[c]) < 2e-3, (c, direct, got[c])


def test_het_error_tends_to_fixed_for_small_errors(small):
    s = small; args = (s["z"], s["l"], np.full(len(s["z"]), 1e-4), s["dm"], R6, s["d"], s["C"])
    a = E.Engine(*args, **dict(FID, rich_err="fixed")).loglike(TRUTH)
    b = E.Engine(*args, **FID).loglike(TRUTH)
    assert abs(a - b) < 1e-3 * len(s["z"])


def test_intrinsic_tables_relative_shape_covariance():
    sys.path.insert(0, REV)
    import intrinsic_wazp as I
    Crel, m = I.crel_table(np.array([3.0, 6.0]), np.array([0.1, 0.4]), R6)
    ev = np.linalg.eigvalsh(Crel.reshape(-1, 6, 6))
    assert ev.min() > -1e-12 * ev.max()                   # positive semi-definite
    assert np.all(np.abs(m - 1) < 0.05)                    # mean ratio ~1 (mass normalised in r200c)
    sd = np.sqrt(np.diagonal(Crel, axis1=-2, axis2=-1))
    assert np.all(np.diff(sd, axis=-1) < 0) and 0.03 < sd.max() < 0.3   # shape scatter largest in the inner bins


def test_lss_matrix_floor_and_positive_definite():
    """destacking.lss: positive definite at every redshift, held constant below z_floor, growing above it for q > 0."""
    from destacking import lss
    p = dict(lnA=3.9, q=5.0, s=-0.5, lnlam=-0.6, z_floor=0.275)
    L = lss.matrix(np.array([0.06, 0.2, 0.275, 0.5, 0.7]), R6, **p)
    assert np.all(np.linalg.eigvalsh(L) > 0)
    assert np.allclose(L[0], L[2]) and np.allclose(L[1], L[2])
    assert np.all(np.diagonal(L[3]) > np.diagonal(L[2])) and np.all(np.diagonal(L[4]) > np.diagonal(L[3]))
    n = 20000; d = lss.draw(np.full(n, 0.4), R6, p, np.random.default_rng(0)); L4 = lss.matrix([0.4], R6, **p)[0]
    sd = np.sqrt(np.diag(L4)); rho = L4 / np.outer(sd, sd)
    se = np.outer(sd, sd) * np.sqrt((1 + rho ** 2) / n)                   # standard error of a sample covariance element
    assert np.max(np.abs(np.cov(d.T) - L4) / se) < 4.0


# --------------------------------------------------------------------------------------------- slow: bias test
N_PROD = 15333        # full-sample size of the DES Y6 WaZP analysis (errors quoted in its units)
FREE = ["a", "b", "b_z", "sig_lnlam", "c0", "alpha_cm", "beta_cm", "gamma_cm", "sig_lnc", "f_mis", "sigma_off", "s_off",
        "c_ell", "c_corr", "m_shear", "dz_src"]
STEP = dict(a=0.002, b=0.006, b_z=0.02, sig_lnlam=0.004, c0=0.004, alpha_cm=0.006, beta_cm=0.02, gamma_cm=0.004,
            sig_lnc=0.01, f_mis=0.01, sigma_off=0.006, s_off=0.02, c_ell=0.3, c_corr=0.3, m_shear=0.004, dz_src=0.01)


def _score(job):
    """Per-cluster scores (central differences) at the truth for one mock."""
    seed, n, intr = job
    from destacking import latent_mock as LM
    mk = LM.draw_mock(TRUTH, n, seed, intr=intr)
    eng = E.Engine(mk["z"], mk["l"], mk["e"], mk["dm"], mk["R"], mk["d"], mk["C"], **FID, chunk=500, intr=intr, rdz=mk["rdz"])
    G = np.empty((n, len(FREE)))
    for i, k in enumerate(FREE):
        up = eng.loglike_per_cluster(dict(TRUTH, **{k: TRUTH[k] + STEP[k]}))
        dn = eng.loglike_per_cluster(dict(TRUTH, **{k: TRUTH[k] - STEP[k]}))
        G[:, i] = (up - dn) / (2 * STEP[k])
    return G


@pytest.mark.slow
def test_likelihood_unbiased_on_own_generative_model():
    """Peak shift implied by the score at the truth, b = F^-1 sum_c g_c (F = sum_c g_c g_c^T), in units of the full-sample
    (N_PROD) error, from N_TOT mock clusters (env LATENT_BIAS_NTOT, default 64,000; standard error sqrt(N_PROD/N_TOT)).
    Fails if any parameter is off by more than max(0.5, 4 standard errors) full-sample sigma."""
    import multiprocessing as mp
    sys.path.insert(0, REV)
    import intrinsic_wazp as I
    pytest.importorskip("pyccl")
    cg, rg = np.geomspace(1.0, 30.0, 40), np.geomspace(0.01, 3.0, 80)
    Crel, _ = I.crel_table(cg, rg, R6); zg = np.linspace(0.04, 0.72, 9); bz, blm, bh = I.bias_table(zg)
    intr = dict(lnc=np.log(cg), lnrs=np.log(rg), Crel=Crel, zgrid=zg, T=I.t_corr(zg, R6, 0.0), radii=R6, bias_z=bz, bias_logM=blm, bias=bh)
    ntot = int(os.environ.get("LATENT_BIAS_NTOT", "64000")); n = 2000; jobs = [(1000 + j, n, intr) for j in range(ntot // n)]
    with mp.get_context("fork").Pool(min(len(jobs), os.cpu_count())) as pool:
        G = np.concatenate(pool.map(_score, jobs))
    F = G.T @ G; g = G.sum(0)
    b = np.linalg.solve(F, g)                                  # shift of the ML estimate from the truth (parameter units)
    sig_prod = np.sqrt(np.diag(np.linalg.inv(F)) * len(G) / N_PROD)
    z = b / sig_prod; se = np.sqrt(N_PROD / len(G))
    report = "  ".join(f"{k} {v:+.2f}" for k, v in zip(FREE, z))
    print(f"\nbias in full-sample sigma (N_PROD={N_PROD}; standard error {se:.2f}; {len(G)} mock clusters):\n  {report}")
    assert np.all(np.abs(z) < max(0.5, 4 * se)), report
