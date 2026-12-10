"""Mock data drawn from the generative model of destacking.latent (paper 1.1 revision), for bias tests of the likelihood.

The draw follows the model forward, independently of the likelihood's conditioning on the observables:
  z_c uniform in [zmin, zmax];  log M from the halo mass function at z_c (the engine's own table) over [12.5, 15.8];
  true log10 richness l = a + b (log M - 14.3) + b_z log10[(1+z)/1.35] + N(0, sig_lnlam / ln 10);
  measured l_hat = l + N(0, e(l)^2), e(l) = 0.81 / sqrt(10^l) / ln 10 (counting error at the TRUE richness), kept if
  l_hat > log10(lam_min);  catalogue error e_c = e(l_hat) (what a catalogue reports);
  magnitude gap dm ~ U(0.1, 2.5) (independent of mass: rho_dm = 0; no S/N selection: rho_snr = 0);
  log10 c = c0 + alpha_cm (log M - 14.3) + beta_cm log10[(1+z)/1.35] + gamma_cm dm + N(0, sig_lnc / ln 10);
  miscentred with probability f_mis, R_off ~ Rayleigh(sigma_off (lam_hat / 40)^s_off);
  data = (1 + m_shear)(1 + r_cb dz_src) mu(M, c, R_off) + N(0, C_c),  mu = the engine's (bin-averaged) one-halo + two-halo
  profile, C_c = shape noise (per-cluster scale) + L(z) [+ the intrinsic terms at the true (M, c) if tables are given].
"""
import numpy as np

from destacking import latent as E

LN10 = np.log(10.0)


def lss_matrix(z, R, lnA=4.532, q=0.802, s=-0.649, lnlam=-0.761):
    """Smooth LSS covariance L(z) (N, B, B), the form of paper_1_1/revision/lss_cov_wazp.py (defaults: placeholder values)."""
    s2 = np.exp(lnA) * ((1 + np.asarray(z))[:, None] / 1.18) ** q * (np.asarray(R)[None, :] / 1.5) ** s
    sd = np.sqrt(s2); rho = np.exp(-np.abs(np.log(R)[:, None] - np.log(R)[None, :]) / np.exp(lnlam))
    return sd[:, :, None] * sd[:, None, :] * rho[None]


def draw_mock(theta, N, seed, R=None, binavg=4, intr=None, zrange=(0.1, 0.65), lam_min=25.0,
              shape_var=(40000.0, 16000.0, 6000.0, 2400.0, 800.0, 280.0), rdz=True):
    """N clusters (after the richness cut) at parameters theta (dict).  Returns dict(z, l, e, dm, d, C, rdz, truth arrays)."""
    rng = np.random.default_rng(seed)
    R = np.logspace(-0.6, 0.6, 6) if R is None else np.asarray(R, float); B = len(R)
    out = {k: [] for k in ("z", "m", "l", "lh", "e")}
    probe = E.Engine(np.array([zrange[0], zrange[1]]), np.full(2, 1.5), np.full(2, 0.05), np.zeros(2), R,
                     np.zeros((2, B)), np.tile(np.eye(B), (2, 1, 1)), K=4, binavg=binavg)       # HMF and profile tables only
    mg = np.linspace(12.5, 15.8, 661)
    n = 0
    while n < N:
        z = rng.uniform(*zrange, 4 * N)
        lnn = probe.lnn(np.broadcast_to(z[:, None], (len(z), len(mg))), np.broadcast_to(mg, (len(z), len(mg))))
        cdf = np.cumsum(np.exp(lnn - lnn.max(1, keepdims=True)), 1); cdf /= cdf[:, -1:]
        m = np.array([np.interp(u, c, mg) for u, c in zip(rng.uniform(size=len(z)), cdf)])
        l = (theta["a"] + theta["b"] * (m - E.MP) + theta["b_z"] * np.log10((1 + z) / (1 + E.ZP))
             + rng.normal(0, theta["sig_lnlam"] / LN10, len(z)))
        et = 0.81 / np.sqrt(10 ** l) / LN10
        lh = l + rng.normal(0, 1, len(z)) * et
        k = lh > np.log10(lam_min)
        for key, v in (("z", z), ("m", m), ("l", l), ("lh", lh), ("e", 0.81 / np.sqrt(10 ** lh) / LN10)):
            out[key].append(v[k])
        n += int(k.sum())
    T = {k: np.concatenate(v)[:N] for k, v in out.items()}
    z, m, lh = T["z"], T["m"], T["lh"]
    dm = rng.uniform(0.1, 2.5, N)
    dlc = rng.normal(0, theta["sig_lnc"] / LN10, N)
    mis = rng.uniform(size=N) < theta["f_mis"]
    sig = theta["sigma_off"] * 10 ** (theta.get("s_off", 0.0) * (lh - E.LP_OFF))
    roff = sig * np.sqrt(-2 * np.log1p(-rng.uniform(size=N)))
    # mean profile: the engine's own model at the true (M, c, R_off), cluster by cluster (c0 carries the scatter)
    eng = E.Engine(z, lh, T["e"], dm, R, np.zeros((N, B)), np.tile(np.eye(B), (N, 1, 1)), K=4, binavg=binavg,
                   intr=intr)
    p = dict(theta); p["c0"] = theta["c0"] + dlc[:, None]
    mu, _ = eng.profiles(p, m[:, None], slice(0, N), np.maximum(roff, 1e-4)[:, None])
    mu = np.where(mis[:, None], mu[:, 0, 1, :], mu[:, 0, 0, :]).astype(float)
    r = rng.uniform(0.6, 1.2, (N, B)) if rdz else None
    if r is not None:
        mu = mu * (1 + theta.get("m_shear", 0.0)) * (1 + r * theta.get("dz_src", 0.0))
    # covariance: shape noise (per-cluster source-count factor) + L(z) [+ intrinsic at the truth]
    fac = np.exp(rng.normal(0, 0.4, N))
    C = np.zeros((N, B, B)); C[:, np.arange(B), np.arange(B)] = fac[:, None] * np.asarray(shape_var)[None, :]
    C = C + lss_matrix(z, R)
    Ctrue = C.copy()
    if intr is not None:
        lnc, lnrs, cen = eng._aux
        cr = eng.crel(lnc, lnrs).reshape(N, B, B).astype(float)
        cen = cen[:, 0].astype(float)
        Ctrue = Ctrue + theta["c_ell"] * cr * cen[:, :, None] * cen[:, None, :] + theta["c_corr"] * eng.bh(z, m)[:, None, None] * eng.Tc
    Lc = np.linalg.cholesky(Ctrue)
    d = mu + np.einsum("nab,nb->na", Lc, rng.normal(size=(N, B)))
    return dict(z=z, l=lh, e=T["e"], dm=dm, d=d, C=C, rdz=r, R=R, logM=m, l_true=T["l"], dlc=dlc, mis=mis, roff=roff)
