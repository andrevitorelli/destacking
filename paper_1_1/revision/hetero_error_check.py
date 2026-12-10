"""Does a richness error that depends on the TRUE richness explain the population offset? (2026-12-09)

Generator: l_hat = l + N(0, e(l)), e(l) = 0.81 / sqrt(10^l) / ln10 (error at the true richness).
Likelihood: l_hat | m ~ N(mu(m), s_c^2) with e evaluated at l_hat (homoscedastic).
Here: P_het(l_hat | m) = int N(l; mu(m), sig_int^2) N(l_hat; l, e(l)^2) dl on a grid, times the HMF and the same SNR factor
(u from the engine's homoscedastic pi_c, as in generator and likelihood), and the mean offset m_true - <m>_het.
usage: python hetero_error_check.py SIM_NPZ
"""
import json, os, sys
import numpy as np
from scipy.special import log_ndtr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from destacking import latent as E

x = np.load(sys.argv[1]); p = json.loads(str(x["truth"]))
sm = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wazp_snr_model.json"))); q = np.array(sm["params"])
eng = E.Engine(x["z"], x["l"], x["e"], x["dm"], x["R"], x["d"], x["C"], mass_quad="gh", K=8)
N = len(x["z"]); mg = np.linspace(12.6, 15.9, 661); lg = np.linspace(0.3, 3.2, 581); dl = lg[1] - lg[0]
si = p["sig_lnlam"] / np.log(10); res = {"hom": [], "het": [], "approx": []}
for i0 in range(0, N, 300):
    sl = slice(i0, min(i0 + 300, N)); n = sl.stop - sl.start
    z = x["z"][sl]; lh = x["l"][sl]; ec = x["e"][sl]; lzz = np.log10((1 + z) / 1.35)
    lnn = eng.lnn(np.broadcast_to(z[:, None], (n, len(mg))), np.broadcast_to(mg, (n, len(mg))))
    mu = p["a"] + p["b"] * (mg[None] - 14.3) + p["b_z"] * lzz[:, None]                       # (n, M)
    # homoscedastic (likelihood) and the u it defines
    sc = np.sqrt(si ** 2 + ec ** 2)[:, None]
    lw_h = lnn - 0.5 * ((lh[:, None] - mu) / sc) ** 2
    w = np.exp(lw_h - lw_h.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    mb = (w * mg).sum(1); sb = np.sqrt((w * mg ** 2).sum(1) - mb ** 2); u = (mg[None] - mb[:, None]) / sb[:, None]
    xs = lh - sm["log10_lam_pivot"]; ts = z - sm["z_pivot"]
    smu = (q[0] + q[1] * xs + q[2] * ts + q[3] * ts ** 2 + q[4] * xs * ts)[:, None]; ssd = np.exp(q[5] + q[6] * xs + q[7] * ts)[:, None]
    r = p["rho_snr"]; lsel = log_ndtr((smu + ssd * r * u - sm["log10_snr_min"]) / (ssd * np.sqrt(1 - r ** 2)))
    # heteroscedastic: integrate over true l
    el = 0.81 / np.sqrt(10 ** lg) / np.log(10)                                                  # (L,)
    A = np.exp(-0.5 * ((lg[None, None, :] - mu[..., None]) / si) ** 2) / si                     # (n, M, L)
    Bm = np.exp(-0.5 * ((lh[:, None] - lg[None, :]) / el[None, :]) ** 2) / el[None, :]        # (n, L)
    Ph = np.einsum("nml,nl->nm", A, Bm) * dl
    em = 0.81 / np.sqrt(10 ** mu) / np.log(10); sa = np.sqrt(si ** 2 + em ** 2)                   # error at mu(m)
    lw_a = lnn - 0.5 * ((lh[:, None] - mu) / sa) ** 2 - np.log(sa)
    for key, lw in (("hom", lw_h + lsel), ("het", lnn + np.log(np.maximum(Ph, 1e-300)) + lsel), ("approx", lw_a + lsel)):
        ww = np.exp(lw - lw.max(1, keepdims=True)); ww /= ww.sum(1, keepdims=True)
        res[key].append(x["logM"][sl] - (ww * mg).sum(1))
for key in res:
    d = np.concatenate(res[key]); lam = 10 ** x["l"]
    print(f"{key}: mean(m_true - <m>) {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f} dex; by lambda_hat " +
          " ".join(f"[{lo}-{hi:g}] {d[(lam >= lo) & (lam < hi)].mean():+.4f}" for lo, hi in [(25, 30), (30, 40), (40, 60), (60, 1e4)]))
