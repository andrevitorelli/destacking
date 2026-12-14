"""Marginal posteriors of the nautilus run (realisation 4, gamma_cm = 0) against the ML+Hessian Gaussian of the same sim.
usage: python plot_naut_vs_ml.py NAUT_STEM FIT_JSON OUT_PNG"""
import json, sys
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
stem, fitf, out = sys.argv[1:4]
a = json.load(open(stem + '.json')); b = json.load(open(fitf)); d = np.load(stem + '.npz')
w = np.exp(d['log_w'] - d['log_w'].max()); w /= w.sum(); names = list(d['names'])
fig, ax = plt.subplots(3, 6, figsize=(18, 8.4), layout='constrained')
for k, axx in zip(a['free'], ax.ravel()):
    x = d['points'][:, names.index(k)]; ml, sh, t = b['best'][k], b['err'][k], a['truth'][k]
    q = a['quantiles_16_50_84'][k]
    lo, hi = min(q[0], ml - sh) - 2.5 * sh, max(q[2], ml + sh) + 2.5 * sh
    axx.hist(x, bins=np.linspace(lo, hi, 45), weights=w, density=True, color='#4C72B0', alpha=0.55, label='nautilus')
    g = np.linspace(lo, hi, 300)
    axx.plot(g, np.exp(-0.5 * ((g - ml) / sh) ** 2) / (sh * np.sqrt(2 * np.pi)), color='#DD8452', lw=2, label='ML + Hessian')
    axx.axvline(t, color='k', ls='--', lw=1.2, label='truth')
    axx.set_title(f'{k}: Δ(med−ML) = {(q[1] - ml) / sh:+.2f}σ, σ ratio {(q[2] - q[0]) / 2 / sh:.2f}', fontsize=9)
    axx.set_yticks([])
ax[0, 0].legend(fontsize=8)
fig.suptitle(f"Realisation 4 (γ_cm = 0, N = {a['N']}): nautilus ({a['n_like']} calls, N_eff {a['n_eff']:.0f}) vs ML + Hessian; "
             f"log Z {a['log_z']:.2f} vs Laplace {b['lnZ_laplace']:.2f}", fontsize=11)
fig.savefig(out, dpi=110)
