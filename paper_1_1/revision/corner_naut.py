"""Corner plot of the nautilus posterior of one simulated realisation, with the ML + Hessian Gaussian overlaid and the truth.
usage: python corner_naut.py NAUT_STEM FIT_JSON OUT_PNG"""
import json, sys
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import corner
from scipy import stats
stem, fitf, out = sys.argv[1:4]
a = json.load(open(stem + '.json')); b = json.load(open(fitf)); d = np.load(stem + '.npz')
names = list(d['names']); w = np.exp(d['log_w'] - d['log_w'].max()); w /= w.sum()
free = a['free']; X = d['points'][:, [names.index(k) for k in free]]
sc = np.array(b['scales']); Cml = np.array(b['cov_scaled']) * np.outer(sc, sc)
assert np.allclose(np.sqrt(np.diag(Cml)), [b['err'][k] for k in free], rtol=1e-3), 'ML covariance order/scale mismatch'
Y = np.random.default_rng(1).multivariate_normal([b['best'][k] for k in free], Cml, 200000)
lab = [k.replace('_', r'\_') for k in free]
def wq(x, q):
    """Weighted quantile q of the samples x with the posterior weights w (module global)."""
    o = np.argsort(x); c = np.cumsum(w[o]); return np.interp(q, c, x[o])
rng = []
for i, k in enumerate(free):                          # weighted nautilus 0.1-99.9% joined with ML +-3.5 sigma, inside the prior
    lo = min(wq(X[:, i], 0.001), Y[:, i].mean() - 3.5 * Y[:, i].std()); hi = max(wq(X[:, i], 0.999), Y[:, i].mean() + 3.5 * Y[:, i].std())
    pb = a['priors'][k]; lo_p, hi_p = (pb[1], pb[2]) if pb[0] == 'flat' else (pb[3], pb[4])
    rng.append((max(lo, lo_p), min(hi, hi_p)))
truth = [a['truth'].get(k) if k not in ('c_ell',) else None for k in free]
kw = dict(labels=lab, range=rng, bins=30, smooth=1.0, levels=(0.393, 0.865), plot_datapoints=False, plot_density=False,
          label_kwargs=dict(fontsize=11), hist_kwargs=dict(density=True))
fig = corner.corner(X, weights=w, color='#4C72B0', fill_contours=True, **kw)
corner.corner(Y, fig=fig, color='#DD8452', fill_contours=False, contour_kwargs=dict(linewidths=1.2), **kw)
corner.overplot_lines(fig, truth, color='k', ls='--', lw=1)
# prior on the diagonal (same density normalisation as the posterior histograms) and the gain in width
K = len(free); axes = np.array(fig.axes).reshape(K, K)
for i, k in enumerate(free):
    pb = a['priors'][k]
    if pb[0] == 'flat':
        dist = stats.uniform(pb[1], pb[2] - pb[1])
    else:
        mu, sd, lo, hi = pb[1:5]; dist = stats.truncnorm((lo - mu) / sd, (hi - mu) / sd, loc=mu, scale=sd)
    g = np.linspace(*rng[i], 400); ax = axes[i, i]
    ax.plot(g, dist.pdf(g), color='#55A868', lw=2)
    mpost = np.sum(w * X[:, i]); spost = np.sqrt(np.sum(w * (X[:, i] - mpost) ** 2))
    ax.set_title(f'prior/post. width {dist.std() / spost:.0f}' if dist.std() / spost >= 10 else f'prior/post. width {dist.std() / spost:.1f}',
                 fontsize=12, color='#2E7D32' if dist.std() / spost > 2 else 'crimson')
fig.legend(handles=[matplotlib.patches.Patch(color='#4C72B0', alpha=0.6, label='nautilus (1σ, 2σ)'),
                    matplotlib.lines.Line2D([], [], color='#DD8452', label='ML + Hessian Gaussian'),
                    matplotlib.lines.Line2D([], [], color='k', ls='--', label='truth (none for c_ell)'),
                    matplotlib.lines.Line2D([], [], color='#55A868', lw=2, label='prior (diagonal); titles: prior sd / posterior sd')],
           loc='upper right', fontsize=20, bbox_to_anchor=(0.95, 0.95))
fig.suptitle(f"Realisation 4 (γ_cm = 0, N = {a['N']}): nautilus posterior vs ML + Hessian", fontsize=24, y=1.0)
fig.savefig(out, dpi=60, bbox_inches='tight')
