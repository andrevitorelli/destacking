"""Referee point 7a (paper 1.1, 2026-12-08): Delta Sigma of individual miscentred clusters vs the Rayleigh-averaged profile.

A halo of M200c = 10^14.2 Msun at z = 0.35 (Diemer & Joyce 2019 concentration; a typical WaZP lambda > 25 cluster),
sigma_off = 0.39 Mpc (paper 1.1 real-data joint fit).  Individual profiles: exact NFW Delta Sigma about a point offset by
R_off (offset_profiles.py); averaged: the same profiles weighted by the Rayleigh(sigma_off) probabilities of the offset cells.
The paper's fit range (6 bins, 0.25-3.98 Mpc) is shaded.
usage: python plot_offset_vs_averaged.py [OUT_DIR]
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.cosmology import FlatLambdaCDM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offset_profiles as op
from destacking import lx

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/github/destacking/reports/figs/2026-12-08")
os.makedirs(OUT, exist_ok=True)
lx.set_cosmology()
LOGM, Z, SOFF = 14.2, 0.35, 0.39
R = np.geomspace(0.03, 10.0, 160)
c = float(lx.diemer19_c200c(np.array([LOGM]), np.array([Z]))[0])
rc = FlatLambdaCDM(H0=70, Om0=0.3).critical_density(Z).to_value("Msun/Mpc3")
args = (np.array([10 ** LOGM]), np.array([c]), np.array([rc]), R)
cen = op.offset_tables(*args, offs=[1e-4])[0, 0].astype(float)
grid = op.offset_tables(*args)[:, 0].astype(float)                     # (O, R) on the 48-node offset grid
avg = op.rayleigh_weights(SOFF) @ grid
# individual offsets: Rayleigh quantiles 10, 25, 50, 75, 90 %
q = np.array([0.10, 0.25, 0.50, 0.75, 0.90]); roff = SOFF * np.sqrt(-2 * np.log(1 - q))
ind = op.offset_tables(*args, offs=roff)[:, 0].astype(float)
# spread of individual profiles: 16-84 % at each R over 4000 Rayleigh draws
rng = np.random.default_rng(1); draws = SOFF * np.sqrt(-2 * np.log(rng.random(4000)))
cells = np.clip(np.searchsorted(op._E, draws) - 1, 0, len(op.OFFS) - 1)
lo, hi = np.percentile(grid[cells], [16, 84], axis=0)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(q)))
for a in ax:
    a.axvspan(0.25, 3.98, color="0.93", zorder=0)
    a.axvline(SOFF, color="0.6", ls=":", lw=1)
ax[0].fill_between(R, np.clip(lo, 1e-2, None), hi, color="C1", alpha=0.2, lw=0, label="individual, 16–84%")
for i in range(len(q)):
    y = np.where(ind[i] > 0, ind[i], np.nan)
    ax[0].plot(R, y, color=cols[i], lw=1.2, label=fr"$R_{{\rm off}}={roff[i]:.2f}$ Mpc ({int(100 * q[i])}%)")
ax[0].plot(R, cen, "k-", lw=2, label="centred")
ax[0].plot(R, avg, "C3--", lw=2.2, label=r"Rayleigh average")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_ylim(1, 400)
ax[0].set_xlabel("R [Mpc]"); ax[0].set_ylabel(r"$\Delta\Sigma$ [M$_\odot$ pc$^{-2}$]")
ax[0].legend(fontsize=7.5, frameon=False, loc="lower left")
for i in range(len(q)):
    ax[1].plot(R, (ind[i] - avg) / cen, color=cols[i], lw=1.2)
ax[1].fill_between(R, (lo - avg) / cen, (hi - avg) / cen, color="C1", alpha=0.2, lw=0)
ax[1].plot(R, (cen - avg) / cen, "k-", lw=2); ax[1].axhline(0, color="C3", ls="--", lw=1.5)
ax[1].set_xscale("log"); ax[1].set_ylim(-0.6, 1.05)
ax[1].set_xlabel("R [Mpc]"); ax[1].set_ylabel(r"$(\Delta\Sigma - \Delta\Sigma_{\rm average})\,/\,\Delta\Sigma_{\rm centred}$")
fig.suptitle(fr"Miscentred NFW, $M_{{200c}}=10^{{{LOGM}}}\,M_\odot$, $z={Z}$, $c={c:.1f}$, $\sigma_{{\rm off}}={SOFF}$ Mpc "
             "(shaded: paper fit range; dotted: $\\sigma_{\\rm off}$)", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f"{OUT}/offset_vs_averaged.png", dpi=150)
j = [np.argmin(abs(R - r)) for r in (0.1, 0.25, 0.4, 1.0, 2.0)]
print("R:", R[j].round(2)); print("avg/centred:", (avg / cen)[j].round(3))
for i in range(len(q)): print(f"R_off {roff[i]:.2f}: (ind-avg)/cen", ((ind[i] - avg) / cen)[j].round(3))
print("16-84 band (x-avg)/cen:", ((lo - avg) / cen)[j].round(3), ((hi - avg) / cen)[j].round(3))
print("mean of individual draws / avg (check):", (grid[cells].mean(0) / avg)[j].round(3))
