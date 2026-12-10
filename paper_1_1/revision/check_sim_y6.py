"""Noiseless check of sim_y6.py's injection + measurement against the likelihood's own model (destacking/latent.py).

For each measured cluster: model Delta Sigma at the bin centres for its true (M, c, R_off) (centred NFW or the offset
table) + two-halo, exactly as destacking.latent computes it; ratio measured / model per bin.  Spherical, centred clusters
must give ~1 up to the bin-centre vs weighted-bin-average difference; triaxial clusters scatter about ~1.
usage: python check_sim_y6.py SIM_NPZ [SIM_NPZ ...]
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from destacking import latent as E

for f in sys.argv[1:]:
    x = np.load(f); R = x["R"]; z = x["z"]; m = x["logM"]; c = 10 ** x["lc"]; roff = x["roff"]; mis = x["mis"]
    rho = E.COSMO.critical_density(z).to_value("Msun/Mpc3")
    M = 10 ** m; r200 = (3 * M / (4 * np.pi * 200 * rho)) ** (1 / 3); rs = r200 / c
    amp = M / (4 * np.pi * rs ** 2 * (np.log1p(c) - c / (1 + c))) / 1e12
    cen = E.nfw_centred(R[None, :] / rs[:, None]) * amp[:, None]
    lx_, ly, F = E.op.table(); f64 = E.Bilinear(lx_, ly, F, np.float64)
    off = f64(np.log(R[None, :] / rs[:, None]), np.log(np.maximum(roff, 1e-6) / rs)[:, None]) * amp[:, None]
    two = x["bias"][:, None] * (E.xm.Delta_Sigma_l(z, R) / 1e12).reshape(len(z), len(R))
    mod = np.where(mis[:, None], off, cen) + two
    # area-weighted average over each bin of the CENTRED model (what a uniform source density measures), vs bin centre
    h = np.log10(R[1] / R[0]) / 2; sub = 10 ** (np.log10(R)[:, None] + np.linspace(-h, h, 41)[None, :])      # (B, 41)
    xx = sub[None] / rs[:, None, None]; cs = E.nfw_centred(xx.ravel()).reshape(xx.shape) * amp[:, None, None]
    two_s = x["bias"][:, None, None] * (E.xm.Delta_Sigma_l(z, sub.ravel()) / 1e12).reshape(len(z), *sub.shape)
    avg = np.trapz((cs + two_s) * sub ** 2, np.log(sub)[None], axis=2) / np.trapz(sub ** 2, np.log(sub), axis=1)[None]
    rb = x["d"] / avg
    q = np.nanpercentile(rb[~mis], [16, 50, 84], axis=0)
    print("  centred, vs BIN-AVERAGED model: " + "  ".join(f"{q[1, b]:.3f} [{q[0, b]:.2f}-{q[2, b]:.2f}]" for b in range(len(R))))
    print("  bin-centre / bin-average model (centred):", np.round(np.median(((cen + two) / avg)[~mis], 0), 3))
    r = x["d"] / mod
    print(f"\n{os.path.basename(f)}: N={len(z)}; two-halo share of the model, outer bin, median {np.median(two[:, -1] / mod[:, -1]):.2f}")
    for name, k in (("centred", ~mis), ("miscentred", mis)):
        q = np.nanpercentile(r[k], [16, 50, 84], axis=0)
        print(f"  {name:10s} (n={k.sum()}) measured/model per bin, median [16-84]: " +
              "  ".join(f"{q[1, b]:.3f} [{q[0, b]:.2f}-{q[2, b]:.2f}]" for b in range(len(R))))
    print("  mean over centred clusters:", np.round(np.nanmean(r[~mis], 0), 3))
