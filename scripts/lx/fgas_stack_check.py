"""Stack check of the gas fractions (2026-12-05): f_gas from the stacked lensing alone, without the L_X-M relation.

For each Y6 p95 stack (3 redshift x 3 L_X/E bins, ~54 clusters), the single-halo fit of the stacked profile (fit_escale
fit_one_stack: NFW with the Diemer & Joyce concentration and miscentring, at the stack's mean redshift) gives a mass
M200c,s.  The stack gas fraction is
    f_s = sum_c M_gas,c(< r500,X,c) / sum_c M_tot(< r500,X,c | M200c,s, z_c),
over the members with usable gas masses, each inside its own catalogue aperture.  It is compared with the same ratio from the
fiducial joint fit, with each member's total mass averaged over its mass posterior (fgas_lensing.py output).
The single-halo mass of a stack is an effective mass of the averaged profile, not the mean mass, so the check is approximate.
usage: python fgas_stack_check.py FGAS_DIR
"""
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_escale_sel as F
from destacking import lx

FD = sys.argv[1]
fg = np.load(f"{FD}/fgas_p95.npz", allow_pickle=True)
SD = f"{F.M}/subset_p95"
fits = json.load(open(f"{SD}/stack_fits.json")); st = pickle.load(open(f"{SD}/stacks.pkl", "rb"))["stacks"]
row = {int(i): k for k, i in enumerate(fg["ids"])}
good, P, lMt, mg, r500, z = fg["good"], fg["P"], fg["logMtot_r500"], fg["mg_r500"], fg["r500_kpc"], fg["z"]
mu = lambda x: np.log1p(x) - x / (1 + x)


def mtot(lm, zz, rkpc):
    c = lx.diemer19_c200c(np.full(len(zz), lm), zz); rc = F.xc_cosmo().critical_density(zz).to_value("Msun/Mpc3")
    r200 = (3 * 10 ** lm / (4 * np.pi * 200 * rc)) ** (1 / 3)
    return 10 ** lm * mu(rkpc / 1e3 * c / r200) / mu(c)


out = {}
print(f"{'stack':8s} {'n':>3s} {'z':>5s} {'logLx/E':>7s} {'logM_stack':>17s} {'f_gas (stack)':>20s} {'f_gas (joint)':>14s}")
for nm in sorted(st):
    m = np.array([row[int(i)] for i in st[nm]["ids"] if int(i) in row]); m = m[good[m]]
    zz, rr, G = z[m], r500[m], mg[m].sum()
    fs = [G / mtot(lm, zz, rr).sum() for lm in fits[nm]["logM"]]           # logM 16, 50, 84 -> f 84, 50, 16
    Mj = np.sum(P[m] * np.where(np.isfinite(lMt[m]), 10 ** lMt[m], 0), axis=1).sum()
    out[nm] = dict(n=int(len(m)), z=float(st[nm]["z_mean"]), logLxE=float(st[nm]["logLxE_mean"]), logM_stack=fits[nm]["logM"],
                   fgas_stack=[float(fs[2]), float(fs[1]), float(fs[0])], fgas_joint=float(G / Mj))
    print(f"{nm:8s} {len(m):3d} {st[nm]['z_mean']:5.3f} {st[nm]['logLxE_mean']:7.2f} {fits[nm]['logM'][1]:6.2f} "
          f"+{fits[nm]['logM'][2] - fits[nm]['logM'][1]:.2f}/-{fits[nm]['logM'][1] - fits[nm]['logM'][0]:.2f}"
          f"   {fs[1]:.3f} +{fs[0] - fs[1]:.3f}/-{fs[1] - fs[2]:.3f}   {G / Mj:.3f}")
json.dump(out, open(f"{FD}/fgas_stack_check.json", "w"), indent=1)
print("wrote", f"{FD}/fgas_stack_check.json")
