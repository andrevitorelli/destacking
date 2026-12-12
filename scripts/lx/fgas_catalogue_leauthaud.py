"""The eSCALE catalogue's own gas fraction with its actual masses (2026-12-11, after the team's answers).

The catalogue M200c is the Leauthaud et al. (2010) L_X-M200 relation (combined fit, log A = 0.03, alpha = 0.64; checked:
reproduces the catalogue normalisation once converted from h = 0.72 to Planck18).  The review reply (item 17) divided the
gas masses by the M500 implied by the catalogue r500 = r200/1.7, which is ~10% smaller than the NFW r500 of that M200c.
Here the gas mass inside r500,X is divided by the total mass inside the same radius of an NFW halo of the catalogue
M200c (Diemer & Joyce concentration), everything in the catalogue's Planck18 cosmology, and compared with ours.
usage: python fgas_catalogue_leauthaud.py FGAS_DIR
"""
import json
import os
import sys

import numpy as np
from astropy.cosmology import Planck18
from astropy.table import Table

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_escale_sel as F  # noqa: E402
from destacking import lx  # noqa: E402

FD = sys.argv[1]
A = np.load(f"{FD}/fgas_p95.npz", allow_pickle=True); good = A["good"]; z = A["z"]; ids = A["ids"]
sample = Table.read(F.SAMPLE); srow = {int(i): k for k, i in enumerate(sample["ID"])}
lmcat = np.log10(np.array([float(sample["M200C_CAT"][srow[int(i)]]) for i in ids]))
mu = lambda x: np.log1p(x) - x / (1 + x)
c = lx.diemer19_c200c(lmcat, z)
r200 = (3 * 10 ** lmcat / (4 * np.pi * 200 * Planck18.critical_density(z).to_value("Msun/Mpc3"))) ** (1 / 3) * 1e3   # kpc
r5X = A["r500_kpc"]
Mt_cat = 10 ** lmcat * mu(c * r5X / r200) / mu(c)
f_cat = A["mg_r500"] / Mt_cat
P = A["P"]; Mt_ours = np.sum(P * np.where(np.isfinite(A["logMtot_r500"]), 10 ** A["logMtot_r500"], 0), axis=1)   # posterior mean
f_ours = A["mg_r500"] / Mt_ours
sub = good & (A["logM_sd"] < 0.2)
from scipy.optimize import brentq
x5 = np.array([brentq(lambda x: 2.5 * x ** 3 - mu(x * cc) / mu(cc), 0.2, 1.0) for cc in c])     # NFW r500 / r200
d = np.log10(Mt_ours) - np.log10(Mt_cat)
out = dict(n=int(good.sum()), n_subset=int(sub.sum()),
           f_cat_leauthaud_median=float(np.median(f_cat[good])), f_cat_16_84=np.percentile(f_cat[good], [16, 84]).tolist(),
           f_cat_leauthaud_subset=float(np.median(f_cat[sub])), f_ours_median=float(np.median(f_ours[good])), f_ours_subset=float(np.median(f_ours[sub])),
           ours_minus_cat_Mtot_r500X=float(np.median(d[good])), ours_minus_cat_Mtot_r500X_subset=float(np.median(d[sub])),
           ours_minus_M200C_CAT=float(np.median((A["logM_mean"] - lmcat)[good])), ours_minus_M200C_CAT_subset=float(np.median((A["logM_mean"] - lmcat)[sub])),
           r500X_over_nfw_r500=float(np.median((r5X / (x5 * r200))[good])))
json.dump(out, open(f"{FD}/fgas_catalogue_leauthaud.json", "w"), indent=1)
print(json.dumps(out, indent=1))
