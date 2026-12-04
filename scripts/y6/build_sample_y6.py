"""eSCALE cluster sample for the DES Y6 analysis (2026-12-04): nothing from Y3.

Input: gas_mass_uniqueIDs_AME_r200_Rc_corrected.fits (the catalogue to use).  Cuts, in order:
  * one row per S-PLUS group (ClusterID): the row with the smallest eLx/Lx (duplicates are mostly the same X-ray source
    detected in two overlapping eRASS1 tiles; 37 pairs are different X-ray sources on one group, only one kept);
  * 0.08 < z_splus < 0.25;
  * X-ray peak inside the DES Y6 joint mask and >= 80% of a 3 Mpc disc inside it (y6_footprint.py: nside-512
    occupancy of the joint mask, i.e. inside the survey edges, the same cut as the random points and the eSCALE randoms pool);
  * not in the eRASS1 tiles 071150, 042144, 038132 (~1 deg optical-X-ray offsets for nearly every match);
  * S-PLUS-X-ray offset <= 2 Mpc.
Output: escale_y6_sample.fits (columns as escale_des_sample.fits + COVER_Y6).  Cosmology flat LCDM 70/0.3.
usage: python build_sample_y6.py [OUT]
"""
import os
import sys

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from y6_footprint import footprint_cut

D = "/scratch/andrezvitorelli/data/lx_splus_erosita_des"
CAT = f"{D}/gas_mass_uniqueIDs_AME_r200_Rc_corrected.fits"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{D}/escale_y6_sample.fits"
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)
BAD_TILES = (71150, 42144, 38132)

cat = Table.read(CAT)
o = np.lexsort((np.asarray(cat["eLx"] / cat["Lx"]), np.asarray(cat["ClusterID"])))
_, first = np.unique(np.asarray(cat["ClusterID"])[o], return_index=True)
cl = cat[o[first]]
log = [f"rows {len(cat)} -> unique S-PLUS clusters {len(cl)}"]
z = np.asarray(cl["z_splus"], float)
keep = (z > 0.08) & (z < 0.25); log.append(f"  after 0.08 < z < 0.25: {keep.sum()}")
ra, dec = np.asarray(cl["RA_peak"], float), np.asarray(cl["DEC_peak"], float)
DA = COSMO.angular_diameter_distance(np.clip(z, 1e-3, None)).to_value(u.Mpc)
infoot, cover = np.zeros(len(cl), bool), np.zeros(len(cl))
k = np.flatnonzero(keep); infoot[k], cover[k] = footprint_cut(ra[k], dec[k], DA[k])
keep &= infoot; log.append(f"  after X-ray peak in Y6 joint mask, >= 80% of 3 Mpc disc: {keep.sum()}")
keep &= ~np.isin(np.asarray(cl["CID6722"]) // 1000, BAD_TILES); log.append(f"  after bad tiles: {keep.sum()}")
off = np.radians(SkyCoord(cl["RA"], cl["DEC"], unit="deg").separation(SkyCoord(ra, dec, unit="deg")).deg) * DA
keep &= off <= 2.0; log.append(f"  after S-PLUS-X-ray offset <= 2 Mpc: {keep.sum()}")
s = cl[keep]; zs = z[keep]; Ez = COSMO.efunc(zs)
out = Table()
out["ID"] = np.asarray(s["ClusterID"], np.int64); out["CID"] = np.asarray(s["CID6722"], np.int64)
out["RA"], out["DEC"] = ra[keep], dec[keep]; out["RA_OPT"], out["DEC_OPT"] = np.asarray(s["RA"], float), np.asarray(s["DEC"], float)
out["Z"] = zs; out["EZ"] = Ez; out["LX"] = np.asarray(s["Lx"], float); out["LX_ERR"] = np.asarray(s["eLx"], float); out["LX_EZ"] = out["LX"] / Ez
out["M200C_CAT"] = np.asarray(s["M200c"], float); out["OFFSET_MPC"] = off[keep]; out["LAMBDA_AME"] = np.asarray(s["R_ame_20"], float)
for c in ("p80", "p90", "p95"):
    out[c.upper()] = ~np.asarray(s[c].mask) if hasattr(s[c], "mask") else np.ones(len(s), bool)
out["COVER_Y6"] = cover[keep]
out.meta["COSMO"] = "FlatLambdaCDM H0=70 Om0=0.3"; out.meta["CENTRE"] = "X-ray peak"; out.meta["FOOTMASK"] = "DES Y6 joint mask (2024-06-04)"
out.write(OUT, overwrite=True)
log.append(f"wrote {len(out)} clusters to {OUT}; p95 {int(out['P95'].sum())}, p90 {int(out['P90'].sum())}, p80 {int(out['P80'].sum())}")
print("\n".join(log))
open(OUT.replace(".fits", ".log"), "w").write("\n".join(log) + "\n")
