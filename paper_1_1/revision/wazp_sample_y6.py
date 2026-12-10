"""WaZP sample of the paper 1.1 revision (the simulator's selection, sim_y6.real_sample: lambda > 25, z < 0.7, Delta m > 0)
as a measure_y6.py lens list (ID, RA, DEC, Z, plus NGALS and DELTA_M_I).
usage: python wazp_sample_y6.py [OUT.fits]   (default DATA_ROOT/output/paper11_y6/cov/wazp_sample_y6.fits)
"""
import os
import sys

import numpy as np
from astropy.table import Table

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_y6
from destacking.paths import OUT_Y6

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT_Y6, "cov", "wazp_sample_y6.fits")
os.makedirs(os.path.dirname(out), exist_ok=True)
d = sim_y6.real_sample()
Table(dict(ID=d["ID"], RA=d["RA"], DEC=d["DEC"], Z=d["ZPHOT"], NGALS=d["NGALS"], DELTA_M_I=d["DELTA_M_I"])).write(out, overwrite=True)
print(f"{len(d['ID'])} clusters, z {d['ZPHOT'].min():.3f}-{d['ZPHOT'].max():.3f} -> {out}")
