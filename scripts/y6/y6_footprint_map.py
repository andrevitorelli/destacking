"""DES Y6 joint-mask coverage fraction at HEALPix nside 4096 (nested), from jointmask_DESY6_2024-06-04.hsp (2026-12-04).

The mask is a bit-packed boolean HealSparse map at nside 131072 (~2e10 valid pixels: too many to list at once), read one
nside-32 coverage pixel at a time; frac = fraction of the 1024 nside-131072 sub-pixels of each nside-4096 pixel inside
the mask.  Output: y6_jointmask_frac_nside4096.npz (pix: nested pixel ids with frac > 0, int64; frac: float32).
This map replaces the DES Y3 source-count map in every footprint and coverage cut (y6_footprint.py).
usage: python y6_footprint_map.py [OUT]
"""
import os
import sys
import time

import healsparse as hs
import numpy as np
from destacking.paths import Y6_PRODUCTS, Y6_RELEASE

MASK = os.path.join(Y6_RELEASE, "jointmask_DESY6_2024-06-04.hsp")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(Y6_PRODUCTS, "y6_jointmask_frac_nside4096.npz")
NS_OUT = 4096

t0 = time.time()
cov = hs.HealSparseCoverage.read(MASK)
assert cov.nside_coverage == 32 and cov.nside_sparse == 131072
cps = np.flatnonzero(cov.coverage_mask)
sh_out = 2 * int(np.log2(cov.nside_sparse // NS_OUT))        # 10: sparse -> nside 4096
sh_cov = 2 * int(np.log2(NS_OUT // cov.nside_coverage))      # 14: nside 4096 -> coverage pixel
P, F = [], []
for n, cp in enumerate(cps):
    vp = hs.HealSparseMap.read(MASK, pixels=[int(cp)]).valid_pixels
    if len(vp) == 0:
        continue
    c = np.bincount((vp >> sh_out) - (int(cp) << sh_cov), minlength=1 << sh_cov)
    k = np.flatnonzero(c)
    P.append((int(cp) << sh_cov) + k); F.append(c[k] / float(1 << sh_out))
    if n % 200 == 0:
        print(f"  {n}/{len(cps)} coverage pixels [{time.time() - t0:.0f}s]", flush=True)
pix = np.concatenate(P).astype(np.int64); frac = np.concatenate(F).astype(np.float32)
area = frac.sum() * 4 * np.pi * (180 / np.pi) ** 2 / (12 * NS_OUT ** 2)
np.savez(OUT, pix=pix, frac=frac, nside=NS_OUT, nest=1, mask=MASK)
print(f"wrote {OUT}: {len(pix)} pixels, effective area {area:.0f} deg2 [{time.time() - t0:.0f}s]")
