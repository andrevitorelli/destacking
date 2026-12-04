"""Response of the Y6 notomo file by jackknife patch (patch_num) and by masked fraction (mfrac), with the weight grid of
mdet_weights.py (2026-12-04).  Tests whether the global response depends on where in the footprint it is measured.
usage: python mdet_response_diag.py"""
import h5py
import numpy as np
from mdet_weights import SRC, VARIANTS, COLS, select, cell_index

W = np.load("/scratch/andrezvitorelli/data/des_y6_products/mdet_weight_grid.npz")["w"].ravel()
MF = np.array([0, 0.005, 0.01, 0.02, 0.05, 0.1])
f = h5py.File(SRC, "r")
P = 400
acc = {}
for v in VARIANTS:
    g = f[v]; N = len(g["ra"]); A = np.zeros((3, P)); B = np.zeros((3, len(MF) - 1)); step = 8_000_000
    for s in range(0, N, step):
        e = min(s + step, N); d = {c: g[c][s:e] for c in COLS + ["patch_num"]}
        m, _ = select(d)
        w = W[cell_index(d["gauss_s2n"][m], d["gauss_T_ratio"][m])]; e1 = d["gauss_g_1"][m]; e2 = d["gauss_g_2"][m]
        pn = d["patch_num"][m].astype(int); mb = np.clip(np.digitize(d["mfrac"][m], MF) - 1, 0, len(MF) - 2)
        for k, q in enumerate([np.ones_like(w), e1, e2]):
            A[k] += np.bincount(pn, w * q, P); B[k] += np.bincount(mb, w * q, len(MF) - 1)
    acc[v] = (A, B)
def R(sel):
    out = []
    for gi, (pp, pm, comp) in enumerate([("1p", "1m", 1), ("2p", "2m", 2)]):
        ap, bp = acc[pp][sel], acc[pm][sel]
        out.append((ap[comp] / np.maximum(ap[0], 1e-30) - bp[comp] / np.maximum(bp[0], 1e-30)) / 0.02)
    return 0.5 * (out[0] + out[1])
Rp = R(0); n = np.array([acc["1p"][0][0] > 0][0]); Rp = Rp[n]
print(f"patches: {n.sum()}; R per patch: mean {Rp.mean():.4f}, std {Rp.std():.4f}, min {Rp.min():.4f}, max {Rp.max():.4f}")
nobj = acc["noshear"][0][0][n]; print(f"  object-weighted mean over patches {np.sum(Rp * nobj) / nobj.sum():.4f}; weight sum range per patch {nobj.min():.3g}-{nobj.max():.3g}")
Rm = R(1)
for i in range(len(MF) - 1):
    print(f"mfrac {MF[i]:.3f}-{MF[i + 1]:.3f}: R = {Rm[i]:.4f}   weight share {acc['noshear'][1][0][i] / acc['noshear'][1][0].sum():.3f}")
