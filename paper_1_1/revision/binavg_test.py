"""Accuracy of the engine's bin averaging (binavg = S Gauss-Legendre nodes per bin, offset split at the bin edges with O
nodes per segment) against a dense reference, in the shift metric of shift_metric.py (peak shift / full-N width), on the
DES-like bench mock (3,000-cluster subset).  Mass nodes gh 8 and exact c scatter gh6 fixed.
usage: python binavg_test.py  -> OUT/binavg.json"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import bench_latent_engine as B
from destacking import latent as E
NAMES = list(B.THETA0); P = len(NAMES); H = np.array([B.WIDTH[k] for k in NAMES]); T0 = np.array([B.THETA0[k] for k in NAMES])
VAR = [("ref_S8_O6", 8, 6), ("S3_O2", 3, 2), ("S2_O2", 2, 2), ("S3_O3", 3, 3), ("S4_O2", 4, 2)]
x = np.load(f"{B.OUT}/mock{B.TAG}.npz"); N = len(x["z"]); sub = np.sort(np.random.default_rng(3).choice(N, 3000, replace=False)); n = len(sub)
F = np.load(f"{B.OUT}/fisher{B.TAG}_gh_16_split_4.npy") * N / n
pts = [T0] + [T0 + s * H[i] * np.eye(P)[i] for i in range(P) for s in (1, -1)]
vals = {}
for name, S, O in VAR:
    cache = f"{B.OUT}/binavg{B.TAG}_{name}.npy"
    if os.path.exists(cache):
        vals[name] = np.load(cache); continue
    eng = E.Engine(x["z"][sub], x["l"][sub], x["e"][sub], x["dm"][sub], B.R, x["d"][sub], x["C"][sub], mass_quad="gh", K=8,
                   off_quad="split", O=O, cscatter="gh6", chunk=500, binavg=S)
    t0 = time.perf_counter(); vals[name] = np.array([float(eng.loglike_per_cluster(dict(zip(NAMES, p_))).sum()) for p_ in pts]); np.save(cache, vals[name])
    print(f"{name}: {(time.perf_counter() - t0) / len(pts):.2f} s/call on {n}", flush=True)
ref = vals[VAR[0][0]]; out = {}
C = np.linalg.inv(F)
for name, v in vals.items():
    e = (v - ref) * N / n; g = np.array([(e[1 + 2 * i] - e[2 + 2 * i]) / (2 * H[i]) for i in range(P)])
    z = (C @ g) / np.sqrt(np.diag(C)); out[name] = dict(zip(NAMES, z.tolist()))
    print(f"{name:10s} max|shift|/sigma {np.max(np.abs(z)):.3f}  " + " ".join(f"{k}:{q:+.2f}" for k, q in zip(NAMES, z)), flush=True)
json.dump(out, open(f"{B.OUT}/binavg{B.TAG}.json", "w"), indent=1); print("DONE binavg")
