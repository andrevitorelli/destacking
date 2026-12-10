"""Referee M5: concentration scatter at fixed mass.  Parameter bias of the engine's first-order (rank-1) treatment of
sigma_lnc, and of ignoring the scatter, against the exact average over ln c (Gauss-Hermite), on the bench mocks
(true log-normal scatter 0.35 in ln c).  Same metric as shift_metric.py: peak shift F^-1 grad(eps) in units of the
full-N posterior width; Fisher matrix from shift_metric.py's cache; gradients by central differences on 3,000 clusters.

Usage: [MOCK=lsst] python cscatter_test.py   ->  OUT/cscatter{TAG}.json, "DONE cscatter{TAG}"
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import bench_latent_engine as B

NAMES = list(B.THETA0); P = len(NAMES)
H = np.array([B.WIDTH[k] for k in NAMES]); T0 = np.array([B.THETA0[k] for k in NAMES])
QUAD = ("gh", 24, "split", 6) if B.TAG else ("gh", 8, "split", 2)
VARIANTS = [("exact16", "gh16"), ("exact24", "gh24"), ("first_order", True), ("none", False)]   # first = reference
if os.environ.get("CS_EXTRA"):   # e.g. "4,6,8": exact averages with fewer ln c nodes (reference stays exact16)
    VARIANTS += [(f"exact{k}", f"gh{k}") for k in os.environ["CS_EXTRA"].split(",")]

x = np.load(f"{B.OUT}/mock{B.TAG}.npz"); N = len(x["z"])
sub = np.sort(np.random.default_rng(3).choice(N, 3000, replace=False)); n = len(sub)
F = np.load(f"{B.OUT}/fisher{B.TAG}_gh_16_split_4.npy") * N / n
pts = [T0] + [T0 + s * H[i] * np.eye(P)[i] for i in range(P) for s in (1, -1)]
vals = {}
for name, cs in VARIANTS:
    cache = f"{B.OUT}/cscatter{B.TAG}_{name}.npy"
    if os.path.exists(cache):
        vals[name] = np.load(cache); print(f"{name}: cached", flush=True); continue
    eng = B.engine(*QUAD, sub=sub, cs=cs); t0 = time.perf_counter()
    vals[name] = np.array([float(eng.loglike_per_cluster(dict(zip(NAMES, p_))).sum()) for p_ in pts]); np.save(cache, vals[name])
    print(f"{name}: {(time.perf_counter() - t0) / len(pts):.2f} s/call on {n} clusters", flush=True)

ref = vals[VARIANTS[0][0]]; out = dict(N=N, quad=QUAD, variants={})
for name, v in vals.items():
    e = (v - ref) * N / n
    g = np.array([(e[1 + 2 * i] - e[2 + 2 * i]) / (2 * H[i]) for i in range(P)])
    keep = [i for i, k in enumerate(NAMES) if not (name == "none" and k == "sig_lnc")]   # no scatter: sig_lnc not in the model
    Fk = F[np.ix_(keep, keep)]; C = np.linalg.inv(Fk); d = C @ g[keep]; z = d / np.sqrt(np.diag(C))
    names = [NAMES[i] for i in keep]
    out["variants"][name] = dict(shift_over_sigma=dict(zip(names, z.tolist())), max_abs=float(np.max(np.abs(z))),
                                 lnL_offset_at_truth=float(e[0]))
    print(f"{name:12s} max|shift|/sigma {np.max(np.abs(z)):6.3f}  " + " ".join(f"{k}:{zz:+.2f}" for k, zz in zip(names, z)), flush=True)
json.dump(out, open(f"{B.OUT}/cscatter{B.TAG}{os.environ.get('RUN_TAG', '')}.json", "w"), indent=1)
print(f"DONE cscatter{B.TAG}")
