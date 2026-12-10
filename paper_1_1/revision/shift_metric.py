"""Quadrature accuracy as parameter bias: for each candidate quadrature, the shift of the likelihood peak it induces,
in units of the posterior width, scaled to the full sample.

The likelihood error eps(theta) = lnL_q - lnL_ref moves the peak by d_theta = F^-1 grad(eps), with F the Fisher matrix
(minus the Hessian of lnL at theta0). On the 3,000-cluster subset both F and grad(eps) are computed by central differences
with steps WIDTH; scaled to the full N both grow by N/n (errors assumed coherent), so d_theta is unchanged and the
posterior width shrinks by sqrt(n/N).

Usage: [MOCK=lsst] CANDS="mq,K,oq,O;..." python shift_metric.py   (first candidate = reference; HESS = candidate for F)
Writes {OUT}/shift{TAG}.json and prints "DONE shift{TAG}".
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import bench_latent_engine as B

NAMES = list(B.THETA0)
H = np.array([B.WIDTH[k] for k in NAMES])
T0 = np.array([B.THETA0[k] for k in NAMES])
P = len(NAMES)


def cand(s):
    a = s.split(","); return (a[0], int(a[1]), a[2], int(a[3]))


def lnl(eng, t):
    return float(eng.loglike_per_cluster(dict(zip(NAMES, t))).sum())


if __name__ == "__main__":
    x = np.load(f"{B.OUT}/mock{B.TAG}.npz"); N = len(x["z"])
    sub = np.sort(np.random.default_rng(3).choice(N, 3000, replace=False)); n = len(sub)
    cands = [cand(c) for c in os.environ["CANDS"].split(";")]
    hc = cand(os.environ.get("HESS", "gh,16,split,4"))
    pts = [T0] + [T0 + s * H[i] * np.eye(P)[i] for i in range(P) for s in (1, -1)]   # gradient stencil

    # Fisher from the Hessian candidate (cached)
    fcache = f"{B.OUT}/fisher{B.TAG}_{'_'.join(map(str, hc))}.npy"
    if os.path.exists(fcache):
        F = np.load(fcache)
    else:
        eng = B.engine(*hc, sub=sub); t0 = time.perf_counter(); L0 = lnl(eng, T0); Hm = np.zeros((P, P))
        for i in range(P):
            ei = np.eye(P)[i] * H[i]
            Hm[i, i] = (lnl(eng, T0 + ei) - 2 * L0 + lnl(eng, T0 - ei)) / H[i] ** 2
            for j in range(i):
                ej = np.eye(P)[j] * H[j]
                Hm[i, j] = Hm[j, i] = (lnl(eng, T0 + ei + ej) - lnl(eng, T0 + ei - ej) - lnl(eng, T0 - ei + ej)
                                       + lnl(eng, T0 - ei - ej)) / (4 * H[i] * H[j])
            print(f"Hessian row {i + 1}/{P} ({time.perf_counter() - t0:.0f} s)", flush=True)
        F = -Hm; np.save(fcache, F)
    ev = np.linalg.eigvalsh(F)
    print("Fisher eigenvalues (subset): min %.3g max %.3g" % (ev.min(), ev.max()), flush=True)
    assert ev.min() > 0, "Fisher matrix not positive definite at theta0"
    Cf = np.linalg.inv(F * N / n); sig = np.sqrt(np.diag(Cf))
    print("posterior widths at full N:", {k: round(float(s), 4) for k, s in zip(NAMES, sig)}, flush=True)

    vals = {}
    for c in cands:
        cache = f"{B.OUT}/grad{B.TAG}_{'_'.join(map(str, c))}.npy"
        if os.path.exists(cache):
            vals[c] = np.load(cache); print(f"{c}: cached", flush=True); continue
        eng = B.engine(*c, sub=sub); t0 = time.perf_counter()
        vals[c] = np.array([lnl(eng, p) for p in pts]); np.save(cache, vals[c])
        print(f"{c}: {(time.perf_counter() - t0) / len(pts):.2f} s/call", flush=True)

    ref = vals[cands[0]]; out = dict(N=N, n_sub=n, widths_fullN=dict(zip(NAMES, sig.tolist())), cands={})
    for c, v in vals.items():
        e = (v - ref) * N / n                                         # likelihood error at the stencil, scaled to full N
        g = np.array([(e[1 + 2 * i] - e[2 + 2 * i]) / (2 * H[i]) for i in range(P)])
        d = Cf @ g; z = d / sig
        out["cands"][str(c)] = dict(shift_over_sigma=dict(zip(NAMES, z.tolist())), max_abs=float(np.max(np.abs(z))))
        print(f"{str(c):30s} max|shift|/sigma {np.max(np.abs(z)):6.3f}   " + " ".join(f"{k}:{zz:+.3f}" for k, zz in zip(NAMES, z)), flush=True)
    json.dump(out, open(f"{B.OUT}/shift{B.TAG}.json", "w"), indent=1)
    print(f"DONE shift{B.TAG}")
