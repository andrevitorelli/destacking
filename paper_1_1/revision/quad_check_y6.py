"""Quadrature accuracy at Y6 depth, at a fitted optimum (2026-12-09 mass-deficit study).

The node counts (8 mass, 2 offsets per segment, 6 in ln c, 4 bin-average points) were chosen with the shift metric on
bench mocks with the paper 1.1 Y3 noise model.  At Y6 depth the per-cluster likelihoods are sharper and may need more.
At the optimum x_hat of the cheap likelihood (a fit_sim_y6.py result), a denser variant's peak is one Newton step away:
    delta x = -H^-1 [grad nll_dense(x_hat) - grad nll_cheap(x_hat)],
with H^-1 the fit's own inverse Hessian (scaled parameters, inner parameters only; the others held at the optimum).
Reported per parameter in units of its error.  Gradients by central differences (step 0.2 widths, as the fit), in parallel.
usage: python quad_check_y6.py SIM_NPZ FIT_JSON OUT_JSON [--ncpu 32] [--variants K16,O4,C10,S8,dense]
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from destacking import latent as E
import fit_sim_y6 as F

VAR = {"base": (8, 2, 6, 4), "K16": (16, 2, 6, 4), "O4": (8, 4, 6, 4), "C10": (8, 2, 10, 4), "S8": (8, 2, 6, 8),
       "dense": (16, 4, 10, 8)}
ENG = None; XB = None; FREE = None; SC = None; FIXED = None


def nll(xx):
    th = dict(zip(FREE, np.asarray(xx) * SC)); th.update(FIXED)
    return -float(ENG.loglike(th))


def main():
    global ENG, XB, FREE, SC, FIXED
    ap = argparse.ArgumentParser(); ap.add_argument("sim"); ap.add_argument("fit"); ap.add_argument("out")
    ap.add_argument("--ncpu", type=int, default=32); ap.add_argument("--variants", default="K16,O4,C10,S8,dense")
    a = ap.parse_args(); t0 = time.time()
    x = np.load(a.sim); r = json.load(open(a.fit))
    FREE = list(r["free"]); FIXED = dict(r["fixed"]); best = r["best"]
    SC = np.array([F.WIDTH[k] for k in FREE]); XB = np.array([best[k] for k in FREE]) / SC
    Ci_full = np.array(r["cov_scaled"], float)
    inner = [i for i in range(len(FREE)) if np.isfinite(Ci_full[i, i])]
    Ci = Ci_full[np.ix_(inner, inner)]
    gy = F.gap_rank(x["z"], x["l"], x["dm"]); h = 0.2
    pts = [XB + s * h * np.eye(len(FREE))[i] for i in inner for s in (1, -1)]
    res = dict(sim=a.sim, fit=a.fit, inner=[FREE[i] for i in inner], variants={})
    G = {}
    for name in ["base"] + a.variants.split(","):
        K, O, nc, S = VAR[name]
        chunk = max(50, int(1000 * (8 * 2 * 6 * 4) / (K * O * nc * S)))
        ENG = E.Engine(x["z"], x["l"], x["e"], x["dm"], x["R"], x["d"], x["C"], mass_quad="gh", K=K, off_quad="split", O=O,
                       chunk=chunk, cscatter=f"gh{nc}", snr_model=os.path.join(HERE, "wazp_snr_model.json"), gap_y=gy, binavg=S)
        with mp.get_context("fork").Pool(a.ncpu) as pool:
            v = np.array(pool.map(nll, pts))
        g = np.array([(v[2 * j] - v[2 * j + 1]) / (2 * h) for j in range(len(inner))])
        G[name] = g
        print(f"{name} (K {K}, O {O}, nc {nc}, S {S}): gradient done [{time.time() - t0:.0f}s]", flush=True)
        if name != "base":
            step = -Ci @ (g - G["base"]); sig = np.sqrt(np.diag(Ci))
            sh = dict(zip(res["inner"], (step / sig).tolist()))
            res["variants"][name] = dict(nodes=dict(K=K, O=O, nc=nc, S=S), shift_over_sigma=sh,
                                         shift_abs={k: float(step[i] * SC[inner[i]]) for i, k in enumerate(res["inner"])})
            print("  shift/sigma: " + " ".join(f"{k} {s:+.2f}" for k, s in sh.items()), flush=True)
            print(f"  a shift {res['variants'][name]['shift_abs'].get('a', float('nan')):+.4f}", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print("DONE quad_check", flush=True)


if __name__ == "__main__":
    main()
