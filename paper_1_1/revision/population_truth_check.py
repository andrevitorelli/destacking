"""True masses vs the likelihood's per-cluster mass distribution at the true parameters (2026-12-09 mass-deficit study).

For a sim_y6.py realisation, builds each cluster's mass weights exactly as the fit does (destacking.latent.mass_nodes: HMF x
richness relation, SNR >= 3 factor, gap-rank factor; Gauss-Hermite nodes) at the generator's truth, and compares them
with the cluster's true log M: mean offset m_true - <m>_c (should be 0) and the standardised offset (should be N(0,1)).
A mean offset here biases the mass normalisation of the fit independently of the lensing.
usage: python population_truth_check.py SIM_NPZ [K=8] [fixed|het]
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from destacking import latent as E
import fit_sim_y6 as F

f = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 8; RE = sys.argv[3] if len(sys.argv) > 3 else "fixed"
x = np.load(f); truth = json.loads(str(x["truth"]))
gy = F.gap_rank(x["z"], x["l"], x["dm"])
eng = E.Engine(x["z"], x["l"], x["e"], x["dm"], x["R"], x["d"], x["C"], mass_quad="gh", K=K,
               snr_model=os.path.join(os.path.dirname(os.path.abspath(__file__)), "wazp_snr_model.json"), gap_y=gy, rich_err=RE)
out = {}
for name, p in [("full model", truth), ("no SNR factor", dict(truth, rho_snr=0.0)), ("no gap factor", dict(truth, rho_dm=0.0))]:
    m, lw = eng.mass_nodes(p, slice(0, eng.N)); w = np.exp(lw)
    mb = (w * m).sum(1); sd = np.sqrt((w * m ** 2).sum(1) - mb ** 2)
    dlt = x["logM"] - mb; t = dlt / sd
    print(f"{name:14s}: mean(m_true - <m>) {dlt.mean():+.4f} +- {dlt.std() / np.sqrt(len(dlt)):.4f} dex; std of standardised {t.std():.3f}; mean sd {sd.mean():.3f}")
    out[name] = dict(mean_offset=float(dlt.mean()), err=float(dlt.std() / np.sqrt(len(dlt))), std_standardised=float(t.std()))
    if name == "full model":
        z, lam = x["z"], 10 ** x["l"]
        for lo, hi in [(0, 0.3), (0.3, 0.45), (0.45, 0.55), (0.55, 0.7)]:
            k = (z >= lo) & (z < hi); print(f"    z {lo}-{hi}: {dlt[k].mean():+.4f} +- {dlt[k].std() / np.sqrt(k.sum()):.4f} (N {k.sum()})")
        for lo, hi in [(25, 30), (30, 40), (40, 60), (60, 1e4)]:
            k = (lam >= lo) & (lam < hi); print(f"    lam {lo}-{hi:g}: {dlt[k].mean():+.4f} +- {dlt[k].std() / np.sqrt(k.sum()):.4f} (N {k.sum()})")
json.dump(out, open(f.replace(".npz", f"_poptruth_{RE}.json"), "w"), indent=1)
