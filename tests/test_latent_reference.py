"""Reference values of the paper 1.1 likelihood (destacking.latent.Engine), for ports and refactors.

The likelihood is evaluated on small, fully synthetic inputs (no external data) in the configurations used by the
revision: the DES-like fiducial (6 bins, 8 mass / 6 concentration / 2 offset nodes per segment, 4 points per bin), the
LSST-like one (8 bins, 24 / 8 / 6 nodes), and variants that exercise the other branches (fixed richness error without
selection, gap or intrinsic terms; the Diemer & Joyce concentration relation; the Despali mass function).  The stored
values were computed by the NumPy engine at commit c9b3978 (2026-12-19; the "commit" field of the file).  A new implementation (e.g. JAX) must reproduce

  * the total ln L at each parameter point to a relative 1e-7 (the engine's tables are float32), and
  * the differences of ln L between parameter points, which is what inference uses, to 1e-4 absolute,
  * ln L of the first clusters individually to a relative 1e-6.

Regenerate (only after a deliberate change of the likelihood, stating why in the commit):
    python tests/test_latent_reference.py
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "data", "latent_reference.json")
SNR = os.path.join(HERE, "..", "paper_1_1", "revision", "wazp_snr_model.json")
GRIDS = {6: np.logspace(-0.6, 0.6, 6), 8: np.logspace(-0.8, 0.6, 8)}
NCL = 120          # clusters per input: small enough for a fast test, large enough for every branch
NFIRST = 8         # clusters whose individual ln L is stored

TRUTH = dict(a=np.log10(35.0), b=0.8, b_z=0.0, sig_lnlam=0.30, rho_snr=0.3, rho_dm=0.2, c0=np.log10(4.0),
             alpha_cm=-0.10, beta_cm=-0.30, gamma_cm=0.05, sig_lnc=0.35, f_mis=0.35, sigma_off=0.39, s_off=0.4,
             c_ell=2.7, c_corr=1.4, m_shear=0.01, dz_src=0.02)
SHIFT = dict(a=0.03, b=-0.05, b_z=0.2, sig_lnlam=0.05, rho_snr=-0.2, rho_dm=0.1, c0=-0.04, alpha_cm=0.05,
             beta_cm=0.3, gamma_cm=-0.04, sig_lnc=-0.08, f_mis=-0.1, sigma_off=0.05, s_off=-0.2, c_ell=0.8,
             c_corr=-0.5, m_shear=-0.01, dz_src=-0.015)
DJ = dict(dj_a0=2.45, dj_b0=3.20, dj_calpha=0.21)
DJ_SHIFT = dict(dj_a0=-0.3, dj_b0=0.4, dj_calpha=0.1)

# name: (grid, engine options, include intrinsic tables, include rdz, include selection and gap)
CONFIGS = {
    "des_fiducial": (6, dict(mass_quad="gh", K=8, off_quad="split", O=2, cscatter="gh6", binavg=4, rich_err="het"), True, True, True),
    "lsst_full": (8, dict(mass_quad="gh", K=24, off_quad="split", O=6, cscatter="gh8", binavg=4, rich_err="het", chunk=40), True, True, True),
    "des_minimal": (6, dict(mass_quad="gh", K=8, off_quad="split", O=2, cscatter=False, binavg=0, rich_err="fixed"), False, False, False),
    "des_first_order_c": (6, dict(mass_quad="gh", K=8, off_quad="split", O=2, cscatter=True, binavg=4, rich_err="het"), True, True, True),
    "des_diemer": (6, dict(mass_quad="gh", K=8, off_quad="split", O=2, cscatter="gh6", binavg=4, rich_err="het", cmodel="diemer"), True, True, True),
    "des_despali": (6, dict(mass_quad="gh", K=8, off_quad="split", O=2, cscatter="gh6", binavg=4, rich_err="het", hmf="despali16"), True, True, True),
}


def synthetic_intr(R, seed=0):
    """Intrinsic-covariance tables of the right structure and plausible size for the radial grid R."""
    rng = np.random.default_rng(seed); B = len(R)
    lnc, lnrs = np.log(np.geomspace(1, 30, 8)), np.log(np.geomspace(0.01, 3, 10))
    A = rng.normal(size=(8, 10, B, B)) * 0.03
    Crel = np.einsum("crab,crdb->crad", A, A) + 1e-4 * np.eye(B)
    zg = np.linspace(0.04, 0.72, 5)
    T = np.array([np.diag(80.0 * (R / R[0]) ** -0.9) * (1 + 0.3 * z) for z in zg])
    lm = np.linspace(11, 16.5, 12)
    return dict(lnc=lnc, lnrs=lnrs, Crel=Crel, zgrid=zg, T=T, radii=R, bias_z=zg, bias_logM=lm,
                bias=np.array([1 + np.exp(lm - 14.0) * (1 + z) for z in zg]))


def synthetic_input(R, seed=7):
    """NCL clusters: redshifts, richnesses with errors, gaps, a noisy NFW-like profile, a diagonal-plus-correlated
    covariance, one unmeasured bin in a few clusters, a redshift response, and a gap rank."""
    rng = np.random.default_rng(seed); B = len(R)
    z = rng.uniform(0.1, 0.65, NCL); l = rng.uniform(1.4, 2.0, NCL); e = 0.81 / np.sqrt(10 ** l) / np.log(10)
    dm = rng.uniform(0.1, 2.5, NCL)
    sd = 60.0 * (R / R[0]) ** -0.7
    corr = 0.1 ** np.abs(np.subtract.outer(np.arange(B), np.arange(B)))
    C = np.broadcast_to(corr * np.outer(sd, sd), (NCL, B, B)).copy() * rng.uniform(0.7, 1.5, NCL)[:, None, None]
    d = 40.0 * (R / R[2]) ** -0.9 * (10 ** (l - 1.5))[:, None] + rng.normal(size=(NCL, B)) * sd
    d[:4, 0] = np.nan; C[:4, 0, :] = np.nan; C[:4, :, 0] = np.nan
    rdz = 1.0 + 0.4 * z[:, None] * np.ones(B)[None, :]
    gap_y = rng.normal(size=NCL)
    return dict(z=z, l=l, e=e, dm=dm, d=d, C=C, rdz=rdz, gap_y=gap_y)


def build(name):
    from destacking import latent as E
    from destacking import lx
    lx.set_cosmology()           # the engine uses the global xlensing/colossus cosmology: set it, whatever ran before
    grid, opts, with_intr, with_rdz, with_sel = CONFIGS[name]
    R = GRIDS[grid]; x = synthetic_input(R)
    kw = dict(opts)
    if with_intr:
        kw["intr"] = synthetic_intr(R)
    if with_rdz:
        kw["rdz"] = x["rdz"]
    if with_sel:
        kw["snr_model"] = SNR; kw["gap_y"] = x["gap_y"]
    return E.Engine(x["z"], x["l"], x["e"], x["dm"], R, x["d"], x["C"], **kw)


def points(name):
    """Two parameter points per configuration: the input values and a shifted point."""
    base = dict(TRUTH)
    if CONFIGS[name][1].get("cmodel") == "diemer":
        base = {k: v for k, v in base.items() if k not in ("c0", "alpha_cm", "beta_cm")}; base.update(DJ)
    shift = {k: v + SHIFT.get(k, DJ_SHIFT.get(k, 0.0)) for k, v in base.items()}
    return {"truth": base, "shifted": shift}


def evaluate(name):
    eng = build(name); out = {}
    for label, p in points(name).items():
        per = eng.loglike_per_cluster(p)
        out[label] = dict(lnL=float(eng.loglike(p)), first=[float(v) for v in per[:NFIRST]])
    return out


@pytest.fixture(scope="module")
def reference():
    if not os.path.exists(REF):
        pytest.skip("no reference file; run python tests/test_latent_reference.py")
    return json.load(open(REF))


@pytest.mark.parametrize("name", list(CONFIGS))
def test_latent_reference(name, reference):
    pytest.importorskip("xlensing"); pytest.importorskip("colossus")
    ref = reference["configs"][name]; got = evaluate(name)
    for label in ref:
        r, g = ref[label], got[label]
        assert np.isfinite(g["lnL"]), (name, label)
        assert abs(g["lnL"] - r["lnL"]) <= 1e-7 * abs(r["lnL"]), (name, label, g["lnL"], r["lnL"])
        np.testing.assert_allclose(g["first"], r["first"], rtol=1e-6, err_msg=f"{name} {label}")
    dref = ref["shifted"]["lnL"] - ref["truth"]["lnL"]; dgot = got["shifted"]["lnL"] - got["truth"]["lnL"]
    assert abs(dgot - dref) <= 1e-4, (name, dgot, dref)


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(HERE, ".."))
    import subprocess
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    res = dict(commit=commit, ncl=NCL, nfirst=NFIRST, configs={n: evaluate(n) for n in CONFIGS})
    os.makedirs(os.path.dirname(REF), exist_ok=True); json.dump(res, open(REF, "w"), indent=1)
    for n, v in res["configs"].items():
        print(n, {k: round(w["lnL"], 4) for k, w in v.items()})
