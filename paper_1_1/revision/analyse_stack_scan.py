"""Compare the joint fit with the forward-modelled and two-step stacked fits over the gamma_cm scan.
usage: python analyse_stack_scan.py SCAN_DIR STACK_DIR OUT_JSON [OUT_FIG]
SCAN_DIR/g{n}/fit_{seed}.json (joint), STACK_DIR/{forward,twostep}_g{n}_s{seed}.json; seeds 1-12 for g0, 100n+1..100n+12 for g{n}.
Triaxiality correction (a - 0.0155, c0 + 0.0155) applied to every method, as the stacks see the same triaxial haloes."""
import json, sys
import numpy as np

TRI = {"a": 0.0155, "c0": -0.0155}
PAR = ["gamma_cm", "c0", "alpha_cm", "beta_cm", "f_mis", "sigma_off", "a", "b", "b_z"]


def load(scan, stk):
    """Offsets from the truth (triaxiality-corrected a and c0) and reported errors of every parameter in PAR, per method
    (joint, forward, twostep) and realisation.  Returns (offsets, errors), dicts of dicts of arrays."""
    out = {m: {p: [] for p in PAR + ["g", "seed"]} for m in ("joint", "forward", "twostep")}
    errs = {m: {p: [] for p in PAR} for m in out}
    for g in range(7):
        for s in (range(1, 13) if g == 0 else range(100 * g + 1, 100 * g + 13)):
            J = json.load(open(f"{scan}/g{g}/fit_{s}.json")); Fw = json.load(open(f"{stk}/forward_g{g}_s{s}.json"))
            T = json.load(open(f"{stk}/twostep_g{g}_s{s}.json")); truth = Fw["truth"]
            for m, j in (("joint", J), ("forward", Fw), ("twostep", T)):
                out[m]["g"].append(g); out[m]["seed"].append(s)
                for p in PAR:
                    k = {"a": "a_inv", "b": "b_inv", "b_z": "b_z_inv"}.get(p, p) if m == "twostep" else p
                    if k in j["best"]:
                        out[m][p].append(j["best"][k] - TRI.get(p, 0.0) - truth[p]); errs[m][p].append(j["err"][k])
                    else:
                        out[m][p].append(np.nan); errs[m][p].append(np.nan)
    return {m: {p: np.array(v) for p, v in d.items()} for m, d in out.items()}, {m: {p: np.array(v) for p, v in d.items()} for m, d in errs.items()}


def main():
    """Command-line entry point: summary statistics per method and parameter, gamma_cm by input value, paired differences;
    writes OUT_JSON and, if given, the figure OUT_FIG.{pdf,png}."""
    scan, stk, oj = sys.argv[1:4]; fig = sys.argv[4] if len(sys.argv) > 4 else None
    D, E = load(scan, stk); res = {}
    for m in D:
        res[m] = {}
        for p in PAR:
            d, e = D[m][p], E[m][p]
            if not np.all(np.isfinite(d)):
                continue
            res[m][p] = dict(mean_offset=float(d.mean()), err_mean=float(d.std(ddof=1) / np.sqrt(len(d))), scatter=float(d.std(ddof=1)),
                             median_error=float(np.median(e)), pull_mean=float(np.mean(d / e)), pull_sd=float(np.std(d / e, ddof=1)))
        g = D[m]["g"]; d = D[m]["gamma_cm"]; e = E[m]["gamma_cm"]; true = g / 36.0
        res[m]["gamma_by_input"] = [dict(gamma_in=gi / 36, mean_offset=float(d[g == gi].mean()), err=float(d[g == gi].std(ddof=1) / np.sqrt(12)),
                                         mean_error=float(e[g == gi].mean()), n_detect_2sigma=int(np.sum((d[g == gi] + gi / 36) / e[g == gi] > 2)))
                                    for gi in range(7)]
        w = 1 / (d.std(ddof=1) ** 2); res[m]["gamma_slope"] = float(np.polyfit(true, d + true, 1)[0])
        res[m]["false_detections_gamma0"] = int(np.sum(np.abs(d[g == 0] / e[g == 0]) > 2))
    # paired: scatter of the differences between methods on the same realisation
    res["paired_gamma"] = {f"{a}-{b}": dict(mean=float((D[a]["gamma_cm"] - D[b]["gamma_cm"]).mean()), sd=float((D[a]["gamma_cm"] - D[b]["gamma_cm"]).std(ddof=1)))
                           for a, b in (("forward", "joint"), ("twostep", "joint"), ("twostep", "forward"))}
    res["corr_gamma"] = {f"{a}-{b}": float(np.corrcoef(D[a]["gamma_cm"], D[b]["gamma_cm"])[0, 1]) for a, b in (("forward", "joint"), ("twostep", "joint"))}
    json.dump(res, open(oj, "w"), indent=1)
    for m in ("joint", "forward", "twostep"):
        r = res[m]["gamma_cm"]
        print(f"{m:8s} gamma: mean offset {r['mean_offset']:+.4f}±{r['err_mean']:.4f}  scatter {r['scatter']:.4f}  median error {r['median_error']:.4f}  "
              f"pull mean {r['pull_mean']:+.2f} sd {r['pull_sd']:.2f}  slope {res[m]['gamma_slope']:.3f}  false det. {res[m]['false_detections_gamma0']}/12")
        print("          detections (>2 sigma) per input:", [x["n_detect_2sigma"] for x in res[m]["gamma_by_input"]])
    for m in ("joint", "forward", "twostep"):
        print(m, "  ".join(f"{p} {v['mean_offset']:+.3f}±{v['err_mean']:.3f} (sc {v['scatter']:.3f}, err {v['median_error']:.3f}, pull sd {v['pull_sd']:.2f})"
                            for p, v in res[m].items() if isinstance(v, dict) and "mean_offset" in v and p != "gamma_cm"))
    print("paired", res["paired_gamma"], "corr", res["corr_gamma"])
    if fig:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        OI = {"joint": "#0072B2", "forward": "#E69F00", "twostep": "#009E73"}; LB = {"joint": "joint fit", "forward": "forward-modelled stacks", "twostep": "two-step stacks"}
        f_, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
        for k, m in enumerate(("joint", "forward", "twostep")):
            gb = res[m]["gamma_by_input"]; x = np.array([q["gamma_in"] for q in gb]) * 36 + (k - 1) * 0.12
            ax[0].errorbar(x, [q["mean_offset"] for q in gb], [q["err"] for q in gb], fmt="o", ms=4, color=OI[m], label=LB[m])
            ax[1].plot(np.array([q["gamma_in"] for q in gb]) * 36, [q["n_detect_2sigma"] for q in gb], "o-", ms=4, color=OI[m], label=LB[m])
        ax[0].axhline(0, color="0.6", lw=0.6); ax[0].set_xlabel(r"input $36\,\gamma_{\rm cm}$"); ax[0].set_ylabel(r"mean recovered $-$ input $\gamma_{\rm cm}$ (12 realisations)")
        ax[1].set_xlabel(r"input $36\,\gamma_{\rm cm}$"); ax[1].set_ylabel(r"realisations with $\gamma_{\rm cm}/\sigma>2$ (of 12)"); ax[1].set_ylim(-0.5, 12.5)
        ax[0].legend(frameon=False, fontsize=7); ax[1].legend(frameon=False, fontsize=7, loc="lower right")
        ax[0].set_title(r"84 realisations, $N=15{,}825$ clusters each", fontsize=8)
        f_.tight_layout(); f_.savefig(fig + ".pdf"); f_.savefig(fig + ".png", dpi=200)


if __name__ == "__main__":
    main()
