"""Benchmark of the nautilus set-up (nautilus_sim_y6.py) on a few cores: engine build time and memory, then NCPU forked
workers each evaluating NPER likelihood calls at prior draws, as nautilus's pool does.  Memory is sampled as the summed
PSS (proportional set size: shared pages split between the processes that share them) of the parent and the workers,
the quantity the job's cgroup limit sees, and per-worker USS (private memory).
usage: python bench_nautilus.py SIM_NPZ OUT_JSON [--ncpu 8] [--nper 2]
"""
import argparse, json, os, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fit_sim_y6 as F

ENG = None; FREE = []


def mem(pid):
    """(PSS, USS) in GB of one process from /proc/PID/smaps_rollup."""
    d = {}
    for L in open(f"/proc/{pid}/smaps_rollup"):
        p = L.split()
        if len(p) >= 2 and p[0].endswith(":") and p[1].isdigit():
            d[p[0][:-1]] = int(p[1])
    return d.get("Pss", 0) / 2 ** 20, (d.get("Private_Clean", 0) + d.get("Private_Dirty", 0)) / 2 ** 20


def tree():
    me = os.getpid(); kids = []
    for t in os.listdir(f"/proc/{me}/task"):
        try:
            kids += [int(c) for c in open(f"/proc/{me}/task/{t}/children").read().split()]
        except OSError:
            pass
    return me, kids


def call(th):
    t = time.perf_counter(); v = ENG.loglike(dict(zip(FREE, th))); return time.perf_counter() - t, float(v), os.getpid()


def main():
    global ENG, FREE
    ap = argparse.ArgumentParser(); ap.add_argument("sim"); ap.add_argument("out"); ap.add_argument("--ncpu", type=int, default=8)
    ap.add_argument("--nper", type=int, default=2)
    a = ap.parse_args(); t0 = time.perf_counter()
    x = np.load(a.sim); F.set_priors(x); gy = F.gap_rank(x["z"], x["l"], x["dm"])
    ENG, names, _, _, _ = F.make_engine(x, "full", None, None, mass_quad=F.QUAD[0], K=F.QUAD[1], off_quad=F.QUAD[2], O=2, chunk=1000,
                                        cscatter="gh6", snr_model=os.path.join(HERE, "wazp_snr_model.json"), gap_y=gy, binavg=4, rich_err="het")
    FREE = list(names); t_build = time.perf_counter() - t0; pss0, uss0 = mem(os.getpid())
    print(f"engine: N={ENG.N}, {len(FREE)} free, built in {t_build:.0f} s, parent PSS {pss0:.2f} GB", flush=True)
    rng = np.random.default_rng(1)
    th = []
    for _ in range(a.ncpu * a.nper):
        row = []
        for k in FREE:
            d = F.prior_dist(k)
            row.append(float(d.rvs(random_state=rng)) if hasattr(d, "rvs") else float(rng.uniform(*d)))
        th.append(row)
    peak = {"pss": pss0, "uss_worker": 0.0}; stop = threading.Event()

    def sampler():
        while not stop.is_set():
            me, kids = tree(); tot = mem(me)[0]; uw = 0.0
            for k in kids:
                try:
                    p, u = mem(k); tot += p; uw = max(uw, u)
                except OSError:
                    pass
            peak["pss"] = max(peak["pss"], tot); peak["uss_worker"] = max(peak["uss_worker"], uw); time.sleep(1)
    thr = threading.Thread(target=sampler, daemon=True); thr.start()
    import multiprocessing as mp
    t1 = time.perf_counter()
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        res = pool.map(call, th, chunksize=1)
    wall = time.perf_counter() - t1; stop.set(); thr.join()
    ts = np.array([r[0] for r in res])
    out = dict(sim=os.path.basename(a.sim), N=int(ENG.N), ncpu=a.ncpu, ncalls=len(res), t_build_s=t_build, parent_pss_gb=pss0,
               call_s_median=float(np.median(ts)), call_s_min=float(ts.min()), call_s_max=float(ts.max()), wall_s=wall,
               calls_per_hour=len(res) / wall * 3600, peak_total_pss_gb=peak["pss"], peak_worker_uss_gb=peak["uss_worker"],
               finite=int(np.isfinite([r[1] for r in res]).sum()))
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
