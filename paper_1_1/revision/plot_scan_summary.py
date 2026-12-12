"""gamma_cm scan summary: fitted vs true gamma_cm, and mean offsets (in units of one fit's error) of gamma_cm, a and c0
(after the profile triaxiality correction, triax_profile_calib.py), b and b_z.  Seeds: g0 fit_1..12, gN fit_N01..N12.
usage: python plot_scan_summary.py SCAN_DIR OUT_STEM
"""
import json,glob,numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys
B, OUT = sys.argv[1], sys.argv[2]
def files(n): return [f"{B}/g0/fit_{i}.json" for i in range(1,13)] if n==0 else sorted(glob.glob(f"{B}/g{n}/fit_{n}[01][0-9].json"))
corr={"a":-0.0155,"c0":+0.0155}
INK,MUTED,GRID="#1f1f1f","#6b6b6b","#e6e6e6"
S={"gamma_cm":("#2a78d6","o",r"$\gamma_{\rm cm}$"),"a":("#e8590c","s",r"$a$ (corrected)"),"c0":("#2f9e44","D",r"$c_0$ (corrected)"),"b":("#862e9c","^",r"$b$"),"b_z":("#c2255c","v",r"$b_z$")}
g=[];fit=[]; R={p:[] for p in S}
for n in range(7):
    D=[json.load(open(f)) for f in files(n)]; t=D[0]["truth"]["gamma_cm"]; g.append(t)
    y=np.array([d["best"]["gamma_cm"] for d in D]); fit.append((y.mean(),y.std(ddof=1)/np.sqrt(12),y))
    for p in S:
        off=np.array([d["best"][p]-d["truth"][p] for d in D])+corr.get(p,0); e=np.median([d["err"][p] for d in D])
        R[p].append((off.mean()/e,off.std(ddof=1)/np.sqrt(12)/e))
g=np.array(g)
fig,ax=plt.subplots(1,2,figsize=(10.5,4.2),constrained_layout=True)
for a in ax:
    a.grid(color=GRID,lw=0.6); a.tick_params(colors=MUTED,labelsize=8.5)
    for s in ("top","right"): a.spines[s].set_visible(False)
    for s in ("left","bottom"): a.spines[s].set_color(MUTED)
a=ax[0]; a.plot([0,0.18],[0,0.18],color=MUTED,lw=1,zorder=1,label="fit = truth")
for i,t in enumerate(g): a.scatter(np.full(12,t),fit[i][2],s=10,color="#9ec5f2",zorder=2,label="single realisation" if i==0 else None)
a.errorbar(g,[f[0] for f in fit],[f[1] for f in fit],fmt="o",color="#123f7a",ms=7,mec="white",mew=1,lw=2,capsize=0,zorder=3,label="mean ± standard error (12)")
a.set_xlabel(r"true $\gamma_{\rm cm}$",color=INK); a.set_ylabel(r"fitted $\gamma_{\rm cm}$",color=INK); a.set_xticks(g); a.set_xticklabels(["0"]+[f"{n}/36" for n in range(1,7)])
a.legend(fontsize=7.5,frameon=False,loc="upper left"); a.set_title(r"$\gamma_{\rm cm}$ recovery, 84 fits",fontsize=9.5,color=INK)
a=ax[1]; a.axhspan(-1,1,color="#f1f1f1",zorder=0); a.axhline(0,color=MUTED,lw=1)
for k,(p,(c,m,l)) in enumerate(S.items()):
    dx=(k-2)*0.0022; v=np.array(R[p])
    a.errorbar(g+dx,v[:,0],v[:,1],fmt=m+"-",color=c,ms=6,mec="white",mew=0.8,lw=1.5,capsize=0,label=l)
a.set_xticks(g); a.set_xticklabels(["0"]+[f"{n}/36" for n in range(1,7)]); a.set_ylim(-1.6,2.3)
a.set_xlabel(r"true $\gamma_{\rm cm}$",color=INK); a.set_ylabel("mean offset / error of one fit",color=INK)
a.legend(fontsize=7.5,frameon=False,ncol=3,loc="upper center"); a.set_title(r"offsets (grey band: $\pm1\sigma$ of one fit)",fontsize=9.5,color=INK)
fig.savefig(OUT+".pdf"); fig.savefig(OUT+".png",dpi=140)
