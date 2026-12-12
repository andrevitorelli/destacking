"""gamma_cm offset (fitted - true) across the scan: single fits, means +- standard error, constant and proportional
offset fits.  Seeds: g0 fit_1..12, gN fit_N01..N12.
usage: python plot_gamma_offset.py SCAN_DIR OUT_STEM
"""
import json,glob,numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys
B, OUT = sys.argv[1], sys.argv[2]
def files(n): return [f"{B}/g0/fit_{i}.json" for i in range(1,13)] if n==0 else sorted(glob.glob(f"{B}/g{n}/fit_{n}[01][0-9].json"))
INK,MUTED,GRID="#1f1f1f","#6b6b6b","#e6e6e6"
t=[];m=[];se=[];pts=[];err=[]
for n in range(7):
    D=[json.load(open(f)) for f in files(n)]; o=np.array([d["best"]["gamma_cm"]-d["truth"]["gamma_cm"] for d in D])
    t.append(D[0]["truth"]["gamma_cm"]); m.append(o.mean()); se.append(o.std(ddof=1)/np.sqrt(12)); pts.append(o); err+= [d["err"]["gamma_cm"] for d in D]
t,m,se=map(np.array,(t,m,se)); w=1/se**2; mu=(w*m).sum()/w.sum(); smu=w.sum()**-0.5; e1=np.median(err)
k=(w*t*m).sum()/(w*t*t).sum(); sk=((w*t*t).sum())**-0.5
fig,a=plt.subplots(figsize=(7.2,4.6),constrained_layout=True)
a.grid(color=GRID,lw=0.6); a.tick_params(colors=MUTED,labelsize=8.5)
for s in ("top","right"): a.spines[s].set_visible(False)
for s in ("left","bottom"): a.spines[s].set_color(MUTED)
a.axhspan(-e1,e1,color="#f3f3f3",zorder=0,label=rf"$\pm1\sigma$ of one fit ($\pm${e1:.3f})")
a.axhline(0,color=MUTED,lw=1,zorder=1)
x=np.linspace(-0.01,0.18,50)
a.fill_between(x,mu-smu,mu+smu,color="#f47230",alpha=0.18,lw=0,zorder=1)
a.plot(x,np.full_like(x,mu),color="#f47230",lw=1.6,zorder=2,label=rf"constant offset ${mu:+.4f}\pm{smu:.4f}$ ($\chi^2$ {(w*(m-mu)**2).sum():.1f}/6)")
a.plot(x,k*x,"--",color="#2f9e44",lw=1.6,zorder=2,label=rf"proportional offset (${k*100:+.1f}\pm{sk*100:.1f}$)% of $\gamma_{{\rm cm}}$")
for i in range(7): a.scatter(np.full(12,t[i]),pts[i],s=11,color="#9ec5f2",zorder=3,label="single realisation" if i==0 else None)
a.errorbar(t,m,se,fmt="o",color="#123f7a",ms=7,mec="white",mew=1,lw=2,capsize=0,zorder=4,label="mean ± standard error (12)")
a.set_xticks(t); a.set_xticklabels(["0"]+[f"{n}/36" for n in range(1,7)]); a.set_xlim(-0.01,0.177); a.set_ylim(-0.058,0.072)
a.set_xlabel(r"true $\gamma_{\rm cm}$",color=INK); a.set_ylabel(r"fitted $-$ true $\gamma_{\rm cm}$",color=INK)
a.set_title(r"$\gamma_{\rm cm}$ offset across the DES-like scan (84 fits)",fontsize=10,color=INK)
a.legend(fontsize=7.3,frameon=False,loc="upper left",ncol=2)
fig.savefig(OUT+".pdf"); fig.savefig(OUT+".png",dpi=150)
