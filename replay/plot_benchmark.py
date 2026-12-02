"""Render the AUROC/AUPR panels from regenerated benchmark CSVs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

ENVS={"dbbench":"AgentBench-DB","os":"AgentBench-OS","webshop":"WebShop","gaia":"GAIA"}
BACKBONES={"qwen35":"Qwen 3.5 9B","gemma3":"Gemma 3 12B","gptoss20b":"GPT-OSS 20B"}
ORDER=["TURF-Fixed","TURF-Adaptive","SGD","SNNE","KLE","SentSAR","EigV","CoCoA-MaxProb",
       "SAUP","CoCoA-PPL","PPL","PE","LS","SE","SD","Degree","UProp"]


def plot(source, out):
    points=pd.read_csv(source/"figure_points.csv")
    bands=pd.read_csv(source/"figure_bands.csv")
    colors=plt.get_cmap("tab20").colors
    styles={m:dict(color=colors[(i+1)%len(colors)],ls=["-","--","-.",":"][i%4],
                   lw=1.05,marker=["o","^","v","x","+"][i%5],ms=2.2)
            for i,m in enumerate(ORDER)}
    styles.update({"TURF-Fixed":dict(color="#643d8d",ls="-",lw=2,marker="o",ms=3.2),
                   "TURF-Adaptive":dict(color="#0075ad",ls="--",lw=1.8,marker="D",ms=3,markerfacecolor="white"),
                   "SGD":dict(color="#4b5258",ls="--",lw=1.7,marker="s",ms=2.5)})
    out.mkdir(parents=True,exist_ok=True)
    for metric,title,num in [("auroc","AUROC",2),("ap","Failure AUPR",5)]:
        fig,axes=plt.subplots(4,3,figsize=(9,8.8),sharex=True,sharey="row")
        for i,(ds,env) in enumerate(ENVS.items()):
            for j,(bb,backbone) in enumerate(BACKBONES.items()):
                ax=axes[i,j]
                sub=points[(points.dataset==ds)&(points.backbone==bb)]
                for m in ORDER:
                    row=sub[sub.method==m].sort_values("budget")
                    x=row.mean_trajectories.to_numpy(); y=row[metric].to_numpy()
                    if m in ("TURF-Fixed","SGD"):
                        band=bands[(bands.dataset==ds)&(bands.backbone==bb)&
                                   (bands.method==m)&(bands.metric==metric)].sort_values("budget")
                        assert list(row.budget)==list(band.budget)
                        lo,hi=band.lo_95.to_numpy(),band.hi_95.to_numpy()
                        if m=="TURF-Fixed":
                            ax.fill_between(x,lo,hi,color=styles[m]["color"],alpha=.15)
                        else:
                            ax.plot(x,lo,color="gray",lw=.65);ax.plot(x,hi,color="gray",lw=.65)
                    ax.plot(x,y,zorder=6 if m.startswith("TURF") else 3,**styles[m])
                ax.set_title(f"{env} / {backbone}",fontsize=9)
                ax.set_xticks([2,4,8,12,16]);ax.grid(alpha=.2); ax.tick_params(labelsize=8)
                if j==0: ax.set_ylabel(title,fontsize=8)
        handles=[Line2D([],[],label=m,**styles[m]) for m in ORDER]
        fig.supxlabel("Mean trajectories inspected",y=.152,fontsize=10)
        fig.legend(handles=handles,loc="lower center",ncol=5,fontsize=8,frameon=False)
        fig.tight_layout(rect=(0,.17,1,1))
        fig.savefig(out/f"figure{num}.pdf",metadata={"Title":title,"CreationDate":None,"ModDate":None})
        plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True,help="output of benchmark.py --intervals")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();plot(a.results,a.out)
