"""Redraw the numerical panels of Figures 3 and 4 from their released plotting tables."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd


def plot(data, out):
    out.mkdir(parents=True,exist_ok=True)
    def read(name):
        return pd.read_csv(data/(name+".csv"))
    fig, ax = plt.subplots(1,4,figsize=(14,3.4),layout="constrained")
    points = read("allocation_points")
    for name,t in points.groupby("policy"):
        t=t.sort_values("budget")
        title={"Fixed":"Fixed mixture","PermutedLengths":"Shuffled lengths"}.get(name,name)
        for a,m in zip(ax[:2],["auroc","aupr"]):
            a.plot(t.mean_trajectories,t[m],".-",label=title)
            a.set_xlabel("Mean rollouts inspected")
    ax[0].set_title("(a) AUROC")
    ax[1].set_title("(b) Failure AUPR")
    ax[0].legend(fontsize=7)
    for name,t in read("same_cap_effects").groupby("metric"):
        t=t.sort_values("budget")
        ax[2].plot(t.budget,t.delta_pp,".-",label=name.upper())
        ax[2].fill_between(t.budget,t.ci_low_pp,t.ci_high_pp,alpha=.14)
    ax[2].set(title="(c) Predictive quality",ylabel="Adaptive − Fixed (points)")
    ax[2].axhline(0,color="grey",linewidth=.8)
    ax[2].legend(fontsize=7)
    w=read("decision_steps").sort_values("budget")
    for col,label in (("trajectory","Rollouts"),("step","Decision steps")):
        ax[3].plot(w.budget,w[col+"_saved_pct"],".-",label=label)
        ax[3].fill_between(w.budget,w[col+"_saved_ci_low_pct"],w[col+"_saved_ci_high_pct"],alpha=.14)
    ax[3].set(title="(d) Sampling work",ylabel="Reduction vs. Fixed (%)")
    ax[3].legend(fontsize=7)
    for a in ax[2:]: a.set_xlabel("Rollout cap")
    fig.savefig(out/"figure3.pdf");plt.close(fig)

    fig,ax=plt.subplots(2,4,figsize=(13,5.7),layout="constrained")
    c=read("component_effects").query("dataset == 'macro'")
    s=read("sweeps").query("dataset == 'macro' and policy == 'Fixed'")
    eta=read("eta")
    for i,metric in enumerate(("auroc","aupr")):
        a=ax[i,0]
        for k,(key,title) in enumerate((("fixed_semantic_fallback","Full − semantic"),("fixed_scoring","Full − count"))):
            t=c[(c.comparison==key)&(c.metric==metric)].sort_values("budget")
            assert t.budget.tolist()==[8,12,16]
            a.errorbar(t.budget+(k-.5)*.22,t.delta_pp,yerr=np.stack([t.delta_pp-t.ci_low_pp,t.ci_high_pp-t.delta_pp]),
                       fmt="o",capsize=2,label=title)
        a.axhline(0,color="grey",lw=.8);a.set(ylabel=metric.upper()+" difference (points)",xlabel="Rollout cap",xticks=[8,12,16])
        for j,(fam,default) in enumerate((("smoothing",.5),("penalty",2)),1):
            t=s[s.family==fam].sort_values("parameter")
            assert len(t)>1
            ax[i,j].plot(t.parameter,t[metric],".-")
            sd=t[metric+"_sd"]
            ax[i,j].fill_between(t.parameter,t[metric]-sd,t[metric]+sd,alpha=.14)
            ax[i,j].axvline(default,color="grey",ls=":");ax[i,j].set_xlabel(fam.capitalize())
        for group,t in eta[eta.metric==metric].groupby("control"):
            t=t.sort_values("parameter")
            ax[i,3].plot(t.parameter,t.delta,".-",label={"Equal-cost":"Adjacent lengths","Shuffled":"Shuffled lengths"}.get(group,group))
            ax[i,3].fill_between(t.parameter,t.lower,t.upper,alpha=.14)
        ax[i,3].axvline(.75,color="grey",ls=":");ax[i,3].set_xlabel("NLI cutoff")
    for a,title in zip(ax[0],["(a) Scoring components","(b) Smoothing","(b) Penalty","(b) Adaptive − control (points)"]): a.set_title(title)
    ax[0,0].legend(fontsize=7);ax[0,3].legend(fontsize=7)
    fig.savefig(out/"figure4.pdf");plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path(__file__).resolve().parent/"data/exhibits/main_fig34")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();plot(args.data,args.out)
