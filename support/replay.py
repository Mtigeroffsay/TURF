"""Replay the recent adaptations (Appendix K) and live comparisons (Table 3; Appendix J).

Example: python support/replay.py --section live --intervals --output /tmp/live.csv
Only numeric task-level summaries are read. No network, model calls or raw text.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

DATA=Path(__file__).resolve().parents[1]/"data"/"support"


def read(p):
    # Do not round trip through pandas' default decimal parser: ties matter.
    return pd.read_csv(p,float_precision="round_trip")


def metrics(y, s, w):
    """Compute weighted AUROC/AP at exact score ties, in small blocks."""
    order=np.argsort(-s,kind="stable")
    s,y=s[order],y[order]
    ends=np.r_[np.flatnonzero(np.diff(s)),len(s)-1]
    result=[]
    for i in range(0,len(w),256):
        wt=w[i:i+256,order]
        tp=np.cumsum(wt*y,axis=1)[:,ends]; fp=np.cumsum(wt*(1-y),axis=1)[:,ends]
        pos,neg=tp[:,-1],fp[:,-1]
        dtp=np.diff(tp,axis=1,prepend=0); dfp=np.diff(fp,axis=1,prepend=0)
        with np.errstate(invalid="ignore",divide="ignore"):
            auc=((2*tp-dtp)*dfp).sum(axis=1)/(2.0*pos*neg)
            ap=(dtp*np.divide(tp,tp+fp,out=np.zeros(tp.shape),where=(tp+fp)>0)).sum(axis=1)/pos
        m=np.stack([auc,ap],axis=1)
        m[(pos==0)|(neg==0)]=np.nan
        result.append(m)
    return np.concatenate(result)


def seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],"little")


def recent_weights(frames, intervals):
    result={}
    for domain,n in frames.itertuples(index=False):
        w=np.ones((1,n),dtype=np.int32)
        if intervals:
            rng=np.random.default_rng(seed("turf repaired recent v1:"+domain))
            w=np.concatenate((w,rng.multinomial(n,np.full(n,1/n),size=5000).astype(np.int32)))
        result[domain]=w
    return result


def limits(arr, basic=False):
    point=arr[0]
    if len(arr)==1:
        return point,np.nan,np.nan
    values=arr[1:][np.isfinite(arr[1:])]
    if len(values)<.95*(len(arr)-1):
        return point,np.nan,np.nan
    lo,hi=np.quantile(values,[.025,.975])
    return (point,2*point-hi,2*point-lo) if basic else (point,lo,hi)


def recent(data, intervals=False, method=None, budgets=None):
    ref=read(data/"recent_reference.csv")
    weights=recent_weights(read(data/"sampling_frames.csv"),intervals)
    methods=sorted(ref.method.unique())
    if method and method not in methods:
        raise ValueError(f"Unknown adaptation (choose from {methods})")
    result=[]
    for m in ([method] if method else methods):
        rows=read(data/(m+".csv.gz"))
        for b,q in rows.groupby("budget"):
            if budgets and b not in budgets:
                continue
            cellwise=[]
            for cell,g in q.groupby("cell",sort=True):
                g=g.sort_values("task"); ds=g.dataset.iat[0]
                w=weights[ds][:,g.task.to_numpy(int)]
                y=g.label.to_numpy(int)
                f=metrics(y,g.turf.to_numpy(),w)
                s=metrics(y,g.baseline.to_numpy(),w)
                cellwise.append((ds,len(y),f,s))
            for scope in ("four_environment",*sorted(weights)):
                selected=[v for v in cellwise if scope=="four_environment" or v[0]==scope]
                f=np.mean([v[2] for v in selected],axis=0); s=np.mean([v[3] for v in selected],axis=0)
                for i,name in enumerate(("AUROC","AUPR")):
                    d=100*(f[:,i]-s[:,i]); point,lo,hi=limits(d)
                    result.append((m,scope,b,name,sum(v[1] for v in selected),len(selected),
                                   f[0,i],s[0,i],point,lo,hi,np.isfinite(d[1:]).sum()))
        print("Replayed",m,flush=True)
    out=pd.DataFrame(result,columns="method scope budget metric records settings turf baseline delta_pp lo95_pp hi95_pp valid_draws".split())
    keys=["method","scope","budget","metric"]
    if method: ref=ref.loc[ref.method.eq(method)]
    if budgets: ref=ref.loc[ref.budget.isin(budgets)]
    if ref.empty: raise ValueError("No released scores at requested budgets for selected method(s)")
    cols=["records","settings","turf","baseline","delta_pp"]
    if intervals: cols+=["lo95_pp","hi95_pp","valid_draws"]
    return audit(out,ref,keys,cols)


def live(data, intervals=False):
    ref=read(data/"live_reference.csv")
    result=[]
    for (ds,bb),raw in read(data/"live_pairs.csv.gz").groupby(["dataset","backbone"]):
        g=raw.sort_values("pair").reset_index(drop=True); n=len(g)
        w=np.ones((1+(10000 if intervals else 0),n),dtype=np.int32)
        if intervals:
            if ds=="dbbench":
                rng=np.random.default_rng(20261124)
                for _,group in g.groupby("stratum",sort=True):
                    z=len(group)
                    w[1:,group.index]=rng.multinomial(z,np.full(z,1/z),size=10000)
            elif ds=="webshop":
                rng=np.random.default_rng(seed("20261127|webshop-live-completed-only-v1|"+bb))
                w[1:]=rng.multinomial(n,np.full(n,1/n),size=10000)
            else: raise ValueError("Unexpected live environment")
        basic=(ds=="webshop")
        y=g.label.to_numpy(int)
        fixed=metrics(y,g.fixed_score.to_numpy(),w); adaptive=metrics(y,g.adaptive_score.to_numpy(),w)
        for i,name in enumerate(("AUROC","AUPR")):
            for arm,est in [("fixed",fixed[:,i]),("adaptive",adaptive[:,i]),
                            ("diff_pp",100*(adaptive[:,i]-fixed[:,i]))]:
                result.append((ds,bb,"fixed16",name,arm,n,*limits(est,basic)))
        for comparator in ("fixed12","fixed16"):
            for met in ("generation_tokens","tool_calls"):
                f=w@g[comparator+"_"+met].to_numpy(np.int64); a=w@g["adaptive16_"+met].to_numpy(np.int64)
                result.append((ds,bb,comparator,met,"savings_percent",n,*limits(100*(1-a/f),basic)))
    out=pd.DataFrame(result,columns="dataset backbone comparison metric statistic n estimate lower upper".split())
    return audit(out,ref,["dataset","backbone","comparison","metric","statistic"],
                 ["n","estimate"]+(["lower","upper"] if intervals else []))


def audit(out,ref,keys,cols):
    r=ref.set_index(keys).sort_index(); o=out.set_index(keys).sort_index()
    if not r.index.is_unique or not o.index.is_unique: raise ValueError("Repeated comparison key")
    pd.testing.assert_index_equal(o.index,r.index)
    for col in cols:
        np.testing.assert_allclose(o[col],r[col],rtol=0,atol=2e-10,equal_nan=True,err_msg=col)
    return o.reset_index()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--section",choices=("recent","live"),required=True)
    cli.add_argument("--intervals",action="store_true",help="Recompute the publication's paired confidence limits")
    cli.add_argument("--method",help="Restrict recent comparisons to a single released adaptation")
    cli.add_argument("--budgets",type=int,nargs="+",help="Restrict recent comparisons to these caps")
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--output",type=Path,help="Optional new CSV; existing files are not overwritten")
    args=cli.parse_args()
    if args.section=="live" and (args.method or args.budgets): cli.error("--method and --budgets apply only to recent")
    out=(live(args.data,args.intervals) if args.section=="live" else recent(args.data,args.intervals,args.method,args.budgets))
    if args.output: out.to_csv(args.output,index=False,mode="x")
    else: print(out.to_string(index=False))
    print(f"Verified {len(out)} rows against frozen reference values; intervals={'recomputed' if args.intervals else 'not requested'}.")


if __name__=="__main__":
    main()
