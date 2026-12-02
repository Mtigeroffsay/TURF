"""Appendix R: change only the DBBench target; replay Tables 75, 76 and 77."""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from replay import read, metrics, limits, audit
import pandas as pd


def run(root,intervals):
    bmk=root/"benchmark"; supp=root/"support"
    labels=read(supp/"db_relabel.csv.gz")
    lab=np.where(labels.official_successes.eq(8),labels.first_success,labels.official_successes.gt(8))
    labels["majority_correctness"]=1-lab.astype(int)
    if labels.official_successes.eq(8).sum()!=33 or labels.archived.ne(labels.majority_correctness).sum()!=141:
        raise ValueError("Official-flag tie/label counts do not match the sensitivity protocol.")
    buckets=read(supp/"db_bucket_scores.csv.gz")
    ref=read(supp/"db_majority_reference.csv")
    with np.load(bmk/"paired_draws.npz",allow_pickle=False) as f: w0=f["dbbench"]
    w=np.ones((1,w0.shape[1]),dtype=np.int32)
    if intervals: w=np.concatenate((w,w0.astype(np.int32)))
    columns=[tuple(x) for x in json.loads((bmk/"schema.json").read_text())["columns"]]
    sums=defaultdict(list)
    for cell,g in labels.groupby("cell"):
        with np.load(bmk/(cell+".npz"),allow_pickle=False) as arr:
            g=g.set_index("task").loc[arr["task"]].reset_index()
            np.testing.assert_array_equal(g.archived,arr["failure"])
            base=arr["score"]
        for b in [2,3,4,6,8,12,16]:
            pair=buckets.loc[buckets.cell.eq(cell)&buckets.budget.eq(b)].set_index("task").loc[g.task]
            pairs={"execution_minus_response":[pair.execution_score,pair.final_response_score]}
            if b in [8,16]:
                pairs["fixed_minus_sgd"]=[base[:,columns.index((m,b))] for m in ("TURF-Fixed","SGD")]
            for comp,(f,s) in pairs.items():
                for group in ("all","read","write"):
                    keep=np.ones(len(g),dtype=bool) if group=="all" else g.route.eq(group).to_numpy()
                    ww=w[:,g.task.to_numpy(int)[keep]]
                    for target in ("archived","majority_correctness"):
                        y=g[target].to_numpy(int)[keep]
                        a=metrics(y,np.asarray(f)[keep],ww); t=metrics(y,np.asarray(s)[keep],ww)
                        sums[group,target,b,comp].append(100*(a-t))
    lookup={key:np.mean(value,axis=0) for key,value in sums.items()}
    rows=[]
    for z in ref.itertuples(index=False):
        caps=[4,6,8,12,16] if z.budget=="mean_4_6_8_12_16" else [int(z.budget)]
        vals=np.mean([lookup[z.subset,z.target,b,z.comparison] for b in caps],axis=0)
        size=len(labels) if z.subset=="all" else labels.route.eq(z.subset).sum()
        rows.append((z.subset,z.target,z.budget,z.comparison,z.metric,size,*limits(vals[:,int(z.metric=="AUPR")],True)))
    out=pd.DataFrame(rows,columns=ref.columns)
    return audit(out,ref,["subset","target","budget","comparison","metric"],
                 ["n","delta_pp"]+(["lo_pp","hi_pp"] if intervals else []))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path(__file__).resolve().parents[1]/"data")
    parser.add_argument("--intervals",action="store_true");parser.add_argument("--output",type=Path)
    args=parser.parse_args();result=run(args.data,args.intervals)
    if args.output: result.to_csv(args.output,index=False,mode="x")
    else: print(result.to_string(index=False))
    print(f"Verified {len(result)} table entries; intervals={'recomputed' if args.intervals else 'not requested'}.")
