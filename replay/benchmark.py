"""Replay the four-environment paper benchmark from de-identified frozen score arrays."""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIXED, ADAPTIVE = "TURF-Fixed", "TURF-Adaptive"
BUDGETS = [2, 3, 4, 6, 8, 12, 16]
COMMON = "common_2_3_4_6_8_12"


def point(y, ends):
    """AUROC (half credit for ties) and AP, in descending risk order."""
    p = np.cumsum(y, dtype=np.int64)[ends]
    n = (np.arange(1, len(y) + 1)[ends] - p)
    if p[-1] == 0 or n[-1] == 0:
        raise ValueError("AUROC is undefined in a single-class setting")
    dp = np.diff(p, prepend=0)
    dn = np.diff(n, prepend=0)
    return np.array([np.sum(dn * (2*p-dp)) / (2*p[-1]*n[-1]),
                     np.sum(dp*p/(p+n))/p[-1]])


def engine(tmp):
    lib = Path(tmp) / "weighted_metrics.so"
    subprocess.run([os.environ.get("CXX","c++"),"-O3","-std=c++17","-fPIC","-shared",
                    str(HERE/"metric.cpp"),"-o",str(lib)],check=True)
    fn = ct.CDLL(str(lib)).bootstrap_metric
    def ptr(t,n):
        return np.ctypeslib.ndpointer(dtype=t,ndim=n,flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_int]*3 + [ptr(np.uint16,2),ptr(np.int32,1),ptr(np.uint8,1),
                                  ptr(np.uint8,1),ptr(np.float64,2)]
    fn.restype = None
    return fn


def basic(est, draws):
    return 2*est - np.quantile(draws,[.975,.025],axis=0)


def calculate(data, out, fn=None, verify=True):
    data, out = Path(data), Path(out)
    config = json.loads((data/"schema.json").read_text())
    columns = [tuple(pair) for pair in config["columns"]]
    cells, methods = config["cells"], config["methods"]
    dmax, nsettings = config["draws"], len(cells)
    if (dmax, nsettings) != (5000,36) or len(columns)!=114:
        raise ValueError("Unexpected benchmark schema")
    with np.load(data/"paired_draws.npz",allow_pickle=False) as w:
        weights = {ds:w[ds] for ds in config["environments"]} if fn else {}
    boot = defaultdict(lambda: np.zeros((dmax,2)))
    bands = defaultdict(lambda: np.zeros((dmax,2)))
    lens = defaultdict(lambda: np.zeros(dmax))
    metrics = []
    record_count = 0
    for cell in cells:
        ds, bb, seed = cell.split("-")
        with np.load(data/(cell+".npz"),allow_pickle=False) as f:
            ids, y = f["task"], f["failure"]
            scores, costs = f["score"], f["trajectories"]
        n = len(ids)
        assert (n, len(columns)) == scores.shape == costs.shape
        assert len(set(ids)) == n and set(y) == {0,1}
        assert np.isfinite(scores).all() and np.isfinite(costs).all()
        record_count += n
        if fn:
            W = weights[ds]
            assert W.ndim == 2 and W.shape[0] == dmax and min(ids)>=0 and max(ids)<W.shape[1]
            restricted = W[:,ids].astype(float)
            denominators = restricted.sum(axis=1)
        for j,(m,b) in enumerate(columns):
            score = scores[:,j]
            order = np.argsort(-score,kind="stable")
            ends = np.r_[np.diff(score[order]) != 0, True]
            y_sorted = np.ascontiguousarray(y[order])
            auc, ap = point(y_sorted, ends)
            metrics.append((cell,ds,bb,seed,b,m,n,int(y.sum()),auc,ap,costs[:,j].mean()))
            if fn:
                draws = np.empty((dmax,2))
                fn(dmax,W.shape[1],n,W,np.ascontiguousarray(ids[order],dtype=np.int32),
                   y_sorted,ends.astype(np.uint8),draws)
                if not np.isfinite(draws).all():
                    raise ValueError(f"Degenerate resample: {cell} {m} {b}")
                boot[m,b] += draws/nsettings
                if m in (FIXED,"SGD"):
                    bands[ds,bb,m,b] += draws/3.
                if m==ADAPTIVE:
                    lens[b] += np.einsum("ij,j->i",restricted,costs[:,j], optimize=False)/denominators/nsettings
    assert record_count==config["records"]==6854 and record_count*len(columns)==config["score_rows"]
    c = pd.DataFrame(metrics,columns="cell dataset backbone seed budget method n failures auroc ap mean_trajectories".split())
    macro = c.groupby(["method","budget"],as_index=False).agg(
        auroc=("auroc","mean"),ap=("ap","mean"),mean_trajectories=("mean_trajectories","mean"),
        n=("n","sum"),settings=("cell","nunique"),failures=("failures","sum"))
    idx = macro.set_index(["method","budget"])
    assert macro.n.eq(6854).all() and macro.settings.eq(36).all()
    per = c.groupby(["dataset","backbone","method","budget"],as_index=False).agg(
        auroc=("auroc","mean"),ap=("ap","mean"),mean_trajectories=("mean_trajectories","mean"),n=("n","sum"),seeds=("seed","nunique"))
    assert per.seeds.eq(3).all()
    contrasts,averages,sampling,figure_bands = [],[],[],[]
    sets = {str(b):[b] for b in BUDGETS} | {COMMON:BUDGETS[:-1], "fullgrid_4_6_8_12_16":[4,6,8,12,16]}
    for name,bs in sets.items():
        eligible = [m for m in methods if all((m,b) in idx.index for b in bs)]
        points = {m:idx.loc[[(m,b) for b in bs],["auroc","ap"]].mean().to_numpy() for m in eligible}
        for m,p in points.items():
            averages.append((name,m,*p))
        if fn:
            simulations = {m:np.mean([boot[m,b] for b in bs],axis=0) for m in eligible}
            for left,right in [(ADAPTIVE,FIXED)]+[(a,m) for a in [FIXED,ADAPTIVE] for m in eligible if m not in [FIXED,ADAPTIVE]]:
                effect = 100*(points[left]-points[right])
                lo,hi = basic(effect,100*(simulations[left]-simulations[right]))
                for i, metric in enumerate(["auroc","ap"]):
                    contrasts.append((name,left,right,metric,effect[i],lo[i],hi[i],record_count,nsettings,dmax))
    for b in BUDGETS:
        length = idx.at[(ADAPTIVE,b),"mean_trajectories"]
        saving = 100*(1-length/b)
        lim = list(basic(saving,100*(1-lens[b]/b))) if fn else []
        sampling.append((b,length,saving,*lim))
    results = {
        "cells":c,"macro":macro,"figure_points":per,
        "budget_averages":pd.DataFrame(averages,columns=["budgets","method","auroc","ap"]),
        "sampling":pd.DataFrame(sampling,columns=["budget","mean_adaptive_n","saved_pct"]+(["lo_pct","hi_pct"] if fn else [])),
    }
    if fn:
        for ds,bb,m,b in sorted(bands):
            pt = per.set_index(["dataset","backbone","method","budget"]).loc[(ds,bb,m,b),["auroc","ap"]].to_numpy()
            lo,hi = np.clip(basic(pt,bands[ds,bb,m,b]),0,1)
            for i, met in enumerate(("auroc","ap")):
                figure_bands.append((ds,bb,m,b,lo[i],hi[i],met))
        results["figure_bands"] = pd.DataFrame(figure_bands,columns="dataset backbone method budget lo_95 hi_95 metric".split())
        results["paired_intervals"] = pd.DataFrame(contrasts,columns="budgets left right metric delta_pp lo_pp hi_pp n settings paired_draws".split())
    if verify:
        for name, keys in [("macro",["method","budget"]),("sampling",["budget"]),
                ("budget_averages",["budgets","method"]),("figure_points",["dataset","backbone","method","budget"]),
                ("paired_intervals",["budgets","left","right","metric"]),
                ("figure_bands",["dataset","backbone","method","budget","metric"])]:
            if name not in results: continue
            actual = results[name].set_index(keys).sort_index()
            target = pd.read_csv(data/"expected"/(name+".csv"),float_precision="round_trip").set_index(keys).sort_index()
            pd.testing.assert_index_equal(actual.index,target.index)
            for col in actual.columns:
                np.testing.assert_allclose(actual[col],target[col],rtol=0,atol=3e-10,err_msg=f"{name}.{col}")
    out.mkdir(parents=True,exist_ok=True)
    for name,frame in results.items(): frame.to_csv(out/(name+".csv"),index=False)
    avg = results["budget_averages"].query("budgets == @COMMON").sort_values("auroc",ascending=False).set_index("method")
    order = [FIXED,ADAPTIVE]+[m for m in avg.index if m not in [FIXED,ADAPTIVE]]
    table = []
    for m in order:
        table.append([m]+[("/".join(f"{v:.3f}" for v in idx.loc[(m,b),["auroc","ap"]])
                        if (m,b) in idx.index else "—") for b in BUDGETS])
    pd.DataFrame(table,columns=["method"]+[f"B={b}" for b in BUDGETS]).to_csv(out/"table2.csv",index=False)
    diff = (avg.loc[FIXED,["auroc","ap"]]-avg.loc["SGD",["auroc","ap"]])*100
    print(f"Fixed minus SGD over the six common budgets: {diff.iloc[0]:+.2f} AUROC / {diff.iloc[1]:+.2f} AUPR pp")
    print(f"Adaptive vs Fixed at cap 16: {sampling[-1][2]:.2f}% fewer trajectories")
    if verify: print("Verified all computed benchmark outputs against the frozen reference CSVs.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=HERE.parent/"data"/"benchmark")
    p.add_argument("--out",type=Path,required=True,help="directory for regenerated outputs")
    p.add_argument("--intervals",action="store_true",help="also compute the 5,000 paired bootstrap draws (requires a C++17 compiler)")
    a=p.parse_args()
    if a.intervals:
        with tempfile.TemporaryDirectory(prefix="turf-metrics-") as tmp:
            calculate(a.data,a.out,engine(tmp))
    else: calculate(a.data,a.out)


if __name__=="__main__":
    main()
