"""Read-only, offline structural check for one native fixed-request WebShop task pool.

This is not a collector, model client, official evaluator, or verifier for the
separate candidate-enriched and live studies.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from decimal import Decimal

BUDGETS=(2,3,4,6,8,12,16)
PAPER_STORE="9b45e563617cd80838235d044e2bd5647aac080528bbf4fba506d645a53fc160"
HEX=re.compile(r"[0-9a-f]{64}")
INSTRUCTION=re.compile(r"(?:^|\[SEP\])\s*Instruction:\s*\[SEP\]\s*(.*?)\s*\[SEP\]\s*Search",re.S)
PRICE=re.compile(r", and price lower than ([0-9]+(?:\.[0-9]+)?) dollars$")


def need(ok, reason):
    if not ok: raise ValueError(reason)


def sha(raw): return hashlib.sha256(raw).hexdigest()
def digest(j): return sha(json.dumps(j,sort_keys=True,separators=(",",":"),allow_nan=False).encode())


def raw_text(v):
    if isinstance(v,str): return bool(v.strip())
    if not isinstance(v,dict): return False
    if isinstance(v.get("content"),str) and v["content"].strip(): return True
    return any(isinstance(c,dict) and isinstance(c.get("function"),dict) and
               all(isinstance(c["function"].get(k),str) and c["function"][k].strip()
                   for k in ("name","arguments")) for c in (v.get("tool_calls") or []))


def valid_likelihood(m):
    for p in ("", "decision_"):
        score=m.get(p+"token_logprob_sum",m.get("token_logprob_sum"))
        n=m.get(p+"token_count",m.get("token_count"))
        if (type(score) not in (float,int) or not math.isfinite(score) or type(n) is not int
                or n<=0 or score>1e-8 or score/n < -100): return False
    return True


def native(e, phase):
    need(e.get("phase")==phase and digest(e["payload"])==e["payload_sha256"],"phase or content hash differs")
    return e["payload"]


def check_candidates(e, side, steps):
    p=e["payload"]; a=native(side,"n4")
    need(side["slot"]==e["slot"] and side["contract_sha256"]==e["contract_sha256"] and
         a["original_trajectory_payload_sha256"]==e["payload_sha256"] and a["environment_calls"]==0 and
         all(a[k]==p["cost"][k] for k in ("model_revision","model_manifest_sha256")),"candidate sidecar is not bound to the original execution")
    eligible=[i for i,s in enumerate(steps) if not s["metadata"].get("forced_terminal_finish")]
    need(eligible and [r["step"] for r in a["candidate_steps"]]==eligible,"missing or misaligned genuine decisions")
    for r,i in zip(a["candidate_steps"],eligible):
        s=steps[i];m=s["metadata"]
        need(m.get("chosen_output_index")==0 and s["sampled_decisions"]==[s["realized_decision"]] and
             raw_text(s["realized_decision"]) and m["sampled_messages"]==[m["raw_assistant_message"]] and
             len(m["sampled_output_metadata"])==1,"selected response identity differs")
        original=m["sampled_output_metadata"][0]; context=original["frozen_archive_sampling"]
        need(digest(context["sampling_request"])==context["request_sha256"]==r["original_sample_request_sha256"],
             "saved decision context mismatch")
        need(r["status"]=="raw_batch_returned" and len(r["candidates"])==3,"four entries required")
        need(raw_text(m["sampled_messages"][0]) and (raw_text(original.get("raw_response_message"))
             or raw_text(original.get("raw_response_content"))) and valid_likelihood(original),"unusable original choice")
        for c in r["candidates"]:
            need(raw_text(c["raw"]["output"]) and raw_text(c.get("parsed")) and
                 valid_likelihood(c["raw"]["metadata"]),"empty, unparseable, or unscorable alternative")
    return len(eligible)


def check(primary, goal, store_sha=PAPER_STORE, *, sidecars=None, budget=16):
    need(budget in BUDGETS and len(primary)==16,"require a full ordered 16-pool and a supported cap")
    if sidecars is not None:
        need(budget<=12 and len(sidecars)==budget,"N=4 requires one sidecar per rollout through the selected prefix only; maximum B=12")
    instruction=goal["instruction_text"]; ceiling=Decimal(str(goal["price_upper"]))
    price=PRICE.search(instruction)
    need(0<ceiling<=1000000 and (Decimal(price.group(1)) if price else Decimal(1000000))==ceiling,
         "the evaluator price ceiling disagrees with the literal instruction")
    first=primary[0]["slot"][:3]; contract=primary[0]["contract_sha256"]
    need(len(first)==3 and HEX.fullmatch(contract) and HEX.fullmatch(store_sha),"invalid expected identity")
    checked=0
    for i,e in enumerate(primary):
        p=native(e,"trajectory"); t=p["tdp"]; m=t["metadata"]; bind=p["binding"]
        observed=INSTRUCTION.search(t["prompt"])
        need(e["slot"]==[*first,i] and m["trajectory_index"]==i and m["task_index"]==first[2] and
             m["per_step_samples"]==1 and e["contract_sha256"]==contract,"mixed, unordered or nonprimary rollout")
        need(observed and observed.group(1).strip()==instruction and
             bind["task_id"]==first[2] and bind["catalog_sha256"]==store_sha and
             bind["goal_sha256"]==digest(goal) and Decimal(str(bind["ceiling"]))==ceiling and
             bind["contract_sha256"]==contract and bind["prompt_sha256"]==sha(t["prompt"].encode()),
             "task request, catalog, native goal, ceiling or binding mismatch")
        receipt=p["reset_receipts"]; term=p["native_terminal"]
        need(len(receipt)==1 and receipt[0]["prompt_sha256"]==bind["prompt_sha256"] and
             term["binding"]==bind and term["session_id"]==receipt[0]["session_id"],"reset/terminal witnesses do not agree")
        genuine=[s for s in t["steps"] if not s["metadata"].get("forced_terminal_finish")]
        need(len(genuine)<=20 and all(len(s["sampled_decisions"])==1 for s in genuine),"primary step cap or choice count differs")
        if sidecars is not None and i<budget: checked+=check_candidates(e,sidecars[i],t["steps"])
    return {"primary_rollouts":16,"prefix_budget":budget,"same_context_candidate_steps_checked":checked}


def read_slots(path,n):
    out=[]
    for i in range(n):
        with gzip.open(path/f"r{i:02d}"/"result.json.gz","rt",encoding="utf8") as f: out.append(json.load(f))
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--primary",type=Path,required=True,help="one native primary task directory, r00 through r15")
    cli.add_argument("--n4",type=Path,help="optional matching candidate-sidecar task directory")
    cli.add_argument("--budget",type=int,choices=BUDGETS,default=16)
    cli.add_argument("--catalog",type=Path,required=True,help="local frozen native catalog snapshot (not distributed)")
    cli.add_argument("--catalog-sha256",default=PAPER_STORE,help="paper default; use an explicit independent digest for a new acquisition")
    args=cli.parse_args()
    try:
        if args.n4 and args.budget>12: raise ValueError("the strict candidate panel ends at B=12")
        raw=args.catalog.read_bytes()
        need(sha(raw)==args.catalog_sha256,"catalog file hash differs from the expected snapshot")
        pools=read_slots(args.primary,16); task=pools[0]["slot"][2]
        catalog=json.loads(raw)
        need(catalog["seed"]==20261106 and type(task) is int and 0<=task<len(catalog["goals"]),"wrong store seed/task")
        goal=catalog["goals"][task]
        need(goal["asin"] in catalog["product_prices"],"goal product absent from catalog")
        print(json.dumps(check(pools,goal,args.catalog_sha256,sidecars=read_slots(args.n4,args.budget) if args.n4 else None,budget=args.budget)))
    except (KeyError,ValueError,OSError,TypeError,IndexError) as error:
        cli.exit(1,f"Pool check failed: {error}\n")
