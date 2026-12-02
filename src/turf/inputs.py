"""Project archived tool-agent rollouts to observable inputs; never read correctness labels."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np

from . import dbbench, os_buckets, webshop_buckets as ws
from .core import ENVIRONMENTS, Record
from .texts import terminal_response, trajectory_rate, question_conditioned
from .webshop import progress_text


def _object(tdp):
    return SimpleNamespace(**{**tdp, 'metadata':tdp.get('metadata',{}), 'final_answer':tdp.get('final_answer'),
        'steps':[SimpleNamespace(**{**s,'metadata':s.get('metadata',{}),
                                   'realized_decision':s.get('realized_decision',s.get('action',''))})
                 for s in tdp.get('steps',[])]})


def project(dataset, sample_id, trajectories):
    """Take a prefix of one task; derive bucket, surprisal and two text surfaces per rollout."""
    if dataset not in ENVIRONMENTS or not 1 <= len(trajectories) <= 16:
        raise ValueError("invalid environment or prefix length")
    query = trajectories[0]['prompt']
    request = ws.instruction({},trajectories[0]) if dataset == 'webshop' else None
    outcomes,rates,native,scoring = [],[],[],[]
    patterns = {}
    for tdp in trajectories:
        observed = _object(tdp)
        if dataset == 'webshop':
            if tdp['prompt'] != query:
                raise ValueError("WebShop: the literal request/ceiling must be fixed over rollouts")
            bucket = ws._webshop_prediction_outcome_bucket(observed)
            purchase = ws.parse_purchase(bucket)
            if purchase is not None:
                if purchase not in patterns:
                    title,price = ws.product_metadata(tdp,purchase[0])
                    patterns[purchase] = 'purchase:pattern:'+ws.signatures(request,title,price,purchase[1])[1]
                bucket = patterns[purchase]
        elif dataset == 'os':
            spec = observed.metadata.get('os_canonical_spec')
            bucket = os_buckets._prediction_only_outcome_bucket(observed,
                    spec=os_buckets._OSCanonicalSpec(**spec) if spec else None)
        elif dataset == 'dbbench':
            bucket = dbbench._dbbench_tdp_outcome_bucket(observed)
        else:
            bucket = ' '.join(str(observed.final_answer or '').strip().split()).casefold() or '<no-answer>'
        outcomes.append(bucket)
        rates.append(trajectory_rate(tdp))
        source = terminal_response(tdp)
        text = source['text'] if source else None
        native.append(text)
        scoring.append(progress_text(tdp,text) if dataset == 'webshop' else text)
    return dict(sample_id=sample_id, question=query, outcomes=outcomes, rates=rates,
                native_texts=native, scoring_texts=scoring)


def from_cache(features, lookup):
    """Assemble one offline Record. lookup(left,right) returns C,N,E for exact conditioned strings.

    For a deployment that needs to save inference, stop incrementally using native
    anchor pairs first; compute score pairs only at the selected length. This
    helper is for offline replay on already cached evidence, not a cost simulator.
    """
    native = features['native_texts']
    score = features['scoring_texts']
    valid = [v is not None for v in native]
    n = next((i for i,ok in enumerate(valid) if not ok),len(valid))
    if len(score) != len(native) or any(not isinstance(v,str) or not v.strip() for v in score[:n]):
        raise ValueError("eligible prefixes require a scoring text per rollout")
    question = features['question']
    old,new = [[question_conditioned(question,v) for v in group[:n]] for group in (native,score)]
    h = []
    p = np.zeros((n,n,3),float) if n >= 2 else None
    if p is not None:
        for j in range(1,n):
            h.append(min(lookup(old[0],old[j])[2],lookup(old[j],old[0])[2]))
        for i,t in enumerate(new):
            for j,u in enumerate(new):
                if i != j:
                    p[i,j] = lookup(t,u)
    return Record(features['sample_id'],features['outcomes'],features['rates'],valid,h,p)
