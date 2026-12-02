"""Recompute both policies before reading the matched labels and reference scores."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/"src"))
from turf.core import BUDGETS, decisions, lengths_at, selected_scores


def replay(data):
    schema = json.loads((data/"benchmark/schema.json").read_text())
    cols = [tuple(v) for v in schema["columns"]]
    checked = matched = native = 0
    peak = 0.
    for cell in schema["cells"]:
        with np.load(data/"prefixes"/(cell+".npz"),allow_pickle=False) as f:
            tasks = f["task"]
            gate, h, count = f["available"], f["semantic"], f["count"]
            accept = decisions(f["count_matches"], f["anchor_affinity"], gate)
            output = []
            for ix,b in enumerate(BUDGETS):
                for policy, used in (("Fixed",np.full(len(tasks),b)),("Adaptive",lengths_at(accept,b))):
                    scores = selected_scores(count[0 if len(count)==1 else ix],h,gate,used,
                                             webshop=cell.startswith("webshop-"))
                    output.append((cols.index(("TURF-"+policy,b)),used,scores["rank"]))
        # Scoring is over the native reference population at the cap. Only now match evaluation IDs.
        with np.load(data/"targets"/(cell+".npz"),allow_pickle=False) as target, np.load(
                data/"benchmark"/(cell+".npz"),allow_pickle=False) as benchmark:
            np.testing.assert_array_equal(tasks,target["task"])
            index = {int(t):i for i,t in enumerate(tasks)}
            select = [index[int(t)] for t in benchmark["task"]]
            assert set(tasks[target["shared"]]) == set(benchmark["task"])
            np.testing.assert_array_equal(target["failure"][select],benchmark["failure"])
            for j,used,scores in output:
                np.testing.assert_array_equal(used[select],benchmark["trajectories"][:,j])
                error = np.max(abs(scores[select]-benchmark["score"][:,j]))
                peak = max(peak,float(error))
                np.testing.assert_allclose(scores[select],benchmark["score"][:,j],atol=1e-13,rtol=0)
                checked += len(select)
            native += len(tasks)
            matched += len(select)
    assert (len(schema["cells"]),native,matched,checked)==(36,7047,6854,95956)
    return dict(settings=36,reference_records=native,matched_records=matched,policy_scores_verified=checked,
                maximum_absolute_score_difference=peak,all_selected_lengths_identical=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE/"data")
    print(json.dumps(replay(p.parse_args().data),indent=2))
