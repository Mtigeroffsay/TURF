"""Synthetic checks of observable projection, prefix allocation and scoring; no model or network."""
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from turf import core
from turf.inputs import project, from_cache
from turf.texts import terminal_response
from turf.webshop import progress_text


def example(answer="004", metadata=None):
    return dict(prompt="What was returned?", final_answer=answer, metadata=metadata or {}, steps=[
        dict(realized_decision="end", metadata={"chosen_output_metadata": {
            "decision_token_logprob_sum": -3., "decision_token_count": 2,
            "token_logprob_sum": -4., "token_count": 4}})])


class CoreTests(unittest.TestCase):
    def test_observable_adapters(self):
        a = example(metadata={"semantic_postprocessing_applies": True,"semantic_answer":"4"})
        self.assertEqual(project("dbbench","d",[a])["outcomes"], ["answer:4"])
        a = example(metadata={"os_canonical_spec":{"mode":"integer","source":"schema"}})
        self.assertEqual(project("os","o",[a])["outcomes"], ["answer:4"])
        g = project("gaia","g",[example("  North  WEST "),example("")])
        self.assertEqual(g["outcomes"],["north west","<no-answer>"])
        self.assertEqual(g["native_texts"],["North  WEST","end"])
        self.assertEqual(g["rates"], [1.,1.])
        bad = example(metadata={"hard_finalization":{}})
        self.assertEqual(terminal_response(bad)["text"], "end")
        del bad["steps"][0]["metadata"]["chosen_output_metadata"]["decision_token_count"]
        self.assertIsNone(terminal_response(bad))

    def test_webshop_summary_is_linked_to_the_chosen_action(self):
        msg={"role":"assistant","tool_calls":[{"function":{"name":"click_action",
                                                             "arguments":{"value":"buy now"}}}]}
        dec='Tool: click_action({"value":"buy now"})'
        w=example("click[buy now]",{"status":"completed"})
        w["steps"]=[dict(realized_decision=dec,sampled_decisions=[dec],
                         metadata=dict(chosen_output_index=0,sampled_messages=[msg],raw_assistant_message=msg))]
        self.assertEqual(progress_text(w,"click[buy now]"),"Ended on a completed Buy Now action.")
        w["steps"][0]["metadata"]["chosen_output_index"]=1
        self.assertEqual(progress_text(w,"click[buy now]"),"click[buy now]")
        with self.assertRaises(ValueError):
            project("webshop","w",[w,{**w,"prompt":"different request"}])

    def test_conditioned_cache_and_spectral_entropy(self):
        calls=[]
        def lookup(left,right):
            calls.append((left,right))
            return [0.,0.,1.] if left==right else [1.,0.,0.]
        r=from_cache(dict(sample_id="x",question="Q",outcomes=["a","b"],
                          rates=[1.,0.],native_texts=["BUY","BUY"],scoring_texts=["one","two"]),lookup)
        self.assertEqual(r.anchor_affinity,[1.])
        self.assertEqual(set(calls),{("Q BUY","Q BUY"),("Q one","Q two"),("Q two","Q one")})
        self.assertAlmostEqual(core.spectral_risk(r.score_nli),1.)
        r.score_nli[0,1]=np.nan
        with self.assertRaises(ValueError):
            core.spectral_risk(r.score_nli)

    def test_stops_and_future_information(self):
        valid=np.ones((2,8),bool)
        valid[1,5]=False
        gate=core.prefix_availability(valid)
        events=np.ones_like(gate)
        events[:,:2]=False
        aff=np.zeros(gate.shape); aff[:,2:]=1.
        accept=core.decisions(events,aff,gate)
        np.testing.assert_array_equal(core.lengths_at(accept,8),[5,5])
        self.assertTrue(gate[1,5]); self.assertFalse(gate[1,6])
        aff[:,2:]=0.
        np.testing.assert_array_equal(core.lengths_at(core.decisions(events,aff,gate),8),[8,6])
        r=core.Record("x",["a"]*8,[0.]*8,[False]*8,[],None)
        a=core.score_cell([r],8,environment="gaia",policy="Adaptive")
        self.assertEqual(a["used"][0],5)
        self.assertEqual(a["raw"][0],a["count_raw"][0])
        r=core.Record("x",["a"]*8,[0.]*8,[True]*8,[1.]*7,None)
        with self.assertRaisesRegex(ValueError,"require cached"):
            core.score_cell([r],8,environment="gaia",policy="Adaptive")

    def test_fusion_ranks_available_semantics_only(self):
        c=np.zeros((4,3)); h=c.copy(); g=np.zeros((4,3),bool)
        c[:,2]=[0.,1.,1.,2.]; h[:,2]=[1.,0.,np.nan,0.]; g[:,2]=[1,1,0,1]
        result=core.selected_scores(c,h,g,[2]*4)
        np.testing.assert_allclose(result["rank"],[(.125+5/6)/2,(.5+1/3)/2,.5,(.875+1/3)/2])
        np.testing.assert_allclose(result["raw"],[.5,.5,1.,1.])
        self.assertTrue(np.isnan(result["semantic_raw"][2]))
        with self.assertRaises(ValueError):
            core.selected_scores(c,h,np.ones((4,3)),[2]*4)


if __name__ == "__main__":
    unittest.main()
