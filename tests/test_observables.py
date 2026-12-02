"""Synthetic evaluation-only test cases; runnable without external benchmarks."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"replay"))
from observables import (benchmark_failure, committed_db_answer, dbbench_failure, gaia_failure,
                         gaia_selected_answer, official_flag_failure)


class EvalTargetTests(unittest.TestCase):
    def test_flags(self):
        self.assertEqual(official_flag_failure([False,True]*8),1)
        self.assertEqual(official_flag_failure([True,False]*8),0)
        self.assertEqual(official_flag_failure([None]*15+[False]),1)
        self.assertIsNone(official_flag_failure([None]*16))
        self.assertEqual(benchmark_failure(official_flag_failure([None]*16)),1)
        self.assertEqual(benchmark_failure(official_flag_failure([True]*16)),0)
        for vals in ([False]*15,[1]*16):
            with self.assertRaises(ValueError): official_flag_failure(vals)

    def test_db_any_success_for_modal_answer(self):
        ts = [{"final_answer":a} for a in [" foo ","bar"]*8]
        self.assertEqual(dbbench_failure(ts,[False,True]*8),1)
        self.assertEqual(dbbench_failure(ts,[True]+[False]*15),0)
        self.assertIsNone(dbbench_failure(ts,[None,False]*8))
        self.assertIsNone(dbbench_failure([{"final_answer":""}]*16,[False]*16))
        self.assertEqual(committed_db_answer({"final_answer":None,"metadata":{
            "hard_finalization":{"answer":"1.0"}, "result":{"answer":"1"}}}),"1.0")

    def test_gaia_modal_checker(self):
        ts = [" New   York ","ROME","new york","Rome"]*4
        self.assertEqual(gaia_selected_answer(ts),"New York")
        self.assertEqual(gaia_failure(ts,"New York",lambda ans,truth: ans==truth),0)
        self.assertEqual(gaia_failure([""]*16,"Paris",lambda ans,truth: ans==truth),1)


if __name__=="__main__":
    unittest.main()
