import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"replay"))
from validate_pool import check, digest, sha

class PoolTests(unittest.TestCase):
    def setUp(self):
        self.goal={"instruction_text":"buy a red umbrella, and price lower than 20.00 dollars","price_upper":20.0}
        self.store="1"*64; contract="2"*64; self.primary=[]; self.n4=[]
        prompt="WebShop [SEP] Instruction: [SEP] "+self.goal["instruction_text"]+" [SEP] Search"
        binding={"task_id":0,"goal_sha256":digest(self.goal),"catalog_sha256":self.store,
                 "contract_sha256":contract,"ceiling":20.0,"prompt_sha256":sha(prompt.encode())}
        cost={"model_manifest_sha256":"4"*64,"model_revision":"fixture"}
        for i in range(16):
            req={"fixture":i}; context={"sampling_request":req,"request_sha256":digest(req)}
            likelihood={"token_count":1,"token_logprob_sum":-.2}
            msg={"content":"fixture action"}
            meta={"chosen_output_index":0,"sampled_messages":[msg],"raw_assistant_message":msg,
                  "sampled_output_metadata":[{**likelihood,"raw_response_content":"fixture",
                                              "frozen_archive_sampling":context}]}
            step={"metadata":meta,"sampled_decisions":["fixture action"],"realized_decision":"fixture action"}
            payload={"cost":cost,"binding":binding,"tdp":{"prompt":prompt,"steps":[step],
                       "metadata":{"trajectory_index":i,"task_index":0,"per_step_samples":1}},
                     "reset_receipts":[{"prompt_sha256":binding["prompt_sha256"],"session_id":i}],
                     "native_terminal":{"binding":binding,"session_id":i}}
            e={"phase":"trajectory","slot":["gemma3",101,0,i],"contract_sha256":contract,
               "payload":payload,"payload_sha256":digest(payload)}
            self.primary.append(e)
            if i<12:
                a={**cost,"environment_calls":0,"original_trajectory_payload_sha256":digest(payload),
                   "candidate_steps":[{"step":0,"status":"raw_batch_returned",
                                       "original_sample_request_sha256":digest(req),
                                       "candidates":[{"parsed":msg,"raw":{"metadata":likelihood,"output":"fixture"}} for _ in range(3)]}]}
                self.n4.append({**e,"phase":"n4","payload":a,"payload_sha256":digest(a)})

    def test_n1_all_n4_prefix_no_new_execution(self):
        self.assertEqual(check(self.primary,self.goal,self.store)["primary_rollouts"],16)
        self.assertEqual(check(self.primary,self.goal,self.store,sidecars=self.n4,budget=12)["same_context_candidate_steps_checked"],12)
        with self.assertRaises(ValueError):check(self.primary,self.goal,self.store,sidecars=self.n4,budget=16)

    def test_request_catalog_order_ceiling(self):
        for rows,goal,store in [(self.primary[:-1],self.goal,self.store),(list(reversed(self.primary)),self.goal,self.store),
                (self.primary,self.goal,"5"*64),(self.primary,{**self.goal,"price_upper":19},self.store),
                (self.primary,{**self.goal,"instruction_text":self.goal["instruction_text"].replace("red","blue")},self.store)]:
            with self.assertRaises(ValueError):check(rows,goal,store)

    def test_reject_bad_sidecar_even_if_its_hash_is_valid(self):
        a=self.n4[0]; a["payload"]["candidate_steps"][0]["candidates"][2]["raw"]["output"]=""
        a["payload_sha256"]=digest(a["payload"])
        with self.assertRaisesRegex(ValueError,"unscorable"):
            check(self.primary,self.goal,self.store,sidecars=self.n4,budget=12)

if __name__=="__main__":
    unittest.main()
