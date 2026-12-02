"""Public numerical regression fixtures for all fifteen paper baselines.

Expected values were frozen after comparison with the original implementations.
The tests run without the original repository, model downloads, or task data.
"""

import numpy as np
import pytest

from turf import baselines as b


def distance(left, right):
    return 0. if left == right else (1+abs(len(left)-len(right)))/(1+max(len(left), len(right)))


def rouge(left, right):
    return 1.-distance(left, right)


def fixtures():
    candidates = [b.ResponseCandidate(t, p, p/n) for t, p, n in (
        ('yes', -.2, 2), ('yes', -.3, 3), ('no', -1.2, 2), ('perhaps', -1.5, 3))]
    nli = np.random.default_rng(514).dirichlet([1., 1.2, 1.5], size=(4, 4))
    for i in range(4):
        nli[i, i] = [0., 0., 1.]
    steps = []
    for i in (1, 2):
        metadata = [dict(token_logprob_sum=c.sequence_logprob-.1*i, token_count=3,
                         decision_token_logprob_sum=c.sequence_logprob, decision_token_count=3,
                         reasoning_token_logprob_sum=-.2*i, reasoning_token_count=2) for c in candidates]
        steps.append(b.TDPStepRecord(
            index=i, realized_decision='yes', sampled_decisions=[c.text for c in candidates],
            uncertainty_measurements={'pe': .2*i},
            metadata=dict(chosen_output_index=0, sampled_output_metadata=metadata,
                          chosen_output_metadata=metadata[0], thought='consider alternatives',
                          observation='retrieved relevant facts' if i % 2 else ''),
        ))
    return candidates, nli, b.TrajectoryDependentDecisionProcess('0', 'Synthetic question', steps, 'yes')


def test_all_thirteen_final_baselines_frozen_values():
    candidates, nli, _ = fixtures()
    actual = b.score_final_response_set(candidates, distance_fn=distance)
    actual.update(b.score_native_final_response_set(candidates, rouge_similarity_fn=rouge,
                                                     nli_probabilities=nli))
    expected = {
        'LS-Final': .5, 'Degree-Final': 1.5, 'PE-Final': .8,
        'PPL-Final': 1.4202954768104832, 'SE-Final': .7518677799754764,
        'SD-Final': .19422198419809314, 'SentSAR-Final': -6.766176106726195,
        'SNNE-Final': -2.05268195021447, 'SGD-Final': -.3745678990085066,
        'KLE-Final': .9216195597110964, 'EigV-Final': 1.94211412197079,
        'CoCoA-MaxProb-Final': .07145105039018505, 'CoCoA-PPL-Final': .03751031437835615,
    }
    assert set(actual) == set(b.PAPER_FINAL_METHODS)
    assert actual == pytest.approx(expected, abs=1e-12)


def test_all_thirteen_stepagg_baselines_frozen_values():
    candidates, nli, trajectory = fixtures()
    added = b.score_step_response_set(candidates, primary_index=2,
                                     rouge_similarity_fn=rouge, nli_probabilities=nli)
    assert added == pytest.approx({
        'SNNE-StepAgg': -2.05268195021447, 'EigV-StepAgg': 1.94211412197079,
        'CoCoA-MaxProb-StepAgg': .3760200128472324, 'CoCoA-PPL-StepAgg': .2427796925619202,
        'KLE-StepAgg': .9216195597110964, 'SGD-StepAgg': -.3745678990085066,
    }, abs=1e-12)
    expected = {'pe': .95, 'ls': .5, 'ppl': 1.1239008649356852, 'se': .9018677799754764,
                'deg': 1.5, 'sd': .07796000275730663, 'sentsar': -6.616176106726195}
    actual = {name: b.compute_tdp_baseline(trajectory, name, distance_fn=distance,
                                          fallback_strategy=None) for name in expected}
    assert actual == pytest.approx(expected, abs=1e-12)
    assert len(actual)+len(added) == len(b.PAPER_STEPAGG_METHODS) == 13


def test_uprop_and_saup_frozen_values():
    _, _, trajectory = fixtures()
    decisions = ['Search[first]', 'Lookup[facts]', 'Finish[yes]']
    samples = [[v, v+' alternative'] for v in decisions]
    assert b.compute_tdp_uprop([.5, .75, 1.25], decisions, samples,
                               distance_fn=distance) == pytest.approx(.8439192393368264, abs=1e-12)
    assert b.compute_saup_diagnostics(trajectory, distance_fn=distance,
                                      uncertainty_key='pe').score == pytest.approx(.6164529711813451, abs=1e-12)
    assert set(b.PAPER_BASELINE_FAMILIES) == {
        'SNNE', 'EigV', 'CoCoA-MaxProb', 'CoCoA-PPL', 'KLE', 'PE', 'SentSAR',
        'Degree', 'SE', 'SD', 'LS', 'PPL', 'SGD', 'UProp', 'SAUP',
    }


def test_missing_likelihood_is_not_silently_invented():
    values = [b.ResponseCandidate('yes'), b.ResponseCandidate('no')]
    scores = b.score_final_response_set(values, distance_fn=distance)
    assert scores['PE-Final'] is scores['PPL-Final'] is scores['SE-Final'] is None
    assert scores['LS-Final'] is not None
    assert b.aggregate_step_scores([])['SNNE-StepAgg'] is None
