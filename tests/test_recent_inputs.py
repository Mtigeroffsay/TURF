"""Synthetic, label-free tests for adapters that accept native scorer outputs."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from recent_inputs import equivalence_flag, mean_prefix, observation_nll, ter_prefix


class RecentInputsTests(unittest.TestCase):
    def test_observations_sum_then_average_rollouts(self):
        first = observation_nll([[-1., -2.], [], [-4.]])
        second = observation_nll([[-.5]])
        self.assertEqual(first, 7.)
        self.assertEqual(mean_prefix([first, second, None], 2), 3.75)
        self.assertIsNone(mean_prefix([first, second, None], 3))
        self.assertIsNone(observation_nll([[-1.], None]))
        self.assertIsNone(observation_nll([[]]))
        self.assertIsNone(observation_nll([[float("nan")]]))
        self.assertIsNone(mean_prefix([], 2))

    def test_ter_uses_anchor_no_self_no_confidence_weight(self):
        flags = [equivalence_flag('{"equivalent":true,"confidence":0}'),
                 equivalence_flag('{"equivalent":false,"confidence":1}'), None]
        self.assertEqual(ter_prefix(flags, 2), 0.)
        self.assertEqual(ter_prefix(flags, 3), .5)
        self.assertIsNone(ter_prefix(flags, 4))
        self.assertIsNone(ter_prefix([], 2))
        with self.assertRaises(ValueError):
            ter_prefix([], 1)

    def test_invalid_judgment_is_not_a_disagreement(self):
        for raw in ['prose', '{"equivalent":1,"confidence":0.9}',
                    '{"equivalent":true,"confidence":NaN}',
                    '{"equivalent":true,"confidence":true}',
                    '{"equivalent":true,"confidence":0.9,"confidence":0.1}',
                    '{"equivalent":true,"confidence":0.5,"explanation":"x"}']:
            self.assertIsNone(equivalence_flag(raw))
