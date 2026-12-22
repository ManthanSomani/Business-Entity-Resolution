import unittest
from er.metrics import entity_score, evaluate


class MetricTests(unittest.TestCase):
    def test_hand_computed_cases(self):
        self.assertEqual(entity_score([], []), 1)
        self.assertEqual(entity_score([], ['X']), 0)
        self.assertEqual(entity_score(['A'], []), 0)
        self.assertEqual(entity_score(['A', 'B'], ['A', 'B']), 1)
        self.assertAlmostEqual(entity_score(['A', 'B'], ['A']), 5 / 6)
        self.assertAlmostEqual(entity_score(['A', 'B'], ['A', 'B', 'C']), 5 / 7)

    def test_macro_includes_missing_predictions_and_singletons(self):
        result = evaluate({'1': {'A', 'B'}, '2': set(), '3': {'C'}}, {'1': {'A'}})
        self.assertAlmostEqual(result['macro_f0_5'], (5 / 6 + 1) / 3)
        self.assertEqual(result['false_negative_links'], 2)

    def test_extra_entities_rejected(self):
        with self.assertRaises(ValueError):
            evaluate({'1': set()}, {'other': set()})


if __name__ == '__main__':
    unittest.main()
