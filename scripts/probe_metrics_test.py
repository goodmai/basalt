import unittest

from probe_metrics import evaluate


class ProbeMetricsTests(unittest.TestCase):
    def test_ties_count_half_and_threshold_is_inclusive(self):
        report = evaluate([0, 1, 0, 1], [1, 2, 2, 3], 2)
        self.assertEqual(report, {
            "threshold": 2, "tp": 2, "tn": 1, "fp": 1, "fn": 0,
            "tpr": 1, "fpr": 0.5, "auroc": 0.875,
        })

    def test_uninformative_and_inverted_scores(self):
        self.assertEqual(evaluate([False, True], [0, 0], 1)["auroc"], 0.5)
        self.assertEqual(evaluate([0, 1], [1, 0], 1)["auroc"], 0)

    def test_single_class(self):
        for label, undefined in [(0, "tpr"), (1, "fpr")]:
            result = evaluate([label], [0.2], 0.5)
            self.assertIsNone(result[undefined])
            self.assertIsNone(result["auroc"])

    def test_shift_at_frozen_threshold(self):
        original = evaluate([0, 1], [0.2, 0.7], 0.5)
        shifted = evaluate([0, 1], [0.6, 0.9], 0.5)
        self.assertEqual(original["auroc"], shifted["auroc"])
        self.assertEqual((original["fpr"], shifted["fpr"]), (0, 1))

    def test_reject_invalid_records(self):
        for labels, scores, threshold in [
            ([], [], 0), ([0], [], 0), ([2], [1], 0), ([0], [True], 0),
            ([1], [float("nan")], 0), ([0], [1], float("inf")),
        ]:
            with self.assertRaises(ValueError):
                evaluate(labels, scores, threshold)


if __name__ == "__main__":
    unittest.main()
