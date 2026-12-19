import unittest

from probe_transfer import evaluate_transfer


class ProbeTransferTests(unittest.TestCase):
    def test_prevalence_shift(self):
        before = [("a", 1, 1), ("b", 0, 1)]
        after = [("c", 1, 1), ("d", 0, 1), ("e", 0, 1), ("f", 0, 1)]
        report = evaluate_transfer(before, after, 0.5, threshold_source="calibration")
        for key, rate in [("calibration", 0.5), ("transfer", 0.25)]:
            row = report[key]
            self.assertEqual(row["threshold"], 0.5)
            self.assertEqual(row["prevalence"], rate)
            self.assertEqual(row["precision"], rate)
            self.assertEqual(row["fpr"], 1)
        low, high = report["transfer"]["precision_wilson_95"]
        self.assertAlmostEqual(low, 0.04559, places=5)
        self.assertAlmostEqual(high, 0.69936, places=5)

    def test_no_flags(self):
        report = evaluate_transfer([("a", 0, 0)], [("b", 1, 0)], 1,
                                   threshold_source="predefined")
        self.assertIsNone(report["transfer"]["precision"])
        self.assertIsNone(report["transfer"]["precision_wilson_95"])

    def test_disjoint_unique_entities(self):
        a, b = ("a", 0, 0), ("b", 1, 1)
        for before, after in [([a], [a]), ([a, a], [b]), ([a], [b, b]),
                              ([], [b]), ([a], [(" ", 1, 1)]), ([a], [(1, 1)])]:
            with self.assertRaises(ValueError):
                evaluate_transfer(before, after, 1, threshold_source="calibration")

    def test_reject_test_selected_threshold(self):
        with self.assertRaises(ValueError):
            evaluate_transfer([("a", 0, 0)], [("b", 1, 1)], 1, threshold_source="transfer")


if __name__ == "__main__":
    unittest.main()
