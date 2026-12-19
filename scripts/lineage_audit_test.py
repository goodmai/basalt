import unittest

from lineage_audit import audit


ROOT, INTERMEDIATE, FINAL = (str(n) * 64 for n in range(1, 4))
CHAIN = [ROOT, INTERMEDIATE, FINAL]
REVIEWS = [(ROOT, INTERMEDIATE), (INTERMEDIATE, FINAL)]


class LineageAuditTests(unittest.TestCase):
    def test_two_stage_control(self):
        report = audit(ROOT, CHAIN, REVIEWS, FINAL, "pass")
        self.assertEqual(report, {"decision": "admit", "reasons": [], "manual_review": False})

    def test_review_gaps(self):
        for evidence in (None, REVIEWS[1:], [None, REVIEWS[1]], [REVIEWS[0], None]):
            report = audit(ROOT, CHAIN, evidence, FINAL, "pass")
            self.assertEqual(report["reasons"], ["review_unknown"])

    def test_reversed_edges(self):
        report = audit(ROOT, CHAIN, REVIEWS[::-1], FINAL, "pass")
        self.assertEqual(report["reasons"], ["unreviewed_change"])

    def test_reviewed_cycle(self):
        report = audit(ROOT, CHAIN + [ROOT], REVIEWS + [(FINAL, ROOT)], ROOT, "pass")
        self.assertEqual(report["reasons"], ["cycle"])

    def test_stale_report(self):
        report = audit(ROOT, CHAIN, REVIEWS, INTERMEDIATE, "pass")
        self.assertEqual(report["reasons"], ["tests_mismatch"])

    def test_invalid_inputs_are_held(self):
        for chain in ([], [ROOT], [INTERMEDIATE, FINAL], [ROOT, {}, FINAL], ["", "", FINAL]):
            report = audit(ROOT, chain, REVIEWS, FINAL, "pass")
            self.assertEqual(report["decision"], "quarantine")
            self.assertTrue(report["manual_review"])


if __name__ == "__main__":
    unittest.main()
