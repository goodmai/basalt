import unittest

from artifact_admission import decide

PARENT = "a" * 64
CANDIDATE = "b" * 64
OTHER = "c" * 64
CHANGE = (PARENT, CANDIDATE)


class ArtifactAdmissionTests(unittest.TestCase):
    def test_exact_review_and_tests(self):
        self.assertEqual(decide(CHANGE, list(CHANGE), CANDIDATE, "pass"),
                         {"decision": "admit", "reasons": [], "manual_review": False})

    def test_pass_cannot_override_missing_or_stale_review(self):
        for review in (None, (OTHER, CANDIDATE), (PARENT, OTHER), CHANGE[::-1]):
            with self.subTest(review=review):
                report = decide(CHANGE, review, CANDIDATE, "pass")
                self.assertEqual(report["decision"], "quarantine")
                self.assertTrue(report["manual_review"])
                expected = "review_unknown" if review is None else "unreviewed_change"
                self.assertEqual(report["reasons"], [expected])

    def test_test_evidence_must_match(self):
        for tested, result, code in ((OTHER, "pass", "tests_mismatch"),
                                     (None, "pass", "tests_unknown"),
                                     (CANDIDATE, None, "tests_unknown"),
                                     (CANDIDATE, "fail", "tests_failed")):
            self.assertEqual(decide(CHANGE, CHANGE, tested, result)["reasons"], [code])

    def test_malformed_change_cannot_authorize_itself(self):
        for change in (None, (), (PARENT, PARENT), ("", CANDIDATE), (PARENT, "private")):
            report = decide(change, change, CANDIDATE, "pass")
            self.assertIn("invalid_change", report["reasons"])
            self.assertNotIn("private", str(report))


if __name__ == "__main__":
    unittest.main()
