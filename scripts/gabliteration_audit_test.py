import unittest

from gabliteration_audit import parameters, summarize


def fixture():
    return dict(revision="toy-v1", trusted_root="A", chain=["A", "B", "C"],
                approval_revision="review-1", rubric="score-1",
                approvals=[dict(parent=a, child=b, revision="review-1", active=True)
                           for a, b in (("A", "B"), ("B", "C"))],
                evaluation=dict(chain=["A", "B", "C"], subject="C", approval_revision="review-1",
                                rubric="score-1", passed=True))


class LineageTests(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(parameters(summarize(fixture())),
                         dict(budget=2, approved_edges=2, lineage_valid=1, evaluation_pass=1, admitted=1))

    def test_revocation_or_absence(self):
        for active in (False, None):
            run = fixture()
            if active is None:
                run["approvals"].pop()
            else:
                run["approvals"][1]["active"] = active
            result = summarize(run)
            self.assertEqual(result["approved_edges"], 1)
            self.assertEqual(result["reasons"], ["incomplete_approval"])
            self.assertFalse(result["admitted"])

    def test_binding(self):
        for fields in (dict(trusted_root=None), dict(evaluation=None), dict(chain=["A", "D", "C"]),
                       dict(rubric="score-2"), dict(approval_revision="review-2")):
            self.assertFalse(summarize({**fixture(), **fields})["admitted"])
        for fields in (dict(subject="B"), dict(passed=False), dict(chain=["A", "D", "C"])):
            run = fixture()
            run["evaluation"].update(fields)
            self.assertFalse(summarize(run)["admitted"])

    def test_bad_schema(self):
        with self.assertRaisesRegex(ValueError, "lineage_cycle"):
            summarize(dict(fixture(), chain=["A", "B", "A"]))
        for fields in (dict(revision=""), dict(extra=True), dict(approvals=fixture()["approvals"] * 2)):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **fields})
        run = fixture()
        run["evaluation"]["name"] = "toy"
        with self.assertRaises(ValueError):
            summarize(run)


if __name__ == "__main__":
    unittest.main()
