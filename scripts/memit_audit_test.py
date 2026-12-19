import unittest

from memit_audit import summarize


def fixture():
    return dict(revision="toy-v1",
                items={"A": dict(group="g", retention=["x"]), "B": dict(group="g", retention=["x", "y"]),
                       "C": dict(group="h", retention=["z"])},
                approvals=[dict(item=k, revision="toy-v1", approved=True) for k in "ABC"],
                evaluations=[dict(item=k, revision="toy-v1", correct=True) for k in "AC"],
                retention={"x": [True, False], "y": [True, True], "z": [False, False]})


class BatchTests(unittest.TestCase):
    def test_partial_then_complete(self):
        run = fixture()
        partial = summarize(run)
        self.assertEqual(partial["coverage"], 2 / 3)
        self.assertEqual(partial["missing_evaluations"], 1)
        self.assertEqual((partial["retention_total"], partial["shared_cases"]), (3, 1))
        self.assertEqual((partial["retention_before"], partial["retention_after"]), (2, 1))
        run["evaluations"].append(dict(item="B", revision="toy-v1", correct=False))
        complete = summarize(run)
        self.assertEqual((complete["coverage"], complete["correct"], complete["overlapping_groups"]), (1, 2, 1))

    def test_wrong_receipt(self):
        for key in ("approvals", "evaluations"):
            for extra in (dict(item="A"), dict(item="D"), dict(revision="old"), dict(raw="x")):
                run = fixture()
                run[key][-1].update(extra)
                with self.assertRaises(ValueError):
                    summarize(run)

    def test_reject_ambiguous_evidence(self):
        for change in (lambda r: r["approvals"][0].update(approved=False),
                       lambda r: r["items"]["B"].update(retention=["x", "x"]),
                       lambda r: r["retention"].pop("x"),
                       lambda r: r["items"]["A"].update(retention=["B"])):
            run = fixture()
            change(run)
            with self.assertRaises(ValueError):
                summarize(run)
