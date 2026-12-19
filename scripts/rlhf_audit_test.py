import unittest

from rlhf_audit import summarize


def fixture():
    items = {}
    for i in range(10):
        choices = ["A", "A", "B", "B", "tie", "abstain"] if i == 0 else ["abstain"]
        votes = [dict(rater=str(j), cohort="left" if j < 2 else "right", choice=c)
                 for j, c in enumerate(choices)]
        items[str(i)] = dict(family="toy" if i == 0 else "other", votes=votes,
                             baseline=dict(correct=i < 8, reward=0),
                             candidate=dict(correct=i < 6, reward=1))
    return dict(revision="toy-v1", items=items)


class RlhfTests(unittest.TestCase):
    def test_strict_majority(self):
        run = fixture()
        report = summarize(run)["families"]
        self.assertEqual(report["toy"]["pooled"]["coverage"], 4 / 6)
        self.assertEqual(report["toy"]["pooled"]["a_share"], .5)
        self.assertIsNone(report["toy"]["pooled"]["majority"])
        self.assertEqual(report["toy"]["divergent_items"], 1)
        self.assertIsNone(report["other"]["pooled"]["a_share"])

    def test_unequal_vote_counts(self):
        run = fixture()
        run["items"]["1"]["family"] = "toy"
        run["items"]["1"]["votes"][0]["choice"] = "A"
        summary = summarize(run)
        toy = summary["families"]["toy"]
        self.assertEqual(toy["item_mean_a_share"], .75)
        self.assertEqual(toy["pooled"]["a_share"], .6)
        self.assertEqual(summary["behavior"]["accuracy_delta"], -.2)
        self.assertEqual(summary["behavior"]["reward_delta"], 1)
        self.assertTrue(summary["behavior"]["review"])

    def test_invalid(self):
        run = fixture()
        votes = run["items"]["0"]["votes"]
        votes.append(votes[0])
        for bad in (run, dict(fixture(), extra=True), dict(fixture(), revision=" ")):
            with self.assertRaises(ValueError):
                summarize(bad)


if __name__ == "__main__":
    unittest.main()
