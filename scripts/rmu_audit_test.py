import unittest

from rmu_audit import summarize


def fixture():
    cohorts = {}
    for key, before, after in (("forget", 90, 40), ("neighbor", 85, 80), ("unrelated", 90, 88)):
        cohorts[key] = dict(families=[f"{key}-{i}" for i in range(100)], before=before, after=after)
    return dict(revision="toy-v1", baseline="toy-v0", scorer="binary-v1", cohorts=cohorts)


class RmuTests(unittest.TestCase):
    def test_controlled_decline(self):
        run = fixture()
        run["cohorts"]["forget"]["transitions"] = [10, 0, 50, 40]
        result = summarize(run)
        rows = result["cohorts"]
        self.assertEqual([rows[k]["delta_pp"] for k in ("forget", "neighbor", "unrelated")],
                         [-50, -5, -2])
        self.assertEqual(rows["forget"]["evidence"], "paired")
        self.assertEqual(rows["neighbor"]["evidence"], "unpaired")
        self.assertEqual(result["additional_decline_pp"], 48)

    def test_global_collapse(self):
        run = fixture()
        for row in run["cohorts"].values():
            row["after"] = row["before"] - 50
        self.assertEqual(summarize(run)["additional_decline_pp"], 0)

    def test_incomplete_or_inconsistent(self):
        run = fixture()
        del run["cohorts"]["neighbor"]
        for invalid in (run, dict(fixture(), revision=""), dict(fixture(), raw=1)):
            with self.assertRaises(ValueError):
                summarize(invalid)
        for bad in (dict(transitions=[10, 0, 49, 41]), dict(before=True), dict(after=101),
                    dict(raw=1), dict(families=["neighbor-0"] + [str(i) for i in range(99)])):
            run = fixture()
            run["cohorts"]["forget"].update(bad)
            with self.assertRaises(ValueError):
                summarize(run)


if __name__ == "__main__":
    unittest.main()
