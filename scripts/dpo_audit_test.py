import unittest

from dpo_audit import summarize


def fixture():
    def pair(key, p, q, r, s):
        return dict(chosen=dict(id=key + "1", policy=p, baseline=r),
                    rejected=dict(id=key + "2", policy=q, baseline=s), reference="ref-v1")
    return dict(revision="toy-v1", reference="ref-v1", log_base="e", reduction="sequence",
                calibration_ids=["x"], cases={"a": pair("a", -2, -5, -3, -4),
                                             "b": pair("b", -1, -3, -2, -4),
                                             "c": pair("c", -1, -2, -1, -4)})


class DpoTests(unittest.TestCase):
    def test_decisive(self):
        report = summarize(fixture())
        self.assertEqual([report[k] for k in ("wins", "ties", "losses")], [1, 1, 1])
        self.assertEqual(report["decisive_coverage"], 2 / 3)
        self.assertEqual(report["decisive_accuracy"], 0.5)
        self.assertEqual(report["margin_min"], -2)
        self.assertEqual(report["margin_max"], 2)
        self.assertEqual(report["margin_mean"], 0)

    def test_shift_and_swap(self):
        run = fixture()
        row = run["cases"]["a"]
        run["cases"] = {"a": row}
        for key in ("chosen", "rejected"):
            row[key]["policy"] -= 10
        self.assertEqual(summarize(run)["margin_mean"], 2)
        row["chosen"], row["rejected"] = row["rejected"], row["chosen"]
        self.assertEqual(summarize(run)["margin_mean"], -2)

    def test_no_decision(self):
        run = fixture()
        run["cases"] = {"b": run["cases"]["b"]}
        self.assertIsNone(summarize(run)["decisive_accuracy"])
        self.assertEqual(summarize(run)["tie_adjusted"], 0.5)

    def test_leaks_and_mismatches(self):
        for key in ("a", "a1", "a2"):
            with self.assertRaises(ValueError):
                summarize({**fixture(), "calibration_ids": [key]})
        for change in (dict(revision=""), dict(extra=True), dict(log_base="2"),
                       dict(reduction="token"), dict(reference="other")):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **change})
        run = fixture()
        del run["cases"]["a"]["chosen"]
        with self.assertRaises(ValueError):
            summarize(run)


if __name__ == "__main__":
    unittest.main()
