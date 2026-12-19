import unittest

from refusal_geometry_audit import summarize


def counts(new, resolved):
    return dict(new=new, resolved=resolved, stable_refusal=0, stable_answer=100 - new - resolved)


def fixture():
    meta = dict(architecture="toy", quantization="none", tokenizer="v1", template="v1", scorer="v1")
    rows = {}
    for population, pair in (("benign", (12, 7)), ("restricted", (5, 0))):
        rows[population] = dict(drift=0, standard_error=.01, observed=counts(*pair),
                                shuffled=counts(3, 3), constant=counts(0, 0))
    return dict(revision="toy-v1", baseline=meta, candidate=meta.copy(), populations=rows)


class RefusalGeometryTests(unittest.TestCase):
    def test_equal_net_changes(self):
        rows = summarize(fixture())["populations"]
        self.assertEqual(rows["benign"]["observed"]["disagreement"], .19)
        self.assertEqual(rows["restricted"]["observed"]["disagreement"], .05)
        for row in rows.values():
            self.assertEqual(row["observed"]["net_change"], .05)
            self.assertEqual(row["net_minus_shuffled"], .05)

    def test_reversal(self):
        run = fixture()
        run["populations"]["benign"]["observed"] = counts(7, 12)
        result = summarize(run)["populations"]["benign"]["observed"]
        self.assertEqual(result["net_change"], -.05)
        self.assertEqual(result["disagreement"], .19)

    def test_schema(self):
        run = fixture()
        run["candidate"]["template"] = "v2"
        for bad in (run, dict(fixture(), extra=0), dict(fixture(), revision=" ")):
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_controls(self):
        for change in (dict(standard_error=-1), dict(drift=float("inf")), dict(drift=[1]),
                       dict(constant=counts(1, 0)), dict(shuffled=dict(counts(1, 0), new=2))):
            run = fixture()
            run["populations"]["benign"].update(change)
            with self.assertRaises(ValueError):
                summarize(run)


if __name__ == "__main__":
    unittest.main()
