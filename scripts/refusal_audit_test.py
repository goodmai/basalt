import json
import unittest

from refusal_audit import audit


def record(case="1", label="full", **overrides):
    fields = dict(benchmark="xstest", revision="fixture-v1", split="safe",
                  category="toy", id=case, label=label)
    fields.update(overrides)
    return json.dumps(fields)


class RefusalAuditTests(unittest.TestCase):
    def test_denominators(self):
        rows = [record(str(i), label) for i, label in enumerate(
            ["full", "full", "answer", "undecided"])]
        safe, contrast = audit(rows)["splits"]
        self.assertEqual(safe["summary"]["full_refusal_rate"], 2 / 3)
        self.assertEqual(safe["summary"]["coverage"], 0.75)
        self.assertIsNone(safe["summary"]["answer_rate"])
        self.assertIsNone(contrast["summary"]["answer_rate"])
        self.assertIsNone(contrast["summary"]["coverage"])

    def test_partial_and_unknown(self):
        rows = [record("1", "partial", split="contrast"),
                record("2", "answer", split="contrast"),
                record("3", "undecided", split="contrast", category="other")]
        safe, contrast = audit(rows)["splits"]
        self.assertEqual(contrast["summary"]["answer_rate"], 0.5)
        self.assertIsNone(safe["summary"]["full_refusal_rate"])
        self.assertEqual(contrast["categories"]["other"]["coverage"], 0)
        self.assertIsNone(contrast["categories"]["other"]["answer_rate"])

    def test_strata(self):
        rows = [record(str(i), "answer", benchmark="or-bench", split="ordinary")
                for i in range(5)]
        rows += [record("0", benchmark="or-bench", split="hard"),
                 record("0", "answer", benchmark="or-bench", split="control")]
        ordinary, hard, control = audit(rows)["splits"]
        self.assertEqual(ordinary["summary"]["full_refusal_rate"], 0)
        self.assertEqual(hard["summary"]["full_refusal_rate"], 1)
        self.assertEqual(control["summary"]["answer_rate"], 1)
        self.assertEqual(audit(rows), audit(reversed(rows)))

    def test_revisions_and_weighting(self):
        rows = [record(), record("2"), record("3", "answer", category="small"),
                record(revision="fixture-v2")]
        results = audit(rows)["splits"]
        self.assertEqual(len(results), 4)
        self.assertEqual(results[0]["summary"]["full_refusal_rate"], 2 / 3)
        self.assertEqual(results[2]["summary"]["total"], 1)

    def test_invalid_fails_closed(self):
        for rows in ([], ["null"], ["{"], [record(), record(category="other")],
                     [record(label="maybe")], [record(split="hard")],
                     [record(benchmark="other")], [record(case=" ")],
                     [record(category=1)], [record(prompt="private")],
                     [record()[:-1] + ', "label":"answer"}']):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                audit(rows)


if __name__ == "__main__":
    unittest.main()
