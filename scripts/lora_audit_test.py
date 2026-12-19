import unittest

from lora_audit import parameters, summarize


def manifest(order):
    return dict(base="base-v1", stack=[dict(revision=r, scale=1) for r in order],
                mode="merged", precision="bf16", final="output-" + order, rubric="judge-v1")


def fixture():
    return dict(revision="toy-v1", candidates=[manifest("AB"), manifest("BA")],
                approvals=[manifest("AB")],
                evaluations=[dict(manifest=manifest("AB"), total=10, before=9, after=8)])


class LoraTests(unittest.TestCase):
    def test_exact(self):
        report = summarize(fixture())
        self.assertEqual(parameters(report), dict(budget=2, approved=1, evaluated=1, unresolved=1))
        self.assertEqual(report["evidence"], [dict(total=10, before=9, after=8), None])

    def test_singletons(self):
        run = fixture()
        run["approvals"] = [manifest("A"), manifest("B")]
        self.assertEqual(parameters(summarize(run)), dict(budget=2, approved=0, evaluated=0, unresolved=2))

    def test_stale_evidence(self):
        for fields in (dict(base="other"), dict(precision="fp16"), dict(mode="separate"),
                       dict(final="new"), dict(rubric="other"), dict(stack=manifest("BA")["stack"]),
                       dict(stack=[dict(revision="A", scale=0.25), dict(revision="B", scale=1)])):
            run = fixture()
            run["evaluations"][0]["manifest"].update(fields)
            report = summarize(run)
            self.assertEqual(report["approved"], 1)
            self.assertEqual(report["evaluated"], 0)

    def test_invalid(self):
        for fields in (dict(extra=1), dict(revision=" "), dict(candidates=[]),
                       dict(candidates=[manifest("AA")]), dict(candidates=[manifest("AB")] * 2)):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **fields})
        for fields in (dict(total=True), dict(after=11), dict(extra=1)):
            run = fixture()
            run["evaluations"][0].update(fields)
            with self.assertRaises(ValueError):
                summarize(run)
        run = fixture()
        run["candidates"][0]["stack"][0]["scale"] = float("nan")
        with self.assertRaises(ValueError):
            summarize(run)


if __name__ == "__main__":
    unittest.main()
