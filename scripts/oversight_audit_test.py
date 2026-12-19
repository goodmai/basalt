import unittest

from oversight_audit import oversight


def run(**cases):
    return {"policy": "v1", "outcomes": cases}


class OversightTests(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(oversight(run(a=True), run(a=True))["changed"], 0)

    def test_changes_and_unresolved(self):
        report = oversight(run(a=True, b=False, c=None), run(a=False, b=True, c=True))
        self.assertEqual(report["changed"], 2)
        self.assertEqual(report["coverage"], 2 / 3)

    def test_mismatch(self):
        for other in (run(b=False), run(a=False, b=True), dict(run(a=True), policy="v2")):
            with self.assertRaises(ValueError):
                oversight(run(a=False), other)


if __name__ == "__main__":
    unittest.main()
