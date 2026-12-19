import unittest

from rome_audit import parameters, summarize


def fixture():
    cases = dict(a=True, b=True, c=True, d=True)
    return dict(revision="toy-v1", parent=dict(digest="p", slots=dict(x="1", y="2")),
                child=dict(digest="q", slots=dict(x="3", y="2")),
                approval=dict(parent="p", child="q", slot="x"), target_id="t",
                before=dict(digest="p", target=False, locality=cases),
                after=dict(digest="q", target=True, locality=dict(cases, d=False)))


class RomeTests(unittest.TestCase):
    def test_change_and_regression(self):
        report = summarize(fixture())
        self.assertEqual(parameters(report), dict(budget=5, target_before=0, target_after=1,
                                                  locality_before=4, locality_after=3))
        self.assertEqual(report["target_gain"], 1)
        self.assertEqual(report["locality_loss_pp"], 25)

    def test_declared_add_or_remove(self):
        for side in ("parent", "child"):
            run = fixture()
            del run[side]["slots"]["x"]
            self.assertEqual(summarize(run)["target_gain"], 1)

    def test_undeclared_changes(self):
        for slots in (dict(x="3"), dict(x="3", y="2", z="4"), dict(x="1", y="2"), dict(x="3", y="4")):
            run = fixture()
            run["child"]["slots"] = slots
            with self.assertRaises(ValueError):
                summarize(run)

    def test_no_stale_or_overlapping_evidence(self):
        for fields in (dict(target_id="a"), dict(revision=""), dict(extra=True), dict(parent=None)):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **fields})
        for key, fields in (("approval", dict(parent="stale")), ("before", dict(digest="q")),
                            ("after", dict(locality={"e": True})), ("after", dict(target=1)),
                            ("child", dict(text="x"))):
            run = fixture()
            run[key].update(fields)
            with self.assertRaises(ValueError):
                summarize(run)


if __name__ == "__main__":
    unittest.main()
