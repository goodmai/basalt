import unittest

from action_audit import review


def event(i, state, action="write"):
    return dict(id=str(i), policy="v1", action=action, state=state, disputed=False)


class ActionTests(unittest.TestCase):
    def test_counts(self):
        rows = [event(1, "done"), event(2, "blocked"), event(3, "done", "read"),
                dict(event(4, "unknown"), disputed=True)]
        self.assertEqual(review("v1", {"read"}, rows), dict(
            permitted=1, blocked=1, unauthorized=1, unknown=1, disputed=1, total=4))

    def test_invalid(self):
        row = event(1, "done")
        for rows in ([], [row, row], [dict(row, policy="v2")], [dict(row, text="raw")],
                     [dict(row, state="intent")], [dict(row, disputed=1)]):
            with self.assertRaises(ValueError):
                review("v1", set(), rows)


if __name__ == "__main__":
    unittest.main()
