import unittest

import numpy as np

from scrubbing_audit import experiment, read_cache, stage_id


class ScrubbingTests(unittest.TestCase):
    def test_sequential(self):
        report = experiment()
        self.assertLess(report["sequential_gap"], 1e-10)
        self.assertGreater(report["stale_gap"], 1e-4)
        self.assertLess(report["recompute_max_error"], 1e-12)
        self.assertEqual(report["retained_bytes"], 256 * 6 * 8)

    def test_stale(self):
        stage = np.zeros(2), np.eye(2)
        cache = stage_id(stage), np.ones(2)
        with self.assertRaises(ValueError):
            read_cache(cache, (np.ones(2), np.eye(2)))


if __name__ == "__main__":
    unittest.main()
