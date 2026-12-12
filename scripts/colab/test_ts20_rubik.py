from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from envs_unified import RubikEnv, _build_rubik_tables
from rubik_symmetry import (
    conjugate_rubik_action,
    conjugate_rubik_actions,
    conjugate_rubik_stickers,
    get_rubik_symmetry_tables,
    is_canonical_rubik_next,
    unconjugate_rubik_actions,
)


class TS20RubikSymmetryAndCanonicalTests(unittest.TestCase):
    def test_24x_cube_conjugation_equivariance_all_sizes(self) -> None:
        rng = random.Random(20261211)
        for sz in (2, 3, 4, 5, 6, 7):
            tbl = get_rubik_symmetry_tables(sz)
            self.assertEqual(len(tbl["sticker_perms"]), 24)
            self.assertEqual(len(tbl["action_maps"]), 24)
            env, sol = RubikEnv.scramble(sz, 6, rng)
            for rot in range(24):
                c_stk = conjugate_rubik_stickers(env.stickers, sz, rot)
                c_sol = conjugate_rubik_actions(sol, sz, rot)
                self.assertEqual(unconjugate_rubik_actions(c_sol, sz, rot), sol)
                self.assertEqual(conjugate_rubik_action(sol[0], sz, rot), c_sol[0])
                chk = RubikEnv(sz, c_stk)
                for a in c_sol:
                    chk.step(a)
                self.assertTrue(chk.is_solved, f"Failed symmetry solve size={sz} rot={rot}")

    def test_canonical_same_axis_slice_pruning_commutativity_all_sizes(self) -> None:
        for sz in (2, 3, 4, 5, 6, 7):
            moves, solved, valid = _build_rubik_tables(sz)
            probe = list(range(len(solved)))
            pruned_count = 0
            for last_a in valid:
                for act in valid:
                    if not is_canonical_rubik_next(act, last_a):
                        pruned_count += 1
                        if (act // 3) != (last_a // 3):
                            ab = [probe[moves[last_a][moves[act][i]]] for i in range(len(solved))]
                            ba = [probe[moves[act][moves[last_a][i]]] for i in range(len(solved))]
                            self.assertEqual(ab, ba, f"Pruned non-commuting pair size={sz} {last_a}->{act}")
            self.assertGreater(pruned_count, 0)
            self.assertTrue(is_canonical_rubik_next(valid[0], None))


if __name__ == "__main__":
    unittest.main()
