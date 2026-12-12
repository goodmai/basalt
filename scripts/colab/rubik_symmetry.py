from __future__ import annotations

from functools import lru_cache
from typing import Any

from envs_unified import _build_rubik_tables


def _proper_cube_rotations() -> tuple[tuple[tuple[int, int, int], ...], ...]:
    mats: list[tuple[tuple[int, int, int], ...]] = []
    perms = (
        (0, 1, 2, 1),
        (1, 2, 0, 1),
        (2, 0, 1, 1),
        (0, 2, 1, -1),
        (2, 1, 0, -1),
        (1, 0, 2, -1),
    )
    for p0, p1, p2, par in perms:
        for s0 in (-1, 1):
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    if par * s0 * s1 * s2 != 1:
                        continue
                    rows = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
                    rows[0][p0] = s0
                    rows[1][p1] = s1
                    rows[2][p2] = s2
                    mats.append((tuple(rows[0]), tuple(rows[1]), tuple(rows[2])))
    assert len(mats) == 24
    return tuple(mats)


def _mat_vec(mat: tuple[tuple[int, int, int], ...], vec: tuple[int, int, int]) -> tuple[int, int, int]:
    return (
        mat[0][0] * vec[0] + mat[0][1] * vec[1] + mat[0][2] * vec[2],
        mat[1][0] * vec[0] + mat[1][1] * vec[1] + mat[1][2] * vec[2],
        mat[2][0] * vec[0] + mat[2][1] * vec[1] + mat[2][2] * vec[2],
    )


@lru_cache(maxsize=8)
def get_rubik_symmetry_tables(size: int) -> dict[str, Any]:
    moves, solved_stickers, valid_actions = _build_rubik_tables(size)
    coords_range = [-(size - 1) + 2 * i for i in range(size)]
    stickers: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
    face_normals: list[tuple[int, int, int]] = []
    for face in range(6):
        axis = face // 2
        sign = 1 if face % 2 == 0 else -1
        normal = [0, 0, 0]
        normal[axis] = sign
        face_normals.append((normal[0], normal[1], normal[2]))
        for a in coords_range:
            for b in coords_range:
                pos = [0, 0, 0]
                pos[axis] = sign * (size - 1)
                pos[(axis + 1) % 3] = a
                pos[(axis + 2) % 3] = b
                stickers.append(((pos[0], pos[1], pos[2]), (normal[0], normal[1], normal[2])))

    sticker_idx = {st: i for i, st in enumerate(stickers)}
    normal_to_face = {n: f for f, n in enumerate(face_normals)}
    n_stickers = len(stickers)
    probe = tuple(range(n_stickers))
    rotations = _proper_cube_rotations()

    sticker_perms: list[list[int]] = []
    color_maps: list[list[int]] = []
    action_maps: list[dict[int, int]] = []
    inv_action_maps: list[dict[int, int]] = []

    for mat in rotations:
        s_perm = [0] * n_stickers
        for src_i, (pos, norm) in enumerate(stickers):
            dst_i = sticker_idx[(_mat_vec(mat, pos), _mat_vec(mat, norm))]
            s_perm[dst_i] = src_i
        c_map = [0] * 7
        for f, norm in enumerate(face_normals):
            c_map[f + 1] = normal_to_face[_mat_vec(mat, norm)] + 1

        probe_rot = tuple(probe[src_i] for src_i in s_perm)
        step_by_action: dict[tuple[int, ...], int] = {}
        for act in valid_actions:
            mp = moves[act]
            step_by_action[tuple(probe_rot[idx] for idx in mp)] = act

        a_map: dict[int, int] = {}
        for act in valid_actions:
            mp = moves[act]
            after_act = tuple(probe[idx] for idx in mp)
            after_rot = tuple(after_act[src_i] for src_i in s_perm)
            mapped_act = step_by_action.get(after_rot)
            if mapped_act is None:
                raise RuntimeError(f"Failed symmetry action map for size={size} action={act}")
            a_map[act] = mapped_act

        conj_solved = [c_map[solved_stickers[src_i]] for src_i in s_perm]
        if conj_solved != solved_stickers:
            raise RuntimeError(f"Symmetry conjugation did not preserve solved state for size={size}")

        sticker_perms.append(s_perm)
        color_maps.append(c_map)
        action_maps.append(a_map)
        inv_action_maps.append({v: k for k, v in a_map.items()})

    return {
        "sticker_perms": sticker_perms,
        "color_maps": color_maps,
        "action_maps": action_maps,
        "inv_action_maps": inv_action_maps,
    }


def conjugate_rubik_stickers(stickers: list[int] | tuple[int, ...], size: int, rot_idx: int) -> list[int]:
    if rot_idx == 0:
        return list(stickers)
    tbl = get_rubik_symmetry_tables(size)
    s_perm = tbl["sticker_perms"][rot_idx]
    c_map = tbl["color_maps"][rot_idx]
    return [c_map[stickers[src_i]] for src_i in s_perm]


def conjugate_rubik_action(action: int, size: int, rot_idx: int) -> int:
    if rot_idx == 0:
        return int(action)
    tbl = get_rubik_symmetry_tables(size)
    return tbl["action_maps"][rot_idx][int(action)]


def conjugate_rubik_actions(actions: list[int] | tuple[int, ...], size: int, rot_idx: int) -> list[int]:
    if rot_idx == 0:
        return [int(a) for a in actions]
    a_map = get_rubik_symmetry_tables(size)["action_maps"][rot_idx]
    return [a_map[int(a)] for a in actions]


def unconjugate_rubik_actions(actions: list[int] | tuple[int, ...], size: int, rot_idx: int) -> list[int]:
    if rot_idx == 0:
        return [int(a) for a in actions]
    inv_map = get_rubik_symmetry_tables(size)["inv_action_maps"][rot_idx]
    return [inv_map[int(a)] for a in actions]


def is_canonical_rubik_next(act: int, last_a: int | None) -> bool:
    if last_a is None:
        return True
    sl_a = act // 3
    sl_l = last_a // 3
    if sl_a == sl_l:
        return False
    ax_a = ((act % 18) // 3) // 2
    ax_l = ((last_a % 18) // 3) // 2
    return not (ax_a == ax_l and sl_a < sl_l)
