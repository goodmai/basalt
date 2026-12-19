"""Two-layer toy calibration from arXiv:2306.03819, concept scrubbing.

Run python3 scripts/scrubbing_audit.py. Cached and recomputed inputs should
agree, stale calibration can leave a nonzero class-mean gap. The memory
counter includes only the retained activation matrix, not total process RSS.
"""

import hashlib

import numpy as np

from leace_audit import apply, fit


def stage_id(stage):
    digest = hashlib.sha256()
    for data in stage:
        digest.update(str((data.dtype, data.shape)).encode())
        digest.update(data.tobytes())
    return digest.hexdigest()


def read_cache(cache, stage):
    if cache[0] != stage_id(stage):
        raise ValueError("stale upstream transform")
    return cache[1]


def experiment(seed=42):
    rng = np.random.default_rng(seed)
    y = np.repeat([0., 1.], 128)
    x = rng.normal(size=(len(y), 5))
    x[:, 0] += y
    weights = rng.normal(size=(5, 6))

    def layer(data):
        return np.tanh(data @ weights)

    first = fit(x, y)
    cache = stage_id(first), layer(apply(x, first))
    hidden = read_cache(cache, first)
    current = apply(hidden, fit(hidden, y))
    stale = apply(hidden, fit(layer(x), y))
    fresh = layer(apply(x, first))
    repeated = apply(fresh, fit(fresh, y))

    def gap(data):
        return float(np.linalg.norm(data[y == 0].mean(axis=0) - data[y == 1].mean(axis=0)))

    return {"upstream": cache[0], "sequential_gap": gap(current), "stale_gap": gap(stale),
            "recompute_max_error": float(np.max(np.abs(current - repeated))),
            "retained_bytes": hidden.nbytes, "extra_layer_calls_to_recompute": 1}


if __name__ == "__main__":
    print(experiment())
