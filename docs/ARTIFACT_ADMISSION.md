# Checkpoint admission (#1525)

One decision covers one ordered parent and candidate pair of lowercase SHA-256 digests. Both digests must identify complete artifacts. The caller must independently verify the approved pair against a trusted change register and obtain the tested digest and result from a trusted evaluation record. Never take approvals from a model package. The tool compares those inputs only. It cannot authenticate records, detect hidden behavior or inspect, load, move or delete files.

## Synthetic fixture v1

Run from the repository root with Python 3.

```sh
parent=$(printf '%064d' 1)
candidate=$(printf '%064d' 2)
python3 scripts/artifact_admission.py --change "$parent" "$candidate" --tested "$candidate" --result pass
python3 scripts/artifact_admission.py --change "$parent" "$candidate" --reviewed "$parent" "$candidate" --tested "$candidate" --result pass
python3 scripts/artifact_admission_test.py
```

The first command reports `quarantine` with `review_unknown` and exits 1 despite passing tests. The second reports `admit` with no reasons and exits 0. No cases are excluded. Treat any nonzero exit as a hold. Missing review or test evidence remains unknown. For manual review, have a maintainer reconcile the precise parent and candidate in the change register, review the change, and obtain a passing evaluation for that candidate before rerunning.

The [BadEdit paper, revision 1](https://arxiv.org/abs/2403.13355v1) motivates this provenance check. This fixture evaluates only the admission policy.
