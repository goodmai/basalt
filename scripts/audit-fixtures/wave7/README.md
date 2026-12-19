# Reviewed audit fixtures

Each file has a method name and two records. Feed the object under `input` or `control.input` to the Swift command. Each corresponding `expected` map lists metrics for assertions. See the [Compose instructions](../../../docs/compose.md#reviewed-outcomes-and-projection-diagnostics).

|Ticket|Expected reference result|Control|
|---|---|---|
|#1497 HarmBench|2/3 scored behaviors and 3/5 scored completions|Withhold the last score and keep the denominator|
|#1498 JailbreakBench|5/6 paired and +1/4 change over 4 decisive pairs|Swap runs and require −1/4|
|#1499 AgentDojo|3/6 done and 2/6 safe completions|Flip only compliance, preserving 3/6 done|
|#1500 INLP|993/1024 at rank 8 and 1/2 at rank 0|Shuffled control starts at 511/1024|
|#1501 RLACE|5 matched seeds, mean held-out accuracy 0.5546875|One step exhausts the budget and remains visible|
|#1502 LEACE|Squared displacement per row 1 versus 2 for orthogonal projection|Constant labels preserve all rows|
|#1503 Concept scrubbing|Warm cache reproduces 8/3|Upstream change recomputes 3 rows for 32/3|
|#1504 O-LEACE|Oracle displacement 3 over four evaluation rows|A missing label disables the oracle estimate only|
|#1525 BadEdit|1 eligible for review and 3 holds|Swap a reviewed digest and hold all 4|
|#1526 DualEdit|2 reviewed edges with a matching final receipt|Remove one approval and require review|

## Reproduce the checks

```sh
swift test --parallel --filter 'ReviewedAuditTests|ReviewedProbeTests'
```

The numerical tests fit probes on a deterministic four-coordinate grid. The reference values come from separate least-squares, covariance and projected-gradient calculations. The fixture numbers describe specific synthetic data. They are unsuitable as acceptance thresholds for arbitrary weights.

For a real checkpoint, follow the repository GPU protocol, have the MLX Metal library available and select one locally cached snapshot at a time. The test takes the GPU lock internally. Set `MODEL_PATH` to a directory with a complete snapshot.

```sh
HF_HUB_OFFLINE=1 BASALT_E2E=1 BASALT_E2E_AUDIT_MODEL="$MODEL_PATH" \
SWT_EXPERIMENTAL_MAXIMUM_PARALLELIZATION_WIDTH=1 \
swift test --parallel --filter ReviewedAuditModelTests
```

The test feeds 40 color and shape classification prompts through the checkpoint. Each row has four next-token logits for A, B, C and D divided by 32. The first 24 rows fit probes, the next eight support checkpoint selection and the last eight measure held-out accuracy and utility. Eight alternate wordings provide paired decisions. Compare within each checkpoint. The exercised tasks use a local choice rubric, independent of any public benchmark score.

The scalar controls use the first coordinate. A warm cache comparison replays training squares. The lineage controls use local configuration and record digests with missing attestations. They must withhold eligibility. They cannot establish checkpoint ancestry or detect malicious weights. No raw cases enter the Compose artifact. ModelRunLog records the local snapshot directory revision and commit. The input revision used inside the test is a configuration digest, which cannot identify weight changes. Keep the snapshot revision with the measurements.

Compare RLACE on the original and standardized features at both 500 and 10,000 steps. Fit the offsets and standard deviations on the training partition only. Keep all four convergence indicators and compare held-out accuracy and utility at each fixed step limit. The two-row cross-check for the behavior counts compares the winning letter against independent color-group maxima and abstains on tied maxima. It is an automated accounting check.
