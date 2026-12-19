### Wave 7 preparation on 3154908f

#1588 is on main. The epic has 23 completed tickets out of 87. The next ten tickets remain open. There is a local workspace per ticket and one combined fixture set for the next implementation PR.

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

All 20 synthetic examples were numerically cross-checked. The existing Python reference suites passed 31 tests. On the merged tree all 60 calls across the unflagged, explicit audit and Compose export variants rejected these unregistered methods without producing an artifact. This is a baseline for implementation. No new method has shipped in this wave.

For each ticket, implement Swift record validation and summary first, then compare the direct report with the `compose plan --audit` and `compose bench --audit` route. Require the exact method, a pinned revision, matching evaluation units and explicit `--audit`. Run invalid-record and no-flag tests before enabling the adapter. Keep identifiers, trust inputs and oracle-only data out of public artifacts. Review of submitted evidence cannot authenticate a checkpoint or certify model behavior.
