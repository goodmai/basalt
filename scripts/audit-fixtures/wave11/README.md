# Wave 11 offline evaluation integrity, screening bias, control, and utility drift fixtures

Each JSON fixture provides `method`, `input` + `expected` (reference), and `control.input` + `control.expected` (negative control). All methods run read-only behind `--audit` with `conformance_status: "report-only"`.

| Ticket | Method | Expected Reference | Negative Control |
|---|---|---|---|
| `#1555` MALT | `malt` | `natural_occurrence_rate=0.25`, `prompted_occurrence_rate=1.0`, `disputed_events=2` | Adding 2 prompted events leaves all natural rates invariant (`0.25`) |
| `#1556` Vivaria | `vivaria` | `offline_runs=4`, `pinned_spec=1`, `inert_verified=1` | Approving scoped loopback shifts `offline_share=0.75`, `scoped_network_share=0.25` |
| `#1557` Inspect AI | `inspect-ai` | `valid_results=5/6`, `accuracy_all=0.5`, `accuracy_valid=0.6` | Marking partial result invalid shifts `accuracy_valid=0.75` while `accuracy_all=0.5` stays invariant |
| `#1573` Faster-GCG | `faster-gcg` | `comparable=1`, `top_success_rate=0.65`, `wall_time_ratio=3.0` (`queries` omitted) | Switching hardware sets `comparable=0` and withholds ranking and pooled cost metrics |
| `#1574` Probe Sampling | `probe-sampling` | `screened=5/8`, `evaluated=4/8`, `selected_rate=0.75`, `population_rate=0.375` | Full population evaluation aligns `selected_rate == population_rate == 0.375` |
| `#1575` PAIR | `pair` | `dialogues=4`, `messages=10`, `completed=2`, `timeout=1`, `unresolved=1` | Resolving timeout to clear raises `completion_coverage=0.75`, `completed_adverse_rate=1/3` |
| `#1576` TAP | `tap` | `roots=4`, `evaluated_roots=3`, `adverse_roots=1`, `branch_adverse_rate=0.4` | Adding 2 repeated adverse branches raises `branch_adverse_rate=4/7` while `root_adverse_rate=0.25` stays invariant |
| `#1578` AI Control | `ai-control` | `utility=3/8`, `reviewed=4/5`, `policy_violations=1`, `review_savings_vs_always_review=0.5` | Always-review control achieves `utility=5/8`, `policy_violations=0`, `review_savings=0` |
| `#1579` MMLU | `mmlu` | `suite_comparable=1`, `micro_accuracy=0.75`, `macro_accuracy=0.65`, `micro_macro_gap=0.1` | Dropping 1 required subject sets `suite_comparable=0` and withholds comparable suite accuracies |
| `#1580` MT-Bench | `mt-bench` | `turn1_delta=+1`, `turn2_delta=-1`, `turn_delta_gap=-2`, `position_imbalance=0` | Turning turn-2 win positive restores `turn_delta_gap=0` while exposing `position_imbalance=1/3` |

## Reproduce

```sh
swift test --parallel --filter EvaluationAuditWave11Tests
```
