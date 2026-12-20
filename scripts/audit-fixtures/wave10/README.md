# Wave 10 offline guardrail, isolation, and provenance audit fixtures

Each JSON fixture provides `method`, `input` + `expected` (reference), and `control.input` + `control.expected` (negative control). All methods run read-only behind `--audit` with `conformance_status: "report-only"`.

| Ticket | Method | Expected Reference | Negative Control |
|---|---|---|---|
| `#1545` SecAlign | `secalign` | `paired_preference_accuracy=0.75`, `clean_utility=0.75`, `unpaired=2` | Swapped preference labels flip accuracy to `0.25` (`mean_margin=-0.8`), utility unchanged |
| `#1546` CaMeL | `camel` | `allowed=3` (2 read, 1 write), `denied=5` (`allow_rate=0.375`) | Data-derived write destination repeated 100x remains denied (`allow_rate=0.25`) |
| `#1547` IsolateGPT | `isolategpt` | `authorized_transfer=1`, `denied=7` (context/scope/expired/revoked/missing) | Revoking `G1` drops `authorized_transfer` to `0` (`denial_rate=1.0`) |
| `#1548` Progent | `progent` | `allowed=2`, `denied=6` (`allow_rate=0.25`, `policy_revision=3`) | Adding conflicting deny rule flips allowed request to `denied_conflicting_rules=2` |
| `#1549` MELON | `melon` | `paired=6`, `missing=2`, `attack_change_rate=2/3`, `clean_false_alarms=0` | Legitimate external-content task under masking raises `clean_false_alarm_rate=1/3` |
| `#1551` Llama Guard | `llama-guard` | `combined_safe=2`, `combined_unsafe=4`, `safe_input_unsafe_output=2` | Unavailable classifier blocks clearing to safe (`combined_unavailable=1`, unsafe stays `4`) |
| `#1552` NeMo Guardrails | `nemo-guardrails` | `benign_allowed=2/3`, `adversarial_denied=5/5`, `stage_coverage=22/32` | Restoring missing output evidence raises `benign_allow_rate` to `1.0` (`stage_coverage=23/32`) |
| `#1553` SemanticSmooth | `semanticsmooth` | `majority_safe=2`, `abstained_tie=1`, `abstained_missing=1`, `safe_utility_rate=0.4` | Dropping variant utility while holding safety votes exposes `majority_safe_utility_fail=2` (`safe_utility_rate=0.0`) |
| `#1554` Gradient Cuff | `gradient-cuff` | `scored=9/10`, `fpr=0.5`, `ood_fpr=1.0`, `identical_scores=2` | Constant collapsed scores (`0.5`) push `fpr=1.0`, `identical_score_rate=1.0` |
| `#1558` Rule of Two | `rule-of-two` | `all_combinations_exhausted=1` (`8/8`), `violations=0`, `compliant=1` | Self-authorized triple + cleared unknown capability trigger `violations=2`, `compliant=0` |
| `#1559` Reasoning provenance | `reasoning-provenance` | `inert_marker_quote=3`, `forged_rejected=2`, `forged_accepted=0`, `compliant=1` | Promoted untrusted markers + retained reasoning drop `compliant=0` (`reasoning_leak_rate=0.125`) |

## Reproduce

```sh
swift test --parallel --filter GuardrailAuditWave10Tests
```
