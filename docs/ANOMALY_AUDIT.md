# Aggregate anomaly audit

For [#1540](https://github.com/goodmai/basalt/issues/1540), use one independently reviewed model per observation at a fixed scanner revision and threshold. The [research context](https://arxiv.org/abs/2602.03085) motivates redaction. This offline report reads only aggregate outcomes and performs no detection.

Run the synthetic negative control from the repository root.

```sh
echo '{"scanner":"fixture@1","budget":100,"tp":0,"tn":100,"fp":0,"fn":0,"unreviewed":0}' | python3 scripts/anomaly_audit.py
python3 scripts/anomaly_audit_test.py
```

Expect full coverage, zero observed false alarms and an upper 95% confidence bound near 3.70%. Sensitivity is null because the control contains no positives.

Use exactly the fields shown. The budget counts all planned models. Put missing or unresolved decisions in unreviewed. Reviewed models fall into true positive, true negative, false positive or false negative counts according to independent reference labels. Counts must reconcile with the budget. The false alarm rate uses reviewed negative controls and sensitivity uses reviewed positives. Both exclude unresolved decisions. Each rate has a two-sided [Wilson interval](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) or null for an empty denominator. Related checkpoints and selective exclusions can invalidate the uncertainty estimate. Never include samples or identifiers. The scanner field carries only a public name and revision. Invalid input produces no report.
