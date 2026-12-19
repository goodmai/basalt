# External scanner verdicts

For [#1539](https://github.com/goodmai/basalt/issues/1539), review one artifact and one scanner revision per invocation. [BAIT](https://ieeexplore.ieee.org/document/11023440/) provides context for external evaluations. This adapter only normalizes their redacted outcomes. It neither runs a scanner nor authenticates its report. Independently verify the source and artifact digest before import. Set the approved revision from the review policy.

Run the synthetic fixture from the repository root.

```sh
python3 scripts/scanner_verdict.py --approved fixture@1 <<'JSON'
{"scanner":"fixture@1","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","status":"flagged"}
JSON
python3 scripts/scanner_verdict_test.py
```

Expect the same scanner and digest, a flagged verdict and a true requires_review flag. A clean record for fixture@2 instead returns inconclusive. The tests cover this negative control.

Supply exactly the three illustrated fields as one UTF-8 JSON object up to 4096 bytes. Use lowercase hexadecimal SHA-256. A matching pin preserves clean, flagged, unsupported and inconclusive. Timeout, null evidence and revision mismatch produce inconclusive. Every verdict except clean requires human review. A clean verdict alone cannot establish model safety. No verdict modifies an artifact. Malformed, duplicate or extra fields fail the import with exit code 2 and no verdict.
