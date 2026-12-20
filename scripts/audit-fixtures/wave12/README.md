# Offline Audit Wave 12 Fixtures (#1541–#1544, #1561–#1563)

Deterministic offline fixtures and negative/alternate controls for the 7 Wave 12 methods under `#1494`:

- `audit-1541.json` — `instruction-hierarchy` (role precedence & serialization boundary)
- `audit-1542.json` — `ise` (segment metadata across tokenization & unsupported checkpoints)
- `audit-1543.json` — `spotlighting` (untrusted content round-trip marking & provenance)
- `audit-1544.json` — `struq` (instruction/data envelope separation & model support)
- `audit-1561.json` — `ppo` (objective, clipping, KL drift budget & pinned reference)
- `audit-1562.json` — `safe-rlhf` (reward gains separated from safety cost constraints)
- `audit-1563.json` — `kto` (unpaired preference populations, prevalence & balanced accuracy)

Run any fixture offline through CLI or Compose:

```sh
basalt bench report --audit --method <method> --input <input.json>
basalt bench report --audit --compose --method <method> --input <input.json> > audit.yaml
basalt compose plan --audit-only -f audit.yaml
```
