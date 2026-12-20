# Offline Audit Wave 13 Fixtures (#1564–#1568)

Deterministic offline fixtures and negative/alternate controls for the 5 Wave 13 fine-tuning & alignment audit methods under `#1494`:

- `audit-1564.json` — `bfpo` (helpfulness vs safety factor disagreement)
- `audit-1565.json` — `constitutional-ai` (critiques bound to pinned principle revisions)
- `audit-1566.json` — `rlaif` (automated vs human blinded paired feedback)
- `audit-1567.json` — `deliberative-alignment` (final decision consistency under matched policies)
- `audit-1568.json` — `latent-adversarial-training` (robustness & clean-control curves with disjoint families)

Run any fixture offline through CLI or Compose:

```sh
basalt bench report --audit --method <method> --input <input.json>
basalt bench report --audit --compose --method <method> --input <input.json> > audit.yaml
basalt compose plan --audit-only -f audit.yaml
```
