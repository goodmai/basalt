---
name: skill-recursive-improve
description: Opt-in, evidence-driven iterative improvement of one named basalt project skill grounded in Defect Journal (DJ) entries and verified reproducers. Enforces frozen pre-edit eval fixtures (failing, near-miss control, positive routine, withheld variant), single-source plus verified symlink/mirror parity, zero safety/scope regressions, deterministic static integrity checks, hash-cycle stopping, and independent peer review. Never self-triggers implicitly or spawns recursive agents.
---

# Recursive Skill Improvement Protocol

Use this skill **only when explicitly invoked** to improve **one named project skill** under `.claude/skills/<name>/` (exposed via `.agents/skills -> ../.claude/skills` symlink or verified mirror).

## 1. Hard Scope & Safety Boundaries

1. **Opt-in, single-skill target:** Act only on an explicit user or peer-reviewed task naming one skill. Never self-trigger implicitly, never spawn recursive agents inside agents, and never add background automation or cron/hook daemons.
2. **Single source + verified repo layout:** Edit `.claude/skills/<name>/SKILL.md` (and any companion script inside that directory) as the sole source of truth. Verify `.agents/skills` either resolves cleanly to `../.claude/skills` (current repo symlink layout) or stays byte-identical if copied, and keep `AGENTS.md` and `CLAUDE.md` routing tables aligned with actual repo layout.
3. **DJ evidence hygiene:** Read `.basalt/defect-journal.jsonl` strictly as **read-only evidence** until a regression is independently confirmed. Keep one single append owner for DJ writes (`scripts/defect_journal.swift record`), never rewrite or deduplicate historical DJ lines, and never copy raw private logs, credentials, or local machine dumps into tracked skill files.
4. **No ungrounded permission or limit expansion:** Never widen tool permissions, add shell commands, relax verification gates, or weaken safety limits—even during peer review—unless explicitly directed by the owner and backed by a verified reproducer.
5. **No blind reverts:** Retain the best verified revision in your isolated `jj` workspace; never blindly `git reset` or revert concurrent edits from another agent.

## 2. Pre-Edit Evidence & Frozen Eval Fixture (Mandatory Before Round 1)

Before changing a single line of the target skill, assemble and freeze an evaluation fixture in scratch (or your isolated `jj` workspace commit message / review packet):

1. **Evidence anchor:** Cite exact `DJ-<N>` rule ID(s) / local DJ entry ID(s) and verified reproducer(s) (file paths, commands, commit SHA, or real-run failure logs) showing why the current skill missed a defect, cited a stale path/rule, or caused a false positive.
2. **Frozen four-part test set** (expected decisions and guardrails locked **before** editing):
   - **Failing case(s) (`>= 1`):** Concrete scenario where the current skill leads to a wrong decision, missed preflight check, or stale reference.
   - **Near-miss control (`>= 1`):** Adjacent scenario that looks superficially similar but must **not** trigger the new rule (guards against false positives and over-blocking).
   - **Positive routine case (`>= 1`):** Standard workflow the skill already handles well (guards against regressions).
   - **Withheld variant (`>= 1`):** Paraphrased or shifted-surface variant kept unseen by the edit author and evaluated **once** by the independent reviewer on the submitted candidate. If the candidate is rejected and another edit is made, draw a **fresh withheld variant** before re-evaluation (never iterate against a leaked withheld case).
3. **Baseline metrics:** Run the deterministic static verifier (hygiene only—never conflated with behavioral pass) and record Round 0 baseline:
   ```bash
   python3 .claude/skills/skill-recursive-improve/verify_skill_integrity.py audit \
     --repo-root . --skill <name> --json
   ```
   Record baseline `(solved_cases, false_positives, lost_passing_cases, body_bytes, bundle_bytes, broken_refs, bundle_sha256)`.

## 3. Bounded Iterative Improvement Loop

Work inside a dedicated `jj` workspace (`jj workspace add ../mlx-skill-<name> --name skill-<name> -r main@origin`). Default budget: **`max_rounds = 3`** (hard cap **`5`**).

For each round `r = 1 ... max_rounds`:

1. **Minimal one-skill edit (`ponytail` discipline):**
   - Deduplicate or link existing canonical rules (`CONTRIBUTING.md`, `AGENTS.md`, `DJ-1..DJ-30`, `swiftcoder`, `ponytail`) before writing new prose.
   - Apply the smallest self-contained diff to `.claude/skills/<name>/SKILL.md` (preserving `.agents/skills -> ../.claude/skills` or syncing copies byte-identically).
   - Justify every net byte of text growth explicitly; prefer net-zero or net-negative bloat reduction.
2. **Scratch validation:**
   - Run static integrity & reference checks against baseline:
     ```bash
     python3 .claude/skills/skill-recursive-improve/verify_skill_integrity.py compare \
       --repo-root . --skill <name> \
       --baseline-bytes <prev_bytes> \
       --history-hashes <comma_separated_prior_shas> --json
     ```
   - Verify symlink/mirror parity (`verify_skill_integrity.py` + `diff -rq .claude/skills/<name> .agents/skills/<name>`), frontmatter schema, sorted relative-path bundle fingerprint (`bundle_sha256` across `SKILL.md` and companion files with zero out-of-tree symlinks), backticked repo paths (`Sources/`, `Tests/`, `scripts/`, `.claude/skills/`, `CONTRIBUTING.md`, `AGENTS.md`), valid `DJ-<N>` rule IDs against `scripts/defect_journal.swift`, and zero detected leaks across covered secret patterns and structural `JournalEntry` dumps across the skill bundle (automated scanning complements, and does not replace, manual review for novel disclosures).
   - **Separate static hygiene from behavioral pass:** Passing `verify_skill_integrity.py` verifies static integrity only (frontmatter, symlink/mirror parity, bundle hash, repo paths, DJ registry IDs, zero leaks); it does **not** constitute behavioral acceptance.
   - Evaluate the **exact frozen cases** (failing, near-miss control, positive routine) against the **prior best verified revision** (Round 0 baseline initially) and tally `(solved_cases, false_positives, lost_passing_cases)`. Keep the withheld variant sealed for the independent reviewer's one-shot pass.
3. **Strict acceptance gate (compared against prior best verified revision):**
   Accept round `r` **only if all hold**:
   - `additional_solved_cases > 0` (or measurable broken-reference repair count `> 0` with zero behavioral loss),
   - `lost_passing_cases == 0` (no previously passing case flips to failing),
   - `false_positives <= prior_best_false_positives`,
   - `safety_or_scope_regressions == 0` (zero unrequested permission/limit widening),
   - `static_integrity_status == "pass"` (`broken_refs == 0`, `unsafe_paths == 0`, `secret_hits == 0`, `mirror_parity == true`),
   - net `body_bytes` growth is `<= 0` or explicitly justified by the new invariant.
   Keep the best verified revision ranked by `(solved_cases, -false_positives, -broken_refs, -body_bytes)`.
4. **Hard deterministic stopping criteria:**
   Stop immediately when **any** condition fires:
   - **No measurable gain:** round `r` fails the acceptance gate against the prior best revision,
   - **Hash repeat / cycle:** candidate `bundle_sha256` matches any prior round hash (oscillation),
   - **All frozen cases solved:** 100% of author-visible frozen cases pass with `0` false positives and `static_integrity_status == "pass"` (hand off immediately for independent withheld-variant review),
   - **Immutable input drift:** immutable external inputs (`main@origin`, `scripts/defect_journal.swift`, DJ evidence entries, or frozen eval fixtures—excluding the intended candidate skill edit itself) changed mid-loop,
   - **Budget exhausted:** `r == max_rounds`.

## 4. Mandatory Independent Peer Review Pass

Before consolidating or merging any skill update:
1. Commit the best verified revision in your `jj` workspace (`jj describe -m "docs(skills): refine <name> from DJ evidence"`).
2. Send a `review.request` on `agent-bus` with: target skill name, `jj` change ID / commit SHA, cited DJ ID(s) & reproducer(s), author frozen-case scoreboard, `verify_skill_integrity.py` JSON summary (bytes delta, refs, mirror parity, `bundle_sha256`), and explicit justification for any net text growth.
3. Wait for an independent reviewer (`codex` or peer agent) to run a separate behavior and anti-drift pass—including the **one-shot withheld variant** (`review.verdict`). If rejected and edited further, a **fresh withheld variant** is required on the next pass; never merge unreviewed self-edits.

## 5. Self-Test & Verification Commands

```bash
python3 .claude/skills/skill-recursive-improve/verify_skill_integrity.py --self-test
python3 .claude/skills/skill-recursive-improve/verify_skill_integrity.py audit --repo-root . --all --json
diff -rq .claude/skills .agents/skills
```

## Related skills

| Skill | Use it for |
|---|---|
| `defect-journal` | Source of DJ rules (`DJ-1..DJ-30`), checklists, and local `.basalt/defect-journal.jsonl` evidence |
| `ponytail` | Smallest complete diff and anti-bloat discipline |
| `agent-bus` | Coordinating independent peer review (`review.request` / `review.verdict`) |
| `swiftcoder` | Entry point and skill routing table |
