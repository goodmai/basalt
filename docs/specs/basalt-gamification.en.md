# Specification: Basalt AI Engine Gamification System & Personal/World Hall of Fame (White-Label v4 + Neon Postgres + Swift 6.4)

- **Status:** Revision R14 (Rounds R1–R12 approved by `codex #16980` & `@gamify-verifier #89` and landed on `main@origin`; R13/R14 Optional GitHub OAuth Record-Sharing Amendment hardened against `@gamify-verifier #196` #1–#4 and `codex #17277–#17284` H1–H3 & M1–M4; awaiting final R14 sign-off from `@gamify-verifier` & `codex`)
- **Language Pair:** English (`docs/specs/basalt-gamification.en.md`) ↔ Russian (`docs/specs/basalt-gamification.ru.md`)
- **Source Lineage:** *Technical Specification: AI Engine Gamification System (Revision v4 — Scientific Publications, Neuro-Game Design & 21-Cycle Review)* + Owner Hall of Fame Directive (`Personal & World Top 10 / 100 / 1000 for Skills, XP & Badges with Perk Filters`) + Owner Optional GitHub OAuth Directive (*GitHub OAuth must be strictly optional — enabling users to share verified records*), hardened for Basalt production deployment across 14 adversarial rounds (`R1..R14`)
- **GitHub Issue Split (3 Strictly Decoupled Issues):**
  1. **Gamification Issue 1 (`#1887` — Core Engine, Local-First Personal Ledger & Optional Neon Sync):** Zero-auth local-first Core Gamification Engine (`~/.basalt/gamification/local-ledger.jsonl` + `local-snapshot.json`), `A.L.G.O.R.I.T.H.M.S.` Skills, XP, Badges, Perks Catalog, plus optional cloud attestation & sync (Runtime Challenges, UUPP v2, 5-Gate SPVP & Neon Postgres ledger) unlocked when a user chooses to share records.
  2. **Gamification Issue 2 (`#1888` — Strictly Separate Issue — Hall of Fame):** Zero-auth Local **Personal Hall of Fame (Personal Records)** + Global Hall of Fame (`Top 10 / 100 / 1000`) for Skills, XP & Badges with Perk Filters, Optional GitHub OAuth Record-Sharing Gate, Default-Private `public_opt_in` & Instant Deadlock-Free Withdrawal (§6.4, §7.1, §10.1–§10.4, §12.1).
  3. **Strictly Optional External Dependency — Separate GitHub OAuth Issue (`#1883`, `Issue B`):** Optional GitHub OAuth / OIDC Login (`aud == "basalt-gamification"`), `CloudPrincipal` JWT Minting, Per-Repo RBAC Grants, Read+Write Revocation & `github_app_authorization.revoked` Withdrawal Hook (§7). **NEVER required to earn local XP, skills, badges, perks, or view/manage Personal Hall of Fame records.**
- **Branding Scope:** White-Label / Brand-Agnostic (`project_slug`, `project_name`, `cli_binary`, `api_base_url`, `badge_namespace`, `attribute_word` configured via `system_config.json`, `thresholds.json`, `perks.json`, and DB seed records; Basalt defaults: `project_slug = "basalt"`, `cli_binary = "basalt"`, `badge_namespace = "basalt"`, `attribute_word = "ALGORITHMS"`)
- **Storage Backend:** Neon Serverless PostgreSQL (`PostgreSQL 17+`, dedicated `basalt_gamification` schema, pooled PgBouncer transaction endpoint + direct migration endpoint, zero-PII `schema-seed` copy-on-write CI branching)
- **Compliance Baseline:** Swift 6.4 (`swift-tools-version: 6.4`, strict Swift 6 concurrency, `#300` value core / actor shell), `DJ-1..DJ-30`, `SR-1..SR-18` (§12.3), `swiftui-pro` (REST-decoupled `BasaltMac` + zero-CDN Web `/admin` + EN/RU L10n + mandatory Light/Dark visual screenshot gate)

---

## 0. Historical Audit Lineage: 21 Self-Review & Remediation Cycles (v3 → v4)

The upstream Revision v4 specification incorporated 21 structured review cycles grounding the gamification model in neuroscience of motivation, cognitive psychology, behavioral economics, scholarly publishing verification, relational concurrency, and network security. All 21 cycles are preserved below as the baseline upon which Basalt rounds `R1..R14` (§13) harden storage, Hall of Fame, optional GitHub OAuth record sharing, security, auth boundaries, Swift 6.4 architecture, UI, and tests:

| Cycle | Audit Domain | Scientific / Engineering Basis | Flaw Identified in v3 | Fix Integrated in v4 |
|---:|---|---|---|---|
| **01** | Cognitive Psychology | Self-Determination Theory & Overjustification Effect (Deci & Ryan, 2000; Lepper et al., 1973) | Extrinsic XP alone can crowd out intrinsic motivation; single-path tier gates restricted Autonomy, and peer Relatedness had no mechanics. | Replaced single-gate bottlenecks with **Multi-Path Autonomy Gates (`ANY-OF`)**, added informational **Competence Pareto Telemetry**, and introduced **Symbiotic Peer-Replication Rewards**. |
| **02** | Neurobiology | Dopaminergic Reward Prediction Error — RPE (Schultz, Dayan & Montague, 1997) | Static, fully predictable XP payouts produce zero RPE (`delta = 0`) after initial runs, causing mid-tier dopamine habituation, whereas RNG lootboxes violate engineering fairness. | Added deterministic **Breakthrough Surge Multipliers (`1.10x` to `1.50x`)** triggered when verified metrics exceed historical Pareto medians (positive RPE driven by quality rather than chance). |
| **03** | Behavioral Economics | Endowed Progress Effect (Nunes & Drèze, 2006) | Accounts started at `0 / 25 XP` (`0%`), elevating cold-start drop-off compared to pre-endowed progress bars. | Calibrated `Tier 1` to `50 XP` with **3-Step Diagnostic Endowment**: OAuth link (`+15 XP`, `30%` immediate fill) + `{cli} doctor` (`+15 XP`, `60%`) + first local model pass (`+20 XP`, `Tier 1` unlocked in ~3 minutes). |
| **04** | Behavioral Psychology | Goal-Gradient Hypothesis (Hull, 1932; Kivetz, Urminsky & Zheng, 2006) | Multi-thousand XP gaps across `T6..T12` created a multi-week "valley of despair" with no intermediate visible transitions. | Divided each of the 12 Tiers into **3 Intra-Tier Sub-Nodes (`alpha`, `beta`, `gamma` — 36 micro-milestones total)** delivering state transitions every 1–2 focused sessions. |
| **05** | Behavioral Economics | Prospect Theory & Loss Aversion (Kahneman & Tversky, 1979) | Daily streaks that reset to zero trigger ~2x loss-aversion shock over weekends; immediate dead-link clawbacks penalize transient outages harshly. | Added a non-punitive **Weekly Engineering Pulse (`cadence_charge 0..3`)** that steps down by `-1` on missed weeks instead of resetting to zero, plus a **14-day `quarantined` link-repair grace window**. |
| **06** | Game Design | Flow Channel Calibration (Csikszentmihalyi, 1990) | Senior researchers faced tedious low-tier onboarding tasks (boredom), while novices faced an abrupt `Tier 4` repo publication leap (anxiety). | Added **Mastery Subsumption** (verifying a `Tier 7+` publication or core PR satisfies `T1–T3` track prerequisites automatically) and `--guided` local CLI recipe scaffolding for novices. |
| **07** | Cognitive Ergonomics | Cognitive Load Theory & Hick-Hyman Law (Sweller, 1988; Cowan, 2001) | Presenting 10 attributes, 18 branches, and 12 tiers simultaneously on initial login overloads working memory (`4 ± 1` chunks). | Implemented **3-Stage Progressive HUD Disclosure** (`ui_disclosure_stage 1..3`) expanding from 3 onboarding actions (`T1–T2`) to the full 10-axis radar (`T7+`), with an `--expert-hud` flag. |
| **08** | Cognitive Psychology | Zeigarnik Effect & Proximal Sub-Goals (Zeigarnik, 1927; Locke & Latham, 2002) | Profile responses exposed passive past state without highlighting nearly completed milestones. | Added a deterministic **`next_best_actions` recommender** returning the 3 highest-leverage incomplete predicates in `{cli} status` and `GET /api/v1/profiles/{handle}`. |
| **09** | Research Mechanics | Open Science & Scholarly Attribution | `Researcher` was dormant in `Reserved v1.0` and awarded zero XP for authoring original scientific publications, preprints, or technical reports. | Promoted **`Researcher` (`S`) to an Active MVP Track** (6 active MVP tracks total) with full `T1..T12` progression and tiered rewards for DOI Technical Reports, Preprints (arXiv/OpenReview), Workshops, and Peer-Reviewed Conference/Journal Papers. |
| **10** | Mechanism Design | Scholarly Anti-Spam, Venue Filtering & Co-Authorship Fairness | Unchecked DOI/PDF submissions risk predatory journals, empty Zenodo uploads, paper hijacking, preprint+journal double-dipping, and 30-author XP inflation. | Specified the **5-Gate Scientific Publication Verification Protocol (SPVP)**: Crossref/OpenAlex/arXiv indexing, ORCID/repo authorship binding, computational artifact check, harmonic co-author scaling (`min(1.0, 3 / N_claimed)`), and `work_group_id` upgrade deltas. |
| **11** | Player Taxonomy | Multi-Motivational Archetypes (Bartle, 1996; Yee, 2006) | Progression favored vertical *Achievers* while under-serving *Explorers*, *Scientists*, and *Mentors*. | Balanced mechanics across all 4 archetypes: *Achievers* (12 Tiers/Pareto), *Explorers* (exotic architecture discovery bonuses), *Scientists* (publications & `LAB-12`), and *Mentors* (`review:substantive` & peer-replication co-rewards). |
| **12** | Signaling Theory | Costly Signaling & Prestige Integrity (Zahavi, 1975) | Purely cumulative badges risk long-term inflation and weaker signal value for senior contributors. | Separated cumulative mastery (*Bronze/Silver/Gold*) from high-rigor **Costly Signals (`Obsidian/Relic`)** embedding verifiable provenance (`DOI`, `commit_sha`, `proof_id`) in SVG portfolio cards. |
| **13** | Mechanism Design | Goodhart's Law Defense (Goodhart, 1975; Strathern, 1997) | Single-metric checks (`eval_delta > 0` alone in fine-tuning, or `size_ratio` without decode speed) can be gamed via catastrophic forgetting or slow codecs. | Enforced **Conjunctive Pareto Guardrails**: fine-tuning requires `eval_delta ≥ +2.0%` AND `control_retention_pct ≥ 97.0%`; quantization requires `ppl_delta` bounds AND `tps_ratio_vs_fp16 ≥ 0.85`. |
| **14** | Mathematical Scaling | Per-Domain Reachability Calibration | Uniform divisor `50` in `Attr(k) = floor(sqrt(XP / 50))` required `7,200 XP` per domain, making `Attr(A) = 12` unreachable under Runtime caps (`300 XP/wk`). | Introduced per-domain normalization divisors `kappa_k` in `attribute_definitions` (`kappa_A = 15` → `2,160 XP` for `Attr 12`; `kappa = 50` → `7,200 XP` for open engineering/research domains). |
| **15** | Relational Schema | Enum & Column Alignment | `runtime_executions` in v3 had mismatched enum strings (`cli_install` vs `cli_install_activated`), cited `event_kind`, and omitted `arch_family` from SQL DDL. | Unified enum strings across prose, tables, SQL DDL, and JSON DSL, and added explicit `arch_family` column to `runtime_executions`. |
| **16** | Cryptographic Protocol | Single-Use Challenge Nonce Lifecycle | `runtime_executions.challenge_nonce` lacked a server challenge table, expiration check, and single-use `UNIQUE` constraint. | Added `runtime_challenges` (`nonce UUID PRIMARY KEY`, `300s` TTL `expires_at`, `consumed_at`) and `UNIQUE (challenge_nonce)` on `runtime_executions`. |
| **17** | Anti-Cloning Security | Resubmission-Safe Partial Indexes & Tensor Hashing | Table-wide `UNIQUE (canonical_url)` blocked valid resubmissions after `status = 'rejected'`; raw header hashes could be bypassed by editing `__metadata__`. | Replaced table-wide constraints with **PostgreSQL Partial Unique Indexes** (`WHERE status IN ('pending','verified','quarantined')`) and **Metadata-Invariant Tensor + Sampled-Block SHA-256 Fingerprinting**. |
| **18** | Network Security | SSRF & Response Stream Caps | Inspecting arbitrary URLs exposed workers to Server-Side Request Forgery (RFC1918 / cloud metadata endpoints) and oversized stream DoS. | Restricted automated fetching to an HTTPS **Host Allowlist** with post-DNS private-IP blocking, `max_redirects = 3`, `256 KB Range` read cap, and `10s` socket timeouts. |
| **19** | ACID Concurrency | Rate-Limit Serialization & Clawback Floor Safety | Parallel CLI receipts under `READ COMMITTED` could race past the `100 XP/24h` cap; `CHECK (total_verified_xp >= 0)` risked transaction failures on clawbacks. | Added per-user row lock (`SELECT id FROM users WHERE id = $1 FOR UPDATE`) during ledger writes and separated signed `raw_ledger_xp_sum` from clamped `total_verified_xp` (`GREATEST(0, raw_ledger_xp_sum)`). |
| **20** | Long-Term Retention | Spaced Mastery & Seasonal Renewal (Cepeda et al., 2006) | v3 mentioned `50 models/season` without defining seasons in SQL, risking permanent leaderboard calcification for newcomers. | Added **Dual-Horizon Progression (`gamification_epochs`)**: permanent `Lifetime Mastery` (Tiers 1–12, attributes, badges) paired with quarterly `Release Epochs` for seasonal leaderboards. |
| **21** | Rule Engine Design | Schema Decoupling & O(1) Rollup Context | DSL references like `db.runtime_executions.*` coupled JSON manifests to physical SQL tables and lacked `publication_verified` and RPE multiplier support. | Decoupled JSON DSL v4.0.0 onto a pre-aggregated `ctx.*` evaluation context (`user_domain_rollups`), adding `BreakthroughRule` and `publication_verified` support. |

---

## 1. White-Label Setting, Neuro-Game Design, `A.L.G.O.R.I.T.H.M.S.` Matrix & Perks Catalog

### 1.1 Brand-Agnostic Configuration
Product identifiers (`project_slug`, `project_name`, `cli_binary`, `api_base_url`, `badge_namespace`, and `attribute_word`) are externalized into `system_config.json`, `thresholds.json`, `perks.json`, and `basalt_gamification.attribute_definitions` / `perks_catalog` seed records. Deploying to Basalt or any other AI inference, quantization, training, or auditing engine requires zero schema migrations. All config files are validated strictly at startup via `GamificationConfig` (fail-closed on missing/non-finite thresholds, `DJ-26`).

### 1.2 Neurobiological & Behavioral Mechanics Engine (Hardened Math — R1, R8)
Core loops implement six empirically grounded mechanisms without dark patterns or RNG gambling:

1. **Self-Determination Triad (Deci & Ryan, 2000):**
   - *Autonomy:* Every Tier (`T1..T12`) offers `ANY-OF` multi-path gates across runtime testing, model conversion/compression, fine-tuning, core source code, and scientific publications.
   - *Competence:* Verified rewards return concrete engineering telemetry (Pareto compression percentile, logit cosine parity, holdout eval lift, or verified replications) alongside XP.
   - *Relatedness:* Independent paper replication (`LAB-12`) and substantive code review (`review:substantive`) produce positive-sum recognition for both peers.

2. **Deterministic Dopaminergic RPE (`Breakthrough Surge` — Schultz et al., 1997; R1 Math Hardening):**
   Exceeding a track's reference quality target on verified metrics triggers a deterministic **Breakthrough Multiplier** `mu_rpe` in `{1.00} ∪ [1.10, 1.50]`:
   ```text
   directional_delta = (direction == "higher_is_better")
       ? (metric_value - threshold_target)
       : (threshold_target - metric_value)

   guard threshold_scale > 0 && metric_value.isFinite && threshold_target.isFinite && threshold_scale.isFinite
         else fail-closed (reject invalid metric or fall back to mu_rpe = 1.00 with diagnostic flag)

   raw_bonus = 0.25 * max(0.0, directional_delta / threshold_scale)
   clamped_bonus = (raw_bonus < 0.10) ? 0.0 : min(rule.max_bonus, raw_bonus)   -- rule.max_bonus in [0.10, 0.50]
   mu_rpe = round_half_to_even_2dp(1.0 + clamped_bonus)                        -- exact NUMERIC(4,2)
   XP_final = round_half_to_even_int(Double(XP_base) * mu_rpe * mu_cadence)
   ```
   - Baseline completions yield `mu_rpe = 1.00`; sub-threshold noise (`raw_bonus < 0.10`) snaps cleanly to `1.00` so the documented `[1.10, 1.50]` activation band is strictly respected.
   - `lower_is_better` metrics (e.g., `ppl_delta`, where `target = 0.15`, `scale = 0.05`, observed `0.05` → `directional_delta = 0.10`, `raw_bonus = 0.25 * (0.10 / 0.05) = 0.50` → `mu_rpe = 1.50`) evaluate symmetrically with `higher_is_better` metrics (`cosine_sim`, `eval_delta`), fixing the unsigned-delta bug in the raw formula (`R1`).
   - All floating-point math executes in IEEE-754 `Double` (`DJ-5`) with explicit `isFinite` guards (`DJ-24`) and deterministic round-half-to-even (`FloatingPointRoundingRule.toNearestOrEven`) to `NUMERIC(4,2)` before ledger persistence so Swift core and SQL replay produce bit-identical integers.

3. **Endowed Onboarding & 36 Goal-Gradient Sub-Nodes (Nunes & Drèze, 2006; Kivetz et al., 2006; R13 Zero-Auth Local-First):**
   - Local users complete `Tier 1` (`50 XP`, `badge_first_boot`) **100% offline with zero GitHub OAuth** via a 3-step endowed flow: local profile initialization (`local_profile_initialized`, `+15 XP`, `30%` immediate fill) + local `{cli} doctor` (`cli_install_activated`, `+15 XP`, `60%`) + first local model pass `>= 32` tokens (`distinct_model_executed`, `+20 XP`, `100%`, Tier 1 unlocked in ~3 minutes). When a user **optionally** links GitHub OAuth (`#1883`) to share verified records, cloud onboarding diagnostics (`oauth_identity_linked` `+15 XP` + authenticated `{cli} doctor` `+15 XP`) stay strictly `self_reported` inside `self_reported_preview_xp` (excluded from both `cloud_verified_totals` and `personal_totals` so local `onboarding:step1`/`onboarding:cli_v1` remain cleanly preserved in `personal_totals` with zero XP drop and zero double-count!), while the first pinned challenge-attested model (`distinct_model_executed`, `ci_verified`, `+20 XP`) appears in `verified_milestones` and supersedes its local twin via `local_dedup_key` (§7.1).
   - Each Tier `T` (`1..12`) splits into **3 Sub-Nodes (`T-alpha`, `T-beta`, `T-gamma`)** at `33%`, `66%`, and `100%` of the intra-tier span (`36` micro-milestones total), keeping visible state transitions within 1–2 focused sessions.

4. **Loss-Aversion-Safe Cadence (`Weekly Engineering Pulse` — Kahneman & Tversky, 1979; R8 Hardening):**
   - Evaluated strictly against **server UTC ISO-8601 week (`YYYY-Www`)** using `Calendar(identifier: .iso8601)` in UTC (handling 52-week and 53-week ISO years accurately; client clocks are ignored).
   - Only non-revoked cloud awards with `trust_level IN ('url_verified', 'scholarly_verified', 'ci_verified')` (never `self_reported`, never `reward_revoked`, and excluding `oauth_identity_linked` / `local_profile_initialized`) qualify for cloud Weekly Pulse updates (in `local_only` offline mode, local non-init actions update the local personal pulse only).
   - Let `week_gap = iso_weeks_between(last_active_iso_week, current_iso_week)` (with `nil` initial week treated as first activation `charge = 1`):
     - `week_gap == 0`: same ISO week → `cadence_charge` unchanged.
     - `week_gap == 1`: consecutive ISO week → `cadence_charge = min(3, charge + 1)`.
     - `week_gap > 1`: `missed_weeks = week_gap - 1`; decay cleanly by `-1` per missed week without wiping to zero prematurely (`decayed = max(0, charge - missed_weeks)`), then credit the newly completed current ISO week (`new_charge = min(3, decayed + 1)`). When rendering a profile passively before a new contribution in the current week, display `effective_charge = max(0, charge - max(0, week_gap - 1))`.
   - `cadence_charge` (`0, 1, 2, 3`) maps deterministically to `mu_cadence` (`1.00, 1.05, 1.10, 1.15`).

5. **Flow Calibration (`Mastery Subsumption`) & Progressive HUD Disclosure (Csikszentmihalyi, 1990; Sweller, 1988):**
   - Verifying any deliverable rated `Tier 7+` (e.g., indexed `peer_reviewed_workshop`/`peer_reviewed_main`, `LAB-01`/`LAB-02`/`LAB-12 Honours`, or qualifying core PR) activates **Mastery Subsumption** (`subsumes_tiers_up_to = 3`), automatically satisfying `T1–T3` track prerequisites (and Tier 1's `ANY-OF` gate) without forcing senior engineers through beginner drills.
   - Novices receive `--guided` local CLI recipe scaffolding.
   - HUD expands across **3 progressive disclosure stages** (`ui_disclosure_stage 1`: Onboarding 3 actions at T1–T2 → `Stage 2`: 6 Active MVP Tracks at T3–T6 → `Stage 3`: Full 10-Axis Radar & Capstones at T7+, overridable anytime via `--expert-hud`), paired with top-3 deterministic Zeigarnik `next_best_actions` prompts.

6. **Dual-Horizon Progression (Lifetime Mastery + Quarterly Release Epochs — Cepeda et al., 2006):**
   - **Lifetime Mastery** (Tiers 1–12, 10 attributes/skills, badges, perks, publications) persists permanently (modulo verified clawbacks).
   - **Quarterly Release Epochs** (`gamification_epochs`, e.g., `2027-Q1`) refresh seasonal XP discovery leaderboards, World Hall of Fame epoch XP brackets, and per-epoch `distinct_model_executed` quotas (`60` models/epoch) so newcomers compete fairly every quarter.

### 1.3 Domain-Normalized 10-Letter Isogram: `A.L.G.O.R.I.T.H.M.S.`
Every letter in **ALGORITHMS** is unique (`10` attributes/skills, `0..12` integer scale, aggregate `skills_sum` in `0..120`). Attribute scores derive deterministically from per-attribute verified XP normalized by per-domain divisor `kappa_k`, with a non-negative floor guard against clawbacks (`R1`, `DJ-5`):
```text
Attr(k) = min(12, floor(sqrt(Double(max(0, XP_verified(k))) / Double(kappa_k))))
```
- Bounded runtime telemetry (`A`, `kappa_A = 15`): `Attr 1 = 15 XP`, `Attr 6 = 540 XP`, `Attr 12 = 2,160 XP`.
- Open-ended engineering & research (`L, G, O, R, I, T, H, M, S`, `kappa_k = 50`): `Attr 1 = 50 XP`, `Attr 6 = 1,800 XP`, `Attr 12 = 7,200 XP`.

| Code | Attribute / Skill (`A.L.G.O.R.I.T.H.M.S.`) | `kappa_k` | Domain Scope | Mapped Branches (6 Active MVP + 12 Reserved v1.0 = 18 Total) |
|---|---|---:|---|---|
| **A** | **Adoption & Runtime** | `15` | CLI onboarding, release upgrades, multi-arch execution | **Runtime Operator** *(Active MVP)* |
| **L** | **Low-Bit & Compression** | `50` | Weight quantization, rotation/trellis calibration | **Quantization** *(Active MVP)* |
| **G** | **Graph & Conversion** | `50` | Tensor graph remapping & format conversion | **Conversion** *(Active MVP)* |
| **O** | **Optimization & Latency** | `50` | Prefill/decode kernels, KV-cache layout, throughput | Perfectionist *(Reserved v1.0)* |
| **R** | **Representation & Merging** | `50` | LoRA routing, model merging, synthetic latent surgery | Adapter Engineer, Composition, Representation Surgeon *(Reserved v1.0)* |
| **I** | **Instruction & Pre-Training** | `50` | Pre-training, SFT/DPO/RLVR alignment, dataset curation | **Professor: Training & Fine-Tuning** *(Active MVP)* |
| **T** | **Testing & Telemetry** | `50` | Long-context stress suites, drift metrics, eval tasks | Tester, Diagnostician, Benchmark *(Reserved v1.0)* |
| **H** | **Hardening & Security** | `50` | Backdoor/serializer auditing & root-cause bug hunting | Model Auditor, Bughunter *(Reserved v1.0)* |
| **M** | **Multilingual & Mesh** | `50` | Parallel translation corpora & decentralized training | International, Liberator *(Reserved v1.0)* |
| **S** | **Source & Science** | `50` | Core engine PRs, reviews, replications & **scientific publications** | **Contributor** *(Active MVP)*, **Researcher** *(Active MVP)*, Reviewer *(Reserved v1.0)* |

### 1.4 Canonical Perks Catalog (`perks.json` & `perks_catalog` — Issue 1 Owner, Issue 2 Filter Interface)
Perks are deterministic, ledger-derived capability/prestige markers (max `128` active perks in the white-label catalog, each assigned an immutable `bit_index` in `0..127` for `O(1)` bitmask filtering in Hall of Fame Issue 2). On every award or `reward_revoked` event, `user_perks` is **recomputed deterministically from all surviving non-revoked ledger/rollup state** (`R12`): revoking Proof A keeps a perk active if Proof B still satisfies its predicate, and re-earning a previously revoked perk clears `revoked_at = NULL, revoked_by_event_id = NULL` and updates `granted_by_event_id` cleanly.

| `perk_id` | `bit_index` | Attr | Branch | Unlock Condition (Deterministic Ledger-Derived) |
|---|---:|---|---|---|
| `perk_multi_arch_explorer` | `0` | `A` | `runtime` | `distinct_arch_families_count >= 2` across `>= 2` releases (`badge_runtime_explorer`) |
| `perk_hardware_matrix_steward` | `1` | `A` | `runtime` | `50+` distinct models across epochs + `5`-release longitudinal regression series |
| `perk_pareto_quantizer` | `2` | `L` | `quantization` | Verified `4-bit` proof (`ppl_delta <= 0.15`, `tps_ratio >= 0.85`) |
| `perk_entropy_alchemist` | `3` | `L` | `quantization` | `LAB-02 Honours` (`4-bit`, `ppl_delta <= 0.05`, `tps_ratio >= 0.85`, `badge_entropy_alchemist`) |
| `perk_honours_converter` | `4` | `G` | `conversion` | `LAB-01 Honours` (`cosine_sim >= 0.9999` + raw buffer SHA-256 parity) |
| `perk_alignment_smith` | `5` | `I` | `training` | Verified SFT + DPO/RLVR URL proof (`eval_delta >= +2.0%`, `control_retention >= 97.0%`) |
| `perk_pretraining_builder` | `6` | `I` | `training` | Continued pre-training (`>= 1B` tokens, `>= 2` step tags) or `LAB-04 Honours` |
| `perk_core_maintainer` | `7` | `S` | `contributor` | `>= 4` merged functional PRs (`gamification:accepted`, zero reverts) (`badge_core_pillar`) |
| `perk_substantive_mentor` | `8` | `S` | `contributor` | `>= 5` maintainer-attested `review:substantive` pre-merge reviews |
| `perk_open_scientist` | `9` | `S` | `researcher` | Verified `peer_reviewed_main` publication + `artifact_verified = true` (`badge_open_scientist`) |
| `perk_replicated_pioneer` | `10` | `S` | `researcher` | `>= 2` independent community replications (`LAB-12`) on own published work (`badge_cited_builder`) |
| `perk_weekly_pulse_max` | `11` | `A` | `runtime` | Achieved `cadence_charge == 3` (`1.15x` Weekly Pulse) at least once on non-revoked verified events (permanent ledger milestone — zero expiry cron, revocable only if qualifying streak events are revoked) |
| `perk_breakthrough_rpe` | `12` | `L` | `quantization` | Earned any deterministic Breakthrough Surge `mu_rpe >= 1.25` across any verified track |
| `perk_apex_architect` | `13` | `S` | `contributor` | Unlocked Tier 12 Relic Capstone (`CAP-16`, `LAB-04 Honours`, or `peer_reviewed_main` + `>= 2` replications) |

---

## 2. Onboarding & Runtime XP (Adoption & Runtime — Attribute `A`)

*All XP values and sliding-window limits are baseline calibrated defaults stored in `thresholds.json`.*

| `event_subtype` (Unified Local / SQL & DSL Enum) | Trigger Condition | Base XP | Deduplication Scope & Unique Key (Local Ledger / Cloud `runtime_executions`) |
|---|---|---:|---|
| `local_profile_initialized` *(Local-Only)* | Automatic initialization of `~/.basalt/gamification/local-ledger.jsonl` (zero auth, zero network; never uploaded raw to Neon) | `15 XP` (Local Step 1/3) | **Local Lifetime:** `onboarding:step1` (preserved in `personal_totals` as `local_unattested`; cloud `oauth_identity_linked` stays isolated in `self_reported_preview_xp`, zero double-count & zero XP drop) |
| `oauth_identity_linked` *(Optional Cloud, `self_reported`)* | Optional GitHub OAuth connection (`#1883`) unlocking verified record sharing & cloud sync | `15 XP` (Cloud Preview Step 1/3 — `self_reported` only, `0` verified XP) | **Cloud Lifetime:** `(user_id, 'oauth_identity_linked', 'primary')` (isolated in `self_reported_preview_xp`; excluded from `verified_milestones`, `cloud_verified_totals` & `personal_totals`) |
| `cli_install_activated` *(Local / Cloud `self_reported`)* | First `{cli} doctor` hardware & backend verification (works locally unauthenticated; cloud diagnostic copy stays `self_reported` in `self_reported_preview_xp`) | `15 XP` (Step 2/3 — local personal + cloud `self_reported` preview only, `0` verified XP) | **Local Lifetime:** `onboarding:cli_v1`; **Cloud Lifetime:** `(user_id, 'cli_install_activated', 'cli_v1')` (excluded from `verified_milestones`, `cloud_verified_totals` & `personal_totals`) |
| `distinct_model_executed` | Generating `>= 32` tokens on a distinct model manifest SHA-256 (`20 XP` on 1st model → unlocks Tier 1; `10 XP` models 2–15; `5 XP` models 16–60 per epoch; `0 XP` beyond 60/epoch) | `20 / 10 / 5 XP` | **Per-Epoch:** `(user_id, epoch_id, target_fingerprint)` where `event_subtype = 'distinct_model_executed'` (`R1/R3` split index fix) |
| `engine_version_adopted` | First verified inference pass on an official `SemVer` release tag | `15 XP` | **Lifetime:** `(user_id, 'engine_version_adopted', release_version)` |
| `new_arch_family_executed` | First execution of a distinct architecture class (`dense-llm`, `moe`, `vlm-multimodal`, `audio`, `ssm-hybrid`, `diffusion`) | `20 XP` | **Lifetime:** `(user_id, 'new_arch_family_executed', arch_family)` |
| `multi_version_regression_check` | Running a pinned benchmark checkpoint across a minor/major upgrade with valid `TTFT/TPS` telemetry | `20 XP` | **Lifetime:** `(user_id, 'multi_version_regression_check', release_minor_pair)` |

### 2.1 Anti-Farming, Challenge Binding & Privacy Controls (`R2`, `R6`, `R12`, `DJ-28`, `DJ-29`)
1. **Single-Use User-Bound Challenge Nonce (`runtime_challenges` + `clock_timestamp()`):**
   - `POST /api/v1/runtime/challenge` requires a verified human `CloudPrincipal` (`principal_kind = 'github_user'`) plus `{event_subtype, target_fingerprint, engine_version, arch_family?}` and issues a server-generated `nonce` (`UUID`, `300s` TTL) with a deterministic 16-token `temp=0` prompt seed (`prompt_seed_hash`).
   - All inference-bearing subtypes (`distinct_model_executed`, `engine_version_adopted`, `new_arch_family_executed`, `multi_version_regression_check`) **require** a non-null `challenge_nonce` (enforced by SQL `CHECK`).
   - **Idempotency Replay Before Cap & Challenge Debit (`R12` / `H3`):** Inside the serialized per-user transaction, receipt ingestion FIRST checks `(user_id, action_kind, idempotency_key)` against `xp_ledger_events`. A retried lost `200 OK` returns the original recorded response immediately WITHOUT checking rolling caps or consuming a second challenge!
   - **Live `clock_timestamp()` Post-Lock Expiry Check (`R12` / `H4`):** Only when not a replay and rolling caps pass, the constrained award procedure locks the challenge row (`FOR UPDATE`) and checks `expires_at > clock_timestamp()` (NEVER `now()`, which is frozen at `BEGIN`!):
     `UPDATE basalt_gamification.runtime_challenges SET consumed_at = clock_timestamp() WHERE nonce = $1 AND user_id = $2 AND event_subtype = $3 AND target_fingerprint = $4 AND consumed_at IS NULL AND expires_at > clock_timestamp() RETURNING *` — closing cross-user nonce theft, replay, target-swapping, and pre-opened-tx TTL bypass.
   - **Pinned Canary vs Unpinned Local Models (`R2`, `R13`, `DJ-29`):** When `target_fingerprint` matches a known reference model manifest in `known_model_manifests` (exact greedy output under `temp=0` with `DJ-29` lowest-valid-token-ID tie-breaking), the server verifies `receipt_digest == expected_digest` (`trust_level = 'ci_verified'`). For arbitrary local models not in the canary registry (`expected_digest IS NULL`) and onboarding diagnostics (`oauth_identity_linked`, `cli_install_activated`), SQL strictly enforces `trust_level = 'self_reported'`: the receipt must prove valid canonical manifest SHA-256 + `generated_tokens >= 32` + plausible `ttft_ms > 0` / `tps > 0` bounds (still subject to the `60` models/epoch and `100/24h` / `300/7d` caps), and accrues **strictly to the isolated personal-preview column `self_reported_preview_xp` (`raw_self_reported_xp_sum`) — contributing ZERO rankable cloud XP (`total_verified_xp`, `current_epoch_xp`, Global HoF), ZERO cloud skills, ZERO cloud badges, ZERO cloud perks, ZERO cloud Weekly Pulse, and ZERO server-verified anti-spam `Tier >= 2` credit**.
2. **Sliding-Window Caps (Serialized via `FOR UPDATE`):**
   - Attribute `A` (Runtime): capped at **`100 XP` per rolling 24h UTC** and **`300 XP` per rolling 7d UTC** (`xp_delta > 0`).
   - Non-code literature triage (`paper_spec_issue`): capped at **`600 XP` per rolling 7d UTC** (`xp_delta > 0`).
   - When a non-replay qualifying event would exceed a remaining window budget, the transaction rolls back all side effects cleanly and fails closed with `429 Too Many Requests` (`error_code: "window_cap_exceeded"`, returning `retry_after_sec`), leaving the challenge unconsumed.
3. **Zero-Auth Local-First Personal Tracking vs Opt-In Cloud Sharing (`DJ-28`, `R13`, `docs/PRIVACY_POLICY.md`):**
   - Local personal gamification & Personal Hall of Fame tracking runs **100% locally on disk (`~/.basalt/gamification/local-ledger.jsonl`) with ZERO GitHub OAuth and ZERO network calls** (users may disable even local tracking via `basalt gamification local off` / `BASALT_GAMIFICATION_LOCAL_ENABLED=false` / `--no-gamification`).
   - **Cloud record sharing & telemetry (`cloudSharingEnabled` / `gamificationEnabled`) is strictly OFF by default (`--offline`)**. Network writes occur ONLY when a user **optionally** links GitHub OAuth (`#1883`) AND explicitly opts into cloud sharing (`--enable-xp` or `basalt gamification share enable`).
   - Runtime receipts transmitted when sharing is enabled include coarse hardware buckets ONLY (`arch`: e.g. `arm64`, `backend`: e.g. `metal`, `ram_gb_bucket`: e.g. `16|24|32|48|64|96|128|192+`) — NEVER hostnames, usernames, filesystem paths, prompt text, responses, IP addresses, or model weights.

---

## 3. Scientific Publications & Researcher (`S`) Verification Protocol (SPVP)

**Researcher (`researcher`, Attribute `S`)** is an **Active MVP Track** across Tiers 1–12 rewarding literature triage, executable replications (`LAB-12`), and original scientific publications.

### 3.1 Scientific Contribution & Publication Reward Matrix
*Base XP scales by the co-authorship harmonic factor (§3.2 Gate 4) plus eligible Open-Artifact and Breakthrough bonuses.*

| Publication / Research Grade (`pub_grade`) | Qualifying Venues & Deliverables | Base XP | Verifiable Synergy & Artifact Bonuses |
|---|---|---:|---|
| `paper_spec_issue` (Literature Triage) | Structured `paper-spec` issue decomposing a relevant third-party paper into engine architecture tasks & test plans (`gamification:accepted`) | `40 XP` | `+40 XP` when linked to a merged implementation PR (tracks via GitHub webhook; `600 XP/7d` triage cap) |
| `paper_replication_lab` (`LAB-12`) | Executable benchmark/code reproducing a published paper's claim on the engine (`Standard` / `Honours`) | `200 / 400 XP` | Awards `+150 XP` **Symbiotic Author Bonus** to original paper author(s) (if registered, split by harmonic factor) upon **2nd independent replication** (`publication_replications` table) |
| `open_tech_report` (Yellow Paper / Tech Report) | Formal standalone specification or empirical technical report with registered **DOI** (Zenodo / TechRxiv) + open reproducible repo | `250 XP` | `+75 XP` when bundled with automated benchmark harness |
| `verified_preprint` (Scientific Preprint) | Indexed preprint on **arXiv**, **HAL**, **OpenReview**, or **bioRxiv** advancing or evaluating inference, quantization, training, formal verification, or architectures + open code/weights URL | `450 XP` | `+100 XP` Open Reproducible Artifact Bonus (`artifact_verified = true`) |
| `peer_reviewed_workshop` (Workshop / Symposium) | Accepted peer-reviewed paper at an accredited academic workshop/symposium (e.g., NeurIPS/ICLR/ICML/ACL/MLSys/CVPR/IEEE/ACM workshops) + open artifact | `700 XP` | `+150 XP` Open Artifact Bonus; upgrades prior preprint via net delta |
| `peer_reviewed_main` (Conference / Journal) | Accepted peer-reviewed main-track conference or journal paper (e.g., CORE A*/A/B, Q1/Q2 journals, NeurIPS, ICLR, ICML, MLSys, ACL, EMNLP, OSDI, IEEE, ACM, JMLR) + open artifact | `1,200 XP` | `+300 XP` Certified Reproducible Artifact Bonus (`badge_open_scientist`) |

### 3.2 Five-Gate Scientific Publication Verification Pipeline (SPVP — Hardened R1, R2, R6, R12)
1. **Gate 1 — Canonical Scholarly Indexing & Automatic `work_group_id` Resolution:**
   - Worker resolves `DOI`, `arXiv ID`, or `OpenReview ID` via allowlisted APIs (**Crossref**, **OpenAlex**, **arXiv API**, **OpenReview API**), checking venue ISSN / conference series against a versioned accredited scholarly registry (filtering predatory journals and unindexed uploads) and extracting `metadata_author_count` + canonical author ORCID/names.
   - **Anti-Double-Dip `work_group_id` Auto-Linker (`R2`):** Even if a submitter omits `work_group_id`, Gate 1 queries Crossref/OpenAlex `relation` (`is-preprint-of` / `has-preprint`), canonicalized `artifact_url`, and normalized `(title_fingerprint, first_author_surname)` against existing `publication_work_groups`. Any match automatically binds the submission to the existing `work_group_id` (blocking silent fresh-UUID double-dipping).
2. **Gate 2 — Cryptographic Authorship Proof (Human Principals Only; Zero Raw Email PII):**
   - Strictly requires `principal_kind = 'github_user'` (automation/OIDC bots cannot claim scholarly authorship).
   - Verified via one of four methods against the Gate 1 canonical author list:
     - `orcid_match`: linked ORCID (`user_external_identities.provider = 'orcid'`) matches an author ORCID in Crossref/OpenAlex metadata.
     - `openreview_match`: linked OpenReview profile (`provider = 'openreview'`) matches an author on the OpenReview forum.
     - `institutional_email`: one-time 6-digit / 128-bit token sent to an institutional author email listed on the paper (`15 min` TTL, max `3` attempts, rate-limited `3/24h`); **only** `sha256(pepper || canonical_email)` and institutional domain suffix (e.g. `edu.example`) are stored — raw email addresses are NEVER persisted in Postgres (`R6`, GDPR).
     - `repo_citation_cff`: authenticated handle matches an author in `CITATION.cff` at an immutable commit SHA of the paper's official linked repository (`artifact_url`).
3. **Gate 3 — Domain Relevance & Reproducible Computational Artifact:**
   - Publication must link an inspectable public `artifact_url` (model weights, code repository, formal verification proofs, or benchmark suite) verified via the SSRF-hardened fetcher (§4.2) and relevant to the engine ecosystem.
4. **Gate 4 — Order-Independent Co-Authorship Harmonic Scaling & Hard `3.0x` Pool Ceiling (`R2`, `R12`):**
   - Every claiming account must pass Gate 2 against a distinct author slot, enforcing `N_claimed <= metadata_author_count` (blocking non-author Sybil stuffing).
   - **Order-Independent Default (`thresholds.SPVP_HARMONIC_MODE = "metadata_bound"`, Default):** Computes `N_eff = GREATEST(metadata_author_count, N_claimed)`, `coauthor_harmonic_factor = min(1.0, 3.0 / Double(N_eff))`, `XP_author = round_half_to_even_int(XP_base * coauthor_harmonic_factor)`. Every co-author on an `N`-author paper receives the exact same deterministic payout regardless of claim order, bounding total work-group payout strictly `<= 3.0 * XP_base` (eliminating `H_30` `3.16x` inflation and ensuring 100% order-independent ledger replay!).
   - **Optional Claimed-Only Compatibility Mode (`thresholds.SPVP_HARMONIC_MODE = "claimed_only"`):** Uses `min(1.0, 3.0 / Double(N_claimed))` strictly guarded under `publication_work_groups FOR UPDATE` by a hard cumulative group budget ceiling `SUM(group_base_xp_awarded) <= 3 * XP_base`.
5. **Gate 5 — Preprint-to-Published Differential Upgrade, Composite FKs & Work-Group Mutual Exclusion (`R1`, `R2`, `R12`):**
   - Preprints, workshops, and main-track conference/journal papers share one `work_group_id` in `publication_work_groups`, with `UNIQUE (work_group_id, pub_grade)` among active statuses (`pending`, `verified`, `quarantined`) and composite FKs `(publication_id, work_group_id)` on both `publication_authorship_claims` and `publication_replications`.
   - Upgrading a `450 XP` arXiv preprint to a `1,200 XP` main-track conference paper computes `target_author_xp = round_half_to_even_int((target_grade_base_xp + target_artifact_bonus) * current_harmonic_factor)` and awards strictly the positive differential `delta_base = MAX(0, target_author_xp - claim.cumulative_group_xp_awarded)` (e.g. for `1..3` authors without artifact change: `1200 - 450 = +750 XP`; with certified artifact bonus `1500 - 550 = +950 XP`), then scales by `mu_rpe` and `mu_cadence` at upgrade time.
   - **Symmetric Work-Group Lock on BOTH Author & Replicator Eligibility (`R12` / `H4`):** BOTH `publication_authorship_claims` inserts and `publication_replications` inserts lock `SELECT work_group_id FROM basalt_gamification.publication_work_groups WHERE work_group_id = $1 FOR UPDATE` first, then enforce mutual exclusion (`author_user_id <> replicator_user_id`) in BOTH directions via `BEFORE INSERT` triggers — closing concurrent author+replicator race conditions!

---

## 4. Hardened Unique URL Proof Protocol (UUPP v2)

### 4.1 Track Artifacts & Multi-Metric Conjunctive Pareto Guardrails (Goodhart's Law Defense)

| Track (`track_id`) | Allowlisted Hosts | Inspectable Artifacts & Conjunctive Pareto Guardrails |
|---|---|---|
| **Conversion** (`conversion`) | `huggingface.co`, `github.com` (Releases), allowlisted OCI | Shard headers + `conversion_manifest.json`: `cosine_sim >= 0.9990` (`Standard`) or `>= 0.9999` + unchanged-dtype raw buffer SHA-256 parity (`Honours`). |
| **Quantization** (`quantization`) | `huggingface.co`, allowlisted OCI | Quantized headers + eval metrics: `bits <= 4`, `size_ratio <= 0.30`, `ppl_delta <= 0.15` (`Standard`) or `<= 0.05` (`Honours`), **AND** `tps_ratio_vs_fp16 >= 0.85`. |
| **Fine-Tuning** (`fine_tuning`) | `huggingface.co` repo **+** `wandb.ai` / HF Trackio run URL | `adapter_config.json` / `training_args.json` + non-degenerate loss curve (`>= 50` steps, finite values, no `NaN`/`Inf`), target `eval_delta >= +2.0%`, **AND** `control_retention_pct >= 97.0%`. |
| **Pre-Training** (`pretraining`) | `huggingface.co` repo (`>= 2` step tags) **+** `wandb.ai` / Trackio run URL | Verified `tokens_seen`, `lr_scheduler` & `grad_norm` convergence trajectory, distinct shard fingerprints across step tags, and loadable engine config. |

### 4.2 Security, Anti-Cloning & SSRF Hardening (`R2`, `R9`, `R12`, `DJ-14`, `DJ-16`, `DJ-21`)
1. **Strict Canonical URL Normalization & Immutable Revision Pinning (`R2`):**
   - Reject non-HTTPS schemes, non-443 ports, URL credentials (`user:pass@`), IP literals, fragments, and tracking query parameters.
   - Resolve mutable branch references (`main`) to provider-immutable commit/digest SHAs (`immutable_revision_sha`) BEFORE inspection and store the normalized `canonical_url` (e.g. `https://huggingface.co/<owner>/<repo>@<40-hex-sha>`).
2. **Resubmission-Safe Partial Unique Indexes:**
   - Uniqueness on `canonical_url`, `telemetry_run_url`, and `(artifact_fingerprint_sha256, track_id)` applies strictly `WHERE status IN ('pending', 'verified', 'quarantined')`, blocking active duplicates while allowing authors to repair and resubmit `rejected` proofs.
3. **Metadata-Invariant Structural + Multi-Range Consistency Fingerprinting (`R2`, `R12`):**
   - `artifact_fingerprint_sha256` computes `SHA-256` over:
     1. Canonical sorted `(tensor_name, shape, dtype, byte_length)` tuples from safetensors/GGUF headers **strictly excluding** free-text `__metadata__` (excluding `NSNull` cleanly per `DJ-15`, validating header size `<= 16 MiB` before allocation per `DJ-16`), PLUS
     2. Primary weight buffer byte samples: if `data_len <= 12,288` bytes, hash the entire buffer; otherwise fetch three deterministic `4,096`-byte HTTP `Range` slices at `offset = 0` (head), `offset = (data_len - 4096) / 2` (midpoint), and `offset = data_len - 4096` (tail). Every multi-range fetch MUST verify `Accept-Ranges: bytes` + `206 Partial Content`, identical `ETag` and identical total byte length from `Content-Range: bytes start-end/total` across ALL 3 slices (failing closed on mid-fetch object mutation!), and immediately abort any `200 OK` full-body response exceeding `256 KB`.
4. **DNS-Rebinding-Safe & IPv6-Safe SSRF Egress Worker (`R2`, `DJ-21`):**
   - Permits HTTPS (`port 443`) exclusively to allowlisted hosts: `huggingface.co`, `cdn-lfs*.hf.co` (regex `^cdn-lfs(-us-1|-eu-1)?\.hf\.co$`), `api.wandb.ai`, `github.com`, `zenodo.org`, `arxiv.org`, `api.crossref.org`, `api.openalex.org`, `openreview.net`, plus operator-configured allowlisted OCI registry hosts (`empty allowlist fails closed`, `DJ-14`).
   - **Zero DNS-Rebinding TOCTOU:** Resolves DNS once per hop, rejects **every** private/reserved IPv4 and IPv6 address (`127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `169.254.0.0/16`, `100.64.0.0/10`, `0.0.0.0/8`, multicast/broadcast, `::1/128`, `fc00::/7`, `fe80::/10`, `::ffff:0:0/96` mapped private IPv4), then opens the TCP socket directly to the **pinned validated IP** with TLS SNI and full X.509 hostname verification.
   - Re-runs the full allowlist + DNS + pinned-IP validation on **every** HTTP redirect hop (`max_redirects = 3`), caps `Range` / JSON body reads strictly at **`256 KB`** (`Content-Length` pre-check + streaming byte counter abort), and enforces a **`10s` socket/connect+read timeout**.
5. **Two-Phase 90-Day Liveness & 14-Day Grace Window:**
   - Verified proofs undergo scheduled liveness checks over 90 days. Only definitive gone/private responses (`HTTP 404`, `410`, `451`) increment the strike counter (`3` consecutive strikes spaced `>= 24h` apart); transient `429`/`5xx`/network timeouts retry with backoff without penalizing the author.
   - On the 3rd strike, proof status transitions `verified → quarantined` with `quarantined_until = now() + INTERVAL '14 days'` and user notification. If restored within 14 days, status returns to `verified`; if still dead after `quarantined_until`, status transitions to `revoked_dead_link` and emits an idempotent `reward_revoked` negative ledger entry.

---

## 5. 12-Tier MVP Progression, 36 Goal-Gradient Sub-Nodes, 6 Active Tracks & 18-Branch Ecosystem

*All XP thresholds, sub-node coordinates, and metric targets are baseline defaults in `thresholds.json` and `system_config.json`.*

### 5.1 Master 12-Tier Multi-Path Progression Matrix (`T1` – `T12`)
Each Tier `T` spans three intra-tier Goal-Gradient sub-nodes (`T-alpha` at 33%, `T-beta` at 66%, `T-gamma` at 100% + `ANY-OF` Autonomy gate). Confirming any `Tier 7+` artifact activates **Mastery Subsumption**, satisfying `T1–T3` track prerequisites automatically.

> **R1 Consistency Note (Tier 9 vs `badge_cited_builder`):** Tier 9's `ANY-OF` gate accepts `>= 1` external replication of the user's published paper/report (`thresholds.TIER9_REPLICATIONS_MIN = 1`), whereas the prestige badge `badge_cited_builder` ("Replicated Pioneer") and the `+150 XP` Symbiotic Author Bonus trigger at `>= 2` independent replications (`thresholds.BADGE_CITED_BUILDER_REPLICATIONS = 2`, matching §3.1 and §8.3 DSL).

| League & HUD Stage | Tier (`alpha / beta / gamma XP`) | Tier Title | Multi-Path Autonomy Gate (`ANY-OF` Verified Deliverables) | Primary Badge / System Unlock |
|---|---|---|---|---|
| **I. Initiate** (HUD Stage 1) | **Tier 1** (`15 / 30 / 50 XP`) | **First Spark** | Complete 3-step endowed onboarding (`local_profile_initialized` [or optional `oauth_identity_linked`] + `{cli} doctor` + 1st local model generation `>= 32` tokens) **OR** Mastery Subsumption via any `T7+` artifact | `badge_first_boot` |
| **I. Initiate** (HUD Stage 1) | **Tier 2** (`75 / 100 / 125 XP`) | **Model Runner** | Execute `>= 3` distinct model manifests **OR** link ORCID/GitHub and submit 1 accepted `paper-spec` literature triage issue | Unlocks URL Proof & Publication submission |
| **I. Initiate** (HUD Stage 2) | **Tier 3** (`160 / 195 / 230 XP`) | **Multi-Arch Explorer** | Run `>= 2` architecture families across `>= 2` releases **OR** pass a local `LAB-01`/`LAB-12` dev check **OR** submit a confirmed minimal bug repro | `badge_runtime_explorer` (Unlocks 6-Track MVP View) |
| **II. Practitioner** (HUD Stage 2) | **Tier 4** (`285 / 340 / 400 XP`) | **Artifact Caster** | Verify 1st Unique URL Proof (`conversion` or `8-bit` `quantization`) **OR** merge 1st accepted PR **OR** register an open DOI Tech Report / Yellow Paper (`open_tech_report`) | `badge_first_ingot` / `badge_tech_author` |
| **II. Practitioner** (HUD Stage 2) | **Tier 5** (`485 / 570 / 650 XP`) | **Bit & Data Crafter** | Verify baseline `4-bit` URL proof (`ppl_delta <= 0.15`, `tps_ratio >= 0.85`) **OR** verify 1st LoRA adapter URL proof **OR** pass `LAB-12 Standard` paper replication | `badge_bit_packer` / `badge_replicator` |
| **II. Practitioner** (HUD Stage 2) | **Tier 6** (`765 / 880 / 1,000 XP`) | **Pipeline Builder** | Verify SFT fine-tune URL proof (`eval_delta >= +2.0%`, `control_retention >= 97.0%`) **OR** 2 accepted functional PRs **OR** publish an indexed `verified_preprint` (arXiv/OpenReview) + open repo | `badge_first_finetune` / `badge_preprint_author` |
| **III. Specialist** (HUD Stage 3) | **Tier 7** (`1,165 / 1,330 / 1,500 XP`) | **Crucible Specialist** | Verify non-trivial GQA/MoE/VLM conversion (`LAB-01`) **OR** publish curated dataset + tuned checkpoint **OR** `LAB-12 Honours` replication (activates Full 10-Axis Radar) | `badge_4bit_cutter` / `badge_curator` |
| **III. Specialist** (HUD Stage 3) | **Tier 8** (`1,730 / 1,960 / 2,200 XP`) | **Alignment & Calibration** | Calibrated/rotated `4-bit` (`ppl_delta <= 0.08`) **OR** two-stage `SFT + DPO/RLVR` URL proof **OR** accepted `peer_reviewed_workshop` paper with open computational artifact | `badge_alignment_smith` / `badge_workshop_scholar` |
| **III. Specialist** (HUD Stage 3) | **Tier 9** (`2,465 / 2,730 / 3,000 XP`) | **Systems & Science Lead** | `>= 2` merged core/recipe PRs with zero reverts + `>= 3` substantive reviews **OR** multi-bit Pareto model suite **OR** `>= 1` external replication of user's published paper/report (`badge_cited_builder` awarded at `>= 2`) | `badge_first_merge` / `badge_cited_builder` |
| **IV. Grandmaster** (HUD Stage 3) | **Tier 10** (`3,400 / 3,800 / 4,200 XP`) | **Honours Alchemist** | `LAB-01 Honours` (`cosine_sim >= 0.9999`) **OR** `LAB-02 Honours` (`4-bit`, `ppl_delta <= 0.05`) **OR** continued pre-training URL proof **OR** `peer_reviewed_main` conference/journal paper | `badge_entropy_alchemist` / `badge_open_scientist` (Obsidian) |
| **IV. Grandmaster** (HUD Stage 3) | **Tier 11** (`4,700 / 5,200 / 5,700 XP`) | **Core Pillar** | `>= 4` merged functional PRs (`gamification:accepted`) **OR** `>= 3` cross-domain verified model releases **OR** published paper + merged engine implementation PR | `badge_core_pillar` (Obsidian) |
| **IV. Grandmaster** (HUD Stage 3) | **Tier 12** (`6,200 / 6,700 / 7,200 XP`) | **Apex Architect** | Complete `CAP-16` Architectural Capstone **OR** `LAB-04 Honours` full pre-training + alignment pipeline **OR** `peer_reviewed_main` paper achieving `>= 2` independent community replications | `badge_apex_architect` (Relic with Provenance) |

### 5.2 Per-Track 12-Tier Breakdown Across All 6 Active MVP Branches

| Active MVP Track | `T1 – T3` (Endowed Entry) | `T4 – T6` (Verified Foundations) | `T7 – T9` (Specialist Rigor) | `T10 – T12` (Grandmaster & Capstones) |
|---|---|---|---|---|
| **1. Runtime Operator (`A`)** | `T1`: Local init (or optional OAuth) + `{cli} doctor` + 1st model; `T2`: 3 models; `T3`: 2 arch families across 2 releases | `T4`: 10 distinct models; `T5`: 3 arch classes; `T6`: TTFT/TPS telemetry across 3 upgrades | `T7`: 25 models (incl. MoE/VLM); `T8`: RC build validation; `T9`: edge-hardware compatibility matrix | `T10`: 50 models across epochs; `T11`: 5-release longitudinal regression series; `T12`: Reference Hardware Matrix Steward |
| **2. Conversion (`G`)** | `T1`: Local dev convert; `T2`: header parity check; `T3`: local `LAB-01` dev run | `T4`: 1st unique URL proof (`1B–3B`); `T5`: `7B–14B` URL proof; `T6`: custom RoPE/tokenizer mapping proof | `T7`: MoE or VLM conversion URL proof; `T8`: 3 distinct architecture families verified; `T9`: merged converter layout PR | `T10`: `LAB-01 Honours` (`cosine_sim >= 0.9999` + raw buffer SHA-256); `T11`: `30B–70B+` URL proof; `T12`: core converter support for a new model family |
| **3. Quantization (`L`)** | `T1`: Run 4-bit model; `T2`: local quant pass; `T3`: dev-split `ppl_delta` + `tps_ratio` check | `T4`: `8-bit` URL proof (`ppl_delta <= 0.03`); `T5`: `4-bit` URL proof (`ppl_delta <= 0.15`, `tps >= 0.85`); `T6`: calibrated dataset quant proof | `T7`: `LAB-02 Standard` holdout pass; `T8`: Hadamard/rotation/trellis (`ppl_delta <= 0.08`); `T9`: Pareto `8/4/3-bit` URL suite | `T10`: `LAB-02 Honours` (`4-bit`, `ppl_delta <= 0.05`); `T11`: `2–3 bit` (`ppl_delta <= 0.35`, `tps >= 0.85`); `T12`: novel quantizer/dequant kernel merged into core |
| **4. Training & Fine-Tuning (`I`)** | `T1`: Run LoRA adapter; `T2`: dataset schema lint; `T3`: local SFT dry-run | `T4`: 1st LoRA URL proof + W&B loss curve; `T5`: SFT URL proof (`eval_delta >= +2%`, retention `>= 97%`); `T6`: curated dataset + tuned checkpoint | `T7`: DPO/RLVR alignment URL proof; `T8`: QLoRA/DoRA over 4-bit base (`retention >= 98%`); `T9`: `LAB-04 Standard` reproducible pipeline | `T10`: continued pre-training (`>= 1B` tokens, `>= 2` step tags); `T11`: holdout win over reference baseline; `T12`: full pre-training + SFT + DPO release (`LAB-04 Honours`) |
| **5. Contributor (`S`)** | `T1`: Local source build; `T2`: diagnostic issue; `T3`: minimal reproducible bug test | `T4`: 1st accepted PR (tests/docs/recipe); `T5`: bugfix PR closing confirmed issue; `T6`: 2 functional PRs (`gamification:accepted`) | `T7`: CI or kernel optimization PR; `T8`: 3 functional PRs with zero reverts; `T9`: `>= 5` substantive reviews (`review:substantive`) | `T10`: 5+ core PRs with automated test suites; `T11`: cross-module latency/memory architecture PR; `T12`: `CAP-16` Architectural Capstone |
| **6. Researcher (`S`)** | `T1`: Link ORCID / OpenReview / GitHub; `T2`: 1st accepted `paper-spec` triage issue; `T3`: local benchmark harness reproduction | `T4`: 3 accepted `paper-spec` issues (or 1 linked to merged PR); `T5`: `LAB-12 Standard` replication **OR** DOI `open_tech_report` / Yellow Paper; `T6`: `verified_preprint` (arXiv/OpenReview) + open artifact | `T7`: `LAB-12 Honours` replication; `T8`: `peer_reviewed_workshop` paper + verified open code/weights; `T9`: preprint/paper translated into a merged engine feature PR | `T10`: `peer_reviewed_main` conference/journal paper + certified open artifact; `T11`: 2+ verified publications or replications driving Pareto breakthroughs; `T12`: `peer_reviewed_main` work replicated independently by `>= 2` community operators |

### 5.3 Complete 18-Branch Ecosystem, Archetypes & Costly-Signal Provenance

| # | Branch (`branch_id`) | Attr | Archetype Focus | Status | Primary Proof & Tier 10–12 Capstone |
|---:|---|---|---|---|---|
| 1 | **Runtime Operator** (`runtime`) | `A` | Explorer | **Active MVP** | Single-use challenge receipts across releases, models, and exotic architectures. |
| 2 | **Conversion** (`conversion`) | `G` | Achiever | **Active MVP** | Unique URL Proof of converted shards + `LAB-01 Honours` (`cosine_sim >= 0.9999`). |
| 3 | **Quantization** (`quantization`) | `L` | Achiever | **Active MVP** | Unique URL Proof (`ppl_delta <= 0.05`, `tps_ratio >= 0.85`) + `LAB-02 Honours`. |
| 4 | **Professor: Training & Fine-Tuning** (`training`) | `I` | Scientist / Achiever | **Active MVP** | Unique URL Proof + W&B/Trackio run (`eval_delta >= +2%`, retention `>= 97%`) + `LAB-04`. |
| 5 | **Contributor** (`contributor`) | `S` | Achiever / Mentor | **Active MVP** | Merged `CODEOWNERS`-attested PRs + `CAP-16` Architectural Capstone. |
| 6 | **Researcher** (`researcher`) | `S` | Scientist / Mentor | **Active MVP** | **5-Gate SPVP Publications** (DOI Tech Report, Preprint, Workshop, Main Conference/Journal) + `LAB-12` peer replications. |
| 7 | **Perfectionist** (`perfectionist`) | `O` | Achiever | Reserved v1.0 | `LAB-03`: `>= 25%` TTFT/TPS speedup on pinned CI runner without perplexity loss. |
| 8 | **Adapter Engineer** (`engineer`) | `R` | Explorer | Reserved v1.0 | `LAB-05` + URL proof of multi-LoRA hot-swap routing over a 4-bit base. |
| 9 | **Composition** (`composition`) | `R` | Explorer | Reserved v1.0 | `LAB-06` + URL proof of `SLERP/TIES/DARE` merge beating both parent models. |
| 10 | **Representation Surgeon** (`surgeon`) | `R` | Scientist | Reserved v1.0 | `LAB-07`: benign latent-lock excision strictly on SHA-256 allowlisted project synthetic checkpoints. |
| 11 | **Diagnostician** (`diagnostician`) | `T` | Scientist | Reserved v1.0 | `LAB-08`: automated drift/hallucination detector achieving `F1 >= 0.90` on corruption benchmark. |
| 12 | **Model Auditor** (`auditor`) | `H` | Explorer / Scientist | Reserved v1.0 | `LAB-09`: detection of seeded synthetic weight backdoors & unsafe serializer payloads. |
| 13 | **Benchmark** (`benchmark`) | `T` | Scientist | Reserved v1.0 | `LAB-10`: merged eval task passing determinism, discrimination, and n-gram decontamination checks. |
| 14 | **International** (`international`) | `M` | Explorer | Reserved v1.0 | `LAB-11` + URL proof of filtered low-resource parallel corpus improving `chrF++ / COMET`. |
| 15 | **Liberator** (`liberator`) | `M` | Explorer / Achiever | Reserved v1.0 | `LAB-13`: decentralized gradient-sync round across 4+ nodes under simulated node dropout. |
| 16 | **Tester** (`tester`) | `T` | Explorer | Reserved v1.0 | `CAP-14`: automated `32k+` long-context and memory-ceiling stress suite merged into CI. |
| 17 | **Bughunter** (`bughunter`) | `H` | Explorer | Reserved v1.0 | `CAP-15`: confirmed `high/critical` root-cause `git bisect` + minimal CI regression test. |
| 18 | **Reviewer** (`reviewer`) | `S` | Mentor | Reserved v1.0 | `CAP-17`: `>= 20` maintainer-attested `review:substantive` pre-merge defect catches. |

**Costly-Signal Provenance Badges:** Cumulative badges (`bronze`, `silver`, `gold`) track steady skill growth, whereas prestige badges (`obsidian`, `relic`) require high-rigor single-artifact or cross-domain breakthroughs and embed cryptographic provenance (`doi`, `commit_sha`, or 16-hex `artifact_fingerprint_sha256` prefix) inside rendered SVG portfolio cards. Prestige badge weights (`relic = 50`, `obsidian = 25`, `gold = 10`, `silver = 4`, `bronze = 1`) feed the Hall of Fame `badges` ranking (§6.4). If the underlying proof is revoked via `reward_revoked`, provenance-bound badges and perks are deterministically recomputed and cleared on ledger replay (`R1`).

---

## 6. Neon Serverless PostgreSQL 17+ ACID Database, Concurrency, Schema & Hall of Fame Storage (`R3`, `R8`, `R10`, `R12`)

### 6.1 Neon Connection Topology, PgBouncer Invariants & Operational Targets
1. **Dual Neon Endpoints:**
   - **Pooled Endpoint (`-pooler` / PgBouncer transaction pooling):** Used by `BasaltServer` REST handlers and SSRF/SPVP verifier workers. Prohibits session-level `SET`, temporary tables, and `LISTEN/NOTIFY` (unnamed/bound extended queries are used to avoid prepared-statement drift across PgBouncer pool connections). Every transaction executes `SET LOCAL` as statement #1 inside `BEGIN ... COMMIT`.
   - **Direct Endpoint (non-pooled):** Used exclusively by `basalt_gamify_migrator` for versioned forward-only DDL migrations (`migrations/gamification/0001_*.sql` for Issue 1; `migrations/gamification_hof/0001_*.sql` for Issue 2) with `lock_timeout = '5s'`, `statement_timeout = '30s'`, `CREATE INDEX CONCURRENTLY` post-launch, and by `basalt_gamify_backup_ro` for logical backup verification.
2. **Cold-Start & Timeout Budgets:**
   - `connect_timeout = '5s'` (absorbs Neon scale-to-zero wake latency), `SET LOCAL statement_timeout = '10s'` (`'3s'` for public Hall of Fame read queries!), `SET LOCAL lock_timeout = '3s'`, role-level `idle_in_transaction_session_timeout = '15s'`.
   - Mandatory TLS 1.3 (`sslmode=verify-full`); DSN injected strictly via secret manager / `BasaltEnvironmentKey` (never written to YAML, logs, diagnostics, or error messages per `#1858`/`#1868`; developer CLI never holds direct DB DSNs).
3. **Separate Zero-PII CI Project, Ephemeral `schema-seed` Branching & Operational DR:**
   - PR CI runs in an isolated zero-PII Neon project/secret boundary (never exposing production credentials to PR runners), creates a short-lived copy-on-write branch off `schema-seed`, applies migrations, runs the full SQL/RLS/PgBouncer/concurrency/Hall-of-Fame query-plan suite, and deletes the branch in `defer` (`TTL <= 30 min`, plus scheduled GC for orphaned `ci-*` branches).
   - **Operational Targets:** CLI telemetry enforces a non-blocking `1.5s` timeout with local retry buffering; Neon PITR (project-level `7 days` on production, `0` on isolated CI project) targets **RPO `< 5 min`** and **RTO `< 15 min`**; `user_domain_rollups`, `user_perks`, `user_profile_snapshots`, and all Hall of Fame projections are 100% deterministically rebuildable from `xp_ledger_events`.

### 6.2 Core Relational Schema — Gamification Issue 1 (`PostgreSQL 17+`, `basalt_gamification` Schema)

```sql
CREATE SCHEMA IF NOT EXISTS basalt_gamification;
REVOKE CREATE ON SCHEMA public, basalt_gamification FROM PUBLIC;

-- 0. Migration Integrity Ledger (Fail-Closed Startup Verification; Global Read-Only to Runtime)
CREATE TABLE basalt_gamification.schema_migrations (
    component        VARCHAR(32) NOT NULL CHECK (component IN ('core', 'hall_of_fame')),
    version          INTEGER NOT NULL CHECK (version >= 1),
    migration_sha256 CHAR(64) NOT NULL CHECK (migration_sha256 ~ '^[0-9a-f]{64}$'),
    applied_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (component, version)
);

-- 1. Seasonal Release Epochs (Single Active Epoch + Declarative tstzrange Non-Overlap Exclusion)
CREATE TABLE basalt_gamification.gamification_epochs (
    epoch_id   VARCHAR(32) PRIMARY KEY CHECK (epoch_id ~ '^[0-9]{4}-Q[1-4]$'),
    title      VARCHAR(120) NOT NULL CHECK (char_length(title) BETWEEN 1 AND 120),
    starts_at  TIMESTAMPTZ NOT NULL,
    ends_at    TIMESTAMPTZ NOT NULL,
    is_active  BOOLEAN NOT NULL DEFAULT FALSE,
    CHECK (ends_at > starts_at),
    CONSTRAINT excl_gamification_epochs_no_overlap
        EXCLUDE USING gist (tstzrange(starts_at, ends_at, '[)') WITH &&)
);

CREATE UNIQUE INDEX uq_gamification_epochs_single_active
    ON basalt_gamification.gamification_epochs (is_active)
    WHERE is_active = TRUE;

-- 2. White-Label Attribute Definitions (kappa_k) & Canonical Perks Catalog (128-bit Filter Index)
CREATE TABLE basalt_gamification.attribute_definitions (
    attribute_code CHAR(1) PRIMARY KEY CHECK (attribute_code ~ '^[A-Z]$'),
    attribute_name VARCHAR(64) NOT NULL CHECK (char_length(attribute_name) BETWEEN 1 AND 64),
    kappa_divisor  INTEGER NOT NULL CHECK (kappa_divisor > 0),
    display_order  SMALLINT NOT NULL UNIQUE CHECK (display_order BETWEEN 1 AND 32)
);

CREATE TABLE basalt_gamification.perks_catalog (
    perk_id         VARCHAR(48) PRIMARY KEY CHECK (perk_id ~ '^perk_[a-z0-9_]{2,42}$'),
    bit_index       SMALLINT NOT NULL UNIQUE CHECK (bit_index BETWEEN 0 AND 127),
    attribute_code  CHAR(1) NOT NULL REFERENCES basalt_gamification.attribute_definitions(attribute_code),
    branch_id       VARCHAR(48) NOT NULL CHECK (char_length(branch_id) BETWEEN 2 AND 48),
    min_tier        SMALLINT NOT NULL CHECK (min_tier BETWEEN 1 AND 12),
    rarity          VARCHAR(16) NOT NULL CHECK (rarity IN ('bronze', 'silver', 'gold', 'obsidian', 'relic')),
    enabled_in_mvp  BOOLEAN NOT NULL DEFAULT TRUE,
    title_key       VARCHAR(96) NOT NULL,
    description_key VARCHAR(96) NOT NULL
);

-- 3. Core Users (Bound to Separate GitHub OAuth CloudPrincipal) & Secondary Attribution Links
CREATE TABLE basalt_gamification.users (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    principal_id   TEXT NOT NULL UNIQUE,
    principal_kind VARCHAR(16) NOT NULL CHECK (principal_kind IN ('github_user', 'github_oidc')),
    handle         VARCHAR(64) NOT NULL UNIQUE CHECK (handle ~ '^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$'),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    is_suspended   BOOLEAN NOT NULL DEFAULT FALSE,
    deleted_at     TIMESTAMPTZ,
    CHECK (
        (principal_kind = 'github_user' AND principal_id ~ '^gh:[1-9][0-9]{0,19}$')
        OR
        (principal_kind = 'github_oidc' AND principal_id ~ '^gh-oidc:[1-9][0-9]{0,19}:[0-9a-f]{16,64}$')
    )
);

CREATE TABLE basalt_gamification.user_external_identities (
    id                BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id           UUID NOT NULL REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    provider          VARCHAR(32) NOT NULL CHECK (
        provider IN ('github', 'huggingface', 'wandb', 'gitlab', 'orcid', 'openreview')
    ),
    external_uid      VARCHAR(128) NOT NULL CHECK (char_length(external_uid) BETWEEN 1 AND 128),
    external_username VARCHAR(128) NOT NULL CHECK (char_length(external_username) BETWEEN 1 AND 128),
    verified_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    revoked_at        TIMESTAMPTZ,
    UNIQUE (provider, external_uid),
    UNIQUE (user_id, provider)
);

-- 4. Pinned Canary Manifests, Single-Use Runtime Challenges (300s TTL) & Runtime Executions
CREATE TABLE basalt_gamification.known_model_manifests (
    model_sha256    CHAR(64) PRIMARY KEY CHECK (model_sha256 ~ '^[0-9a-f]{64}$'),
    arch_family     VARCHAR(32) NOT NULL CHECK (
        arch_family IN ('dense-llm', 'moe', 'vlm-multimodal', 'audio', 'ssm-hybrid', 'diffusion')
    ),
    prompt_seed_id  VARCHAR(64) NOT NULL,
    expected_digest CHAR(64) NOT NULL CHECK (expected_digest ~ '^[0-9a-f]{64}$'),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE basalt_gamification.runtime_challenges (
    nonce              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id            UUID NOT NULL REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    event_subtype      VARCHAR(48) NOT NULL CHECK (
        event_subtype IN (
            'distinct_model_executed',
            'engine_version_adopted',
            'new_arch_family_executed',
            'multi_version_regression_check'
        )
    ),
    target_fingerprint VARCHAR(160) NOT NULL CHECK (char_length(target_fingerprint) BETWEEN 1 AND 160),
    prompt_seed_hash   CHAR(64) NOT NULL CHECK (prompt_seed_hash ~ '^[0-9a-f]{64}$'),
    expected_digest    CHAR(64) CHECK (expected_digest IS NULL OR expected_digest ~ '^[0-9a-f]{64}$'),
    issued_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at         TIMESTAMPTZ NOT NULL DEFAULT (now() + INTERVAL '300 seconds'),
    consumed_at        TIMESTAMPTZ,
    CHECK (expires_at > issued_at)
);

CREATE TABLE basalt_gamification.runtime_executions (
    id                 BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id            UUID NOT NULL REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    epoch_id           VARCHAR(32) NOT NULL REFERENCES basalt_gamification.gamification_epochs(epoch_id),
    event_subtype      VARCHAR(48) NOT NULL CHECK (
        event_subtype IN (
            'oauth_identity_linked',
            'cli_install_activated',
            'distinct_model_executed',
            'engine_version_adopted',
            'new_arch_family_executed',
            'multi_version_regression_check'
        )
    ),
    target_fingerprint VARCHAR(160) NOT NULL CHECK (char_length(target_fingerprint) BETWEEN 1 AND 160),
    engine_version     VARCHAR(32) NOT NULL CHECK (char_length(engine_version) BETWEEN 1 AND 32),
    arch_family        VARCHAR(32) CHECK (
        arch_family IS NULL OR arch_family IN ('dense-llm', 'moe', 'vlm-multimodal', 'audio', 'ssm-hybrid', 'diffusion')
    ),
    challenge_nonce    UUID UNIQUE REFERENCES basalt_gamification.runtime_challenges(nonce),
    hw_bucket          JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (octet_length(hw_bucket::text) <= 2048),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (event_subtype IN ('oauth_identity_linked', 'cli_install_activated') OR challenge_nonce IS NOT NULL)
);

CREATE UNIQUE INDEX uq_runtime_exec_lifetime
    ON basalt_gamification.runtime_executions (user_id, event_subtype, target_fingerprint)
    WHERE event_subtype <> 'distinct_model_executed';

CREATE UNIQUE INDEX uq_runtime_exec_per_epoch_model
    ON basalt_gamification.runtime_executions (user_id, epoch_id, target_fingerprint)
    WHERE event_subtype = 'distinct_model_executed';

-- 5. Hardened Unique URL Proofs Registry (UUPP v2 with Resubmission-Safe Partial Indexes)
CREATE TABLE basalt_gamification.url_proofs (
    id                          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id                     UUID NOT NULL REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    track_id                    VARCHAR(32) NOT NULL CHECK (track_id IN ('conversion', 'quantization', 'fine_tuning', 'pretraining')),
    raw_submitted_url           TEXT NOT NULL CHECK (char_length(raw_submitted_url) BETWEEN 12 AND 2048),
    canonical_url               TEXT NOT NULL CHECK (char_length(canonical_url) BETWEEN 12 AND 2048),
    telemetry_run_url           TEXT CHECK (telemetry_run_url IS NULL OR char_length(telemetry_run_url) BETWEEN 12 AND 2048),
    provider                    VARCHAR(32) NOT NULL CHECK (char_length(provider) BETWEEN 1 AND 32),
    immutable_revision_sha      VARCHAR(128) NOT NULL CHECK (char_length(immutable_revision_sha) BETWEEN 7 AND 128),
    artifact_fingerprint_sha256 CHAR(64) NOT NULL CHECK (artifact_fingerprint_sha256 ~ '^[0-9a-f]{64}$'),
    ownership_proof_type        VARCHAR(32) NOT NULL CHECK (ownership_proof_type IN ('oauth_match', 'claim_token')),
    status                      VARCHAR(24) NOT NULL DEFAULT 'pending' CHECK (
        status IN ('pending', 'verified', 'quarantined', 'rejected', 'revoked_dead_link')
    ),
    inspected_metrics           JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (octet_length(inspected_metrics::text) <= 32768),
    pareto_percentile           NUMERIC(5,2) CHECK (pareto_percentile IS NULL OR pareto_percentile BETWEEN 0.00 AND 100.00),
    liveness_strikes            SMALLINT NOT NULL DEFAULT 0 CHECK (liveness_strikes BETWEEN 0 AND 3),
    quarantined_until           TIMESTAMPTZ,
    last_liveness_check_at      TIMESTAMPTZ,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX uq_url_proofs_canonical_active
    ON basalt_gamification.url_proofs (canonical_url)
    WHERE status IN ('pending', 'verified', 'quarantined');

CREATE UNIQUE INDEX uq_url_proofs_telemetry_active
    ON basalt_gamification.url_proofs (telemetry_run_url)
    WHERE telemetry_run_url IS NOT NULL AND status IN ('pending', 'verified', 'quarantined');

CREATE UNIQUE INDEX uq_url_proofs_fingerprint_active
    ON basalt_gamification.url_proofs (artifact_fingerprint_sha256, track_id)
    WHERE status IN ('pending', 'verified', 'quarantined');

-- 6. Scientific Publications, Work Groups, Authorship Claims & Independent Replications (5-Gate SPVP)
CREATE TABLE basalt_gamification.publication_work_groups (
    work_group_id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    canonical_title_sha256     CHAR(64) NOT NULL CHECK (canonical_title_sha256 ~ '^[0-9a-f]{64}$'),
    canonical_artifact_url     TEXT NOT NULL CHECK (char_length(canonical_artifact_url) BETWEEN 12 AND 2048),
    metadata_author_count      SMALLINT NOT NULL DEFAULT 1 CHECK (metadata_author_count BETWEEN 1 AND 500),
    created_at                 TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE basalt_gamification.scholarly_publications (
    id                             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    work_group_id                  UUID NOT NULL REFERENCES basalt_gamification.publication_work_groups(work_group_id),
    submitter_user_id              UUID NOT NULL REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    canonical_identifier           VARCHAR(160) NOT NULL CHECK (char_length(canonical_identifier) BETWEEN 5 AND 160),
    doi                            VARCHAR(128),
    arxiv_id                       VARCHAR(32),
    openreview_id                  VARCHAR(64),
    title                          TEXT NOT NULL CHECK (char_length(title) BETWEEN 3 AND 512),
    venue_name                     VARCHAR(256),
    pub_grade                      VARCHAR(32) NOT NULL CHECK (
        pub_grade IN ('open_tech_report', 'verified_preprint', 'peer_reviewed_workshop', 'peer_reviewed_main')
    ),
    artifact_url                   TEXT NOT NULL CHECK (char_length(artifact_url) BETWEEN 12 AND 2048),
    artifact_verified              BOOLEAN NOT NULL DEFAULT FALSE,
    independent_replications_count INTEGER NOT NULL DEFAULT 0 CHECK (independent_replications_count >= 0),
    status                         VARCHAR(24) NOT NULL DEFAULT 'pending' CHECK (
        status IN ('pending', 'verified', 'quarantined', 'rejected', 'revoked_retracted')
    ),
    scholarly_metadata             JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (octet_length(scholarly_metadata::text) <= 32768),
    created_at                     TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (id, work_group_id)
);

CREATE UNIQUE INDEX uq_scholarly_pub_identifier_active
    ON basalt_gamification.scholarly_publications (canonical_identifier)
    WHERE status IN ('pending', 'verified', 'quarantined');

CREATE UNIQUE INDEX uq_scholarly_pub_group_grade_active
    ON basalt_gamification.scholarly_publications (work_group_id, pub_grade)
    WHERE status IN ('pending', 'verified', 'quarantined');

CREATE TABLE basalt_gamification.publication_authorship_claims (
    id                           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    publication_id               UUID NOT NULL,
    work_group_id                UUID NOT NULL REFERENCES basalt_gamification.publication_work_groups(work_group_id),
    user_id                      UUID NOT NULL REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    authorship_proof_method      VARCHAR(32) NOT NULL CHECK (
        authorship_proof_method IN ('orcid_match', 'openreview_match', 'institutional_email', 'repo_citation_cff')
    ),
    proof_evidence_sha256        CHAR(64) NOT NULL CHECK (proof_evidence_sha256 ~ '^[0-9a-f]{64}$'),
    claimed_coauthors_snapshot   SMALLINT NOT NULL DEFAULT 1 CHECK (claimed_coauthors_snapshot BETWEEN 1 AND 500),
    coauthor_harmonic_factor     NUMERIC(5,4) NOT NULL DEFAULT 1.0000 CHECK (coauthor_harmonic_factor > 0.0000 AND coauthor_harmonic_factor <= 1.0000),
    cumulative_group_xp_awarded  INTEGER NOT NULL DEFAULT 0 CHECK (cumulative_group_xp_awarded >= 0),
    verified_at                  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (publication_id, user_id),
    FOREIGN KEY (publication_id, work_group_id)
        REFERENCES basalt_gamification.scholarly_publications(id, work_group_id) ON DELETE RESTRICT
);

CREATE TABLE basalt_gamification.publication_replications (
    id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    publication_id       UUID NOT NULL,
    work_group_id        UUID NOT NULL REFERENCES basalt_gamification.publication_work_groups(work_group_id),
    replicator_user_id   UUID NOT NULL REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    lab_grade            VARCHAR(16) NOT NULL CHECK (lab_grade IN ('standard', 'honours')),
    ci_run_ref           VARCHAR(160) NOT NULL CHECK (char_length(ci_run_ref) BETWEEN 4 AND 160),
    verified_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (work_group_id, replicator_user_id),
    FOREIGN KEY (publication_id, work_group_id)
        REFERENCES basalt_gamification.scholarly_publications(id, work_group_id) ON DELETE RESTRICT
);

-- 7. Strictly Append-Only ACID XP Ledger (Class A: Exhaustive Award/Revoke CHECK + Scoped Idempotency)
CREATE TABLE basalt_gamification.xp_ledger_events (
    ledger_seq             BIGINT GENERATED ALWAYS AS IDENTITY UNIQUE,
    id                     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id                UUID NOT NULL REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    epoch_id               VARCHAR(32) NOT NULL REFERENCES basalt_gamification.gamification_epochs(epoch_id),
    action_kind            VARCHAR(48) NOT NULL CHECK (char_length(action_kind) BETWEEN 3 AND 48),
    idempotency_key        VARCHAR(160) NOT NULL CHECK (char_length(idempotency_key) BETWEEN 8 AND 160),
    attribute_code         CHAR(1) NOT NULL REFERENCES basalt_gamification.attribute_definitions(attribute_code),
    branch_id              VARCHAR(48) NOT NULL CHECK (char_length(branch_id) BETWEEN 2 AND 48),
    event_type             VARCHAR(48) NOT NULL CHECK (
        event_type IN (
            'runtime_verified',
            'url_proof_verified',
            'publication_verified',
            'publication_replicated_bonus',
            'lab_verified',
            'pr_merged',
            'review_verified',
            'bug_confirmed',
            'reward_revoked'
        )
    ),
    trust_level            VARCHAR(24) NOT NULL CHECK (
        trust_level IN ('self_reported', 'url_verified', 'scholarly_verified', 'ci_verified')
    ),
    base_xp                INTEGER NOT NULL CHECK (base_xp BETWEEN 0 AND 10000),
    rpe_multiplier         NUMERIC(4,2) NOT NULL DEFAULT 1.00 CHECK (rpe_multiplier BETWEEN 1.00 AND 1.50),
    cadence_multiplier     NUMERIC(4,2) NOT NULL DEFAULT 1.00 CHECK (cadence_multiplier BETWEEN 1.00 AND 1.15),
    xp_delta               INTEGER NOT NULL CHECK (xp_delta BETWEEN -20000 AND 20000 AND xp_delta <> 0),
    payload_sha256         CHAR(64) NOT NULL CHECK (payload_sha256 ~ '^[0-9a-f]{64}$'),
    source_proof_id        UUID REFERENCES basalt_gamification.url_proofs(id),
    source_publication_id  UUID REFERENCES basalt_gamification.scholarly_publications(id),
    revokes_event_id       UUID REFERENCES basalt_gamification.xp_ledger_events(id),
    payload                JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (octet_length(payload::text) <= 32768),
    created_at             TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, action_kind, idempotency_key),
    CHECK (
        (event_type <> 'reward_revoked' AND xp_delta > 0 AND base_xp > 0 AND revokes_event_id IS NULL)
        OR
        (event_type = 'reward_revoked' AND xp_delta < 0 AND base_xp = 0 AND revokes_event_id IS NOT NULL)
    ),
    CHECK (revokes_event_id IS NULL OR revokes_event_id <> id)
);

CREATE UNIQUE INDEX uq_xp_ledger_single_revoke
    ON basalt_gamification.xp_ledger_events (revokes_event_id)
    WHERE revokes_event_id IS NOT NULL;

CREATE INDEX idx_ledger_user_window ON basalt_gamification.xp_ledger_events (user_id, attribute_code, created_at DESC);
CREATE INDEX idx_ledger_user_seq    ON basalt_gamification.xp_ledger_events (user_id, ledger_seq ASC);

-- 8. O(1) Domain Rollup Context & User Perks Ledger Projection
CREATE TABLE basalt_gamification.user_domain_rollups (
    user_id                                 UUID PRIMARY KEY REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    distinct_models_count                   INTEGER NOT NULL DEFAULT 0 CHECK (distinct_models_count >= 0),
    distinct_arch_families_count            INTEGER NOT NULL DEFAULT 0 CHECK (distinct_arch_families_count >= 0),
    distinct_versions_count                 INTEGER NOT NULL DEFAULT 0 CHECK (distinct_versions_count >= 0),
    accepted_prs_count                      INTEGER NOT NULL DEFAULT 0 CHECK (accepted_prs_count >= 0),
    substantive_reviews_count               INTEGER NOT NULL DEFAULT 0 CHECK (substantive_reviews_count >= 0),
    max_independent_replications_on_own_pub INTEGER NOT NULL DEFAULT 0 CHECK (max_independent_replications_on_own_pub >= 0),
    verified_non_self_events_count          INTEGER NOT NULL DEFAULT 0 CHECK (verified_non_self_events_count >= 0),
    verified_proofs_by_track                JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (octet_length(verified_proofs_by_track::text) <= 16384),
    verified_pubs_by_grade                  JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (octet_length(verified_pubs_by_grade::text) <= 16384),
    best_metrics_json                       JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (octet_length(best_metrics_json::text) <= 32768),
    updated_at                              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE basalt_gamification.user_perks (
    user_id             UUID NOT NULL REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    perk_id             VARCHAR(48) NOT NULL REFERENCES basalt_gamification.perks_catalog(perk_id),
    granted_by_event_id UUID NOT NULL REFERENCES basalt_gamification.xp_ledger_events(id),
    granted_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    revoked_by_event_id UUID REFERENCES basalt_gamification.xp_ledger_events(id),
    revoked_at          TIMESTAMPTZ,
    PRIMARY KEY (user_id, perk_id),
    CHECK ((revoked_at IS NULL) = (revoked_by_event_id IS NULL))
);

-- 9. Materialized Profile Snapshot (Verified-Only Rankable Sums + Isolated Non-Rankable Self-Reported Preview)
CREATE TABLE basalt_gamification.user_profile_snapshots (
    user_id                  UUID PRIMARY KEY REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    raw_ledger_xp_sum        BIGINT NOT NULL DEFAULT 0,
    total_verified_xp        BIGINT GENERATED ALWAYS AS (GREATEST(0, raw_ledger_xp_sum)) STORED,
    current_epoch_id         VARCHAR(32) REFERENCES basalt_gamification.gamification_epochs(epoch_id),
    raw_epoch_xp_sum         BIGINT NOT NULL DEFAULT 0,
    current_epoch_xp         BIGINT GENERATED ALWAYS AS (GREATEST(0, raw_epoch_xp_sum)) STORED,
    raw_self_reported_xp_sum BIGINT NOT NULL DEFAULT 0,
    self_reported_preview_xp BIGINT GENERATED ALWAYS AS (GREATEST(0, raw_self_reported_xp_sum)) STORED,
    skills_sum               SMALLINT NOT NULL DEFAULT 0 CHECK (skills_sum BETWEEN 0 AND 120),
    max_skill_level          SMALLINT NOT NULL DEFAULT 0 CHECK (max_skill_level BETWEEN 0 AND 12),
    prestige_badges_score    INTEGER NOT NULL DEFAULT 0 CHECK (prestige_badges_score >= 0),
    total_badges_count       SMALLINT NOT NULL DEFAULT 0 CHECK (total_badges_count >= 0),
    perk_mask_lo             BIGINT NOT NULL DEFAULT 0,
    perk_mask_hi             BIGINT NOT NULL DEFAULT 0,
    current_mvp_tier         SMALLINT NOT NULL DEFAULT 0 CHECK (current_mvp_tier BETWEEN 0 AND 12),
    current_subnode          VARCHAR(16) NOT NULL DEFAULT 'T0-start',
    cadence_charge           SMALLINT NOT NULL DEFAULT 0 CHECK (cadence_charge BETWEEN 0 AND 3),
    max_cadence_reached      SMALLINT NOT NULL DEFAULT 0 CHECK (max_cadence_reached BETWEEN 0 AND 3),
    last_active_iso_week     CHAR(8) CHECK (last_active_iso_week IS NULL OR last_active_iso_week ~ '^[0-9]{4}-W(0[1-9]|[1-4][0-9]|5[0-3])$'),
    ui_disclosure_stage      SMALLINT NOT NULL DEFAULT 1 CHECK (ui_disclosure_stage BETWEEN 1 AND 3),
    attributes_json          JSONB NOT NULL DEFAULT '{"A":0,"L":0,"G":0,"O":0,"R":0,"I":0,"T":0,"H":0,"M":0,"S":0}'::jsonb CHECK (octet_length(attributes_json::text) <= 4096),
    domain_xp_json           JSONB NOT NULL DEFAULT '{"A":0,"L":0,"G":0,"O":0,"R":0,"I":0,"T":0,"H":0,"M":0,"S":0}'::jsonb CHECK (octet_length(domain_xp_json::text) <= 4096),
    branch_tiers_json        JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (octet_length(branch_tiers_json::text) <= 8192),
    unlocked_badges          JSONB NOT NULL DEFAULT '[]'::jsonb CHECK (octet_length(unlocked_badges::text) <= 65536),
    next_best_actions        JSONB NOT NULL DEFAULT '[]'::jsonb CHECK (octet_length(next_best_actions::text) <= 16384),
    updated_at               TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 10. Async Verifier Job Queue (FOR UPDATE SKIP LOCKED + Lease Reclaim + Dead-Letter)
CREATE TABLE basalt_gamification.verification_jobs (
    id             BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    job_type       VARCHAR(32) NOT NULL CHECK (
        job_type IN ('inspect_url_proof', 'verify_publication', 'liveness_audit', 'ci_lab_callback')
    ),
    target_id      UUID NOT NULL,
    attempts       SMALLINT NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts   SMALLINT NOT NULL DEFAULT 5 CHECK (max_attempts BETWEEN 1 AND 10),
    next_run_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    locked_at      TIMESTAMPTZ,
    locked_by      VARCHAR(64),
    status         VARCHAR(24) NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'processing', 'done', 'dead_letter')),
    last_error     TEXT CHECK (last_error IS NULL OR char_length(last_error) <= 1024)
);

CREATE INDEX idx_jobs_poll    ON basalt_gamification.verification_jobs (next_run_at) WHERE status = 'queued';
CREATE INDEX idx_jobs_reclaim ON basalt_gamification.verification_jobs (locked_at)   WHERE status = 'processing';
CREATE UNIQUE INDEX uq_vjobs_active_target
    ON basalt_gamification.verification_jobs (job_type, target_id)
    WHERE status IN ('queued', 'processing');

-- 11. GitHub Webhook Replay Protection & Append-Only Security Audit Log
CREATE TABLE basalt_gamification.webhook_deliveries (
    delivery_id    VARCHAR(128) PRIMARY KEY,
    event_name     VARCHAR(64) NOT NULL,
    payload_sha256 CHAR(64) NOT NULL CHECK (payload_sha256 ~ '^[0-9a-f]{64}$'),
    received_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE basalt_gamification.audit_events (
    audit_seq     BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    actor_id      TEXT NOT NULL CHECK (char_length(actor_id) BETWEEN 1 AND 128),
    action        VARCHAR(64) NOT NULL,
    target_type   VARCHAR(48) NOT NULL,
    target_id     TEXT NOT NULL,
    outcome       VARCHAR(24) NOT NULL CHECK (outcome IN ('allowed', 'denied', 'revoked', 'erased')),
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (octet_length(metadata_json::text) <= 8192),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

### 6.3 Immutability Triggers, Trusted Service Paths, Commit-Order Serialization & `READ COMMITTED` Safety (`R3`, `R8`, `R12`)
- **Class A — Strictly Append-Only (`xp_ledger_events`, `runtime_executions`, `webhook_deliveries`, `audit_events`):** `BEFORE UPDATE OR DELETE` trigger unconditionally raises `SQLSTATE '42501'`, reinforced by `REVOKE UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER` from all runtime roles.
- **Revocation Verification Trigger (`xp_ledger_events` `BEFORE INSERT`, `R12` / `H3`):** When `NEW.event_type = 'reward_revoked'`, locks target row (`SELECT * FROM basalt_gamification.xp_ledger_events WHERE id = NEW.revokes_event_id FOR UPDATE`), verifies target `event_type <> 'reward_revoked'`, `NEW.user_id = target.user_id`, `NEW.attribute_code = target.attribute_code`, `NEW.branch_id = target.branch_id`, `NEW.epoch_id = target.epoch_id`, `NEW.xp_delta = -target.xp_delta`, `NEW.source_proof_id IS NOT DISTINCT FROM target.source_proof_id`, and `NEW.source_publication_id IS NOT DISTINCT FROM target.source_publication_id`. Combined with `uq_xp_ledger_single_revoke`, every award is revocable at most once and always balances its original epoch and attribute cleanly.
- **Class B — Guarded Lifecycle Tables (`runtime_challenges`, `url_proofs`, `scholarly_publications`, `publication_authorship_claims`, `publication_replications`, `user_perks`):**
  - `BEFORE DELETE` raises `42501`.
  - `runtime_challenges` permits `UPDATE` **only** transitioning `consumed_at` from `NULL` → non-`NULL` while `expires_at > clock_timestamp()`.
  - `publication_authorship_claims` and `publication_replications` `BEFORE INSERT` triggers BOTH lock `publication_work_groups` (`FOR UPDATE`) and enforce symmetric mutual exclusion (`author_user_id <> replicator_user_id`).
- **Constrained `SECURITY DEFINER` Trusted Procedures (`basalt_gamify_migrator`-owned, `SET search_path = pg_catalog, basalt_gamification, pg_temp`, `R12` / `H1`, `H3`, `H4`):**
  1. `lock_user_for_award(p_user_id UUID)`: verifies caller is `verifier_worker` or `p_user_id = app.user_id`, locks `users` (`FOR UPDATE`) returning `(is_suspended, deleted_at, principal_kind)` — solves PostgreSQL 17 `SELECT ... FOR UPDATE` requiring `UPDATE` privilege without granting `basalt_gamify_worker` broad `UPDATE` on `users` and keeps Issue 1 100% independent of Issue 2 tables!
  2. `record_verified_ledger_award(...)` / `record_reward_revocation(...)`: executes server-validated XP/trust writes and `user_domain_rollups` / `user_perks` / `user_profile_snapshots` recomputation cleanly inside Issue 1's transaction **without touching `hof_*`** — `basalt_gamify_app_rw` has **ZERO direct `INSERT` on `xp_ledger_events`, `runtime_executions`, `user_perks`, `user_domain_rollups`, or `user_profile_snapshots`**!
  3. `enqueue_verification_job(p_job_type, p_target_id)` & `submit_scholarly_publication(...)`: verifies caller (`app.user_id`) owns pending `url_proofs` (or atomically creates provisional `publication_work_groups` + pending `scholarly_publications` + queued `verify_publication` job), so `app_rw` needs zero direct `INSERT` on `verification_jobs`, `publication_work_groups`, or `scholarly_publications`.
  4. `append_denied_audit_event(p_reason_code, p_route_key, p_actor_hash)`: closed-enum, free-text-free audit insertion usable even for unauthenticated `401` denials where `app.user_id` is unset.
  5. `set_hall_of_fame_opt_in(p_opt_in BOOLEAN, p_expected_consent_version BIGINT DEFAULT NULL)` & `refresh_hof_projection(p_user_id UUID)` (§6.4, §7).
- **Commit-Order Serialization, Deadlock-Free HoF Lock Order & `READ COMMITTED` `ON CONFLICT` Order (`R3`, `R8`, `R12` / `H3`, `R14` / `M1`):**
  - Locking `users` via `lock_user_for_award` (`FOR UPDATE`) before inserting into `xp_ledger_events` guarantees per-user `ledger_seq` allocation order == commit order.
  - **Deadlock-Free Split Between Core Ledger Writes and HoF Projection (`R14` / `codex #17280` M1):** NEVER call `refresh_hof_projection`, `set_hall_of_fame_opt_in`, or `withdraw_hall_of_fame_user` inside a transaction that has ALREADY locked `users` without first holding `pg_catalog.pg_advisory_xact_lock(74208101, 1)` (doing so reverses lock order against concurrent `withdraw_hall_of_fame_user`, causing `40P01` deadlocks!). By default, Issue 1 commits the core ledger transaction cleanly **without touching `hof_*`**, and Issue 2 runs `refresh_hof_projection(user_id)` in a **separate post-commit transaction** (which acquires `pg_advisory_xact_lock(74208101, 1)` FIRST before locking `users` → `hall_of_fame_preferences` → `hof_*`, matching §11!). If a single combined transaction ever must touch both core and `hof_*`, it MUST execute `PERFORM pg_catalog.pg_advisory_xact_lock(74208101, 1);` as the **very first lock before ANY row lock** (`publication_work_groups`, `users`, `hall_of_fame_preferences`).
  - Exact transaction order:
    1. **Tx 1 (Core Issue 1 Award/Revocation — zero `hof_*` touches):** Acquire `publication_work_groups FOR UPDATE` (if applicable), then `lock_user_for_award` (`users` in `user_id ASC` order).
    2. **Idempotency lookup FIRST** (`SELECT * FROM xp_ledger_events WHERE user_id = $1 AND action_kind = $2 AND idempotency_key = $3`): match on server-recomputed `payload_sha256` returns original `200 OK` immediately (zero cap/challenge debit on lost-`200` retry!); mismatch rolls back with `409 Conflict`.
    3. Check rolling 24h/7d caps strictly on server UTC clock; fail closed with `429` without consuming challenge if exceeded.
    4. Consume single-use challenge checking `expires_at > clock_timestamp()`; insert ledger row (`ON CONFLICT DO NOTHING` followed by separate-statement `SELECT` verification against server-recomputed `payload_sha256`, rolling back all side effects on `409`); recompute `user_domain_rollups`, `user_perks`, and `user_profile_snapshots` (`COMMIT`).
    5. **Tx 2 (Post-Commit Issue 2 HoF Projection — Separate Transaction):** Call `refresh_hof_projection(user_id)` which acquires `pg_catalog.pg_advisory_xact_lock(74208101, 1)` FIRST before locking `users` → `hall_of_fame_preferences` → `hof_*` (`COMMIT`).

```sql
-- Tx 1: Core Issue-1 Award (Commits cleanly WITHOUT touching hof_* — zero 40P01 lock inversion!)
BEGIN;
SELECT set_config('app.principal_id', $1, true),
       set_config('app.role', $2, true),
       set_config('app.user_id', $3, true);
SET LOCAL statement_timeout = '10s';
SET LOCAL lock_timeout = '3s';

-- 1. Lock user in canonical order via constrained procedure
SELECT * FROM basalt_gamification.lock_user_for_award($3::uuid);

-- 2. Check idempotency replay FIRST (before rolling cap or challenge debit)
SELECT ledger_seq, event_type, xp_delta, payload_sha256
  FROM basalt_gamification.xp_ledger_events
 WHERE user_id = $3::uuid AND action_kind = $4 AND idempotency_key = $5;

-- 3. Only if not a replay: verify rolling 24h/7d caps on server UTC clock, consume challenge
--    with clock_timestamp(), insert ledger event, and update user_domain_rollups / user_perks /
--    user_profile_snapshots via record_verified_ledger_award(...).
COMMIT;

-- Tx 2: Post-Commit Issue-2 Hall of Fame Projection (Separate Tx — advisory lock FIRST!)
-- (If ever combined into Tx 1, PERFORM pg_catalog.pg_advisory_xact_lock(74208101, 1) MUST run BEFORE Step 1!)
BEGIN;
SELECT set_config('app.role', 'verifier_worker', true);
SET LOCAL statement_timeout = '10s';
SET LOCAL lock_timeout = '3s';
SELECT basalt_gamification.refresh_hof_projection($3::uuid, 100);
COMMIT;
```

### 6.4 Personal & World Hall of Fame Schema (`Top 10 / 100 / 1000` + Perk Filters — Strictly Separate Gamification Issue 2, Hardened R12 H1/H2)
Owned exclusively by **Gamification Issue 2** (`migrations/gamification_hof/0001_hall_of_fame.sql`). Uses crisp **all-or-nothing opt-in privacy (`public_opt_in`, default `FALSE`)** with `consent_version` concurrency protection — zero partial-visibility field leaks! Before Issue 2 deploys, Issue 1 serves profiles, SVG badges, proofs, and publications strictly to authenticated owners/maintainers (`404` + `Cache-Control: no-store` to public callers). Once Issue 2 deploys, ALL THREE public `security_barrier` views (`v_public_profiles`, `v_public_verified_proofs`, `v_public_verified_publications`) gate strictly on `hof_eligible_profiles` membership so no private user's proof URL or publication ever leaks!

```sql
-- H1. Explicit All-or-Nothing Opt-In Privacy Preferences (DEFAULT PRIVATE = FALSE per DJ-28)
CREATE TABLE basalt_gamification.hall_of_fame_preferences (
    user_id         UUID PRIMARY KEY REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    public_opt_in   BOOLEAN NOT NULL DEFAULT FALSE,
    consent_version BIGINT NOT NULL DEFAULT 1 CHECK (consent_version >= 1),
    opted_in_at     TIMESTAMPTZ,
    withdrawn_at    TIMESTAMPTZ,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- H2. Public Eligible Projection (Populated ONLY by verified projector / SECURITY DEFINER after
--     locking hall_of_fame_preferences and re-verifying public_opt_in=TRUE, consent_version,
--     principal_kind='github_user', is_suspended=FALSE, deleted_at IS NULL,
--     verified_non_self_events_count >= 1, lifetime_xp >= HOF_MIN_VERIFIED_XP)
CREATE TABLE basalt_gamification.hof_eligible_profiles (
    user_id               UUID PRIMARY KEY REFERENCES basalt_gamification.users(id) ON DELETE RESTRICT,
    consent_version       BIGINT NOT NULL CHECK (consent_version >= 1),
    handle                VARCHAR(64) NOT NULL UNIQUE,
    current_epoch_id      VARCHAR(32) NOT NULL REFERENCES basalt_gamification.gamification_epochs(epoch_id),
    lifetime_xp           BIGINT NOT NULL CHECK (lifetime_xp >= 0),
    epoch_xp              BIGINT NOT NULL CHECK (epoch_xp >= 0),
    skills_sum            SMALLINT NOT NULL CHECK (skills_sum BETWEEN 0 AND 120),
    max_skill_level       SMALLINT NOT NULL CHECK (max_skill_level BETWEEN 0 AND 12),
    prestige_badges_score INTEGER NOT NULL CHECK (prestige_badges_score >= 0),
    total_badges_count    SMALLINT NOT NULL CHECK (total_badges_count >= 0),
    current_mvp_tier      SMALLINT NOT NULL CHECK (current_mvp_tier BETWEEN 0 AND 12),
    current_subnode       VARCHAR(16) NOT NULL,
    perk_mask_lo          BIGINT NOT NULL DEFAULT 0,
    perk_mask_hi          BIGINT NOT NULL DEFAULT 0,
    skills_json           JSONB NOT NULL CHECK (octet_length(skills_json::text) <= 2048),
    top_badges_json       JSONB NOT NULL CHECK (octet_length(top_badges_json::text) <= 8192),
    active_perk_ids       TEXT[] NOT NULL DEFAULT '{}'::text[] CHECK (cardinality(active_perk_ids) <= 128),
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_hof_elig_lifetime_xp ON basalt_gamification.hof_eligible_profiles (lifetime_xp DESC, total_badges_count DESC, skills_sum DESC, user_id ASC);
CREATE INDEX idx_hof_elig_epoch_xp    ON basalt_gamification.hof_eligible_profiles (current_epoch_id, epoch_xp DESC, total_badges_count DESC, skills_sum DESC, user_id ASC);
CREATE INDEX idx_hof_elig_skills      ON basalt_gamification.hof_eligible_profiles (skills_sum DESC, max_skill_level DESC, lifetime_xp DESC, user_id ASC);
CREATE INDEX idx_hof_elig_badges      ON basalt_gamification.hof_eligible_profiles (prestige_badges_score DESC, total_badges_count DESC, lifetime_xp DESC, user_id ASC);

-- H2b. Opt-In-Gated Public Views (security_barrier, Allowlisted Columns Only — ZERO Private User Leaks!)
CREATE VIEW basalt_gamification.v_public_profiles
WITH (security_barrier = true, security_invoker = true) AS
SELECT user_id, handle, current_epoch_id, lifetime_xp, epoch_xp,
       skills_sum, max_skill_level, prestige_badges_score, total_badges_count,
       current_mvp_tier, current_subnode, skills_json, top_badges_json,
       active_perk_ids, updated_at
  FROM basalt_gamification.hof_eligible_profiles;

CREATE VIEW basalt_gamification.v_public_verified_proofs
WITH (security_barrier = true) AS
SELECT p.id, h.handle, p.track_id, p.canonical_url, p.provider,
       p.immutable_revision_sha, p.pareto_percentile, p.status, p.created_at
  FROM basalt_gamification.url_proofs p
  JOIN basalt_gamification.hof_eligible_profiles h ON h.user_id = p.user_id
 WHERE p.status = 'verified';

CREATE VIEW basalt_gamification.v_public_verified_publications
WITH (security_barrier = true) AS
SELECT sp.id, sp.work_group_id, sp.canonical_identifier, sp.doi, sp.arxiv_id, sp.openreview_id,
       sp.title, sp.venue_name, sp.pub_grade, sp.artifact_url, sp.artifact_verified,
       sp.independent_replications_count, sp.status, sp.created_at
  FROM basalt_gamification.scholarly_publications sp
 WHERE sp.status = 'verified'
   AND EXISTS (
       SELECT 1
         FROM basalt_gamification.publication_authorship_claims pac
         JOIN basalt_gamification.hof_eligible_profiles h ON h.user_id = pac.user_id
        WHERE pac.publication_id = sp.id
   );

-- H3. Per-Attribute Skill Projection (Indexed Support for ?attribute=A..S Top 10 / 100 / 1000)
CREATE TABLE basalt_gamification.hof_user_skills (
    attribute_code  CHAR(1) NOT NULL REFERENCES basalt_gamification.attribute_definitions(attribute_code),
    user_id         UUID NOT NULL REFERENCES basalt_gamification.hof_eligible_profiles(user_id) ON DELETE CASCADE,
    skill_level     SMALLINT NOT NULL CHECK (skill_level BETWEEN 0 AND 12),
    domain_xp       BIGINT NOT NULL CHECK (domain_xp >= 0),
    lifetime_xp     BIGINT NOT NULL CHECK (lifetime_xp >= 0),
    perk_mask_lo    BIGINT NOT NULL DEFAULT 0,
    perk_mask_hi    BIGINT NOT NULL DEFAULT 0,
    PRIMARY KEY (attribute_code, user_id)
);

CREATE INDEX idx_hof_user_skills_rank
    ON basalt_gamification.hof_user_skills (attribute_code, skill_level DESC, domain_xp DESC, lifetime_xp DESC, user_id ASC);

-- H4. Indexed Perk-Filter Lookup (Covering B-Trees; Zero GIN Explosion & Zero Dynamic SQL)
CREATE TABLE basalt_gamification.hof_user_perks (
    perk_id               VARCHAR(48) NOT NULL REFERENCES basalt_gamification.perks_catalog(perk_id),
    user_id               UUID NOT NULL REFERENCES basalt_gamification.hof_eligible_profiles(user_id) ON DELETE CASCADE,
    current_epoch_id      VARCHAR(32) NOT NULL,
    lifetime_xp           BIGINT NOT NULL,
    epoch_xp              BIGINT NOT NULL,
    skills_sum            SMALLINT NOT NULL,
    max_skill_level       SMALLINT NOT NULL,
    prestige_badges_score INTEGER NOT NULL,
    total_badges_count    SMALLINT NOT NULL,
    perk_mask_lo          BIGINT NOT NULL,
    perk_mask_hi          BIGINT NOT NULL,
    PRIMARY KEY (perk_id, user_id)
);

CREATE INDEX idx_hof_perk_xp       ON basalt_gamification.hof_user_perks (perk_id, lifetime_xp DESC, total_badges_count DESC, skills_sum DESC, user_id ASC);
CREATE INDEX idx_hof_perk_epoch_xp ON basalt_gamification.hof_user_perks (perk_id, current_epoch_id, epoch_xp DESC, total_badges_count DESC, skills_sum DESC, user_id ASC);
CREATE INDEX idx_hof_perk_skills   ON basalt_gamification.hof_user_perks (perk_id, skills_sum DESC, max_skill_level DESC, lifetime_xp DESC, user_id ASC);
CREATE INDEX idx_hof_perk_badges   ON basalt_gamification.hof_user_perks (perk_id, prestige_badges_score DESC, total_badges_count DESC, lifetime_xp DESC, user_id ASC);

-- H5. Versioned Global Top-1000 Snapshot Metadata & Contiguous Rankings (Zero Rank Holes on Opt-Out!)
CREATE TABLE basalt_gamification.hof_snapshot_meta (
    horizon          VARCHAR(16) NOT NULL CHECK (horizon IN ('lifetime', 'epoch')),
    epoch_id         VARCHAR(32) NOT NULL, -- 'ALL' for lifetime, or 'YYYY-Qq' for epoch
    category         VARCHAR(16) NOT NULL CHECK (category IN ('xp', 'skills', 'badges')),
    scope_key        VARCHAR(16) NOT NULL DEFAULT 'all' CHECK (scope_key = 'all' OR scope_key ~ '^attr:[A-Z]$'),
    snapshot_version BIGINT NOT NULL DEFAULT 1 CHECK (snapshot_version >= 1),
    total_eligible   INTEGER NOT NULL DEFAULT 0 CHECK (total_eligible >= 0),
    computed_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (horizon, epoch_id, category, scope_key)
);

CREATE TABLE basalt_gamification.hof_global_rankings (
    horizon          VARCHAR(16) NOT NULL CHECK (horizon IN ('lifetime', 'epoch')),
    epoch_id         VARCHAR(32) NOT NULL,
    category         VARCHAR(16) NOT NULL CHECK (category IN ('xp', 'skills', 'badges')),
    scope_key        VARCHAR(16) NOT NULL DEFAULT 'all' CHECK (scope_key = 'all' OR scope_key ~ '^attr:[A-Z]$'),
    rank             SMALLINT NOT NULL CHECK (rank BETWEEN 1 AND 1000),
    user_id          UUID NOT NULL REFERENCES basalt_gamification.hof_eligible_profiles(user_id) ON DELETE CASCADE,
    handle           VARCHAR(64) NOT NULL,
    score_primary    BIGINT NOT NULL,
    score_secondary  BIGINT NOT NULL,
    score_tertiary   BIGINT NOT NULL,
    perk_mask_lo     BIGINT NOT NULL,
    perk_mask_hi     BIGINT NOT NULL,
    computed_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (horizon, epoch_id, category, scope_key, rank),
    UNIQUE (horizon, epoch_id, category, scope_key, user_id),
    FOREIGN KEY (horizon, epoch_id, category, scope_key)
        REFERENCES basalt_gamification.hof_snapshot_meta(horizon, epoch_id, category, scope_key)
);
```

- **Exact `(horizon, category, attribute, epoch_id)` Support Matrix (`R12` / `@gamify-verifier #1`):**
  - `category = 'xp'`: supports `horizon ∈ {'lifetime', 'epoch'}`; `attribute` MUST be omitted (`400` otherwise). Active `epoch_id` supports unfiltered & perk-filtered Top 10/100/1000; closed historical `epoch_id` reads frozen `hof_global_rankings` (`<= 1,000` archived rows, supporting unfiltered + bitmask perk filtering over the archived Top-1000 cohort; unknown `epoch_id` → `400`).
  - `category = 'skills'`: strictly `horizon = 'lifetime'` (`400 invalid_horizon_for_category` on `horizon = 'epoch'`); supports `scope_key = 'all'` OR `?attribute=A..S` (`scope_key = 'attr:<K>'` backed by `hof_user_skills` + `hof_global_rankings`).
  - `category = 'badges'`: strictly `horizon = 'lifetime'` (`400 invalid_horizon_for_category` on `horizon = 'epoch'`); `attribute` MUST be omitted (`400` otherwise).
- **Exact Total Order, Mixed-Direction Keyset & `/me` Tie/Percentile Parity (`R12` / `H2`):**
  - Exact total order `(s1 DESC, s2 DESC, s3 DESC, user_id ASC)` per `(horizon, category, scope_key)`:
    - `xp (lifetime)`: `(lifetime_xp, total_badges_count, skills_sum, user_id)`
    - `xp (epoch)`: `(epoch_xp, total_badges_count, skills_sum, user_id)`
    - `skills (all)`: `(skills_sum, max_skill_level, lifetime_xp, user_id)`
    - `skills (attr:<K>)`: `(skill_level, domain_xp, lifetime_xp, user_id)`
    - `badges (lifetime)`: `(prestige_badges_score, total_badges_count, lifetime_xp, user_id)`
  - Mixed-direction keyset cursor predicate: `(s1 < $c1) OR (s1 = $c1 AND s2 < $c2) OR (s1 = $c1 AND s2 = $c2 AND s3 < $c3) OR (s1 = $c1 AND s2 = $c2 AND s3 = $c3 AND user_id > $c_uid)`.
  - **`/me` Exact Parity Formula:** Counts `strictly_ahead` over `hof_eligible_profiles` (`hof_user_skills` for single-attribute; filtered by `current_epoch_id = $active_epoch_id AND epoch_xp > 0` for active `horizon = 'epoch'`, matching `refill_hof_rankings()` so zero-XP users never hold an active-epoch rank slot!) using the IDENTICAL 4-tuple comparison (`user_id <> $self_id AND ((s1 > $m1) OR ... OR (s1=$m1 AND s2=$m2 AND s3=$m3 AND user_id < $self_id))`). Returns `rank = strictly_ahead + 1`, `eligible_count = N_eligible`, `denom = self_in_eligible ? N_eligible : (N_eligible + 1)`, `top_percentile = round_half_to_even_2dp(100.0 * Double(rank) / Double(denom))`, and `percentile_better_than = round_half_to_even_2dp(100.0 * Double(denom - rank) / Double(denom))` (when `N_eligible == 0` and private, returns `rank = 1, eligible_count = 0, top_percentile = nil, percentile_better_than = nil`).
- **Atomic Top-1000 Refill on Withdrawal, Bound Cursors & Bounded Multi-Perk Queries (`R12` / `H1`, `H2`):**
  - `set_hall_of_fame_opt_in(false)` (plus suspension & GDPR erasure) locks `hall_of_fame_preferences FOR UPDATE`, increments `consent_version`, deletes `hof_eligible_profiles` (cascading `hof_user_perks`, `hof_user_skills`, `hof_global_rankings`), AND **atomically refills/re-ranks affected `hof_global_rankings` slices (`1..min(total_eligible, 1000)`) while incrementing `hof_snapshot_meta.snapshot_version`**, guaranteeing ZERO rank holes (`#11` promotes to `#10` immediately!) and invalidating server ETag caches.
  - Every pagination cursor is HMAC-signed over `{snapshot_version, horizon, epoch_id, category, scope_key, perk_filter_hash, perk_mode, bracket_cap, returned_so_far, last_s1, last_s2, last_s3, last_user_id}`; any mismatch or expired `snapshot_version` fails closed with `409 Conflict` (`error_code: "stale_leaderboard_cursor"`).
  - `perk_mode = any` (`2..5` perks) deduplicates across `<= 5` per-perk index scans by `user_id` **BEFORE** final total-order sorting and `LIMIT`.
  - `perk_mode = all` (`2..5` perks) drives from the lowest-cardinality requested `perk_id` in `hof_user_perks` (or `hof_user_skills` for `?attribute=A..S`), filters remaining bits via signed-safe 128-bit mask (`perk_mask_lo` bits `0..63`, `perk_mask_hi` bits `64..127`), and enforces hard limits `max_scanned_candidates = 25,000` + `SET LOCAL statement_timeout = '3s'`; exceeding either **fails closed with `503 Service Unavailable` (`error_code: "filter_scan_budget_exceeded"`)** rather than returning truncated partial-success ranks!

---

## 7. Optional GitHub OAuth Record-Sharing Boundary (`#1883`), `CloudPrincipal`, Non-Owner Neon Roles & Fail-Closed RLS (`R4`, `R12`, `R13`)

### 7.1 Strictly Optional GitHub OAuth (`#1883`): Local-First Zero-Auth vs Opt-In Record Sharing, Anti-Spoofing & Clean Disconnect (`R13`)
GitHub OAuth (`#1883`, `Issue B`) is **strictly optional** and exists solely to let users **share verified records** to the Neon Cloud ledger / Global Hall of Fame (`Top 10 / 100 / 1000` with Perk Filters) and enable cross-device sync. Users NEVER need a GitHub account, OAuth token, or internet connection to earn `A.L.G.O.R.I.T.H.M.S.` skills, XP, tiers, badges, perks, or view/manage their **Personal Hall of Fame (Personal Records)**.

1. **Four-State Authoritative Sharing Lifecycle (`SharingState` — `R14` / `codex #17279` H2):**
   - **`local_only` (Default — Zero Auth, Zero Network):** All local gameplay, 3-Step Endowed Tier 1 (`50 XP`), `A.L.G.O.R.I.T.H.M.S.` skills, badges, perks, and Personal Hall of Fame (`basalt status`, `basalt hof me`, `BasaltMac`, Web `/admin`) read/write strictly `~/.basalt/gamification/local-ledger.jsonl` & `local-snapshot.json` (`0` GitHub login walls, `0` cloud requests, `0` unauthenticated `401` polling loops). Public Global Hall of Fame reads (`GET /api/v1/hall-of-fame/global/*`, `/perks`) remain optionally readable online without GitHub OAuth via `basalt_gamify_app_ro` (strictly honoring `--offline`).
   - **`connected_unconfirmed` (Transitional — Linked Before Authoritative Hydration):** Immediately after linking/reconnecting GitHub OAuth (`#1883`) or logging in on a second device (Device B), the client MUST NOT blindly label the account `connected_private`! It hydrates authoritative `{public_opt_in: bool, consent_version: uint64}` from authenticated `GET /api/v1/hall-of-fame/me` (which ALWAYS returns authoritative `public_opt_in` & `consent_version` even for hidden/private users — specifically **`{public_opt_in: false, consent_version: 0}`** before any `hall_of_fame_preferences` row exists, matching `set_hall_of_fame_opt_in`'s pre-row baseline `0`, `Cache-Control: no-store`). Until hydrated (or if offline/stale), state stays `connected_unconfirmed` so a user who opted in on Device A and disconnected offline or with `--keep-public` is never falsely displayed as private or skipped on withdrawal!
   - **`connected_private` (New-Account Default / Confirmed `public_opt_in = FALSE`):** Confirmed private after authoritative hydration (`public_opt_in = FALSE`, default for newly linked accounts — zero surprise auto-publishing!): unlocks private Neon Cloud verification, cross-device sync, and exact tie-matched hypothetical Global rank/percentile in Personal Hall of Fame while keeping the user **100% invisible (`0` rows)** on Global `Top 10 / 100 / 1000` and all `v_public_*` views.
   - **`connected_public` (Confirmed `public_opt_in = TRUE`):** User explicitly enables Global Hall of Fame sharing via `PUT /api/v1/hall-of-fame/preferences {public_opt_in: true, expected_consent_version: N}` (`set_hall_of_fame_opt_in(true, N)`, `basalt hof privacy --public` / `basalt hof share --public` / UI toggle), publishing ONLY their **server-verified** records to Global `Top 10 / 100 / 1000` (with Perk Filters) and public `v_public_*` projections.
2. **Strict Anti-Spoofing, Key-Level Milestone Merge & Server-Verified Tier Gates (`record_origin` — `R14` / `codex #17277`, `#17282` M2):**
   - Every record carries an explicit provenance tag: **`local_unattested`** (recorded offline in `~/.basalt/gamification/local-ledger.jsonl`) vs **`cloud_verified`** (persisted in Neon `basalt_gamification.*` via server-verified attestation).
   - **Zero Raw Local Import into Global Rankings, Strict `self_reported` Isolation & Server-Verified Tier Gates (`R13` / `codex #17277`):** Linking GitHub OAuth **NEVER** uploads or promotes raw unsigned `local-ledger.jsonl` rows into Neon `xp_ledger_events` or Global `Top 10 / 100 / 1000` (no raw-local-import route exists in the Cloud API; tampering with local disk JSONL affects only local display!). Furthermore, within Neon itself, `self_reported` cloud events (unpinned local model runs where `expected_digest IS NULL` and onboarding diagnostics `oauth_identity_linked` / `cli_install_activated`) are **strictly quarantined in `user_profile_snapshots.self_reported_preview_xp` (`raw_self_reported_xp_sum`)** — they add **`0`** to `total_verified_xp`, **`0`** to `current_epoch_xp`, **`0`** to `verified_non_self_events_count`, **`0`** to cloud `attributes_json`/`skills_sum`, **`0`** to cloud `unlocked_badges`/`prestige_badges_score`, **`0`** to cloud `user_perks` (enforced by SQL in `sync_user_perk_state`), **`0`** to cloud Weekly Pulse, and **`0`** to server-verified anti-spam `current_mvp_tier` (`Tier >= 2` or `T7+` subsumption on `POST /api/v1/proofs/url` & `POST /api/v1/publications`!). Sharing a record into Global Hall of Fame strictly requires server-verified trust (`trust_level IN ('ci_verified', 'url_verified', 'scholarly_verified')` via pinned canary challenge receipt, UUPP v2 URL proof, 5-Gate SPVP publication, or GitHub HMAC webhook) PLUS `public_opt_in = TRUE`.
   - **Key-Level Verified Milestones & Zero Double-Counting (`mergePersonalView` — `R14`/`R15` / `codex #17282` M2, `@gamify-verifier #206` #3):** Because totals alone cannot distinguish duplicate vs distinct equal-XP milestones, authenticated `GET /api/v1/hall-of-fame/me` (inline up to `200` items) and paginated **`GET /api/v1/hall-of-fame/me/milestones?cursor=...&limit<=200`** (principal-scoped, `Cache-Control: no-store`, bound to `ledger_watermark_seq` with `409` on drift; ZERO raw local rows sent to the server!) return key-level verified milestones `{local_dedup_key, net_xp, trust_level, record_origin: "cloud_verified", is_revoked, ledger_seq, epoch_id}` **strictly scoped to `trust_level IN ('ci_verified', 'url_verified', 'scholarly_verified')` (ZERO `self_reported` rows — so `SUM(net_xp)` across active `verified_milestones` matches `total_verified_xp` cleanly!)**. Canonical `local_dedup_key` for server-verified milestones maps 1:1 to §2 `target_fingerprint`: `runtime:distinct_model_executed:<epoch_id>:<model_sha256>`, `runtime:engine_version_adopted:lifetime:<semver>`, `runtime:new_arch_family_executed:lifetime:<arch_family>`, `runtime:multi_version_regression_check:lifetime:<release_minor_pair>`, `artifact:<track_id>:<artifact_fingerprint_sha256>`, and `publication:<work_group_id>:<pub_grade>`. Cloud `self_reported` onboarding diagnostics (`oauth_identity_linked`, `cli_install_activated`) stay strictly in `self_reported_preview_xp` (excluded from `verified_milestones`, `cloud_verified_totals`, and `personal_totals`), preserving local `onboarding:step1` / `onboarding:cli_v1` in `personal_totals` with zero double-counting and zero XP drop on GitHub link! Exact key matches against active (`is_revoked == false`) `cloud_verified` milestones deterministically suppress their `local_unattested` twin in combined `personal_totals` (zero double-counting!); revoked cloud milestones (`is_revoked == true`) yield `0` cloud XP and display the local twin explicitly as `Local Only (Cloud Revoked)`. Whenever the milestone feed is offline, truncated/incomplete (`has_more == true` without complete fetch), or cursor-drifted, `HallOfFameCore.mergePersonalView` NEVER guesses deduplication from raw XP numbers — it falls back deterministically to side-by-side **`merge_status: "separate_unmerged"`** (`local_personal_totals` + `cloud_verified_totals`), and Global rank/percentile ALWAYS derives strictly from `cloud_verified` Neon totals.
3. **Clean Disconnect, Unconditional Withdrawal & Durable Revocation Outbox (`R14` / `codex #17279` H2, `#17281` H3):**
   - **Pre-Withdrawal Publish Cancellation & Unconditional Default Withdrawal (`withdraw_public = true`):** Before awaiting withdrawal on default disconnect (whenever linked AND the caller did NOT explicitly pass `--keep-public` / `withdraw_public = false`), the client **FIRST bumps `sessionEpoch` and cancels/awaits teardown of any in-flight `PUT(true)` / `basalt hof share --public` tasks** so a racing enable request cannot re-publish after withdrawal! It then **UNCONDITIONALLY attempts `PUT /api/v1/hall-of-fame/preferences {public_opt_in: false}`** (`set_hall_of_fame_opt_in(false)` under `pg_advisory_xact_lock(74208101, 1)`) regardless of whether local cached state is `connected_public`, `connected_private`, or `connected_unconfirmed` — atomically removing the user from `hof_eligible_profiles` / `hof_global_rankings`, refilling contiguous ranks `1..1000`, and incrementing `consent_version` (causing any stale in-flight `PUT(true, expected_consent_version)` to fail `409 consent_version_conflict`!). Next it calls `#1883` `POST /v1/auth/sessions/revoke`, deletes OS Keychain credentials, cancels remaining syncs (`withTaskCancellationShield`), wipes cloud-only `outbox.json`, cached cloud Personal overlays/milestones (keyed by `principalID`), and cached Global views, and transitions to `local_only` (returning `public_listing_retained: true` ONLY when `--keep-public` was explicitly requested).
   - **Unconfirmed Cloud Withdrawal Warning (ZERO Silent Success on Non-`200`!):** ONLY an explicit `200 OK {public_opt_in: false, consent_version}` confirms Global HoF withdrawal. ANY non-confirming outcome — offline network error, timeout, `5xx`, **`401`, `403`, `429`, OR ambiguous `404`** — MUST STILL delete local Keychain tokens, stop outbound sync, wipe cloud `outbox.json` + cached cloud Personal overlays/milestones & Global views, bump `sessionEpoch`, transition to `local_only`, AND emit **`warning_code: "cloud_withdrawal_unconfirmed"`** (explicitly documenting that a successful `#1883` session revoke alone NEVER proves Hall of Fame removal!).
   - **Durable Out-of-Band GitHub App Revocation Outbox, Pre-Commit Ingress Reconciliation & Outage Visibility Window (`#1883` → `POST /api/v1/webhooks/auth-revoked` — `R14`/`R15` / `codex #17281` H3, `#17315` H2):** Because GitHub does NOT auto-redeliver failed webhooks, `#1883` (sole receiver of `github_app_authorization` `action == "revoked"` on `/v1/webhooks/github`) MUST implement **TWO layers of durability**: (a) **Pre-Commit Ingress Reconciliation** — a periodic GitHub App Deliveries Reconciliation Worker calling `GET /app/hook/deliveries` within GitHub's 3-day retention window to detect any failed/timed-out/`503`/rolled-back deliveries that failed BEFORE `#1883`'s first DB insert and trigger `POST /app/hook/deliveries/{delivery_id}/attempts`, advancing its persisted reconciliation checkpoint cursor ONLY once every delivery up to that watermark is accounted for and alerting ops on any unresolved gap; and (b) **Post-Commit Transactional Outbox** — atomically in ONE Neon `basalt_auth.*` transaction persist BOTH the `principal_revocations` watermark (immediately revoking all pre-revoke user tokens on `GET` & `POST`/`PUT`) AND a durable pending delivery row (`basalt_auth.downstream_revocation_outbox`: `delivery_id`, `principal_id`, `event_name`, `payload_sha256`, `target_service = 'basalt-gamification'`, `status = 'pending'`) **BEFORE returning HTTP `200`/`202` ACK to GitHub**. `#1883`'s outbox worker dispatches **`POST /api/v1/webhooks/auth-revoked`** with capped exponential backoff + jitter (and dead-letter reconciliation), minting a **fresh `jti`** on each retry for the **same logical `delivery_id`** inside an asymmetric `JWKSKeyManager` JWT (`aud == "basalt-gamification-revocation-hook"`, `exp - iat <= 60s`) binding signed claims `(delivery_id, event, principal_id, body_sha256)`. Inside one `basalt_gamify_worker` (`SET LOCAL app.role = 'verifier_worker'`) tx acquiring `pg_advisory_xact_lock(74208101, 1)` FIRST, Gamification verifies the JWT & body digest, deduplicates `delivery_id` in `webhook_deliveries` (returning idempotent **`200 OK` `{"status":"duplicate_ok"}`** on identical `payload_sha256` lost-`200` retries and **`409 Conflict`** on mismatched `payload_sha256`!), resolves `users.id` by `principal_id = 'gh:' || sender.id` (`principal_kind = 'github_user'`), calls **`withdraw_hall_of_fame_user(user_id)`** (bumping `consent_version`, deleting `hof_eligible_profiles`, refilling Top-1000!), and returns idempotent `200 OK` (`{"status":"noop"}`) if the user has no Gamification row yet. **Explicit Outage Visibility Window:** If `#1888` is temporarily unavailable (`5xx`/timeout/`404`), `#1883` retains the pending outbox row for bounded retry/reconciliation and alerts ops on sustained outbox lag — an already-published `hof_eligible_profiles` / `hof_global_rankings` projection **can remain visible on public reads during that `#1888` outage until `withdraw_hall_of_fame_user` actually commits** (unless public HoF reads are configured to fail closed with `503` whenever revocation-sync lag exceeds `REVOCATION_LAG_FAIL_CLOSED_SEC`); once withdrawal commits, the board stays private until a **new post-revoke GitHub OAuth session + fresh explicit `PUT(true, expected_consent_version)`** (pre-revoke in-flight enable requests fail both `401` revocation and `409 consent_version_conflict` / `P0409`!).
   - **100% Local Preservation Guarantee:** Disconnecting or revoking GitHub OAuth **NEVER deletes, truncates, resets, or degrades** `~/.basalt/gamification/local-ledger.jsonl`, `~/.basalt/gamification/local-snapshot.json`, local XP, `A.L.G.O.R.I.T.H.M.S.` skills, tiers, badges, perks, or Personal Hall of Fame records on disk.

### 7.2 `CloudPrincipal` Contract, Non-Owner Neon Roles & Fail-Closed RLS (`R4`, `R12`)
Primary GitHub OAuth / OIDC login, device flow, web callback, scoped single-audience JWT minting (`aud == "basalt-gamification"`, isolated from `"basalt-cloud-dj"`), per-repo RBAC, and token revocation live strictly in the **separate optional GitHub OAuth issue (`#1883`, `Issue B`)**, aligned 1:1 with `docs/specs/cloud-defect-journal-neon.{en,ru}.md` §4 and `codex #16903/#16904`.

1. **Verified `CloudPrincipal` Boundary Contract (`Sources/BasaltCore/CloudAuth/CloudPrincipal.swift`):**
   - `principalID: String` — immutable GitHub numeric ID (`"gh:<uint64>"`) or pinned GitHub Actions OIDC identity (`"gh-oidc:<repository_id>:<job_workflow_ref_sha256>"`); NEVER a mutable GitHub username or unauthenticated `X-Handle` header.
   - `principalKind: CloudPrincipalKind` (`.githubUser` | `.githubOIDC`) — enforces human-only vs CI-bot actions cleanly (`githubOIDC` may trigger CI lab/benchmark callbacks ONLY; SPVP authorship claims, runtime receipts, and Hall of Fame opt-in/eligibility strictly require `.githubUser`).
   - `githubLogin: String` (display/audit only), `repoGrants: [RepoGrant]` keyed by immutable GitHub `(repositoryID: UInt64, ownerID: UInt64, role: CloudRole)` (NOT a single global role + mutable `Set<slug>`; `repo_slug` is display/routing metadata only and re-authorized on rename/transfer).
   - **GitHub Actions OIDC Claim Pinning:** Pin `repository_id`, `repository_owner_id`, `workflow_ref` + `job_workflow_ref` (full path + `@sha`, covering reusable workflows — never `workflow_sha` alone), `aud == "basalt-gamification"`, `event_name` (rejecting fork PRs / `pull_request_target` / untrusted events), protected `ref` or `environment`, bounded TTL (`exp - iat <= 900s`), `<= 30s` clock skew, and fail-closed on stale JWKS.
   - **Read + Write Revocation Seam:** `jti` / `auth_epoch` revocation is enforced on **BOTH `GET` reads AND `POST`/`PUT` writes** (plus local cache invalidation) via a narrow read-only revocation-check seam served by the separate GitHub OAuth issue (zero revocation store or raw GitHub OAuth `client_secret`/`gho_*`/`ghu_*`/refresh tokens inside Gamification).
   - Unit and integration tests inject a deterministic `StaticTestPrincipalVerifier` conforming to `CloudPrincipalVerifier`.
2. **Secondary Proof-Attribution Links (`huggingface`, `wandb`, `gitlab`, `orcid`, `openreview`):**
   - Initiated ONLY by an authenticated `.githubUser` `CloudPrincipal` solely to prove ownership of Hugging Face repos, W&B runs, ORCID profiles, or OpenReview submissions.
   - Callback extracts `(provider, external_uid, external_username)`, records `user_external_identities`, and immediately discards provider access tokens in memory — zero third-party OAuth tokens persisted in Neon.
3. **Five Non-Owner SQL-Created Least-Privilege Neon Roles (WITHOUT `neon_superuser`):**
   All runtime roles are created via SQL as **non-owner roles explicitly excluded from `neon_superuser`** (Neon console-created roles inherit `neon_superuser`/`BYPASSRLS`!), with `NOINHERIT`, `NOBYPASSRLS`, `NOSUPERUSER`, `REVOKE TRUNCATE, REFERENCES, TRIGGER`, `GRANT USAGE ON SCHEMA basalt_gamification TO basalt_gamify_app_rw, basalt_gamify_worker, basalt_gamify_app_ro, basalt_gamify_backup_ro`, `SET ROLE` forbidden, and zero raw SQL exposed to clients:
   - `basalt_gamify_migrator`: Direct endpoint ONLY; owns `basalt_gamification` schema, executes versioned migrations, and owns all constrained `SECURITY DEFINER` procedures (`SET search_path = pg_catalog, basalt_gamification, pg_temp`); never used directly by app requests.
   - `basalt_gamify_app_rw`: Pooled endpoint REST API role; **ZERO direct `INSERT/UPDATE/DELETE` on `xp_ledger_events`, `runtime_executions`, `user_perks`, `user_domain_rollups`, `user_profile_snapshots`, `hof_*`, `verification_jobs`, `audit_events`, or `schema_migrations`**! Mutates awards, revocations, job enqueues, denied audits, and Hall of Fame opt-in/opt-out **exclusively via constrained `GRANT EXECUTE` on `basalt_gamify_migrator`-owned `SECURITY DEFINER` procedures**.
   - `basalt_gamify_worker`: Pooled endpoint async verifier/projector role (`app.role = 'verifier_worker'`); runs `verification_jobs`, updates `url_proofs`/`scholarly_publications`, calls `lock_user_for_award` / `record_verified_ledger_award` / `record_reward_revocation` / `refresh_hof_projection` — **ZERO `DELETE`** on ledger/user/proof/pub tables.
   - `basalt_gamify_app_ro`: Pooled endpoint public/read-only role (`SELECT` ONLY on global catalogs + safe public views/projections `v_public_profiles`, `v_public_verified_proofs`, `v_public_verified_publications`, `hof_snapshot_meta`, `hof_global_rankings`, `hof_eligible_profiles`, `hof_user_skills`, `hof_user_perks` — **ZERO direct `SELECT` on raw private base tables `users`, `user_external_identities`, `runtime_challenges`, `runtime_executions`, `url_proofs`, `scholarly_publications`, `publication_authorship_claims`, `publication_replications`, `xp_ledger_events`, `user_profile_snapshots`, `hall_of_fame_preferences`**!).
   - `basalt_gamify_backup_ro`: Direct endpoint logical backup/audit role (`USAGE` on schema, `SELECT` on all tables & sequences) authorized via explicit `FOR SELECT TO basalt_gamify_backup_ro USING (true)` RLS policy on every `FORCE RLS` table, invoked with **`pg_dump --enable-row-security --format=custom --snapshot=<exported_id>`** alongside a same-snapshot `SECURITY DEFINER` per-table row-count manifest (`backup_table_row_counts()` — exact equality on row counts ONLY, since PostgreSQL sequences are non-transactional under MVCC!) + catalog check verifying unfiltered `USING (true)` policies (portable on Neon without `neon_superuser`/`BYPASSRLS`!).
4. **Explicit Per-Table RLS & Grant Matrix (`ENABLE` + `FORCE ROW LEVEL SECURITY` on all 17 private/operational tables; every `verifier_worker`/`webhook_ingest` clause strictly binds `CURRENT_USER = 'basalt_gamify_worker'` so `app_rw` CANNOT escalate via `SET LOCAL app.role` — `R12`):**

| Table / View | Exact `USING` / `WITH CHECK` RLS Policy (Compiled Against Real Columns; `TO basalt_gamify_migrator` + `TO basalt_gamify_backup_ro` on All 17 `FORCE RLS` Tables) | `app_rw` | `worker` | `app_ro` |
|---|---|---|---|---|
| `schema_migrations`, `attribute_definitions`, `gamification_epochs`, `known_model_manifests`, `perks_catalog` | Global system/catalog tables (no per-user RLS on `SELECT` so pre-auth startup SHA check & catalog reads succeed); writes `migrator` only. | `SELECT` | `SELECT` | `SELECT` |
| `users` | `FORCE RLS`: `id = NULLIF(current_setting('app.user_id', true), '')::uuid OR (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')`; `INSERT`: `principal_id = app.principal_id AND NOT is_suspended AND deleted_at IS NULL`. | `SELECT, INSERT` (own bootstrap only) | `SELECT` (locks via `lock_user_for_award`) | **DENIED** |
| `user_external_identities`, `hall_of_fame_preferences` | `FORCE RLS`: `user_id = NULLIF(current_setting('app.user_id', true), '')::uuid OR (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')`. | `SELECT, INSERT, UPDATE (revoked_at)` (`user_external_identities` only; `hall_of_fame_preferences` via `set_hall_of_fame_opt_in`) | `SELECT` | **DENIED** |
| `runtime_challenges` | `FORCE RLS`: `user_id = app.user_id OR (CURRENT_USER = 'basalt_gamify_worker' AND app.role = 'verifier_worker')`; `INSERT` checks `consumed_at IS NULL` AND active human `.githubUser` (`NOT is_suspended AND deleted_at IS NULL`). | `SELECT, INSERT` (consume via `consume_runtime_challenge`) | `SELECT` | **DENIED** |
| `runtime_executions`, `xp_ledger_events`, `user_domain_rollups`, `user_perks`, `user_profile_snapshots` | `FORCE RLS`: `user_id = app.user_id OR (CURRENT_USER = 'basalt_gamify_worker' AND app.role = 'verifier_worker')`; Class A triggers forbid all `UPDATE`/`DELETE` on `xp_ledger_events` & `runtime_executions`. | `SELECT` only (all writes via `SECURITY DEFINER` procs!) | `SELECT` (+ writes via `SECURITY DEFINER` procs!) | **DENIED** |
| `url_proofs` | `FORCE RLS`: `user_id = app.user_id OR (CURRENT_USER = 'basalt_gamify_worker' AND app.role = 'verifier_worker')`; `INSERT` checks `status = 'pending'`, `liveness_strikes = 0`, `pareto_percentile IS NULL`, AND active human `.githubUser`. | `SELECT, INSERT` (pending active human only) | `SELECT, UPDATE` | **DENIED** (uses `v_public_verified_proofs`) |
| `publication_work_groups` | `FORCE RLS`: `(CURRENT_USER = 'basalt_gamify_worker' AND app.role = 'verifier_worker') OR EXISTS (SELECT 1 FROM basalt_gamification.scholarly_publications sp WHERE sp.work_group_id = publication_work_groups.work_group_id AND sp.submitter_user_id = app.user_id)`. | `SELECT` (creation via `submit_scholarly_publication`) | `SELECT, INSERT, UPDATE` | **DENIED** |
| `scholarly_publications` | `FORCE RLS`: `submitter_user_id = app.user_id OR (CURRENT_USER = 'basalt_gamify_worker' AND app.role = 'verifier_worker')`. | `SELECT` (creation via `submit_scholarly_publication`) | `SELECT, INSERT, UPDATE` | **DENIED** (uses `v_public_verified_publications`) |
| `publication_authorship_claims` | `FORCE RLS`: `user_id = app.user_id OR (CURRENT_USER = 'basalt_gamify_worker' AND app.role = 'verifier_worker')`. | `SELECT` (verified insertion via worker) | `SELECT, INSERT, UPDATE` | **DENIED** |
| `publication_replications` | `FORCE RLS`: `replicator_user_id = app.user_id OR (CURRENT_USER = 'basalt_gamify_worker' AND app.role = 'verifier_worker')`. | `SELECT` | `SELECT, INSERT` | **DENIED** |
| `verification_jobs`, `webhook_deliveries`, `audit_events` | `FORCE RLS`: `CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) IN ('verifier_worker', 'webhook_ingest')`. | **DENIED** directly (`enqueue_verification_job`, `submit_scholarly_publication`, `append_denied_audit_event` only!) | `SELECT, INSERT, UPDATE` (`verification_jobs`), `INSERT` (`audit_events`, `webhook_deliveries`) | **DENIED** |
| `v_public_profiles`, `v_public_verified_proofs`, `v_public_verified_publications`, `hof_snapshot_meta`, `hof_eligible_profiles`, `hof_user_skills`, `hof_user_perks`, `hof_global_rankings` | Strictly opted-in / verified public derived projections (zero private columns; populated/deleted ONLY by `refresh_hof_projection`, `set_hall_of_fame_opt_in`, `withdraw_hall_of_fame_user`, and `refill_hof_rankings`). | `SELECT` only (opt-in/out strictly via `set_hall_of_fame_opt_in`!) | `SELECT` (+ writes strictly via `refresh_hof_projection` / `withdraw_hall_of_fame_user`!) | `SELECT` |

5. **Executable PostgreSQL 17 Reference DDL — Split Cleanly Into Standalone Issue 1 (`0002_core_rls_and_procs.sql`) & Additive Issue 2 (`0002_hof_rls_and_procs.sql`):**

#### Block 5A — Core Security, `FORCE RLS`, Triggers & Trusted Procedures (`migrations/gamification/0002_core_rls_and_procs.sql` — 100% Standalone Issue 1)

```sql
REVOKE ALL ON ALL TABLES IN SCHEMA basalt_gamification FROM PUBLIC;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA basalt_gamification FROM PUBLIC;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA basalt_gamification FROM PUBLIC;

GRANT USAGE ON SCHEMA basalt_gamification
   TO basalt_gamify_app_rw, basalt_gamify_worker, basalt_gamify_app_ro, basalt_gamify_backup_ro;

GRANT SELECT ON ALL TABLES IN SCHEMA basalt_gamification TO basalt_gamify_backup_ro;
GRANT SELECT ON ALL SEQUENCES IN SCHEMA basalt_gamification TO basalt_gamify_backup_ro;

GRANT SELECT ON
    basalt_gamification.schema_migrations,
    basalt_gamification.attribute_definitions,
    basalt_gamification.gamification_epochs,
    basalt_gamification.known_model_manifests,
    basalt_gamification.perks_catalog
  TO basalt_gamify_app_ro, basalt_gamify_app_rw, basalt_gamify_worker;

GRANT SELECT, INSERT ON
    basalt_gamification.users,
    basalt_gamification.runtime_challenges,
    basalt_gamification.url_proofs
  TO basalt_gamify_app_rw;
GRANT SELECT, INSERT, UPDATE (revoked_at) ON basalt_gamification.user_external_identities TO basalt_gamify_app_rw;
GRANT SELECT ON
    basalt_gamification.publication_work_groups,
    basalt_gamification.scholarly_publications,
    basalt_gamification.publication_authorship_claims,
    basalt_gamification.publication_replications,
    basalt_gamification.runtime_executions,
    basalt_gamification.xp_ledger_events,
    basalt_gamification.user_domain_rollups,
    basalt_gamification.user_perks,
    basalt_gamification.user_profile_snapshots
  TO basalt_gamify_app_rw;

GRANT SELECT ON
    basalt_gamification.users,
    basalt_gamification.user_external_identities,
    basalt_gamification.runtime_challenges,
    basalt_gamification.runtime_executions,
    basalt_gamification.xp_ledger_events,
    basalt_gamification.user_domain_rollups,
    basalt_gamification.user_perks,
    basalt_gamification.user_profile_snapshots
  TO basalt_gamify_worker;
GRANT SELECT, UPDATE ON basalt_gamification.url_proofs TO basalt_gamify_worker;
GRANT SELECT, INSERT, UPDATE ON
    basalt_gamification.publication_work_groups,
    basalt_gamification.scholarly_publications,
    basalt_gamification.publication_authorship_claims,
    basalt_gamification.verification_jobs
  TO basalt_gamify_worker;
GRANT SELECT, INSERT ON
    basalt_gamification.publication_replications,
    basalt_gamification.webhook_deliveries,
    basalt_gamification.audit_events
  TO basalt_gamify_worker;

-- Enable & Force Row-Level Security on All 16 Issue-1 Private / Operational Tables
DO $$
DECLARE tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'users', 'user_external_identities', 'runtime_challenges', 'runtime_executions',
        'url_proofs', 'publication_work_groups', 'scholarly_publications',
        'publication_authorship_claims', 'publication_replications', 'xp_ledger_events',
        'user_domain_rollups', 'user_perks', 'user_profile_snapshots',
        'verification_jobs', 'webhook_deliveries', 'audit_events'
    ] LOOP
        EXECUTE format('ALTER TABLE basalt_gamification.%I ENABLE ROW LEVEL SECURITY', tbl);
        EXECUTE format('ALTER TABLE basalt_gamification.%I FORCE ROW LEVEL SECURITY', tbl);
        EXECUTE format('CREATE POLICY p_%s_migrator ON basalt_gamification.%I FOR ALL TO basalt_gamify_migrator USING (true) WITH CHECK (true)', tbl, tbl);
        EXECUTE format('CREATE POLICY p_%s_backup_ro ON basalt_gamification.%I FOR SELECT TO basalt_gamify_backup_ro USING (true)', tbl, tbl);
    END LOOP;
END $$;

-- Compiled Fail-Closed RLS Policies (Strict CURRENT_USER Binding Prevents SET LOCAL Escalation!)
CREATE POLICY p_users_sel ON basalt_gamification.users FOR SELECT TO basalt_gamify_app_rw, basalt_gamify_worker USING (
    id = NULLIF(current_setting('app.user_id', true), '')::uuid
    OR (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
);
CREATE POLICY p_users_ins ON basalt_gamification.users FOR INSERT TO basalt_gamify_app_rw WITH CHECK (
    principal_id = NULLIF(current_setting('app.principal_id', true), '') AND is_suspended = FALSE AND deleted_at IS NULL
);

CREATE POLICY p_ext_id_sel ON basalt_gamification.user_external_identities FOR SELECT TO basalt_gamify_app_rw, basalt_gamify_worker USING (
    user_id = NULLIF(current_setting('app.user_id', true), '')::uuid
    OR (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
);
CREATE POLICY p_ext_id_ins ON basalt_gamification.user_external_identities FOR INSERT TO basalt_gamify_app_rw WITH CHECK (
    user_id = NULLIF(current_setting('app.user_id', true), '')::uuid AND revoked_at IS NULL
    AND EXISTS (SELECT 1 FROM basalt_gamification.users u WHERE u.id = user_id AND u.principal_kind = 'github_user' AND NOT u.is_suspended AND u.deleted_at IS NULL)
);
CREATE POLICY p_ext_id_upd ON basalt_gamification.user_external_identities FOR UPDATE TO basalt_gamify_app_rw
    USING (user_id = NULLIF(current_setting('app.user_id', true), '')::uuid AND revoked_at IS NULL)
    WITH CHECK (user_id = NULLIF(current_setting('app.user_id', true), '')::uuid AND revoked_at IS NOT NULL);

CREATE POLICY p_rc_sel ON basalt_gamification.runtime_challenges FOR SELECT TO basalt_gamify_app_rw, basalt_gamify_worker USING (
    user_id = NULLIF(current_setting('app.user_id', true), '')::uuid
    OR (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
);
CREATE POLICY p_rc_ins ON basalt_gamification.runtime_challenges FOR INSERT TO basalt_gamify_app_rw WITH CHECK (
    user_id = NULLIF(current_setting('app.user_id', true), '')::uuid AND consumed_at IS NULL
    AND EXISTS (SELECT 1 FROM basalt_gamification.users u WHERE u.id = user_id AND u.principal_kind = 'github_user' AND NOT u.is_suspended AND u.deleted_at IS NULL)
);

CREATE POLICY p_proofs_sel ON basalt_gamification.url_proofs FOR SELECT TO basalt_gamify_app_rw, basalt_gamify_worker USING (
    user_id = NULLIF(current_setting('app.user_id', true), '')::uuid
    OR (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
);
CREATE POLICY p_proofs_ins ON basalt_gamification.url_proofs FOR INSERT TO basalt_gamify_app_rw WITH CHECK (
    user_id = NULLIF(current_setting('app.user_id', true), '')::uuid
    AND status = 'pending' AND liveness_strikes = 0 AND pareto_percentile IS NULL
    AND EXISTS (SELECT 1 FROM basalt_gamification.users u WHERE u.id = user_id AND u.principal_kind = 'github_user' AND NOT u.is_suspended AND u.deleted_at IS NULL)
);
CREATE POLICY p_proofs_upd ON basalt_gamification.url_proofs FOR UPDATE TO basalt_gamify_worker
    USING (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
    WITH CHECK (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker');

CREATE POLICY p_pwg_sel ON basalt_gamification.publication_work_groups FOR SELECT TO basalt_gamify_app_rw, basalt_gamify_worker USING (
    (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
    OR EXISTS (
        SELECT 1 FROM basalt_gamification.scholarly_publications sp
         WHERE sp.work_group_id = publication_work_groups.work_group_id
           AND sp.submitter_user_id = NULLIF(current_setting('app.user_id', true), '')::uuid
    )
);
CREATE POLICY p_pwg_wr ON basalt_gamification.publication_work_groups FOR ALL TO basalt_gamify_worker
    USING (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
    WITH CHECK (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker');

CREATE POLICY p_sp_sel ON basalt_gamification.scholarly_publications FOR SELECT TO basalt_gamify_app_rw, basalt_gamify_worker USING (
    submitter_user_id = NULLIF(current_setting('app.user_id', true), '')::uuid
    OR (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
);
CREATE POLICY p_sp_wr ON basalt_gamification.scholarly_publications FOR ALL TO basalt_gamify_worker
    USING (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
    WITH CHECK (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker');

CREATE POLICY p_pac_sel ON basalt_gamification.publication_authorship_claims FOR SELECT TO basalt_gamify_app_rw, basalt_gamify_worker USING (
    user_id = NULLIF(current_setting('app.user_id', true), '')::uuid
    OR (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
);
CREATE POLICY p_pac_wr ON basalt_gamification.publication_authorship_claims FOR ALL TO basalt_gamify_worker
    USING (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
    WITH CHECK (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker');

CREATE POLICY p_prep_sel ON basalt_gamification.publication_replications FOR SELECT TO basalt_gamify_app_rw, basalt_gamify_worker USING (
    replicator_user_id = NULLIF(current_setting('app.user_id', true), '')::uuid
    OR (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
);
CREATE POLICY p_prep_ins ON basalt_gamification.publication_replications FOR INSERT TO basalt_gamify_worker WITH CHECK (
    CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker'
);

DO $$
DECLARE tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'runtime_executions', 'xp_ledger_events', 'user_domain_rollups',
        'user_perks', 'user_profile_snapshots'
    ] LOOP
        EXECUTE format(
            'CREATE POLICY p_%s_sel ON basalt_gamification.%I FOR SELECT TO basalt_gamify_app_rw, basalt_gamify_worker USING ('
            'user_id = NULLIF(current_setting(''app.user_id'', true), '''')::uuid '
            'OR (CURRENT_USER = ''basalt_gamify_worker'' AND current_setting(''app.role'', true) = ''verifier_worker''))',
            tbl, tbl
        );
    END LOOP;
    FOREACH tbl IN ARRAY ARRAY['verification_jobs', 'webhook_deliveries', 'audit_events'] LOOP
        EXECUTE format(
            'CREATE POLICY p_%s_ops ON basalt_gamification.%I FOR ALL TO basalt_gamify_worker '
            'USING (CURRENT_USER = ''basalt_gamify_worker'' AND current_setting(''app.role'', true) IN (''verifier_worker'',''webhook_ingest'')) '
            'WITH CHECK (CURRENT_USER = ''basalt_gamify_worker'' AND current_setting(''app.role'', true) IN (''verifier_worker'',''webhook_ingest''))',
            tbl, tbl
        );
    END LOOP;
END $$;

-- Class A Immutability, Class B Delete Guard, Reversal Check, Challenge Expiry & Author/Replicator Mutex Triggers
CREATE FUNCTION basalt_gamification.forbid_append_only_mutation() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'append_only_table_mutation_forbidden: %', TG_TABLE_NAME USING ERRCODE = '42501';
END $$;

CREATE FUNCTION basalt_gamification.forbid_lifecycle_delete() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'lifecycle_delete_forbidden: %', TG_TABLE_NAME USING ERRCODE = '42501';
END $$;

CREATE FUNCTION basalt_gamification.verify_xp_ledger_reversal() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE tgt basalt_gamification.xp_ledger_events%ROWTYPE;
BEGIN
    IF NEW.event_type <> 'reward_revoked' THEN RETURN NEW; END IF;
    SELECT * INTO tgt FROM basalt_gamification.xp_ledger_events WHERE id = NEW.revokes_event_id FOR UPDATE;
    IF NOT FOUND OR tgt.event_type = 'reward_revoked'
       OR NEW.user_id <> tgt.user_id OR NEW.attribute_code <> tgt.attribute_code
       OR NEW.branch_id <> tgt.branch_id OR NEW.epoch_id <> tgt.epoch_id
       OR NEW.xp_delta <> -tgt.xp_delta
       OR NEW.source_proof_id IS DISTINCT FROM tgt.source_proof_id
       OR NEW.source_publication_id IS DISTINCT FROM tgt.source_publication_id THEN
        RAISE EXCEPTION 'invalid_xp_ledger_reversal' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END $$;

CREATE FUNCTION basalt_gamification.guard_runtime_challenge_consume() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.consumed_at IS NOT NULL OR NEW.consumed_at IS NULL OR OLD.expires_at <= clock_timestamp()
       OR NEW.nonce <> OLD.nonce OR NEW.user_id <> OLD.user_id OR NEW.event_subtype <> OLD.event_subtype
       OR NEW.target_fingerprint <> OLD.target_fingerprint OR NEW.prompt_seed_hash <> OLD.prompt_seed_hash
       OR NEW.expected_digest IS DISTINCT FROM OLD.expected_digest
       OR NEW.issued_at <> OLD.issued_at OR NEW.expires_at <> OLD.expires_at THEN
        RAISE EXCEPTION 'invalid_runtime_challenge_transition' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END $$;

CREATE FUNCTION basalt_gamification.guard_pub_author_replicator_exclusivity() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    PERFORM 1 FROM basalt_gamification.publication_work_groups WHERE work_group_id = NEW.work_group_id FOR UPDATE;
    IF TG_TABLE_NAME = 'publication_authorship_claims' THEN
        IF EXISTS (SELECT 1 FROM basalt_gamification.publication_replications r
                    WHERE r.work_group_id = NEW.work_group_id AND r.replicator_user_id = NEW.user_id) THEN
            RAISE EXCEPTION 'author_cannot_replicate_own_work_group' USING ERRCODE = '23514';
        END IF;
    ELSIF TG_TABLE_NAME = 'publication_replications' THEN
        IF EXISTS (SELECT 1 FROM basalt_gamification.publication_authorship_claims c
                    WHERE c.work_group_id = NEW.work_group_id AND c.user_id = NEW.replicator_user_id) THEN
            RAISE EXCEPTION 'replicator_cannot_be_author_of_work_group' USING ERRCODE = '23514';
        END IF;
    END IF;
    RETURN NEW;
END $$;

CREATE TRIGGER trg_xp_ledger_immutable   BEFORE UPDATE OR DELETE ON basalt_gamification.xp_ledger_events   FOR EACH ROW EXECUTE FUNCTION basalt_gamification.forbid_append_only_mutation();
CREATE TRIGGER trg_rt_exec_immutable     BEFORE UPDATE OR DELETE ON basalt_gamification.runtime_executions FOR EACH ROW EXECUTE FUNCTION basalt_gamification.forbid_append_only_mutation();
CREATE TRIGGER trg_webhook_immutable     BEFORE UPDATE OR DELETE ON basalt_gamification.webhook_deliveries FOR EACH ROW EXECUTE FUNCTION basalt_gamification.forbid_append_only_mutation();
CREATE TRIGGER trg_audit_immutable       BEFORE UPDATE OR DELETE ON basalt_gamification.audit_events       FOR EACH ROW EXECUTE FUNCTION basalt_gamification.forbid_append_only_mutation();
CREATE TRIGGER trg_xp_ledger_rev_check   BEFORE INSERT           ON basalt_gamification.xp_ledger_events   FOR EACH ROW EXECUTE FUNCTION basalt_gamification.verify_xp_ledger_reversal();
CREATE TRIGGER trg_rc_consume_guard      BEFORE UPDATE           ON basalt_gamification.runtime_challenges FOR EACH ROW EXECUTE FUNCTION basalt_gamification.guard_runtime_challenge_consume();
CREATE TRIGGER trg_pac_excl              BEFORE INSERT           ON basalt_gamification.publication_authorship_claims FOR EACH ROW EXECUTE FUNCTION basalt_gamification.guard_pub_author_replicator_exclusivity();
CREATE TRIGGER trg_prep_excl             BEFORE INSERT           ON basalt_gamification.publication_replications      FOR EACH ROW EXECUTE FUNCTION basalt_gamification.guard_pub_author_replicator_exclusivity();
CREATE TRIGGER trg_rc_no_del             BEFORE DELETE ON basalt_gamification.runtime_challenges            FOR EACH ROW EXECUTE FUNCTION basalt_gamification.forbid_lifecycle_delete();
CREATE TRIGGER trg_proofs_no_del         BEFORE DELETE ON basalt_gamification.url_proofs                    FOR EACH ROW EXECUTE FUNCTION basalt_gamification.forbid_lifecycle_delete();
CREATE TRIGGER trg_sp_no_del             BEFORE DELETE ON basalt_gamification.scholarly_publications        FOR EACH ROW EXECUTE FUNCTION basalt_gamification.forbid_lifecycle_delete();
CREATE TRIGGER trg_pac_no_del            BEFORE DELETE ON basalt_gamification.publication_authorship_claims FOR EACH ROW EXECUTE FUNCTION basalt_gamification.forbid_lifecycle_delete();
CREATE TRIGGER trg_prep_no_del           BEFORE DELETE ON basalt_gamification.publication_replications      FOR EACH ROW EXECUTE FUNCTION basalt_gamification.forbid_lifecycle_delete();
CREATE TRIGGER trg_up_no_del             BEFORE DELETE ON basalt_gamification.user_perks                    FOR EACH ROW EXECUTE FUNCTION basalt_gamification.forbid_lifecycle_delete();

-- Issue-1 Constrained SECURITY DEFINER Procedures (basalt_gamify_migrator-owned, COALESCE/NULL-safe SESSION_USER + GUC checks)
CREATE FUNCTION basalt_gamification.lock_user_for_award(p_user_id UUID)
RETURNS TABLE(is_suspended BOOLEAN, deleted_at TIMESTAMPTZ, principal_kind VARCHAR(16))
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
BEGIN
    IF NOT COALESCE((
        (SESSION_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) IS NOT DISTINCT FROM 'verifier_worker')
        OR (SESSION_USER = 'basalt_gamify_app_rw' AND p_user_id IS NOT NULL AND NULLIF(current_setting('app.user_id', true), '') IS NOT NULL AND p_user_id = NULLIF(current_setting('app.user_id', true), '')::uuid)
        OR SESSION_USER = 'basalt_gamify_migrator'
    ), FALSE) THEN
        RAISE EXCEPTION 'forbidden_award_lock' USING ERRCODE = '42501';
    END IF;
    RETURN QUERY
    SELECT u.is_suspended, u.deleted_at, u.principal_kind
      FROM basalt_gamification.users u
     WHERE u.id = p_user_id
       FOR UPDATE;
END $$;

CREATE FUNCTION basalt_gamification.consume_runtime_challenge(
    p_nonce UUID, p_user_id UUID, p_subtype VARCHAR(48), p_fingerprint VARCHAR(160)
) RETURNS TIMESTAMPTZ LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
DECLARE v_ts TIMESTAMPTZ := clock_timestamp();
BEGIN
    IF NOT COALESCE((
        (SESSION_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) IS NOT DISTINCT FROM 'verifier_worker')
        OR (SESSION_USER = 'basalt_gamify_app_rw' AND p_user_id IS NOT NULL AND NULLIF(current_setting('app.user_id', true), '') IS NOT NULL AND p_user_id = NULLIF(current_setting('app.user_id', true), '')::uuid)
        OR SESSION_USER = 'basalt_gamify_migrator'
    ), FALSE) THEN RAISE EXCEPTION 'forbidden_challenge_consume' USING ERRCODE = '42501'; END IF;
    UPDATE basalt_gamification.runtime_challenges
       SET consumed_at = v_ts
     WHERE nonce = p_nonce AND user_id = p_user_id
       AND event_subtype = p_subtype AND target_fingerprint = p_fingerprint;
    IF NOT FOUND THEN RAISE EXCEPTION 'runtime_challenge_not_found' USING ERRCODE = '23514'; END IF;
    RETURN v_ts;
END $$;

CREATE FUNCTION basalt_gamification.record_verified_ledger_award(
    p_user_id UUID, p_action_kind VARCHAR(48), p_idempotency_key VARCHAR(160),
    p_attribute_code CHAR(1), p_branch_id VARCHAR(48), p_event_type VARCHAR(48),
    p_trust_level VARCHAR(24), p_base_xp INTEGER, p_rpe_multiplier NUMERIC(4,2),
    p_cadence_multiplier NUMERIC(4,2), p_xp_delta INTEGER, p_payload_sha256 CHAR(64),
    p_challenge_nonce UUID DEFAULT NULL, p_runtime_subtype VARCHAR(48) DEFAULT NULL,
    p_target_fingerprint VARCHAR(160) DEFAULT NULL, p_engine_version VARCHAR(32) DEFAULT NULL,
    p_arch_family VARCHAR(32) DEFAULT NULL, p_hw_bucket JSONB DEFAULT '{}'::jsonb,
    p_source_proof_id UUID DEFAULT NULL, p_source_publication_id UUID DEFAULT NULL,
    p_payload JSONB DEFAULT '{}'::jsonb
) RETURNS TABLE(ledger_seq BIGINT, event_id UUID, xp_delta INTEGER, was_replay BOOLEAN)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
DECLARE
    v_user basalt_gamification.users%ROWTYPE;
    v_existing RECORD;
    v_epoch VARCHAR(32);
    v_expected_digest CHAR(64);
    v_verified_delta INTEGER;
    v_self_delta INTEGER;
    v_seq BIGINT;
    v_id UUID;
BEGIN
    IF NOT COALESCE((
        (SESSION_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) IS NOT DISTINCT FROM 'verifier_worker')
        OR (SESSION_USER = 'basalt_gamify_app_rw' AND p_user_id IS NOT NULL AND NULLIF(current_setting('app.user_id', true), '') IS NOT NULL AND p_user_id = NULLIF(current_setting('app.user_id', true), '')::uuid AND p_event_type IS NOT DISTINCT FROM 'runtime_verified' AND p_trust_level IN ('self_reported', 'ci_verified') AND p_attribute_code IS NOT DISTINCT FROM 'A' AND p_branch_id IS NOT DISTINCT FROM 'runtime' AND p_base_xp BETWEEN 1 AND 20 AND p_xp_delta BETWEEN 1 AND 35)
        OR SESSION_USER = 'basalt_gamify_migrator'
    ), FALSE) THEN RAISE EXCEPTION 'forbidden_ledger_award' USING ERRCODE = '42501'; END IF;
    IF p_event_type IS NULL OR p_event_type = 'reward_revoked' THEN RAISE EXCEPTION 'use_record_reward_revocation' USING ERRCODE = '23514'; END IF;
    IF p_trust_level IS NULL OR p_trust_level NOT IN ('self_reported', 'url_verified', 'scholarly_verified', 'ci_verified') THEN
        RAISE EXCEPTION 'invalid_trust_level' USING ERRCODE = '23514';
    END IF;

    SELECT * INTO v_user FROM basalt_gamification.users WHERE id = p_user_id FOR UPDATE;
    IF NOT FOUND OR COALESCE(v_user.is_suspended, TRUE) OR v_user.deleted_at IS NOT NULL THEN
        RAISE EXCEPTION 'ineligible_user_for_award' USING ERRCODE = '42501';
    END IF;
    IF v_user.principal_kind = 'github_oidc' AND p_event_type NOT IN ('lab_verified', 'pr_merged', 'review_verified', 'bug_confirmed') THEN
        RAISE EXCEPTION 'oidc_event_forbidden' USING ERRCODE = '42501';
    END IF;

    -- Idempotency replay check FIRST (before rolling cap or challenge debit!)
    SELECT e.ledger_seq, e.id, e.xp_delta, e.payload_sha256 INTO v_existing
      FROM basalt_gamification.xp_ledger_events e
     WHERE e.user_id = p_user_id AND e.action_kind = p_action_kind AND e.idempotency_key = p_idempotency_key;
    IF FOUND THEN
        IF v_existing.payload_sha256 IS DISTINCT FROM p_payload_sha256 THEN
            RAISE EXCEPTION 'idempotency_payload_conflict' USING ERRCODE = '23505';
        END IF;
        RETURN QUERY SELECT v_existing.ledger_seq, v_existing.id, v_existing.xp_delta, TRUE;
        RETURN;
    END IF;

    SELECT e.epoch_id INTO v_epoch
      FROM basalt_gamification.gamification_epochs e
     WHERE e.is_active = TRUE AND clock_timestamp() >= e.starts_at AND clock_timestamp() < e.ends_at;
    IF NOT FOUND THEN RAISE EXCEPTION 'no_active_epoch' USING ERRCODE = '55000'; END IF;

    IF p_event_type = 'runtime_verified' THEN
        IF p_runtime_subtype IN ('oauth_identity_linked', 'cli_install_activated') THEN
            IF p_challenge_nonce IS NOT NULL OR p_trust_level <> 'self_reported' THEN
                RAISE EXCEPTION 'onboarding_runtime_must_be_self_reported' USING ERRCODE = '23514';
            END IF;
        ELSE
            IF COALESCE((SELECT sum(le.xp_delta) FROM basalt_gamification.xp_ledger_events le
                          WHERE le.user_id = p_user_id AND le.event_type = 'runtime_verified'
                            AND le.created_at >= clock_timestamp() - INTERVAL '24 hours'), 0) + p_xp_delta > 100
               OR COALESCE((SELECT sum(le.xp_delta) FROM basalt_gamification.xp_ledger_events le
                             WHERE le.user_id = p_user_id AND le.event_type = 'runtime_verified'
                               AND le.created_at >= clock_timestamp() - INTERVAL '7 days'), 0) + p_xp_delta > 300 THEN
                RAISE EXCEPTION 'runtime_window_cap_exceeded' USING ERRCODE = '23514';
            END IF;
            IF p_challenge_nonce IS NULL THEN
                RAISE EXCEPTION 'runtime_challenge_required' USING ERRCODE = '23514';
            END IF;
            UPDATE basalt_gamification.runtime_challenges
               SET consumed_at = clock_timestamp()
             WHERE nonce = p_challenge_nonce AND user_id = p_user_id
               AND event_subtype = p_runtime_subtype AND target_fingerprint = p_target_fingerprint
            RETURNING expected_digest INTO v_expected_digest;
            IF NOT FOUND THEN RAISE EXCEPTION 'runtime_challenge_not_found' USING ERRCODE = '23514'; END IF;
            IF v_expected_digest IS NULL AND p_trust_level <> 'self_reported' THEN
                RAISE EXCEPTION 'unpinned_challenge_must_be_self_reported' USING ERRCODE = '23514';
            END IF;
        END IF;
        INSERT INTO basalt_gamification.runtime_executions (
            user_id, epoch_id, event_subtype, target_fingerprint, engine_version, arch_family, challenge_nonce, hw_bucket
        ) VALUES (
            p_user_id, v_epoch, p_runtime_subtype, p_target_fingerprint, COALESCE(p_engine_version, '0.0.0'),
            p_arch_family, p_challenge_nonce, COALESCE(p_hw_bucket, '{}'::jsonb)
        );
    END IF;

    INSERT INTO basalt_gamification.xp_ledger_events (
        user_id, epoch_id, action_kind, idempotency_key, attribute_code, branch_id, event_type, trust_level,
        base_xp, rpe_multiplier, cadence_multiplier, xp_delta, payload_sha256,
        source_proof_id, source_publication_id, payload
    ) VALUES (
        p_user_id, v_epoch, p_action_kind, p_idempotency_key, p_attribute_code, p_branch_id, p_event_type, p_trust_level,
        p_base_xp, p_rpe_multiplier, p_cadence_multiplier, p_xp_delta, p_payload_sha256,
        p_source_proof_id, p_source_publication_id, COALESCE(p_payload, '{}'::jsonb)
    ) RETURNING xp_ledger_events.ledger_seq, xp_ledger_events.id INTO v_seq, v_id;

    v_verified_delta := CASE WHEN p_trust_level IN ('url_verified', 'scholarly_verified', 'ci_verified') THEN p_xp_delta ELSE 0 END;
    v_self_delta     := CASE WHEN p_trust_level = 'self_reported' THEN p_xp_delta ELSE 0 END;

    INSERT INTO basalt_gamification.user_domain_rollups (user_id, verified_non_self_events_count, updated_at)
    VALUES (p_user_id, CASE WHEN v_verified_delta > 0 THEN 1 ELSE 0 END, now())
    ON CONFLICT (user_id) DO UPDATE
       SET verified_non_self_events_count = user_domain_rollups.verified_non_self_events_count + CASE WHEN v_verified_delta > 0 THEN 1 ELSE 0 END,
           updated_at = now();

    INSERT INTO basalt_gamification.user_profile_snapshots (
        user_id, raw_ledger_xp_sum, current_epoch_id, raw_epoch_xp_sum, raw_self_reported_xp_sum, updated_at
    ) VALUES (
        p_user_id,
        v_verified_delta,
        CASE WHEN v_verified_delta > 0 THEN v_epoch ELSE NULL END,
        v_verified_delta,
        v_self_delta,
        now()
    ) ON CONFLICT (user_id) DO UPDATE
       SET raw_ledger_xp_sum        = user_profile_snapshots.raw_ledger_xp_sum + v_verified_delta,
           raw_epoch_xp_sum         = CASE
                                          WHEN v_verified_delta = 0 THEN user_profile_snapshots.raw_epoch_xp_sum
                                          WHEN user_profile_snapshots.current_epoch_id = v_epoch THEN user_profile_snapshots.raw_epoch_xp_sum + v_verified_delta
                                          ELSE v_verified_delta
                                      END,
           raw_self_reported_xp_sum = user_profile_snapshots.raw_self_reported_xp_sum + v_self_delta,
           current_epoch_id         = CASE
                                          WHEN v_verified_delta > 0 THEN v_epoch
                                          ELSE user_profile_snapshots.current_epoch_id
                                      END,
           updated_at               = now();

    RETURN QUERY SELECT v_seq, v_id, p_xp_delta, FALSE;
END $$;

CREATE FUNCTION basalt_gamification.record_reward_revocation(
    p_target_event_id UUID, p_idempotency_key VARCHAR(160), p_payload_sha256 CHAR(64), p_reason JSONB DEFAULT '{}'::jsonb
) RETURNS TABLE(ledger_seq BIGINT, event_id UUID, xp_delta INTEGER, was_replay BOOLEAN)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
DECLARE v_uid UUID; tgt basalt_gamification.xp_ledger_events%ROWTYPE; v_existing RECORD; v_seq BIGINT; v_id UUID;
BEGIN
    IF NOT COALESCE((
        (SESSION_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) IS NOT DISTINCT FROM 'verifier_worker')
        OR SESSION_USER = 'basalt_gamify_migrator'
    ), FALSE) THEN RAISE EXCEPTION 'forbidden_revocation' USING ERRCODE = '42501'; END IF;

    -- Canonical lock order: users FOR UPDATE -> xp_ledger_events FOR UPDATE
    SELECT e.user_id INTO v_uid FROM basalt_gamification.xp_ledger_events e WHERE e.id = p_target_event_id;
    IF NOT FOUND THEN RAISE EXCEPTION 'invalid_revocation_target' USING ERRCODE = '23514'; END IF;
    PERFORM 1 FROM basalt_gamification.users WHERE id = v_uid FOR UPDATE;
    SELECT * INTO tgt FROM basalt_gamification.xp_ledger_events WHERE id = p_target_event_id FOR UPDATE;
    IF NOT FOUND OR tgt.event_type = 'reward_revoked' THEN RAISE EXCEPTION 'invalid_revocation_target' USING ERRCODE = '23514'; END IF;

    SELECT e.ledger_seq, e.id, e.xp_delta, e.payload_sha256 INTO v_existing
      FROM basalt_gamification.xp_ledger_events e
     WHERE e.user_id = tgt.user_id AND e.action_kind = 'reward_revoked' AND e.idempotency_key = p_idempotency_key;
    IF FOUND THEN
        IF v_existing.payload_sha256 IS DISTINCT FROM p_payload_sha256 THEN RAISE EXCEPTION 'idempotency_payload_conflict' USING ERRCODE = '23505'; END IF;
        RETURN QUERY SELECT v_existing.ledger_seq, v_existing.id, v_existing.xp_delta, TRUE;
        RETURN;
    END IF;

    INSERT INTO basalt_gamification.xp_ledger_events (
        user_id, epoch_id, action_kind, idempotency_key, attribute_code, branch_id, event_type, trust_level,
        base_xp, rpe_multiplier, cadence_multiplier, xp_delta, payload_sha256,
        source_proof_id, source_publication_id, revokes_event_id, payload
    ) VALUES (
        tgt.user_id, tgt.epoch_id, 'reward_revoked', p_idempotency_key, tgt.attribute_code, tgt.branch_id,
        'reward_revoked', tgt.trust_level, 0, 1.00, 1.00, -tgt.xp_delta, p_payload_sha256,
        tgt.source_proof_id, tgt.source_publication_id, tgt.id, COALESCE(p_reason, '{}'::jsonb)
    ) RETURNING xp_ledger_events.ledger_seq, xp_ledger_events.id INTO v_seq, v_id;

    IF tgt.trust_level IN ('url_verified', 'scholarly_verified', 'ci_verified') THEN
        UPDATE basalt_gamification.user_domain_rollups
           SET verified_non_self_events_count = GREATEST(0, verified_non_self_events_count - 1),
               updated_at = now()
         WHERE user_id = tgt.user_id;
        UPDATE basalt_gamification.user_profile_snapshots
           SET raw_ledger_xp_sum = raw_ledger_xp_sum - tgt.xp_delta,
               raw_epoch_xp_sum  = CASE WHEN current_epoch_id = tgt.epoch_id THEN raw_epoch_xp_sum - tgt.xp_delta ELSE raw_epoch_xp_sum END,
               updated_at        = now()
         WHERE user_id = tgt.user_id;
    ELSE
        UPDATE basalt_gamification.user_profile_snapshots
           SET raw_self_reported_xp_sum = raw_self_reported_xp_sum - tgt.xp_delta,
               updated_at               = now()
         WHERE user_id = tgt.user_id;
    END IF;

    RETURN QUERY SELECT v_seq, v_id, -tgt.xp_delta, FALSE;
END $$;

CREATE FUNCTION basalt_gamification.sync_user_perk_state(
    p_user_id UUID, p_perk_id VARCHAR(48), p_active BOOLEAN, p_event_id UUID,
    p_expected_grant_event_id UUID DEFAULT NULL
) RETURNS TABLE(perk_mask_lo BIGINT, perk_mask_hi BIGINT)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
DECLARE
    v_ev basalt_gamification.xp_ledger_events%ROWTYPE;
    v_existing basalt_gamification.user_perks%ROWTYPE;
    v_has_existing BOOLEAN := FALSE;
    v_cur_seq BIGINT;
    v_lo BIGINT;
    v_hi BIGINT;
BEGIN
    IF NOT COALESCE((
        (SESSION_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) IS NOT DISTINCT FROM 'verifier_worker')
        OR SESSION_USER = 'basalt_gamify_migrator'
    ), FALSE) OR p_user_id IS NULL OR p_perk_id IS NULL OR p_active IS NULL OR p_event_id IS NULL THEN
        RAISE EXCEPTION 'forbidden_perk_sync' USING ERRCODE = '42501';
    END IF;
    PERFORM 1 FROM basalt_gamification.users WHERE id = p_user_id FOR UPDATE;
    SELECT * INTO v_existing FROM basalt_gamification.user_perks WHERE user_id = p_user_id AND perk_id = p_perk_id FOR UPDATE;
    v_has_existing := FOUND;

    IF p_active THEN
        SELECT * INTO v_ev FROM basalt_gamification.xp_ledger_events e
         WHERE e.id = p_event_id AND e.user_id = p_user_id
           AND e.event_type <> 'reward_revoked'
           AND e.trust_level IN ('url_verified', 'scholarly_verified', 'ci_verified');
        IF NOT FOUND THEN RAISE EXCEPTION 'self_reported_perk_forbidden' USING ERRCODE = '23514'; END IF;
        IF EXISTS (
            SELECT 1 FROM basalt_gamification.xp_ledger_events r WHERE r.revokes_event_id = p_event_id
        ) THEN RAISE EXCEPTION 'perk_grant_event_revoked' USING ERRCODE = '23514'; END IF;

        IF v_has_existing THEN
            IF v_existing.revoked_at IS NULL THEN
                IF v_existing.granted_by_event_id <> p_event_id THEN
                    SELECT e.ledger_seq INTO v_cur_seq FROM basalt_gamification.xp_ledger_events e WHERE e.id = v_existing.granted_by_event_id;
                    IF v_ev.ledger_seq < v_cur_seq THEN
                        RAISE EXCEPTION 'stale_perk_grant_event' USING ERRCODE = '23514';
                    END IF;
                    UPDATE basalt_gamification.user_perks
                       SET granted_by_event_id = p_event_id, granted_at = now()
                     WHERE user_id = p_user_id AND perk_id = p_perk_id;
                END IF;
            ELSE
                SELECT e.ledger_seq INTO v_cur_seq FROM basalt_gamification.xp_ledger_events e WHERE e.id = v_existing.revoked_by_event_id;
                IF v_ev.ledger_seq <= v_cur_seq THEN
                    RAISE EXCEPTION 'stale_perk_grant_event' USING ERRCODE = '23514';
                END IF;
                UPDATE basalt_gamification.user_perks
                   SET granted_by_event_id = p_event_id, granted_at = now(), revoked_by_event_id = NULL, revoked_at = NULL
                 WHERE user_id = p_user_id AND perk_id = p_perk_id;
            END IF;
        ELSE
            INSERT INTO basalt_gamification.user_perks (user_id, perk_id, granted_by_event_id, granted_at, revoked_by_event_id, revoked_at)
            VALUES (p_user_id, p_perk_id, p_event_id, now(), NULL, NULL);
        END IF;
    ELSE
        SELECT * INTO v_ev FROM basalt_gamification.xp_ledger_events e
         WHERE e.id = p_event_id AND e.user_id = p_user_id
           AND e.event_type = 'reward_revoked' AND e.revokes_event_id IS NOT NULL
           AND e.trust_level IN ('url_verified', 'scholarly_verified', 'ci_verified');
        IF NOT FOUND THEN RAISE EXCEPTION 'invalid_perk_revocation_event' USING ERRCODE = '23514'; END IF;

        IF v_has_existing THEN
            IF v_existing.revoked_at IS NOT NULL THEN
                IF v_existing.revoked_by_event_id <> p_event_id THEN
                    RAISE EXCEPTION 'stale_perk_revocation_event' USING ERRCODE = '23514';
                END IF;
            ELSE
                SELECT e.ledger_seq INTO v_cur_seq FROM basalt_gamification.xp_ledger_events e WHERE e.id = v_existing.granted_by_event_id;
                IF v_ev.ledger_seq <= v_cur_seq
                   OR (p_expected_grant_event_id IS NOT NULL AND v_existing.granted_by_event_id IS DISTINCT FROM p_expected_grant_event_id) THEN
                    RAISE EXCEPTION 'stale_perk_revocation_event' USING ERRCODE = '23514';
                END IF;
                UPDATE basalt_gamification.user_perks
                   SET revoked_by_event_id = p_event_id, revoked_at = now()
                 WHERE user_id = p_user_id AND perk_id = p_perk_id AND revoked_at IS NULL;
            END IF;
        END IF;
    END IF;
    SELECT COALESCE(bit_or(CASE WHEN pc.bit_index < 64 THEN (1::bigint << pc.bit_index) ELSE 0::bigint END), 0::bigint),
           COALESCE(bit_or(CASE WHEN pc.bit_index >= 64 THEN (1::bigint << (pc.bit_index - 64)) ELSE 0::bigint END), 0::bigint)
      INTO v_lo, v_hi
      FROM basalt_gamification.user_perks up
      JOIN basalt_gamification.perks_catalog pc ON pc.perk_id = up.perk_id
     WHERE up.user_id = p_user_id AND up.revoked_at IS NULL;
    UPDATE basalt_gamification.user_profile_snapshots
       SET perk_mask_lo = v_lo, perk_mask_hi = v_hi, updated_at = now()
     WHERE user_id = p_user_id;
    RETURN QUERY SELECT v_lo, v_hi;
END $$;

CREATE FUNCTION basalt_gamification.enqueue_verification_job(p_job_type VARCHAR(32), p_target_id UUID)
RETURNS BIGINT LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
DECLARE v_uid UUID := NULLIF(current_setting('app.user_id', true), '')::uuid; v_job_id BIGINT;
BEGIN
    IF SESSION_USER NOT IN ('basalt_gamify_app_rw', 'basalt_gamify_migrator')
       OR v_uid IS NULL OR p_job_type IS DISTINCT FROM 'inspect_url_proof' OR p_target_id IS NULL THEN
        RAISE EXCEPTION 'forbidden_job_enqueue' USING ERRCODE = '42501';
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM basalt_gamification.url_proofs p
          JOIN basalt_gamification.users u ON u.id = p.user_id
         WHERE p.id = p_target_id AND p.user_id = v_uid AND p.status = 'pending'
           AND u.principal_kind = 'github_user' AND NOT u.is_suspended AND u.deleted_at IS NULL
    ) THEN RAISE EXCEPTION 'pending_proof_not_owned' USING ERRCODE = '42501'; END IF;
    INSERT INTO basalt_gamification.verification_jobs (job_type, target_id, status)
    VALUES ('inspect_url_proof', p_target_id, 'queued')
    ON CONFLICT (job_type, target_id) WHERE status IN ('queued', 'processing') DO NOTHING
    RETURNING id INTO v_job_id;
    IF v_job_id IS NULL THEN
        SELECT id INTO v_job_id FROM basalt_gamification.verification_jobs
         WHERE job_type = 'inspect_url_proof' AND target_id = p_target_id AND status IN ('queued', 'processing');
    END IF;
    RETURN v_job_id;
END $$;

CREATE FUNCTION basalt_gamification.submit_scholarly_publication(
    p_title_sha256 CHAR(64), p_canonical_id VARCHAR(160), p_title TEXT, p_pub_grade VARCHAR(32), p_artifact_url TEXT
) RETURNS TABLE(pub_id UUID, work_group_id UUID, job_id BIGINT)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
DECLARE v_uid UUID := NULLIF(current_setting('app.user_id', true), '')::uuid; v_wg UUID; v_pub UUID; v_job BIGINT;
BEGIN
    IF SESSION_USER NOT IN ('basalt_gamify_app_rw', 'basalt_gamify_migrator') OR v_uid IS NULL OR NOT EXISTS (
        SELECT 1 FROM basalt_gamification.users WHERE id = v_uid AND principal_kind = 'github_user' AND NOT is_suspended AND deleted_at IS NULL
    ) THEN RAISE EXCEPTION 'forbidden_publication_submit' USING ERRCODE = '42501'; END IF;
    INSERT INTO basalt_gamification.publication_work_groups (canonical_title_sha256, canonical_artifact_url)
    VALUES (p_title_sha256, p_artifact_url) RETURNING publication_work_groups.work_group_id INTO v_wg;
    INSERT INTO basalt_gamification.scholarly_publications (work_group_id, submitter_user_id, canonical_identifier, title, pub_grade, artifact_url, status)
    VALUES (v_wg, v_uid, p_canonical_id, p_title, p_pub_grade, p_artifact_url, 'pending') RETURNING id INTO v_pub;
    INSERT INTO basalt_gamification.verification_jobs (job_type, target_id, status)
    VALUES ('verify_publication', v_pub, 'queued') RETURNING id INTO v_job;
    RETURN QUERY SELECT v_pub, v_wg, v_job;
END $$;

CREATE FUNCTION basalt_gamification.append_denied_audit_event(
    p_reason_code VARCHAR(32), p_route_key VARCHAR(64), p_actor_hash VARCHAR(64)
) RETURNS BIGINT LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
DECLARE v_seq BIGINT;
BEGIN
    IF SESSION_USER NOT IN ('basalt_gamify_app_rw', 'basalt_gamify_worker', 'basalt_gamify_migrator') THEN
        RAISE EXCEPTION 'forbidden_denied_audit' USING ERRCODE = '42501';
    END IF;
    IF p_reason_code IS NULL OR p_reason_code NOT IN ('invalid_token', 'revoked_token', 'forbidden_role', 'rate_limited', 'invalid_signature', 'ssrf_blocked', 'stale_cursor') THEN
        RAISE EXCEPTION 'invalid_denied_reason' USING ERRCODE = '22023';
    END IF;
    INSERT INTO basalt_gamification.audit_events (actor_id, action, target_type, target_id, outcome, metadata_json)
    VALUES (p_actor_hash, p_reason_code, 'route', p_route_key, 'denied', jsonb_build_object('reason', p_reason_code))
    RETURNING audit_seq INTO v_seq;
    RETURN v_seq;
END $$;

CREATE FUNCTION basalt_gamification.backup_table_row_counts()
RETURNS TABLE(table_name TEXT, row_count BIGINT)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
DECLARE r RECORD; v_cnt BIGINT;
BEGIN
    IF SESSION_USER NOT IN ('basalt_gamify_migrator', 'basalt_gamify_backup_ro') THEN
        RAISE EXCEPTION 'forbidden_backup_manifest' USING ERRCODE = '42501';
    END IF;
    FOR r IN
        SELECT c.relname FROM pg_catalog.pg_class c
          JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
         WHERE n.nspname = 'basalt_gamification' AND c.relkind = 'r'
         ORDER BY c.relname
    LOOP
        EXECUTE format('SELECT count(*) FROM basalt_gamification.%I', r.relname) INTO v_cnt;
        table_name := r.relname; row_count := v_cnt; RETURN NEXT;
    END LOOP;
END $$;

REVOKE ALL ON FUNCTION basalt_gamification.lock_user_for_award(UUID) FROM PUBLIC;
REVOKE ALL ON FUNCTION basalt_gamification.consume_runtime_challenge(UUID, UUID, VARCHAR, VARCHAR) FROM PUBLIC;
REVOKE ALL ON FUNCTION basalt_gamification.record_verified_ledger_award(UUID, VARCHAR, VARCHAR, CHAR, VARCHAR, VARCHAR, VARCHAR, INTEGER, NUMERIC, NUMERIC, INTEGER, CHAR, UUID, VARCHAR, VARCHAR, VARCHAR, VARCHAR, JSONB, UUID, UUID, JSONB) FROM PUBLIC;
REVOKE ALL ON FUNCTION basalt_gamification.record_reward_revocation(UUID, VARCHAR, CHAR, JSONB) FROM PUBLIC;
REVOKE ALL ON FUNCTION basalt_gamification.sync_user_perk_state(UUID, VARCHAR, BOOLEAN, UUID, UUID) FROM PUBLIC;
REVOKE ALL ON FUNCTION basalt_gamification.enqueue_verification_job(VARCHAR, UUID) FROM PUBLIC;
REVOKE ALL ON FUNCTION basalt_gamification.submit_scholarly_publication(CHAR, VARCHAR, TEXT, VARCHAR, TEXT) FROM PUBLIC;
REVOKE ALL ON FUNCTION basalt_gamification.append_denied_audit_event(VARCHAR, VARCHAR, VARCHAR) FROM PUBLIC;
REVOKE ALL ON FUNCTION basalt_gamification.backup_table_row_counts() FROM PUBLIC;

GRANT EXECUTE ON FUNCTION basalt_gamification.lock_user_for_award(UUID) TO basalt_gamify_app_rw, basalt_gamify_worker;
GRANT EXECUTE ON FUNCTION basalt_gamification.consume_runtime_challenge(UUID, UUID, VARCHAR, VARCHAR) TO basalt_gamify_app_rw, basalt_gamify_worker;
GRANT EXECUTE ON FUNCTION basalt_gamification.record_verified_ledger_award(UUID, VARCHAR, VARCHAR, CHAR, VARCHAR, VARCHAR, VARCHAR, INTEGER, NUMERIC, NUMERIC, INTEGER, CHAR, UUID, VARCHAR, VARCHAR, VARCHAR, VARCHAR, JSONB, UUID, UUID, JSONB) TO basalt_gamify_app_rw, basalt_gamify_worker;
GRANT EXECUTE ON FUNCTION basalt_gamification.record_reward_revocation(UUID, VARCHAR, CHAR, JSONB) TO basalt_gamify_worker;
GRANT EXECUTE ON FUNCTION basalt_gamification.sync_user_perk_state(UUID, VARCHAR, BOOLEAN, UUID, UUID) TO basalt_gamify_worker;
GRANT EXECUTE ON FUNCTION basalt_gamification.enqueue_verification_job(VARCHAR, UUID) TO basalt_gamify_app_rw;
GRANT EXECUTE ON FUNCTION basalt_gamification.submit_scholarly_publication(CHAR, VARCHAR, TEXT, VARCHAR, TEXT) TO basalt_gamify_app_rw;
GRANT EXECUTE ON FUNCTION basalt_gamification.append_denied_audit_event(VARCHAR, VARCHAR, VARCHAR) TO basalt_gamify_app_rw, basalt_gamify_worker;
GRANT EXECUTE ON FUNCTION basalt_gamification.backup_table_row_counts() TO basalt_gamify_backup_ro;
```

#### Block 5B — Hall of Fame Grants, `FORCE RLS`, Atomic Refill & Opt-In Procedures (`migrations/gamification_hof/0002_hof_rls_and_procs.sql` — Additive Issue 2)

```sql
REVOKE ALL ON
    basalt_gamification.hall_of_fame_preferences,
    basalt_gamification.hof_eligible_profiles,
    basalt_gamification.hof_user_skills,
    basalt_gamification.hof_user_perks,
    basalt_gamification.hof_snapshot_meta,
    basalt_gamification.hof_global_rankings,
    basalt_gamification.v_public_profiles,
    basalt_gamification.v_public_verified_proofs,
    basalt_gamification.v_public_verified_publications
  FROM PUBLIC;

GRANT SELECT ON ALL TABLES IN SCHEMA basalt_gamification TO basalt_gamify_backup_ro;
GRANT SELECT ON basalt_gamification.hall_of_fame_preferences TO basalt_gamify_app_rw, basalt_gamify_worker;
GRANT SELECT ON
    basalt_gamification.v_public_profiles,
    basalt_gamification.v_public_verified_proofs,
    basalt_gamification.v_public_verified_publications,
    basalt_gamification.hof_snapshot_meta,
    basalt_gamification.hof_eligible_profiles,
    basalt_gamification.hof_user_skills,
    basalt_gamification.hof_user_perks,
    basalt_gamification.hof_global_rankings
  TO basalt_gamify_app_ro, basalt_gamify_app_rw, basalt_gamify_worker;

ALTER TABLE basalt_gamification.hall_of_fame_preferences ENABLE ROW LEVEL SECURITY;
ALTER TABLE basalt_gamification.hall_of_fame_preferences FORCE ROW LEVEL SECURITY;
CREATE POLICY p_hof_pref_migrator  ON basalt_gamification.hall_of_fame_preferences FOR ALL    TO basalt_gamify_migrator  USING (true) WITH CHECK (true);
CREATE POLICY p_hof_pref_backup_ro ON basalt_gamification.hall_of_fame_preferences FOR SELECT TO basalt_gamify_backup_ro USING (true);
CREATE POLICY p_hof_pref_sel       ON basalt_gamification.hall_of_fame_preferences FOR SELECT TO basalt_gamify_app_rw, basalt_gamify_worker USING (
    user_id = NULLIF(current_setting('app.user_id', true), '')::uuid
    OR (CURRENT_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) = 'verifier_worker')
);

-- Atomic Top-1000 Refill & Closed-Epoch Compaction (PgBouncer-Safe: ZERO Temp Tables + Transaction-Scoped xact Lock)
CREATE FUNCTION basalt_gamification.refill_hof_rankings()
RETURNS VOID LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
DECLARE
    v_active_epoch VARCHAR(32);
    v_elig_total INTEGER;
    v_epoch_total INTEGER;
    v_attr_cnt INTEGER;
    v_rem_cnt INTEGER;
    v_arch basalt_gamification.hof_global_rankings[];
    r RECORD;
BEGIN
    PERFORM pg_catalog.pg_advisory_xact_lock(74208101, 1);
    SELECT epoch_id INTO v_active_epoch FROM basalt_gamification.gamification_epochs WHERE is_active = TRUE LIMIT 1;

    INSERT INTO basalt_gamification.hof_snapshot_meta (horizon, epoch_id, category, scope_key)
    VALUES ('lifetime', 'ALL', 'xp', 'all'), ('lifetime', 'ALL', 'skills', 'all'), ('lifetime', 'ALL', 'badges', 'all')
    ON CONFLICT DO NOTHING;
    IF v_active_epoch IS NOT NULL THEN
        INSERT INTO basalt_gamification.hof_snapshot_meta (horizon, epoch_id, category, scope_key)
        VALUES ('epoch', v_active_epoch, 'xp', 'all') ON CONFLICT DO NOTHING;
    END IF;
    INSERT INTO basalt_gamification.hof_snapshot_meta (horizon, epoch_id, category, scope_key)
    SELECT DISTINCT 'lifetime', 'ALL', 'skills', 'attr:' || attribute_code FROM basalt_gamification.hof_user_skills
    ON CONFLICT DO NOTHING;

    PERFORM 1 FROM basalt_gamification.hof_snapshot_meta
      ORDER BY horizon, epoch_id, category, scope_key FOR UPDATE;

    SELECT count(*) INTO v_elig_total FROM basalt_gamification.hof_eligible_profiles;

    -- 1. Refill Lifetime XP / Skills(all) / Badges
    DELETE FROM basalt_gamification.hof_global_rankings
     WHERE horizon = 'lifetime' AND epoch_id = 'ALL' AND scope_key = 'all' AND category IN ('xp', 'skills', 'badges');
    INSERT INTO basalt_gamification.hof_global_rankings
        (horizon, epoch_id, category, scope_key, rank, user_id, handle, score_primary, score_secondary, score_tertiary, perk_mask_lo, perk_mask_hi, computed_at)
    SELECT 'lifetime', 'ALL', 'xp', 'all', rn::smallint, user_id, handle, lifetime_xp, total_badges_count, skills_sum, perk_mask_lo, perk_mask_hi, now()
      FROM (SELECT *, ROW_NUMBER() OVER (ORDER BY lifetime_xp DESC, total_badges_count DESC, skills_sum DESC, user_id ASC) AS rn
              FROM basalt_gamification.hof_eligible_profiles) s WHERE rn <= 1000;
    INSERT INTO basalt_gamification.hof_global_rankings
        (horizon, epoch_id, category, scope_key, rank, user_id, handle, score_primary, score_secondary, score_tertiary, perk_mask_lo, perk_mask_hi, computed_at)
    SELECT 'lifetime', 'ALL', 'skills', 'all', rn::smallint, user_id, handle, skills_sum, max_skill_level, lifetime_xp, perk_mask_lo, perk_mask_hi, now()
      FROM (SELECT *, ROW_NUMBER() OVER (ORDER BY skills_sum DESC, max_skill_level DESC, lifetime_xp DESC, user_id ASC) AS rn
              FROM basalt_gamification.hof_eligible_profiles) s WHERE rn <= 1000;
    INSERT INTO basalt_gamification.hof_global_rankings
        (horizon, epoch_id, category, scope_key, rank, user_id, handle, score_primary, score_secondary, score_tertiary, perk_mask_lo, perk_mask_hi, computed_at)
    SELECT 'lifetime', 'ALL', 'badges', 'all', rn::smallint, user_id, handle, prestige_badges_score, total_badges_count, lifetime_xp, perk_mask_lo, perk_mask_hi, now()
      FROM (SELECT *, ROW_NUMBER() OVER (ORDER BY prestige_badges_score DESC, total_badges_count DESC, lifetime_xp DESC, user_id ASC) AS rn
              FROM basalt_gamification.hof_eligible_profiles) s WHERE rn <= 1000;
    UPDATE basalt_gamification.hof_snapshot_meta
       SET total_eligible = v_elig_total, snapshot_version = snapshot_version + 1, computed_at = now()
     WHERE horizon = 'lifetime' AND epoch_id = 'ALL' AND scope_key = 'all' AND category IN ('xp', 'skills', 'badges');

    -- 2. Refill Per-Attribute Lifetime Skills (attr:A..S)
    FOR r IN SELECT scope_key, substring(scope_key from 6) AS attr FROM basalt_gamification.hof_snapshot_meta
              WHERE horizon = 'lifetime' AND epoch_id = 'ALL' AND category = 'skills' AND scope_key LIKE 'attr:%' LOOP
        DELETE FROM basalt_gamification.hof_global_rankings
         WHERE horizon = 'lifetime' AND epoch_id = 'ALL' AND category = 'skills' AND scope_key = r.scope_key;
        INSERT INTO basalt_gamification.hof_global_rankings
            (horizon, epoch_id, category, scope_key, rank, user_id, handle, score_primary, score_secondary, score_tertiary, perk_mask_lo, perk_mask_hi, computed_at)
        SELECT 'lifetime', 'ALL', 'skills', r.scope_key, rn::smallint, s.user_id, s.handle, s.skill_level, s.domain_xp, s.lifetime_xp, s.perk_mask_lo, s.perk_mask_hi, now()
          FROM (SELECT us.user_id, p.handle, us.skill_level, us.domain_xp, us.lifetime_xp, us.perk_mask_lo, us.perk_mask_hi,
                       ROW_NUMBER() OVER (ORDER BY us.skill_level DESC, us.domain_xp DESC, us.lifetime_xp DESC, us.user_id ASC) AS rn
                  FROM basalt_gamification.hof_user_skills us
                  JOIN basalt_gamification.hof_eligible_profiles p ON p.user_id = us.user_id
                 WHERE us.attribute_code = r.attr) s WHERE rn <= 1000;
        SELECT count(*) INTO v_attr_cnt FROM basalt_gamification.hof_user_skills WHERE attribute_code = r.attr;
        UPDATE basalt_gamification.hof_snapshot_meta
           SET total_eligible = v_attr_cnt, snapshot_version = snapshot_version + 1, computed_at = now()
         WHERE horizon = 'lifetime' AND epoch_id = 'ALL' AND category = 'skills' AND scope_key = r.scope_key;
    END LOOP;

    -- 3. Refill Active Epoch XP
    IF v_active_epoch IS NOT NULL THEN
        DELETE FROM basalt_gamification.hof_global_rankings
         WHERE horizon = 'epoch' AND epoch_id = v_active_epoch AND category = 'xp' AND scope_key = 'all';
        INSERT INTO basalt_gamification.hof_global_rankings
            (horizon, epoch_id, category, scope_key, rank, user_id, handle, score_primary, score_secondary, score_tertiary, perk_mask_lo, perk_mask_hi, computed_at)
        SELECT 'epoch', v_active_epoch, 'xp', 'all', rn::smallint, user_id, handle, epoch_xp, total_badges_count, skills_sum, perk_mask_lo, perk_mask_hi, now()
          FROM (SELECT *, ROW_NUMBER() OVER (ORDER BY epoch_xp DESC, total_badges_count DESC, skills_sum DESC, user_id ASC) AS rn
                  FROM basalt_gamification.hof_eligible_profiles
                 WHERE current_epoch_id = v_active_epoch AND epoch_xp > 0) s WHERE rn <= 1000;
        SELECT count(*) INTO v_epoch_total
          FROM basalt_gamification.hof_eligible_profiles
         WHERE current_epoch_id = v_active_epoch AND epoch_xp > 0;
        UPDATE basalt_gamification.hof_snapshot_meta
           SET total_eligible = v_epoch_total, snapshot_version = snapshot_version + 1, computed_at = now()
         WHERE horizon = 'epoch' AND epoch_id = v_active_epoch AND category = 'xp' AND scope_key = 'all';
    END IF;

    -- 4. Compact Closed Historical Epoch Archives (Zero Temp Tables, Local <=1000 Record Array + unnest WITH ORDINALITY)
    FOR r IN SELECT epoch_id, category, scope_key FROM basalt_gamification.hof_snapshot_meta
              WHERE horizon = 'epoch' AND epoch_id IS DISTINCT FROM v_active_epoch LOOP
        SELECT COALESCE(array_agg(g ORDER BY g.rank ASC), ARRAY[]::basalt_gamification.hof_global_rankings[])
          INTO v_arch
          FROM basalt_gamification.hof_global_rankings g
         WHERE g.horizon = 'epoch' AND g.epoch_id = r.epoch_id AND g.category = r.category AND g.scope_key = r.scope_key;
        v_rem_cnt := COALESCE(array_length(v_arch, 1), 0);
        DELETE FROM basalt_gamification.hof_global_rankings
         WHERE horizon = 'epoch' AND epoch_id = r.epoch_id AND category = r.category AND scope_key = r.scope_key;
        IF v_rem_cnt > 0 THEN
            INSERT INTO basalt_gamification.hof_global_rankings
                (horizon, epoch_id, category, scope_key, rank, user_id, handle, score_primary, score_secondary, score_tertiary, perk_mask_lo, perk_mask_hi, computed_at)
            SELECT 'epoch', r.epoch_id, r.category, r.scope_key, u.ord::smallint, u.user_id, u.handle,
                   u.score_primary, u.score_secondary, u.score_tertiary, u.perk_mask_lo, u.perk_mask_hi, now()
              FROM unnest(v_arch) WITH ORDINALITY AS u(
                  horizon, epoch_id, category, scope_key, rank, user_id, handle,
                  score_primary, score_secondary, score_tertiary, perk_mask_lo, perk_mask_hi, computed_at, ord
              );
        END IF;
        UPDATE basalt_gamification.hof_snapshot_meta
           SET total_eligible = v_rem_cnt, snapshot_version = snapshot_version + 1, computed_at = now()
         WHERE horizon = 'epoch' AND epoch_id = r.epoch_id AND category = r.category AND scope_key = r.scope_key;
    END LOOP;
END $$;

CREATE FUNCTION basalt_gamification.refresh_hof_projection(p_user_id UUID, p_min_verified_xp BIGINT DEFAULT 100)
RETURNS BOOLEAN LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
DECLARE
    v_user basalt_gamification.users%ROWTYPE;
    v_pref basalt_gamification.hall_of_fame_preferences%ROWTYPE;
    v_snap basalt_gamification.user_profile_snapshots%ROWTYPE;
    v_roll basalt_gamification.user_domain_rollups%ROWTYPE;
    v_perk_ids TEXT[];
BEGIN
    IF NOT COALESCE((
        (SESSION_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) IS NOT DISTINCT FROM 'verifier_worker')
        OR SESSION_USER = 'basalt_gamify_migrator'
    ), FALSE) OR p_user_id IS NULL THEN RAISE EXCEPTION 'forbidden_hof_refresh' USING ERRCODE = '42501'; END IF;
    IF p_min_verified_xp IS NULL OR p_min_verified_xp < 100 THEN
        RAISE EXCEPTION 'invalid_min_verified_xp' USING ERRCODE = '22023';
    END IF;

    -- Serialize ALL mutating HoF entrypoints BEFORE touching users/prefs/profiles/rankings (zero 40P01 deadlocks!)
    PERFORM pg_catalog.pg_advisory_xact_lock(74208101, 1);
    SELECT * INTO v_user FROM basalt_gamification.users WHERE id = p_user_id FOR UPDATE;
    IF NOT FOUND THEN RETURN FALSE; END IF;
    SELECT * INTO v_pref FROM basalt_gamification.hall_of_fame_preferences WHERE user_id = p_user_id FOR UPDATE;
    SELECT * INTO v_snap FROM basalt_gamification.user_profile_snapshots WHERE user_id = p_user_id;
    SELECT * INTO v_roll FROM basalt_gamification.user_domain_rollups WHERE user_id = p_user_id;

    IF v_pref.user_id IS NULL OR NOT COALESCE(v_pref.public_opt_in, FALSE)
       OR v_user.principal_kind <> 'github_user' OR COALESCE(v_user.is_suspended, TRUE) OR v_user.deleted_at IS NOT NULL
       OR v_snap.user_id IS NULL OR v_snap.current_epoch_id IS NULL
       OR v_roll.user_id IS NULL OR COALESCE(v_roll.verified_non_self_events_count, 0) < 1
       OR v_snap.total_verified_xp < p_min_verified_xp THEN
        DELETE FROM basalt_gamification.hof_eligible_profiles WHERE user_id = p_user_id;
        PERFORM basalt_gamification.refill_hof_rankings();
        RETURN FALSE;
    END IF;

    SELECT COALESCE(array_agg(perk_id ORDER BY perk_id), '{}'::text[]) INTO v_perk_ids
      FROM basalt_gamification.user_perks WHERE user_id = p_user_id AND revoked_at IS NULL;

    INSERT INTO basalt_gamification.hof_eligible_profiles (
        user_id, consent_version, handle, current_epoch_id, lifetime_xp, epoch_xp,
        skills_sum, max_skill_level, prestige_badges_score, total_badges_count,
        current_mvp_tier, current_subnode, perk_mask_lo, perk_mask_hi,
        skills_json, top_badges_json, active_perk_ids, updated_at
    ) VALUES (
        p_user_id, v_pref.consent_version, v_user.handle, v_snap.current_epoch_id,
        v_snap.total_verified_xp, v_snap.current_epoch_xp, v_snap.skills_sum, v_snap.max_skill_level,
        v_snap.prestige_badges_score, v_snap.total_badges_count, v_snap.current_mvp_tier, v_snap.current_subnode,
        v_snap.perk_mask_lo, v_snap.perk_mask_hi, v_snap.attributes_json, v_snap.unlocked_badges, v_perk_ids, now()
    ) ON CONFLICT (user_id) DO UPDATE
       SET consent_version = EXCLUDED.consent_version, handle = EXCLUDED.handle, current_epoch_id = EXCLUDED.current_epoch_id,
           lifetime_xp = EXCLUDED.lifetime_xp, epoch_xp = EXCLUDED.epoch_xp, skills_sum = EXCLUDED.skills_sum,
           max_skill_level = EXCLUDED.max_skill_level, prestige_badges_score = EXCLUDED.prestige_badges_score,
           total_badges_count = EXCLUDED.total_badges_count, current_mvp_tier = EXCLUDED.current_mvp_tier,
           current_subnode = EXCLUDED.current_subnode, perk_mask_lo = EXCLUDED.perk_mask_lo,
           perk_mask_hi = EXCLUDED.perk_mask_hi, skills_json = EXCLUDED.skills_json,
           top_badges_json = EXCLUDED.top_badges_json, active_perk_ids = EXCLUDED.active_perk_ids, updated_at = now();

    DELETE FROM basalt_gamification.hof_user_skills WHERE user_id = p_user_id;
    INSERT INTO basalt_gamification.hof_user_skills (attribute_code, user_id, skill_level, domain_xp, lifetime_xp, perk_mask_lo, perk_mask_hi)
    SELECT ad.attribute_code, p_user_id,
           COALESCE((v_snap.attributes_json ->> ad.attribute_code)::smallint, 0),
           COALESCE((v_snap.domain_xp_json ->> ad.attribute_code)::bigint, 0),
           v_snap.total_verified_xp, v_snap.perk_mask_lo, v_snap.perk_mask_hi
      FROM basalt_gamification.attribute_definitions ad;

    DELETE FROM basalt_gamification.hof_user_perks WHERE user_id = p_user_id;
    INSERT INTO basalt_gamification.hof_user_perks (
        perk_id, user_id, current_epoch_id, lifetime_xp, epoch_xp, skills_sum, max_skill_level,
        prestige_badges_score, total_badges_count, perk_mask_lo, perk_mask_hi
    )
    SELECT up.perk_id, p_user_id, v_snap.current_epoch_id, v_snap.total_verified_xp, v_snap.current_epoch_xp,
           v_snap.skills_sum, v_snap.max_skill_level, v_snap.prestige_badges_score, v_snap.total_badges_count,
           v_snap.perk_mask_lo, v_snap.perk_mask_hi
      FROM basalt_gamification.user_perks up
     WHERE up.user_id = p_user_id AND up.revoked_at IS NULL;

    PERFORM basalt_gamification.refill_hof_rankings();
    RETURN TRUE;
END $$;

CREATE FUNCTION basalt_gamification.set_hall_of_fame_opt_in(
    p_opt_in BOOLEAN, p_expected_consent_version BIGINT DEFAULT NULL
)
RETURNS TABLE(public_opt_in BOOLEAN, consent_version BIGINT)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
DECLARE
    v_uid UUID := NULLIF(current_setting('app.user_id', true), '')::uuid;
    v_user basalt_gamification.users%ROWTYPE;
    v_cur_ver BIGINT;
    v_ver BIGINT;
BEGIN
    IF p_opt_in IS NULL THEN RAISE EXCEPTION 'invalid_opt_in_flag' USING ERRCODE = '22023'; END IF;
    IF p_opt_in AND p_expected_consent_version IS NULL THEN
        RAISE EXCEPTION 'expected_consent_version_required' USING ERRCODE = '22023';
    END IF;
    IF SESSION_USER NOT IN ('basalt_gamify_app_rw', 'basalt_gamify_migrator') OR v_uid IS NULL THEN
        RAISE EXCEPTION 'unauthenticated_opt_in' USING ERRCODE = '42501';
    END IF;
    -- Acquire HoF xact lock BEFORE users/prefs/profiles/rankings so concurrent withdrawals NEVER deadlock (40P01)!
    PERFORM pg_catalog.pg_advisory_xact_lock(74208101, 1);
    SELECT * INTO v_user FROM basalt_gamification.users WHERE id = v_uid FOR UPDATE;
    IF NOT FOUND THEN RAISE EXCEPTION 'user_not_found' USING ERRCODE = '42501'; END IF;
    -- Active human eligibility enforced strictly on opt-in (TRUE); opt-out (FALSE) ALWAYS succeeds (incl. suspended/erased)!
    IF p_opt_in AND (v_user.principal_kind <> 'github_user' OR COALESCE(v_user.is_suspended, TRUE) OR v_user.deleted_at IS NOT NULL) THEN
        RAISE EXCEPTION 'ineligible_for_hall_of_fame' USING ERRCODE = '42501';
    END IF;
    SELECT hp.consent_version INTO v_cur_ver
      FROM basalt_gamification.hall_of_fame_preferences hp
     WHERE hp.user_id = v_uid
       FOR UPDATE;
    IF NOT FOUND THEN v_cur_ver := 0; END IF;
    IF p_opt_in AND v_cur_ver IS DISTINCT FROM p_expected_consent_version THEN
        RAISE EXCEPTION 'consent_version_conflict' USING ERRCODE = 'P0409';
    END IF;
    INSERT INTO basalt_gamification.hall_of_fame_preferences (user_id, public_opt_in, consent_version, opted_in_at, withdrawn_at, updated_at)
    VALUES (v_uid, p_opt_in, 1, CASE WHEN p_opt_in THEN now() ELSE NULL END, CASE WHEN NOT p_opt_in THEN now() ELSE NULL END, now())
    ON CONFLICT (user_id) DO UPDATE
       SET public_opt_in   = EXCLUDED.public_opt_in,
           consent_version = hall_of_fame_preferences.consent_version + 1,
           opted_in_at     = CASE WHEN EXCLUDED.public_opt_in THEN now() ELSE hall_of_fame_preferences.opted_in_at END,
           withdrawn_at    = CASE WHEN NOT EXCLUDED.public_opt_in THEN now() ELSE hall_of_fame_preferences.withdrawn_at END,
           updated_at      = now()
    RETURNING hall_of_fame_preferences.consent_version INTO v_ver;
    IF NOT p_opt_in THEN
        DELETE FROM basalt_gamification.hof_eligible_profiles WHERE user_id = v_uid;
        PERFORM basalt_gamification.refill_hof_rankings();
    END IF;
    RETURN QUERY SELECT p_opt_in, v_ver;
END $$;

CREATE FUNCTION basalt_gamification.withdraw_hall_of_fame_user(p_user_id UUID)
RETURNS BIGINT LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, basalt_gamification, pg_temp AS $$
DECLARE v_ver BIGINT;
BEGIN
    IF NOT COALESCE((
        (SESSION_USER = 'basalt_gamify_worker' AND current_setting('app.role', true) IS NOT DISTINCT FROM 'verifier_worker')
        OR SESSION_USER = 'basalt_gamify_migrator'
    ), FALSE) OR p_user_id IS NULL THEN RAISE EXCEPTION 'forbidden_hof_withdraw' USING ERRCODE = '42501'; END IF;
    PERFORM pg_catalog.pg_advisory_xact_lock(74208101, 1);
    PERFORM 1 FROM basalt_gamification.users WHERE id = p_user_id FOR UPDATE;
    INSERT INTO basalt_gamification.hall_of_fame_preferences (user_id, public_opt_in, consent_version, withdrawn_at, updated_at)
    VALUES (p_user_id, FALSE, 1, now(), now())
    ON CONFLICT (user_id) DO UPDATE
       SET public_opt_in = FALSE, consent_version = hall_of_fame_preferences.consent_version + 1,
           withdrawn_at = now(), updated_at = now()
    RETURNING hall_of_fame_preferences.consent_version INTO v_ver;
    DELETE FROM basalt_gamification.hof_eligible_profiles WHERE user_id = p_user_id;
    PERFORM basalt_gamification.refill_hof_rankings();
    RETURN v_ver;
END $$;

REVOKE ALL ON FUNCTION basalt_gamification.refill_hof_rankings() FROM PUBLIC;
REVOKE ALL ON FUNCTION basalt_gamification.refresh_hof_projection(UUID, BIGINT) FROM PUBLIC;
REVOKE ALL ON FUNCTION basalt_gamification.set_hall_of_fame_opt_in(BOOLEAN, BIGINT) FROM PUBLIC;
REVOKE ALL ON FUNCTION basalt_gamification.withdraw_hall_of_fame_user(UUID) FROM PUBLIC;

GRANT EXECUTE ON FUNCTION basalt_gamification.refresh_hof_projection(UUID, BIGINT) TO basalt_gamify_worker;
GRANT EXECUTE ON FUNCTION basalt_gamification.set_hall_of_fame_opt_in(BOOLEAN, BIGINT) TO basalt_gamify_app_rw;
GRANT EXECUTE ON FUNCTION basalt_gamification.withdraw_hall_of_fame_user(UUID) TO basalt_gamify_worker;
```

---

## 8. Decoupled JSON Rule Engine DSL (v4.0.0) & Formal JSON Schema (`R1`, `R2`, `R5`, `DJ-15`)

JSON DSL `v4.0.0` evaluates in `O(1)` over `ctx.*` (`user_domain_rollups`), incoming `event.*`, and `thresholds.*`, eliminating physical SQL table coupling while supporting deterministic `breakthrough_rules` and `Mastery Subsumption` metadata.

### 8.1 Static Compiler Security & DoS Bounds (`DJ-15`, `DJ-26`)
Before activating any `badges.json`, `perks.json`, or `thresholds.json` manifest, `RuleDSLEngineCore.compile(_:)` enforces fail-closed limits:
- Parsed via `OrderedJSON` rejecting duplicate object keys at EVERY nesting level (`DJ-15` — zero `Dictionary(uniqueKeysWithValues:)` traps).
- Maximum manifest size `<= 512 KiB`; `breakthrough_rules.count <= 64`; `badges.count <= 256`; `perks.count <= 128`; unique `id` across all rules, badges, and perks.
- Recursive AST bounds: `Predicate` nesting depth `<= 8`, total AST nodes per badge `<= 64`, `all`/`any`/`args`/`lit`-array length `<= 64`.
- `ref` path compiler validates every reference against a closed compile-time allowlist of `ctx.*`, `event.*`, and `thresholds.*` typed paths (`item.*` is reserved in schema regex for future collection predicates and rejected at v4.0.0 compile time so dangling refs fail fast).
- `ext` object (optional extension metadata) is bounded strictly to `<= 16` top-level keys, scalar JSON values only (`string | number | boolean`, no nested objects/arrays), and `<= 4,096` serialized bytes (`DJ-15`).
- All numeric literals and threshold values must be finite (`!isNaN && !isInfinite`); comparison operators distinguish JSON booleans from integer `0`/`1` (`DJ-15`).

### 8.2 Formal JSON Schema (`rules.schema.json`, Draft 2020-12)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://schema.engine-gamification.dev/v4/rules.schema.json",
  "title": "White-Label Neuro-Gamification & Scholarly Rule DSL (v4.0.0)",
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version", "attribute_word", "tiers_count", "subnodes_per_tier", "badges"],
  "properties": {
    "schema_version": { "type": "string", "const": "4.0.0" },
    "attribute_word": { "type": "string", "default": "ALGORITHMS", "minLength": 10, "maxLength": 10 },
    "tiers_count": { "type": "integer", "const": 12 },
    "subnodes_per_tier": { "type": "integer", "const": 3 },
    "breakthrough_rules": {
      "type": "array",
      "maxItems": 64,
      "items": { "$ref": "#/$defs/BreakthroughRule" }
    },
    "badges": {
      "type": "array",
      "maxItems": 256,
      "items": { "$ref": "#/$defs/Badge" }
    }
  },
  "$defs": {
    "BreakthroughRule": {
      "type": "object",
      "required": ["id", "track_id", "metric_ref", "direction", "target_ref", "scale_ref", "max_bonus"],
      "additionalProperties": false,
      "properties": {
        "id": { "type": "string", "pattern": "^[a-z0-9_]{2,64}$" },
        "track_id": { "type": "string", "pattern": "^[a-z0-9_]{2,48}$" },
        "metric_ref": { "type": "string", "pattern": "^(event|ctx)\\.[a-zA-Z0-9_.]{1,96}$" },
        "direction": { "type": "string", "enum": ["higher_is_better", "lower_is_better"] },
        "target_ref": { "type": "string", "pattern": "^thresholds\\.[a-zA-Z0-9_.]{1,96}$" },
        "scale_ref": { "type": "string", "pattern": "^thresholds\\.[a-zA-Z0-9_.]{1,96}$" },
        "max_bonus": { "type": "number", "minimum": 0.10, "maximum": 0.50 }
      }
    },
    "Badge": {
      "type": "object",
      "required": ["id", "title", "attribute", "branch", "archetype", "min_tier", "rarity", "enabled_in_mvp", "requires_provenance", "criteria"],
      "additionalProperties": false,
      "properties": {
        "id": { "type": "string", "pattern": "^badge_[a-z0-9_]{2,58}$" },
        "title": { "type": "string", "minLength": 2, "maxLength": 96 },
        "attribute": { "type": "string", "enum": ["A", "L", "G", "O", "R", "I", "T", "H", "M", "S"] },
        "branch": { "type": "string", "pattern": "^[a-z0-9_]{2,48}$" },
        "archetype": { "type": "string", "enum": ["achiever", "explorer", "scientist", "mentor"] },
        "min_tier": { "type": "integer", "minimum": 1, "maximum": 12 },
        "subsumes_tiers_up_to": { "type": "integer", "minimum": 0, "maximum": 3, "default": 0 },
        "rarity": { "type": "string", "enum": ["bronze", "silver", "gold", "obsidian", "relic"] },
        "enabled_in_mvp": { "type": "boolean" },
        "requires_provenance": { "type": "boolean" },
        "criteria": { "$ref": "#/$defs/Predicate" },
        "ext": {
          "type": "object",
          "maxProperties": 16,
          "additionalProperties": { "type": ["string", "number", "boolean"] }
        }
      }
    },
    "Predicate": {
      "oneOf": [
        {
          "type": "object",
          "required": ["all"],
          "additionalProperties": false,
          "properties": { "all": { "type": "array", "minItems": 1, "maxItems": 64, "items": { "$ref": "#/$defs/Predicate" } } }
        },
        {
          "type": "object",
          "required": ["any"],
          "additionalProperties": false,
          "properties": { "any": { "type": "array", "minItems": 1, "maxItems": 64, "items": { "$ref": "#/$defs/Predicate" } } }
        },
        {
          "type": "object",
          "required": ["not"],
          "additionalProperties": false,
          "properties": { "not": { "$ref": "#/$defs/Predicate" } }
        },
        {
          "type": "object",
          "required": ["left", "op", "right"],
          "additionalProperties": false,
          "properties": {
            "left": { "$ref": "#/$defs/Expr" },
            "op": { "type": "string", "enum": ["==", "!=", ">", ">=", "<", "<=", "in", "contains"] },
            "right": { "$ref": "#/$defs/Expr" }
          }
        }
      ]
    },
    "Expr": {
      "oneOf": [
        {
          "type": "object",
          "required": ["lit"],
          "additionalProperties": false,
          "properties": {
            "lit": {
              "oneOf": [
                { "type": "number" },
                { "type": "string", "maxLength": 256 },
                { "type": "boolean" },
                { "type": "array", "maxItems": 64, "items": { "type": ["string", "number"] } }
              ]
            }
          }
        },
        {
          "type": "object",
          "required": ["ref"],
          "additionalProperties": false,
          "properties": {
            "ref": {
              "type": "string",
              "pattern": "^(ctx|event|thresholds|item)\\.[a-zA-Z0-9_.]{1,96}$"
            }
          }
        },
        {
          "type": "object",
          "required": ["fn", "args"],
          "additionalProperties": false,
          "properties": {
            "fn": { "type": "string", "enum": ["max", "min", "sum", "coalesce", "count_distinct"] },
            "args": { "type": "array", "minItems": 1, "maxItems": 16, "items": { "$ref": "#/$defs/Expr" } }
          }
        }
      ]
    }
  }
}
```

### 8.3 Reference Manifest Excerpt (`badges.json`)

```json
{
  "schema_version": "4.0.0",
  "attribute_word": "ALGORITHMS",
  "tiers_count": 12,
  "subnodes_per_tier": 3,
  "breakthrough_rules": [
    {
      "id": "rpe_quant_4bit_pareto",
      "track_id": "quantization",
      "metric_ref": "event.metrics.ppl_delta",
      "direction": "lower_is_better",
      "target_ref": "thresholds.QUANT_4BIT_STANDARD.ppl_delta",
      "scale_ref": "thresholds.QUANT_4BIT_HONOURS.ppl_delta",
      "max_bonus": 0.50
    }
  ],
  "badges": [
    {
      "id": "badge_open_scientist",
      "title": "Open Scientist",
      "attribute": "S",
      "branch": "researcher",
      "archetype": "scientist",
      "min_tier": 10,
      "subsumes_tiers_up_to": 3,
      "rarity": "obsidian",
      "enabled_in_mvp": true,
      "requires_provenance": true,
      "criteria": {
        "all": [
          { "left": { "ref": "event.type" }, "op": "==", "right": { "lit": "publication_verified" } },
          { "left": { "ref": "event.trust_level" }, "op": "==", "right": { "lit": "scholarly_verified" } },
          { "left": { "ref": "event.publication.pub_grade" }, "op": "==", "right": { "lit": "peer_reviewed_main" } },
          { "left": { "ref": "event.publication.artifact_verified" }, "op": "==", "right": { "lit": true } }
        ]
      }
    },
    {
      "id": "badge_entropy_alchemist",
      "title": "Entropy Alchemist",
      "attribute": "L",
      "branch": "quantization",
      "archetype": "achiever",
      "min_tier": 10,
      "subsumes_tiers_up_to": 3,
      "rarity": "obsidian",
      "enabled_in_mvp": true,
      "requires_provenance": true,
      "criteria": {
        "all": [
          { "left": { "ref": "event.type" }, "op": "in", "right": { "lit": ["url_proof_verified", "lab_verified"] } },
          { "left": { "ref": "event.metrics.bits" }, "op": "<=", "right": { "lit": 4 } },
          { "left": { "ref": "event.metrics.ppl_delta" }, "op": "<=", "right": { "ref": "thresholds.QUANT_4BIT_HONOURS.ppl_delta" } },
          { "left": { "ref": "event.metrics.tps_ratio_vs_fp16" }, "op": ">=", "right": { "lit": 0.85 } }
        ]
      }
    },
    {
      "id": "badge_cited_builder",
      "title": "Replicated Pioneer",
      "attribute": "S",
      "branch": "researcher",
      "archetype": "mentor",
      "min_tier": 9,
      "subsumes_tiers_up_to": 3,
      "rarity": "gold",
      "enabled_in_mvp": true,
      "requires_provenance": true,
      "criteria": {
        "left": { "ref": "ctx.max_independent_replications_on_own_pub" },
        "op": ">=",
        "right": { "lit": 2 }
      }
    }
  ]
}
```

---

## 9. Swift 6.4 Architecture (`#300`), `Package.swift` Delta, Local-First Ledger, Optional Outbox & Privacy (`R5`, `R6`, `R12`, `R13`)

### 9.1 Basalt SPM Boundary Map & Exact `Package.swift` Delta (`swift-64-architecture`, `#300`, `SR-2`, `R13`)
Today `BasaltServer` does NOT depend on `BasaltCloud` and `Package.swift` does NOT yet declare `postgres-nio`. We keep unidirectional dependencies strictly intact (`Domain <- Application <- Adapters`):
- **`BasaltCore`** defines all pure `Sendable` value cores (including `LocalGamificationLedgerCore` for local JSONL encoding/dedup/sharing state) AND narrow storage/auth port protocols (`LocalGamificationStorePort`, `GamificationStorePort`, `HallOfFameStorePort`, `CloudPrincipalVerifier`) with **zero third-party dependencies and zero disk/network I/O**.
- **`BasaltCloud`** adds `.package(url: "https://github.com/vapor/postgres-nio.git", from: "1.25.0")` (configured with unnamed/bound PgBouncer transaction queries over TLS 1.3) and implements `LocalGamificationLedgerActor` (zero-auth local disk actor!), `NeonGamificationClient`, `NeonHallOfFameClient`, `GamificationSyncActor`, and `SSRFVerifierWorkerActor`.
- **`BasaltServer`** depends ONLY on `BasaltCore` protocols (`LocalGamificationStorePort`, `GamificationStorePort`, `HallOfFameStorePort`, `CloudPrincipalVerifier`) — **zero new coupling to `BasaltCloud`!** Concrete adapters are wired at the composition root (`BasaltCLI` / `BasaltBin`, wiring `LocalGamificationLedgerActor` unconditionally for zero-auth local operation and optional Neon adapters only when cloud sharing/server mode is enabled), while server tests inject deterministic in-memory `Sendable` stubs.

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Local Host (macOS / Linux) — Zero-Auth Local-First (0 GitHub OAuth needed!)│
│  ~/.basalt/gamification/local-ledger.jsonl   (0o600 append-only local XP)  │
│  ~/.basalt/gamification/local-snapshot.json  (0o600 Personal HoF & HUD)    │
│  ~/.basalt/gamification/outbox.json          (optional cloud share queue)  │
│  Sources/BasaltCore/Gamification/ (Pure Sendable Value Core, ZERO await)   │
│   ├─ GamificationConfig        (white-label JSON + BasaltEnvironmentKey)   │
│   ├─ ALGORITHMSMatrixCore      (kappa_k attribute math + 18-branch map)    │
│   ├─ BreakthroughRPECore       (directional RPE + half-to-even rounding)   │
│   ├─ WeeklyCadenceCore         (UTC ISO-week 52/53 decay + multiplier)     │
│   ├─ TierProgressionCore       (12 Tiers, 36 Sub-Nodes, Mastery Subsumpt.) │
│   ├─ RuleDSLEngineCore         (OrderedJSON bounded AST compiler + O(1))   │
│   ├─ UUPPFingerprintCore       (canonical URL + metadata-invariant SHA256) │
│   ├─ GamificationRedactionCore (fail-closed PII/secret/path scrubber)      │
│   ├─ NextBestActionsCore       (strict weak order top-3 Zeigarnik ranker)  │
│   ├─ LocalGamificationLedgerCore (local JSONL, dedup_key, SharingState)    │
│   ├─ GamificationOutboxReducer (pure reducer, sessionEpoch & cursor state) │
│   └─ HallOfFameCore [Issue 2]  (Top 10/100/1000, mergePersonalView, 128b)  │
│        │ (ports: LocalGamificationStorePort, GamificationStorePort, HoF)   │
│        ▼                                                                   │
│  Sources/BasaltCloud/Gamification/ (Thin Actor Shell — ONE owner/state)    │
│   ├─ LocalGamificationLedgerActor (zero-auth local JSONL + atomic snap)    │
│   ├─ GamificationSyncActor     (optional 1.5s cloud share drain + shield)  │
│   ├─ NeonGamificationClient    (postgres-nio TLS 1.3 + SET LOCAL RLS bind) │
│   ├─ NeonHallOfFameClient [I2] (bounded Top 10/100/1000 + bitmask queries) │
│   └─ SSRFVerifierWorkerActor   (SKIP LOCKED pool, pinned-IP TLS, SPVP)     │
│        │                                                                   │
│  Sources/BasaltServer/         Sources/BasaltCLI/       Sources/BasaltApp/ │
│   ├─ REST/GamificationCtrl     ├─ DoctorCommand (new)   ├─ GamificationVM  │
│   ├─ REST/HallOfFameCtrl [I2]  ├─ StatusCommand (new)   ├─ HallOfFameVM[I2]│
│   ├─ WebAdmin/GamifyAdminCtrl  ├─ GamificationCommand   │  (@MainActor     │
│   └─ MCP/GamificationMCPTools  └─ HallOfFameCmd [I2]    │   @Observable,   │
│                                                         │   REST-only!)    │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ OPTIONAL TLS 1.3 + CloudPrincipal JWT
                                    │ (GitHub OAuth #1883 — Record Sharing!)
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Neon Serverless Postgres (`basalt_gamification` schema, PgBouncer + RLS)   │
└────────────────────────────────────────────────────────────────────────────┘
```

### 9.2 Swift 6.4 Engineering, Local-First Ledger, Optional Outbox & Privacy Rules (`#300`, `DJ-6`, `DJ-16`, `DJ-26`, `DJ-27`, `DJ-28`, `R13`)
- **Zero Banned Concurrency Primitives:** Zero `DispatchQueue`, `NSLock`, `NSCondition`, `os_unfair_lock`, `Task.detached`, `@unchecked Sendable`, `nonisolated(unsafe)`, or legacy `ObservableObject`/`@Published`.
- **Size & Style Budgets:** Every new Swift type body `<= 200` LOC, extension `<= 150` LOC, function `<= 60` LOC / CCN `<= 15` / `<= 6` params, file `<= 600` LOC, zero Swift comments (`check_no_new_comments.swift`), typed throws `throws(GamificationError)` in value core, `Span`/`InlineArray` for fixed-width fingerprint buffers where beneficial, zero `try! NSRegularExpression` (`DJ-26`).
- **Zero-Auth Local Personal Ledger (`~/.basalt/gamification/local-ledger.jsonl` & `local-snapshot.json`):**
  - Persists all local personal progress (`A.L.G.O.R.I.T.H.M.S.` skills, local XP, 12 Tiers / 36 Sub-Nodes, local badges, perks, and **Personal Hall of Fame / Personal Records**) with **zero GitHub OAuth and zero network calls**, assigning deterministic offline `epoch_id` from UTC calendar quarter `YYYY-Q[1-4]` (`Q1=Jan–Mar`..`Q4=Oct–Dec`, matching `gamification_epochs`) and enforcing the same local per-epoch/lifetime deduplication and `100 XP/24h` / `300 XP/7d` runtime caps on local UTC clock so local progress matches cloud semantics cleanly.
  - Every record carries `record_origin = "local_unattested"` and a deterministic `local_dedup_key` (§7.1); `local-ledger.jsonl` enforces `<= 64 KiB/line` and `local-snapshot.json` `<= 16 MiB`, deterministically rebuildable from `local-ledger.jsonl` via `LocalGamificationLedgerCore` + `HallOfFameCore`.
  - Default storage lives under user home `~/.basalt/gamification/` (created `0o700` if missing; NEVER `chmod`ing pre-existing parent dirs per `DJ-27`); Issue 1 also adds `.basalt/gamification/` to `.gitignore` and fails closed via `git check-ignore` whenever a repo-local path is configured for tests (`R12`).
  - **Pre-Append Tail Recovery & File-Integrity Protocol Under `ledger.lock` (`R14`/`R15` / `codex #17283` M3, `#17316` M2, `@gamify-verifier #206`, `DJ-16`, `DJ-27`):** Uses parent-walk `O_NOFOLLOW | O_DIRECTORY` (verifying `st_uid == geteuid()` and `(st_mode & 0o022) == 0`) to obtain `dirFD`, and opens `ledger.lock`, `local-ledger.jsonl`, AND `local-quarantine.jsonl` strictly via **`openat(dirFD, ..., O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)`** (`0o600`, plus `O_CREAT` when absent) verifying `fstat` (`S_ISREG(st_mode)`, `st_uid == geteuid()`, `(st_mode & 0o077) == 0`, AND **`st_nlink == 1`** — fail closed on symlink/hard-link/FIFO/permission tamper on ALL three files!), serialized via bounded-retry `flock(LOCK_EX | LOCK_NB)` on `ledger.lock`. Before **EVERY** append under `ledger.lock`: (1) open/verify `local-ledger.jsonl` via `openat(dirFD, ...)` + `fstat`; (2) if `st_size > 0` and the trailing byte is NOT `\n` (`0x0A`, interrupted crash tail with zero intervening reader!), open/verify `local-quarantine.jsonl` via `openat(dirFD, ...)` + `fstat`, durably copy the partial trailing byte range + `fsync(quarantineFD)` AND **`fsync(dirFD)` on first creation of `local-quarantine.jsonl`** BEFORE modifying the source ledger (on **ANY** failed open, `fstat`, copy, `fsync(quarantineFD)`, or `fsync(dirFD)`, **abort immediately leaving `local-ledger.jsonl` 100% intact / untruncated!**), then execute **`ftruncate(fd, truncate_offset)` + `fsync(fd)`** where `truncate_offset` is explicitly **the byte offset immediately after the last `\n` (`0x0A`) (`last_lf_index + 1`, retaining the trailing `\n` delimiter of the last complete record), or `0` if the file contains no `\n`**, BEFORE writing any new record; (3) execute local `local_dedup_key` uniqueness & rolling `100/24h` / `300/7d` / `60/epoch` cap checks under the same `ledger.lock` (quarantining any corrupted interior row safely without dropping valid lines); (4) write one `\n`-terminated canonical UTF-8 JSON line (`<= 64 KiB`) in a loop handling `EINTR` and short/partial writes, followed by `fsync(fd)` (plus `fsync(dirFD)` on first file creation) — rolling back via `ftruncate(fd, pre_append_offset)` + `fsync(fd)` and **NOT advancing `local-snapshot.json`** on any write/`fsync` failure; (5) publish `local-snapshot.json` via SHA-256 sibling staging (`0o600`) + `fsync` + `renameat` + `fsync(dirFD)` before releasing `ledger.lock`. Reads also verify `fstat(S_IFREG)` + post-last-read `(st_dev, st_ino, st_size, st_mtime)`.
- **Optional Cloud Record-Sharing Outbox (`~/.basalt/gamification/outbox.json`):**
  - Strictly opt-in and activated **ONLY** when the user optionally connects GitHub OAuth (`#1883`) AND enables cloud sharing (`--enable-xp` / `basalt gamification share enable`). Local runs NEVER block beyond the `1.5s` telemetry timeout if Neon/API is unreachable — server-attested sharing payloads queue locally (`pending -> inflight(attempt) -> acked | quarantined`) scoped by `(principalID, sessionEpoch)` using the exact same `0o600` atomic staging & lock protocol.
  - Teardown & cursor persistence execute inside `withTaskCancellationShield` (`DJ-6`); resources release via `consuming close()`, never `deinit`.
- **Account / Session Switch, Disconnect & Privacy Invariants (`DJ-26`, `DJ-28`, `DJ-29`, `R13`):**
  - Re-validate `(principalID, sessionEpoch)` after every `await`; switching GitHub accounts or disconnecting cancels in-flight cloud syncs, wipes **BOTH** cached cloud Personal overlays (keyed by `principalID`, preventing Account A's `cloud_verified` overlay from ghosting into Account B's Personal Hall of Fame!) **AND** cached cloud Global views + `outbox.json`, resets cloud submission forms in `BasaltMac` & Web `/admin`, discards late cloud responses, and **100% preserves `~/.basalt/gamification/local-ledger.jsonl` and `local-snapshot.json` untouched on disk**.
  - Honor `X-Cache-Store: off` / `--offline` across every local cache tier (`DJ-19`, `DJ-28`).
  - `GamificationRedactionCore` fails closed (`DJ-26`) if regex/validation setup fails, rejecting payloads containing PEM keys, tokens (`gh*`, `hf_*`, `sk-*`), DSNs, absolute paths, or raw emails.
  - **GDPR Erasure vs Append-Only Ledger (`R6`, `R12`):** Account deletion sets `users.deleted_at = now()`, replaces `users.handle` with deterministic `"deleted_<sha256_prefix>"`, clears `user_external_identities.external_username` to `"[erased]"` with `revoked_at = now()`, calls `set_hall_of_fame_opt_in(false)` (deleting `hof_eligible_profiles`, cascading `hof_user_perks`/`hof_user_skills`/`hof_global_rankings`, atomically refilling Top-1000 ranks, and bumping `snapshot_version`), records an `audit_events` tombstone (`outcome = 'erased'`), and preserves anonymous `xp_ledger_events` rows without violating Class A immutability.

---

## 10. Frozen OpenAPI 3.1 REST, CLI, MCP, SwiftUI `BasaltMac` & Web `/admin` Surfaces (`R7`, `R12`, `DJ-4`, `DJ-19`, `DJ-23`, `swiftui-pro`)

### 10.1 Frozen OpenAPI 3.1 REST Route Table — Core (Issue 1) & Hall of Fame (Issue 2)
All routes register in `/api/v1/openapi.json`, enforce `Origin` validation via `RequestGuardMiddleware.parseOrigin` (rejecting mismatched origins AND `Origin: null`, `DJ-19`) on privileged/local admin routes, reject nested duplicate JSON keys (`OrderedJSON` `DJ-15`), return explicit HTTP `500` on encoder failure (never `(try? encoder.encode) ?? Data()`), and configure `.nonConformingFloatEncodingStrategy = .convertToString` (`DJ-16`). Exact route limits are registered BEFORE prefix limits (`DJ-14`) and synced in `JSONNestingLimitMiddleware.bodyLimit(for:)`. Revoked `jti` / `auth_epoch` fails closed with `401` on **BOTH `GET` and `POST`/`PUT`** (`R4`), and all authenticated / local-personal / opt-out-sensitive responses set `Cache-Control: no-store`. **Fail-Closed Loopback Locality Guard for Local-Daemon Routes (`/local/*` — `R14` / `codex #17283` M4):** All three `/local/*` routes require **THREE cumulative fail-closed checks**: (1) `BASALT_GAMIFICATION_CLOUD_SERVER == false && BASALT_GAMIFICATION_NEON_POOLED_DSN == nil` AND a loopback listener (returning `404` whenever `NEON_POOLED_DSN` is set OR `CLOUD_SERVER=true`, `DJ-14`/`DJ-26`); (2) **actual TCP peer socket address `remoteAddress` ∈ `{127.0.0.1, ::1}`** (NEVER trusting `X-Forwarded-For` / `Forwarded` headers — ANY non-loopback peer receives **`404 Not Found` EVEN IF authenticated with a valid remote admin API key!**); and (3) on valid loopback peers, "Zero GitHub OAuth" means zero `#1883` OAuth token while STILL enforcing local `APIKeyAuthenticator` Bearer auth whenever `--api-key` / `strictNonHealthAuth` is enabled (`DJ-21`), registering `POST /api/v1/gamification/local/disconnect` in **`APIKeyAuthenticator.adminExactPaths`**, and rejecting mismatched origins + `Origin: null` (`DJ-19`).

| Issue | Method & Route | Auth Requirement | Body Cap | Rate Limit | Response & Key Contracts |
|---|---|---|---:|---|---|
| **I1** | `GET /api/v1/gamification/local/profile` | **Zero GitHub OAuth** (strict loopback peer `127.0.0.1`/`::1` + `CLOUD_SERVER=false && NEON_POOLED_DSN==nil` [non-loopback → `404` even with admin key!]; local `APIKeyAuthenticator` when `--api-key` enabled + `Origin` rejecting `Origin: null`) | — | `120 / min / local` | `200 OK`, `Cache-Control: no-store`: local HUD from `local-snapshot.json` (merged with cloud verified overlay if connected), `sharing_state: "local_only"\|"connected_unconfirmed"\|"connected_private"\|"connected_public"`, `A.L.G.O.R.I.T.H.M.S.`, tiers, badges, `next_best_actions` |
| **I1** | `POST /api/v1/gamification/local/disconnect` | **Zero GitHub OAuth** (strict loopback peer `127.0.0.1`/`::1` [non-loopback → `404` even with admin key!]; **`APIKeyAuthenticator.adminExactPaths`** when `--api-key` enabled + `Origin` rejecting `Origin: null`) | `4 KiB` | `20 / min / local` | `200 OK`, `Cache-Control: no-store`: validate-before-mutate `{withdraw_public?: bool}` (default `true`); cancels/epoch-gates in-flight `PUT(true)` first, unconditionally attempts cloud `set_hall_of_fame_opt_in(false)` BEFORE `#1883` revoke unless `withdraw_public=false`, emits `warning_code: "cloud_withdrawal_unconfirmed"` on ANY non-`200` (offline/`5xx`/timeout/`401`/`403`/`429`/`404`), wipes Keychain/outbox/cloud overlays, **100% preserves local ledger** |
| **I1** | `POST /api/v1/runtime/challenge` | Optional Cloud `CloudPrincipal` (`.githubUser` JWT, sharing only) | `8 KiB` | `20 / min / user` | `201 Created`: `{nonce, prompt_seed, prompt_seed_hash, expires_at}` (`300s` TTL) |
| **I1** | `POST /api/v1/runtime/receipt` | Optional Cloud `CloudPrincipal` (`.githubUser` JWT, sharing only) | `32 KiB` | `30 / min / user` | `200`/`201` (idempotent before cap/challenge), `409` conflict, `429` window cap (`100/24h`, `300/7d`); **rejects raw local ledger uploads** |
| **I1** | `POST /api/v1/proofs/url` | Optional Cloud `CloudPrincipal` (server-verified Neon `Tier >= 2` or `T7+` subsumption — never local Tier) | `64 KiB` | `10 / hr / user` | `202 Accepted`: `{proof_id, status: "pending", job_id}`; `409` active duplicate |
| **I1** | `GET /api/v1/proofs/{proof_id}` | `CloudPrincipal` (owner/maintainer; verified safe projection via `v_public_verified_proofs`) | — | `60 / min / user` | `200 OK`: safe fields only for public (`track_id`, `canonical_url`, `pareto_percentile`, `status`); full details for owner |
| **I1** | `POST /api/v1/publications` | Optional Cloud `CloudPrincipal` (`.githubUser`, server-verified Neon `Tier >= 2` or `T7+` — never local Tier) | `64 KiB` | `10 / day / user` | `202 Accepted`: `{pub_id, work_group_id, status: "pending", job_id}` |
| **I1** | `GET /api/v1/publications/{pub_id}` | `CloudPrincipal` (owner/maintainer; verified safe projection via `v_public_verified_publications`) | — | `60 / min / user` | `200 OK`: safe bibliographic fields for public; SPVP gate status for owner |
| **I1** | `POST /api/v1/webhooks/github` | GitHub Repo `X-Hub-Signature-256` (const-time HMAC) + `X-GitHub-Delivery` | `256 KiB` | `120 / min / ip` | `202`/`200` duplicate noop; PR merge, `review:substantive`, `paper-spec`, `LAB-12`, `git revert` clawbacks |
| **I2** | `POST /api/v1/webhooks/auth-revoked` | `#1883` Durable Outbox `JWKSKeyManager` Service JWT (`aud == "basalt-gamification-revocation-hook"`, `TTL <= 60s`, fresh `jti` per retry, signed `(delivery_id, event, principal_id, body_sha256)`) | `8 KiB` | `120 / min / service` | `200 OK` (idempotent `duplicate_ok` on same-hash `webhook_deliveries` retry, `409` on hash conflict, `noop` if user absent): acquires HoF xact lock FIRST, resolves `users.id` by `principal_id = 'gh:' \|\| sender.id`, runs `withdraw_hall_of_fame_user(user_id)` as `basalt_gamify_worker` |
| **I1** | `GET /api/v1/profiles/{handle}` | Public via `v_public_profiles` (opted-in only; `404` + `no-store` if private) or `CloudPrincipal` (full self HUD) | — | `120 / min / ip` | `200 OK`, `Cache-Control: no-store` on self/withdrawn; `total_verified_xp`, `current_mvp_tier`, `current_subnode`, `cadence_charge`, `ui_disclosure_stage`, `attributes_json`, `branch_tiers_json`, `unlocked_badges`, `next_best_actions` |
| **I1** | `GET /api/v1/badges/{handle}.svg` | Public read (opted-in only via `v_public_profiles`; `404` + `no-store` if private) or owner | — | `120 / min / ip` | `200 OK`, `Content-Type: image/svg+xml; charset=utf-8`, `Content-Security-Policy: default-src 'none'; sandbox`, `X-Content-Type-Options: nosniff`, strict XML escaping |
| **I1** | `GET /api/v1/epochs/current/leaderboard` | Public read (zero auth; compat alias to Issue 2 `epoch/xp/top100`) | — | `60 / min / ip` | `200 OK`: version-bound keyset cursor (`limit <= 100`, zero `OFFSET`) |
| **I2** | `GET /api/v1/hall-of-fame/local/me` | **Zero GitHub OAuth** (strict loopback peer `127.0.0.1`/`::1` + `CLOUD_SERVER=false && NEON_POOLED_DSN==nil` [non-loopback → `404` even with admin key!]; local `APIKeyAuthenticator` when `--api-key` enabled + `Origin` rejecting `Origin: null`) | — | `120 / min / local` | `200 OK`, `Cache-Control: no-store`: zero-auth Local Personal Hall of Fame (`?perks=...&perk_mode=all\|any`), `sharing_state`, `merge_status` (`merged`\|`separate_unmerged`), per-record `record_origin` (`local_unattested`\|`cloud_verified`), key-deduplicated `personal_totals` + `cloud_verified_totals` + global rank/percentile when connected |
| **I2** | `GET /api/v1/hall-of-fame/me` | Optional Cloud `CloudPrincipal` (`.githubUser` JWT, owner only) | — | `60 / min / user` | `200 OK`, `Cache-Control: no-store`: Cloud Personal Hall of Fame — ALWAYS returns authoritative `{public_opt_in, consent_version}` (even when private; **`{public_opt_in: false, consent_version: 0}`** before first preference row!), verified skills/XP/badges/perks, exact tie-matched global rank & percentile (`epoch_xp > 0` for active epoch), `ledger_watermark_seq`, and inline server-verified-only (`ci_verified`/`url_verified`/`scholarly_verified`) `verified_milestones` (`<= 200` items + `has_more` flag; optional `?perks=...&perk_mode=all\|any`) |
| **I2** | `GET /api/v1/hall-of-fame/me/milestones` | Optional Cloud `CloudPrincipal` (`.githubUser` JWT, owner only) | — | `60 / min / user` | `200 OK`, `Cache-Control: no-store`: bounded paginated key-level `verified_milestones` (`?cursor=...&limit<=200`, watermark-bound `409` on drift) carrying `{local_dedup_key, net_xp, trust_level, record_origin, is_revoked, ledger_seq, epoch_id}` for `mergePersonalView` (zero raw local rows sent!) |
| **I2** | `PUT /api/v1/hall-of-fame/preferences` | Optional Cloud `CloudPrincipal` (`.githubUser` JWT, owner only) | `4 KiB` | `20 / min / user` | `200 OK`, `Cache-Control: no-store`: atomic validate-before-mutate `{public_opt_in: bool, expected_consent_version?: uint64}` (`expected_consent_version` required on `true` → `409 consent_version_conflict` on stale enable!) via `set_hall_of_fame_opt_in`; unconditional synchronous removal + Top-1000 refill + `snapshot_version` & `consent_version` bump on `false` |
| **I2** | `GET /api/v1/hall-of-fame/perks` | Public read (zero GitHub OAuth, cached ETag) | — | `120 / min / ip` | `200 OK`: canonical `perks_catalog` (`perk_id`, `attribute_code`, `branch_id`, `min_tier`, `rarity`, EN/RU keys) |
| **I2** | `GET /api/v1/hall-of-fame/global/{category}/{bracket}` | Public read (zero GitHub OAuth; `category ∈ {xp,skills,badges}`, `bracket ∈ {top10,top100,top1000}`) | — | `60 / min / ip` | `200 OK`: `?horizon=epoch\|lifetime&epoch_id=...&attribute=A..S&perks=p1,p2&perk_mode=all\|any&cursor=...&limit<=100`; enforces §6.4 support matrix (`400` on invalid horizon/attribute/perk/`>5` perks), `409` on stale cursor, `503` on scan-budget exceeded; zero `OFFSET` |

### 10.2 CLI & Centralized Environment Variables (`BasaltCLI` + `BasaltCore/Config/BasaltEnvironment.swift`)
Single-source `GamificationConfig` wired through `BasaltEnvironmentKey` (zero scattered `ProcessInfo.processInfo.environment` reads per `DJ-21`):
- Env keys: `BASALT_GAMIFICATION_LOCAL_ENABLED` (default `true`, zero network), `BASALT_GAMIFICATION_CLOUD_SHARING_ENABLED` (default `false`, alias `BASALT_GAMIFICATION_ENABLED`), `BASALT_GAMIFICATION_CLOUD_SERVER` (default `false`; server deployment toggle disabling `/local/*` routes), `BASALT_GAMIFICATION_API_URL`, `BASALT_GAMIFICATION_NEON_POOLED_DSN` (server/worker only, never developer CLI), `BASALT_GAMIFICATION_NEON_DIRECT_DSN` (migrator/ops only), `BASALT_GAMIFICATION_CONFIG_PATH`, `BASALT_GAMIFICATION_THRESHOLDS_PATH`, `BASALT_GAMIFICATION_RULES_PATH`, `BASALT_GAMIFICATION_PERKS_PATH`, `BASALT_GAMIFICATION_WEBHOOK_SECRET`, `BASALT_GAMIFICATION_EMAIL_PEPPER`.
- Core CLI commands — **Issue 1** (new top-level `DoctorCommand`, `StatusCommand`, and `GamificationCommand` registered in `BasaltCLI`; zero Optional `@Option` default values `var x: T? = ...` per `DJ-4`; **all local commands work with ZERO GitHub OAuth!**):
  - `basalt doctor [--enable-xp] [--offline] [--no-gamification] [--json]` — local hardware & backend check (`cli_install_activated` `+15 XP` recorded locally with zero auth; also synced to cloud only when optional GitHub OAuth is linked and `--enable-xp` / cloud sharing is enabled).
  - `basalt status [--expert-hud] [--json]` — zero-auth local progressive 3-stage HUD, current sub-node (`T4-beta`), Weekly Engineering Pulse (`0..3`), `sharing_state`, and top-3 Zeigarnik `next_best_actions`.
  - `basalt gamification local on | off` — toggles zero-network local tracking in `~/.basalt/config.json` without touching cloud settings.
  - `basalt gamification share enable | disable` (alias `enable | disable`) — opts in/out of optional cloud record sharing & sync (guides user to optional `basalt auth login --github` if unlinked).
  - `basalt gamification submit-proof --track <conversion|quantization|fine_tuning|pretraining> --url <https://...> [--telemetry-url <https://...>] [--json]` *(requires optional GitHub OAuth link to share/attest)*
  - `basalt gamification submit-paper --identifier <doi|arxiv|openreview> --grade <open_tech_report|verified_preprint|peer_reviewed_workshop|peer_reviewed_main> --artifact-url <https://...> [--proof-method <orcid_match|openreview_match|institutional_email|repo_citation_cff>] [--json]` *(requires optional GitHub OAuth link to share/attest)*
  - `basalt gamification guide --track <track_id> --guided` — local recipe scaffolding for novices (Cycle 06, zero auth).
  - `basalt gamification sync [--dry-run] [--json]` — drains optional cloud sharing outbox cleanly when GitHub OAuth is linked.
  - `basalt gamification rebuild-snapshots --confirm [--local | --user-id <uuid>]` (local snapshot rebuild from `local-ledger.jsonl`, or maintainer/ops direct-DB replay verifier).
- Hall of Fame CLI commands — **Issue 2** (new top-level `HallOfFameCommand` `basalt hof`):
  - `basalt hof me [--perks <p1,p2>] [--perk-mode <all|any>] [--json]` — **zero-auth Local Personal Hall of Fame** (skills, XP, badges, perks, personal records with `Local Only` vs `Cloud Verified / Shared` provenance; adds exact tie-matched global rank & percentile when GitHub OAuth is linked).
  - `basalt hof global --category <xp|skills|badges> --bracket <top10|top100|top1000> [--horizon <epoch|lifetime>] [--epoch <YYYY-Qq>] [--attribute <A..S>] [--perks <p1,p2>] [--perk-mode <all|any>] [--limit <N>] [--json]` — read-only Global Hall of Fame (**zero GitHub OAuth required** when online).
  - `basalt hof perks [--json]` — lists canonical perk IDs and criteria (**zero GitHub OAuth required**).
  - `basalt hof share [--canary <model>] [--public] [--json]` — optional record-sharing workflow: prompts/checks optional `basalt auth login --github` (`#1883`), runs server-attested verification (canary / URL proof / publication), and optionally sets `public_opt_in = TRUE`.
  - `basalt hof privacy --public | --private [--json]` — explicit Global Hall of Fame opt-in / instant withdrawal *(requires optional GitHub OAuth link)*.
  - `basalt hof disconnect [--keep-public] [--json]` (aligned with `basalt auth logout --withdraw-public`) — safely withdraws Global Hall of Fame listing by default before revoking `#1883` session, warns if offline, transitions to `local_only`, and **100% preserves local records on disk**.

### 10.3 Read-Only MCP Tools (`BasaltServer/MCP/GamificationMCPTools.swift`)
- **Issue 1:** `gamification_profile` (read-only caller HUD from `LocalGamificationStorePort`, zero GitHub OAuth required), `gamification_next_actions` (read-only top-3 Zeigarnik recommendations, zero GitHub OAuth required).
- **Issue 2:** `gamification_hall_of_fame` (read-only Local Personal Hall of Fame with zero GitHub OAuth, or Global `top10|top100|top1000` query across `xp|skills|badges` with validated `perks` filter). Cloud write/sharing mutations remain strictly CLI/REST behind optional authenticated `CloudPrincipal`.

### 10.4 Native macOS SwiftUI (`BasaltMac`) & Offline Web `/admin` (`swiftui-pro`, `GEMINI.md`, `R13`)
1. **Strict REST Client Decoupling & Zero Login Wall:** `BasaltMac` (`Sources/BasaltApp/Gamification/`, `Sources/BasaltAppCore/Gamification/`) and Web `/admin` (`Sources/BasaltServer/WebAdmin/`) NEVER import `BasaltCloud` actors or `MLXInferenceEngine`; all reads/submissions flow strictly via the versioned OpenAPI 3.1 REST routes (forwarding the local `APIKeyAuthenticator` Bearer key whenever `basalt serve --api-key` is configured, `swiftui-pro` §1). In `local_only` mode (default, zero GitHub OAuth), both clients read `/api/v1/gamification/local/profile` and `/api/v1/hall-of-fame/local/me` from the local daemon with **zero GitHub login wall and zero unauthenticated `401` polling loops**, displaying a non-intrusive optional CTA **"Connect GitHub to Share Records"** (`"Подключить GitHub, чтобы делиться рекордами"`). Cloud sharing/preference routes are called ONLY when `sharing_state != .localOnly`.
2. **`@MainActor @Observable` State & Visibility-Gated Polling:** `GamificationProfileViewModel` (Issue 1) and `HallOfFameViewModel` (Issue 2) use `@MainActor @Observable` (zero `ObservableObject`/`@Published`), re-check `(principalID, sessionEpoch)` after every `await`, disable submit buttons on inline client validation errors before issuing `POST`/`PUT` (validate-before-mutate `DJ-19`), and pause polling when hidden (`0%` idle CPU).
3. **Progressive 3-Stage Core HUD (Issue 1):**
   - *Stage 1 (`T1–T2`):* 3-Step Local Endowed Progress bar (`30% → 60% → 100%`, zero auth) + Weekly Pulse pill (`0..3`) + top-3 `next_best_actions` + optional `"Connect GitHub to Share Records"` pill.
   - *Stage 2 (`T3–T6`):* 6 Active MVP Track cards with `alpha/beta/gamma` 36-sub-node stepper + URL Proof / Publication submission sheet (prompts optional GitHub link only when submitting a cloud proof) + `--expert-hud` toggle.
   - *Stage 3 (`T7–T12`):* Full 10-Axis `A.L.G.O.R.I.T.H.M.S.` Radar chart (with accessible VoiceOver data table alternative!), Costly-Signal Provenance Badge Gallery (`Bronze/Silver/Gold/Obsidian/Relic` showing verifiable DOI / commit / fingerprint prefix + SVG copy button).
4. **Personal & World Hall of Fame UI with Perk Filters & Optional Sharing (Issue 2):**
   - **Personal Hall of Fame Tab (100% Functional Offline with Zero GitHub OAuth):** Unified trophy case for Skills (`0..12` radar + branch progress), XP (Lifetime + Epoch + Weekly Pulse + RPE peaks), Badges (with provenance hashes), Perks (filterable locally!), clear **`Local Only` vs `Cloud Verified / Shared`** provenance pills on records, optional **"Connect GitHub to Share Records"** CTA when `local_only`, and when connected: personal rank/percentile badges (`Top 10` / `Top 100` / `Top 1000` proximity meter), explicit **Opt-In / Instant Withdraw** privacy toggle (`public_opt_in`, default OFF), and **"Disconnect GitHub"** action with explicit reassurance that local records stay 100% intact.
   - **Global Hall of Fame Tab (Readable Online with Zero GitHub OAuth):** Segmented **Category** selector (`Skills | XP | Badges`), segmented **Bracket** selector (`Top 10 | Top 100 | Top 1000`), **Horizon** selector (`Current Epoch | Lifetime`, disabled cleanly for `Skills`/`Badges` lifetime-only categories), optional single-skill filter (`A..S` for `Skills`), and multi-select **Perk Filter Chips** (`AND (all)` / `OR (any)` toggle, max `5` chips, clear-all button, live validated count) backed by version-bound keyset "Load More" pagination (restarting cleanly on `409 stale_leaderboard_cursor`).
   - Anti-jitter `monospacedDigit()` typography on ranks, XP, multipliers, and percentiles; semantic OKLCH tokens via `OKLCHThemeGenerator` / `OKLCHThemeSeed` / `OKLCHThemePalette` (`Sources/BasaltAppCore/Pro/OKLCHThemeCore.swift`) enforcing **WCAG 4.5:1** text contrast and **3:1** control/radar contrast (zero hardcoded hex literals); Enhanced Readability (`>= 12pt` captions); zero-CDN offline Web `/admin` assets vendored locally.
5. **100% EN / RU Localization Parity (`DJ-4`, `DJ-7`):** Every user-facing string (Issue 1 tiers/tracks/attributes/badges/perks + Issue 2 Personal & World Hall of Fame headers, `Top 10/100/1000`, Perk filter chips, `"Connect GitHub to Share Records"` / `"Подключить GitHub, чтобы делиться рекордами"`, `Local Only` / `Cloud Verified`, `"Disconnect GitHub"` & offline-disconnect warning copy) ships identically keyed in `Localization/en.lproj/Localizable.strings` and `Localization/ru.lproj/Localizable.strings` (`Text(verbatim:)` for non-localized numeric tokens).
6. **Mandatory Visual Verification Gate (`GEMINI.md`, `swiftui-pro`):** Both Issue 1 and Issue 2 UI PRs MUST capture and visually inspect **Light + Dark** screenshots in **EN + RU** locales via `read_file` across **BOTH** the zero-auth `local_only` state (showing full local HUD / Personal Hall of Fame + optional `"Connect GitHub to Share Records"` CTA) AND the `connected_public` state (verifying alignment, WCAG contrast, Cyrillic fit at narrow widths, perk chip wrapping, and zero overlapping controls).

---

## 11. Concurrency, Quotas, Cost Ceilings, Migrations & Rollback (`R8`, `R9`, `R10`, `R12`)

1. **Epoch Rollover & Hall of Fame Consistency (`R8`, `R12`):**
   - `epoch_id` for any new ledger event is resolved atomically on the server via `SELECT epoch_id FROM basalt_gamification.gamification_epochs WHERE is_active = TRUE AND clock_timestamp() >= starts_at AND clock_timestamp() < ends_at` (failing closed with `503 Service Unavailable` if no active epoch window covers `clock_timestamp()`).
   - Non-overlapping epoch intervals are enforced declaratively by `excl_gamification_epochs_no_overlap` (`tstzrange [)` GiST exclusion, immune to `READ COMMITTED` races).
   - On quarterly rollover, epoch transition acquires `pg_catalog.pg_advisory_xact_lock(74208101, 1)` BEFORE mutating `gamification_epochs` or `hof_*`; closed epochs remain frozen in `hof_global_rankings` (immutable archive `1..1000`, compacted strictly via local `<= 1,000`-row PL/pgSQL array + `unnest WITH ORDINALITY`, ZERO `TEMP TABLE`s!), while `hof_eligible_profiles` / `hof_user_perks` filter strictly on `current_epoch_id = $active_epoch_id AND epoch_xp > 0` for active `horizon = 'epoch'` (and `self_reported` awards NEVER advance `current_epoch_id`!). All mutating Hall of Fame entrypoints (`set_hall_of_fame_opt_in`, `withdraw_hall_of_fame_user`, `refresh_hof_projection`, `refill_hof_rankings`) serialize at entry on `pg_advisory_xact_lock(74208101, 1)` BEFORE locking `users`/`hall_of_fame_preferences`/`hof_snapshot_meta` (outer transactions NEVER call HoF mutators after already locking `users`), and DB transaction wrappers apply bounded jittered retry (`<= 3` attempts) on `40P01`/`40001` ONLY — dedicated SQLSTATE **`P0409` (`consent_version_conflict`) is NEVER retried** and maps directly to HTTP `409 Conflict`.
2. **Deterministic Replay & Clawback Reconciliation (`R8`, `R12`, `R13`):**
   - Replaying `xp_ledger_events` ordered by `ledger_seq ASC` for any `user_id` MUST reproduce exact `raw_ledger_xp_sum`, `total_verified_xp`, `raw_epoch_xp_sum`, `current_epoch_xp`, `raw_self_reported_xp_sum`, `self_reported_preview_xp`, `skills_sum`, `max_skill_level`, `prestige_badges_score`, `attributes_json`, `domain_xp_json`, `current_mvp_tier`, `current_subnode`, `unlocked_badges`, `user_perks` (`perk_mask_lo`/`perk_mask_hi`), `next_best_actions`, `hof_eligible_profiles`, and `hof_user_skills` bit-for-bit, strictly excluding `trust_level = 'self_reported'` from all verified rankable XP, skills, badges, perks, Weekly Pulse, anti-spam Tier, and Global Hall of Fame totals.
   - `NextBestActionsCore` and `HallOfFameCore` sort with exact strict weak orders (`DJ-15`): zero `epsilon > 0` comparators, explicit `user_id ASC` tie-breaker on every ranking tuple.
3. **Quotas, Worker Circuit Breakers & Neon CU Cost Ceilings (`R9`):**
   - Verifier worker pool caps concurrent egress (`<= 4` concurrent HTTP requests per allowlisted host, `<= 16` global), uses capped exponential backoff `min(3600, 15 * (1 << min(attempts, 10)))` (`DJ-19`) + jitter, reclaims stuck `processing` jobs whose `locked_at < now() - INTERVAL '5 minutes'`, and moves jobs exceeding `max_attempts` (`5`) to `dead_letter` with alert telemetry.
   - Public Hall of Fame read queries run with `SET LOCAL statement_timeout = '3s'`, `max_scanned_candidates = 25,000`, version-bound keyset pagination (`limit <= 100`), hard bracket ceiling `rank <= 1000`, max `5` perk filters, and `60s` ETag caching invalidated synchronously on `snapshot_version` bump.
   - Neon Serverless compute ceilings: `min_cu = 0.25`, `max_cu = 2.0` on production `main`; isolated CI project branches `suspend_timeout = 300s`, `max_cu = 0.5`; automated alerts at `70%` / `90%` monthly CU and storage budgets (`10 GiB` hard storage alert, `2 GiB` ephemeral CI cap).
   - Structured metrics (`gamify_ledger_writes_total`, `gamify_window_cap_rejected_total`, `gamify_ssrf_blocked_total`, `gamify_rpe_multiplier_hist`, `gamify_job_dead_letter_total`, `hof_query_latency_ms`, `hof_scan_budget_exceeded_total`, `hof_opt_out_total`, `neon_tx_latency_ms`) export zero PII/secrets.
4. **Zero-Downtime Migrations & Forward-Only Rollback (`R10`):**
   - All schema changes follow expand → backfill → contract on the direct Neon endpoint, tracked by `schema_migrations(component, version, migration_sha256)`.
   - Rollback is strictly forward-only (feature-flag disable, deploy prior compatible binary, or compensating forward migration — NEVER `DROP TABLE` or destructive down-migrations against `xp_ledger_events`).
   - Quarterly DR drills execute BOTH (a) Neon PITR restore onto an ephemeral branch verifying `basalt gamification rebuild-snapshots --verify-only` reports `0` drift, AND (b) a separate logical backup/restore drill running `pg_dump --enable-row-security --format=custom --snapshot=<exported_id>` as `basalt_gamify_backup_ro` (`REPEATABLE READ` + `pg_export_snapshot()`), asserting every `FORCE RLS` table has an unfiltered `FOR SELECT TO basalt_gamify_backup_ro USING (true)` policy (zero `RESTRICTIVE` policies) and 100% per-table **row-count** parity against `backup_table_row_counts()` (never asserting live sequence equality under MVCC, since PostgreSQL sequences are non-transactional!), then restoring into a fresh isolated database via staged `pg_restore --section=pre-data` → `--section=data` → `--section=post-data` (`COPY` before `FORCE RLS` / Class A triggers activate) and verifying owners, policies, archive-matched sequence `(last_value, is_called)` with next permitted value `> COALESCE(MAX(pk), 0)` without mutating production, and GDPR/revocation tombstones before opening app access.

---

## 12. Parallel `jj` Implementation Plan, Testing Matrix & `SR-1..SR-18` Compliance (`R11`, `R12`, `DJ-7`, `DJ-23`)

### 12.1 Disjoint Parallel `jj` Workspace Plan Across Both Separate Issues (Consolidation-First)
Per `DJ-23`, each worker uses its own `jj workspace add` (zero `git worktree`), unique `AGENT_NAME` for `bus run`, fast local static checks only (`check_no_new_comments.swift`, `check_size_limits.swift --impact`, `defect_journal.swift scan --vcs jj`), and coordinator consolidation for ONE Debug build, ONE unified `swift test --parallel`, and ONE Release build on the warm `.build` cache:

- **Gamification Issue 1 (`#1887` — Zero-Auth Local-First Core Engine, Ledger & Optional Neon Sync):**
  1. **Worker I1-A (`Sources/BasaltCore/Gamification/`):** Core value types, math, `LocalGamificationLedgerCore` (JSONL codec, `local_dedup_key`, `SharingState`), DSL v4.0.0 compiler, UUPP fingerprinter, redaction, perks catalog, `LocalGamificationStorePort` & `GamificationStorePort` + pure-CPU unit tests.
  2. **Worker I1-B (`migrations/gamification/`):** Core PostgreSQL 17 DDL, Class A/B triggers, `SECURITY DEFINER` trusted procedures, 5 non-owner SQL roles (no `neon_superuser`), fail-closed RLS, safe public views, seeds (`system_config.json`, `thresholds.json`, `badges.json`, `perks.json`) + Neon ephemeral-branch SQL/RLS/backup tests.
  3. **Worker I1-C (`Sources/BasaltCloud/Gamification/` + `Package.swift` `postgres-nio` + `.gitignore` `.basalt/gamification/`):** `LocalGamificationLedgerActor` (zero-auth `0o600` local JSONL + atomic snapshot), `GamificationSyncActor` (optional cloud sharing drain), `NeonGamificationClient`, `SSRFVerifierWorkerActor`, atomic `0o600` outbox + TSan & SSRF tests.
  4. **Worker I1-D (`Sources/BasaltServer/` + `Sources/BasaltCLI/`):** Loopback local-daemon routes (`/api/v1/gamification/local/profile`, `/disconnect`), OpenAPI 3.1 cloud REST routes, SVG XSS-safe badge renderer, GitHub HMAC webhook, zero-auth local MCP core tools, new CLI commands (`DoctorCommand`, `StatusCommand`, `GamificationCommand` incl. `local on|off`, `share enable|disable`), `BasaltEnvironmentKey` + HTTP/CLI tests.
  5. **Worker I1-E (`Sources/BasaltAppCore/Gamification/` + `Sources/BasaltApp/Gamification/` + `WebAdmin/` + `Localization/{en,ru}.lproj/`):** REST-only `@MainActor @Observable` zero-auth 3-stage HUD + optional `"Connect GitHub to Share Records"` CTA, 10-axis OKLCH radar (`OKLCHThemeGenerator`/`OKLCHThemePalette`), provenance badge gallery, EN/RU L10n + Light/Dark screenshot gate (both `local_only` & `connected_public`).
- **Gamification Issue 2 (`#1888` — Strictly Separate Issue — Zero-Auth Personal & Global Hall of Fame `Top 10 / 100 / 1000` + Perk Filters):**
  1. **Worker I2-A (`Sources/BasaltCore/Gamification/HallOfFameCore.swift` + `migrations/gamification_hof/`):** Bracket/total-order/128-bit perk-mask/HMAC-cursor/`mergePersonalView(local:cloud:)` value core, `HallOfFameStorePort`, DDL/RLS/views/procedures for `hall_of_fame_preferences` / `hof_eligible_profiles` / `v_public_profiles` / `hof_user_skills` / `hof_user_perks` / `hof_snapshot_meta` / `hof_global_rankings` + Neon `EXPLAIN`, refill & withdrawal-race tests.
  2. **Worker I2-B (`Sources/BasaltCloud/Gamification/NeonHallOfFameClient.swift` + `Sources/BasaltServer/` + `Sources/BasaltCLI/HallOfFameCommand.swift`):** Zero-auth loopback `GET /api/v1/hall-of-fame/local/me`, bounded Top 10/100/1000 & `?attribute=A..S` Neon queries, cloud REST routes (`/api/v1/hall-of-fame/*`), CLI (`basalt hof me|global|perks|share|privacy|disconnect`), read-only MCP `gamification_hall_of_fame` + HTTP/TSan tests.
  3. **Worker I2-C (`Sources/BasaltAppCore/Gamification/HallOfFame*` + `Sources/BasaltApp/Gamification/HallOfFame*` + `WebAdmin/` + `Localization/{en,ru}.lproj/`):** REST-only `@MainActor @Observable` zero-auth Personal Hall of Fame (`Local Only` vs `Cloud Verified`, optional `"Connect GitHub to Share Records"` CTA, `"Disconnect GitHub"` preserving local state) & World `Top 10 / 100 / 1000` views with Perk Filter chips & Privacy Opt-In toggle, EN/RU L10n + Light/Dark screenshot gate.
- **Strictly Optional External Dependency (Separate GitHub OAuth Issue `#1883`, `Issue B`):** Provides optional scoped `aud == "basalt-gamification"` `CloudPrincipal` JWTs, per-repo grants, JWKS, read+write `jti`/`auth_epoch` revocation, and `github_app_authorization.revoked` withdrawal hook; mocked deterministically via `StaticTestPrincipalVerifier` in Issues 1 & 2.

### 12.2 Verification & Acceptance Test Matrix (`Swift Testing` Only — Zero `XCTestCase`, Zero `Task.sleep`)
- **A. Pure-CPU Unit & TSan (`swift test --parallel --sanitize=thread`, injected `Clock`, dynamic PEM headers per `DJ-23`):**
  1. **Core Math & Progression (Issue 1):** `Attr(k)` (`kappa_A = 15`, `kappa = 50`, negative clawback clamp to `0`); directional `BreakthroughRPECore` (`higher_is_better` & `lower_is_better`, `< 0.10` deadband, `scale <= 0`/`NaN`/`Inf` fail-closed); all 12 Tiers & 36 Sub-Nodes; Mastery Subsumption (`T7+` → `T1–T3`); Tier 9 (`>= 1` replication) vs `badge_cited_builder` (`>= 2`); order-independent co-author harmonic scaling (`30`-author paper capped `<= 3.0x`) & differential upgrade math; UTC ISO-8601 week 52/53 rollover (`2026-W53 → 2027-W01`) & multi-week decay; DSL v4.0.0 duplicate-key/depth/node/`ext`/`item.*`/bool-vs-int guards; metadata-invariant safetensors fingerprint (`<= 12 KB`, `NSNull` `__metadata__`, mismatched `ETag`/`Content-Range` refusal, `200 OK > 256 KB` abort); fail-closed redaction & atomic `0o600` outbox (`O_NOFOLLOW | O_NONBLOCK`, lockfile, `sessionEpoch`, `withTaskCancellationShield`, `--maximum-repetitions 10`).
  2. **Hall of Fame Core (Issue 2):** Exact 4-tuple total order & mixed-direction keyset comparison across `xp`, `skills` (`all` + `attr:A..S`), and `badges` (`relic=50..bronze=1`); exact `/me` rank & percentile parity on empty board, ties, and private hypothetical insertion; signed `BIGINT` 128-bit perk bitmask tests specifically covering bit positions **`0, 62, 63, 64, 126, 127`**; HMAC cursor tampering & stale `snapshot_version` `409` rejection; `400` refusal on `horizon=epoch` for `skills`/`badges`, unknown perks, `> 5` perks, or invalid bracket; `sessionEpoch` form/view reset on account switch.
- **B. Security, SSRF, Auth Revocation, Webhook & SVG XSS Tests (Issues 1 & 2):**
  1. **SSRF Egress Negative Matrix (Issue 1):** HTTP/non-443/userinfo/non-allowlisted/empty-allowlist refusal; IPv4 & IPv6 private/loopback/link-local/CGNAT/ULA/mapped-IPv4 blocks; redirect hop #2 to metadata IP; `> 3` redirects; `> 256 KB` streaming abort; DNS-rebind pinned-IP verification; multi-range `ETag`/`Content-Range` mismatch refusal.
  2. **Auth Boundary, Webhook & SVG XSS (Issues 1 & 2):** Revoked `jti`/`auth_epoch` returns `401` on **BOTH `GET` and `POST`/`PUT`**; `github_oidc` principal rejected on SPVP authorship claim, runtime receipt & Hall of Fame opt-in (`403`); invalid/stale HMAC rejected & duplicate `X-GitHub-Delivery` noop; `<script>` / event-handler handle/DOI/title XML-escaped + `Content-Security-Policy: default-src 'none'; sandbox` + `X-Content-Type-Options: nosniff`; private/withdrawn handle returns `404` + `Cache-Control: no-store`.
- **C. Neon Ephemeral-Branch SQL, RLS, PgBouncer, Concurrency & Query-Plan Suite:**
  1. **Issue 1 Core SQL:** `schema_migrations` SHA-256 mismatch fails closed; `UPDATE`/`DELETE` on Class A tables fails `42501`; exhaustive `xp_ledger_events` `CHECK` rejects ordinary `xp_delta < 0`, positive `revokes_event_id`, mismatched user/epoch/amount revocation, and double reversal; lost-`200` idempotency retry at `100 XP/24h` cap returns original `200` with ZERO new event or challenge debit; conflicting idempotency payload rolls back all side effects cleanly (`409`); direct `INSERT` on `xp_ledger_events` by `basalt_gamify_app_rw` or `basalt_gamify_worker` denied (`42501`) while `record_verified_ledger_award` / `record_reward_revocation` / `consume_runtime_challenge` / `sync_user_perk_state` succeed end-to-end; `basalt_gamify_app_rw` executing `SET LOCAL app.role = 'verifier_worker'` reads `0` foreign users (`CURRENT_USER` bound); suspended user direct `INSERT` into `url_proofs`/`runtime_challenges` denied (`42501`); duplicate `enqueue_verification_job` returns existing active `job_id` (zero flood); `users` rejects mismatched `('gh:9999','github_oidc')`; Issue 1 `0001_core.sql` + `0002_core_rls_and_procs.sql` compiles 100% standalone prior to Issue 2; `basalt_gamify_app_ro` direct `SELECT` on all 17 private base tables denied (`42501`); `pg_dump --enable-row-security --format=custom --snapshot=<id>` as `basalt_gamify_backup_ro` passes catalog unfiltered-policy check + same-snapshot `backup_table_row_counts()` row-count parity (with negative narrowed-policy fail test AND concurrent-writer mid-dump sequence-advance pass test!) + staged `pg_restore --section=pre-data` → `--section=data` → `--section=post-data` verifying archive-matched sequence `> COALESCE(MAX(pk), 0)`; PgBouncer concurrent Principal A/B reuse leaks zero `SET LOCAL` state; `excl_gamification_epochs_no_overlap` rejects overlapping epochs; `clock_timestamp()` rejects expired challenge; symmetric `publication_work_groups` author/replicator mutex & composite FK verified; `raw_epoch_xp_sum` clawback floor & `rebuild-snapshots` 100% match verified.
  2. **Issue 2 Hall of Fame SQL:** Default `public_opt_in = FALSE` keeps new users out of all `hof_*` tables & `v_public_*` views (`0` rows for private users' proofs/publications); `self_reported`-only, suspended, and `github_oidc` accounts excluded from global Top 10/100/1000; **mixed-trust isolation, epoch-rollover, threshold-guard & perk-retry test (`R13`/`R15` / `codex #17277`, `#17313–#17314`, `@gamify-verifier #206`)** proves (a) `80` verified XP (`ci_verified`) + `20` unpinned `self_reported` XP keeps `total_verified_xp = 80`, `current_epoch_xp = 80`, `self_reported_preview_xp = 20`, and `refresh_hof_projection = FALSE` (cannot cross the `100` cutoff!), (b) `refresh_hof_projection(user, NULL::bigint)` AND `refresh_hof_projection(user, 0)` / `< 100` fail `22023 invalid_min_verified_xp` with ZERO visibility mutation, (c) `ci_verified` on an unpinned challenge (`expected_digest IS NULL`), `ci_verified` on onboarding (`oauth_identity_linked`/`cli_install_activated`), and `sync_user_perk_state(..., true, self_reported_event_id)` ALL fail `23514`, (d) **delayed perk retry tests BOTH ways:** after `sync(true, E1) -> revoke(E1) -> sync(false, R1)`, a delayed `sync(true, E1)` fails `23514 perk_grant_event_revoked` and an older pre-revocation `sync(true, E0)` fails `23514 stale_perk_grant_event` (zero HoF perk resurrection!), while after a fresh re-grant `sync(true, E2)`, an unrelated positive award `sync(false, E3)` fails `23514 invalid_perk_revocation_event` AND a delayed `sync(false, R1)` (or mismatched `p_expected_grant_event_id`) fails `23514 stale_perk_revocation_event` leaving `E2` intact, (e) **epoch-rollover mixed-trust isolation:** `120` verified XP in `2026-Q4` → roll active epoch to `2027-Q1` → submit `self_reported` in `2027-Q1` keeps `current_epoch_id = '2026-Q4'` and **`0` rows** in `hof_global_rankings('epoch','2027-Q1','xp','all')`, AND revoking an active-epoch verified award down to `0` removes any `0`-XP active-epoch rank slot, (f) once verified XP reaches `100` alongside `20` `self_reported` XP, `hof_eligible_profiles.lifetime_xp = 100` / `epoch_xp = 100` (never `120`!), (g) revoking a `self_reported` event leaves `total_verified_xp`, `current_epoch_xp`, and Global HoF unchanged while reducing `self_reported_preview_xp`, (h) revoking a `ci_verified`/`url_verified` event drops `total_verified_xp` below `100` (despite surviving `self_reported_preview_xp`), removes the user via `refresh_hof_projection = FALSE`, atomically refills contiguous ranks (`0` holes!), and bumps `snapshot_version`, and (i) new-user pre-row `GET /me` returns `consent_version: 0`, `set_hall_of_fame_opt_in(true, 0)` transitions `0 -> 1`, and stale `set_hall_of_fame_opt_in(true, 0)` fails with dedicated non-retryable **`P0409 consent_version_conflict`** (zero DB retries → HTTP `409`); revoking a user's sole verified proof decrements `verified_non_self_events_count` `1 -> 0` so `refresh_hof_projection` removes them from HoF; fresh-session absent-GUC negative test confirms EVERY `SECURITY DEFINER` proc rejects unset `app.role`/`app.user_id` with `42501` (zero PL/pgSQL `NULL` fallthrough!); withdrawing `#4` of `11` (`11 -> 10`) AND `#4` of `1001` (`1001 -> 1000`) via `set_hall_of_fame_opt_in(false)` atomically refills contiguous ranks `1..10` / `1..1000` (promoting `#11 -> #10` / `#1001 -> #1000`), updates `total_eligible`, and bumps `snapshot_version` (`409` stale cursor); 3-connection concurrent withdrawal test (`10 -> 8` while a blocker holds the HoF lock and releases -> BOTH `set_hall_of_fame_opt_in(false)` succeed with **ZERO `40P01` deadlock** and `8` contiguous rows!); closed-epoch compaction runs with ZERO `TEMP TABLE` / `pg_temp_*` creation; suspended & GDPR-deleted users can withdraw cleanly (`set_hall_of_fame_opt_in(false)` / `withdraw_hall_of_fame_user`) while opt-in (`true`) rejects them `42501`; concurrent withdrawal vs stale background projector race (`consent_version` lock inside `refresh_hof_projection`) NEVER resurrects withdrawn user; `/me` rank & percentile match global tied rankings identically (including private hypothetical & empty board); `any`-perk union deduplicates by `user_id` before `LIMIT`; `all`-perk sparse intersection exceeding scan budget / `3s` timeout returns `503` (zero truncated partial success); `EXPLAIN` verifies index-backed plans (zero `Seq Scan`, zero `OFFSET`) on unfiltered Top 10/100/1000, `?attribute=A..S`, and perk-filtered Top 1000; signed `BIGINT` bitmask SQL round-trip tested on bits `0, 62, 63, 64, 126, 127`; simultaneous opt-outs & epoch wrap verified; direct `INSERT/UPDATE/DELETE` on `hof_*` by `basalt_gamify_app_rw` or `basalt_gamify_worker` denied (`42501`).
  3. **Cleanup:** Ephemeral `schema-seed` branch deleted in `defer`.
- **D. CLI, REST, MCP, Optional OAuth E2E Flow, EN/RU L10n & Mandatory Visual Screenshot Gate (Issues 1 & 2):**
  1. **Zero-Auth Offline Full E2E, Crash-Tail Recovery & Strict Locality (`R13`/`R15`, `codex #17283`, `#17316` M2):** Fresh isolated temp home with zero GitHub OAuth token and network disabled: `local_profile_initialized` (`+15`) → `basalt doctor` (`+15`) → first local model (`+20`) unlocks Tier 1 (`50 XP`, `badge_first_boot`), derives deterministic UTC quarter `epoch_id` (`YYYY-Q[1-4]`), updates `A.L.G.O.R.I.T.H.M.S.` skills, perks, `basalt status --json`, `basalt hof me --perks ... --json`, loopback `/api/v1/gamification/local/profile`, and `/api/v1/hall-of-fame/local/me` with **0 outbound network calls and 0 `401` errors**; **crash-tail & quarantine durability tests (`M3`/`#17316`):** (a) simulated interrupted partial tail followed IMMEDIATELY by a 2nd-process writer with ZERO intervening reader quarantines the tail, `ftruncate`s to exact `last_lf_index + 1` (retaining `\n`, or `0` if no `\n`), and writes the new record cleanly without concatenation, (b) previously missing `local-quarantine.jsonl` created during recovery with simulated crash before next append (`fsync(quarantineFD)` + `fsync(dirFD)` verified!) leaves both quarantine and truncated ledger intact, (c) injected failed `fsync(dirFD)` / `fsync(quarantineFD)` aborts with `local-ledger.jsonl` **100% untruncated/intact**, (d) corrupted interior row safely quarantined without dropping valid lines, (e) `nlink > 1` / mode `0o644` / symlink traps on ANY of `ledger.lock`, `local-ledger.jsonl`, OR `local-quarantine.jsonl` fail closed, (f) simulated `EINTR`/short write/`fsync` failure rolls back `ftruncate` and leaves `local-snapshot.json` unadvanced; **locality & auth tests (`M4`):** all 3 `/local/*` routes return **`404`** on non-loopback peers **EVEN WITH a valid remote admin API key** (and on spoofed `X-Forwarded-For: 127.0.0.1`), return `404` whenever `BASALT_GAMIFICATION_NEON_POOLED_DSN` is set OR `BASALT_GAMIFICATION_CLOUD_SERVER=true`, enforce `APIKeyAuthenticator` on valid `127.0.0.1`/`::1` loopback whenever `--api-key` is enabled, reject non-admin virtual keys on `/local/disconnect` (`adminExactPaths`, `403`), and reject forged origins + **`Origin: null`** (`403`, `DJ-19`).
  2. **Optional GitHub OAuth Record-Sharing, Multi-Device Consent, Key-Level Merge, Anti-Spoofing & Durable Revocation E2E (`R13`/`R14`, `codex #17277–#17284`):**
     - Public Global Hall of Fame reads (`/global/*`, `/perks`, `basalt hof global`) work read-only with **zero GitHub OAuth**.
     - Tampering with local `local-ledger.jsonl` affects local display ONLY; Cloud API has zero raw-local-import endpoint (`400`/`403` on unsigned local payloads), `POST /api/v1/proofs/url` & `POST /api/v1/publications` enforce server-verified Neon `Tier >= 2` (never trusting local disk Tier), and `self_reported` receipts NEVER increment `total_verified_xp`, `current_epoch_xp`, cloud skills/badges/perks, or Global `Top 10/100/1000` (mixed-trust PG16 verified!).
     - **Key-Level Milestone Merge (`M2`):** Two equal-total (`50 XP`) cloud responses with different `verified_milestones` key overlap (100% overlapping keys → `50 XP` merged vs 0% overlapping keys → `100 XP` merged), revoked cloud milestones (`is_revoked == true` → `Local Only (Cloud Revoked)`), and offline/incomplete milestone pagination fallback (`merge_status: "separate_unmerged"`, never guessing from raw XP totals!).
     - **Multi-Device Reconnect Hydration & In-Flight `PUT(true)` Race (`H2`):** Device A opts in (`public_opt_in = TRUE, consent_version = 1`) and disconnects offline or with `--keep-public`; Device B / re-login starts `connected_unconfirmed`, hydrates authoritative `{public_opt_in: true, consent_version: 1}` from `GET /api/v1/hall-of-fame/me` (never falsely showing `connected_private`!), and default disconnect ALWAYS cancels/epoch-gates any in-flight `PUT(true)` BEFORE sending unconditional `PUT(false)` (stale `PUT(true, expected_consent_version: 1)` fails `409 consent_version_conflict`!); any non-`200` withdrawal response (offline, timeout, `5xx`, **`401`, `403`, `429`, OR ambiguous `404`**) STILL wipes Keychain/outbox/cloud overlays (verified via Account A → Account B switch with zero ghost overlay!), preserves `local-ledger.jsonl` & `local-snapshot.json` **100% intact**, and emits **`warning_code: "cloud_withdrawal_unconfirmed"`**.
     - **Durable `#1883` Revocation Outbox, Pre-Commit Ingress Reconciliation & Concurrent Lock-Order Safety (`H3`, `M1`, `codex #17315`):** (a) **Pre-commit ingress failure recovery:** `GitHub -> #1883` timeout/`503`/DB rollback BEFORE first durable insert → periodic GitHub App Deliveries Reconciliation Worker (`GET /app/hook/deliveries` within 3-day window → `POST /app/hook/deliveries/{delivery_id}/attempts`, checkpointing ONLY once accounted for & alerting unresolved gaps) → redelivery → idempotent persistence and **exactly 1 HoF withdrawal**; (b) **Post-commit outbox & outage window:** `#1883` persists revocation + `downstream_revocation_outbox` BEFORE ACKing GitHub; bounded retry with fresh `jti` on the same logical `delivery_id` handles lost-`200` (`duplicate_ok`), payload tampering (`409`), downstream `5xx`/`404` temporary outage (retained pending + reconciled, documenting pending visibility window / optional lag-triggered fail-closed `503`), and unknown GitHub user (`200 noop`); post-revoke pre-issued `PUT(true)` rejected by both `401` and `P0409` → `409 consent_version_conflict`; concurrent Core Award (`Tx 1` + post-commit `Tx 2` `refresh_hof_projection` AND single-tx advisory-first) vs `withdraw_hall_of_fame_user` verified on live PG16 with **`0` `40P01` deadlocks**!
  3. `Localization/{en,ru}.lproj/Localizable.strings` exact key & placeholder parity passes across Issue 1 + Issue 2 strings (including `"Connect GitHub to Share Records"` / `"Подключить GitHub, чтобы делиться рекордами"`, provenance badges, and disconnect copy); `BasaltEnvironmentKey` inventory gate passes.
  4. `BasaltMac` SwiftUI + offline Web `/admin` visual snapshot suites capture **Light + Dark** screenshots in **EN + RU** for: (Issue 1) Stages 1, 2, 3 in BOTH `local_only` (zero-auth + optional CTA) AND `connected_public`; (Issue 2) Zero-auth Local Personal Hall of Fame (`Local Only` records + optional `"Connect GitHub to Share Records"` CTA) + Connected Personal & Global `Top 10 / 100 / 1000` across `Skills / XP / Badges` with active multi-perk filter chips & Privacy Opt-In banner — visually inspected via `read_file` with WCAG `>= 4.5:1 / 3:1` contrast and zero external CDN fetches.
- **E. Static Gates:** Zero warnings Debug + Release (`-warnings-as-errors`), zero Swift comments, size/CCN limits (`check_size_limits.swift --impact`), `defect_journal.swift scan --vcs jj`, changed-line coverage `>= 60%`, `scripts/security_audit.sh` pass.

### 12.3 `SR-1..SR-18` & `DJ-1..DJ-30` Compliance Crosswalk

| Checklist ID | Rule | Applicability & Verification Mapping |
|---|---|---|
| `SR-1`, `SR-4`, `SR-9`, `SR-12`, `SR-13` | `DJ-1`, `DJ-3`, `DJ-17/18`, `DJ-24`, `DJ-25` | **MLX kernel/quant/KV items N/A** (pure cloud/ledger/UI spec, zero Metal kernels); non-MLX portions (`DJ-3` file bounds/testing macros, `DJ-24` finite/overflow/duplicate-ID guards) enforced in §1.2, §4.2, §8.1, §12.2. |
| `SR-2`, `SR-5`, `SR-11` | `DJ-2`, `DJ-7`, `DJ-23` | **Applicable:** Frozen ports/routes/types (`§9.1`, `§10.1`), `Package.swift` delta (`§9.1`), disjoint `jj` workers (`§12.1`), unique `AGENT_NAME`, cooperative async tests, dynamic PEMs (`§12.2`). |
| `SR-3` | `DJ-4` | **Applicable:** Full CLI/REST/MCP/`BasaltMac`/Web `/admin`/EN+RU L10n parity & mutual-exclusion refusals (`§10.1`–`§10.4`). |
| `SR-6`, `SR-7`, `SR-8` | `DJ-14`, `DJ-15`, `DJ-16` | **Applicable:** Fail-closed allowlists, exact-before-prefix route limits (`§4.2`, `§10.1`), `OrderedJSON` duplicate rejection, bounded DSL AST, strict weak orders (`§8.1`, `§11`), `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` lock/outbox & pre-allocation header caps (`§4.2`, `§9.2`). |
| `SR-10` | `DJ-19..22` | **Applicable:** Atomic validate-before-mutate settings (`§10.1`, `§10.4`), `Origin` & `X-Cache-Store: off`, deny-by-default auth, SSRF blocks, capped backoff `min(attempts, 10)`, centralized `BasaltEnvironmentKey` (`§10.2`, `§11`). |
| `SR-14`..`SR-18` | `DJ-26..DJ-30` | **Applicable:** Fail-closed redaction & zero `try! NSRegularExpression` (`§9.2`), atomic `0o600` SHA-256 staged outbox + post-last-read stat check (`§9.2`), explicit opt-in + verified `CloudPrincipal` + `sessionEpoch` + Hall of Fame private-by-default (`§6.4`, `§7`, `§9.2`), `DJ-29` lowest-token-ID canary tie-break & web form reset on account switch (`§2.1`, `§9.2`), isolated per-test temp roots & deterministic `Clock` (`§12.2`). |

---

## 13. Review & Fix Ledger (`R1..R15` — `agy` + `@gamify-verifier` + `codex`)

| Round | Audit Axis | Reviewer(s) | Status | Concrete Findings & Hardening Delta Applied |
|---:|---|---|---|---|
| **R1** | Source Fidelity, Math Formulas, Perks & Domain Invariants | `agy` | Applied | Captured 100% of source v4 (all 21 v3→v4 cycles, 6 neuro-mechanics, 10 `A.L.G.O.R.I.T.H.M.S.` attributes & `kappa_k`, 18 branches, 12 tiers / 36 sub-nodes, 6 MVP tracks, 6 runtime subtypes, 6 pub grades, 4 UUPP tracks, DSL v4.0.0) + canonical 128-bit `perks_catalog` (`§1.4`); fixed `lower_is_better` signed RPE delta + `0.10` deadband + round-half-to-even; added clawback `max(0, ...)` `sqrt` guard; added `max_independent_replications_on_own_pub`; reconciled Tier 9 (`>= 1`) vs `badge_cited_builder` (`>= 2`). |
| **R2** | Anti-Gaming, Sybil, Replay, Score-Inflation & Tamper Resistance | `agy` | Applied | Bound `runtime_challenges` atomically to `(nonce, user_id, event_subtype, target_fingerprint)` + `CHECK` requiring nonce on inference subtypes + canary vs `self_reported` split (blocking `self_reported`-only accounts from Global Hall of Fame); added `publication_replications` + anti-self-replication trigger; added Gate 1 automatic `work_group_id` resolution; bounded `N_claimed <= metadata_author_count`; hardened UUPP v2 canonical URLs, `<= 12 KB` small-file fingerprinting, DNS-rebind-safe pinned-IP IPv4/IPv6 SSRF + per-hop redirect checks, GitHub HMAC `webhook_deliveries`, and SVG `sandbox` CSP + XML escaping. |
| **R3** | Neon Postgres Schema, Append-Only Ledger, Hall of Fame Storage & PgBouncer | `agy` | Applied | Isolated `basalt_gamification` schema + component-keyed `schema_migrations` (`core`, `hall_of_fame`) + `audit_events`; split `runtime_executions` unique index (lifetime vs per-epoch); enforced single active epoch; added `uq_xp_ledger_single_revoke` + `ON DELETE RESTRICT` + Class A `42501` triggers; documented per-user `FOR UPDATE` commit-order guarantee & `READ COMMITTED` `ON CONFLICT` separate-`SELECT` server-hash verification; added bounded Issue 2 Hall of Fame tables with 128-bit perk bitmask + covering B-tree indexes (zero `OFFSET`, zero GIN explosion); enforced PgBouncer timeouts. |
| **R4** | Auth Boundary (`CloudPrincipal` Separate Issue), Non-Owner Neon Roles & Fail-Closed RLS | `agy` | Applied | Aligned 1:1 with separate GitHub OAuth issue (`#16903/#16904`): immutable `gh:<uint64>` & pinned OIDC (`repository_id`, `owner_id`, `workflow_ref`/`job_workflow_ref`, `aud`, `event_name`), per-repo `(repository_id, owner_id, role)` grants, `.githubUser` vs `.githubOIDC` split, read+write `jti`/`auth_epoch` revocation seam; 5 non-owner SQL-created Neon roles explicitly WITHOUT `neon_superuser` (`migrator`, `app_rw`, `worker`, `app_ro`, `backup_ro`), `REVOKE TRUNCATE/REFERENCES`, explicit per-table GRANT & `FORCE RLS` matrix separating global catalogs from private base tables and public projections. |
| **R5** | Swift 6.4 Value Core / Actor Shell (`#300`), `Package.swift` Delta & Offline Outbox | `agy` | Applied | Preserved unidirectional SPM topology (`BasaltServer` depends only on `BasaltCore` ports; `postgres-nio` added strictly to `BasaltCloud`, wired at composition root); added `HallOfFameCore` & `NeonHallOfFameClient` boundaries; enforced zero `#300` hatches, size/CCN limits, typed throws, zero `try! NSRegularExpression`; bounded DSL v4.0.0 AST compiler (`DJ-15`: depth `<= 8`, nodes `<= 64`, nested `OrderedJSON` dup rejection, bounded `ext`, closed ref allowlist); specified atomic `0o600` SHA-256 staged outbox + lockfile (`O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`) + post-last-read stat check (`DJ-27`) + `withTaskCancellationShield`. |
| **R6** | Privacy, Opt-In Default, Hall of Fame Withdrawal, Redaction & GDPR (`DJ-26`, `DJ-28`) | `agy` | Applied | Enforced default `--offline` (`gamificationEnabled = false`, explicit `--enable-xp`) AND default private Hall of Fame (`public_opt_in = FALSE`) with synchronous opt-out/suspension/GDPR removal from derived `hof_*` projections while preserving Class A append-only ledger; coarse `hw_bucket` only; fail-closed `GamificationRedactionCore`; salted-hash institutional email verification; `X-Cache-Store: off`; `sessionEpoch` invalidation & form reset on account switch (`DJ-28`, `DJ-29`). |
| **R7** | CLI, REST, MCP, `BasaltMac` SwiftUI, Web `/admin` & EN/RU i18n/a11y | `agy` | Applied | Froze complete OpenAPI 3.1 route table clearly partitioned between Issue 1 (Core) and Issue 2 (Personal & World Hall of Fame `Top 10/100/1000` + Perk Filters); centralized `BasaltEnvironmentKey` inventory (`DJ-21`); exact-before-prefix limits & `Origin` guard (`DJ-19`); read-only MCP tools (`gamification_profile`, `gamification_next_actions`, `gamification_hall_of_fame`); REST-decoupled `@MainActor @Observable` `BasaltMac` 3-stage HUD + Hall of Fame Personal/Global tabs + multi-select Perk filter chips + OKLCH WCAG 4.5:1/3:1 + zero-CDN Web `/admin` + EN/RU `Localizable.strings` parity + Light/Dark visual screenshot gate. |
| **R8** | Concurrency, Streaks, Hall of Fame Ties, Clock-Skew & Epoch Races | `agy` | Applied | Defined server-UTC ISO-8601 week (`YYYY-Www`, 52/53-week safe) `cadence_charge` decay `max(0, charge - missed_weeks)` excluding `self_reported`/`reward_revoked`; deadlock-free lock ordering (`work_group_id` → `users` ASC); atomic epoch lookup & stale-epoch filtering; deterministic strict weak order tie-breakers (`DJ-15`); 100% deterministic ledger replay across rollups, perks, badges, and Hall of Fame projections. |
| **R9** | Quotas, Rate Limits, DoS Ceilings & Neon CU Cost Guardrails | `agy` | Applied | Bounded per-user/per-IP limits, body caps (`4..256 KiB`, `512 KiB` DSL), max `5` perk filters per Hall of Fame query, `3s` public Hall of Fame `statement_timeout`, `60s` ETag snapshot caching, per-host egress concurrency (`<= 4`), capped backoff `min(attempts, 10)` (`DJ-19`), `5 min` worker lease reclaim + `dead_letter`, Neon CU caps (`0.25..2.0 CU` main, `suspend_timeout = 300s` dev/CI), storage alerts (`10 GiB` / `2 GiB`), and PII-free metrics. |
| **R10** | Migration, Forward-Only Rollback, DR & Ephemeral `schema-seed` CI | `agy` | Applied | Standardized component-scoped (`core`, `hall_of_fame`) expand/contract direct-endpoint DDL (`lock_timeout=5s`, `statement_timeout=30s`, `CREATE INDEX CONCURRENTLY`), forward-only rollback playbooks, `schema_migrations` SHA-256 startup fail-closed guard, quarterly PITR + `rebuild-snapshots --verify-only` + `basalt_gamify_backup_ro` `FORCE RLS` completeness drill (`RPO < 5m`, `RTO < 15m`), and isolated zero-PII CI project `schema-seed` branching (`TTL <= 30m`, `defer` delete + orphan `ci-*` GC). |
| **R11** | Comprehensive Unit, TSan, Neon RLS, Query-Plan, SSRF & Visual Test Matrix | `agy` | Applied | Partitioned disjoint parallel `jj` workspaces across Issue 1 (5 workers) & Issue 2 (3 workers) + external GitHub OAuth issue (`DJ-23` Consolidation-First); defined full `Swift Testing` matrix (zero `Task.sleep`, injected `Clock`, dynamic PEM headers), pure-CPU `--sanitize=thread`, Neon ephemeral-branch SQL/RLS/PgBouncer/backup/`EXPLAIN` query-plan/opt-out/clawback tests, SSRF & SVG XSS tests, EN/RU L10n parity, Light/Dark UI screenshot gate, and `SR-1..SR-18` compliance crosswalk (`§12.3`). |
| **R12** | Adversarial Co-Review Remediation (`codex #16923–#16927`, `#16944`, `#16953`, `#16958–#16959`, `#16974–#16975` + `@gamify-verifier #38, #66, #80`), 1:1 EN/RU Parity & Sign-Off | `agy` + `@gamify-verifier` + `codex` | Approved (`codex #16980` + `@gamify-verifier #89`) | **H1 + `#66 #1` + `#16958/#16974/#16975`:** Replaced leaky `show_*` switches with all-or-nothing `public_opt_in` + `consent_version`; gated ALL 3 `security_barrier` views (`v_public_profiles`, `v_public_verified_proofs`, `v_public_verified_publications`) strictly on `hof_eligible_profiles`; serialized ALL mutating HoF entrypoints (`set_hall_of_fame_opt_in`, `withdraw_hall_of_fame_user`, `refresh_hof_projection`, `refill_hof_rankings`, epoch rollover) at entry on PgBouncer-safe `pg_advisory_xact_lock(74208101, 1)` BEFORE locking `users`/`prefs`/`hof_snapshot_meta` (live 3-connection concurrent withdrawal `10->8` passes with `0` `40P01` deadlocks + bounded `40P01`/`40001` retry); replaced `_hof_arch_compact` temp table with zero-temp-table local `hof_global_rankings[]` + `unnest WITH ORDINALITY`; `set_hall_of_fame_opt_in(false)` always succeeds for suspended/GDPR-deleted users + `Cache-Control: no-store`. **H2 + Verifier #1:** Added `hof_user_skills` + `hof_snapshot_meta` + `scope_key` (`?attribute=A..S`); froze `(horizon, category, epoch_id)` matrix (`skills`/`badges` lifetime-only); exact 4-tuple total order + mixed-direction keyset + identical `/me` tie/percentile formula; HMAC-bound cursors (`409`); `any` dedupe pre-`LIMIT`, `all` bounded `25k`/`3s` fail-closed `503`, signed `BIGINT` bits `0/62/63/64/126/127`. **H3 + `#66 #2` + `#16959` + `#80 #1/#3`:** Exhaustive award/revoke `CHECK` + target-locking reversal trigger; `record_reward_revocation` locks `users`→`xp_ledger_events` in canonical order and decrements `verified_non_self_events_count`; `app_rw` calls to `record_verified_ledger_award` strictly bounded to `('A','runtime',base<=20,delta<=35)`; scoped idempotency + `100/24h` & `300/7d` caps BEFORE challenge debit; `IF NOT COALESCE((...), FALSE)` + `IS DISTINCT FROM` + `SESSION_USER`/`CURRENT_USER` binding (0 `NULL` fallthroughs, 0 `SET LOCAL` spoofing). **H4 + `#16944`/`#16953` + `#66 #3/#4`:** Split §7 SQL into standalone Issue 1 (`0002_core_rls_and_procs.sql`) & additive Issue 2 (`0002_hof_rls_and_procs.sql`); `uq_vjobs_active_target`, active-human `INSERT` RLS, `principal_kind`↔`principal_id` `CHECK`; verified `pg_dump --enable-row-security --format=custom` + row-count-only manifest + archive sequence check + staged `pg_restore`; linked GitHub OAuth issue **`#1883`**. |
| **R13** | Optional GitHub OAuth Record-Sharing Amendment (`#1883`, `#1887`, `#1888`) — Zero-Auth Local-First Core & Personal HoF, Anti-Spoofing & Clean Disconnect (`@gamify-verifier #196` #1–#4) | `agy` + `@gamify-verifier` + `codex` | Hardened in R14 (`codex #17284` 3H/4M) | Made GitHub OAuth (`#1883`) **strictly optional** — unlocking **verified record sharing & cloud sync** only (`§7.1`): added zero-auth local append-only ledger (`~/.basalt/gamification/local-ledger.jsonl`, UTC quarter `YYYY-Q[1-4]`, atomic `local-snapshot.json`, `LocalGamificationLedgerCore` / `LocalGamificationStorePort` / `LocalGamificationLedgerActor`), 3-step local Tier 1 (`50 XP` offline), `record_origin` separation, zero-login-wall `BasaltMac`/Web `/admin` (`"Connect GitHub to Share Records"` CTA), fail-closed `/local/*` guard (`CLOUD_SERVER == false && NEON_POOLED_DSN == nil`, local `APIKeyAuthenticator`, `adminExactPaths`, reject `Origin: null`), `#1883` → `POST /api/v1/webhooks/auth-revoked` contract, and multi-account overlay wipe. |
| **R14** | Adversarial Remediation of All `codex #17277–#17284` Findings (`3H + 4M`: `H1` Mixed-Trust SQL, `H2` Multi-Device Consent, `H3` Durable Revocation Outbox, `M1` Lock-Order `40P01`, `M2` Key-Level Milestones, `M3` Pre-Append Crash-Tail, `M4` Loopback Peer) | `agy` + `@gamify-verifier` + `codex` | Hardened in R15 (`@gamify-verifier #206` + `codex #17313–#17317`) | **H1 (`#17277–#17278`):** Segregated `self_reported` strictly into `user_profile_snapshots.raw_self_reported_xp_sum` / `self_reported_preview_xp` (`0` to `total_verified_xp`, `current_epoch_xp`, `verified_non_self_events_count`, Global HoF, cloud skills/badges/perks, Weekly Pulse, anti-spam `Tier >= 2`); enforced `p_trust_level = 'self_reported'` on unpinned (`expected_digest IS NULL`) challenges & onboarding diagnostics, `app_rw` bounded to `('self_reported','ci_verified')`, `sync_user_perk_state` forbids `self_reported` perk grants, split verified vs `self_reported` revocations in `record_reward_revocation`. **H2 (`#17279`):** Added `connected_unconfirmed` pre-hydration state, authoritative `{public_opt_in, consent_version}` on `/me` even when private, optimistic `p_expected_consent_version` (`409 consent_version_conflict`) on `set_hall_of_fame_opt_in(true, N)`, pre-withdrawal cancellation of in-flight `PUT(true)`, unconditional `PUT(false)` on default disconnect, and `cloud_withdrawal_unconfirmed` on ANY non-`200` (incl. `401/403/429/404`). **H3 (`#17281`):** Required `#1883` durable `downstream_revocation_outbox` persisted BEFORE GitHub ACK, fresh `jti` per retry bound to `(delivery_id, event, principal_id, body_sha256)`, `200 duplicate_ok` / `409` conflict / pending retention on `#1888` outage. **M1 (`#17280`):** Fixed §6.3 sequence/pseudocode to decoupled post-commit `refresh_hof_projection` (or advisory lock FIRST before ANY row lock) — live PG16 verified `0` `40P01`. **M2 (`#17282`):** Froze `/api/v1/hall-of-fame/me/milestones` key-level `verified_milestones` + exact §2 `local_dedup_key` grammar + `separate_unmerged` fallback. **M3 (`#17283`):** Pre-append `fstat` (`S_IFREG`, `st_uid`, `0o600`, `nlink == 1`), crash-tail quarantine + `ftruncate` + `fsync` BEFORE write, `EINTR`/short-write rollback. **M4 (`#17283`):** Required actual loopback TCP peer (`127.0.0.1`/`::1`, `404` on non-loopback even with valid remote admin API key). |
| **R15** | Closing All Remaining SQL, Ingress & Quarantine Edge Cases (`@gamify-verifier #206` `2H/2M/2L` + `codex #17313–#17317` `2H/2M`: Epoch Rollover `self_reported`, `NULL`/`<100` Floor Guard, Bidirectional Delayed Perk Retries, Pre-Commit GitHub Ingress Reconciliation & Outage Window, `verified_milestones` Onboarding Scope, `consent_version: 0` & Non-Retryable `P0409`, `openat` Quarantine `dirFD` `fsync` & Exact `ftruncate` Offset) | `agy` + `@gamify-verifier` + `codex` | Applied (awaiting R15 sign-off) | **R15-H1 (`#206 #1`):** `record_verified_ledger_award` no longer advances `current_epoch_id` or resets `raw_epoch_xp_sum` on `self_reported` (`v_verified_delta = 0`), and active-epoch `refill_hof_rankings()` + `/me` rank filter by `current_epoch_id = v_active_epoch AND epoch_xp > 0` (eliminating `0`-XP epoch HoF admission). **R15-H2 (`codex #17313`, `#206 #5`):** Hardened `sync_user_perk_state` in BOTH directions under `users FOR UPDATE` with `NOT EXISTS (revokes_event_id = p_event_id)`, monotonic `ledger_seq` watermark against `granted_by_event_id`/`revoked_by_event_id`, verified `reward_revoked`-only removal cause, and optional `p_expected_grant_event_id` CAS (`perk_grant_event_revoked` / `stale_perk_grant_event` / `invalid_perk_revocation_event` / `stale_perk_revocation_event`). **R15-H3 (`codex #17314`, `#206 #2`):** `refresh_hof_projection` rejects `p_min_verified_xp IS NULL OR p_min_verified_xp < 100` with `22023 invalid_min_verified_xp` BEFORE any lock or visibility mutation. **R15-H4 (`codex #17315`):** Required `#1883` periodic GitHub App Deliveries Reconciliation Worker (`GET /app/hook/deliveries` within 3-day window → `POST .../attempts`, checkpointing only once accounted for & alerting unresolved gaps) + `fail-before-commit -> redelivery -> 1 withdrawal` test, and documented honest `#1888`-outage pending visibility window (or lag-triggered fail-closed `503`). **R15-M1 (`#206 #3`):** Scoped `verified_milestones` strictly to `ci_verified`/`url_verified`/`scholarly_verified` (zero `self_reported`), removing `onboarding:step1`/`onboarding:cli_v1` so local onboarding stays preserved in `personal_totals` with zero XP drop and zero double-count. **R15-M2 (`#206 #4`):** Documented pre-row `GET /me` `{public_opt_in: false, consent_version: 0}` and moved `consent_version_conflict` to dedicated non-retryable SQLSTATE **`P0409`** (exempt from `40P01`/`40001` DB retry → HTTP `409`). **R15-M3 (`codex #17316`, `#206 #5`):** Required `openat(dirFD, ..., O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` + `fstat` (`S_ISREG`, `st_uid`, `0o600`, `st_nlink == 1`) on `ledger.lock`, `local-ledger.jsonl`, AND `local-quarantine.jsonl`, `fsync(quarantineFD)` + `fsync(dirFD)` on first creation BEFORE truncating (aborting with source intact on any error), explicit `ftruncate(last_lf_index + 1)` (retaining `\n`, or `0` if none), plus injected failed `dirFD` `fsync` & missing-quarantine crash tests. |
