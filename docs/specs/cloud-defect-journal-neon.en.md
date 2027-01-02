# Specification: Cloud Defect Journal (DJ) & Skill Recursive Improvement Store on Neon Postgres

- **Status:** Revision R12-Approved (Rounds R1–R12 verified & cleared against `codex #16895`, `#16902..#16906`, `#16908`, `#16913..#16916`, `#16944`, `#16953`, `#16957`, and `@spec-verifier #11`/`#29`/`#44`/`#58`/`#65`)
- **Language Pair:** English (`docs/specs/cloud-defect-journal-neon.en.md`) ↔ Russian (`docs/specs/cloud-defect-journal-neon.ru.md`)
- **Storage Backend:** Neon Serverless PostgreSQL (`PostgreSQL 17`, pooled + direct migration endpoints; isolated zero-PII CI Neon project with ephemeral `schema-seed` branching)
- **Authentication & Access Control Boundary:** Decoupled GitHub OAuth / OIDC & RBAC service (tracked in a **separate GitHub issue** — Issue B; consumed here strictly via the narrow `CloudPrincipal` / `RepoGrant` / `CloudPrincipalVerifier` / `AuthSessionRevocationOracle` contracts)
- **Compliance Baseline:** Swift 6.4 (`swift-tools-version: 6.4`, strict Swift 6 concurrency, `#300` value core / actor shell), `DJ-1..DJ-30`, `SR-1..SR-18`, `.claude/skills/skill-recursive-improve/SKILL.md`

---

## 1. Purpose, Non-Goals & Scope Boundary

### 1.1 Problem Statement
Today, Basalt's Defect Journal (`.basalt/defect-journal.jsonl`, `1,179+` entries) and recursive skill-improvement artifacts (frozen evaluation fixtures, sealed withheld-variant commitments, per-round `verify_skill_integrity.py` audits, peer verdicts) live strictly on individual developer Macs. That creates four structural gaps:
1. Cross-machine agents and contributors (`agy`, `codex`, `claude`, CI runners, external maintainers) cannot query verified historical defect patterns or prevent recurrences without manually transferring local files.
2. Skill recursive-improvement rounds lack a durable, tamper-evident ledger tying each skill edit back to immutable DJ evidence, frozen pre-edit baselines, one-shot sealed withheld evaluations, and independent peer verdicts.
3. Local JSONL append files have no concurrent multi-writer ordering, commit-ordered change propagation, transactional idempotency, or row-level principal attribution.
4. Without a strict client + server sanitization boundary before persistence, syncing local developer diagnostics to any shared store risks leaking local file paths, credentials, tokens, session cookies, or raw private logs.

### 1.2 In Scope (Issue A — Neon DJ & Skill Recursive Improvement Store)
1. **Append-Only Cloud Defect Journal Ledger** on **Neon Postgres** (`schema_migrations`, `repo_registry`, `dj_rules_catalog`, `dj_repo_cursors`, `dj_entries`, `dj_entry_amendments`, `dj_repo_change_feed`, `audit_events`, and `security_barrier` view `v_dj_entries_effective`) with commit-ordered per-repo change feeds, convergent server-recomputed idempotency keys, immutable `(repo_id, owner_id)` tenancy, composite foreign keys, and strict non-mutation of historical entries.
2. **Skill Recursive Improvement & Eval Artifact Store** on **Neon Postgres** (`skill_improvement_runs`, `skill_run_evidence`, `skill_eval_fixtures`, `skill_improvement_rounds`, `skill_peer_verdicts`, and `security_barrier` view `v_skill_eval_fixtures_public`) enforcing every invariant of `.claude/skills/skill-recursive-improve/SKILL.md` and `verify_skill_integrity.py` at both database and Swift value-core layers.
3. **Offline-First Local-to-Cloud Sync Engine (Swift 6.4)** preserving `.basalt/defect-journal.jsonl` as the zero-latency local source of truth, storing local sync/quarantine/lock state exclusively inside already-gitignored `.basalt/defect-journal/`, and staging sanitized deltas through an explicit opt-in outbox with deterministic fail-closed redaction before any byte leaves the host.
4. **CLI, REST, and MCP Surfaces** (`basalt dj import|sync|query|verify-ledger`, `basalt skills-improve ...`, `POST/GET /v1/dj/...`, `POST/GET/PATCH /v1/skills/improve/...`, read-only MCP query tools) behind deny-by-default auth and `DJ-14..DJ-30` hardening, with **zero direct DB credentials or raw SQL exposed to CLIs/clients**.
5. **Neon Serverless Operational Architecture:** Pooled vs direct connection topology, zero-downtime Expand/Contract migrations, forward-only rollback playbooks, isolated zero-PII CI Neon project with ephemeral `schema-seed` branching and orphan GC, least-privilege SQL non-owner roles without `neon_superuser` or `BYPASSRLS`, Row-Level Security (RLS), per-principal/per-repo quotas & DoS bounds, PITR restore drills, and hard compute/storage cost ceilings.

### 1.3 Strictly Out of Scope (Separate GitHub Issue B — `#1883`)
- **GitHub OAuth / OIDC Login, Device Flow, Web Callback, Session/JWT Minting, GitHub App Webhook Role Sync, Full GitHub Actions OIDC Claim Verification, Token Refresh & Revocation Storage (`basalt_auth.*`)** are specified and tracked in a **strictly separate GitHub issue** (`Issue B`, `#1883`: `feat(auth,neon): GitHub OAuth/OIDC access, RBAC, token minting & RLS principal binding`).
- Issue B (`#1883`) is ALSO consumed as a **strictly optional** record-sharing & cloud-sync identity boundary by **Basalt Gamification (`#1887`) & Personal/Global Hall of Fame (`#1888`)** (`docs/specs/basalt-gamification.{en,ru}.md`), issuing isolated single-audience JWTs (`aud == "basalt-cloud-dj"` vs `aud == "basalt-gamification"`), running a periodic **GitHub App Webhook Deliveries Reconciliation Worker** (`GET /app/hook/deliveries` → `POST /app/hook/deliveries/{delivery_id}/attempts` within GitHub's 3-day window, checkpointing only once accounted for and alerting unresolved gaps so pre-commit timeouts/`503`s/rollbacks are never dropped!), persisting a durable `basalt_auth.downstream_revocation_outbox` row alongside `principal_revocations` **BEFORE ACKing GitHub** on `github_app_authorization.revoked`, and delivering bounded retries with fresh `jti` bound to `(delivery_id, event, principal_id, body_sha256)` (`aud == "basalt-gamification-revocation-hook"`, `TTL <= 60s`) to Gamification's `POST /api/v1/webhooks/auth-revoked` (resolving `principal_id = 'gh:' || sender.id`, retaining pending rows & alerting lag during `#1888` outage) to withdraw Global Hall of Fame listings without ever blocking zero-auth local gamification or Personal Records.
- Issue A depends **only** on the narrow verified-principal and read-only revocation contracts (§4, §12.1) and never receives, persists, or logs raw GitHub OAuth tokens, client secrets, or refresh tokens.
- Raw private prompt logs, model weights, sealed benchmark datasets (`frozen_test*`, `frozen_all*`, `13089*`), and unredacted local host telemetry MUST NEVER enter Neon.

---

## 2. Architecture, Target Topology & Swift 6.4 Boundary Map (`swift-64-architecture`, `#300`)

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Local Host (macOS / Linux) — ZERO direct Neon DB credentials on client!    │
│  .basalt/defect-journal.jsonl                (gitignored, local truth)     │
│  .basalt/defect-journal/sync-state.json      (gitignored, 0o600 outbox)    │
│  .basalt/defect-journal/import-quarantine.json (gitignored, 0o600 local)   │
│  .basalt/defect-journal/sync.lock            (gitignored, 0o600 lock)      │
│        │                                                                   │
│        ▼ (opt-in explicit sync only, never silent background upload)       │
│  Sources/BasaltCore/CloudDJ/ (Pure Sendable Value Core — ZERO await/I/O)   │
│   ├─ CloudPrincipal + PrincipalKind + RepoGrant + CloudDJRole + Config     │
│   ├─ CloudDJRedactionCore      (extends SecretRedactor, fail-closed)       │
│   ├─ CloudDJEntryCore          (frozen NFC canonical digest & key)         │
│   ├─ SkillImproveLedgerCore    (round state machine, stopping rules)       │
│   ├─ CloudDJOutboxReducer      (pure reducer, epoch/change_seq cursor)     │
│   ├─ CloudDJCircuitBreakerCore (pure Closed/Open/Half-Open state machine)  │
│   └─ Protocols: CloudDJStore, CloudDJTransport, CloudPrincipalVerifier,    │
│                 AuthSessionRevocationOracle, StaticTestPrincipalVerifier   │
│        │                                                                   │
│        ▼ (narrow Sendable protocols — ZERO BasaltServer -> BasaltCloud)    │
│  Sources/BasaltCloud/CloudDJ/ (Thin Actor Shell — ONE owner per state)     │
│   ├─ CloudDJSyncActor          (HTTPS REST sync, backoff, cancel shield)   │
│   └─ NeonLedgerClient          (server-side only; PostgresNIO TLS 1.3)     │
│  Sources/BasaltServer/ (Consumes `some CloudDJStore?` via BasaltCore)      │
│   ├─ REST/CloudDJController.swift (Hummingbird REST, OrderedJSON, Origin)  │
│   └─ MCP/MCPServer+CloudDJ.swift  (read-only MCP tools by default)         │
│  Sources/BasaltCLI/DJCloudCommand.swift (HTTPS client + server wiring)     │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ HTTPS TLS 1.3 + Short-Lived JWT
                                    │ (minted by Separate Issue B)
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Trusted Server Tier -> Neon Serverless Postgres (PostgreSQL 17)            │
│  ├─ Auth Boundary (Issue B): CloudPrincipal + Revocation on GET & POST     │
│  ├─ Append-Only DJ + Commit-Ordered Change Feed + Composite FKs + Audit    │
│  └─ Skill Recursive-Improve Ledger + Sealed Withheld Commitments + RLS     │
└────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 `Package.swift` Delta, Target Topology & Ownership (`SR-2`, `SR-5`)
- **Zero-Coupling Target Topology (Verified Against `Package.swift`):**
  - `BasaltCore` keeps **zero new third-party dependencies**. All Cloud DJ domain value types, pure reducers, `SecretRedactor` extensions, `BasaltEnvironmentKey` additions, and narrow protocols (`CloudDJStore`, `CloudDJTransport`, `CloudPrincipalVerifier`, `AuthSessionRevocationOracle`) live in `Sources/BasaltCore/CloudDJ/`.
  - `BasaltServer` depends ONLY on `BasaltCore` (zero new `BasaltServer -> BasaltCloud` dependency edge!). `CloudDJController` and `MCPServer+CloudDJ` receive `some CloudDJStore?` (SE-0521 natural optional opaque type) and `some CloudPrincipalVerifier?` from the `BasaltCLI` server composition root (which already depends on both `BasaltCloud` and `BasaltServer`).
  - `BasaltCloud` adds one pinned PostgreSQL wire-protocol dependency: `postgres-nio` (`https://github.com/vapor/postgres-nio.git`, exact Swift 6 strict-concurrency release pinned in `Package.swift` and verified for SE-0509 SBOM compatibility). Wire protocol over TLS 1.3 (`sslmode=verify-full`) is used strictly inside the trusted server tier (`NeonLedgerClient`), providing full PostgreSQL 17 interactive transactions (`BEGIN`, `SET LOCAL`, `SELECT ... FOR UPDATE`, `SAVEPOINT`, separate-statement `ON CONFLICT` reads, `COMMIT`) identically against local Postgres and Neon.
  - **No Shared DB Role on Developer Laptops:** Developer `basalt dj` / `basalt skills-improve` CLIs communicate exclusively over HTTPS TLS 1.3 with the authenticated Cloud DJ REST API using short-lived user JWTs; `basalt_app_rw` / `basalt_app_ro` DB credentials live ONLY in the server tier.
- **Reuse Existing Basalt Primitives (`ponytail`, `DJ-2`):**
  - Environment variables MUST register in `BasaltEnvironmentKey` inside `Sources/BasaltCore/Config/BasaltEnvironment.swift` (`isSecret == true` on all DB URLs/secrets; zero scattered `ProcessInfo.processInfo.environment` reads per `DJ-21`).
  - Secret scrubbing MUST extend `Sources/BasaltCore/SecretRedactor.swift` (which already covers PEM, `hf_*`, `gh*_*`, `github_pat_*`, `sk-*`, AWS, Bearer, `Authorization`, cookies, JWT, and fallible regex compilation — zero `try! NSRegularExpression` per `DJ-26`).
  - HTTP hardening MUST reuse `OrderedJSON` (`Sources/BasaltCore/OrderedJSON+Fields.swift`), `APIKeyAuthenticator`, `JSONNestingLimitMiddleware`, `RateLimitMiddleware`, `RequestGuardMiddleware`, and `RetryAfterMiddleware` (`Sources/BasaltServer/REST/Middleware/`).
- **Size & Concurrency Discipline (`#300`):**
  - `<= 200` LOC per type body, `<= 150` per extension, `<= 60` LOC and CCN `<= 15` per function, `<= 600` LOC per file, zero comments in Swift, typed throws `throws(CloudDJError)` in value core.
  - Zero new concurrency hatches: no `NSLock`, no `@unchecked Sendable`, no `nonisolated(unsafe)`, no `DispatchQueue`, no `Task.detached`.
  - Every post-`await` actor mutation re-validates monotonic `sessionEpoch` and `principalID` (`DJ-6`, `DJ-28`).

---

## 3. Neon Postgres Storage Design & SQL Schema (`PostgreSQL 17`)

### 3.1 Connection Endpoints & Protocol Invariants
1. **Pooled Endpoint (`-pooler` / PgBouncer Transaction Mode):**
   - Used exclusively by trusted server runtime roles (`basalt_app_rw`, `basalt_app_ro`).
   - **Prohibits** session-level `SET`, temporary tables, and `LISTEN/NOTIFY`. Note per Neon connection-pooling documentation (`neon.com/docs/connect/connection-pooling`), Neon's PgBouncer pooler supports protocol-level extended prepared statements; `NeonLedgerClient` deliberately chooses unnamed/bound extended queries without cross-transaction prepared-statement caching for portability across all PgBouncer versions.
   - Every transaction binds tenant/principal context as statement #1 via `SET LOCAL` inside `BEGIN ... COMMIT`.
2. **Cold-Start & Timeout Budgets:**
   - Neon scale-to-zero wake tolerance: `connect_timeout = 5s`.
   - Per-transaction guardrails: `SET LOCAL statement_timeout = '10s'`, `SET LOCAL lock_timeout = '3s'`, and role-level `idle_in_transaction_session_timeout = '15s'`.
3. **Direct Endpoint (Non-Pooled):**
   - Used strictly by `basalt_migrator` (versioned DDL & catalog-sync migrations with `lock_timeout = '5s'`, `statement_timeout = '30s'`, `CREATE INDEX CONCURRENTLY`) and `basalt_backup_ro` (PITR restore verification and daily logical `pg_dump` checks).

### 3.2 Complete SQL Schema (`PostgreSQL 17`)

```sql
CREATE SCHEMA IF NOT EXISTS basalt_dj;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON SCHEMA basalt_dj FROM PUBLIC;

-- 0. Migration Integrity & Compatibility Ledger (global metadata; migrator-write only)
CREATE TABLE basalt_dj.schema_migrations (
    version                  INTEGER PRIMARY KEY CHECK (version >= 1),
    migration_sha256         TEXT NOT NULL CHECK (migration_sha256 ~ '^[0-9a-f]{64}$'),
    min_compatible_app_ver   INTEGER NOT NULL CHECK (min_compatible_app_ver >= 1 AND min_compatible_app_ver <= version),
    applied_at               TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Helpers: safe 1D non-null array validators (short-circuit array_ndims BEFORE array_position; H3)
CREATE OR REPLACE FUNCTION basalt_dj.valid_slug_array(slugs TEXT[])
RETURNS BOOLEAN
LANGUAGE sql
IMMUTABLE
STRICT
AS $$
    SELECT CASE
        WHEN cardinality(slugs) = 0 THEN true
        WHEN array_ndims(slugs) IS DISTINCT FROM 1 THEN false
        ELSE array_position(slugs, NULL) IS NULL
         AND cardinality(slugs) <= 32
         AND NOT EXISTS (
             SELECT 1
             FROM unnest(slugs) AS s
             WHERE octet_length(s) NOT BETWEEN 3 AND 200
                OR s !~ '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$'
         )
    END;
$$;

CREATE OR REPLACE FUNCTION basalt_dj.valid_stage_array(stages TEXT[])
RETURNS BOOLEAN
LANGUAGE sql
IMMUTABLE
STRICT
AS $$
    SELECT CASE
        WHEN array_ndims(stages) IS DISTINCT FROM 1 THEN false
        ELSE array_position(stages, NULL) IS NULL
         AND cardinality(stages) BETWEEN 1 AND 8
         AND NOT EXISTS (
             SELECT 1
             FROM unnest(stages) AS s
             WHERE s NOT IN ('spec-review','code-review','post-model','test-methods','audit')
         )
    END;
$$;

-- Allows literal '+' in Swift extension filenames (verified 6,736/6,736 tracked Basalt paths pass; H3)
CREATE OR REPLACE FUNCTION basalt_dj.valid_repo_files(files TEXT[])
RETURNS BOOLEAN
LANGUAGE sql
IMMUTABLE
STRICT
AS $$
    SELECT CASE
        WHEN array_ndims(files) IS DISTINCT FROM 1 THEN false
        ELSE array_position(files, NULL) IS NULL
         AND cardinality(files) BETWEEN 1 AND 64
         AND COALESCE((SELECT sum(octet_length(f)) FROM unnest(files) AS f), 0) <= 8192
         AND NOT EXISTS (
             SELECT 1
             FROM unnest(files) AS f
             WHERE octet_length(f) NOT BETWEEN 1 AND 256
                OR f !~ '^[A-Za-z0-9._+-]+(/[A-Za-z0-9._+-]+)*$'
                OR f ~ '(^|/)\.\.?(/|$)'
         )
    END;
$$;

CREATE OR REPLACE FUNCTION basalt_dj.dj_entry_text_bytes(
    p_title      TEXT,
    p_files      TEXT[],
    p_problem    TEXT,
    p_fix        TEXT,
    p_root_cause TEXT,
    p_prevention TEXT
)
RETURNS INTEGER
LANGUAGE sql
IMMUTABLE
STRICT
AS $$
    SELECT octet_length(p_title)
         + octet_length(p_problem)
         + octet_length(p_fix)
         + octet_length(p_root_cause)
         + octet_length(p_prevention)
         + COALESCE((SELECT sum(octet_length(f))::integer FROM unnest(p_files) AS f), 0);
$$;

-- 1. Immutable-ID Repository Registry (binds repo_id + owner_id + transfer isolation; R7/H1)
CREATE TABLE basalt_dj.repo_registry (
    repo_id                        BIGINT PRIMARY KEY CHECK (repo_id > 0),
    owner_id                       BIGINT NOT NULL CHECK (owner_id > 0),
    current_slug                   TEXT NOT NULL UNIQUE CHECK (octet_length(current_slug) BETWEEN 3 AND 200 AND current_slug ~ '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$'),
    previous_slugs                 TEXT[] NOT NULL DEFAULT '{}'::text[] CHECK (basalt_dj.valid_slug_array(previous_slugs)),
    status                         TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','archived','transferred','suspended')),
    transferred_at                 TIMESTAMPTZ,
    pre_transfer_access_authorized BOOLEAN NOT NULL DEFAULT false,
    created_at                     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at                     TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (status <> 'transferred' OR transferred_at IS NOT NULL)
);

-- 2. Canonical DJ Rule Catalog (synced exclusively by basalt_migrator from main@origin scripts/defect_journal.swift)
CREATE TABLE basalt_dj.dj_rules_catalog (
    rule_id          TEXT PRIMARY KEY CHECK (rule_id ~ '^DJ-[1-9][0-9]{0,3}$'),
    title            TEXT NOT NULL CHECK (char_length(title) BETWEEN 1 AND 256),
    prevention       TEXT NOT NULL CHECK (char_length(prevention) BETWEEN 1 AND 8192),
    check_stages     TEXT[] NOT NULL CHECK (basalt_dj.valid_stage_array(check_stages)),
    catalog_sha256   TEXT NOT NULL CHECK (catalog_sha256 ~ '^[0-9a-f]{64}$'),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 3. Per-Repo Serialized Commit-Order Counter (locked FOR UPDATE before change_seq allocation; H1)
CREATE TABLE basalt_dj.dj_repo_cursors (
    repo_id          BIGINT PRIMARY KEY REFERENCES basalt_dj.repo_registry(repo_id),
    next_change_seq  BIGINT NOT NULL DEFAULT 0 CHECK (next_change_seq >= 0),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 4. Strictly Append-Only Defect Journal Entries (Class A; summed UTF-8 octet_length <= 24 KiB)
CREATE TABLE basalt_dj.dj_entries (
    entry_seq           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    repo_id             BIGINT NOT NULL REFERENCES basalt_dj.repo_registry(repo_id),
    repo_slug_at_ingest TEXT NOT NULL CHECK (octet_length(repo_slug_at_ingest) BETWEEN 3 AND 200 AND repo_slug_at_ingest ~ '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$'),
    idempotency_key     TEXT NOT NULL CHECK (idempotency_key ~ '^[0-9a-f]{64}$'),
    principal_id        TEXT NOT NULL CHECK (principal_id ~ '^(gh:[1-9][0-9]{0,19}|gh-oidc:[1-9][0-9]{0,19}:[1-9][0-9]{0,19}:[0-9a-f]{32})$'),
    agent_name          TEXT NOT NULL CHECK (agent_name ~ '^[a-z][a-z0-9-]{0,31}$'),
    occurred_at         TIMESTAMPTZ NOT NULL,
    ingested_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    stage               TEXT NOT NULL CHECK (stage IN ('spec-review','code-review','post-model','test-methods','audit')),
    rule_id             TEXT NOT NULL REFERENCES basalt_dj.dj_rules_catalog(rule_id),
    severity            TEXT NOT NULL CHECK (severity IN ('p0','p1','p2')),
    title               TEXT NOT NULL CHECK (char_length(title) BETWEEN 1 AND 256),
    files               TEXT[] NOT NULL CHECK (basalt_dj.valid_repo_files(files)),
    problem             TEXT NOT NULL CHECK (char_length(problem) BETWEEN 1 AND 4096),
    fix                 TEXT NOT NULL CHECK (char_length(fix) BETWEEN 1 AND 4096),
    root_cause          TEXT NOT NULL CHECK (char_length(root_cause) BETWEEN 1 AND 4096),
    prevention          TEXT NOT NULL CHECK (char_length(prevention) BETWEEN 1 AND 4096),
    git_commit          TEXT CHECK (git_commit IS NULL OR git_commit ~ '^[0-9a-f]{7,40}$'),
    jj_change_id        TEXT CHECK (jj_change_id IS NULL OR jj_change_id ~ '^[a-z]{8,32}$'),
    redaction_ver       SMALLINT NOT NULL CHECK (redaction_ver >= 1),
    payload_sha256      TEXT NOT NULL CHECK (payload_sha256 ~ '^[0-9a-f]{64}$'),
    UNIQUE (repo_id, entry_seq),
    UNIQUE (repo_id, idempotency_key),
    CHECK (basalt_dj.dj_entry_text_bytes(title, files, problem, fix, root_cause, prevention) <= 24576)
);

CREATE INDEX idx_dj_entries_repo_seq  ON basalt_dj.dj_entries (repo_id, entry_seq ASC);
CREATE INDEX idx_dj_entries_repo_rule ON basalt_dj.dj_entries (repo_id, rule_id, occurred_at DESC);
CREATE INDEX idx_dj_entries_repo_sev  ON basalt_dj.dj_entries (repo_id, severity, entry_seq DESC);
CREATE INDEX idx_dj_entries_files_gin ON basalt_dj.dj_entries USING GIN (files);

-- 5. Strictly Append-Only Amendments & Logical Redaction Tombstones (Class A; composite FKs, acyclic)
CREATE TABLE basalt_dj.dj_entry_amendments (
    amendment_id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    repo_id            BIGINT NOT NULL REFERENCES basalt_dj.repo_registry(repo_id),
    target_entry_seq   BIGINT NOT NULL,
    replacement_seq    BIGINT,
    external_issue_ref TEXT CHECK (external_issue_ref IS NULL OR external_issue_ref ~ '^#[1-9][0-9]{0,9}$'),
    amendment_kind     TEXT NOT NULL CHECK (amendment_kind IN ('supersede','retract_duplicate','link_issue','redact_tombstone')),
    reason             TEXT NOT NULL CHECK (char_length(reason) BETWEEN 1 AND 1024),
    principal_id       TEXT NOT NULL CHECK (principal_id ~ '^(gh:[1-9][0-9]{0,19}|gh-oidc:[1-9][0-9]{0,19}:[1-9][0-9]{0,19}:[0-9a-f]{32})$'),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (repo_id, amendment_id),
    FOREIGN KEY (repo_id, target_entry_seq) REFERENCES basalt_dj.dj_entries(repo_id, entry_seq),
    FOREIGN KEY (repo_id, replacement_seq)  REFERENCES basalt_dj.dj_entries(repo_id, entry_seq),
    CHECK (replacement_seq IS NULL OR replacement_seq > target_entry_seq),
    CHECK ((amendment_kind = 'supersede') = (replacement_seq IS NOT NULL)),
    CHECK ((amendment_kind = 'link_issue') = (external_issue_ref IS NOT NULL))
);

CREATE INDEX idx_dj_amendments_target ON basalt_dj.dj_entry_amendments (repo_id, target_entry_seq, amendment_kind);
CREATE UNIQUE INDEX uq_dj_amendments_single_supersede
    ON basalt_dj.dj_entry_amendments (repo_id, target_entry_seq)
    WHERE amendment_kind = 'supersede';

-- 6. Strictly Append-Only Commit-Ordered Repo Change Feed (entries + amendments; H1)
CREATE TABLE basalt_dj.dj_repo_change_feed (
    repo_id         BIGINT NOT NULL REFERENCES basalt_dj.repo_registry(repo_id),
    change_seq      BIGINT NOT NULL CHECK (change_seq >= 1),
    event_kind      TEXT NOT NULL CHECK (event_kind IN ('entry','amendment')),
    entry_seq       BIGINT,
    amendment_id    BIGINT,
    committed_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (repo_id, change_seq),
    FOREIGN KEY (repo_id, entry_seq)    REFERENCES basalt_dj.dj_entries(repo_id, entry_seq),
    FOREIGN KEY (repo_id, amendment_id) REFERENCES basalt_dj.dj_entry_amendments(repo_id, amendment_id),
    CHECK ((event_kind = 'entry' AND entry_seq IS NOT NULL AND amendment_id IS NULL)
        OR (event_kind = 'amendment' AND amendment_id IS NOT NULL AND entry_seq IS NULL))
);

-- Restricted Projection View for DJ Entries (security_barrier + live repo status/transfer gate + tombstone masking)
CREATE VIEW basalt_dj.v_dj_entries_effective WITH (security_barrier = true) AS
SELECT e.entry_seq,
       e.repo_id,
       e.repo_slug_at_ingest,
       e.idempotency_key,
       e.principal_id,
       e.agent_name,
       e.occurred_at,
       e.ingested_at,
       e.stage,
       e.rule_id,
       e.severity,
       CASE WHEN COALESCE(f.is_tombstoned, false) THEN '[REDACTED_BY_TOMBSTONE]' ELSE e.title END AS title,
       CASE WHEN COALESCE(f.is_tombstoned, false) THEN ARRAY['_redacted/tombstoned-entry']::text[] ELSE e.files END AS files,
       CASE WHEN COALESCE(f.is_tombstoned, false) THEN '[REDACTED_BY_TOMBSTONE]' ELSE e.problem END AS problem,
       CASE WHEN COALESCE(f.is_tombstoned, false) THEN '[REDACTED_BY_TOMBSTONE]' ELSE e.fix END AS fix,
       CASE WHEN COALESCE(f.is_tombstoned, false) THEN '[REDACTED_BY_TOMBSTONE]' ELSE e.root_cause END AS root_cause,
       CASE WHEN COALESCE(f.is_tombstoned, false) THEN '[REDACTED_BY_TOMBSTONE]' ELSE e.prevention END AS prevention,
       e.git_commit,
       e.jj_change_id,
       e.redaction_ver,
       e.payload_sha256,
       CASE
           WHEN COALESCE(f.is_tombstoned, false) THEN 'redacted_tombstone'
           WHEN COALESCE(f.is_retracted, false)  THEN 'retracted_duplicate'
           WHEN COALESCE(f.is_superseded, false) THEN 'superseded'
           ELSE 'active'
       END AS effective_status
FROM basalt_dj.dj_entries e
JOIN basalt_dj.repo_registry r ON r.repo_id = e.repo_id
LEFT JOIN LATERAL (
    SELECT bool_or(a.amendment_kind = 'redact_tombstone')  AS is_tombstoned,
           bool_or(a.amendment_kind = 'retract_duplicate') AS is_retracted,
           bool_or(a.amendment_kind = 'supersede')         AS is_superseded
    FROM basalt_dj.dj_entry_amendments a
    WHERE a.repo_id = e.repo_id AND a.target_entry_seq = e.entry_seq
) f ON true
WHERE NULLIF(current_setting('app.principal_id', true), '') IS NOT NULL
  AND e.repo_id > 0
  AND r.status IN ('active','archived')
  AND (r.transferred_at IS NULL OR r.pre_transfer_access_authorized OR e.occurred_at >= r.transferred_at)
  AND e.repo_id = ANY(string_to_array(COALESCE(NULLIF(current_setting('app.reader_repo_ids', true), ''), '-1'), ',')::bigint[]);

-- 7. Skill Recursive Improvement Runs (Class B: INSERT strictly open; monotone transitions; NO DELETE)
CREATE TABLE basalt_dj.skill_improvement_runs (
    run_id                 UUID PRIMARY KEY,
    repo_id                BIGINT NOT NULL REFERENCES basalt_dj.repo_registry(repo_id),
    skill_name             TEXT NOT NULL CHECK (skill_name ~ '^[a-z0-9][a-z0-9_-]{0,63}$'),
    base_commit_sha        TEXT NOT NULL CHECK (base_commit_sha ~ '^[0-9a-f]{40}$'),
    dj_registry_sha256     TEXT NOT NULL CHECK (dj_registry_sha256 ~ '^[0-9a-f]{64}$'),
    verifier_sha256        TEXT NOT NULL CHECK (verifier_sha256 ~ '^[0-9a-f]{64}$'),
    baseline_bundle_sha256 TEXT NOT NULL CHECK (baseline_bundle_sha256 ~ '^[0-9a-f]{64}$'),
    max_rounds             SMALLINT NOT NULL DEFAULT 3 CHECK (max_rounds BETWEEN 1 AND 5),
    author_principal_id    TEXT NOT NULL CHECK (author_principal_id ~ '^gh:[1-9][0-9]{0,19}$'),
    reviewer_principal_id  TEXT CHECK (reviewer_principal_id IS NULL OR reviewer_principal_id ~ '^gh:[1-9][0-9]{0,19}$'),
    status                 TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','converged','stopped_no_gain','stopped_cycle','stopped_drift','stopped_budget','approved','rejected')),
    best_round_no          SMALLINT CHECK (best_round_no IS NULL OR best_round_no BETWEEN 0 AND 5),
    created_at             TIMESTAMPTZ NOT NULL DEFAULT now(),
    closed_at              TIMESTAMPTZ,
    UNIQUE (repo_id, run_id),
    CHECK (reviewer_principal_id IS NULL OR reviewer_principal_id <> author_principal_id),
    CHECK ((status IN ('open','converged')) = (closed_at IS NULL)),
    CHECK (status NOT IN ('approved','rejected') OR reviewer_principal_id IS NOT NULL),
    CHECK (status <> 'approved' OR (best_round_no IS NOT NULL AND best_round_no BETWEEN 1 AND 5))
);

CREATE INDEX idx_skill_runs_repo_status ON basalt_dj.skill_improvement_runs (repo_id, status, created_at DESC);

-- 7b. Referentially-Enforced Evidence Join Table (Class A; composite FKs; parent-locked <= 32 cap)
CREATE TABLE basalt_dj.skill_run_evidence (
    run_id           UUID NOT NULL,
    repo_id          BIGINT NOT NULL REFERENCES basalt_dj.repo_registry(repo_id),
    entry_seq        BIGINT NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, entry_seq),
    FOREIGN KEY (repo_id, run_id)    REFERENCES basalt_dj.skill_improvement_runs(repo_id, run_id),
    FOREIGN KEY (repo_id, entry_seq) REFERENCES basalt_dj.dj_entries(repo_id, entry_seq)
);

-- 7c. Frozen Author Fixtures & Sealed Reviewer Withheld Commitments (Class B: INSERT consumed_at=NULL; definer consume)
CREATE TABLE basalt_dj.skill_eval_fixtures (
    fixture_id          UUID PRIMARY KEY,
    run_id              UUID NOT NULL,
    repo_id             BIGINT NOT NULL REFERENCES basalt_dj.repo_registry(repo_id),
    fixture_kind        TEXT NOT NULL CHECK (fixture_kind IN ('author_frozen','reviewer_withheld_commitment')),
    round_no            SMALLINT NOT NULL CHECK (round_no BETWEEN 0 AND 5),
    owner_principal_id  TEXT NOT NULL CHECK (owner_principal_id ~ '^gh:[1-9][0-9]{0,19}$'),
    commitment_sha256   TEXT NOT NULL CHECK (commitment_sha256 ~ '^[0-9a-f]{64}$'),
    case_count          SMALLINT NOT NULL CHECK (case_count BETWEEN 1 AND 64),
    public_summary_json JSONB CHECK (public_summary_json IS NULL OR octet_length(public_summary_json::text) <= 65536),
    consumed_at         TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (repo_id, fixture_id),
    UNIQUE (run_id, commitment_sha256),
    FOREIGN KEY (repo_id, run_id) REFERENCES basalt_dj.skill_improvement_runs(repo_id, run_id),
    CHECK (fixture_kind <> 'author_frozen' OR round_no = 0),
    CHECK (fixture_kind <> 'reviewer_withheld_commitment' OR round_no BETWEEN 1 AND 5),
    CHECK (fixture_kind <> 'reviewer_withheld_commitment' OR consumed_at IS NOT NULL OR public_summary_json IS NULL)
);

CREATE UNIQUE INDEX uq_skill_fixtures_author_frozen
    ON basalt_dj.skill_eval_fixtures (run_id)
    WHERE fixture_kind = 'author_frozen';

CREATE UNIQUE INDEX uq_skill_fixtures_active_withheld
    ON basalt_dj.skill_eval_fixtures (run_id, round_no, owner_principal_id)
    WHERE fixture_kind = 'reviewer_withheld_commitment' AND consumed_at IS NULL;

-- Restricted Projection View for Fixtures (security_barrier + live repo status/transfer gate)
CREATE VIEW basalt_dj.v_skill_eval_fixtures_public WITH (security_barrier = true) AS
SELECT f.fixture_id,
       f.run_id,
       f.repo_id,
       f.fixture_kind,
       f.round_no,
       f.owner_principal_id,
       f.commitment_sha256,
       f.case_count,
       CASE
           WHEN f.fixture_kind = 'author_frozen' OR f.consumed_at IS NOT NULL THEN f.public_summary_json
           ELSE NULL
       END AS public_summary_json,
       f.consumed_at,
       f.created_at
FROM basalt_dj.skill_eval_fixtures f
JOIN basalt_dj.repo_registry r ON r.repo_id = f.repo_id
WHERE NULLIF(current_setting('app.principal_id', true), '') IS NOT NULL
  AND f.repo_id > 0
  AND r.status IN ('active','archived')
  AND (r.transferred_at IS NULL OR r.pre_transfer_access_authorized OR f.created_at >= r.transferred_at)
  AND f.repo_id = ANY(string_to_array(COALESCE(NULLIF(current_setting('app.reader_repo_ids', true), ''), '-1'), ',')::bigint[]);

-- 7d. Immutable Per-Round Telemetry & Anti-Cycle Ledger (Class A; composite FK; aligned with verify_skill_integrity.py)
CREATE TABLE basalt_dj.skill_improvement_rounds (
    run_id                UUID NOT NULL,
    repo_id               BIGINT NOT NULL REFERENCES basalt_dj.repo_registry(repo_id),
    round_no              SMALLINT NOT NULL CHECK (round_no BETWEEN 0 AND 5),
    jj_change_id          TEXT CHECK (jj_change_id IS NULL OR jj_change_id ~ '^[a-z]{8,32}$'),
    commit_sha            TEXT CHECK (commit_sha IS NULL OR commit_sha ~ '^[0-9a-f]{40}$'),
    bundle_sha256         TEXT NOT NULL CHECK (bundle_sha256 ~ '^[0-9a-f]{64}$'),
    content_sha256        TEXT NOT NULL CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    body_bytes            INTEGER NOT NULL CHECK (body_bytes BETWEEN 1 AND 262144),
    bundle_bytes          INTEGER NOT NULL CHECK (bundle_bytes BETWEEN 1 AND 1048576),
    bundle_files_count    SMALLINT NOT NULL CHECK (bundle_files_count BETWEEN 1 AND 64),
    mirror_mode           TEXT NOT NULL CHECK (mirror_mode IN ('symlink','copy')),
    mirror_parity         BOOLEAN NOT NULL,
    frontmatter_valid     BOOLEAN NOT NULL,
    unsafe_paths_count    SMALLINT NOT NULL CHECK (unsafe_paths_count >= 0),
    broken_paths_count    SMALLINT NOT NULL CHECK (broken_paths_count >= 0),
    unknown_dj_ids_count  SMALLINT NOT NULL CHECK (unknown_dj_ids_count >= 0),
    secret_hits_count     SMALLINT NOT NULL CHECK (secret_hits_count >= 0),
    static_status         TEXT NOT NULL CHECK (static_status IN ('pass','fail')),
    solved_cases          SMALLINT NOT NULL CHECK (solved_cases >= 0),
    total_cases           SMALLINT NOT NULL CHECK (total_cases >= 1 AND solved_cases <= total_cases),
    false_positives       SMALLINT NOT NULL CHECK (false_positives >= 0),
    lost_passing_cases    SMALLINT NOT NULL CHECK (lost_passing_cases >= 0),
    safety_regressions    SMALLINT NOT NULL DEFAULT 0 CHECK (safety_regressions >= 0),
    byte_growth_reason    TEXT CHECK (byte_growth_reason IS NULL OR char_length(byte_growth_reason) BETWEEN 1 AND 1024),
    accepted              BOOLEAN NOT NULL,
    stop_reason           TEXT CHECK (stop_reason IS NULL OR stop_reason IN ('no_measurable_gain','repeated_bundle_sha256_cycle','all_frozen_cases_solved','immutable_input_drift','budget_exhausted','static_integrity_failed')),
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, round_no),
    UNIQUE (repo_id, run_id, round_no),
    FOREIGN KEY (repo_id, run_id) REFERENCES basalt_dj.skill_improvement_runs(repo_id, run_id),
    CHECK (round_no <> 0 OR (accepted = false AND stop_reason IS NULL)),
    CHECK (NOT accepted OR (
        static_status = 'pass' AND mirror_parity AND frontmatter_valid
        AND unsafe_paths_count = 0 AND broken_paths_count = 0
        AND unknown_dj_ids_count = 0 AND secret_hits_count = 0
        AND lost_passing_cases = 0 AND safety_regressions = 0
    ))
);

CREATE UNIQUE INDEX uq_skill_rounds_accepted_bundle
    ON basalt_dj.skill_improvement_rounds (run_id, bundle_sha256)
    WHERE accepted = true;

-- 7e. Independent One-Shot Peer Verdicts (Class A; verifiable commitment opening + concrete commit_sha on approve)
CREATE TABLE basalt_dj.skill_peer_verdicts (
    verdict_id                UUID PRIMARY KEY,
    run_id                    UUID NOT NULL,
    repo_id                   BIGINT NOT NULL REFERENCES basalt_dj.repo_registry(repo_id),
    round_no                  SMALLINT NOT NULL CHECK (round_no BETWEEN 1 AND 5),
    reviewer_principal_id     TEXT NOT NULL CHECK (reviewer_principal_id ~ '^gh:[1-9][0-9]{0,19}$'),
    withheld_fixture_id       UUID NOT NULL UNIQUE,
    evaluated_bundle_sha256   TEXT NOT NULL CHECK (evaluated_bundle_sha256 ~ '^[0-9a-f]{64}$'),
    evaluated_commit_sha      TEXT CHECK (evaluated_commit_sha IS NULL OR evaluated_commit_sha ~ '^[0-9a-f]{40}$'),
    verdict                   TEXT NOT NULL CHECK (verdict IN ('approve','hold','reject')),
    withheld_solved           SMALLINT NOT NULL CHECK (withheld_solved >= 0),
    withheld_total            SMALLINT NOT NULL CHECK (withheld_total >= 1 AND withheld_solved <= withheld_total),
    withheld_fp               SMALLINT NOT NULL CHECK (withheld_fp BETWEEN 0 AND 64),
    reveal_salt_hex           TEXT NOT NULL CHECK (reveal_salt_hex ~ '^[0-9a-f]{32,64}$'),
    canonical_manifest_sha256 TEXT NOT NULL CHECK (canonical_manifest_sha256 ~ '^[0-9a-f]{64}$'),
    revealed_summary_json     JSONB CHECK (revealed_summary_json IS NULL OR octet_length(revealed_summary_json::text) <= 65536),
    findings_json             JSONB NOT NULL DEFAULT '[]'::jsonb CHECK (octet_length(findings_json::text) <= 65536),
    created_at                TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (repo_id, run_id, round_no)    REFERENCES basalt_dj.skill_improvement_rounds(repo_id, run_id, round_no),
    FOREIGN KEY (repo_id, withheld_fixture_id) REFERENCES basalt_dj.skill_eval_fixtures(repo_id, fixture_id),
    CHECK (verdict <> 'approve' OR (withheld_fp = 0 AND withheld_solved = withheld_total AND evaluated_commit_sha IS NOT NULL))
);

-- 8. Strictly Append-Only Security & Mutation Audit Trail (Class A; R8/H1)
CREATE TABLE basalt_dj.audit_events (
    audit_seq        BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    repo_id          BIGINT NOT NULL CHECK (repo_id >= 0),
    occurred_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    principal_id     TEXT NOT NULL CHECK (principal_id ~ '^(gh:[1-9][0-9]{0,19}|gh-oidc:[1-9][0-9]{0,19}:[1-9][0-9]{0,19}:[0-9a-f]{32}|migrator|unauthenticated)$'),
    role             TEXT NOT NULL CHECK (role IN ('reader','contributor','maintainer','ci_bot','migrator','none')),
    token_jti        UUID,
    action           TEXT NOT NULL CHECK (action IN (
                         'dj.ingest','dj.amend','dj.redact_tombstone','dj.break_glass_purge','dj.catalog_sync',
                         'skill.run_open','skill.evidence_bind','skill.fixture_commit','skill.round_record',
                         'skill.verdict_record','skill.run_close','auth.denied','rls.denied',
                         'repo.bootstrapped','repo.slug_updated','repo.archived','repo.transferred','repo.suspended','quota.throttled'
                     )),
    target_table     TEXT NOT NULL CHECK (char_length(target_table) BETWEEN 1 AND 64),
    target_id        TEXT NOT NULL CHECK (char_length(target_id) BETWEEN 1 AND 128),
    outcome          TEXT NOT NULL CHECK (outcome IN ('allowed','denied','conflict')),
    http_status      SMALLINT NOT NULL CHECK (http_status BETWEEN 100 AND 599),
    request_sha256   TEXT CHECK (request_sha256 IS NULL OR request_sha256 ~ '^[0-9a-f]{64}$'),
    error_code       TEXT CHECK (error_code IS NULL OR char_length(error_code) <= 64),
    CHECK ((role = 'none') = (principal_id = 'unauthenticated')),
    CHECK ((role = 'migrator') = (principal_id = 'migrator'))
);

CREATE INDEX idx_audit_events_repo_time ON basalt_dj.audit_events (repo_id, occurred_at DESC);
```

### 3.3 Two-Class Immutability, Serialized Locks & Trigger Invariants
- **Strict `SECURITY DEFINER` & Forced-RLS Owner Hygiene (H2/H4/`#16916`):**
  - Every `SECURITY DEFINER` trigger/procedure is owned by `basalt_migrator`, declares `SET search_path = pg_catalog, basalt_dj, pg_temp;` (`pg_catalog` FIRST!), references ONLY fully-qualified `basalt_dj.*` relations, and runs `REVOKE ALL ON FUNCTION ... FROM PUBLIC; GRANT EXECUTE ON FUNCTION ... TO basalt_app_rw;` (exact function `EXECUTE` only).
  - Because `FORCE ROW LEVEL SECURITY` also applies to table owners, migrations attach explicit owner policies (`TO basalt_migrator`) on all `FORCE RLS` tables so `basalt_migrator`-owned `SECURITY DEFINER` triggers/procedures and `security_barrier` views execute cleanly **without needing `BYPASSRLS` or `neon_superuser`**!
- **Class A — Strictly Immutable Append-Only (`dj_entries`, `dj_entry_amendments`, `dj_repo_change_feed`, `skill_run_evidence`, `skill_improvement_rounds`, `skill_peer_verdicts`, `audit_events`):**
  - `BEFORE UPDATE OR DELETE` trigger unconditionally raises `insufficient_privilege` (SQLSTATE `42501`), with ONE narrow audited exception on `dj_entries` `BEFORE UPDATE` ONLY when `current_user = 'basalt_migrator'` AND `NULLIF(current_setting('app.maintenance_purge_incident', true), '') IS NOT NULL` inside `basalt_dj.purge_tier2_incident(...)` (which STILL unconditionally blocks `DELETE` and blocks mutating `entry_seq, repo_id, idempotency_key, payload_sha256, rule_id, occurred_at`).
  - `dj_entries` & `dj_entry_amendments` commit-ordered change-feed trigger (H1/`#29`): `basalt_dj.bootstrap_repository(...)` initializes `repo_registry` + `dj_repo_cursors (repo_id, 0)`. Every single-repo write tx verifies `repo_registry (repo_id, owner_id, status = 'active')`, while an **`AFTER INSERT` `SECURITY DEFINER` trigger** (`SET search_path = pg_catalog, basalt_dj, pg_temp`, owned by `basalt_migrator`) on `dj_entries` and `dj_entry_amendments` atomically locks `basalt_dj.dj_repo_cursors WHERE repo_id = NEW.repo_id FOR UPDATE` (held through `COMMIT`), increments `next_change_seq` by 1 (`BEFORE UPDATE` on `dj_repo_cursors` enforces `+1` only; `BEFORE DELETE` raises `42501`), and inserts the matching `dj_repo_change_feed` row in the **same transaction**! Because emission happens in `AFTER INSERT` inside a `SECURITY DEFINER` trigger: (a) direct `UPDATE` on `dj_repo_cursors` and direct `INSERT` on `dj_repo_change_feed` are **REVOKED** from `basalt_app_rw`, (b) zero committed entries or amendments can ever miss the change feed, and (c) `ON CONFLICT DO NOTHING` duplicate replays never touch `dj_repo_cursors` or emit bogus change-feed rows! `dj_entries` `INSERT` also enforces the `ci_bot` stage allowlist (`stage IN ('code-review','test-methods','post-model')`) in BOTH RLS `WITH CHECK` and `BEFORE INSERT`!
  - `dj_entry_amendments` `BEFORE INSERT` trigger verifies: `redact_tombstone` requires `app.role = 'maintainer'`; `.contributor` may amend ONLY entries where `target.principal_id = app.principal_id`; composite FKs enforce same `repo_id` for BOTH `target_entry_seq` and `replacement_seq`, `CHECK (replacement_seq > target_entry_seq)` mathematically prevents supersede cycles, and `uq_dj_amendments_single_supersede` blocks conflicting supersedes.
  - `skill_run_evidence` `BEFORE INSERT` trigger (`SECURITY DEFINER`) locks parent `SELECT status, author_principal_id FROM basalt_dj.skill_improvement_runs WHERE repo_id = NEW.repo_id AND run_id = NEW.run_id FOR UPDATE` FIRST, then verifies `status = 'open'`, `author_principal_id = app.principal_id`, zero `round_no >= 1` rows exist yet, and `count(*) < 32` per run.
  - `skill_improvement_rounds` `BEFORE INSERT` trigger (`SECURITY DEFINER`) locks parent `skill_improvement_runs FOR UPDATE`, overwrites `NEW.created_at := pg_catalog.clock_timestamp()`, enforces `status = 'open'`, `author_principal_id = app.principal_id`, contiguous `round_no` (`0`, then `1..run.max_rounds`), `round_no = 0` matches `run.baseline_bundle_sha256` with `accepted = false AND stop_reason IS NULL` (allowing Round 0 baselines with preexisting `broken_paths_count > 0` / `static_status = 'fail'`), `total_cases` matches frozen `author_frozen.case_count`, repeated `bundle_sha256` forces `accepted = false` and `stop_reason = 'repeated_bundle_sha256_cycle'`, and `round_no >= 1` with `accepted = true` strictly improves over prior best accepted round (or Round 0) with `lost_passing_cases = 0`, `safety_regressions = 0`, `false_positives <= prior.false_positives`, and non-empty `byte_growth_reason` whenever `body_bytes > prior.body_bytes`.
  - `skill_eval_fixtures` **`BEFORE INSERT` Trigger (`SECURITY DEFINER`; H2/`#16957`):** Locks parent `skill_improvement_runs FOR UPDATE`, overwrites `NEW.created_at := pg_catalog.clock_timestamp()` (server-assigned timestamp; ignores caller-supplied `created_at` and immune to stale-start `now()`!), rejects if `run.status NOT IN ('open','converged')` (zero inserts after terminal!), unconditionally enforces **`NEW.consumed_at IS NULL`** on EVERY `INSERT` (blocking pre-consumed bypass!) and **`NEW.owner_principal_id = current_setting('app.principal_id', true)`**; for `reviewer_withheld_commitment` enforces `NEW.public_summary_json IS NULL`, `NEW.owner_principal_id <> run.author_principal_id`, `app.role = 'maintainer'`, `app.principal_kind = 'github_user'`, AND while holding the shared parent `FOR UPDATE` lock **explicitly REJECTS (`42501`) if a candidate row ALREADY EXISTS in `skill_improvement_rounds` for `(NEW.repo_id, NEW.run_id, NEW.round_no)`** (structurally proving pre-candidate sealing even against same-tx identical `now()` or stale-start transactions!); and for `author_frozen` enforces `round_no = 0`, `owner_principal_id = run.author_principal_id`, `run.status = 'open'`, and zero `round_no >= 1` rows exist yet.
  - `skill_peer_verdicts` **Split `BEFORE INSERT` + `AFTER INSERT` `SECURITY DEFINER` Triggers (`ON CONFLICT` Side-Effect Safe & No `UPDATE` Grant Needed on `skill_eval_fixtures`; H2/H5/`#16916`/`#16957`):**
    - **`BEFORE INSERT` (`SECURITY DEFINER`, Read-Only Validation + `FOR UPDATE` Locks ONLY — ZERO Table Mutations!):** Overwrites `NEW.created_at := pg_catalog.clock_timestamp()`, verifies `NEW.reviewer_principal_id = current_setting('app.principal_id', true)`, and because PostgreSQL 17 `SELECT ... FOR UPDATE` requires `UPDATE` privilege on the locked table, runs as `SECURITY DEFINER` (owned by `basalt_migrator`) to lock BOTH parent `skill_improvement_runs` (`status IN ('open','converged')`, `NEW.reviewer_principal_id <> run.author_principal_id`) AND `skill_eval_fixtures` (`fixture_kind = 'reviewer_withheld_commitment'`, `fixture.run_id = NEW.run_id`, `fixture.repo_id = NEW.repo_id`, `fixture.round_no = NEW.round_no`, `fixture.owner_principal_id = NEW.reviewer_principal_id`, `fixture.consumed_at IS NULL`, `NEW.withheld_total = fixture.case_count`) **without ever granting `UPDATE` on `skill_eval_fixtures` to `basalt_app_rw`**! Also verifies `NEW.evaluated_bundle_sha256 = round.bundle_sha256`, `NEW.evaluated_commit_sha IS NOT DISTINCT FROM round.commit_sha`, AND verifies the cryptographic opening natively via PostgreSQL 17 `pg_catalog.sha256`:
      `encode(pg_catalog.sha256(convert_to(NEW.reveal_salt_hex || ':' || NEW.canonical_manifest_sha256, 'UTF8')), 'hex') = fixture.commitment_sha256`!
    - **`AFTER INSERT` (`SECURITY DEFINER`, `SET search_path = pg_catalog, basalt_dj, pg_temp`):** Executes `UPDATE basalt_dj.skill_eval_fixtures SET consumed_at = now(), public_summary_json = NEW.revealed_summary_json WHERE repo_id = NEW.repo_id AND fixture_id = NEW.withheld_fixture_id AND consumed_at IS NULL;` (raising `42501` if 0 rows updated). Placing the mutation in `AFTER INSERT` guarantees a skipped `ON CONFLICT DO NOTHING` insert can NEVER consume a withheld fixture, AND server code forbids `ON CONFLICT DO NOTHING` on verdicts altogether (returning `409 Conflict` on duplicate).
- **Class B — Monotone State-Transition Only (`skill_improvement_runs`, `skill_eval_fixtures`):**
  - `BEFORE DELETE` raises `42501`.
  - `skill_improvement_runs` **`BEFORE INSERT` trigger:** Unconditionally enforces `NEW.status = 'open'`, `NEW.reviewer_principal_id IS NULL`, `NEW.best_round_no IS NULL`, `NEW.closed_at IS NULL`.
  - `skill_improvement_runs` **`BEFORE UPDATE` trigger (`SECURITY DEFINER`):** Immediately raises `42501` if `OLD.status NOT IN ('open','converged')` (terminal states freeze **ALL** columns forever!); forbids modifying immutable columns (`run_id`, `repo_id`, `skill_name`, `base_commit_sha`, `dj_registry_sha256`, `verifier_sha256`, `baseline_bundle_sha256`, `max_rounds`, `author_principal_id`, `created_at`); forbids `open -> approved`! Permits ONLY `open -> {converged, stopped_no_gain, stopped_cycle, stopped_drift, stopped_budget, rejected}` and `converged -> {approved, rejected, stopped_drift, stopped_budget}`; forbids author self-approval (`approved`/`rejected` require `app.role = 'maintainer'` AND `app.principal_kind = 'github_user'` AND `app.principal_id <> OLD.author_principal_id` AND `NEW.reviewer_principal_id = app.principal_id`); and for `converged -> approved` requires inside the locked transaction a winning `accepted = true` round `(run_id, NEW.best_round_no)` with **`round.commit_sha IS NOT NULL`** AND a committed `'approve'` `skill_peer_verdicts` row with **`v.reviewer_principal_id = NEW.reviewer_principal_id`**, `v.evaluated_bundle_sha256 = round.bundle_sha256`, `v.evaluated_commit_sha = round.commit_sha`, `v.withheld_fp = 0`, `v.withheld_solved = v.withheld_total`, and fresh opening-verified `skill_eval_fixtures` (`consumed_at IS NOT NULL`, structurally sealed prior to candidate round creation).
  - `skill_eval_fixtures` `BEFORE UPDATE` rejects direct updates from `basalt_app_rw` and allows ONLY the `basalt_migrator`-owned `AFTER INSERT` verdict trigger to set `consumed_at` (`NULL -> now()`) and optional sanitized `public_summary_json`.
- **Narrow Typed Security & Lifecycle Procedures (`SECURITY DEFINER`, owned by `basalt_migrator`, `SET search_path = pg_catalog, basalt_dj, pg_temp`; H1/H3):**
  - `basalt_dj.append_denied_audit_event(p_action TEXT, p_http_status SMALLINT, p_error_code TEXT, p_request_sha256 TEXT)` (`GRANT EXECUTE` to `basalt_app_rw`): validates allowlisted enum `p_action IN ('auth.denied','rls.denied','quota.throttled')`, `p_http_status IN (401, 403, 423, 429)`, `p_error_code ~ '^[a-z0-9_]{1,64}$'`, and inserts `(repo_id = 0, principal_id = 'unauthenticated', role = 'none', ...)` with **zero caller-supplied free text**!
  - `basalt_dj.bootstrap_repository(p_repo_id BIGINT, p_owner_id BIGINT, p_slug TEXT, p_actor_principal_id TEXT)` & `basalt_dj.record_repo_lifecycle(p_repo_id BIGINT, p_new_owner_id BIGINT, p_new_slug TEXT, p_new_status TEXT, p_authorize_pre_transfer BOOLEAN)` (invoked ONLY by trusted server onboarding/webhook handler with verified GitHub App installation claim): atomically registers new repos + initializes `dj_repo_cursors (repo_id, 0)`, updates slugs, suspends/archives, or transitions `owner_id` with `status = 'transferred'`, `transferred_at = now()`, `pre_transfer_access_authorized = false` by default!
  - `basalt_dj.purge_tier2_incident(p_repo_id BIGINT, p_entry_seq BIGINT, p_incident_id TEXT, p_approver_a TEXT, p_approver_b TEXT)` (`basalt_migrator` ONLY — zero `EXECUTE` to `basalt_app_rw`/`basalt_app_ro`!): logically overwrites offending text columns with `'[PURGED:<incident_id>]'` and `files` with valid sentinel `ARRAY['_redacted/purged-entry']`, appends `redact_tombstone` + `dj_repo_change_feed` event + `audit_events (action = 'dj.break_glass_purge')`.
- **READ COMMITTED `ON CONFLICT DO NOTHING` Separate-Statement Re-Verification (`dj_entries`; H1):**
  - The server NEVER trusts client-supplied `payload_sha256` or `idempotency_key`; it sanitizes, canonicalizes, and recomputes BOTH server-side (`422` on mismatch).
  - After `INSERT INTO basalt_dj.dj_entries ... ON CONFLICT (repo_id, idempotency_key) DO NOTHING` returns 0 rows, because `READ COMMITTED` cannot see a concurrently committed conflicting row within the same statement snapshot, the server executes a **NEW separate `SELECT entry_seq, payload_sha256 FROM basalt_dj.dj_entries WHERE repo_id = $1 AND idempotency_key = $2`** statement and compares against the **server-computed** `payload_sha256`: exact match returns `duplicate_noop` with existing `entry_seq`; mismatch fails closed with `conflict_409`.

---

## 4. Auth Boundary, Least-Privilege Neon Roles & Row-Level Security (6-Point Contract to Issue B)

The authentication subsystem itself (GitHub OAuth App / GitHub App / Device Flow / OIDC token exchange / webhook listener / session & revocation tables in `basalt_auth.*`) is implemented in **separate Issue B**. This spec freezes the exact **6-point cryptographic and database boundary**:

1. **Verified Principal, Kind & Per-Repo `(repo_id, owner_id)` Grants (`BasaltCore/CloudDJ/CloudPrincipal.swift`; H3):**
   - `principalKind: PrincipalKind` (`.githubUser` vs `.githubOIDC`).
   - `principalID: String`:
     - Human / peer user: immutable GitHub numeric user ID `"gh:<uint64>"` (NEVER a mutable GitHub login username or self-asserted `agent_name` header!).
     - GitHub Actions OIDC automation: `"gh-oidc:<repo_id>:<owner_id>:<workflow_policy_sha256_32>"` pinned over canonical `(repository_id, repository_owner_id, job_workflow_ref, job_workflow_sha, workflow_ref, workflow_sha, event_name, protected_ref_or_env)` (per `docs.github.com/en/actions/reference/security/oidc` — `workflow_sha` alone is shared by multiple workflows in one commit, so full `job_workflow_ref` + `workflow_ref` path + `event_name` allowlist rejecting `pull_request`/`pull_request_target`/forks + protected `ref` or `environment` MUST be bound!).
   - `githubLogin: String` (display/audit metadata only), `agentName: String?` (non-authoritative caller tag validated against `^[a-z][a-z0-9-]{0,31}$`).
   - `repoGrants: [RepoGrant]` where `RepoGrant` binds `(repoID: UInt64, ownerID: UInt64, role: CloudDJRole)` (`.reader`, `.contributor`, `.maintainer`, `.ciBot`) — preventing flat-role cross-repo privilege escalation (`reader(A)` + `maintainer(B)`) and invalidating stale grants immediately if a repository transfers to a new `owner_id`!
   - `tokenID: UUID` (`jti`), `sessionID: UUID`, `issuedAt: Date`, `expiresAt: Date`, `sessionEpoch: UInt64`.
2. **Short-Lived JWT & Read-Only Revocation Seam on BOTH Reads & Writes (Zero Raw GitHub Secrets in Issue A; H3):**
   - DJ/Skill API verifies short-lived asymmetric JWTs (Ed25519/ES256, user `exp - iat <= 900s`, OIDC `exp - iat <= 300s`, `aud == "basalt-cloud-dj"`, pinned `iss`, clock skew `<= 30s`, JWKS cache `max_age <= 300s` fail-closed on stale/unreachable JWKS) via JWKS published by Issue B.
   - **BOTH read (`GET`) AND write (`POST`/`PATCH`) routes** check `AuthSessionRevocationOracle.isRevoked(principalID:tokenID:issuedAt:repoID:ownerID:)` (narrow read-only seam served by Issue B, fail-closed cache TTL `<= 60s`; zero revocation tables owned by Issue A!). Authenticated API responses emit `Cache-Control: no-store` so revoked principals never read cached private summaries.
   - Issue A NEVER receives, stores, or logs GitHub `client_secret`, user `gho_*`/`ghu_*` tokens, or refresh tokens. Issue A tests inject `StaticTestPrincipalVerifier` and `StaticTestRevocationOracle`.
3. **Four SQL-Created Least-Privilege Neon Roles (Non-Owner, ZERO `neon_superuser`, ZERO `BYPASSRLS`; H2/H4/`#16916`):**
   - Because Neon Console-created roles inherit `neon_superuser` (`BYPASSRLS`), ALL runtime roles MUST be created via SQL by `basalt_migrator` with `NOINHERIT`, `NOSUPERUSER`, `NOCREATEDB`, `NOCREATEROLE`, **`NOBYPASSRLS`**, **NOT** members of `neon_superuser` or `basalt_migrator`, with explicit **`GRANT USAGE ON SCHEMA basalt_dj TO basalt_app_rw, basalt_app_ro, basalt_backup_ro;`**, `REVOKE TRUNCATE, REFERENCES, TRIGGER ON ALL TABLES IN SCHEMA basalt_dj`, and zero cross-role `SET ROLE` membership:
   - `basalt_migrator`: Direct endpoint ONLY; owns `basalt_dj` schema, views, and `SECURITY DEFINER` triggers/procedures; executes versioned DDL & `dj_rules_catalog` sync migrations + `purge_tier2_incident`; has explicit owner RLS policies on `FORCE RLS` tables; never used by runtime servers or CLIs.
   - `basalt_app_rw`: Pooled endpoint trusted-server write role (`NOBYPASSRLS`); explicit grants ONLY: `USAGE` on schema `basalt_dj`; `USAGE, SELECT` on `basalt_dj` identity sequences; `SELECT` on `schema_migrations`, `dj_rules_catalog`, `repo_registry`, `dj_repo_change_feed`, `v_dj_entries_effective`, `v_skill_eval_fixtures_public`; `SELECT, INSERT` on `dj_entries`, `dj_entry_amendments`, `skill_run_evidence`, `skill_eval_fixtures`, `skill_improvement_rounds`, `skill_peer_verdicts`, `audit_events`; **`SELECT, INSERT, UPDATE (status, best_round_no, reviewer_principal_id, closed_at)`** on `skill_improvement_runs`; exact `EXECUTE` on `append_denied_audit_event`, `bootstrap_repository`, `record_repo_lifecycle`; **ZERO writes** on `schema_migrations`, `dj_rules_catalog`, `repo_registry`, `dj_repo_cursors`, or `dj_repo_change_feed` (cursor + change feed emitted strictly by `AFTER INSERT` `SECURITY DEFINER` triggers!); **ZERO `DELETE`** anywhere; **ZERO `UPDATE`** on `skill_eval_fixtures`; **ZERO `TRUNCATE`/`REFERENCES`**; never shared with CLI clients!
   - `basalt_app_ro`: Pooled endpoint trusted-server read-only role (`NOBYPASSRLS`); `USAGE` on schema `basalt_dj`; `SELECT` ONLY on `schema_migrations`, `dj_rules_catalog`, `repo_registry`, `v_dj_entries_effective`, `dj_entry_amendments`, `dj_repo_change_feed`, `skill_improvement_runs`, `skill_run_evidence`, `v_skill_eval_fixtures_public`, `skill_improvement_rounds`, `skill_peer_verdicts`, and `audit_events` (`maintainer_repo_ids` + `target_repo_id` gated). Direct `SELECT` on base `dj_entries` and `skill_eval_fixtures` is **REVOKED** from `basalt_app_ro`!
   - `basalt_backup_ro`: Direct endpoint ONLY (`NOBYPASSRLS`, non-owner, zero `neon_superuser`!); `USAGE` on schema `basalt_dj`, `SELECT` on all 13 `basalt_dj.*` base tables AND all `basalt_dj` sequences, exact `EXECUTE` on `basalt_dj.backup_table_counts_manifest()` (`SECURITY DEFINER`, `SET search_path = pg_catalog, basalt_dj, pg_temp`, owned by `basalt_migrator`), and explicit permissive `CREATE POLICY backup_ro_select ON basalt_dj.<table> FOR SELECT TO basalt_backup_ro USING (true);` (with ZERO `RESTRICTIVE` policies on `basalt_backup_ro`) on every `FORCE RLS` table. Because PostgreSQL 17 `pg_dump` defaults to `row_security = off` and fails `rc=1` on `FORCE RLS` tables for `NOBYPASSRLS` non-owners, logical dumps MUST pass **`--enable-row-security`** together with a coordinated `REPEATABLE READ` `pg_export_snapshot()` (`--snapshot=<id>`), `pg_policies` audit, and same-snapshot `backup_table_counts_manifest()` verification (§7.4)!
4. **Transaction-Scoped Fail-Closed RLS Binding (Separate Reader vs Maintainer Sets; Safe for PgBouncer; H1):**
   Every runtime transaction executes as statement #1 inside `BEGIN ... COMMIT`:
   ```sql
   SELECT set_config('app.principal_id', $1, true),
          set_config('app.principal_kind', $2, true),
          set_config('app.target_repo_id', $3, true),
          set_config('app.target_owner_id', $4, true),
          set_config('app.role', $5, true),
          set_config('app.reader_repo_ids', $6, true),
          set_config('app.maintainer_repo_ids', $7, true);
   ```
   - For **every write transaction** AND **every privileged read (`GET /v1/dj/audit`)**, `app.target_repo_id` and `app.target_owner_id` are pinned to ONE validated `(repo_id, owner_id)` grant, `app.role` is strictly `principal.grant(for: targetRepoID, ownerID: targetOwnerID)?.role`, and the query verifies live `repo_registry.owner_id = app.target_owner_id` AND live `status` (`'active'` for writes; `'active'`/`'archived'` for reads)!
   - For **read transactions**, `app.reader_repo_ids` holds comma-separated `repo_id`s where the principal has a non-revoked grant matching live `repo_registry.owner_id` with `role >= .reader`, while **`app.maintainer_repo_ids`** holds ONLY `repo_id`s where `role == .maintainer` (preventing `maintainer(A)` + `reader(B)` from ever seeing Repo B's `audit_events`!).
   - Fail-closed predicate on every tenant RLS policy:
     `NULLIF(current_setting('app.principal_id', true), '') IS NOT NULL` AND `repo_id > 0` AND (`repo_id = ANY(string_to_array(COALESCE(NULLIF(current_setting('app.reader_repo_ids', true), ''), '-1'), ',')::bigint[])` for standard `SELECT`, plus live `repo_registry.status IN ('active','archived')` and transfer-cutoff check; `repo_id = COALESCE(NULLIF(current_setting('app.target_repo_id', true), '')::bigint, -1)` for writes and `audit_events` `SELECT`).
5. **Per-Table RLS & Ownership Enforcement Matrix (All 13 Tables + 2 `security_barrier` Views):**

| Object | `FORCE RLS` | `SELECT` Policy / Access | `INSERT` Policy | `UPDATE` Policy | `DELETE` / `TRUNCATE` |
|---|---|---|---|---|---|
| `schema_migrations` | No (global) | `GRANT SELECT` (`ro`/`rw`/`backup`) | `basalt_migrator` only | `basalt_migrator` only | Denied |
| `dj_rules_catalog` | No (global) | `GRANT SELECT` (`ro`/`rw`/`backup`) | `basalt_migrator` only (signed migration) | `basalt_migrator` only | Denied |
| `repo_registry` | Yes (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` | `bootstrap_repository(...)` definer only | `record_repo_lifecycle(...)` definer only | `42501` / Revoked |
| `dj_repo_cursors` | Yes (+`migrator`/`backup_ro`) | `basalt_migrator`/`backup_ro` only (`app_rw` direct access revoked) | `bootstrap_repository(...)` definer only | `AFTER INSERT` `SECURITY DEFINER` change-feed trigger only (`+1`, `FOR UPDATE` to `COMMIT`) | `42501` / Revoked |
| `dj_entries` | Yes (+`migrator`/`backup_ro`) | `app_ro` base `SELECT` **REVOKED** (reads via `v_dj_entries_effective`); `app_rw` `repo_id = target_repo_id` | `repo_id = target_repo_id` & `principal_id = app.principal_id` & (`role IN ('contributor','maintainer')` OR (`role = 'ci_bot'` & `stage IN ('code-review','test-methods','post-model')`)) | `42501` (Class A; narrow `purge_tier2_incident` `migrator` exception only) | `42501` / Revoked |
| `dj_entry_amendments` | Yes (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` & live `status IN ('active','archived')` | `repo_id = target_repo_id` & `principal_id = app.principal_id` & (`maintainer` OR own-entry `contributor` non-tombstone) | `42501` (Class A) | `42501` / Revoked |
| `dj_repo_change_feed` | Yes (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` & live `status IN ('active','archived')` | `AFTER INSERT` `SECURITY DEFINER` trigger only (`app_rw` direct `INSERT` revoked) | `42501` (Class A) | `42501` / Revoked |
| `skill_improvement_runs` | Yes (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` & live `status IN ('active','archived')` | `app.role IN ('contributor','maintainer')` (`github_user`) & `repo_id = target_repo_id` & `author_principal_id = app.principal_id` & `status = 'open'` | `repo_id = target_repo_id` & (author `open -> converged|stopped_*` OR non-author `maintainer` `github_user` terminal transition + trigger) | `42501` / Revoked |
| `skill_run_evidence` | Yes (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` & live `status IN ('active','archived')` | `repo_id = target_repo_id` & parent `run.author = app.principal_id` & `run.status = 'open'` & before Round 1 (parent `FOR UPDATE`) | `42501` (Class A) | `42501` / Revoked |
| `skill_eval_fixtures` | Yes (+`migrator`/`backup_ro`) | `app_ro` base `SELECT` **REVOKED** (reads via `v_skill_eval_fixtures_public`); withheld summary SQL-`NULL` pre-consume | `repo_id = target_repo_id` & `owner_principal_id = app.principal_id` & `consumed_at IS NULL` & (`author_frozen` by author r=0 OR `reviewer_withheld_commitment` by non-author `maintainer` `github_user` r=1..5) | Direct `UPDATE` **REVOKED** from `app_rw`; lock + consume ONLY via `migrator`-owned `SECURITY DEFINER` triggers | `42501` / Revoked |
| `skill_improvement_rounds` | Yes (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` & live `status IN ('active','archived')` | `app.role IN ('contributor','maintainer')` & `repo_id = target_repo_id` & parent `run.author = app.principal_id` & `run.status = 'open'` & `round_no <= max_rounds` | `42501` (Class A) | `42501` / Revoked |
| `skill_peer_verdicts` | Yes (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` & live `status IN ('active','archived')` | `app.role = 'maintainer'` & `app.principal_kind = 'github_user'` & `repo_id = target_repo_id` & `reviewer_principal_id = app.principal_id` & `reviewer <> run.author` & `round_no >= 1` | `42501` (Class A) | `42501` / Revoked |
| `audit_events` | Yes (+`migrator`/`backup_ro`) | `repo_id > 0` & `repo_id = target_repo_id` & `repo_id IN maintainer_repo_ids` & live `status IN ('active','archived')` (`repo_id = 0` `backup_ro`/ops only) | Authenticated `basalt_app_rw` tx (`repo_id = target_repo_id > 0`); unauth/denied `repo_id = 0` ONLY via `append_denied_audit_event(...)` definer | `42501` (Class A) | `42501` / Revoked |

6. **Fail-Closed Defaults & Session-Switch Epoch Invalidation (`DJ-14`, `DJ-26`, `DJ-28`):**
   - Missing, expired, revoked, wrong-audience, wrong-issuer, stale-JWKS, or unverified JWT -> HTTP `401` / typed `.unauthenticated` on **BOTH `GET` and `POST`/`PATCH`** + `append_denied_audit_event('auth.denied', 401, ...)`.
   - Empty `repoGrants`, owner mismatch after transfer, suspended repo, or ungranted `target_repo_id` -> `0` rows on read, HTTP `403`/`423` on write + `append_denied_audit_event('rls.denied', ...)`.
   - Switching GitHub accounts or incrementing `sessionEpoch` cancels in-flight sync tasks, discards delayed responses, clears cached query summaries, and resets local active sync cursors (`DJ-28`).

---

## 5. Privacy, Redaction, Bulk Import & Offline-First Sync Protocol

### 5.1 Mandatory Client + Server Sanitization Gate & Frozen Canonical Digest (`CloudDJRedactionCore`; H3/H4)
Before ANY local `.basalt/defect-journal.jsonl` entry is staged for upload **AND re-executed server-side on EVERY free-text & JSON field across ALL write endpoints** (`dj_entries`, `dj_entry_amendments.reason`, `skill_improvement_rounds.byte_growth_reason`, `skill_eval_fixtures.public_summary_json`, `skill_peer_verdicts.revealed_summary_json` & `findings_json`, plus query params; ZERO raw request bodies or unredacted errors logged!):
1. **Explicit Opt-In Only:** Default `cloudSyncEnabled = false` (`DJ-28`). Local `scripts/defect_journal.swift record` never performs network I/O; upload happens ONLY on explicit `basalt dj sync --push` or `basalt dj import --push`.
2. **Deterministic Path Normalization (Including Literal `+` in Swift Extension Filenames; H3):** Reject or strip absolute home/drive paths (`/Users/...`, `/home/...`, `C:\...`); require 1D non-null POSIX repo-relative paths matching `^[A-Za-z0-9._+-]+(/[A-Za-z0-9._+-]+)*$` (verified against all `6,736` tracked Basalt files including `Qwen4ExpModel+CaleLoading.swift`, `0` false rejections!) with zero `.`/`..` traversal segments, zero NUL/control bytes, each `<= 256` bytes, `1..64` files, combined `<= 8,192` bytes, and total `dj_entries` UTF-8 text payload `<= 24,576` bytes (`octet_length`). HTTP clients MUST percent-encode literal `+` as `%2B` in query parameters (`GET /v1/dj/entries?file=...`).
3. **Fail-Closed Secret & Private-Data Scrubber (`DJ-14`, `DJ-26`):**
   - Extends `Sources/BasaltCore/SecretRedactor.swift` (fallible `[Pattern]?`, zero `try! NSRegularExpression`) covering PEM private keys, `hf_*`, `gh[pousr]_*`, `github_pat_*`, `sk-*`, AWS, Bearer/`Authorization` headers, session cookies (`set-cookie`, `next-auth`, `auth_session`), JWTs, Neon/Postgres URI credentials (`postgres(ql)?://[^@\s]+@`), base64/hex/URL-encoded secret literals, email/IPv4/IPv6 PII heuristics, and sealed benchmark bank markers (`frozen_test`, `frozen_all`, `13089`).
   - Any match rejects the entry locally and server-side (`422`); if regex compilation fails (`patterns == nil`), **fail closed** and refuse upload (`DJ-26`).
4. **Frozen Byte-Level Canonical Digest & Cross-Machine Convergent Deduplication (Mapped 1:1 to `JournalEntry` at `scripts/defect_journal.swift:10`):**
   - **Exact 12-field schema (reject unknown JSON keys on strict DTOs):** `commit`, `files`, `fix`, `jjChangeId`, `prevention`, `problem`, `rootCause`, `ruleId`, `severity`, `stage`, `timestamp`, `title`.
   - **Unicode normalization:** All text fields and file paths normalized to Unicode **NFC** before hashing.
   - **Timestamp precision:** Normalized to **RFC 3339 UTC whole seconds** (`YYYY-MM-DDTHH:MM:SSZ`, matching `ISO8601DateFormatter` in `scripts/defect_journal.swift`; reject invalid timestamps).
   - **Optional absence vs `null`:** Omitted `commit` / `jjChangeId` and explicit JSON `null` BOTH serialize as JSON `null` (empty string `""` rejected as schema error).
   - **`files` canonical order:** Deduplicated, NFC-normalized, sorted by **UTF-8 lexicographical byte order** (never locale-dependent).
   - **Canonical JSON & length-prefixed domain separation:** Compact UTF-8 JSON with sorted UTF-8 keys (`separators=(",",":")`, unescaped UTF-8 NFC text, no trailing newline):
     - `payload_sha256 = sha256(canonical_json_utf8_bytes)`
     - `idempotency_key = sha256("basalt-dj-v1:" || decimal_len(String(repo_id)) || ":" || String(repo_id) || ":" || payload_sha256)` (colon-delimited length-prefixed UTF-8, matching PostgreSQL `TEXT`-safe hashing cleanly!)
   - Recomputed identically on both client and server (`422` if client-supplied hash disagrees), backed by committed Swift + Python cross-language golden test vectors!

### 5.2 Legacy Local JSONL Bulk Import & Local Quarantine (`basalt dj import`; H4)
- Verifies `.basalt/defect-journal/` is gitignored via `git check-ignore` (fail closed if tracked/unignored) before creating any local state.
- Opens every parent path component from the verified repo root with `O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC` (`openat` traversal), opens `.basalt/defect-journal.jsonl` with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `fstat` (`S_IFREG`) (`DJ-16`, `DJ-27`), pins `(st_dev, st_ino, st_size, st_mtimespec)`, caps read bytes strictly to the pinned inode size snapshot, enforces per-line cap `<= 64 KiB`, rejects mid-write partial/unterminated trailing lines lacking `\n`, and re-verifies `fstat` identity/size/mtime after the final read without ever mutating `.basalt/defect-journal.jsonl`.
- `--dry-run` emits `{total_lines, valid_ready, duplicate_local, quarantined_redaction, quarantined_schema}`.
- Rejected lines are written **locally only** into gitignored `.basalt/defect-journal/import-quarantine.json` (`0o600`) containing `{line_no, line_sha256, reason_code}` (ZERO raw secret echoes!) and NEVER leave the host.

### 5.3 Per-Item Outbox Durability, Process Locking & Commit-Ordered Pull Cursors (`DJ-6`, `DJ-27`, `DJ-28`; H1)
- All local state lives strictly inside already-gitignored `.basalt/defect-journal/`:
  - `.basalt/defect-journal/sync.lock` (`O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `flock(LOCK_EX | LOCK_NB)`, `0o600` — single-writer process lock without blocking Swift concurrency threads),
  - `.basalt/defect-journal/sync-state.json` (scoped per `(repo_id, owner_id, principal_id, session_epoch)` tracking per-item states `pending -> inflight(batch_id, attempt) -> acked(entry_seq, change_seq) | quarantined(reason_code) | conflict_409` plus `last_pulled_change_seq`).
- Atomic staging (`DJ-27`): writes to a SHA-256 hashed sibling temp file (`.basalt/defect-journal/sync-state.<sha256>.tmp`, `O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC`, `0o600`), calls `fsync(fd)`, atomically replaces via `renameat`, and `fsync(dirFD)` — NEVER `chmod`ing pre-existing `.basalt/` or `.basalt/defect-journal/` directories.
- `POST /v1/dj/entries` executes a single-repo transaction holding the `dj_repo_cursors` row lock through `COMMIT`, using per-row `SAVEPOINT`s (batch `<= 64`) and separate-statement `SELECT` conflict verification under `READ COMMITTED`, returning `[{index, idempotency_key, outcome: "inserted" | "duplicate_noop" | "conflict_409" | "rejected_422", entry_seq?, change_seq?, error_code?}]`.
- **Commit-Ordered Pull Sync (`basalt dj sync --pull`):** Paginates `GET /v1/dj/changes` strictly by commit-ordered `(repo_id, change_seq > last_pulled_change_seq) ORDER BY change_seq ASC LIMIT N` — receiving BOTH new entries (projected via `v_dj_entries_effective`) AND late amendments (`supersede`, `retract_duplicate`, `redact_tombstone`, `link_issue`)! Client atomically persists BOTH received change records AND updated `last_pulled_change_seq` to disk BEFORE acknowledging/advancing the cursor.
- Teardown wraps outbox persistence, lock release, and connection close in `withTaskCancellationShield` (`DJ-6`).

---

## 6. Permissions, Team Lifecycle & Repo Rename/Transfer (Round R7)

### 6.1 RBAC Action Matrix
| Action | `.reader` | `.contributor` | `.maintainer` | `.ciBot` (`gh-oidc`) |
|---|---|---|---|---|
| Query `v_dj_entries_effective`, `dj_repo_change_feed`, `dj_rules_catalog`, `skill_*` | Yes | Yes | Yes | Yes (single `repo_id`) |
| Insert `dj_entries` (`principal_id == self`) | No | Yes | Yes | Yes (`code-review`, `test-methods`, `post-model` enforced in SQL!) |
| Insert `dj_entry_amendments` (`link_issue`, `retract_duplicate`, `supersede`) | No | Own entries only | Any entry in repo | No |
| Insert `dj_entry_amendments` (`redact_tombstone`) | No | No | Yes | No |
| Update `dj_rules_catalog` | No | No | No (`basalt_migrator` migration only) | No (`basalt_migrator` migration only) |
| Open `skill_improvement_runs`, bind evidence, record `author_frozen` & rounds | No | Yes (as `github_user` author) | Yes (as `github_user` author) | **Explicitly Forbidden** |
| Commit `reviewer_withheld_commitment`, record `skill_peer_verdicts`, `approve`/`reject` run | No | No | Yes (`github_user`, `reviewer != author`) | **Explicitly Forbidden** |
| Read `audit_events` for target repo (`target_repo_id IN maintainer_repo_ids`) | No | No | Yes (per-repo only!) | No |
| Bootstrap / transfer / rename / archive / suspend `repo_registry` | No | No | Trusted server lifecycle definer (`bootstrap_repository` / `record_repo_lifecycle`) | No |

### 6.2 Collaborator/Org Revocation, Role Downgrade & Offboarding
1. **Bounded Revocation Propagation on BOTH Reads & Writes (`<= 60s` fast path, `<= 15m` hard ceiling; H3):**
   - Issue B consumes GitHub App webhooks (`member`, `membership`, `organization`, `team`, `repository`, `installation_repositories`) and immediately publishes a revocation watermark `(principal_id, repo_id?, owner_id?, revoked_before)` to `AuthSessionRevocationOracle`.
   - **BOTH `GET` read AND `POST`/`PATCH` write routes** in Issue A query `AuthSessionRevocationOracle` with fail-closed cache TTL `<= 60s` (unreachable oracle -> fail closed HTTP `503 Service Unavailable`, never failing open!), and emit `Cache-Control: no-store` so revoked principals lose read and write access (including cached private summaries) within `<= 60s`.
2. **Offboarding & Historical Immutability:**
   - Removed contributors/maintainers lose all future read/write access (`401`/`403`), while their past `dj_entries`, `dj_entry_amendments`, and `skill_peer_verdicts` remain **immutable and intact** (attributed solely to numeric `gh:<uint64>` with zero personal PII).
   - Any `open` or `converged` `skill_improvement_runs` authored by an offboarded user may be closed (`stopped_budget` or `rejected`) by an active `.maintainer` without deleting prior rounds.
3. **Repository Activation, Rename, Transfer & Archival (`(repo_id, owner_id)` Immutability; H1):**
   - **First Activation:** Trusted server onboarding calls `basalt_dj.bootstrap_repository(repo_id, owner_id, slug, actor)` after verifying the GitHub App installation, atomically inserting `repo_registry` + `dj_repo_cursors (repo_id, 0)` + `audit_events ('repo.bootstrapped')`.
   - **Rename (`owner/old -> owner/new`):** Immutable `(repo_id, owner_id)` stays unchanged; `record_repo_lifecycle` updates `current_slug` and appends old slug to `previous_slugs`; `idempotency_key` and RLS require zero migration, and any future re-registration of `owner/old` receives a brand-new `repo_id` (zero repo-jacking!).
   - **Transfer (`owner_id` changes):** `record_repo_lifecycle` sets `status = 'transferred'`, `transferred_at = now()`, `pre_transfer_access_authorized = false` — blocking old-owner grants immediately (`423`/`403`) AND keeping **new-owner access to pre-transfer private records explicitly `OFF` by default** until an authorized dual-party migration approves it!
   - **Suspension:** `status = 'suspended'` blocks **BOTH reads (`0` rows / `423`) AND writes (`423`)** fail-closed!
   - **Archival:** `status = 'archived'` allows reads (`SELECT` for `.reader+` with matching `owner_id`) while rejecting all writes (`423 Locked`).

---

## 7. Audit Trail, Retention, Erasure Tension, PITR Drills & Cost Ceilings (Round R8)

1. **Append-Only Security & Mutation Audit (`basalt_dj.audit_events`):**
   - Records every write, amendment, tombstone, catalog sync, skill lifecycle transition, auth/RLS denial (via `append_denied_audit_event`), quota throttle, and repo lifecycle change with `(audit_seq, repo_id, occurred_at, principal_id, role, token_jti, action, target_table, target_id, outcome, http_status, request_sha256, error_code)`.
   - Contains **ZERO PII, ZERO raw payloads, and ZERO secrets**. Protected by Class A `BEFORE UPDATE OR DELETE` trigger (`42501`).
2. **Retention Windows (Project-Level Neon PITR Discipline; H4):**
   - `dj_entries`, `dj_entry_amendments`, `dj_repo_change_feed`, `skill_*`: indefinite hot retention while `repo_registry.status = 'active'` (~2–4 KiB/entry; 100k entries < 400 MiB). Repos archived `> 365 days` may be exported to encrypted cold snapshots.
   - `audit_events`: **365 days hot** in Neon (range-partitionable monthly by `occurred_at` once `> 1M` rows; expired partitions detached/archived by a dedicated `basalt_migrator` retention job only after cold archival, never row-level `DELETE` on active rows).
   - Because Neon `history_retention_seconds` is a **project-level** setting, Production (`history_retention_seconds = 604800`, 7-day PITR) and CI (`history_retention_seconds = 0`, zero-PII `schema-seed`) MUST live in **two separate Neon projects** with distinct credentials and API keys!
3. **GDPR / Right-to-Erasure & Accidental Secret-Leak vs Append-Only Tension (H3):**
   - **Primary Control (Zero-PII by Construction):** No names, emails, IPs, local user paths, or raw prompts ever enter `dj_entries` or `audit_events`; attribution uses opaque numeric `gh:<uint64>`.
   - **Tier 1 — Logical Redaction Tombstone (Standard):** Maintainer appends `dj_entry_amendments (amendment_kind = 'redact_tombstone')` (emitting a `dj_repo_change_feed` event so pull syncs immediately evict local cached bodies!). `v_dj_entries_effective` immediately masks text columns to `'[REDACTED_BY_TOMBSTONE]'` and `files` to `ARRAY['_redacted/tombstoned-entry']` (and `basalt_app_ro` has direct base-table `SELECT` revoked!).
   - **Tier 2 — Break-Glass Logical Overwrite Purge (Legal/Secret-Leak Emergency Only):** Two-person maintainer runbook invokes `basalt_migrator`-only `basalt_dj.purge_tier2_incident(repo_id, entry_seq, incident_id, approver_a, approver_b)` on the direct endpoint: logically overwrites offending text columns with `'[PURGED:<incident_id>]'` and `files` with valid sentinel `ARRAY['_redacted/purged-entry']` (passes `valid_repo_files`!), preserves `(entry_seq, repo_id, idempotency_key, payload_sha256, rule_id, occurred_at)`, appends a `redact_tombstone` + `dj_repo_change_feed` eviction event + `audit_events ('dj.break_glass_purge')`, and mandates immediate credential rotation.
   - **Honest Physical-Media & Restore Re-Application Disclosure:** SQL `UPDATE` is a **logical overwrite**, NOT instant physical media/cryptographic destruction — dead MVCC tuples clear on `VACUUM`, Neon PITR WAL ages out over 7 days, and any PITR restore branch, read replica, or logical `pg_dump` restore MUST re-apply the persisted incident purge list BEFORE serving runtime traffic!
4. **Neon PITR Restore Drills, Logical `pg_dump` Manifest & Separate 3-Stage Logical Restore Drill (`#16916`/`#16944`):**
   - **PITR & Daily Logical Dump:** Production project enforces `history_retention_seconds = 604800` (`7 days` PITR; `RPO <= 1s`, `RTO <= 15 min`), plus daily encrypted logical backups executed as `basalt_backup_ro` via **`pg_dump --format=custom --schema=basalt_dj --enable-row-security --snapshot=<exported_snap_id>`** (`RPO <= 24h`). Because PostgreSQL 17 `pg_dump` defaults to `row_security = off` (failing `rc=1` even on `USING (true)` for `NOBYPASSRLS` non-owners), `--enable-row-security` is mandatory — AND because `--enable-row-security` could silently omit rows if a policy ever regressed, every backup job MUST on the **exact same `REPEATABLE READ` snapshot**:
     1. Inspect `pg_policies` / `pg_class` verifying every `FORCE RLS` table in `basalt_dj` has a permissive `FOR SELECT TO basalt_backup_ro` policy with `qual = 'true'` and **ZERO** `RESTRICTIVE` policies applying to `basalt_backup_ro`;
     2. Invoke `basalt_dj.backup_table_counts_manifest()` (`SECURITY DEFINER`, owned by `basalt_migrator`) inside the same `REPEATABLE READ` `pg_export_snapshot()` transaction to capture an unfiltered **per-table row-count** manifest, and assert `100%` **exact per-table row-count equality** against the extracted dump table counts (fail closed on any discrepancy!). Because PostgreSQL sequences are non-transactional and do NOT respect MVCC snapshots (`postgresql.org/docs/17/functions-sequence.html`), do **NOT** assert snapshot-equality on live sequence counters (which would falsely fail busy backups on harmless forward `nextval` motion); instead record each sequence's `(last_value, is_called)` from the **dump archive itself** (`setval` records) for restore verification.
   - **Automated Monthly PITR Branch Drill:** Forks ephemeral branch `drill-pitr-<yyyymmdd>` at `now() - interval '24 hours'`, executes `basalt dj verify-ledger` as `basalt_backup_ro` (verifies `schema_migrations` checksums, full-table row counts across all 13 tables under `FORCE RLS`, sampled `payload_sha256` recomputation, FK & RLS policy presence, and Tier-2 purge re-application check), emits pass/fail telemetry, and deletes the branch in `defer` (`TTL <= 30 min`).
   - **Separate Monthly 3-Stage Logical Restore Drill (Distinct From PITR):** Restores the daily custom archive via `pg_restore` as `basalt_migrator` into a **fresh isolated database/schema** (ephemeral scratch branch) in strict 3-section order: (1) `--section=pre-data` (schema, functions, tables, sequences **before** enabling RLS/triggers), (2) `--section=data` (`COPY` loads all rows cleanly before RLS/FK/trigger activation), (3) `--section=post-data` (indexes, composite FKs, triggers, `ENABLE/FORCE ROW LEVEL SECURITY`, policies, role grants). Before admitting any runtime access, verifies (without mutating production): all 13 tables + 2 `security_barrier` views match exact RLS policies & `basalt_migrator` ownership, per-table row counts match the snapshot manifest 100%, every restored sequence's `(last_value, is_called)` matches the **archive** AND its next permitted value (`last_value + 1` if `is_called` else `last_value`) is strictly `> COALESCE(MAX(id), 0)` of the restored table, and persisted Tier-2 `purge_tier2_incident` entries are re-applied!
5. **Hard Neon Compute, Storage & Cost Ceilings + Alerting:**
   - Compute autoscaling cap: `min_cu = 0.25`, `max_cu = 2.0` (`suspend_timeout = 300s` on dev/CI/low-traffic branches; configurable warm override on high-SLA prod).
   - Storage ceilings on `main`: `2 GiB` (`70%`) warning alert -> `4 GiB` (`85%`) non-P0 write throttle alert -> `5 GiB` (`95%`) fail-closed write circuit-breaker (`HTTP 507 Insufficient Storage`, preserving reads and `p0` emergency redactions!).
   - Monthly compute-hour alerts at `50%`, `80%`, and `95%` of configured `max_monthly_cu_hours`, plus hard CI concurrency cap (`<= 5` active `ci-*` branches, `TTL <= 30 min`).

---

## 8. Skill/Eval Pinning, Sealed Withheld Reveal & Anti-Drift (Round R9)

Aligned 1:1 with `.claude/skills/skill-recursive-improve/SKILL.md` and `verify_skill_integrity.py`:
1. **Immutable Run Input Pinning (`skill_improvement_runs` + `skill_run_evidence`):**
   - `INSERT` into `skill_improvement_runs` is unconditionally forced to `status = 'open'`, `reviewer_principal_id = NULL`, `best_round_no = NULL`, `closed_at = NULL`, `max_rounds BETWEEN 1 AND 5` (default `3`).
   - Before Round 1 starts, the run locks: `base_commit_sha` (40-hex `main@origin` SHA), `dj_registry_sha256` (`scripts/defect_journal.swift` SHA-256), `verifier_sha256` (`verify_skill_integrity.py` SHA-256), `baseline_bundle_sha256`, `1..32` `skill_run_evidence` links (parent-locked `FOR UPDATE` and frozen once Round 1 is inserted), the `author_frozen` fixture (`round_no = 0`), and the mandatory **Round 0 baseline** row in `skill_improvement_rounds`.
2. **Exact `verify_skill_integrity.py` Field Mapping & Static-vs-Behavioral Separation:**
   - Every `skill_improvement_rounds` row records exact `SkillAuditResult` fields: `bundle_sha256`, `content_sha256`, `body_bytes`, `bundle_bytes`, `bundle_files_count`, `mirror_mode`, `mirror_parity`, `frontmatter_valid`, `unsafe_paths_count`, `broken_paths_count`, `unknown_dj_ids_count`, `secret_hits_count`, `static_status`.
   - Static pass NEVER implies behavioral acceptance: SQL `CHECK` + parent-locked `BEFORE INSERT` trigger enforce BOTH static pass (`0` unsafe/broken/unknown-DJ/secret hits, valid frontmatter, `mirror_parity = true`) AND behavioral gain (`solved_cases > prior_best.solved_cases` or broken-path repair with equal `solved_cases`, `lost_passing_cases = 0`, `safety_regressions = 0`, `false_positives <= prior_best.false_positives`, and justified `byte_growth_reason` when `body_bytes > prior_best.body_bytes`).
   - Repeated `bundle_sha256` across rounds forces `accepted = false` and `stop_reason = 'repeated_bundle_sha256_cycle'`.
3. **Cryptographic Sealed Withheld Commitment & Verifiable Opening Protocol (H2/H5):**
   - **Pre-Candidate Sealing (Structural Parent-Lock Invariant; `#16957`):** Because PostgreSQL `DEFAULT now()` is frozen at transaction start and caller-supplied `created_at` cannot prove causal ordering, `BEFORE INSERT` triggers on `skill_eval_fixtures` and `skill_improvement_rounds` overwrite `NEW.created_at := pg_catalog.clock_timestamp()` AND serialize on the **same parent `skill_improvement_runs FOR UPDATE` lock**: inserting a `reviewer_withheld_commitment` (`owner_principal_id = app.principal_id`, `reviewer <> author`, `github_user`, `.maintainer`, `consumed_at = NULL`, `public_summary_json = NULL`, `commitment_sha256 = sha256(reveal_salt_hex || ":" || canonical_manifest_sha256)`) is **unconditionally REJECTED (`42501`) if a candidate row ALREADY EXISTS in `skill_improvement_rounds` for `(run_id, round_no)`** — even if both run in the same transaction or a stale-start transaction holds an older `now()`! Because `skill_improvement_rounds` is Class A immutable and `basalt_app_ro` reads strictly through `v_skill_eval_fixtures_public`, zero withheld content exists in Neon before grading and pre-candidate sealing is structurally guaranteed!
   - **Atomic One-Shot Opening, Consumption & Reveal (`BEFORE` + `AFTER INSERT` `SECURITY DEFINER` Triggers):** Submitting `skill_peer_verdicts` locks parent `run` & `fixture` `FOR UPDATE` inside `BEFORE INSERT` (`SECURITY DEFINER`, zero `UPDATE` grant to `basalt_app_rw`, zero mutations, server-assigned `clock_timestamp()`), verifies `NEW.reviewer_principal_id = app.principal_id`, `reviewer <> author`, `evaluated_bundle_sha256 = round.bundle_sha256`, `evaluated_commit_sha IS NOT DISTINCT FROM round.commit_sha`, `withheld_total = fixture.case_count`, `withheld_fp BETWEEN 0 AND 64`, `UNIQUE (withheld_fixture_id)`, AND verifies the opening natively via PostgreSQL 17 `encode(pg_catalog.sha256(convert_to(NEW.reveal_salt_hex || ':' || NEW.canonical_manifest_sha256, 'UTF8')), 'hex') = fixture.commitment_sha256`; then `AFTER INSERT` atomically stamps `consumed_at = now()` and reveals sanitized `public_summary_json` (immune to `ON CONFLICT DO NOTHING` side-effect leaks!).
   - **Fresh Withheld After `hold`/`reject`:** Because `UNIQUE (run_id, commitment_sha256)` and `UNIQUE (withheld_fixture_id)` block reuse while `uq_skill_fixtures_active_withheld` scopes uniqueness to `consumed_at IS NULL`, any re-edit after `hold`/`reject` MUST advance to a new candidate round `r + 1 <= max_rounds` with a brand-new withheld commitment sealed BEFORE round `r + 1` is inserted (`skill-recursive-improve` §2.2, `codex #16883`/`#16957`); if `r == max_rounds` (no rounds left), the run MUST close as `stopped_budget` or `rejected`!
4. **Anti-Drift & Serialized Approval Closure (H2/H5):**
   - `open -> approved` is forbidden; approval occurs ONLY via `converged -> approved` inside a single locked transaction verifying: current `main@origin` `dj_registry_sha256` and `verifier_sha256` (forcing `stopped_drift` on mismatch), winning `accepted = true` round `(best_round_no, bundle_sha256, commit_sha)` with **non-null concrete `commit_sha`**, and a committed `'approve'` verdict where **`v.reviewer_principal_id = NEW.reviewer_principal_id`**, `v.withheld_fp == 0`, `v.withheld_solved == v.withheld_total`, and its fixture opening + pre-candidate sealing invariant verified! Once closed, terminal runs freeze ALL fields and reject any further child inserts.

---

## 9. Network Failure Modes, Error Budgets, Quotas & DoS Bounds (Round R10)

### 9.1 Failure Modes, Capped Jittered Backoff & Pure Circuit Breaker
- **Handled Fault Classes:** DNS/TLS verification failures, Neon scale-to-zero wake (`connect_timeout = 5s`), PgBouncer pool exhaustion (`SQLSTATE 53300` / `08P01` / HTTP `503`), serialization/lock contention (`40001`, `55P03`), HTTP `429` (honors `Retry-After` via `RetryAfterMiddleware`), partial batch outcomes, and mid-flight task cancellation (`withTaskCancellationShield`).
- **Capped Exponential Full-Jitter Backoff (`DJ-19`):**
  - `cap_ms = min(500 * (1 << min(attempt, 6)), 60_000)`; sleep `Uniform(0, cap_ms)` (via injected `Clock` — zero raw `Task.sleep` in tests!), max `5` attempts per sync invocation; shift capped at `6` so integer overflow is impossible.
  - `4xx` errors (`400`, `401`, `403`, `409`, `422`, `423`) are NEVER retried blindly and NEVER trip the transport circuit breaker.
- **Pure Value-Core Circuit Breaker (`CloudDJCircuitBreakerCore`):**
  - `Closed -> Open` after `5` consecutive transport / `5xx` / `53300` failures within `60s`; `Open` fast-fails locally for `30s` (local `.basalt/defect-journal.jsonl` stays 100% zero-latency) before allowing `1` single `Half-Open` probe.

### 9.2 Error Budgets & SLOs
- **Local DJ Append SLO:** `100%` offline availability, `p99 < 5 ms` (strictly decoupled from cloud health).
- **Cloud API Availability SLO:** `99.5%` monthly (error budget `~3.6 h/month`), excluding planned direct-endpoint DDL maintenance (`< 5 min`).
- **Warm Neon Latency SLOs:** `GET /v1/dj/changes` & `GET /v1/dj/entries` keyset page `p95 < 150 ms`, `p99 < 400 ms`; `POST /v1/dj/entries` (batch `<= 64`) `p95 < 300 ms`, `p99 < 800 ms`; cold-start wake `p95 < 2.5 s`.
- **Sync Convergence SLO:** `>= 99.9%` eligible outbox entries acknowledged within `<= 3` sync runs while online; `0%` duplicate rows; `0%` missed out-of-order commits; `0%` silent drops.

### 9.3 Frozen Cross-Slot REST Route, DTO, Body-Limit & Quota Table (`DJ-14`, `DJ-15`, `DJ-23` / `SR-11`)
Exact-before-prefix route limits MUST be synchronized in `JSONNestingLimitMiddleware.bodyLimit(for:)`, `RateLimitMiddleware`, `RequestGuardMiddleware`, and `APIKeyAuthenticator` (with strict `Origin` validation on all local privileged routes per `DJ-19`, nested `OrderedJSON` duplicate-key, unknown-key & bool-vs-int rejection per `DJ-15`/H4, `Cache-Control: no-store` on all authenticated responses, literal `+` preserved via `%2B` query encoding, non-conforming float `.convertToString` encoding + throwing encoder returning explicit HTTP `500` instead of `(try? encoder.encode) ?? Data()` per `DJ-15`/`DJ-16`, and ZERO raw request bodies/secrets in server error logs!):

| Method & Exact Route | Min Role | Body Cap | JSON Depth | Rate Limit (Principal / Repo) | Pagination / Batch Cap |
|---|---|---:|---:|---|---|
| `POST /v1/dj/entries` | `.contributor` / `.ciBot` | `256 KiB` | `16` | `60/min` / `300/min` (`5,000` rows/day/repo) | `1..64` items; per-item outcome array + `change_seq` |
| `GET /v1/dj/changes` | `.reader` | — | — | `120/min` / `600/min` | Commit-ordered keyset `after_change_seq`, `limit 1..200` (entries + amendments) |
| `GET /v1/dj/entries` | `.reader` | — | — | `120/min` / `600/min` | Filtered keyset `after_seq`, `limit 1..200` (zero `OFFSET`), max `4` exact `file` filters (`%2B`-safe) |
| `POST /v1/dj/entries/:seq/amendments` | `.contributor` (own) / `.maintainer` | `16 KiB` | `8` | `30/min` / `120/min` | `1` amendment/req; emits `change_seq` |
| `GET /v1/dj/rules` | `.reader` | — | — | `120/min` / `600/min` | Read-only full catalog (`<= 1,000` rules; synced only by `basalt_migrator`) |
| `POST /v1/skills/improve/runs` | `.contributor` / `.maintainer` (`github_user`) | `64 KiB` | `12` | `20/min` / `60/min` | Max `50` simultaneous `open` runs/repo |
| `GET /v1/skills/improve/runs` | `.reader` | — | — | `120/min` / `600/min` | Keyset cursor, `limit 1..100` |
| `GET /v1/skills/improve/runs/:id` | `.reader` | — | — | `120/min` / `600/min` | Run + evidence + fixtures (`v_skill_eval_fixtures_public`) + rounds + verdicts |
| `PATCH /v1/skills/improve/runs/:id` | Author / `.maintainer` (`github_user`) | `16 KiB` | `8` | `30/min` / `120/min` | Locked monotone status transition only (never `open -> approved`) |
| `POST /v1/skills/improve/runs/:id/fixtures` | Author / `.maintainer` (`github_user`) | `128 KiB` | `16` | `30/min` / `120/min` | `case_count 1..64`, `public_summary_json <= 64 KiB` (`NULL` pre-consume if withheld) |
| `POST /v1/skills/improve/runs/:id/rounds` | Author (`github_user`) | `64 KiB` | `12` | `30/min` / `120/min` | Contiguous `round_no 0..max_rounds (1..5, default 3)` |
| `POST /v1/skills/improve/runs/:id/verdicts` | `.maintainer` (`github_user != author`) | `128 KiB` | `16` | `30/min` / `120/min` | One-shot `withheld_fixture_id`, opening verified, `findings_json <= 64 KiB` |
| `GET /v1/dj/audit` | `.maintainer` (`target_repo_id IN maintainer_repo_ids`) | — | — | `60/min` / `180/min` | Single-repo keyset `after_audit_seq`, `limit 1..200` |

### 9.4 Payload, JSON & GIN-Index DoS Bounds
- **GIN Amplification Guard:** `basalt_dj.valid_repo_files(files)` short-circuits `array_ndims = 1` BEFORE `array_position(NULL) IS NULL`, bounds `1..64` elements, `<= 256` bytes/path, combined `<= 8,192` bytes, allowing `[A-Za-z0-9._+-]`; `GET /v1/dj/entries?file=...` uses exact `files @> ARRAY[$1]::text[]` (max `4` filters, ZERO leading-wildcard `ILIKE '%...%'` full-table scans!).
- **Row & JSONB Caps:** Single `dj_entries` UTF-8 text + files footprint bounded `<= 24,576` bytes via `basalt_dj.dj_entry_text_bytes(...)` SQL `CHECK` AND API validation; JSONL import line cap `<= 64 KiB`; `public_summary_json`, `revealed_summary_json`, and `findings_json` capped at `<= 65,536` bytes in SQL and validated for nesting depth `<= 16`, duplicate keys, and unknown keys via `OrderedJSON` BEFORE hitting Neon.

### 9.5 CLI & MCP Surfaces (Single-Source `CloudDJConfig`)
- **CLI (`Sources/BasaltCLI/DJCloudCommand.swift` — HTTPS Client Only, Zero Direct DB Role):**
  - `basalt dj import [--dry-run] [--push] [--repo owner/repo] [--json]`
  - `basalt dj sync [--push] [--pull] [--dry-run] [--repo owner/repo] [--json]`
  - `basalt dj query [--rule DJ-16] [--severity p1] [--file Sources/...] [--after-seq N] [--limit 50] [--json]`
  - `basalt dj verify-ledger [--json]`
  - `basalt skills-improve open-run|commit-fixture|record-round|record-verdict|close-run|status ... [--json]`
- **MCP (`Sources/BasaltServer/MCP/MCPServer+CloudDJ.swift`, Read-Only by Default):**
  - `dj_search` (queries cloud `v_dj_entries_effective` + local `.basalt/defect-journal.jsonl` by rule/severity/exact file path), `skill_improve_status` (reads run/round/verdict ledger via `v_skill_eval_fixtures_public`). Write MCP tools remain disabled by default unless explicit authenticated opt-in is enabled.

---

## 10. Expand/Contract Migrations, Forward-Only Rollback & Ephemeral CI Branching (Round R11)

1. **Zero-Downtime Expand / Contract DDL Discipline (`basalt_migrator` on Direct Endpoint):**
   - **Expand:** Only additive nullable columns, new tables/views, `CREATE INDEX CONCURRENTLY` (outside multi-statement transactions), and `ADD CONSTRAINT ... CHECK (...) NOT VALID` followed by `VALIDATE CONSTRAINT` (zero long `ACCESS EXCLUSIVE` locks!).
   - **Dual-Read / Backfill:** Deploy application supporting both old and new shapes; backfill in bounded chunks (`<= 1,000` rows/tx, `lock_timeout = '2s'`).
   - **Contract:** Drop deprecated columns/views only in a subsequent release after 100% of live instances pass the new schema version.
   - **Fail-Closed Startup Handshake:** `NeonLedgerClient` reads `basalt_dj.schema_migrations` on startup, verifies `min_compatible_app_ver <= client_schema_ver <= max(version)` AND exact SHA-256 checksums for migrations `1..client_schema_ver`, failing closed before serving any request on mismatch.
2. **Forward-Only Rollback Playbooks (Zero Destructive `DOWN` SQL):**
   - Destructive `DROP TABLE` / `DROP COLUMN` rollback scripts are strictly forbidden on append-only ledgers.
   - **App Rollback:** Binary `N-1` runs cleanly against expanded DB `N` whenever `min_compatible_app_ver <= N-1`.
   - **Schema Compensating Fix:** Ship forward migration `N+1` verified first on an ephemeral Neon branch in the isolated CI project.
   - **Catastrophic Recovery:** Fork a Neon PITR branch in the production project at `t_pre_migration`, re-apply any persisted Tier-2 `purge_tier2_incident` ledger entries, run `basalt dj verify-ledger` via `basalt_backup_ro`, promote/restore endpoint, and replay local client `.basalt/defect-journal/sync-state.json` outboxes idempotently.
3. **Isolated Zero-PII CI Neon Project, Ephemeral `schema-seed` Lifecycle & Orphan GC (H4):**
   - CI runs strictly in a **separate zero-PII Neon project** (`history_retention_seconds = 0`, separate API key & DB credentials, NEVER sharing the production Neon project or copying production `main`!). **Fork PRs NEVER receive Neon DB secrets** (fork PRs run pure-CPU mock/unit/TSan tests only!).
   - Permanent zero-PII branch **`schema-seed`** inside the CI Neon project stores ONLY applied migrations, `dj_rules_catalog`, and synthetic non-PII fixtures.
   - Trusted-branch CI lifecycle:
     1. Check active `ci-*` branches `<= 5` (fail/wait gracefully if cap reached);
     2. Create `ci-<gh_run_id>-<attempt>-<short_sha>` off `schema-seed` with `expires_at = now() + 30 min`;
     3. Apply `migrations/*.sql` on direct endpoint as `basalt_migrator`;
     4. Run full SQL/RLS/grant/PgBouncer/commit-order/concurrency integration tests under real SQL roles (`basalt_app_rw`, `basalt_app_ro`, `basalt_backup_ro`);
     5. Delete branch unconditionally in `always()` / `defer` (`withTaskCancellationShield`).
   - **Orphan Branch GC:** Scheduled 30-minute cleanup sweeps any `ci-*` or `drill-*` branch older than `30 min` and alerts if `> 0` orphans are reaped.

---

## 11. `SR-1..SR-18` & `DJ-1..DJ-30` Compliance Traceability Matrix

| Spec-Review Gate | Applicability | Enforcement in This Specification |
|---|---|---|
| `SR-1` (`DJ-1`), `SR-4` (`DJ-3` MLX), `SR-9` (`DJ-17`/`18`) | N/A (MLX GPU / quantization / vision) | Zero MLX/Metal code touched; non-MLX file-pinning part of `DJ-3` enforced via §5.2 (`openat` `O_NOFOLLOW`, post-read `fstat`). |
| `SR-2` (`DJ-2`) | **Enforced** | Reuses `BasaltEnvironment`, `SecretRedactor`, `OrderedJSON`, `BasaltServer/REST/Middleware/*`; freezes `CloudDJStore` & `CloudPrincipalVerifier` protocols in `BasaltCore`. |
| `SR-3` (`DJ-4`) | **Enforced** | Single-source `CloudDJConfig` across CLI, REST, and MCP (§9.3, §9.5) with explicit conflict refusals. |
| `SR-5` (`DJ-7`) | **Enforced** | Clean 4-worker `jj` workspace partition for Issue A (§12.2) + strict isolation from Issue B; zero `.basalt/` commits. |
| `SR-6` (`DJ-14`) | **Enforced** | Deny-by-default auth on GET & POST, fail-closed empty `repoGrants`, exact-before-prefix route limits (§9.3), scrubbed env, zero unguarded shell execution, zero raw SQL exposure to clients. |
| `SR-7` (`DJ-15`) | **Enforced** | Nested `OrderedJSON` dup-key, unknown-key & bool-vs-int rejection, JSON depth `<= 16`, throwing JSON encoder -> explicit HTTP `500`, strict weak ordering on sync/round rankings. |
| `SR-8` (`DJ-16`) | **Enforced** | Parent-walk `O_NOFOLLOW \| O_DIRECTORY`, `O_RDONLY \| O_NOFOLLOW \| O_NONBLOCK \| O_CLOEXEC` + `fstat(S_IFREG)` + `sync.lock` + `.convertToString` non-conforming float encoding. |
| `SR-10` (`DJ-19..22`) | **Enforced** | `Origin` check, capped backoff shifts (`min(attempt, 6)`), deny-by-default auth, centralized `BasaltEnvironmentKey`, zero silent fallback. |
| `SR-11` (`DJ-23`) | **Enforced** | Frozen REST routes/DTOs/types (§9.3, §2.1), unique `AGENT_NAME` per worker, cooperative async tests (zero busy-spin), dynamic PEM headers in redaction tests. |
| `SR-12` (`DJ-24`) | **Enforced** | Safe 1D non-null `files` (`64 × 256` bytes, total `<= 8,192`), summed UTF-8 `octet_length <= 24,576` row budget, bounded `previous_slugs`/`check_stages`, `<= 64 KiB` line & JSONB caps, `limit 1..200`, `max_rounds 1..5` (default `3`). |
| `SR-13` (`DJ-25`) | Applicable (state consistency) | Serialized `dj_repo_cursors` `FOR UPDATE` commit-order feed, per-row `SAVEPOINT`, parent-locked run/evidence mutations, `AFTER INSERT` verdict consume. |
| `SR-14` (`DJ-26`) | **Enforced** | Fallible `SecretRedactor` regex compilation fails closed client & server-side; revocation oracle & stale JWKS fail closed. |
| `SR-15` (`DJ-27`) | **Enforced** | Pinned input `fstat` before/after final read, capped to inode snapshot, mid-write tail rejected, SHA-256 temp staging (`0o600`), `fsync` + `renameat` + `fsync(dirFD)` without `chmod`ing `.basalt/`. |
| `SR-16` (`DJ-28`) | **Enforced** | Explicit opt-in (`cloudSyncEnabled = false`), verified `CloudPrincipal`, `Cache-Control: no-store`, per-`(repo_id, owner_id, principal_id, session_epoch)` outbox invalidation on account switch. |
| `SR-17` (`DJ-29`) | **Enforced** | Reconciled evidence chain (`base_commit_sha`, `dj_registry_sha256`, `verifier_sha256`, `bundle_sha256`), anti-drift halt, pre-candidate sealed withheld commitment opening verification, cross-language golden digest vectors. |
| `SR-18` (`DJ-30`) | **Enforced** | Per-test isolated temporary roots cleaned on success and failure; deterministic injected `Clock`; ST-0024 `--maximum-repetitions 10`. |

---

## 12. Cross-Issue Boundary, Phased Implementation/Testing Checklists & 12-Round Ledger (Round R12)

### 12.1 Strict Cross-Issue Boundary Matrix (Zero Overlap, Zero Gap)
| Component | Issue A (Neon DJ & Skill Store — This Spec) | Issue B (GitHub OAuth/OIDC & RBAC — Separate Issue) |
|---|---|---|
| **Neon Schema** | `basalt_dj.*` (`13` tables + `2` `security_barrier` views + `4` lifecycle/audit/purge definers) | `basalt_auth.*` (OAuth PKCE/device state, sessions, JWKS keys, webhook sync, `principal_revocations`) |
| **Neon Roles** | `basalt_migrator`, `basalt_app_rw`, `basalt_app_ro`, `basalt_backup_ro` (SQL non-owner, zero `neon_superuser`, zero `BYPASSRLS`) | `basalt_auth_migrator`, `basalt_auth_rw` (ZERO write grants on `basalt_dj.*`) |
| **Swift Core Seam** | Defines `CloudPrincipal`, `PrincipalKind`, `CloudDJRole`, `RepoGrant`, `CloudPrincipalVerifier`, `AuthSessionRevocationOracle`, `StaticTestPrincipalVerifier` in `BasaltCore/CloudDJ/` | Implements live `GitHubOAuthPrincipalVerifier`, `GitHubOIDCExchange` (binding `repository_id`, `repository_owner_id`, `job_workflow_ref`, `workflow_ref`, `event_name`, protected `ref`/env), `GitHubWebhookRoleSync`, `JWKSKeyManager` (isolated single-audience JWTs: `aud == "basalt-cloud-dj"` vs optional `"basalt-gamification"` for `#1887`/`#1888`), `NeonRevocationOracle` |
| **REST Routes** | `/v1/dj/*`, `/v1/skills/improve/*` (§9.3) | `/v1/auth/github/*`, `/.well-known/jwks.json`, `/v1/auth/sessions/*`, `/v1/webhooks/github` |
| **CLI Commands** | `basalt dj ...`, `basalt skills-improve ...` | `basalt auth login --github [--device]`, `basalt auth status`, `basalt auth logout` |
| **`BasaltEnvironmentKey`** | `BASALT_DJ_CLOUD_ENABLED`, `BASALT_DJ_API_BASE_URL`, `BASALT_NEON_POOLED_URL` (secret, server-only), `BASALT_NEON_DIRECT_URL` (secret, migrator/backup-only), `BASALT_DJ_AUTH_JWKS_URL`, `BASALT_DJ_AUTH_ISSUER`, `BASALT_DJ_REPO_ID`, `BASALT_DJ_OWNER_ID`, `BASALT_DJ_REPO_SLUG` | `BASALT_GITHUB_CLIENT_ID`, `BASALT_GITHUB_CLIENT_SECRET` (secret), `BASALT_GITHUB_APP_ID`, `BASALT_GITHUB_APP_PRIVATE_KEY_PATH` (secret), `BASALT_GITHUB_WEBHOOK_SECRET` (secret), `BASALT_AUTH_JWT_SIGNING_KEY_PATH` (secret) |

### 12.2 Issue A Parallel `jj` Workspace Partition (4 Workers, Zero Overlap)
1. **Worker 1 (`Sources/BasaltCore/CloudDJ/` + `BasaltEnvironment.swift` + `SecretRedactor.swift`):** Value core (`CloudPrincipal`, `PrincipalKind`, `RepoGrant`, `CloudDJConfig`, `CloudDJEntryCore` with frozen NFC canonical digest + joint Swift/Python golden vectors, `CloudDJRedactionCore`, `SkillImproveLedgerCore`, `CloudDJOutboxReducer`, `CloudDJCircuitBreakerCore`), protocols (`CloudDJStore`, `CloudPrincipalVerifier`, `AuthSessionRevocationOracle`, `StaticTestPrincipalVerifier`) + pure-CPU unit tests.
2. **Worker 2 (`migrations/0001_basalt_dj_init.sql` + `scripts/verify_neon_dj_schema.py`):** Full `PostgreSQL 17` DDL (`13` tables, `2` `security_barrier` views, composite FKs, safe 1D array validators with `+`-allowing `valid_repo_files`, `dj_entry_text_bytes <= 24576`, Class A/B triggers, `BEFORE`+`AFTER INSERT` `SECURITY DEFINER` verdict triggers with native `pg_catalog.sha256` opening check, `append_denied_audit_event`, `bootstrap_repository`, `record_repo_lifecycle`, `purge_tier2_incident`, 4 non-owner SQL roles with explicit `USAGE`/grants/owner & `backup_ro` RLS policies) + ephemeral `schema-seed` real-role SQL/RLS/`pg_dump` integration harness.
3. **Worker 3 (`Sources/BasaltCloud/CloudDJ/` + `Package.swift` `postgres-nio` pin):** Server-only `NeonLedgerClient` (unnamed bound TLS 1.3 wire queries, startup `schema_migrations` handshake, `SET LOCAL` with separate `reader_repo_ids`/`maintainer_repo_ids`, `dj_repo_cursors` `FOR UPDATE` change-feed allocation, per-row savepoints, separate-statement `READ COMMITTED` conflict `SELECT`), `CloudDJSyncActor` (HTTPS client sync, `%2B`-safe path query encoding, atomic `.basalt/defect-journal/` staging, `openat` parent `O_NOFOLLOW`, `sync.lock`, post-read `fstat`, capped jittered backoff, circuit breaker, `withTaskCancellationShield`) + mock-transport concurrency/TSan tests.
4. **Worker 4 (`Sources/BasaltServer/REST/CloudDJController.swift`, `MCP/MCPServer+CloudDJ.swift`, `Sources/BasaltCLI/DJCloudCommand.swift`):** REST/MCP controllers consuming `some CloudDJStore?`, server-side `CloudDJRedactionCore` on all free-text/JSON fields, `OrderedJSON` dup-key/unknown-key/bool-vs-int guards, `Origin`/auth/revocation-on-GET+POST/body-limit/rate-limit middleware wiring, `Cache-Control: no-store`, CLI `basalt dj` & `basalt skills-improve` + HTTP contract tests.

### 12.3 Verification & Acceptance Checklist (Issue A & Issue B Sign-Off Criteria)
- **Pure-CPU Unit & TSan (`swift test --parallel --sanitize=thread`, ST-0024 `--maximum-repetitions 10`):**
  - Redaction negative suite across ALL free-text/JSON fields (dynamic PEM per `DJ-23`, `hf_*`, `gh*_*`, `github_pat_*`, `sk-*`, AWS, Bearer/`Authorization`, cookies, Neon `postgresql://user:pass@`, base64/hex/URL-encoded secrets, JWT, email/IP, absolute paths, `frozen_test`/`frozen_all`/`13089`, fail-closed regex failure `DJ-26`, zero raw request body in error logs).
  - Cross-language Swift + Python golden digest test vectors mapped from `scripts/defect_journal.swift:10` `JournalEntry` (Unicode NFC, RFC 3339 UTC whole seconds, optional omitted vs `null`, UTF-8 byte-sorted `files` including `+` filenames like `Qwen4ExpModel+CaleLoading.swift`, colon length-prefixed `idempotency_key`, invariance across hosts and repo renames) + 24 KiB UTF-8 multi-byte overflow rejection.
  - Nested `OrderedJSON` duplicate-key, unknown-key, and bool-vs-int rejection, throwing encoder `500`, non-conforming float encoding, exact-before-prefix body caps, `%2B` literal `+` query encoding round-trip.
  - Local file safety: `git check-ignore` preflight, parent `openat` `O_NOFOLLOW`, symlink/FIFO/directory/hard-link refusal, inode-snapshot read cap, mid-write unterminated-line rejection, concurrent-edit post-read `fstat` detection, SHA-256 temp staging without `chmod`ing `.basalt/`, `sync.lock` contention, crash-before-cursor-commit atomic replay, `sessionEpoch` account-switch invalidation (`DJ-27`, `DJ-28`).
  - Pure circuit-breaker & capped jittered backoff tests using injected `Clock` (zero `Task.sleep`).
- **Ephemeral Neon `schema-seed` Real-Role Integration Suite (Isolated Zero-PII CI Project, PostgreSQL 17):**
  1. **Real Role Grants, Migrations, `pg_dump --enable-row-security` & 3-Stage Logical Restore (`#16914`/`#16916`/`#16944`/`#16953`/`#29`):** Execute full lifecycle under real `basalt_migrator`, `basalt_app_rw`, `basalt_app_ro`, and `basalt_backup_ro` roles (all `NOBYPASSRLS`, zero `neon_superuser`): verify `USAGE`, `skill_improvement_runs` `SELECT`/`INSERT`/`UPDATE`, `skill_eval_fixtures` zero direct `UPDATE` while verdict `SECURITY DEFINER` `FOR UPDATE` succeeds, `dj_repo_cursors` / `dj_repo_change_feed` zero direct `app_rw` writes while `AFTER INSERT` definer emits feed cleanly (and `ON CONFLICT DO NOTHING` leaves cursor untouched), `ci_bot` `dj_entries` stage allowlist rejects `'audit'`/`'spec-review'` (`42501`), `basalt_app_rw` blocked on `schema_migrations`/`dj_rules_catalog`/`repo_registry`, `basalt_app_ro` blocked on base `dj_entries`/`skill_eval_fixtures`, `audit_events` accepts `'migrator'` for `dj.catalog_sync`, `TRUNCATE`/`SET ROLE`/cross-repo composite-FK DML fail `42501`; verify `pg_dump --format=custom --schema=basalt_dj` WITHOUT `--enable-row-security` fails `rc=1` as `basalt_backup_ro`, while **`--enable-row-security --snapshot=<id>`** exits `rc=0` extracting 100% of rows matching the same-snapshot unfiltered **table-count** manifest even when a concurrent writer allocates a new identity ID during the dump (zero false backup failure on non-transactional forward sequence motion!); include a **negative restricted-policy test** proving a restrictive policy causing silent row omission fails closed on policy/manifest verification; and execute a **separate 3-stage `pg_restore`** (`pre-data` -> `data` `COPY` before RLS -> `post-data`) into a fresh isolated schema verifying policies, owners, exact table-count match, archive-matched sequence `(last_value, is_called)` with next permitted value `> MAX(id)`, and Tier-2 purge re-application before runtime access!
  2. **Commit-Order & Amendments (H1):** Out-of-order concurrent commit visibility (`T1` vs `T2` — zero missed rows!), rollback/savepoint gap safety, late `retract_duplicate`/`supersede`/`redact_tombstone` arriving after entry cursor appears cleanly on `GET /v1/dj/changes`, concurrent paginated pulls, crash-before-cursor-commit replay, and separate-statement `READ COMMITTED` `ON CONFLICT DO NOTHING` conflict re-check against server-computed `payload_sha256` (`duplicate_noop` vs `conflict_409`).
  3. **Mixed-Role Audit, Lifecycle, Transfer & OIDC Binding (`#16904`/`#16913`):** Mixed grants (`maintainer(repo A)` + `reader(repo B)` cannot read Repo B `audit_events` OR write Repo B!); unauthenticated `auth.denied` logged cleanly via `append_denied_audit_event` (`repo_id = 0`, zero free text); first repo activation via `bootstrap_repository`; ownership transfer via `record_repo_lifecycle` keeps pre-transfer records hidden (`0` rows) from new owner while `pre_transfer_access_authorized = false`; suspended repo blocks both reads & writes; archived repo allows reads and rejects writes (`423`); old `repo_slug` reassigned to new `repo_id` gets `0` rows; two workflows at identical commit SHA enforce distinct `job_workflow_ref` policies; revoked token fails closed on **BOTH `GET` (`401`) AND `POST` (`401`)** with `Cache-Control: no-store`.
  4. **PgBouncer Pooling Isolation:** Concurrent pooled transactions from Principal A and Principal B leak ZERO `SET LOCAL` state across reused connections.
  5. **Skill Ledger, Pre-Candidate Structural Sealing & Amendment Integrity (`#16906`/`#16914`/`#16957`):** Direct `INSERT` of `skill_improvement_runs` as `'approved'` fails; `open -> approved` fails; terminal runs reject ALL field edits and child inserts; `max_rounds 1..5` (default `3`, verifying 1- and 2-round runs succeed); Round 0 baseline enforces `accepted = false AND stop_reason IS NULL` while allowing preexisting `broken_paths_count > 0`; contiguous `0..max_rounds`; parent-locked concurrent `skill_run_evidence` enforces `<= 32` cap and freezes at Round 1; pre-consumed `skill_eval_fixtures` `INSERT` (`consumed_at IS NOT NULL`) fails; **negative sealing tests** prove (a) inserting candidate `round` then `reviewer_withheld_commitment` in the **same transaction** with identical `now()`/`created_at` fails `42501`, (b) a **stale-start transaction** (`BEGIN` opened earlier than candidate round commit) fails `42501` under the shared parent `FOR UPDATE` lock, and (c) caller-backdated `created_at` is overwritten by server `clock_timestamp()` and rejected when the candidate round already exists; tampered `reveal_salt_hex`/`canonical_manifest_sha256` opening fails `pg_catalog.sha256` check; approval rejects mismatched `v.reviewer_principal_id != NEW.reviewer_principal_id` or `NULL` `round.commit_sha`; `ON CONFLICT DO NOTHING` cannot consume a fixture; `hold`/`reject` requires advancing to a fresh round `r + 1 <= max_rounds` with a fresh pre-candidate withheld commitment (and closes as `stopped_budget`/`rejected` when `r == max_rounds`); `dj_entry_amendments` enforces `link_issue` `external_issue_ref`, acyclic `replacement_seq > target_entry_seq`, and single active `supersede`.
  6. **Tier-2 Purge, Path Regex, Multi-D Array & PITR Drill (`#16915`):** `valid_repo_files` accepts `Qwen4ExpModel+CaleLoading.swift`, rejects `..` traversal & 2D arrays cleanly without SQL runtime error; 24 KiB UTF-8 `octet_length` check rejects 4-byte Unicode overflow; `purge_tier2_incident` writes valid `_redacted/purged-entry` sentinel + `dj_repo_change_feed` eviction + `audit_events` and re-applies cleanly on `drill-pitr-*` restore; ephemeral `ci-*` branch deleted cleanly in `defer` + orphan GC verified.
- **Static Gates:** Debug + Release `-warnings-as-errors`, `check_no_new_comments.swift`, `check_size_limits.swift --impact`, `defect_journal.swift scan --vcs jj`, `verify_skill_integrity.py --self-test`, `scripts/security_audit.sh` (zero literal PEMs).

### 12.4 12-Round Joint Spec-Review & Fix Ledger (`agy` + `codex` + `@spec-verifier`)

| Round | Focus Axis | Reviewers | Status | Key Hardening Delta |
|---:|---|---|---|---|
| R0 | Initial EN + RU Draft | `agy` | Done | Baseline architecture, Neon SQL DDL, RLS, redaction, sync, separate GitHub OAuth boundary |
| R1 | Canonical Schema & Append-Only Semantics | `agy` + `@spec-verifier` + `codex` | Hardened (`#11`, `#16902..#16906`, `#16915`) | Composite tenant FKs everywhere; commit-ordered `dj_repo_cursors` + `dj_repo_change_feed`; Class B forced `open` `INSERT`, terminal freeze, forbid `open -> approved`; acyclic `replacement_seq > target_entry_seq`, single `supersede`, `link_issue` `external_issue_ref`; summed UTF-8 `octet_length <= 24576` & safe `CASE` 1D array checks |
| R2 | Offline Truth, Privacy & Neon Pooling/Branching | `agy` + `@spec-verifier` + `codex` | Hardened (`#11`, `#16905`, `#16915`) | Pinned `postgres-nio` in server-side `BasaltCloud` only (`some CloudDJStore?` in `BasaltServer`, zero DB creds on CLI); clarified Neon PgBouncer extended-protocol support; separate zero-PII CI Neon project (`history_retention_seconds = 0`, zero fork secrets); local state in gitignored `.basalt/defect-journal/` + server-side `SecretRedactor` on all free text/JSON; `+` allowed in Swift paths (`6,736/6,736` tracked files pass) |
| R3 | Bulk Import & Cross-Machine Deduplication | `agy` + `@spec-verifier` + `codex` | Hardened (`#11`, `#16905`) | Frozen byte-level canonical digest mapped 1:1 to `scripts/defect_journal.swift:10` (NFC, RFC 3339 UTC seconds, omitted=`null`, UTF-8 sorted `files`, colon length-prefixed `idempotency_key`, Swift+Python golden vectors); `openat` parent `O_NOFOLLOW`, inode-snapshot cap, `<=64 KiB` line cap, mid-write tail rejection, secret-free quarantine |
| R4 | Sync Idempotence & Commit-Ordered Pull Cursors | `agy` + `@spec-verifier` + `codex` | Hardened (`#11`, `#16902`, `#16908`) | Replaced allocation-order `entry_seq` pull with serialized `dj_repo_cursors FOR UPDATE` + `dj_repo_change_feed` (`GET /v1/dj/changes`, empirically reproduced by `codex #16908`); separate-statement `READ COMMITTED` `ON CONFLICT` `SELECT` against server-recomputed digest; atomic rows+cursor persistence scoped by `(repo_id, owner_id, principal_id, session_epoch)` |
| R5 | Neon Role Isolation & Fail-Closed RLS | `agy` + `@spec-verifier` + `codex` | Hardened (`#11`, `#16903`, `#16905`, `#16913..#16916`) | SQL non-owner roles with ZERO `neon_superuser` & ZERO `BYPASSRLS`; explicit `GRANT USAGE` + `skill_improvement_runs` `SELECT`/`INSERT`/`UPDATE` + `FOR SELECT TO basalt_backup_ro USING (true)` for `pg_dump` + `basalt_migrator` forced-RLS owner policies; separate `reader_repo_ids` vs `maintainer_repo_ids` closing mixed-role audit leak; `ci_bot` stage whitelist enforced on `INSERT`; `security_barrier` views revoking `app_ro` base `SELECT` |
| R6 | Separate GitHub Identity Boundary (Issue B) | `agy` + `@spec-verifier` + `codex` | Hardened (`#11`, `#16904`, `#16913`) | 6-point boundary: `PrincipalKind`, per-repo `RepoGrant(repo_id, owner_id, role)`, full GitHub Actions OIDC claim pinning (`repository_id`, `repository_owner_id`, `job_workflow_ref`, `workflow_ref`, `event_name` rejecting fork/PR, protected `ref`/env, TTL `<=300s`), revocation on **BOTH `GET` & `POST`** + `Cache-Control: no-store`, stale-JWKS fail-closed, `append_denied_audit_event(...)` definer |
| R7 | Permissions, Team Lifecycle & Repo Rename/Transfer | `agy` + `@spec-verifier` + `codex` | Hardened (`#16904`, `#16913`) | Immutable `(repo_id, owner_id)` + `bootstrap_repository(...)` & `record_repo_lifecycle(...)` definers; transfer keeps pre-transfer records `OFF` by default (`pre_transfer_access_authorized = false`); live `status IN ('active','archived')` checked on reads (suspended blocks reads+writes); `<=60s` webhook revocation on reads+writes; offboarding attribution preservation |
| R8 | Audit Trail, Retention, Erasure & PITR/Cost Ceilings | `agy` + `@spec-verifier` + `codex` | Hardened (`#16905`, `#16913`, `#16915`, `#16944`, `#16953`) | Append-only `audit_events` + typed `append_denied_audit_event` (`repo_id = 0`, zero free text); 365d hot retention + separate CI/prod Neon projects; Tier 1 logical `redact_tombstone` (`_redacted/tombstoned-entry`); Tier 2 `basalt_migrator`-only `purge_tier2_incident(...)` (`_redacted/purged-entry`, honest logical-overwrite + restore re-application); `pg_dump --enable-row-security --snapshot=<id>` + `pg_policies`/exact table-count-only manifest + archive `(last_value, is_called)` & `next > MAX(id)` check (immune to non-transactional concurrent `nextval`!) + negative restricted-policy test + separate 3-stage `pg_restore` drill; `2/4/5 GiB` ceilings |
| R9 | Skill/Eval Pinning, Withheld Sealing & Anti-Drift | `agy` + `@spec-verifier` + `codex` | Hardened (`#11`, `#16906`, `#16914`, `#16957`) | Pinned `base_commit_sha`, `dj_registry_sha256`, `verifier_sha256`, `baseline_bundle_sha256`, `max_rounds 1..5` (default `3`), Round 0 baseline `accepted = false AND stop_reason IS NULL`, parent-locked evidence freeze; `BEFORE INSERT` overwrites `created_at := clock_timestamp()`, forbids pre-consumed `consumed_at IS NOT NULL`, post-terminal inserts, and **structurally rejects `reviewer_withheld_commitment` if candidate round `(run_id, round_no)` ALREADY EXISTS under the shared parent `FOR UPDATE` lock** (immune to same-tx `now()` & stale-start tx!); native PG17 `pg_catalog.sha256` opening check; split `BEFORE`/`AFTER INSERT` `SECURITY DEFINER` verdict triggers (no `UPDATE` grant to `app_rw`); `hold`/`reject` advances to `r+1 <= max_rounds` or closes; approval binds `v.reviewer = NEW.reviewer` & concrete non-null `commit_sha` |
| R10 | Network Failure Modes, Error Budgets, Quotas & DoS | `agy` + `@spec-verifier` + `codex` | Hardened (`#16905`, `#16915`) | Capped full-jitter backoff (`min(attempt, 6)`), pure `CloudDJCircuitBreakerCore`, SLOs, frozen exact-before-prefix route/DTO/body/rate-limit table (`GET /v1/dj/changes`, `%2B`-safe `+` paths, `OrderedJSON` dup+unknown-key rejection), `BasaltEnvironmentKey`, safe 1D `valid_repo_files()` & `dj_entry_text_bytes <= 24576` |
| R11 | Expand/Contract Migrations, Rollback & CI Branch GC | `agy` + `@spec-verifier` + `codex` | Hardened (`#16905`, `#16915`, `#16916`) | Zero-downtime Expand/Contract (`CONCURRENTLY`, `NOT VALID` -> `VALIDATE`), `min_compatible_app_ver` + checksum startup fail-closed handshake, forward-only rollback playbooks (with Tier-2 purge re-application on PITR restore), isolated zero-PII CI Neon project (`schema-seed`, zero fork secrets, real-role migration tests, `<=5` branches, `<=30m` TTL) + orphan GC |
| R12 | EN/RU 1:1 Parity, Cross-Issue & Acceptance Checklists | `agy` + `@spec-verifier` + `codex` | Approved (`@spec-verifier` + `codex #16957`) | Full 1:1 EN/RU alignment verified across §1–§12, SQL DDL (`13` tables + `2` `security_barrier` views + `4` helper validators), tables, symbols, `SR-1..SR-18` traceability, Issue A vs Issue B boundary matrix (zero overlap/gap), 4-worker `jj` partition, and complete `#11` + `#29` + `#16902..#16957` real-role, concurrent-sequence, structural-sealing & logical-restore test checklist |
