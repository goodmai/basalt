# Спецификация: Облачный Defect Journal (DJ) и хранилище рекурсивного улучшения скилов на Neon Postgres

- **Статус:** Редакция R12-Approved (раунды R1–R12 проверены и согласованы по `codex #16895`, `#16902..#16906`, `#16908`, `#16913..#16916`, `#16944`, `#16953`, `#16957` и `@spec-verifier #11`/`#29`/`#44`/`#58`/`#65`)
- **Языковая пара:** Русский (`docs/specs/cloud-defect-journal-neon.ru.md`) ↔ English (`docs/specs/cloud-defect-journal-neon.en.md`)
- **Хранилище БД:** Neon Serverless PostgreSQL (`PostgreSQL 17`, раздельные pooled/direct эндпоинты; изолированный zero-PII CI-проект Neon с эфемерным ветвлением от `schema-seed`)
- **Граница аутентификации и доступа:** Авторизация через GitHub OAuth / OIDC и RBAC вынесены в **отдельное GitHub issue** — Issue B; данная спецификация использует только узкие контракты `CloudPrincipal` / `RepoGrant` / `CloudPrincipalVerifier` / `AuthSessionRevocationOracle`
- **Базовый стандарт:** Swift 6.4 (`swift-tools-version: 6.4`, строгий Swift 6 concurrency, `#300` value core / actor shell), `DJ-1..DJ-30`, `SR-1..SR-18`, `.claude/skills/skill-recursive-improve/SKILL.md`

---

## 1. Цель, не-цели и границы ответственности

### 1.1 Проблема
Сейчас Defect Journal Basalt (`.basalt/defect-journal.jsonl`, `1 179+` записей) и артефакты рекурсивного улучшения скилов (замороженные eval-фикстуры, запечатанные криптографические обязательства слепых withheld-тестов, отчёты `verify_skill_integrity.py`, независимые вердикты ревью) хранятся исключительно локально на машинах разработчиков. Это создаёт четыре системных разрыва:
1. Агенты и контрибьюторы на разных машинах (`agy`, `codex`, `claude`, CI-раннеры, внешние мейнтейнеры) не могут искать по подтверждённой истории дефектов и предотвращать рецидивы без ручной пересылки локальных файлов.
2. Раунды рекурсивного улучшения скилов не имеют единого неизменяемого журнала, связывающего каждую правку скила с DJ-доказательствами, замороженной базовой фиксацией, одноразовой запечатанной слепой проверкой и независимым вердиктом.
3. Локальный JSONL-файл не даёт строгого порядка при параллельной записи с разных хостов, ленты изменений в порядке коммита, транзакционной идемпотентности и атрибуции на уровне строк (RLS).
4. Без жёсткой клиентской + серверной границы санитизации до сохранения любая синхронизация локальных диагностик в облако несёт риск утечки абсолютных путей, секретов, токенов, сессионных cookies или приватных сырых логов.

### 1.2 Входит в рамки (Issue A — Облачный DJ и хранилище рекурсивного улучшения скилов на Neon)
1. **Append-Only облачный реестр Defect Journal** на **Neon Postgres** (`schema_migrations`, `repo_registry`, `dj_rules_catalog`, `dj_repo_cursors`, `dj_entries`, `dj_entry_amendments`, `dj_repo_change_feed`, `audit_events` и `security_barrier` представление `v_dj_entries_effective`) с пер-репозиторной лентой изменений в порядке коммита, сходящимися пересчитываемыми сервером ключами идемпотентности, неизменяемым тенантством `(repo_id, owner_id)`, составными внешними ключами и строгим запретом мутации исторических записей.
2. **Хранилище рекурсивного улучшения скилов и eval-артефактов** на **Neon Postgres** (`skill_improvement_runs`, `skill_run_evidence`, `skill_eval_fixtures`, `skill_improvement_rounds`, `skill_peer_verdicts` и `security_barrier` представление `v_skill_eval_fixtures_public`), принудительно обеспечивающее все инварианты `.claude/skills/skill-recursive-improve/SKILL.md` и `verify_skill_integrity.py` на уровне БД и Swift value-core.
3. **Offline-First движок синхронизации (Swift 6.4)**, сохраняющий `.basalt/defect-journal.jsonl` как локальный источник истины с нулевой задержкой, хранящий локальное состояние синхронизации/карантина/блокировки строго внутри уже добавленного в `.gitignore` каталога `.basalt/defect-journal/`, и отправляющий только санитизированные дельты по явному opt-in через fail-closed скраббер до выхода любого байта с хоста.
4. **Поверхности CLI, REST и MCP** (`basalt dj import|sync|query|verify-ledger`, `basalt skills-improve ...`, `POST/GET /v1/dj/...`, `POST/GET/PATCH /v1/skills/improve/...`, read-only MCP-инструменты поиска) за deny-by-default аутентификацией и инвариантами `DJ-14..DJ-30`, с **нулевой выдачей прямых кредов БД или сырого SQL клиентам/CLI**.
5. **Операционная архитектура Neon Serverless:** разделение pooled/direct подключений, zero-downtime Expand/Contract миграции, однонаправленные плейбуки отката, изолированный zero-PII CI-проект Neon с эфемерным ветвлением от `schema-seed` и сборкой «сирот», SQL-роли не-владельцы с минимальными правами без `neon_superuser` и без `BYPASSRLS`, Row-Level Security (RLS), квоты/rate-limit и DoS-лимиты на принципал и репозиторий, учения PITR и жёсткие потолки вычислений/хранилища.

### 1.3 Строго вне рамок (отдельное GitHub issue — Issue B, `#1883`)
- **Доступ и авторизация через GitHub OAuth / OIDC / Device Flow, web-callback, выпуск сессий/JWT, синхронизация ролей через вебхуки GitHub App, полная проверка клеймов GitHub Actions OIDC, обновление токенов и хранение отзывов (`basalt_auth.*`)** проектируются и реализуются в **строго отдельном GitHub issue** (`Issue B`, `#1883`: `feat(auth,neon): GitHub OAuth/OIDC access, RBAC, token minting & RLS principal binding`).
- Issue B (`#1883`) ТАКЖЕ используется как **строго опциональная** граница публикации рекордов и облачной синхронизации для **Геймификации Basalt (`#1887`) и Персонального/Мирового Зала Славы (`#1888`)** (`docs/specs/basalt-gamification.{en,ru}.md`), выпуская изолированные одноаудиторные JWT (`aud == "basalt-cloud-dj"` против `aud == "basalt-gamification"`), запуская периодический **воркер сверки доставок вебхуков GitHub App** (`GET /app/hook/deliveries` → `POST /app/hook/deliveries/{delivery_id}/attempts` в 3-дневном окне GitHub, сдвигая чекпоинт только после учета и алертируя разрывы, чтобы пре-коммитные таймауты/`503`/откаты никогда не терялись!), сохраняя долговечную строку `basalt_auth.downstream_revocation_outbox` вместе с `principal_revocations` **ДО возврата ACK в GitHub** при `github_app_authorization.revoked` и выполняя ограниченные повторы со свежим `jti`, привязанным к `(delivery_id, event, principal_id, body_sha256)` (`aud == "basalt-gamification-revocation-hook"`, `TTL <= 60s`), на `POST /api/v1/webhooks/auth-revoked` геймификации (с разрешением `principal_id = 'gh:' || sender.id`, удержанием pending и алертингом лага при простое `#1888`) для снятия публичных записей в Мировом Зале Славы без блокировки локальной геймификации или Личных рекордов.
- Issue A опирается **только** на узкие контракты верифицированного принципала и read-only проверки отзыва (§4, §12.1) и никогда не получает, не сохраняет и не логирует сырые GitHub OAuth токены, `client_secret` или refresh-токены.
- Сырые приватные промпты, веса моделей, закрытые тестовые наборы (`frozen_test*`, `frozen_all*`, `13089*`) и неотредактированная локальная телеметрия НИКОГДА не попадают в Neon.

---

## 2. Архитектура, топология таргетов и карта границ Swift 6.4 (`swift-64-architecture`, `#300`)

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Локальный хост (macOS / Linux) — НОЛЬ прямых кредов Neon БД на клиенте!    │
│  .basalt/defect-journal.jsonl                (gitignored, локальная истина)│
│  .basalt/defect-journal/sync-state.json      (gitignored, 0o600 outbox)    │
│  .basalt/defect-journal/import-quarantine.json (gitignored, 0o600 локально)│
│  .basalt/defect-journal/sync.lock            (gitignored, 0o600 lock)      │
│        │                                                                   │
│        ▼ (только явный opt-in sync, никакой скрытой фоновой выгрузки)      │
│  Sources/BasaltCore/CloudDJ/ (чистый Sendable Value Core — БЕЗ await/I/O)  │
│   ├─ CloudPrincipal + PrincipalKind + RepoGrant + CloudDJRole + Config     │
│   ├─ CloudDJRedactionCore      (расширяет SecretRedactor, fail-closed)     │
│   ├─ CloudDJEntryCore          (замороженный NFC канонический дайджест)    │
│   ├─ SkillImproveLedgerCore    (автомат раундов и стоп-критериев)          │
│   ├─ CloudDJOutboxReducer      (чистый редьюсер эпох и change_seq курсора) │
│   ├─ CloudDJCircuitBreakerCore (чистый автомат Closed/Open/Half-Open)      │
│   └─ Протоколы: CloudDJStore, CloudDJTransport, CloudPrincipalVerifier,    │
│                 AuthSessionRevocationOracle, StaticTestPrincipalVerifier   │
│        │                                                                   │
│        ▼ (узкие Sendable протоколы — БЕЗ зависимости BasaltServer->Cloud)  │
│  Sources/BasaltCloud/CloudDJ/ (тонкая Actor-оболочка — один владелец)      │
│   ├─ CloudDJSyncActor          (HTTPS REST sync, backoff, cancel shield)   │
│   └─ NeonLedgerClient          (только серверный слой; PostgresNIO TLS 1.3)│
│  Sources/BasaltServer/ (принимает `some CloudDJStore?` из BasaltCore)      │
│   ├─ REST/CloudDJController.swift (Hummingbird REST, OrderedJSON, Origin)  │
│   └─ MCP/MCPServer+CloudDJ.swift  (read-only MCP-инструменты по умолчанию) │
│  Sources/BasaltCLI/DJCloudCommand.swift (HTTPS-клиент + сборка сервера)    │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ HTTPS TLS 1.3 + короткоживущий JWT
                                    │ (выпускается отдельным Issue B)
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Доверенный серверный слой -> Neon Serverless Postgres (PostgreSQL 17)      │
│  ├─ Граница Auth (Issue B): CloudPrincipal + отзыв на GET и POST           │
│  ├─ Append-Only DJ + Commit-Ordered Change Feed + составные FK + Audit     │
│  └─ Реестр рекурсивного улучшения скилов + запечатанные коммитменты + RLS  │
└────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 Дельта `Package.swift`, топология таргетов и владение (`SR-2`, `SR-5`)
- **Топология без лишнего связывания (проверено по `Package.swift`):**
  - `BasaltCore` сохраняет **ноль новых сторонних зависимостей**. Все доменные value-типы Cloud DJ, чистые редьюсеры, расширения `SecretRedactor`, ключи `BasaltEnvironmentKey` и узкие протоколы (`CloudDJStore`, `CloudDJTransport`, `CloudPrincipalVerifier`, `AuthSessionRevocationOracle`) размещаются в `Sources/BasaltCore/CloudDJ/`.
  - `BasaltServer` зависит ТОЛЬКО от `BasaltCore` (без новой зависимости `BasaltServer -> BasaltCloud`!). `CloudDJController` и `MCPServer+CloudDJ` получают `some CloudDJStore?` (опциональный opaque-тип SE-0521) и `some CloudPrincipalVerifier?` из корня композиции сервера в `BasaltCLI` (который уже зависит и от `BasaltCloud`, и от `BasaltServer`).
  - `BasaltCloud` добавляет ровно одну закреплённую зависимость wire-протокола PostgreSQL: `postgres-nio` (`https://github.com/vapor/postgres-nio.git`, точный релиз со строгим Swift 6 concurrency, закреплённый в `Package.swift` и проверенный на совместимость с SE-0509 SBOM). Wire-протокол по TLS 1.3 (`sslmode=verify-full`) используется строго внутри доверенного серверного слоя (`NeonLedgerClient`), обеспечивая полную транзакционную семантику PostgreSQL 17 (`BEGIN`, `SET LOCAL`, `SELECT ... FOR UPDATE`, `SAVEPOINT`, отдельное чтение после `ON CONFLICT`, `COMMIT`) идентично для локального Postgres и Neon.
  - **Запрет выдачи БД-роли на ноутбуки разработчиков:** Пользовательские CLI `basalt dj` / `basalt skills-improve` общаются исключительно по HTTPS TLS 1.3 с аутентифицированным Cloud DJ REST API по короткоживущим JWT; креды `basalt_app_rw` / `basalt_app_ro` хранятся ТОЛЬКО в серверном слое.
- **Переиспользование существующих примитивов Basalt (`ponytail`, `DJ-2`):**
  - Переменные окружения ОБЯЗАНЫ регистрироваться в `BasaltEnvironmentKey` в `Sources/BasaltCore/Config/BasaltEnvironment.swift` (`isSecret == true` для всех URL БД и секретов; ноль разбросанных вызовов `ProcessInfo.processInfo.environment` по `DJ-21`).
  - Скраббинг секретов ОБЯЗАН расширять `Sources/BasaltCore/SecretRedactor.swift` (уже покрывает PEM, `hf_*`, `gh*_*`, `github_pat_*`, `sk-*`, AWS, Bearer, `Authorization`, cookies, JWT и фаллибельную компиляцию regex — ноль `try! NSRegularExpression` по `DJ-26`).
  - HTTP-защита ОБЯЗАНА переиспользовать `OrderedJSON` (`Sources/BasaltCore/OrderedJSON+Fields.swift`), `APIKeyAuthenticator`, `JSONNestingLimitMiddleware`, `RateLimitMiddleware`, `RequestGuardMiddleware` и `RetryAfterMiddleware` (`Sources/BasaltServer/REST/Middleware/`).
- **Дисциплина размеров и конкурентности (`#300`):**
  - `<= 200` строк на тело типа, `<= 150` на расширение, `<= 60` строк и CCN `<= 15` на функцию, `<= 600` строк на файл, ноль комментариев в Swift, типизированные ошибки `throws(CloudDJError)` в value-core.
  - Ноль новых concurrency-хаков: запрещены `NSLock`, `@unchecked Sendable`, `nonisolated(unsafe)`, `DispatchQueue`, `Task.detached`.
  - Каждая мутация актора после `await` повторно валидирует монотонные `sessionEpoch` и `principalID` (`DJ-6`, `DJ-28`).

---

## 3. Хранилище Neon Postgres и SQL-схема (`PostgreSQL 17`)

### 3.1 Эндпоинты подключения и инварианты протокола
1. **Pooled-эндпоинт (`-pooler` / PgBouncer Transaction Mode):**
   - Используется исключительно доверенными серверными рантайм-ролями (`basalt_app_rw`, `basalt_app_ro`).
   - **Запрещены** сессионный `SET`, временные таблицы и `LISTEN/NOTIFY`. Согласно документации Neon (`neon.com/docs/connect/connection-pooling`), пулер PgBouncer в Neon поддерживает протокольные extended prepared statements; `NeonLedgerClient` осознанно выбирает безымянные параметризованные extended-запросы без межтранзакционного кеширования ради переносимости между любыми версиями PgBouncer.
   - Каждая транзакция задаёт контекст тенанта/принципала оператором №1 через `SET LOCAL` внутри `BEGIN ... COMMIT`.
2. **Холодный старт и бюджеты таймаутов:**
   - Допуск пробуждения scale-to-zero в Neon: `connect_timeout = 5s`.
   - Транзакционные лимиты: `SET LOCAL statement_timeout = '10s'`, `SET LOCAL lock_timeout = '3s'` и ролевой `idle_in_transaction_session_timeout = '15s'`.
3. **Direct-эндпоинт (без пулера):**
   - Используется строго для `basalt_migrator` (версионированные DDL- и каталог-миграции с `lock_timeout = '5s'`, `statement_timeout = '30s'`, `CREATE INDEX CONCURRENTLY`) и `basalt_backup_ro` (проверки восстановления PITR и ежедневных логических дампов `pg_dump`).

### 3.2 Полная SQL-схема (`PostgreSQL 17`)

```sql
CREATE SCHEMA IF NOT EXISTS basalt_dj;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON SCHEMA basalt_dj FROM PUBLIC;

-- 0. Реестр целостности и совместимости миграций (глобальные метаданные; запись только migrator)
CREATE TABLE basalt_dj.schema_migrations (
    version                  INTEGER PRIMARY KEY CHECK (version >= 1),
    migration_sha256         TEXT NOT NULL CHECK (migration_sha256 ~ '^[0-9a-f]{64}$'),
    min_compatible_app_ver   INTEGER NOT NULL CHECK (min_compatible_app_ver >= 1 AND min_compatible_app_ver <= version),
    applied_at               TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Хелперы: безопасные 1D non-null валидаторы массивов (проверка array_ndims ДО array_position; H3)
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

-- Допускает литеральный '+' в именах расширений Swift (проверено 6 736/6 736 отслеживаемых файлов Basalt; H3)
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

-- 1. Реестр репозиториев с неизменяемыми ID (фиксирует repo_id + owner_id + изоляцию переноса; R7/H1)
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

-- 2. Канонический каталог правил DJ (синхронизируется строго через basalt_migrator из main@origin scripts/defect_journal.swift)
CREATE TABLE basalt_dj.dj_rules_catalog (
    rule_id          TEXT PRIMARY KEY CHECK (rule_id ~ '^DJ-[1-9][0-9]{0,3}$'),
    title            TEXT NOT NULL CHECK (char_length(title) BETWEEN 1 AND 256),
    prevention       TEXT NOT NULL CHECK (char_length(prevention) BETWEEN 1 AND 8192),
    check_stages     TEXT[] NOT NULL CHECK (basalt_dj.valid_stage_array(check_stages)),
    catalog_sha256   TEXT NOT NULL CHECK (catalog_sha256 ~ '^[0-9a-f]{64}$'),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 3. Пер-репозиторный сериализованный счётчик порядка коммита (блокируется FOR UPDATE до выделения change_seq; H1)
CREATE TABLE basalt_dj.dj_repo_cursors (
    repo_id          BIGINT PRIMARY KEY REFERENCES basalt_dj.repo_registry(repo_id),
    next_change_seq  BIGINT NOT NULL DEFAULT 0 CHECK (next_change_seq >= 0),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 4. Строго Append-Only записи Defect Journal (Класс A; суммарный UTF-8 octet_length <= 24 KiB)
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

-- 5. Строго Append-Only поправки и логические tombstone-редакции (Класс A; составные FK, ацикличность)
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

-- 6. Строго Append-Only лента изменений репо в порядке коммита (записи + поправки; H1)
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

-- Ограниченное представление записей DJ (security_barrier + проверка живого статуса/переноса + маскировка tombstone)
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

-- 7. Прогоны рекурсивного улучшения скилов (Класс B: INSERT строго open; монотонные переходы; БЕЗ DELETE)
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

-- 7b. Таблица связей доказательств со ссылочной целостностью (Класс A; составные FK; parent-lock лимит <= 32)
CREATE TABLE basalt_dj.skill_run_evidence (
    run_id           UUID NOT NULL,
    repo_id          BIGINT NOT NULL REFERENCES basalt_dj.repo_registry(repo_id),
    entry_seq        BIGINT NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, entry_seq),
    FOREIGN KEY (repo_id, run_id)    REFERENCES basalt_dj.skill_improvement_runs(repo_id, run_id),
    FOREIGN KEY (repo_id, entry_seq) REFERENCES basalt_dj.dj_entries(repo_id, entry_seq)
);

-- 7c. Замороженные фикстуры автора и запечатанные withheld-коммитменты (Класс B: INSERT consumed_at=NULL; списание через definer)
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

-- Ограниченное представление фикстур (security_barrier + проверка живого статуса/переноса)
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

-- 7d. Неизменяемая телеметрия раундов и анти-цикл реестр (Класс A; составной FK; синхронизировано с verify_skill_integrity.py)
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

-- 7e. Независимые одноразовые вердикты ревью (Класс A; проверяемое раскрытие коммитмента + конкретный commit_sha на approve)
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

-- 8. Строго Append-Only журнал аудита безопасности и мутаций (Класс A; R8/H1)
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

### 3.3 Двухклассовая неизменяемость, сериализованные блокировки и инварианты триггеров
- **Строгая гигиена `SECURITY DEFINER` и владельца под `FORCE RLS` (H2/H4/`#16916`):**
  - Каждый `SECURITY DEFINER` триггер/процедура принадлежит `basalt_migrator`, задаёт `SET search_path = pg_catalog, basalt_dj, pg_temp;` (`pg_catalog` ПЕРВЫМ!), ссылается ТОЛЬКО на полностью квалифицированные отношения `basalt_dj.*` и применяет `REVOKE ALL ON FUNCTION ... FROM PUBLIC; GRANT EXECUTE ON FUNCTION ... TO basalt_app_rw;` (только точечный `EXECUTE`).
  - Поскольку `FORCE ROW LEVEL SECURITY` распространяется и на владельцев таблиц, миграции создают явные политики владельца (`TO basalt_migrator`) на всех `FORCE RLS` таблицах, благодаря чему `SECURITY DEFINER` триггеры/процедуры и `security_barrier` представления работают чисто **без `BYPASSRLS` и без `neon_superuser`**!
- **Класс A — Строго неизменяемые Append-Only (`dj_entries`, `dj_entry_amendments`, `dj_repo_change_feed`, `skill_run_evidence`, `skill_improvement_rounds`, `skill_peer_verdicts`, `audit_events`):**
  - Триггер `BEFORE UPDATE OR DELETE` безусловно выбрасывает `insufficient_privilege` (SQLSTATE `42501`), с ОДНИМ узким аудируемым исключением на `dj_entries` `BEFORE UPDATE` ТОЛЬКО при `current_user = 'basalt_migrator'` И непустом `current_setting('app.maintenance_purge_incident', true)` внутри `basalt_dj.purge_tier2_incident(...)` (при этом `DELETE` и мутация `entry_seq, repo_id, idempotency_key, payload_sha256, rule_id, occurred_at` остаются безусловно запрещены).
  - Триггер ленты изменений в порядке коммита для `dj_entries` и `dj_entry_amendments` (H1/`#29`): `basalt_dj.bootstrap_repository(...)` создаёт `repo_registry` + `dj_repo_cursors (repo_id, 0)`. Каждая однорепозиторная транзакция проверяет `repo_registry (repo_id, owner_id, status = 'active')`, а **`AFTER INSERT` `SECURITY DEFINER` триггер** (`SET search_path = pg_catalog, basalt_dj, pg_temp`, владелец `basalt_migrator`) на `dj_entries` и `dj_entry_amendments` атомарно блокирует `basalt_dj.dj_repo_cursors WHERE repo_id = NEW.repo_id FOR UPDATE` (до `COMMIT`), увеличивает `next_change_seq` на 1 (`BEFORE UPDATE` на `dj_repo_cursors` допускает только `+1`; `BEFORE DELETE` выбрасывает `42501`) и вставляет строку `dj_repo_change_feed` в **той же транзакции**! Поскольку публикация идёт в `AFTER INSERT` внутри `SECURITY DEFINER` триггера: (a) прямой `UPDATE` на `dj_repo_cursors` и прямой `INSERT` в `dj_repo_change_feed` **ОТОЗВАНЫ** у `basalt_app_rw`, (b) ни одна закоммиченная запись/поправка не пропустит ленту изменений, и (c) дубликаты `ON CONFLICT DO NOTHING` никогда не трогают `dj_repo_cursors` и не создают фиктивных событий! Вставка в `dj_entries` дополнительно обеспечивает allowlist стадий для `ci_bot` (`stage IN ('code-review','test-methods','post-model')`) и в RLS `WITH CHECK`, и в `BEFORE INSERT`!
  - Триггер `BEFORE INSERT` на `dj_entry_amendments` проверяет: `redact_tombstone` требует `app.role = 'maintainer'`; `.contributor` может исправлять ТОЛЬКО свои записи (`target.principal_id = app.principal_id`); составные FK обеспечивают единый `repo_id` для `target_entry_seq` и `replacement_seq`, `CHECK (replacement_seq > target_entry_seq)` математически исключает циклы замен, а `uq_dj_amendments_single_supersede` блокирует конфликтующие `supersede`.
  - Триггер `BEFORE INSERT` на `skill_run_evidence` (`SECURITY DEFINER`) ПЕРВЫМ шагом блокирует родителя `SELECT status, author_principal_id FROM basalt_dj.skill_improvement_runs WHERE repo_id = NEW.repo_id AND run_id = NEW.run_id FOR UPDATE`, затем проверяет `status = 'open'`, `author_principal_id = app.principal_id`, отсутствие записей `round_no >= 1` и `count(*) < 32` на прогон.
  - Триггер `BEFORE INSERT` на `skill_improvement_rounds` (`SECURITY DEFINER`) блокирует `skill_improvement_runs FOR UPDATE`, перезаписывает `NEW.created_at := pg_catalog.clock_timestamp()`, проверяет `status = 'open'`, `author_principal_id = app.principal_id`, непрерывный `round_no` (`0`, затем `1..run.max_rounds`), совпадение `round_no = 0` с `run.baseline_bundle_sha256` при `accepted = false AND stop_reason IS NULL` (допуская baseline Раунда 0 с существующими `broken_paths_count > 0` / `static_status = 'fail'`), совпадение `total_cases` с замороженным `author_frozen.case_count`, принудительные `accepted = false` и `stop_reason = 'repeated_bundle_sha256_cycle'` при повторении `bundle_sha256`, а для `round_no >= 1` при `accepted = true` — строгое улучшение относительно лучшего принятого раунда (или Раунда 0) при `lost_passing_cases = 0`, `safety_regressions = 0`, `false_positives <= prior.false_positives` и непустом `byte_growth_reason` при `body_bytes > prior.body_bytes`.
  - **Триггер `BEFORE INSERT` на `skill_eval_fixtures` (`SECURITY DEFINER`; H2/`#16957`):** Блокирует родительский `skill_improvement_runs FOR UPDATE`, перезаписывает `NEW.created_at := pg_catalog.clock_timestamp()` (серверная метка времени; игнорирует переданный `created_at` и иммунна к устаревшему `now()`!), отклоняет вставку при `run.status NOT IN ('open','converged')` (ноль вставок после терминального статуса!), безусловно принуждает **`NEW.consumed_at IS NULL`** на КАЖДОЙ вставке (закрывая обход pre-consumed!) и **`NEW.owner_principal_id = current_setting('app.principal_id', true)`**; для `reviewer_withheld_commitment` требует `NEW.public_summary_json IS NULL`, `NEW.owner_principal_id <> run.author_principal_id`, `app.role = 'maintainer'`, `app.principal_kind = 'github_user'` И под общей родительской блокировкой `FOR UPDATE` **явно ОТКЛОНЯЕТ (`42501`), если строка кандидата в `skill_improvement_rounds` для `(NEW.repo_id, NEW.run_id, NEW.round_no)` УЖЕ СУЩЕСТВУЕТ** (структурно доказывая до-кандидатное запечатывание даже против одинакового `now()` в одной транзакции или устаревшей транзакции!); а для `author_frozen` требует `round_no = 0`, `owner_principal_id = run.author_principal_id`, `run.status = 'open'` и отсутствие записей `round_no >= 1`.
  - **Раздельные `SECURITY DEFINER` триггеры `BEFORE INSERT` + `AFTER INSERT` на `skill_peer_verdicts` (безопасны к `ON CONFLICT` и не требуют `UPDATE` на `skill_eval_fixtures`; H2/H5/`#16916`/`#16957`):**
    - **`BEFORE INSERT` (`SECURITY DEFINER`, ТОЛЬКО read-only валидация + `FOR UPDATE` блокировки — НОЛЬ мутаций!):** Перезаписывает `NEW.created_at := pg_catalog.clock_timestamp()`, проверяет `NEW.reviewer_principal_id = current_setting('app.principal_id', true)`, и поскольку в PostgreSQL 17 `SELECT ... FOR UPDATE` требует права `UPDATE` на блокируемой таблице, исполнение как `SECURITY DEFINER` (от `basalt_migrator`) позволяет заблокировать `skill_improvement_runs` (`status IN ('open','converged')`, `NEW.reviewer_principal_id <> run.author_principal_id`) И `skill_eval_fixtures` (`fixture_kind = 'reviewer_withheld_commitment'`, `fixture.run_id = NEW.run_id`, `fixture.repo_id = NEW.repo_id`, `fixture.round_no = NEW.round_no`, `fixture.owner_principal_id = NEW.reviewer_principal_id`, `fixture.consumed_at IS NULL`, `NEW.withheld_total = fixture.case_count`) **без выдачи `UPDATE` на `skill_eval_fixtures` роли `basalt_app_rw`**! Также проверяет `NEW.evaluated_bundle_sha256 = round.bundle_sha256`, `NEW.evaluated_commit_sha IS NOT DISTINCT FROM round.commit_sha` и криптографическое раскрытие штатной функцией PostgreSQL 17 `pg_catalog.sha256`:
      `encode(pg_catalog.sha256(convert_to(NEW.reveal_salt_hex || ':' || NEW.canonical_manifest_sha256, 'UTF8')), 'hex') = fixture.commitment_sha256`!
    - **`AFTER INSERT` (`SECURITY DEFINER`, `SET search_path = pg_catalog, basalt_dj, pg_temp`):** Выполняет `UPDATE basalt_dj.skill_eval_fixtures SET consumed_at = now(), public_summary_json = NEW.revealed_summary_json WHERE repo_id = NEW.repo_id AND fixture_id = NEW.withheld_fixture_id AND consumed_at IS NULL;` (выбрасывая `42501` при 0 обновлённых строк). Вынос мутации в `AFTER INSERT` гарантирует, что пропущенный `ON CONFLICT DO NOTHING` НИКОГДА не потратит withheld-фикстуру, а серверный код вдобавок запрещает `ON CONFLICT DO NOTHING` на вердиктах (`409 Conflict` на дубликат).
- **Класс B — Только монотонные переходы состояния (`skill_improvement_runs`, `skill_eval_fixtures`):**
  - `BEFORE DELETE` выбрасывает `42501`.
  - **`BEFORE INSERT` на `skill_improvement_runs`:** Безусловно принуждает `NEW.status = 'open'`, `NEW.reviewer_principal_id IS NULL`, `NEW.best_round_no IS NULL`, `NEW.closed_at IS NULL`.
  - **`BEFORE UPDATE` на `skill_improvement_runs` (`SECURITY DEFINER`):** Немедленно выбрасывает `42501`, если `OLD.status NOT IN ('open','converged')` (терминальные статусы навсегда замораживают **ВСЕ** колонки!); запрещает правку неизменяемых полей (`run_id`, `repo_id`, `skill_name`, `base_commit_sha`, `dj_registry_sha256`, `verifier_sha256`, `baseline_bundle_sha256`, `max_rounds`, `author_principal_id`, `created_at`); запрещает `open -> approved`! Разрешает только `open -> {converged, stopped_no_gain, stopped_cycle, stopped_drift, stopped_budget, rejected}` и `converged -> {approved, rejected, stopped_drift, stopped_budget}`; запрещает самоподтверждение автора (`approved`/`rejected` требуют `app.role = 'maintainer'` И `app.principal_kind = 'github_user'` И `app.principal_id <> OLD.author_principal_id` И `NEW.reviewer_principal_id = app.principal_id`); а для `converged -> approved` требует внутри заблокированной транзакции принятый раунд `(run_id, NEW.best_round_no)` с **непустым `round.commit_sha IS NOT NULL`** И зафиксированный вердикт `'approve'` с **`v.reviewer_principal_id = NEW.reviewer_principal_id`**, `v.evaluated_bundle_sha256 = round.bundle_sha256`, `v.evaluated_commit_sha = round.commit_sha`, `v.withheld_fp = 0`, `v.withheld_solved = v.withheld_total` и свежей фикстурой с проверенным раскрытием (`consumed_at IS NOT NULL`, структурно запечатанной до создания раунда-кандидата).
  - `BEFORE UPDATE` на `skill_eval_fixtures` отклоняет прямые обновления от `basalt_app_rw` и разрешает ТОЛЬКО принадлежащему `basalt_migrator` `AFTER INSERT` триггеру вердикта обновлять `consumed_at` (`NULL -> now()`) и опциональный санитизированный `public_summary_json`.
- **Узкие типизированные процедуры безопасности и жизненного цикла (`SECURITY DEFINER`, владелец `basalt_migrator`, `SET search_path = pg_catalog, basalt_dj, pg_temp`; H1/H3):**
  - `basalt_dj.append_denied_audit_event(p_action TEXT, p_http_status SMALLINT, p_error_code TEXT, p_request_sha256 TEXT)` (`GRANT EXECUTE` для `basalt_app_rw`): валидирует перечислимый `p_action IN ('auth.denied','rls.denied','quota.throttled')`, `p_http_status IN (401, 403, 423, 429)`, `p_error_code ~ '^[a-z0-9_]{1,64}$'` и вставляет `(repo_id = 0, principal_id = 'unauthenticated', role = 'none', ...)` с **нулевым свободным текстом от вызывающего**!
  - `basalt_dj.bootstrap_repository(p_repo_id BIGINT, p_owner_id BIGINT, p_slug TEXT, p_actor_principal_id TEXT)` и `basalt_dj.record_repo_lifecycle(p_repo_id BIGINT, p_new_owner_id BIGINT, p_new_slug TEXT, p_new_status TEXT, p_authorize_pre_transfer BOOLEAN)` (вызываются ТОЛЬКО доверенным серверным обработчиком онбординга/вебхуков после проверки установки GitHub App): атомарно регистрируют новые репо + инициализируют `dj_repo_cursors (repo_id, 0)`, обновляют slug, приостанавливают/архивируют либо переводят `owner_id` со `status = 'transferred'`, `transferred_at = now()`, `pre_transfer_access_authorized = false` по умолчанию!
  - `basalt_dj.purge_tier2_incident(p_repo_id BIGINT, p_entry_seq BIGINT, p_incident_id TEXT, p_approver_a TEXT, p_approver_b TEXT)` (ТОЛЬКО `basalt_migrator` — ноль `EXECUTE` для `basalt_app_rw`/`basalt_app_ro`!): логически перезаписывает затронутые текстовые колонки на `'[PURGED:<incident_id>]'` и `files` на валидный маркер `ARRAY['_redacted/purged-entry']`, добавляет `redact_tombstone` + событие `dj_repo_change_feed` + `audit_events (action = 'dj.break_glass_purge')`.
- **Повторная проверка после `ON CONFLICT DO NOTHING` в `READ COMMITTED` отдельным запросом (`dj_entries`; H1):**
  - Сервер НИКОГДА не доверяет клиентским `payload_sha256` или `idempotency_key`: санитизирует, канонизирует и пересчитывает ОБА на сервере (`422` при расхождении).
  - После возврата 0 строк от `INSERT INTO basalt_dj.dj_entries ... ON CONFLICT (repo_id, idempotency_key) DO NOTHING`, поскольку в `READ COMMITTED` один оператор не видит параллельно закоммиченную конфликтующую строку, сервер выполняет **НОВЫЙ отдельный `SELECT entry_seq, payload_sha256 FROM basalt_dj.dj_entries WHERE repo_id = $1 AND idempotency_key = $2`** и сверяет со **своим вычисленным** `payload_sha256`: совпадение -> `duplicate_noop` с существующим `entry_seq`; расхождение -> fail-closed `conflict_409`.

---

## 4. Граница авторизации, роли Neon с минимальными правами и Row-Level Security (6-пунктовый контракт к Issue B)

Сама подсистема авторизации (GitHub OAuth App / GitHub App / Device Flow / обмен OIDC / приём вебхуков / таблицы сессий и отзывов в `basalt_auth.*`) реализуется в **отдельном Issue B**. Данная спецификация фиксирует точную **6-пунктовую криптографическую и БД-границу**:

1. **Верифицированный принципал, тип и пер-репозиторные права `(repo_id, owner_id)` (`BasaltCore/CloudDJ/CloudPrincipal.swift`; H3):**
   - `principalKind: PrincipalKind` (`.githubUser` против `.githubOIDC`).
   - `principalID: String`:
     - Пользователь / peer-ревьюер: неизменяемый числовой GitHub user ID `"gh:<uint64>"` (НИКОГДА не изменяемый login и не самопровозглашённый заголовок `agent_name`!).
     - Автоматизация GitHub Actions OIDC: `"gh-oidc:<repo_id>:<owner_id>:<workflow_policy_sha256_32>"`, привязанная к каноническому кортежу `(repository_id, repository_owner_id, job_workflow_ref, job_workflow_sha, workflow_ref, workflow_sha, event_name, protected_ref_or_env)` (по `docs.github.com/en/actions/reference/security/oidc`: один `workflow_sha` разделяется несколькими workflow-файлами коммита, поэтому ОБЯЗАТЕЛЬНА привязка полных `job_workflow_ref` + `workflow_ref`, allowlist `event_name` с отказом `pull_request`/`pull_request_target`/форков и защищённого `ref` или `environment`!).
   - `githubLogin: String` (только метаданные отображения/аудита), `agentName: String?` (неавторитетный тег агента по `^[a-z][a-z0-9-]{0,31}$`).
   - `repoGrants: [RepoGrant]`, где `RepoGrant` связывает `(repoID: UInt64, ownerID: UInt64, role: CloudDJRole)` (`.reader`, `.contributor`, `.maintainer`, `.ciBot`) — исключая межрепозиторную эскалацию плоской роли (`reader(A)` + `maintainer(B)`) и мгновенно инвалидируя старые права при переносе репозитория новому `owner_id`!
   - `tokenID: UUID` (`jti`), `sessionID: UUID`, `issuedAt: Date`, `expiresAt: Date`, `sessionEpoch: UInt64`.
2. **Короткоживущий JWT и read-only стык отзыва на ЧТЕНИИ и ЗАПИСИ (ноль сырых GitHub-секретов в Issue A; H3):**
   - API DJ/скилов проверяет короткоживущие асимметричные JWT (Ed25519/ES256, пользователь `exp - iat <= 900s`, OIDC `exp - iat <= 300s`, `aud == "basalt-cloud-dj"`, закреплённый `iss`, дрейф часов `<= 30s`, кеш JWKS `max_age <= 300s` fail-closed при устаревании/недоступности) по JWKS из Issue B.
   - **И читающие (`GET`), И пишущие (`POST`/`PATCH`) маршруты** проверяют `AuthSessionRevocationOracle.isRevoked(principalID:tokenID:issuedAt:repoID:ownerID:)` (узкий read-only стык Issue B, fail-closed кеш TTL `<= 60s`; Issue A не владеет таблицами отзывов!). Все аутентифицированные ответы отдают `Cache-Control: no-store`, чтобы отозванный принципал не читал кешированные приватные сводки.
   - Issue A НИКОГДА не получает, не хранит и не логирует GitHub `client_secret`, токены `gho_*`/`ghu_*` или refresh-токены. Тесты Issue A используют `StaticTestPrincipalVerifier` и `StaticTestRevocationOracle`.
3. **Четыре SQL-роли Neon с минимальными правами (не-владельцы, НОЛЬ `neon_superuser`, НОЛЬ `BYPASSRLS`; H2/H4/`#16916`):**
   - Поскольку роли, созданные через консоль Neon, наследуют `neon_superuser` (`BYPASSRLS`), ВСЕ рантайм-роли ОБЯЗАНЫ создаваться через SQL ролью `basalt_migrator` с `NOINHERIT`, `NOSUPERUSER`, `NOCREATEDB`, `NOCREATEROLE`, **`NOBYPASSRLS`**, **БЕЗ** членства в `neon_superuser` или `basalt_migrator`, с явным **`GRANT USAGE ON SCHEMA basalt_dj TO basalt_app_rw, basalt_app_ro, basalt_backup_ro;`**, `REVOKE TRUNCATE, REFERENCES, TRIGGER ON ALL TABLES IN SCHEMA basalt_dj` и запретом переключения `SET ROLE`:
   - `basalt_migrator`: только Direct-эндпоинт; владеет схемой `basalt_dj`, представлениями и `SECURITY DEFINER` триггерами/процедурами; выполняет версионированные DDL- и каталог-миграции `dj_rules_catalog` + `purge_tier2_incident`; имеет явные политики владельца на `FORCE RLS` таблицах; никогда не используется рантаймом.
   - `basalt_app_rw`: серверная рантайм-роль записи на pooled-эндпоинте (`NOBYPASSRLS`); только явные права: `USAGE` на схему `basalt_dj`; `USAGE, SELECT` на identity-последовательности `basalt_dj`; `SELECT` на `schema_migrations`, `dj_rules_catalog`, `repo_registry`, `dj_repo_change_feed`, `v_dj_entries_effective`, `v_skill_eval_fixtures_public`; `SELECT, INSERT` на `dj_entries`, `dj_entry_amendments`, `skill_run_evidence`, `skill_eval_fixtures`, `skill_improvement_rounds`, `skill_peer_verdicts`, `audit_events`; **`SELECT, INSERT, UPDATE (status, best_round_no, reviewer_principal_id, closed_at)`** на `skill_improvement_runs`; точечный `EXECUTE` на `append_denied_audit_event`, `bootstrap_repository`, `record_repo_lifecycle`; **НОЛЬ записи** в `schema_migrations`, `dj_rules_catalog`, `repo_registry`, `dj_repo_cursors` и `dj_repo_change_feed` (счётчик и лента обновляются строго `AFTER INSERT` `SECURITY DEFINER` триггерами!); **НОЛЬ `DELETE`** везде; **НОЛЬ `UPDATE`** на `skill_eval_fixtures`; **НОЛЬ `TRUNCATE`/`REFERENCES`**; никогда не передаётся в CLI!
   - `basalt_app_ro`: серверная read-only роль на pooled-эндпоинте (`NOBYPASSRLS`); `USAGE` на схему `basalt_dj`; `SELECT` ТОЛЬКО на `schema_migrations`, `dj_rules_catalog`, `repo_registry`, `v_dj_entries_effective`, `dj_entry_amendments`, `dj_repo_change_feed`, `skill_improvement_runs`, `skill_run_evidence`, `v_skill_eval_fixtures_public`, `skill_improvement_rounds`, `skill_peer_verdicts` и `audit_events` (под контролем `maintainer_repo_ids` + `target_repo_id`). Прямой `SELECT` на базовые `dj_entries` и `skill_eval_fixtures` **ОТОЗВАН** у `basalt_app_ro`!
   - `basalt_backup_ro`: только Direct-эндпоинт (`NOBYPASSRLS`, не-владелец, ноль `neon_superuser`!); `USAGE` на схему `basalt_dj`, `SELECT` на все 13 базовых таблиц `basalt_dj.*` И все последовательности `basalt_dj`, точечный `EXECUTE` на `basalt_dj.backup_table_counts_manifest()` (`SECURITY DEFINER`, `SET search_path = pg_catalog, basalt_dj, pg_temp`, владелец `basalt_migrator`) и явная разрешающая политика `CREATE POLICY backup_ro_select ON basalt_dj.<table> FOR SELECT TO basalt_backup_ro USING (true);` (с НУЛЁМ `RESTRICTIVE` политик на `basalt_backup_ro`) на каждой `FORCE RLS` таблице. Поскольку `pg_dump` в PostgreSQL 17 по умолчанию ставит `row_security = off` и падает с `rc=1` на `FORCE RLS` таблицах для `NOBYPASSRLS` не-владельцев, логические дампы ОБЯЗАНЫ передавать **`--enable-row-security`** вместе со скоординированным `REPEATABLE READ` `pg_export_snapshot()` (`--snapshot=<id>`), аудитом `pg_policies` и сверкой `backup_table_counts_manifest()` из того же снапшота (§7.4)!
4. **Транзакционная fail-closed привязка RLS (раздельные списки Reader и Maintainer; безопасно для PgBouncer; H1):**
   Каждая рантайм-транзакция выполняет оператором №1 внутри `BEGIN ... COMMIT`:
   ```sql
   SELECT set_config('app.principal_id', $1, true),
          set_config('app.principal_kind', $2, true),
          set_config('app.target_repo_id', $3, true),
          set_config('app.target_owner_id', $4, true),
          set_config('app.role', $5, true),
          set_config('app.reader_repo_ids', $6, true),
          set_config('app.maintainer_repo_ids', $7, true);
   ```
   - Для **каждой пишущей транзакции** И **каждого привилегированного чтения (`GET /v1/dj/audit`)** `app.target_repo_id` и `app.target_owner_id` фиксируются на ОДНОМ проверенном гранте `(repo_id, owner_id)`, `app.role` задаётся строго как `principal.grant(for: targetRepoID, ownerID: targetOwnerID)?.role`, а запрос проверяет живой `repo_registry.owner_id = app.target_owner_id` И живой `status` (`'active'` на запись; `'active'`/`'archived'` на чтение)!
   - Для **читающих транзакций** `app.reader_repo_ids` содержит `repo_id` через запятую с не-отозванными грантами, совпадающими с живым `repo_registry.owner_id` при `role >= .reader`, тогда как **`app.maintainer_repo_ids`** содержит ТОЛЬКО `repo_id` с `role == .maintainer` (исключая доступ `maintainer(A)` + `reader(B)` к `audit_events` Репо B!).
   - Fail-closed предикат в каждой тенантной политике RLS:
     `NULLIF(current_setting('app.principal_id', true), '') IS NOT NULL` И `repo_id > 0` И (`repo_id = ANY(string_to_array(COALESCE(NULLIF(current_setting('app.reader_repo_ids', true), ''), '-1'), ',')::bigint[])` для обычного `SELECT` плюс живой `repo_registry.status IN ('active','archived')` и отсечка переноса; `repo_id = COALESCE(NULLIF(current_setting('app.target_repo_id', true), '')::bigint, -1)` для записи и `SELECT` по `audit_events`).
5. **Потабличная матрица RLS и владения (все 13 таблиц + 2 `security_barrier` представления):**

| Объект | `FORCE RLS` | Политика `SELECT` / доступ | Политика `INSERT` | Политика `UPDATE` | `DELETE` / `TRUNCATE` |
|---|---|---|---|---|---|
| `schema_migrations` | Нет (глоб.) | `GRANT SELECT` (`ro`/`rw`/`backup`) | Только `basalt_migrator` | Только `basalt_migrator` | Запрещено |
| `dj_rules_catalog` | Нет (глоб.) | `GRANT SELECT` (`ro`/`rw`/`backup`) | Только `basalt_migrator` (подпис. миграция) | Только `basalt_migrator` | Запрещено |
| `repo_registry` | Да (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` | Только definer `bootstrap_repository(...)` | Только definer `record_repo_lifecycle(...)` | `42501` / Отозвано |
| `dj_repo_cursors` | Да (+`migrator`/`backup_ro`) | Только `basalt_migrator`/`backup_ro` (прямой доступ `app_rw` отозван) | Только definer `bootstrap_repository(...)` | Только `AFTER INSERT` `SECURITY DEFINER` триггер ленты (`+1`, `FOR UPDATE` до `COMMIT`) | `42501` / Отозвано |
| `dj_entries` | Да (+`migrator`/`backup_ro`) | Базовый `SELECT` для `app_ro` **ОТОЗВАН** (чтение через `v_dj_entries_effective`); `app_rw` `repo_id = target_repo_id` | `repo_id = target_repo_id` и `principal_id = app.principal_id` и (`role IN ('contributor','maintainer')` ИЛИ (`role = 'ci_bot'` и `stage IN ('code-review','test-methods','post-model')`)) | `42501` (Класс A; только узкое исключение `purge_tier2_incident` для `migrator`) | `42501` / Отозвано |
| `dj_entry_amendments` | Да (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` и живой `status IN ('active','archived')` | `repo_id = target_repo_id` и `principal_id = app.principal_id` и (`maintainer` ИЛИ свои записи `contributor` без tombstone) | `42501` (Класс A) | `42501` / Отозвано |
| `dj_repo_change_feed` | Да (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` и живой `status IN ('active','archived')` | Только `AFTER INSERT` `SECURITY DEFINER` триггер (прямой `INSERT` `app_rw` отозван) | `42501` (Класс A) | `42501` / Отозвано |
| `skill_improvement_runs` | Да (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` и живой `status IN ('active','archived')` | `app.role IN ('contributor','maintainer')` (`github_user`) и `repo_id = target_repo_id` и `author_principal_id = app.principal_id` и `status = 'open'` | `repo_id = target_repo_id` и (автор `open -> converged|stopped_*` ИЛИ не-автор `maintainer` `github_user` терминальный переход + триггер) | `42501` / Отозвано |
| `skill_run_evidence` | Да (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` и живой `status IN ('active','archived')` | `repo_id = target_repo_id` и родительский `run.author = app.principal_id` и `run.status = 'open'` и до Раунда 1 (`FOR UPDATE` родителя) | `42501` (Класс A) | `42501` / Отозвано |
| `skill_eval_fixtures` | Да (+`migrator`/`backup_ro`) | Базовый `SELECT` для `app_ro` **ОТОЗВАН** (чтение через `v_skill_eval_fixtures_public`); сводка withheld = SQL-`NULL` до потребления | `repo_id = target_repo_id` и `owner_principal_id = app.principal_id` и `consumed_at IS NULL` и (`author_frozen` автором r=0 ИЛИ `reviewer_withheld_commitment` не-автором `maintainer` `github_user` r=1..5) | Прямой `UPDATE` **ОТОЗВАН** у `app_rw`; блокировка + списание ТОЛЬКО через `SECURITY DEFINER` триггеры от `migrator` | `42501` / Отозвано |
| `skill_improvement_rounds` | Да (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` и живой `status IN ('active','archived')` | `app.role IN ('contributor','maintainer')` и `repo_id = target_repo_id` и родительский `run.author = app.principal_id` и `run.status = 'open'` и `round_no <= max_rounds` | `42501` (Класс A) | `42501` / Отозвано |
| `skill_peer_verdicts` | Да (+`migrator`/`backup_ro`) | `repo_id IN reader_repo_ids` и живой `status IN ('active','archived')` | `app.role = 'maintainer'` и `app.principal_kind = 'github_user'` и `repo_id = target_repo_id` и `reviewer_principal_id = app.principal_id` и `reviewer <> run.author` и `round_no >= 1` | `42501` (Класс A) | `42501` / Отозвано |
| `audit_events` | Да (+`migrator`/`backup_ro`) | `repo_id > 0` и `repo_id = target_repo_id` и `repo_id IN maintainer_repo_ids` и живой `status IN ('active','archived')` (`repo_id = 0` только `backup_ro`/ops) | Аутентифицированная транзакция `basalt_app_rw` (`repo_id = target_repo_id > 0`); неаутентифицированные/отказы `repo_id = 0` ТОЛЬКО через definer `append_denied_audit_event(...)` | `42501` (Класс A) | `42501` / Отозвано |

6. **Fail-Closed значения по умолчанию и сброс при смене сессии (`DJ-14`, `DJ-26`, `DJ-28`):**
   - Отсутствующий, просроченный, отозванный, с неверными `aud`/`iss`, устаревшим JWKS или неверифицированный JWT -> HTTP `401` / `.unauthenticated` на **И `GET`, И `POST`/`PATCH`** + `append_denied_audit_event('auth.denied', 401, ...)`.
   - Пустой `repoGrants`, расхождение `owner_id` после переноса, приостановленный репо или неразрешённый `target_repo_id` -> `0` строк на чтение, HTTP `403`/`423` на запись + `append_denied_audit_event('rls.denied', ...)`.
   - Смена аккаунта GitHub или рост `sessionEpoch` отменяет активные задачи синхронизации, отбрасывает запоздавшие ответы, очищает кешированные сводки и сбрасывает локальные курсоры (`DJ-28`).

---

## 5. Приватность, редактирование секретов, массовый импорт и Offline-First синхронизация

### 5.1 Обязательный шлюз санитизации на клиенте и сервере и замороженный канонический дайджест (`CloudDJRedactionCore`; H3/H4)
Перед постановкой любой локальной записи `.basalt/defect-journal.jsonl` в очередь **И повторно на сервере для КАЖДОГО свободного текстового и JSON-поля во ВСЕХ пишущих эндпоинтах** (`dj_entries`, `dj_entry_amendments.reason`, `skill_improvement_rounds.byte_growth_reason`, `skill_eval_fixtures.public_summary_json`, `skill_peer_verdicts.revealed_summary_json` и `findings_json`, а также параметры запросов; НОЛЬ сырых тел запросов и неотредактированных ошибок в логах!):
1. **Только явный opt-in:** По умолчанию `cloudSyncEnabled = false` (`DJ-28`). Локальный `scripts/defect_journal.swift record` не делает сетевых вызовов; выгрузка идёт ТОЛЬКО по явной команде `basalt dj sync --push` или `basalt dj import --push`.
2. **Детерминированная нормализация путей (включая литеральный `+` в расширениях Swift; H3):** Отклонение или очистка абсолютных домашних/дисковых путей (`/Users/...`, `/home/...`, `C:\...`); допускаются только 1D non-null относительные POSIX-пути `^[A-Za-z0-9._+-]+(/[A-Za-z0-9._+-]+)*$` (проверено на всех `6 736` отслеживаемых файлах Basalt, включая `Qwen4ExpModel+CaleLoading.swift`, `0` ложных отказов!) без сегментов `.`/`..`, без NUL/управляющих байт, каждый `<= 256` байт, `1..64` файлов, сумма `<= 8 192` байт и суммарный UTF-8 объём строки `dj_entries` `<= 24 576` байт (`octet_length`). HTTP-клиенты ОБЯЗАНЫ кодировать литеральный `+` как `%2B` в параметрах запроса (`GET /v1/dj/entries?file=...`).
3. **Fail-Closed скраббер секретов и приватных данных (`DJ-14`, `DJ-26`):**
   - Расширяет `Sources/BasaltCore/SecretRedactor.swift` (фаллибельный `[Pattern]?`, ноль `try! NSRegularExpression`), покрывая PEM-ключи, `hf_*`, `gh[pousr]_*`, `github_pat_*`, `sk-*`, AWS, Bearer/`Authorization`, сессионные cookies (`set-cookie`, `next-auth`, `auth_session`), JWT, учётные данные Neon/Postgres URI (`postgres(ql)?://[^@\s]+@`), base64/hex/URL-кодированные секреты, эвристики email/IPv4/IPv6 PII и маркеры закрытых банков (`frozen_test`, `frozen_all`, `13089`).
   - Любое совпадение отклоняет запись на клиенте и сервере (`422`); при сбое компиляции regex (`patterns == nil`) — строго **fail-closed** и отказ (`DJ-26`).
4. **Замороженный побайтовый канонический дайджест и сходящаяся межхостовая дедупликация (1:1 по `JournalEntry` в `scripts/defect_journal.swift:10`):**
   - **Точная 12-полевая схема (отклонять неизвестные JSON-ключи в строгих DTO):** `commit`, `files`, `fix`, `jjChangeId`, `prevention`, `problem`, `rootCause`, `ruleId`, `severity`, `stage`, `timestamp`, `title`.
   - **Нормализация Unicode:** Все текстовые поля и пути приводятся к Unicode **NFC** до хеширования.
   - **Точность метки времени:** Нормализация к **RFC 3339 UTC в целых секундах** (`YYYY-MM-DDTHH:MM:SSZ`, как в `ISO8601DateFormatter` в `scripts/defect_journal.swift`; невалидные даты отклоняются).
   - **Отсутствие опционального поля vs `null`:** Отсутствующие `commit` / `jjChangeId` и явный JSON `null` сериализуются ОДИНАКОВО как JSON `null` (пустая строка `""` отклоняется как ошибка схемы).
   - **Канонический порядок `files`:** Дедупликация, NFC-нормализация и сортировка в **лексикографическом порядке байт UTF-8** (никогда locale-зависимо).
   - **Канонический JSON и разделение доменов с префиксом длины:** Компактный UTF-8 JSON с отсортированными UTF-8 ключами (`separators=(",",":")`, неэкранированный UTF-8 NFC текст, без завершающего переноса строки):
     - `payload_sha256 = sha256(canonical_json_utf8_bytes)`
     - `idempotency_key = sha256("basalt-dj-v1:" || decimal_len(String(repo_id)) || ":" || String(repo_id) || ":" || payload_sha256)` (двоеточие + префикс длины в UTF-8, полностью совместимо с `TEXT` в PostgreSQL!)
   - Пересчитывается идентично на клиенте и сервере (`422` при расхождении клиентского хеша), закрепляется коммиченными общими тестовыми векторами Swift + Python!

### 5.2 Массовый импорт локального JSONL и локальный карантин (`basalt dj import`; H4)
- Проверяет, что `.basalt/defect-journal/` игнорируется через `git check-ignore` (fail-closed при риске утечки в git) до создания любого локального состояния.
- Открывает каждый родительский компонент пути от проверенного корня репо с `O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC` (обход через `openat`), открывает `.basalt/defect-journal.jsonl` с `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `fstat` (`S_IFREG`) (`DJ-16`, `DJ-27`), фиксирует `(st_dev, st_ino, st_size, st_mtimespec)`, ограничивает чтение строго размером снапшота inode, ограничивает строку `<= 64 KiB`, отклоняет незавершённый хвост строки без `\n` при параллельной дозаписи и перепроверяет `fstat` после финального чтения, никогда не изменяя `.basalt/defect-journal.jsonl`.
- `--dry-run` возвращает `{total_lines, valid_ready, duplicate_local, quarantined_redaction, quarantined_schema}`.
- Отклонённые строки записываются **только локально** в gitignored `.basalt/defect-journal/import-quarantine.json` (`0o600`) в формате `{line_no, line_sha256, reason_code}` (НОЛЬ вывода сырых секретов!) и НИКОГДА не покидают хост.

### 5.3 Поэлементный outbox, межпроцессная блокировка и Pull-курсоры в порядке коммита (`DJ-6`, `DJ-27`, `DJ-28`; H1)
- Всё локальное состояние размещается строго внутри уже добавленного в `.gitignore` каталога `.basalt/defect-journal/`:
  - `.basalt/defect-journal/sync.lock` (`O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `flock(LOCK_EX | LOCK_NB)`, `0o600` — неблокирующий лок одного писателя без блокировки потоков Swift Concurrency),
  - `.basalt/defect-journal/sync-state.json` (с областью `(repo_id, owner_id, principal_id, session_epoch)`, хранящий поэлементный автомат `pending -> inflight(batch_id, attempt) -> acked(entry_seq, change_seq) | quarantined(reason_code) | conflict_409` и `last_pulled_change_seq`).
- Атомарная публикация (`DJ-27`): запись во временный файл с SHA-256 именем рядом с целью (`.basalt/defect-journal/sync-state.<sha256>.tmp`, `O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC`, `0o600`), `fsync(fd)`, атомарный `renameat` и `fsync(dirFD)` БЕЗ вызова `chmod` на существующих каталогах `.basalt/` или `.basalt/defect-journal/`.
- `POST /v1/dj/entries` выполняет однорепозиторную транзакцию с удержанием блокировки `dj_repo_cursors` до `COMMIT`, построчными `SAVEPOINT` (батч `<= 64`) и отдельным `SELECT` для проверки конфликта в `READ COMMITTED`, возвращая `[{index, idempotency_key, outcome: "inserted" | "duplicate_noop" | "conflict_409" | "rejected_422", entry_seq?, change_seq?, error_code?}]`.
- **Pull-синхронизация в порядке коммита (`basalt dj sync --pull`):** Листает `GET /v1/dj/changes` строго по `(repo_id, change_seq > last_pulled_change_seq) ORDER BY change_seq ASC LIMIT N`, получая И новые записи (через `v_dj_entries_effective`), И запоздавшие поправки (`supersede`, `retract_duplicate`, `redact_tombstone`, `link_issue`)! Клиент атомарно сохраняет на диск И полученные изменения, И обновлённый `last_pulled_change_seq` ДО подтверждения/сдвига курсора.
- Завершение оборачивает сохранение outbox, снятие лока и закрытие соединений в `withTaskCancellationShield` (`DJ-6`).

---

## 6. Права доступа, жизненный цикл команд и переименование/перенос репозитория (Раунд R7)

### 6.1 Матрица действий RBAC
| Действие | `.reader` | `.contributor` | `.maintainer` | `.ciBot` (`gh-oidc`) |
|---|---|---|---|---|
| Чтение `v_dj_entries_effective`, `dj_repo_change_feed`, `dj_rules_catalog`, `skill_*` | Да | Да | Да | Да (один `repo_id`) |
| Вставка `dj_entries` (`principal_id == self`) | Нет | Да | Да | Да (`code-review`, `test-methods`, `post-model` закреплено в SQL!) |
| Вставка `dj_entry_amendments` (`link_issue`, `retract_duplicate`, `supersede`) | Нет | Только свои записи | Любые записи в репо | Нет |
| Вставка `dj_entry_amendments` (`redact_tombstone`) | Нет | Нет | Да | Нет |
| Обновление `dj_rules_catalog` | Нет | Нет | Нет (только миграция `basalt_migrator`) | Нет (только миграция `basalt_migrator`) |
| Открытие `skill_improvement_runs`, привязка доказательств, `author_frozen` и раунды | Нет | Да (как автор `github_user`) | Да (как автор `github_user`) | **Явно запрещено** |
| Коммит `reviewer_withheld_commitment`, запись `skill_peer_verdicts`, `approve`/`reject` прогона | Нет | Нет | Да (`github_user`, `reviewer != author`) | **Явно запрещено** |
| Чтение `audit_events` целевого репо (`target_repo_id IN maintainer_repo_ids`) | Нет | Нет | Да (строго пер-репозиторно!) | Нет |
| Первичная активация / перенос / переименование / архив / приостановка `repo_registry` | Нет | Нет | Доверенный серверный definer (`bootstrap_repository` / `record_repo_lifecycle`) | Нет |

### 6.2 Отзыв прав участника/организации, понижение роли и оффбординг
1. **Ограниченное окно распространения отзыва на ЧТЕНИИ и ЗАПИСИ (`<= 60с` быстрый контур, `<= 15м` жёсткий потолок; H3):**
   - Issue B принимает вебхуки GitHub App (`member`, `membership`, `organization`, `team`, `repository`, `installation_repositories`) и немедленно публикует метку отзыва `(principal_id, repo_id?, owner_id?, revoked_before)` в `AuthSessionRevocationOracle`.
   - **И читающие (`GET`), И пишущие (`POST`/`PATCH`) маршруты** в Issue A проверяют `AuthSessionRevocationOracle` с fail-closed кешем TTL `<= 60с` (при недоступности оракула — fail-closed HTTP `503 Service Unavailable`, никогда fail-open!) и выставляют `Cache-Control: no-store`, чтобы отозванный принципал терял доступ на чтение, запись и кешированные приватные сводки в пределах `<= 60с`.
2. **Оффбординг и сохранность исторической атрибуции:**
   - Удалённые контрибьюторы/мейнтейнеры теряют будущий доступ (`401`/`403`), тогда как их прошлые `dj_entries`, `dj_entry_amendments` и `skill_peer_verdicts` остаются **неизменяемыми и целыми** (привязаны только к числовому `gh:<uint64>` без персонального PII).
   - Незакрытые прогоны (`open` или `converged`) ушедшего автора могут быть закрыты (`stopped_budget` или `rejected`) действующим `.maintainer` без удаления прошлых раундов.
3. **Активация, переименование, перенос и архивация репозитория (неизменяемость `(repo_id, owner_id)`; H1):**
   - **Первичная активация:** Доверенный серверный онбординг вызывает `basalt_dj.bootstrap_repository(repo_id, owner_id, slug, actor)` после проверки установки GitHub App, атомарно создавая `repo_registry` + `dj_repo_cursors (repo_id, 0)` + `audit_events ('repo.bootstrapped')`.
   - **Переименование (`owner/old -> owner/new`):** Неизменяемая пара `(repo_id, owner_id)` сохраняется; `record_repo_lifecycle` обновляет `current_slug` и добавляет старый slug в `previous_slugs`; `idempotency_key` и RLS не требуют миграции, а будущая регистрация `owner/old` получит новый `repo_id` (нулевой риск repo-jacking!).
   - **Перенос (смена `owner_id`):** `record_repo_lifecycle` выставляет `status = 'transferred'`, `transferred_at = now()`, `pre_transfer_access_authorized = false` — мгновенно блокируя гранты старого владельца (`423`/`403`) И оставляя **доступ нового владельца к приватным записям до переноса явно ВЫКЛЮЧЕННЫМ по умолчанию** до авторизованного двухстороннего одобрения!
   - **Приостановка:** `status = 'suspended'` блокирует fail-closed **И чтение (`0` строк / `423`), И запись (`423`)**!
   - **Архивация:** `status = 'archived'` разрешает чтение (`SELECT` для `.reader+` с совпадающим `owner_id`) и отклоняет все записи (`423 Locked`).

---

## 7. Аудит, ретеншн, коллизия стирания/append-only, PITR-учения и потолки стоимости (Раунд R8)

1. **Append-Only аудит безопасности и мутаций (`basalt_dj.audit_events`):**
   - Фиксирует каждую запись, поправку, tombstone, синхронизацию каталога, переход жизненного цикла скила, отказ auth/RLS (через `append_denied_audit_event`), срабатывание квот и смену жизненного цикла репо: `(audit_seq, repo_id, occurred_at, principal_id, role, token_jti, action, target_table, target_id, outcome, http_status, request_sha256, error_code)`.
   - Содержит **НОЛЬ PII, НОЛЬ сырых тел запросов и НОЛЬ секретов**. Защищён триггером Класса A `BEFORE UPDATE OR DELETE` (`42501`).
2. **Окна хранения (Retention — проектная дисциплина Neon PITR; H4):**
   - `dj_entries`, `dj_entry_amendments`, `dj_repo_change_feed`, `skill_*`: бессрочное горячее хранение пока `repo_registry.status = 'active'` (~2–4 КиБ/запись; 100k записей < 400 МиБ). Репозитории в архиве `> 365 дней` могут выгружаться в шифрованные холодные снапшоты.
   - `audit_events`: **365 дней горячего хранения** в Neon (помесячное партиционирование по `occurred_at` при росте `> 1M` строк; устаревшие партиции отсоединяются/архивируются отдельной задачей `basalt_migrator` только после холодного архива, никогда построчный `DELETE` в активных данных).
   - Поскольку `history_retention_seconds` в Neon является **настройкой уровня проекта**, Production (`history_retention_seconds = 604800`, 7-дневный PITR) и CI (`history_retention_seconds = 0`, zero-PII `schema-seed`) ОБЯЗАНЫ жить в **двух отдельных проектах Neon** с раздельными кредами и API-ключами!
3. **Коллизия GDPR / права на стирание и случайной утечки секретов vs Append-Only (H3):**
   - **Основная защита (Zero-PII по конструкции):** Имена, email, IP, локальные пути и сырые промпты не попадают в `dj_entries` и `audit_events`; атрибуция ведётся по непрозрачному числовому `gh:<uint64>`.
   - **Уровень 1 — Логическая tombstone-редакция (штатный путь):** Мейнтейнер добавляет `dj_entry_amendments (amendment_kind = 'redact_tombstone')` (создавая событие в `dj_repo_change_feed`, чтобы pull-клиенты сразу очистили локальные кеши!). `v_dj_entries_effective` мгновенно маскирует текстовые колонки в `'[REDACTED_BY_TOMBSTONE]'` и `files` в `ARRAY['_redacted/tombstoned-entry']` (а прямой `SELECT` по базовой таблице у `basalt_app_ro` отозван!).
   - **Уровень 2 — Аварийная логическая перезапись Break-Glass (только юридическое стирание / утечка реального секрета):** Процедура двух мейнтейнеров вызывает доступную только `basalt_migrator` процедуру `basalt_dj.purge_tier2_incident(repo_id, entry_seq, incident_id, approver_a, approver_b)` на direct-эндпоинте: логически перезаписывает затронутые текстовые колонки на `'[PURGED:<incident_id>]'` и `files` на валидный маркер `ARRAY['_redacted/purged-entry']` (проходит `valid_repo_files`!), сохраняет `(entry_seq, repo_id, idempotency_key, payload_sha256, rule_id, occurred_at)`, добавляет `redact_tombstone` + событие вытеснения в `dj_repo_change_feed` + `audit_events ('dj.break_glass_purge')` и требует немедленной ротации секрета.
   - **Честное раскрытие семантики носителя и повторного применения при восстановлении:** SQL `UPDATE` является **логической перезаписью**, а НЕ мгновенным криптографическим уничтожением на физическом носителе — старые MVCC-версии очищаются `VACUUM`, Neon PITR WAL истекает за 7 дней, а любая восстановленная ветка PITR, read-реплика или восстановление из `pg_dump` ОБЯЗАНЫ повторно применить сохранённый реестр инцидентов purge ДО открытия трафика!
4. **Учения Neon PITR, манифест логического `pg_dump` и отдельное 3-этапное учение логического восстановления (`#16916`/`#16944`):**
   - **PITR и ежедневный логический дамп:** Боевой проект держит `history_retention_seconds = 604800` (`7 дней` PITR; `RPO <= 1с`, `RTO <= 15 мин`) + ежедневные шифрованные логические бэкапы ролью `basalt_backup_ro` командой **`pg_dump --format=custom --schema=basalt_dj --enable-row-security --snapshot=<exported_snap_id>`** (`RPO <= 24ч`). Поскольку `pg_dump` в PostgreSQL 17 по умолчанию использует `row_security = off` (падая с `rc=1` даже при `USING (true)` для `NOBYPASSRLS` не-владельца), флаг `--enable-row-security` обязателен — А чтобы исключить тихий пропуск строк при регрессии политик, каждая задача бэкапа ОБЯЗАНА в **том же `REPEATABLE READ` снапшоте**:
     1. Проверить `pg_policies` / `pg_class`, убедившись, что каждая `FORCE RLS` таблица `basalt_dj` имеет разрешающую политику `FOR SELECT TO basalt_backup_ro` с `qual = 'true'` и **НОЛЬ** `RESTRICTIVE` политик для `basalt_backup_ro`;
     2. Вызвать `basalt_dj.backup_table_counts_manifest()` (`SECURITY DEFINER`, владелец `basalt_migrator`) в той же транзакции `REPEATABLE READ` `pg_export_snapshot()` для снятия нефильтрованного **потабличного манифеста количества строк** и проверить `100%` **точное совпадение количества строк** с извлечённым дампом (fail-closed при любом расхождении!). Поскольку последовательности PostgreSQL не транзакционны и НЕ подчиняются MVCC-снапшотам (`postgresql.org/docs/17/functions-sequence.html`), **НЕ** требовать равенства живых счётчиков со снапшотом (что ложно ломало бы бэкапы под нагрузкой при безвредном продвижении `nextval`); вместо этого фиксировать `(last_value, is_called)` каждой последовательности из **самого архива дампа** (операторов `setval`) для сверки при восстановлении.
   - **Автоматические ежемесячные учения PITR-ветки:** Создаёт эфемерную ветку `drill-pitr-<yyyymmdd>` на момент `now() - interval '24 hours'`, запускает `basalt dj verify-ledger` от `basalt_backup_ro` (проверка контрольных сумм `schema_migrations`, полноты чтения всех 13 таблиц при `FORCE RLS`, выборочный пересчёт `payload_sha256`, целостность FK и политик RLS и проверка повторного применения Tier-2 purge), публикует метрику pass/fail и удаляет ветку в `defer` (`TTL <= 30 мин`).
   - **Отдельное ежемесячное 3-этапное учение логического восстановления (отдельно от PITR):** Восстанавливает ежедневный custom-архив через `pg_restore` от `basalt_migrator` в **свежую изолированную БД/схему** (эфемерная scratch-ветка) в строгом 3-секционном порядке: (1) `--section=pre-data` (схема, функции, таблицы, последовательности **до** включения RLS/триггеров), (2) `--section=data` (`COPY` загружает все строки до активации RLS/FK/триггеров), (3) `--section=post-data` (индексы, составные FK, триггеры, `ENABLE/FORCE ROW LEVEL SECURITY`, политики, права ролей). До открытия рантайм-доступа проверяются (без мутации продакшна): точные политики RLS и владение `basalt_migrator` на всех 13 таблицах + 2 `security_barrier` представлениях, 100% совпадение количества строк с манифестом, совпадение `(last_value, is_called)` каждой восстановленной последовательности с **архивом** И следующее допустимое значение (`last_value + 1` при `is_called`, иначе `last_value`) строго `> COALESCE(MAX(id), 0)` восстановленной таблицы, а также повторное применение сохранённых Tier-2 `purge_tier2_incident`!
5. **Жёсткие потолки вычислений, хранилища и стоимости Neon + алертинг:**
   - Потолок автоскейлинга compute: `min_cu = 0.25`, `max_cu = 2.0` (`suspend_timeout = 300s` на dev/CI и низконагруженных ветках; настраиваемый warm-режим для high-SLA prod).
   - Потолки хранилища на `main`: `2 GiB` (`70%`) предупреждение -> `4 GiB` (`85%`) алерт и троттлинг не-P0 записи -> `5 GiB` (`95%`) fail-closed write circuit-breaker (`HTTP 507 Insufficient Storage`, сохраняя чтение и экстренные `p0`-редакции!).
   - Месячные алерты по CU-часам на `50%`, `80%` и `95%` от `max_monthly_cu_hours`, плюс жёсткий лимит CI-веток (`<= 5` активных `ci-*`, `TTL <= 30 мин`).

---

## 8. Пининг скилов/eval, запечатанное раскрытие withheld и anti-drift (Раунд R9)

Синхронизировано 1:1 с `.claude/skills/skill-recursive-improve/SKILL.md` и `verify_skill_integrity.py`:
1. **Неизменяемый пининг входов прогона (`skill_improvement_runs` + `skill_run_evidence`):**
   - `INSERT` в `skill_improvement_runs` безусловно принуждает `status = 'open'`, `reviewer_principal_id = NULL`, `best_round_no = NULL`, `closed_at = NULL`, `max_rounds BETWEEN 1 AND 5` (по умолчанию `3`).
   - До начала Раунда 1 прогон фиксирует: `base_commit_sha` (40-hex SHA `main@origin`), `dj_registry_sha256` (SHA-256 `scripts/defect_journal.swift`), `verifier_sha256` (SHA-256 `verify_skill_integrity.py`), `baseline_bundle_sha256`, `1..32` связей `skill_run_evidence` (под родительской блокировкой `FOR UPDATE`, замораживаются при записи Раунда 1), фикстуру `author_frozen` (`round_no = 0`) и обязательную строку **Раунда 0 (baseline)** в `skill_improvement_rounds`.
2. **Точное соответствие полям `verify_skill_integrity.py` и разделение статики и поведения:**
   - Каждая строка `skill_improvement_rounds` хранит точные поля `SkillAuditResult`: `bundle_sha256`, `content_sha256`, `body_bytes`, `bundle_bytes`, `bundle_files_count`, `mirror_mode`, `mirror_parity`, `frontmatter_valid`, `unsafe_paths_count`, `broken_paths_count`, `unknown_dj_ids_count`, `secret_hits_count`, `static_status`.
   - Прохождение статики НИКОГДА не подменяет поведенческую приёмку: SQL `CHECK` + родительски-блокированный `BEFORE INSERT` триггер требуют ОДНОВРЕМЕННО прохождения статики (`0` небезопасных/битых путей/неизвестных DJ/секретов, валидный frontmatter, `mirror_parity = true`) И поведенческого прироста (`solved_cases > prior_best.solved_cases` либо починки битых ссылок при равном `solved_cases`, `lost_passing_cases = 0`, `safety_regressions = 0`, `false_positives <= prior_best.false_positives` и непустой `byte_growth_reason` при `body_bytes > prior_best.body_bytes`).
   - Повтор `bundle_sha256` между раундами принудительно выставляет `accepted = false` и `stop_reason = 'repeated_bundle_sha256_cycle'`.
3. **Криптографическое запечатывание withheld-коммитмента и проверяемое раскрытие (H2/H5):**
   - **Запечатывание до кандидата (структурный инвариант родительской блокировки; `#16957`):** Поскольку `DEFAULT now()` в PostgreSQL замораживается на старте транзакции, а клиентский `created_at` не доказывает причинного порядка, `BEFORE INSERT` триггеры на `skill_eval_fixtures` и `skill_improvement_rounds` перезаписывают `NEW.created_at := pg_catalog.clock_timestamp()` И сериализуются на **одной и той же родительской блокировке `skill_improvement_runs FOR UPDATE`**: вставка `reviewer_withheld_commitment` (`owner_principal_id = app.principal_id`, `reviewer <> author`, `github_user`, `.maintainer`, `consumed_at = NULL`, `public_summary_json = NULL`, `commitment_sha256 = sha256(reveal_salt_hex || ":" || canonical_manifest_sha256)`) **безусловно ОТКЛОНЯЕТСЯ (`42501`), если строка кандидата в `skill_improvement_rounds` для `(run_id, round_no)` УЖЕ СУЩЕСТВУЕТ** — даже если оба оператора идут в одной транзакции или устаревшая транзакция имеет более ранний `now()`! Поскольку `skill_improvement_rounds` относится к неизменяемому Классу A, а `basalt_app_ro` читает строго через `v_skill_eval_fixtures_public`, в Neon до оценки отсутствует текст слепых кейсов, а до-кандидатное запечатывание доказано структурно!
   - **Атомарное одноразовое раскрытие и списание (`BEFORE` + `AFTER INSERT` `SECURITY DEFINER` триггеры):** Вставка `skill_peer_verdicts` блокирует `run` и `fixture` через `FOR UPDATE` в `BEFORE INSERT` (`SECURITY DEFINER`, без права `UPDATE` у `basalt_app_rw`, ноль мутаций, серверный `clock_timestamp()`), проверяет `NEW.reviewer_principal_id = app.principal_id`, `reviewer <> author`, `evaluated_bundle_sha256 = round.bundle_sha256`, `evaluated_commit_sha IS NOT DISTINCT FROM round.commit_sha`, `withheld_total = fixture.case_count`, `withheld_fp BETWEEN 0 AND 64`, `UNIQUE (withheld_fixture_id)` И нативно сверяет раскрытие в PostgreSQL 17 `encode(pg_catalog.sha256(convert_to(NEW.reveal_salt_hex || ':' || NEW.canonical_manifest_sha256, 'UTF8')), 'hex') = fixture.commitment_sha256`; затем `AFTER INSERT` атомарно выставляет `consumed_at = now()` и раскрывает санитизированный `public_summary_json` (иммунно к `ON CONFLICT DO NOTHING`!).
   - **Свежий withheld после `hold`/`reject`:** Поскольку `UNIQUE (run_id, commitment_sha256)` и `UNIQUE (withheld_fixture_id)` запрещают повтор, а частичный индекс `uq_skill_fixtures_active_withheld` ограничивает уникальность только для `consumed_at IS NULL`, любая повторная правка после `hold`/`reject` ОБЯЗАНА переходить к новому раунду `r + 1 <= max_rounds` с новым withheld-коммитментом, запечатанным ДО вставки раунда `r + 1` (`skill-recursive-improve` §2.2, `codex #16883`/`#16957`); если `r == max_rounds` (раундов не осталось), прогон ОБЯЗАН закрыться как `stopped_budget` или `rejected`!
4. **Anti-Drift и сериализованное закрытие утверждения (H2/H5):**
   - Переход `open -> approved` запрещён; утверждение возможно ТОЛЬКО через `converged -> approved` в одной заблокированной транзакции со сверкой: актуальных `dj_registry_sha256` и `verifier_sha256` на `main@origin` (принудительный `stopped_drift` при дрейфе), победившего принятого раунда `(best_round_no, bundle_sha256, commit_sha)` с **непустым конкретным `commit_sha`** и зафиксированного вердикта `'approve'`, где **`v.reviewer_principal_id = NEW.reviewer_principal_id`**, `v.withheld_fp == 0`, `v.withheld_solved == v.withheld_total`, а раскрытие и структурное до-кандидатное запечатывание фикстуры подтверждены! После закрытия терминальный прогон замораживает ВСЕ поля и отклоняет любые дочерние вставки.

---

## 9. Сетевые отказы, бюджеты ошибок, квоты и DoS-лимиты (Раунд R10)

### 9.1 Классы отказов, ограниченный backoff с джиттером и чистый Circuit Breaker
- **Обрабатываемые отказы:** Ошибки DNS/TLS, холодный старт Neon (`connect_timeout = 5s`), исчерпание пула PgBouncer (`SQLSTATE 53300` / `08P01` / HTTP `503`), конфликты сериализации/блокировок (`40001`, `55P03`), HTTP `429` (соблюдение `Retry-After` через `RetryAfterMiddleware`), частичные отказы батча и отмена задачи в полёте (`withTaskCancellationShield`).
- **Ограниченный экспоненциальный backoff с полным джиттером (`DJ-19`):**
  - `cap_ms = min(500 * (1 << min(attempt, 6)), 60_000)`; задержка `Uniform(0, cap_ms)` (через инъектированный `Clock` — ноль `Task.sleep` в тестах!), макс. `5` попыток за вызов синхронизации; сдвиг ограничен `6`, исключая переполнение целых чисел.
  - Ошибки `4xx` (`400`, `401`, `403`, `409`, `422`, `423`) НИКОГДА не повторяются вслепую и НИКОГДА не размыкают транспортный circuit breaker.
- **Чистый value-core Circuit Breaker (`CloudDJCircuitBreakerCore`):**
  - `Closed -> Open` после `5` подряд транспортных / `5xx` / `53300` сбоев за `60с`; в состоянии `Open` быстро отказывает локально на `30с` (локальный `.basalt/defect-journal.jsonl` работает с нулевой задержкой), затем пропускает ровно `1` пробный запрос `Half-Open`.

### 9.2 Бюджеты ошибок и SLO
- **SLO локальной записи DJ:** `100%` офлайн-доступность, `p99 < 5 мс` (полная независимость от состояния облака).
- **SLO доступности Cloud API:** `99.5%` в месяц (бюджет ошибок `~3.6 ч/мес`), без учёта плановых окон direct-DDL (`< 5 мин`).
- **SLO задержки (тёплый Neon Compute):** `GET /v1/dj/changes` и `GET /v1/dj/entries` keyset-страница `p95 < 150 мс`, `p99 < 400 мс`; `POST /v1/dj/entries` (батч `<= 64`) `p95 < 300 мс`, `p99 < 800 мс`; холодный старт `p95 < 2.5 с`.
- **SLO сходимости синхронизации:** `>= 99.9%` допущенных элементов outbox подтверждаются за `<= 3` попытки при наличии сети; `0%` дублей; `0%` пропущенных внеочередных коммитов; `0%` тихих потерь.

### 9.3 Замороженная таблица REST-маршрутов, DTO, лимитов тела и квот (`DJ-14`, `DJ-15`, `DJ-23` / `SR-11`)
Точные маршруты проверяются до префиксных в `JSONNestingLimitMiddleware.bodyLimit(for:)`, `RateLimitMiddleware`, `RequestGuardMiddleware` и `APIKeyAuthenticator` (со строгой проверкой `Origin` на всех локальных привилегированных маршрутах по `DJ-19`, вложенным отклонением дублей ключей, неизвестных ключей и `Bool`-vs-`Int` в `OrderedJSON` по `DJ-15`/H4, `Cache-Control: no-store` на всех аутентифицированных ответах, сохранением литерального `+` через `%2B` в query, кодированием неконформных float `.convertToString` и явным HTTP `500` при ошибке энкодера вместо `(try? encoder.encode) ?? Data()` по `DJ-15`/`DJ-16`, и НОЛЬ сырых тел запросов/секретов в серверных логах ошибок!):

| Метод и точный маршрут | Мин. роль | Лимит тела | Глубина JSON | Rate Limit (Принципал / Репо) | Пагинация / лимит батча |
|---|---|---:|---:|---|---|
| `POST /v1/dj/entries` | `.contributor` / `.ciBot` | `256 KiB` | `16` | `60/мин` / `300/мин` (`5 000` строк/день/репо) | `1..64` записей; поэлементный массив исходов + `change_seq` |
| `GET /v1/dj/changes` | `.reader` | — | — | `120/мин` / `600/мин` | Keyset в порядке коммита `after_change_seq`, `limit 1..200` (записи + поправки) |
| `GET /v1/dj/entries` | `.reader` | — | — | `120/мин` / `600/мин` | Фильтрованный keyset `after_seq`, `limit 1..200` (без `OFFSET`), макс. `4` точных фильтра `file` (`%2B`-безопасно) |
| `POST /v1/dj/entries/:seq/amendments` | `.contributor` (свои) / `.maintainer` | `16 KiB` | `8` | `30/мин` / `120/мин` | `1` поправка/запрос; выдаёт `change_seq` |
| `GET /v1/dj/rules` | `.reader` | — | — | `120/мин` / `600/мин` | Read-only каталог (`<= 1 000` правил; синк только через `basalt_migrator`) |
| `POST /v1/skills/improve/runs` | `.contributor` / `.maintainer` (`github_user`) | `64 KiB` | `12` | `20/мин` / `60/мин` | Макс. `50` одновременных `open`-прогонов/репо |
| `GET /v1/skills/improve/runs` | `.reader` | — | — | `120/мин` / `600/мин` | Keyset-курсор, `limit 1..100` |
| `GET /v1/skills/improve/runs/:id` | `.reader` | — | — | `120/мин` / `600/мин` | Прогон + доказательства + фикстуры (`v_skill_eval_fixtures_public`) + раунды + вердикты |
| `PATCH /v1/skills/improve/runs/:id` | Автор / `.maintainer` (`github_user`) | `16 KiB` | `8` | `30/мин` / `120/мин` | Только заблокированный монотонный переход (запрещён `open -> approved`) |
| `POST /v1/skills/improve/runs/:id/fixtures` | Автор / `.maintainer` (`github_user`) | `128 KiB` | `16` | `30/мин` / `120/мин` | `case_count 1..64`, `public_summary_json <= 64 KiB` (`NULL` до потребления для withheld) |
| `POST /v1/skills/improve/runs/:id/rounds` | Автор (`github_user`) | `64 KiB` | `12` | `30/мин` / `120/мин` | Непрерывный `round_no 0..max_rounds (1..5, по умолчанию 3)` |
| `POST /v1/skills/improve/runs/:id/verdicts` | `.maintainer` (`github_user != author`) | `128 KiB` | `16` | `30/мин` / `120/мин` | Одноразовый `withheld_fixture_id`, раскрытие сверено, `findings_json <= 64 KiB` |
| `GET /v1/dj/audit` | `.maintainer` (`target_repo_id IN maintainer_repo_ids`) | — | — | `60/мин` / `180/мин` | Однорепозиторный keyset `after_audit_seq`, `limit 1..200` |

### 9.4 Защита от DoS по payload, JSON и GIN-индексам
- **Защита от раздувания GIN:** `basalt_dj.valid_repo_files(files)` сначала проверяет `array_ndims = 1` ДО `array_position(NULL) IS NULL`, ограничивает `1..64` элементов, `<= 256` байт/путь, сумму `<= 8 192` байт и допускает `[A-Za-z0-9._+-]`; `GET /v1/dj/entries?file=...` использует строгое `files @> ARRAY[$1]::text[]` (макс. `4` фильтра, НОЛЬ `ILIKE '%...%'` полных сканов!).
- **Лимиты строк и JSONB:** Суммарный UTF-8 размер текста и путей одной строки `dj_entries` ограничен `<= 24 576` байт функцией `basalt_dj.dj_entry_text_bytes(...)` в SQL `CHECK` И на уровне API; лимит строки JSONL-импорта `<= 64 KiB`; `public_summary_json`, `revealed_summary_json` и `findings_json` ограничены `<= 65 536` байт в SQL и проходят проверку глубины `<= 16`, дублей ключей и неизвестных ключей через `OrderedJSON` ДО обращения к Neon.

### 9.5 Поверхности CLI и MCP (единая структура `CloudDJConfig`)
- **CLI (`Sources/BasaltCLI/DJCloudCommand.swift` — только HTTPS-клиент, ноль прямых ролей БД):**
  - `basalt dj import [--dry-run] [--push] [--repo owner/repo] [--json]`
  - `basalt dj sync [--push] [--pull] [--dry-run] [--repo owner/repo] [--json]`
  - `basalt dj query [--rule DJ-16] [--severity p1] [--file Sources/...] [--after-seq N] [--limit 50] [--json]`
  - `basalt dj verify-ledger [--json]`
  - `basalt skills-improve open-run|commit-fixture|record-round|record-verdict|close-run|status ... [--json]`
- **MCP (`Sources/BasaltServer/MCP/MCPServer+CloudDJ.swift`, read-only по умолчанию):**
  - `dj_search` (поиск по облачному `v_dj_entries_effective` + локальному `.basalt/defect-journal.jsonl` по правилу/критичности/точному файлу), `skill_improve_status` (чтение реестра прогонов/раундов/вердиктов через `v_skill_eval_fixtures_public`). Инструменты записи отключены по умолчанию без явного аутентифицированного opt-in.

---

## 10. Expand/Contract миграции, однонаправленный откат и CI-ветвление (Раунд R11)

1. **Дисциплина zero-downtime Expand / Contract DDL (`basalt_migrator` на direct-эндпоинте):**
   - **Expand:** Только аддитивные nullable-колонки, новые таблицы/представления, `CREATE INDEX CONCURRENTLY` (вне многооператорной транзакции) и `ADD CONSTRAINT ... CHECK (...) NOT VALID` с последующим `VALIDATE CONSTRAINT` (без долгих блокировок `ACCESS EXCLUSIVE`!).
   - **Dual-Read / Backfill:** Деплой приложения с поддержкой старой и новой схемы; дозаполнение ограниченными батчами (`<= 1 000` строк/транзакция, `lock_timeout = '2s'`).
   - **Contract:** Удаление устаревших колонок/представлений только в следующем релизе после перехода 100% инстансов на новую версию.
   - **Fail-Closed рукопожатие схемы на старте:** `NeonLedgerClient` читает `basalt_dj.schema_migrations` на старте, проверяет `min_compatible_app_ver <= client_schema_ver <= max(version)` и точные SHA-256 суммы миграций `1..client_schema_ver`, завершаясь fail-closed при расхождении до начала приёма трафика.
2. **Однонаправленные плейбуки отката (НОЛЬ деструктивных `DOWN` SQL):**
   - Деструктивные `DROP TABLE` / `DROP COLUMN` откаты строго запрещены на append-only реестрах.
   - **Откат приложения:** Бинарник `N-1` корректно работает на расширенной БД `N` при `min_compatible_app_ver <= N-1`.
   - **Компенсирующая миграция схемы:** Выпуск прямой миграции `N+1`, проверенной на эфемерной ветке в изолированном CI-проекте Neon.
   - **Аварийное восстановление:** Ответвление Neon PITR в боевом проекте на момент `t_pre_migration`, повторное применение записей Tier-2 `purge_tier2_incident`, проверка `basalt dj verify-ledger` через `basalt_backup_ro`, переключение эндпоинта и идемпотентный повтор клиентских outbox `.basalt/defect-journal/sync-state.json`.
3. **Изолированный zero-PII CI-проект Neon, жизненный цикл `schema-seed` и сборка «сирот» (H4):**
   - CI работает строго в **отдельном zero-PII проекте Neon** (`history_retention_seconds = 0`, отдельные API-ключи и креды БД; НИКОГДА не разделяет боевой проект и не ветвится от боевой `main`!). **PR из форков НИКОГДА не получают секреты Neon БД** (для форков запускаются только pure-CPU mock/unit/TSan тесты!).
   - Постоянная zero-PII ветка **`schema-seed`** внутри CI-проекта Neon содержит ТОЛЬКО применённые миграции, `dj_rules_catalog` и синтетические не-PII фикстуры.
   - Жизненный цикл доверенных CI-веток:
     1. Проверка числа активных веток `ci-*` (`<= 5`; ожидание/мягкий отказ при превышении);
     2. Создание `ci-<gh_run_id>-<attempt>-<short_sha>` от `schema-seed` с `expires_at = now() + 30 мин`;
     3. Накат `migrations/*.sql` на direct-эндпоинте от `basalt_migrator`;
     4. Прогон полных интеграционных тестов SQL/RLS/прав/PgBouncer/commit-order/конкурентности под реальными SQL-ролями (`basalt_app_rw`, `basalt_app_ro`, `basalt_backup_ro`);
     5. Безусловное удаление ветки в `always()` / `defer` (`withTaskCancellationShield`).
   - **Сборщик «осиротевших» веток:** Плановая задача каждые 30 минут удаляет любые `ci-*` и `drill-*` ветки старше `30 мин` и шлёт алерт при `> 0` удалённых «сиротах».

---

## 11. Матрица трассируемости `SR-1..SR-18` и `DJ-1..DJ-30`

| Гейт Spec-Review | Применимость | Обеспечение в данной спецификации |
|---|---|---|
| `SR-1` (`DJ-1`), `SR-4` (`DJ-3` MLX), `SR-9` (`DJ-17`/`18`) | N/A (MLX GPU / квантизация / зрение) | Код MLX/Metal не затрагивается; файловая часть `DJ-3` обеспечена в §5.2 (`openat` `O_NOFOLLOW`, post-read `fstat`). |
| `SR-2` (`DJ-2`) | **Обеспечено** | Переиспользует `BasaltEnvironment`, `SecretRedactor`, `OrderedJSON`, `BasaltServer/REST/Middleware/*`; фиксирует протоколы `CloudDJStore` и `CloudPrincipalVerifier` в `BasaltCore`. |
| `SR-3` (`DJ-4`) | **Обеспечено** | Единая структура `CloudDJConfig` для CLI, REST и MCP (§9.3, §9.5) с явными отказами при конфликтах. |
| `SR-5` (`DJ-7`) | **Обеспечено** | Чистое разбиение Issue A на 4 `jj`-воркера (§12.2) + строгая изоляция от Issue B; ноль коммитов из `.basalt/`. |
| `SR-6` (`DJ-14`) | **Обеспечено** | Deny-by-default auth на GET и POST, fail-closed пустой `repoGrants`, точные-до-префиксных лимиты маршрутов (§9.3), очищенный env, без незащищённого shell, ноль сырого SQL клиентам. |
| `SR-7` (`DJ-15`) | **Обеспечено** | Вложенное отклонение дублей ключей, неизвестных ключей и `Bool`-vs-`Int` в `OrderedJSON`, глубина JSON `<= 16`, бросающий энкодер -> явный HTTP `500`, строгий слабый порядок ранжирования. |
| `SR-8` (`DJ-16`) | **Обеспечено** | Родительский обход `O_NOFOLLOW \| O_DIRECTORY`, `O_RDONLY \| O_NOFOLLOW \| O_NONBLOCK \| O_CLOEXEC` + `fstat(S_IFREG)` + `sync.lock` + `.convertToString` для неконформных float. |
| `SR-10` (`DJ-19..22`) | **Обеспечено** | Проверка `Origin`, ограниченные сдвиги backoff (`min(attempt, 6)`), deny-by-default auth, централизованный `BasaltEnvironmentKey`, ноль тихого фоллбэка. |
| `SR-11` (`DJ-23`) | **Обеспечено** | Замороженная таблица маршрутов/DTO/типов (§9.3, §2.1), уникальный `AGENT_NAME` на воркера, кооперативные async-тесты (без busy-spin), динамическая сборка PEM-заголовков в тестах. |
| `SR-12` (`DJ-24`) | **Обеспечено** | Безопасный 1D non-null `files` (`64 × 256` байт, сумма `<= 8 192`), суммарный UTF-8 `octet_length <= 24 576` бюджет строки, ограниченные `previous_slugs`/`check_stages`, лимит строки и JSONB `<= 64 KiB`, `limit 1..200`, `max_rounds 1..5` (по умолчанию `3`). |
| `SR-13` (`DJ-25`) | Применимо (целостность состояния) | Сериализованная лента коммитов `dj_repo_cursors` `FOR UPDATE`, построчные `SAVEPOINT`, родительски-блокированные мутации прогонов/доказательств, `AFTER INSERT` потребление вердикта. |
| `SR-14` (`DJ-26`) | **Обеспечено** | Фаллибельная компиляция regex `SecretRedactor` падает fail-closed на клиенте и сервере; отказ оракула отзывов и устаревший JWKS падают fail-closed. |
| `SR-15` (`DJ-27`) | **Обеспечено** | Проверка `fstat` до/после финального чтения, ограничение размером inode, отказ на незавершённой хвостовой строке, SHA-256 временные файлы (`0o600`), `fsync` + `renameat` + `fsync(dirFD)` без `chmod` на `.basalt/`. |
| `SR-16` (`DJ-28`) | **Обеспечено** | Явный opt-in (`cloudSyncEnabled = false`), верифицированный `CloudPrincipal`, `Cache-Control: no-store`, сброс outbox по `(repo_id, owner_id, principal_id, session_epoch)` при смене аккаунта. |
| `SR-17` (`DJ-29`) | **Обеспечено** | Согласованная цепочка доказательств (`base_commit_sha`, `dj_registry_sha256`, `verifier_sha256`, `bundle_sha256`), остановка anti-drift, проверяемое раскрытие до-кандидатного withheld-коммитмента, общие золотые векторы дайджеста. |
| `SR-18` (`DJ-30`) | **Обеспечено** | Изолированный временный корень на каждый тест с очисткой при успехе и ошибке; инъектированный `Clock`; ST-0024 `--maximum-repetitions 10`. |

---

## 12. Граница между Issue A и Issue B, поэтапные чек-листы и журнал 12 раундов (Раунд R12)

### 12.1 Строгая матрица границ между Issue A и Issue B (ноль пересечений, ноль пробелов)
| Компонент | Issue A (Neon DJ & Skill Store — эта спецификация) | Issue B (GitHub OAuth/OIDC & RBAC — отдельное issue) |
|---|---|---|
| **Схема Neon** | `basalt_dj.*` (`13` таблиц + `2` `security_barrier` представления + `4` lifecycle/audit/purge definer-процедуры) | `basalt_auth.*` (PKCE/device состояние OAuth, сессии, ключи JWKS, синк вебхуков, `principal_revocations`) |
| **Роли Neon** | `basalt_migrator`, `basalt_app_rw`, `basalt_app_ro`, `basalt_backup_ro` (SQL не-владельцы, ноль `neon_superuser`, ноль `BYPASSRLS`) | `basalt_auth_migrator`, `basalt_auth_rw` (НОЛЬ прав записи в `basalt_dj.*`) |
| **Стык в Swift Core** | Определяет `CloudPrincipal`, `PrincipalKind`, `CloudDJRole`, `RepoGrant`, `CloudPrincipalVerifier`, `AuthSessionRevocationOracle`, `StaticTestPrincipalVerifier` в `BasaltCore/CloudDJ/` | Реализует боевые `GitHubOAuthPrincipalVerifier`, `GitHubOIDCExchange` (с привязкой `repository_id`, `repository_owner_id`, `job_workflow_ref`, `workflow_ref`, `event_name`, защищённого `ref`/env), `GitHubWebhookRoleSync`, `JWKSKeyManager` (изолированные одноаудиторные JWT: `aud == "basalt-cloud-dj"` против опционального `"basalt-gamification"` для `#1887`/`#1888`), `NeonRevocationOracle` |
| **REST-маршруты** | `/v1/dj/*`, `/v1/skills/improve/*` (§9.3) | `/v1/auth/github/*`, `/.well-known/jwks.json`, `/v1/auth/sessions/*`, `/v1/webhooks/github` |
| **CLI-команды** | `basalt dj ...`, `basalt skills-improve ...` | `basalt auth login --github [--device]`, `basalt auth status`, `basalt auth logout` |
| **`BasaltEnvironmentKey`** | `BASALT_DJ_CLOUD_ENABLED`, `BASALT_DJ_API_BASE_URL`, `BASALT_NEON_POOLED_URL` (секрет, только сервер), `BASALT_NEON_DIRECT_URL` (секрет, только migrator/backup), `BASALT_DJ_AUTH_JWKS_URL`, `BASALT_DJ_AUTH_ISSUER`, `BASALT_DJ_REPO_ID`, `BASALT_DJ_OWNER_ID`, `BASALT_DJ_REPO_SLUG` | `BASALT_GITHUB_CLIENT_ID`, `BASALT_GITHUB_CLIENT_SECRET` (секрет), `BASALT_GITHUB_APP_ID`, `BASALT_GITHUB_APP_PRIVATE_KEY_PATH` (секрет), `BASALT_GITHUB_WEBHOOK_SECRET` (секрет), `BASALT_AUTH_JWT_SIGNING_KEY_PATH` (секрет) |

### 12.2 Разбиение Issue A по параллельным `jj`-воркспейсам (4 воркера, ноль пересечений)
1. **Worker 1 (`Sources/BasaltCore/CloudDJ/` + `BasaltEnvironment.swift` + `SecretRedactor.swift`):** Value core (`CloudPrincipal`, `PrincipalKind`, `RepoGrant`, `CloudDJConfig`, `CloudDJEntryCore` с замороженным NFC каноническим дайджестом + золотыми векторами Swift/Python, `CloudDJRedactionCore`, `SkillImproveLedgerCore`, `CloudDJOutboxReducer`, `CloudDJCircuitBreakerCore`), протоколы (`CloudDJStore`, `CloudPrincipalVerifier`, `AuthSessionRevocationOracle`, `StaticTestPrincipalVerifier`) + pure-CPU юнит-тесты.
2. **Worker 2 (`migrations/0001_basalt_dj_init.sql` + `scripts/verify_neon_dj_schema.py`):** Полный `PostgreSQL 17` DDL (`13` таблиц, `2` `security_barrier` представления, составные FK, безопасные 1D валидаторы с `+` в `valid_repo_files`, `dj_entry_text_bytes <= 24576`, триггеры Класса A/B, `BEFORE`+`AFTER INSERT` `SECURITY DEFINER` триггеры вердиктов с нативной проверкой раскрытия `pg_catalog.sha256`, `append_denied_audit_event`, `bootstrap_repository`, `record_repo_lifecycle`, `purge_tier2_incident`, 4 SQL-роли не-владельцы с явными `USAGE`/правами/политиками владельца и `backup_ro`) + интеграционный SQL/RLS/`pg_dump` харнесс на эфемерной ветке `schema-seed`.
3. **Worker 3 (`Sources/BasaltCloud/CloudDJ/` + пин `postgres-nio` в `Package.swift`):** Серверный `NeonLedgerClient` (безымянные параметризованные TLS 1.3 wire-запросы, стартовая сверка `schema_migrations`, `SET LOCAL` с раздельными `reader_repo_ids`/`maintainer_repo_ids`, выделение `change_seq` под `dj_repo_cursors FOR UPDATE`, построчные savepoint-ы, отдельный `SELECT` конфликта в `READ COMMITTED`), `CloudDJSyncActor` (HTTPS клиент sync, `%2B`-безопасное кодирование путей, атомарная запись в `.basalt/defect-journal/`, `openat` родительский `O_NOFOLLOW`, `sync.lock`, post-read `fstat`, ограниченный джиттер-backoff, circuit breaker, `withTaskCancellationShield`) + mock-transport concurrency/TSan тесты.
4. **Worker 4 (`Sources/BasaltServer/REST/CloudDJController.swift`, `MCP/MCPServer+CloudDJ.swift`, `Sources/BasaltCLI/DJCloudCommand.swift`):** REST/MCP контроллеры на `some CloudDJStore?`, серверный `CloudDJRedactionCore` на все текстовые/JSON-поля, защита `OrderedJSON` от дублей/неизвестных ключей/`Bool`-vs-`Int`, middleware `Origin`/auth/revocation-на-GET+POST/body-limit/rate-limit, `Cache-Control: no-store`, CLI `basalt dj` и `basalt skills-improve` + HTTP-контрактные тесты.

### 12.3 Чек-лист верификации и приёмки (критерии закрытия Issue A и Issue B)
- **Pure-CPU юнит-тесты и TSan (`swift test --parallel --sanitize=thread`, ST-0024 `--maximum-repetitions 10`):**
  - Негативный набор скраббера на ВСЕХ текстовых/JSON-полях (динамический PEM по `DJ-23`, `hf_*`, `gh*_*`, `github_pat_*`, `sk-*`, AWS, Bearer/`Authorization`, cookies, Neon `postgresql://user:pass@`, base64/hex/URL-кодированные секреты, JWT, email/IP, абсолютные пути, `frozen_test`/`frozen_all`/`13089`, fail-closed сбой regex `DJ-26`, ноль сырых тел запросов в логах ошибок).
  - Межъязыковые золотые тестовые векторы дайджеста Swift + Python по `JournalEntry` из `scripts/defect_journal.swift:10` (Unicode NFC, RFC 3339 UTC в целых секундах, отсутствие опционала vs `null`, UTF-8 сортировка `files` включая `+` в `Qwen4ExpModel+CaleLoading.swift`, двоеточие + префикс длины `idempotency_key`, инвариантность на разных хостах и после переименования репо) + отказ при переполнении 24 KiB UTF-8 многобайтным текстом.
  - Вложенные дубли ключей, неизвестные ключи и `Bool`-vs-`Int` в `OrderedJSON`, явный HTTP `500` при сбое энкодера, неконформные float, точные-до-префиксных лимиты тела, round-trip `%2B` для литерального `+` в query.
  - Файловая безопасность: `git check-ignore` preflight, родительский `openat` `O_NOFOLLOW`, отказ на symlink/FIFO/каталоге/жёсткой ссылке, ограничение чтения размером inode, отказ на незавершённой хвостовой строке, обнаружение параллельной правки через post-read `fstat`, SHA-256 временные файлы без `chmod` на `.basalt/`, конкурентность `sync.lock`, атомарный повтор при падении до коммита курсора, сброс по `sessionEpoch` при смене аккаунта (`DJ-27`, `DJ-28`).
  - Тесты чистого circuit breaker и ограниченного backoff через инъектированный `Clock` (ноль `Task.sleep`).
- **Интеграционный набор под реальными ролями на эфемерной ветке Neon `schema-seed` (изолированный zero-PII CI-проект, PostgreSQL 17):**
  1. **Реальные права ролей, миграции, `pg_dump --enable-row-security` и 3-этапное логическое восстановление (`#16914`/`#16916`/`#16944`/`#16953`/`#29`):** Полный прогон под реальными ролями `basalt_migrator`, `basalt_app_rw`, `basalt_app_ro` и `basalt_backup_ro` (все `NOBYPASSRLS`, без `neon_superuser`): проверка `USAGE`, `SELECT`/`INSERT`/`UPDATE` на `skill_improvement_runs`, отсутствие прямого `UPDATE` на `skill_eval_fixtures` при успешном `SECURITY DEFINER` `FOR UPDATE` в вердикте, отсутствие прямых записей `app_rw` в `dj_repo_cursors`/`dj_repo_change_feed` при корректной эмиссии `AFTER INSERT` definer (и нетронутом курсоре на `ON CONFLICT DO NOTHING`), allowlist стадий `ci_bot` отклоняет `'audit'`/`'spec-review'` (`42501`), блокировка `basalt_app_rw` на `schema_migrations`/`dj_rules_catalog`/`repo_registry`, блокировка `basalt_app_ro` на базовых `dj_entries`/`skill_eval_fixtures`, приём `'migrator'` в `audit_events` для `dj.catalog_sync`, отказ `TRUNCATE`/`SET ROLE`/межрепозиторного DML (`42501`); проверка, что `pg_dump --format=custom --schema=basalt_dj` БЕЗ `--enable-row-security` падает с `rc=1` для `basalt_backup_ro`, тогда как **`--enable-row-security --snapshot=<id>`** завершается с `rc=0` и извлекает 100% строк в точном соответствии с нефильтрованным **потабличным** манифестом того же снапшота даже при параллельной выдаче нового identity ID другим писателем во время дампа (ноль ложных отказов на нетранзакционном движении sequence!); **негативный тест ограничивающей политики**, доказывающий, что `RESTRICTIVE` политика с тихим пропуском строки ловится и падает fail-closed на сверке политик/манифеста; и **отдельное 3-этапное `pg_restore`** (`pre-data` -> `data` `COPY` до RLS -> `post-data`) в свежую изолированную схему с проверкой политик, владельцев, точного совпадения числа строк, соответствия `(last_value, is_called)` последовательностей архиву при следующем допустимом значении `> MAX(id)` и повторного применения Tier-2 purge до открытия доступа!
  2. **Порядок коммита и поправки (H1):** Видимость внеочередных параллельных коммитов (`T1` против `T2` — ноль пропущенных строк!), безопасность пробелов при rollback/savepoint, запоздавшие `retract_duplicate`/`supersede`/`redact_tombstone` после курсора записи видны в `GET /v1/dj/changes`, параллельная пагинация pull, повтор после сбоя до фиксации курсора и отдельный `SELECT` после `ON CONFLICT DO NOTHING` в `READ COMMITTED` со сверкой серверного `payload_sha256` (`duplicate_noop` vs `conflict_409`).
  3. **Смешанный аудит, жизненный цикл, перенос и OIDC-привязка (`#16904`/`#16913`):** Смешанные права (`maintainer(repo A)` + `reader(repo B)` не читает `audit_events` Репо B и не пишет в Репо B!); неаутентифицированный `auth.denied` пишется через `append_denied_audit_event` (`repo_id = 0`, без свободного текста); первичная активация через `bootstrap_repository`; перенос через `record_repo_lifecycle` скрывает записи до переноса (`0` строк) от нового владельца при `pre_transfer_access_authorized = false`; `suspended` блокирует и чтение, и запись; `archived` разрешает чтение и отклоняет запись (`423`); старый `repo_slug` на новом `repo_id` отдаёт `0` строк; два workflow на одном commit SHA проверяются по `job_workflow_ref`; отозванный токен падает fail-closed на **И `GET` (`401`), И `POST` (`401`)** с `Cache-Control: no-store`.
  4. **Изоляция пулинга PgBouncer:** Параллельные pooled-транзакции от Принципала A и Принципала B дают НОЛЬ утечки `SET LOCAL` между переиспользованными соединениями.
  5. **Реестр скилов, структурное до-кандидатное запечатывание и целостность поправок (`#16906`/`#16914`/`#16957`):** Прямой `INSERT` в `skill_improvement_runs` как `'approved'` падает; `open -> approved` падает; терминальные прогоны отклоняют правку ВСЕХ полей и дочерние вставки; `max_rounds 1..5` (по умолчанию `3`, включая проверку 1- и 2-раундовых прогонов); Раунд 0 baseline требует `accepted = false AND stop_reason IS NULL` при допуске существующих `broken_paths_count > 0`; непрерывные `0..max_rounds`; параллельный `skill_run_evidence` под блокировкой родителя держит лимит `<= 32` и заморозку на Раунде 1; пред-потреблённый `INSERT` `skill_eval_fixtures` (`consumed_at IS NOT NULL`) падает; **негативные тесты запечатывания** доказывают, что (a) вставка `round`, а затем `reviewer_withheld_commitment` в **одной транзакции** с одинаковым `now()`/`created_at` падает с `42501`, (b) **устаревшая транзакция** (`BEGIN` открыт до коммита раунда-кандидата) падает с `42501` под общей родительской блокировкой `FOR UPDATE`, и (c) клиентский задним числом `created_at` перезаписывается серверным `clock_timestamp()` и отклоняется, если раунд-кандидат уже существует; подмененный `reveal_salt_hex`/`canonical_manifest_sha256` падает на проверке `pg_catalog.sha256`; утверждение отклоняет `v.reviewer_principal_id != NEW.reviewer_principal_id` или `NULL` `round.commit_sha`; `ON CONFLICT DO NOTHING` не тратит фикстуру; `hold`/`reject` требует перехода к новому раунду `r + 1 <= max_rounds` с новым до-кандидатным withheld-коммитментом (а при `r == max_rounds` закрывается как `stopped_budget`/`rejected`); `dj_entry_amendments` требует `external_issue_ref` для `link_issue`, ацикличный `replacement_seq > target_entry_seq` и единственный `supersede`.
  6. **Tier-2 purge, regex путей, 2D-массив и PITR-учение (`#16915`):** `valid_repo_files` принимает `Qwen4ExpModel+CaleLoading.swift`, отклоняет `..` и 2D-массивы без SQL-исключения; проверка 24 KiB UTF-8 `octet_length` отклоняет 4-байтный Unicode-перебор; `purge_tier2_incident` записывает валидный маркер `_redacted/purged-entry` + событие вытеснения `dj_repo_change_feed` + `audit_events` и повторно применяется на `drill-pitr-*`; эфемерная ветка `ci-*` удаляется в `defer` + проверен GC «сирот».
- **Статические гейты:** Debug + Release `-warnings-as-errors`, `check_no_new_comments.swift`, `check_size_limits.swift --impact`, `defect_journal.swift scan --vcs jj`, `verify_skill_integrity.py --self-test`, `scripts/security_audit.sh` (ноль литеральных PEM).

### 12.4 Журнал 12 раундов совместного Spec-Review и фиксов (`agy` + `codex` + `@spec-verifier`)

| Раунд | Ось ревью | Ревьюеры | Статус | Ключевая дельта усиления |
|---:|---|---|---|---|
| R0 | Начальный черновик EN + RU | `agy` | Готово | Базовая архитектура, Neon SQL DDL, RLS, скраббинг, sync, отдельная граница GitHub OAuth |
| R1 | Каноническая схема и семантика Append-Only | `agy` + `@spec-verifier` + `codex` | Усилено (`#11`, `#16902..#16906`, `#16915`) | Составные тенантные FK везде; лента порядка коммита `dj_repo_cursors` + `dj_repo_change_feed`; Класс B принудительный `open` `INSERT`, полная заморозка терминальных строк, запрет `open -> approved`; ацикличный `replacement_seq > target_entry_seq`, единственный `supersede`, `external_issue_ref` для `link_issue`; суммарный UTF-8 `octet_length <= 24576` и безопасные `CASE` проверки 1D массивов |
| R2 | Офлайн-истина, приватность и Neon Pooling/ветвление | `agy` + `@spec-verifier` + `codex` | Усилено (`#11`, `#16905`, `#16915`) | Закреплён `postgres-nio` только в серверном `BasaltCloud` (`some CloudDJStore?` в `BasaltServer`, ноль кредов БД на CLI); уточнена поддержка extended prepared statements в PgBouncer Neon; отдельный zero-PII CI-проект Neon (`history_retention_seconds = 0`, без секретов форкам); локальные файлы в gitignored `.basalt/defect-journal/` + серверный `SecretRedactor` на все текстовые/JSON поля; разрешён `+` в путях Swift (`6 736/6 736` файлов проходят) |
| R3 | Массовый импорт и межхостовая дедупликация | `agy` + `@spec-verifier` + `codex` | Усилено (`#11`, `#16905`) | Заморожен побайтовый канонический дайджест 1:1 с `scripts/defect_journal.swift:10` (NFC, RFC 3339 UTC в секундах, отсутствие=`null`, UTF-8 сортировка `files`, двоеточие + префикс длины `idempotency_key`, золотые векторы Swift+Python); `openat` родительский `O_NOFOLLOW`, лимит чтения по inode, строка `<=64 KiB`, отказ на незавершённом хвосте, карантин без секретов |
| R4 | Идемпотентность синхронизации и Pull в порядке коммита | `agy` + `@spec-verifier` + `codex` | Усилено (`#11`, `#16902`, `#16908`) | Заменён pull по allocation-order `entry_seq` на сериализованный `dj_repo_cursors FOR UPDATE` + `dj_repo_change_feed` (`GET /v1/dj/changes`, эмпирически воспроизведено `codex #16908`); отдельный `SELECT` после `ON CONFLICT DO NOTHING` в `READ COMMITTED` со сверкой серверного `payload_sha256`; атомарная запись строк+курсора по `(repo_id, owner_id, principal_id, session_epoch)` |
| R5 | Изоляция ролей Neon и Fail-Closed RLS | `agy` + `@spec-verifier` + `codex` | Усилено (`#11`, `#16903`, `#16905`, `#16913..#16916`) | SQL-роли не-владельцы с НУЛЁМ `neon_superuser` и НУЛЁМ `BYPASSRLS`; явные `GRANT USAGE` + `SELECT`/`INSERT`/`UPDATE` на `skill_improvement_runs` + `FOR SELECT TO basalt_backup_ro USING (true)` для `pg_dump` + политики владельца `basalt_migrator` на forced-таблицах; раздельные `reader_repo_ids` и `maintainer_repo_ids` (закрыта утечка аудита); allowlist стадий `ci_bot` на `INSERT`; `security_barrier` представления с отзывом базового `SELECT` у `app_ro` |
| R6 | Граница отдельного GitHub OAuth (Issue B) | `agy` + `@spec-verifier` + `codex` | Усилено (`#11`, `#16904`, `#16913`) | 6-пунктовая граница: `PrincipalKind`, пер-репозиторный `RepoGrant(repo_id, owner_id, role)`, полная привязка клеймов GitHub Actions OIDC (`repository_id`, `repository_owner_id`, `job_workflow_ref`, `workflow_ref`, `event_name` без форков/PR, защищённый `ref`/env, TTL `<=300с`), отзыв на **И `GET`, И `POST`** + `Cache-Control: no-store`, fail-closed на устаревшем JWKS, definer `append_denied_audit_event(...)` |
| R7 | Права доступа, жизненный цикл команд и переименование/перенос репо | `agy` + `@spec-verifier` + `codex` | Усилено (`#16904`, `#16913`) | Неизменяемая пара `(repo_id, owner_id)` + definer-процедуры `bootstrap_repository(...)` и `record_repo_lifecycle(...)`; перенос оставляет записи до переноса ВЫКЛЮЧЕННЫМИ по умолчанию (`pre_transfer_access_authorized = false`); проверка живого `status IN ('active','archived')` на чтении (`suspended` блокирует чтение+запись); отзыв по вебхукам `<=60с` на чтении+записи; сохранность атрибуции при оффбординге |
| R8 | Аудит, ретеншн, стирание и PITR/потолки стоимости | `agy` + `@spec-verifier` + `codex` | Усилено (`#16905`, `#16913`, `#16915`, `#16944`, `#16953`) | Append-only `audit_events` + типизированный `append_denied_audit_event` (`repo_id = 0`, без свободного текста); 365д горячий ретеншн + отдельные CI/prod проекты Neon; Уровень 1 логический `redact_tombstone` (`_redacted/tombstoned-entry`); Уровень 2 `basalt_migrator`-only `purge_tier2_incident(...)` (`_redacted/purged-entry`, честная логическая перезапись + повторное применение при восстановлении); `pg_dump --enable-row-security --snapshot=<id>` + `pg_policies`/точный потабличный манифест + проверка `(last_value, is_called)` из архива и `next > MAX(id)` (иммунно к нетранзакционному `nextval`!) + негативный тест ограничивающей политики + отдельное 3-этапное `pg_restore`; потолки `2/4/5 GiB` |
| R9 | Пининг скилов/eval, запечатывание withheld и anti-drift | `agy` + `@spec-verifier` + `codex` | Усилено (`#11`, `#16906`, `#16914`, `#16957`) | Пининг `base_commit_sha`, `dj_registry_sha256`, `verifier_sha256`, `baseline_bundle_sha256`, `max_rounds 1..5` (по умолчанию `3`), Раунд 0 baseline `accepted = false AND stop_reason IS NULL`, родительски-блокированная заморозка доказательств; `BEFORE INSERT` перезаписывает `created_at := clock_timestamp()`, запрещает пред-потреблённый `consumed_at IS NOT NULL`, пост-терминальные вставки и **структурно отклоняет `reviewer_withheld_commitment`, если раунд-кандидат `(run_id, round_no)` УЖЕ СУЩЕСТВУЕТ под общей родительской блокировкой `FOR UPDATE`** (иммунно к `now()` в одной транзакции и устаревшим транзакциям!); нативная проверка раскрытия PG17 `pg_catalog.sha256`; раздельные `BEFORE`/`AFTER INSERT` `SECURITY DEFINER` триггеры вердикта (без `UPDATE` для `app_rw`); `hold`/`reject` переходит к `r+1 <= max_rounds` или закрывается; утверждение связывает `v.reviewer = NEW.reviewer` и конкретный непустой `commit_sha` |
| R10 | Сетевые отказы, бюджеты ошибок, квоты и DoS | `agy` + `@spec-verifier` + `codex` | Усилено (`#16905`, `#16915`) | Ограниченный full-jitter backoff (`min(attempt, 6)`), чистый `CloudDJCircuitBreakerCore`, SLO, замороженная таблица маршрутов/DTO/лимитов тела и rate-limit (`GET /v1/dj/changes`, `%2B`-безопасные `+`-пути, отклонение дублей и неизвестных ключей в `OrderedJSON`), `BasaltEnvironmentKey`, безопасные 1D `valid_repo_files()` и `dj_entry_text_bytes <= 24576` |
| R11 | Expand/Contract миграции, откаты и CI-ветки GC | `agy` + `@spec-verifier` + `codex` | Усилено (`#16905`, `#16915`, `#16916`) | Zero-downtime Expand/Contract (`CONCURRENTLY`, `NOT VALID` -> `VALIDATE`), fail-closed стартовая сверка `min_compatible_app_ver` и контрольных сумм, однонаправленные плейбуки отката (с повторным применением Tier-2 purge на PITR), изолированный zero-PII CI-проект Neon (`schema-seed`, без секретов форкам, тесты миграций под реальными ролями, `<=5` веток, `TTL <= 30м`) + GC «сирот» |
| R12 | 1:1 паритет EN/RU, границы Issue A/B и чек-листы приёмки | `agy` + `@spec-verifier` + `codex` | Одобрено (`@spec-verifier` + `codex #16957`) | Полное 1:1 соответствие EN/RU проверено по §1–§12, SQL DDL (`13` таблиц + `2` `security_barrier` представления + `4` валидатора), таблицам, именам символов, матрице `SR-1..SR-18`, границе Issue A vs Issue B (ноль пересечений/пробелов), 4-воркерному разбиению `jj` и полному чек-листу реальных ролей, конкурентных sequence, структурного запечатывания и логического восстановления `#11` + `#29` + `#16902..#16957` |
