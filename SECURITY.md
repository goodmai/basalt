# Security Policy

## Supported Versions

Security fixes are released on the latest `main` branch and the current minor release line:

| Version | Supported |
|---|---|
| Latest `0.x` release / `main` | Yes |
| Older `0.x` releases | No (please upgrade to the latest release) |

## Private Vulnerability Reporting

**Do not open public GitHub issues for suspected security vulnerabilities.**

Please report vulnerabilities privately using [GitHub Security Advisories](https://github.com/goodmai/basalt/security/advisories/new). Include:

- Affected component, endpoint, CLI command, or file path
- Basalt version / commit SHA, macOS version, and launch flags
- Minimal reproduction steps or proof-of-concept request
- Assessed impact and suggested mitigation (if known)

### Response Targets

- **Initial acknowledgement:** within 48 hours
- **Triage & severity assessment:** within 7 days
- **Coordinated disclosure:** we will coordinate a fix and advisory publication timeline with the reporter before public disclosure

## Threat Model & Trust Boundaries

Basalt runs local Apple Silicon MLX inference, HTTP/SSE REST APIs, MCP tools, model converters, and optional multi-Mac cluster coordination. Security boundaries are defined explicitly below.

### In-Scope Security Boundaries

We treat breaks of the following guarantees as valid security vulnerabilities:

1. **Authentication & Authorization Bypass**
   - Unauthenticated access to non-health REST, admin (`/admin/api/*`), or MCP routes when `--api-key` or `BASALT_STRICT_AUTH` is enabled (deny-by-default auth).
   - Virtual-key privilege escalation to admin routes, compose control, or privileged `xray_trace` fields.
2. **Cross-Origin & Localhost DNS-Rebinding (`Origin` Enforcement)**
   - Cross-origin browser requests bypassing `Origin` validation on local MCP, Admin, or Realtime endpoints, even when local auth is relaxed.
3. **Filesystem Containment & Symlink Safety**
   - Path traversal, symlink escapes (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `fstat(S_IFREG)`), or reads/writes outside configured allowed roots — including Hugging Face Hub `snapshots/<rev>/<file> -> ../../blobs/<hash>` resolution and safetensors/adapter/head loading.
4. **Multimodal & External Fetch SSRF**
   - Bypassing `file://`, loopback, link-local, or RFC1918 private-IP restrictions on multimodal URL fetchers when private URLs are not explicitly enabled.
5. **Untrusted Code Execution & Subprocess Sandbox Isolation**
   - Code-execution tools/endpoints executing without explicit opt-in (`allowCodeSandbox` defaults fail-closed to `false` and requires HITL gating), caller overrides of pinned container images, container hardening regressions (`--pull=never`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit`, `--read-only`, `--init`), or leaking host secrets through unscrubbed `Process.environment`.
6. **Untrusted Parser & Media Resource Exhaustion (DoS)**
   - Unbounded JSON/GraphQL nesting, fragment/visit amplification, GBNF/JSON-Schema DFA state or compile-timeout exhaustion, or audio/image dimension/sample-rate amplification crashes (`SIGABRT`/`SIGTRAP`/OOM before header validation).
7. **Cross-Request / Cross-Tenant KV & Cache Isolation**
   - Token, prompt, or KV-cache state bleeding across distinct requests/secrets in RAM, SSD, or prefix caches, or privacy opt-out (`X-Cache-Store: off`) leaking state into any cache tier.
8. **Supply-Chain & Credential Hygiene**
   - Hardcoded secrets in tracked files, unpinned third-party GitHub Actions (all external actions must be pinned to 40-character commit SHAs), or known vulnerable dependencies flagged by OSV (`scripts/security_audit.sh`).

### Out-of-Scope

The following scenarios are outside Basalt's threat model:

- **Malicious local root / shell user:** An attacker who already holds shell or root privileges on the host Mac can directly read process memory, weights, environment variables, and local files.
- **Expected model memory footprint:** OOM or macOS jetsam caused by intentionally loading a checkpoint larger than available unified memory without respecting `basalt explain`.
- **Model generation quality or hallucinations:** Inaccurate, biased, or prompt-injected text produced by model weights, unless it triggers a server-side exploit (RCE, path escape, SSRF, auth bypass, or memory corruption).
- **Operator-disabled protections:** Exposure resulting from explicitly binding `0.0.0.0` without `--api-key` or TLS, or explicitly enabling unsafe opt-in flags (`BASALT_ALLOW_PRIVATE_MULTIMODAL_URLS=1`, `--allow-code-sandbox`).
- **Unverified third-party model weights:** Malicious custom Python/remote code executed outside Basalt (Basalt loads safetensors/GGUF/bslt natively in Swift without executing Python pickle files).

## Operator Hardening Checklist

- Bind to `127.0.0.1` by default; when serving on a LAN, require `--api-key` (or `BASALT_API_KEY`) and TLS/mTLS (`BASALT_TLS_CERT`, `BASALT_TLS_KEY`, `BASALT_TLS_CLIENT_CA`).
- Keep `BASALT_STRICT_AUTH=1` in shared environments and never disable `Origin` checks on browser-reachable local ports.
- Verify dependency and repository hygiene locally with `./scripts/security_audit.sh`.
