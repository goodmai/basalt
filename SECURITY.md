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

## Credential safety in pull requests

Keep API keys, OAuth tokens, subscription sessions, cookies, authorization headers and raw credential objects out of diagnostics. Log the operation and outcome. For example, report whether authentication is configured. An opaque credential may have no recognizable prefix, so passing it through a string redactor can still expose it.

The [Credential safety workflow](.github/workflows/credential-safety.yml) runs three open-source tools on a disposable GitHub-hosted runner with read-only repository access. Its output omits source excerpts and filenames. It does not publish artifacts.

- [Gitleaks](https://github.com/gitleaks/gitleaks) checks the PR commit range, including intermediate commits.
- [OpenGrep](https://github.com/opengrep/opengrep) checks changed Swift files with [Basalt's Swift data-flow and text rules](scripts/ci_guard/swift.yml), including common CLI and system loggers.
- [zizmor](https://github.com/zizmorcore/zizmor) checks changed workflows and action definitions offline. Findings of medium or higher severity fail the check. Repository ignores are disabled for all three scanners.

To reproduce from a full checkout, use Gitleaks 8.30.1, OpenGrep 2.2.0 and zizmor 1.34.0 on your PATH. Run the following on a branch based on current main.

```sh
python3 -IB scripts/ci_guard/test_guard.py
python3 -IB scripts/ci_guard/check.py "$(git rev-parse origin/main)" "$(git rev-parse HEAD)"
```

Match a reported blob prefix to its paths locally with `git ls-tree -r HEAD`. Review the indicated lines privately. Revoke exposed credentials immediately, invalidate affected sessions and use the private reporting channel above.

**Maintainers** should require the `Credential safety` status check on main and retain code-owner review and external workflow approval. The check reads policy files from the base revision. Only the repository owner's same-repository PR may bootstrap a missing policy. Review workflow changes before approving a run, including changes to scripts and actions they call. Test proposed policy updates separately on synthetic examples. Never run untrusted PRs on a machine with saved credentials or subscription sessions.

Review parser warnings, custom logging wrappers, error descriptions, cross-function flows and changes outside Swift manually. The text rule still checks direct output where Swift parsing is incomplete. Passing this check does not guarantee that a contribution cannot disclose a secret.

## Operator Hardening Checklist

- Bind to `127.0.0.1` by default; when serving on a LAN, require `--api-key` (or `BASALT_API_KEY`) and TLS/mTLS (`BASALT_TLS_CERT`, `BASALT_TLS_KEY`, `BASALT_TLS_CLIENT_CA`).
- Keep `BASALT_STRICT_AUTH=1` in shared environments and never disable `Origin` checks on browser-reachable local ports.
- Verify dependency and repository hygiene locally with `./scripts/security_audit.sh`.
- With `serve --auto-generate-key`, the startup diagnostic names an owner-only temporary file (mode `0600`). Read the value locally and keep it out of logs. Normal shutdown removes the file. After a crash, remove the leftover file. Set `BASALT_API_KEY` for a stable key across restarts. The `launch --dry-run` preview shows environment names and argument counts only.
- Prefer `BASALT_API_KEY` over a command-line key to avoid shell history. In `basalt launch claude --dry-run --skip-probe -- -p example`, Basalt handles the preview flags and reserves `-p example` for the agent. Keep credentials out of the agent arguments following `--`.
