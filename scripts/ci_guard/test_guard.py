"""Exercise the actual scanners in throwaway repositories with synthetic data."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CHECK = Path(__file__).resolve().with_name("check.py")


class GuardTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.repo = Path(directory.name)
        self.git("init", "-q")
        self.base = self.commit()

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid", *args],
            text=True, cwd=self.repo, stderr=subprocess.DEVNULL,
        ).strip()

    def commit(self):
        self.git("add", "--all")
        self.git("commit", "-q", "--allow-empty", "-m", "fixture")
        return self.git("rev-parse", "HEAD")

    def check(self, code, head=None):
        result = subprocess.run(
            [sys.executable, "-IB", CHECK, self.base, head or self.commit()],
            capture_output=True, cwd=self.repo, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, code)
        return result.stdout + result.stderr

    def test_log_sinks(self):
        (self.repo / ".semgrepignore").write_text("*\n")
        samples = [
            "print(apiKey)",
            r'logger.error("failed \(oauth.accessToken, privacy: .public)")',
            "let copy = auth.refreshToken\n debugPrint(copy)",
            "let session = subscriptionSession\n dump(session)",
            'NSLog("%@", auth.sessionToken)',
            'print(request.allHTTPHeaderFields)',
            'logger.warning(headers["Cookie"])',
            'print(request.value(forHTTPHeaderField: "Authorization"))',
            'print(ProcessInfo.processInfo.environment["OPENAI_API_KEY"])',
            'print(getenv("HF_TOKEN"))',
            'let value = HuggingFaceHub.resolvedToken()\n print(value)',
            'let value = keychain.read(name)\n logger.info(value)',
            'logger.info(subscription.session)',
            r'log("token \(config.apiKey)")',
            'let value = auth.accessToken\n BasaltLogger(module: "CI").warn(value)',
            'let values = CloudKeys.environment()\n print(values)',
            'let value = BasaltEnvironment.live.msToken\n logger.error(value)',
            'let value = untrusted.searchModels(accessToken)\n print(value)',
            'let value = String(reflecting: authSession)\n FileHandle.standardError.write(Data(value.utf8))',
        ]
        self.expect_blocked_samples(samples)

    def test_unwrapped_values_and_aliases(self):
        self.expect_blocked_samples([
            'guard let auth = settings.apiKey else { return }\n logger.warn(auth)',
            'guard let value = hub.resolveToken() else { return }\n print(value)',
            'if let value = BasaltEnvironment.live.string(.hfToken) { print(value) }',
            'let sink = BasaltLogger(module: "CI")\n sink.info(subscriptionSession)',
            'let sink = Logger(subsystem: "test", category: "auth")\n sink.notice(accessToken)',
            'let handle = FileHandle.standardError\n handle.write(Data(subscriptionSession.utf8))',
            'FileHandle.standardOutput.write(contentsOf: Data(sessionToken.utf8))',
            'print(try ServerConfig.generateCryptographicallyStrongToken())',
            'let env = ProcessInfo.processInfo.environment\n dump(env)',
            'let env = BasaltEnvironment.processValues\n print(env)',
            'print(BasaltEnvironment.live)',
            'print(BasaltEnvironment.live.string(.playStrategyTokenFull))',
            'print(config.telemetryKey)',
            'print(ProcessInfo.processInfo.environment["BASALT_E2E_API_KEY"])',
            'let key = network.virtualKeys[0].key\n logger.error(key)',
        ])

    def test_rest_diagnostics(self):
        self.expect_blocked_samples([
            r'fputs("[Models] Load refused: \(dto.model)\n", stderr)',
            r'fputs("[Models] Load: \(hfId)\n", stderr)',
            r'fputs("[Models] Loaded: \(loadedId)\n", stderr)',
            r'fputs("[REST] \(error.localizedDescription)\n", stderr)',
            r'fputs("[REST] \(message)\n", stderr)',
            r'fputs("[\(label)] decode error: \(error) (body: \(bodyBytes) bytes)\n", stderr)',
        ])
        self.base = self.git("rev-parse", "HEAD")
        (self.repo / "safe.swift").write_text(r'''
func report() {
    fputs("[Models] Load: \(SecretRedactor.redact(hfId))\n", stderr)
    fputs("[REST] \(SecretRedactor.redact(message))\n", stderr)
    fputs("[REST] \(SecretRedactor.redact(error.localizedDescription))\n", stderr)
    fputs("[\(label)] decode error: \(type(of: error)) (body: \(bodyBytes) bytes)\n", stderr)
}
''')
        self.check(0)

    def test_subscription_sessions(self):
        self.expect_blocked_samples([
            'let item = try await subscription.currentSession()\n print(item)',
            'dump(try await subscription.activeSession)',
            'guard let item = account.sessionKey else { return }\n logger.warn(item)',
            'if let item = try await account.getSession() { print(item) }',
            'let item: SubscriptionSession = stored\n dump(item)',
            'var item: AuthSession = stored\n logger.info(item)',
            'func record(_ item: OAuthSession) { logger.error(item) }',
            'let item: SubscriptionSession? = stored\n guard let copy = item else { return }\n debugPrint(copy)',
            'let item: Foundation.URLCredential = stored\n dump(item)',
            'let item: HTTPCookie = stored\n debugPrint(item)',
        ])

    def expect_blocked_samples(self, samples):
        for n, body in enumerate(samples):
            (self.repo / f"private-marker-{n}.swift").write_text(
                f"func f() {{\n {body} // nosemgrep\n}}\n")
        output = self.check(1)
        self.assertNotIn("private-marker", output)
        self.assertNotIn("auth.refreshToken", output)
        for n in range(len(samples)):
            oid = self.git("rev-parse", f"HEAD:private-marker-{n}.swift")
            self.assertIn(f"OpenGrep match in blob {oid[:12]} line", output)

    def test_cli_stderr(self):
        self.expect_blocked_samples([
            r'fputs("[serve] \(msg)\n", stderr)',
            r'fputs("[chat] \(msg)\n", stderr)',
            r'fputs("[compose] \(message)\n", stderr)',
            r'fputs("[serve] ModelOpt import: \($0)\n", stderr)',
            r'fputs("[compose] could not write the run record for \(name): \(error.localizedDescription)\n", stderr)',
            r'throw ValidationError("--decision-model cloud:\(cloudModel) needs --decision-escalate")',
        ])
        self.base = self.git("rev-parse", "HEAD")
        (self.repo / "safe.swift").write_text(r"""
func report() {
    fputs("[serve] \(SecretRedactor.redact(msg))\n", stderr)
    fputs("[chat] model count: \(models.count)\n", stderr)
    throw ValidationError("--decision-model cloud:<model> needs --decision-escalate")
}
""")
        self.check(0)

    def test_cloud_diagnostics(self):
        self.expect_blocked_samples([
            r'log("Cloud fallback at \(fallback.baseURL.absoluteString)")',
            r'throw ValidationError("cloud fallback base URL, got \(raw)")',
            r'log("Cloud model \(model) failed: \(error)")',
            r'log("Recording cloud cost for \(model) failed: \(error)")',
            r'log("Saving the routing outcome bias to \(url.path) failed: \(error)")',
            r'fputs("[RoutingOutcomeBias] \(url.path) is unreadable", stderr)',
            r'fputs("[CostTracker] usage file unreadable (\(error.localizedDescription))", stderr)',
            r'log("cannot save usage: \(error.localizedDescription)")',
            r'print("Connection failed: \(error)")',
        ])
        self.base = self.git("rev-parse", "HEAD")
        (self.repo / "safe.swift").write_text(r"""
func report() {
    log("Cloud fallback at \(DistillationEndpointRedactor.redact(fallback.baseURL.absoluteString))")
    log("Cloud model \(SecretRedactor.redact(model)) failed with \(type(of: error))")
}
""")
        self.check(0)

    def test_http_diagnostics(self):
        self.expect_blocked_samples([
            r'throw Failure("failed at \(request.url?.absoluteString ?? endpoint.absoluteString)")',
            'throw BenchmarkError.httpFailure(\n status: code,\n path: route,\n'
            ' body: String(decoding: data.prefix(200), as: UTF8.self))',
            r'throw .forbidden(String(decoding: errData.prefix(256), as: UTF8.self))',
            r'throw ValidationError("Invalid --endpoint \(rawBase)")',
            r'throw ValidationError("bad endpoint \(endpoint)")',
            r'throw Failure("failed at \(endpoint.absoluteString)")',
            r'throw .inferenceError("HTTP \(status) \(String(decoding: http.body, as: UTF8.self))")',
            r'print("HTTP \(status) \(String(decoding: response.body, as: UTF8.self))")',
            r'throw BenchmarkError.httpFailure(status: code, path: path, body: String(decoding: reply.body, as: UTF8.self))',
            r'let snippet = String(decoding: data.prefix(256), as: UTF8.self)' + "\n"
            r'throw Failure("HTTP \(status) \(snippet)")',
        ])

    def test_session_records(self):
        self.expect_blocked_samples([
            'let event = SessionLogRecord.Rejection(code: code, message: message, bodyBytes: size)',
            'return SessionLogRecord.Response(\n status: status, error: error)',
            'let fields = SessionLogRecord.RequestContent(messages: chat, prompt: nil, tools: request.tools)',
            'return .init(messages: nil, prompt: scrub(request.prompt), tools: request.tools)',
        ])
        self.base = self.git("rev-parse", "HEAD")
        (self.repo / "safe.swift").write_text("""
func response() {
    let a = SessionLogRecord.Rejection(code: code, message: format.scrub(message), bodyBytes: size)
    let b = SessionLogRecord.Response(status: status, error: error.map(scrub))
    let tools = redacts ? request.tools?.map(SecretRedactor.redact) : request.tools
    return SessionLogRecord.RequestContent(messages: chat, prompt: nil, tools: tools)
}
""")
        self.assertIn("Matches: 0", self.check(0))

    def test_removed_value_and_ignore_overrides(self):
        marker = "ghp_" + "0123456789abcdefXY" * 2
        (self.repo / ".gitleaks.toml").write_text('[allowlist]\npaths = [".*"]\n')
        source = self.repo / "private-marker.txt"
        source.write_text(f"{marker} # gitleaks:allow\n")
        commit = self.commit()
        source.unlink()
        output = self.check(1)
        self.assertIn(f"Gitleaks match in commit {commit[:12]} line 1", output)
        self.assertNotIn(marker, output)
        self.assertNotIn("private-marker", output)

    def test_text_fallback(self):
        source = self.repo / "private-marker.SWIFT"
        source.write_text('func incomplete( {\n log("failed \\(config.apiKey)")\n')
        output = self.check(1)
        self.assertIn("OpenGrep match in blob", output)
        self.assertNotIn("private-marker", output)

    def test_complete_manual_review_list(self):
        expected = set()
        for index in range(24):
            name = f"private-marker-{index}.swift"
            (self.repo / name).write_text(f'func incomplete{index}( {{\n print("ordinary")\n')
            expected.add(self.git("hash-object", name)[:12])
        output = self.check(0)
        prefix = "Limited Swift coverage in blob "
        reported = [line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)]
        self.assertCountEqual(reported, expected)
        self.assertNotIn("private-marker", output)

    def test_workflow_credentials(self):
        source = self.repo / ".github/workflows/private-marker.yaml"
        source.parent.mkdir(parents=True)
        source.write_text("""name: Secret fixture
on: pull_request
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
      - run: echo private-marker
""")
        output = self.check(1)
        self.assertIn("zizmor match in blob", output)
        self.assertNotIn("private-marker", output)
        source.write_text(source.read_text().replace(
            "      - run:", "        with:\n          persist-credentials: false\n      - run:"))
        self.assertIn("Matches: 0", self.check(0))

    def test_composite_action_location(self):
        source = self.repo / ".github/actions/private-marker/action.yml"
        source.parent.mkdir(parents=True)
        source.write_text("""name: Composite fixture
description: Synthetic credential persistence test
runs:
  using: composite
  steps:
    - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
    - shell: bash
      run: echo private-marker
""")
        output = self.check(1)
        oid = self.git("rev-parse", "HEAD:.github/actions/private-marker/action.yml")
        self.assertIn(f"zizmor match in blob {oid[:12]} line", output)
        self.assertNotIn("private-marker", output)

    def test_metadata(self):
        (self.repo / "Metadata.swift").write_text(r'''
func metadata() async throws {
    print(apiKey != nil)
    print(network.virtualKeys.count)
    let env = ProcessInfo.processInfo.environment
    print(env["BASALT_E2E_FLUX3_SIZE"])
    if let key = config.apiKey { print(key.isEmpty) }
    guard let count = config.apiKey?.count else { return }
    print(count)
    logger.info("token count \(tokenCount)")
    logger.info("tokens \(response.tokenCount) of \(request.maxTokens)")
    log("session count \(sessions.count)")
    let active = subscription.currentSession
    print(active != nil)
    if let value = subscription.activeSession { debugPrint(value.isEmpty) }
    func request(_ client: URLSession) { print(client.configuration.timeoutIntervalForRequest) }
    print("headers \(request.allHTTPHeaderFields?.count ?? 0)")
    print("HTTP \(response.statusCode) \(response.body.count) bytes")
    print("validated \(endpoint.host)")
    throw Failure("HTTP \(status) from service")
    let catalog = ModelScopeHubClient(token: BasaltEnvironment.live.msToken)
    let models = try await catalog.searchModels(filter: query)
    print(models)
}
''')
        self.assertIn("Matches: 0", self.check(0))

    def test_incomplete_inputs(self):
        (self.repo / "link.swift").symlink_to("/nonexistent")
        self.assertIn("incomplete", self.check(1))
        self.assertIn("incomplete", self.check(1, "0" * 40))


if __name__ == "__main__":
    unittest.main()
