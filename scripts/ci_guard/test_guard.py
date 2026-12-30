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
        for n, body in enumerate(samples):
            (self.repo / f"private-marker-{n}.swift").write_text(
                f"func f() {{\n {body} // nosemgrep\n}}\n")
        output = self.check(1)
        self.assertNotIn("private-marker", output)
        self.assertNotIn("auth.refreshToken", output)
        for n in range(len(samples)):
            oid = self.git("rev-parse", f"HEAD:private-marker-{n}.swift")
            self.assertIn(f"OpenGrep match in blob {oid[:12]} line", output)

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
    logger.info("token count \(tokenCount)")
    logger.info("tokens \(response.tokenCount) of \(request.maxTokens)")
    log("session count \(sessions.count)")
    print("headers \(request.allHTTPHeaderFields?.count ?? 0)")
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
