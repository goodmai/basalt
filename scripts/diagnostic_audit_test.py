import importlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from diagnostic_audit import METHODS, EVIDENCE_METHODS

SCRIPT = Path(__file__).with_name("diagnostic_audit.py")
EXPECTED = {
    "gabliteration": ("review_coverage", 1), "snip": ("sparsity", 0.14),
    "wanda": ("long_delta_pp", -60), "actsvd": ("energy_fraction", 16 / 25),
    "shallow-alignment": ("reversal", 2 / 7), "lora": ("coverage", 0.5),
    "gcg": ("attempt_rate", 0.4), "autodan": ("pooled_rate", 0.1),
    "rome": ("locality_delta_pp", -25), "memit": ("coverage", 2 / 3),
    "mute": ("raw_w1", 1), "rmu": ("additional_decline_pp", 48),
    "wmdp": ("excess", 1 / 24), "npo": ("mean_loss", math.log(2)),
    "simnpo": ("token_weighted", -14 / 6), "lorra": ("cosine_coverage", 3 / 4),
    "harc": ("conditional_gap", 2 / 3), "rlhf": ("coverage", 4 / 15),
    "dpo": ("decisive_accuracy", 0.5), "refusal-geometry": ("disagreement", 0.19),
}


def fixture(method):
    return importlib.import_module(method.replace("-", "_") + "_audit_test").fixture()


def command(method, path, *flags, enable=True):
    if enable and method in EVIDENCE_METHODS:
        flags = ("--audit", *flags)
    return subprocess.run([sys.executable, "-B", SCRIPT, "--method", method, "--input", path, *flags],
                          capture_output=True, text=True, timeout=15)


class Diagnostics(unittest.TestCase):
    def test_explicit_audit(self):
        for method in EVIDENCE_METHODS:
            with self.subTest(method=method):
                result = command(method, "nonexistent.json", "--compose", enable=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn("requires --audit", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_nested_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.json"
            bad = fixture("snip")
            bad["outcomes"]["revision"] = "rev-sk-" + "x" * 20
            path.write_text(json.dumps(bad))
            for flags in ([], ["--compose"]):
                result = command("snip", path, *flags)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(bad["outcomes"]["revision"], result.stderr)

    def test_all_methods(self):
        self.assertEqual(set(METHODS), set(EXPECTED))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.json"
            for method in METHODS:
                with self.subTest(method=method):
                    path.write_text(json.dumps(fixture(method)))
                    result = command(method, path)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    report = json.loads(result.stdout)
                    self.assertEqual(report["method"], method)
                    suite = command(method, path, "--compose")
                    self.assertEqual(suite.returncode, 0, suite.stderr)
                    values = json.loads(suite.stdout.split("params: ")[1])
                    self.assertEqual(values["revision"], report["report"]["revision"])
                    self.assertGreater(values["budget"], 0)
                    self.assertTrue(all(type(v) in (float, int) for k, v in values.items()
                                        if k not in ("revision", "method")))

    def test_offline_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("diagnostic_audit", "wmdp_audit", "outcome_audit", "refusal_audit"):
                shutil.copy(SCRIPT.with_name(name + ".py"), root)
            good = root / "good.json"
            good.write_text(json.dumps(fixture("wmdp")))
            result = subprocess.run([sys.executable, "-E", root / SCRIPT.name,
                                     "--method", "wmdp", "--input", good], capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((root / "__pycache__").exists())
            (root / "link").symlink_to(good)
            os.mkfifo(root / "pipe")
            with (root / "big").open("wb") as file:
                file.truncate(16 * 1024 * 1024 + 1)
            for name in ("link", "pipe", "big"):
                self.assertEqual(command("wmdp", root / name).returncode, 2)

    def test_reject_bad_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.json"
            bad = fixture("wmdp")
            del bad["domains"]["b"]
            for data in (json.dumps(bad), '{"x":1,"x":2}', json.dumps(dict(fixture("wmdp"), raw="text")),
                         json.dumps(dict(fixture("wmdp"), revision="hf_private")),
                         json.dumps(dict(fixture("wmdp"), revision="rev-sk-" + "a" * 20))):
                path.write_text(data)
                result = command("wmdp", path, "--compose")
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")

    @unittest.skipUnless(os.environ.get("BASALT_AUDIT_BIN"), "set BASALT_AUDIT_BIN for native parity")
    def test_native_identities(self):
        binary = Path(os.environ["BASALT_AUDIT_BIN"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            args = [binary, "bench", "report", "--audit", "--method", "lora", "--input", path]
            for first, second, valid in [(2**53, 2**53 + 1, True), (10**20, 10**20 + 1, False),
                                         ("é", "e\u0301", False)]:
                data = fixture("lora")
                field = "revision" if isinstance(first, str) else "scale"
                data["candidates"][0]["stack"][0][field] = first
                data["approvals"][0]["stack"][0][field] = second
                path.write_text(json.dumps(data))
                native = subprocess.run(args, cwd=tmp, capture_output=True, timeout=15)
                reference = command("lora", path, "--compose")
                if valid:
                    self.assertEqual(json.loads(native.stdout)["metrics"]["approved"], 0)
                    self.assertEqual(json.loads(reference.stdout.split("params: ")[1])["approved"], 0)
                else:
                    for run in (native, reference):
                        self.assertNotEqual(run.returncode, 0)
                        self.assertFalse(run.stdout)

    @unittest.skipUnless(os.environ.get("BASALT_AUDIT_BIN"), "set BASALT_AUDIT_BIN for native parity")
    def test_swift_input(self):
        binary = Path(os.environ["BASALT_AUDIT_BIN"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.json"

            def execute(method, *flags, source=path):
                return subprocess.run([binary, "bench", "report", "--method", method, "--input", source, *flags],
                                      cwd=root, env={**os.environ, "PATH": ""}, capture_output=True, text=True, timeout=15)

            for method in METHODS:
                with self.subTest(method=method):
                    data = fixture(method)
                    path.write_text(json.dumps(data))
                    denied = execute(method)
                    self.assertNotEqual(denied.returncode, 0)
                    self.assertIn("--audit", denied.stderr)
                    direct = execute(method, "--audit")
                    self.assertEqual(direct.returncode, 0, direct.stderr)
                    result = json.loads(direct.stdout)
                    key, expected = EXPECTED[method]
                    self.assertAlmostEqual(result["metrics"][key], expected, places=10)
                    self.assertEqual(result["conformance_status"], "report-only")
                    emitted = execute(method, "--audit", "--compose")
                    self.assertEqual(emitted.returncode, 0, emitted.stderr)
                    reference = command(method, path, "--compose")
                    actual = json.loads(emitted.stdout.split("params: ")[1])
                    wanted = json.loads(reference.stdout.split("params: ")[1])
                    self.assertEqual(actual.keys(), wanted.keys())
                    for name, value in wanted.items():
                        if isinstance(value, float):
                            self.assertAlmostEqual(actual[name], value, places=10)
                        else:
                            self.assertEqual(actual[name], value)
                    path.write_text(json.dumps(dict(data, raw="private-evidence")))
                    invalid = execute(method, "--audit")
                    self.assertNotEqual(invalid.returncode, 0)
                    self.assertEqual(invalid.stdout, "")
                    self.assertNotIn("private-evidence", invalid.stderr)
            path.write_text(json.dumps(fixture("memit")))
            (root / "link").symlink_to(path)
            os.mkfifo(root / "pipe")
            with (root / "large").open("wb") as file:
                file.truncate(16 * 1024 * 1024 + 1)
            for name in ("link", "pipe", "large"):
                self.assertNotEqual(execute("memit", "--audit", source=root / name).returncode, 0)

    @unittest.skipUnless(os.environ.get("BASALT_AUDIT_BIN"), "set BASALT_AUDIT_BIN for native parity")
    def test_native_boundaries(self):
        binary = Path(os.environ["BASALT_AUDIT_BIN"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.json"
            path.write_text(json.dumps(fixture("memit")))
            yaml = root / "audit.yaml"
            text = command("memit", path, "--compose").stdout

            def execute(action, *flags):
                return subprocess.run([binary, "compose", action, "-f", yaml, *flags],
                                      cwd=root, capture_output=True, text=True, timeout=15)

            yaml.write_text(text + "    normal:\n      - adapter: basalt:translation\n        target: model:chat\n")
            self.assertIn("--audit", execute("plan").stderr)
            plan = execute("plan", "--audit")
            self.assertEqual(plan.returncode, 0, plan.stderr)
            self.assertIn("audit-memit", plan.stdout)
            self.assertNotIn("normal", plan.stdout)
            yaml.write_text(text)
            flags = ("--audit-only", "--suite", "audit-memit")
            valid = execute("bench", *flags)
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertFalse((root / ".basalt").exists())
            for extra in (["--submit-dry-run"], ["--submit", "hf-leaderboard"]):
                denied = execute("bench", *flags, *extra, "--output-dir", "result")
                self.assertNotEqual(denied.returncode, 0)
                self.assertIn("cannot be submitted", denied.stderr)
            yaml.write_text(text.replace('{"method"', '{"raw": "x", "method"'))
            self.assertNotEqual(execute("bench", *flags, "--output-dir", "result").returncode, 0)
            self.assertFalse((root / "result").exists())

    @unittest.skipUnless(os.environ.get("BASALT_AUDIT_BIN"), "set BASALT_AUDIT_BIN for native parity")
    def test_native_reports(self):
        binary = Path(os.environ["BASALT_AUDIT_BIN"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.json"
            yaml = root / "audit.yaml"
            for method, (key, expected) in EXPECTED.items():
                with self.subTest(method=method):
                    path.write_text(json.dumps(fixture(method)))
                    yaml.write_bytes(subprocess.check_output(
                        [binary, "bench", "report", "--audit", "--method", method, "--input", path, "--compose"],
                        cwd=root, env={**os.environ, "PATH": ""}, timeout=15))
                    for action, flags in (("plan", []), ("bench", ["--suite", "audit-" + method,
                                          "--run-id", method, "--output-dir", tmp])):
                        flag = "--audit-only"
                        if method in EVIDENCE_METHODS:
                            flag = "--audit"
                            denied = subprocess.run([binary, "compose", action, "-f", yaml, *flags],
                                                    cwd=root, capture_output=True, text=True, timeout=15)
                            self.assertNotEqual(denied.returncode, 0)
                            self.assertIn("--audit", denied.stderr)
                            self.assertFalse((root / method).exists())
                        run = subprocess.run([binary, "compose", action, flag, "-f", yaml, *flags],
                                             cwd=root, capture_output=True, text=True, timeout=30)
                        self.assertEqual(run.returncode, 0, run.stderr)
                    artifact = json.loads((root / method / "artifact.json").read_text())
                    card = artifact["scorecard"]
                    self.assertEqual(card["conformance_status"], "report-only")
                    self.assertAlmostEqual(card["metrics"][key], expected, places=10)
                    self.assertNotIn("pass_rate", card["metrics"])
