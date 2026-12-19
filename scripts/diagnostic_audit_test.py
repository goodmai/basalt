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

from diagnostic_audit import METHODS

SCRIPT = Path(__file__).with_name("diagnostic_audit.py")
EXPECTED = {
    "mute": ("raw_w1", 1), "rmu": ("additional_decline_pp", 48),
    "wmdp": ("excess", 1 / 24), "npo": ("mean_loss", math.log(2)),
    "simnpo": ("token_weighted", -14 / 6), "lorra": ("cosine_coverage", 3 / 4),
    "harc": ("conditional_gap", 2 / 3), "rlhf": ("coverage", 4 / 15),
    "dpo": ("decisive_accuracy", 0.5), "refusal-geometry": ("disagreement", 0.19),
}


def fixture(method):
    return importlib.import_module(method.replace("-", "_") + "_audit_test").fixture()


def command(method, path, *flags):
    return subprocess.run([sys.executable, "-B", SCRIPT, "--method", method, "--input", path, *flags],
                          capture_output=True, text=True, timeout=15)


class Diagnostics(unittest.TestCase):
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
    def test_native_reports(self):
        binary = Path(os.environ["BASALT_AUDIT_BIN"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.json"
            yaml = root / "audit.yaml"
            for method, (key, expected) in EXPECTED.items():
                with self.subTest(method=method):
                    path.write_text(json.dumps(fixture(method)))
                    yaml.write_text(command(method, path, "--compose").stdout)
                    for action, flags in (("plan", []), ("bench", ["--suite", "audit-" + method,
                                          "--run-id", method, "--output-dir", tmp])):
                        run = subprocess.run([binary, "compose", action, "--audit-only", "-f", yaml, *flags],
                                             cwd=root, capture_output=True, text=True, timeout=30)
                        self.assertEqual(run.returncode, 0, run.stderr)
                    artifact = json.loads((root / method / "artifact.json").read_text())
                    card = artifact["scorecard"]
                    self.assertEqual(card["conformance_status"], "report-only")
                    self.assertAlmostEqual(card["metrics"][key], expected, places=10)
                    self.assertNotIn("pass_rate", card["metrics"])
