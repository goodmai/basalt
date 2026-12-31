#!/usr/bin/env python3
import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest

AUDIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "security_audit.sh")

STUB_CURL = """#!/bin/sh
while [ "$#" -gt 0 ]; do
    if [ "$1" = "-d" ]; then
        printf '%s\\n' "$2" >> "$OSV_QUERIES"
        case "$2" in
            *manypages*) printf '{"next_page_token":"%s"}' "$(wc -l < "$OSV_QUERIES")" ;;
            *transport*) exit 22 ;;
            *malformed*) printf 'invalid' ;;
            *badtype*) printf '{"vulns":false}' ;;
            *servererror*) printf '{"error":"service unavailable"}' ;;
            *repeatpage*) printf '{"next_page_token":"same"}' ;;
            *followup*page_token*) printf '{"vulns":[{"id":"OSV-TEST-2"}]}' ;;
            *cleanpage*page_token*) printf '{"vulns":[]}' ;;
            *followup*|*cleanpage*) printf '{"next_page_token":"page2"}' ;;
            *deadbeef*) printf '{"vulns":[{"id":"OSV-TEST-1","summary":"stub"}]}' ;;
            *) printf '{}' ;;
        esac
        exit 0
    fi
    shift
done
exit 1
"""


def pin(identity, **state):
    return {"identity": identity, "kind": "remoteSourceControl",
            "location": f"https://github.com/example/{identity}.git", "state": state}


class OSVScanTest(unittest.TestCase):
    def scan(self, pins, source=None):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        curl = os.path.join(d, "curl")
        with open(curl, "w") as f:
            f.write(STUB_CURL)
        os.chmod(curl, os.stat(curl).st_mode | stat.S_IEXEC)
        resolved = os.path.join(d, "Package.resolved")
        with open(resolved, "w") as f:
            json.dump({"pins": pins, "version": 2}, f)
        queries = os.path.join(d, "queries")
        env = dict(os.environ, PATH=d + os.pathsep + os.environ["PATH"], OSV_QUERIES=queries)
        args = ["bash", AUDIT]
        if source is None:
            args.extend(["--osv-only", resolved])
        else:
            subprocess.run(["git", "init", "-q"], cwd=d, check=True)
            os.mkdir(os.path.join(d, "Sources"))
            with open(os.path.join(d, ".gitignore"), "w") as f:
                f.write(".env\n")
            with open(os.path.join(d, "Sources", "Sample.swift"), "w") as f:
                f.write(source)
            subprocess.run(["git", "add", "Sources"], cwd=d, check=True)
        result = subprocess.run(args, cwd=d, capture_output=True, text=True, env=env, timeout=30)
        sent = []
        if os.path.exists(queries):
            with open(queries) as stream:
                sent = [json.loads(line) for line in stream]
        return result, sent

    def test_source_failures_do_not_log_the_match(self):
        marker = "ghp_" + "Z9" * 18
        source = f'let apiKey = "{marker}"\nlet url = "http://example.invalid/{marker}/MD5"'
        result, _ = self.scan([pin("lib", version="1.0.0")], source)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Potential hardcoded secrets", result.stdout)
        self.assertNotIn(marker, result.stdout + result.stderr)

    def test_sql_desc_is_not_des(self):
        sql = 'let order = "SELECT n FROM t ORDER BY n DESC;"\nlet index = "CREATE INDEX idx ON t(n DESC);"'
        pins = [pin("lib", version="1.0.0")]
        clean, _ = self.scan(pins, sql)
        self.assertEqual(clean.returncode, 0, clean.stdout)
        for name in ("DES", "kCCAlgorithm3DES", "DESCipher", "Insecure.MD5", "Insecure.SHA1", "RC4"):
            with self.subTest(name=name):
                result, _ = self.scan(pins, sql + "; let algorithm = " + name)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("Weak cryptographic algorithms detected", result.stdout)

    def test_authenticated_package_urls_never_reach_osv_or_logs(self):
        for location in ("https://user:private-marker@example.invalid/lib.git",
                         "https://example.invalid/lib.git?token=private-marker",
                         "https://example.invalid/lib.git#private-marker"):
            result, sent = self.scan([dict(pin("lib", version="1.0"), location=location)])
            self.assertEqual(result.returncode, 1)
            self.assertFalse(sent)
            self.assertNotIn("private-marker", result.stdout + result.stderr)

    def test_a_revision_only_pin_is_queried_by_its_commit(self):
        result, sent = self.scan([pin("lib", revision="0123abcd", version=None), pin("nio", revision="ffff", version="2.1.0")])
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn({"commit": "0123abcd"}, sent)
        self.assertIn({"package": {"name": "github.com/example/nio", "ecosystem": "SwiftURL"}, "version": "2.1.0"}, sent)
        self.assertIn("ok          lib @ commit 0123abcd", result.stdout)

    def test_a_vulnerable_commit_fails_the_scan(self):
        result, _ = self.scan([pin("lib", revision="deadbeef")])
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("VULNERABLE  lib @ commit deadbeef", result.stdout)

    def test_a_pin_without_version_or_revision_is_unchecked(self):
        result, _ = self.scan([pin("lib"), pin("nio", version="2.1.0")])
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("UNCHECKED   lib", result.stdout)

    def test_bad_pin_after_valid_pin_cannot_produce_a_clean_result(self):
        for bad in [None, dict(pin("lib"), state=None), pin("lib", version=["2.1.0"])]:
            with self.subTest(bad=bad):
                result, _ = self.scan([pin("clean", version="1.0.0"), bad])
                self.assertEqual(result.returncode, 1)
                self.assertNotIn("no known vulnerabilities", result.stdout)

    def test_invalid_queries_and_incomplete_responses_are_unchecked(self):
        for name in ("badtype", "servererror", "malformed", "transport", "repeatpage"):
            with self.subTest(name=name):
                result, sent = self.scan([pin(name, version="1.0")])
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("UNCHECKED", result.stdout)
                self.assertLessEqual(len(sent), 2)

    def test_unending_page_sequence_fails_closed(self):
        result, sent = self.scan([pin("manypages", version="1.0")])
        self.assertEqual(result.returncode, 1)
        self.assertIn("UNCHECKED", result.stdout)
        self.assertEqual(len(sent), 10)

    def test_token_only_page_is_followed_until_a_finding_or_completion(self):
        for name, status in [("followup", 1), ("cleanpage", 0)]:
            with self.subTest(name=name):
                result, sent = self.scan([pin(name, version="1.0")])
                self.assertEqual(result.returncode, status, result.stdout)
                self.assertEqual(len(sent), 2)
                self.assertEqual(sent[1], dict(sent[0], page_token="page2"))
                if status:
                    self.assertIn("OSV-TEST-2", result.stdout)


if __name__ == "__main__":
    unittest.main()
