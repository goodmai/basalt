"""Run the pinned scanners without publishing their source excerpts, paths or traces."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

RULES = Path(__file__).resolve().with_name("swift.yml")


def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)


def scan(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, timeout=300)
    if result.returncode not in (0, 1):
        raise ValueError("scanner failed")
    return result.returncode, json.loads(result.stdout)


def location(oid, line=None):
    if not re.fullmatch("[0-9a-f]{40}", oid) or (line is not None and type(line) is not int):
        raise ValueError("invalid location")
    return oid[:12] if line is None else f"{oid[:12]} line {line}"


def history(base, head, tmp):
    config, ignore = tmp / "default.toml", tmp / ".gitleaksignore"
    config.write_text("[extend]\nuseDefault = true\n")
    ignore.touch()
    status, leaks = scan([
        "gitleaks", "git", "--no-banner", "--redact=100", "--report-path", "-",
        "--report-format", "json", "--config", config, "--gitleaks-ignore-path", ignore,
        "--ignore-gitleaks-allow", "--log-opts", f"{base}..{head} --diff-merges=first-parent", "."
    ], Path.cwd())
    if not isinstance(leaks, list) or bool(leaks) != bool(status):
        raise ValueError("incomplete Gitleaks results")
    for item in leaks[:20]:
        print("Gitleaks match in commit", location(item["Commit"], item["StartLine"]))
    return len(leaks)


def changed_blobs(base, head, *patterns):
    # Scan file contents by object ID. Never follow PR symlinks or load PR ignore files.
    diff = git("diff", "--raw", "--no-abbrev", "--no-renames", "--no-ext-diff",
               "--diff-filter=AMT", "-z", base, head, "--", *patterns)
    entries = diff.split(b"\0")[:-1]
    for offset in range(0, len(entries), 2):
        header, path = entries[offset:offset + 2]
        _, mode, _, oid, _ = header.decode("ascii").split()
        if mode not in ("100644", "100755") or int(git("cat-file", "-s", oid)) > 2_000_000:
            raise ValueError("unsupported input")
        yield path, oid


def actions(base, head, tmp):
    patterns = (".github/workflows/*.yml", ".github/workflows/*.yaml", "action.yml", "action.yaml",
                "*/action.yml", "*/action.yaml")
    files = {}
    for path, oid in changed_blobs(base, head, *patterns):
        name = f".github/workflows/{oid}.yml" if path.startswith(b".github/workflows/") else f"{oid}/action.yml"
        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp / name).write_bytes(git("cat-file", "blob", oid))
        files[name] = oid
    if not files:
        return 0
    status, findings = scan([
        "zizmor", "--offline", "--strict-collection", "--no-config", "--no-ignores",
        "--no-exit-codes", "--min-severity", "medium", "--format", "json", *files
    ], tmp)
    if status or not isinstance(findings, list):
        raise ValueError("incomplete zizmor scan")
    for finding in findings[:20]:
        site = finding["locations"][0]
        oid = files[site["symbolic"]["key"]["Local"]["verbatim_path"]]
        print("zizmor match in blob", location(oid, site["concrete"]["location"]["start_point"]["row"] + 1))
    print(f"Checked {len(files)} GitHub Actions files")
    return len(findings)


def diagnostics(base, head, tmp):
    files = set()
    for _, oid in changed_blobs(base, head, ":(icase)*.swift"):
        name = oid + ".swift"
        (tmp / name).write_bytes(git("cat-file", "blob", oid))
        files.add(name)
    print(f"Checked commit range. Swift inputs: {len(files)}")
    if not files:
        return 0
    status, report = scan([
        "opengrep", "scan", "--config", RULES, "--json", "--disable-nosem",
        "--no-git-ignore", "--no-exclude-minified-files", "--no-rewrite-rule-ids",
        "--max-target-bytes", "2000000", "."
    ], tmp)
    if status or set(report["paths"]["scanned"]) != files:
        raise ValueError("incomplete OpenGrep scan")
    for error in report["errors"]:
        kind = error["type"]
        if isinstance(kind, list):
            kind = kind[0]
        if kind not in ("PartialParsing", "Syntax error", "Other syntax error"):
            raise ValueError("OpenGrep scan error")
    if report["errors"]:
        print("Swift parser diagnostics:", len(report["errors"]),
              "Review these blobs manually. Text rules still apply.")
        partials = {location(Path(error["path"]).stem) for error in report["errors"]}
        for blob in sorted(partials):
            print("Limited Swift coverage in blob", blob)
    findings = report["results"]
    if not isinstance(findings, list):
        raise ValueError("incomplete OpenGrep results")
    locations = {location(Path(hit["path"]).stem, hit["start"]["line"]) for hit in findings}
    for item in sorted(locations)[:20]:
        print("OpenGrep match in blob", item)
    return len(locations)


def main(base, head):
    if not all(re.fullmatch("[0-9a-f]{40}", ref) for ref in (base, head)) or base == head:
        raise ValueError("invalid revisions")
    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError("full history required")
    git("merge-base", "--is-ancestor", base, head)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        count = history(base, head, tmp)
        count += actions(base, head, tmp)
        inputs = tmp / "inputs"
        inputs.mkdir()
        count += diagnostics(base, head, inputs)
        print(f"Matches: {count}")
        return int(count != 0)


if __name__ == "__main__":
    try:
        sys.exit(main(*sys.argv[1:]))
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError):
        sys.exit("Credential check incomplete. Check the commit range, tool versions and inputs locally.")
