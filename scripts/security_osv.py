import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit


def query_pin(pin):
    state = pin.get("state")
    location = pin.get("location")
    if not isinstance(location, str) or not location.strip() or not isinstance(state, dict):
        raise ValueError("invalid location or state")
    url = urlsplit(location)
    if url.scheme != "https" or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("expected a public Swift package URL")
    version, revision = state.get("version"), state.get("revision")
    if version not in (None, ""):
        if not isinstance(version, str) or not version.strip():
            raise ValueError("invalid version")
        package = location.removeprefix("https://").removesuffix(".git")
        return {"package": {"name": package, "ecosystem": "SwiftURL"}, "version": version}, version
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("missing version or revision")
    return {"commit": revision}, "commit " + revision


def findings(query):
    tokens = set()
    for _ in range(10):
        data = subprocess.check_output([
            "curl", "-q", "-sSf", "-m", "30", "https://api.osv.dev/v1/query", "-d", json.dumps(query)
        ])
        page = json.loads(data)
        if not isinstance(page, dict) or page.keys() - {"vulns", "next_page_token"}:
            raise ValueError("invalid OSV response")
        results = page.get("vulns", [])
        if not isinstance(results, list) or not all(isinstance(item, dict) and item.get("id") for item in results):
            raise ValueError("invalid OSV findings")
        token = page.get("next_page_token", "")
        if results or token == "":
            return results
        if not isinstance(token, str) or token in tokens:
            raise ValueError("invalid continuation token")
        tokens.add(token)
        query = dict(query, page_token=token)
    raise ValueError("incomplete OSV response")


def scan(path):
    try:
        resolved = json.loads(path.read_bytes())
        pins = resolved.get("pins") if isinstance(resolved, dict) else None
        if not isinstance(pins, list) or not pins:
            raise ValueError("no pins")
    except (OSError, ValueError):
        print(f"OSV checked no dependency — could not read pins from {path}.")
        return 1

    failed = False
    for item in pins:
        pin = item if isinstance(item, dict) else {}
        name = pin.get("identity", "?")
        try:
            query, version = query_pin(pin)
            issues = findings(query)
        except (ValueError, OSError, subprocess.SubprocessError):
            failed = True
            print(f"UNCHECKED   {name} (invalid pin or incomplete OSV query)")
            continue
        if issues:
            failed = True
            print(f"VULNERABLE  {name} @ {version}")
            for issue in issues:
                print(f"    {issue['id']}  {issue.get('summary') or 'no summary'}")
        else:
            print(f"ok          {name} @ {version}")
    if failed:
        print("OSV reported vulnerable or unchecked dependencies — see above.")
        return 1
    print("OSV: no known vulnerabilities in the pinned dependencies.")
    return 0


if __name__ == "__main__":
    sys.exit(scan(Path(sys.argv[1])))
