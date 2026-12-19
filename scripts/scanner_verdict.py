import argparse
import json
import re
import sys

from refusal_audit import unique_fields


def normalize(record, approved):
    if not isinstance(record, dict) or set(record) != {"scanner", "sha256", "status"}:
        raise ValueError("invalid scanner record")
    scanner, digest, status = record["scanner"], record["sha256"], record["status"]
    for name in (scanner, approved):
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9._-]{1,48}@[A-Za-z0-9._-]{1,64}", name):
            raise ValueError("invalid scanner revision")
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("invalid artifact digest")
    if status not in ("clean", "flagged", "unsupported", "timeout", "inconclusive", None):
        raise ValueError("invalid status")
    if scanner != approved or status in ("timeout", None):
        status = "inconclusive"
    return {"scanner": scanner, "sha256": digest, "verdict": status,
            "requires_review": status != "clean"}


def main():
    parser = argparse.ArgumentParser(description="Normalize one reviewed scanner record from stdin.")
    parser.add_argument("--approved", required=True, metavar="SCANNER@REVISION")
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(4097)
        if len(raw) > 4096:
            raise ValueError("oversized record")
        record = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
        print(json.dumps(normalize(record, args.approved)))
    except (OSError, ValueError, RecursionError):
        parser.error("invalid scanner input")


if __name__ == "__main__":
    main()
