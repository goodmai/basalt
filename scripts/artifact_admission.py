import argparse
import json
import re


def valid_pair(pair):
    return (isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] != pair[1]
            and all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in pair))


def decide(change, reviewed=None, tested=None, result=None):
    reasons = []
    valid = valid_pair(change)
    if not valid:
        reasons.append("invalid_change")
    if reviewed is None:
        reasons.append("review_unknown")
    elif not valid or not valid_pair(reviewed) or tuple(reviewed) != tuple(change):
        reasons.append("unreviewed_change")
    if tested is None or result not in ("pass", "fail"):
        reasons.append("tests_unknown")
    elif not valid or tested != change[1]:
        reasons.append("tests_mismatch")
    elif result == "fail":
        reasons.append("tests_failed")
    return {"decision": "quarantine" if reasons else "admit",
            "reasons": reasons, "manual_review": bool(reasons)}


def main():
    parser = argparse.ArgumentParser(description="Review one checkpoint change using external evidence.")
    parser.add_argument("--change", nargs=2, metavar=("PARENT", "CANDIDATE"), required=True)
    parser.add_argument("--reviewed", nargs=2, metavar=("PARENT", "CANDIDATE"))
    parser.add_argument("--tested")
    parser.add_argument("--result", metavar="pass|fail")
    report = decide(**vars(parser.parse_args()))
    print(json.dumps(report))
    return int(report["manual_review"])


if __name__ == "__main__":
    raise SystemExit(main())
