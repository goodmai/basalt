#!/usr/bin/env python3
"""Deterministic static verifier for basalt skills & recursive skill-improvement rounds (Python 3.15)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Final, Literal, TypedDict

type CheckStatus = Literal["pass", "fail"]
type MirrorMode = Literal["symlink", "copy", "broken"]

FRONTMATTER_RE: Final[re.Pattern[str]] = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)
TOP_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^([A-Za-z0-9_-]+):[ \t]*(.*)$")
SKILL_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
BLOCK_SCALAR_MARKERS: Final[frozenset[str]] = frozenset({">", ">-", ">+", "|", "|-", "|+"})
YAML_NULL_LITERALS: Final[frozenset[str]] = frozenset({"null", "~"})
YAML_NON_STRING_SCALARS: Final[frozenset[str]] = frozenset({"true", "false", "yes", "no", "on", "off", "[]", "{}"})
BACKTICK_RE: Final[re.Pattern[str]] = re.compile(r"`([^`\n]+)`")
DJ_ID_RE: Final[re.Pattern[str]] = re.compile(r"\bDJ-(\d+)\b")
DJ_RANGE_RE: Final[re.Pattern[str]] = re.compile(r"DJ-1`?\s*(?:\.\.|–|-)\s*`?DJ-(\d+)\b")
SECRET_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("private_key_header", re.compile(r"-----BEGIN" + r" [A-Z ]*PRIVATE KEY-----")),
    ("hf_token", re.compile(r"\bhf_" + r"[A-Za-z0-9]{20,}\b")),
    ("gh_pat", re.compile(r"\bgh[pousr]_" + r"[A-Za-z0-9]{20,}\b")),
)
JOURNAL_ENTRY_CORE_KEYS: Final[frozenset[str]] = frozenset(
    {"timestamp", "stage", "ruleId", "rootCause", "files", "prevention"}
)
JOURNAL_ENTRY_ALL_KEYS: Final[frozenset[str]] = frozenset(
    {"timestamp", "stage", "ruleId", "severity", "title", "files", "problem", "fix", "rootCause", "prevention"}
)
COMPANION_TEXT_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".md", ".py", ".swift", ".sh", ".json", ".jsonl", ".txt", ".yaml", ".yml", ".toml"}
)
REPO_PATH_PREFIXES: Final[tuple[str, ...]] = (
    "Sources/",
    "Tests/",
    "scripts/",
    ".claude/skills/",
    ".agents/skills/",
    "docs/",
    "tools/swift-colab-trainer/",
)
EXACT_REPO_FILES: Final[frozenset[str]] = frozenset({"CONTRIBUTING.md", "AGENTS.md", "CLAUDE.md", "Package.swift"})
PLACEHOLDER_TOKENS: Final[tuple[str, ...]] = ("<", ">", "*", "{", "}", "...", "…", "$")


class SkillAuditResult(TypedDict):
    skill: str
    status: CheckStatus
    claude_path: str
    agents_path: str
    mirror_mode: MirrorMode
    mirror_parity: bool
    frontmatter_valid: bool
    body_bytes: int
    body_lines: int
    bundle_bytes: int
    bundle_files: list[str]
    content_sha256: str
    bundle_sha256: str
    unsafe_paths: list[str]
    broken_paths: list[str]
    unknown_dj_ids: list[str]
    stale_dj_ranges: list[str]
    secret_hits: list[str]
    cycle_detected: bool


class SkillCompareResult(TypedDict):
    audit: SkillAuditResult
    baseline_bytes: int
    byte_delta: int
    accepted_static_gate: bool
    stop_reason: str | None


def _validate_yaml_string_scalar(raw_val: str, *, allow_block: bool) -> str | None:
    stripped = raw_val.strip()
    if not stripped:
        return None
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in ("'", '"'):
        inner = stripped[1:-1].strip()
        return inner if inner else None
    low = stripped.lower()
    if low in YAML_NULL_LITERALS or low in YAML_NON_STRING_SCALARS:
        return None
    if not allow_block:
        try:
            float(stripped)
            return None
        except ValueError:
            pass
    return stripped


def parse_frontmatter_strict(fm_text: str, expected_name: str) -> tuple[bool, list[str]]:
    errors: list[str] = []
    fields: dict[str, tuple[str, bool]] = {}
    lines = fm_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1
            continue
        if line[0] in (" ", "\t"):
            errors.append(f"unexpected_indented_line:{i + 1}")
            i += 1
            continue
        m = TOP_KEY_RE.match(line)
        if m is None:
            errors.append(f"malformed_frontmatter_line:{i + 1}")
            i += 1
            continue
        key, rest = m.group(1), m.group(2).strip()
        if key in fields:
            errors.append(f"duplicate_frontmatter_key:{key}")
        block_lines: list[str] = []
        i += 1
        while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
            if lines[i].strip():
                block_lines.append(lines[i].strip())
            i += 1
        if rest in BLOCK_SCALAR_MARKERS:
            val = " ".join(block_lines).strip()
            fields[key] = (val, True)
        elif rest:
            val = rest if not block_lines else f"{rest} {' '.join(block_lines)}".strip()
            fields[key] = (val, bool(block_lines))
        else:
            val = " ".join(block_lines).strip()
            fields[key] = (val, bool(block_lines))

    raw_name, name_block = fields.get("name", ("", False))
    name_val = _validate_yaml_string_scalar(raw_name, allow_block=name_block)
    raw_desc, desc_block = fields.get("description", ("", False))
    desc_val = _validate_yaml_string_scalar(raw_desc, allow_block=desc_block)
    if name_val is None:
        errors.append("missing_or_invalid_name")
    elif SKILL_NAME_RE.fullmatch(name_val) is None or name_val != expected_name:
        errors.append(f"name_mismatch:{name_val}!={expected_name}")
    if desc_val is None:
        errors.append("missing_or_invalid_description")
    return (len(errors) == 0, errors)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_max_dj_rule(repo_root: Path) -> set[int]:
    dj_script = repo_root / "scripts" / "defect_journal.swift"
    if not dj_script.is_file():
        return set()
    text = dj_script.read_text(encoding="utf-8")
    return {int(m.group(1)) for m in re.finditer(r'id:\s*"DJ-(\d+)"', text)}


def extract_candidate_repo_paths(body: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for m in BACKTICK_RE.finditer(body):
        raw = m.group(1).strip()
        if not raw or " " in raw:
            continue
        if any(tok in raw for tok in PLACEHOLDER_TOKENS):
            continue
        cleaned = raw.split("#", 1)[0].split(":", 1)[0].rstrip(".,;)")
        if not cleaned or cleaned in seen:
            continue
        if cleaned in EXACT_REPO_FILES or any(cleaned.startswith(p) for p in REPO_PATH_PREFIXES):
            seen.add(cleaned)
            found.append(cleaned)
    return found


def _is_journal_entry_dict(obj: dict[object, object]) -> bool:
    keys = {k for k in obj.keys() if isinstance(k, str)}
    if JOURNAL_ENTRY_CORE_KEYS.issubset(keys) and isinstance(obj.get("files"), list):
        return True
    return (
        len(keys & JOURNAL_ENTRY_ALL_KEYS) >= 6
        and "ruleId" in keys
        and "timestamp" in keys
        and isinstance(obj.get("files"), list)
    )


def _contains_nested_journal_entry(root: object) -> bool:
    stack: list[object] = [root]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            if _is_journal_entry_dict(cur):
                return True
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return False


def detect_journal_entry_dump(text: str) -> bool:
    decoder = json.JSONDecoder()
    idx = 0
    limit = len(text)
    while idx < limit:
        brace = text.find("{", idx)
        bracket = text.find("[", idx)
        starts = [pos for pos in (brace, bracket) if pos >= 0]
        if not starts:
            break
        start = min(starts)
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if _contains_nested_journal_entry(obj):
            return True
        idx = max(end, start + 1)
    return False


def scan_text_for_leaks(text: str, rel_label: str) -> list[str]:
    hits: list[str] = []
    for label, pat in SECRET_PATTERNS:
        if pat.search(text) is not None:
            hits.append(f"{rel_label}:{label}")
    if detect_journal_entry_dump(text):
        hits.append(f"{rel_label}:raw_dj_jsonl_dump")
    return hits


def collect_safe_bundle_files(skill_dir: Path) -> tuple[list[tuple[str, bytes]], list[str]]:
    entries: list[tuple[str, bytes]] = []
    unsafe: list[str] = []
    resolved_root = skill_dir.resolve(strict=True)
    candidates = sorted(skill_dir.rglob("*"), key=lambda p: p.relative_to(skill_dir).as_posix())
    for p in candidates:
        rel_parts = p.relative_to(skill_dir).parts
        if "__pycache__" in rel_parts or p.suffix == ".pyc":
            continue
        rel_posix = p.relative_to(skill_dir).as_posix()
        if p.is_symlink():
            unsafe.append(f"symlink:{rel_posix}")
            continue
        if p.is_dir():
            continue
        try:
            resolved_p = p.resolve(strict=True)
        except OSError:
            unsafe.append(f"unresolvable:{rel_posix}")
            continue
        if not resolved_p.is_relative_to(resolved_root):
            unsafe.append(f"outside_skill_dir:{rel_posix}")
            continue
        if not resolved_p.is_file():
            unsafe.append(f"non_regular:{rel_posix}")
            continue
        entries.append((rel_posix, resolved_p.read_bytes()))
    return entries, sorted(unsafe)


def compute_bundle_sha256(entries: list[tuple[str, bytes]]) -> str:
    manifest = [[rel, sha256_bytes(data)] for rel, data in sorted(entries, key=lambda kv: kv[0])]
    payload = json.dumps(manifest, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256_bytes(payload)


def check_mirror_parity(repo_root: Path, skill_name: str) -> tuple[MirrorMode, bool]:
    claude_root = repo_root / ".claude" / "skills"
    agents_root = repo_root / ".agents" / "skills"
    claude_dir = claude_root / skill_name
    agents_dir = agents_root / skill_name
    if not claude_dir.is_dir() or claude_dir.is_symlink():
        return ("broken", False)
    if agents_root.is_symlink():
        try:
            resolved_agents = agents_root.resolve(strict=True)
            resolved_claude = claude_root.resolve(strict=True)
            resolved_repo = repo_root.resolve(strict=True)
            if resolved_agents == resolved_claude and resolved_agents.is_relative_to(resolved_repo):
                return ("symlink", True)
        except OSError:
            return ("broken", False)
        return ("broken", False)
    if not agents_dir.is_dir() or agents_dir.is_symlink():
        return ("broken", False)
    c_entries, c_unsafe = collect_safe_bundle_files(claude_dir)
    a_entries, a_unsafe = collect_safe_bundle_files(agents_dir)
    if c_unsafe or a_unsafe:
        return ("copy", False)
    return ("copy", c_entries == a_entries)


def audit_skill(
    repo_root: Path,
    skill_name: str,
    *,
    known_dj_ids: set[int] | None = None,
    history_hashes: frozenset[str] = frozenset(),
) -> SkillAuditResult:
    claude_dir = repo_root / ".claude" / "skills" / skill_name
    agents_dir = repo_root / ".agents" / "skills" / skill_name
    claude_skill = claude_dir / "SKILL.md"
    agents_skill = agents_dir / "SKILL.md"

    if not claude_skill.is_file() or claude_skill.is_symlink():
        return {
            "skill": skill_name,
            "status": "fail",
            "claude_path": str(claude_skill),
            "agents_path": str(agents_skill),
            "mirror_mode": "broken",
            "mirror_parity": False,
            "frontmatter_valid": False,
            "body_bytes": 0,
            "body_lines": 0,
            "bundle_bytes": 0,
            "bundle_files": [],
            "content_sha256": "",
            "bundle_sha256": "",
            "unsafe_paths": [f"missing_or_symlink:{claude_skill.name}"],
            "broken_paths": [str(claude_skill.relative_to(repo_root))],
            "unknown_dj_ids": [],
            "stale_dj_ranges": [],
            "secret_hits": [],
            "cycle_detected": False,
        }

    bundle_entries, unsafe_paths = collect_safe_bundle_files(claude_dir)
    bundle_sha = compute_bundle_sha256(bundle_entries)
    bundle_bytes = sum(len(data) for _, data in bundle_entries)
    bundle_files = [rel for rel, _ in bundle_entries]

    raw_bytes = claude_skill.read_bytes()
    content_sha = sha256_bytes(raw_bytes)
    text = raw_bytes.decode("utf-8")
    fm_match = FRONTMATTER_RE.match(text)
    frontmatter_valid = False
    body = text
    if fm_match is not None:
        fm_text, body = fm_match.group(1), fm_match.group(2)
        frontmatter_valid, _ = parse_frontmatter_strict(fm_text, skill_name)

    mirror_mode, mirror_ok = check_mirror_parity(repo_root, skill_name)

    subpkg_roots: list[Path] = [repo_root]
    subpkg = repo_root / "tools" / "swift-colab-trainer"
    if "tools/swift-colab-trainer" in body and subpkg.is_dir():
        subpkg_roots.append(subpkg)

    dj_ids = known_dj_ids if known_dj_ids is not None else parse_max_dj_rule(repo_root)
    max_dj = max(dj_ids) if dj_ids else 0

    broken_paths: list[str] = []
    unknown_dj: list[str] = []
    stale_ranges: list[str] = []
    secret_hits: list[str] = []

    for rel, data in bundle_entries:
        suffix = Path(rel).suffix.lower()
        if suffix not in COMPANION_TEXT_SUFFIXES:
            continue
        try:
            file_text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        secret_hits.extend(scan_text_for_leaks(file_text, rel))
        if suffix == ".md":
            scan_body = body if rel == "SKILL.md" else file_text
            for cand in extract_candidate_repo_paths(scan_body):
                if not any((base / cand).exists() for base in subpkg_roots):
                    tag = cand if rel == "SKILL.md" else f"{rel}:{cand}"
                    if tag not in broken_paths:
                        broken_paths.append(tag)
            cited_dj = [int(m.group(1)) for m in DJ_ID_RE.finditer(file_text)]
            if cited_dj:
                if not dj_ids:
                    if "DJ-registry-missing" not in unknown_dj:
                        unknown_dj.append("DJ-registry-missing")
                else:
                    for num in cited_dj:
                        tag = f"DJ-{num}"
                        if num not in dj_ids and tag not in unknown_dj:
                            unknown_dj.append(tag)
                    for m in DJ_RANGE_RE.finditer(file_text):
                        hi = int(m.group(1))
                        if hi < max_dj:
                            rng = f"DJ-1..DJ-{hi} (live max DJ-{max_dj})"
                            if rng not in stale_ranges:
                                stale_ranges.append(rng)

    cycle = bundle_sha in history_hashes
    ok = (
        mirror_ok
        and frontmatter_valid
        and not unsafe_paths
        and not broken_paths
        and not unknown_dj
        and not secret_hits
        and not cycle
    )
    return {
        "skill": skill_name,
        "status": "pass" if ok else "fail",
        "claude_path": str(claude_skill.relative_to(repo_root)),
        "agents_path": str(agents_skill.relative_to(repo_root)),
        "mirror_mode": mirror_mode,
        "mirror_parity": mirror_ok,
        "frontmatter_valid": frontmatter_valid,
        "body_bytes": len(body.encode("utf-8")),
        "body_lines": len(body.splitlines()),
        "bundle_bytes": bundle_bytes,
        "bundle_files": bundle_files,
        "content_sha256": content_sha,
        "bundle_sha256": bundle_sha,
        "unsafe_paths": sorted(unsafe_paths),
        "broken_paths": sorted(broken_paths),
        "unknown_dj_ids": sorted(unknown_dj),
        "stale_dj_ranges": sorted(stale_ranges),
        "secret_hits": sorted(secret_hits),
        "cycle_detected": cycle,
    }


def compare_skill(
    repo_root: Path,
    skill_name: str,
    *,
    baseline_bytes: int,
    history_hashes: frozenset[str],
) -> SkillCompareResult:
    res = audit_skill(repo_root, skill_name, history_hashes=history_hashes)
    delta = res["body_bytes"] - baseline_bytes
    stop_reason: str | None = None
    if res["cycle_detected"]:
        stop_reason = "repeated_bundle_sha256_cycle"
    elif res["status"] != "pass":
        stop_reason = "static_integrity_failed"
    return {
        "audit": res,
        "baseline_bytes": baseline_bytes,
        "byte_delta": delta,
        "accepted_static_gate": res["status"] == "pass" and not res["cycle_detected"],
        "stop_reason": stop_reason,
    }


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="skill_ri_selftest_") as td:
        root = Path(td)
        (root / "scripts").mkdir(parents=True)
        (root / "scripts" / "defect_journal.swift").write_text(
            'Rule(id: "DJ-1")\nRule(id: "DJ-2")\nRule(id: "DJ-3")\n', encoding="utf-8"
        )
        (root / "CONTRIBUTING.md").write_text("# Contributing\n", encoding="utf-8")

        good_text = (
            "---\nname: demo-skill\ndescription: Demo skill for testing.\n---\n\n"
            "See `CONTRIBUTING.md` and `DJ-1..DJ-3`.\n"
        )
        for base in (".claude", ".agents"):
            d = root / base / "skills" / "demo-skill"
            d.mkdir(parents=True)
            (d / "SKILL.md").write_text(good_text, encoding="utf-8")
            (d / "helper.py").write_text("x = 1\n", encoding="utf-8")

        # 1. Copy-mode clean bundle
        ok_res = audit_skill(root, "demo-skill")
        assert ok_res["status"] == "pass", f"Expected pass: {ok_res}"
        assert ok_res["mirror_mode"] == "copy" and ok_res["mirror_parity"] is True
        assert ok_res["bundle_files"] == ["SKILL.md", "helper.py"]
        assert ok_res["stale_dj_ranges"] == []

        # 2. Symlink-mode parity (.agents/skills -> ../.claude/skills)
        sym_root = Path(td) / "sym_repo"
        (sym_root / "scripts").mkdir(parents=True)
        (sym_root / "scripts" / "defect_journal.swift").write_text('Rule(id: "DJ-1")\n', encoding="utf-8")
        (sym_root / "CONTRIBUTING.md").write_text("# Contributing\n", encoding="utf-8")
        (sym_root / ".claude" / "skills" / "demo-skill").mkdir(parents=True)
        (sym_root / ".claude" / "skills" / "demo-skill" / "SKILL.md").write_text(
            good_text.replace("DJ-1..DJ-3", "DJ-1"), encoding="utf-8"
        )
        (sym_root / ".agents").mkdir(parents=True)
        (sym_root / ".agents" / "skills").symlink_to("../.claude/skills")
        sym_res = audit_skill(sym_root, "demo-skill")
        assert sym_res["status"] == "pass" and sym_res["mirror_mode"] == "symlink" and sym_res["mirror_parity"] is True

        # 3. Bundle-SHA cycle detection on unchanged bundle
        cyc = compare_skill(
            root,
            "demo-skill",
            baseline_bytes=ok_res["body_bytes"],
            history_hashes=frozenset({ok_res["bundle_sha256"]}),
        )
        assert cyc["audit"]["cycle_detected"] is True
        assert cyc["accepted_static_gate"] is False
        assert cyc["stop_reason"] == "repeated_bundle_sha256_cycle"

        # 4. Companion-only edit changes bundle_sha256 (does NOT falsely trip cycle!)
        for base in (".claude", ".agents"):
            (root / base / "skills" / "demo-skill" / "helper.py").write_text("x = 2\n", encoding="utf-8")
        comp_fix = compare_skill(
            root,
            "demo-skill",
            baseline_bytes=ok_res["body_bytes"],
            history_hashes=frozenset({ok_res["bundle_sha256"]}),
        )
        assert comp_fix["audit"]["bundle_sha256"] != ok_res["bundle_sha256"]
        assert comp_fix["audit"]["cycle_detected"] is False
        assert comp_fix["accepted_static_gate"] is True

        # 5. Structural JournalEntry leak caught across key orders (sorted commit/files AND timestamp-first)
        synthetic_entry: dict[str, object] = {
            "timestamp": "2027-01-02T00:00:00Z",
            "stage": "audit",
            "ruleId": "DJ-2",
            "severity": "p1",
            "title": "Synthetic title",
            "files": ["Sources/Example.swift"],
            "problem": "Synthetic problem",
            "fix": "Synthetic fix",
            "rootCause": "Synthetic root cause",
            "prevention": "Synthetic prevention",
            "commit": "0000000",
        }
        sorted_line = json.dumps(synthetic_entry, sort_keys=True)
        unsorted_line = json.dumps(synthetic_entry, sort_keys=False)
        assert sorted_line.startswith('{"commit":')
        assert detect_journal_entry_dump(f"prefix\n{sorted_line}\nsuffix") is True
        assert detect_journal_entry_dump(unsorted_line) is True
        assert detect_journal_entry_dump(json.dumps({"entry": synthetic_entry}, sort_keys=True)) is True
        assert detect_journal_entry_dump(json.dumps({"outer": [synthetic_entry]}, sort_keys=True)) is True
        assert detect_journal_entry_dump('{"status": "ok", "count": 3}') is False

        # 6. Companion-only JournalEntry leak + companion broken markdown ref caught
        for base in (".claude", ".agents"):
            (root / base / "skills" / "demo-skill" / "helper.py").write_text(
                f"LEAK = {sorted_line!r}\n", encoding="utf-8"
            )
            (root / base / "skills" / "demo-skill" / "NOTES.md").write_text(
                "See `Sources/MissingCompanionRef.swift`.\n", encoding="utf-8"
            )
        comp_leak = audit_skill(root, "demo-skill")
        assert comp_leak["status"] == "fail"
        assert "helper.py:raw_dj_jsonl_dump" in comp_leak["secret_hits"]
        assert "NOTES.md:Sources/MissingCompanionRef.swift" in comp_leak["broken_paths"]

        # 7. Out-of-tree companion symlink rejected cleanly without following
        outside = Path(td) / "secret_outside.txt"
        outside.write_text("do-not-read\n", encoding="utf-8")
        (root / ".claude" / "skills" / "demo-skill" / "helper.py").write_text("x = 2\n", encoding="utf-8")
        (root / ".claude" / "skills" / "demo-skill" / "NOTES.md").unlink()
        (root / ".agents" / "skills" / "demo-skill" / "NOTES.md").unlink()
        (root / ".claude" / "skills" / "demo-skill" / "escape.md").symlink_to(outside)
        sym_escape = audit_skill(root, "demo-skill")
        assert sym_escape["status"] == "fail"
        assert "symlink:escape.md" in sym_escape["unsafe_paths"]
        (root / ".claude" / "skills" / "demo-skill" / "escape.md").unlink()

        # 8. Mirror drift detection
        (root / ".agents" / "skills" / "demo-skill" / "SKILL.md").write_text(good_text + "\n", encoding="utf-8")
        drift = audit_skill(root, "demo-skill")
        assert drift["mirror_parity"] is False and drift["status"] == "fail"

        # 9. Broken path, unknown DJ id, stale range, and SKILL.md JournalEntry dump
        bad_text = (
            "---\nname: demo-skill\ndescription: Demo\n---\n\n"
            "Broken `Sources/DoesNotExist.swift`, bad `DJ-99`, stale `DJ-1..DJ-2`,\n"
            f"{sorted_line}\n"
        )
        for base in (".claude", ".agents"):
            (root / base / "skills" / "demo-skill" / "SKILL.md").write_text(bad_text, encoding="utf-8")
        bad = audit_skill(root, "demo-skill")
        assert bad["status"] == "fail"
        assert "Sources/DoesNotExist.swift" in bad["broken_paths"]
        assert "DJ-99" in bad["unknown_dj_ids"]
        assert bad["stale_dj_ranges"] == ["DJ-1..DJ-2 (live max DJ-3)"]
        assert "SKILL.md:raw_dj_jsonl_dump" in bad["secret_hits"]

        # 10. Frontmatter M1: duplicate keys, null/non-string/quoted-whitespace description, and valid optional metadata
        dup_ok, dup_errs = parse_frontmatter_strict(
            "name: demo-skill\nname: demo-skill\ndescription: ok", "demo-skill"
        )
        assert not dup_ok and "duplicate_frontmatter_key:name" in dup_errs
        empty_desc_ok, empty_desc_errs = parse_frontmatter_strict(
            "name: demo-skill\ndescription:\nlicense: MIT", "demo-skill"
        )
        assert not empty_desc_ok and "missing_or_invalid_description" in empty_desc_errs
        for bad_desc in ("null", "~", "NULL", '""', "'   '", '"   "', "true", "123", "[]", "{}"):
            bad_d_ok, _ = parse_frontmatter_strict(f"name: demo-skill\ndescription: {bad_desc}", "demo-skill")
            assert not bad_d_ok, f"Should reject description: {bad_desc}"
        opt_ok, opt_errs = parse_frontmatter_strict(
            "name: demo-skill\ndescription: >-\n  Folded summary.\nlicense: MIT\nmetadata:\n  owner: basalt",
            "demo-skill",
        )
        assert opt_ok and not opt_errs
        lit_ok, lit_errs = parse_frontmatter_strict(
            "name: demo-skill\ndescription: |\n  Literal line one.\n  Literal line two.",
            "demo-skill",
        )
        assert lit_ok and not lit_errs

        # 11. M2: missing DJ registry fails closed when DJ-* is cited
        no_reg = Path(td) / "no_reg_repo"
        (no_reg / ".claude" / "skills" / "demo-skill").mkdir(parents=True)
        (no_reg / ".claude" / "skills" / "demo-skill" / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: Cites DJ rule.\n---\n\nSee `DJ-99`.\n", encoding="utf-8"
        )
        (no_reg / ".agents").mkdir(parents=True)
        (no_reg / ".agents" / "skills").symlink_to("../.claude/skills")
        no_reg_res = audit_skill(no_reg, "demo-skill")
        assert no_reg_res["status"] == "fail" and "DJ-registry-missing" in no_reg_res["unknown_dj_ids"]

        # 12. M2: audit --all fails closed on empty skills dir and unmapped folders without SKILL.md
        empty_repo = Path(td) / "empty_repo"
        (empty_repo / ".claude" / "skills").mkdir(parents=True)
        assert main(["audit", "--repo-root", str(empty_repo), "--all"]) == 1
        (empty_repo / ".claude" / "skills" / "orphan-folder").mkdir(parents=True)
        assert main(["audit", "--repo-root", str(empty_repo), "--all"]) == 1

    print("VERIFY_SKILL_INTEGRITY_SELF_TEST_PASS checks=15")
    return 0


def discover_all_skill_dirs(repo_root: Path) -> list[str]:
    skills_dir = repo_root / ".claude" / "skills"
    if not skills_dir.is_dir():
        return []
    return sorted(
        p.name
        for p in skills_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify basalt skill integrity, mirrors, paths, DJ IDs, and cycles.")
    parser.add_argument("--self-test", action="store_true")
    sub = parser.add_subparsers(dest="cmd")

    p_audit = sub.add_parser("audit")
    p_audit.add_argument("--repo-root", type=Path, default=Path("."))
    p_audit.add_argument("--skill", type=str)
    p_audit.add_argument("--all", action="store_true")
    p_audit.add_argument("--json", action="store_true")

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--repo-root", type=Path, default=Path("."))
    p_cmp.add_argument("--skill", type=str, required=True)
    p_cmp.add_argument("--baseline-bytes", type=int, required=True)
    p_cmp.add_argument("--history-hashes", type=str, default="")
    p_cmp.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.cmd == "audit":
        root = args.repo_root.resolve()
        dj_ids = parse_max_dj_rule(root)
        names: list[str]
        if args.all:
            names = discover_all_skill_dirs(root)
            if not names:
                if args.json:
                    print(json.dumps({"error": "no_skills_discovered", "results": []}, indent=2, sort_keys=True))
                else:
                    print("FAIL no_skills_discovered under .claude/skills")
                return 1
        elif args.skill:
            names = [args.skill]
        else:
            parser.error("Provide --skill <name> or --all")
        results = [audit_skill(root, n, known_dj_ids=dj_ids) for n in names]
        if args.json:
            print(json.dumps(results, indent=2, sort_keys=True))
        else:
            for r in results:
                print(
                    f"{r['status'].upper():4s} {r['skill']:28s} bytes={r['body_bytes']:5d} "
                    f"bundle={r['bundle_bytes']:6d} files={len(r['bundle_files']):2d} "
                    f"mirror={r['mirror_mode']}:{r['mirror_parity']} unsafe={len(r['unsafe_paths'])} "
                    f"broken={len(r['broken_paths'])} unknown_dj={len(r['unknown_dj_ids'])} "
                    f"stale_dj={len(r['stale_dj_ranges'])} secrets={len(r['secret_hits'])}"
                )
        return 0 if all(r["status"] == "pass" for r in results) else 1

    if args.cmd == "compare":
        root = args.repo_root.resolve()
        hist = frozenset(h.strip() for h in args.history_hashes.split(",") if h.strip())
        res = compare_skill(root, args.skill, baseline_bytes=args.baseline_bytes, history_hashes=hist)
        if args.json:
            print(json.dumps(res, indent=2, sort_keys=True))
        else:
            a = res["audit"]
            print(
                f"{'ACCEPT' if res['accepted_static_gate'] else 'REJECT'} {a['skill']} "
                f"bytes={a['body_bytes']} (delta={res['byte_delta']:+d}) "
                f"bundle_sha={a['bundle_sha256'][:12]} stop={res['stop_reason']}"
            )
        return 0 if res["accepted_static_gate"] else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
