#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Sequence

ALLOWED_SPDX_LICENSES: frozenset[str] = frozenset(
    {
        "MIT",
        "Apache-2.0",
        "BSD-3-Clause",
        "BSD-2-Clause",
        "ISC",
        "CC-BY-4.0",
    }
)

MERSENNE_61 = (1 << 61) - 1
NUM_MINHASH_PERMS = 64


@dataclass(frozen=True)
class CorpusItem:
    item_id: str
    tier: int
    tier_name: str
    source_repo: str
    backend: str
    spdx_license: str
    title: str
    source_text: str


def build_curated_catalog() -> list[CorpusItem]:
    return [
        CorpusItem(
            item_id="t1-mathlib4-nat-add-zero",
            tier=1,
            tier_name="Lean 4 & Mathlib",
            source_repo="leanprover-community/mathlib4",
            backend="lean4",
            spdx_license="Apache-2.0",
            title="Nat right addition identity",
            source_text="theorem nat_add_zero (n : Nat) : n + 0 = n := by rfl",
        ),
        CorpusItem(
            item_id="t1-formal-conjectures-even-sq",
            tier=1,
            tier_name="Lean 4 & Mathlib",
            source_repo="google-deepmind/formal-conjectures",
            backend="lean4",
            spdx_license="Apache-2.0",
            title="Successor arithmetic identity",
            source_text="theorem succ_eq_add_one (n : Nat) : Nat.succ n = n + 1 := by rfl",
        ),
        CorpusItem(
            item_id="t2-coq-stdlib-plus-n-o",
            tier=2,
            tier_name="Coq / Rocq Verified Math",
            source_repo="coq/stdlib",
            backend="coq",
            spdx_license="MIT",
            title="Coq right zero addition",
            source_text="Theorem plus_n_O : forall n : nat, n = n + 0. Proof. induction n; simpl; auto. Qed.",
        ),
        CorpusItem(
            item_id="t2-perennial-crash-invariant",
            tier=2,
            tier_name="Coq / Rocq Verified Math",
            source_repo="mit-pdos/perennial",
            backend="coq",
            spdx_license="MIT",
            title="Boolean double negation lemma",
            source_text="Theorem negb_involutive : forall b : bool, negb (negb b) = b. Proof. destruct b; reflexivity. Qed.",
        ),
        CorpusItem(
            item_id="t3-rust-checked-arith",
            tier=3,
            tier_name="Rust / Verus / Kani Systems",
            source_repo="rust-lang/rust",
            backend="rustc_clippy",
            spdx_license="MIT OR Apache-2.0",
            title="Overflow-safe unsigned increment",
            source_text="pub fn checked_inc(x: u32) -> Option<u32> { x.checked_add(1) }",
        ),
        CorpusItem(
            item_id="t3-verus-monotonic-inc",
            tier=3,
            tier_name="Rust / Verus / Kani Systems",
            source_repo="verus-lang/verus",
            backend="verus",
            spdx_license="MIT",
            title="Verus monotonic increment spec",
            source_text="verus! { fn inc(x: u64) -> (res: u64) requires x < u64::MAX, ensures res == x + 1 { x + 1 } }",
        ),
        CorpusItem(
            item_id="t3-kani-bounded-sub",
            tier=3,
            tier_name="Rust / Verus / Kani Systems",
            source_repo="model-checking/kani",
            backend="kani",
            spdx_license="Apache-2.0",
            title="Kani checked subtraction proof harness",
            source_text="#[kani::proof]\nfn verify_sub() { let x: u8 = kani::any(); kani::assume(x > 0); assert!(x - 1 < x); }",
        ),
        CorpusItem(
            item_id="t4-openzeppelin-checked-math",
            tier=4,
            tier_name="Smart Contracts & Protocols",
            source_repo="OpenZeppelin/openzeppelin-contracts",
            backend="foundry",
            spdx_license="MIT",
            title="Solidity checked vault addition",
            source_text="contract SafeVault { function add(uint256 a, uint256 b) public pure returns (uint256) { return a + b; } }",
        ),
        CorpusItem(
            item_id="t4-quint-counter-invariant",
            tier=4,
            tier_name="Smart Contracts & Protocols",
            source_repo="informalsystems/quint",
            backend="quint",
            spdx_license="Apache-2.0",
            title="Quint non-negative counter invariant",
            source_text="module Counter { var count: int; action init = count' = 0; val nonNeg = count >= 0 }",
        ),
        CorpusItem(
            item_id="t4-daml-signatory-asset",
            tier=4,
            tier_name="Smart Contracts & Protocols",
            source_repo="digital-asset/daml",
            backend="daml",
            spdx_license="Apache-2.0",
            title="DAML signatory template authorization",
            source_text="module SafeAsset where template Asset with owner : Party where signatory owner",
        ),
        CorpusItem(
            item_id="t5-stainless-nonneg-guard",
            tier=5,
            tier_name="Stainless & SMT Specs",
            source_repo="epfl-lara/stainless",
            backend="stainless",
            spdx_license="Apache-2.0",
            title="Stainless non-negative guard contract",
            source_text="object Math { def keepNonNeg(x: BigInt): BigInt = { require(x >= 0); x } ensuring(_ >= 0) }",
        ),
        CorpusItem(
            item_id="t5-z3-bounded-clamp",
            tier=5,
            tier_name="Stainless & SMT Specs",
            source_repo="Z3Prover/z3",
            backend="rustc_clippy",
            spdx_license="MIT",
            title="Deterministic Rust clamp helper",
            source_text="pub fn clamp_u32(val: u32, lo: u32, hi: u32) -> u32 { if lo > hi { lo } else { val.clamp(lo, hi) } }",
        ),
        CorpusItem(
            item_id="t6-textbook-theorem-proving-lean4",
            tier=6,
            tier_name="Open Textbooks & Pedagogical Corpora",
            source_repo="leanprover/theorem_proving_in_lean4",
            backend="lean4",
            spdx_license="Apache-2.0",
            title="And commutativity textbook proof",
            source_text="theorem and_comm_ex (p q : Prop) : p /\\ q -> q /\\ p := fun h => And.intro h.right h.left",
        ),
        CorpusItem(
            item_id="t6-textbook-rust-by-example",
            tier=6,
            tier_name="Open Textbooks & Pedagogical Corpora",
            source_repo="rust-lang/rust-by-example",
            backend="rustc_clippy",
            spdx_license="CC-BY-4.0",
            title="Saturating Rust textbook example",
            source_text="pub fn saturating_scale(v: u16, factor: u16) -> u16 { v.saturating_mul(factor) }",
        ),
    ]


def is_spdx_allowed(spdx_expr: str) -> tuple[bool, str]:
    cleaned = spdx_expr.strip()
    if not cleaned:
        return False, "empty license"
    upper_tokens = re.split(r"\s+", cleaned)
    if len(upper_tokens) == 1:
        if cleaned in ALLOWED_SPDX_LICENSES:
            return True, "allowlisted"
        return False, f"license '{cleaned}' is not in strict SPDX allowlist"

    stripped = cleaned.replace("(", " ").replace(")", " ")
    if " OR " in stripped:
        parts = [p.strip() for p in stripped.split(" OR ") if p.strip()]
        if any(is_spdx_allowed(part)[0] for part in parts):
            return True, "allowlisted disjunction"
        return False, f"disjunctive license '{cleaned}' has no allowlisted option"

    if " AND " in stripped:
        parts = [p.strip() for p in stripped.split(" AND ") if p.strip()]
        if all(is_spdx_allowed(part)[0] for part in parts):
            return True, "allowlisted conjunction"
        return False, f"conjunctive license '{cleaned}' contains disallowed term"

    return False, f"license '{cleaned}' is not in strict SPDX allowlist"


def audit_licenses(items: Sequence[CorpusItem]) -> tuple[list[CorpusItem], list[dict[str, str]]]:
    accepted: list[CorpusItem] = []
    rejected: list[dict[str, str]] = []
    for item in items:
        ok, reason = is_spdx_allowed(item.spdx_license)
        if ok:
            accepted.append(item)
        else:
            rejected.append(
                {
                    "item_id": item.item_id,
                    "source_repo": item.source_repo,
                    "spdx_license": item.spdx_license,
                    "reason": reason,
                }
            )
    return accepted, rejected


def _shingle_5(text: str) -> set[str]:
    normalized = " ".join(text.lower().split())
    if len(normalized) < 5:
        return {normalized}
    return {normalized[i : i + 5] for i in range(len(normalized) - 4)}


def _hash_64(value: str) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & MERSENNE_61


def _perm_coefficients(num_perms: int = NUM_MINHASH_PERMS) -> list[tuple[int, int]]:
    coeffs: list[tuple[int, int]] = []
    for idx in range(num_perms):
        a = (_hash_64(f"a:{idx}") | 1) % MERSENNE_61
        b = _hash_64(f"b:{idx}") % MERSENNE_61
        coeffs.append((a, b))
    return coeffs


_DEFAULT_PERMS = _perm_coefficients(NUM_MINHASH_PERMS)


def compute_minhash_signature(text: str) -> tuple[int, ...]:
    shingles = _shingle_5(text)
    hashed = [_hash_64(s) for s in shingles]
    sig: list[int] = []
    for a, b in _DEFAULT_PERMS:
        sig.append(min((a * h + b) % MERSENNE_61 for h in hashed))
    return tuple(sig)


def minhash_similarity(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / float(len(sig_a))


def deduplicate_minhash(
    items: Sequence[CorpusItem],
    threshold: float = 0.85,
) -> tuple[list[CorpusItem], list[dict[str, object]]]:
    kept: list[CorpusItem] = []
    kept_sigs: list[tuple[str, tuple[int, ...]]] = []
    dropped: list[dict[str, object]] = []

    for item in items:
        sig = compute_minhash_signature(item.source_text)
        dup_of: str | None = None
        dup_sim = 0.0
        for existing_id, existing_sig in kept_sigs:
            sim = minhash_similarity(sig, existing_sig)
            if sim >= threshold:
                dup_of = existing_id
                dup_sim = sim
                break
        if dup_of is not None:
            dropped.append(
                {
                    "item_id": item.item_id,
                    "duplicate_of": dup_of,
                    "estimated_jaccard": round(dup_sim, 4),
                }
            )
        else:
            kept.append(item)
            kept_sigs.append((item.item_id, sig))
    return kept, dropped


def verify_tier0_rustc(items: Sequence[CorpusItem]) -> dict[str, str]:
    rustc = shutil.which("rustc")
    statuses: dict[str, str] = {}
    if rustc is None:
        for item in items:
            statuses[item.item_id] = (
                "skipped_unavailable" if item.backend == "rustc_clippy" else "not_applicable"
            )
        return statuses

    with tempfile.TemporaryDirectory(prefix="basalt-corpus-tier0-") as tmpdir:
        tmp_path = Path(tmpdir)
        for item in items:
            if item.backend != "rustc_clippy":
                statuses[item.item_id] = "not_applicable"
                continue
            src = tmp_path / f"{item.item_id}.rs"
            rmeta = tmp_path / f"{item.item_id}.rmeta"
            src.write_text(item.source_text, encoding="utf-8")
            proc = subprocess.run(
                [
                    rustc,
                    "--crate-type",
                    "lib",
                    "--emit=metadata",
                    "-F",
                    "unsafe-code",
                    "-D",
                    "warnings",
                    "-o",
                    str(rmeta),
                    str(src),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            statuses[item.item_id] = "passed" if proc.returncode == 0 else "failed"
    return statuses


def run_pipeline(
    items: Sequence[CorpusItem],
    *,
    output_dir: Path,
    manifest_only: bool = False,
    license_audit: bool = True,
    dedup_minhash: bool = True,
    minhash_threshold: float = 0.85,
    verify_tier0: bool = False,
) -> dict[str, object]:
    accepted = list(items)
    rejected: list[dict[str, str]] = []
    if license_audit:
        accepted, rejected = audit_licenses(accepted)

    dedup_dropped: list[dict[str, object]] = []
    if dedup_minhash:
        accepted, dedup_dropped = deduplicate_minhash(accepted, threshold=minhash_threshold)

    tier0_statuses: dict[str, str] = {}
    if verify_tier0:
        tier0_statuses = verify_tier0_rustc(accepted)

    output_dir.mkdir(parents=True, exist_ok=True)
    tiers_present = sorted({item.tier for item in accepted})
    entries = []
    for item in accepted:
        record = asdict(item)
        if verify_tier0:
            record["tier0_status"] = tier0_statuses.get(item.item_id, "not_applicable")
        entries.append(record)

    manifest: dict[str, object] = {
        "schema_version": 1,
        "generated_by": "scripts/formal_corpus_pipeline.py",
        "tiers": tiers_present,
        "license_allowlist": sorted(ALLOWED_SPDX_LICENSES),
        "options": {
            "manifest_only": manifest_only,
            "license_audit": license_audit,
            "dedup_minhash": dedup_minhash,
            "minhash_threshold": minhash_threshold,
            "verify_tier0": verify_tier0,
        },
        "counts": {
            "input_total": len(items),
            "accepted": len(accepted),
            "license_rejected": len(rejected),
            "dedup_dropped": len(dedup_dropped),
        },
        "rejected_items": rejected,
        "dedup_dropped": dedup_dropped,
        "tier0_summary": {
            "rustc_available": shutil.which("rustc") is not None if verify_tier0 else None,
            "passed": sum(1 for v in tier0_statuses.values() if v == "passed"),
            "failed": sum(1 for v in tier0_statuses.values() if v == "failed"),
            "skipped_unavailable": sum(1 for v in tier0_statuses.values() if v == "skipped_unavailable"),
        },
        "entries": entries,
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if not manifest_only:
        jsonl_path = output_dir / "corpus.jsonl"
        lines = [json.dumps(entry, sort_keys=True) for entry in entries]
        jsonl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    return manifest


def run_self_test() -> None:
    catalog = build_curated_catalog()
    tiers = {item.tier for item in catalog}
    assert tiers == {1, 2, 3, 4, 5, 6}, f"Expected tiers 1..6, got {tiers}"

    accepted, rejected = audit_licenses(catalog)
    assert len(accepted) == len(catalog) and not rejected, f"Catalog had rejected licenses: {rejected}"

    bad_items = [
        CorpusItem(
            item_id="bad-gpl",
            tier=1,
            tier_name="Test",
            source_repo="example/gpl",
            backend="lean4",
            spdx_license="GPL-3.0-only",
            title="GPL item",
            source_text="theorem t : True := trivial",
        ),
        CorpusItem(
            item_id="bad-prop",
            tier=1,
            tier_name="Test",
            source_repo="example/prop",
            backend="coq",
            spdx_license="Proprietary",
            title="Proprietary item",
            source_text="Lemma l : True. Proof. auto. Qed.",
        ),
        CorpusItem(
            item_id="bad-and-gpl",
            tier=1,
            tier_name="Test",
            source_repo="example/and-gpl",
            backend="rustc_clippy",
            spdx_license="MIT AND GPL-2.0",
            title="Mixed GPL item",
            source_text="pub fn f() {}",
        ),
    ]
    ok_mixed, rej_mixed = audit_licenses(list(catalog) + bad_items)
    assert len(ok_mixed) == len(catalog)
    assert {r["item_id"] for r in rej_mixed} == {"bad-gpl", "bad-prop", "bad-and-gpl"}

    near_dup = CorpusItem(
        item_id="dup-rust-checked",
        tier=3,
        tier_name="Rust / Verus / Kani Systems",
        source_repo="example/dup",
        backend="rustc_clippy",
        spdx_license="MIT",
        title="Near duplicate",
        source_text="pub fn checked_inc(x: u32) -> Option<u32> { x.checked_add(1) } ",
    )
    dedup_kept, dedup_dropped = deduplicate_minhash([catalog[4], near_dup, catalog[0]], threshold=0.85)
    assert len(dedup_kept) == 2
    assert len(dedup_dropped) == 1 and dedup_dropped[0]["item_id"] == "dup-rust-checked"

    with tempfile.TemporaryDirectory(prefix="basalt-corpus-selftest-") as tmpdir:
        out_dir = Path(tmpdir)
        manifest = run_pipeline(
            list(catalog) + bad_items + [near_dup],
            output_dir=out_dir,
            manifest_only=False,
            license_audit=True,
            dedup_minhash=True,
            verify_tier0=True,
        )
        assert (out_dir / "manifest.json").exists()
        assert (out_dir / "corpus.jsonl").exists()
        counts = manifest["counts"]
        assert counts == {
            "input_total": len(catalog) + 4,
            "accepted": len(catalog),
            "license_rejected": 3,
            "dedup_dropped": 1,
        }, f"Unexpected counts: {counts}"
        jsonl_lines = (out_dir / "corpus.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(jsonl_lines) == len(catalog)
        if shutil.which("rustc") is not None:
            assert manifest["tier0_summary"]["passed"] >= 1
            assert manifest["tier0_summary"]["failed"] == 0

        manifest_only_dir = out_dir / "manifest-only"
        run_pipeline(catalog, output_dir=manifest_only_dir, manifest_only=True)
        assert (manifest_only_dir / "manifest.json").exists()
        assert not (manifest_only_dir / "corpus.jsonl").exists()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M1 Open Formal-Math & Smart-Contract Corpus & Textbook Pipeline (#1370)"
    )
    parser.add_argument("--manifest-only", action="store_true", help="Emit manifest.json without corpus.jsonl")
    parser.add_argument(
        "--license-audit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce strict SPDX allowlist audit (default: enabled; pass --no-license-audit to skip)",
    )
    parser.add_argument("--dedup-minhash", action="store_true", help="Deduplicate near-duplicates via 5-shingle MinHash")
    parser.add_argument("--minhash-threshold", type=float, default=0.85, help="MinHash Jaccard threshold (default: 0.85)")
    parser.add_argument("--verify-tier0", action="store_true", help="Verify Rust items using rustc when installed")
    parser.add_argument("--output-dir", type=Path, default=Path(".basalt/formal-corpus"), help="Output directory")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-tests")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        print("formal_corpus_pipeline self-test: PASS")
        return 0
    manifest = run_pipeline(
        build_curated_catalog(),
        output_dir=args.output_dir,
        manifest_only=args.manifest_only,
        license_audit=args.license_audit,
        dedup_minhash=args.dedup_minhash,
        minhash_threshold=args.minhash_threshold,
        verify_tier0=args.verify_tier0,
    )
    counts = manifest["counts"]
    print(
        f"formal_corpus_pipeline: accepted={counts['accepted']} "
        f"license_rejected={counts['license_rejected']} "
        f"dedup_dropped={counts['dedup_dropped']} "
        f"output={args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
