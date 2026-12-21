import Darwin
import Foundation
import Testing
@testable import BasaltBench
@testable import BasaltCLI
@testable import BasaltCore

private enum LeanCorpusTestFixture {
    static func makeTempDir(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func writeText(_ text: String, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: url)
    }
}

@Suite("Frontier Math Lean 4 Corpus Parsing & Hygiene (#1666)")
struct FrontierMathLeanCorpusParsingTests {
    @Test("Pairs Anthropic formal-math Challenge.lean and Solution.lean with formalization.yaml and comparator JSON")
    func anthropicPairedChallengeSolutionBuild() throws {
        let dir = try LeanCorpusTestFixture.makeTempDir(prefix: "lean-anthropic")
        defer { try? FileManager.default.removeItem(at: dir) }
        let proj = dir.appendingPathComponent("palomar_01", isDirectory: true)
        try LeanCorpusTestFixture.writeText("id: palomar-01\nname: ModularLift\nproblem: Prove modular lift\nstatus: verified\n", to: proj.appendingPathComponent("formalization.yaml"))
        try LeanCorpusTestFixture.writeText("import Mathlib\n\nopen Nat\n\ntheorem modular_lift (n : Nat) : n + 0 = n := by\n  sorry\n", to: proj.appendingPathComponent("Challenge.lean"))
        try LeanCorpusTestFixture.writeText("import Mathlib\n\nopen Nat\n\nlemma helper_zero (n : Nat) : n + 0 = n := by\n  rfl\n\ntheorem modular_lift (n : Nat) : n + 0 = n := by\n  exact helper_zero n\n", to: proj.appendingPathComponent("Solution.lean"))
        try LeanCorpusTestFixture.writeText(#"{"passed": true, "summary": "exact match"}"#, to: proj.appendingPathComponent("comparator.json"))
        var options = LeanCorpusBuildOptions(repoID: "anthropic-formal-math", includeConjectures: true, emitVerificationManifest: true)
        options.commitSHA = "abc123def456"
        let result = try FrontierMathLeanCorpusBuilder.build(at: dir, options: options)
        #expect(result.stats.pairedProjects == 1 && result.stats.sftRecords == 1 && result.stats.rlvrRecords == 0)
        #expect(result.stats.spdxLicense == "Apache-2.0")
        let rec = try #require(result.records.first)
        #expect(rec.track == .verifiedProofSFT && rec.name == "modular_lift")
        #expect(rec.statement == "theorem modular_lift (n : Nat) : n + 0 = n")
        #expect(rec.proof == "by\n  exact helper_zero n")
        #expect(rec.imports == ["import Mathlib"] && rec.context.contains("helper_zero"))
        #expect(rec.provenance.repoID == "anthropic-formal-math" && rec.provenance.repo == "anthropics/formal-math")
        #expect(rec.provenance.relativePath == "palomar_01/Solution.lean" && rec.provenance.commitSHA == "abc123def456")
        #expect(rec.problemFamilyGroup == "anthropics/formal-math::palomar-01" && rec.comparatorPassed == true && !rec.hasSorry)
        let cmd = try #require(result.verificationManifest.first)
        #expect(cmd.backend == .lean4 && cmd.executable == "lean" && cmd.arguments == ["palomar_01/Solution.lean"])
    }

    @Test("Rejects paired Solution.lean when it depends on a sorry-bearing helper lemma")
    func anthropicPairedSorryHelperRoutesToRLVR() throws {
        let dir = try LeanCorpusTestFixture.makeTempDir(prefix: "lean-paired-sorry-helper")
        defer { try? FileManager.default.removeItem(at: dir) }
        let proj = dir.appendingPathComponent("palomar_02", isDirectory: true)
        try LeanCorpusTestFixture.writeText("theorem target_thm : True := by\n  sorry\n", to: proj.appendingPathComponent("Challenge.lean"))
        try LeanCorpusTestFixture.writeText("lemma bad_helper : True := by\n  sorry\n\ntheorem target_thm : True := by\n  exact bad_helper\n", to: proj.appendingPathComponent("Solution.lean"))
        let sftOnly = try FrontierMathLeanCorpusBuilder.build(at: dir, options: LeanCorpusBuildOptions(repoID: "anthropic-formal-math", includeConjectures: false))
        #expect(sftOnly.stats.sftRecords == 0 && sftOnly.stats.hygieneRejected == 1 && sftOnly.stats.rejectionReasons["sorry"] == 1)
        let withRLVR = try FrontierMathLeanCorpusBuilder.build(at: dir, options: LeanCorpusBuildOptions(repoID: "anthropic-formal-math", includeConjectures: true))
        #expect(withRLVR.stats.sftRecords == 0 && withRLVR.stats.rlvrRecords == 1 && withRLVR.records.first?.proof == nil)
    }

    @Test("Parses Anthropic FLT single-file declarations, ignores comments, strings, nested blocks, and primes")
    func anthropicFLTSingleFileParsing() throws {
        let dir = try LeanCorpusTestFixture.makeTempDir(prefix: "lean-flt")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fltSource = """
            import Mathlib.Algebra.Group.Defs

            namespace FLT

            /- outer /- sorry admit axiom native_decide -/ still comment -/
            -- sorry admit axiom native_decide
            def note : String := "sorry admit axiom native_decide"

            @[simp]
            private theorem flt_prime_step (x' : Nat) (f' : Nat → Nat := id) : f' x' = x' := by
              rfl

            @[simp] lemma flt_char_check : 'a' = 'a' := rfl

            end FLT
            """
        try LeanCorpusTestFixture.writeText(fltSource, to: dir.appendingPathComponent("FLT/Step.lean"))
        let result = try FrontierMathLeanCorpusBuilder.build(at: dir, options: LeanCorpusBuildOptions(repoID: "anthropic-fermats-last-theorem"))
        #expect(result.stats.hygieneRejected == 0 && result.stats.sftRecords == 3)
        #expect(result.records.map(\.kind) == ["def", "theorem", "lemma"])
        #expect(result.records.map(\.name) == ["note", "flt_prime_step", "flt_char_check"])
        #expect(result.records.allSatisfy { $0.spdxLicense == "Apache-2.0" && $0.provenance.repo == "anthropics/fermats-last-theorem" })
        #expect(result.records[1].statement.contains("f' : Nat → Nat := id") && result.records[1].proof == "by\n  rfl")
        let thirdProof = try #require(result.records[2].proof)
        #expect(!thirdProof.contains("end FLT"))
    }

    @Test("Routes DeepMind FormalConjectures sorry statements strictly to RLVR and never to SFT")
    func deepMindFormalConjecturesRLVRRouting() throws {
        let dir = try LeanCorpusTestFixture.makeTempDir(prefix: "lean-fc")
        defer { try? FileManager.default.removeItem(at: dir) }
        let source = "import Mathlib\n\ntheorem erdos_open (n : Nat) : n + 1 > n := by\n  sorry\n\ntheorem erdos_solved (n : Nat) : n = n := by\n  rfl\n"
        try LeanCorpusTestFixture.writeText(source, to: dir.appendingPathComponent("FormalConjectures/Erdos/001.lean"))
        let strictResult = try FrontierMathLeanCorpusBuilder.build(at: dir, options: LeanCorpusBuildOptions(repoID: "deepmind-formal-conjectures", includeConjectures: false))
        #expect(strictResult.stats.sftRecords == 1 && strictResult.stats.rlvrRecords == 0 && strictResult.stats.hygieneRejected == 1)
        #expect(strictResult.stats.rejectionReasons["sorry"] == 1)
        let rlvrOptions = LeanCorpusBuildOptions(repoID: "deepmind-formal-conjectures", policy: LeanHygienePolicy(allowSorry: true), includeConjectures: true, selectedTracks: [.verifiedProofSFT, .conjectureRLVR])
        let rlvrResult = try FrontierMathLeanCorpusBuilder.build(at: dir, options: rlvrOptions)
        #expect(rlvrResult.stats.sftRecords == 1 && rlvrResult.stats.rlvrRecords == 1)
        #expect(rlvrResult.records.filter { $0.track == .verifiedProofSFT }.allSatisfy { !$0.hasSorry && $0.proof != nil })
        let conj = try #require(rlvrResult.records.first { $0.track == .conjectureRLVR })
        #expect(conj.name == "erdos_open" && conj.hasSorry && conj.proof == nil && conj.spdxLicense == "Apache-2.0")
    }

    @Test("Parses OpenAI openai/math/lean single-file artifacts and enforces hygiene filtering matrix")
    func openAIAndHygieneMatrix() throws {
        let dir = try LeanCorpusTestFixture.makeTempDir(prefix: "lean-hygiene")
        defer { try? FileManager.default.removeItem(at: dir) }
        let mixed = "axiom secret_ax : True\n\ntheorem ok_thm : 1 = 1 := by rfl\n\ntheorem uses_admit : True := by admit\n\ntheorem uses_native : 1 + 1 = 2 := by native_decide\n\ntheorem uses_ax : True := secret_ax\n\ntheorem uses_sorry : True := by sorry\n"
        try LeanCorpusTestFixture.writeText(mixed, to: dir.appendingPathComponent("lean/Mixed.lean"))
        var opts = LeanCorpusBuildOptions(repoID: "openai-math")
        opts.commitSHA = "999888777"
        let strict = try FrontierMathLeanCorpusBuilder.build(at: dir, options: opts)
        #expect(strict.stats.sftRecords == 1 && strict.records.first?.name == "ok_thm")
        #expect(strict.records.first?.spdxLicense == "Apache-2.0")
        #expect(strict.records.first?.provenance.commitSHA == "999888777")
        #expect(strict.stats.spdxLicense == "Apache-2.0")
        let slug = try FrontierMathLeanCorpusBuilder.build(at: dir, options: LeanCorpusBuildOptions(repoID: "openai/math"))
        #expect(slug.records.first?.spdxLicense == "Apache-2.0")
        #expect(FrontierMathRepoCatalog.entry(repo: "openai/prm800k")?.license == "MIT")
        #expect(strict.stats.hygieneRejected == 4)
        #expect(strict.stats.rejectionReasons["admit"] == 1 && strict.stats.rejectionReasons["native_decide"] == 1)
        #expect(strict.stats.rejectionReasons["axiom"] == 1 && strict.stats.rejectionReasons["sorry"] == 1)
        let relaxed = try FrontierMathLeanCorpusBuilder.build(at: dir, options: LeanCorpusBuildOptions(repoID: "openai-math", policy: LeanHygienePolicy(allowSorry: true, allowAdmit: true, allowAxiom: true, allowNativeDecide: true), includeConjectures: false))
        #expect(relaxed.stats.sftRecords == 4 && relaxed.stats.hygieneRejected == 1 && relaxed.stats.rejectionReasons["sorry"] == 1)
        let unterminated = LeanHygienePolicy().inspect("theorem broken : True := by /- never closed")
        #expect(unterminated.hasUnterminatedConstruct && !unterminated.isClean && !unterminated.isCleanForSFT)
    }
}

@Suite("Frontier Math Lean 4 Corpus Split, Security & CLI (#1666)")
struct FrontierMathLeanCorpusSplitAndCLITests {
    @Test("Group-aware deterministic split keeps families intact with zero leakage and validates ratios")
    func groupSplitDeterminismAndValidation() throws {
        let g1a = LeanSplitRatios.canonicalFamilyGroup(repo: "anthropics/formal-math", relativePath: "palomar_01/Challenge.lean")
        let g1b = LeanSplitRatios.canonicalFamilyGroup(repo: "anthropics/formal-math", relativePath: "palomar_01/Solution.lean")
        #expect(g1a == g1b)
        let ratios = LeanSplitRatios(train: 70, val: 15, test: 15)
        let s1 = try ratios.assignSplit(groupKey: g1a)
        let s2 = try ratios.assignSplit(groupKey: g1b)
        #expect(s1 == s2)
        var seen: Set<LeanCorpusSplit> = []
        for idx in 0 ..< 120 {
            let group = LeanSplitRatios.canonicalFamilyGroup(repo: "openai/math", relativePath: "lean/p\(idx).lean")
            let first = try ratios.assignSplit(groupKey: group)
            let second = try ratios.assignSplit(groupKey: group)
            #expect(first == second)
            seen.insert(first)
        }
        #expect(seen == Set(LeanCorpusSplit.allCases))
        #expect(throws: LeanCorpusError.self) { _ = try LeanSplitRatios(train: 0, val: 0, test: 0).validated() }
        #expect(throws: LeanCorpusError.self) { _ = try LeanSplitRatios(train: -1, val: 10, test: 10).validated() }
    }

    @Test("JSONL encoding preserves sorted keys, UTF-8 math symbols, and round-trips cleanly")
    func jsonlRoundTripAndDeterminism() throws {
        let dir = try LeanCorpusTestFixture.makeTempDir(prefix: "lean-jsonl")
        defer { try? FileManager.default.removeItem(at: dir) }
        try LeanCorpusTestFixture.writeText("theorem istanbul_∀ : ∀ (n : ℕ), n = n := by rfl\n", to: dir.appendingPathComponent("lean/Istanbul.lean"))
        var opts = LeanCorpusBuildOptions(repoID: "openai-math")
        opts.spdxLicense = "MIT"
        let result = try FrontierMathLeanCorpusBuilder.build(at: dir, options: opts)
        let data1 = try result.encodeJSONL()
        let data2 = try result.encodeJSONL()
        #expect(data1 == data2)
        let text = String(decoding: data1, as: UTF8.self)
        #expect(text.contains("∀") && text.contains("ℕ") && text.hasSuffix("\n") && text.split(separator: "\n").count == 1)
        let decoded = try LeanCorpusJSONL.decode(data1)
        #expect(decoded == result.records)
        #expect(text.contains("\"problem_family_group\"") && text.contains("\"spdx_license\":\"MIT\""))
    }

    @Test("Scanner rejects symlinked roots, skips symlinked files and FIFOs, and blocks traversal")
    func securitySymlinkTraversalAndFIFO() throws {
        let base = try LeanCorpusTestFixture.makeTempDir(prefix: "lean-sec")
        defer { try? FileManager.default.removeItem(at: base) }
        let root = base.appendingPathComponent("repo", isDirectory: true)
        let outside = base.appendingPathComponent("secret.lean")
        try LeanCorpusTestFixture.writeText("theorem secret : True := trivial\n", to: outside)
        try LeanCorpusTestFixture.writeText("theorem safe : True := trivial\n", to: root.appendingPathComponent("lean/Safe.lean"))
        #expect(Darwin.symlink(outside.path, root.appendingPathComponent("lean/Link.lean").path) == 0)
        #expect(Darwin.mkfifo(root.appendingPathComponent("lean/Pipe.lean").path, 0o600) == 0)
        let symRoot = base.appendingPathComponent("repo-link")
        #expect(Darwin.symlink(root.path, symRoot.path) == 0)
        #expect(throws: LeanCorpusError.self) { _ = try FrontierMathLeanCorpusBuilder.build(at: symRoot) }
        #expect(throws: Error.self) { _ = try FrontierMathLeanCorpusBuilder.readContainedFile(at: root.appendingPathComponent("../secret.lean"), under: root, maxBytes: 1024) }
        let result = try FrontierMathLeanCorpusBuilder.build(at: root, options: LeanCorpusBuildOptions(repoID: "openai-math"))
        #expect(result.stats.skippedSymlinks == 1 && result.stats.skippedNonRegular == 1 && result.records.map(\.name) == ["safe"])
    }

    @Test("BenchCommand.LeanCorpus parses options, validates blanks, writes 0600 JSONL, and enforces SFT/RLVR tracks")
    func cliLeanCorpusParseAndExecute() throws {
        let dir = try LeanCorpusTestFixture.makeTempDir(prefix: "lean-cli")
        defer { try? FileManager.default.removeItem(at: dir) }
        let repo = dir.appendingPathComponent("repo", isDirectory: true)
        let out = dir.appendingPathComponent("out/corpus.jsonl")
        try LeanCorpusTestFixture.writeText("theorem solved : 1 = 1 := by rfl\n\ntheorem unsolved : 2 = 2 := by sorry\n", to: repo.appendingPathComponent("FormalConjectures/Set.lean"))
        let cmdAll = try BenchCommand.LeanCorpus.parse(["--repo-dir", repo.path, "--repo-id", "deepmind-formal-conjectures", "--output", out.path, "--track", "all", "--allow-sorry", "--format", "json"])
        let resAll = try cmdAll.executeBuild()
        try FrontierMathLeanCorpusBuilder.writeJSONL(resAll, to: out)
        let info = try #require(PosixIO.lstat(path: out.path))
        #expect((info.st_mode & 0o777) == 0o600 && resAll.stats.sftRecords == 1 && resAll.stats.rlvrRecords == 1)
        let allJSON = try cmdAll.renderOutput(resAll)
        #expect(allJSON.contains("\"deepmind-formal-conjectures\""))
        let cmdSFT = try BenchCommand.LeanCorpus.parse(["--repo-dir", repo.path, "--track", "sft", "--allow-sorry", "--format", "markdown"])
        let resSFT = try cmdSFT.executeBuild()
        let sftMarkdown = try cmdSFT.renderOutput(resSFT)
        #expect(resSFT.stats.sftRecords == 1 && resSFT.stats.rlvrRecords == 0 && sftMarkdown.contains("Frontier Math Lean 4 Corpus Summary"))
        let resRLVR = try BenchCommand.LeanCorpus.parse(["--repo-dir", repo.path, "--track", "rlvr"]).executeBuild()
        #expect(resRLVR.stats.sftRecords == 0 && resRLVR.stats.rlvrRecords == 1)
        #expect(throws: Error.self) { _ = try BenchCommand.LeanCorpus.parse(["--repo-dir", "   "]) }
        #expect(throws: Error.self) { _ = try BenchCommand.LeanCorpus.parse(["--repo-dir", repo.path, "--repo-id", "  "]) }
        #expect(throws: Error.self) { _ = try BenchCommand.LeanCorpus.parse(["--repo-dir", repo.path, "--output", "  "]) }
    }

    @Test("Enforces #1666 review regressions: comparator fail, transitive helper taint, statement match, budget, sibling family, and non-lean count")
    func reviewRegressionsH1ToM3() throws {
        let dir = try LeanCorpusTestFixture.makeTempDir(prefix: "lean-reg")
        defer { try? FileManager.default.removeItem(at: dir) }

        let failedDir = dir.appendingPathComponent("failed_proj", isDirectory: true)
        try LeanCorpusTestFixture.writeText("theorem t_fail : True := by sorry\n", to: failedDir.appendingPathComponent("Challenge.lean"))
        try LeanCorpusTestFixture.writeText("theorem t_fail : True := by trivial\n", to: failedDir.appendingPathComponent("Solution.lean"))
        try LeanCorpusTestFixture.writeText(#"{"passed": false, "summary": "mismatch"}"#, to: failedDir.appendingPathComponent("comparator.json"))
        let failedRes = try FrontierMathLeanCorpusBuilder.build(at: failedDir, options: LeanCorpusBuildOptions(repoID: "anthropic-formal-math", includeConjectures: true))
        #expect(failedRes.stats.emittedRecords == 0 && failedRes.stats.rejectionReasons["comparator_failed"] == 1)

        let taintDir = dir.appendingPathComponent("taint_proj", isDirectory: true)
        try LeanCorpusTestFixture.writeText(
            "lemma h1 : True := by sorry\n\nlemma h2 : True := by exact h1\n\ntheorem top_thm : True := by exact h2\n",
            to: taintDir.appendingPathComponent("Chain.lean")
        )
        let taintSFT = try FrontierMathLeanCorpusBuilder.build(at: taintDir, options: LeanCorpusBuildOptions(repoID: "openai-math", includeConjectures: false))
        #expect(taintSFT.stats.sftRecords == 0 && taintSFT.stats.hygieneRejected == 3)
        let taintRLVR = try FrontierMathLeanCorpusBuilder.build(at: taintDir, options: LeanCorpusBuildOptions(repoID: "openai-math", includeConjectures: true))
        #expect(taintRLVR.stats.sftRecords == 0 && taintRLVR.stats.rlvrRecords == 3 && taintRLVR.records.allSatisfy { $0.proof == nil })

        let admitCtxDir = dir.appendingPathComponent("admit_proj", isDirectory: true)
        try LeanCorpusTestFixture.writeText("theorem goal : True := by sorry\n", to: admitCtxDir.appendingPathComponent("Challenge.lean"))
        try LeanCorpusTestFixture.writeText("lemma bad : True := by admit\n\ntheorem goal : True := by exact bad\n", to: admitCtxDir.appendingPathComponent("Solution.lean"))
        let admitRes = try FrontierMathLeanCorpusBuilder.build(at: admitCtxDir, options: LeanCorpusBuildOptions(repoID: "anthropic-formal-math", includeConjectures: true))
        #expect(admitRes.stats.emittedRecords == 0 && admitRes.stats.rejectionReasons["admit"] == 1)

        let mismatch = LeanDeclarationParser.parsePaired(
            challenge: "theorem x : False := by sorry\n",
            solution: "theorem x : True := by trivial\n"
        )
        #expect(mismatch.declarations.count == 1 && mismatch.declarations[0].proof.isEmpty && mismatch.declarations[0].hasSorry)

        let ambig = LeanDeclarationParser.parsePaired(
            challenge: "theorem dup : True := by sorry\n",
            solution: "theorem dup : True := by trivial\n\ntheorem dup : True := by exact True.intro\n"
        )
        #expect(ambig.declarations[0].proof.isEmpty && ambig.declarations[0].taintedRules.contains("ambiguous_solution"))

        let sibDir = dir.appendingPathComponent("sib_proj", isDirectory: true)
        try LeanCorpusTestFixture.writeText("id: shared-fam\nname: Sib\nproblem: test\nstatus: verified\n", to: sibDir.appendingPathComponent("formalization.yaml"))
        try LeanCorpusTestFixture.writeText("theorem s1 : True := by sorry\n", to: sibDir.appendingPathComponent("Challenge.lean"))
        try LeanCorpusTestFixture.writeText("theorem s1 : True := by trivial\n", to: sibDir.appendingPathComponent("Solution.lean"))
        try LeanCorpusTestFixture.writeText("theorem b1 : True := by trivial\n", to: sibDir.appendingPathComponent("Basic.lean"))
        try LeanCorpusTestFixture.writeText("theorem m1 : True := by trivial\n", to: sibDir.appendingPathComponent("Main.lean"))
        try LeanCorpusTestFixture.writeText("notes", to: sibDir.appendingPathComponent("README.txt"))
        var opts = LeanCorpusBuildOptions(repoID: "anthropic-formal-math")
        opts.maxFileCount = 4
        let sibRes = try FrontierMathLeanCorpusBuilder.build(at: sibDir, options: opts)
        #expect(sibRes.records.count == 3)
        #expect(Set(sibRes.records.map(\.id)).count == 3)
        #expect(Set(sibRes.records.map(\.problemFamilyGroup)) == ["anthropics/formal-math::shared-fam"])

        var tight = opts
        tight.maxEmittedBytes = 8
        #expect(throws: LeanCorpusError.self) { _ = try FrontierMathLeanCorpusBuilder.build(at: sibDir, options: tight) }
    }

    @Test("Preserves string and char literals in paired statement keys and propagates 300-hop taint chains (#1666)")
    func pairedLiteralKeysAndDeepTaintChain() {
        let litMismatch = LeanDeclarationParser.parsePaired(
            challenge: #"theorem lit_x : "a" = "b" := by sorry"#,
            solution: #"theorem lit_x : "a" = "a" := by rfl"#
        )
        #expect(litMismatch.declarations.count == 1 && litMismatch.declarations[0].proof.isEmpty && litMismatch.declarations[0].hasSorry)

        let wsLitMismatch = LeanDeclarationParser.parsePaired(
            challenge: #"theorem ws_x : "a   b" = "a   b" := by sorry"#,
            solution: #"theorem ws_x : "a b" = "a b" := by rfl"#
        )
        #expect(wsLitMismatch.declarations.count == 1 && wsLitMismatch.declarations[0].proof.isEmpty && wsLitMismatch.declarations[0].hasSorry)

        let charLitMatch = LeanDeclarationParser.parsePaired(
            challenge: "theorem ch_x : 'a' = 'a' := by sorry",
            solution: "theorem ch_x : 'a' = 'a' := by rfl"
        )
        #expect(charLitMatch.declarations.count == 1 && charLitMatch.declarations[0].proof == "by rfl" && !charLitMatch.declarations[0].hasSorry)

        let charLitMismatch = LeanDeclarationParser.parsePaired(
            challenge: "theorem ch_m : 'a' = 'b' := by sorry",
            solution: "theorem ch_m : 'a' = 'a' := by rfl"
        )
        #expect(charLitMismatch.declarations.count == 1 && charLitMismatch.declarations[0].proof.isEmpty && charLitMismatch.declarations[0].hasSorry)

        var chainLines = ["lemma h0 : True := by sorry"]
        for i in 1 ..< 300 {
            chainLines.append("lemma h\(i) : True := by exact h\(i - 1)")
        }
        let chainParsed = LeanDeclarationParser.parseFile(chainLines.joined(separator: "\n\n"))
        #expect(chainParsed.declarations.count == 300)
        #expect(chainParsed.declarations.allSatisfy { $0.hasSorry && $0.taintedRules.contains("sorry") })
    }

    @Test("Distinguishes canonically equivalent UTF-8 literals and normalizes CRLF before lexing (#1666)")
    func utf8ByteKeysAndCRLFNormalization() {
        let unicodeMismatch = LeanDeclarationParser.parsePaired(
            challenge: "theorem uni_x : \"\u{00E9}\" = \"\u{00E9}\" := by sorry",
            solution: "theorem uni_x : \"e\u{0301}\" = \"e\u{0301}\" := by rfl"
        )
        #expect(unicodeMismatch.declarations.count == 1)
        #expect(unicodeMismatch.declarations[0].proof.isEmpty && unicodeMismatch.declarations[0].hasSorry)

        let lf = "import Mathlib\n\ntheorem t1 : 1 = 1 := by rfl\n\ntheorem t2 : 2 = 2 := by rfl\n"
        let crlf = lf.replacingOccurrences(of: "\n", with: "\r\n")
        let lfParsed = LeanDeclarationParser.parseFile(lf)
        let crlfParsed = LeanDeclarationParser.parseFile(crlf)
        #expect(crlfParsed.declarations.count == 2)
        #expect(crlfParsed.declarations.map(\.name) == lfParsed.declarations.map(\.name))
        #expect(crlfParsed.imports == lfParsed.imports)
    }
}
