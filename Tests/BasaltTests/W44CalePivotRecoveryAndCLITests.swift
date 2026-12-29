import BasaltCLI
import BasaltCore
import Darwin
import Foundation
import Testing

@Suite("W44 CALE Pivot-Weighted Recovery-DAgger & CLI Core (#1817, #1818, #1820)")
struct W44CalePivotRecoveryAndCLITests {
    private static func makeTempWorkspace() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appending(path: "basalt-w44-cale-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private static func canonical(_ url: URL) -> String {
        HubPathContainment.canonicalPath(url.path)
            ?? url.resolvingSymlinksInPath().standardizedFileURL.path
    }

    @Test("Pivot weights boost all non-regular pivot kinds and keep mean invariant at 1.0 when normalized")
    func pivotWeightNormalizationAndRatio() throws {
        let kinds: [PivotTokenKind] = [
            .regular, .thinkTransition, .regular, .toolOpener,
            .regular, .toolCloser, .eosTransition, .recoveryCorrection,
        ]
        #expect(!PivotTokenKind.regular.isPivot)
        for kind in PivotTokenKind.allCases where kind != .regular {
            #expect(kind.isPivot)
        }
        for multiplier in [1.0, 2.5, 3.0, 8.0] {
            let weights = PivotRecoveryDAggerCore.computePivotWeights(
                tokenKinds: kinds, pivotMultiplier: multiplier, normalizeMean: true
            )
            #expect(weights.count == kinds.count && weights.allSatisfy { $0.isFinite && $0 > 0 })
            let mean = weights.reduce(0.0, +) / Double(weights.count)
            #expect(abs(mean - 1.0) < 1e-12)
            let regularWeight = try #require(weights.first)
            for (index, kind) in kinds.enumerated() {
                let expected = kind.isPivot ? regularWeight * multiplier : regularWeight
                #expect(abs(weights[index] - expected) < 1e-12)
            }
        }
        let raw = PivotRecoveryDAggerCore.computePivotWeights(
            tokenKinds: [.regular, .toolOpener, .eosTransition, .recoveryCorrection],
            pivotMultiplier: 4.5,
            normalizeMean: false
        )
        #expect(raw == [1.0, 4.5, 4.5, 4.5])
    }

    @Test("Pivot weight computation guards empty input, all-pivot sequences, non-finite multipliers, and overflow")
    func pivotWeightEmptyAndZeroDivisionGuards() throws {
        #expect(PivotRecoveryDAggerCore.computePivotWeights(tokenKinds: [], pivotMultiplier: 3.0, normalizeMean: true).isEmpty)
        #expect(PivotRecoveryDAggerCore.computePivotWeights(tokenKinds: [], pivotMultiplier: 3.0, normalizeMean: false).isEmpty)

        let allPivots: [PivotTokenKind] = [.thinkTransition, .toolOpener, .eosTransition]
        let normalizedPivots = PivotRecoveryDAggerCore.computePivotWeights(tokenKinds: allPivots, pivotMultiplier: 6.0, normalizeMean: true)
        #expect(normalizedPivots.allSatisfy { abs($0 - 1.0) < 1e-12 })

        let normalizedRegular = PivotRecoveryDAggerCore.computePivotWeights(
            tokenKinds: [.regular, .regular, .regular], pivotMultiplier: 5.0, normalizeMean: true
        )
        #expect(normalizedRegular == [1.0, 1.0, 1.0])

        let badMultipliers: [Double] = [0.0, -2.5, 0.25, .nan, .infinity, -.infinity]
        for bad in badMultipliers {
            let weights = PivotRecoveryDAggerCore.computePivotWeights(
                tokenKinds: [.regular, .recoveryCorrection], pivotMultiplier: bad, normalizeMean: true
            )
            #expect(weights == [1.0, 1.0])
        }

        let capped = PivotRecoveryDAggerCore.computePivotWeights(
            tokenKinds: [.regular, .toolOpener], pivotMultiplier: Double.greatestFiniteMagnitude, normalizeMean: true
        )
        try #require(capped.count == 2)
        #expect(capped.allSatisfy { $0.isFinite && $0 > 0 })
        #expect(abs(((capped[0] + capped[1]) / 2.0) - 1.0) < 1e-12)
    }

    @Test("Recovery-DAgger validator accepts distinct valid traces and round-trips Codable verdicts")
    func recoveryTraceValidAcceptAndCodableRoundTrip() throws {
        let prefix = [10, 20, 30]
        let studentTail = [99, 99]
        let studentFull = [10, 20, 30, 99, 99]
        let teacherFull = [10, 20, 30, 40, 50, 1]
        let unrelatedDev = Set([PivotRecoveryDAggerCore.canonicalTraceHash(tokens: [77, 88, 99])])

        let tailVerdict = PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: studentTail, teacherRecoveryTokens: teacherFull, devHashes: unrelatedDev
        )
        #expect(tailVerdict.isValid && tailVerdict.rejectionReason == nil && tailVerdict.matchedDevHash == nil)
        #expect(tailVerdict.recoveryTailCount == 3 && tailVerdict.traceHash.count == 64)
        #expect(tailVerdict.traceHash == PivotRecoveryDAggerCore.canonicalTraceHash(tokens: teacherFull))
        #expect(tailVerdict.prefixHash == PivotRecoveryDAggerCore.canonicalTraceHash(tokens: prefix))

        let fullVerdict = PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: studentFull, teacherRecoveryTokens: teacherFull, devHashes: unrelatedDev
        )
        #expect(fullVerdict == tailVerdict)

        let decoded = try JSONDecoder().decode(RecoveryTraceVerdict.self, from: try JSONEncoder().encode(tailVerdict))
        #expect(decoded == tailVerdict)
        #expect(PivotRecoveryDAggerCore.canonicalTraceHash(tokens: [12, 3]) != PivotRecoveryDAggerCore.canonicalTraceHash(tokens: [1, 23]))
    }

    @Test("Recovery-DAgger validator rejects empty sequences, negative tokens, prefix mismatch, and identical student errors")
    func recoveryTraceStructuralRejections() {
        let prefix = [10, 20, 30]
        let studentTail = [99, 98]
        let teacherFull = [10, 20, 30, 41, 42]

        #expect(PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: [], studentErrorTokens: studentTail, teacherRecoveryTokens: teacherFull, devHashes: []
        ).rejectionReason == .emptyPrefix)
        #expect(PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: [], teacherRecoveryTokens: teacherFull, devHashes: []
        ).rejectionReason == .emptyStudentError)
        #expect(PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: studentTail, teacherRecoveryTokens: [], devHashes: []
        ).rejectionReason == .emptyTeacherRecovery)
        #expect(PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: [10, -1], studentErrorTokens: studentTail, teacherRecoveryTokens: [10, -1, 41], devHashes: []
        ).rejectionReason == .invalidTokenID)
        #expect(PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: studentTail, teacherRecoveryTokens: [10, 20, 31, 41, 42], devHashes: []
        ).rejectionReason == .prefixMismatch)
        #expect(PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: studentTail, teacherRecoveryTokens: prefix, devHashes: []
        ).rejectionReason == .emptyRecoveryTail)
        #expect(PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: studentTail, teacherRecoveryTokens: [10, 20, 30, 99, 98], devHashes: []
        ).rejectionReason == .identicalToStudentError)
        #expect(PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: teacherFull, teacherRecoveryTokens: teacherFull, devHashes: []
        ).rejectionReason == .identicalToStudentError)
    }

    @Test("Recovery-DAgger validator rejects any held-out dev-hash overlap across prefix, teacher, tail, and student traces")
    func recoveryTraceDevOverlapRejection() {
        let prefix = [10, 20, 30]
        let studentTail = [99, 98]
        let teacherFull = [10, 20, 30, 41, 42]

        let prefixHash = PivotRecoveryDAggerCore.canonicalTraceHash(tokens: prefix)
        let prefixOverlap = PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: studentTail, teacherRecoveryTokens: teacherFull, devHashes: ["  \(prefixHash.uppercased())  "]
        )
        #expect(!prefixOverlap.isValid && prefixOverlap.rejectionReason == .devSetOverlap && prefixOverlap.matchedDevHash == prefixHash)

        let fullHash = PivotRecoveryDAggerCore.canonicalTraceHash(tokens: teacherFull)
        let fullOverlap = PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: studentTail, teacherRecoveryTokens: teacherFull, devHashes: [fullHash]
        )
        #expect(!fullOverlap.isValid && fullOverlap.rejectionReason == .devSetOverlap && fullOverlap.matchedDevHash == fullHash)

        let tailHash = PivotRecoveryDAggerCore.canonicalTraceHash(tokens: [41, 42])
        let tailOverlap = PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: studentTail, teacherRecoveryTokens: teacherFull, devHashes: [tailHash]
        )
        #expect(!tailOverlap.isValid && tailOverlap.rejectionReason == .devSetOverlap && tailOverlap.matchedDevHash == tailHash)

        let studentFullHash = PivotRecoveryDAggerCore.canonicalTraceHash(tokens: prefix + studentTail)
        let studentOverlap = PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: studentTail, teacherRecoveryTokens: teacherFull, devHashes: [studentFullHash]
        )
        #expect(!studentOverlap.isValid && studentOverlap.rejectionReason == .devSetOverlap && studentOverlap.matchedDevHash == studentFullHash)

        let isolatedTailHash = PivotRecoveryDAggerCore.canonicalTraceHash(tokens: [99, 99])
        let isolatedShort = PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: [99, 99], teacherRecoveryTokens: teacherFull, devHashes: [isolatedTailHash]
        )
        #expect(!isolatedShort.isValid && isolatedShort.rejectionReason == .devSetOverlap && isolatedShort.matchedDevHash == isolatedTailHash)

        let isolatedPrefixed = PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: prefix + [99, 99], teacherRecoveryTokens: teacherFull, devHashes: [isolatedTailHash]
        )
        #expect(!isolatedPrefixed.isValid && isolatedPrefixed.rejectionReason == .devSetOverlap && isolatedPrefixed.matchedDevHash == isolatedTailHash)

        let emptyStudentTail = PivotRecoveryDAggerCore.validateRecoveryTrace(
            prefixTokens: prefix, studentErrorTokens: prefix, teacherRecoveryTokens: teacherFull, devHashes: []
        )
        #expect(!emptyStudentTail.isValid && emptyStudentTail.rejectionReason == .emptyStudentError)
    }
}

extension W44CalePivotRecoveryAndCLITests {
    @Test("CALE cartridges list and swap parse valid forms and reject invalid arguments fail-closed")
    func cartridgesListAndSwapParsing() throws {
        let root = try Self.makeTempWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let localRepo = root.appending(path: "cartridges")
        try FileManager.default.createDirectory(at: localRepo, withIntermediateDirectories: true)

        #expect(!CaleCommandCore.defaultAllowedRoots().isEmpty)
        #expect(try CaleCommandCore.parseCartridges(["list"], allowedRoots: [root]) == .list(repo: nil))
        #expect(try CaleCommandCore.parseCartridges(["list", "--repo", "org/cale-bank"], allowedRoots: [root]) == .list(repo: "org/cale-bank"))
        #expect(try CaleCommandCore.parseCartridges(
            ["list", "--repo=\(localRepo.path)"], allowedRoots: [root], requireExistingInputs: true
        ) == .list(repo: Self.canonical(localRepo)))

        #expect(try CaleCommandCore.parseCartridges(["swap", "--alias", "math_v1.2"]) == .swap(alias: "math_v1.2", port: 8080))
        #expect(try CaleCommandCore.parseCartridges(["swap", "--alias=code-spec", "--port=9091"]) == .swap(alias: "code-spec", port: 9091))

        #expect(throws: CaleCLIParseError.missingSubcommand(expected: ["list", "swap", "compose"])) {
            _ = try CaleCommandCore.parseCartridges([], allowedRoots: [root])
        }
        #expect(throws: CaleCLIParseError.unknownSubcommand("purge")) {
            _ = try CaleCommandCore.parseCartridges(["purge"], allowedRoots: [root])
        }
        #expect(throws: CaleCLIParseError.unknownFlag("--force")) {
            _ = try CaleCommandCore.parseCartridges(["list", "--force"], allowedRoots: [root])
        }
        #expect(throws: CaleCLIParseError.missingRequiredOption("--alias")) {
            _ = try CaleCommandCore.parseCartridges(["swap", "--port", "8080"])
        }
        #expect(throws: CaleCLIParseError.duplicateOption("--port")) {
            _ = try CaleCommandCore.parseCartridges(["swap", "--alias", "math", "--port", "8080", "--port", "8081"])
        }
        #expect(throws: CaleCLIParseError.self) { _ = try CaleCommandCore.parseCartridges(["swap", "--alias", "../evil"]) }
        let maxAlias = String(repeating: "a", count: 64)
        #expect(try CaleCommandCore.parseCartridges(["swap", "--alias", maxAlias]) == .swap(alias: maxAlias, port: 8080))
        try CaleCartridgeCatalog.validateAlias(maxAlias)
        for badAlias in ["_a", String(repeating: "a", count: 65), String(repeating: "a", count: 128)] {
            #expect(throws: CaleCLIParseError.self) { _ = try CaleCommandCore.parseCartridges(["swap", "--alias", badAlias]) }
            #expect(throws: BasaltError.self) { try CaleCartridgeCatalog.validateAlias(badAlias) }
        }
        #expect(throws: CaleCLIParseError.self) { _ = try CaleCommandCore.parseCartridges(["swap", "--alias", "math", "--port", "0"]) }
        #expect(throws: CaleCLIParseError.self) { _ = try CaleCommandCore.parseCartridges(["swap", "--alias", "math", "--port", "70000"]) }
        #expect(CaleCLIParseError.unknownFlag("--bad").errorDescription?.contains("--bad") == true)
        #expect(CaleCLIParseError.symlinkNotPermitted(flag: "--spec", path: "/a").errorDescription?.contains("--spec") == true)
    }

    @Test("CALE cartridges compose parses all operations and enforces DJ-16 path and DJ-19 unknown-flag checks")
    func cartridgesComposeParsingAndSecurity() throws {
        let root = try Self.makeTempWorkspace()
        let outside = try Self.makeTempWorkspace()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        let lhsDir = root.appending(path: "lhs")
        let rhsFile = root.appending(path: "rhs.safetensors")
        let outDir = root.appending(path: "composed")
        try FileManager.default.createDirectory(at: lhsDir, withIntermediateDirectories: true)
        try Data("stub".utf8).write(to: rhsFile)

        for op in CaleCartridgeComposeOperation.allCases {
            let action = try CaleCommandCore.parseCartridges(
                ["compose", "--lhs", lhsDir.path, "--rhs", rhsFile.path, "--operation", op.rawValue, "--out-dir", outDir.path],
                allowedRoots: [root],
                requireExistingInputs: true
            )
            #expect(action == .compose(lhs: Self.canonical(lhsDir), rhs: Self.canonical(rhsFile), operation: op, outDir: "\(Self.canonical(root))/composed"))
        }

        let outsideFile = outside.appending(path: "escape.safetensors")
        try Data("x".utf8).write(to: outsideFile)
        let symlinkPath = root.appending(path: "link.safetensors")
        try FileManager.default.createSymbolicLink(at: symlinkPath, withDestinationURL: rhsFile)

        #expect(throws: CaleCLIParseError.unknownFlag("--alpha")) {
            _ = try CaleCommandCore.parseCartridges(
                ["compose", "--lhs", lhsDir.path, "--rhs", rhsFile.path, "--operation", "add", "--out-dir", outDir.path, "--alpha", "0.5"],
                allowedRoots: [root]
            )
        }
        #expect(throws: CaleCLIParseError.self) {
            _ = try CaleCommandCore.parseCartridges(
                ["compose", "--lhs", lhsDir.path, "--rhs", rhsFile.path, "--operation", "xor", "--out-dir", outDir.path],
                allowedRoots: [root]
            )
        }
        #expect(throws: CaleCLIParseError.pathOutsideAllowedRoots(flag: "--lhs", path: outsideFile.path)) {
            _ = try CaleCommandCore.parseCartridges(
                ["compose", "--lhs", outsideFile.path, "--rhs", rhsFile.path, "--operation", "ties", "--out-dir", outDir.path],
                allowedRoots: [root]
            )
        }
        #expect(throws: CaleCLIParseError.symlinkNotPermitted(flag: "--rhs", path: symlinkPath.path)) {
            _ = try CaleCommandCore.parseCartridges(
                ["compose", "--lhs", lhsDir.path, "--rhs", symlinkPath.path, "--operation", "ties", "--out-dir", outDir.path],
                allowedRoots: [root]
            )
        }
        #expect(throws: CaleCLIParseError.invalidPath(flag: "--out-dir", reason: "path must be a directory")) {
            _ = try CaleCommandCore.parseCartridges(
                ["compose", "--lhs", lhsDir.path, "--rhs", rhsFile.path, "--operation", "add", "--out-dir", rhsFile.path],
                allowedRoots: [root]
            )
        }
    }
}

extension W44CalePivotRecoveryAndCLITests {
    @Test("CALE surgery carve parses all three modes, audit-only rules, and Codable round-trip")
    func surgeryCarveValidModesAndAuditOnly() throws {
        let root = try Self.makeTempWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let specFile = root.appending(path: "carve-spec.json")
        let outDir = root.appending(path: "carved-out")
        try Data("{}".utf8).write(to: specFile)

        for mode in CaleSurgeryCarveMode.allCases {
            let parsed = try CaleCommandCore.parseSurgery(
                ["carve", "--spec", specFile.path, "--mode", mode.rawValue, "--out-dir", outDir.path],
                allowedRoots: [root],
                requireExistingInputs: true
            )
            #expect(parsed == CaleSurgeryCarveOptions(
                specPath: Self.canonical(specFile), auditOnly: false, mode: mode, outDir: "\(Self.canonical(root))/carved-out"
            ))
            let decoded = try JSONDecoder().decode(CaleSurgeryCarveOptions.self, from: try JSONEncoder().encode(parsed))
            #expect(decoded == parsed)
        }

        let auditOnly = try CaleCommandCore.parseSurgeryCarve(
            ["--spec=\(specFile.path)", "--mode=micro_jev_0p1", "--audit-only"],
            allowedRoots: [root],
            requireExistingInputs: true
        )
        #expect(auditOnly.auditOnly && auditOnly.mode == .microJev0p1 && auditOnly.outDir == nil)

        #expect(throws: CaleCLIParseError.missingRequiredOption("--out-dir")) {
            _ = try CaleCommandCore.parseSurgeryCarve(["--spec", specFile.path, "--mode", "specialist_6b"], allowedRoots: [root])
        }
        #expect(throws: CaleCLIParseError.missingSubcommand(expected: ["carve"])) {
            _ = try CaleCommandCore.parseSurgery([], allowedRoots: [root])
        }
        #expect(throws: CaleCLIParseError.unknownSubcommand("prune")) {
            _ = try CaleCommandCore.parseSurgery(["prune"], allowedRoots: [root])
        }
    }

    @Test("CALE surgery carve enforces DJ-16 path containment, symlink, FIFO, and DJ-19 unknown-flag refusals")
    func surgeryCarveDJ16AndDJ19Refusals() throws {
        let root = try Self.makeTempWorkspace()
        let outside = try Self.makeTempWorkspace()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        let specFile = root.appending(path: "carve-spec.json")
        let outDir = root.appending(path: "carved-out")
        try Data("{}".utf8).write(to: specFile)

        #expect(throws: CaleCLIParseError.unknownFlag("--unsafe-skip-gate")) {
            _ = try CaleCommandCore.parseSurgeryCarve(["--spec", specFile.path, "--out-dir", outDir.path, "--unsafe-skip-gate"], allowedRoots: [root])
        }
        #expect(throws: CaleCLIParseError.unknownFlag("--audit-only=true")) {
            _ = try CaleCommandCore.parseSurgeryCarve(["--spec", specFile.path, "--audit-only=true"], allowedRoots: [root])
        }
        #expect(throws: CaleCLIParseError.missingOptionValue("--spec")) {
            _ = try CaleCommandCore.parseSurgeryCarve(["--spec", "--audit-only"], allowedRoots: [root])
        }
        #expect(throws: CaleCLIParseError.self) {
            _ = try CaleCommandCore.parseSurgeryCarve(["--spec", specFile.path, "--mode", "unknown_100b", "--audit-only"], allowedRoots: [root])
        }
        #expect(throws: CaleCLIParseError.invalidPath(flag: "--spec", reason: "path traversal '..' is not permitted")) {
            _ = try CaleCommandCore.parseSurgeryCarve(["--spec", "\(root.path)/../escape.json", "--audit-only"], allowedRoots: [root])
        }
        #expect(throws: CaleCLIParseError.pathOutsideAllowedRoots(flag: "--spec", path: specFile.path)) {
            _ = try CaleCommandCore.parseSurgeryCarve(["--spec", specFile.path, "--audit-only"], allowedRoots: [])
        }
        #expect(throws: CaleCLIParseError.invalidPath(flag: "--spec", reason: "path must be a regular file")) {
            _ = try CaleCommandCore.parseSurgeryCarve(["--spec", root.path, "--audit-only"], allowedRoots: [root])
        }
        #expect(throws: CaleCLIParseError.invalidPath(flag: "--spec", reason: "path does not exist")) {
            _ = try CaleCommandCore.parseSurgeryCarve(
                ["--spec", root.appending(path: "missing.json").path, "--audit-only"], allowedRoots: [root], requireExistingInputs: true
            )
        }

        let fifoURL = root.appending(path: "spec.fifo")
        try #require(Darwin.mkfifo(fifoURL.path, 0o600) == 0)
        #expect(throws: CaleCLIParseError.invalidPath(flag: "--spec", reason: "path must be a regular file")) {
            _ = try CaleCommandCore.parseSurgeryCarve(["--spec", fifoURL.path, "--audit-only"], allowedRoots: [root])
        }

        let sublink = root.appending(path: "sublink")
        try FileManager.default.createSymbolicLink(at: sublink, withDestinationURL: outside)
        let throughSymlink = sublink.appending(path: "carve-spec.json")
        #expect(throws: CaleCLIParseError.symlinkNotPermitted(flag: "--spec", path: throughSymlink.path)) {
            _ = try CaleCommandCore.parseSurgeryCarve(["--spec", throughSymlink.path, "--audit-only"], allowedRoots: [root])
        }
    }
}
