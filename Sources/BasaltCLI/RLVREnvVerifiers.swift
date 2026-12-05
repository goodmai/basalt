import BasaltBench
import BasaltCore
import BasaltEnvs
import Foundation

public struct ChessRLVRVerifier: SyncRLVRVerifier {
    public let formatWeight: Float

    public init(formatWeight: Float = 0.0) {
        self.formatWeight = max(0, formatWeight)
    }

    public func scoreSync(task: RLVRTask, response: String) -> RLVRScore {
        let candidate = FormatTagVerifier.extractAnswer(from: response) ?? response
        let moveUCI = Self.extractUCIMove(from: candidate)
        let expectedUCI = task.answer.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let isChess960 = task.metadata["is_chess960"].map { $0.lowercased() == "true" || $0 == "1" }
        var legal: Float = 0
        var solved: Float = 0
        if let fen = task.metadata["fen"], !fen.isEmpty,
           var position = try? Chess(fen: fen, isChess960: isChess960),
           let moveUCI,
           let action = try? position.action(uci: Substring(moveUCI)) {
            legal = 1.0
            if (try? position.step(action)) != nil {
                if !expectedUCI.isEmpty && moveUCI == expectedUCI {
                    solved = 1.0
                } else if let mateIn = task.metadata["mate_in"].flatMap(Int.init), mateIn >= 1,
                          Self.verifiesForcedMate(afterAttackerMove: position, remainingMoves: mateIn - 1) {
                    solved = 1.0
                }
            }
        }
        var channels = [
            RLVRRewardChannel(name: "legal", value: legal, weight: 0.3),
            RLVRRewardChannel(name: "solved", value: solved, weight: 1.0),
        ]
        let fmtBonus = FormatTagVerifier.appendFormatChannel(to: &channels, response: response, weight: formatWeight)
        return RLVRScore(scalar: 0.3 * legal + solved + fmtBonus, channels: channels, passed: solved >= 1.0)
    }

    private static func extractUCIMove(from text: String) -> String? {
        let lowered = text.lowercased()
        let matches = lowered.matches(of: /\b[a-h][1-8][a-h][1-8][qrbn]?\b/)
        return matches.last.map { String($0.output) }
    }

    private static func verifiesForcedMate(afterAttackerMove position: Chess, remainingMoves: Int) -> Bool {
        if position.outcome == .sideToMoveLost { return true }
        guard remainingMoves >= 1, position.outcome == .ongoing else { return false }
        var defenderMoves = 0
        var allRepliesMated = true
        position.legalMask.forEach { reply in
            guard allRepliesMated else { return }
            defenderMoves += 1
            var afterReply = position
            guard (try? afterReply.step(reply)) != nil else {
                allRepliesMated = false
                return
            }
            if afterReply.outcome == .sideToMoveLost { return }
            let plies = ChessMateSolver.forcedMateDistance(from: afterReply, maxMoves: remainingMoves)
            if plies == nil || (plies ?? Int.max) > 2 * remainingMoves - 1 {
                allRepliesMated = false
            }
        }
        return defenderMoves > 0 && allRepliesMated
    }
}

public struct Draughts100RLVRVerifier: SyncRLVRVerifier {
    public let formatWeight: Float

    public init(formatWeight: Float = 0.0) {
        self.formatWeight = max(0, formatWeight)
    }

    public func scoreSync(task: RLVRTask, response: String) -> RLVRScore {
        let candidate = FormatTagVerifier.extractAnswer(from: response)
            ?? (response.split(whereSeparator: \.isNewline).last.map(String.init) ?? response)
        let hops = Self.extractPDNHops(from: candidate)
        let expected = Self.extractPDNHops(from: task.metadata["solution_pdn"] ?? task.answer)
        var legal: Float = 0
        var solved: Float = 0
        if let pdn = task.metadata["pdn"], !pdn.isEmpty,
           var position = try? Draughts100(pdn: pdn), !hops.isEmpty {
            var allLegal = true
            for hop in hops {
                guard let action = try? position.action(pdnHop: Substring(hop)),
                      (try? position.step(action)) != nil else {
                    allLegal = false
                    break
                }
            }
            if allLegal {
                legal = 1.0
                if VerifiedDraughts100Puzzle.verify(pdn: pdn, solutionPDN: hops) || (!expected.isEmpty && hops == expected) {
                    solved = 1.0
                }
            }
        }
        var channels = [
            RLVRRewardChannel(name: "legal", value: legal, weight: 0.3),
            RLVRRewardChannel(name: "solved", value: solved, weight: 1.0),
        ]
        let fmtBonus = FormatTagVerifier.appendFormatChannel(to: &channels, response: response, weight: formatWeight)
        return RLVRScore(scalar: 0.3 * legal + solved + fmtBonus, channels: channels, passed: solved >= 1.0)
    }

    private static func extractPDNHops(from text: String) -> [String] {
        text.matches(of: /\b\d{1,2}[-x]\d{1,2}\b/).map { String($0.output) }
    }
}

public struct RubikRLVRVerifier: SyncRLVRVerifier {
    public let formatWeight: Float

    public init(formatWeight: Float = 0.0) {
        self.formatWeight = max(0, formatWeight)
    }

    public func scoreSync(task: RLVRTask, response: String) -> RLVRScore {
        let candidate = FormatTagVerifier.extractAnswer(from: response)
            ?? (response.split(whereSeparator: \.isNewline).last.map(String.init) ?? response)
        var parseValid: Float = 0
        var solved: Float = 0
        var efficiency: Float = 0
        if let scramble = task.metadata["scramble"],
           let scrambleMoves = Self.parse3x3OBTM(scramble),
           let candidateMoves = Self.parse3x3OBTM(candidate) {
            parseValid = 1.0
            var cube = RubikCube()
            for move in scrambleMoves { cube.apply(move) }
            for move in candidateMoves { cube.apply(move) }
            if cube.isSolved {
                solved = 1.0
                efficiency = min(1.0, Float(max(1, scrambleMoves.count)) / Float(max(1, candidateMoves.count)))
            }
        }
        var channels = [
            RLVRRewardChannel(name: "parse_valid", value: parseValid, weight: 0.3),
            RLVRRewardChannel(name: "solved", value: solved, weight: 1.0),
            RLVRRewardChannel(name: "efficiency", value: efficiency, weight: 0.2),
        ]
        let fmtBonus = FormatTagVerifier.appendFormatChannel(to: &channels, response: response, weight: formatWeight)
        return RLVRScore(scalar: 0.3 * parseValid + solved + 0.2 * efficiency + fmtBonus, channels: channels, passed: solved >= 1.0)
    }

    static func parse3x3OBTM(_ text: String) -> [Int]? {
        let tokens = text.split(whereSeparator: { $0.isWhitespace || $0 == "," }).map(String.init)
        guard !tokens.isEmpty else { return nil }
        var actions: [Int] = []
        actions.reserveCapacity(tokens.count)
        for token in tokens {
            guard let obtm = CubeGeometry.obtmAction(token), obtm % 6 < 3 else { return nil }
            actions.append((obtm / 6) * 3 + (obtm % 3))
        }
        return actions
    }
}

public struct CodeSandboxRLVRVerifier: RLVRVerifier {
    public let driver: any ContainerRuntimeDriving
    public let defaultImage: String?
    public let defaultTimeoutSeconds: Int
    public let formatWeight: Float

    public init(
        driver: any ContainerRuntimeDriving = ContainerRuntimeDriver(),
        defaultImage: String? = nil,
        defaultTimeoutSeconds: Int = 10,
        formatWeight: Float = 0.0
    ) {
        self.driver = driver
        self.defaultImage = defaultImage
        self.defaultTimeoutSeconds = max(1, min(defaultTimeoutSeconds, 120))
        self.formatWeight = max(0, formatWeight)
    }

    public static func validateImage(_ rawImage: String) throws(BasaltError) -> ContainerImageRef {
        let trimmed = rawImage.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .invalidRequestStructure(details: "grpo: --grpo-verifier code requires an @sha256: pinned container image")
        }
        let pathHead = trimmed.split(separator: "@", maxSplits: 1)[0]
        let normalized = pathHead.contains("/") ? trimmed : "docker.io/library/\(trimmed)"
        let ref: ContainerImageRef
        do {
            ref = try ContainerImageRef.parse(normalized, defaultRegistry: "docker.io")
        } catch {
            throw .invalidRequestStructure(details: "grpo: invalid sandbox image '\(rawImage)': \(error.localizedDescription)")
        }
        guard ref.isPinnedDigest, ref.digest?.hasPrefix("sha256:") == true else {
            throw .invalidRequestStructure(details: "grpo: --grpo-verifier code requires an @sha256: pinned image digest, got '\(rawImage)'")
        }
        return ref
    }

    public static func validateTasks(_ tasks: [RLVRTask], defaultImage: String?) throws(BasaltError) {
        for (index, task) in tasks.enumerated() {
            let raw = task.metadata["image"] ?? defaultImage ?? ""
            guard !raw.isEmpty else {
                throw .invalidRequestStructure(details: "grpo: task \(index + 1) is missing metadata.image and --grpo-sandbox-image was not set")
            }
            _ = try validateImage(raw)
        }
    }

    public func score(task: RLVRTask, response: String) async -> RLVRScore {
        let rawImage = task.metadata["image"] ?? defaultImage ?? ""
        guard let imageRef = try? Self.validateImage(rawImage) else {
            return RLVRScore(scalar: 0, channels: [RLVRRewardChannel(name: "tests_passed", value: 0, weight: 1.0)], passed: false)
        }
        let timeoutSeconds = max(1, min(task.metadata["timeout_s"].flatMap(Int.init) ?? defaultTimeoutSeconds, 120))
        let code = Self.extractCode(from: response)
        let passed = await runInContainer(image: imageRef, code: code, tests: task.answer, timeoutSeconds: timeoutSeconds)
        let value: Float = passed ? 1.0 : 0.0
        var channels = [RLVRRewardChannel(name: "tests_passed", value: value, weight: 1.0)]
        let fmtBonus = FormatTagVerifier.appendFormatChannel(to: &channels, response: response, weight: formatWeight)
        return RLVRScore(scalar: value + fmtBonus, channels: channels, passed: passed)
    }

    private func runInContainer(image: ContainerImageRef, code: String, tests: String, timeoutSeconds: Int) async -> Bool {
        let workspace = FileManager.default.temporaryDirectory.appending(path: "basalt-rlvr-code-\(UUID().uuidString)")
        defer {
            withTaskCancellationShield { try? FileManager.default.removeItem(at: workspace) }
        }
        do {
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try Data(code.utf8).write(to: workspace.appending(component: "solution.py"))
            try Data(tests.utf8).write(to: workspace.appending(component: "test_harness.py"))
        } catch {
            return false
        }
        let spec = ContainerLaunchSpec(
            name: "basalt-rlvr-\(UUID().uuidString.prefix(8))",
            image: image,
            command: ["python3", "-B", "/workspace/task/test_harness.py"],
            readOnlyMounts: [ContainerMount(hostPath: workspace.path, containerPath: "/workspace/task", readOnly: true)],
            memoryLimitMB: 512
        )
        var sandboxSpec = spec
        sandboxSpec.network = .none
        sandboxSpec.cpuCores = 1
        return await executeWithTimeout(spec: sandboxSpec, timeoutSeconds: timeoutSeconds)
    }

    private func executeWithTimeout(spec: ContainerLaunchSpec, timeoutSeconds: Int) async -> Bool {
        let driver = self.driver
        do {
            return try await withThrowingTaskGroup(of: Bool.self) { group in
                group.addTask {
                    let result = try await driver.run(
                        spec: spec,
                        environment: ["PYTHONPATH": "/workspace/task", "PYTHONDONTWRITEBYTECODE": "1"],
                        runtime: .auto
                    )
                    return result.exitCode == 0
                }
                group.addTask {
                    try await Task.sleep(for: .seconds(timeoutSeconds))
                    return false
                }
                let first = try await group.next() ?? false
                group.cancelAll()
                return first
            }
        } catch {
            return false
        }
    }

    static func extractCode(from response: String) -> String {
        let text = FormatTagVerifier.extractAnswer(from: response) ?? response
        if let start = text.range(of: "```python\n") ?? text.range(of: "```py\n") ?? text.range(of: "```\n"),
           let end = text.range(of: "\n```", range: start.upperBound ..< text.endIndex) {
            return String(text[start.upperBound ..< end.lowerBound])
        }
        return text
    }
}
