import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX

struct MultiGameListReport: Sendable, Codable, Equatable {
    let architectures: [String]
    let manifests: [MultiGameModelManifest]
}

struct MultiGameEvalReport: Sendable, Codable, Equatable {
    let manifestId: String
    let ecosystem: MultiGameEcosystem
    let architecture: MultiGameArchitectureKind
    let boardWidth: Int
    let boardHeight: Int
    let policyLogitsCount: Int
    let value: Float
    let topLogitIndex: Int?
    let topLogitValue: Float?
    let loadedWeights: Bool
}

struct MultiGameParityReport: Sendable, Codable, Equatable {
    let descriptor: LudiiGameDescriptor
    let verdict: LudiiParityVerdict
}

struct LudiiParityFixturePayload: Sendable, Codable, Equatable {
    let reference: LudiiParityResponse
    let candidate: LudiiParityResponse
}

extension SolverCommand {
    struct MultiGame: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "multigame",
            abstract: "Inspect, evaluate, and verify multi-game architectures and Ludii bridge parity",
            subcommands: [List.self, Inspect.self, Eval.self, Parity.self]
        )
    }
}

extension SolverCommand.MultiGame {
    struct List: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "List registered multi-game architectures and manifests")

        @Flag(name: .long, help: "Output JSON.")
        var json: Bool = false

        mutating func run() async throws {
            let manifests = MultiGameEvaluatorRegistry.default.allManifests()
            let report = MultiGameListReport(
                architectures: MultiGameArchitectureKind.allCases.map(\.rawValue),
                manifests: manifests
            )
            if json {
                try MultiGameCLIHelpers.printJSON(report)
                return
            }
            print("MULTIGAME_ARCHITECTURES \(report.architectures.joined(separator: ", "))")
            for m in manifests {
                print(
                    "  id=\(m.id) ecosystem=\(m.ecosystem.rawValue) arch=\(m.architecture.rawValue) "
                    + "board=\(m.geometry.width)x\(m.geometry.height) channels=\(m.inputChannels) policy=\(m.policyDim)"
                )
            }
        }
    }

    struct Inspect: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Validate manifest.json and safetensors header metadata")

        @Option(name: .long, help: "Directory containing manifest.json and model.safetensors.")
        var path: String

        @Flag(name: .long, help: "Output JSON.")
        var json: Bool = false

        mutating func run() async throws {
            let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
            let report = try MultiGameCheckpointLoader.inspect(directory: url)
            if json {
                try MultiGameCLIHelpers.printJSON(report)
                return
            }
            print(
                "MULTIGAME_INSPECT id=\(report.id) arch=\(report.architecture.rawValue) "
                + "board=\(report.geometry.width)x\(report.geometry.height) tensors=\(report.tensorCount) "
                + "dtypes=\(report.dtypes.joined(separator: ",")) file=\(report.safetensorsFile)"
            )
        }
    }
}

extension SolverCommand.MultiGame {
    struct Eval: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Run a forward sanity evaluation on a multi-game model")

        @Option(name: .long, help: "Architecture family or manifest ID.")
        var arch: String?

        @Option(name: .long, help: "Optional checkpoint directory with manifest.json and safetensors.")
        var weights: String?

        @Option(name: .long, help: "Deterministic seed for synthetic weights.")
        var seed: UInt64 = 1

        @Flag(name: .long, help: "Output JSON.")
        var json: Bool = false

        mutating func run() async throws {
            let weightsPath = weights
            let archArg = arch
            let evalSeed = seed
            let report = try await GPULock.withLock {
                try MultiGameCLIHelpers.runEval(arch: archArg, weightsPath: weightsPath, seed: evalSeed)
            }
            if json {
                try MultiGameCLIHelpers.printJSON(report)
                return
            }
            print(
                String(
                    format: "MULTIGAME_EVAL id=%@ arch=%@ board=%dx%d logits=%d value=%.6f weights=%@",
                    report.manifestId, report.architecture.rawValue, report.boardWidth, report.boardHeight,
                    report.policyLogitsCount, report.value, report.loadedWeights ? "checkpoint" : "synthetic"
                )
            )
        }
    }

    struct Parity: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Parse .lud header and verify Ludii move/policy parity")

        @Option(name: .long, help: "Path to .lud game file.")
        var lud: String?

        @Option(name: .long, help: "Path to JSON LudiiParityResponse or {reference, candidate} fixture.")
        var response: String?

        @Option(name: .long, help: "Tolerance epsilon for policy and value differences.")
        var tol: Float = 1e-4

        @Flag(name: .long, help: "Run built-in deterministic LudiiSpatialPatternModel parity self-check.")
        var selfCheck: Bool = false

        @Flag(name: .long, help: "Output JSON.")
        var json: Bool = false

        mutating func run() async throws {
            guard tol.isFinite, tol >= 0 else {
                throw ValidationError("--tol must be finite and >= 0")
            }
            guard selfCheck || (lud != nil && response != nil) else {
                throw ValidationError("Pass --self-check or both --lud <path> and --response <json>")
            }
            let ludPath = lud
            let respPath = response
            let tolerance = tol
            let isSelfCheck = selfCheck
            let report = try await GPULock.withLock {
                try MultiGameCLIHelpers.runParity(
                    ludPath: ludPath, responsePath: respPath, tolerance: tolerance, selfCheck: isSelfCheck
                )
            }
            if json {
                try MultiGameCLIHelpers.printJSON(report)
            } else {
                print(
                    String(
                        format: "MULTIGAME_PARITY game=%@ board=%dx%d passed=%@ max_policy_diff=%.6g value_diff=%.6g best_match=%@",
                        report.descriptor.gameName, report.descriptor.geometry.width, report.descriptor.geometry.height,
                        report.verdict.passed ? "true" : "false", report.verdict.maxPolicyDiff,
                        report.verdict.valueDiff, report.verdict.bestMoveMatches ? "true" : "false"
                    )
                )
            }
            if !report.verdict.passed {
                throw ExitCode.failure
            }
        }
    }
}

enum MultiGameCLIHelpers {
    static func printJSON<T: Encodable>(_ value: T) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        print(String(decoding: try encoder.encode(value), as: UTF8.self))
    }

    static func resolveManifest(arch: String?) throws -> MultiGameModelManifest {
        guard let raw = arch?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            throw ValidationError("Specify --arch or --weights")
        }
        let registry = MultiGameEvaluatorRegistry.default
        if let exact = registry.manifest(for: raw) {
            return exact
        }
        guard let kind = MultiGameCheckpointLoader.resolveArchitecture(raw),
              let first = registry.allManifests().first(where: { $0.architecture == kind }) else {
            throw ValidationError("Unknown multi-game architecture '\(raw)'")
        }
        return first
    }

    static func runEval(arch: String?, weightsPath: String?, seed: UInt64) throws -> MultiGameEvalReport {
        let manifest: MultiGameModelManifest
        let instance: MultiGameEvaluatorInstance
        let loadedWeights: Bool
        if let weightsPath {
            let dir = URL(fileURLWithPath: (weightsPath as NSString).expandingTildeInPath)
            (manifest, instance) = try MultiGameCheckpointLoader.loadEvaluator(from: dir)
            if let arch {
                let expectedArch = MultiGameEvaluatorRegistry.default.manifest(for: arch)?.architecture
                    ?? MultiGameCheckpointLoader.resolveArchitecture(arch)
                if expectedArch != manifest.architecture {
                    throw ValidationError("Checkpoint architecture '\(manifest.architecture.rawValue)' mismatches --arch '\(arch)'")
                }
            }
            loadedWeights = true
        } else {
            manifest = try resolveManifest(arch: arch)
            instance = try MultiGameEvaluatorRegistry.default.buildEvaluator(for: manifest, seed: seed)
            loadedWeights = false
        }
        let evalOut = try evaluateSample(manifest: manifest, instance: instance)
        guard evalOut.value.isFinite, evalOut.policyLogits.allSatisfy(\.isFinite) else {
            throw MultiGameModelError.invalidTensorShape("Non-finite evaluation output")
        }
        let best = evalOut.policyLogits.enumerated().max { $0.element < $1.element }
        return MultiGameEvalReport(
            manifestId: manifest.id,
            ecosystem: manifest.ecosystem,
            architecture: manifest.architecture,
            boardWidth: manifest.geometry.width,
            boardHeight: manifest.geometry.height,
            policyLogitsCount: evalOut.policyLogits.count,
            value: evalOut.value,
            topLogitIndex: best?.offset,
            topLogitValue: best?.element,
            loadedWeights: loadedWeights
        )
    }

    static func evaluateSample(
        manifest: MultiGameModelManifest,
        instance: MultiGameEvaluatorInstance
    ) throws -> MultiGameEvaluation {
        if manifest.architecture == .fairyStockfishNNUE {
            let pos = VariantBoardPosition(geometry: manifest.geometry, sideToMove: .first)
            return try instance.evaluateSingle(input: .variantPosition(pos))
        }
        let planes = makeDeterministicBoard(geometry: manifest.geometry, channels: manifest.inputChannels)
        let patterns: MLXArray? = manifest.architecture == .ludiiSpatialPattern
            ? MLXArray([Int32(0), 1, 2, 3]).reshaped(1, 4)
            : nil
        return try instance.evaluateSingle(input: .boardPlanesNHWC(planes, patternIDs: patterns))
    }

    static func runParity(
        ludPath: String?,
        responsePath: String?,
        tolerance: Float,
        selfCheck: Bool
    ) throws -> MultiGameParityReport {
        let ludSource: String
        if let ludPath {
            let url = URL(fileURLWithPath: (ludPath as NSString).expandingTildeInPath)
            ludSource = try String(contentsOf: url, encoding: .utf8)
        } else {
            ludSource = "(game \"Hex\")\n(players 2)\n(board (hex 5))\n(rules (play (alternating)))"
        }
        let descriptor = try LudiiBridgeCore.parseLudHeader(ludSource)
        if let responsePath, !selfCheck {
            let data = try Data(contentsOf: URL(fileURLWithPath: (responsePath as NSString).expandingTildeInPath))
            let decoder = JSONDecoder()
            if let pair = try? decoder.decode(LudiiParityFixturePayload.self, from: data) {
                let verdict = try LudiiBridgeCore.verifyParity(
                    reference: pair.reference, candidate: pair.candidate, tolerance: tolerance
                )
                return MultiGameParityReport(descriptor: descriptor, verdict: verdict)
            }
            let candidate = try decoder.decode(LudiiParityResponse.self, from: data)
            let legalMoves = candidate.policy.map(\.moveKey)
            let ref = try evaluateLudiiReference(descriptor: descriptor, legalMoves: legalMoves)
            let verdict = try LudiiBridgeCore.verifyParity(reference: ref, candidate: candidate, tolerance: tolerance)
            return MultiGameParityReport(descriptor: descriptor, verdict: verdict)
        }
        let moves = (0 ..< max(1, descriptor.geometry.squareCount)).map { "m\($0)" }
        let model = try makeLudiiModel(descriptor: descriptor, legalMovesCount: moves.count)
        let ref = try evaluateLudiiModel(model, descriptor: descriptor, legalMoves: moves)
        let cand = try evaluateLudiiModel(model, descriptor: descriptor, legalMoves: moves)
        let verdict = try LudiiBridgeCore.verifyParity(reference: ref, candidate: cand, tolerance: tolerance)
        return MultiGameParityReport(descriptor: descriptor, verdict: verdict)
    }

    private static func evaluateLudiiReference(
        descriptor: LudiiGameDescriptor,
        legalMoves: [String]
    ) throws -> LudiiParityResponse {
        let model = try makeLudiiModel(descriptor: descriptor, legalMovesCount: legalMoves.count)
        return try evaluateLudiiModel(model, descriptor: descriptor, legalMoves: legalMoves)
    }

    private static func makeLudiiModel(
        descriptor: LudiiGameDescriptor,
        legalMovesCount: Int
    ) throws -> LudiiSpatialPatternModel {
        MLXRandom.seed(1)
        let policyDim = max(legalMovesCount, descriptor.geometry.squareCount)
        return LudiiSpatialPatternModel(config: LudiiSpatialPatternConfig(
            geometry: descriptor.geometry,
            inputChannels: 10,
            pattern: LudiiPatternSpec(tupleVocabSize: descriptor.maxPatternID, convChannels: 16, convLayers: 1),
            heads: MultiGameConvHeadDims(policyDim: policyDim)
        ))
    }

    private static func evaluateLudiiModel(
        _ model: LudiiSpatialPatternModel,
        descriptor: LudiiGameDescriptor,
        legalMoves: [String]
    ) throws -> LudiiParityResponse {
        let patternIDs = [0, 1, 2, 3]
        let planes = makeDeterministicBoard(geometry: descriptor.geometry, channels: 10)
        let req = LudiiParityRequest(
            gameName: descriptor.gameName,
            stateHash: "cli-check",
            patternIDs: patternIDs,
            legalMoves: legalMoves
        )
        try LudiiBridgeCore.validateRequest(req, descriptor: descriptor)
        let patTensor = MLXArray(patternIDs.map(Int32.init)).reshaped(1, patternIDs.count)
        let evalBatch = try model.evaluate(boardPlanesNHWC: planes, patternIDs: patTensor)
        guard let first = evalBatch.first else {
            throw MultiGameModelError.invalidTensorShape("Empty Ludii evaluation")
        }
        return try LudiiBridgeCore.parityResponse(from: first, legalMoves: legalMoves)
    }

    private static func makeDeterministicBoard(geometry: BoardGeometry, channels: Int) -> MLXArray {
        let count = geometry.height * geometry.width * channels
        let values: [Float] = (0 ..< count).map { Float(($0 * 17 + 5) % 23) / 23.0 - 0.5 }
        return MLXArray(values).reshaped(1, geometry.height, geometry.width, channels)
    }
}
