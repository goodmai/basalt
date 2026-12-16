import ArgumentParser
@testable import BasaltCLI
import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX
import Testing

@Suite("MultiGame CLI and Ludii Bridge")
struct MultiGameCLIBridgeTests {
    @Test("Parses .lud square, rectangle, and hex headers and rejects malformed descriptors")
    func ludHeaderParsingAndValidation() throws {
        let ttt = try LudiiBridgeCore.parseLudHeader("""
        // sample header
        (game "Tic-Tac-Toe")
        (players 2)
        (equipment { (board (square 3)) })
        (rules (play (alternating)))
        """)
        #expect(ttt.gameName == "Tic-Tac-Toe")
        #expect(ttt.playerCount == 2)
        #expect(ttt.boardShape == .square)
        #expect(ttt.geometry == BoardGeometry(width: 3, height: 3))
        #expect(ttt.turnRule == "alternating")

        let rect = try LudiiBridgeCore.parseLudHeader("""
        (game "BreakthroughRect")
        (players 2)
        (equipment { (board (rectangle 9 6)) })
        (rules (play (simultaneous)))
        """)
        #expect(rect.boardShape == .rectangle)
        #expect(rect.geometry == BoardGeometry(width: 9, height: 6))
        #expect(rect.turnRule == "simultaneous")

        let hex7 = try LudiiBridgeCore.parseLudHeader("(game \"Hex7\")\n(players 2)\n(board (hex 7))")
        #expect(hex7.boardShape == .hex)
        #expect(hex7.geometry == .hex(size: 7))

        let hexLim = try LudiiBridgeCore.parseLudHeader("(game \"Hex9\")\n(board (hex lim:9))")
        #expect(hexLim.boardShape == .hex)
        #expect(hexLim.geometry == .hex(size: 9))

        #expect(throws: LudiiBridgeError.self) {
            _ = try LudiiBridgeCore.parseLudHeader("(players 2)\n(board (square 8))")
        }
        #expect(throws: LudiiBridgeError.self) {
            _ = try LudiiBridgeCore.parseLudHeader("(game \"NoBoard\")\n(players 2)")
        }
        #expect(throws: LudiiBridgeError.invalidBoardDimensions(width: 0, height: 0)) {
            _ = try LudiiBridgeCore.parseLudHeader("(game \"BadZero\")\n(board (square 0))")
        }
        #expect(throws: LudiiBridgeError.invalidBoardDimensions(width: -2, height: 5)) {
            _ = try LudiiBridgeCore.parseLudHeader("(game \"BadNeg\")\n(board (rectangle -2 5))")
        }

        try LudiiBridgeCore.validatePatternIDs([0, 12, 255], maxPatternID: 256)
        #expect(throws: LudiiBridgeError.invalidPatternID(id: -1, maxPatternID: 256)) {
            try LudiiBridgeCore.validatePatternIDs([0, -1], maxPatternID: 256)
        }
        #expect(throws: LudiiBridgeError.invalidPatternID(id: 256, maxPatternID: 256)) {
            try LudiiBridgeCore.validatePatternIDs([1, 256], maxPatternID: 256)
        }
    }

    @Test("LudiiParityVerdict checks policy drift, value drift, bestMove match, and error guards")
    func parityVerdictToleranceChecks() throws {
        let ref = LudiiParityResponse(
            policy: [
                LudiiMovePolicy(moveKey: "a1", probability: 0.60),
                LudiiMovePolicy(moveKey: "b2", probability: 0.40),
            ],
            value: 0.25,
            bestMove: "a1"
        )
        let closeReordered = LudiiParityResponse(
            policy: [
                LudiiMovePolicy(moveKey: "b2", probability: 0.40004),
                LudiiMovePolicy(moveKey: "a1", probability: 0.59996),
            ],
            value: 0.25005,
            bestMove: "a1"
        )
        let ok = try LudiiBridgeCore.verifyParity(reference: ref, candidate: closeReordered, tolerance: 1e-4)
        #expect(ok.passed)
        #expect(ok.bestMoveMatches)
        #expect(ok.maxPolicyDiff <= 1e-4)
        #expect(ok.reason == nil)

        let wrongMove = LudiiParityResponse(policy: ref.policy, value: 0.25, bestMove: "b2")
        let failMove = try LudiiBridgeCore.verifyParity(reference: ref, candidate: wrongMove, tolerance: 1e-4)
        #expect(!failMove.passed)
        #expect(!failMove.bestMoveMatches)
        #expect(failMove.reason != nil)

        let policyDrift = LudiiParityResponse(
            policy: [
                LudiiMovePolicy(moveKey: "a1", probability: 0.602),
                LudiiMovePolicy(moveKey: "b2", probability: 0.398),
            ],
            value: 0.25,
            bestMove: "a1"
        )
        let failDrift = try LudiiBridgeCore.verifyParity(reference: ref, candidate: policyDrift, tolerance: 1e-4)
        #expect(!failDrift.passed)
        #expect(failDrift.maxPolicyDiff > 1e-4)

        let valueDrift = LudiiParityResponse(policy: ref.policy, value: 0.26, bestMove: "a1")
        let failValue = try LudiiBridgeCore.verifyParity(reference: ref, candidate: valueDrift, tolerance: 1e-4)
        #expect(!failValue.passed)
        #expect(abs(failValue.valueDiff) > 1e-4)

        let badLen = LudiiParityResponse(policy: [LudiiMovePolicy(moveKey: "a1", probability: 1.0)], value: 0.0, bestMove: "a1")
        #expect(throws: LudiiBridgeError.policyLengthMismatch(expected: 2, actual: 1)) {
            _ = try LudiiBridgeCore.verifyParity(reference: ref, candidate: badLen, tolerance: 1e-4)
        }
        let nanResp = LudiiParityResponse(policy: ref.policy, value: .nan, bestMove: "a1")
        #expect(throws: LudiiBridgeError.self) {
            _ = try LudiiBridgeCore.verifyParity(reference: ref, candidate: nanResp, tolerance: 1e-4)
        }
    }
}

extension MultiGameCLIBridgeTests {
    @Test("MultiGameEvaluatorRegistry family metadata and forward pass work across all 5 architectures")
    func registryMetadataAndForwardPass() throws {
        #expect(MultiGameArchitectureKind.allCases.count == 5)
        let arches = [
            "fairy_stockfish",
            "crazyara_risev2",
            "crazyara_alphavile",
            "polygames_resnet",
            "ludii_spatial",
        ]
        for arch in arches {
            let report = try MultiGameCLIHelpers.runEval(arch: arch, weightsPath: nil, seed: 7)
            #expect(report.value.isFinite)
            #expect(!report.loadedWeights)
            #expect(report.boardWidth > 0 && report.boardHeight > 0)
            if report.architecture != .fairyStockfishNNUE {
                #expect(report.policyLogitsCount > 0)
            }
        }
    }

    @Test("Manifest and safetensors inspection round-trip loads and evaluates checkpoint")
    func manifestInspectionAndCheckpointRoundTrip() throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "multigame-inspect-\(UUID().uuidString)", directoryHint: .isDirectory)
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let geom = BoardGeometry.hex(size: 5)
        let manifest = MultiGameModelManifest(
            id: "polygames-hex5-test",
            ecosystem: .polygames,
            architecture: .polygamesResNet,
            variantName: "hex5",
            geometry: geom,
            spec: MultiGameManifestSpec(inputChannels: 6, policyDim: 25, hiddenDim: 8, layerCount: 1)
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(to: dir.appending(path: "manifest.json"))

        let instance = try MultiGameEvaluatorRegistry.default.buildEvaluator(for: manifest, seed: 3)
        guard case .polygames(let model) = instance else {
            Issue.record("Expected PolygamesResNetModel")
            return
        }
        let arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let meta: [String: String] = [
            "architecture": manifest.architecture.rawValue,
            "board_width": "\(geom.width)",
            "board_height": "\(geom.height)",
        ]
        try MLX.save(arrays: arrays, metadata: meta, url: dir.appending(path: "model.safetensors"))

        let inspection = try MultiGameCheckpointLoader.inspect(directory: dir)
        #expect(inspection.id == "polygames-hex5-test")
        #expect(inspection.architecture == .polygamesResNet)
        #expect(inspection.geometry == geom)
        #expect(inspection.tensorCount == arrays.count)
        #expect(inspection.safetensorsFile == "model.safetensors")

        let evalReport = try MultiGameCLIHelpers.runEval(arch: "polygames_resnet", weightsPath: dir.path, seed: 1)
        #expect(evalReport.loadedWeights)
        #expect(evalReport.policyLogitsCount == 25)
        #expect(evalReport.value.isFinite)

        let missingDir = FileManager.default.temporaryDirectory.appending(path: "missing-\(UUID().uuidString)")
        #expect(throws: MultiGameModelError.self) {
            _ = try MultiGameCheckpointLoader.inspect(directory: missingDir)
        }
    }
}

extension MultiGameCLIBridgeTests {
    @Test("SolverCommand.MultiGame parses CLI subcommands and passes Ludii parity self-check and fixture check")
    func cliSubcommandsAndParityFixtures() throws {
        _ = try #require(try SolverCommand.parseAsRoot(["multigame", "list", "--json"]) as? SolverCommand.MultiGame.List)
        _ = try #require(
            try SolverCommand.parseAsRoot(["multigame", "inspect", "--path", "dir", "--json"]) as? SolverCommand.MultiGame.Inspect
        )
        _ = try #require(
            try SolverCommand.parseAsRoot(["multigame", "eval", "--arch", "ludii_spatial", "--json"]) as? SolverCommand.MultiGame.Eval
        )
        _ = try #require(
            try SolverCommand.parseAsRoot(["multigame", "parity", "--self-check", "--tol", "1e-4"]) as? SolverCommand.MultiGame.Parity
        )

        let selfReport = try MultiGameCLIHelpers.runParity(
            ludPath: nil, responsePath: nil, tolerance: 1e-4, selfCheck: true
        )
        #expect(selfReport.verdict.passed)
        #expect(selfReport.verdict.maxPolicyDiff == 0)
        #expect(selfReport.verdict.valueDiff == 0)
        #expect(selfReport.verdict.bestMoveMatches)

        let tmpDir = FileManager.default.temporaryDirectory
            .appending(path: "ludii-parity-\(UUID().uuidString)", directoryHint: .isDirectory)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)

        let ludURL = tmpDir.appending(path: "hex5.lud")
        try "(game \"Hex5\")\n(players 2)\n(board (hex 5))".write(to: ludURL, atomically: true, encoding: .utf8)

        let refResp = LudiiParityResponse(
            policy: [
                LudiiMovePolicy(moveKey: "c3", probability: 0.7),
                LudiiMovePolicy(moveKey: "a1", probability: 0.3),
            ],
            value: 0.12,
            bestMove: "c3"
        )
        let candResp = LudiiParityResponse(
            policy: [
                LudiiMovePolicy(moveKey: "c3", probability: 0.70002),
                LudiiMovePolicy(moveKey: "a1", probability: 0.29998),
            ],
            value: 0.12001,
            bestMove: "c3"
        )
        let fixtureURL = tmpDir.appending(path: "parity.json")
        try JSONEncoder().encode(LudiiParityFixturePayload(reference: refResp, candidate: candResp)).write(to: fixtureURL)

        let fixtureReport = try MultiGameCLIHelpers.runParity(
            ludPath: ludURL.path, responsePath: fixtureURL.path, tolerance: 1e-4, selfCheck: false
        )
        #expect(fixtureReport.descriptor.gameName == "Hex5")
        #expect(fixtureReport.descriptor.geometry == .hex(size: 5))
        #expect(fixtureReport.verdict.passed)
    }

    @Test("LudiiBridgeCore preserves quoted semicolons, rejects duplicate move keys, and validates manifest bounds and NaNs")
    func quotedCommentsDuplicateKeysAndAdversarialManifest() throws {
        let semiGame = try LudiiBridgeCore.parseLudHeader("""
        (game "Foo;Bar // baz") ; trailing comment
        (players 2)
        (board (square 4))
        """)
        #expect(semiGame.gameName == "Foo;Bar // baz")
        #expect(throws: LudiiBridgeError.duplicateMoveKey("a1")) {
            _ = try LudiiBridgeCore.parityResponse(
                from: MultiGameEvaluation(policyLogits: [0.5, 0.5], value: 0.0),
                legalMoves: ["a1", "a1"]
            )
        }
        let dupCand = LudiiParityResponse(
            policy: [LudiiMovePolicy(moveKey: "a1", probability: 0.5), LudiiMovePolicy(moveKey: "a1", probability: 0.5)],
            value: 0, bestMove: "a1"
        )
        let okResp = LudiiParityResponse(
            policy: [LudiiMovePolicy(moveKey: "a1", probability: 0.5), LudiiMovePolicy(moveKey: "b1", probability: 0.5)],
            value: 0, bestMove: "a1"
        )
        #expect(throws: LudiiBridgeError.duplicateMoveKey("a1")) {
            _ = try LudiiBridgeCore.verifyParity(reference: okResp, candidate: dupCand)
        }
        let mismatchedReq = LudiiParityRequest(gameName: "Wrong", stateHash: "mismatch", patternIDs: [0], legalMoves: ["a1"])
        #expect(throws: LudiiBridgeError.self) {
            try LudiiBridgeCore.validateRequest(mismatchedReq, descriptor: semiGame)
        }

        let tmpDir = FileManager.default.temporaryDirectory
            .appending(path: "adv-mg-\(UUID().uuidString)", directoryHint: .isDirectory)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        let badManifest = MultiGameModelManifest(
            id: "bad-poly", ecosystem: .polygames, architecture: .polygamesResNet,
            variantName: "hex", geometry: BoardGeometry(width: 5, height: 5),
            spec: MultiGameManifestSpec(inputChannels: 6, policyDim: 25, hiddenDim: 16, layerCount: 1)
        )
        let badManifestData = try JSONEncoder().encode(badManifest)
        var rawObj = try #require(JSONSerialization.jsonObject(with: badManifestData) as? [String: Any])
        var specObj = try #require(rawObj["spec"] as? [String: Any])
        specObj["inputChannels"] = 0
        rawObj["spec"] = specObj
        try JSONSerialization.data(withJSONObject: rawObj).write(to: tmpDir.appending(path: "manifest.json"))
        try MLX.save(arrays: ["dummy": MLXArray([Float(1.0)])], metadata: [:], url: tmpDir.appending(path: "model.safetensors"))
        #expect(throws: MultiGameModelError.self) {
            _ = try MultiGameCheckpointLoader.inspect(directory: tmpDir)
        }
    }
}
