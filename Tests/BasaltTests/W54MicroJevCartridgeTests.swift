import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference
@testable import BasaltServer

@Suite("Micro-Jev calibrated choice logits (#1819)")
struct W54MicroJevCartridgeTests {
    static let shell = """
    {"task":"jev_shell","choices":["SAFE","DANGEROUS"],"choice_token_ids":[80898,35],
     "donor_bias":[9.63125,10.871875],"prompt_template":"Command: {input}\\nAnswer:"}
    """

    static func decode(_ json: String) throws -> MicroJevCartridge {
        try JSONDecoder().decode(MicroJevCartridge.self, from: Data(json.utf8))
    }

    @Test("Apply donor bias in double precision before calibration and retain native labels")
    func donorBias() throws {
        let spec = try Self.decode(Self.shell)
        #expect(spec.prompt("pwd {input}") == "Command: pwd {input}\nAnswer:")
        #expect(spec.supports(.shellGuard) && !spec.supports(.legalClauseRisk))
        let logits = try spec.calibratedLogits([10, 11])
        #expect(logits == [10 - 9.63125, 11 - 10.871875])
        var decision = MicroJevClassifierCore.classify(choiceLogits: logits, profile: .shellGuard, calibration: .init(temperature: 0.1))
        MicroJevReadout.cartridge(spec).enforceBinding(on: &decision)
        #expect(decision.action == .allow && decision.predictedLabel == "SAFE")
        #expect(abs(decision.confidence - 1 / (1 + exp(-2.40625))) < 1e-12)
        let unsafe = try spec.calibratedLogits([4, 12])
        decision = MicroJevClassifierCore.classify(choiceLogits: unsafe, profile: .shellGuard)
        MicroJevReadout.cartridge(spec).enforceBinding(on: &decision)
        let response = MicroJevGuardrailResponse(decision: decision)
        #expect(response.action == .block && !response.isFailClosed)
        #expect(response.labels == ["SAFE", "DANGEROUS"] && response.predictedIndex == 1)
        #expect(response.predictedLabel == "DANGEROUS" && response.topCandidateLabel == "DANGEROUS")
        #expect(throws: BasaltError.self) { try spec.calibratedLogits([.infinity, 0]) }
        #expect(throws: BasaltError.self) { try spec.calibratedLogits([0]) }
    }

    @Test("An upstream router requires its actual categories, even when both label sets have five outputs")
    func router() throws {
        let spec = try Self.decode("""
        {"task":"jev_router","choices":["CODE","MATH","SEARCH","CREATIVE","REFUSE"],
         "choice_token_ids":[14436,44,42106,9148,5807],"donor_bias":[1,2,3,4,5],"prompt_template":"{input}"}
        """)
        #expect(!spec.supports(.fiveWayIntentRouter) && !spec.supports(.shellGuard))
        #expect(spec.supports(.custom(labels: spec.choices)))
        #expect(!spec.supports(.custom(labels: Array(spec.choices.reversed()))))
        var invalid = MicroJevClassifierCore.classify(choiceLogits: [0, 0, 10, 0, 0], profile: .fiveWayIntentRouter)
        MicroJevReadout.cartridge(spec).enforceBinding(on: &invalid)
        #expect(invalid.action == .abstain && invalid.failureReason == .invalidLabels)
    }

    @Test("Reject malformed metadata before weight activation")
    func malformed() {
        for (src, dst) in [
            ("jev_shell", "unknown"), ("DANGEROUS", "SAFE"), ("80898,35", "35,35"),
            ("80898,35", "-1,35"), ("80898", "2147483648"), ("80898,35", "35"),
            ("9.63125,10.871875", "3"), ("{input}", "{other}"), ("{input}", "{input}{input}"),
        ] {
            let json = Self.shell.replacingOccurrences(of: src, with: dst)
            #expect(throws: DecodingError.self) { try Self.decode(json) }
        }
    }

    @Test("The generation prompt ends with exactly one closed reasoning span")
    func reasoningSuffix() throws {
        let expected = [10, 20, 198, 21, 198]
        for n in [1, 2, 3, 5] {
            let ids = try MicroJevCartridge.finishTemplate(Array(expected.prefix(n)), open: 20, close: 21, newline: [198])
            #expect(ids == expected)
        }
        let closed = try MicroJevCartridge.finishTemplate([10, 20, 21], open: 20, close: 21, newline: [198])
        #expect(closed == [10, 20, 21, 198])
    }
}

@Suite("Micro-Jev resident model and swaps (#1819)", .serialized)
struct W54MicroJevModelTests {
    @Test("Gather exactly the requested columns of the stock TinyModel graph")
    func choiceLogits() throws {
        let model = try TinyModel.make(.qwen4Exp)
        let tokens = [1, 4, 10]
        let ids = [8, 2]
        let input = LMInput.Text(tokens: MLXArray(tokens.map(Int32.init)).reshaped(1, -1))
        let reference = model(input, cache: try model.newCache(parameters: nil), state: nil).logits[0, -1].asType(.float32)
        let values = reference.asArray(Float.self)
        try #require(values.count > 8)
        let selected = try MLXInferenceEngine.choiceLogits(tokens: tokens, ids: ids, model: model)
        try #require(selected.count == ids.count)
        for (actual, id) in zip(selected, ids) {
            #expect(abs(actual - values[id]) < 1e-5)
        }
        #expect(throws: BasaltError.self) {
            try MLXInferenceEngine.choiceLogits(tokens: tokens, ids: [values.count], model: model)
        }
    }

    private func pinnedEntry(_ base: CaleCartridgeEntry, root: URL) throws -> CaleCartridgeEntry {
        let url = root.appending(path: base.relativePath).deletingLastPathComponent().appending(component: CaleCircuitCarverMLX.manifestFilename)
        let data = try Data(contentsOf: url)
        var object = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        object["kind"] = "micro_jev"
        object["jev"] = try JSONSerialization.jsonObject(with: Data(W54MicroJevCartridgeTests.shell.utf8))
        let bytes = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        try bytes.write(to: url)
        var entry = CaleCartridgeEntry(
            alias: base.alias, kind: .microJev, relativePath: base.relativePath,
            sha256: base.sha256, sizeBytes: base.sizeBytes
        )
        entry.manifestSHA256 = CanonicalManifestDigest.sha256Hex(of: bytes)
        return try JSONDecoder().decode(CaleCartridgeEntry.self, from: JSONEncoder().encode(entry))
    }

    private func readout(_ engine: MLXInferenceEngine) async throws -> MicroJevCartridge? {
        let container = try #require(await engine.container)
        return try await MLXInferenceEngine.labRun(container) { context in
            (context.model as? Qwen4ExpModel)?.activeMicroJev
        }
    }

    @Test("Pin the sidecar, drop the readout on a specialist swap and restore it on rollback")
    func swapAndRollback() async throws {
        let root = try W50CaleTestFixtures.makeTempDir("w54-jev")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = try await TinyModel.engine(.qwen4Exp)
        _ = try await W50CaleTestFixtures.makeBucketedQwen4Checkpoint(in: root, engine: engine)
        let file = root.appending(component: CaleCartridgeCatalog.manifestFileName)
        let catalog = try CaleCartridgeCatalog.parse(manifestData: Data(contentsOf: file))
        let alpha = try pinnedEntry(#require(catalog.entry(forAlias: "moe_alpha")), root: root)
        let beta = try #require(catalog.entry(forAlias: "moe_beta"))
        let a = root.appending(path: alpha.relativePath)
        let b = root.appending(path: beta.relativePath)
        for pin in [nil, String(repeating: "0", count: 64)] {
            var invalid = alpha
            invalid.manifestSHA256 = pin
            await #expect(throws: BasaltError.self) {
                try await engine.applyCaleCartridge(entry: invalid, fileURL: a, checkpointRoot: root)
            }
            #expect(try await readout(engine) == nil)
        }
        let receipt = try await engine.applyCaleCartridge(entry: alpha, fileURL: a, checkpointRoot: root)
        await engine.commitCaleCartridgeSwap(token: receipt.rollbackToken, fence: "a")
        let current = try #require(try await readout(engine))
        #expect(current.task == .shell && current.choiceTokenIDs == [80898, 35])
        let changed = try await engine.applyCaleCartridge(entry: beta, fileURL: b, checkpointRoot: root)
        #expect(try await readout(engine) == nil)
        await engine.rollbackCaleCartridgeSwap(token: changed.rollbackToken)
        #expect(try await readout(engine) == current)
    }
}
