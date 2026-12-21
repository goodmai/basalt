import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Server defaults and redaction failures (#1634)")
struct CrashTrapCoreTests {
    @Test func developmentStaysOnLoopback() throws {
        let local = ServerConfig.development
        let checked = try ServerConfig(modelPath: local.modelPath)
        #expect(local.host == "127.0.0.1")
        #expect(local.host == checked.host)
        #expect(local.restPort == 8080)
        #expect(local.restPort == checked.restPort)
        #expect(local.apiKey == nil)
        #expect(local.virtualKeys.isEmpty)
        #expect(local.allowedOrigins.isEmpty)
        #expect(local.rateLimitPerMinute == nil)
        #expect(local.rateBurst == nil)
        #expect(throws: ServerConfigError.self) {
            _ = try ServerConfig(modelPath: local.modelPath, host: "0.0.0.0")
        }
    }

    @Test func aBrokenRuleProtectsTheEntireInput() {
        let broken = SecretRedactor.compile([("known", "first"), ("invalid", "(")])
        #expect(broken == nil)
        #expect(SecretRedactor.redact("first and second", using: broken) == "[REDACTED]")
        #expect(SecretRedactor.redact("second", using: []) == "[REDACTED]")
        #expect(SecretRedactor.redact("", using: broken).isEmpty)
        let valid = SecretRedactor.compile([("test", "first")])
        #expect(SecretRedactor.redact("first and second", using: valid) == "[REDACTED:test] and second")
    }
}

@Suite("Typed scale folding and MLA projections (#1634)", .serialized)
struct CrashTrapProjectionTests {
    private final class Holder: Module {
        @ModuleInfo(key: "projection") var projection: BasaltMultiLinearProjection?

        override init() {
            _projection.wrappedValue = BasaltMultiLinear(inputDims: 32, outputDims: 32, numHeads: 2)
            super.init()
        }
    }

    @Test func onlyEligibleScaledLayersAreFolded() {
        let scaled = Raon1GlobalScaledLinear(inputDimensions: 16, outputDimensions: 8)
        let biased = Raon1GlobalScaledLinear(inputDimensions: 16, outputDimensions: 8, bias: .zeros([8]))
        let vector = Raon1GlobalScaledLinear(weight: scaled.weight, scales: scaled.scales, globalScale: .ones([8]))
        #expect(Raon1GlobalScaledLinear.foldableOutput(scaled, dtype: .float32) === scaled)
        #expect(Raon1GlobalScaledLinear.foldableOutput(scaled, dtype: .bfloat16) === scaled)
        #expect(Raon1GlobalScaledLinear.foldableOutput(scaled, dtype: .float16) == nil)
        for layer in [biased, vector, Linear(16, 8)] {
            #expect(Raon1GlobalScaledLinear.foldableOutput(layer, dtype: .float32) == nil)
        }
    }

    @Test func erasedProjectionRejectsUnrelatedModules() throws {
        let holder = Holder()
        let typed = try #require(holder.projection)
        let wrong: Module = Linear(32, 32)
        #expect(throws: ModelFactoryError.self) {
            _ = try callBasaltMultiLinear(wrong, .ones([2, 1, 32]))
        }
        #expect(throws: ModelFactoryError.self) {
            _ = try BasaltMLAProjections.checkedPerHead(embedQ: typed, unembedOut: wrong)
        }
        #expect(throws: (any Error).self) {
            try holder.update(modules: ModuleChildren.unflattened(["projection": wrong]), verify: .all)
        }
    }

    @Test func quantizationReplacesTheProjectionAndKeepsParameterNames() throws {
        let holder = Holder()
        let dense = try #require(holder.projection as? BasaltMultiLinear)
        #expect(Set(holder.parameters().flattened().map(\.0)) == ["projection.weight"])
        let reference = BasaltQuantizedMultiLinear(weight: dense.weight, groupSize: 32, bits: 4)
        MLXNN.quantize(model: holder, groupSize: 32, bits: 4, mode: .affine)
        let packed = try #require(holder.projection as? BasaltQuantizedMultiLinear)
        let keys = Set(holder.parameters().flattened().map(\.0))
        #expect(keys == ["projection.weight", "projection.scales", "projection.biases"])
        let x = MLXArray.ones([2, 1, 32])
        for transpose in [true, false] {
            let actual = try callBasaltMultiLinear(packed as Module, x, transpose: transpose)
            let expected = reference(x, transpose: transpose)
            #expect((actual - expected).abs().max().item(Float.self) == 0)
        }
    }
}
