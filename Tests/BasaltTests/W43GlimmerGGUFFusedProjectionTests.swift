import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct W43GGUFLinearFlags {
    var scale: Float16 = 0.008
    var permutedInput: Bool = false
    var hadamardBlock: Int? = nil
    var hasPreScale: Bool = false
}

private enum W43GlimmerGGUFFixture {
    static let verifyAndPrefillRows = [1, 2, 4, 8, 16, 20]

    static func makeGGUFLinear(
        type: GGMLType,
        outputs: Int,
        inputs: Int,
        seed: UInt64,
        flags: W43GGUFLinearFlags = W43GGUFLinearFlags()
    ) throws -> GGUFLinear {
        let blocksPerRow = inputs / type.block.elements
        let bytes = GGUFKernelTests.blocks(type, count: outputs * blocksPerRow, seed: seed, scale: flags.scale)
        let packed = GGUFKernelTests.packed(bytes, rows: outputs)
        let layer = GGUFLinear(
            type: type,
            outputs: outputs,
            inputs: inputs,
            permutedInput: flags.permutedInput,
            hadamardBlock: flags.hadamardBlock,
            hasPreScale: flags.hasPreScale
        )
        var updates: [String: MLXArray] = ["weight": packed]
        if flags.permutedInput {
            updates["input_order"] = MLXArray(Array((0 ..< inputs).reversed().map(Int32.init)))
        }
        if flags.hasPreScale {
            updates["pre_scale"] = MLXArray([Float](repeating: 1.25, count: inputs))
        }
        try layer.update(parameters: ModuleParameters.unflattened(updates), verify: .all)
        layer.train(false)
        eval(layer)
        return layer
    }

    static func totalFastHits(_ telemetry: GGUFGlimmerTelemetry) -> UInt64 {
        telemetry.q8_0DecodeHits
            + telemetry.q8_0VerifyHits
            + telemetry.q4KVerifyHits
            + telemetry.q6KVerifyHits
            + telemetry.q4_0VerifyHits
            + telemetry.iq4XSHits
            + telemetry.apple9PrefillHits
            + telemetry.fallbackHits
    }

    static func assertClose(_ actual: MLXArray, _ reference: MLXArray, tolerance: Float, label: String) {
        let a = actual.asType(.float32)
        let r = reference.asType(.float32)
        eval(a, r)
        #expect(actual.shape == reference.shape, "\(label) shape mismatch")
        #expect(actual.dtype == reference.dtype, "\(label) dtype mismatch")
        #expect(isFinite(a).all().item(Bool.self), "\(label) non-finite actual")
        #expect(isFinite(r).all().item(Bool.self), "\(label) non-finite reference")
        let maxAbs = abs(a - r).max().item(Float.self)
        #expect(maxAbs <= tolerance, "\(label) maxAbs=\(maxAbs) > \(tolerance)")
    }

    @discardableResult
    static func installGGUFWeights(
        on model: MuseGlimmerTextModel,
        type: GGMLType,
        includeEmbedding: Bool
    ) throws -> [String: GGUFNativeLoader.Entry] {
        var entries: [String: GGUFNativeLoader.Entry] = [:]
        var packed: [(String, MLXArray)] = []
        let blockElems = type.block.elements
        for (path, module) in model.leafModules().flattened().sorted(by: { $0.0 < $1.0 }) {
            let weight: MLXArray
            if let linear = module as? Linear {
                guard linear.bias == nil else { continue }
                weight = linear.weight
            } else if includeEmbedding, let embedding = module as? Embedding {
                weight = embedding.weight
            } else {
                continue
            }
            let (rows, cols) = (weight.dim(0), weight.dim(1))
            guard cols.isMultiple(of: blockElems) else { continue }
            let host = contiguous(weight.asType(.float32)).asArray(Float.self)
            let encoded = [UInt8](try GGUFKQuantEncoderCore.encode(host, as: type))
            entries[path] = GGUFNativeLoader.Entry(type: type.name, dtype: "\(weight.dtype)")
            packed.append((path + ".weight", GGUFKernelTests.packed(encoded, rows: rows)))
        }
        try GGUFNativeLoader.install(entries, in: model)
        try model.update(parameters: ModuleParameters.unflattened(packed), verify: [.noUnusedKeys, .shapeMismatch])
        model.train(false)
        eval(model)
        return entries
    }

    static func disableFusionForReference(_ model: MuseGlimmerTextModel) {
        model.invalidateCompiledTraces()
        for layer in model.model.layers {
            let attn = layer.selfAttention
            _ = attn.fusedQKVGate.prepare([attn.queryProj, attn.keyProj, attn.valueProj, attn.gateProj], maxStackedBytes: 0)
            let mlp = layer.mlp
            _ = mlp.fusedGateUp.prepare([mlp.gateProj, mlp.upProj], maxStackedBytes: 0)
        }
    }
}

@Suite("Muse Glimmer zero-copy GGUFLinear QKVGate and GateUp fusion (#1790, #228)", .serialized)
struct W43GlimmerGGUFFusedProjectionTests {
    @Test(
        "Synthetic GGUFLinear GateUp SwiGLU fusion matches unfused across M=1,2,4,8,16,20 with 2x dispatch reduction",
        arguments: [GGMLType.q4K, .q8_0], [DType.float32, .bfloat16, .float16]
    )
    func syntheticGateUpParityAndDispatchCount(type: GGMLType, dtype: DType) throws {
        let gate = try W43GlimmerGGUFFixture.makeGGUFLinear(type: type, outputs: 64, inputs: 256, seed: 101)
        let up = try W43GlimmerGGUFFixture.makeGGUFLinear(type: type, outputs: 64, inputs: 256, seed: 202)
        let origGateBytes = gate.weight.asArray(UInt8.self)
        let origUpBytes = up.weight.asArray(UInt8.self)

        let group = MuseGlimmerFusedLinearGroup()
        var installed: [Linear] = []
        let shared = group.prepare([gate, up]) { installed = $0 }
        #expect(shared)
        #expect(group.traceState.count == 1)
        #expect(group.traceState.first is GGUFLinear)
        try #require(installed.count == 2)
        let viewGate = try #require(installed[0] as? GGUFLinear)
        let viewUp = try #require(installed[1] as? GGUFLinear)
        #expect(viewGate.type == type && viewGate.inputs == 256 && viewGate.weight.shape == gate.weight.shape)
        #expect(viewUp.type == type && viewUp.inputs == 256 && viewUp.weight.shape == up.weight.shape)
        #expect(viewGate.weight.asArray(UInt8.self) == origGateBytes)
        #expect(viewUp.weight.asArray(UInt8.self) == origUpBytes)

        let tol: Float = dtype == .float32 ? 1e-4 : 5e-2
        for rows in W43GlimmerGGUFFixture.verifyAndPrefillRows {
            let x = MLXRandom.normal([1, rows, 256], key: MLXRandom.key(UInt64(rows) &* 17 &+ 3)).asType(dtype)
            eval(x)
            let (fusedOut, fusedTel) = GGUFGlimmerFastKernels.withTelemetryScope {
                MuseGlimmerFusedProjections.projectGateUpSwiGLU(x, gate: viewGate, up: viewUp, cache: group, training: false)
            }
            let (refOut, refTel) = GGUFGlimmerFastKernels.withTelemetryScope {
                silu(gate(x)) * up(x)
            }
            W43GlimmerGGUFFixture.assertClose(fusedOut, refOut, tolerance: tol, label: "GateUp \(type.name) \(dtype) M=\(rows)")
            if Device.defaultDevice() == .gpu {
                #expect(W43GlimmerGGUFFixture.totalFastHits(refTel) == 2)
                let expectedHits: UInt64 = rows <= MuseGlimmerFusedLinearGroup.defaultMaxFusedRows ? 1 : 2
                #expect(W43GlimmerGGUFFixture.totalFastHits(fusedTel) == expectedHits)
            }
        }

        let xTrain = MLXRandom.normal([1, 4, 256], key: MLXRandom.key(9001)).asType(dtype)
        eval(xTrain)
        let trainOut = MuseGlimmerFusedProjections.projectGateUpSwiGLU(xTrain, gate: viewGate, up: viewUp, cache: group, training: true)
        W43GlimmerGGUFFixture.assertClose(trainOut, silu(gate(xTrain)) * up(xTrain), tolerance: tol, label: "GateUp training")
    }

    @Test(
        "Synthetic GGUFLinear QKVGate fusion matches unfused across M=1,2,4,8,16,20 with 4x dispatch reduction",
        arguments: [GGMLType.q4K, .q8_0], [DType.float32, .bfloat16]
    )
    func syntheticQKVGateParityAndDispatchCount(type: GGMLType, dtype: DType) throws {
        let q = try W43GlimmerGGUFFixture.makeGGUFLinear(type: type, outputs: 128, inputs: 256, seed: 301)
        let k = try W43GlimmerGGUFFixture.makeGGUFLinear(type: type, outputs: 32, inputs: 256, seed: 302)
        let v = try W43GlimmerGGUFFixture.makeGGUFLinear(type: type, outputs: 32, inputs: 256, seed: 303)
        let g = try W43GlimmerGGUFFixture.makeGGUFLinear(type: type, outputs: 128, inputs: 256, seed: 304)

        let group = MuseGlimmerFusedLinearGroup()
        var installed: [Linear] = []
        #expect(group.prepare([q, k, v, g]) { installed = $0 })
        #expect(group.traceState.count == 1 && group.traceState.first is GGUFLinear)
        try #require(installed.count == 4)
        for (view, orig) in zip(installed, [q, k, v, g]) {
            let gv = try #require(view as? GGUFLinear)
            #expect(gv.weight.asArray(UInt8.self) == orig.weight.asArray(UInt8.self))
        }
        let viewLinears = MuseGlimmerQKVGateLinears(query: installed[0], key: installed[1], value: installed[2], gate: installed[3])

        let tol: Float = dtype == .float32 ? 1e-3 : 5e-2
        for rows in W43GlimmerGGUFFixture.verifyAndPrefillRows {
            let x = MLXRandom.normal([1, rows, 256], key: MLXRandom.key(UInt64(rows) &* 29 &+ 11)).asType(dtype)
            eval(x)
            let (fused, fusedTel) = GGUFGlimmerFastKernels.withTelemetryScope {
                MuseGlimmerFusedProjections.projectQKVAndGate(x, linears: viewLinears, cache: group, training: false)
            }
            let (ref, refTel) = GGUFGlimmerFastKernels.withTelemetryScope {
                (q(x), k(x), v(x), g(x))
            }
            W43GlimmerGGUFFixture.assertClose(fused.q, ref.0, tolerance: tol, label: "Q \(type.name) \(dtype) M=\(rows)")
            W43GlimmerGGUFFixture.assertClose(fused.k, ref.1, tolerance: tol, label: "K \(type.name) \(dtype) M=\(rows)")
            W43GlimmerGGUFFixture.assertClose(fused.v, ref.2, tolerance: tol, label: "V \(type.name) \(dtype) M=\(rows)")
            W43GlimmerGGUFFixture.assertClose(fused.gate, ref.3, tolerance: tol, label: "Gate \(type.name) \(dtype) M=\(rows)")
            if Device.defaultDevice() == .gpu {
                #expect(W43GlimmerGGUFFixture.totalFastHits(refTel) == 4)
                let expectedHits: UInt64 = rows <= MuseGlimmerFusedLinearGroup.defaultMaxFusedRows ? 1 : 4
                #expect(W43GlimmerGGUFFixture.totalFastHits(fusedTel) == expectedHits)
            }
        }
    }

    @Test("maxStackedBytes caps non-sharing GGUF fusion while allowViewSharing fuses odd-width large layers zero-copy")
    func maxStackedBytesRespectsNonSharingAndAllowsViewSharing() throws {
        let a = try W43GlimmerGGUFFixture.makeGGUFLinear(type: .q4K, outputs: 17, inputs: 256, seed: 401)
        let b = try W43GlimmerGGUFFixture.makeGGUFLinear(type: .q4K, outputs: 33, inputs: 256, seed: 402)
        let tinyCap = 1024
        #expect(a.weight.nbytes + b.weight.nbytes > tinyCap)

        let noShare = MuseGlimmerFusedLinearGroup()
        #expect(!noShare.prepare([a, b], maxStackedBytes: tinyCap))
        #expect(noShare.traceState.isEmpty)

        let withShare = MuseGlimmerFusedLinearGroup()
        var views: [Linear] = []
        #expect(withShare.prepare([a, b], maxStackedBytes: tinyCap) { views = $0 })
        #expect(withShare.traceState.count == 1 && withShare.traceState.first is GGUFLinear)
        #expect(views.count == 2)
        #expect(!withShare.prepare(views, maxStackedBytes: tinyCap) { _ in })
        #expect(withShare.traceState.count == 1)

        for rows in [1, 4, 20] {
            let x = MLXRandom.normal([1, rows, 256], key: MLXRandom.key(UInt64(409 + rows))).asType(.float32)
            eval(x)
            let outNoShare = noShare.project(x, linears: [a, b], training: false)
            let outShare = withShare.project(x, linears: views, training: false)
            W43GlimmerGGUFFixture.assertClose(outShare[0], outNoShare[0], tolerance: 1e-4, label: "odd cap-bypass 0 M=\(rows)")
            W43GlimmerGGUFFixture.assertClose(outShare[1], outNoShare[1], tolerance: 1e-4, label: "odd cap-bypass 1 M=\(rows)")
        }
    }
}

extension W43GlimmerGGUFFusedProjectionTests {
    @Test("Heterogeneous GGMLType, mismatched inputs, non-nil bias, permuted/Hadamard/preScale, and malformed weights fall back safely to polymorphic")
    func unsafeConfigurationsFallBackToPolymorphic() throws {
        let q4k = try W43GlimmerGGUFFixture.makeGGUFLinear(type: .q4K, outputs: 32, inputs: 256, seed: 501)
        let q6k = try W43GlimmerGGUFFixture.makeGGUFLinear(type: .q6K, outputs: 32, inputs: 256, seed: 502)
        let q8 = try W43GlimmerGGUFFixture.makeGGUFLinear(type: .q8_0, outputs: 32, inputs: 256, seed: 503)
        let wideQ4K = try W43GlimmerGGUFFixture.makeGGUFLinear(type: .q4K, outputs: 32, inputs: 512, seed: 504)
        let biased = Linear(256, 32, bias: true)
        biased.train(false)
        let permuted = try W43GlimmerGGUFFixture.makeGGUFLinear(
            type: .q4K, outputs: 32, inputs: 256, seed: 505, flags: W43GGUFLinearFlags(permutedInput: true)
        )
        let hadamard = try W43GlimmerGGUFFixture.makeGGUFLinear(
            type: .q4K, outputs: 32, inputs: 256, seed: 506, flags: W43GGUFLinearFlags(hadamardBlock: 64, hasPreScale: true)
        )
        let preScaled = try W43GlimmerGGUFFixture.makeGGUFLinear(
            type: .q4K, outputs: 32, inputs: 256, seed: 507, flags: W43GGUFLinearFlags(hasPreScale: true)
        )
        let wrongDType = try W43GlimmerGGUFFixture.makeGGUFLinear(type: .q4K, outputs: 32, inputs: 256, seed: 508)
        try wrongDType.update(parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([32, 144], dtype: .float32)]), verify: .none)
        let wrongWidth = try W43GlimmerGGUFFixture.makeGGUFLinear(type: .q4K, outputs: 32, inputs: 256, seed: 509)
        try wrongWidth.update(parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([32, 140], dtype: .uint8)]), verify: .none)

        let fallbackPairs: [(String, [Linear], Bool)] = [
            ("q4k+q6k", [q4k, q6k], true),
            ("q4k+q8_0", [q4k, q8], true),
            ("mismatched-inputs", [q4k, wideQ4K], false),
            ("gguf+biased-dense", [q4k, biased], true),
            ("biased-dense-pair", [biased, biased], true),
            ("permuted-input", [q4k, permuted], true),
            ("hadamard-gguf", [hadamard, hadamard], true),
            ("prescaled-gguf", [preScaled, preScaled], true),
            ("wrong-weight-dtype", [q4k, wrongDType], false),
            ("wrong-row-bytes", [q4k, wrongWidth], false),
            ("single-linear", [q4k], true),
        ]

        let x = MLXRandom.normal([1, 4, 256], key: MLXRandom.key(599)).asType(.float32)
        eval(x)
        for (label, pair, canProject) in fallbackPairs {
            let group = MuseGlimmerFusedLinearGroup()
            var installCalled = false
            let shared = group.prepare(pair) { _ in installCalled = true }
            #expect(!shared && !installCalled && group.traceState.isEmpty, "\(label) unexpectedly fused")
            guard canProject else { continue }
            let got = group.project(x, linears: pair, training: false)
            #expect(got.count == pair.count, "\(label) output count mismatch")
            for (actual, linear) in zip(got, pair) {
                W43GlimmerGGUFFixture.assertClose(actual, linear(x), tolerance: 1e-5, label: "\(label) fallback output")
            }
        }
    }

    @Test("View-sharing survives invalidation, single-view parameter update without aliasing, and module replacement (DJ-13, DJ-17)")
    func viewSharingInvalidationAndMutationSafety() throws {
        let model = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        try W43GlimmerGGUFFixture.installGGUFWeights(on: model, type: .q4K, includeEmbedding: false)
        let layer = model.model.layers[0]
        let origQ = layer.selfAttention.queryProj
        let origGate = layer.mlp.gateProj
        let origUpBytes = layer.mlp.upProj.weight.asArray(UInt8.self)

        #expect(layer.prepareFusedPacks(installViews: true))
        #expect(layer.selfAttention.fusedTraceState.first is GGUFLinear)
        #expect(layer.mlp.fusedTraceState.first is GGUFLinear)
        #expect(layer.selfAttention.queryProj !== origQ)
        #expect(layer.mlp.gateProj !== origGate)
        #expect(layer.selfAttention.queryProj is GGUFLinear && layer.mlp.gateProj is GGUFLinear)

        let x4 = MLXRandom.normal([1, 4, 256], key: MLXRandom.key(601)).asType(.float32)
        let x20 = MLXRandom.normal([1, 20, 256], key: MLXRandom.key(602)).asType(.float32)
        eval(x4, x20)
        let baseMlp4 = layer.mlp(x4)
        let baseMlp20 = layer.mlp(x20)
        eval(baseMlp4, baseMlp20)

        layer.invalidateFusedCache()
        layer.invalidateCompiledTraces()
        #expect(layer.selfAttention.fusedTraceState.isEmpty && layer.mlp.fusedTraceState.isEmpty)
        W43GlimmerGGUFFixture.assertClose(layer.mlp(x4), baseMlp4, tolerance: 1e-4, label: "post-invalidate M=4")
        W43GlimmerGGUFFixture.assertClose(layer.mlp(x20), baseMlp20, tolerance: 1e-4, label: "post-invalidate M=20")
        #expect(layer.mlp.fusedTraceState.first is GGUFLinear)

        let newGate = try W43GlimmerGGUFFixture.makeGGUFLinear(
            type: .q4K, outputs: 512, inputs: 256, seed: 677, flags: W43GGUFLinearFlags(scale: 0.03)
        )
        try layer.mlp.update(parameters: ModuleParameters.unflattened(["gate_proj.weight": newGate.weight]), verify: .none)
        #expect(layer.mlp.fusedTraceState.isEmpty)
        #expect(layer.mlp.upProj.weight.asArray(UInt8.self) == origUpBytes)
        let updatedMlp4 = layer.mlp(x4)
        eval(updatedMlp4)
        #expect(abs(updatedMlp4 - baseMlp4).max().item(Float.self) > 1e-3)
        let expectedHidden = silu(newGate(x4)) * layer.mlp.upProj(x4)
        W43GlimmerGGUFFixture.assertClose(updatedMlp4, layer.mlp.downProj(expectedHidden), tolerance: 1e-3, label: "updated gate_proj")

        let replacementV = try W43GlimmerGGUFFixture.makeGGUFLinear(
            type: .q4K, outputs: 128, inputs: 256, seed: 688, flags: W43GGUFLinearFlags(scale: 0.03)
        )
        let preVPos = MuseGlimmerTextAttention.resolvePositions(batch: 1, length: 4, ropeOffset: nil)
        let preAttnV = layer.selfAttention.prepareQKVAndGate(x4, positions: preVPos).values
        eval(preAttnV)
        try layer.selfAttention.update(modules: ModuleChildren(values: ["v_proj": .value(replacementV)]), verify: .none)
        #expect(layer.selfAttention.fusedTraceState.isEmpty)
        let postAttnV = layer.selfAttention.prepareQKVAndGate(x4, positions: preVPos).values
        eval(postAttnV)
        #expect(abs(postAttnV - preAttnV).max().item(Float.self) > 1e-3)
        let expectedV = replacementV(x4).reshaped(1, 4, 2, 64).transposed(0, 2, 1, 3)
        W43GlimmerGGUFFixture.assertClose(postAttnV, expectedV, tolerance: 1e-3, label: "replaced v_proj")
    }
}

extension W43GlimmerGGUFFusedProjectionTests {
    @Test("Native GGUF loading defers both projection packs until the factory releases checkpoint arrays (#1790)")
    func nativeGGUFLoadDefersGlimmerPacks() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let ids: [Int32] = [3, 14, 29, 61]
        let expected = try Self.writeGlimmerCheckpoint(to: directory, ids: ids)
        let container = try #require(try await GGUFNativeLoader.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader()))
        try await container.perform { context in
            let loaded = try #require(context.model as? MuseGlimmerTextModel)
            #expect(!loaded.defersNativeGGUFPreparation)
            try #require(loaded.model.layers.count == 4)
            for layer in loaded.model.layers {
                let qkv = try #require(layer.selfAttention.fusedTraceState.first as? GGUFLinear)
                let up = try #require(layer.mlp.fusedTraceState.first as? GGUFLinear)
                #expect(!layer.prepareFusedPacks(installViews: true))
                #expect(layer.selfAttention.fusedTraceState.first === qkv)
                #expect(layer.mlp.fusedTraceState.first === up)
            }
            let logits = loaded(MLXArray(ids)[.newAxis], cache: nil).asType(.float32)
            W43GlimmerGGUFFixture.assertClose(logits, MLXArray(expected, logits.shape), tolerance: 2e-3, label: "reloaded Q4_K")
        }
    }

    private static func writeGlimmerCheckpoint(to directory: URL, ids: [Int32]) throws -> [Float] {
        let family = TinyModel.Family.museGlimmer30BScale
        let direct = try #require(try TinyModel.make(family) as? MuseGlimmerTextModel)
        let entries = try W43GlimmerGGUFFixture.installGGUFWeights(on: direct, type: .q4K, includeEmbedding: false)
        let mapping = String(decoding: try JSONEncoder().encode(entries), as: UTF8.self)
        let config = "{\"gguf_quantization\":\(mapping)," + family.config.dropFirst()
        try Data(config.utf8).write(to: directory.appending(component: "config.json"))
        try Data("{}".utf8).write(to: directory.appending(component: "tokenizer_config.json"))
        try save(arrays: Dictionary(uniqueKeysWithValues: direct.parameters().flattened()), url: directory.appending(component: "model.safetensors"))
        direct.defersNativeGGUFPreparation = true
        try direct.prepare()
        for layer in direct.model.layers {
            #expect(layer.selfAttention.fusedTraceState.isEmpty)
            #expect(layer.mlp.fusedTraceState.isEmpty)
        }
        direct.defersNativeGGUFPreparation = false
        try direct.prepare()
        return direct(MLXArray(ids)[.newAxis], cache: nil).asType(.float32).asArray(Float.self)
    }
}

extension W43GlimmerGGUFFusedProjectionTests {
    @Test("TinyModel.make(.museGlimmer30BScale) Q4_K GGUFLinear fused model matches unfused logits, greedy tokens, and cuts layer dispatches 2x (#228)")
    func tinyModelMuseGlimmer30BScaleQ4KParity() throws {
        let fused = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        let unfused = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        try W43GlimmerGGUFFixture.installGGUFWeights(on: fused, type: .q4K, includeEmbedding: false)
        try W43GlimmerGGUFFixture.installGGUFWeights(on: unfused, type: .q4K, includeEmbedding: false)
        try fused.prepare()
        W43GlimmerGGUFFixture.disableFusionForReference(unfused)
        fused.train(false)
        unfused.train(false)
        eval(fused, unfused)

        for layer in fused.model.layers {
            #expect(layer.selfAttention.fusedTraceState.first is GGUFLinear)
            #expect(layer.mlp.fusedTraceState.first is GGUFLinear)
        }
        for layer in unfused.model.layers {
            #expect(layer.selfAttention.fusedTraceState.isEmpty)
            #expect(layer.mlp.fusedTraceState.isEmpty)
        }

        let fusedCache = try fused.newCache(parameters: nil)
        let unfusedCache = try unfused.newCache(parameters: nil)
        let prefillPrompt: [Int32] = (0 ..< 20).map { Int32(($0 * 13 + 7) % 240) + 1 }
        let fusedPrefill = fused(MLXArray(prefillPrompt).reshaped(1, 20), cache: fusedCache)
        let unfusedPrefill = unfused(MLXArray(prefillPrompt).reshaped(1, 20), cache: unfusedCache)
        W43GlimmerGGUFFixture.assertClose(fusedPrefill, unfusedPrefill, tolerance: 2e-3, label: "30BScale Q4K prefill M=20")

        for length in [1, 2, 4, 8, 16] {
            let chunk: [Int32] = (0 ..< length).map { Int32(($0 * 19 + length * 7 + 3) % 240) + 1 }
            let input = MLXArray(chunk).reshaped(1, length)
            let got = fused(input, cache: fusedCache)
            let ref = unfused(input, cache: unfusedCache)
            W43GlimmerGGUFFixture.assertClose(got, ref, tolerance: 2e-3, label: "30BScale Q4K verify M=\(length)")
        }

        let params = GenerateParameters(maxTokens: 10, temperature: 0)
        let prompt = MLXArray([Int32(5), 19, 37, 71, 103, 149])
        let fusedTokens = Array(try TokenIterator(input: LMInput(tokens: prompt), model: fused, parameters: params))
        let unfusedTokens = Array(try TokenIterator(input: LMInput(tokens: prompt), model: unfused, parameters: params))
        #expect(fusedTokens == unfusedTokens)

        if Device.defaultDevice() == .gpu {
            let x1 = MLXRandom.normal([1, 1, 256], key: MLXRandom.key(777)).asType(.float32)
            eval(x1)
            let pos1 = MuseGlimmerTextAttention.resolvePositions(batch: 1, length: 1, ropeOffset: nil)
            let (_, fusedTel) = GGUFGlimmerFastKernels.withTelemetryScope {
                _ = fused.model.layers[0].selfAttention.prepareQKVAndGate(x1, positions: pos1)
                _ = fused.model.layers[0].mlp(x1)
            }
            let (_, unfusedTel) = GGUFGlimmerFastKernels.withTelemetryScope {
                _ = unfused.model.layers[0].selfAttention.prepareQKVAndGate(x1, positions: pos1)
                _ = unfused.model.layers[0].mlp(x1)
            }
            #expect(W43GlimmerGGUFFixture.totalFastHits(fusedTel) == 3)
            #expect(W43GlimmerGGUFFixture.totalFastHits(unfusedTel) == 7)
        }
    }

    @Test("TinyModel.make(.museGlimmerText) Q8_0 GGUFLinear and GGUFEmbedding fused model matches unfused greedy decode (#228)")
    func tinyModelMuseGlimmerTextQ8Parity() throws {
        let fused = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let unfused = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        try W43GlimmerGGUFFixture.installGGUFWeights(on: fused, type: .q8_0, includeEmbedding: true)
        try W43GlimmerGGUFFixture.installGGUFWeights(on: unfused, type: .q8_0, includeEmbedding: true)
        try fused.prepare()
        W43GlimmerGGUFFixture.disableFusionForReference(unfused)
        fused.train(false)
        unfused.train(false)
        eval(fused, unfused)

        #expect(fused.model.embedTokens is GGUFEmbedding)
        for layer in fused.model.layers {
            #expect(layer.selfAttention.fusedTraceState.first is GGUFLinear)
            #expect(layer.mlp.fusedTraceState.first is GGUFLinear)
        }
        let prompt: [Int32] = [5, 19, 33, 71, 14, 42]
        let input = MLXArray(prompt).reshaped(1, prompt.count)
        W43GlimmerGGUFFixture.assertClose(fused(input, cache: nil), unfused(input, cache: nil), tolerance: 2e-3, label: "TinyText Q8_0 logits")
        let params = GenerateParameters(maxTokens: 10, temperature: 0)
        let fusedTokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: fused, parameters: params))
        let unfusedTokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: unfused, parameters: params))
        #expect(fusedTokens == unfusedTokens)
    }
}
