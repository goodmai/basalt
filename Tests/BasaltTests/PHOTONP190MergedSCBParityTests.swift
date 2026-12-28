import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("PHOTON P190 Merged SCB Guard, Prompt-Only j<P Decode Mask & Lag-4 Parity (#1421, #1492)")
struct PHOTONP190MergedSCBParityTests {
    private static let p190ConfigExtra = """
        "sparse_copy_bypass":{"enabled":true,"num_q_heads":4,"num_kv_heads":2,"head_dim":4,
        "conv_kernel":4,"block_size":2,"top_k_blocks":1,"local_window":2,"min_copy_distance":4,
        "use_rope":false,"has_sink":true,"per_head_gate":true},
        """

    private static let dist1ConfigExtra = """
        "sparse_copy_bypass":{"enabled":true,"num_q_heads":4,"num_kv_heads":2,"head_dim":4,
        "conv_kernel":3,"block_size":2,"top_k_blocks":1,"local_window":2,"min_copy_distance":1,
        "use_rope":false,"has_sink":true,"per_head_gate":true},
        """

    private static let rotatedNoSinkConfigExtra = """
        "sparse_copy_bypass":{"enabled":true,"num_q_heads":4,"num_kv_heads":2,"head_dim":4,
        "conv_kernel":3,"block_size":2,"top_k_blocks":1,"local_window":2,"min_copy_distance":3,
        "use_rope":true,"has_sink":false,"per_head_gate":false},
        """

    private static func makeSCBModel(extra: String = p190ConfigExtra, dtype: DType = .float32) throws -> PHOTONModel {
        let tiny = try TinyModel.make(.photon, adding: extra)
        let model = try #require(tiny as? PHOTONModel)
        let bypass = try #require(model.sparseCopyBypass)
        try installDeterministicSCBWeights(into: bypass, projectionDType: dtype)
        return model
    }

    private static func field(_ shape: [Int], _ seed: Int) -> MLXArray {
        let count = shape.reduce(1, *)
        var values: [Float] = []
        values.reserveCapacity(count)
        for index in 0 ..< count {
            let code = index * 13 + (index / 5) * 7 + seed * 23 + (index * index) % 97
            values.append(Float(code % 43 - 21) / 64.0)
        }
        return MLXArray(values).reshaped(shape)
    }

    private static func installDeterministicSCBWeights(
        into module: PHOTONSparseCopyBypass,
        projectionDType: DType = .float32
    ) throws {
        let weightedKeys = ["q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "k_conv.weight"]
        let pairs = module.parameters().flattened().map { key, initial -> (String, MLXArray) in
            if let seed = weightedKeys.firstIndex(of: key) {
                return (key, field(initial.shape, seed + 1).asType(projectionDType))
            }
            if key == "gate_alpha" {
                let values = module.spec.perHeadGate ? MLXArray([Float(0.875), -0.5, 0.25, 0.375]) : MLXArray(Float(0.5))
                return (key, values.asType(.float32))
            }
            if key == "sink_logit" {
                return (key, MLXArray([Float(1.0), -0.25, 2.0, 0.5]).asType(.float32))
            }
            return (key, MLXArray.ones(initial.shape, dtype: projectionDType))
        }
        try module.update(parameters: ModuleParameters.unflattened(pairs), verify: .all)
    }

    private static func snapshotWeights(of model: PHOTONModel) -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            weights[key] = value + MLXArray(Float(0)).asType(value.dtype)
        }
        return weights
    }

    private static func makeMixedP190Weights(from model: PHOTONModel) -> [String: MLXArray] {
        var weights = snapshotWeights(of: model)
        for (key, tensor) in weights where key.hasPrefix(PHOTONSCBCheckpointValidator.keyPrefix) {
            if key == PHOTONSCBCheckpointValidator.gateAlphaKey || key == PHOTONSCBCheckpointValidator.sinkLogitKey {
                weights[key] = tensor.asType(.float32)
            } else {
                weights[key] = tensor.asType(.bfloat16)
            }
        }
        return weights
    }

    @Test("Complete 10-tensor P190 SCB checkpoint passes fail-closed guard while dropping only k_conv.weight fails closed without warm-start")
    func p190SCBInventoryAndCodex11604DropKConvGuard() throws {
        let model = try Self.makeSCBModel(extra: Self.p190ConfigExtra, dtype: .bfloat16)
        let validWeights = Self.makeMixedP190Weights(from: model)
        let expectedShapes = PHOTONSCBCheckpointValidator.expectedTensorShapes(for: model.configuration)
        #expect(expectedShapes.count == 10)
        #expect(expectedShapes[PHOTONSCBCheckpointValidator.kConvWeightKey] == [8, 4, 1])
        #expect(expectedShapes[PHOTONSCBCheckpointValidator.gateAlphaKey] == [4])
        #expect(expectedShapes[PHOTONSCBCheckpointValidator.sinkLogitKey] == [4])

        let report = try PHOTONSCBCheckpointValidator.validate(weights: validWeights, configuration: model.configuration)
        #expect(report.scbDeclared && report.validatedTensorCount == 10 && report.hasSink && report.perHeadGate)

        try model.applyValidatedWeights(validWeights)
        try model.prepare()
        let beforeKConv = try #require(model.sparseCopyBypass?.keyConvolution.weight) + MLXArray(Float(0)).asType(.bfloat16)
        eval(beforeKConv)

        var missingKConv = validWeights
        missingKConv.removeValue(forKey: PHOTONSCBCheckpointValidator.kConvWeightKey)
        #expect(throws: BasaltError.self) {
            _ = try PHOTONSCBCheckpointValidator.validate(weights: missingKConv, configuration: model.configuration)
        }
        #expect(throws: BasaltError.self) {
            try model.applyValidatedWeights(missingKConv)
        }
        let afterKConv = try #require(model.sparseCopyBypass?.keyConvolution.weight)
        eval(afterKConv)
        #expect((beforeKConv .== afterKConv).all().item(Bool.self))

        let poisoned = model.sanitize(weights: missingKConv, metadata: ["format": "mlx"])
        #expect(poisoned[PHOTONSCBCheckpointValidator.kConvWeightKey] == nil)
        #expect(poisoned[PHOTONSCBCheckpointValidator.validationFailureSentinelKey] != nil)
        #expect(throws: (any Error).self) {
            try model.update(parameters: ModuleParameters.unflattened(poisoned), verify: [.all])
        }
        #expect(throws: BasaltError.self) {
            try model.prepare()
        }

        let recovered = model.sanitize(weights: validWeights, metadata: ["format": "mlx"])
        #expect(recovered[PHOTONSCBCheckpointValidator.validationFailureSentinelKey] == nil)
        try model.update(parameters: ModuleParameters.unflattened(recovered), verify: [.all])
        try model.prepare()
    }
}

extension PHOTONP190MergedSCBParityTests {
    @Test("Dropping any single SCB tensor, PyTorch k_conv layout, non-finite values, or bad dtypes all fail closed")
    func scbCheckpointValidatorShapeAndNumericGuards() throws {
        let model = try Self.makeSCBModel(extra: Self.p190ConfigExtra, dtype: .float32)
        let validWeights = Self.snapshotWeights(of: model)
        let scbKeys = PHOTONSCBCheckpointValidator.expectedTensorShapes(for: model.configuration).keys.sorted()
        #expect(scbKeys.count == 10)

        for key in scbKeys {
            var dropped = validWeights
            dropped.removeValue(forKey: key)
            #expect(throws: BasaltError.self) {
                _ = try PHOTONSCBCheckpointValidator.validate(weights: dropped, configuration: model.configuration)
            }
        }

        var pytorchConv = validWeights
        pytorchConv[PHOTONSCBCheckpointValidator.kConvWeightKey] = MLXArray.ones([8, 1, 4], dtype: .bfloat16)
        #expect(throws: BasaltError.self) {
            _ = try PHOTONSCBCheckpointValidator.validate(weights: pytorchConv, configuration: model.configuration)
        }

        var scalarGate = validWeights
        scalarGate[PHOTONSCBCheckpointValidator.gateAlphaKey] = MLXArray(Float(0.25))
        #expect(throws: BasaltError.self) {
            _ = try PHOTONSCBCheckpointValidator.validate(weights: scalarGate, configuration: model.configuration)
        }

        var nanGate = validWeights
        nanGate[PHOTONSCBCheckpointValidator.gateAlphaKey] = MLXArray([Float(0.1), .nan, 0.2, 0.3])
        #expect(throws: BasaltError.self) {
            _ = try PHOTONSCBCheckpointValidator.validate(weights: nanGate, configuration: model.configuration)
        }
        let nanPoisoned = model.sanitize(weights: nanGate, metadata: [:])
        #expect(nanPoisoned[PHOTONSCBCheckpointValidator.validationFailureSentinelKey] != nil)
        #expect(throws: (any Error).self) {
            try model.update(parameters: ModuleParameters.unflattened(nanPoisoned), verify: [.all])
        }

        var infSink = validWeights
        infSink[PHOTONSCBCheckpointValidator.sinkLogitKey] = MLXArray([Float(1.0), .infinity, 2.0, 0.5])
        #expect(throws: BasaltError.self) {
            _ = try PHOTONSCBCheckpointValidator.validate(weights: infSink, configuration: model.configuration)
        }

        var intConv = validWeights
        intConv[PHOTONSCBCheckpointValidator.kConvWeightKey] = MLXArray.ones([8, 4, 1], dtype: .int32)
        #expect(throws: BasaltError.self) {
            _ = try PHOTONSCBCheckpointValidator.validate(weights: intConv, configuration: model.configuration)
        }
    }

    @Test("SCB validator rejects stray SCB weights on disabled configs and extra sink tensors when has_sink is false")
    func scbCheckpointValidatorConfigMismatchGuards() throws {
        let noSCBModel = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let plainWeights = Self.snapshotWeights(of: noSCBModel)
        let plainReport = try PHOTONSCBCheckpointValidator.validate(weights: plainWeights, configuration: noSCBModel.configuration)
        #expect(!plainReport.scbDeclared && plainReport.validatedTensorCount == 0)

        var straySCB = plainWeights
        straySCB[PHOTONSCBCheckpointValidator.gateAlphaKey] = MLXArray([Float(0.1), 0.2, 0.3, 0.4])
        #expect(throws: BasaltError.self) {
            _ = try PHOTONSCBCheckpointValidator.validate(weights: straySCB, configuration: noSCBModel.configuration)
        }

        let noSinkModel = try Self.makeSCBModel(extra: Self.rotatedNoSinkConfigExtra)
        var extraSink = Self.snapshotWeights(of: noSinkModel)
        let validNoSink = try PHOTONSCBCheckpointValidator.validate(weights: extraSink, configuration: noSinkModel.configuration)
        #expect(validNoSink.scbDeclared && validNoSink.validatedTensorCount == 9 && !validNoSink.hasSink)
        extraSink[PHOTONSCBCheckpointValidator.sinkLogitKey] = MLXArray([Float(1), 1, 1, 1])
        #expect(throws: BasaltError.self) {
            _ = try PHOTONSCBCheckpointValidator.validate(weights: extraSink, configuration: noSinkModel.configuration)
        }
    }
}

extension PHOTONP190MergedSCBParityTests {
    private struct ReferenceMaskGeometry {
        let spec: PHOTONSparseCopySpec
        let offset: Int
        let fullLen: Int
        let clampedP: Int
        let scale: Float
    }

    private static func referencePromptOnlySCB(
        bypass: PHOTONSparseCopyBypass,
        model: PHOTONModel,
        hidden: MLXArray,
        history: MLXArray,
        promptLength: Int
    ) -> (output: MLXArray, weights: MLXArray) {
        let spec = bypass.spec
        let batch = hidden.dim(0)
        let qLen = hidden.dim(1)
        let fullLen = history.dim(1)
        let offset = fullLen - qLen
        let clampedP = max(0, min(promptLength, fullLen))
        if fullLen < spec.minimumDistance || clampedP == 0 {
            return (hidden, MLXArray.zeros([batch, spec.queryHeads, qLen, fullLen], dtype: .float32))
        }
        let scale = 1.0 / Float(spec.headDimension).squareRoot()
        let qRaw = bypass.queryNorm(
            bypass.queryProjection(bypass.queryInputNorm(hidden)).reshaped(batch, qLen, spec.queryHeads, spec.headDimension)
        ).transposed(0, 2, 1, 3)
        let queries = spec.useRoPE
            ? RoPE(dimensions: spec.headDimension, traditional: false, base: model.configuration.ropeTheta)(qRaw, offset: offset + 1)
            : qRaw
        let groups = spec.queryHeads / spec.keyValueHeads
        let kBase = history[0..., 0..., 1, 0...].reshaped(batch, fullLen, spec.keyValueHeads, spec.headDimension).transposed(0, 2, 1, 3)
        let vBase = history[0..., 0..., 2, 0...].reshaped(batch, fullLen, spec.keyValueHeads, spec.headDimension).transposed(0, 2, 1, 3)
        let keys = groups > 1 ? repeated(kBase, count: groups, axis: 1) : kBase
        let values = groups > 1 ? repeated(vBase, count: groups, axis: 1) : vBase
        let geom = ReferenceMaskGeometry(spec: spec, offset: offset, fullLen: fullLen, clampedP: clampedP, scale: scale)
        let refMask = referencePromptOnlyMask(queries: queries.asType(.float32), keys: keys, geom: geom)
        let scores = matmul(queries.asType(.float32), keys.asType(.float32).transposed(0, 1, 3, 2)) * scale
        let mask4D = refMask.expandedDimensions(axis: 1)
        let masked = MLX.where(mask4D, scores, MLXArray(Float(-1e9)))
        let weights: MLXArray
        if let sink = bypass.sinkLogit {
            let extra = broadcast(sink.asType(.float32).reshaped(1, -1, 1, 1), to: [batch, spec.queryHeads, qLen, 1])
            weights = softmax(concatenated([masked, extra], axis: -1), axis: -1)[.ellipsis, ..<fullLen]
        } else {
            weights = softmax(masked, axis: -1) * mask4D.asType(.float32)
        }
        let attended = matmul(weights.asType(values.dtype), values)
        let gate = tanh(bypass.gateAlpha.asType(.float32)).asType(attended.dtype)
        let gated = spec.perHeadGate ? attended * gate.reshaped(1, spec.queryHeads, 1, 1) : attended
        let projected = bypass.outputProjection(gated.transposed(0, 2, 1, 3).reshaped(batch, qLen, spec.queryWidth))
        let delta = spec.perHeadGate ? projected : projected * gate
        return (hidden + delta.asType(hidden.dtype), weights)
    }

    private static func referencePromptOnlyMask(
        queries: MLXArray,
        keys: MLXArray,
        geom: ReferenceMaskGeometry
    ) -> MLXArray {
        let spec = geom.spec
        let positions = MLXArray(0 ..< geom.fullLen)
        let ends = MLXArray(geom.offset ..< (geom.offset + queries.dim(2))) + (2 - spec.minimumDistance)
        let end = MLX.minimum(MLX.maximum(ends, 0), geom.clampedP).reshaped(1, -1, 1)
        let local = (positions .< end) .&& (positions .>= end - spec.localWindow)
        let promptBlocks = geom.clampedP / spec.blockSize
        guard promptBlocks > 0, spec.topKBlocks > 0 else {
            return local .&& (positions .< geom.clampedP)
        }
        let blockEnds = MLXArray(1 ... promptBlocks) * spec.blockSize
        let valid = blockEnds .<= end
        let selected: MLXArray
        if promptBlocks > spec.topKBlocks {
            let chunks = keys[0..., 0..., ..<(promptBlocks * spec.blockSize), 0...]
                .reshaped(keys.dim(0), keys.dim(1), promptBlocks, spec.blockSize, spec.headDimension)
            let means = chunks.asType(.float32).mean(axis: 3).asType(keys.dtype).asType(.float32).transposed(0, 1, 3, 2)
            let bScores = matmul(queries, means).max(axis: 1) * geom.scale
            let ranked = MLX.where(valid, -bScores, MLXArray(Float.infinity))
            let top = argPartition(ranked, kth: spec.topKBlocks - 1, axis: -1)[.ellipsis, ..<spec.topKBlocks]
            selected = valid .&& putAlong(MLXArray.zeros(bScores.shape, dtype: .bool), top, values: MLXArray.ones(top.shape, dtype: .bool), axis: -1)
        } else {
            selected = valid
        }
        let expanded = repeated(selected, count: spec.blockSize, axis: -1)
        let tailLen = geom.fullLen - promptBlocks * spec.blockSize
        let fullBlocks = tailLen > 0
            ? concatenated([expanded, MLXArray.zeros([expanded.dim(0), expanded.dim(1), tailLen], dtype: .bool)], axis: -1)
            : expanded
        return (local .|| fullBlocks) .&& (positions .< geom.clampedP)
    }
}

extension PHOTONP190MergedSCBParityTests {
    @Test(
        "Prompt-only SCB j<P matches reference mask with strictly zero generated-key mass while keeping prefill bitwise equal",
        arguments: [p190ConfigExtra, dist1ConfigExtra, rotatedNoSinkConfigExtra]
    )
    func promptOnlyDecodeZeroGeneratedMassAndReferenceParity(configExtra: String) throws {
        let model = try Self.makeSCBModel(extra: configExtra)
        let bypass = try #require(model.sparseCopyBypass)
        let promptLength = 9
        let totalLength = 17
        let hidden = Self.field([1, totalLength, 64], 11)
        let tokens = Self.field([1, totalLength, 64], 17)

        let prefillHistory = bypass.appending(tokens[0..., ..<promptLength, 0...], to: nil)
        let prefillHidden = hidden[0..., ..<promptLength, 0...]
        let prefillStock = bypass.evaluateWithWeights(prefillHidden, history: prefillHistory, allowedKeyUpperBound: nil)
        let prefillClamped = bypass.evaluateWithWeights(prefillHidden, history: prefillHistory, allowedKeyUpperBound: promptLength)
        eval(prefillStock.output, prefillClamped.output, prefillStock.attentionWeights, prefillClamped.attentionWeights)
        #expect((prefillStock.output .== prefillClamped.output).all().item(Bool.self))
        #expect((prefillStock.attentionWeights .== prefillClamped.attentionWeights).all().item(Bool.self))

        var history = prefillHistory
        var observedStockGeneratedMass = 0.0
        for stepIndex in promptLength ..< totalLength {
            let span = stepIndex ..< (stepIndex + 1)
            history = bypass.appending(tokens[0..., span, 0...], to: history)
            let stepHidden = hidden[0..., span, 0...]
            let stockStep = bypass.evaluateWithWeights(stepHidden, history: history, allowedKeyUpperBound: nil)
            let clampedStep = bypass.evaluateWithWeights(stepHidden, history: history, allowedKeyUpperBound: promptLength)
            let ref = Self.referencePromptOnlySCB(
                bypass: bypass, model: model, hidden: stepHidden, history: history, promptLength: promptLength
            )
            eval(stockStep.attentionWeights, clampedStep.output, clampedStep.attentionWeights, ref.output, ref.weights)

            #expect(clampedStep.attentionWeights[0..., 0..., 0..., promptLength...].max().item(Float.self) == 0.0)
            let flatWeights = clampedStep.attentionWeights[0, 0, 0, 0...].asArray(Float.self).map(Double.init)
            let sinkScalar = clampedStep.sinkWeights?[0, 0, 0, 0].item(Float.self) ?? 0.0
            let massReport = try PHOTONSCBAttentionMassReport.fromWeights(
                flatWeights, promptLength: promptLength, sinkMass: Double(sinkScalar)
            )
            #expect(massReport.generatedKeyMass == 0.0 && massReport.generatedKeyMassRatio == 0.0 && !massReport.isLoopCollapseRisk)
            observedStockGeneratedMass += Double(stockStep.attentionWeights[0..., 0..., 0..., promptLength...].sum().item(Float.self))
            #expect(abs(clampedStep.output - ref.output).max().item(Float.self) < 1e-5)
            #expect(abs(clampedStep.attentionWeights - ref.weights).max().item(Float.self) < 1e-6)
            #expect((clampedStep.output.argMax(axis: -1) .== ref.output.argMax(axis: -1)).all().item(Bool.self))
        }
        #expect(observedStockGeneratedMass > 0.0)
    }

    @Test("Perturbing generated KV entries past P leaves prompt-only SCB bitwise invariant and empty prompt returns hidden")
    func promptOnlyGeneratedInvarianceAndEmptyPromptEdge() throws {
        let model = try Self.makeSCBModel(extra: Self.p190ConfigExtra)
        let bypass = try #require(model.sparseCopyBypass)
        let promptLength = 9
        let totalLength = 17
        let hidden = Self.field([1, totalLength, 64], 11)
        let tokens = Self.field([1, totalLength, 64], 17)
        let history = bypass.appending(tokens, to: nil)
        let promptPart = history[0..., ..<promptLength, 0..., 0...]
        let genPart = history[0..., promptLength..., 0..., 0...] * Float(-3.5) + Float(1.25)
        let perturbed = concatenated([promptPart, genPart], axis: 1)
        let lastHidden = hidden[0..., (totalLength - 1)..., 0...]

        let origClamped = bypass(lastHidden, history: history, allowedKeyUpperBound: promptLength)
        let pertClamped = bypass(lastHidden, history: perturbed, allowedKeyUpperBound: promptLength)
        let origStock = bypass(lastHidden, history: history, allowedKeyUpperBound: nil)
        let pertStock = bypass(lastHidden, history: perturbed, allowedKeyUpperBound: nil)
        eval(origClamped, pertClamped, origStock, pertStock)
        #expect((origClamped .== pertClamped).all().item(Bool.self))
        #expect(abs(origStock - pertStock).max().item(Float.self) > 1e-4)

        let zeroPrompt = bypass.evaluateWithWeights(lastHidden, history: history, allowedKeyUpperBound: 0)
        eval(zeroPrompt.output, zeroPrompt.attentionWeights)
        #expect((zeroPrompt.output .== lastHidden).all().item(Bool.self))
        #expect(zeroPrompt.attentionWeights.max().item(Float.self) == 0.0)
    }
}

extension PHOTONP190MergedSCBParityTests {
    private static func runPrefill(
        model: PHOTONModel,
        input: LMInput,
        caches: [KVCache],
        mode: PHOTONDecodingMode,
        scbMode: PHOTONSCBKeyVisibilityMode
    ) throws -> (logits: MLXArray, state: LMOutput.State) {
        var state = LMOutput.State()
        state[PHOTONModel.decodingModeStateKey] = mode
        state[PHOTONModel.scbKeyVisibilityModeStateKey] = scbMode
        let prep = try model.prepare(input, cache: caches, state: state, prefill: PrefillParameters(stepSize: 4))
        let logits: MLXArray = switch prep {
        case .logits(let out): out.logits
        case .tokens(let rest): model(rest.batchedForForward, cache: caches, state: state).logits
        }
        return (logits, state)
    }

    @Test(
        "Live PHOTONModel prefill stays bitwise equal across modes while decode past P clamps SCB and preserves cache snapshots",
        arguments: [PHOTONDecodingMode.hierGen, .recGen]
    )
    func liveModelPrefillAndDecodeSCBClampingLifecycle(mode: PHOTONDecodingMode) throws {
        let model = try Self.makeSCBModel(extra: Self.dist1ConfigExtra)
        let promptIDs: [Int32] = [3, 7, 11, 15, 19, 23, 27, 31, 35]
        let promptInput = LMInput(tokens: MLXArray(promptIDs))

        let stockCaches = try model.newCache(parameters: nil)
        let stock = try Self.runPrefill(model: model, input: promptInput, caches: stockCaches, mode: mode, scbMode: .unrestrictedStock)
        let clampedCaches = try model.newCache(parameters: nil)
        let clamped = try Self.runPrefill(model: model, input: promptInput, caches: clampedCaches, mode: mode, scbMode: .promptOnlyClamped)
        eval(stock.logits, clamped.logits)
        #expect((stock.logits .== clamped.logits).all().item(Bool.self))

        let clampedFirst = try #require(clampedCaches.first as? PHOTONLevelCache)
        #expect(clampedFirst.scbPolicyState.promptLength == promptIDs.count)
        #expect(clampedFirst.scbPolicyState.visibilityMode == .promptOnlyClamped)

        let copied = try #require(clampedFirst.copy() as? PHOTONLevelCache)
        copied.scbPolicyState.promptLength = 2
        #expect(clampedFirst.scbPolicyState.promptLength == promptIDs.count)

        let levelCaches = model.resolveLevelCaches(clampedCaches)
        let snap = levelCaches.captureSnapshot()
        var badSnap = snap.levels[0]
        badSnap.scbPolicyState.promptLength = -1
        #expect(!clampedFirst.canRestore(from: badSnap))

        var decodeChanged = false
        for step in 0 ..< 4 {
            let nextTok = MLXArray([Int32(40 + step * 5)]).reshaped(1, 1)
            let sOut = model(LMInput.Text(tokens: nextTok), cache: stockCaches, state: stock.state).logits
            let cOut = model(LMInput.Text(tokens: nextTok), cache: clampedCaches, state: clamped.state).logits
            eval(sOut, cOut)
            if abs(sOut - cOut).max().item(Float.self) > 1e-5 { decodeChanged = true }
        }
        #expect(decodeChanged)
        try #require(levelCaches.restore(from: snap))
        #expect(clampedFirst.scbPolicyState.promptLength == promptIDs.count)
        try #require(levelCaches.trim(toTokenOffset: 0))
        #expect(clampedFirst.scbPolicyState.promptLength == nil)
    }

    @Test("Lag-4 monitor matches BasaltCore diagnostics and triggers adaptive SCB clamping with JSON-encodable runtime telemetry")
    func lag4MonitorAdaptiveClampingAndRuntimeTelemetry() throws {
        var monitor = PHOTONSCBLag4Monitor(chunkStride: 4)
        let loopTokens = [10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40]
        for token in loopTokens { monitor.record(token: token) }
        let expectedDiag = PHOTONRepetitionDiagnostics.analyze(tokens: loopTokens, chunkStride: 4)
        #expect(monitor.tokenCount == expectedDiag.tokenCount && monitor.totalTrigrams == expectedDiag.totalTrigrams)
        #expect(monitor.uniqueTrigrams == expectedDiag.uniqueTrigrams && monitor.period4MatchCount == expectedDiag.period4MatchCount)
        #expect(abs(monitor.seqRep3 - expectedDiag.seqRep3) < 1e-12 && abs(monitor.period4MatchRate - expectedDiag.period4MatchRate) < 1e-12)
        #expect(monitor.hasPeriod4Loop() == expectedDiag.hasPeriod4Loop() && monitor.diagnostics() == expectedDiag)

        let model = try Self.makeSCBModel(extra: Self.dist1ConfigExtra)
        #expect(throws: BasaltError.self) {
            try model.configureSCBKeyVisibilityMode(.adaptiveLoopClamped(lagThreshold: .nan))
        }
        #expect(model.scbKeyVisibilityMode == .unrestrictedStock)

        try model.configureSCBKeyVisibilityMode(.adaptiveLoopClamped(lagThreshold: 0.35))
        try model.installDecodeBoost(PHOTONDecodeBoostOptions(lmHeadShortlistSize: 64))
        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray([Int32(1), 2, 3, 4, 5, 6]).reshaped(1, 6), cache: caches, mode: .hierGen)
        try model.markSparseCopyPromptBoundary(in: caches, promptLength: 6)

        let beforeLoop = model.resolvedSCBKeyBound(historyLength: 7, cache: caches[0])
        #expect(beforeLoop.isDecodeStep && !beforeLoop.clamped && beforeLoop.upperBound == nil)

        model.recordDecodedSCBTokens(loopTokens, in: caches)
        let afterLoop = model.resolvedSCBKeyBound(historyLength: 7, cache: caches[0])
        #expect(afterLoop.isDecodeStep && afterLoop.clamped && afterLoop.upperBound == 6)

        eval(model.forwardSingleStepHidden(token: 10, caches: caches, mode: .hierGen))
        let finished = try #require(model.finishSCBRequestDiagnostics(in: caches))
        #expect(finished.hasPeriod4Loop())

        let modelTelemetry = model.scbTelemetrySnapshot()
        let runtimeTelemetry = try #require(model.decodeBoostRuntime?.scbTelemetrySnapshot())
        #expect(modelTelemetry.clampedDecodeSteps >= 1 && modelTelemetry.period4LoopDetections == 1 && modelTelemetry.liveHasPeriod4Loop)
        #expect(modelTelemetry.lastRequestDiagnostics?.hasPeriod4Loop() == true)
        #expect(runtimeTelemetry.clampedDecodeSteps == modelTelemetry.clampedDecodeSteps && runtimeTelemetry.requestsCompleted == 1)

        let decodedTelemetry = try JSONDecoder().decode(PHOTONSCBRuntimeTelemetry.self, from: try JSONEncoder().encode(runtimeTelemetry))
        #expect(decodedTelemetry == runtimeTelemetry)
    }

    @Test("PHOTONDecodeBoostTokenIterator records prompt-only clamped steps and lag-4 completion telemetry")
    func decodeBoostIteratorLiveSCBTelemetry() throws {
        let model = try Self.makeSCBModel(extra: Self.dist1ConfigExtra)
        try model.configureSCBKeyVisibilityMode(.promptOnlyClamped)
        try model.installDecodeBoost(PHOTONDecodeBoostOptions(lmHeadShortlistSize: 64))

        var iterator = try PHOTONDecodeBoostTokenIterator(
            input: LMInput(tokens: MLXArray([Int32(2), 4, 6, 8, 10, 12])),
            model: model,
            parameters: GenerateParameters(maxTokens: 6, temperature: 0)
        )
        var emitted: [Int] = []
        while let token = iterator.next() {
            emitted.append(token)
        }
        #expect(emitted.count == 6)
        let telemetry = try #require(model.decodeBoostRuntime?.scbTelemetrySnapshot())
        #expect(telemetry.visibilityMode == .promptOnlyClamped)
        #expect(telemetry.requestsCompleted == 1)
        #expect(telemetry.liveTokenCount == 6)
        #expect(telemetry.clampedDecodeSteps == telemetry.totalDecodeSteps)
        #expect(telemetry.clampedDecodeSteps > 0)
        #expect(telemetry.clampHitRate == 1.0)
        #expect(telemetry.lastRequestDiagnostics?.tokenCount == 6)
    }
}

extension PHOTONP190MergedSCBParityTests {
    @Test("The seventh emitted token activates the lag-four clamp on its own forward pass")
    func adaptiveLoopTriggersOnCurrentToken() throws {
        let model = try Self.makeSCBModel()
        let tokens = [10, 20, 30, 40, 10, 20, 30, 40]
        var state = LMOutput.State()
        state[PHOTONModel.scbKeyVisibilityModeStateKey] = PHOTONSCBKeyVisibilityMode.adaptiveLoopClamped(lagThreshold: 0.2)
        let decoding = DecodingSettings(
            processor: nil, sampler: ScriptedSampler(tokens), prefill: PrefillParameters(), maxTokens: tokens.count
        )
        var iterator = try PHOTONDecodeBoostTokenIterator(
            input: LMInput(tokens: MLXArray([Int32(1), 2, 3, 4, 5, 6, 7, 8])),
            model: model, state: state, decoding: decoding
        )
        for (index, expected) in tokens.enumerated() {
            let actual = iterator.next()
            try #require(actual == expected)
            let snapshot = model.scbTelemetrySnapshot()
            #expect(snapshot.liveTokenCount == index + 1)
            #expect(snapshot.clampedDecodeSteps == (index < 6 ? 0 : 1))
        }
        #expect(model.scbTelemetrySnapshot().totalDecodeSteps == 7)
    }

    @Test("Adaptive SCB greedy iterators never run ahead of observed tokens", arguments: [PHOTONParallelL0Mode.verify, .direct])
    func adaptiveGreedyFeedback(mode: PHOTONParallelL0Mode) throws {
        let model = try Self.makeSCBModel()
        let prompt = [1, 3, 5, 7, 9, 11, 13, 15]
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        #expect(!model.requiresPHOTONIterator)
        try model.configureSCBKeyVisibilityMode(.promptOnlyClamped)
        #expect(!model.requiresPHOTONIterator)
        try model.configureSCBKeyVisibilityMode(.adaptiveLoopClamped(lagThreshold: 0.2))
        #expect(model.requiresPHOTONIterator)
        let config = PHOTONUltraFastConfig(useFusedTop2Argmax: false, enableDFlash4: true, useVectorizedHierGenPrefill: false)
        let evaluator = try PHOTONUltraFastEvaluator(model: model, config: config)
        let reference = try evaluator.generateGreedy(promptTokens: prompt, maxTokens: 10)
        try #require(reference.count == 10)
        #expect(evaluator.dflashChunksAttempted == 0)
        try model.installDecodeBoost(PHOTONDecodeBoostOptions(parallelL0: mode))
        var iterator = try PHOTONDecodeBoostTokenIterator(
            input: input, model: model, parameters: GenerateParameters(maxTokens: 10, temperature: 0)
        )
        let first = try #require(iterator.cache.first as? PHOTONLevelCache)
        for (index, expected) in reference.enumerated() {
            let token = iterator.next()
            try #require(token == expected)
            #expect(first.offset == prompt.count + min(index + 1, reference.count - 1))
        }
    }
}
