import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("FlipQuant 4-bit Hessian refinement and Qwen3-Coder-Next 512-expert fused router (#642, #1277, #228)", .serialized)
struct HeavyQuantAndQwen3NextRouterTests {
    @Test(
        "Qwen3NextFusedRouter 512-expert top-10 matches scalar reference with exact indices and <= 1e-3 weight parity",
        arguments: [1, 8], [DType.bfloat16, .float16, .float32]
    )
    func fusedRouter512Top10ExactIndicesAndWeightParity(batch: Int, dtype: DType) {
        let logits = Self.nonTiedRouterLogits(batch: batch, experts: Qwen3NextFusedRouter.numExperts, dtype: dtype)
        #expect(Qwen3NextFusedRouter.supports(logits, topK: Qwen3NextFusedRouter.topK))
        for normTopk in [true, false] {
            let fused = Qwen3NextFusedRouter.route(
                logits, topK: Qwen3NextFusedRouter.topK, normTopkProb: normTopk, weightDType: dtype)
            let ref = Qwen3NextFusedRouter.referenceRoute(
                logits, topK: Qwen3NextFusedRouter.topK, normTopkProb: normTopk, weightDType: dtype)
            eval(fused.indices, fused.weights, ref.indices, ref.weights)
            #expect(fused.indices.shape == [batch, Qwen3NextFusedRouter.topK])
            #expect(fused.weights.shape == [batch, Qwen3NextFusedRouter.topK])
            #expect(fused.indices.asArray(Int32.self) == ref.indices.asArray(Int32.self))
            let weightGap = MLX.abs(fused.weights.asType(.float32) - ref.weights.asType(.float32)).max().item(Float.self)
            #expect(weightGap <= 1e-3, "batch=\(batch) dtype=\(dtype) norm=\(normTopk) gap=\(weightGap)")
            if normTopk {
                let rowSums = fused.weights.asType(.float32).sum(axis: -1).asArray(Float.self)
                let sumTol: Float = dtype == .bfloat16 ? 2e-2 : (dtype == .float16 ? 3e-3 : 1e-5)
                for rowSum in rowSums {
                    #expect(Swift.abs(rowSum - 1.0) <= sumTol)
                }
            }
        }
    }

    @Test(
        "Qwen3NextFusedRouter matches scalar reference on random normal 512-expert logits including ties and 3D shapes",
        arguments: [DType.bfloat16, .float16, .float32]
    )
    func fusedRouterRandomNormalAnd3DParity(dtype: DType) {
        let logits = MLXRandom.normal([2, 4, 512], dtype: .float32, key: MLXRandom.key(64217)).asType(dtype)
        let fused = Qwen3NextFusedRouter.route(logits, topK: 10, normTopkProb: true, weightDType: .float32)
        let ref = Qwen3NextFusedRouter.referenceRoute(logits, topK: 10, normTopkProb: true, weightDType: .float32)
        eval(fused.indices, fused.weights, ref.indices, ref.weights)
        #expect(fused.indices.shape == [2, 4, 10])
        #expect(fused.indices.asArray(Int32.self) == ref.indices.asArray(Int32.self))
        let maxGap = MLX.abs(fused.weights - ref.weights).max().item(Float.self)
        #expect(maxGap <= 1e-5, "dtype=\(dtype) gap=\(maxGap)")
    }

    @Test(
        "Qwen3NextFusedRouter shared-expert sigmoid gate combination matches scalar reference",
        arguments: [1, 8], [DType.bfloat16, .float16, .float32]
    )
    func sharedExpertSigmoidGateParity(batch: Int, dtype: DType) {
        let hidden = 64
        let x = MLXRandom.normal([batch, hidden], dtype: .float32, key: MLXRandom.key(UInt64(64230 + batch))).asType(dtype)
        let routed = MLXRandom.normal([batch, hidden], dtype: .float32, key: MLXRandom.key(UInt64(64250 + batch))).asType(dtype)
        let sharedOut = MLXRandom.normal([batch, hidden], dtype: .float32, key: MLXRandom.key(UInt64(64270 + batch))).asType(dtype)
        let gateWeight = (MLXRandom.normal([1, hidden], dtype: .float32, key: MLXRandom.key(64299)) * Float(0.25)).asType(dtype)
        let gateLogits = MLX.matmul(x.asType(.float32), gateWeight.asType(.float32).transposed())

        let direct = Qwen3NextFusedRouter.combineWithSharedExpert(
            routedOutput: routed, sharedGateLogits: gateLogits, sharedOutput: sharedOut)
        let fromWeight = Qwen3NextFusedRouter.combineWithSharedExpert(
            input: x, routedOutput: routed, sharedGateWeight: gateWeight, sharedOutput: sharedOut)
        let ref = Qwen3NextFusedRouter.referenceCombineWithSharedExpert(
            routedOutput: routed, sharedGateLogits: gateLogits, sharedOutput: sharedOut)
        eval(direct, fromWeight, ref)
        let tol: Float = dtype == .bfloat16 ? 3.5e-2 : (dtype == .float16 ? 3e-3 : 1e-5)
        let gapDirect = MLX.abs(direct.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
        let gapWeight = MLX.abs(fromWeight.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
        #expect(gapDirect <= tol, "batch=\(batch) dtype=\(dtype) gapDirect=\(gapDirect)")
        #expect(gapWeight <= tol, "batch=\(batch) dtype=\(dtype) gapWeight=\(gapWeight)")
    }
}

extension HeavyQuantAndQwen3NextRouterTests {
    @Test(
        "FlipQuantRefiner strictly reduces activation-weighted loss, improves SQNR, and preserves 4-bit codebook across affine4, mxfp4, and nvfp4",
        arguments: FlipQuantFormat.allCases
    )
    func flipQuantRefinesHeavyTailedWeightsAcrossFormats(format: FlipQuantFormat) {
        let (outDim, inDim, samples) = (16, 64, 96)
        let wFloats = Self.heavyTailedWeights(outDim: outDim, inDim: inDim, seed: 127701)
        let xFloats = Self.correlatedActivations(samples: samples, inDim: inDim, seed: 127702)
        let wArray = MLXArray(wFloats, [outDim, inDim])
        let xArray = MLXArray(xFloats, [samples, inDim])
        let config = FlipQuantConfig(
            groupSize: format.defaultGroupSize, maxPasses: 8, damping: 1e-4, format: format, polishScales: true)

        let initialState = FlipQuantRefiner.quantizeInitial(weights: wFloats, outDim: outDim, inDim: inDim, config: config)
        let initialDeq = MLXArray(FlipQuantRefiner.dequantize(initialState, config: config), [outDim, inDim])
        let initialActLoss = Self.activationReconstructionLoss(wHat: initialDeq, w: wArray, x: xArray)

        let refined = FlipQuantRefiner.refineWeight(wArray, calibrationActivations: xArray, config: config)
        eval(refined.refinedWeight, refined.codes, refined.scales)
        if let zerosArray = refined.zeros { eval(zerosArray) }
        let finalActLoss = Self.activationReconstructionLoss(wHat: refined.refinedWeight, w: wArray, x: xArray)

        #expect(refined.report.passesRun >= 1)
        #expect(refined.report.acceptedFlips > 0, "format=\(format) expected accepted coordinate flips")
        #expect(refined.report.finalMSE < refined.report.initialMSE, "format=\(format)")
        #expect(refined.report.finalSQNRdB > refined.report.initialSQNRdB, "format=\(format)")
        #expect(finalActLoss < initialActLoss, "format=\(format) before=\(initialActLoss) after=\(finalActLoss)")

        let codes = refined.codes.reshaped([-1]).asArray(UInt8.self)
        let scales = refined.scales.reshaped([-1]).asArray(Float.self)
        let zeros = refined.zeros.map { $0.reshaped([-1]).asArray(Float.self) } ?? [Float](repeating: 0, count: scales.count)
        let deq = refined.refinedWeight.reshaped([-1]).asArray(Float.self)
        let state = FlipQuantQuantizedState(codes: codes, scales: scales, zeros: zeros, outDim: outDim, inDim: inDim)
        #expect(FlipQuantRefiner.isValidCodebookRepresentation(dequantized: deq, state: state, config: config))
        Self.verifyCodebookAndScaleInvariants(codes: codes, scales: scales, format: format)
    }

    @Test("FlipQuantRefiner value core supports block-Cholesky and identity Hessians with monotone objective reduction")
    func flipQuantBlockCholeskyAndIdentityHessian() {
        let (outDim, inDim, samples) = (12, 64, 96)
        let weights = Self.heavyTailedWeights(outDim: outDim, inDim: inDim, seed: 127711)
        let activations = Self.correlatedActivations(samples: samples, inDim: inDim, seed: 127712)
        let blockH = FlipQuantHessian.blockCholeskyFromActivations(
            activations, samples: samples, inDim: inDim, blockSize: 16, damping: 1e-4)
        let cfgBlock = FlipQuantConfig(groupSize: 16, maxPasses: 6, damping: 1e-4, format: .nvfp4, polishScales: true)
        let blockRes = FlipQuantRefiner.refineBlock(weights: weights, outDim: outDim, inDim: inDim, hessian: blockH, config: cfgBlock)
        #expect(blockRes.report.acceptedFlips > 0)
        #expect(blockRes.report.finalMSE < blockRes.report.initialMSE)
        #expect(blockRes.report.finalSQNRdB > blockRes.report.initialSQNRdB)

        let idCfg = FlipQuantConfig(groupSize: 32, maxPasses: 4, damping: 1e-4, format: .affine4, polishScales: true)
        let idRes = FlipQuantRefiner.refineBlock(weights: weights, outDim: outDim, inDim: inDim, hessian: nil, config: idCfg)
        #expect(idRes.report.finalMSE <= idRes.report.initialMSE)
        #expect(idRes.report.finalSQNRdB >= idRes.report.initialSQNRdB)
        let idState = FlipQuantQuantizedState(
            codes: idRes.codes, scales: idRes.scales, zeros: idRes.zeros, outDim: outDim, inDim: inDim)
        #expect(FlipQuantRefiner.isValidCodebookRepresentation(dequantized: idRes.dequantized, state: idState, config: idCfg))
    }
}

extension HeavyQuantAndQwen3NextRouterTests {
    @Test("Qwen3NextCoderProfile matches 80B-A3B topology, vendor sampling defaults, and non-thinking policy")
    func coderProfileTopologyAndVendorDefaults() {
        let profile = Qwen3NextCoderProfile()
        #expect(Qwen3NextCoderProfile.modelType == "qwen3_next")
        #expect(Qwen3NextCoderProfile.numHiddenLayers == 48)
        let counts = Qwen3NextCoderProfile.layerBreakdown()
        #expect(counts.gdn == 36 && counts.fullAttention == 12)
        #expect(Qwen3NextCoderProfile.numRoutedExperts == 512)
        #expect(Qwen3NextCoderProfile.numExpertsPerToken == 10)
        #expect(Qwen3NextCoderProfile.numSharedExperts == 1)
        #expect(Qwen3NextCoderProfile.maxContextLength == 262_144)
        #expect(!Qwen3NextCoderProfile.isThinkingModel)
        #expect(profile.thinkingMarkers.open.isEmpty && profile.thinkingMarkers.close.isEmpty)
        #expect(profile.templateContext(for: .effort("high")).isEmpty)
        #expect(profile.samplingDefaults == SamplingDefaults(temperature: 1.0, topP: 0.95, topK: 40))
        #expect(ToolCallFormat(toolParserType: Qwen3NextCoderProfile.toolParserType) == .xmlFunction)
    }

    @Test("Qwen3NextCoderProfile XML tool-call formatting and parsing round-trips typed parameters and multi-line code")
    func coderProfileXMLToolRoundTrip() {
        let editTool = ToolDefinition(
            name: "Edit",
            description: "Replace code in a file.",
            parametersJSON: #"{"type": "object", "properties": {"file_path": {"type": "string"}, "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}}, "required": ["file_path", "new_string"]}"#
        )
        let readTool = ToolDefinition(
            name: "Read",
            description: "Read file lines.",
            parametersJSON: #"{"type": "object", "properties": {"file_path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, "required": ["file_path"]}"#
        )
        #expect(XMLToolGrammar.forTool(editTool) != nil)
        #expect(XMLToolGrammar.forTool(readTool) != nil)

        let codeSnippet = "func route(_ x: Float) -> Float {\n    return 1.0 / (1.0 + exp(-x))\n}"
        let xmlEdit = Qwen3NextCoderProfile.formatXMLToolCall(
            name: "Edit",
            parameters: [
                Qwen3CoderXMLParameter(name: "file_path", value: "Sources/Router.swift"),
                Qwen3CoderXMLParameter(name: "new_string", value: codeSnippet),
                Qwen3CoderXMLParameter(name: "replace_all", value: "true"),
            ]
        )
        let xmlRead = Qwen3NextCoderProfile.formatXMLToolCall(
            name: "Read",
            parameters: [
                Qwen3CoderXMLParameter(name: "file_path", value: "Sources/Router.swift"),
                Qwen3CoderXMLParameter(name: "offset", value: "10"),
                Qwen3CoderXMLParameter(name: "limit", value: "40"),
            ]
        )
        let parsed = Qwen3NextCoderProfile.parseXMLToolCalls(
            from: "Applying patch.\n" + xmlEdit + "\n" + xmlRead,
            tools: [editTool, readTool]
        )
        #expect(parsed.rejectedCount == 0)
        #expect(parsed.text == "Applying patch.\n\n")
        #expect(parsed.toolCalls.count == 2)
        #expect(parsed.toolCalls[0] == ToolCall.Function(name: "Edit", arguments: [
            "file_path": .string("Sources/Router.swift"),
            "new_string": .string(codeSnippet),
            "replace_all": .bool(true),
        ]))
        #expect(parsed.toolCalls[1] == ToolCall.Function(name: "Read", arguments: [
            "file_path": .string("Sources/Router.swift"),
            "offset": .int(10),
            "limit": .int(40),
        ]))
    }

    @Test("Qwen3NextCoderProfile UMA 24-128 GB tier budgets compare PV-MACaQ 2/3/4-bit vs MLX 4-bit vs GGUF Q4_K_M")
    func umaStreamingTierBudgets() {
        let variants = Qwen3NextQuantVariant.allCases
        #expect(variants.count == 5)
        for idx in 1 ..< variants.count {
            #expect(variants[idx - 1].totalWeightBytes < variants[idx].totalWeightBytes)
        }

        let tier24 = Qwen3NextCoderProfile.compareVariants(ramGB: 24, contextLength: 32_768)
        #expect(tier24.allSatisfy { $0.fitsBudget && $0.mode == .streaming })
        #expect(tier24.allSatisfy { $0.projectedWorkingSetBytes <= ExpertArenaPlanner.cap24GB })
        let pv2On24 = Qwen3NextCoderProfile.estimateTier(ramGB: 24, variant: .pvMacaq2Bit)
        let mlx4On24 = Qwen3NextCoderProfile.estimateTier(ramGB: 24, variant: .mlx4Bit)
        let ggufOn24 = Qwen3NextCoderProfile.estimateTier(ramGB: 24, variant: .ggufQ4KM)
        #expect(pv2On24.expertCacheCoverage > mlx4On24.expertCacheCoverage)
        #expect(mlx4On24.expertCacheCoverage > ggufOn24.expertCacheCoverage)
        #expect(Qwen3NextCoderProfile.recommendedVariant(ramGB: 24).variant == .pvMacaq2Bit)

        let pv2On36 = Qwen3NextCoderProfile.estimateTier(ramGB: 36, variant: .pvMacaq2Bit)
        let mlx4On36 = Qwen3NextCoderProfile.estimateTier(ramGB: 36, variant: .mlx4Bit)
        #expect(pv2On36.fitsBudget && pv2On36.mode == .streaming && pv2On36.expertCacheCoverage > 0.75)
        #expect(pv2On36.expertCacheCoverage > mlx4On36.expertCacheCoverage)
        #expect(Qwen3NextCoderProfile.recommendedVariant(ramGB: 36).variant == .pvMacaq2Bit)

        let pv3On64 = Qwen3NextCoderProfile.estimateTier(ramGB: 64, variant: .pvMacaq3Bit)
        let mlx4On64 = Qwen3NextCoderProfile.estimateTier(ramGB: 64, variant: .mlx4Bit)
        let ggufOn64 = Qwen3NextCoderProfile.estimateTier(ramGB: 64, variant: .ggufQ4KM)
        #expect(pv3On64.fitsBudget && pv3On64.mode == .resident && pv3On64.expertCacheCoverage == 1.0)
        #expect(mlx4On64.mode == .streaming && ggufOn64.mode == .streaming)
        #expect(Qwen3NextCoderProfile.recommendedVariant(ramGB: 64).variant == .pvMacaq3Bit)

        let tier128Full = Qwen3NextCoderProfile.compareVariants(
            ramGB: 128, contextLength: Qwen3NextCoderProfile.maxContextLength)
        #expect(tier128Full.allSatisfy { $0.fitsBudget && $0.mode == .resident && $0.expertCacheCoverage == 1.0 })
        #expect(Qwen3NextCoderProfile.recommendedVariant(ramGB: 128).variant == .pvMacaq4Bit)
    }
}

extension HeavyQuantAndQwen3NextRouterTests {
    private struct SplitMix64 {
        var state: UInt64

        mutating func nextUInt64() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }

        mutating func nextUnitFloat() -> Float {
            Float(Double(nextUInt64() >> 11) / Double(1 << 53))
        }

        mutating func nextApproxNormal() -> Float {
            var sum: Float = 0
            for _ in 0 ..< 6 { sum += nextUnitFloat() }
            return (sum - 3.0) * 1.4142135
        }
    }

    private static func nonTiedRouterLogits(batch: Int, experts: Int, dtype: DType) -> MLXArray {
        var rng = SplitMix64(state: UInt64(64200 + batch * 17))
        var values = [Float](repeating: 0, count: batch * experts)
        for row in 0 ..< batch {
            var perm = Array(0 ..< experts)
            for i in stride(from: experts - 1, through: 1, by: -1) {
                let j = Int(rng.nextUInt64() % UInt64(i + 1))
                perm.swapAt(i, j)
            }
            let base = row * experts
            for rank in 0 ..< experts {
                let val: Float = rank < 16
                    ? (4.0 - Float(rank) * 0.125)
                    : (-0.5 - Float(rank - 16) * 0.01)
                values[base + perm[rank]] = val
            }
        }
        return MLXArray(values, [batch, experts]).asType(dtype)
    }

    private static func heavyTailedWeights(outDim: Int, inDim: Int, seed: UInt64) -> [Float] {
        var rng = SplitMix64(state: seed)
        var w = [Float](repeating: 0, count: outDim * inDim)
        for idx in 0 ..< w.count {
            let base = rng.nextApproxNormal() * 0.35
            let isOutlier = (idx % 13) == 0
            w[idx] = isOutlier ? (base * 6.0 + (base >= 0 ? 1.5 : -1.5)) : base
        }
        return w
    }

    private static func correlatedActivations(samples: Int, inDim: Int, seed: UInt64) -> [Float] {
        var rng = SplitMix64(state: seed)
        let rank = 8
        var mixing = [Float](repeating: 0, count: rank * inDim)
        for r in 0 ..< rank {
            for col in 0 ..< inDim {
                let channelScale: Float = (col % 7 == 0) ? 2.2 : 0.75
                mixing[r * inDim + col] = rng.nextApproxNormal() * channelScale
            }
        }
        var x = [Float](repeating: 0, count: samples * inDim)
        for t in 0 ..< samples {
            var factors = [Float](repeating: 0, count: rank)
            for r in 0 ..< rank { factors[r] = rng.nextApproxNormal() }
            let base = t * inDim
            for col in 0 ..< inDim {
                var acc: Float = 0
                for r in 0 ..< rank { acc += factors[r] * mixing[r * inDim + col] }
                x[base + col] = acc + rng.nextApproxNormal() * 0.2
            }
        }
        return x
    }

    private static func activationReconstructionLoss(wHat: MLXArray, w: MLXArray, x: MLXArray) -> Float {
        let diff = wHat.asType(.float32) - w.asType(.float32)
        let projected = MLX.matmul(diff, x.asType(.float32).transposed())
        let loss = (projected * projected).sum()
        eval(loss)
        return loss.item(Float.self)
    }

    private static func verifyCodebookAndScaleInvariants(codes: [UInt8], scales: [Float], format: FlipQuantFormat) {
        let allowedLevels = Set(format.sortedLevels)
        for code in codes {
            #expect(code <= 15)
            #expect(allowedLevels.contains(format.decodeNibble(code)))
        }
        for scale in scales {
            #expect(scale.isFinite && scale > 0)
            if format != .affine4 {
                #expect(Swift.abs(scale - format.quantizeScale(scale)) <= 1e-6)
            }
        }
    }
}
