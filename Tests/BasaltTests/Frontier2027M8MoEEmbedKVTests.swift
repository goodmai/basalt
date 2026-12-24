import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

private final class MoERouterTapProbe: ForwardProbe {
    private(set) var routerLogitsByLayer: [Int: MLXArray] = [:]

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray { hidden }
    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) { routerLogitsByLayer[layer] = logits }
    func expertMask(layer: Int) -> MLXArray? { nil }
}

private func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
    let diff = MLX.abs(lhs.asType(.float32) - rhs.asType(.float32))
    let maxVal = diff.max()
    eval(maxVal)
    return maxVal.item(Float.self)
}

private func deterministicTensor(_ shape: [Int], seed: UInt64 = 0x1234_5678, dtype: DType = .float32) -> MLXArray {
    var count = 1
    for dim in shape { count *= dim }
    var state = seed
    var values: [Float] = []
    values.reserveCapacity(count)
    for _ in 0 ..< count {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z ^= (z >> 31)
        let u = Double(z >> 11) / Double(1 << 53)
        values.append(Float(u * 2.0 - 1.0))
    }
    return MLXArray(values, shape).asType(dtype)
}

@Suite("Frontier 2027 M8 MoE Activation and Streaming Core Tests")
struct Frontier2027M8MoEStreamingCoreTests {
    @Test("PhaseMoEBlockCap guards empty, ragged, non-finite, and zero or negative budgets")
    func phaseMoEValidation() {
        let validCfg = PhaseMoEConfig(topK: 2, maxBlockExperts: 2)
        #expect(throws: MoEActivationAndStreamingError.emptyLogits) {
            _ = try PhaseMoEBlockCap.route(logits: [], config: validCfg)
        }
        #expect(throws: MoEActivationAndStreamingError.raggedLogits) {
            _ = try PhaseMoEBlockCap.route(logits: [[1, 2], [3]], config: validCfg)
        }
        #expect(throws: MoEActivationAndStreamingError.nonFiniteValue) {
            _ = try PhaseMoEBlockCap.route(logits: [[1, .nan]], config: validCfg)
        }
        #expect(throws: MoEActivationAndStreamingError.invalidTopK) {
            _ = try PhaseMoEBlockCap.route(logits: [[1, 2]], config: PhaseMoEConfig(topK: 0, maxBlockExperts: 2))
        }
        #expect(throws: MoEActivationAndStreamingError.invalidBlockExpertCap) {
            _ = try PhaseMoEBlockCap.route(logits: [[1, 2]], config: PhaseMoEConfig(topK: 1, maxBlockExperts: 0))
        }
        #expect(throws: MoEActivationAndStreamingError.invalidScalingFactor) {
            _ = try PhaseMoEBlockCap.route(logits: [[1, 2]], config: PhaseMoEConfig(topK: 1, maxBlockExperts: 2, routedScalingFactor: 0))
        }
    }

    @Test("SpecMoETreePruner keeps root 0, drops descendants of pruned parents, is shuffle invariant, and validates via DynamicTreeTopology.compile")
    func specMoEPruningAndShuffleInvariance() throws {
        let candidates = [
            SpecMoECandidate(nodeID: 0, parentID: -1, token: 10, logProbability: 0.0, requiredExperts: [0]),
            SpecMoECandidate(nodeID: 1, parentID: 0, token: 11, logProbability: -0.2, requiredExperts: [1]),
            SpecMoECandidate(nodeID: 2, parentID: 0, token: 12, logProbability: -0.1, requiredExperts: [2]),
            SpecMoECandidate(nodeID: 3, parentID: 2, token: 13, logProbability: -0.01, requiredExperts: [1]),
            SpecMoECandidate(nodeID: 4, parentID: 1, token: 14, logProbability: -0.3, requiredExperts: [0, 1]),
            SpecMoECandidate(nodeID: 5, parentID: 0, token: 15, logProbability: -0.1, requiredExperts: [1]),
        ]
        let zeroCfg = SpecMoEPruneConfig(maxNewExpertMisses: 0)
        let zeroForward = try SpecMoETreePruner.prune(candidates: candidates, residentExperts: [0, 1], config: zeroCfg)
        let zeroReversed = try SpecMoETreePruner.prune(candidates: candidates.reversed(), residentExperts: [0, 1], config: zeroCfg)
        #expect(zeroForward == zeroReversed)
        #expect(zeroForward.retainedNodeIDs == [0, 5, 1, 4])
        #expect(zeroForward.prunedNodeIDs == [2, 3])
        #expect(zeroForward.admittedNewExperts.isEmpty)
        let recompiled = try DynamicTreeTopology.compile(parentOf: zeroForward.topology.parentOf, tokens: zeroForward.topology.tokens)
        #expect(recompiled == zeroForward.topology)

        let oneMiss = try SpecMoETreePruner.prune(candidates: candidates, residentExperts: [0, 1], config: SpecMoEPruneConfig(maxNewExpertMisses: 1))
        #expect(oneMiss.retainedNodeIDs.contains(2))
        #expect(oneMiss.retainedNodeIDs.contains(3))
        #expect(oneMiss.admittedNewExperts == [2])
        #expect(throws: MoEActivationAndStreamingError.invalidMissBudget) {
            _ = try SpecMoETreePruner.prune(candidates: candidates, residentExperts: [0], config: SpecMoEPruneConfig(maxNewExpertMisses: -1))
        }
    }

    @Test("RouteSizerPlanner handles zero budget, zero dispatches uniform fallback, overflow, and matches MoELoadBalanceMath")
    func routeSizerEdgeCases() throws {
        let zeroBudget = try RouteSizerPlanner.plan(
            dispatchCounts: [10, 5, 1, 0],
            config: RouteSizerConfig(expertCount: 4, bytesPerExpert: 1024, slotBudgetBytes: 0)
        )
        #expect(zeroBudget.maxResidentExperts == 0)
        #expect(zeroBudget.residentExperts.isEmpty)
        #expect(zeroBudget.streamedExperts == [0, 1, 2, 3])
        #expect(!zeroBudget.usedUniformFallback)
        #expect(zeroBudget.loadMetrics == MoELoadBalanceMath.evaluate(counts: [10, 5, 1, 0]))

        let uniform = try RouteSizerPlanner.plan(
            dispatchCounts: [0, 0, 0, 0],
            config: RouteSizerConfig(expertCount: 4, bytesPerExpert: 512, slotBudgetBytes: 1024)
        )
        #expect(uniform.usedUniformFallback)
        #expect(uniform.residentExperts == [0, 1])
        #expect(uniform.streamedExperts == [2, 3])
        #expect(uniform.reservedBytes == 1024)

        let invalidSteering = ExpertRouteSteering(routePrior: 0, routeMargin: 1.0)
        #expect(throws: MoEActivationAndStreamingError.self) {
            _ = try RouteSizerPlanner.plan(
                dispatchCounts: [1, 1],
                config: RouteSizerConfig(expertCount: 2, bytesPerExpert: 16, slotBudgetBytes: 32, steering: invalidSteering)
            )
        }
        #expect(throws: MoEActivationAndStreamingError.dispatchOverflow) {
            _ = try RouteSizerPlanner.plan(
                dispatchCounts: [Int.max, 1],
                config: RouteSizerConfig(expertCount: 2, bytesPerExpert: 16, slotBudgetBytes: 32)
            )
        }
    }

    @Test("PaddingSlotSpecScheduler returns zero budgets when batch is full, throws when narrower, and allocates deterministically")
    func paddingSlotScheduling() throws {
        let requests = [
            PaddingSlotRequest(requestID: 2, acceptanceRate: 0.9, maxDraftTokens: 3),
            PaddingSlotRequest(requestID: 1, acceptanceRate: 0.5, maxDraftTokens: 3),
            PaddingSlotRequest(requestID: 3, acceptanceRate: 0.0, maxDraftTokens: 3),
        ]
        let full = try PaddingSlotSpecScheduler.schedule(requests: requests, paddedBatchWidth: 3)
        #expect(full.totalPaddingSlots == 0)
        #expect(full.allocations.allSatisfy { $0.draftBudget == 0 })

        #expect(throws: MoEActivationAndStreamingError.invalidBatchWidth) {
            _ = try PaddingSlotSpecScheduler.schedule(requests: requests, paddedBatchWidth: 2)
        }

        let plan = try PaddingSlotSpecScheduler.schedule(requests: requests, paddedBatchWidth: 7)
        #expect(plan.totalPaddingSlots == 4)
        #expect(plan.allocatedDraftSlots == 4)
        #expect(plan.allocations[0].draftBudget == 3)
        #expect(plan.allocations[1].draftBudget == 1)
        #expect(plan.allocations[2].draftBudget == 0)

        let unitExtreme = try PaddingSlotSpecScheduler.schedule(
            requests: [PaddingSlotRequest(requestID: 1, acceptanceRate: 1.0, maxDraftTokens: Int.max)],
            paddedBatchWidth: Int.max
        )
        #expect(unitExtreme.allocatedDraftSlots == Int.max - 1)
        #expect(unitExtreme.allocations[0].draftBudget == Int.max - 1)

        #expect(throws: MoEActivationAndStreamingError.invalidBatchWidth) {
            _ = try PaddingSlotSpecScheduler.schedule(
                requests: [PaddingSlotRequest(requestID: 1, acceptanceRate: 0.5, maxDraftTokens: Int.max)],
                paddedBatchWidth: Int.max
            )
        }

        let staggered = (1 ... 1_000).map { PaddingSlotRequest(requestID: UInt64($0), acceptanceRate: 1.0, maxDraftTokens: $0) }
        let staggeredPlan = try PaddingSlotSpecScheduler.schedule(requests: staggered, paddedBatchWidth: Int.max)
        #expect(staggeredPlan.allocatedDraftSlots == 500_500)
        #expect(staggeredPlan.allocations[0].draftBudget == 1 && staggeredPlan.allocations[999].draftBudget == 1_000)
        let tiePlan = try PaddingSlotSpecScheduler.schedule(
            requests: [PaddingSlotRequest(requestID: 10, acceptanceRate: 1.0, maxDraftTokens: 5), PaddingSlotRequest(requestID: 2, acceptanceRate: 1.0, maxDraftTokens: 5), PaddingSlotRequest(requestID: 7, acceptanceRate: 1.0, maxDraftTokens: 5)],
            paddedBatchWidth: 8
        )
        #expect(tiePlan.allocations.map(\.draftBudget) == [1, 2, 2])
        let exactTier = try PaddingSlotSpecScheduler.schedule(
            requests: [PaddingSlotRequest(requestID: 1, acceptanceRate: 1.0, maxDraftTokens: 1), PaddingSlotRequest(requestID: 2, acceptanceRate: 1.0, maxDraftTokens: 5), PaddingSlotRequest(requestID: 3, acceptanceRate: 1.0, maxDraftTokens: 5)],
            paddedBatchWidth: 6
        )
        #expect(exactTier.allocations.map(\.draftBudget) == [1, 1, 1])
    }

    @Test("EmbedKVCodecCore and StrideKVReusePlanner enforce validation, zero rows, topK zero safety, and shrink invalidation")
    func embedKVAndStrideKVCoreContracts() throws {
        let cfg = EmbedKVConfig(headDim: 16, blockSize: 16, maxBitsPerElement: 4)
        let zeroStream = try EmbedKVCodecCore.encodeHost(rows: [Float](repeating: 0, count: 16), config: cfg)
        #expect(zeroStream.scales == [0])
        let zeroDecoded = try EmbedKVCodecCore.decodeHostPrefix(stream: zeroStream, targetBPE: 4.0)
        #expect(zeroDecoded.allSatisfy { $0 == 0 })

        let subnormal = [Float](repeating: Float.leastNonzeroMagnitude, count: 16)
        let subStream = try EmbedKVCodecCore.encodeHost(rows: subnormal, config: cfg)
        #expect(subStream.scales == [0])

        let sample = (0 ..< 16).map { Float($0 - 8) * 0.1 }
        let stream = try EmbedKVCodecCore.encodeHost(rows: sample, config: cfg)
        let zeroPlanes = try EmbedKVCodecCore.decodeHostPrefix(stream: stream, targetBPE: 0.0)
        #expect(zeroPlanes.allSatisfy { $0 == 0 })
        #expect(throws: EmbedKVAndStrideKVError.invalidTargetBitsPerElement) {
            _ = try EmbedKVCodecCore.decodeHostPrefix(stream: stream, targetBPE: -0.1)
        }
        #expect(throws: EmbedKVAndStrideKVError.invalidTargetBitsPerElement) {
            _ = try EmbedKVCodecCore.decodeHostPrefix(stream: stream, targetBPE: .nan)
        }
        #expect(throws: EmbedKVAndStrideKVError.invalidTargetBitsPerElement) {
            _ = try EmbedKVCodecCore.decodeHostPrefix(stream: stream, targetBPE: 4.5)
        }
        let negScaleStream = EmbedKVEncodedStream(
            config: cfg, rowCount: 1, scales: [-1.0], packedPlanes: stream.packedPlanes, bytesPerRow: stream.bytesPerRow
        )
        #expect(throws: EmbedKVAndStrideKVError.nonFiniteValue) {
            _ = try EmbedKVCodecCore.decodeHostPrefix(stream: negScaleStream, targetBPE: 4.0)
        }
        let nanScaleStream = EmbedKVEncodedStream(
            config: cfg, rowCount: 1, scales: [.nan], packedPlanes: stream.packedPlanes, bytesPerRow: stream.bytesPerRow
        )
        #expect(throws: EmbedKVAndStrideKVError.nonFiniteValue) {
            _ = try EmbedKVCodecCore.decodeHostPrefix(stream: nanScaleStream, targetBPE: 0.0)
        }

        var state = StrideKVSequenceState()
        #expect(throws: EmbedKVAndStrideKVError.invalidStride) {
            _ = try StrideKVReusePlanner.plan(seqLen: 10, stepIndex: 0, config: StrideKVConfig(refreshStride: 0), state: &state)
        }
        #expect(throws: EmbedKVAndStrideKVError.invalidStepIndex) {
            _ = try StrideKVReusePlanner.plan(seqLen: 10, stepIndex: -1, config: StrideKVConfig(), state: &state)
        }
        let topZero = try StrideKVReusePlanner.plan(seqLen: 640, stepIndex: 0, config: StrideKVConfig(topK: 0), state: &state)
        #expect(topZero.sinkAndRecentOnly)
        #expect(!topZero.useDenseBypass)

        let strideCfg = StrideKVConfig(blockTokens: 64, sinkTokens: 128, recentTokens: 256, topK: 2, refreshStride: 4)
        state = StrideKVSequenceState()
        let first = try StrideKVReusePlanner.plan(seqLen: 640, stepIndex: 0, config: strideCfg, state: &state)
        #expect(first.shouldRefresh)
        StrideKVReusePlanner.recordRefresh(blocks: [2, 3], seqLen: 640, stepIndex: 0, state: &state)
        let reuse = try StrideKVReusePlanner.plan(seqLen: 640, stepIndex: 1, config: strideCfg, state: &state)
        #expect(!reuse.shouldRefresh)
        #expect(reuse.selectedMiddleBlocks == [2, 3])
        let shrunk = try StrideKVReusePlanner.plan(seqLen: 576, stepIndex: 2, config: strideCfg, state: &state)
        #expect(shrunk.invalidatedCache)
        #expect(shrunk.shouldRefresh)
        #expect(state.cachedMiddleBlocks == nil)
    }
}

@Suite("Frontier 2027 M8 MoE and EmbedKV MLX Tests", .serialized)
struct Frontier2027M8MoEEmbedKVMLXTests {
    @Test("PhaseMoEMLX matches CPU PhaseMoEBlockCap on TinyModel.make(.llada2Moe) router logits and guards invalid inputs")
    func phaseMoEParityOnLLaDA2MoE() throws {
        let model = try #require(try TinyModel.make(.llada2Moe) as? LLaDA2MoEModel)
        let probe = MoERouterTapProbe()
        let tokens = MLXArray([Int32(1), Int32(2), Int32(3), Int32(4)]).reshaped(1, 4)
        _ = model.forwardWithProbe(tokens, cache: nil, probe: probe)
        let logits3D = try #require(probe.routerLogitsByLayer[1])
        eval(logits3D)
        let logits2D = logits3D[0]
        let flat = logits2D.asType(.float32).asArray(Float.self)
        let (rows, experts) = (logits2D.dim(0), logits2D.dim(1))
        let hostRows = (0 ..< rows).map { r in Array(flat[(r * experts) ..< ((r + 1) * experts)]) }

        for cfg in [PhaseMoEConfig(topK: 2, maxBlockExperts: 3), PhaseMoEConfig(topK: 3, maxBlockExperts: 2)] {
            let cpu = try PhaseMoEBlockCap.route(logits: hostRows, config: cfg)
            let gpu = try PhaseMoEMLX.applyBlockCap(logits: logits3D, config: cfg)
            eval(gpu.allowedExperts, gpu.indices, gpu.weights, gpu.blockScores)
            #expect(gpu.allowedExperts.asArray(Int32.self).map(Int.init) == cpu.allowedExperts)
            let effectiveK = min(cfg.topK, min(cfg.maxBlockExperts, experts))
            let gpuIdxFlat = gpu.indices.asArray(Int32.self).map(Int.init)
            let cpuIdxFlat = cpu.indices.flatMap { $0 }
            #expect(gpuIdxFlat == cpuIdxFlat)
            let cpuWeights = MLXArray(cpu.weights.flatMap { $0 }, [1, rows, effectiveK])
            let cpuScores = MLXArray(cpu.blockScores, [experts])
            #expect(maxAbsDiff(gpu.weights, cpuWeights) <= 1e-5)
            #expect(maxAbsDiff(gpu.blockScores, cpuScores) <= 1e-5)
        }

        #expect(throws: MoEActivationAndStreamingError.nonFiniteValue) {
            _ = try PhaseMoEMLX.applyBlockCap(logits: MLXArray([Float(1), .nan]).reshaped(1, 2), config: PhaseMoEConfig(topK: 1, maxBlockExperts: 1))
        }
        #expect(throws: MoEActivationAndStreamingError.raggedLogits) {
            _ = try PhaseMoEMLX.applyBlockCap(logits: MLXArray([Float(1), 2]), config: PhaseMoEConfig(topK: 1, maxBlockExperts: 1))
        }
    }

    @Test("EmbedKVMLX matches cpuHadamardBlock, preserves dtype, keeps zero rows exact, and reduces MSE monotonically across 0.25 to 4 bpe", arguments: [16, 32, 128])
    func embedKVParityAndMonotoneMSE(headDim: Int) throws {
        let blockSize = headDim >= 32 ? 32 : 16
        let input = deterministicTensor([8, headDim], seed: UInt64(0xBEEF + headDim), dtype: .float32)
        let (gpuRot, signs) = try EmbedKVMLX.rotateForward(input, blockSize: blockSize)
        eval(input, gpuRot)
        let cpuRot = BasaltMetalSubstrate.cpuHadamardBlock(input.asArray(Float.self), scale: signs, blockSize: blockSize)
        #expect(maxAbsDiff(gpuRot, MLXArray(cpuRot, [8, headDim])) <= 1e-4)

        let cfg = EmbedKVConfig(headDim: headDim, blockSize: blockSize, maxBitsPerElement: 4)
        let encoded = try EmbedKVMLX.encode(input, config: cfg)
        let bpes: [Double] = [0.25, 0.5, 1.0, 2.0, 4.0]
        var mses: [Float] = []
        for bpe in bpes {
            let recon = try EmbedKVMLX.decodePrefix(encoded, targetBPE: bpe)
            let mse = ((recon - input) * (recon - input)).mean()
            eval(mse)
            mses.append(mse.item(Float.self))
        }
        for idx in 1 ..< mses.count {
            #expect(mses[idx] < mses[idx - 1])
        }

        let bf16Input = input.asType(.bfloat16)
        let bf16Encoded = try EmbedKVMLX.encode(bf16Input, config: cfg)
        let bf16Recon = try EmbedKVMLX.decodePrefix(bf16Encoded, targetBPE: 2.0)
        #expect(bf16Recon.dtype == .bfloat16)

        let zeroInput = MLXArray.zeros([2, headDim], dtype: .float32)
        let zeroEnc = try EmbedKVMLX.encode(zeroInput, config: cfg)
        let zeroRecon = try EmbedKVMLX.decodePrefix(zeroEnc, targetBPE: 4.0)
        eval(zeroRecon)
        #expect(zeroRecon.asArray(Float.self).allSatisfy { $0 == 0 })
    }

    @Test("StrideKVMLX matches QuestKVCache.topBlocks + SDPA on refresh, reuses cached blocks, isolates sequences, and guards shapes")
    func strideKVParityReuseAndIsolation() throws {
        let scale: Float = 1.0 / Float(16).squareRoot()
        let keys = deterministicTensor([1, 2, 640, 16], seed: 101)
        let values = deterministicTensor([1, 2, 640, 16], seed: 202)
        let q1 = deterministicTensor([1, 4, 1, 16], seed: 303)
        let q2 = deterministicTensor([1, 4, 1, 16], seed: 404)

        let quest = QuestKVCache(topK: 2, usesKernel: false)
        _ = quest.updateAndAttend(queries: q1, keys: keys[0..., 0..., ..<639, 0...], values: values[0..., 0..., ..<639, 0...], scale: scale, mask: .causal)
        let questOut = quest.updateAndAttend(queries: q1, keys: keys[0..., 0..., 639 ..< 640, 0...], values: values[0..., 0..., 639 ..< 640, 0...], scale: scale, mask: .none)

        let cfg = StrideKVConfig(blockTokens: 64, sinkTokens: 128, recentTokens: 256, topK: 2, refreshStride: 4)
        var seqA = StrideKVSequenceState()
        let step0 = try StrideKVMLX.attendStep(StrideKVAttentionInput(queries: q1, keys: keys, values: values, scale: scale, stepIndex: 0, config: cfg), state: &seqA)
        #expect(step0.plan.shouldRefresh)
        #expect(maxAbsDiff(step0.output, questOut) <= 1e-5)
        let savedBlocks = try #require(seqA.cachedMiddleBlocks)

        let step1 = try StrideKVMLX.attendStep(StrideKVAttentionInput(queries: q2, keys: keys, values: values, scale: scale, stepIndex: 1, config: cfg), state: &seqA)
        #expect(!step1.plan.shouldRefresh)
        #expect(step1.plan.selectedMiddleBlocks == savedBlocks)

        let keysB = deterministicTensor([1, 2, 640, 16], seed: 909)
        var seqB = StrideKVSequenceState()
        _ = try StrideKVMLX.attendStep(StrideKVAttentionInput(queries: q2, keys: keysB, values: values, scale: scale, stepIndex: 0, config: cfg), state: &seqB)
        #expect(seqA.cachedMiddleBlocks == savedBlocks)
        #expect(seqA.lastRefreshStep == 0)

        let shortKeys = keys[0..., 0..., ..<300, 0...]
        let shortValues = values[0..., 0..., ..<300, 0...]
        var denseState = StrideKVSequenceState()
        let dense = try StrideKVMLX.attendStep(StrideKVAttentionInput(queries: q1, keys: shortKeys, values: shortValues, scale: scale, stepIndex: 0, config: cfg), state: &denseState)
        let sdpaRef = MLXFast.scaledDotProductAttention(queries: q1, keys: shortKeys, values: shortValues, scale: scale, mask: .none)
        #expect(dense.plan.useDenseBypass)
        #expect(maxAbsDiff(dense.output, sdpaRef) <= 1e-5)

        let badQ = deterministicTensor([1, 3, 1, 16], seed: 505)
        var errState = StrideKVSequenceState()
        #expect(throws: EmbedKVAndStrideKVError.shapeMismatch) {
            _ = try StrideKVMLX.attendStep(StrideKVAttentionInput(queries: badQ, keys: keys, values: values, scale: scale, stepIndex: 0, config: cfg), state: &errState)
        }
        let emptyK = MLXArray.zeros([1, 2, 0, 16], dtype: .float32)
        #expect(throws: EmbedKVAndStrideKVError.shapeMismatch) {
            _ = try StrideKVMLX.attendStep(StrideKVAttentionInput(queries: q1, keys: emptyK, values: emptyK, scale: scale, stepIndex: 0, config: cfg), state: &errState)
        }

        let rCfg = StrideKVConfig(blockTokens: 8, sinkTokens: 8, recentTokens: 8, topK: 1, refreshStride: 4)
        let k64 = deterministicTensor([1, 2, 64, 16], seed: 606)
        let v64 = deterministicTensor([1, 2, 64, 16], seed: 707)
        let k32 = k64[0..., 0..., ..<32, 0...]
        let v32 = v64[0..., 0..., ..<32, 0...]
        var regrowState = StrideKVSequenceState()
        let s0 = try StrideKVMLX.attendStep(StrideKVAttentionInput(queries: q1, keys: k64, values: v64, scale: scale, stepIndex: 0, config: rCfg), state: &regrowState)
        #expect(s0.plan.shouldRefresh && regrowState.cachedMiddleBlocks != nil)
        let s1 = try StrideKVMLX.attendStep(StrideKVAttentionInput(queries: q1, keys: k32, values: v32, scale: scale, stepIndex: 1, config: rCfg).withMask(.causal), state: &regrowState)
        #expect(s1.plan.useDenseBypass && s1.plan.invalidatedCache)
        #expect(regrowState.cachedMiddleBlocks == nil && regrowState.lastRefreshStep == nil && regrowState.lastSeqLen == 32)
        let k64New = deterministicTensor([1, 2, 64, 16], seed: 808)
        let s2 = try StrideKVMLX.attendStep(StrideKVAttentionInput(queries: q1, keys: k64New, values: v64, scale: scale, stepIndex: 2, config: rCfg), state: &regrowState)
        #expect(s2.plan.shouldRefresh && regrowState.cachedMiddleBlocks != nil)
        #expect(throws: EmbedKVAndStrideKVError.invalidStepIndex) {
            _ = try StrideKVMLX.attendStep(StrideKVAttentionInput(queries: q1, keys: k32, values: v32, scale: scale, stepIndex: -1, config: rCfg).withMask(.causal), state: &regrowState)
        }
        #expect(throws: EmbedKVAndStrideKVError.invalidStride) {
            _ = try StrideKVMLX.attendStep(StrideKVAttentionInput(queries: q1, keys: k32, values: v32, scale: scale, stepIndex: 0, config: StrideKVConfig(refreshStride: 0)).withMask(.causal), state: &regrowState)
        }
    }
}
