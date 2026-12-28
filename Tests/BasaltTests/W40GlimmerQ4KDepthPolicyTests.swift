import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class PartialMatchBlockDrafter: Module, MTPDrafterModel {
    let continuation: [Int]
    let promptLength: Int
    let matchPrefix: Int
    let maximumBlockSize: Int? = 16
    let requiresSharedTargetKV = false
    let requiresPromptPrefill = false
    let requiresGreedySampling = false
    var requestedBlockSizes: [Int] = []

    init(continuation: [Int], promptLength: Int, matchPrefix: Int) {
        self.continuation = continuation
        self.promptLength = promptLength
        self.matchPrefix = matchPrefix
        super.init()
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }

    func draftBlock(target _: any LanguageModel, input: MTPDraftInput, sampler _: any LogitSampler) -> MLXArray {
        requestedBlockSizes.append(input.blockSize)
        let count = Swift.max(1, input.blockSize - 1)
        let start = input.queryOffset - promptLength + 1
        var ids: [Int32] = []
        ids.reserveCapacity(count)
        for offset in 0 ..< count {
            let idx = start + offset
            let truth = continuation.indices.contains(idx) ? continuation[idx] : 0
            let chosen = offset < matchPrefix ? truth : (truth + 19) % 256
            ids.append(Int32(chosen))
        }
        return MLXArray(ids).reshaped(1, count).asType(input.lastToken.dtype)
    }
}

@Suite("Wave 40 DFlashBlockDepthPolicy value core and ConfidenceMTPSpeculativeIterator integration (#1784)", .serialized)
struct W40DFlashBlockDepthPolicyTests {
    @Test("Partial acceptance on 16-token block stays in the 7..10 sweet spot and never collapses to 1")
    func partialAcceptanceStaysInSweetSpot() {
        var policy = DFlashBlockDepthPolicy(blockSize: 16)
        #expect(policy.minDepth == 1)
        #expect(policy.maxDepth == 15)
        #expect(policy.currentDepth == 15)

        let rounds: [(proposed: Int, accepted: Int)] = [
            (15, 5), (7, 5), (7, 6), (8, 8), (10, 5), (8, 5), (8, 6),
        ]
        var depths: [Int] = []
        for round in rounds {
            let next = policy.recordRound(proposed: round.proposed, accepted: round.accepted)
            depths.append(next)
            #expect((7 ... 10).contains(next))
            #expect(next > 1)
        }
        #expect(depths == [7, 7, 8, 10, 8, 8, 8])
        #expect(policy.totalRounds == rounds.count)
        #expect(policy.consecutiveZeroRounds == 0)

        var lowPartial = DFlashBlockDepthPolicy(blockSize: 16)
        #expect(lowPartial.recordRound(proposed: 15, accepted: 4) == 6)
        var highPartial = DFlashBlockDepthPolicy(blockSize: 16)
        #expect(highPartial.recordRound(proposed: 15, accepted: 8) == 10)
    }

    @Test("Full acceptance ramps aggressively by at least +2 or ceil(1.5 * ewma) up to maxDepth")
    func fullAcceptanceAggressiveRamp() {
        var policy = DFlashBlockDepthPolicy(minDepth: 1, maxDepth: 15, initialDepth: 1)
        var observed: [Int] = []
        while policy.currentDepth < 15 {
            let proposed = policy.currentDepth
            let next = policy.recordRound(proposed: proposed, accepted: proposed)
            observed.append(next)
        }
        #expect(observed == [3, 5, 7, 9, 11, 13, 15])
        #expect(policy.recordRound(proposed: 15, accepted: 15) == 15)
        #expect(policy.consecutiveFullRounds == 8)

        var highEwma = DFlashBlockDepthPolicy(minDepth: 1, maxDepth: 15, initialDepth: 6)
        _ = highEwma.recordRound(proposed: 6, accepted: 6)
        #expect(highEwma.currentDepth == 9)
    }

    @Test("Zero acceptance uses hysteresis before halving gracefully and recovers fast on the next hit")
    func zeroAcceptanceBackoffAndFastRecovery() {
        var policy = DFlashBlockDepthPolicy(blockSize: 16)
        #expect(policy.recordRound(proposed: 15, accepted: 0) == 15)
        #expect(policy.consecutiveZeroRounds == 1)
        #expect(policy.recordRound(proposed: 15, accepted: 0) == 7)
        #expect(policy.recordRound(proposed: 7, accepted: 0) == 3)
        #expect(policy.recordRound(proposed: 3, accepted: 0) == 1)
        #expect(policy.recordRound(proposed: 1, accepted: 0) == 1)
        #expect(policy.consecutiveZeroRounds == 5)

        #expect(policy.recordRound(proposed: 1, accepted: 1) == 3)
        #expect(policy.consecutiveZeroRounds == 0)
        #expect(policy.recordRound(proposed: 3, accepted: 2) == 4)

        var immediate = DFlashBlockDepthPolicy(maxDepth: 15, zeroBackoffHysteresis: 1)
        #expect(immediate.recordRound(proposed: 15, accepted: 0) == 7)
        #expect(immediate.recordRound(proposed: 7, accepted: 0) == 3)
        #expect(immediate.recordRound(proposed: 3, accepted: 0) == 1)
    }

    @Test(arguments: [Int.min, -1, 0, 1, 2, 16, Int.max])
    func blockSizeBoundsCoverTheEntireIntegerRange(_ size: Int) {
        let expected = size <= 2 ? 1 : size - 1
        let fresh = DFlashBlockDepthPolicy(blockSize: size)
        let resized = DFlashBlockDepthPolicy(maxDepth: Int.max).clamped(toBlockSize: size)
        #expect(fresh.maxDepth == expected)
        #expect(fresh.currentDepth == expected)
        #expect(resized == fresh)
    }

    @Test("Bounds clamping, preserveFullBlockForLargeBlockDrafter, clamped(toBlockSize:), and determinism hold")
    func boundsClampingFullBlockPreservationAndDeterminism() {
        var clamped = DFlashBlockDepthPolicy(
            minDepth: 0,
            maxDepth: 0,
            initialDepth: 99,
            ewmaAlpha: .nan,
            zeroBackoffHysteresis: 0
        )
        #expect(clamped.minDepth == 1 && clamped.maxDepth == 1 && clamped.currentDepth == 1)
        #expect(clamped.ewmaAlpha == 0.35 && clamped.zeroBackoffHysteresis == 1)
        #expect(clamped.recordRound(proposed: -3, accepted: -2) == 1)
        #expect(clamped.recordRound(proposed: 2, accepted: 9) == 1)

        var preserve = DFlashBlockDepthPolicy(
            blockSize: 16,
            preserveFullBlockForLargeBlockDrafter: true
        )
        #expect(preserve.recordRound(proposed: 15, accepted: 5) == 15)
        #expect(preserve.recordRound(proposed: 15, accepted: 0) == 15)
        #expect(preserve.recordRound(proposed: 15, accepted: 0) == 7)
        #expect(preserve.recordRound(proposed: 7, accepted: 3) == 15)

        let shrunk = preserve.clamped(toBlockSize: 8)
        #expect(shrunk.maxDepth == 7 && shrunk.currentDepth == 7 && shrunk.totalRounds == 4)

        var first = DFlashBlockDepthPolicy(minDepth: 2, maxDepth: 12, initialDepth: 10)
        var second = DFlashBlockDepthPolicy(minDepth: 2, maxDepth: 12, initialDepth: 10)
        let trace: [(Int, Int)] = [(10, 4), (6, 6), (8, 0), (8, 0), (4, 3), (5, 0), (5, 0), (2, 0), (2, 2)]
        for (proposed, accepted) in trace {
            #expect(first.recordRound(proposed: proposed, accepted: accepted) == second.recordRound(proposed: proposed, accepted: accepted))
            #expect((2 ... 12).contains(first.currentDepth))
        }
        #expect(first == second)
    }

    @Test("ConfidenceMTPSpeculativeIterator keeps DFlash-2 depth in 7..10 under 5-token partial matches with exact greedy parity (#228)")
    func confidenceIteratorMaintainsAdaptiveDepthWithGreedyParity() throws {
        let prompt: [Int32] = [3, 17, 42, 88, 19, 7]
        let params = GenerateParameters(maxTokens: 32, temperature: 0)
        let refModel = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        refModel.train(false)
        try refModel.prepare()
        var plainIter = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: refModel, parameters: params)
        var expected: [Int] = []
        while let tok = plainIter.next() { expected.append(tok) }
        try #require(expected.count == 32)

        let target = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        target.train(false)
        try target.prepare()
        target.dflashTargetLayerIds = [0, 2]
        let drafter = PartialMatchBlockDrafter(continuation: expected, promptLength: prompt.count, matchPrefix: 5)
        var iter = try ConfidenceMTPSpeculativeIterator(
            input: LMInput(tokens: MLXArray(prompt)),
            mainModel: target,
            drafter: drafter,
            parameters: params,
            options: ConfidenceMTPOptions(blockSize: 16)
        )
        var actual: [Int] = []
        while let tok = iter.next() { actual.append(tok) }

        #expect(actual == expected)
        #expect(iter.passthroughReason == nil)
        #expect(iter.acceptedDraftTokens >= 20)
        try #require(drafter.requestedBlockSizes.count >= 4)
        #expect(drafter.requestedBlockSizes[0] == 16)
        for width in drafter.requestedBlockSizes.dropFirst().dropLast() {
            #expect((8 ... 11).contains(width), "expected adaptive verify width in 8..11, got \(width)")
        }
    }
}

@Suite("Wave 40 Glimmer Q4_K fast Metal kernels #228 GPU parity and adversarial audit (#1784)", .serialized)
struct W40GlimmerQ4KFastKernelsTests {
    private static let verifyWidths = [1, 2, 3, 4, 7, 8, 9, 12, 16]
    private static let kDims = [256, 512, 1024]
    private static let nDims = [33, 64, 129]

    private static func makeInputs(rows: Int, columns: Int, dtype: DType) -> MLXArray {
        let count = rows * columns
        let values = (0 ..< count).map { idx in
            Float((idx * 17 + idx / 5 + idx / 23) % 31 - 15) / 128.0
        }
        return MLXArray(values).reshaped(rows, columns).asType(dtype)
    }

    private static func verifyError(actual: MLXArray, expected: MLXArray, dtype: DType, label: String) {
        let act = actual.asType(.float32)
        eval(act, expected)
        #expect(isFinite(act).all().item(Bool.self), "\(label) produced non-finite values")
        let tolerance: Float = switch dtype {
        case .float32: 4e-5
        case .float16: 0.0008
        default: 0.005
        }
        let errors = abs(act - expected) / (1 + abs(expected))
        let maxErr = errors.max().item(Float.self)
        #expect(maxErr <= tolerance, "\(label) maxErr=\(maxErr) > \(tolerance)")
    }

    @Test("Q4_K decode and verify kernels match exact FP32 dequantized reference across M=1..16, K=256/512/1024, odd N=33/64/129, and f16/bf16 (#228)",
          arguments: [DType.float16, .bfloat16])
    func q4KParityAcrossWidthsKAndOddN(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        for k in Self.kDims {
            for n in Self.nDims {
                let blocksPerRow = k / 256
                let bytes = GGUFKernelTests.blocks(.q4K, count: n * blocksPerRow, seed: UInt64(k * 31 + n), scale: 0.004)
                let packed = GGUFKernelTests.packed(bytes, rows: n)
                let dense = GGUFKernelTests.dense(bytes, .q4K, rows: n, columns: k)
                for m in Self.verifyWidths {
                    let x = Self.makeInputs(rows: m, columns: k, dtype: dtype)
                    let expected = matmul(x.asType(.float32), dense.T)
                    let registry = NativeKernelStatusRegistry()
                    let (out, telemetry) = GGUFGlimmerFastKernels.withTelemetryScope(registry: registry) {
                        GGUFGlimmerFastKernels.dispatchVerify(x, packed: packed, type: .q4K)
                    }
                    let actual = try #require(out)
                    try #require(actual.shape == [m, n] && actual.dtype == dtype)
                    Self.verifyError(actual: actual, expected: expected, dtype: dtype, label: "q4K \(dtype) M=\(m) N=\(n) K=\(k)")
                    #expect(telemetry.q4KVerifyHits == 1 && telemetry.fallbackHits == 0)
                    let entry = try #require(registry.snapshot().kernels.first)
                    #expect(entry.uses64BitOffsets && entry.category == "gguf" && entry.hitCount == 1)
                }
            }
        }
    }

    @Test("Large-N NR=4 register path, HALF_MMA matrix path, unaligned byte slices, and tiny odd N=1/3/7/17 stay exact across f32/f16/bf16 (#228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func q4KLargeNUnalignedAndTinyOddOutputs(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu, GGUFGlimmerFastKernels.isApple9OrNewer() else { return }
        for n in [1, 3, 7, 17, 259] {
            let k = 512
            let bytes = GGUFKernelTests.blocks(.q4K, count: n * 2, seed: UInt64(17840 + n), scale: 0.004)
            let storage = MLXArray([UInt8(0)] + bytes)
            let packed = storage[1...].reshaped(n, -1)
            let dense = GGUFKernelTests.dense(bytes, .q4K, rows: n, columns: k)
            for m in [1, 2, 3, 4, 7, 8, 9, 12, 16] {
                let x = Self.makeInputs(rows: m, columns: k, dtype: dtype)
                let expected = matmul(x.asType(.float32), dense.T)
                let (out, hits) = GGUFGlimmerFastKernels.withTelemetryScope {
                    GGUFGlimmerFastKernels.dispatchVerify(x, packed: packed, type: .q4K)
                }
                let actual = try #require(out)
                try #require(actual.shape == [m, n] && actual.dtype == dtype)
                Self.verifyError(actual: actual, expected: expected, dtype: dtype, label: "unaligned \(dtype) M=\(m) N=\(n)")
                let paired = m <= 2 && GGUFGlimmerFastKernels.supportsPairedDecode
                let expectedReg = !paired && (m <= 4 || (m <= 8 && n <= 256))
                let expectedMat = !paired && !expectedReg
                #expect(hits.q4KRegisterHits == (expectedReg ? 1 : 0))
                #expect(hits.q4KMatrixHits == (expectedMat ? 1 : 0))
            }
        }
    }

    @Test("Zero Q4_K blocks with extreme BF16 magnitudes stay finite zero and CPU fallback preserves parity (#228)")
    func zeroBlocksExtremeMagnitudesAndCPUFallback() throws {
        let n = 33
        let k = 256
        let zeroPacked = MLXArray([UInt8](repeating: 0, count: n * 144), [n, 144])
        for m in [1, 2, 4, 8, 16] {
            let extreme = (MLXRandom.normal([m, k], key: MLXRandom.key(UInt64(m + 700))) * Float(30_000)).asType(.bfloat16)
            let out = GGUFGlimmerFastKernels.linear(extreme, packed: zeroPacked, type: .q4K).asType(.float32)
            eval(out)
            #expect(isFinite(out).all().item(Bool.self))
            #expect(abs(out).max().item(Float.self) == 0.0)
        }

        let bytes = GGUFKernelTests.blocks(.q4K, count: n * 2, seed: 17849, scale: 0.004)
        let packed = GGUFKernelTests.packed(bytes, rows: n)
        let dense = GGUFKernelTests.dense(bytes, .q4K, rows: n, columns: 512)
        let x = Self.makeInputs(rows: 8, columns: 512, dtype: .bfloat16)
        let expected = matmul(x.asType(.float32), dense.T)
        let (cpuOut, cpuTel) = GGUFGlimmerFastKernels.withTelemetryScope {
            Device.withDefaultDevice(.cpu) {
                GGUFGlimmerFastKernels.linear(x, packed: packed, type: .q4K)
            }
        }
        #expect(cpuTel.fallbackHits >= 1 && cpuTel.q4KMatrixHits == 0)
        Self.verifyError(actual: cpuOut, expected: expected, dtype: .bfloat16, label: "cpu fallback q4K M=8")
    }
}
