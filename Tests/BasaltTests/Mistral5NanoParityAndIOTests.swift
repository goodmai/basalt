import BasaltCore
import BasaltInference
import Foundation
import MLX
import Testing

@Suite("Mistral 5 Nano logical vs physical expert streaming I/O counter")
struct Mistral5NanoExpertIOCounterTests {
    private static let pv3PairBytes: Int64 = 2_762_240
    private static let cache27MiBBytes: Int64 = 27 * 1024 * 1024

    private static func issue1490SevenRoutes() -> [ExpertStreamingRouteSample] {
        let pair = pv3PairBytes
        let retained = 10 * pair
        return [
            ExpertStreamingRouteSample(expertRequests: 10, cacheHits: 0, logicalRequestedBytes: 10 * pair, physicalDiskReadBytes: 10 * pair, residentCacheBytes: retained),
            ExpertStreamingRouteSample(expertRequests: 10, cacheHits: 8, logicalRequestedBytes: 10 * pair, physicalDiskReadBytes: 2 * pair, residentCacheBytes: retained),
            ExpertStreamingRouteSample(expertRequests: 3, cacheHits: 2, logicalRequestedBytes: 3 * pair, physicalDiskReadBytes: 1 * pair, residentCacheBytes: retained),
            ExpertStreamingRouteSample(expertRequests: 2, cacheHits: 1, logicalRequestedBytes: 2 * pair, physicalDiskReadBytes: 1 * pair, residentCacheBytes: retained),
            ExpertStreamingRouteSample(expertRequests: 2, cacheHits: 0, logicalRequestedBytes: 2 * pair, physicalDiskReadBytes: 2 * pair, residentCacheBytes: retained),
            ExpertStreamingRouteSample(expertRequests: 1, cacheHits: 0, logicalRequestedBytes: 1 * pair, physicalDiskReadBytes: 1 * pair, residentCacheBytes: retained),
            ExpertStreamingRouteSample(expertRequests: 1, cacheHits: 1, logicalRequestedBytes: 1 * pair, physicalDiskReadBytes: 0, residentCacheBytes: retained),
        ]
    }

    @Test("Reproduces #1490 seven-route PV3 replay byte reduction from 80,104,960 to 46,958,080 bytes")
    func reproducesIssue1490SevenRouteReplay() throws {
        var cached = ExpertStreamingIOCounter(
            checkpointFamily: .mistral5Nano95BA7B,
            checkpointLabel: "mistralai/NemoChonk-Nano-95B-A7B-Preview"
        )
        var uncached = ExpertStreamingIOCounter(
            checkpointFamily: .mistral5Nano95BA7B,
            checkpointLabel: "mistralai/NemoChonk-Nano-95B-A7B-Preview"
        )
        for sample in Self.issue1490SevenRoutes() {
            try cached.recordRoute(sample)
            let coldSample = ExpertStreamingRouteSample(
                expertRequests: sample.expertRequests,
                cacheHits: 0,
                logicalRequestedBytes: sample.logicalRequestedBytes,
                physicalDiskReadBytes: sample.logicalRequestedBytes,
                residentCacheBytes: 0
            )
            try uncached.recordRoute(coldSample)
        }

        #expect(cached.routeCount == 7)
        #expect(cached.totalExpertRequests == 29)
        #expect(cached.totalCacheHits == 12)
        #expect(cached.totalCacheMisses == 17)
        #expect(cached.logicalRequestedBytes == 80_104_960)
        #expect(cached.physicalDiskReadBytes == 46_958_080)
        #expect(cached.savedBytes == 33_146_880)
        #expect(cached.currentCacheBytes == 27_622_400)
        #expect(cached.peakCacheBytes == 27_622_400)
        #expect(cached.peakCacheBytes <= Self.cache27MiBBytes)
        #expect(Swift.abs(cached.cacheHitRatio - (12.0 / 29.0)) < 1e-12)
        #expect(Swift.abs(cached.ioByteReductionRatio - (33_146_880.0 / 80_104_960.0)) < 1e-12)
        #expect(Swift.abs(cached.ioByteReductionRatio * 100.0 - 41.38) < 0.01)
        #expect(Swift.abs(cached.physicalToLogicalRatio - (46_958_080.0 / 80_104_960.0)) < 1e-12)

        #expect(uncached.logicalRequestedBytes == 80_104_960)
        #expect(uncached.physicalDiskReadBytes == 80_104_960)
        #expect(uncached.savedBytes == 0)
        #expect(uncached.cacheHitRatio == 0.0)
        #expect(uncached.ioByteReductionRatio == 0.0)
        #expect(uncached.peakCacheBytes == 0)

        let encoded = try JSONEncoder().encode(cached)
        let decoded = try JSONDecoder().decode(ExpertStreamingIOCounter.self, from: encoded)
        #expect(decoded == cached)
    }

    @Test("Rejects merging 422B Flash SSD or smaller Mistral checkpoints into a 95B-A7B Nano report")
    func rejectsCrossFamilyAggregationIntoNanoSummary() throws {
        var nano = ExpertStreamingIOCounter(
            checkpointFamily: .mistral5Nano95BA7B,
            checkpointLabel: "NemoChonk-Nano-95B-A7B-Preview"
        )
        let nanoSample = ExpertStreamingRouteSample(
            expertRequests: 10,
            cacheHits: 4,
            logicalRequestedBytes: 10 * Self.pv3PairBytes,
            physicalDiskReadBytes: 6 * Self.pv3PairBytes,
            residentCacheBytes: 10 * Self.pv3PairBytes
        )
        try nano.recordRoute(nanoSample)
        let nanoSnapshot = nano

        var flash422B = ExpertStreamingIOCounter(
            checkpointFamily: .mistral422BFlashSSD,
            checkpointLabel: "NemoChonk-Flash-422B-A24B-Preview"
        )
        try flash422B.recordRoute(
            ExpertStreamingRouteSample(
                expertRequests: 8,
                cacheHits: 2,
                logicalRequestedBytes: 64_000_000,
                physicalDiskReadBytes: 48_000_000,
                residentCacheBytes: 32_000_000
            )
        )

        var smallerMistral = ExpertStreamingIOCounter(
            checkpointFamily: .other,
            checkpointLabel: "Ministral-3-8B-Instruct-2512"
        )
        try smallerMistral.recordRoute(
            ExpertStreamingRouteSample(
                expertRequests: 4,
                cacheHits: 1,
                logicalRequestedBytes: 8_000_000,
                physicalDiskReadBytes: 6_000_000,
                residentCacheBytes: 4_000_000
            )
        )

        let flashError = ExpertStreamingIOError.segregationError(
            expected: .mistral5Nano95BA7B,
            actual: .mistral422BFlashSSD
        )
        let otherError = ExpertStreamingIOError.segregationError(
            expected: .mistral5Nano95BA7B,
            actual: .other
        )
        #expect(throws: flashError) { try nano.merge(flash422B) }
        #expect(nano == nanoSnapshot)
        #expect(throws: otherError) { try nano.merge(smallerMistral) }
        #expect(nano == nanoSnapshot)
        #expect(throws: flashError) {
            try ExpertStreamingIOCounter.aggregate([nano, flash422B], expectedFamily: .mistral5Nano95BA7B)
        }
    }

    @Test("Aggregates matching 95B-A7B Nano counters and preserves peak resident cache bytes")
    func aggregatesMatchingNanoCountersAndTracksPeakCache() throws {
        var nanoA = ExpertStreamingIOCounter(checkpointFamily: .mistral5Nano95BA7B)
        try nanoA.recordRoute(
            ExpertStreamingRouteSample(
                expertRequests: 10,
                cacheHits: 4,
                logicalRequestedBytes: 10 * Self.pv3PairBytes,
                physicalDiskReadBytes: 6 * Self.pv3PairBytes,
                residentCacheBytes: 10 * Self.pv3PairBytes
            )
        )
        var nanoB = ExpertStreamingIOCounter(checkpointFamily: .mistral5Nano95BA7B)
        try nanoB.recordRoute(
            ExpertStreamingRouteSample(
                expertRequests: 5,
                cacheHits: 5,
                logicalRequestedBytes: 5 * Self.pv3PairBytes,
                physicalDiskReadBytes: 0,
                residentCacheBytes: 12 * Self.pv3PairBytes
            )
        )
        let aggregated = try ExpertStreamingIOCounter.aggregate(
            [nanoA, nanoB],
            expectedFamily: .mistral5Nano95BA7B,
            checkpointLabel: "Nano-Combined"
        )
        let directMerged = try nanoA.merged(with: nanoB)
        #expect(aggregated.routeCount == 2)
        #expect(aggregated.totalExpertRequests == 15)
        #expect(aggregated.totalCacheHits == 9)
        #expect(aggregated.logicalRequestedBytes == 15 * Self.pv3PairBytes)
        #expect(aggregated.physicalDiskReadBytes == 6 * Self.pv3PairBytes)
        #expect(aggregated.peakCacheBytes == 12 * Self.pv3PairBytes)
        #expect(aggregated.currentCacheBytes == 12 * Self.pv3PairBytes)
        #expect(directMerged.logicalRequestedBytes == aggregated.logicalRequestedBytes)
        #expect(directMerged.physicalDiskReadBytes == aggregated.physicalDiskReadBytes)
    }

    @Test("Rejects invalid measurements and integer overflow without mutating counter state")
    func rejectsInvalidMeasurementsAtomically() throws {
        var counter = ExpertStreamingIOCounter(checkpointFamily: .mistral5Nano95BA7B)
        #expect(counter.cacheHitRatio == 0.0)
        #expect(counter.ioByteReductionRatio == 0.0)
        #expect(counter.physicalToLogicalRatio == 0.0)

        let baseline = ExpertStreamingRouteSample(
            expertRequests: 4,
            cacheHits: 2,
            logicalRequestedBytes: 1_000,
            physicalDiskReadBytes: 500,
            residentCacheBytes: 500
        )
        try counter.recordRoute(baseline)
        let saved = counter

        let invalidSamples: [ExpertStreamingRouteSample] = [
            ExpertStreamingRouteSample(expertRequests: 2, cacheHits: 3, logicalRequestedBytes: 100, physicalDiskReadBytes: 0, residentCacheBytes: 0),
            ExpertStreamingRouteSample(expertRequests: -1, cacheHits: 0, logicalRequestedBytes: 100, physicalDiskReadBytes: 0, residentCacheBytes: 0),
            ExpertStreamingRouteSample(expertRequests: 1, cacheHits: 0, logicalRequestedBytes: -10, physicalDiskReadBytes: 0, residentCacheBytes: 0),
            ExpertStreamingRouteSample(expertRequests: 1, cacheHits: 0, logicalRequestedBytes: 10, physicalDiskReadBytes: -1, residentCacheBytes: 0),
            ExpertStreamingRouteSample(expertRequests: 1, cacheHits: 0, logicalRequestedBytes: 10, physicalDiskReadBytes: 10, residentCacheBytes: -5),
            ExpertStreamingRouteSample(expertRequests: 1, cacheHits: 0, logicalRequestedBytes: Int64.max, physicalDiskReadBytes: 0, residentCacheBytes: 0),
        ]
        for bad in invalidSamples {
            #expect(throws: ExpertStreamingIOError.self) {
                try counter.recordRoute(bad)
            }
            #expect(counter == saved)
        }
    }
}

@Suite("Mistral 5 active top-k SwiGLU expert parity verifier", .serialized)
struct Mistral5ExpertParityVerifierTests {
    private static func deterministicTensor(
        shape: [Int],
        seed: Int,
        scale: Float
    ) -> MLXArray {
        let count = shape.reduce(1, *)
        var values: [Float] = []
        values.reserveCapacity(count)
        for index in 0 ..< count {
            let mixed = ((index &* 37 &+ seed &* 101 &+ 17) % 257) - 128
            values.append((Float(mixed) / 128.0) * scale)
        }
        return MLXArray(values, shape).asType(.float32)
    }

    private static func makeFixture() -> (weights: Mistral5ExpertWeights, input: Mistral5MoERoutingInput, activeIds: [Int]) {
        let numExperts = 8
        let hiddenDim = 16
        let intermediateDim = 32
        let weights = Mistral5ExpertWeights(
            gateProj: deterministicTensor(shape: [numExperts, intermediateDim, hiddenDim], seed: 11, scale: 0.2),
            upProj: deterministicTensor(shape: [numExperts, intermediateDim, hiddenDim], seed: 23, scale: 0.2),
            downProj: deterministicTensor(shape: [numExperts, hiddenDim, intermediateDim], seed: 37, scale: 0.2)
        )
        let hiddenStates = deterministicTensor(shape: [4, hiddenDim], seed: 53, scale: 0.5)
        let routedIds: [Int32] = [
            0, 3, 7,
            2, 5, 2,
            1, 4, 6,
            7, 0, 5,
        ]
        let routerProbs: [Float] = [
            0.50, 0.30, 0.20,
            0.40, 0.35, 0.25,
            0.60, 0.25, 0.15,
            0.45, 0.35, 0.20,
        ]
        let input = Mistral5MoERoutingInput(
            hiddenStates: hiddenStates,
            expertIndices: MLXArray(routedIds, [4, 3]),
            routerProbs: MLXArray(routerProbs, [4, 3])
        )
        return (weights, input, routedIds.map(Int.init))
    }

    @Test("Passes exact top-k SwiGLU expert parity against dense reference in FP32 and BF16")
    func passesTopKSwiGLUParityInFP32AndBF16() throws {
        let fixture = Self.makeFixture()
        let streamed = try fixture.weights.streamedExperts(for: fixture.activeIds)

        let fp32Report = try Mistral5ExpertParityVerifier.verifyStreamed(
            input: fixture.input,
            weights: fixture.weights,
            streamedExperts: streamed,
            precision: .float32
        )
        #expect(fp32Report.passed)
        #expect(fp32Report.allFinite)
        #expect(fp32Report.precision == .float32)
        #expect(fp32Report.tokenCount == 4)
        #expect(fp32Report.topK == 3)
        #expect(fp32Report.maxAbsDiff < 1e-4)
        #expect(fp32Report.relativeError < 1e-4)

        let bf16Report = try Mistral5ExpertParityVerifier.verifyStreamed(
            input: fixture.input,
            weights: fixture.weights,
            streamedExperts: streamed,
            precision: .bfloat16
        )
        #expect(bf16Report.passed)
        #expect(bf16Report.allFinite)
        #expect(bf16Report.precision == .bfloat16)
        #expect(bf16Report.maxAbsDiff < 1e-2)
        #expect(bf16Report.relativeError < 1e-2)

        let batchedInput = Mistral5MoERoutingInput(
            hiddenStates: fixture.input.hiddenStates.reshaped(2, 2, 16),
            expertIndices: fixture.input.expertIndices.reshaped(2, 2, 3),
            routerProbs: fixture.input.routerProbs.reshaped(2, 2, 3)
        )
        let batchedOut = try Mistral5ExpertParityVerifier.streamedProjection(
            input: batchedInput,
            experts: streamed,
            precision: .float32
        )
        #expect(batchedOut.shape == [2, 2, 16])
        let batchedReport = try Mistral5ExpertParityVerifier.verify(
            candidateOutput: batchedOut,
            input: batchedInput,
            weights: fixture.weights,
            precision: .float32
        )
        #expect(batchedReport.passed)
        #expect(batchedReport.maxAbsDiff < 1e-4)
    }

    @Test("Rejects deliberately corrupted active expert weights and non-finite outputs")
    func rejectsCorruptedExpertWeightAndNonFiniteOutput() throws {
        let fixture = Self.makeFixture()
        var corrupted = try fixture.weights.streamedExperts(for: fixture.activeIds)
        let target = try #require(corrupted[3])
        corrupted[3] = Mistral5StreamedExpert(
            expertId: target.expertId,
            gateProj: target.gateProj,
            upProj: target.upProj,
            downProj: target.downProj + MLXArray(Float(0.75), dtype: .float32)
        )

        let fp32Report = try Mistral5ExpertParityVerifier.verifyStreamed(
            input: fixture.input,
            weights: fixture.weights,
            streamedExperts: corrupted,
            precision: .float32
        )
        #expect(!fp32Report.passed)
        #expect(fp32Report.allFinite)
        #expect(fp32Report.maxAbsDiff > 1e-4)

        let bf16Report = try Mistral5ExpertParityVerifier.verifyStreamed(
            input: fixture.input,
            weights: fixture.weights,
            streamedExperts: corrupted,
            precision: .bfloat16
        )
        #expect(!bf16Report.passed)
        #expect(bf16Report.allFinite)
        #expect(bf16Report.maxAbsDiff > 1e-2)

        let nanCandidate = MLXArray(
            Array(repeating: Float.nan, count: 4 * 16),
            [4, 16]
        )
        let nanReport = try Mistral5ExpertParityVerifier.verify(
            candidateOutput: nanCandidate,
            input: fixture.input,
            weights: fixture.weights,
            precision: .float32
        )
        #expect(!nanReport.passed)
        #expect(!nanReport.allFinite)
    }

    @Test("Rejects missing streamed experts, mismatched expert ids, out-of-range indices, and bad tolerances")
    func rejectsMalformedRoutingAndStreamedInputs() throws {
        let fixture = Self.makeFixture()
        var missing = try fixture.weights.streamedExperts(for: fixture.activeIds)
        missing.removeValue(forKey: 5)
        #expect(throws: BasaltError.self) {
            try Mistral5ExpertParityVerifier.streamedProjection(
                input: fixture.input,
                experts: missing,
                precision: .float32
            )
        }

        var mismatched = try fixture.weights.streamedExperts(for: fixture.activeIds)
        let expert0 = try #require(mismatched[0])
        mismatched[0] = Mistral5StreamedExpert(
            expertId: 7,
            gateProj: expert0.gateProj,
            upProj: expert0.upProj,
            downProj: expert0.downProj
        )
        #expect(throws: BasaltError.self) {
            try Mistral5ExpertParityVerifier.streamedProjection(
                input: fixture.input,
                experts: mismatched,
                precision: .float32
            )
        }

        let outOfRangeInput = Mistral5MoERoutingInput(
            hiddenStates: fixture.input.hiddenStates,
            expertIndices: MLXArray(Array(repeating: Int32(8), count: 12), [4, 3]),
            routerProbs: fixture.input.routerProbs
        )
        #expect(throws: BasaltError.self) {
            try Mistral5ExpertParityVerifier.denseReferenceProjection(
                input: outOfRangeInput,
                weights: fixture.weights,
                precision: .float32
            )
        }

        let streamed = try fixture.weights.streamedExperts(for: fixture.activeIds)
        #expect(throws: BasaltError.self) {
            try Mistral5ExpertParityVerifier.verifyStreamed(
                input: fixture.input,
                weights: fixture.weights,
                streamedExperts: streamed,
                precision: .float32,
                tolerance: Mistral5ParityTolerance(maxAbsDiff: -1e-4, maxRelativeError: 1e-4)
            )
        }
        #expect(throws: BasaltError.self) {
            try Mistral5ExpertParityVerifier.verifyStreamed(
                input: fixture.input,
                weights: fixture.weights,
                streamedExperts: streamed,
                precision: .float32,
                tolerance: Mistral5ParityTolerance(maxAbsDiff: 1e-4, maxRelativeError: .nan)
            )
        }
    }
}
