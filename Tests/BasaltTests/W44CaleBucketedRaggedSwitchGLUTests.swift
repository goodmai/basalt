import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct W44DenseExpert {
    let gate: MLXArray
    let up: MLXArray
    let down: MLXArray
    let activeMask: MLXArray
}

private struct W44RaggedScenario {
    let module: BucketedRaggedSwitchGLU
    let referenceExperts: [W44DenseExpert?]
    let bias: MLXArray?
}

private enum W44CaleFixture {
    static let hiddenSize = 64
    static let bucketWidths = [8, 16, 32]
    static let numExperts = 9
    static let expertBucketMap: [Int32] = [0, -1, 0, 1, -1, 1, 2, 2, -1]
    static let expertLocalMap: [Int32] = [0, -1, 1, 0, -1, 1, 0, 1, -1]

    static func deterministicMatrix(rows: Int, cols: Int, scale: Float, seed: Int, dtype: DType = .bfloat16) -> MLXArray {
        let values: [Float] = (0 ..< (rows * cols)).map { idx in
            let mixed = ((idx &* 31 &+ seed &* 97 &+ (idx / 7) &* 13) % 41) - 20
            return (Float(mixed) / 20.0) * scale
        }
        return MLXArray(values, [rows, cols]).asType(dtype)
    }

    static func makeInput(batch: Int, tokens: Int, seed: Int, dtype: DType = .bfloat16) -> MLXArray {
        deterministicMatrix(rows: batch * tokens, cols: hiddenSize, scale: 0.45, seed: seed, dtype: dtype)
            .reshaped(batch, tokens, hiddenSize)
    }

    static func makeRouting(batch: Int, tokens: Int, topK: Int, seed: Int) -> (indices: MLXArray, weights: MLXArray) {
        let total = batch * tokens
        var idxVals: [Int32] = []
        var wVals: [Float] = []
        idxVals.reserveCapacity(total * topK)
        wVals.reserveCapacity(total * topK)
        for t in 0 ..< total {
            let rawWeights: [Float] = (0 ..< topK).map { slot in
                idxVals.append(Int32((t * 3 + slot * 2 + seed) % numExperts))
                return Float(((t + 1) * (slot + 2) + seed) % 11 + 1)
            }
            let sumW = rawWeights.reduce(0, +)
            wVals.append(contentsOf: rawWeights.map { $0 / sumW })
        }
        return (MLXArray(idxVals, [batch, tokens, topK]), MLXArray(wVals, [batch, tokens, topK]).asType(.bfloat16))
    }

    static func activePattern(width: Int, partial: Bool) -> [Bool] {
        guard partial else { return [Bool](repeating: true, count: width) }
        return (0 ..< width).map { !($0 % 3 == 1 || $0 == width - 1) }
    }

    static func makeDenseBucket(width: Int, seed: Int, inactiveGarbage: Float) -> RaggedExpertBucket {
        let masks = [activePattern(width: width, partial: true), activePattern(width: width, partial: false)]
        let activeMask = MLXArray(masks[0] + masks[1], [2, width])
        var guExperts: [MLXArray] = []
        var dExperts: [MLXArray] = []
        for local in 0 ..< 2 {
            let maskRow = masks[local]
            let guRows = (0 ..< (2 * width)).map { row in
                let scale: Float = maskRow[row % width] ? 0.18 : inactiveGarbage
                return deterministicMatrix(rows: 1, cols: hiddenSize, scale: scale, seed: seed + local * 100 + row)
            }
            guExperts.append(concatenated(guRows, axis: 0))
            let downT = deterministicMatrix(rows: width, cols: hiddenSize, scale: 0.18, seed: seed + 500 + local * 100)
            let patched = MLX.where(MLXArray(maskRow, [width, 1]), downT, MLXArray(inactiveGarbage, dtype: .bfloat16))
            dExperts.append(patched.swappedAxes(-1, -2))
        }
        return RaggedExpertBucket(
            gateUpWeight: stacked(guExperts, axis: 0),
            downWeight: stacked(dExperts, axis: 0),
            activeMask: activeMask,
            downTranspose: true
        )
    }

    static func makeScenario(
        quantizedGroupSize: Int? = nil,
        withBias: Bool = true,
        oneShotMaxTokens: Int = BucketedRaggedPlan.oneShotMaxTokens
    ) -> W44RaggedScenario {
        let inactiveGarbage: Float = quantizedGroupSize == nil ? 4.5 : 0.35
        let buckets: [RaggedExpertBucket] = bucketWidths.enumerated().map { idx, width in
            let dense = makeDenseBucket(width: width, seed: 440 + idx * 1000, inactiveGarbage: inactiveGarbage)
            guard let groupSize = quantizedGroupSize else { return dense }
            return RaggedExpertBucket.quantizeFromDense(
                gateUpWeight: dense.gateUpWeight,
                downWeight: dense.downWeight,
                activeMask: dense.activeMask,
                bits: 4,
                groupSize: groupSize
            )
        }
        let bias = withBias ? deterministicMatrix(rows: 1, cols: hiddenSize, scale: 0.08, seed: 901).reshaped(hiddenSize) : nil
        let module = BucketedRaggedSwitchGLU(
            buckets: buckets,
            expertBucketIndex: MLXArray(expertBucketMap),
            expertRemap: MLXArray(expertLocalMap),
            hiddenSize: hiddenSize,
            bias: bias,
            oneShotMaxTokens: oneShotMaxTokens
        )
        return W44RaggedScenario(module: module, referenceExperts: extractReferenceExperts(from: module), bias: bias)
    }

    static func extractReferenceExperts(from module: BucketedRaggedSwitchGLU) -> [W44DenseExpert?] {
        let bucketDequant = module.buckets.map { $0.dequantizedWeights() }
        return (0 ..< numExperts).map { expertIdx in
            let (bIdx, localIdx) = (Int(expertBucketMap[expertIdx]), Int(expertLocalMap[expertIdx]))
            guard bIdx >= 0, localIdx >= 0 else { return nil }
            let width = module.buckets[bIdx].bucketWidth
            let (gateUpAll, downAll) = bucketDequant[bIdx]
            let gateUp = gateUpAll[localIdx]
            return W44DenseExpert(
                gate: gateUp[0 ..< width, 0...],
                up: gateUp[width ..< (2 * width), 0...],
                down: downAll[localIdx],
                activeMask: module.buckets[bIdx].activeMask[localIdx]
            )
        }
    }
}

private extension W44CaleFixture {
    static func referenceTokenRow(
        xRow: MLXArray,
        experts: [W44DenseExpert?],
        tokenExperts: ArraySlice<Int32>,
        tokenWeights: ArraySlice<Float>
    ) -> MLXArray {
        var acc = MLXArray.zeros([1, hiddenSize], dtype: .float32)
        for (expertID, weight) in zip(tokenExperts, tokenWeights) {
            let idx = Int(expertID)
            guard idx >= 0, idx < experts.count, let expert = experts[idx] else { continue }
            let gate = MLX.matmul(xRow, expert.gate.asType(.float32).T)
            let up = MLX.matmul(xRow, expert.up.asType(.float32).T)
            let active = expert.activeMask.asType(.bool).reshaped(1, expert.gate.dim(0))
            let hiddenAct = MLX.where(active, MLXNN.silu(gate) * up, MLXArray(Float(0)))
            let down = MLX.matmul(hiddenAct, expert.down.asType(.float32).T)
            acc = acc + down * MLXArray(weight)
        }
        return acc
    }

    static func denseMaskedReference(
        x: MLXArray,
        topkIndices: MLXArray,
        topkWeights: MLXArray,
        experts: [W44DenseExpert?],
        bias: MLXArray?
    ) -> MLXArray {
        let leading = Array(x.shape.dropLast())
        let hidden = x.dim(-1)
        let tokens = leading.reduce(1, *)
        guard tokens > 0 else { return MLXArray.zeros(leading + [hidden], dtype: x.dtype) }
        let topK = topkIndices.dim(-1)
        let xF32 = x.reshaped(tokens, hidden).asType(.float32)
        let idxFlat = topkIndices.reshaped(tokens, topK).asType(.int32)
        let wFlat = topkWeights.reshaped(tokens, topK).asType(.float32)
        eval(idxFlat, wFlat)
        let idxHost = idxFlat.asArray(Int32.self)
        let wHost = wFlat.asArray(Float.self)
        let rows: [MLXArray] = (0 ..< tokens).map { t in
            let range = (t * topK) ..< ((t + 1) * topK)
            return referenceTokenRow(
                xRow: xF32[t ..< (t + 1), 0...],
                experts: experts,
                tokenExperts: idxHost[range],
                tokenWeights: wHost[range]
            )
        }
        var out = concatenated(rows, axis: 0)
        if let bias { out = out + bias.asType(.float32) }
        return out.reshaped(leading + [hidden]).asType(x.dtype)
    }

    static func assertParity(actual: MLXArray, reference: MLXArray, tolerance: Float, label: String) throws {
        try #require(actual.shape == reference.shape, "\(label) shape mismatch")
        try #require(actual.dtype == reference.dtype, "\(label) dtype mismatch")
        let actF32 = actual.asType(.float32)
        let refF32 = reference.asType(.float32)
        eval(actF32, refF32)
        #expect(isFinite(actF32).all().item(Bool.self), "\(label) produced non-finite output")
        let maxDiff = abs(actF32 - refF32).max().item(Float.self)
        #expect(maxDiff < tolerance, "\(label) maxDiff=\(maxDiff) >= \(tolerance)")
    }
}

@Suite("CALE BucketedRaggedSwitchGLU BF16 and 4-bit affine parity (#1816, #228)", .serialized)
struct W44CaleBucketedRaggedSwitchGLUTests {
    @Test(
        "BF16 ragged buckets [8, 16, 32] with empty experts match dense masked reference across decode (T=1..32) and sorted prefill (T=40) (#1816, #228)",
        arguments: [1, 8, 32, 40]
    )
    func bf16RaggedBucketsDecodeAndPrefillParity(tokenCount: Int) throws {
        let expectedMode: BucketedRaggedDispatchMode = tokenCount <= 32 ? .oneShotDecode : .sortedPrefill
        #expect(BucketedRaggedPlan.dispatchMode(tokenCount: tokenCount) == expectedMode)
        for withBias in [false, true] {
            let scenario = W44CaleFixture.makeScenario(quantizedGroupSize: nil, withBias: withBias)
            let x = W44CaleFixture.makeInput(batch: 1, tokens: tokenCount, seed: 100 + tokenCount)
            let (indices, weights) = W44CaleFixture.makeRouting(batch: 1, tokens: tokenCount, topK: 3, seed: tokenCount)
            let actual = scenario.module(x, topkIndices: indices, topkWeights: weights)
            let reference = W44CaleFixture.denseMaskedReference(
                x: x, topkIndices: indices, topkWeights: weights, experts: scenario.referenceExperts, bias: scenario.bias
            )
            try W44CaleFixture.assertParity(
                actual: actual, reference: reference, tolerance: 4e-3, label: "bf16 T=\(tokenCount) bias=\(withBias)"
            )
            #expect(abs(actual.asType(.float32)).max().item(Float.self) > 1e-4)
        }
    }

    @Test(
        "4-bit affine quantized ragged buckets [8, 16, 32] match dequantized dense reference for decode (T=1) and sorted prefill (T=40) (#1816, #228)",
        arguments: [32, 64]
    )
    func quantized4BitAffineRaggedBucketsParity(groupSize: Int) throws {
        let scenario = W44CaleFixture.makeScenario(quantizedGroupSize: groupSize, withBias: true)
        #expect(scenario.module.buckets.allSatisfy { $0.isQuantized && $0.bits == 4 && $0.groupSize == groupSize })
        #expect(!scenario.module.buckets[0].downTranspose && !scenario.module.buckets[1].downTranspose)
        #expect(scenario.module.buckets[2].downTranspose == (32 % groupSize == 0))
        for tokenCount in [1, 40] {
            let x = W44CaleFixture.makeInput(batch: 1, tokens: tokenCount, seed: 300 + tokenCount + groupSize)
            let (indices, weights) = W44CaleFixture.makeRouting(batch: 1, tokens: tokenCount, topK: 3, seed: groupSize + tokenCount)
            let actual = scenario.module(x, topkIndices: indices, topkWeights: weights)
            let reference = W44CaleFixture.denseMaskedReference(
                x: x, topkIndices: indices, topkWeights: weights, experts: scenario.referenceExperts, bias: scenario.bias
            )
            try W44CaleFixture.assertParity(
                actual: actual, reference: reference, tolerance: 5e-2, label: "q4 gs=\(groupSize) T=\(tokenCount)"
            )
            #expect(abs(actual.asType(.float32)).max().item(Float.self) > 1e-4)
        }
    }

    @Test("One-shot decode path and sorted prefill path agree on identical T=40 inputs for both BF16 and 4-bit affine (#1816, #228)")
    func oneShotAndSortedPrefillAgreement() throws {
        for groupSize: Int? in [nil, 32] {
            let oneShot = W44CaleFixture.makeScenario(quantizedGroupSize: groupSize, withBias: true, oneShotMaxTokens: 64)
            let sorted = W44CaleFixture.makeScenario(quantizedGroupSize: groupSize, withBias: true, oneShotMaxTokens: 0)
            let x = W44CaleFixture.makeInput(batch: 1, tokens: 40, seed: 777)
            let (indices, weights) = W44CaleFixture.makeRouting(batch: 1, tokens: 40, topK: 3, seed: 77)
            let oneShotOut = oneShot.module(x, topkIndices: indices, topkWeights: weights)
            let sortedOut = sorted.module(x, topkIndices: indices, topkWeights: weights)
            try W44CaleFixture.assertParity(
                actual: sortedOut,
                reference: oneShotOut,
                tolerance: groupSize == nil ? 1e-3 : 5e-2,
                label: "oneShot vs sorted gs=\(String(describing: groupSize))"
            )
        }
    }
}

extension W44CaleBucketedRaggedSwitchGLUTests {
    @Test("Empty pruned experts (remap == -1), out-of-range expert indices, empty token batches, and empty buckets are skipped cleanly (#1816)")
    func emptyExpertsAndEdgeCasesSkippedCleanly() throws {
        for withBias in [false, true] {
            let scenario = W44CaleFixture.makeScenario(quantizedGroupSize: nil, withBias: withBias)
            for tokenCount in [1, 40] {
                let x = W44CaleFixture.makeInput(batch: 1, tokens: tokenCount, seed: 512 + tokenCount)
                let emptyCycle: [Int32] = [1, 4, 8, -1, 99]
                let prunedIDs = (0 ..< (tokenCount * 3)).map { emptyCycle[$0 % emptyCycle.count] }
                let indices = MLXArray(prunedIDs, [1, tokenCount, 3])
                let weights = MLXArray([Float](repeating: 1.0 / 3.0, count: tokenCount * 3), [1, tokenCount, 3]).asType(.bfloat16)
                let out = scenario.module(x, topkIndices: indices, topkWeights: weights)
                let expected = scenario.bias.map {
                    MLX.broadcast($0.reshaped(1, 1, W44CaleFixture.hiddenSize), to: [1, tokenCount, W44CaleFixture.hiddenSize])
                } ?? MLXArray.zeros([1, tokenCount, W44CaleFixture.hiddenSize], dtype: .bfloat16)
                try W44CaleFixture.assertParity(actual: out, reference: expected, tolerance: 1e-5, label: "all-pruned T=\(tokenCount) bias=\(withBias)")
            }
            let emptyOut = scenario.module(
                MLXArray.zeros([1, 0, W44CaleFixture.hiddenSize], dtype: .bfloat16),
                topkIndices: MLXArray.zeros([1, 0, 3], dtype: .int32),
                topkWeights: MLXArray.zeros([1, 0, 3], dtype: .bfloat16)
            )
            #expect(emptyOut.shape == [1, 0, W44CaleFixture.hiddenSize] && emptyOut.dtype == .bfloat16)
        }
        let noBucket = BucketedRaggedSwitchGLU(
            buckets: [],
            expertBucketIndex: MLXArray([Int32(-1), -1]),
            expertRemap: MLXArray([Int32(-1), -1]),
            hiddenSize: W44CaleFixture.hiddenSize
        )
        let x2D = W44CaleFixture.makeInput(batch: 1, tokens: 2, seed: 88).reshaped(2, W44CaleFixture.hiddenSize)
        let zeroOut = noBucket(
            x2D,
            topkIndices: MLXArray([Int32(0), 1, 0, 1], [2, 2]),
            topkWeights: MLXArray([Float(0.5), 0.5, 0.5, 0.5], [2, 2]).asType(.bfloat16)
        )
        try W44CaleFixture.assertParity(
            actual: zeroOut, reference: MLXArray.zeros([2, W44CaleFixture.hiddenSize], dtype: .bfloat16), tolerance: 1e-6, label: "empty-buckets"
        )
    }

    @Test("Active mask completely isolates pruned neurons in BF16 and mixed-precision BF16 + 4-bit buckets (#1816, #228)")
    func activeMaskIsolationAndMixedPrecisionBuckets() throws {
        let b0Clean = W44CaleFixture.makeDenseBucket(width: 8, seed: 440, inactiveGarbage: 0.0)
        let b0Perturbed = W44CaleFixture.makeDenseBucket(width: 8, seed: 440, inactiveGarbage: 35.0)
        let b1Dense = W44CaleFixture.makeDenseBucket(width: 16, seed: 1440, inactiveGarbage: 0.25)
        let b1Quant = RaggedExpertBucket.quantizeFromDense(
            gateUpWeight: b1Dense.gateUpWeight, downWeight: b1Dense.downWeight, activeMask: b1Dense.activeMask, bits: 4, groupSize: 32
        )
        let b2Dense = W44CaleFixture.makeDenseBucket(width: 32, seed: 2440, inactiveGarbage: 0.25)
        let b2Quant = RaggedExpertBucket.quantizeFromDense(
            gateUpWeight: b2Dense.gateUpWeight, downWeight: b2Dense.downWeight, activeMask: b2Dense.activeMask, bits: 4, groupSize: 32
        )
        let cleanMod = BucketedRaggedSwitchGLU(
            buckets: [b0Clean, b1Quant, b2Quant],
            expertBucketIndex: MLXArray(W44CaleFixture.expertBucketMap),
            expertRemap: MLXArray(W44CaleFixture.expertLocalMap),
            hiddenSize: W44CaleFixture.hiddenSize
        )
        let perturbedMod = BucketedRaggedSwitchGLU(
            buckets: [b0Perturbed, b1Quant, b2Quant],
            expertBucketIndex: MLXArray(W44CaleFixture.expertBucketMap),
            expertRemap: MLXArray(W44CaleFixture.expertLocalMap),
            hiddenSize: W44CaleFixture.hiddenSize
        )
        let x2D = W44CaleFixture.makeInput(batch: 1, tokens: 40, seed: 612).reshaped(40, W44CaleFixture.hiddenSize)
        let (idx3D, w3D) = W44CaleFixture.makeRouting(batch: 1, tokens: 40, topK: 3, seed: 61)
        let (idx2D, w2D) = (idx3D.reshaped(40, 3), w3D.reshaped(40, 3))
        let cleanOut = cleanMod(x2D, topkIndices: idx2D, topkWeights: w2D)
        let perturbedOut = perturbedMod(x2D, topkIndices: idx2D, topkWeights: w2D)
        try W44CaleFixture.assertParity(actual: perturbedOut, reference: cleanOut, tolerance: 1e-6, label: "inactive-neuron-isolation")
        let ref = W44CaleFixture.denseMaskedReference(
            x: x2D, topkIndices: idx2D, topkWeights: w2D, experts: W44CaleFixture.extractReferenceExperts(from: cleanMod), bias: nil
        )
        try W44CaleFixture.assertParity(actual: cleanOut, reference: ref, tolerance: 5e-2, label: "mixed-precision")
    }

    @Test("NativeKernelStatusRegistry records executed-only Int32 offsets and skips no-op dispatches (#1816, M1)")
    func recordsNativeKernelStatusTelemetryAndParameters() throws {
        let scenario = W44CaleFixture.makeScenario(quantizedGroupSize: 32, withBias: true)
        let params = Dictionary(scenario.module.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        for key in [
            "buckets.0.gate_up_weight", "buckets.0.gate_up_scales", "buckets.0.gate_up_biases",
            "buckets.0.down_weight", "buckets.0.down_scales", "buckets.0.down_biases",
            "buckets.0.active_mask", "expert_bucket_index", "expert_remap", "bias",
        ] {
            #expect(params[key] != nil, "missing parameter \(key)")
        }
        let registry = NativeKernelStatusRegistry()
        BucketedRaggedSwitchGLU.withTelemetryRegistry(registry) {
            for tokenCount in [1, 40] {
                let x = W44CaleFixture.makeInput(batch: 1, tokens: tokenCount, seed: 910 + tokenCount)
                let (indices, weights) = W44CaleFixture.makeRouting(batch: 1, tokens: tokenCount, topK: 2, seed: 91 + tokenCount)
                eval(scenario.module(x, topkIndices: indices, topkWeights: weights))
            }
        }
        let snapshot = registry.snapshot()
        let entry = try #require(snapshot.kernels.first { $0.name == BucketedRaggedPlan.telemetryKernelName })
        #expect(entry.category == BucketedRaggedPlan.telemetryCategory && !entry.uses64BitOffsets)
        if Device.defaultDevice() == .gpu {
            #expect(entry.hitCount == 2 && entry.fallbackCount == 0 && !snapshot.silentFallbackDetected)
        } else {
            #expect(entry.fallbackCount == 2)
        }
        let noopRegistry = NativeKernelStatusRegistry()
        BucketedRaggedSwitchGLU.withTelemetryRegistry(noopRegistry) {
            let x = W44CaleFixture.makeInput(batch: 1, tokens: 2, seed: 101)
            eval(scenario.module(x, topkIndices: MLXArray.zeros([1, 2, 0], dtype: .int32), topkWeights: MLXArray.zeros([1, 2, 0], dtype: .bfloat16)))
            let pruned = MLXArray([Int32(-1), -1, 99, 99], [1, 2, 2])
            let w = MLXArray([Float](repeating: 0.5, count: 4), [1, 2, 2]).asType(.bfloat16)
            eval(scenario.module(x, topkIndices: pruned, topkWeights: w))
            let emptyMod = BucketedRaggedSwitchGLU(buckets: [], expertBucketIndex: MLXArray([Int32(-1)]), expertRemap: MLXArray([Int32(-1)]), hiddenSize: W44CaleFixture.hiddenSize)
            eval(emptyMod(x, topkIndices: MLXArray([Int32(0), 0], [1, 2, 1]), topkWeights: MLXArray([Float(1), 1], [1, 2, 1]).asType(.bfloat16)))
        }
        #expect(noopRegistry.snapshot().kernels.isEmpty)
        let cpuRegistry = NativeKernelStatusRegistry()
        BucketedRaggedSwitchGLU.withTelemetryRegistry(cpuRegistry) {
            Device.withDefaultDevice(.cpu) {
                let x = W44CaleFixture.makeInput(batch: 1, tokens: 1, seed: 999)
                let (indices, weights) = W44CaleFixture.makeRouting(batch: 1, tokens: 1, topK: 2, seed: 99)
                eval(scenario.module(x, topkIndices: indices, topkWeights: weights))
            }
        }
        let cpuEntry = try #require(cpuRegistry.snapshot().kernels.first { $0.name == BucketedRaggedPlan.telemetryKernelName })
        #expect(cpuEntry.fallbackCount == 1 && cpuEntry.lastError == "cpu_device")
    }
}

extension W44CaleBucketedRaggedSwitchGLUTests {
    @Test("expertOffsets rejects negative and Int32-overflow counts without trapping (C2) and validates integer routing dtypes (H2)")
    func checkedOffsetsAndWideIntegerRoutingValidation() throws {
        #expect(try BucketedRaggedPlan.expertOffsets(bucketExpertCounts: [2, 0, 5]) == [0, 2, 2, 7])
        #expect(throws: BucketedRaggedError.negativeExpertCount(bucket: 1, count: -1)) {
            _ = try BucketedRaggedPlan.expertOffsets(bucketExpertCounts: [2, -1])
        }
        #expect(throws: BucketedRaggedError.expertOffsetOverflow(bucket: 0, count: Int.max)) {
            _ = try BucketedRaggedPlan.expertOffsets(bucketExpertCounts: [Int.max])
        }
        #expect(throws: BucketedRaggedError.expertOffsetOverflow(bucket: 1, count: 1)) {
            _ = try BucketedRaggedPlan.expertOffsets(bucketExpertCounts: [Int(Int32.max), 1])
        }
        #expect(throws: BucketedRaggedError.self) {
            try BucketedRaggedPlan.validateIntegerDType(.float32, label: "topkIndices")
        }
        try BucketedRaggedPlan.validateIntegerDType(.int64, label: "topkIndices")

        let wrap64 = Int64(4_294_967_296)
        let scenario = W44CaleFixture.makeScenario(quantizedGroupSize: nil, withBias: false)
        for tokenCount in [1, 40] {
            let x = W44CaleFixture.makeInput(batch: 1, tokens: tokenCount, seed: 800 + tokenCount)
            let wrappedTopK = MLXArray([Int64](repeating: wrap64, count: tokenCount * 2), [1, tokenCount, 2])
            let w = MLXArray([Float](repeating: 0.5, count: tokenCount * 2), [1, tokenCount, 2]).asType(.bfloat16)
            let out = scenario.module(x, topkIndices: wrappedTopK, topkWeights: w)
            try W44CaleFixture.assertParity(
                actual: out,
                reference: MLXArray.zeros([1, tokenCount, W44CaleFixture.hiddenSize], dtype: .bfloat16),
                tolerance: 1e-6,
                label: "int64-wrap-topk T=\(tokenCount)"
            )
        }
        let badMapMod = BucketedRaggedSwitchGLU(
            buckets: scenario.module.buckets,
            expertBucketIndex: MLXArray([wrap64, 0, wrap64, 0]),
            expertRemap: MLXArray([0, wrap64, wrap64, 0]),
            hiddenSize: W44CaleFixture.hiddenSize
        )
        let x1 = W44CaleFixture.makeInput(batch: 1, tokens: 1, seed: 811)
        let badMapOut = badMapMod(
            x1,
            topkIndices: MLXArray([Int32(0), 1, 2], [1, 1, 3]),
            topkWeights: MLXArray([Float(0.4), 0.3, 0.3], [1, 1, 3]).asType(.bfloat16)
        )
        try W44CaleFixture.assertParity(
            actual: badMapOut,
            reference: MLXArray.zeros([1, 1, W44CaleFixture.hiddenSize], dtype: .bfloat16),
            tolerance: 1e-6,
            label: "int64-wrap-maps"
        )
    }

    @Test("TinyModel.make(.qwen4Moe) stock SwitchGLU matches BucketedRaggedSwitchGLU for BF16 and 4-bit affine with exact routing IDs (#228, H3)")
    func tinyModelQwen4MoeStockParity() throws {
        let model = try TinyModel.make(.qwen4Moe)
        let moeBlock = try #require(
            model.namedModules().compactMap { $0.1 as? Qwen4ExpSparseMoeBlock }.first
        )
        let kids = moeBlock.switchMLP.children()
        guard case .value(let gateProj as SwitchLinear) = kids["gate_proj"],
              case .value(let upProj as SwitchLinear) = kids["up_proj"],
              case .value(let downProj as SwitchLinear) = kids["down_proj"] else {
            Issue.record("Expected dense SwitchLinear projections on TinyModel(.qwen4Moe)")
            return
        }
        let numExperts = gateProj.weight.dim(0)
        let width = gateProj.weight.dim(1)
        let hidden = gateProj.weight.dim(2)
        let gateUpBF16 = concatenated([gateProj.weight, upProj.weight], axis: 1).asType(.bfloat16)
        let downBF16 = downProj.weight.asType(.bfloat16)
        let half = numExperts / 2
        let mask0 = MLXArray.ones([half, width], dtype: .bool)
        let mask1 = MLXArray.ones([numExperts - half, width], dtype: .bool)
        let bucketIdx = MLXArray((0 ..< numExperts).map { Int32($0 < half ? 0 : 1) })
        let localRemap = MLXArray((0 ..< numExperts).map { Int32($0 < half ? $0 : $0 - half) })

        let x = MLXRandom.normal([1, 6, hidden], key: MLXRandom.key(44228)).asType(.bfloat16) * 0.2
        let routeA = LatentMoEReduction.routeSoftmax(logits: moeBlock.gate(x), topK: moeBlock.topK, normTopkProb: moeBlock.normTopkProb)
        let routeB = LatentMoEReduction.routeSoftmax(logits: moeBlock.gate(x), topK: moeBlock.topK, normTopkProb: moeBlock.normTopkProb)
        eval(routeA.indices, routeA.weights, routeB.indices, routeB.weights)
        #expect(routeA.indices.asArray(Int32.self) == routeB.indices.asArray(Int32.self))

        let stockOut = (moeBlock.switchMLP(x, routeA.indices).asType(.float32) * routeA.weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(.bfloat16)
        let bf16Ragged = BucketedRaggedSwitchGLU(
            buckets: [
                RaggedExpertBucket(gateUpWeight: gateUpBF16[0 ..< half], downWeight: downBF16[0 ..< half], activeMask: mask0, downTranspose: true),
                RaggedExpertBucket(gateUpWeight: gateUpBF16[half ..< numExperts], downWeight: downBF16[half ..< numExperts], activeMask: mask1, downTranspose: true),
            ],
            expertBucketIndex: bucketIdx, expertRemap: localRemap, hiddenSize: hidden
        )
        try W44CaleFixture.assertParity(
            actual: bf16Ragged(x, topkIndices: routeA.indices, topkWeights: routeA.weights),
            reference: stockOut,
            tolerance: 1e-2,
            label: "tinyModel-qwen4Moe-bf16"
        )

        let q4Ragged = BucketedRaggedSwitchGLU(
            buckets: [
                RaggedExpertBucket.quantizeFromDense(gateUpWeight: gateUpBF16[0 ..< half], downWeight: downBF16[0 ..< half], activeMask: mask0, bits: 4, groupSize: 32),
                RaggedExpertBucket.quantizeFromDense(gateUpWeight: gateUpBF16[half ..< numExperts], downWeight: downBF16[half ..< numExperts], activeMask: mask1, bits: 4, groupSize: 32),
            ],
            expertBucketIndex: bucketIdx, expertRemap: localRemap, hiddenSize: hidden
        )
        try W44CaleFixture.assertParity(
            actual: q4Ragged(x, topkIndices: routeA.indices, topkWeights: routeA.weights),
            reference: stockOut,
            tolerance: 0.15,
            label: "tinyModel-qwen4Moe-q4"
        )
    }
}
