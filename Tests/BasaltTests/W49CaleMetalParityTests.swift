import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum W49CaleMetalTestFixture {
    static let hiddenSize = 64
    static let bucketWidths = [16, 32, 64]
    static let numExperts = 9
    static let expertBucketMap: [Int32] = [0, -1, 0, 1, -1, 1, 2, 2, -1]
    static let expertLocalMap: [Int32] = [0, -1, 1, 0, -1, 1, 0, 1, -1]

    static func deterministicMatrix(
        rows: Int, cols: Int, scale: Float, seed: Int, dtype: DType
    ) -> MLXArray {
        let values: [Float] = (0 ..< (rows * cols)).map { idx in
            let mixed = ((idx &* 31 &+ seed &* 97 &+ (idx / 7) &* 13) % 41) - 20
            return (Float(mixed) / 20.0) * scale
        }
        return MLXArray(values, [rows, cols]).asType(dtype)
    }

    static func makeInput(
        batch: Int, tokens: Int, hidden: Int = hiddenSize, seed: Int, dtype: DType
    ) -> MLXArray {
        deterministicMatrix(rows: batch * tokens, cols: hidden, scale: 0.45, seed: seed, dtype: dtype)
            .reshaped(batch, tokens, hidden)
    }

    static func makeRouting(
        batch: Int, tokens: Int, topK: Int, seed: Int, dtype: DType
    ) -> (indices: MLXArray, weights: MLXArray) {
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
        return (
            MLXArray(idxVals, [batch, tokens, topK]),
            MLXArray(wVals, [batch, tokens, topK]).asType(dtype)
        )
    }

    static func activePattern(width: Int, partial: Bool) -> [Bool] {
        guard partial else { return [Bool](repeating: true, count: width) }
        return (0 ..< width).map { !($0 % 3 == 1 || $0 == width - 1) }
    }

    static func makeDenseBucket(
        width: Int,
        hidden: Int = hiddenSize,
        seed: Int,
        dtype: DType,
        inactiveGarbage: Float = 35.0,
        downTranspose: Bool = true
    ) -> RaggedExpertBucket {
        let masks = [activePattern(width: width, partial: true), activePattern(width: width, partial: false)]
        let activeMask = MLXArray(masks[0] + masks[1], [2, width])
        var guExperts: [MLXArray] = []
        var dnExperts: [MLXArray] = []
        for local in 0 ..< 2 {
            let maskRow = masks[local]
            let guRows = (0 ..< (2 * width)).map { row in
                let scale: Float = maskRow[row % width] ? 0.16 : inactiveGarbage
                return deterministicMatrix(
                    rows: 1, cols: hidden, scale: scale, seed: seed + local * 100 + row, dtype: dtype
                )
            }
            guExperts.append(concatenated(guRows, axis: 0))
            let downWH = deterministicMatrix(
                rows: width, cols: hidden, scale: 0.16, seed: seed + 500 + local * 100, dtype: dtype
            )
            let patched = MLX.where(
                MLXArray(maskRow, [width, 1]), downWH, MLXArray(inactiveGarbage, dtype: dtype)
            )
            dnExperts.append(downTranspose ? patched.swappedAxes(-1, -2) : patched)
        }
        return RaggedExpertBucket(
            gateUpWeight: stacked(guExperts, axis: 0),
            downWeight: stacked(dnExperts, axis: 0),
            activeMask: activeMask,
            downTranspose: downTranspose
        )
    }

    static func makeModule(
        dtype: DType,
        withBias: Bool = true,
        downTranspose: Bool = true,
        oneShotMaxTokens: Int = BucketedRaggedPlan.oneShotMaxTokens
    ) -> BucketedRaggedSwitchGLU {
        let buckets = bucketWidths.enumerated().map { idx, width in
            makeDenseBucket(
                width: width, seed: 490 + idx * 1000, dtype: dtype,
                inactiveGarbage: 35.0, downTranspose: downTranspose
            )
        }
        let bias = withBias
            ? deterministicMatrix(rows: 1, cols: hiddenSize, scale: 0.08, seed: 949, dtype: dtype).reshaped(hiddenSize)
            : nil
        let module = BucketedRaggedSwitchGLU(
            buckets: buckets,
            expertBucketIndex: MLXArray(expertBucketMap),
            expertRemap: MLXArray(expertLocalMap),
            hiddenSize: hiddenSize,
            bias: bias,
            oneShotMaxTokens: oneShotMaxTokens
        )
        module.train(false)
        return module
    }

    static func assertParity(
        actual: MLXArray, reference: MLXArray, tolerance: Float, label: String
    ) throws {
        try #require(actual.shape == reference.shape, "\(label) shape mismatch")
        try #require(actual.dtype == reference.dtype, "\(label) dtype mismatch")
        let actF32 = actual.asType(.float32)
        let refF32 = reference.asType(.float32)
        eval(actF32, refF32)
        #expect(isFinite(actF32).all().item(Bool.self), "\(label) produced non-finite output")
        let maxDiff = abs(actF32 - refF32).max().item(Float.self)
        #expect(maxDiff < tolerance, "\(label) maxDiff=\(maxDiff) >= \(tolerance)")
    }

    static func assertNativeTelemetry(
        registry: NativeKernelStatusRegistry,
        status: CaleBucketedRaggedKernelStatus,
        minHits: UInt64
    ) throws {
        let snapshot = registry.snapshot()
        let entry = try #require(
            snapshot.kernels.first { $0.name == BucketedRaggedPlan.telemetryKernelName }
        )
        #expect(entry.category == BucketedRaggedPlan.telemetryCategory)
        if Device.defaultDevice() == .gpu {
            #expect(snapshot.customKernelHits >= minHits)
            #expect(snapshot.customKernelFallbacks == 0)
            #expect(!snapshot.silentFallbackDetected && snapshot.allCriticalKernelsNative)
            #expect(entry.hitCount >= minHits && entry.fallbackCount == 0 && entry.uses64BitOffsets)
            #expect(status.oneShotDecodeHits >= Int(minHits) && status.fallbackHits == 0)
            let encoded = try JSONEncoder().encode(snapshot)
            let rawObject = try JSONSerialization.jsonObject(with: encoded)
            let decoded = try #require(rawObject as? [String: Any])
            let jsonHits = try #require((decoded["custom_kernel_hits"] as? NSNumber)?.uint64Value)
            let jsonFallbacks = try #require((decoded["custom_kernel_fallbacks"] as? NSNumber)?.uint64Value)
            #expect(jsonHits >= minHits && jsonFallbacks == 0)
        } else {
            #expect(entry.fallbackCount >= 1)
        }
    }

    static func assertFallback(
        module: BucketedRaggedSwitchGLU,
        x: MLXArray,
        indices: MLXArray,
        weights: MLXArray,
        expectedReason: String,
        body: () -> MLXArray
    ) throws {
        let reference = BucketedRaggedSwitchGLU.withTelemetryRegistry(NativeKernelStatusRegistry()) {
            module(x, topkIndices: indices, topkWeights: weights)
        }
        let registry = NativeKernelStatusRegistry()
        let (actual, status) = CaleBucketedRaggedKernelTelemetry.withScope(registry: registry) { body() }
        try assertParity(actual: actual, reference: reference, tolerance: 1e-4, label: "fallback-\(expectedReason)")
        #expect(status.oneShotDecodeHits == 0 && status.fallbackHits == 1)
        let entry = try #require(registry.snapshot().kernels.first { $0.name == BucketedRaggedPlan.telemetryKernelName })
        #expect(entry.hitCount == 0 && entry.fallbackCount == 1 && entry.lastError == expectedReason)
    }
}

@Suite("W49 CALE BucketedRaggedSwitchGLU opt-in fused 64-bit Metal kernel parity (#1816, #228)", .serialized)
struct W49CaleMetalParityTests {
    @Test(
        "Fused 64-bit oneShotDecode matches stock BucketedRaggedSwitchGLU across M=1,4,16,32, widths [16,32,64], FP32/BF16/FP16, and downTranspose layouts (#1816, #228)",
        arguments: [1, 4, 16, 32]
    )
    func multiBucketDecodeParityAcrossMAndDTypes(tokenCount: Int) throws {
        let dtypeCases: [(DType, Float)] = [(.float32, 1e-4), (.bfloat16, 2e-2), (.float16, 2e-2)]
        for (dtype, tolerance) in dtypeCases {
            for downTranspose in [true, false] {
                let module = W49CaleMetalTestFixture.makeModule(
                    dtype: dtype, withBias: downTranspose, downTranspose: downTranspose
                )
                let x = W49CaleMetalTestFixture.makeInput(batch: 1, tokens: tokenCount, seed: 100 + tokenCount, dtype: dtype)
                let (indices, weights) = W49CaleMetalTestFixture.makeRouting(
                    batch: 1, tokens: tokenCount, topK: 3, seed: tokenCount + 7, dtype: dtype
                )
                let reference = BucketedRaggedSwitchGLU.withTelemetryRegistry(NativeKernelStatusRegistry()) {
                    module(x, topkIndices: indices, topkWeights: weights)
                }
                let registry = NativeKernelStatusRegistry()
                let (actual, status) = CaleBucketedRaggedKernelTelemetry.withScope(registry: registry) {
                    module.callAsFunctionFusedOneShot(x, topkIndices: indices, topkWeights: weights)
                }
                try W49CaleMetalTestFixture.assertParity(
                    actual: actual, reference: reference, tolerance: tolerance,
                    label: "M=\(tokenCount) dtype=\(dtype) downT=\(downTranspose)"
                )
                #expect(abs(actual.asType(.float32)).max().item(Float.self) > 1e-4)
                try W49CaleMetalTestFixture.assertNativeTelemetry(
                    registry: registry, status: status, minHits: UInt64(W49CaleMetalTestFixture.bucketWidths.count)
                )
            }
        }
    }

    @Test("Direct oneShotDecodeBucket matches reference across FP32/BF16/FP16, <8-element DJ-12 buffers, odd shapes, and multi-tile W/H (#1816, DJ-12)")
    func singleBucketOddShapesAndSmallBuffersParity() throws {
        let shapeCases: [(m: Int, topK: Int, numExp: Int, eBucket: Int, w: Int, h: Int)] = [
            (1, 1, 3, 1, 3, 5),
            (3, 2, 5, 2, 17, 17),
            (7, 3, 9, 2, 131, 129),
        ]
        let dtypeCases: [(DType, Float)] = [(.float32, 1e-4), (.bfloat16, 2e-2), (.float16, 2e-2)]
        for (dtype, tol) in dtypeCases {
            for s in shapeCases {
                let downT = s.w != 17
                let bucket = W49CaleMetalTestFixture.makeDenseBucket(
                    width: s.w, hidden: s.h, seed: 211 + s.w, dtype: dtype, downTranspose: downT
                )
                let gu = s.eBucket == 1 ? bucket.gateUpWeight[0 ..< 1] : bucket.gateUpWeight
                let dn = s.eBucket == 1 ? bucket.downWeight[0 ..< 1] : bucket.downWeight
                let act = s.eBucket == 1 ? bucket.activeMask[0 ..< 1] : bucket.activeMask
                let remap = MLXArray((0 ..< s.numExp).map { $0 % 2 == 0 ? Int32(($0 / 2) % s.eBucket) : -1 })
                let ids = MLXArray((0 ..< (s.m * s.topK)).map { Int32($0 % s.numExp) }, [s.m, s.topK])
                let rws = MLXArray((0 ..< (s.m * s.topK)).map { Float(($0 % 5) + 1) / 5.0 }, [s.m, s.topK]).asType(dtype)
                let x = W49CaleMetalTestFixture.deterministicMatrix(rows: s.m, cols: s.h, scale: 0.35, seed: 303 + s.h, dtype: dtype)
                let weights = CaleRaggedBucketWeights(guWeight: gu, dnWeight: dn, remap: remap, active: act, downTranspose: downT)
                let routing = CaleRaggedRouting(expertIds: ids, routingWeights: rws)
                let ref = CaleBucketedRaggedMetalKernel.referenceOneShotDecodeBucket(
                    x: x, bucket: weights, routing: routing, outputDType: dtype
                )
                let registry = NativeKernelStatusRegistry()
                let (actual, status) = CaleBucketedRaggedKernelTelemetry.withScope(registry: registry) {
                    CaleBucketedRaggedMetalKernel.oneShotDecodeBucket(x: x, bucket: weights, routing: routing, outputDType: dtype)
                }
                try W49CaleMetalTestFixture.assertParity(
                    actual: actual, reference: ref, tolerance: tol, label: "single \(dtype) m=\(s.m) w=\(s.w) h=\(s.h)"
                )
                try W49CaleMetalTestFixture.assertNativeTelemetry(registry: registry, status: status, minHits: 1)
            }
        }
    }

    @Test("Non-contiguous sliced activations match stock BucketedRaggedSwitchGLU via ensureRowContiguous (#1816, R9)")
    func nonContiguousSliceParity() throws {
        let wideX = W49CaleMetalTestFixture.deterministicMatrix(rows: 8, cols: 80, scale: 0.4, seed: 515, dtype: .float32)
        let slicedX = wideX[1 ..< 5, 8 ..< 72]
        let module = W49CaleMetalTestFixture.makeModule(dtype: .float32, withBias: true)
        let (ids, rws) = W49CaleMetalTestFixture.makeRouting(batch: 1, tokens: 4, topK: 2, seed: 51, dtype: .float32)
        let slicedRef = BucketedRaggedSwitchGLU.withTelemetryRegistry(NativeKernelStatusRegistry()) {
            module(slicedX, topkIndices: ids.reshaped(4, 2), topkWeights: rws.reshaped(4, 2))
        }
        let registry = NativeKernelStatusRegistry()
        let (slicedAct, status) = CaleBucketedRaggedKernelTelemetry.withScope(registry: registry) {
            CaleBucketedRaggedMetalKernel.oneShotDecode(
                module: module, x: slicedX, topkIndices: ids.reshaped(4, 2), topkWeights: rws.reshaped(4, 2)
            )
        }
        try W49CaleMetalTestFixture.assertParity(actual: slicedAct, reference: slicedRef, tolerance: 1e-4, label: "non-contiguous-slice")
        try W49CaleMetalTestFixture.assertNativeTelemetry(registry: registry, status: status, minHits: 3)
    }
}

extension W49CaleMetalParityTests {
    @Test("Out-of-range sentinel indices, pruned experts (remap < 0), and Int64 wraparound contribute exact zero (#1816, DJ-1)")
    func sentinelIndicesAndInt64WrapMaskedToZero() throws {
        for withBias in [false, true] {
            let module = W49CaleMetalTestFixture.makeModule(dtype: .float32, withBias: withBias)
            let x = W49CaleMetalTestFixture.makeInput(batch: 1, tokens: 4, seed: 601, dtype: .float32)
            let sentinelCycle: [Int32] = [-1, -999, 1, 4, 8, 9, 9999]
            let ids = MLXArray((0 ..< 12).map { sentinelCycle[$0 % sentinelCycle.count] }, [1, 4, 3])
            let rw = MLXArray([Float](repeating: Float.nan, count: 12), [1, 4, 3])
            let registry = NativeKernelStatusRegistry()
            let (actual, status) = CaleBucketedRaggedKernelTelemetry.withScope(registry: registry) {
                CaleBucketedRaggedMetalKernel.oneShotDecode(module: module, x: x, topkIndices: ids, topkWeights: rw)
            }
            let expected = module.bias.map {
                MLX.broadcast($0.reshaped(1, 1, W49CaleMetalTestFixture.hiddenSize), to: [1, 4, W49CaleMetalTestFixture.hiddenSize])
            } ?? MLXArray.zeros([1, 4, W49CaleMetalTestFixture.hiddenSize], dtype: .float32)
            try W49CaleMetalTestFixture.assertParity(actual: actual, reference: expected, tolerance: 1e-6, label: "sentinels bias=\(withBias)")
            try W49CaleMetalTestFixture.assertNativeTelemetry(registry: registry, status: status, minHits: 3)
        }
        let noBiasMod = W49CaleMetalTestFixture.makeModule(dtype: .float32, withBias: false)
        let xWrap = W49CaleMetalTestFixture.makeInput(batch: 1, tokens: 2, seed: 612, dtype: .float32)
        let wrap64 = MLXArray([Int64](repeating: 4_294_967_296, count: 4), [1, 2, 2])
        let rwWrap = MLXArray([Float](repeating: 0.5, count: 4), [1, 2, 2])
        let wrapOut = CaleBucketedRaggedMetalKernel.oneShotDecode(
            module: noBiasMod, x: xWrap, topkIndices: wrap64, topkWeights: rwWrap
        )
        try W49CaleMetalTestFixture.assertParity(
            actual: wrapOut, reference: MLXArray.zeros([1, 2, W49CaleMetalTestFixture.hiddenSize], dtype: .float32),
            tolerance: 1e-6, label: "int64-wrap"
        )
    }

    @Test("Inactive mask isolates NaN/Inf weights to exact zero and FP16 extreme inputs stay finite (#1816, DJ-1, DJ-5)")
    func inactiveNaNIsolationAndFP16Extremes() throws {
        let nanGU = MLXArray([Float](repeating: Float.nan, count: 1 * 32 * 16), [1, 32, 16])
        let infDN = MLXArray([Float](repeating: Float.infinity, count: 1 * 16 * 16), [1, 16, 16])
        let allInactive = MLXArray([Bool](repeating: false, count: 16), [1, 16])
        let inactiveWeights = CaleRaggedBucketWeights(
            guWeight: nanGU, dnWeight: infDN, remap: MLXArray([Int32(0)]), active: allInactive, downTranspose: true
        )
        let inactiveOut = CaleBucketedRaggedMetalKernel.oneShotDecodeBucket(
            x: W49CaleMetalTestFixture.deterministicMatrix(rows: 2, cols: 16, scale: 0.5, seed: 622, dtype: .float32),
            bucket: inactiveWeights,
            routing: CaleRaggedRouting(
                expertIds: MLXArray([Int32(0), 0], [2, 1]),
                routingWeights: MLXArray([Float(1.0), 1.0], [2, 1])
            )
        )
        try W49CaleMetalTestFixture.assertParity(
            actual: inactiveOut, reference: MLXArray.zeros([2, 16], dtype: .float32),
            tolerance: 1e-6, label: "inactive-nan-inf-isolation"
        )
        let fp16Mod = W49CaleMetalTestFixture.makeModule(dtype: .float16, withBias: false)
        let extremeX = MLXArray([Float](repeating: 256.0, count: 64), [1, 1, 64]).asType(.float16)
        let fp16Out = CaleBucketedRaggedMetalKernel.oneShotDecode(
            module: fp16Mod, x: extremeX,
            topkIndices: MLXArray([Int32(0), 3], [1, 1, 2]),
            topkWeights: MLXArray([Float(200.0), 200.0], [1, 1, 2]).asType(.float16)
        )
        eval(fp16Out)
        let fp16Values = fp16Out.asType(.float32).asArray(Float.self)
        #expect(fp16Values.allSatisfy { $0.isFinite })
    }

    @Test("TinyModel.make(.qwen4Moe) fused 64-bit oneShotDecode matches stock SwitchGLU and BucketedRaggedSwitchGLU with exact routing IDs (#228, #1816)")
    func tinyModelQwen4MoeFusedParity() throws {
        let model = try TinyModel.make(.qwen4Moe)
        model.train(false)
        let moeBlock = try #require(model.namedModules().compactMap { $0.1 as? Qwen4ExpSparseMoeBlock }.first)
        let params = Dictionary(moeBlock.switchMLP.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let gateW = try #require(params["gate_proj.weight"])
        let upW = try #require(params["up_proj.weight"])
        let downW = try #require(params["down_proj.weight"])
        let (numExperts, width, hidden) = (gateW.dim(0), gateW.dim(1), gateW.dim(2))
        let half = numExperts / 2
        let bucketIdx = MLXArray((0 ..< numExperts).map { Int32($0 < half ? 0 : 1) })
        let localRemap = MLXArray((0 ..< numExperts).map { Int32($0 < half ? $0 : $0 - half) })
        let (mask0, mask1) = (MLXArray.ones([half, width], dtype: .bool), MLXArray.ones([numExperts - half, width], dtype: .bool))

        let dtypeCases: [(DType, Float)] = [(.float32, 1e-4), (.bfloat16, 2e-2)]
        for (dtype, tol) in dtypeCases {
            let x = (MLXRandom.normal([1, 4, hidden], key: MLXRandom.key(49228)) * Float(0.2)).asType(dtype)
            let routeA = LatentMoEReduction.routeSoftmax(logits: moeBlock.gate(x), topK: moeBlock.topK, normTopkProb: moeBlock.normTopkProb)
            let routeB = LatentMoEReduction.routeSoftmax(logits: moeBlock.gate(x), topK: moeBlock.topK, normTopkProb: moeBlock.normTopkProb)
            eval(routeA.indices, routeA.weights, routeB.indices, routeB.weights)
            #expect(routeA.indices.asArray(Int32.self) == routeB.indices.asArray(Int32.self))
            let (gu, dn) = (concatenated([gateW, upW], axis: 1).asType(dtype), downW.asType(dtype))
            let ragged = BucketedRaggedSwitchGLU(
                buckets: [
                    RaggedExpertBucket(gateUpWeight: gu[0 ..< half], downWeight: dn[0 ..< half], activeMask: mask0, downTranspose: true),
                    RaggedExpertBucket(gateUpWeight: gu[half ..< numExperts], downWeight: dn[half ..< numExperts], activeMask: mask1, downTranspose: true),
                ],
                expertBucketIndex: bucketIdx, expertRemap: localRemap, hiddenSize: hidden
            )
            ragged.train(false)
            let stockRagged = BucketedRaggedSwitchGLU.withTelemetryRegistry(NativeKernelStatusRegistry()) {
                ragged(x, topkIndices: routeA.indices, topkWeights: routeA.weights)
            }
            let stockSwitch = (
                moeBlock.switchMLP(x, routeA.indices).asType(.float32) * routeA.weights.expandedDimensions(axis: -1)
            ).sum(axis: -2).asType(dtype)
            let registry = NativeKernelStatusRegistry()
            let (fused, status) = CaleBucketedRaggedKernelTelemetry.withScope(registry: registry) {
                ragged.callAsFunctionFusedOneShot(x, topkIndices: routeA.indices, topkWeights: routeA.weights)
            }
            try W49CaleMetalTestFixture.assertParity(actual: fused, reference: stockRagged, tolerance: tol, label: "qwen4Moe-ragged-\(dtype)")
            try W49CaleMetalTestFixture.assertParity(
                actual: fused, reference: stockSwitch, tolerance: dtype == .float32 ? 1e-3 : 2e-2, label: "qwen4Moe-switch-\(dtype)"
            )
            try W49CaleMetalTestFixture.assertNativeTelemetry(registry: registry, status: status, minHits: 2)
        }
    }
}

extension W49CaleMetalParityTests {
    @Test("Opt-in fallbacks (M > 32, CPU device, useMetal=false, training mode, quantized buckets) preserve stock parity and clean telemetry (#1816, DJ-3)")
    func optInFallbackPathsPreserveParityAndTelemetry() throws {
        let module = W49CaleMetalTestFixture.makeModule(dtype: .float32, withBias: true)
        let x40 = W49CaleMetalTestFixture.makeInput(batch: 1, tokens: 40, seed: 701, dtype: .float32)
        let (idx40, w40) = W49CaleMetalTestFixture.makeRouting(batch: 1, tokens: 40, topK: 2, seed: 71, dtype: .float32)
        #expect(!CaleBucketedRaggedMetalKernel.supportsOneShotDecode(module: module, x: x40, topkIndices: idx40, topkWeights: w40))
        try W49CaleMetalTestFixture.assertFallback(
            module: module, x: x40, indices: idx40, weights: w40, expectedReason: "token_count_exceeds_one_shot_max"
        ) { CaleBucketedRaggedMetalKernel.oneShotDecode(module: module, x: x40, topkIndices: idx40, topkWeights: w40) }

        let x4 = W49CaleMetalTestFixture.makeInput(batch: 1, tokens: 4, seed: 702, dtype: .float32)
        let (idx4, w4) = W49CaleMetalTestFixture.makeRouting(batch: 1, tokens: 4, topK: 2, seed: 72, dtype: .float32)
        try W49CaleMetalTestFixture.assertFallback(
            module: module, x: x4, indices: idx4, weights: w4, expectedReason: "cpu_device"
        ) { Device.withDefaultDevice(.cpu) { CaleBucketedRaggedMetalKernel.oneShotDecode(module: module, x: x4, topkIndices: idx4, topkWeights: w4) } }
        try W49CaleMetalTestFixture.assertFallback(
            module: module, x: x4, indices: idx4, weights: w4, expectedReason: "metal_disabled"
        ) { CaleBucketedRaggedMetalKernel.oneShotDecode(module: module, x: x4, topkIndices: idx4, topkWeights: w4, useMetal: false) }

        module.train(true)
        defer { module.train(false) }
        try W49CaleMetalTestFixture.assertFallback(
            module: module, x: x4, indices: idx4, weights: w4, expectedReason: "training_mode"
        ) { CaleBucketedRaggedMetalKernel.oneShotDecode(module: module, x: x4, topkIndices: idx4, topkWeights: w4) }
        module.train(false)

        let denseB = W49CaleMetalTestFixture.makeDenseBucket(width: 16, seed: 730, dtype: .bfloat16)
        let qBucket = RaggedExpertBucket.quantizeFromDense(
            gateUpWeight: denseB.gateUpWeight, downWeight: denseB.downWeight, activeMask: denseB.activeMask, bits: 4, groupSize: 32
        )
        let qMod = BucketedRaggedSwitchGLU(
            buckets: [qBucket], expertBucketIndex: MLXArray([Int32(0), 0]), expertRemap: MLXArray([Int32(0), 1]),
            hiddenSize: W49CaleMetalTestFixture.hiddenSize
        )
        qMod.train(false)
        let xBF16 = W49CaleMetalTestFixture.makeInput(batch: 1, tokens: 2, seed: 731, dtype: .bfloat16)
        let qIdx = MLXArray([Int32(0), 1, 1, 0], [1, 2, 2])
        let qW = MLXArray([Float(0.5), 0.5, 0.5, 0.5], [1, 2, 2]).asType(.bfloat16)
        try W49CaleMetalTestFixture.assertFallback(
            module: qMod, x: xBF16, indices: qIdx, weights: qW, expectedReason: "quantized_bucket_unsupported"
        ) { CaleBucketedRaggedMetalKernel.oneShotDecode(module: qMod, x: xBF16, topkIndices: qIdx, topkWeights: qW) }
    }

    @Test("Empty token/topK inputs skip dispatch without telemetry noise and BucketedRaggedSwitchGLU telemetry bridge records 64-bit hits (#1816)")
    func emptyNoOpsAndTelemetryRegistryBridge() throws {
        let module = W49CaleMetalTestFixture.makeModule(dtype: .float32, withBias: true)
        let x4 = W49CaleMetalTestFixture.makeInput(batch: 1, tokens: 4, seed: 750, dtype: .float32)
        let (idx4, w4) = W49CaleMetalTestFixture.makeRouting(batch: 1, tokens: 4, topK: 2, seed: 75, dtype: .float32)
        let noopReg = NativeKernelStatusRegistry()
        let (emptyOut, noopStatus) = CaleBucketedRaggedKernelTelemetry.withScope(registry: noopReg) {
            let emptyTokens = CaleBucketedRaggedMetalKernel.oneShotDecode(
                module: module,
                x: MLXArray.zeros([1, 0, W49CaleMetalTestFixture.hiddenSize], dtype: .float32),
                topkIndices: MLXArray.zeros([1, 0, 2], dtype: .int32),
                topkWeights: MLXArray.zeros([1, 0, 2], dtype: .float32)
            )
            let emptyTopK = CaleBucketedRaggedMetalKernel.oneShotDecode(
                module: module,
                x: x4,
                topkIndices: MLXArray.zeros([1, 4, 0], dtype: .int32),
                topkWeights: MLXArray.zeros([1, 4, 0], dtype: .float32)
            )
            return (emptyTokens, emptyTopK)
        }
        #expect(emptyOut.0.shape == [1, 0, W49CaleMetalTestFixture.hiddenSize])
        #expect(emptyOut.1.shape == [1, 4, W49CaleMetalTestFixture.hiddenSize])
        #expect(noopStatus == CaleBucketedRaggedKernelStatus() && noopReg.snapshot().kernels.isEmpty)

        let bridgedReg = NativeKernelStatusRegistry()
        BucketedRaggedSwitchGLU.withTelemetryRegistry(bridgedReg) {
            eval(module.callAsFunctionFusedOneShot(x4, topkIndices: idx4, topkWeights: w4))
        }
        if Device.defaultDevice() == .gpu {
            let snap = bridgedReg.snapshot()
            let entry = try #require(snap.kernels.first { $0.name == BucketedRaggedPlan.telemetryKernelName })
            #expect(snap.customKernelHits == 3 && snap.customKernelFallbacks == 0 && entry.uses64BitOffsets)
        }
    }
}
