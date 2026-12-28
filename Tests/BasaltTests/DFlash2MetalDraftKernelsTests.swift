import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

private enum DFlash2DraftTestHelpers {
    static let allDTypes: [DType] = [.float32, .bfloat16, .float16]
    static let standardRows = [1, 4, 8, 16]

    static func deterministicTensor(_ shape: [Int], dtype: DType, seed: Int, scale: Float = 0.5) -> MLXArray {
        let count = shape.reduce(1, *)
        let values = (0 ..< count).map { idx -> Float in
            let mixed = ((idx &* 37 &+ seed &* 131) % 97) - 48
            return Float(mixed) * scale / 48.0
        }
        return MLXArray(values, shape).asType(dtype)
    }

    static func tolerance(for dtype: DType) -> Float {
        switch dtype {
        case .float32: 1e-4
        case .float16: 1e-2
        case .bfloat16: 2e-2
        default: 1e-2
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32))
        eval(diff)
        return diff.max().item(Float.self)
    }

    static func allFinite(_ array: MLXArray) -> Bool {
        let finite = isFinite(array.asType(.float32)).all()
        eval(finite)
        return finite.item(Bool.self)
    }

    static func ropeCosSin(
        startPosition: Int,
        rows: Int,
        headDim: Int,
        theta: Float = 10_000.0,
        dtype: DType = .float32
    ) -> (cos: MLXArray, sin: MLXArray) {
        let positions = (0 ..< rows).map { startPosition + $0 }
        let table = DFlashRingKVCache.ropeTable(positions: positions, headDim: headDim, theta: theta)
        return (table[0..., 0, 0...].asType(dtype), table[0..., 1, 0...].asType(dtype))
    }

    static func stockDynamicConv2Tap(
        input: MLXArray,
        dynamicWeights: MLXArray,
        baseWeights: MLXArray,
        residual: MLXArray?,
        groupSize: Int,
        isFinishStage: Bool
    ) -> MLXArray {
        let rows = input.dim(0)
        let hidden = input.dim(1)
        let groups = hidden / groupSize
        let stage = isFinishStage ? 1 : 0
        let baseStage = baseWeights[stage].asType(.float32)
        let dynStage = dynamicWeights.reshaped(rows, 2, 2, groups)[0..., stage, 0..., 0...].asType(.float32)
        let dynExpanded = MLX.broadcast(dynStage.reshaped(rows, 2, groups, 1), to: [rows, 2, groups, groupSize])
            .reshaped(rows, 2, hidden)
        let weights = baseStage.reshaped(1, 2, hidden) + dynExpanded
        let xF32 = input.asType(.float32)
        var acc = xF32 * weights[0..., 0, 0...]
        if rows > 1 {
            let prev = concatenated([
                MLXArray.zeros([1, hidden], dtype: .float32),
                xF32[..<(rows - 1), 0...],
            ], axis: 0)
            acc = acc + prev * weights[0..., 1, 0...]
        }
        if isFinishStage, let residual {
            acc = acc + residual.asType(.float32)
        }
        return acc.asType(input.dtype)
    }

    static func stockProposalQKVNormRoPE(
        qkv: MLXArray,
        qNormWeight: MLXArray,
        kNormWeight: MLXArray,
        startPosition: Int,
        theta: Float,
        config: DFlash2ProposalQKVConfig
    ) throws -> (queries: MLXArray, keys: MLXArray, values: MLXArray) {
        let rows = qkv.dim(0)
        let (hq, hkv, headDim) = (config.numQHeads, config.numKVHeads, config.headDim)
        let qNorm = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        let kNorm = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        try qNorm.update(parameters: ModuleParameters.unflattened(["weight": qNormWeight.asType(.float32)]), verify: [.all])
        try kNorm.update(parameters: ModuleParameters.unflattened(["weight": kNormWeight.asType(.float32)]), verify: [.all])
        qNorm.train(false)
        kNorm.train(false)
        let rope = RoPE(dimensions: headDim, traditional: false, base: theta)
        let qEnd = hq * headDim
        let kEnd = qEnd + hkv * headDim
        let rawQ = qkv[0..., 0 ..< qEnd].reshaped(1, rows, hq, headDim).asType(.float32)
        let rawK = qkv[0..., qEnd ..< kEnd].reshaped(1, rows, hkv, headDim).asType(.float32)
        let rawV = qkv[0..., kEnd...].reshaped(rows, hkv, headDim).transposed(1, 0, 2)
        let qOut = rope(qNorm(rawQ).transposed(0, 2, 1, 3), offset: startPosition)[0].asType(qkv.dtype)
        let kOut = rope(kNorm(rawK).transposed(0, 2, 1, 3), offset: startPosition)[0].asType(qkv.dtype)
        return (qOut, kOut, rawV.asType(qkv.dtype))
    }

    static func stockCommitRingContextKV(
        contextKV: MLXArray,
        kNormWeight: MLXArray,
        startPosition: Int,
        validRows: Int,
        ring: DFlash2RingKVState,
        eps: Float
    ) throws -> (keys: MLXArray, values: MLXArray) {
        let (ringCap, hkv, headDim) = (ring.keys.dim(0), ring.keys.dim(1), ring.keys.dim(2))
        let kNorm = RMSNorm(dimensions: headDim, eps: eps)
        try kNorm.update(parameters: ModuleParameters.unflattened(["weight": kNormWeight.asType(.float32)]), verify: [.all])
        kNorm.train(false)
        let rope = RoPE(dimensions: headDim, traditional: false, base: 10_000.0)
        var kSlots = (0 ..< ringCap).map { ring.keys[$0] }
        var vSlots = (0 ..< ringCap).map { ring.values[$0] }
        if validRows > 0 {
            let kWidth = hkv * headDim
            let rawK = contextKV[0 ..< validRows, 0 ..< kWidth].reshaped(1, validRows, hkv, headDim).asType(.float32)
            let rawV = contextKV[0 ..< validRows, kWidth...].reshaped(validRows, hkv, headDim).asType(ring.values.dtype)
            let ropedK = rope(kNorm(rawK).transposed(0, 2, 1, 3), offset: startPosition)[0]
                .transposed(1, 0, 2)
                .asType(ring.keys.dtype)
            for r in 0 ..< validRows {
                let slot = (startPosition + r) % ringCap
                kSlots[slot] = ropedK[r]
                vSlots[slot] = rawV[r]
            }
        }
        return (stacked(kSlots, axis: 0), stacked(vSlots, axis: 0))
    }
}

private extension DFlash2DraftTestHelpers {
    struct TelemetryFixture {
        let input: MLXArray
        let dyn: MLXArray
        let base: MLXArray
        let resid: MLXArray
        let groupSize: Int
        let qkv: MLXArray
        let qNorm: MLXArray
        let kNorm: MLXArray
        let cos: MLXArray
        let sin: MLXArray
        let ctxKV: MLXArray
        let ring: DFlash2RingKVState
        let qkvCfg: DFlash2ProposalQKVConfig
        let ringCfg: DFlash2RingCommitConfig

        static func make() -> TelemetryFixture {
            let (rows, hidden, groupSize, hq, hkv, headDim, ringCap) = (8, 64, 16, 4, 2, 64, 12)
            let (cos, sin) = DFlash2DraftTestHelpers.ropeCosSin(startPosition: ringCap - 3, rows: rows, headDim: headDim)
            return TelemetryFixture(
                input: deterministicTensor([rows, hidden], dtype: .float32, seed: 3),
                dyn: deterministicTensor([rows, 2, 2, hidden / groupSize], dtype: .float32, seed: 6),
                base: deterministicTensor([2, 2, hidden], dtype: .float32, seed: 9),
                resid: deterministicTensor([rows, hidden], dtype: .float32, seed: 12),
                groupSize: groupSize,
                qkv: deterministicTensor([rows, (hq + 2 * hkv) * headDim], dtype: .float32, seed: 15),
                qNorm: deterministicTensor([headDim], dtype: .float32, seed: 18, scale: 0.5),
                kNorm: deterministicTensor([headDim], dtype: .float32, seed: 21, scale: 0.5),
                cos: cos,
                sin: sin,
                ctxKV: deterministicTensor([rows, 2 * hkv * headDim], dtype: .float32, seed: 24),
                ring: DFlash2RingKVState(
                    keys: deterministicTensor([ringCap, hkv, headDim], dtype: .float32, seed: 27),
                    values: deterministicTensor([ringCap, hkv, headDim], dtype: .float32, seed: 30)
                ),
                qkvCfg: DFlash2ProposalQKVConfig(numQHeads: hq, numKVHeads: hkv, headDim: headDim, rmsNormEps: 1e-6),
                ringCfg: DFlash2RingCommitConfig(startPosition: ringCap - 3, validRows: rows, rmsNormEps: 1e-6)
            )
        }

        func runAll() -> (conv: MLXArray, qkv: (queries: MLXArray, keys: MLXArray, values: MLXArray), ring: (keys: MLXArray, values: MLXArray)) {
            let conv = DFlash2MetalDraftKernels.dynamicConv2Tap(
                input: input, dynamicWeights: dyn, baseWeights: base, residual: resid, groupSize: groupSize, isFinishStage: true
            )
            let qkvOut = DFlash2MetalDraftKernels.proposalQKVNormRoPE(
                qkv: qkv, qNorm: qNorm, kNorm: kNorm, ropeCos: cos, ropeSin: sin, config: qkvCfg
            )
            let ringOut = DFlash2MetalDraftKernels.commitRingContextKV(
                contextKV: ctxKV, kNorm: kNorm, ropeCos: cos, ropeSin: sin, ring: ring, config: ringCfg
            )
            eval(conv, qkvOut.queries, qkvOut.keys, qkvOut.values, ringOut.keys, ringOut.values)
            return (conv, qkvOut, ringOut)
        }
    }
}

@Suite("Pulsar-inspired fused Metal 3.2 DFlash-2 draft pipeline kernels (#1790, #228)", .serialized)
struct DFlash2MetalDraftKernelsTests {
    @Test("dynamicConv2Tap matches stock MLX and DFlash2DynamicConv2Tap reference across dtypes, row counts, and stages", arguments: DFlash2DraftTestHelpers.allDTypes)
    func dynamicConv2TapParityMatrix(dtype: DType) {
        let hidden = 64
        let groupSize = 16
        let groups = hidden / groupSize
        let tol = DFlash2DraftTestHelpers.tolerance(for: dtype)
        let baseWeights = DFlash2DraftTestHelpers.deterministicTensor([2, 2, hidden], dtype: dtype, seed: 11, scale: 0.6)
        let convModule = DFlash2DynamicConv2Tap(hiddenSize: hidden, groupSize: groupSize)
        convModule.update(parameters: ModuleParameters.unflattened(["base_kernel": baseWeights]))
        convModule.train(false)

        let registry = NativeKernelStatusRegistry()
        let (_, telemetry) = DFlash2MetalDraftKernels.withTelemetryScope(registry: registry) {
            for rows in DFlash2DraftTestHelpers.standardRows + [3, 7] {
                let input = DFlash2DraftTestHelpers.deterministicTensor([rows, hidden], dtype: dtype, seed: rows + 3)
                let dyn = DFlash2DraftTestHelpers.deterministicTensor([rows, 2, 2, groups], dtype: dtype, seed: rows + 19, scale: 0.3)
                let residual = DFlash2DraftTestHelpers.deterministicTensor([rows, hidden], dtype: dtype, seed: rows + 37)

                for isFinish in [false, true] {
                    let got = DFlash2MetalDraftKernels.dynamicConv2Tap(
                        input: input,
                        dynamicWeights: dyn,
                        baseWeights: baseWeights,
                        residual: residual,
                        groupSize: groupSize,
                        isFinishStage: isFinish
                    )
                    let ref = DFlash2DraftTestHelpers.stockDynamicConv2Tap(
                        input: input,
                        dynamicWeights: dyn,
                        baseWeights: baseWeights,
                        residual: residual,
                        groupSize: groupSize,
                        isFinishStage: isFinish
                    )
                    let moduleRef = convModule.applyBranchReference(
                        input.reshaped(1, rows, hidden),
                        branch: isFinish ? 1 : 0,
                        dyn: dyn.reshaped(1, rows, 4 * groups),
                        residual: isFinish ? residual.reshaped(1, rows, hidden) : nil
                    ).reshaped(rows, hidden)
                    #expect(got.shape == [rows, hidden])
                    #expect(got.dtype == dtype)
                    #expect(DFlash2DraftTestHelpers.allFinite(got))
                    #expect(DFlash2DraftTestHelpers.maxAbsDiff(got, ref) <= tol)
                    #expect(DFlash2DraftTestHelpers.maxAbsDiff(got, moduleRef) <= tol)
                }
            }
        }
        if Device.defaultDevice() == .gpu {
            #expect(telemetry.dynamicConvHits == 12)
            #expect(telemetry.fallbackHits == 0)
            #expect(registry.snapshot().customKernelFallbacks == 0)
        }
    }

    @Test("dynamicConv2Tap ignores residual when isFinishStage is false and accepts single-stage and flat weight layouts")
    func dynamicConv2TapResidualSemanticsAndFlatDynamicWeights() {
        let rows = 8
        let hidden = 33
        let groupSize = 11
        let groups = hidden / groupSize
        let input = DFlash2DraftTestHelpers.deterministicTensor([rows, hidden], dtype: .float32, seed: 5)
        let dynFlat = DFlash2DraftTestHelpers.deterministicTensor([rows, 4 * groups], dtype: .float32, seed: 9)
        let base = DFlash2DraftTestHelpers.deterministicTensor([2, 2, hidden], dtype: .float32, seed: 13)
        let bigResidual = MLXArray.full([rows, hidden], values: MLXArray(Float(42.0)))

        let preWithRes = DFlash2MetalDraftKernels.dynamicConv2Tap(
            input: input, dynamicWeights: dynFlat, baseWeights: base, residual: bigResidual, groupSize: groupSize, isFinishStage: false
        )
        let preNoRes = DFlash2MetalDraftKernels.dynamicConv2Tap(
            input: input, dynamicWeights: dynFlat, baseWeights: base, residual: nil, groupSize: groupSize, isFinishStage: false
        )
        let finNoRes = DFlash2MetalDraftKernels.dynamicConv2Tap(
            input: input, dynamicWeights: dynFlat, baseWeights: base, residual: nil, groupSize: groupSize, isFinishStage: true
        )
        let finSingleStageBase = DFlash2MetalDraftKernels.dynamicConv2Tap(
            input: input, dynamicWeights: dynFlat, baseWeights: base[1], residual: nil, groupSize: groupSize, isFinishStage: true
        )
        let finNoResRef = DFlash2DraftTestHelpers.stockDynamicConv2Tap(
            input: input, dynamicWeights: dynFlat, baseWeights: base, residual: nil, groupSize: groupSize, isFinishStage: true
        )
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(preWithRes, preNoRes) == 0)
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(finNoRes, finNoResRef) <= 1e-4)
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(finSingleStageBase, finNoResRef) <= 1e-4)
    }

    @Test("proposalQKVNormRoPE matches MLXNN RMSNorm plus NEOX split-half RoPE across dtypes, row counts, and head dims", arguments: DFlash2DraftTestHelpers.allDTypes)
    func proposalQKVNormRoPEParityMatrix(dtype: DType) throws {
        let tol = DFlash2DraftTestHelpers.tolerance(for: dtype)
        let shapes: [(hq: Int, hkv: Int, d: Int)] = [(4, 2, 64), (8, 2, 128), (3, 1, 34), (4, 2, 256)]
        let registry = NativeKernelStatusRegistry()

        let (_, telemetry) = try DFlash2MetalDraftKernels.withTelemetryScope(registry: registry) {
            for shape in shapes {
                let config = DFlash2ProposalQKVConfig(
                    numQHeads: shape.hq, numKVHeads: shape.hkv, headDim: shape.d, rmsNormEps: 1e-5
                )
                let qNorm = DFlash2DraftTestHelpers.deterministicTensor([shape.d], dtype: dtype, seed: shape.d + 1, scale: 0.5)
                let kNorm = DFlash2DraftTestHelpers.deterministicTensor([shape.d], dtype: dtype, seed: shape.d + 7, scale: 0.5)
                for rows in DFlash2DraftTestHelpers.standardRows {
                    let cols = (shape.hq + 2 * shape.hkv) * shape.d
                    let qkv = DFlash2DraftTestHelpers.deterministicTensor([rows, cols], dtype: dtype, seed: rows * 17 + shape.d)
                    let startPos = rows + 5
                    let (cos, sin) = DFlash2DraftTestHelpers.ropeCosSin(
                        startPosition: startPos, rows: rows, headDim: shape.d, theta: 10_000.0, dtype: dtype
                    )
                    let got = DFlash2MetalDraftKernels.proposalQKVNormRoPE(
                        qkv: qkv, qNorm: qNorm, kNorm: kNorm, ropeCos: cos, ropeSin: sin, config: config
                    )
                    let ref = try DFlash2DraftTestHelpers.stockProposalQKVNormRoPE(
                        qkv: qkv, qNormWeight: qNorm, kNormWeight: kNorm, startPosition: startPos, theta: 10_000.0, config: config
                    )
                    #expect(got.queries.shape == [shape.hq, rows, shape.d])
                    #expect(got.keys.shape == [shape.hkv, rows, shape.d])
                    #expect(got.values.shape == [shape.hkv, rows, shape.d])
                    #expect(got.queries.dtype == dtype && got.keys.dtype == dtype && got.values.dtype == dtype)
                    #expect(DFlash2DraftTestHelpers.maxAbsDiff(got.queries, ref.queries) <= tol)
                    #expect(DFlash2DraftTestHelpers.maxAbsDiff(got.keys, ref.keys) <= tol)
                    #expect(DFlash2DraftTestHelpers.maxAbsDiff(got.values, ref.values) <= tol)
                }
            }
        }
        if Device.defaultDevice() == .gpu {
            #expect(telemetry.proposalQKVHits == UInt64(shapes.count * DFlash2DraftTestHelpers.standardRows.count))
            #expect(telemetry.fallbackHits == 0)
            #expect(registry.snapshot().silentFallbackDetected == false)
        }
    }
}

extension DFlash2MetalDraftKernelsTests {
    @Test("commitRingContextKV matches stock MLX scatter across dtypes, row counts, and circular wrap-around boundaries", arguments: DFlash2DraftTestHelpers.allDTypes)
    func commitRingContextKVWrapAroundParity(dtype: DType) throws {
        let tol = DFlash2DraftTestHelpers.tolerance(for: dtype)
        let ringCapacity = 16
        let numKVHeads = 4
        let headDim = 64
        let kNorm = DFlash2DraftTestHelpers.deterministicTensor([headDim], dtype: dtype, seed: 29, scale: 0.5)
        let scenarios: [(startPosition: Int, validRows: Int, allocRows: Int)] = [
            (0, 1, 1),
            (3, 4, 4),
            (ringCapacity - 3, 8, 8),
            (ringCapacity - 3, 8, 12),
            (ringCapacity * 5 + ringCapacity - 2, 16, 16),
            (ringCapacity - 2, ringCapacity + 5, ringCapacity + 5),
        ]
        let registry = NativeKernelStatusRegistry()

        let (_, telemetry) = try DFlash2MetalDraftKernels.withTelemetryScope(registry: registry) {
            for (idx, sc) in scenarios.enumerated() {
                let ringKeys = DFlash2DraftTestHelpers.deterministicTensor([ringCapacity, numKVHeads, headDim], dtype: dtype, seed: idx + 50)
                let ringValues = DFlash2DraftTestHelpers.deterministicTensor([ringCapacity, numKVHeads, headDim], dtype: dtype, seed: idx + 80)
                let contextKV = DFlash2DraftTestHelpers.deterministicTensor([sc.allocRows, 2 * numKVHeads * headDim], dtype: dtype, seed: idx + 110)
                let (cos, sin) = DFlash2DraftTestHelpers.ropeCosSin(
                    startPosition: sc.startPosition, rows: sc.allocRows, headDim: headDim, theta: 10_000.0, dtype: dtype
                )
                let ring = DFlash2RingKVState(keys: ringKeys, values: ringValues)
                let commitCfg = DFlash2RingCommitConfig(startPosition: sc.startPosition, validRows: sc.validRows, rmsNormEps: 1e-6)
                let got = DFlash2MetalDraftKernels.commitRingContextKV(
                    contextKV: contextKV, kNorm: kNorm, ropeCos: cos, ropeSin: sin, ring: ring, config: commitCfg
                )
                let ref = try DFlash2DraftTestHelpers.stockCommitRingContextKV(
                    contextKV: contextKV,
                    kNormWeight: kNorm,
                    startPosition: sc.startPosition,
                    validRows: sc.validRows,
                    ring: ring,
                    eps: 1e-6
                )
                #expect(got.keys.shape == [ringCapacity, numKVHeads, headDim])
                #expect(got.values.shape == [ringCapacity, numKVHeads, headDim])
                #expect(got.keys.dtype == dtype && got.values.dtype == dtype)
                #expect(DFlash2DraftTestHelpers.maxAbsDiff(got.keys, ref.keys) <= tol)
                #expect(DFlash2DraftTestHelpers.maxAbsDiff(got.values, ref.values) <= tol)
            }
        }
        if Device.defaultDevice() == .gpu {
            #expect(telemetry.ringCommitHits == UInt64(scenarios.count))
            #expect(telemetry.fallbackHits == 0)
            #expect(registry.snapshot().allCriticalKernelsNative)
        }
    }

    @Test("All 3 kernels handle <8-element DJ-12 constant buffers, zero rows, FP16 extremes, and non-contiguous slices without NaN or Inf")
    func adversarialSmallBuffersExtremesAndNonContiguousInputs() {
        let tinyInput = DFlash2DraftTestHelpers.deterministicTensor([1, 4], dtype: .float16, seed: 1)
        let tinyDyn = DFlash2DraftTestHelpers.deterministicTensor([1, 2, 2, 1], dtype: .float16, seed: 2)
        let tinyBase = DFlash2DraftTestHelpers.deterministicTensor([2, 2, 4], dtype: .float16, seed: 3)
        let tinyRes = DFlash2DraftTestHelpers.deterministicTensor([1, 4], dtype: .float16, seed: 4)
        let tinyConv = DFlash2MetalDraftKernels.dynamicConv2Tap(
            input: tinyInput, dynamicWeights: tinyDyn, baseWeights: tinyBase, residual: tinyRes, groupSize: 4, isFinishStage: true
        )
        #expect(tinyConv.shape == [1, 4] && DFlash2DraftTestHelpers.allFinite(tinyConv))

        let tinyCfg = DFlash2ProposalQKVConfig(numQHeads: 1, numKVHeads: 1, headDim: 2, rmsNormEps: 0.0)
        let zeroQKV = MLXArray.zeros([1, 6], dtype: .float16)
        let extremeVals = MLXArray([Float(65504), -65504, 65504, -65504, 1.0, -1.0], [1, 6]).asType(.float16)
        let tinyNorm = MLXArray.ones([2], dtype: .float16)
        let (tinyCos, tinySin) = DFlash2DraftTestHelpers.ropeCosSin(startPosition: 2, rows: 4, headDim: 2, dtype: .float16)
        let slicedCos = tinyCos[2 ..< 3, 0...]
        let slicedSin = tinySin[2 ..< 3, 0...]
        let zeroQKVOut = DFlash2MetalDraftKernels.proposalQKVNormRoPE(
            qkv: zeroQKV, qNorm: tinyNorm, kNorm: tinyNorm, ropeCos: slicedCos, ropeSin: slicedSin, config: tinyCfg
        )
        let extremeQKVOut = DFlash2MetalDraftKernels.proposalQKVNormRoPE(
            qkv: extremeVals, qNorm: tinyNorm, kNorm: tinyNorm, ropeCos: slicedCos, ropeSin: slicedSin, config: tinyCfg
        )
        #expect(DFlash2DraftTestHelpers.allFinite(zeroQKVOut.queries) && DFlash2DraftTestHelpers.allFinite(zeroQKVOut.keys))
        #expect(DFlash2DraftTestHelpers.allFinite(extremeQKVOut.queries) && DFlash2DraftTestHelpers.allFinite(extremeQKVOut.keys))

        let tinyRing = DFlash2RingKVState(
            keys: MLXArray.zeros([2, 1, 2], dtype: .float16),
            values: MLXArray.zeros([2, 1, 2], dtype: .float16)
        )
        let tinyCtx = MLXArray([Float(65504), -65504, 0.5, -0.5], [1, 4]).asType(.float16)
        let tinyRingOut = DFlash2MetalDraftKernels.commitRingContextKV(
            contextKV: tinyCtx,
            kNorm: tinyNorm,
            ropeCos: slicedCos,
            ropeSin: slicedSin,
            ring: tinyRing,
            config: DFlash2RingCommitConfig(startPosition: 1, validRows: 1, rmsNormEps: 0.0)
        )
        let emptyRingOut = DFlash2MetalDraftKernels.commitRingContextKV(
            contextKV: tinyCtx,
            kNorm: tinyNorm,
            ropeCos: slicedCos,
            ropeSin: slicedSin,
            ring: tinyRing,
            config: DFlash2RingCommitConfig(startPosition: 1, validRows: 0, rmsNormEps: 1e-6)
        )
        #expect(DFlash2DraftTestHelpers.allFinite(tinyRingOut.keys) && DFlash2DraftTestHelpers.allFinite(tinyRingOut.values))
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(emptyRingOut.keys, tinyRing.keys) == 0)
    }

}

extension DFlash2MetalDraftKernelsTests {
    @Test("Rejected QKV configurations cannot size the reference output")
    func malformedQKVGeometry() {
        let qkv = MLXArray.ones([1, 6])
        let norm = MLXArray.ones([2])
        let rope = MLXArray.ones([1, 1])
        let cases = [
            DFlash2ProposalQKVConfig(numQHeads: .max, numKVHeads: 1, headDim: 2),
            DFlash2ProposalQKVConfig(numQHeads: 1, numKVHeads: .max, headDim: 2),
            DFlash2ProposalQKVConfig(numQHeads: 1, numKVHeads: 1, headDim: Int.max - 1),
            DFlash2ProposalQKVConfig(numQHeads: 1, numKVHeads: 1, headDim: 2, rmsNormEps: .nan),
            DFlash2ProposalQKVConfig(numQHeads: 1, numKVHeads: 1, headDim: 2, rmsNormEps: -1),
        ]
        for config in cases {
            let output = DFlash2MetalDraftKernels.proposalQKVNormRoPE(
                qkv: qkv, qNorm: norm, kNorm: norm, ropeCos: rope, ropeSin: rope, config: config
            )
            #expect(output.queries.shape == [0, 0, 0])
            #expect(output.keys.shape == [0, 0, 0])
            #expect(output.values.shape == [0, 0, 0])
        }
    }

    @Test("Ring fallback reduces absolute offsets before wrapping a multi-row suffix")
    func maximumStartPosition() {
        let context = MLXArray((1 ... 20).map(Float.init), [5, 4])
        let norm = MLXArray.ones([2])
        let cos = MLXArray.ones([5, 1])
        let sin = MLXArray.zeros([5, 1])
        let ring = DFlash2RingKVState(keys: .zeros([3, 1, 2]), values: .zeros([3, 1, 2]))
        let config = DFlash2RingCommitConfig(startPosition: .max, validRows: 5)
        let cpu = Device.withDefaultDevice(.cpu) {
            DFlash2MetalDraftKernels.commitRingContextKV(
                contextKV: context, kNorm: norm, ropeCos: cos, ropeSin: sin, ring: ring, config: config
            )
        }
        let gpu = DFlash2MetalDraftKernels.commitRingContextKV(
            contextKV: context, kNorm: norm, ropeCos: cos, ropeSin: sin, ring: ring, config: config
        )
        #expect(cpu.values.asArray(Float.self) == [11, 12, 15, 16, 19, 20])
        #expect(gpu.values.asArray(Float.self) == cpu.values.asArray(Float.self))
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(cpu.keys, gpu.keys) <= 1e-5)
        let rejected = DFlash2MetalDraftKernels.commitRingContextKV(
            contextKV: context, kNorm: norm, ropeCos: cos, ropeSin: sin, ring: ring,
            config: DFlash2RingCommitConfig(startPosition: 0, validRows: 5, rmsNormEps: .infinity)
        )
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(rejected.keys, ring.keys) == 0)
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(rejected.values, ring.values) == 0)
    }

    @Test("TaskLocal telemetry records 3 native Metal hits with 0 fallbacks on GPU and clean 3-fallback parity on CPU")
    func taskLocalTelemetryGPUHitsAndCPUFallbackParity() {
        let fixture = DFlash2DraftTestHelpers.TelemetryFixture.make()
        let gpuRegistry = NativeKernelStatusRegistry()
        let (gpuOut, gpuTel) = DFlash2MetalDraftKernels.withTelemetryScope(registry: gpuRegistry) {
            fixture.runAll()
        }
        let cpuRegistry = NativeKernelStatusRegistry()
        let (cpuOut, cpuTel) = DFlash2MetalDraftKernels.withTelemetryScope(registry: cpuRegistry) {
            Device.withDefaultDevice(.cpu) { fixture.runAll() }
        }
        if Device.defaultDevice() == .gpu {
            #expect(gpuTel.dynamicConvHits == 1)
            #expect(gpuTel.proposalQKVHits == 1)
            #expect(gpuTel.ringCommitHits == 1)
            #expect(gpuTel.totalMetalHits == 3)
            #expect(gpuTel.fallbackHits == 0)
            let gpuSnap = gpuRegistry.snapshot()
            #expect(gpuSnap.customKernelHits == 3)
            #expect(gpuSnap.customKernelFallbacks == 0)
            #expect(gpuSnap.silentFallbackDetected == false)
            #expect(gpuSnap.kernels.count == 3)
            #expect(gpuSnap.kernels.allSatisfy { $0.uses64BitOffsets })
        }
        #expect(cpuTel.totalMetalHits == 0)
        #expect(cpuTel.fallbackHits == 3)
        #expect(cpuRegistry.snapshot().customKernelFallbacks == 3)
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(gpuOut.conv, cpuOut.conv) <= 1e-4)
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(gpuOut.qkv.queries, cpuOut.qkv.queries) <= 1e-4)
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(gpuOut.qkv.keys, cpuOut.qkv.keys) <= 1e-4)
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(gpuOut.qkv.values, cpuOut.qkv.values) <= 1e-4)
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(gpuOut.ring.keys, cpuOut.ring.keys) <= 1e-4)
        #expect(DFlash2DraftTestHelpers.maxAbsDiff(gpuOut.ring.values, cpuOut.ring.values) <= 1e-4)
    }
}
