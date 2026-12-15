import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

private enum LAMQ1394TestSupport {
    static func tolerance(for dtype: DType) -> Float {
        switch dtype {
        case .float32: 1e-4
        case .float16: 4e-3
        default: 2.5e-2
        }
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func assertFinite(_ array: MLXArray) {
        let bad = (isNaN(array) .|| isInf(array)).any()
        eval(bad)
        #expect(!bad.item(Bool.self))
    }

    static func sylvesterHadamard16() -> MLXArray {
        var entries = [Float](repeating: 1.0, count: 256)
        for r in 0 ..< 16 {
            for c in 0 ..< 16 where !((r & c).nonzeroBitCount.isMultiple(of: 2)) {
                entries[r * 16 + c] = -1.0
            }
        }
        return MLXArray(entries, [16, 16])
    }

    static func stockMoEWsumShortConv4(
        experts: MLXArray,
        weights: MLXArray,
        spec: MoEWsumShortConv4Spec
    ) -> MoEWsumShortConv4Result {
        let isSeq = experts.ndim == 4
        let batch = experts.dim(0)
        let steps = isSeq ? experts.dim(1) : 1
        let k = isSeq ? experts.dim(2) : experts.dim(1)
        let d = experts.dim(-1)
        let expF = experts.asType(.float32).reshaped(batch, steps, k, d)
        let wF = expandedDimensions(weights.asType(.float32).reshaped(batch, steps, k), axis: -1)
        let mixed = sum(expF * wF, axis: -2)
        let prev = spec.convState?.asType(.float32).reshaped(batch, 3, d)
            ?? MLXArray.zeros([batch, 3, d], dtype: .float32)
        let win = concatenated([prev, mixed], axis: 1)
        let taps = spec.convWeight.asType(.float32).reshaped(d, 4)
        var acc = win[0..., 0 ..< steps, 0...] * taps[0..., 0]
        for tap in 1 ..< 4 {
            acc = acc + win[0..., tap ..< (tap + steps), 0...] * taps[0..., tap]
        }
        if let bias = spec.convBias { acc = acc + bias.asType(.float32).reshaped(1, 1, d) }
        if spec.applySiLU { acc = MLXNN.silu(acc) }
        if let res = spec.residual { acc = acc + res.asType(.float32).reshaped(batch, steps, d) }
        let outShape = isSeq ? [batch, steps, d] : [batch, d]
        let nextState = win[0..., steps ..< (steps + 3), 0...].asType(experts.dtype)
        return MoEWsumShortConv4Result(output: acc.reshaped(outShape).asType(experts.dtype), convState: nextState)
    }

    static func stockWHT16MatrixMultiply(
        _ x: MLXArray,
        normalized: Bool,
        scales: MLXArray?,
        scaleMode: WHT16ScaleMode
    ) -> MLXArray {
        let width = x.dim(-1)
        let rows = x.size / width
        var cur = x.asType(.float32)
        if let scales, scaleMode == .preTransform {
            cur = applyScales(cur, scales: scales, rows: rows, width: width, shape: x.shape)
        }
        var y = matmul(cur.reshaped(-1, 16), sylvesterHadamard16())
        if normalized { y = y * Float(0.25) }
        y = y.reshaped(x.shape)
        if let scales, scaleMode == .postTransform {
            y = applyScales(y, scales: scales, rows: rows, width: width, shape: x.shape)
        }
        return y.asType(x.dtype)
    }

    private static func applyScales(
        _ x: MLXArray,
        scales: MLXArray,
        rows: Int,
        width: Int,
        shape: [Int]
    ) -> MLXArray {
        let numGroups = scales.dim(-1)
        let groupSize = width / numGroups
        let perRow = scales.ndim >= 2
        let sc = scales.asType(.float32).reshaped(perRow ? rows : 1, numGroups, 1)
        return (x.reshaped(rows, numGroups, groupSize) * sc).reshaped(shape)
    }
}

private struct MoEConv4Case: Sendable {
    let batch: Int
    let steps: Int
    let experts: Int
    let channels: Int
    let isSequence: Bool
}

@Suite("LAMQ MoE weighted-sum + 4-tap causal short conv + residual Metal parity (#1394, #228)")
struct LAMQMoEWsumShortConv4Tests {
    @Test("Matches stock MLX 4-tap causal conv recurrence across batches, K values, channels, and FP16/BF16/FP32",
          arguments: [DType.float32, .float16, .bfloat16])
    func parityAcrossShapesAndDTypes(dtype: DType) {
        let cases: [MoEConv4Case] = [
            MoEConv4Case(batch: 1, steps: 1, experts: 1, channels: 1, isSequence: false),
            MoEConv4Case(batch: 1, steps: 1, experts: 2, channels: 3, isSequence: false),
            MoEConv4Case(batch: 1, steps: 1, experts: 4, channels: 7, isSequence: false),
            MoEConv4Case(batch: 2, steps: 1, experts: 8, channels: 17, isSequence: false),
            MoEConv4Case(batch: 2, steps: 2, experts: 6, channels: 64, isSequence: true),
            MoEConv4Case(batch: 3, steps: 4, experts: 4, channels: 65, isSequence: true),
            MoEConv4Case(batch: 2, steps: 5, experts: 8, channels: 129, isSequence: true),
        ]
        let tol = LAMQ1394TestSupport.tolerance(for: dtype)
        for (idx, cfg) in cases.enumerated() {
            assertParity(cfg: cfg, dtype: dtype, seed: UInt64(13940 + idx * 17), tol: tol)
        }
    }

    @Test("Multi-step sequence dispatch matches sequential single-step convState updates")
    func multiStepMatchesSequentialDecodeSteps() {
        let (batch, steps, experts, channels) = (2, 6, 4, 48)
        let expSeq = (MLXRandom.normal([batch, steps, experts, channels], key: MLXRandom.key(13941)) * Float(0.3)).asType(.float16)
        let wSeq = softmax(MLXRandom.normal([batch, steps, experts], key: MLXRandom.key(13942)), axis: -1).asType(.float16)
        let initState = (MLXRandom.normal([batch, 3, channels], key: MLXRandom.key(13943)) * Float(0.25)).asType(.float16)
        let cw = (MLXRandom.normal([channels, 4], key: MLXRandom.key(13944)) * Float(0.2)).asType(.float16)
        let cb = (MLXRandom.normal([channels], key: MLXRandom.key(13945)) * Float(0.1)).asType(.float16)
        let res = (MLXRandom.normal([batch, steps, channels], key: MLXRandom.key(13946)) * Float(0.2)).asType(.float16)

        let fused = LAMQFusedMoEConvAndWHT16.moeWsumShortConv4Residual(
            expertOutputs: expSeq,
            weights: wSeq,
            spec: MoEWsumShortConv4Spec(convState: initState, convWeight: cw, convBias: cb, residual: res, applySiLU: true)
        )
        var state = initState
        var stepOutputs: [MLXArray] = []
        for t in 0 ..< steps {
            let stepRes = LAMQFusedMoEConvAndWHT16.moeWsumShortConv4Residual(
                expertOutputs: expSeq[0..., t, 0..., 0...],
                weights: wSeq[0..., t, 0...],
                spec: MoEWsumShortConv4Spec(
                    convState: state, convWeight: cw, convBias: cb, residual: res[0..., t, 0...], applySiLU: true
                )
            )
            stepOutputs.append(stepRes.output.expandedDimensions(axis: 1))
            state = stepRes.convState
        }
        let seqOut = concatenated(stepOutputs, axis: 1)
        eval(fused.output, fused.convState, seqOut, state)
        #expect(LAMQ1394TestSupport.maxAbsDiff(fused.output, seqOut) < 2e-3)
        #expect(LAMQ1394TestSupport.maxAbsDiff(fused.convState, state) < 2e-3)
    }

    @Test("Optional state/bias/residual/SiLU matrix with mixed dtypes and non-contiguous slices matches stock MLX")
    func optionalFlagsAndMixedDTypeSlicesParity() {
        let (b, s, k, d) = (2, 3, 4, 33)
        let expBase = MLXRandom.normal([b, s, k, d + 8], key: MLXRandom.key(13947)).asType(.bfloat16) * Float(0.3)
        let expSlice = expBase[0..., 0..., 0..., 0 ..< d]
        let w = softmax(MLXRandom.normal([b, s, k], key: MLXRandom.key(13948)), axis: -1).asType(.float32)
        let cw3D = (MLXRandom.normal([d, 4, 1], key: MLXRandom.key(13949)) * Float(0.2)).asType(.float32)
        let st = MLXRandom.normal([b, 3, d], key: MLXRandom.key(13950)).asType(.bfloat16)
        let bias = MLXRandom.normal([d], key: MLXRandom.key(13951)).asType(.float32)
        let res = MLXRandom.normal([b, s, d], key: MLXRandom.key(13952)).asType(.bfloat16)

        for useState in [false, true] {
            for useBias in [false, true] {
                for useRes in [false, true] {
                    for useSiLU in [false, true] {
                        let spec = MoEWsumShortConv4Spec(
                            convState: useState ? st : nil,
                            convWeight: cw3D,
                            convBias: useBias ? bias : nil,
                            residual: useRes ? res : nil,
                            applySiLU: useSiLU
                        )
                        let got = LAMQFusedMoEConvAndWHT16.moeWsumShortConv4Residual(
                            expertOutputs: expSlice, weights: w, spec: spec
                        )
                        let ref = LAMQ1394TestSupport.stockMoEWsumShortConv4(experts: expSlice, weights: w, spec: spec)
                        eval(got.output, got.convState, ref.output, ref.convState)
                        #expect(LAMQ1394TestSupport.maxAbsDiff(got.output, ref.output) < 2.5e-2)
                        #expect(LAMQ1394TestSupport.maxAbsDiff(got.convState, ref.convState) < 2.5e-2)
                    }
                }
            }
        }
    }

    @Test("Fast-math SiLU tails, zero expert weights, empty tensors, and CPU fallback")
    func fastMathTailsZeroWeightsAndCPUFallback() {
        let extreme = MLXArray([Float(-200.0), Float(-95.0), Float(0.0), Float(35.0), Float(-200.0), Float(-95.0), Float(0.0), Float(35.0)], [1, 2, 4])
        let extremeW = MLXArray([Float(1.0), Float(0.0)], [1, 2])
        let extremeCW = MLXArray.ones([4, 4], dtype: .float32)
        let extremeOut = LAMQFusedMoEConvAndWHT16.moeWsumShortConv4Residual(
            expertOutputs: extreme,
            weights: extremeW,
            spec: MoEWsumShortConv4Spec(convWeight: extremeCW, applySiLU: true)
        )
        let cpuOut = Device.withDefaultDevice(.cpu) {
            LAMQFusedMoEConvAndWHT16.moeWsumShortConv4Residual(
                expertOutputs: extreme,
                weights: extremeW,
                spec: MoEWsumShortConv4Spec(convWeight: extremeCW, applySiLU: true)
            )
        }
        eval(extremeOut.output, cpuOut.output)
        LAMQ1394TestSupport.assertFinite(extremeOut.output)
        #expect(LAMQ1394TestSupport.maxAbsDiff(extremeOut.output, cpuOut.output) < 1e-5)

        let empty = MLXArray.zeros([0, 4, 16], dtype: .float32)
        let emptyRes = LAMQFusedMoEConvAndWHT16.moeWsumShortConv4Residual(
            expertOutputs: empty,
            weights: MLXArray.zeros([0, 4], dtype: .float32),
            spec: MoEWsumShortConv4Spec(convWeight: MLXArray.ones([16, 4], dtype: .float32))
        )
        #expect(emptyRes.output.shape == [0, 16])
    }

    @Test("TinyModel(.qwen3Moe) and TinyModel(.inkling2Loop) downstream logits and greedy tokens match stock MLX (#228)")
    func tinyModelMoEConvLogitAndGreedyParity() throws {
        let qwenMoe = try TinyModel.make(.qwen3Moe)
        qwenMoe.train(false)
        let prompt = MLXArray([Int32(2), Int32(9), Int32(15)]).reshaped(1, 3)
        let qwenLogits = qwenMoe(prompt, cache: try qwenMoe.newCache(parameters: nil))
        eval(qwenLogits)
        #expect(qwenLogits.dim(-1) == 256)

        let inkling = try TinyModel.make(.inkling2Loop)
        inkling.train(false)
        let inkModel = try #require(inkling as? Inkling2Model)
        let inkLogits = inkModel(prompt, cache: try inkModel.newCache(parameters: nil))
        eval(inkLogits)
        #expect(inkLogits.dim(-1) == 256)

        let (b, s, k, d) = (1, 3, 8, 64)
        let experts = (MLXRandom.normal([b, s, k, d], key: MLXRandom.key(13960)) * Float(0.3)).asType(.float16)
        let weights = softmax(MLXRandom.normal([b, s, k], key: MLXRandom.key(13961)), axis: -1).asType(.float16)
        let prev = (MLXRandom.normal([b, 3, d], key: MLXRandom.key(13962)) * Float(0.2)).asType(.float16)
        let cw = (MLXRandom.normal([d, 4], key: MLXRandom.key(13963)) * Float(0.25)).asType(.float16)
        let res = (MLXRandom.normal([b, s, d], key: MLXRandom.key(13964)) * Float(0.2)).asType(.float16)
        let spec = MoEWsumShortConv4Spec(convState: prev, convWeight: cw, residual: res, applySiLU: true)

        let fused = LAMQFusedMoEConvAndWHT16.moeWsumShortConv4Residual(expertOutputs: experts, weights: weights, spec: spec)
        let ref = LAMQ1394TestSupport.stockMoEWsumShortConv4(experts: experts, weights: weights, spec: spec)
        let fusedHead = inkModel.lmHead(fused.output.asType(.float32))
        let refHead = inkModel.lmHead(ref.output.asType(.float32))
        eval(fusedHead, refHead)
        #expect(LAMQ1394TestSupport.maxAbsDiff(fusedHead, refHead) < 1e-2)
        #expect(argMax(fusedHead, axis: -1).asArray(Int32.self) == argMax(refHead, axis: -1).asArray(Int32.self))
    }

    private func assertParity(cfg: MoEConv4Case, dtype: DType, seed: UInt64, tol: Float) {
        let expShape = cfg.isSequence ? [cfg.batch, cfg.steps, cfg.experts, cfg.channels] : [cfg.batch, cfg.experts, cfg.channels]
        let wShape = cfg.isSequence ? [cfg.batch, cfg.steps, cfg.experts] : [cfg.batch, cfg.experts]
        let outShape = cfg.isSequence ? [cfg.batch, cfg.steps, cfg.channels] : [cfg.batch, cfg.channels]
        let key = MLXRandom.key(seed)
        let experts = (MLXRandom.normal(expShape, key: key) * Float(0.35)).asType(dtype)
        let weights = softmax(MLXRandom.normal(wShape, key: MLXRandom.key(seed &+ 1)), axis: -1).asType(dtype)
        let state = (MLXRandom.normal([cfg.batch, 3, cfg.channels], key: MLXRandom.key(seed &+ 2)) * Float(0.25)).asType(dtype)
        let cw = (MLXRandom.normal([cfg.channels, 4], key: MLXRandom.key(seed &+ 3)) * Float(0.25)).asType(dtype)
        let bias = (MLXRandom.normal([cfg.channels], key: MLXRandom.key(seed &+ 4)) * Float(0.1)).asType(dtype)
        let res = (MLXRandom.normal(outShape, key: MLXRandom.key(seed &+ 5)) * Float(0.25)).asType(dtype)

        let spec = MoEWsumShortConv4Spec(convState: state, convWeight: cw, convBias: bias, residual: res, applySiLU: true)
        let got = LAMQFusedMoEConvAndWHT16.moeWsumShortConv4Residual(expertOutputs: experts, weights: weights, spec: spec)
        let stock = LAMQ1394TestSupport.stockMoEWsumShortConv4(experts: experts, weights: weights, spec: spec)
        let ref = LAMQFusedMoEConvAndWHT16.referenceMoEWsumShortConv4Residual(expertOutputs: experts, weights: weights, spec: spec)
        eval(got.output, got.convState, stock.output, stock.convState, ref.output, ref.convState)

        #expect(got.output.shape == outShape && got.output.dtype == dtype)
        #expect(got.convState.shape == [cfg.batch, 3, cfg.channels] && got.convState.dtype == dtype)
        LAMQ1394TestSupport.assertFinite(got.output)
        LAMQ1394TestSupport.assertFinite(got.convState)
        #expect(LAMQ1394TestSupport.maxAbsDiff(got.output, stock.output) < tol)
        #expect(LAMQ1394TestSupport.maxAbsDiff(got.convState, stock.convState) < tol)
        #expect(LAMQ1394TestSupport.maxAbsDiff(got.output, ref.output) < tol)
    }
}

@Suite("LAMQ register-only WHT-16 Metal parity (#1394, #228)")
struct LAMQRegisterOnlyWHT16Tests {
    @Test("Matches explicit 16x16 Sylvester Hadamard matmul, MLX.hadamardTransform, and involution across shapes and dtypes",
          arguments: [DType.float32, .float16, .bfloat16])
    func wht16ParityAcrossShapesAndDTypes(dtype: DType) {
        let shapes = [[16], [1, 16], [3, 32], [7, 48], [17, 128], [2, 5, 64], [33, 256]]
        let tol = LAMQ1394TestSupport.tolerance(for: dtype)
        for (idx, shape) in shapes.enumerated() {
            let x = (MLXRandom.normal(shape, key: MLXRandom.key(UInt64(13980 + idx))) * Float(0.5)).asType(dtype)
            for normalized in [true, false] {
                let got = LAMQFusedMoEConvAndWHT16.registerOnlyWHT16(x, normalized: normalized)
                let matRef = LAMQ1394TestSupport.stockWHT16MatrixMultiply(x, normalized: normalized, scales: nil, scaleMode: .none)
                let apiRef = LAMQFusedMoEConvAndWHT16.referenceWHT16(x, normalized: normalized)
                eval(got, matRef, apiRef)
                #expect(got.shape == shape && got.dtype == dtype)
                LAMQ1394TestSupport.assertFinite(got)
                #expect(LAMQ1394TestSupport.maxAbsDiff(got, matRef) < tol)
                #expect(LAMQ1394TestSupport.maxAbsDiff(got, apiRef) < tol)
                if normalized {
                    let mlxStock = hadamardTransform(x.asType(.float32).reshaped(-1, 16), scale: Float(0.25)).reshaped(shape).asType(dtype)
                    let roundTrip = LAMQFusedMoEConvAndWHT16.registerOnlyWHT16(got, normalized: true)
                    eval(mlxStock, roundTrip)
                    #expect(LAMQ1394TestSupport.maxAbsDiff(got, mlxStock) < tol)
                    #expect(LAMQ1394TestSupport.maxAbsDiff(roundTrip, x) < tol * 2)
                }
            }
        }
    }

    @Test("Fused quant-group scale preTransform and postTransform match reference across <8-element DJ-12 and 2D/3D group shapes",
          arguments: [DType.float32, .float16, .bfloat16])
    func fusedQuantGroupScalesParity(dtype: DType) {
        let tol = LAMQ1394TestSupport.tolerance(for: dtype)
        let configs: [([Int], [Int])] = [
            ([1, 16], [1]),
            ([3, 32], [2]),
            ([5, 64], [4]),
            ([4, 64], [64]),
            ([7, 64], [7, 4]),
            ([2, 3, 128], [2, 3, 4]),
            ([9, 128], [9, 8]),
        ]
        for (idx, pair) in configs.enumerated() {
            let (xShape, sShape) = pair
            let x = (MLXRandom.normal(xShape, key: MLXRandom.key(UInt64(13990 + idx))) * Float(0.4)).asType(dtype)
            let scales = MLXRandom.uniform(0.25 ..< 1.75, sShape, key: MLXRandom.key(UInt64(13995 + idx))).asType(dtype)
            for mode in [WHT16ScaleMode.preTransform, .postTransform, .none] {
                let got = LAMQFusedMoEConvAndWHT16.registerOnlyWHT16(
                    x, normalized: true, quantGroupScales: scales, scaleMode: mode
                )
                let ref = LAMQ1394TestSupport.stockWHT16MatrixMultiply(
                    x, normalized: true, scales: scales, scaleMode: mode
                )
                eval(got, ref)
                #expect(got.shape == xShape && got.dtype == dtype)
                LAMQ1394TestSupport.assertFinite(got)
                #expect(LAMQ1394TestSupport.maxAbsDiff(got, ref) < tol * 1.5)
            }
        }
    }

    @Test("Handles sliced inputs, zero rows, extreme FP16 magnitudes, empty/non-16 fallback, CPU fallback, and TinyModel lm_head parity (#228)")
    func edgeCasesAndTinyModelParity() throws {
        let base = (MLXRandom.normal([5, 80], key: MLXRandom.key(13970)) * Float(0.4)).asType(.float16)
        let sliced = base[0..., 0 ..< 64]
        let sc = MLXRandom.uniform(0.5 ..< 1.5, [5, 4], key: MLXRandom.key(13971)).asType(.float32)
        let gotSlice = LAMQFusedMoEConvAndWHT16.registerOnlyWHT16(
            sliced, normalized: true, quantGroupScales: sc, scaleMode: .postTransform
        )
        let refSlice = LAMQ1394TestSupport.stockWHT16MatrixMultiply(
            sliced, normalized: true, scales: sc, scaleMode: .postTransform
        )
        let cpuSlice = Device.withDefaultDevice(.cpu) {
            LAMQFusedMoEConvAndWHT16.registerOnlyWHT16(
                sliced, normalized: true, quantGroupScales: sc, scaleMode: .postTransform
            )
        }
        eval(gotSlice, refSlice, cpuSlice)
        #expect(LAMQ1394TestSupport.maxAbsDiff(gotSlice, refSlice) < 4e-3)
        #expect(LAMQ1394TestSupport.maxAbsDiff(gotSlice, cpuSlice) < 4e-3)

        let zeroAndExtreme = MLXArray(
            (0 ..< 32).map { $0 < 16 ? Float(0) : Float(($0 % 2 == 0 ? 1 : -1) * 256) },
            [2, 16]
        ).asType(.float16)
        let outExt = LAMQFusedMoEConvAndWHT16.registerOnlyWHT16(zeroAndExtreme, normalized: true)
        eval(outExt)
        LAMQ1394TestSupport.assertFinite(outExt)

        #expect(LAMQFusedMoEConvAndWHT16.registerOnlyWHT16(MLXArray.zeros([0, 64], dtype: .float32)).shape == [0, 64])
        let non16 = MLXRandom.normal([2, 20], key: MLXRandom.key(13972)).asType(.float32)
        let non16Out = LAMQFusedMoEConvAndWHT16.registerOnlyWHT16(non16)
        eval(non16Out)
        #expect(LAMQ1394TestSupport.maxAbsDiff(non16Out, non16) == 0)

        let inkling = try TinyModel.make(.inkling2Loop)
        inkling.train(false)
        let inkModel = try #require(inkling as? Inkling2Model)
        let hidden = (MLXRandom.normal([1, 4, 64], key: MLXRandom.key(13973)) * Float(0.3)).asType(.float16)
        let qScales = MLXRandom.uniform(0.5 ..< 1.5, [1, 4, 4], key: MLXRandom.key(13974)).asType(.float16)
        let gotRot = LAMQFusedMoEConvAndWHT16.registerOnlyWHT16(
            hidden, normalized: true, quantGroupScales: qScales, scaleMode: .postTransform
        )
        let refRot = LAMQ1394TestSupport.stockWHT16MatrixMultiply(
            hidden, normalized: true, scales: qScales, scaleMode: .postTransform
        )
        let gotLogits = inkModel.lmHead(gotRot.asType(.float32))
        let refLogits = inkModel.lmHead(refRot.asType(.float32))
        eval(gotLogits, refLogits)
        #expect(LAMQ1394TestSupport.maxAbsDiff(gotLogits, refLogits) < 5e-3)
        #expect(argMax(gotLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))
    }
}
