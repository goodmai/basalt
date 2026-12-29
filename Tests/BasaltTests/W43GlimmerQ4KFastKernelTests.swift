import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum W43Q4KFixture {
    static let rowCounts = [1, 2, 3, 4, 5, 8, 9, 12, 16, 17, 32]
    static let nDims = [1, 3, 15, 16, 17, 33, 256, 512]
    static let kDims = [256, 512, 1024]

    static func makeInput(rows: Int, columns: Int, dtype: DType, seed: Int) -> MLXArray {
        let values = (0 ..< rows * columns).map { idx in
            let mixed = ((idx &* 19 &+ seed &* 37 &+ idx / 5) % 31) - 15
            return Float(mixed) / 128.0
        }
        return MLXArray(values, [rows, columns]).asType(dtype)
    }

    static func makeUnitScaleQ4KBytes(outputs: Int, columns: Int) -> [UInt8] {
        let blocksPerRow = columns / 256
        var block = [UInt8](repeating: 0, count: 144)
        let dBits = Float16(1.0 / 256.0).bitPattern
        block[0] = UInt8(dBits & 0xFF)
        block[1] = UInt8(dBits >> 8)
        for i in 4 ..< 8 { block[i] = 1 }
        for i in 12 ..< 16 { block[i] = 0x01 }
        for i in 16 ..< 144 { block[i] = 0x11 }
        var out: [UInt8] = []
        out.reserveCapacity(outputs * blocksPerRow * 144)
        for _ in 0 ..< (outputs * blocksPerRow) {
            out.append(contentsOf: block)
        }
        return out
    }

    static func checkParity(
        actual: MLXArray,
        reference: MLXArray,
        dtype: DType,
        label: String
    ) {
        let act = actual.asType(.float32)
        let ref = reference.asType(.float32)
        eval(act, ref)
        #expect(isFinite(act).all().item(Bool.self), "\(label) produced non-finite output")
        let tolerance: Float = switch dtype {
        case .float32: 5e-5
        case .float16: 8e-4
        default: 5e-3
        }
        let err = (abs(act - ref) / (1 + abs(ref))).max().item(Float.self)
        #expect(err <= tolerance, "\(label) err=\(err) > \(tolerance)")
    }

    static func expectQ4KTelemetry(
        _ telemetry: GGUFGlimmerTelemetry,
        registry: NativeKernelStatusRegistry,
        rows: Int,
        outputs: Int
    ) throws {
        guard Device.defaultDevice() == .gpu else { return }
        if rows <= 16 {
            #expect(telemetry.q4KVerifyHits == 1 && telemetry.fallbackHits == 0)
            if GGUFGlimmerFastKernels.isApple9OrNewer() {
                let paired = rows <= 2 && GGUFGlimmerFastKernels.supportsPairedDecode
                let expectedReg = !paired && (rows <= 4 || (rows <= 8 && outputs <= 256))
                let expectedMat = !paired && !expectedReg
                #expect(telemetry.q4KPairedDecodeHits == (paired && rows == 1 ? 1 : 0))
                #expect(telemetry.q4KPairedVerifyHits == (paired && rows == 2 ? 1 : 0))
                #expect(telemetry.q4KRegisterHits == (expectedReg ? 1 : 0))
                #expect(telemetry.q4KMatrixHits == (expectedMat ? 1 : 0))
            }
            let entry = try #require(registry.snapshot().kernels.first)
            #expect(entry.category == "gguf" && entry.uses64BitOffsets && entry.hitCount == 1)
        } else if GGUFGlimmerFastKernels.isApple9OrNewer() {
            #expect(telemetry.apple9PrefillHits == 1 && telemetry.fallbackHits == 0)
            let entry = try #require(registry.snapshot().kernels.first)
            #expect(entry.category == "gguf" && entry.uses64BitOffsets && entry.hitCount == 1)
        } else {
            #expect(telemetry.fallbackHits == 1)
            #expect(telemetry.q4KVerifyHits == 0 && telemetry.apple9PrefillHits == 0)
            #expect(registry.snapshot().kernels.isEmpty)
        }
    }

    static func checkQ4KRows(_ xFull: MLXArray, outputs n: Int, rows: [Int]) throws {
        let k = xFull.dim(1)
        let bytes = GGUFKernelTests.blocks(.q4K, count: n * (k / 256), seed: UInt64(k * 97 + n), scale: 0.004)
        let packed = GGUFKernelTests.packed(bytes, rows: n)
        let refFull = GGUFKernels.matmul(xFull.asType(.float32), packed, type: .q4K, columns: k)
        for m in rows {
            let x = xFull[0 ..< m, 0...]
            let registry = NativeKernelStatusRegistry()
            let (actual, telemetry) = GGUFGlimmerFastKernels.withTelemetryScope(registry: registry) {
                GGUFGlimmerFastKernels.linear(x, packed: packed, type: .q4K)
            }
            try #require(actual.shape == [m, n] && actual.dtype == x.dtype)
            try expectQ4KTelemetry(telemetry, registry: registry, rows: m, outputs: n)
            let label = "q4K \(x.dtype) M=\(m) N=\(n) K=\(k)"
            if m > 16 && !GGUFGlimmerFastKernels.isApple9OrNewer() {
                let weights = GGUFKernels.dequantize(packed, type: .q4K, columns: k, dtype: x.dtype)
                let native = MLX.matmul(x, weights.T)
                #expect(isFinite(actual).all().item(Bool.self), "\(label) non-finite fallback")
                #expect((actual .== native).all().item(Bool.self), "\(label) native fallback")
            } else {
                checkParity(actual: actual, reference: refFull[0 ..< m, 0...], dtype: x.dtype, label: label)
            }
        }
    }

    static func referenceConfidences(
        tokens: MLXArray,
        localIndices: MLXArray?,
        logits: MLXArray,
        globalToLocal: MLXArray?
    ) -> [Float] {
        guard logits.size > 0, tokens.size > 0 else { return [] }
        let rows2D = logits.ndim >= 3 ? logits[0] : (logits.ndim == 2 ? logits : logits.reshaped(1, -1))
        let count = min(rows2D.dim(0), tokens.flattened().size)
        guard count > 0 else { return [] }
        let f32 = rows2D[0 ..< count, 0...].asType(.float32)
        let shifted = f32 - MLX.max(f32, axis: -1, keepDims: true)
        let denom = MLX.sum(MLX.exp(shifted), axis: -1)
        let localIdx: MLXArray
        if let localIndices {
            localIdx = localIndices.flattened()[0 ..< count].asType(.int32)
        } else if let globalToLocal {
            let flat = tokens.flattened()[0 ..< count].asType(.int32)
            let inRange = (flat .>= Int32(0)) .&& (flat .< Int32(globalToLocal.dim(0)))
            let mapped = globalToLocal.take(MLX.where(inRange, flat, MLXArray(Int32(0))), axis: 0).asType(.int32)
            localIdx = MLX.where(inRange, mapped, MLXArray(Int32(-1)))
        } else {
            localIdx = tokens.flattened()[0 ..< count].asType(.int32)
        }
        let valid = (localIdx .>= Int32(0)) .&& (localIdx .< Int32(rows2D.dim(1)))
        let safeIdx = MLX.where(valid, localIdx, MLXArray(Int32(0))).reshaped(count, 1)
        let gathered = MLX.exp(takeAlong(shifted, safeIdx, axis: -1).reshaped(count)) / denom
        let masked = MLX.where(valid, gathered, MLXArray(Float(0.0)))
        eval(masked)
        return masked.asArray(Float.self).map { $0.isFinite ? min(max($0, 0.0), 1.0) : 0.0 }
    }
}

@Suite("Wave 43 Glimmer Q4_K zero-meta coalesced decode/verify kernels and DFlash confidence parity (#1790, #228)", .serialized)
struct W43GlimmerQ4KFastKernelTests {
    @Test(
        "Q4_K zero-meta decode, verify, and prefill match stock GGUFKernels.matmul across M=1..32, N=1..512, K=256..1024, and f16/bf16/f32 (#228)",
        arguments: [DType.float16, .bfloat16, .float32]
    )
    func q4KZeroMetaParityMatrix(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        for k in W43Q4KFixture.kDims {
            let outputsList = k == 256 ? W43Q4KFixture.nDims : [1, 17, 33, 256, 512]
            let xFull = W43Q4KFixture.makeInput(rows: 32, columns: k, dtype: dtype, seed: k)
            for n in outputsList {
                try W43Q4KFixture.checkQ4KRows(xFull, outputs: n, rows: W43Q4KFixture.rowCounts)
            }
        }
    }

    @Test("Extreme BF16 magnitudes above FP16 max (70000 and -120000) never clamp across M=1..16 Q4_K decode and verify (#1790, #228)")
    func extremeBF16MagnitudesAvoidFP16Clamping() throws {
        let outputs = 260
        let columns = 256
        let bytes = W43Q4KFixture.makeUnitScaleQ4KBytes(outputs: outputs, columns: columns)
        let packed = GGUFKernelTests.packed(bytes, rows: outputs)
        let dense = GGUFKernelTests.dense(bytes, .q4K, rows: outputs, columns: columns)
        for magnitude in [Float(70_000.0), Float(-120_000.0)] {
            for m in [1, 2, 3, 4, 5, 8, 9, 12, 16] {
                let x = MLXArray.full([m, columns], values: MLXArray(magnitude)).asType(.bfloat16)
                let refCPU = MLX.matmul(x.asType(.float32), dense.T)
                let refStock = GGUFKernels.matmul(x, packed, type: .q4K, columns: columns)
                let (actual, telemetry) = GGUFGlimmerFastKernels.withTelemetryScope {
                    GGUFGlimmerFastKernels.linear(x, packed: packed, type: .q4K)
                }
                #expect(actual.shape == [m, outputs] && actual.dtype == .bfloat16)
                let actF32 = actual.asType(.float32)
                eval(actF32, refCPU, refStock)
                #expect(isFinite(actF32).all().item(Bool.self))
                #expect(abs(actF32).min().item(Float.self) > 69_000.0)
                W43Q4KFixture.checkParity(
                    actual: actual,
                    reference: refCPU,
                    dtype: .bfloat16,
                    label: "extreme bf16 mag=\(magnitude) M=\(m)"
                )
                W43Q4KFixture.checkParity(
                    actual: actual,
                    reference: refStock,
                    dtype: .bfloat16,
                    label: "extreme bf16 vs stock mag=\(magnitude) M=\(m)"
                )
                if Device.defaultDevice() == .gpu, GGUFGlimmerFastKernels.isApple9OrNewer(), m >= 5 {
                    #expect(telemetry.q4KMatrixHits == 1 && telemetry.fallbackHits == 0)
                }
            }
        }
    }

    @Test("Mixed dynamic range BF16 rows with large cancellation ([1e-4, 120000, -70000, -50000]) preserve parity across M=1,3,5,8,16 (#1790, #228)")
    func mixedDynamicRangeBF16CancellationParity() throws {
        let outputs = 260
        let columns = 256
        let bytes = W43Q4KFixture.makeUnitScaleQ4KBytes(outputs: outputs, columns: columns)
        let packed = GGUFKernelTests.packed(bytes, rows: outputs)
        let dense = GGUFKernelTests.dense(bytes, .q4K, rows: outputs, columns: columns)
        var rowVals = [Float](repeating: 0.0, count: columns)
        rowVals[0] = 1e-4
        rowVals[1] = 120_000.0
        rowVals[2] = -70_000.0
        rowVals[3] = -50_000.0
        rowVals[64] = 120_000.0
        rowVals[65] = -70_000.0
        rowVals[66] = 1e-4
        for m in [1, 3, 5, 8, 16] {
            var flat: [Float] = []
            flat.reserveCapacity(m * columns)
            for _ in 0 ..< m { flat.append(contentsOf: rowVals) }
            let x = MLXArray(flat, [m, columns]).asType(.bfloat16)
            let refCPU = MLX.matmul(x.asType(.float32), dense.T)
            let actual = GGUFGlimmerFastKernels.linear(x, packed: packed, type: .q4K)
            W43Q4KFixture.checkParity(
                actual: actual,
                reference: refCPU,
                dtype: .bfloat16,
                label: "mixed cancellation M=\(m)"
            )
        }
    }

    @Test("TinyModel MuseGlimmer30BScale with native Q4_K weights matches M=1 sequential decode against M=2,4,8,16 batch logits and greedy token IDs (#1790, #228)")
    func tinyMuseGlimmerSequentialVsBatchQ4KParity() throws {
        let model = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        model.train(false)
        var entries: [String: GGUFNativeLoader.Entry] = [:]
        var packed: [(String, MLXArray)] = []
        for (path, module) in model.leafModules().flattened().sorted(by: { $0.0 < $1.0 }) {
            guard let linear = module as? Linear else { continue }
            let (rows, cols) = (linear.weight.dim(0), linear.weight.dim(1))
            guard cols.isMultiple(of: 256) else { continue }
            let encoded = [UInt8](try GGUFKQuantEncoderCore.encode(contiguous(linear.weight.asType(.float32)).asArray(Float.self), as: .q4K))
            entries[path] = GGUFNativeLoader.Entry(type: GGMLType.q4K.name, dtype: "\(linear.weight.dtype)")
            packed.append((path + ".weight", GGUFKernelTests.packed(encoded, rows: rows)))
        }
        #expect(entries.count >= 16)
        try GGUFNativeLoader.install(entries, in: model)
        try model.update(parameters: .unflattened(packed), verify: [.noUnusedKeys, .shapeMismatch])
        model.invalidateCompiledTraces()
        eval(model)

        let sequence: [Int32] = (0 ..< 16).map { Int32((7 + 13 * $0) % 256) }
        let seqCache = try model.newCache(parameters: nil)
        var stepLogits: [MLXArray] = []
        stepLogits.reserveCapacity(sequence.count)
        let (_, seqTel) = GGUFGlimmerFastKernels.withTelemetryScope {
            for tok in sequence {
                stepLogits.append(model(MLXArray([tok]).reshaped(1, 1), cache: seqCache))
            }
        }
        let sequential = concatenated(stepLogits, axis: 1)
        eval(sequential)
        if Device.defaultDevice() == .gpu, GGUFGlimmerFastKernels.supportsPairedDecode {
            #expect(seqTel.q4KPairedDecodeHits > 0 && seqTel.fallbackHits == 0)
        }

        for width in [2, 4, 8, 16] {
            let batchInput = MLXArray(Array(sequence.prefix(width))).reshaped(1, width)
            let batchCache = try model.newCache(parameters: nil)
            let (batchLogits, batchTel) = GGUFGlimmerFastKernels.withTelemetryScope {
                model(batchInput, cache: batchCache)
            }
            let expected = sequential[0..., 0 ..< width, 0...]
            eval(batchLogits, expected)
            #expect(batchLogits.shape == expected.shape)
            let maxDiff = abs(batchLogits.asType(.float32) - expected.asType(.float32)).max().item(Float.self)
            #expect(maxDiff < 5e-3, "MuseGlimmer Q4_K M=\(width) maxDiff=\(maxDiff)")
            #expect((batchLogits.argMax(axis: -1) .== expected.argMax(axis: -1)).all().item(Bool.self))
            if Device.defaultDevice() == .gpu, GGUFGlimmerFastKernels.isApple9OrNewer() {
                #expect(batchTel.q4KVerifyHits > 0 && batchTel.fallbackHits == 0)
                if width == 2, GGUFGlimmerFastKernels.supportsPairedDecode {
                    #expect(batchTel.q4KPairedVerifyHits > 0)
                } else if width == 4 {
                    #expect(batchTel.q4KRegisterHits > 0)
                } else if width >= 8 {
                    #expect(batchTel.q4KMatrixHits > 0)
                }
            }
        }
    }

    @Test("Q4_K zero-meta path handles 1-byte unaligned slices, transposed non-contiguous inputs, and CPU fallback (#1790, #228)")
    func unalignedSlicesNonContiguousInputsAndCPUFallback() throws {
        let outputs = 259
        let columns = 512
        let bytes = GGUFKernelTests.blocks(.q4K, count: outputs * 2, seed: 431790, scale: 0.004)
        let unaligned = MLXArray([UInt8(0)] + bytes)[1...].reshaped(outputs, -1)
        let dense = GGUFKernelTests.dense(bytes, .q4K, rows: outputs, columns: columns)
        let xT = W43Q4KFixture.makeInput(rows: columns, columns: 65, dtype: .bfloat16, seed: 43).transposed(1, 0)
        for m in [1, 2, 4, 8, 16, 17, 33, 65] {
            let x = xT[0 ..< m, 0...]
            let ref = MLX.matmul(x.asType(.float32), dense.T)
            let registry = NativeKernelStatusRegistry()
            let (actual, telemetry) = GGUFGlimmerFastKernels.withTelemetryScope(registry: registry) {
                GGUFGlimmerFastKernels.linear(x, packed: unaligned, type: .q4K)
            }
            try #require(actual.shape == [m, outputs] && actual.dtype == .bfloat16)
            W43Q4KFixture.checkParity(actual: actual, reference: ref, dtype: .bfloat16, label: "unaligned M=\(m)")
            try W43Q4KFixture.expectQ4KTelemetry(telemetry, registry: registry, rows: m, outputs: outputs)
        }
        let x8 = xT[0 ..< 8, 0...]
        let ref8 = MLX.matmul(x8.asType(.float32), dense.T)
        let (cpuOut, cpuTel) = GGUFGlimmerFastKernels.withTelemetryScope {
            Device.withDefaultDevice(.cpu) {
                GGUFGlimmerFastKernels.linear(x8, packed: unaligned, type: .q4K)
            }
        }
        #expect(cpuTel.fallbackHits >= 1 && cpuTel.q4KMatrixHits == 0)
        W43Q4KFixture.checkParity(actual: cpuOut, reference: ref8, dtype: .bfloat16, label: "cpu fallback M=8")
    }
}

extension W43GlimmerQ4KFastKernelTests {
    @Test("Q4_K verify and prefill preserve exact BF16 cancellation and finite products beyond half weight range",
          arguments: [DType.float16, .bfloat16, .float32])
    func verifyAndPrefillPreserveFP32Tiles(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu, GGUFGlimmerFastKernels.isApple9OrNewer() else { return }
        let outputs = 260
        let columns = 256
        var block = [UInt8](repeating: 0, count: 144)
        let bits = Float16(128).bitPattern
        block[0] = UInt8(truncatingIfNeeded: bits)
        block[1] = UInt8(bits >> 8)
        block[4] = 63
        block[16] = 15
        let wide = Array(Array(repeating: block, count: outputs).joined())
        let unit = W43Q4KFixture.makeUnitScaleQ4KBytes(outputs: outputs, columns: columns)
        for cancellation in [false, true] where !cancellation || dtype != .float16 {
            let bytes = cancellation ? unit : wide
            let packed = GGUFKernelTests.packed(bytes, rows: outputs)
            let dense = GGUFKernelTests.dense(bytes, .q4K, rows: outputs, columns: columns)
            var values = [Float](repeating: 0, count: 65 * columns)
            for row in 0 ..< 65 {
                let start = row * columns
                if cancellation && [0, 16, 32, 63].contains(row) {
                    values[start] = 119_808
                    values[start + 1] = -1_024
                    values[start + 2] = -118_784
                } else {
                    values[start] = Float(row + 1) / 256
                }
            }
            let input = MLXArray(values, [65, columns]).asType(dtype)
            let reference = MLX.matmul(input.asType(.float32), dense.T)
            try #require(reference[0, 0].item(Float.self) == (cancellation ? 0 : 472.5))
            for m in [5, 8, 9, 16, 17, 31, 32, 33, 65] {
                let x = input[0 ..< m, 0...]
                let (actual, telemetry) = GGUFGlimmerFastKernels.withTelemetryScope(registry: NativeKernelStatusRegistry()) {
                    GGUFGlimmerFastKernels.linear(x, packed: packed, type: .q4K)
                }
                try #require(telemetry.q4KMatrixHits == (m <= 16 ? 1 : 0))
                try #require(telemetry.apple9PrefillHits == (m > 16 ? 1 : 0))
                try #require(actual.shape == [m, outputs] && actual.dtype == dtype)
                let expected = reference[0 ..< m, 0...].asType(dtype)
                #expect(isFinite(actual).all().item(Bool.self))
                #expect(abs(actual - expected).max().item(Float.self) == 0)
            }
        }
    }

    @Test("Draft confidence and trimming are invariant to a common logit offset",
          arguments: [DType.float32, .float16, .bfloat16])
    func draftConfidenceOffset(dtype: DType) throws {
        let logits = MLXArray([
            Float(0), -1, -24, -24,
            16, 15, -8, -8,
            128, 127, 104, 104,
            32_768, 32_768, 0, 0,
        ], [1, 4, 4]).asType(dtype)
        let tokens = MLXArray.zeros([1, 4], dtype: .int32)
        let actual = DFlashSidecarAdapter.selectedTokenConfidences(tokens: tokens, logits: logits)
        let expected = W43Q4KFixture.referenceConfidences(tokens: tokens, localIndices: nil, logits: logits, globalToLocal: nil)
        try #require(actual.count == 4 && expected.count == 4)
        for (probability, reference) in zip(actual, expected) {
            #expect(abs(probability - reference) <= 1e-5)
        }
        let policy = MTPDraftConfidencePolicy(minConfidence: 0.7, cumulative: false)
        #expect(policy.trimLength(stepProbabilities: actual) == 3)
    }

    @Test(
        "DFlashSidecarAdapter.selectedTokenConfidences via logSumExp matches explicit FP32 softmax across dtypes, shortlist maps, OOV, and non-finite logits (#1790)",
        arguments: [DType.float32, .float16, .bfloat16]
    )
    func selectedTokenConfidencesMatchesFP32Reference(dtype: DType) throws {
        let count = 8
        let vocab = 512
        let logits3D = (MLXRandom.normal([1, count, vocab], key: MLXRandom.key(431790)) * Float(2.0)).asType(dtype)
        let tokens = MLXArray([Int32(0), 17, 129, 255, 511, 42, 300, 7], [1, count])
        let actual = DFlashSidecarAdapter.selectedTokenConfidences(tokens: tokens, logits: logits3D)
        let expected = W43Q4KFixture.referenceConfidences(tokens: tokens, localIndices: nil, logits: logits3D, globalToLocal: nil)
        try #require(actual.count == count && expected.count == count)
        let tol: Float = 1e-5
        for i in 0 ..< count {
            #expect(actual[i].isFinite && actual[i] >= 0.0 && actual[i] <= 1.0)
            #expect(abs(actual[i] - expected[i]) <= tol, "\(dtype) row \(i): actual=\(actual[i]) expected=\(expected[i])")
        }

        let globalMap = MLXArray([Int32(-1), 0, -1, 5, 511, -1, 17, 999], [8])
        let globalTokens = MLXArray([Int32(1), 3, 4, 0, -2, 7, 99, 6], [1, count])
        let mappedActual = DFlashSidecarAdapter.selectedTokenConfidences(
            tokens: globalTokens,
            localIndices: nil,
            logits: logits3D,
            globalToLocal: globalMap
        )
        let mappedExpected = W43Q4KFixture.referenceConfidences(
            tokens: globalTokens,
            localIndices: nil,
            logits: logits3D,
            globalToLocal: globalMap
        )
        try #require(mappedActual.count == count && mappedExpected.count == count)
        for i in 0 ..< count {
            #expect(abs(mappedActual[i] - mappedExpected[i]) <= tol)
        }
        #expect(mappedActual[3] == 0.0 && mappedActual[4] == 0.0 && mappedActual[5] == 0.0 && mappedActual[6] == 0.0)

        let badLogits = MLXArray([Float.nan, 0.0, 1.0, Float.infinity, 0.0, 1.0, -Float.infinity, -Float.infinity, -Float.infinity], [1, 3, 3]).asType(dtype)
        let badTokens = MLXArray([Int32(0), 0, 1], [1, 3])
        let badConfs = DFlashSidecarAdapter.selectedTokenConfidences(tokens: badTokens, logits: badLogits)
        #expect(badConfs == [0.0, 0.0, 0.0])
        #expect(DFlashSidecarAdapter.selectedTokenConfidences(tokens: MLXArray.zeros([1, 0], dtype: .int32), logits: logits3D).isEmpty)
    }
}

extension W43GlimmerQ4KFastKernelTests {
    @Test(
        "Q4_K prefill without Apple9 uses the native weight dtype and records only a fallback",
        arguments: [DType.float16, .bfloat16, .float32]
    )
    func nativePrefillFallback(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let x = W43Q4KFixture.makeInput(rows: 17, columns: 1024, dtype: dtype, seed: 1024)
        try GGUFGlimmerFastKernels.$forceApple9Override.withValue(false) {
            try #require(!GGUFGlimmerFastKernels.isApple9OrNewer())
            try W43Q4KFixture.checkQ4KRows(x, outputs: 256, rows: [17])
        }
    }
}
