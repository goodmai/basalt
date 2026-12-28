import BasaltCore
@testable import BasaltInference
import MLX
import MLXLMCommon
import MLXNN
import Testing

private final class RowTableProbeLinear: Linear {
    private let wrapped: QuantizedLinear

    init(replacing layer: QuantizedLinear) {
        self.wrapped = layer
        super.init(weight: layer.weight, bias: layer.bias)
        freeze()
        train(false)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        SmallMAffineRowTableKernel.matmul(x, linear: wrapped)
    }
}

@Suite("SmallMAffineRowTableKernel parity and telemetry (#1790)", .serialized)
struct SmallMAffineRowTableKernelTests {
    static func makeWeights(
        outputs: Int,
        columns: Int,
        groupSize: Int,
        bits: Int,
        dtype: DType
    ) throws -> AffineQuantizedWeights {
        let seed = UInt64(outputs * 31 + columns * 17 + groupSize * 7 + bits * 3)
        let dense = MLXRandom.normal([outputs, columns], scale: 0.05, key: MLXRandom.key(seed)).asType(dtype)
        let (wq, scales, rawBiases) = MLX.quantized(dense, groupSize: groupSize, bits: bits, mode: .affine)
        let biases = try #require(rawBiases)
        eval(wq, scales, biases)
        return AffineQuantizedWeights(weight: wq, scales: scales, biases: biases, groupSize: groupSize, bits: bits)
    }

    static func makeInput(rows: Int, columns: Int, dtype: DType, seed: UInt64) -> MLXArray {
        let x = MLXRandom.normal([rows, columns], scale: 0.5, key: MLXRandom.key(seed)).asType(dtype)
        eval(x)
        return x
    }

    static func stockReference(_ x: MLXArray, weights: AffineQuantizedWeights) -> MLXArray {
        let base = MLX.quantizedMM(
            x,
            weights.weight,
            scales: weights.scales,
            biases: weights.biases,
            transpose: true,
            groupSize: weights.groupSize,
            bits: weights.bits,
            mode: .affine
        )
        return weights.bias.map { base + $0 } ?? base
    }

    static func scaledMaxError(_ actual: MLXArray, _ reference: MLXArray) -> Float {
        let a = actual.asType(.float32)
        let r = reference.asType(.float32)
        return (abs(a - r) / (Float(1.0) + abs(r))).max().item(Float.self)
    }

    static func tolerance(for dtype: DType) -> Float {
        switch dtype {
        case .float32: 1e-4
        case .float16: 2e-3
        default: 1.5e-2
        }
    }

    static func exactEqual(_ lhs: MLXArray, _ rhs: MLXArray) -> Bool {
        lhs.shape == rhs.shape && lhs.dtype == rhs.dtype && (lhs .== rhs).all().item(Bool.self)
    }

    @Test(
        "Matches stock MLX.quantizedMM across M=9..32, bits 4/6/8, groupSize 32/64/128, and BF16/FP16/FP32",
        arguments: [4, 6, 8].flatMap { bits in [32, 64, 128].map { (bits, $0) } },
        [DType.bfloat16, .float16, .float32]
    )
    func fullMatrixParityAgainstStock(quantization: (Int, Int), dtype: DType) throws {
        let (bits, groupSize) = quantization
        let outputs = 48
        let columns = 256
        let weights = try Self.makeWeights(outputs: outputs, columns: columns, groupSize: groupSize, bits: bits, dtype: dtype)
        let rowCounts = dtype == .float16 ? [9, 12, 16, 24] : [9, 12, 16, 24, 32]
        let expectFast = bits == 4 && groupSize == 64

        for rows in rowCounts {
            let x = Self.makeInput(rows: rows, columns: columns, dtype: dtype, seed: UInt64(179000 + rows * 13 + bits))
            let expected = Self.stockReference(x, weights: weights)
            let registry = NativeKernelStatusRegistry()
            let (actual, telemetry) = SmallMAffineRowTableKernel.withTelemetryScope(registry: registry) {
                SmallMAffineRowTableKernel.matmul(x, weights: weights)
            }
            eval(actual, expected)
            try #require(actual.shape == [rows, outputs] && actual.dtype == dtype)
            #expect(!isNaN(actual).any().item(Bool.self) && !isInf(actual).any().item(Bool.self))
            let err = Self.scaledMaxError(actual, expected)
            #expect(err <= Self.tolerance(for: dtype), "M=\(rows) bits=\(bits) g=\(groupSize) dtype=\(dtype) err=\(err)")

            if Device.defaultDevice() == .gpu {
                #expect(telemetry.fallbackHits == 0)
                #expect(telemetry.fastQ4G64Hits == (expectFast ? 1 : 0))
                #expect(telemetry.generalAffineHits == (expectFast ? 0 : 1))
                let entry = try #require(registry.snapshot().kernels.first { $0.name == SmallMAffineRowTableKernel.kernelStatusName })
                #expect(entry.uses64BitOffsets && entry.hitCount == 1 && entry.fallbackCount == 0 && entry.state == .loaded)
            }
        }
    }

    @Test(
        "General affine kernel instantiates and matches stock on non-fast Q4 g64 across all TB and dtypes",
        arguments: [DType.bfloat16, .float16, .float32]
    )
    func generalPathQ4G64TemplateCoverage(dtype: DType) throws {
        let weights = try Self.makeWeights(outputs: 17, columns: 64, groupSize: 64, bits: 4, dtype: dtype)
        let rowCounts = dtype == .float16 ? [9, 24] : [9, 24, 32]
        for rows in rowCounts {
            let x = Self.makeInput(rows: rows, columns: 64, dtype: dtype, seed: UInt64(179150 + rows))
            let expected = Self.stockReference(x, weights: weights)
            let (actual, telemetry) = SmallMAffineRowTableKernel.withTelemetryScope {
                SmallMAffineRowTableKernel.matmul(x, weights: weights)
            }
            eval(actual, expected)
            #expect(Self.scaledMaxError(actual, expected) <= Self.tolerance(for: dtype))
            if Device.defaultDevice() == .gpu {
                #expect(telemetry.generalAffineHits == 1 && telemetry.fastQ4G64Hits == 0 && telemetry.fallbackHits == 0)
            }
        }
    }
}

extension SmallMAffineRowTableKernelTests {
    @Test("Handles odd N, DJ-12 small buffers, non-64 K tail tiles, bias, 3D and non-contiguous slices")
    func oddShapesTailTilesSmallBuffersAndSlices() throws {
        for outputs in [1, 3, 7, 15, 17, 33, 65] {
            let weights = try Self.makeWeights(outputs: outputs, columns: 32, groupSize: 32, bits: 4, dtype: .float32)
            let x = Self.makeInput(rows: 9, columns: 32, dtype: .float32, seed: UInt64(179200 + outputs))
            let expected = Self.stockReference(x, weights: weights)
            let (actual, telemetry) = SmallMAffineRowTableKernel.withTelemetryScope {
                SmallMAffineRowTableKernel.matmul(x, weights: weights)
            }
            eval(actual, expected)
            #expect(Self.scaledMaxError(actual, expected) <= 1e-4)
            if Device.defaultDevice() == .gpu {
                #expect(telemetry.generalAffineHits == 1 && telemetry.fastQ4G64Hits == 0 && telemetry.fallbackHits == 0)
            }
        }

        for bits in [4, 6, 8] {
            let weights = try Self.makeWeights(outputs: 19, columns: 96, groupSize: 32, bits: bits, dtype: .bfloat16)
            let x = Self.makeInput(rows: 13, columns: 96, dtype: .bfloat16, seed: UInt64(179300 + bits))
            let expected = Self.stockReference(x, weights: weights)
            let (actual, telemetry) = SmallMAffineRowTableKernel.withTelemetryScope {
                SmallMAffineRowTableKernel.matmul(x, weights: weights)
            }
            eval(actual, expected)
            #expect(Self.scaledMaxError(actual, expected) <= 1.5e-2)
            if Device.defaultDevice() == .gpu {
                #expect(telemetry.generalAffineHits == 1 && telemetry.fallbackHits == 0)
            }
        }

        let base = try Self.makeWeights(outputs: 32, columns: 128, groupSize: 64, bits: 4, dtype: .float16)
        let bias = MLXRandom.normal([32], scale: 0.1, key: MLXRandom.key(179350)).asType(.float16)
        let biased = AffineQuantizedWeights(
            weight: base.weight, scales: base.scales, biases: base.biases, bias: bias, groupSize: 64, bits: 4
        )
        let xBig = MLXRandom.normal([2, 10, 128], scale: 0.5, key: MLXRandom.key(179351)).asType(.float16)
        let xSlice = xBig[0..., 1 ..< 7, 0...]
        let expected = Self.stockReference(xSlice, weights: biased)
        let (actual, telemetry) = SmallMAffineRowTableKernel.withTelemetryScope {
            SmallMAffineRowTableKernel.matmul(xSlice, weights: biased)
        }
        eval(actual, expected)
        try #require(actual.shape == [2, 6, 32] && actual.dtype == .float16)
        #expect(Self.scaledMaxError(actual, expected) <= 2e-3)
        if Device.defaultDevice() == .gpu {
            #expect(telemetry.fastQ4G64Hits == 1 && telemetry.fallbackHits == 0)
        }
    }

    @Test("Falls back cleanly with exact parity for out-of-window M on BF16 and FP16")
    func outOfWindowRowFallbacks() throws {
        let bf16W = try Self.makeWeights(outputs: 32, columns: 128, groupSize: 64, bits: 4, dtype: .bfloat16)
        for rows in [1, 8, 33] {
            let x = Self.makeInput(rows: rows, columns: 128, dtype: .bfloat16, seed: UInt64(179400 + rows))
            let expected = Self.stockReference(x, weights: bf16W)
            let registry = NativeKernelStatusRegistry()
            let (actual, telemetry) = SmallMAffineRowTableKernel.withTelemetryScope(registry: registry) {
                SmallMAffineRowTableKernel.matmul(x, weights: bf16W)
            }
            eval(actual, expected)
            #expect(Self.exactEqual(actual, expected))
            #expect(telemetry.totalMetalHits == 0 && telemetry.fallbackHits == 1)
            if Device.defaultDevice() == .gpu {
                #expect(telemetry.lastFallbackReason == "rows_out_of_window")
            }
            let entry = try #require(registry.snapshot().kernels.first { $0.name == SmallMAffineRowTableKernel.kernelStatusName })
            #expect(entry.fallbackCount == 1 && entry.hitCount == 0 && entry.state == .fallback)
        }

        let fp16W = try Self.makeWeights(outputs: 32, columns: 128, groupSize: 64, bits: 4, dtype: .float16)
        for rows in [8, 25, 32] {
            let x = Self.makeInput(rows: rows, columns: 128, dtype: .float16, seed: UInt64(179450 + rows))
            let expected = Self.stockReference(x, weights: fp16W)
            let (actual, telemetry) = SmallMAffineRowTableKernel.withTelemetryScope {
                SmallMAffineRowTableKernel.matmul(x, weights: fp16W)
            }
            eval(actual, expected)
            #expect(Self.exactEqual(actual, expected))
            #expect(telemetry.totalMetalHits == 0 && telemetry.fallbackHits == 1)
        }
    }

    @Test("Falls back cleanly on unsupported K, shape mismatch, unsupported bits, disabled Metal, and CPU")
    func unsupportedGeometryAndDeviceFallbacks() throws {
        let bf16W = try Self.makeWeights(outputs: 32, columns: 128, groupSize: 64, bits: 4, dtype: .bfloat16)
        let badKX = Self.makeInput(rows: 12, columns: 96, dtype: .bfloat16, seed: 179470)
        let (badKOut, badKTel) = SmallMAffineRowTableKernel.withTelemetryScope {
            SmallMAffineRowTableKernel.dispatch(badKX, weights: bf16W)
        }
        #expect(badKOut == nil && badKTel.fallbackHits == 1)
        if Device.defaultDevice() == .gpu {
            #expect(badKTel.lastFallbackReason == "unaligned_k")
        }

        let mismatchX = Self.makeInput(rows: 12, columns: 64, dtype: .bfloat16, seed: 179471)
        let (mismatchOut, mismatchTel) = SmallMAffineRowTableKernel.withTelemetryScope {
            SmallMAffineRowTableKernel.dispatch(mismatchX, weights: bf16W)
        }
        #expect(mismatchOut == nil && mismatchTel.fallbackHits == 1)
        if Device.defaultDevice() == .gpu {
            #expect(mismatchTel.lastFallbackReason == "shape_mismatch")
        }

        let q3Dense = MLXRandom.normal([32, 128], scale: 0.05, key: MLXRandom.key(179480)).asType(.bfloat16)
        let (q3W, q3S, q3B) = MLX.quantized(q3Dense, groupSize: 64, bits: 3, mode: .affine)
        let q3Weights = AffineQuantizedWeights(weight: q3W, scales: q3S, biases: q3B, groupSize: 64, bits: 3)
        let x12 = Self.makeInput(rows: 12, columns: 128, dtype: .bfloat16, seed: 179481)
        let (q3Actual, q3Tel) = SmallMAffineRowTableKernel.withTelemetryScope {
            SmallMAffineRowTableKernel.matmul(x12, weights: q3Weights)
        }
        let q3Expected = Self.stockReference(x12, weights: q3Weights)
        eval(q3Actual, q3Expected)
        #expect(Self.exactEqual(q3Actual, q3Expected))
        #expect(q3Tel.totalMetalHits == 0 && q3Tel.fallbackHits == 1)

        let (disabledOut, disabledTel) = SmallMAffineRowTableKernel.withTelemetryScope {
            SmallMAffineRowTableKernel.matmul(x12, weights: bf16W, useMetal: false)
        }
        let bf16Expected = Self.stockReference(x12, weights: bf16W)
        eval(disabledOut, bf16Expected)
        #expect(Self.exactEqual(disabledOut, bf16Expected))
        #expect(disabledTel.fallbackHits == 1 && disabledTel.lastFallbackReason == "metal_disabled")

        let (cpuOut, cpuTel) = SmallMAffineRowTableKernel.withTelemetryScope {
            Device.withDefaultDevice(.cpu) {
                SmallMAffineRowTableKernel.matmul(x12, weights: bf16W)
            }
        }
        eval(cpuOut)
        #expect(cpuOut.shape == [12, 32] && cpuOut.dtype == .bfloat16)
        #expect(cpuTel.totalMetalHits == 0 && cpuTel.fallbackHits == 1 && cpuTel.lastFallbackReason == "cpu_device")
    }
}

extension SmallMAffineRowTableKernelTests {
    @Test("Preserves tiny Qwen3 verify-window logits and greedy token IDs end-to-end (#228)")
    func tinyModelEndToEndParity() throws {
        let model = try TinyModel.make(.qwen3, adding: "\"hidden_size\": 256, \"intermediate_size\": 512, ")
        model.train(false)
        model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
        quantize(model: model, groupSize: 64, bits: 4)
        eval(model)

        let tokens12 = MLXArray((0 ..< 12).map { Int32((17 * $0 + 5) % 256) }).reshaped(1, 12)
        let tokens16 = MLXArray((0 ..< 16).map { Int32((23 * $0 + 11) % 256) }).reshaped(1, 16)
        let ref12 = model(tokens12, cache: nil)
        let ref16 = model(tokens16, cache: nil)
        eval(ref12, ref16)

        let updates = model.leafModules().flattened().compactMap { path, module -> (String, Module)? in
            guard let linear = module as? QuantizedLinear, type(of: linear) == QuantizedLinear.self else { return nil }
            return (path, RowTableProbeLinear(replacing: linear))
        }
        try #require(!updates.isEmpty)
        model.update(modules: ModuleChildren.unflattened(updates))
        model.invalidateCompiledTraces()
        model.train(false)

        for (tokens, expected) in [(tokens12, ref12), (tokens16, ref16)] {
            let registry = NativeKernelStatusRegistry()
            let (actual, telemetry) = SmallMAffineRowTableKernel.withTelemetryScope(registry: registry) {
                model(tokens, cache: nil)
            }
            eval(actual)
            try #require(actual.shape == expected.shape && actual.dtype == expected.dtype)
            #expect(Self.scaledMaxError(actual, expected) <= 2e-2)
            #expect((actual.argMax(axis: -1) .== expected.argMax(axis: -1)).all().item(Bool.self))
            if Device.defaultDevice() == .gpu {
                #expect(telemetry.fastQ4G64Hits > 0 && telemetry.generalAffineHits > 0 && telemetry.fallbackHits == 0)
                let entry = try #require(registry.snapshot().kernels.first { $0.name == SmallMAffineRowTableKernel.kernelStatusName })
                #expect(entry.uses64BitOffsets && entry.fallbackCount == 0 && entry.hitCount == telemetry.totalMetalHits)
            }
        }
    }

    @Test("Passes zero-row and FP16 large-accumulation numerics, QuantizedLinear training guard, and MSL invariants")
    func adversarialNumericsLinearGuardAndMSLInvariants() throws {
        let fp16W = try Self.makeWeights(outputs: 32, columns: 128, groupSize: 64, bits: 4, dtype: .float16)
        let zeros = MLXArray.zeros([12, 128], dtype: .float16)
        let (zeroOut, _) = SmallMAffineRowTableKernel.withTelemetryScope {
            SmallMAffineRowTableKernel.matmul(zeros, weights: fp16W)
        }
        eval(zeroOut)
        #expect(!isNaN(zeroOut).any().item(Bool.self) && !isInf(zeroOut).any().item(Bool.self))
        #expect(abs(zeroOut.asType(.float32)).max().item(Float.self) == 0)

        let largeX = (MLXRandom.normal([16, 128], scale: 120.0, key: MLXRandom.key(179590))).asType(.float16)
        let largeRef = Self.stockReference(largeX, weights: fp16W)
        let (largeGot, _) = SmallMAffineRowTableKernel.withTelemetryScope {
            SmallMAffineRowTableKernel.matmul(largeX, weights: fp16W)
        }
        eval(largeGot, largeRef)
        #expect(!isNaN(largeGot).any().item(Bool.self) && !isInf(largeGot).any().item(Bool.self))
        #expect(Self.scaledMaxError(largeGot, largeRef) <= 2e-3)

        let linearDense = MLXRandom.normal([32, 128], scale: 0.05, key: MLXRandom.key(179600)).asType(.bfloat16)
        let linear = QuantizedLinear(weight: linearDense, bias: nil, groupSize: 64, bits: 4)
        eval(linear)
        let x10 = Self.makeInput(rows: 10, columns: 128, dtype: .bfloat16, seed: 179601)
        linear.train(true)
        let (_, trainTel) = SmallMAffineRowTableKernel.withTelemetryScope {
            SmallMAffineRowTableKernel.matmul(x10, linear: linear)
        }
        #expect(trainTel.fallbackHits == 1 && trainTel.lastFallbackReason == "training_mode")
        linear.train(false)
        let (evalOut, evalTel) = SmallMAffineRowTableKernel.withTelemetryScope {
            SmallMAffineRowTableKernel.matmul(x10, linear: linear)
        }
        let evalRef = linear(x10)
        eval(evalOut, evalRef)
        #expect(Self.scaledMaxError(evalOut, evalRef) <= 1.5e-2)
        if Device.defaultDevice() == .gpu {
            #expect(evalTel.fastQ4G64Hits == 1 && evalTel.fallbackHits == 0)
        }

        for src in [SmallMAffineRowTableMSL.fastQ4G64Source, SmallMAffineRowTableMSL.generalAffineSource] {
            #expect(src.contains("ulong") && src.contains("static_assert") && src.contains("32768"))
            #expect(src.contains("make_filled_simdgroup_matrix") && src.contains("simdgroup_float8x8"))
            #expect(!src.contains("/" + "/") && !src.contains("/" + "*"))
            #expect(!src.contains("const device") && !src.contains("device const"))
        }
    }

    @Test("Isolates TaskLocal telemetry and matches stock under 8-way concurrent Metal dispatch")
    func eightWayConcurrentTelemetryIsolation() async throws {
        let results = try await withThrowingTaskGroup(of: (Float, SmallMAffineRowTableTelemetry, Int).self) { group in
            for worker in 0 ..< 8 {
                group.addTask {
                    let bits = [4, 6, 8, 4][worker % 4]
                    let gs = [64, 32, 128, 64][worker % 4]
                    let rows = [16, 12, 24, 8][worker % 4]
                    let w = try Self.makeWeights(outputs: 32, columns: 128, groupSize: gs, bits: bits, dtype: .bfloat16)
                    let x = Self.makeInput(rows: rows, columns: 128, dtype: .bfloat16, seed: UInt64(179700 + worker))
                    let ref = Self.stockReference(x, weights: w)
                    let (got, tel) = SmallMAffineRowTableKernel.withTelemetryScope {
                        SmallMAffineRowTableKernel.matmul(x, weights: w)
                    }
                    eval(got, ref)
                    return (Self.scaledMaxError(got, ref), tel, worker % 4)
                }
            }
            var collected: [(Float, SmallMAffineRowTableTelemetry, Int)] = []
            for try await item in group { collected.append(item) }
            return collected
        }
        #expect(results.count == 8)
        for (err, tel, kind) in results {
            #expect(err <= 1.5e-2)
            if kind == 3 {
                #expect(tel.totalMetalHits == 0 && tel.fallbackHits == 1)
            } else if Device.defaultDevice() == .gpu {
                #expect(tel.fallbackHits == 0 && tel.totalMetalHits == 1)
                #expect(tel.fastQ4G64Hits == (kind == 0 ? 1 : 0))
            }
        }
    }
}

extension SmallMAffineRowTableKernelTests {
    @Test("Rounds affine weights to FP16 before cancellation in FP32", arguments: [4, 6, 8])
    func fp16AffinePrecision(bits: Int) {
        guard Device.defaultDevice() == .gpu else { return }
        let packedColumns = 128 * bits / 32
        var words = [UInt32](repeating: 0, count: 32 * packedColumns)
        var input = [Float](repeating: 0, count: 16 * 128)
        for row in 0 ..< 32 {
            words[row * packedColumns] = 1
        }
        for row in 0 ..< 16 {
            input[row * 128] = 128
            input[row * 128 + 1] = -115.1875
        }
        let x = MLXArray(input, [16, 128]).asType(.float16)
        let w = MLXArray(words, [32, packedColumns])
        let biases = MLXArray.ones([32, 2], dtype: .float16)
        let scales = (biases * Float(-0.1)).asType(.float16)
        let weights = AffineQuantizedWeights(weight: w, scales: scales, biases: biases, groupSize: 64, bits: bits)
        let dense = MLX.dequantized(w, scales: scales, biases: biases, groupSize: 64, bits: bits, dtype: .float16)
        let reference = matmul(x.asType(.float32), dense.asType(.float32).T)
        let (actual, telemetry) = SmallMAffineRowTableKernel.withTelemetryScope {
            SmallMAffineRowTableKernel.matmul(x, weights: weights)
        }
        eval(reference, actual)
        #expect(telemetry.totalMetalHits == 1 && telemetry.fallbackHits == 0)
        #expect(abs(reference).max().item(Float.self) == 0)
        #expect(Self.scaledMaxError(actual, reference) == 0)
    }
}

extension SmallMAffineRowTableKernelTests {
    @Test("Narrow BF16 projections preserve stock token IDs across odd and even tiles", arguments: [9, 10, 11, 12])
    func groupedBF16Reduction(rows: Int) throws {
        for (columns, outputs) in [(256, 4352), (512, 256), (2048, 256)] {
            let weights = try Self.makeWeights(outputs: outputs, columns: columns, groupSize: 64, bits: 4, dtype: .bfloat16)
            let x = Self.makeInput(rows: rows, columns: columns, dtype: .bfloat16, seed: UInt64(1790 + rows))
            let plan = SmallMAffineRowTablePlan(
                rows: rows, outputs: outputs, columns: columns, bits: 4, groupSize: 64, dtype: .bfloat16
            )
            #expect(plan.usesGroupedReduction)
            let reference = Self.stockReference(x, weights: weights)
            let (actual, telemetry) = SmallMAffineRowTableKernel.withTelemetryScope {
                SmallMAffineRowTableKernel.matmul(x, weights: weights)
            }
            eval(actual, reference)
            #expect(actual.shape == [rows, outputs])
            #expect(Self.scaledMaxError(actual, reference) <= Self.tolerance(for: .bfloat16))
            #expect(Self.exactEqual(actual.argMax(axis: -1), reference.argMax(axis: -1)))
            if Device.defaultDevice() == .gpu {
                #expect(telemetry.fastQ4G64Hits == 1 && telemetry.fallbackHits == 0)
            }
        }
    }

    @Test("Wide and matrix projections retain the existing SIMD matrix route")
    func keepMatrixRoute() {
        for (m, n, k) in [(13, 256, 512), (12, 4096, 4096), (9, 1024, 1024), (12, 256, 4096), (9, 256, 128)] {
            let plan = SmallMAffineRowTablePlan(
                rows: m, outputs: n, columns: k, bits: 4, groupSize: 64, dtype: .bfloat16
            )
            #expect(plan.variant == .fastQ4G64 && !plan.usesGroupedReduction)
        }
    }
}
