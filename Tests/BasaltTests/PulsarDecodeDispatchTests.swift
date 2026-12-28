import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

private enum PulsarDispatchTestFixtures {
    static let apple9Profile = PulsarHardwareProfile(gpuFamily: .apple9, gpuCores: 20)
    static let apple10Profile = PulsarHardwareProfile(gpuFamily: .apple10OrNewer, gpuCores: 20)
    static let preApple9Profile = PulsarHardwareProfile(gpuFamily: .preApple9, gpuCores: 18)
    static let defaultQuant = PulsarQuantizationSpec(bits: 4, groupSize: 64)
    static let defaultDTypes = PulsarDTypeSpec(input: .bfloat16, scales: .bfloat16, biases: .bfloat16)

    static func makeRequest(
        rows: Int,
        columns: Int = 256,
        outputs: Int = 64,
        quantization: PulsarQuantizationSpec = defaultQuant,
        dtypes: PulsarDTypeSpec = defaultDTypes,
        hardware: PulsarHardwareProfile = apple9Profile
    ) -> PulsarDecodeDispatchRequest {
        PulsarDecodeDispatchRequest(
            rows: rows,
            columns: columns,
            outputs: outputs,
            quantization: quantization,
            dtypes: dtypes,
            hardware: hardware
        )
    }

    static func makeAffineWeights(
        outputs: Int,
        columns: Int,
        groupSize: Int,
        bits: Int,
        dtype: DType,
        seed: UInt64
    ) throws -> AffineQuantizedWeights {
        let dense = (MLXRandom.normal([outputs, columns], key: MLXRandom.key(seed)) * Float(0.06)).asType(dtype)
        let (wq, scales, rawBiases) = MLX.quantized(dense, groupSize: groupSize, bits: bits, mode: .affine)
        let biases = try #require(rawBiases)
        eval(wq, scales, biases)
        return AffineQuantizedWeights(weight: wq, scales: scales, biases: biases, groupSize: groupSize, bits: bits)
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
            mode: weights.mode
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
        case .float32: 5e-4
        case .float16: 2e-3
        default: 2e-2
        }
    }
}

@Suite("PulsarDecodeDispatch route selection, parity, and atomic telemetry (#1790, #228)", .serialized)
struct PulsarDecodeDispatchTests {
    @Test("Selects Apple9 SGMatrix for M=1..8 on Apple9, SmallM RowTable for M=9..32, and stock fallback for M=33 or non-Apple9")
    func routeSelectionAcrossRowsAndFamilies() throws {
        for rows in [1, 2, 4, 8] {
            let a9Route = PulsarDecodeDispatch.decide(PulsarDispatchTestFixtures.makeRequest(rows: rows))
            let a9Plan = try #require(a9Route.apple9Plan)
            #expect(a9Route.isNativeMetal && a9Plan.tileN == 64 && a9Plan.splits >= 1)

            let a10Route = PulsarDecodeDispatch.decide(
                PulsarDispatchTestFixtures.makeRequest(rows: rows, hardware: PulsarDispatchTestFixtures.apple10Profile)
            )
            #expect(a10Route == .stockFallback(.apple10UsesNAX))

            let preRoute = PulsarDecodeDispatch.decide(
                PulsarDispatchTestFixtures.makeRequest(rows: rows, hardware: PulsarDispatchTestFixtures.preApple9Profile)
            )
            #expect(preRoute == .stockFallback(.preApple9Family))
        }

        for family in [
            PulsarDispatchTestFixtures.apple9Profile,
            PulsarDispatchTestFixtures.apple10Profile,
            PulsarDispatchTestFixtures.preApple9Profile,
        ] {
            for rows in [9, 12, 16, 24, 32] {
                let route = PulsarDecodeDispatch.decide(
                    PulsarDispatchTestFixtures.makeRequest(rows: rows, hardware: family)
                )
                let smPlan = try #require(route.smallMPlan)
                #expect(route.isNativeMetal && smPlan.rows == rows && smPlan.variant == .fastQ4G64)
            }
        }

        #expect(PulsarDecodeDispatch.decide(PulsarDispatchTestFixtures.makeRequest(rows: 33)) == .stockFallback(.rowsAboveDispatchWindow))

        let fp16DTypes = PulsarDTypeSpec(input: .float16, scales: .float16, biases: .float16)
        #expect(PulsarDecodeDispatch.decide(PulsarDispatchTestFixtures.makeRequest(rows: 24, dtypes: fp16DTypes)).smallMPlan != nil)
        #expect(
            PulsarDecodeDispatch.decide(PulsarDispatchTestFixtures.makeRequest(rows: 25, dtypes: fp16DTypes))
                == .stockFallback(.rowsOutOfSmallMWindow)
        )

        let wideM1 = PulsarDispatchTestFixtures.makeRequest(rows: 1, columns: 6_656, outputs: 26_624)
        #expect(PulsarDecodeDispatch.decide(wideM1) == .stockFallback(.widePlainFallback))
        let wideM4 = PulsarDispatchTestFixtures.makeRequest(rows: 4, columns: 6_656, outputs: 26_624)
        #expect(PulsarDecodeDispatch.decide(wideM4).apple9Plan != nil)
    }

    @Test("Rejects unadmitted bits, group sizes, unaligned K, mismatched dtypes, non-affine modes, CPU, and disabled Metal")
    func unadmittedConfigurationsFallbackWithExactReasons() {
        let cases: [(PulsarDecodeDispatchRequest, PulsarDecodeFallbackReason)] = [
            (PulsarDispatchTestFixtures.makeRequest(rows: 1, quantization: PulsarQuantizationSpec(bits: 3, groupSize: 64)), .unsupportedBits),
            (PulsarDispatchTestFixtures.makeRequest(rows: 12, quantization: PulsarQuantizationSpec(bits: 2, groupSize: 64)), .unsupportedBits),
            (PulsarDispatchTestFixtures.makeRequest(rows: 12, quantization: PulsarQuantizationSpec(bits: 3, groupSize: 64)), .unsupportedBits),
            (PulsarDispatchTestFixtures.makeRequest(rows: 1, quantization: PulsarQuantizationSpec(bits: 4, groupSize: 128)), .unsupportedGroupSize),
            (PulsarDispatchTestFixtures.makeRequest(rows: 1, quantization: PulsarQuantizationSpec(bits: 4, groupSize: 32)), .unsupportedGroupSize),
            (PulsarDispatchTestFixtures.makeRequest(rows: 12, quantization: PulsarQuantizationSpec(bits: 4, groupSize: 16)), .unsupportedGroupSize),
            (PulsarDispatchTestFixtures.makeRequest(rows: 12, columns: 96), .unalignedInputColumns),
            (PulsarDispatchTestFixtures.makeRequest(rows: 1, dtypes: PulsarDTypeSpec(input: .float16, scales: .float16, biases: .float16)), .unsupportedDType),
            (PulsarDispatchTestFixtures.makeRequest(rows: 12, dtypes: PulsarDTypeSpec(input: .bfloat16, scales: .float32, biases: .float32)), .unsupportedDType),
            (PulsarDispatchTestFixtures.makeRequest(rows: 1, dtypes: PulsarDTypeSpec(input: .bfloat16, scales: .bfloat16, biases: .bfloat16, additiveBias: .float64)), .unsupportedDType),
            (PulsarDispatchTestFixtures.makeRequest(rows: 1, quantization: PulsarQuantizationSpec(bits: 4, groupSize: 32, mode: .mxfp4, hasBiases: false)), .unsupportedQuantMode),
            (PulsarDispatchTestFixtures.makeRequest(rows: 1, hardware: PulsarHardwareProfile(gpuFamily: .unknown, gpuCores: 20)), .unknownGPUFamily),
            (PulsarDispatchTestFixtures.makeRequest(rows: 1).with(isGPU: false), .cpuDevice),
            (PulsarDispatchTestFixtures.makeRequest(rows: 12).with(useMetal: false), .metalDisabled),
        ]
        for (request, expected) in cases {
            #expect(PulsarDecodeDispatch.decide(request) == .stockFallback(expected))
        }
    }
}

extension PulsarDecodeDispatchTests {
    @Test(
        "Live dispatch matches stock MLX.quantizedMM across M=1, M=2..8, M=9..32, and M=33 with exact atomic telemetry",
        arguments: [DType.bfloat16, .float32]
    )
    func liveMatmulParityAndAtomicTelemetry(dtype: DType) throws {
        let baseW = try PulsarDispatchTestFixtures.makeAffineWeights(
            outputs: 48, columns: 256, groupSize: 64, bits: 4, dtype: dtype, seed: dtype == .bfloat16 ? 3801 : 3802
        )
        let additiveBias = (MLXRandom.normal([48], key: MLXRandom.key(3803)) * Float(0.05)).asType(dtype)
        let weights = AffineQuantizedWeights(
            weight: baseW.weight, scales: baseW.scales, biases: baseW.biases,
            bias: additiveBias, groupSize: 64, bits: 4
        )
        let rowSweep = [1, 2, 4, 8, 9, 16, 24, 32, 33]
        let registry = NativeKernelStatusRegistry()
        let (_, telemetry) = try PulsarDecodeDispatch.withTelemetryScope(registry: registry) {
            for rows in rowSweep {
                let x = MLXRandom.normal([rows, 256], key: MLXRandom.key(UInt64(3810 + rows))).asType(dtype)
                let expected = PulsarDispatchTestFixtures.stockReference(x, weights: weights)
                let actual = PulsarDecodeDispatch.matmul(x, weights: weights)
                eval(actual, expected)
                try #require(actual.shape == [rows, 48] && actual.dtype == dtype)
                #expect(isFinite(actual.asType(.float32)).all().item(Bool.self))
                let err = PulsarDispatchTestFixtures.scaledMaxError(actual, expected)
                #expect(err <= PulsarDispatchTestFixtures.tolerance(for: dtype), "\(dtype) M=\(rows) err=\(err)")
            }
        }
        try verifySweepTelemetry(telemetry, totalExpected: rowSweep.count, registry: registry)
    }

    private func verifySweepTelemetry(
        _ telemetry: PulsarDecodeTelemetrySnapshot,
        totalExpected: Int,
        registry: NativeKernelStatusRegistry
    ) throws {
        #expect(telemetry.totalDispatches == totalExpected)
        if Device.defaultDevice() == .gpu {
            #expect(telemetry.smallMRowTableHits == 4)
            let hw = PulsarDecodeDispatch.currentHardware()
            if hw.gpuFamily == .apple9 && Apple9Q4SGMatrixKernel.isApple9OrNewer() {
                #expect(telemetry.apple9SGMatrixHits == 4 && telemetry.stockFallbackHits == 1)
                let status = native_kernel_status(registry: registry)
                let a9Entry = try #require(status.kernels.first { $0.name == PulsarDecodeDispatch.apple9KernelStatusName })
                let smEntry = try #require(status.kernels.first { $0.name == PulsarDecodeDispatch.smallMKernelStatusName })
                #expect(a9Entry.hitCount == 4 && a9Entry.uses64BitOffsets)
                #expect(smEntry.hitCount == 4 && smEntry.uses64BitOffsets)
            }
        }
        let encoded = try JSONEncoder().encode(telemetry)
        let decoded = try JSONDecoder().decode(PulsarDecodeTelemetrySnapshot.self, from: encoded)
        #expect(decoded == telemetry)
    }

    @Test("Hardware overrides, CPU fallback, and FP16 Q8 SmallM dispatch preserve parity and exact counters")
    func overridesCPUFallbackAndNonQ4SmallM() throws {
        let q4W = try PulsarDispatchTestFixtures.makeAffineWeights(
            outputs: 32, columns: 128, groupSize: 64, bits: 4, dtype: .bfloat16, seed: 3820
        )
        let x1 = MLXRandom.normal([1, 128], key: MLXRandom.key(3821)).asType(.bfloat16)
        let ref1 = PulsarDispatchTestFixtures.stockReference(x1, weights: q4W)

        let (a10Out, a10Tel) = PulsarDecodeDispatch.withTelemetryScope {
            PulsarDecodeDispatch.$hardwareOverride.withValue(PulsarDispatchTestFixtures.apple10Profile) {
                PulsarDecodeDispatch.matmul(x1, weights: q4W)
            }
        }
        eval(a10Out, ref1)
        #expect(a10Tel.apple9SGMatrixHits == 0 && a10Tel.smallMRowTableHits == 0 && a10Tel.stockFallbackHits == 1)
        #expect(PulsarDispatchTestFixtures.scaledMaxError(a10Out, ref1) <= 2e-2)

        let (cpuOut, cpuTel) = PulsarDecodeDispatch.withTelemetryScope {
            Device.withDefaultDevice(.cpu) {
                PulsarDecodeDispatch.matmul(x1, weights: q4W)
            }
        }
        eval(cpuOut)
        #expect(cpuTel.stockFallbackHits == 1 && cpuTel.totalNativeHits == 0)
        #expect(PulsarDispatchTestFixtures.scaledMaxError(cpuOut, ref1) <= 2e-2)

        let q8W = try PulsarDispatchTestFixtures.makeAffineWeights(
            outputs: 32, columns: 128, groupSize: 32, bits: 8, dtype: .float16, seed: 3822
        )
        let x12 = MLXRandom.normal([12, 128], key: MLXRandom.key(3823)).asType(.float16)
        let ref12 = PulsarDispatchTestFixtures.stockReference(x12, weights: q8W)
        let (q8Out, q8Tel) = PulsarDecodeDispatch.withTelemetryScope {
            PulsarDecodeDispatch.matmul(x12, weights: q8W)
        }
        eval(q8Out, ref12)
        #expect(PulsarDispatchTestFixtures.scaledMaxError(q8Out, ref12) <= 2e-3)
        if Device.defaultDevice() == .gpu {
            #expect(q8Tel.smallMRowTableHits == 1 && q8Tel.stockFallbackHits == 0)
        }
    }
}

extension PulsarDecodeDispatchTests {
    @Test("Eight-way concurrent Metal dispatch maintains lock-free atomic telemetry accuracy and float parity")
    func eightWayConcurrentAtomicTelemetry() async throws {
        let (_, sharedTel) = try await PulsarDecodeDispatch.withTelemetryScope {
            try await withThrowingTaskGroup(of: Float.self) { group in
                for worker in 0 ..< 8 {
                    group.addTask {
                        let rows = [1, 12, 16, 33][worker % 4]
                        let q4W = try PulsarDispatchTestFixtures.makeAffineWeights(
                            outputs: 32, columns: 128, groupSize: 64, bits: 4,
                            dtype: .bfloat16, seed: UInt64(3828 + worker)
                        )
                        let x = MLXRandom.normal([rows, 128], key: MLXRandom.key(UInt64(3830 + worker))).asType(.bfloat16)
                        let ref = PulsarDispatchTestFixtures.stockReference(x, weights: q4W)
                        let got = PulsarDecodeDispatch.matmul(x, weights: q4W)
                        eval(got, ref)
                        return PulsarDispatchTestFixtures.scaledMaxError(got, ref)
                    }
                }
                for try await err in group {
                    #expect(err <= 2e-2)
                }
            }
        }
        #expect(sharedTel.totalDispatches == 8)
        if Device.defaultDevice() == .gpu {
            #expect(sharedTel.smallMRowTableHits == 4)
        }
    }

    @Test("TinyModel.make(.qwen3) with PulsarDecodeDispatch.install matches stock logits and greedy tokens across M=1 and M=12 (#228)")
    func tinyModelEndToEndDecodeAndSmallMParity() throws {
        let model = try #require(
            try TinyModel.make(.qwen3, adding: "\"hidden_size\": 256, \"intermediate_size\": 512, ") as? Qwen3Model
        )
        model.train(false)
        model.update(parameters: model.parameters().mapValues { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 })
        quantize(model: model, groupSize: 64, bits: 4, mode: .affine)
        eval(model)

        let prompt12: [Int32] = (0 ..< 12).map { Int32((19 * $0 + 7) % 256) }
        let tokens12 = MLXArray(prompt12).reshaped(1, 12)
        let tokens1 = MLXArray([Int32(42)]).reshaped(1, 1)
        let ref12 = model(tokens12, cache: nil)
        let ref1 = model(tokens1, cache: nil)
        let params = GenerateParameters(maxTokens: 6, temperature: 0)
        let refGreedy = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt12)), model: model, parameters: params))
        eval(ref12, ref1)

        let installed = PulsarDecodeDispatch.install(in: model)
        #expect(installed > 0)
        eval(model)

        let registry = NativeKernelStatusRegistry()
        let (outputs, tel) = try PulsarDecodeDispatch.withTelemetryScope(registry: registry) {
            let out12 = model(tokens12, cache: nil)
            let out1 = model(tokens1, cache: nil)
            let greedy = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt12)), model: model, parameters: params))
            return (out12, out1, greedy)
        }
        eval(outputs.0, outputs.1)
        #expect(PulsarDispatchTestFixtures.scaledMaxError(outputs.0, ref12) <= 2e-2)
        #expect(PulsarDispatchTestFixtures.scaledMaxError(outputs.1, ref1) <= 2e-2)
        #expect((outputs.0.argMax(axis: -1) .== ref12.argMax(axis: -1)).all().item(Bool.self))
        #expect(outputs.2 == refGreedy)
        if Device.defaultDevice() == .gpu {
            #expect(tel.smallMRowTableHits > 0)
            if PulsarDecodeDispatch.currentHardware().gpuFamily == .apple9 && Apple9Q4SGMatrixKernel.isApple9OrNewer() {
                #expect(tel.apple9SGMatrixHits > 0)
            }
        }
    }
}

@Suite("MuseGlimmerCPUEmbedOffload Stream.cpu parity and policy adherence (#1790, #228)", .serialized)
struct MuseGlimmerCPUEmbedOffloadTests {
    @Test("Adheres to CPUEmbeddingOffloadPolicy for dense BF16/FP16, affine 4/3-bit g64, tied embeddings, and memory headroom")
    func policyBridgeAdherence() throws {
        let denseBF16 = Embedding(weight: MLXArray.zeros([256, 64], dtype: .bfloat16))
        let denseSpec = try #require(MuseGlimmerCPUEmbedOffload.tableSpec(for: denseBF16, tieWordEmbeddings: false))
        #expect(denseSpec.format == .bf16 && denseSpec.tableBytes == 32_768)

        let denseFP32 = Embedding(weight: MLXArray.zeros([256, 64], dtype: .float32))
        #expect(MuseGlimmerCPUEmbedOffload.tableSpec(for: denseFP32, tieWordEmbeddings: false) == nil)

        let q4Emb = QuantizedEmbedding(weight: MLXArray.zeros([256, 64], dtype: .bfloat16), groupSize: 64, bits: 4, mode: .affine)
        let q4Spec = try #require(MuseGlimmerCPUEmbedOffload.tableSpec(for: q4Emb, tieWordEmbeddings: false))
        #expect(q4Spec.format == .affine4g64 && q4Spec.tableBytes == 9_216)

        let q3Emb = QuantizedEmbedding(weight: MLXArray.zeros([256, 64], dtype: .float16), groupSize: 64, bits: 3, mode: .affine)
        let q3Spec = try #require(MuseGlimmerCPUEmbedOffload.tableSpec(for: q3Emb, tieWordEmbeddings: false))
        #expect(q3Spec.format == .affine3g64)

        let smallThresholds = CPUEmbeddingOffloadThresholds(minThresholdBytes: 4_096, targetHeadroomBytes: 1_000_000)
        let tightMemory = CPUEmbeddingMemorySnapshot(recommendedWorkingSetBytes: 1_500_000, residentModelBytes: 1_000_000)
        let comfortableMemory = CPUEmbeddingMemorySnapshot(recommendedWorkingSetBytes: 3_000_000, residentModelBytes: 1_000_000)

        let admit = MuseGlimmerCPUEmbedOffload.evaluatePolicy(
            for: q4Emb, tieWordEmbeddings: false, memory: tightMemory, thresholds: smallThresholds
        )
        #expect(admit.shouldOffload && admit.savedMetalBytes == 9_216)
        #expect(
            MuseGlimmerCPUEmbedOffload.evaluatePolicy(
                for: q4Emb, tieWordEmbeddings: false, memory: comfortableMemory, thresholds: smallThresholds
            ) == .keepOnGPU(reason: .sufficientHeadroom)
        )
        #expect(
            MuseGlimmerCPUEmbedOffload.evaluatePolicy(
                for: denseBF16, tieWordEmbeddings: true, memory: tightMemory, thresholds: smallThresholds
            ) == .keepOnGPU(reason: .tiedWordEmbeddings)
        )
        #expect(
            MuseGlimmerCPUEmbedOffload.evaluatePolicy(
                for: denseFP32, tieWordEmbeddings: false, memory: tightMemory, thresholds: smallThresholds
            ) == .keepOnGPU(reason: .invalidTableGeometry)
        )
    }

    @Test(
        "Dense Stream.cpu embedding gather is bit-exact against GPU Embedding across single-row, batch, duplicates, and empty inputs",
        arguments: [DType.float16, .bfloat16, .float32]
    )
    func denseCPUvsGPUEmbeddingParity(dtype: DType) throws {
        let weight = MLXRandom.normal([256, 64], key: MLXRandom.key(3901)).asType(dtype)
        eval(weight)
        let embedding = Embedding(weight: weight)
        let offload = CPUEmbeddingOffloadDecision.offloadToCPU(savedMetalBytes: 32_768, projectedHeadroomBytes: 1_000_000)
        let keepGPU = CPUEmbeddingOffloadDecision.keepOnGPU(reason: .sufficientHeadroom)
        let tokenBatches: [MLXArray] = [
            MLXArray([Int32(17)]),
            MLXArray([Int32(0), 5, 5, 255, 42]),
            MLXArray([Int32(1), 9, 13, 200, 4, 4, 99, 255]).reshaped(2, 4),
            MLXArray.zeros([1, 0], dtype: .int32),
        ]

        let registry = NativeKernelStatusRegistry()
        let (_, tel) = try MuseGlimmerCPUEmbedOffload.withTelemetryScope(registry: registry) {
            for ids in tokenBatches {
                let gpuOut = embedding(ids)
                let cpuOut = MuseGlimmerCPUEmbedOffload.gather(ids, from: embedding, decision: offload)
                eval(gpuOut, cpuOut)
                try #require(cpuOut.shape == gpuOut.shape && cpuOut.dtype == gpuOut.dtype)
                if ids.size > 0 {
                    #expect((cpuOut .== gpuOut).all().item(Bool.self))
                }
            }
            let keptOut = MuseGlimmerCPUEmbedOffload.gather(tokenBatches[0], from: embedding, decision: keepGPU)
            eval(keptOut)
            #expect(keptOut.shape == [1, 64])
        }

        #expect(tel.cpuDenseGatherHits == tokenBatches.count && tel.cpuAffineGatherHits == 0 && tel.gpuFallbackHits == 1)
        let status = native_kernel_status(registry: registry)
        #expect(!status.silentFallbackDetected)
        let entry = try #require(status.kernels.first { $0.name == MuseGlimmerCPUEmbedOffload.kernelStatusName })
        #expect(entry.hitCount == UInt64(tokenBatches.count) && entry.fallbackCount == 0)
    }
}

extension MuseGlimmerCPUEmbedOffloadTests {
    @Test(
        "Affine quantized Stream.cpu embedding gather matches GPU QuantizedEmbedding across bits 4/3/8 and dtypes",
        arguments: [4, 3, 8],
        [DType.float16, .bfloat16, .float32]
    )
    func affineQuantizedCPUvsGPUEmbeddingParity(bits: Int, dtype: DType) throws {
        let dense = (MLXRandom.normal([256, 128], key: MLXRandom.key(UInt64(3920 + bits))) * Float(0.1)).asType(dtype)
        let qEmb = QuantizedEmbedding(weight: dense, groupSize: 64, bits: bits, mode: .affine)
        eval(qEmb)

        let offload = CPUEmbeddingOffloadDecision.offloadToCPU(savedMetalBytes: 18_432, projectedHeadroomBytes: 1_000_000)
        let tokenBatches: [MLXArray] = [
            MLXArray([Int32(23)]),
            MLXArray([Int32(3), 12, 12, 250, 100]),
            MLXArray([Int32(7), 8, 9, 10, 201, 202, 203, 204]).reshaped(2, 4),
        ]

        let (_, tel) = try MuseGlimmerCPUEmbedOffload.withTelemetryScope {
            for ids in tokenBatches {
                let gpuOut = qEmb(ids)
                let cpuOut = MuseGlimmerCPUEmbedOffload.gather(ids, from: qEmb, decision: offload)
                eval(gpuOut, cpuOut)
                try #require(cpuOut.shape == gpuOut.shape && cpuOut.dtype == gpuOut.dtype)
                #expect(isFinite(cpuOut.asType(.float32)).all().item(Bool.self))
                let err = PulsarDispatchTestFixtures.scaledMaxError(cpuOut, gpuOut)
                #expect(err <= PulsarDispatchTestFixtures.tolerance(for: dtype), "bits=\(bits) dtype=\(dtype) err=\(err)")
            }
            let emptyCPU = MuseGlimmerCPUEmbedOffload.gather(
                MLXArray.zeros([2, 0], dtype: .int32), from: qEmb, decision: offload
            )
            eval(emptyCPU)
            #expect(emptyCPU.shape == [2, 0, 128] && emptyCPU.dtype == dtype)
        }

        #expect(tel.cpuAffineGatherHits == tokenBatches.count + 1)
        #expect(tel.cpuDenseGatherHits == 0 && tel.gpuFallbackHits == 0)
    }

    @Test("TinyModel.make(.museGlimmerText) forward with CPU embed offload matches GPU logits for dense BF16 and affine Q4 (#228)")
    func tinyMuseGlimmerTextEndToEndCPUEmbedOffloadParity() throws {
        let model = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        model.train(false)
        model.update(parameters: model.parameters().mapValues { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 })
        eval(model)

        let thresholds = CPUEmbeddingOffloadThresholds(minThresholdBytes: 4_096, targetHeadroomBytes: 1_000_000)
        let tightMemory = CPUEmbeddingMemorySnapshot(recommendedWorkingSetBytes: 1_500_000, residentModelBytes: 1_000_000)
        let denseDecision = MuseGlimmerCPUEmbedOffload.evaluatePolicy(for: model, memory: tightMemory, thresholds: thresholds)
        try #require(denseDecision.shouldOffload)

        let ids1D = MLXArray([Int32(11), 29, 73])
        let ids2D = MLXArray([Int32(5), 17, 42, 108]).reshaped(1, 4)
        let ref1D = model(ids1D, cache: nil)
        let ref2D = model(ids2D, cache: nil)
        let (denseOffload, denseTel) = MuseGlimmerCPUEmbedOffload.withTelemetryScope {
            (
                MuseGlimmerCPUEmbedOffload.forward(ids1D, model: model, cache: nil, decision: denseDecision),
                MuseGlimmerCPUEmbedOffload.forward(ids2D, model: model, cache: nil, decision: denseDecision),
            )
        }
        eval(ref1D, ref2D, denseOffload.0, denseOffload.1)
        #expect(denseTel.cpuDenseGatherHits == 2)
        #expect(PulsarDispatchTestFixtures.scaledMaxError(denseOffload.0, ref1D) <= 2e-2)
        #expect(PulsarDispatchTestFixtures.scaledMaxError(denseOffload.1, ref2D) <= 2e-2)
        #expect((denseOffload.0.argMax(axis: -1) .== ref1D.argMax(axis: -1)).all().item(Bool.self))
        #expect((denseOffload.1.argMax(axis: -1) .== ref2D.argMax(axis: -1)).all().item(Bool.self))

        let qEmb = QuantizedEmbedding(model.model.embedTokens, groupSize: 64, bits: 4, mode: .affine)
        model.model.update(modules: ModuleChildren(values: ["embed_tokens": .value(qEmb)]))
        eval(model)

        let qDecision = MuseGlimmerCPUEmbedOffload.evaluatePolicy(for: model, memory: tightMemory, thresholds: thresholds)
        try #require(qDecision.shouldOffload)
        let refQ = model(ids2D, cache: nil)
        let (offloadQ, qTel) = MuseGlimmerCPUEmbedOffload.withTelemetryScope {
            MuseGlimmerCPUEmbedOffload.forward(ids2D, model: model, cache: nil, decision: qDecision)
        }
        eval(refQ, offloadQ)
        #expect(qTel.cpuAffineGatherHits == 1)
        #expect(PulsarDispatchTestFixtures.scaledMaxError(offloadQ, refQ) <= 2e-2)
        #expect((offloadQ.argMax(axis: -1) .== refQ.argMax(axis: -1)).all().item(Bool.self))

        let encoded = try JSONEncoder().encode(qTel)
        let decoded = try JSONDecoder().decode(MuseGlimmerCPUEmbedTelemetrySnapshot.self, from: encoded)
        #expect(decoded == qTel)
    }
}

extension MuseGlimmerCPUEmbedOffloadTests {
    @Test("Raw affine gathers reject malformed layouts before MLX and preserve valid empty batches")
    func affineInputBounds() {
        let ids = MLXArray([Int32(0)]).reshaped(1, 1)
        let weight = MLXArray.zeros([2, 8], dtype: .uint32)
        let scales = MLXArray.ones([2, 1], dtype: .float16)
        let biases = MLXArray.zeros([2, 1], dtype: .float16)
        let invalid: [(MLXArray, MLXArray, MLXArray, MLXArray, Int, Int)] = [
            (ids, weight, scales, biases, 64, .max),
            (ids, weight, scales, biases, 64, 5),
            (ids, weight, scales, biases, 64, 0),
            (ids, weight, scales, biases, .max, 4),
            (ids, weight, scales, biases, .min, 4),
            (ids, weight, scales, biases, 32, 4),
            (ids, weight.asType(.int32), scales, biases, 64, 4),
            (ids, weight, scales, biases.asType(.float32), 64, 4),
            (ids, weight, scales, biases.reshaped(1, 2), 64, 4),
            (ids, weight, scales.flattened(), biases, 64, 4),
            (ids, MLXArray.zeros([2, 7], dtype: .uint32), scales, biases, 64, 4),
            (ids.asType(.float32), weight, scales, biases, 64, 4),
        ]
        let (_, stats) = MuseGlimmerCPUEmbedOffload.withTelemetryScope {
            for (tokens, packed, scale, bias, groupSize, bits) in invalid {
                let result = MuseGlimmerCPUEmbedOffload.gatherAffineOnCPU(
                    tokenIds: tokens, weight: packed, scales: scale, biases: bias, groupSize: groupSize, bits: bits
                )
                #expect(result.shape == [1, 1, 0])
            }
            let empty = MuseGlimmerCPUEmbedOffload.gatherAffineOnCPU(
                tokenIds: MLXArray.zeros([2, 0], dtype: .int32), weight: weight, scales: scales,
                biases: biases, groupSize: 64, bits: 4
            )
            #expect(empty.shape == [2, 0, 64])
        }
        #expect(stats.cpuAffineGatherHits == 1)
        #expect(stats.gpuFallbackHits == invalid.count)
    }
}
