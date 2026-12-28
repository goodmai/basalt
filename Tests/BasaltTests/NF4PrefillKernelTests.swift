import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Fused multi-row NF4 prefill GEMM Metal kernel parity, shapes, dtypes, telemetry, and TinyModel admission (#1779, #228)", .serialized, NF4TelemetryScope())
struct NF4PrefillKernelTests {
    static let allRowCounts = [1, 2, 7, 16, 33, 64, 129]

    static func seedOffset(for dtype: DType) -> UInt64 {
        switch dtype {
        case .float16: 1
        case .bfloat16: 2
        default: 3
        }
    }

    static func tolerance(for dtype: DType) -> Float {
        switch dtype {
        case .float32: 1e-4
        case .float16: 5e-3
        default: 1e-2
        }
    }

    static func referenceMatmul(_ x: MLXArray, codes: MLXArray, scales: MLXArray, groupSize: Int) -> MLXArray {
        let dense = NF4Metal.dequantized(codes, scales: scales, groupSize: groupSize, dtype: .float32)
        return matmul(x.asType(.float32), dense.T)
    }

    static func relativeMaxError(_ actual: MLXArray, _ expected: MLXArray) -> Float {
        let diff = abs(actual.asType(.float32) - expected).max().item(Float.self)
        let denom = max(abs(expected).max().item(Float.self), Float(1e-6))
        return diff / denom
    }

    static func assertParity(
        _ x: MLXArray,
        codes: MLXArray,
        scales: MLXArray,
        groupSize: Int,
        label: String
    ) {
        let actual = NF4Metal.matmul(x, codes: codes, scales: scales, groupSize: groupSize)
        let expected = referenceMatmul(x, codes: codes, scales: scales, groupSize: groupSize)
        eval(actual, expected)
        #expect(actual.dtype == x.dtype, "\(label): dtype mismatch")
        #expect(actual.shape == Array(x.shape.dropLast()) + [codes.dim(0)], "\(label): shape mismatch")
        #expect(isFinite(actual.asType(.float32)).all().item(Bool.self), "\(label): non-finite output")
        let error = relativeMaxError(actual, expected)
        #expect(error < tolerance(for: x.dtype), "\(label): relMaxErr \(error)")
    }

    @Test("Prefill and decode row counts M in {1, 2, 7, 16, 33, 64, 129} match NF4Metal.dequantized reference across groupSize 32, 64, and 128",
          arguments: [32, 64, 128])
    func rowCountsAcrossGroupSizes(groupSize: Int) {
        withRandomState(MLXRandom.RandomState(seed: UInt64(1779 + groupSize))) {
            let (codes, scales) = NF4Metal.quantized(MLXRandom.normal([97, 256]) * 0.05, groupSize: groupSize)
            eval(codes, scales)
            for rows in Self.allRowCounts {
                let x = MLXRandom.normal([rows, 256]).asType(.bfloat16)
                let decodeBefore = NF4Metal.nf4DecodeHits
                let prefillBefore = NF4Metal.nf4PrefillHits
                Self.assertParity(x, codes: codes, scales: scales, groupSize: groupSize, label: "g\(groupSize) M\(rows)")
                if Device.defaultDevice() == .gpu {
                    if rows == 1 {
                        #expect(NF4Metal.nf4DecodeHits == decodeBefore + 1)
                        #expect(NF4Metal.nf4PrefillHits == prefillBefore)
                    } else {
                        #expect(NF4Metal.nf4PrefillHits == prefillBefore + 1)
                        #expect(NF4Metal.nf4DecodeHits == decodeBefore)
                    }
                }
            }
        }
    }

    @Test("All 27 (dtype, groupSize, BM) Metal template variants and mixed scale dtypes compile and match dequantized reference",
          arguments: [DType.float16, .bfloat16, .float32])
    func fullTemplateMatrixAndMixedScales(dtype: DType) {
        withRandomState(MLXRandom.RandomState(seed: 17790 + Self.seedOffset(for: dtype))) {
            for groupSize in [32, 64, 128] {
                let (codes, rawScales) = NF4Metal.quantized(MLXRandom.normal([131, 256]) * 0.04, groupSize: groupSize)
                let scales = rawScales.asType(dtype)
                eval(codes, rawScales, scales)
                for rows in [2, 12, 33] {
                    let x = MLXRandom.normal([rows, 256]).asType(dtype)
                    Self.assertParity(x, codes: codes, scales: rawScales, groupSize: groupSize, label: "\(dtype)/fp16 g\(groupSize) M\(rows)")
                    Self.assertParity(x, codes: codes, scales: scales, groupSize: groupSize, label: "\(dtype)/\(dtype) g\(groupSize) M\(rows)")
                }
            }
        }
    }

    @Test("Non-power-of-two N and DJ-12 small constant-space buffers (< 8 elements) produce exact parity without OOB access",
          arguments: [
            (1, 32, 32),
            (3, 64, 64),
            (7, 128, 128),
            (17, 96, 32),
            (63, 128, 64),
            (65, 256, 128),
            (129, 192, 64),
            (255, 128, 32),
          ])
    func nonPowerOfTwoAndSmallConstantBuffers(outputs: Int, inputs: Int, groupSize: Int) {
        withRandomState(MLXRandom.RandomState(seed: UInt64(outputs * 31 + inputs + groupSize))) {
            let (codes, scales) = NF4Metal.quantized(MLXRandom.normal([outputs, inputs]) * 0.06, groupSize: groupSize)
            eval(codes, scales)
            for rows in [2, 7, 16, 33] {
                let x = MLXRandom.normal([rows, inputs]).asType(.float32)
                Self.assertParity(
                    x, codes: codes, scales: scales, groupSize: groupSize,
                    label: "N\(outputs) K\(inputs) g\(groupSize) M\(rows)"
                )
            }
        }
    }
}

extension NF4PrefillKernelTests {
    @Test("Batched 3D [B, T, K] inputs preserve leading dimensions and match dequantized reference across dtypes and group sizes",
          arguments: [DType.float16, .bfloat16, .float32])
    func batched3DInputsParity(dtype: DType) {
        let shapes: [(batch: Int, seq: Int, inputs: Int, outputs: Int, groupSize: Int)] = [
            (2, 1, 128, 73, 32),
            (3, 7, 128, 95, 64),
            (2, 64, 256, 130, 128),
            (1, 129, 192, 67, 64),
        ]
        withRandomState(MLXRandom.RandomState(seed: 4200 + Self.seedOffset(for: dtype))) {
            for spec in shapes {
                let (codes, scales) = NF4Metal.quantized(
                    MLXRandom.normal([spec.outputs, spec.inputs]) * 0.03,
                    groupSize: spec.groupSize
                )
                let x = MLXRandom.normal([spec.batch, spec.seq, spec.inputs]).asType(dtype)
                let prefillBefore = NF4Metal.nf4PrefillHits
                Self.assertParity(
                    x, codes: codes, scales: scales, groupSize: spec.groupSize,
                    label: "3D[\(spec.batch),\(spec.seq),\(spec.inputs)] N\(spec.outputs) g\(spec.groupSize) \(dtype)"
                )
                if Device.defaultDevice() == .gpu {
                    #expect(NF4Metal.nf4PrefillHits == prefillBefore + 1)
                }
            }
        }
    }

    @Test("Large prefill M = 256 and 512, non-contiguous sliced/transposed inputs, zero rows, and high-magnitude BF16 activations stay finite and exact")
    func largePrefillAndEdgeCases() {
        withRandomState(MLXRandom.RandomState(seed: 17799)) {
            let (codes, scales) = NF4Metal.quantized(MLXRandom.normal([195, 256]) * 0.02, groupSize: 64)
            eval(codes, scales)
            for rows in [256, 512] {
                let x = MLXRandom.normal([rows, 256]).asType(.bfloat16)
                Self.assertParity(x, codes: codes, scales: scales, groupSize: 64, label: "large M\(rows)")
            }
            let transposed = MLXRandom.normal([256, 40]).asType(.float32).transposed()[1 ..< 34, 0...]
            Self.assertParity(transposed, codes: codes, scales: scales, groupSize: 64, label: "non-contiguous")
            let zeroRows = MLXArray.zeros([19, 256], dtype: .float16)
            let zeroOut = NF4Metal.matmul(zeroRows, codes: codes, scales: scales, groupSize: 64)
            eval(zeroOut)
            #expect(abs(zeroOut.asType(.float32)).max().item(Float.self) == 0)
            let largeBF16 = (MLXRandom.normal([35, 256]) * 2000.0).asType(.bfloat16)
            Self.assertParity(largeBF16, codes: codes, scales: scales, groupSize: 64, label: "large-bf16")
        }
    }

    @Test("Prefill planner tile selection, atomic telemetry counters, training fallback, and CPU fallback behave deterministically")
    func planTelemetryAndFallbacks() {
        NF4Metal.resetTelemetryCounters()
        #expect(NF4Metal.nf4DecodeHits == 0 && NF4Metal.nf4PrefillHits == 0)
        withRandomState(MLXRandom.RandomState(seed: 17791)) {
            let (codes, scales) = NF4Metal.quantized(MLXRandom.normal([75, 128]) * 0.05, groupSize: 64)
            eval(codes, scales)
            #expect(NF4Metal.prefillPlan(x2d: MLXArray.zeros([1, 128]), codes: codes, scales: scales, groupSize: 64) == nil)
            #expect(NF4Metal.prefillPlan(x2d: MLXArray.zeros([5, 128]), codes: codes, scales: scales, groupSize: 64)?.tileM == 8)
            #expect(NF4Metal.prefillPlan(x2d: MLXArray.zeros([12, 128]), codes: codes, scales: scales, groupSize: 64)?.tileM == 16)
            #expect(NF4Metal.prefillPlan(x2d: MLXArray.zeros([65, 128]), codes: codes, scales: scales, groupSize: 64)?.tileM == 32)
            #expect(NF4Metal.prefillPlan(x2d: MLXArray.zeros([16, 128]), codes: codes, scales: scales, groupSize: 16) == nil)

            let x1 = MLXRandom.normal([1, 128]).asType(.bfloat16)
            let x16 = MLXRandom.normal([16, 128]).asType(.bfloat16)
            eval(NF4Metal.matmul(x1, codes: codes, scales: scales, groupSize: 64))
            if Device.defaultDevice() == .gpu {
                #expect(NF4Metal.nf4DecodeHits == 1 && NF4Metal.nf4PrefillHits == 0)
            }
            eval(NF4Metal.matmul(x16, codes: codes, scales: scales, groupSize: 64))
            if Device.defaultDevice() == .gpu {
                #expect(NF4Metal.nf4DecodeHits == 1 && NF4Metal.nf4PrefillHits == 1)
            }

            let decodeAfterMetal = NF4Metal.nf4DecodeHits
            let prefillAfterMetal = NF4Metal.nf4PrefillHits
            let trainOut = NF4Metal.matmul(x16, codes: codes, scales: scales, groupSize: 64, training: true)
            let cpuOut = Device.withDefaultDevice(.cpu) {
                NF4Metal.matmul(x16, codes: codes, scales: scales, groupSize: 64)
            }
            let ref = Self.referenceMatmul(x16, codes: codes, scales: scales, groupSize: 64)
            eval(trainOut, cpuOut, ref)
            #expect(NF4Metal.nf4DecodeHits == decodeAfterMetal && NF4Metal.nf4PrefillHits == prefillAfterMetal)
            #expect(Self.relativeMaxError(trainOut, ref) < 1e-2)
            #expect(Self.relativeMaxError(cpuOut, ref) < 1e-2)
        }
    }

    @Test("TinyModel.make(.qwen3Small) quantized to NF4 g64 matches dense-dequantized control on 19-token prefill and 1-token decode (#228)")
    func tinyModelPrefillAndDecodeParity() throws {
        let nf4Model = try TinyModel.make(.qwen3Small)
        let refModel = try TinyModel.make(.qwen3Small)
        NF4NativeLoader.quantize(model: nf4Model, groupSize: 64) { _, _ in true }
        NF4NativeLoader.quantize(model: refModel, groupSize: 64) { _, _ in true }
        let denseUpdates: [(String, Module)] = refModel.namedModules().compactMap { path, module in
            guard let nf4 = module as? NF4Linear else { return nil }
            let dense = NF4Metal.dequantized(nf4.weight, scales: nf4.scales, groupSize: nf4.groupSize, dtype: .float32)
            return (path, Linear(weight: dense, bias: nf4.bias))
        }
        try #require(!denseUpdates.isEmpty)
        refModel.update(modules: ModuleChildren.unflattened(denseUpdates))
        refModel.invalidateCompiledTraces()
        nf4Model.train(false)
        refModel.train(false)
        eval(nf4Model)
        eval(refModel)

        let prompt = MLXArray((0 ..< 19).map { Int32(($0 * 7 + 3) % 256) }).reshaped(1, 19)
        let nf4Cache = try nf4Model.newCache(parameters: nil)
        let refCache = try refModel.newCache(parameters: nil)
        let prefillBefore = NF4Metal.nf4PrefillHits
        let nf4Prefill = nf4Model(prompt, cache: nf4Cache)
        let refPrefill = refModel(prompt, cache: refCache)
        eval(nf4Prefill, refPrefill)
        if Device.defaultDevice() == .gpu {
            #expect(NF4Metal.nf4PrefillHits > prefillBefore)
        }
        let prefillDiff = abs(nf4Prefill.asType(.float32) - refPrefill.asType(.float32)).max().item(Float.self)
        #expect(prefillDiff < 1e-2, "TinyModel prefill maxAbsDiff \(prefillDiff)")
        let nf4Next = argMax(nf4Prefill[0..., -1, 0...], axis: -1).item(Int.self)
        let refNext = argMax(refPrefill[0..., -1, 0...], axis: -1).item(Int.self)
        #expect(nf4Next == refNext)

        let decodeBefore = NF4Metal.nf4DecodeHits
        let stepToken = MLXArray([Int32(nf4Next)]).reshaped(1, 1)
        let nf4Decode = nf4Model(stepToken, cache: nf4Cache)
        let refDecode = refModel(stepToken, cache: refCache)
        eval(nf4Decode, refDecode)
        if Device.defaultDevice() == .gpu {
            #expect(NF4Metal.nf4DecodeHits > decodeBefore)
        }
        let decodeDiff = abs(nf4Decode.asType(.float32) - refDecode.asType(.float32)).max().item(Float.self)
        #expect(decodeDiff < 1e-2, "TinyModel decode maxAbsDiff \(decodeDiff)")
        #expect(argMax(nf4Decode[0..., -1, 0...], axis: -1).item(Int.self) == argMax(refDecode[0..., -1, 0...], axis: -1).item(Int.self))
    }
}

private struct NF4TelemetryScope: SuiteTrait, TestTrait, TestScoping {
    var isRecursive: Bool { true }

    func scopeProvider(for test: Test, testCase: Test.Case?) -> Self? {
        testCase == nil ? nil : self
    }

    func provideScope(
        for test: Test, testCase: Test.Case?, performing function: @Sendable () async throws -> Void
    ) async throws {
        try await NF4Metal.withTelemetryScope(performing: function)
    }
}

@Suite(NF4TelemetryScope())
struct NF4TelemetryTests {
    @Test
    func parallelScopesCountEveryDispatchIndependently() async {
        NF4Metal.recordDecodeHit()
        await withTaskGroup(of: Void.self) { group in
            for count in [2, 5] {
                group.addTask {
                    let registry = NativeKernelStatusRegistry()
                    await NF4Metal.withTelemetryScope(registry: registry) {
                        #expect(NF4Metal.nf4DecodeHits == 0)
                        for _ in 0 ..< count {
                            NF4Metal.recordPrefillHit()
                        }
                        #expect(NF4Metal.nf4PrefillHits == count)
                        #expect(registry.snapshot().customKernelHits == UInt64(count))
                        registry.reset()
                        NF4Metal.recordDecodeHit()
                        NF4Metal.recordPrefillHit()
                        #expect(registry.snapshot().customKernelHits == 2)
                        NF4Metal.resetTelemetryCounters()
                        #expect(NF4Metal.nf4PrefillHits == 0)
                        #expect(NF4Metal.nf4DecodeHits == 0)
                    }
                }
            }
        }
        #expect(NF4Metal.nf4DecodeHits == 1)
        #expect(NF4Metal.nf4PrefillHits == 0)
    }
}
