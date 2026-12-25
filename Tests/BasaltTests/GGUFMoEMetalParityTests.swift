import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("GGUF MoE Metal SwitchLinear and prefill GEMM parity (#1759, #228)", .serialized)
struct GGUFMoEMetalParityTests {
    static let targetTypes: [GGMLType] = [.q4K, .q5K, .q6K, .iq4XS]
    static let oddTokenCounts: [Int] = [1, 3, 9]

    static func halfOffsets(_ type: GGMLType) -> [Int] {
        switch type {
        case .q4K, .q5K: [0, 2]
        case .q6K: [208]
        case .iq4XS: [0]
        default: []
        }
    }

    static func makeBlocks(type: GGMLType, count: Int, seed: UInt64, scale: Float16 = 0.002) -> [UInt8] {
        var state = seed &+ 0x9E37_79B9_7F4A_7C15
        var bytes = (0 ..< count * type.block.bytes).map { _ in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return UInt8(truncatingIfNeeded: state >> 33)
        }
        for block in 0 ..< count {
            let base = block * type.block.bytes
            for offset in halfOffsets(type) {
                bytes[base + offset] = UInt8(scale.bitPattern & 0xff)
                bytes[base + offset + 1] = UInt8(scale.bitPattern >> 8)
            }
        }
        return bytes
    }

    static func maxAbsAndRelError(_ actual: [Float], _ reference: [Float]) -> (abs: Float, rel: Float) {
        precondition(actual.count == reference.count)
        var maxAbs: Float = 0
        var maxRef: Float = 0
        for index in actual.indices {
            let diff = abs(actual[index] - reference[index])
            if diff > maxAbs { maxAbs = diff }
            let mag = abs(reference[index])
            if mag > maxRef { maxRef = mag }
        }
        return (maxAbs, maxRef > 0 ? maxAbs / maxRef : maxAbs)
    }

    @Test("Block specs match GGUF K-quant and IQ4_XS byte layouts and reject overflow")
    func specAndOverflowValidation() throws {
        #expect(GGUFMoEKernelSpec.spec(for: .q4K)?.blockBytes == 144)
        #expect(GGUFMoEKernelSpec.spec(for: .q5K)?.blockBytes == 176)
        #expect(GGUFMoEKernelSpec.spec(for: .q6K)?.blockBytes == 210)
        #expect(GGUFMoEKernelSpec.spec(for: .iq4XS)?.blockBytes == 136)
        #expect(GGUFMoEKernelSpec.spec(for: .q4_0) == nil)
        let plan = try GGUFMoEKernelSpecCore.validateWeights(
            type: .q6K,
            experts: 5,
            outFeatures: 13,
            inFeatures: 512,
            actualWeightBytes: 5 * 13 * 2 * 210
        )
        #expect(plan.rowBytes == 420)
        #expect(plan.expertBytes == 5460)
        #expect(try GGUFMoEKernelSpecCore.validateOffset(plan: plan, expert: 4, row: 12, block: 1) == 27090)
        #expect(throws: GGUFMoEValidationError.expertIndexOutOfRange(index: 5, experts: 5)) {
            _ = try GGUFMoEKernelSpecCore.validateOffset(plan: plan, expert: 5, row: 0, block: 0)
        }
        #expect(throws: GGUFMoEValidationError.unsupportedType(.q4_0)) {
            _ = try GGUFMoEKernelSpecCore.validateWeights(type: .q4_0, experts: 1, outFeatures: 1, inFeatures: 256, actualWeightBytes: 144)
        }
        #expect(throws: GGUFMoEValidationError.unalignedColumns(columns: 128, blockElements: 256)) {
            _ = try GGUFMoEKernelSpecCore.validateWeights(type: .q4K, experts: 1, outFeatures: 1, inFeatures: 128, actualWeightBytes: 144)
        }
        #expect(throws: GGUFMoEValidationError.weightByteOverflow) {
            _ = try GGUFMoEKernelSpecCore.validateWeights(type: .q6K, experts: Int.max, outFeatures: Int.max, inFeatures: 256, actualWeightBytes: 0)
        }
        #expect(throws: GGUFMoEValidationError.weightByteMismatch(expected: 210, actual: 209)) {
            _ = try GGUFMoEKernelSpecCore.validateWeights(type: .q6K, experts: 1, outFeatures: 1, inFeatures: 256, actualWeightBytes: 209)
        }
    }

    @Test("SwitchLinear rejects invalid expert index and misaligned columns cleanly")
    func switchLinearFallbacks() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let x = MLXRandom.normal([2, 128], key: MLXRandom.key(11))
        let inds = MLXArray([Int32(0), Int32(1)], [2, 1])
        let w = MLXArray.zeros([2, 8, 144], dtype: .uint8)
        #expect(GGUFMoEMetalKernels.switchLinear(x: x, expertInds: inds, weights: w, type: .q4K) == nil)
        let badTypeX = MLXRandom.normal([2, 256], key: MLXRandom.key(12))
        let badTypeW = MLXArray.zeros([2, 8, 144], dtype: .uint8)
        #expect(GGUFMoEMetalKernels.switchLinear(x: badTypeX, expertInds: inds, weights: badTypeW, type: .q4_0) == nil)
        #expect(GGUFMoEMetalKernels.prefillGEMM(x: badTypeX, weights: badTypeW, type: .q6K, expertIndex: 2) == nil)
    }

    @Test("Fused SwitchLinear matches GGUFDequant CPU reference and exact expert routing", arguments: targetTypes, oddTokenCounts)
    func switchLinearParity(type: GGMLType, tokens: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (experts, topK, outFeatures, inFeatures) = (5, 3, 13, 512)
        let blocksPerRow = inFeatures / type.block.elements
        let rowBytes = blocksPerRow * type.block.bytes
        let bytes = Self.makeBlocks(
            type: type,
            count: experts * outFeatures * blocksPerRow,
            seed: UInt64(type.rawValue) &* 31 &+ UInt64(tokens)
        )
        let plan = try GGUFMoEKernelSpecCore.validateWeights(
            type: type,
            experts: experts,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            actualWeightBytes: UInt64(bytes.count)
        )
        let indsInt: [Int] = (0 ..< tokens * topK).map { ($0 * 2 + 1) % experts }
        let x = MLXRandom.normal([tokens, inFeatures], key: MLXRandom.key(UInt64(tokens) &+ 100))
        let xCPU = x.asType(.float32).asArray(Float.self)
        let routing = GGUFMoERouting(expertInds: indsInt, rows: tokens, topK: topK)
        let reference = try GGUFMoEKernelSpecCore.moeSwitchGEMM(x: xCPU, weights: bytes, routing: routing, plan: plan)
        let w = MLXArray(bytes, [experts, outFeatures, rowBytes])
        let expertInds = MLXArray(indsInt.map(Int32.init), [tokens, topK])
        let actual = try #require(GGUFMoEMetalKernels.switchLinear(x: x, expertInds: expertInds, weights: w, type: type))
        #expect(actual.shape == [tokens, topK, outFeatures])
        let err = Self.maxAbsAndRelError(actual.asType(.float32).asArray(Float.self), reference)
        #expect(err.abs < 2e-2 && err.rel < 1e-4, "\(type.name) M=\(tokens) abs=\(err.abs) rel=\(err.rel)")
        let bfX = x.asType(.bfloat16)
        let bfActual = try #require(GGUFMoEMetalKernels.switchLinear(x: bfX, expertInds: expertInds, weights: w, type: type))
        #expect(bfActual.dtype == .bfloat16 && bfActual.shape == [tokens, topK, outFeatures])
        let bfErr = Self.maxAbsAndRelError(bfActual.asType(.float32).asArray(Float.self), reference)
        #expect(bfErr.rel < 2e-2, "\(type.name) bf16 M=\(tokens) abs=\(bfErr.abs) rel=\(bfErr.rel)")
    }

    @Test("Tiled prefill GEMM matches GGUFDequant CPU reference on odd token counts", arguments: targetTypes, oddTokenCounts)
    func prefillGEMMParity(type: GGMLType, tokens: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (experts, outFeatures, inFeatures, selectedExpert) = (3, 17, 512, 2)
        let blocksPerRow = inFeatures / type.block.elements
        let rowBytes = blocksPerRow * type.block.bytes
        let bytes = Self.makeBlocks(
            type: type,
            count: experts * outFeatures * blocksPerRow,
            seed: UInt64(type.rawValue) &* 97 &+ UInt64(tokens)
        )
        let plan = try GGUFMoEKernelSpecCore.validateWeights(
            type: type,
            experts: experts,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            actualWeightBytes: UInt64(bytes.count)
        )
        let indsInt = [Int](repeating: selectedExpert, count: tokens)
        let x = MLXRandom.normal([tokens, inFeatures], key: MLXRandom.key(UInt64(tokens) &+ 200))
        let xCPU = x.asType(.float32).asArray(Float.self)
        let routing = GGUFMoERouting(expertInds: indsInt, rows: tokens, topK: 1)
        let reference = try GGUFMoEKernelSpecCore.moeSwitchGEMM(x: xCPU, weights: bytes, routing: routing, plan: plan)
        let w = MLXArray(bytes, [experts, outFeatures, rowBytes])
        let actual = try #require(
            GGUFMoEMetalKernels.prefillGEMM(x: x, weights: w, type: type, expertIndex: selectedExpert)
        )
        #expect(actual.shape == [tokens, outFeatures])
        let err = Self.maxAbsAndRelError(actual.asType(.float32).asArray(Float.self), reference)
        #expect(err.abs < 2e-2 && err.rel < 1e-4, "\(type.name) prefill M=\(tokens) abs=\(err.abs) rel=\(err.rel)")
        let denseW = w[selectedExpert]
        let denseOut = try #require(GGUFMoEMetalKernels.prefillGEMM(x: x, weights: denseW, type: type))
        let denseErr = Self.maxAbsAndRelError(denseOut.asType(.float32).asArray(Float.self), reference)
        #expect(denseErr.abs < 2e-2, "\(type.name) dense prefill M=\(tokens) abs=\(denseErr.abs)")
    }

    @Test("SwitchLinear supports xPerSlot activations for MoE down projections")
    func switchLinearPerSlotParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (type, tokens, experts, topK, outFeatures, inFeatures) = (GGMLType.iq4XS, 3, 4, 2, 11, 256)
        let rowBytes = (inFeatures / type.block.elements) * type.block.bytes
        let bytes = Self.makeBlocks(type: type, count: experts * outFeatures, seed: 777)
        let plan = try GGUFMoEKernelSpecCore.validateWeights(
            type: type,
            experts: experts,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            actualWeightBytes: UInt64(bytes.count)
        )
        let indsInt = [0, 3, 2, 1, 3, 0]
        let x = MLXRandom.normal([tokens * topK, inFeatures], key: MLXRandom.key(303))
        let xCPU = x.asType(.float32).asArray(Float.self)
        let routing = GGUFMoERouting(expertInds: indsInt, rows: tokens, topK: topK, xPerSlot: true)
        let reference = try GGUFMoEKernelSpecCore.moeSwitchGEMM(x: xCPU, weights: bytes, routing: routing, plan: plan)
        let w = MLXArray(bytes, [experts, outFeatures, rowBytes])
        let inds = MLXArray(indsInt.map(Int32.init), [tokens, topK])
        let actual = try #require(GGUFMoEMetalKernels.switchLinear(x: x, expertInds: inds, weights: w, type: type))
        #expect(actual.shape == [tokens, topK, outFeatures])
        let err = Self.maxAbsAndRelError(actual.asType(.float32).asArray(Float.self), reference)
        #expect(err.abs < 2e-2 && err.rel < 1e-4, "iq4XS perSlot abs=\(err.abs) rel=\(err.rel)")
    }
}
