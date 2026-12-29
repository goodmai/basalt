import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W46MidmaxHadamardOPQSpecTests", .serialized)
struct W46MidmaxHadamardOPQSpecTests {
    @Test("Exact IEEE/OCP round-half-to-even holds on all seven E2M1 midpoints and immediate neighbors")
    func exactRoundHalfToEvenOnAllSevenE2M1Midpoints() {
        let expectedEvenCodes: [UInt8] = [0, 2, 2, 4, 4, 6, 6]
        let expectedDecoded: [Double] = [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]
        let lowerCodes: [UInt8] = [0, 1, 2, 3, 4, 5, 6]
        let upperCodes: [UInt8] = [1, 2, 3, 4, 5, 6, 7]
        for index in MidmaxScaleSelector.e2m1Midpoints.indices {
            let midpoint = MidmaxScaleSelector.e2m1Midpoints[index]
            let posCode = MidmaxScaleSelector.quantizeE2M1Code(midpoint)
            let negCode = MidmaxScaleSelector.quantizeE2M1Code(-midpoint)
            #expect(posCode == expectedEvenCodes[index])
            #expect((posCode & 0x01) == 0)
            #expect(negCode == (0x08 | expectedEvenCodes[index]))
            #expect((negCode & 0x01) == 0)
            #expect(MidmaxScaleSelector.decodeE2M1Code(posCode) == expectedDecoded[index])
            #expect(abs(MidmaxScaleSelector.decodeE2M1Code(negCode)) == expectedDecoded[index])
            #expect(MidmaxScaleSelector.quantizeE2M1Code(midpoint.nextDown) == lowerCodes[index])
            #expect(MidmaxScaleSelector.quantizeE2M1Code(midpoint.nextUp) == upperCodes[index])
            #expect(MidmaxScaleSelector.quantizeE2M1Code((-midpoint).nextUp) == (0x08 | lowerCodes[index]))
            #expect(MidmaxScaleSelector.quantizeE2M1Code((-midpoint).nextDown) == (0x08 | upperCodes[index]))
        }
        #expect(MidmaxScaleSelector.quantizeE2M1Code(Double.nan) == 0)
        #expect(MidmaxScaleSelector.quantizeE2M1Code(Double.infinity) == 7)
        #expect(MidmaxScaleSelector.quantizeE2M1Code(-Double.infinity) == 15)
        #expect(MidmaxScaleSelector.e8m0ScaleDouble(forByte: 0xFF).isNaN)
        #expect(MidmaxScaleSelector.e8m0ScaleDouble(forByte: 127) == 1.0)
    }

    @Test("Midmax E8M0 selector strictly beats standard absmax on outlier-heavy blocks in FP64", arguments: MidmaxMicroFormat.allCases)
    func midmaxScaleSelectorBeatsAbsmaxInFP64(format: MidmaxMicroFormat) throws {
        let block = Self.makeOutlierBlock(groupSize: format.groupSize, outlierValue: 6.5)
        let kurtosis = try MidmaxScaleSelector.kurtosis(block)
        #expect(kurtosis > 10.0)
        let midmax = try MidmaxScaleSelector.selectScale(for: block, format: format, useMidmax: true)
        let absmax = try MidmaxScaleSelector.selectScale(for: block, format: format, useMidmax: false)
        #expect(absmax.strategy == .absmax)
        #expect(absmax.exponent == 1)
        #expect(midmax.strategy == .midmax)
        #expect(midmax.exponent == 0)
        #expect(midmax.scale == 1.0)
        #expect(midmax.selectedMSE < absmax.selectedMSE)
        #expect(midmax.standardAbsmaxMSE == absmax.selectedMSE)
        for peak in [0.001, 0.5, 3.2, 4.6, 5.5, 6.5, 9.5, 12.0] {
            let scaledBlock = Self.makeOutlierBlock(groupSize: format.groupSize, outlierValue: Float(peak))
            let chosen = try MidmaxScaleSelector.selectScale(for: scaledBlock, format: format, useMidmax: true)
            #expect(chosen.selectedMSE <= chosen.standardAbsmaxMSE)
        }
        let zeros = [Float](repeating: 0.0, count: format.groupSize)
        let zeroSel = try MidmaxScaleSelector.selectScale(for: zeros, format: format, useMidmax: true)
        #expect(zeroSel.strategy == .zeroBlock)
        #expect(zeroSel.selectedMSE == 0.0)
        let packed = try MidmaxScaleSelector.packE2M1Nibbles(midmax.codes)
        let unpacked = try MidmaxScaleSelector.unpackE2M1Nibbles(packed, count: format.groupSize)
        #expect(unpacked == midmax.codes)
    }

    @Test("Orthonormal block Walsh-Hadamard satisfies H * H^T == I to 1e-5 for blockSize 16 and 32", arguments: [16, 32])
    func orthonormalBlockWalshHadamardExactTo1e5(blockSize: Int) throws {
        let identity = MLXArray.eye(blockSize, dtype: .float32)
        for seeded in [false, true] {
            let signs: MLXArray? = seeded
                ? MLXArray(SylvesterPaleyRHTCore.generateSigns(dimension: blockSize, seed: 0xBEEF), [blockSize])
                : nil
            let h = try MidmaxHadamardMXFP4Quantizer.orthonormalHadamardMatrix(blockSize: blockSize, signs: signs)
            let hhtErr = abs(matmul(h, h.T) - identity).max()
            let hthErr = abs(matmul(h.T, h) - identity).max()
            eval(hhtErr, hthErr)
            #expect(hhtErr.item(Float.self) < 1e-5)
            #expect(hthErr.item(Float.self) < 1e-5)
            let x2D = Self.makeOutlierWeightMatrix(rows: 4, cols: blockSize * 2, groupSize: blockSize)
            let fullSigns: MLXArray? = seeded
                ? MLXArray(SylvesterPaleyRHTCore.generateSigns(dimension: blockSize * 2, seed: 0xC0DE), [blockSize * 2])
                : nil
            let forward = try MidmaxHadamardMXFP4Quantizer.blockHadamardForward(x2D, signs: fullSigns, blockSize: blockSize)
            let restored = try MidmaxHadamardMXFP4Quantizer.blockHadamardInverse(forward, signs: fullSigns, blockSize: blockSize)
            let roundTripErr = abs(restored - x2D).max()
            eval(roundTripErr)
            #expect(roundTripErr.item(Float.self) < 1e-5)
        }
    }

    @Test("Midmax plus Block-Hadamard achieves strictly lower MSE than naive absmax MXFP4 and NVFP4 on kurtosis > 10 weights", arguments: MidmaxMicroFormat.allCases)
    func midmaxHadamardBeatsNaiveAbsmaxOnHighKurtosisWeights(format: MidmaxMicroFormat) throws {
        let rows = 16
        let cols = 64
        let rawValues = Self.makeOutlierWeightValues(rows: rows, cols: cols, groupSize: format.groupSize)
        let rawKurtosis = try MidmaxScaleSelector.kurtosis(rawValues)
        let rawExcessKurtosis = try MidmaxScaleSelector.excessKurtosis(rawValues)
        #expect(rawKurtosis > 10.0)
        #expect(rawExcessKurtosis > 10.0)
        let weight = MLXArray(rawValues, [rows, cols])
        let bias = MLXArray((0 ..< rows).map { Float($0) * 0.125 - 0.5 }, [rows])
        let naiveCfg = try MidmaxHadamardQuantConfig(
            format: format, blockSize: format.groupSize, useMidmax: false, applyHadamard: false
        )
        let midmaxHadamardCfg = try MidmaxHadamardQuantConfig(
            format: format, blockSize: format.groupSize, hadamardSeed: 77,
            globalScale: 1.0, useMidmax: true, applyHadamard: true
        )
        let naiveQuant = try MidmaxHadamardMXFP4Quantizer.quantize(weight, bias: bias, config: naiveCfg)
        let midmaxQuant = try MidmaxHadamardMXFP4Quantizer.quantize(weight, bias: bias, config: midmaxHadamardCfg)
        let naiveRecon = try MidmaxHadamardMXFP4Quantizer.dequantize(naiveQuant, outputDType: .float32)
        let midmaxRecon = try MidmaxHadamardMXFP4Quantizer.dequantize(midmaxQuant, outputDType: .float32)
        let naiveMSE = try MidmaxHadamardMXFP4Quantizer.reconstructionMSE(original: weight, reconstructed: naiveRecon)
        let midmaxMSE = try MidmaxHadamardMXFP4Quantizer.reconstructionMSE(original: weight, reconstructed: midmaxRecon)
        #expect(midmaxMSE < naiveMSE)
        #expect(midmaxMSE < naiveMSE * 0.5)
        let preservedBias = try #require(midmaxQuant.bias)
        let biasDiff = abs(preservedBias - bias).max()
        eval(biasDiff)
        #expect(biasDiff.item(Float.self) == 0.0)
        let scaledCfg = try MidmaxHadamardQuantConfig(
            format: format, blockSize: format.groupSize, hadamardSeed: 77,
            globalScale: 1.25, useMidmax: true, applyHadamard: true
        )
        let scaledQuant = try MidmaxHadamardMXFP4Quantizer.quantize(weight, bias: bias, config: scaledCfg)
        let scaledRecon = try MidmaxHadamardMXFP4Quantizer.dequantize(scaledQuant, outputDType: .float32)
        let scaledMSE = try MidmaxHadamardMXFP4Quantizer.reconstructionMSE(original: weight, reconstructed: scaledRecon)
        #expect(scaledQuant.globalScale == 1.25)
        #expect(scaledMSE < naiveMSE)
        let expectedSpatialMSE = scaledQuant.rotatedBlockMSE * Double(1.25 * 1.25)
        #expect(abs(scaledMSE - expectedSpatialMSE) < 1e-4)
        let moeWeight = MLXArray(rawValues + rawValues, [2, rows, cols]).asType(.bfloat16)
        let moeBias = MLXArray([Float](repeating: 0.25, count: 2 * rows), [2, rows]).asType(.bfloat16)
        let moeQuant = try MidmaxHadamardMXFP4Quantizer.quantize(moeWeight, bias: moeBias, config: midmaxHadamardCfg)
        let moeRecon = try MidmaxHadamardMXFP4Quantizer.dequantize(moeQuant)
        #expect(moeRecon.shape == [2, rows, cols])
        #expect(moeRecon.dtype == .bfloat16)
        let moeMSE = try MidmaxHadamardMXFP4Quantizer.reconstructionMSE(original: moeWeight, reconstructed: moeRecon)
        #expect(moeMSE < naiveMSE)
    }
}

extension W46MidmaxHadamardOPQSpecTests {
    @Test("OPQSpecPlanner respects memory budget, protects heads, and raises precision on high-KL drafter layers", arguments: OPQSpecDrafterFamily.allCases)
    func opqSpecPlannerProtectsHeadsAndPrioritizesHighKLLayers(family: OPQSpecDrafterFamily) throws {
        let layers = try Self.makeDrafterLayers()
        let config = try OPQSpecPlannerConfig(
            family: family, memoryBudgetBytes: 22_000_000, minAcceptRate: 0.80,
            baselineAcceptRate: 0.85, protectedPrecision: .bf16, strictAcceptRateFloor: true
        )
        let plan = try OPQSpecPlanner.plan(layers: layers, config: config)
        #expect(plan.family == family)
        #expect(plan.totalBytes <= config.memoryBudgetBytes)
        #expect(plan.meetsAcceptRateFloor)
        #expect(plan.estimatedAcceptRate >= config.minAcceptRate)
        #expect(plan.precision(for: "drafter.lm_head") == .bf16)
        #expect(plan.precision(for: "drafter.logit_correction") == .bf16)
        #expect(plan.precision(for: "drafter.confidence_head") == .bf16)
        for headName in ["drafter.lm_head", "drafter.logit_correction", "drafter.confidence_head"] {
            let entry = try #require(plan.allocations.first { $0.layerName == headName })
            #expect(entry.isProtected)
            #expect(entry.estimatedKLDivergence == 0.0)
        }
        let highKLPrecision = try #require(plan.precision(for: "drafter.layers.0.self_attn.q_proj"))
        let lowKLPrecision = try #require(plan.precision(for: "drafter.layers.3.mlp.down_proj"))
        #expect(highKLPrecision > lowKLPrecision)
        #expect(highKLPrecision >= .fp8)
        let encoded = try JSONEncoder().encode(plan)
        let decoded = try JSONDecoder().decode(OPQSpecAllocationPlan.self, from: encoded)
        #expect(decoded == plan)
    }

    @Test("OPQSpecPlanner fails closed on infeasible budgets and strict accept-rate violations")
    func opqSpecPlannerFailClosedGuards() throws {
        let layers = try Self.makeDrafterLayers()
        let tinyBudget = try OPQSpecPlannerConfig(family: .dflash2, memoryBudgetBytes: 1_000_000, minAcceptRate: 0.80)
        #expect(throws: BasaltError.self) {
            _ = try OPQSpecPlanner.plan(layers: layers, config: tinyBudget)
        }
        let tightNonStrict = try OPQSpecPlannerConfig(
            family: .dflash2, memoryBudgetBytes: 18_000_000, minAcceptRate: 0.84,
            baselineAcceptRate: 0.85, protectedPrecision: .bf16, strictAcceptRateFloor: false
        )
        let softPlan = try OPQSpecPlanner.plan(layers: layers, config: tightNonStrict)
        #expect(!softPlan.meetsAcceptRateFloor)
        #expect(softPlan.totalBytes <= tightNonStrict.memoryBudgetBytes)
        let tightStrict = try OPQSpecPlannerConfig(
            family: .dflash2, memoryBudgetBytes: 18_000_000, minAcceptRate: 0.84,
            baselineAcceptRate: 0.85, protectedPrecision: .bf16, strictAcceptRateFloor: true
        )
        #expect(throws: BasaltError.self) {
            _ = try OPQSpecPlanner.plan(layers: layers, config: tightStrict)
        }
        #expect(throws: BasaltError.self) {
            _ = try OPQSpecPlannerConfig(
                family: .eagle3, memoryBudgetBytes: 30_000_000, minAcceptRate: 0.80, protectedPrecision: .mxfp4Midmax
            )
        }
    }

    @Test("Midmax quantizer and core matrix fail closed on invalid block sizes, non-unit signs, and NaN E8M0 scales")
    func midmaxQuantizerFailClosedAndCodableGuards() throws {
        #expect(throws: BasaltError.self) {
            _ = try MidmaxHadamardQuantConfig(format: .mxfp4, blockSize: 8)
        }
        #expect(throws: BasaltError.self) {
            let badSigns = MLXArray([Float](repeating: 2.0, count: 16), [16])
            _ = try MidmaxHadamardMXFP4Quantizer.orthonormalHadamardMatrix(blockSize: 16, signs: badSigns)
        }
        let validWeight = Self.makeOutlierWeightMatrix(rows: 2, cols: 32, groupSize: 32)
        let quantized = try MidmaxHadamardMXFP4Quantizer.quantize(validWeight)
        let corrupted = MidmaxHadamardQuantizedWeight(
            packedCodes: quantized.packedCodes,
            scalesE8M0: MLXArray([UInt8(255), UInt8(127)], [2, 1]),
            signs: quantized.signs,
            bias: quantized.bias,
            meta: quantized.meta
        )
        #expect(throws: BasaltError.self) {
            _ = try MidmaxHadamardMXFP4Quantizer.dequantize(corrupted)
        }
        let coreMatrix = try MidmaxScaleSelector.quantizeMatrix(
            Self.makeOutlierWeightValues(rows: 2, cols: 32, groupSize: 32),
            rows: 2, cols: 32, format: .mxfp4, useMidmax: true
        )
        let restoredCore = try MidmaxScaleSelector.dequantizeMatrix(coreMatrix)
        #expect(restoredCore.count == 64)
        let matrixJSON = try JSONEncoder().encode(coreMatrix)
        let decodedMatrix = try JSONDecoder().decode(MidmaxQuantizedMatrix.self, from: matrixJSON)
        #expect(decodedMatrix == coreMatrix)
    }
}

private extension W46MidmaxHadamardOPQSpecTests {
    static func makeOutlierBlock(groupSize: Int, outlierValue: Float) -> [Float] {
        var block = [Float](repeating: 0, count: groupSize)
        for index in 0 ..< groupSize {
            block[index] = Float((index * 17 + 5) % 19 - 9) / 28.0
        }
        block[0] = outlierValue
        return block
    }

    static func makeOutlierWeightValues(rows: Int, cols: Int, groupSize: Int) -> [Float] {
        var values: [Float] = []
        values.reserveCapacity(rows * cols)
        let blocksPerRow = cols / groupSize
        for row in 0 ..< rows {
            for blk in 0 ..< blocksPerRow {
                let sign: Float = (row + blk).isMultiple(of: 2) ? 1.0 : -1.0
                var block = makeOutlierBlock(groupSize: groupSize, outlierValue: sign * 6.5)
                let shift = (row * 3 + blk) % groupSize
                if shift != 0 { block.swapAt(0, shift) }
                values.append(contentsOf: block)
            }
        }
        return values
    }

    static func makeOutlierWeightMatrix(rows: Int, cols: Int, groupSize: Int) -> MLXArray {
        MLXArray(makeOutlierWeightValues(rows: rows, cols: cols, groupSize: groupSize), [rows, cols])
    }

    static func makeDrafterLayers() throws(BasaltError) -> [OPQSpecLayerProfile] {
        [
            try OPQSpecLayerProfile(name: "drafter.lm_head", parameterCount: 3_000_000, klSensitivity: 0.050, biasParameterCount: 4096),
            try OPQSpecLayerProfile(name: "drafter.logit_correction", parameterCount: 500_000, klSensitivity: 0.030, biasParameterCount: 2048),
            try OPQSpecLayerProfile(name: "drafter.confidence_head", parameterCount: 250_000, klSensitivity: 0.040, biasParameterCount: 1024),
            try OPQSpecLayerProfile(name: "drafter.layers.0.self_attn.q_proj", parameterCount: 4_000_000, klSensitivity: 0.015, biasParameterCount: 2048),
            try OPQSpecLayerProfile(name: "drafter.layers.1.self_attn.o_proj", parameterCount: 4_000_000, klSensitivity: 0.008, biasParameterCount: 2048),
            try OPQSpecLayerProfile(name: "drafter.layers.2.mlp.up_proj", parameterCount: 4_000_000, klSensitivity: 0.0005),
            try OPQSpecLayerProfile(name: "drafter.layers.3.mlp.down_proj", parameterCount: 4_000_000, klSensitivity: 0.0002),
        ]
    }
}
