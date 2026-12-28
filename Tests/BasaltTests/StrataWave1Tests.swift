import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum Wave1TestSupport {
    struct EncodedBuilder {
        var codes: [MLXArray] = []
        var scales: [MLXArray] = []
        var luts: [MLXArray] = []
        var codeOff: UInt64 = 0
        var scaleOff: UInt64 = 0
        var lutOff: Int = 0

        mutating func append(weight: MLXArray, format: LAMQStageFormat, groupSize: Int, seed: UInt64) -> LAMQSliceOffsets {
            let entry = LAMQSliceOffsets(code: codeOff, scale: scaleOff, lut: lutOff)
            if format == .u4b8 {
                let packed = LAMQMetal4DenseAndMoEKernels.packU4B8(weight, groupSize: groupSize)
                let (cFlat, sFlat) = (packed.codes.reshaped(-1), packed.scales.reshaped(-1))
                codes.append(cFlat); scales.append(sFlat)
                codeOff += UInt64(cFlat.size); scaleOff += UInt64(sFlat.size)
                return entry
            }
            let lamq = format.lamqFormat!
            let lut = LAMQCodebook.defaultEMeansLUT(format: lamq, seed: seed).asType(.float16)
            let (qCodes, qScales) = LAMQCodebook.quantizeTrellis(weight.asType(.float32), format: lamq, lut: lut)
            let (cFlat, sFlat, lFlat) = (qCodes.reshaped(-1), qScales.asType(.float16).reshaped(-1), lut.reshaped(-1))
            codes.append(cFlat); scales.append(sFlat); luts.append(lFlat)
            codeOff += UInt64(cFlat.size); scaleOff += UInt64(sFlat.size); lutOff += lFlat.size
            return entry
        }

        func weights(groupSize: Int) -> LAMQDenseWeights {
            LAMQDenseWeights(
                codes: concatenated(codes, axis: 0),
                scales: concatenated(scales, axis: 0),
                luts: luts.isEmpty ? MLXArray.zeros([8], dtype: .float16) : concatenated(luts, axis: 0),
                groupSize: groupSize
            )
        }
    }

    static func detFloat(_ shape: [Int], scale: Float = 0.25, seed: UInt64) -> MLXArray {
        withRandomState(MLXRandom.RandomState(seed: seed)) { MLXRandom.normal(shape) * scale }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let d = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(d)
        return d.item(Float.self)
    }

    static func buildDenseRequest(
        x: MLXArray, weights: [MLXArray], formats: [LAMQStageFormat],
        groupSize: Int = 32, mppOptions: LAMQMPPOptions = .init()
    ) -> LAMQDenseStageRequest {
        var builder = EncodedBuilder()
        var slices: [LAMQDenseStageSlice] = []
        var outOff = 0
        for (idx, w) in weights.enumerated() {
            let off = builder.append(weight: w, format: formats[idx], groupSize: groupSize, seed: UInt64(8100 + idx))
            slices.append(LAMQDenseStageSlice(
                format: formats[idx], rows: w.dim(0),
                offsets: LAMQSliceOffsets(code: off.code, scale: off.scale, lut: off.lut, out: outOff, xIndex: 0)
            ))
            outOff += w.dim(0)
        }
        return LAMQDenseStageRequest(
            x: x, weights: builder.weights(groupSize: groupSize), slices: slices,
            inFeatures: x.dim(-1), totalOut: outOff, backend: .automatic
        ).withMPPOptions(mppOptions)
    }

    static func buildMoERequest(
        x: MLXArray, expertIndices: MLXArray, expertWeights: [MLXArray],
        formats: [LAMQStageFormat], geometry: LAMQMoEGeometry, options: LAMQMoEDispatchOptions
    ) -> LAMQUnifiedMoERequest {
        let rowsPerGroup = geometry.outFeatures / geometry.rowGroups
        var builder = EncodedBuilder()
        var fids: [UInt32] = []
        var (co, so, lo): ([UInt64], [UInt64], [UInt64]) = ([], [], [])
        for (e, ew) in expertWeights.enumerated() {
            for rg in 0 ..< geometry.rowGroups {
                let subW = ew[(rg * rowsPerGroup) ..< ((rg + 1) * rowsPerGroup)]
                let fmt = formats[(e * geometry.rowGroups + rg) % formats.count]
                let off = builder.append(weight: subW, format: fmt, groupSize: 32, seed: UInt64(9100 + e))
                fids.append(fmt.rawValue); co.append(off.code); so.append(off.scale); lo.append(UInt64(off.lut))
            }
        }
        let map = LAMQMoEExpertMap(
            formatIDs: MLXArray(fids), codeOffsets: MLXArray(co),
            scaleOffsets: MLXArray(so), lutOffsets: MLXArray(lo)
        )
        return LAMQUnifiedMoERequest(
            x: x, expertIndices: expertIndices, weights: builder.weights(groupSize: 32),
            expertMap: map, geometry: geometry, options: options
        )
    }
}

@Suite("Strata-Metal Wave 1 (F01-F10) Parity, Ragged MoE, Fence Fusion & Quant Tests", .serialized)
struct StrataWave1Tests {
    @Test("F01: coop_probe validates M4/M5 cooperative layout and cooperative tensor dense MPP matches reference across all formats",
          arguments: LAMQStageFormat.allCases)
    func f01CooperativeTensorDenseParity(format: LAMQStageFormat) {
        LAMQMetal4DenseAndMoEKernels.resetTelemetry()
        let probed = LAMQMetal4DenseAndMoEKernels.probeCoopK4()
        #expect(probed == LAMQMetal4DenseAndMoEKernels.supportsCoopK4)
        var fakeM5 = [Int32](repeating: 0, count: 32 * 128 * 4)
        for lane in 0 ..< 32 {
            let base = lane * 128 * 4
            for i in 0 ..< 8 {
                let halfK: Int32 = i < 4 ? 0 : 16
                fakeM5[base + i * 4] = halfK + Int32(i % 4)
                fakeM5[base + i * 4 + 1] = Int32(lane)
                fakeM5[base + i * 4 + 2] = 8
            }
        }
        #expect(LAMQMetal4DenseAndMoEKernels.validateCoopK4Layout(fakeM5))
        fakeM5[4] = 99
        #expect(!LAMQMetal4DenseAndMoEKernels.validateCoopK4Layout(fakeM5))

        let w = Wave1TestSupport.detFloat([48, 64], scale: 0.25, seed: UInt64(10 + format.rawValue))
        let x = Wave1TestSupport.detFloat([12, 64], scale: 0.35, seed: 20).asType(.float16)
        let opts = LAMQMPPOptions(useCooperativeTensor: true, splitResidual: false, twoLevelSum: false)
        let req = Wave1TestSupport.buildDenseRequest(x: x, weights: [w], formats: [format], mppOptions: opts)
        let gpu = LAMQMetal4DenseAndMoEKernels.denseStageMatmulEvolved(req)
        let ref = LAMQMetal4DenseAndMoEKernels.referenceDenseStage(req)
        eval(gpu, ref)
        #expect(Wave1TestSupport.maxAbsDiff(gpu, ref) <= 2e-3)
        if LAMQMetal4DenseAndMoEKernels.supportsMetal4 {
            #expect(LAMQMetal4DenseAndMoEKernels.telemetrySnapshot().denseStageCoopMPPHits >= 1)
        }
    }

    @Test("F02: 300-expert (>128 cap) planner and ragged 16-row subtile MoE MPP (including 64-row fast path) match reference")
    func f02RaggedSubtileAndLargeExpertCountParity() {
        let numExperts = 300
        let rawIDs = (0 ..< 420).map { idx -> Int32 in
            idx % 31 == 0 ? -1 : (idx % 37 == 0 ? 400 : Int32((idx * 17) % numExperts))
        }
        let eids = MLXArray(rawIDs, [105, 4])
        let gpuPlan = LAMQMetal4DenseAndMoEKernels.planUnifiedMoEEvolved(eidsFlat: eids, numExperts: numExperts, useMetal: true)!
        let cpuPlan = LAMQMetal4DenseAndMoEKernels.planUnifiedMoEEvolved(eidsFlat: eids, numExperts: numExperts, useMetal: false)!
        eval(gpuPlan.desc, cpuPlan.desc)
        let gCount = Int(gpuPlan.desc[0].item(UInt32.self))
        #expect(gCount == Int(cpuPlan.desc[0].item(UInt32.self)))
        #expect(gpuPlan.desc[1 ... gCount].asArray(UInt32.self) == cpuPlan.desc[1 ... gCount].asArray(UInt32.self))

        let ragGPU = LAMQMetal4DenseAndMoEKernels.planRaggedMoEMPP(eidsFlat: eids, numExperts: numExperts, maxSubtilesPerTile: 4, useMetal: true)!
        let ragCPU = LAMQMetal4DenseAndMoEKernels.planRaggedMoEMPP(eidsFlat: eids, numExperts: numExperts, maxSubtilesPerTile: 4, useMetal: false)!
        eval(ragGPU.tiles, ragCPU.tiles)
        #expect(ragGPU.numTiles == ragCPU.numTiles && ragGPU.paddedRows == ragCPU.paddedRows)
        #expect(ragGPU.tiles.asArray(Int32.self) == ragCPU.tiles.asArray(Int32.self))

        let (experts, outF, inF) = (6, 64, 64)
        let weights = (0 ..< experts).map { Wave1TestSupport.detFloat([outF, inF], scale: 0.25, seed: UInt64(500 + $0)) }
        var fastIDs: [Int32] = Array(repeating: 0, count: 64)
        for i in 0 ..< 20 { fastIDs.append(Int32(1 + (i % 4))) }
        let x = Wave1TestSupport.detFloat([fastIDs.count, inF], scale: 0.3, seed: 550).asType(.float16)
        let opts = LAMQMoEDispatchOptions(
            backend: .automatic,
            mppOptions: LAMQMPPOptions(useCooperativeTensor: true, useRaggedSubtiles: true, maxSubtilesPerTile: 4)
        )
        let req = Wave1TestSupport.buildMoERequest(
            x: x, expertIndices: MLXArray(fastIDs), expertWeights: weights,
            formats: [.u4b8, .rtr4, .ht2], geometry: LAMQMoEGeometry(outFeatures: outF, inFeatures: inF, xDivisor: 1), options: opts
        )
        let out = LAMQMetal4DenseAndMoEKernels.unifiedMoEForwardEvolved(req)
        let ref = LAMQMetal4DenseAndMoEKernels.referenceUnifiedMoE(req)
        eval(out, ref)
        #expect(Wave1TestSupport.maxAbsDiff(out, ref) <= 2e-3)
    }

    @Test("F02: Ragged MoE fused GateUp+SwiGLU+Down matches reference on TinyModel(.inkling2Loop) (#228)")
    func f02RaggedFusedSwiGLUTinyModelParity() throws {
        let model = try #require(try TinyModel.make(.inkling2Loop) as? Inkling2Model)
        model.train(false)
        let moe = try #require(model.model.languageModel.layers.first?.mlp)
        let tokens = MLXArray((0 ..< 16).map { Int32(($0 * 11 + 3) % 256) })[.newAxis]
        let embedded = model.model.languageModel.embedNorm(model.model.languageModel.embedTokens(tokens)).reshaped(16, 64)
        let (indices, routingWeights) = moe.router(embedded)
        let flatGU = try #require(Dictionary(uniqueKeysWithValues: moe.experts.gateUp.parameters().flattened())["weight"])
        let flatDN = try #require(Dictionary(uniqueKeysWithValues: moe.experts.down.parameters().flattened())["weight"])
        let opts = LAMQMoEDispatchOptions(
            backend: .automatic,
            mppOptions: LAMQMPPOptions(useCooperativeTensor: true, splitResidual: true, twoLevelSum: true, useRaggedSubtiles: true)
        )
        let guReq = Wave1TestSupport.buildMoERequest(
            x: embedded, expertIndices: indices, expertWeights: (0 ..< flatGU.dim(0)).map { flatGU[$0] },
            formats: [.u4b8, .rtr4], geometry: LAMQMoEGeometry(outFeatures: 64, inFeatures: 64, xDivisor: 2), options: opts
        )
        let dnReq = Wave1TestSupport.buildMoERequest(
            x: embedded, expertIndices: indices, expertWeights: (0 ..< flatDN.dim(0)).map { flatDN[$0] },
            formats: [.u4b8, .ht2], geometry: LAMQMoEGeometry(outFeatures: 64, inFeatures: 32, xDivisor: 1), options: opts
        )
        let gpuOut = LAMQMetal4DenseAndMoEKernels.raggedMoEGateUpSwiGLUMPP(
            gateUpRequest: guReq, downRequest: dnReq, routingWeights: routingWeights
        )
        let refOut = LAMQMetal4DenseAndMoEKernels.raggedMoEGateUpSwiGLUMPP(
            gateUpRequest: LAMQUnifiedMoERequest(
                x: guReq.x, expertIndices: guReq.expertIndices, weights: guReq.weights,
                expertMap: guReq.expertMap, geometry: guReq.geometry,
                options: LAMQMoEDispatchOptions(backend: .reference, mppOptions: opts.mppOptions)
            ),
            downRequest: dnReq, routingWeights: routingWeights
        )
        eval(gpuOut, refOut)
        #expect(gpuOut.shape == [16, 64])
        #expect(Wave1TestSupport.maxAbsDiff(gpuOut, refOut) <= 5e-3)
    }
}

@Suite("Strata-Metal Wave 1 Precision & Fence Tests (F03-F06)", .serialized)
struct StrataWave1PrecisionFenceTests {
    @Test("F03 & F04: FP16+residual split-precision (hl) and two-level K-sum (TWO_LEVEL_SUM) recover FP32 accuracy on wide-K & outlier inputs")
    func f03AndF04SplitResidualAndTwoLevelSum() {
        let (rows, k) = (32, 512)
        let w = Wave1TestSupport.detFloat([rows, k], scale: 0.2, seed: 301)
        let baseX = Wave1TestSupport.detFloat([8, k], scale: 0.005, seed: 302)
        let spike = MLXArray(
            (0 ..< 8 * k).map { ($0 % k == 0) ? Float(2048.0) : Float(0.0) },
            [8, k]
        )
        let xOutlier = baseX + spike
        let optsSplit = LAMQMPPOptions(useCooperativeTensor: true, splitResidual: true, twoLevelSum: true)
        let reqSplit = Wave1TestSupport.buildDenseRequest(x: xOutlier, weights: [w], formats: [.u4b8], mppOptions: optsSplit)
        let outSplit = LAMQMetal4DenseAndMoEKernels.denseStageMatmulEvolved(reqSplit)
        let packed = LAMQMetal4DenseAndMoEKernels.packU4B8(w, groupSize: 32)
        let wRef = LAMQMetal4DenseAndMoEKernels.referenceDequantizeU16ToH4(codes: packed.codes, scales: packed.scales, groupSize: 32).asType(.float32)
        let exactFP32 = matmul(xOutlier, wRef.T)
        let naiveFP16 = matmul(xOutlier.asType(.float16).asType(.float32), wRef.T)
        eval(outSplit, exactFP32, naiveFP16)
        let splitErr = Wave1TestSupport.maxAbsDiff(outSplit, exactFP32)
        let naiveErr = Wave1TestSupport.maxAbsDiff(naiveFP16, exactFP32)
        #expect(splitErr < naiveErr * 0.25)
        #expect(splitErr <= 1e-2)

        let lut = LAMQCodebook.defaultEMeansLUT(format: .rtr4, seed: 303).asType(.float16)
        let (qCodes, qScales) = LAMQCodebook.quantizeTrellis(w, format: .rtr4, lut: lut)
        let xWide = Wave1TestSupport.detFloat([40, k], scale: 0.2, seed: 304).asType(.float16)
        let trellisOut = TrellisSRAMMetalKernels.dispatchTrellisGemmSimd(
            x: xWide, codes: qCodes, scales: qScales, lut: lut, format: .rtr4,
            options: LAMQMPPOptions(splitResidual: true, twoLevelSum: true)
        )
        let trellisRef = TrellisSRAMMetalKernels.dispatchTrellisGemmSimd(
            x: xWide, codes: qCodes, scales: qScales, lut: lut, format: .rtr4
        )
        eval(trellisOut, trellisRef)
        #expect(Wave1TestSupport.maxAbsDiff(trellisOut, trellisRef) <= 2e-3)
    }

    @Test("F03 split residual survives the reference, dot and tiled paths with multiple inputs", arguments: [2, 8])
    func splitResidualFallback(tokens: Int) throws {
        let model = try TinyModel.make(.qwen3Small)
        let projections = try EditOpExecutor.resolveMLPProjectionTriple(at: "model.layers.0.mlp", in: model)
        let w = projections.down.weight
        let k = w.dim(1)
        let rows = w.dim(0)
        let packed = LAMQMetal4DenseAndMoEKernels.packU4B8(w, groupSize: 32)
        let decoded = LAMQMetal4DenseAndMoEKernels.referenceDequantizeU16ToH4(
            codes: packed.codes, scales: packed.scales, groupSize: 32).asType(.float32)
        let x = MLXArray((0 ..< tokens * k).map { $0 % k == $0 / k ? Float(2048.5) : 0 }, [tokens, k])
        let expected = matmul(x, decoded.T)
        let rounded = matmul(x.asType(.float16).asType(.float32), decoded.T)
        try #require(Wave1TestSupport.maxAbsDiff(rounded, expected) > 1e-3)
        let weights = LAMQDenseWeights(codes: packed.codes, scales: packed.scales, luts: MLXArray.zeros([8], dtype: .float16), groupSize: 32)
        let slice = LAMQDenseStageSlice(format: .u4b8, rows: rows, offsets: LAMQSliceOffsets(xIndex: 1))
        let inputs = stacked([MLXArray.zeros(x.shape, dtype: x.dtype), x])
        for backend in [LAMQDenseStageBackend.reference, .metal3SIMD, .metal4MPP] {
            let req = LAMQDenseStageRequest(
                x: inputs, weights: weights, slices: [slice], inFeatures: k, totalOut: rows, backend: backend
            ).withMPPOptions(LAMQMPPOptions(useCooperativeTensor: false, splitResidual: true))
            let result = LAMQMetal4DenseAndMoEKernels.denseStageMatmulEvolved(req)
            try #require(result.shape == expected.shape)
            #expect(Wave1TestSupport.maxAbsDiff(result, expected) <= 1e-4)
            #expect(result.argMax(axis: -1).asArray(Int32.self) == expected.argMax(axis: -1).asArray(Int32.self))
        }
    }

    @Test("F05: Last-threadgroup-wins atomic device-fence fusion matches router+plan, gemv+RMSNorm (N>2048), and moe_combine+RMSNorm")
    func f05AtomicDeviceFenceFusion() {
        for (e, topk, m) in [(16, 2, 1), (64, 4, 2), (256, 8, 4)] {
            let x = Wave1TestSupport.detFloat([m, 64], scale: 0.3, seed: UInt64(400 + e))
            let rw = Wave1TestSupport.detFloat([e, 64], scale: 0.3, seed: UInt64(410 + e))
            let got = FusedMoERouterKernel.routeAndPlanFromHidden(x, routerWeight: rw, topK: topk)
            let ref = BasaltRouterGemvRoutePlanKernel.reference(x: x, routerWeight: rw, topK: topk)
            eval(got.logits, got.indices, got.weights, got.plan.desc, ref.logits, ref.indices, ref.weights, ref.plan.desc)
            #expect(Wave1TestSupport.maxAbsDiff(got.logits, ref.logits) <= 1e-4)
            #expect(got.indices.asArray(Int32.self) == ref.indices.asArray(Int32.self))
            #expect(Wave1TestSupport.maxAbsDiff(got.weights, ref.weights) <= 1e-4)
            let unitCount = Int(got.plan.desc[0].item(UInt32.self))
            #expect(unitCount == Int(ref.plan.desc[0].item(UInt32.self)))
            #expect(got.plan.desc[1 ... unitCount].asArray(UInt32.self) == ref.plan.desc[1 ... unitCount].asArray(UInt32.self))
        }

        let (m, k, n) = (2, 128, 2560)
        let x = Wave1TestSupport.detFloat([m, k], scale: 0.25, seed: 450)
        let w = Wave1TestSupport.detFloat([n, k], scale: 0.2, seed: 451)
        let residual = Wave1TestSupport.detFloat([m, n], scale: 0.3, seed: 452)
        let normW = Wave1TestSupport.detFloat([n], scale: 0.5, seed: 453) + 1.0
        let gate = MLXArray([Float(0.7), Float(1.3)])
        let normOpts = BasaltGemvRMSNormKernel.Options(gate: gate, injectionScale: 0.5)
        let gotNorm = BasaltGemvRMSNormKernel.gemvAndRMSNorm(
            x: x, weight: w, residual: residual, normWeight: normW, options: normOpts
        )
        let refNorm = BasaltGemvRMSNormKernel.referenceGemvAndRMSNorm(
            x: x, weight: w, residual: residual, normWeight: normW, options: normOpts
        )
        eval(gotNorm.projection, gotNorm.residual, gotNorm.normalized, refNorm.projection, refNorm.residual, refNorm.normalized)
        #expect(Wave1TestSupport.maxAbsDiff(gotNorm.projection, refNorm.projection) <= 1e-4)
        #expect(Wave1TestSupport.maxAbsDiff(gotNorm.residual, refNorm.residual) <= 1e-4)
        #expect(Wave1TestSupport.maxAbsDiff(gotNorm.normalized, refNorm.normalized) <= 1e-4)

        let expOut = Wave1TestSupport.detFloat([m, 6, n], scale: 0.2, seed: 460)
        let expW = Wave1TestSupport.detFloat([m, 6], scale: 0.3, seed: 461)
        let gotComb = MoEWeightedSumKernel.combineAndRMSNorm(
            expertOutputs: expOut, weights: expW, residual: residual, normWeight: normW
        )
        let refComb = BasaltGemvRMSNormKernel.referenceMoECombineAndRMSNorm(
            expertOutputs: expOut, weights: expW, residual: residual, normWeight: normW
        )
        eval(gotComb.residual, gotComb.normalized, refComb.residual, refComb.normalized)
        #expect(Wave1TestSupport.maxAbsDiff(gotComb.residual, refComb.residual) <= 1e-4)
        #expect(Wave1TestSupport.maxAbsDiff(gotComb.normalized, refComb.normalized) <= 1e-4)
    }

    @Test("F06: xprep multi-plane activations, swiglu_prep, shiftless K-quant matvecPrepared, and Q5_K/Q6_K IQMetalKernels match GGUFDequant",
          arguments: [GGMLType.q2_0, .q2K, .q3K, .q4K, .q5K, .q6K])
    func f06XPrepShiftlessMaskAndQ5KQ6K(type: GGMLType) {
        let (outputs, cols) = (32, 512)
        let bytes = GGUFKernelTests.blocks(type, count: outputs * cols / type.block.elements, seed: UInt64(600 + type.rawValue), scale: 0.004)
        let packed = GGUFKernelTests.packed(bytes, rows: outputs)
        let denseW = GGUFKernelTests.dense(bytes, type, rows: outputs, columns: cols)
        let x = Wave1TestSupport.detFloat([1, cols], scale: 0.3, seed: 610)
        let prep = IQActivationPrepKernel.prepare(x)
        let refPrep = IQActivationPrepKernel.referencePrepare(x)
        eval(prep.xp, prep.s16, refPrep.xp, refPrep.s16)
        #expect(Wave1TestSupport.maxAbsDiff(prep.xp, refPrep.xp) <= 1e-6)
        #expect(Wave1TestSupport.maxAbsDiff(prep.s16, refPrep.s16) <= 1e-5)

        let mvPrep = IQMetalKernels.matvecPrepared(prep, packed, type: type)
        let mvRaw = IQMetalKernels.matvec(x, packed, type: type)
        let ref = matmul(x, denseW.T)
        eval(mvPrep, mvRaw, ref)
        #expect(Wave1TestSupport.maxAbsDiff(mvPrep, ref) <= 1e-4)
        #expect(Wave1TestSupport.maxAbsDiff(mvRaw, ref) <= 1e-4)

        let g = Wave1TestSupport.detFloat([1, cols], scale: 0.3, seed: 620)
        let u = Wave1TestSupport.detFloat([1, cols], scale: 0.3, seed: 621)
        let swGPU = IQActivationPrepKernel.swigluPrepare(gate: g, up: u)
        let swCPU = IQActivationPrepKernel.swigluPrepare(gate: g, up: u, useMetal: false)
        eval(swGPU.xp, swGPU.s16, swCPU.xp, swCPU.s16)
        #expect(Wave1TestSupport.maxAbsDiff(swGPU.xp, swCPU.xp) <= 1e-5)
        #expect(Wave1TestSupport.maxAbsDiff(swGPU.s16, swCPU.s16) <= 1e-4)
    }
}

@Suite("Strata-Metal Wave 1 GEMV & Verification Tests (F07-F10)", .serialized)
struct StrataWave1GemvTests {
    @Test("F07: UF=2 unrolled IQ matvec & UzuMXUTiledGemvKernel and batched MoEWeightedSumKernel (with inf*0 NaN guard) match references")
    func f07UnrolledPrefetchAndBatchedCombine() {
        for type in [GGMLType.iq4XS, .q4K, .q6K] {
            let (outputs, cols) = (24, 2048)
            let bytes = GGUFKernelTests.blocks(type, count: outputs * cols / type.block.elements, seed: UInt64(700 + type.rawValue), scale: 0.004)
            let packed = GGUFKernelTests.packed(bytes, rows: outputs)
            let x = Wave1TestSupport.detFloat([1, cols], scale: 0.25, seed: 705)
            let got = IQMetalKernels.matvec(x, packed, type: type)
            let ref = matmul(x, GGUFKernelTests.dense(bytes, type, rows: outputs, columns: cols).T)
            eval(got, ref)
            #expect(Wave1TestSupport.maxAbsDiff(got, ref) <= 1e-4)
        }

        for bits in [4, 8] {
            let (n, k, gs) = (64, 512, 64)
            let w = Wave1TestSupport.detFloat([n, k], scale: 0.25, seed: UInt64(710 + bits)).asType(.float16)
            let q = MLX.quantized(w, groupSize: gs, bits: bits, mode: .affine)
            let affine = AffineQuantizedWeights(weight: q.0, scales: q.1, biases: q.2, groupSize: gs, bits: bits)
            let tiled = try! UzuMXUTiledLayout.pack(weights: affine, inFeatures: k)
            let x = Wave1TestSupport.detFloat([2, k], scale: 0.3, seed: 715).asType(.float16)
            let got = UzuMXUTiledGemvKernel.gemv(x, weights: tiled)
            let ref = UzuMXUTiledGemvKernel.gemv(x, weights: tiled, useMetal: false)
            eval(got, ref)
            #expect(Wave1TestSupport.maxAbsDiff(got, ref) <= 2e-3)
        }

        let experts = MLXArray([Float(2.0), 3.0, Float.infinity, 4.0, 5.0, 6.0, 7.0, 8.0], [1, 4, 2])
        let weights = MLXArray([Float(0.5), 0.25, 0.0, 0.25], [1, 4])
        let combined = MoEWeightedSumKernel.combine(expertOutputs: experts, weights: weights)
        eval(combined)
        #expect(isFinite(combined).all().item(Bool.self))
        #expect(abs(combined[0, 0].item(Float.self) - 2.75) <= 1e-5)
    }

    @Test("F08: Register-compressed streaming Q8_0 GEMV (M<=2 loop inversion and M=3) matches references in IQMetalKernels & VerifyGemmKernel")
    func f08StreamingQ8GemvParity() {
        let (outputs, cols) = (48, 256)
        let bytes = GGUFKernelTests.blocks(.q8_0, count: outputs * cols / 32, seed: 801, scale: 0.005)
        let packed = GGUFKernelTests.packed(bytes, rows: outputs)
        let denseW = GGUFKernelTests.dense(bytes, .q8_0, rows: outputs, columns: cols)
        for m in [1, 2, 3] {
            let x = Wave1TestSupport.detFloat([m, cols], scale: 0.3, seed: UInt64(810 + m))
            let got = m == 1 ? IQMetalKernels.matvec(x, packed, type: .q8_0) : IQMetalKernels.smallM(x, packed, type: .q8_0)
            let ref = matmul(x, denseW.T)
            eval(got, ref)
            #expect(Wave1TestSupport.maxAbsDiff(got, ref) <= 1e-4)
        }

        let w8 = Wave1TestSupport.detFloat([outputs, cols], scale: 0.2, seed: 820).asType(.float16)
        let q8 = MLX.quantized(w8, groupSize: 64, bits: 8, mode: .affine)
        let affine8 = AffineQuantizedWeights(weight: q8.0, scales: q8.1, biases: q8.2, groupSize: 64, bits: 8)
        for m in [2, 3] {
            let x = Wave1TestSupport.detFloat([m, cols], scale: 0.25, seed: UInt64(830 + m)).asType(.float16)
            let got = VerifyGemmKernel.matmulQuantized(x, weights: affine8)
            let ref = VerifyGemmKernel.matmulQuantized(x, weights: affine8, useMetal: false)
            eval(got, ref)
            #expect(Wave1TestSupport.maxAbsDiff(got, ref) <= 2e-3)
        }
    }

    @Test("F09: Heterogeneous gate+up SwiGLU (gemv_pair) and dual-matrix gemv_cat match references")
    func f09PairAndCatGemv() {
        let (outputs, cols) = (32, 256)
        let x2 = Wave1TestSupport.detFloat([2, cols], scale: 0.25, seed: 901)
        for (gType, uType) in [(GGMLType.iq3S, GGMLType.q4K), (.q4K, .q6K), (.iq4XS, .q8_0)] {
            let gb = GGUFKernelTests.blocks(gType, count: outputs * cols / gType.block.elements, seed: 902, scale: 0.004)
            let ub = GGUFKernelTests.blocks(uType, count: outputs * cols / uType.block.elements, seed: 903, scale: 0.004)
            let gw = GGUFKernelTests.packed(gb, rows: outputs)
            let uw = GGUFKernelTests.packed(ub, rows: outputs)
            let got = IQMetalKernels.fusedGateUpSwiGLU(x: x2, gate: gw, gateType: gType, up: uw, upType: uType)
            let ref = IQMetalKernels.fusedGateUpSwiGLU(x: x2, gate: gw, gateType: gType, up: uw, upType: uType, useMetal: false)
            eval(got, ref)
            #expect(Wave1TestSupport.maxAbsDiff(got, ref) <= 1e-4)
        }

        let b1 = GGUFKernelTests.blocks(.q4K, count: 24 * cols / 256, seed: 910, scale: 0.004)
        let b2 = GGUFKernelTests.blocks(.q4K, count: 16 * cols / 256, seed: 911, scale: 0.004)
        let w1 = GGUFKernelTests.packed(b1, rows: 24)
        let w2 = GGUFKernelTests.packed(b2, rows: 16)
        let (c1, c2) = IQMetalKernels.concatenatedMatvec(x: x2, w1: w1, w2: w2, type: .q4K)
        let r1 = IQMetalKernels.smallM(x2, w1, type: .q4K)
        let r2 = IQMetalKernels.smallM(x2, w2, type: .q4K)
        eval(c1, c2, r1, r2)
        #expect(Wave1TestSupport.maxAbsDiff(c1, r1) <= 1e-5)
        #expect(Wave1TestSupport.maxAbsDiff(c2, r2) <= 1e-5)
    }

    @Test("F09: Single-dispatch per-head GEMV (IQMetalKernels & VerifyGemmKernel) matches per-head loop")
    func f09PerHeadGemv() {
        let (heads, cols) = (4, 256)
        for m in [1, 2, 4] {
            let xH = Wave1TestSupport.detFloat([heads, m, cols], scale: 0.2, seed: UInt64(920 + m))
            let headBytes = (0 ..< heads).map { h in
                GGUFKernelTests.packed(GGUFKernelTests.blocks(.q4K, count: 16, seed: UInt64(930 + h), scale: 0.004), rows: 16)
            }
            let wH = stacked(headBytes, axis: 0)
            let gotH = IQMetalKernels.batchedPerHeadMatvec(x: xH, packed: wH, type: .q4K)
            let refH = IQMetalKernels.batchedPerHeadMatvec(x: xH, packed: wH, type: .q4K, useMetal: false)
            eval(gotH, refH)
            #expect(Wave1TestSupport.maxAbsDiff(gotH, refH) <= 1e-4)
        }
        let xV = Wave1TestSupport.detFloat([heads, 4, cols], scale: 0.2, seed: 940).asType(.float16)
        let qHeads = (0 ..< heads).map { h in
            let w = Wave1TestSupport.detFloat([16, cols], scale: 0.2, seed: UInt64(950 + h)).asType(.float16)
            return MLX.quantized(w, groupSize: 64, bits: 4, mode: .affine)
        }
        let affineHeads = AffineQuantizedWeights(
            weight: stacked(qHeads.map(\.0), axis: 0),
            scales: stacked(qHeads.map(\.1), axis: 0),
            biases: stacked(qHeads.compactMap(\.2), axis: 0),
            groupSize: 64, bits: 4
        )
        let gotV = VerifyGemmKernel.matmulQuantizedPerHead(xV, weights: affineHeads)
        let refV = VerifyGemmKernel.matmulQuantizedPerHead(xV, weights: affineHeads, useMetal: false)
        eval(gotV, refV)
        #expect(Wave1TestSupport.maxAbsDiff(gotV, refV) <= 2e-3)
    }

    @Test("F10: simdgroup_float8x8 multi-token verify GEMV (M>=4) matches references")
    func f10VerifyMMAParity() {
        let (outputs, cols) = (32, 256)
        for type in [GGMLType.q4K, .q6K, .iq3S, .q8_0] {
            let bytes = GGUFKernelTests.blocks(type, count: outputs * cols / type.block.elements, seed: UInt64(1000 + type.rawValue), scale: 0.004)
            let packed = GGUFKernelTests.packed(bytes, rows: outputs)
            let x = Wave1TestSupport.detFloat([6, cols], scale: 0.25, seed: 1005)
            let got = IQMetalKernels.smallM(x, packed, type: type)
            let ref = matmul(x, GGUFKernelTests.dense(bytes, type, rows: outputs, columns: cols).T)
            eval(got, ref)
            #expect(Wave1TestSupport.maxAbsDiff(got, ref) <= 1e-4)
        }

        let w4 = Wave1TestSupport.detFloat([outputs, cols], scale: 0.2, seed: 1010).asType(.float16)
        let q4 = MLX.quantized(w4, groupSize: 64, bits: 4, mode: .affine)
        let affine4 = AffineQuantizedWeights(weight: q4.0, scales: q4.1, biases: q4.2, groupSize: 64, bits: 4)
        for m in [4, 8, 12] {
            let x = Wave1TestSupport.detFloat([m, cols], scale: 0.25, seed: UInt64(1020 + m)).asType(.float16)
            let got = VerifyGemmKernel.matmulQuantized(x, weights: affine4)
            let ref = VerifyGemmKernel.matmulQuantized(x, weights: affine4, useMetal: false)
            eval(got, ref)
            #expect(Wave1TestSupport.maxAbsDiff(got, ref) <= 2e-3)
        }
    }

    @Test("F10: Dual-Stream Zero-Concat FP32 MPP GEMM, stream-interleaved dequant, and TinyModel(.qwen3Small) parity (#228)")
    func f10DualStreamFP32MPPAndTinyModelParity() throws {
        let a0 = Wave1TestSupport.detFloat([70, 96], scale: 0.2, seed: 1030)
        let a1 = Wave1TestSupport.detFloat([70, 96], scale: 0.2, seed: 1031)
        let bDual = Wave1TestSupport.detFloat([80, 192], scale: 0.2, seed: 1032)
        let dualGot = BasaltDualStreamFP32MPPGemm.dualStreamGEMM(a0: a0, a1: a1, b: bDual)
        let dualRef = BasaltDualStreamFP32MPPGemm.dualStreamGEMM(a0: a0, a1: a1, b: bDual, useMetal: false)
        eval(dualGot, dualRef)
        #expect(Wave1TestSupport.maxAbsDiff(dualGot, dualRef) <= 1e-3)

        let singleGot = BasaltDualStreamFP32MPPGemm.gemmFP32(a: a0, b: bDual[0..., ..<96])
        let singleRef = BasaltDualStreamFP32MPPGemm.gemmFP32(a: a0, b: bDual[0..., ..<96], useMetal: false)
        eval(singleGot, singleRef)
        #expect(Wave1TestSupport.maxAbsDiff(singleGot, singleRef) <= 1e-3)

        let w4 = Wave1TestSupport.detFloat([32, 256], scale: 0.2, seed: 1033).asType(.float16)
        let packedPerm = LAMQMetal4DenseAndMoEKernels.packU4B8(w4, groupSize: 64)
        let permGot = BasaltDualStreamFP32MPPGemm.interleaveStreamsDequantU4B8(
            codes: packedPerm.codes, scales: packedPerm.scales, groupSize: 64, streams: 4
        )
        let permRef = BasaltDualStreamFP32MPPGemm.interleaveStreamsDequantU4B8(
            codes: packedPerm.codes, scales: packedPerm.scales, groupSize: 64, streams: 4, useMetal: false
        )
        eval(permGot, permRef)
        #expect(Wave1TestSupport.maxAbsDiff(permGot, permRef) == 0)

        let qwen3 = try TinyModel.make(.qwen3Small)
        qwen3.train(false)
        let prompt = MLXArray([Int32(2), 7, 15, 29])[.newAxis]
        let logitsGPU = qwen3(prompt, cache: nil).asType(.float32)
        let logitsCPU = Device.withDefaultDevice(.cpu) { qwen3(prompt, cache: nil).asType(.float32) }
        eval(logitsGPU, logitsCPU)
        #expect(isFinite(logitsGPU).all().item(Bool.self))
        #expect(Wave1TestSupport.maxAbsDiff(logitsGPU, logitsCPU) <= 1e-3)
    }
}
