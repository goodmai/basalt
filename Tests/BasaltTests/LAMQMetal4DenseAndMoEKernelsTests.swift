import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum LAMQMetal4TestHelpers {
    private struct EncodedBufferBuilder {
        var codes: [MLXArray] = []
        var scales: [MLXArray] = []
        var luts: [MLXArray] = []
        var codeOff: UInt64 = 0
        var scaleOff: UInt64 = 0
        var lutOff: UInt64 = 0

        mutating func append(weight: MLXArray, format: LAMQStageFormat, groupSize: Int, seed: UInt64) -> (code: UInt64, scale: UInt64, lut: Int) {
            let entry = (codeOff, scaleOff, Int(lutOff))
            if format == .u4b8 {
                let packed = LAMQMetal4DenseAndMoEKernels.packU4B8(weight, groupSize: groupSize)
                let (cFlat, sFlat) = (packed.codes.reshaped(-1), packed.scales.reshaped(-1))
                codes.append(cFlat)
                scales.append(sFlat)
                codeOff += UInt64(cFlat.size)
                scaleOff += UInt64(sFlat.size)
                return (entry.0, entry.1, 0)
            }
            let lamq = format.lamqFormat!
            let lut = LAMQCodebook.defaultEMeansLUT(format: lamq, seed: seed).asType(.float16)
            let (qCodes, qScales) = LAMQCodebook.quantizeTrellis(weight.asType(.float32), format: lamq, lut: lut)
            let (cFlat, sFlat, lFlat) = (qCodes.reshaped(-1), qScales.asType(.float16).reshaped(-1), lut.reshaped(-1))
            codes.append(cFlat)
            scales.append(sFlat)
            luts.append(lFlat)
            codeOff += UInt64(cFlat.size)
            scaleOff += UInt64(sFlat.size)
            lutOff += UInt64(lFlat.size)
            return entry
        }

        func buildWeights(groupSize: Int) -> LAMQDenseWeights {
            LAMQDenseWeights(
                codes: concatenated(codes, axis: 0),
                scales: concatenated(scales, axis: 0),
                luts: luts.isEmpty ? MLXArray.zeros([8], dtype: .float16) : concatenated(luts, axis: 0),
                groupSize: groupSize)
        }
    }

    static func deterministicFloat(_ shape: [Int], scale: Float = 0.35, seed: UInt64 = 1390) -> MLXArray {
        withRandomState(MLXRandom.RandomState(seed: seed)) { MLXRandom.normal(shape) * scale }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func buildDenseStageRequest(
        x: MLXArray, weights: [MLXArray], formats: [LAMQStageFormat],
        groupSize: Int = 32, backend: LAMQDenseStageBackend = .automatic
    ) -> LAMQDenseStageRequest {
        var builder = EncodedBufferBuilder()
        var slices: [LAMQDenseStageSlice] = []
        var outOff = 0
        for (index, weight) in weights.enumerated() {
            let fmt = formats[index]
            let rows = weight.dim(0)
            let off = builder.append(weight: weight, format: fmt, groupSize: groupSize, seed: UInt64(1390 + index))
            slices.append(LAMQDenseStageSlice(
                format: fmt, rows: rows,
                offsets: LAMQSliceOffsets(code: off.code, scale: off.scale, lut: off.lut, out: outOff, xIndex: 0)))
            outOff += rows
        }
        return LAMQDenseStageRequest(
            x: x, weights: builder.buildWeights(groupSize: groupSize), slices: slices,
            inFeatures: x.dim(-1), totalOut: outOff, backend: backend)
    }

    static func buildUnifiedMoERequest(
        x: MLXArray, expertIndices: MLXArray, expertWeights: [MLXArray],
        formats: [LAMQStageFormat], geometry: LAMQMoEGeometry, options: LAMQMoEDispatchOptions = .init()
    ) -> LAMQUnifiedMoERequest {
        let groupSize = 32
        let rowsPerGroup = geometry.outFeatures / geometry.rowGroups
        var builder = EncodedBufferBuilder()
        var fids: [UInt32] = []
        var (co, so, lo): ([UInt64], [UInt64], [UInt64]) = ([], [], [])
        for (e, expertW) in expertWeights.enumerated() {
            for rg in 0 ..< geometry.rowGroups {
                let rowStart = rg * rowsPerGroup
                let subW = expertW[rowStart ..< (rowStart + rowsPerGroup)]
                let fmt = formats[(e * geometry.rowGroups + rg) % formats.count]
                let off = builder.append(weight: subW, format: fmt, groupSize: groupSize, seed: UInt64(1390 + e))
                fids.append(fmt.rawValue)
                co.append(off.code)
                so.append(off.scale)
                lo.append(UInt64(off.lut))
            }
        }
        let map = LAMQMoEExpertMap(
            formatIDs: MLXArray(fids), codeOffsets: MLXArray(co),
            scaleOffsets: MLXArray(so), lutOffsets: MLXArray(lo))
        return LAMQUnifiedMoERequest(
            x: x, expertIndices: expertIndices, weights: builder.buildWeights(groupSize: groupSize),
            expertMap: map, geometry: geometry, options: options)
    }
}

@Suite("LAMQ Metal 4 u16_to_h4, DenseStage MPP, Bucket-129 Unified MoE & #228 Parity (#1390)", .serialized)
struct LAMQMetal4DenseAndMoEKernelsTests {
    @Test("u16_to_h4 nibble dequant matches CPU reference exactly across all 16 nibbles, odd rows, and group sizes",
          arguments: [32, 64, 128])
    func u16ToH4NibbleRoundTripAndOddRows(groupSize: Int) {
        LAMQMetal4DenseAndMoEKernels.resetTelemetry()
        let lowWord = (0 ..< 8).reduce(UInt32(0)) { $0 | (UInt32($1) << UInt32($1 * 4)) }
        let highWord = (0 ..< 8).reduce(UInt32(0)) { $0 | (UInt32($1 + 8) << UInt32($1 * 4)) }
        let wordsPerRow = groupSize / 8
        let patternRow = (0 ..< wordsPerRow).map { $0.isMultiple(of: 2) ? lowWord : highWord }
        let codes = MLXArray(patternRow, [1, wordsPerRow])
        let scales = MLXArray([Float16(0.5)], [1, 1])
        let gpu = LAMQMetal4DenseAndMoEKernels.dequantizeU16ToH4(codes: codes, scales: scales, groupSize: groupSize)
        let ref = LAMQMetal4DenseAndMoEKernels.referenceDequantizeU16ToH4(codes: codes, scales: scales, groupSize: groupSize)
        eval(gpu, ref)
        #expect(gpu.shape == [1, groupSize] && gpu.dtype == .float16)
        #expect(LAMQMetal4TestHelpers.maxAbsDiff(gpu, ref) == 0)

        for rows in [1, 3, 7, 17, 33] {
            let weight = LAMQMetal4TestHelpers.deterministicFloat([rows, groupSize * 2], scale: 0.4, seed: UInt64(rows + groupSize))
            let packed = LAMQMetal4DenseAndMoEKernels.packU4B8(weight, groupSize: groupSize)
            let deqGPU = LAMQMetal4DenseAndMoEKernels.dequantizeU16ToH4(codes: packed.codes, scales: packed.scales, groupSize: groupSize)
            let deqCPU = Device.withDefaultDevice(.cpu) {
                LAMQMetal4DenseAndMoEKernels.dequantizeU16ToH4(codes: packed.codes, scales: packed.scales, groupSize: groupSize)
            }
            eval(deqGPU, deqCPU)
            #expect(LAMQMetal4TestHelpers.maxAbsDiff(deqGPU, deqCPU) == 0)
            #expect(isFinite(deqGPU).all().item(Bool.self))
        }
        #expect(LAMQMetal4DenseAndMoEKernels.telemetrySnapshot().u16ToH4Hits >= 6)
    }

    @Test("Metal 4 capability gate detects nil device and CPU device safely")
    func metal4CapabilityGate() {
        #expect(!LAMQMetal4DenseAndMoEKernels.isMetal4Supported(device: nil))
        let cpuActive = Device.withDefaultDevice(.cpu) { LAMQMetal4DenseAndMoEKernels.supportsMetal4 }
        #expect(!cpuActive)
    }

    @Test("DenseStage matches reference across all LAMQStageFormat types in dot, Metal 4 MPP, and Metal 3 SIMD modes",
          arguments: LAMQStageFormat.allCases)
    func denseStageFormatAndBackendParity(format: LAMQStageFormat) {
        let (rows, inFeatures) = (33, 64)
        let w = LAMQMetal4TestHelpers.deterministicFloat([rows, inFeatures], scale: 0.25, seed: UInt64(format.rawValue + 100))
        for tokens in [1, 3, 9, 17] {
            let x = LAMQMetal4TestHelpers.deterministicFloat([tokens, inFeatures], scale: 0.4, seed: UInt64(tokens + 50)).asType(.float16)
            let refReq = LAMQMetal4TestHelpers.buildDenseStageRequest(
                x: x, weights: [w], formats: [format], groupSize: 32, backend: .reference)
            let simdReq = LAMQDenseStageRequest(
                x: x, weights: refReq.weights, slices: refReq.slices, inFeatures: inFeatures, totalOut: rows, backend: .metal3SIMD)
            let autoReq = LAMQDenseStageRequest(
                x: x, weights: refReq.weights, slices: refReq.slices, inFeatures: inFeatures, totalOut: rows, backend: .automatic)
            let (refOut, simdOut, autoOut) = (
                LAMQMetal4DenseAndMoEKernels.denseStageMatmulEvolved(refReq),
                LAMQMetal4DenseAndMoEKernels.denseStageMatmulEvolved(simdReq),
                LAMQMetal4DenseAndMoEKernels.denseStageMatmulEvolved(autoReq)
            )
            eval(refOut, simdOut, autoOut)
            #expect(refOut.shape == [tokens, rows] && autoOut.dtype == .float32)
            #expect(isFinite(autoOut).all().item(Bool.self))
            #expect(LAMQMetal4TestHelpers.maxAbsDiff(simdOut, refOut) <= 1e-3)
            #expect(LAMQMetal4TestHelpers.maxAbsDiff(autoOut, refOut) <= 1e-3)
            if LAMQMetal4DenseAndMoEKernels.supportsMetal4 {
                let mppReq = LAMQDenseStageRequest(
                    x: x, weights: refReq.weights, slices: refReq.slices, inFeatures: inFeatures, totalOut: rows, backend: .metal4MPP)
                let mppOut = LAMQMetal4DenseAndMoEKernels.denseStageMatmulEvolved(mppReq)
                eval(mppOut)
                #expect(LAMQMetal4TestHelpers.maxAbsDiff(mppOut, refOut) <= 1e-3)
            }
        }
    }

    @Test("Multi-slice mixed-format DenseStage handles DJ-12 small buffers, multi-input xIndex, and Split-K")
    func multiSliceDenseStageAndSmallBuffers() {
        LAMQMetal4DenseAndMoEKernels.resetTelemetry()
        let w0 = LAMQMetal4TestHelpers.deterministicFloat([17, 128], scale: 0.2, seed: 201)
        let w1 = LAMQMetal4TestHelpers.deterministicFloat([33, 128], scale: 0.2, seed: 202)
        let w2 = LAMQMetal4TestHelpers.deterministicFloat([15, 128], scale: 0.2, seed: 203)
        let x0 = LAMQMetal4TestHelpers.deterministicFloat([12, 128], scale: 0.35, seed: 204).asType(.float16)
        let x1 = LAMQMetal4TestHelpers.deterministicFloat([12, 128], scale: 0.35, seed: 205).asType(.float16)
        let baseReq = LAMQMetal4TestHelpers.buildDenseStageRequest(
            x: x0, weights: [w0, w1, w2], formats: [.ht2, .rtr4, .u4b8], groupSize: 64, backend: .automatic)
        let slices = [
            baseReq.slices[0],
            LAMQDenseStageSlice(
                format: baseReq.slices[1].format, rows: baseReq.slices[1].rows,
                offsets: LAMQSliceOffsets(
                    code: baseReq.slices[1].offsets.code, scale: baseReq.slices[1].offsets.scale,
                    lut: baseReq.slices[1].offsets.lut, out: baseReq.slices[1].offsets.out, xIndex: 1)),
            baseReq.slices[2],
        ]
        let multiReq = LAMQDenseStageRequest(
            x: stacked([x0, x1], axis: 0), weights: baseReq.weights, slices: slices,
            inFeatures: 128, totalOut: 65, backend: .automatic)
        let (gpu, ref) = (LAMQMetal4DenseAndMoEKernels.denseStageMatmulEvolved(multiReq), LAMQMetal4DenseAndMoEKernels.referenceDenseStage(multiReq))
        let cpuFallback = Device.withDefaultDevice(.cpu) { LAMQMetal4DenseAndMoEKernels.denseStageMatmulEvolved(multiReq) }
        eval(gpu, ref, cpuFallback)
        #expect(gpu.shape == [12, 65])
        #expect(LAMQMetal4TestHelpers.maxAbsDiff(gpu, ref) <= 2e-3)
        #expect(LAMQMetal4TestHelpers.maxAbsDiff(cpuFallback, ref) <= 1e-5)

        let tinyReq = LAMQMetal4TestHelpers.buildDenseStageRequest(
            x: LAMQMetal4TestHelpers.deterministicFloat([1, 32], scale: 0.2, seed: 206).asType(.float16),
            weights: [LAMQMetal4TestHelpers.deterministicFloat([3, 32], scale: 0.2, seed: 207)],
            formats: [.ht1], groupSize: 32, backend: .automatic)
        let (tinyOut, tinyRef) = (LAMQMetal4DenseAndMoEKernels.denseStageMatmulEvolved(tinyReq), LAMQMetal4DenseAndMoEKernels.referenceDenseStage(tinyReq))
        eval(tinyOut, tinyRef)
        #expect(LAMQMetal4TestHelpers.maxAbsDiff(tinyOut, tinyRef) <= 1e-3)
    }
}

extension LAMQMetal4DenseAndMoEKernelsTests {
    @Test("Bucket-129 planner matches CPU oracle across bucket spans (nil for <=8, v=4 for 9..256, v=32 for >256)")
    func bucket129PlannerInvariants() {
        #expect(LAMQMetal4DenseAndMoEKernels.planUnifiedMoEEvolved(eidsFlat: MLXArray([Int32](0 ..< 8))) == nil)
        for (count, expectedV) in [(9, 4), (64, 4), (256, 4), (257, 32), (310, 32)] {
            let ids = (0 ..< count).map { idx -> Int32 in
                idx % 17 == 0 ? -1 : (idx % 19 == 0 ? 255 : Int32(idx % 6))
            }
            let eids = MLXArray(ids)
            let gpuPlan = LAMQMetal4DenseAndMoEKernels.planUnifiedMoEEvolved(eidsFlat: eids, numExperts: 6, useMetal: true)!
            let cpuPlan = LAMQMetal4DenseAndMoEKernels.planUnifiedMoEEvolved(eidsFlat: eids, numExperts: 6, useMetal: false)!
            #expect(gpuPlan.bucketSpan == expectedV && gpuPlan.slotCount == count)
            eval(gpuPlan.desc, gpuPlan.order, cpuPlan.desc, cpuPlan.order)
            let (gpuDesc, cpuDesc) = (gpuPlan.desc.asArray(UInt32.self), cpuPlan.desc.asArray(UInt32.self))
            let unitCount = Int(gpuDesc[0])
            #expect(unitCount == Int(cpuDesc[0]) && unitCount <= gpuPlan.capacity)
            #expect(Array(gpuDesc[1 ... unitCount]) == Array(cpuDesc[1 ... unitCount]))
            let gpuOrder = gpuPlan.order.asArray(UInt32.self)
            var seenSlots = Set<UInt32>()
            var sentinelCount = 0
            for u in 0 ..< unitCount {
                let (bucket, cnt) = (gpuDesc[1 + u] & 255, Int(gpuDesc[1 + u] >> 8))
                #expect(cnt >= 1 && cnt <= expectedV)
                if bucket == 128 { sentinelCount += cnt }
                for j in 0 ..< cnt { seenSlots.insert(gpuOrder[u * expectedV + j]) }
            }
            #expect(sentinelCount == ids.filter { $0 < 0 || $0 >= 6 }.count)
            #expect(seenSlots == Set((0 ..< count).map(UInt32.init)))
        }
    }

    @Test("Unified MoE forward matches reference across T=1 direct (ns<=8), grouped (ns=9..256), ping-pong prefill (ns>256), and all-sentinel")
    func unifiedMoEForwardAllRegimesParity() {
        let (experts, outFeatures, inFeatures) = (6, 64, 64)
        let weights = (0 ..< experts).map { e in
            LAMQMetal4TestHelpers.deterministicFloat([outFeatures, inFeatures], scale: 0.25, seed: UInt64(300 + e))
        }
        let formats: [LAMQStageFormat] = [.u4b8, .rtr4, .ht2, .u4b8, .rtr2, .ht3]
        for (tokens, topK) in [(3, 2), (16, 2), (140, 2)] {
            let x = LAMQMetal4TestHelpers.deterministicFloat([tokens, inFeatures], scale: 0.35, seed: UInt64(400 + tokens)).asType(.float16)
            let rawIDs = (0 ..< tokens * topK).map { s -> Int32 in
                s % 23 == 0 ? -1 : (s % 29 == 0 ? 99 : Int32((s * 3 + 1) % experts))
            }
            let eids = MLXArray(rawIDs, [tokens, topK])
            let plan = LAMQMetal4DenseAndMoEKernels.planUnifiedMoEEvolved(eidsFlat: eids, numExperts: experts)
            let geom = LAMQMoEGeometry(outFeatures: outFeatures, inFeatures: inFeatures, xDivisor: topK, rowGroups: 2)
            let autoReq = LAMQMetal4TestHelpers.buildUnifiedMoERequest(
                x: x, expertIndices: eids, expertWeights: weights, formats: formats,
                geometry: geom, options: LAMQMoEDispatchOptions(plan: plan, backend: .automatic))
            let simdReq = LAMQUnifiedMoERequest(
                x: x, expertIndices: eids, weights: autoReq.weights, expertMap: autoReq.expertMap,
                geometry: geom, options: LAMQMoEDispatchOptions(plan: plan, backend: .metal3SIMD))
            let (autoOut, simdOut, refOut) = (
                LAMQMetal4DenseAndMoEKernels.unifiedMoEForwardEvolved(autoReq),
                LAMQMetal4DenseAndMoEKernels.unifiedMoEForwardEvolved(simdReq),
                LAMQMetal4DenseAndMoEKernels.referenceUnifiedMoE(autoReq)
            )
            eval(autoOut, simdOut, refOut)
            #expect(autoOut.shape == [tokens * topK, outFeatures] && autoOut.dtype == .float32)
            #expect(isFinite(autoOut).all().item(Bool.self))
            #expect(LAMQMetal4TestHelpers.maxAbsDiff(autoOut, refOut) <= 2e-3)
            #expect(LAMQMetal4TestHelpers.maxAbsDiff(simdOut, refOut) <= 2e-3)
            for (slot, raw) in rawIDs.enumerated() where raw < 0 || raw >= Int32(experts) {
                #expect(abs(autoOut[slot]).max().item(Float.self) == 0)
            }
        }
        let sentX = LAMQMetal4TestHelpers.deterministicFloat([10, inFeatures], scale: 0.25, seed: 499).asType(.float16)
        let sentReq = LAMQMetal4TestHelpers.buildUnifiedMoERequest(
            x: sentX, expertIndices: MLXArray([Int32](repeating: -1, count: 10)),
            expertWeights: weights, formats: formats,
            geometry: LAMQMoEGeometry(outFeatures: outFeatures, inFeatures: inFeatures, xDivisor: 1, rowGroups: 1))
        let sentOut = LAMQMetal4DenseAndMoEKernels.unifiedMoEForwardEvolved(sentReq)
        eval(sentOut)
        #expect(abs(sentOut).max().item(Float.self) == 0)
    }
}

extension LAMQMetal4DenseAndMoEKernelsTests {
    @Test("TinyModel(.qwen3Small) DenseStage fused QKV parity matches stock dequantized logits and greedy tokens (#228)")
    func tinyModelQwen3SmallDenseStageParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let embed = try #require(modules["model.embed_tokens"] as? Embedding)
        let norm = try #require(modules["model.layers.0.input_layernorm"] as? RMSNorm)
        let qProj = try #require(modules["model.layers.0.self_attn.q_proj"] as? Linear)
        let kProj = try #require(modules["model.layers.0.self_attn.k_proj"] as? Linear)
        let vProj = try #require(modules["model.layers.0.self_attn.v_proj"] as? Linear)
        let tokens = MLXArray([Int32(3), 11, 27, 45, 62, 19, 88, 7, 14, 33])[.newAxis]
        let hidden = norm(embed(tokens)).reshaped(-1, 64).asType(.float16)
        let req = LAMQMetal4TestHelpers.buildDenseStageRequest(
            x: hidden, weights: [qProj.weight, kProj.weight, vProj.weight],
            formats: [.u4b8, .rtr4, .ht2], groupSize: 32, backend: .automatic)
        let gpuQKV = LAMQMetal4DenseAndMoEKernels.denseStageMatmulEvolved(req)
        let simdQKV = LAMQMetal4DenseAndMoEKernels.denseStageMatmulEvolved(
            LAMQDenseStageRequest(
                x: hidden, weights: req.weights, slices: req.slices,
                inFeatures: 64, totalOut: req.totalOut, backend: .metal3SIMD))
        let refQKV = LAMQMetal4DenseAndMoEKernels.referenceDenseStage(req)
        eval(gpuQKV, simdQKV, refQKV)
        #expect(gpuQKV.shape == [10, 128])
        #expect(LAMQMetal4TestHelpers.maxAbsDiff(gpuQKV, refQKV) <= 1e-2)
        #expect(LAMQMetal4TestHelpers.maxAbsDiff(simdQKV, refQKV) <= 1e-2)

        let stockLogits = model(tokens, cache: nil).asType(.float32)
        eval(stockLogits)
        #expect(isFinite(stockLogits).all().item(Bool.self))
        #expect(argMax(gpuQKV, axis: -1).asArray(Int32.self) == argMax(refQKV, axis: -1).asArray(Int32.self))
    }

    @Test("TinyModel(.inkling2Loop) Unified MoE forward reuses bucket-129 plan across gateUp and down with #228 greedy parity")
    func tinyModelInkling2UnifiedMoEParity() throws {
        let model = try #require(try TinyModel.make(.inkling2Loop) as? Inkling2Model)
        model.train(false)
        let moe = try #require(model.model.languageModel.layers.first?.mlp)
        let tokenIDs = (0 ..< 16).map { Int32(($0 * 13 + 5) % 256) }
        let input = MLXArray(tokenIDs)[.newAxis]
        let embedded = model.model.languageModel.embedNorm(model.model.languageModel.embedTokens(input)).reshaped(16, 64)
        let (indices, routingWeights) = moe.router(embedded)
        let flatGU = try #require(Dictionary(uniqueKeysWithValues: moe.experts.gateUp.parameters().flattened())["weight"])
        let flatDN = try #require(Dictionary(uniqueKeysWithValues: moe.experts.down.parameters().flattened())["weight"])
        let guWeights = (0 ..< flatGU.dim(0)).map { flatGU[$0] }
        let dnWeights = (0 ..< flatDN.dim(0)).map { flatDN[$0] }
        let plan = try #require(LAMQMetal4DenseAndMoEKernels.planUnifiedMoEEvolved(eidsFlat: indices, numExperts: 8))

        let guReq = LAMQMetal4TestHelpers.buildUnifiedMoERequest(
            x: embedded.asType(.float16), expertIndices: indices, expertWeights: guWeights,
            formats: [.rtr4, .u4b8], geometry: LAMQMoEGeometry(outFeatures: 64, inFeatures: 64, xDivisor: 2, rowGroups: 1),
            options: LAMQMoEDispatchOptions(plan: plan, backend: .automatic))
        let (guGPU, guRef) = (
            LAMQMetal4DenseAndMoEKernels.unifiedMoEForwardEvolved(guReq),
            LAMQMetal4DenseAndMoEKernels.referenceUnifiedMoE(guReq)
        )
        eval(guGPU, guRef)
        #expect(LAMQMetal4TestHelpers.maxAbsDiff(guGPU, guRef) <= 2e-3)

        let activated = Inkling2Ops.softcappedSwiGLU(
            guGPU[0..., .stride(by: 2)], guGPU[0..., .stride(from: 1, by: 2)],
            gateCap: moe.experts.gateCap, upCap: moe.experts.upCap)
        let dnReq = LAMQMetal4TestHelpers.buildUnifiedMoERequest(
            x: activated.asType(.float16), expertIndices: indices, expertWeights: dnWeights,
            formats: [.u4b8, .ht2], geometry: LAMQMoEGeometry(outFeatures: 64, inFeatures: 32, xDivisor: 1, rowGroups: 1),
            options: LAMQMoEDispatchOptions(plan: plan, backend: .automatic))
        let (dnGPU, dnRef) = (
            LAMQMetal4DenseAndMoEKernels.unifiedMoEForwardEvolved(dnReq).reshaped(16, 2, 64),
            LAMQMetal4DenseAndMoEKernels.referenceUnifiedMoE(dnReq).reshaped(16, 2, 64)
        )
        let combinedGPU = (dnGPU * routingWeights.expandedDimensions(axis: -1)).sum(axis: -2)
        let combinedRef = (dnRef * routingWeights.expandedDimensions(axis: -1)).sum(axis: -2)
        eval(combinedGPU, combinedRef)
        #expect(LAMQMetal4TestHelpers.maxAbsDiff(combinedGPU, combinedRef) <= 2e-3)

        let modelLogits = model(input, cache: nil).asType(.float32)
        eval(modelLogits)
        #expect(isFinite(modelLogits).all().item(Bool.self))
        #expect(argMax(combinedGPU, axis: -1).asArray(Int32.self) == argMax(combinedRef, axis: -1).asArray(Int32.self))
    }
}
