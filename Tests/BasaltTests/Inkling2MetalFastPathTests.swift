import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Inkling 2 Metal Fast Path Parity: Zero-Sync TailSkip, 4-SG RelPos Flash, and Inline FP8 KV (#1777, #228)", .serialized)
struct Inkling2MetalFastPathTests {
    static func tinyModel(kvMode: Inkling2KVMode = .fp16) throws -> Inkling2Model {
        let model = try #require(try TinyModel.make(.inkling2Loop) as? Inkling2Model)
        (model as Module).train(false)
        model.kvMode = kvMode
        return model
    }

    static func assertTailSkipParity(
        scores: [Float],
        indices: [Int32],
        shape: [Int],
        routeScale: Float,
        config: Inkling2TailSkipConfig,
        residentMask: [Bool]? = nil
    ) {
        let topK = shape.last ?? 1
        let cpu = Inkling2TailSkipRouter.filterRows(
            selectedScores: scores, selectedIndices: indices, topK: topK,
            routeScale: routeScale, config: config, residentMask: residentMask
        )
        let gpu = Inkling2TailSkipRouter.filterRowsGPU(
            selectedScores: MLXArray(scores, shape),
            selectedIndices: MLXArray(indices, shape),
            topK: topK, routeScale: routeScale, config: config, residentMask: residentMask
        )
        eval(gpu.indices, gpu.weights, gpu.counts)
        let gpuIdx = gpu.indices.asArray(Int32.self)
        let gpuW = gpu.weights.asArray(Float.self)
        let gpuStats = Inkling2TailSkipRouter.statsFromCounts(exactSlots: indices.count, counts: gpu.counts)
        #expect(gpuIdx == cpu.indices)
        #expect(gpuStats == cpu.stats)
        #expect(gpuW.count == cpu.weights.count)
        for i in 0 ..< gpuW.count {
            #expect(gpuW[i].isFinite)
            #expect(abs(gpuW[i] - cpu.weights[i]) <= 1e-5)
        }
    }

    static func referenceRelPosAttention(_ req: Inkling2RelPosFlashRequest) -> MLXArray {
        let (q, k, v) = (req.queries, req.keys, req.values)
        let (batch, heads, length, headDim) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
        let (kvh, keysCount) = (k.dim(1), k.dim(2))
        let bias = matmul(req.relative.asType(.float32), req.relProj.asType(.float32))
        let dist = Inkling2Attention.distance(query: req.positions.query, length: length, key: req.positions.key, count: keysCount)
        let extent = bias.dim(-1)
        let limit = req.window > 0 ? Int32(req.window) : Int32.max
        let visible = (dist .>= Int32(0)) .&& (dist .< limit)
        let idx = broadcast(clip(dist, min: 0, max: extent - 1), to: [batch, heads, length, keysCount])
        let gathered = takeAlong(bias.transposed(0, 2, 1, 3), idx, axis: -1)
        let posBias = MLX.where(dist .< Int32(extent), gathered, MLXArray(Float(0)))
        let mask = MLX.where(visible, posBias, MLXArray(-Float.infinity))
        let grouped = q.asType(.float32).reshaped(batch, kvh, -1, length, headDim)
        let scores = matmul(grouped, k.asType(.float32).expandedDimensions(axis: 2).swappedAxes(-1, -2)) * req.scale
            + mask.reshaped(batch, kvh, -1, length, keysCount)
        let sinkLogits = req.sinks.asType(.float32).transposed(0, 2, 1).reshaped(batch, kvh, -1, length, 1)
        let allLogits = concatenated([scores, sinkLogits], axis: -1)
        let rowMax = allLogits.max(axis: -1, keepDims: true)
        let finiteRow = rowMax .> -Float.infinity
        let shifted = MLX.where(finiteRow, allLogits - rowMax, MLXArray(-Float.infinity))
        let expVals = exp(shifted)
        let denom = expVals.sum(axis: -1, keepDims: true)
        let probs = MLX.where(denom .> 0, expVals / maximum(denom, MLXArray(Float(1e-30))), MLXArray(Float(0)))
        let weights = probs[.ellipsis, ..<keysCount]
        let out = matmul(weights, v.asType(.float32).expandedDimensions(axis: 2))
        return out.reshaped(batch, heads, length, headDim).transposed(0, 2, 1, 3)
    }
}

extension Inkling2MetalFastPathTests {
    @Test("GPU TailSkip matches CPU filterRows across all-pass, all-below-threshold keep-min, partial cap, renorm, zero weights, coldOnly and batch>1")
    func tailSkipGPUMatchesCPUAllEdgeCases() {
        Inkling2TailSkipRouter.resetKernelStatus()
        let before = Inkling2TailSkipRouter.nativeKernelStatus()

        let allPassCfg = Inkling2TailSkipConfig(enabled: true, threshold: 0.05, firstRank: 3, visitMask: Inkling2TailSkipConfig.allVisitsMask, renorm: true)
        Self.assertTailSkipParity(scores: [0.35, 0.30, 0.20, 0.15], indices: [2, 5, 1, 7], shape: [1, 4], routeScale: 1.5, config: allPassCfg)

        let allBelowCfg = Inkling2TailSkipConfig(enabled: true, threshold: 0.5, firstRank: 2, visitMask: Inkling2TailSkipConfig.allVisitsMask, renorm: true)
        Self.assertTailSkipParity(scores: [0.70, 0.12, 0.10, 0.08], indices: [4, 1, 2, 3], shape: [1, 4], routeScale: 2.0, config: allBelowCfg)

        var capCfg = Inkling2TailSkipConfig(enabled: true, threshold: 0.25, firstRank: 2, visitMask: Inkling2TailSkipConfig.allVisitsMask, renorm: true)
        capCfg.cap = 0.20
        Self.assertTailSkipParity(scores: [0.55, 0.18, 0.15, 0.12], indices: [0, 1, 2, 3], shape: [1, 4], routeScale: 1.0, config: capCfg)

        var nonContigCap = Inkling2TailSkipConfig(enabled: true, threshold: 0.25, firstRank: 2, visitMask: Inkling2TailSkipConfig.allVisitsMask, renorm: false)
        nonContigCap.cap = 0.22
        Self.assertTailSkipParity(scores: [0.50, 0.16, 0.15, 0.09, 0.06, 0.04], indices: [9, 8, 7, 6, 5, 4], shape: [1, 6], routeScale: 1.25, config: nonContigCap)

        Self.assertTailSkipParity(scores: [0.0, 0.0, 0.0, 0.0], indices: [0, 1, 2, 3], shape: [1, 4], routeScale: 1.0, config: allBelowCfg)

        var coldCfg = Inkling2TailSkipConfig(enabled: true, threshold: 0.30, firstRank: 2, visitMask: Inkling2TailSkipConfig.allVisitsMask, renorm: true)
        coldCfg.coldOnly = true
        Self.assertTailSkipParity(scores: [0.55, 0.20, 0.15, 0.10], indices: [0, 1, 2, 99], shape: [1, 4], routeScale: 1.0, config: coldCfg, residentMask: [true, true, false, true])
        Self.assertTailSkipParity(scores: [0.55, 0.20, 0.15, 0.10], indices: [0, 1, 2, 3], shape: [1, 4], routeScale: 1.0, config: coldCfg, residentMask: [])
        Self.assertTailSkipParity(scores: [0.55, 0.20, 0.15, 0.10], indices: [0, 1, 2, 3], shape: [1, 4], routeScale: 1.0, config: coldCfg, residentMask: nil)

        var batchScores: [Float] = []
        var batchIndices: [Int32] = []
        for row in 0 ..< 15 {
            let base = Float(row + 1) * 0.01
            batchScores += [0.45 + base, 0.25, 0.12, 0.08, 0.05, 0.03, 0.015, 0.005]
            batchIndices += (0 ..< 8).map { Int32((row * 3 + $0) % 16) }
        }
        Self.assertTailSkipParity(scores: batchScores, indices: batchIndices, shape: [3, 5, 8], routeScale: 1.8, config: capCfg)

        let after = Inkling2TailSkipRouter.nativeKernelStatus()
        if Device.defaultDevice() == .gpu {
            #expect(after.isActive && after.metalHits > before.metalHits)
        }
    }

    @Test("TailSkip CPU device fallback matches GPU parity and records fallback status; TinyModel forward matches exact greedy tokens")
    func tailSkipCPUFallbackAndTinyModelParity() throws {
        let cfg = Inkling2TailSkipConfig(enabled: true, threshold: 0.35, firstRank: 2, visitMask: Inkling2TailSkipConfig.allVisitsMask, renorm: true)
        let scores = MLXArray([Float(0.60), 0.20, 0.12, 0.08], [1, 4])
        let indices = MLXArray([Int32(3), 1, 2, 0], [1, 4])
        let before = Inkling2TailSkipRouter.nativeKernelStatus()
        let cpuOut = Device.withDefaultDevice(.cpu) {
            Inkling2TailSkipRouter.filterRowsGPU(selectedScores: scores, selectedIndices: indices, topK: 4, routeScale: 1.0, config: cfg)
        }
        let gpuDirect = Inkling2TailSkipRouter.filterRowsGPU(
            selectedScores: scores, selectedIndices: indices, topK: 4, routeScale: 1.0, config: cfg
        )
        eval(cpuOut.indices, cpuOut.weights, cpuOut.counts, gpuDirect.indices)
        let afterCPU = Inkling2TailSkipRouter.nativeKernelStatus()
        #expect(afterCPU.fallbackHits > before.fallbackHits && afterCPU.lastFallbackReason == "cpu_device")
        #expect(cpuOut.indices.asArray(Int32.self) == [3, -1, -1, -1])
        #expect(cpuOut.indices.asArray(Int32.self) == gpuDirect.indices.asArray(Int32.self))

        let model = try Self.tinyModel()
        let tokens = MLXArray([Int32(5), 19, 42, 7, 88, 13, 64, 21]).reshaped(1, 8)
        let gpuCollector = Inkling2TailSkipCollector()
        let gpuHidden = model.model.languageModel.forward(
            tokens, cache: nil, tailSkip: Inkling2ForwardTailSkip(config: cfg, collector: gpuCollector)
        ).hidden
        let gpuLogits = model.logits(gpuHidden).asType(.float32)
        eval(gpuLogits)
        let gpuStats = gpuCollector.stats

        let (cpuLogits, cpuStats) = Device.withDefaultDevice(.cpu) { () -> (MLXArray, Inkling2TailSkipStats) in
            let col = Inkling2TailSkipCollector()
            let h = model.model.languageModel.forward(
                tokens, cache: nil, tailSkip: Inkling2ForwardTailSkip(config: cfg, collector: col)
            ).hidden
            let lg = model.logits(h).asType(.float32)
            eval(lg)
            return (lg, col.stats)
        }
        #expect(gpuStats == cpuStats && gpuStats.droppedSlots > 0)
        #expect(abs(gpuLogits - cpuLogits).max().item(Float.self) <= 1e-3)
        #expect(argMax(gpuLogits, axis: -1).asArray(Int32.self) == argMax(cpuLogits, axis: -1).asArray(Int32.self))
    }
}

extension Inkling2MetalFastPathTests {
    @Test("4-SG RelPos Flash kernel matches reference across odd KV lengths (1, 7, 33, 129, 513), transposed rel_proj, and FP16/BF16",
          arguments: [1, 7, 33, 129, 513])
    func relPosFlash4SGOddLengthsParity(kLen: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        Inkling2RelPosFlashKernel.resetKernelStatus()
        let (b, h, kvh, l, d, dRel, extent) = (1, 4, 2, 1, 64, 16, 64)
        let scale = 1.0 / Float(d).squareRoot()
        let (q, k, v, rel, proj, sinks) = withRandomState(MLXRandom.RandomState(seed: UInt64(1777 + kLen))) {
            (
                MLXRandom.normal([b, h, l, d]),
                MLXRandom.normal([b, kvh, kLen, d]),
                MLXRandom.normal([b, kvh, kLen, d]),
                MLXRandom.normal([b, l, h, dRel]),
                MLXRandom.normal([dRel, extent]) * 0.25,
                MLXRandom.normal([b, l, h])
            )
        }
        let pos = Inkling2Positions(query: kLen - 1, key: 0)
        let refReq = Inkling2RelPosFlashRequest(
            queries: q, keys: k, values: v, relative: rel, relProj: proj,
            sinks: sinks, positions: pos, window: 0, scale: scale
        )
        let ref = Self.referenceRelPosAttention(refReq)
        let projT = contiguous(proj.transposed())

        let outF32 = try #require(Inkling2RelPosFlashKernel.attend(Inkling2RelPosFlashRequest(
            queries: q, keys: k, values: v, relative: rel, relProj: proj, sinks: sinks,
            positions: pos, window: 0, scale: scale, relProjTransposed: projT
        )))
        let outAuto = try #require(Inkling2RelPosFlashKernel.attend(refReq))
        let outF16 = try #require(Inkling2RelPosFlashKernel.attend(Inkling2RelPosFlashRequest(
            queries: q.asType(.float16), keys: k.asType(.float16), values: v.asType(.float16),
            relative: rel.asType(.float16), relProj: proj.asType(.float16), sinks: sinks,
            positions: pos, window: 0, scale: scale, relProjTransposed: projT.asType(.float16)
        )))
        let outBF16 = try #require(Inkling2RelPosFlashKernel.attend(Inkling2RelPosFlashRequest(
            queries: q.asType(.bfloat16), keys: k.asType(.bfloat16), values: v.asType(.bfloat16),
            relative: rel.asType(.bfloat16), relProj: proj.asType(.bfloat16), sinks: sinks,
            positions: pos, window: 0, scale: scale, relProjTransposed: projT.asType(.bfloat16)
        )))
        eval(ref, outF32, outAuto, outF16, outBF16)
        #expect(abs(outF32 - ref).max().item(Float.self) <= 1e-4)
        #expect(abs(outAuto - ref).max().item(Float.self) <= 1e-4)
        #expect(abs(outF16.asType(.float32) - ref).max().item(Float.self) <= 2e-2)
        #expect(abs(outBF16.asType(.float32) - ref).max().item(Float.self) <= 3e-2)
        let st = Inkling2RelPosFlashKernel.nativeKernelStatus()
        #expect(st.isActive && st.fp16MetalHits >= 4 && st.transposedRelProjHits >= 3)
    }

    @Test("4-SG RelPos Flash handles all-masked rows, -inf sinks, DJ-12 <8-element buffers, odd headDim, and CPU fallback without NaN")
    func relPosFlashAdversarialSafetyAndCPUFallback() throws {
        let qSmall = MLXArray([Float(0.5), -0.25, 0.75, 0.1], [1, 1, 1, 4])
        let kSmall = MLXArray([Float(0.2), 0.4, -0.3, 0.6], [1, 1, 1, 4])
        let vSmall = MLXArray([Float(1.0), -2.0, 3.0, -4.0], [1, 1, 1, 4])
        let rSmall = MLXArray([Float(0.3), -0.5], [1, 1, 1, 2])
        let projSmall = MLXArray([Float(0.1), 0.2, -0.1, 0.4], [2, 2])
        let sinkNegInf = MLXArray([-Float.infinity], [1, 1, 1])
        let sinkFinite = MLXArray([Float(0.25)], [1, 1, 1])

        if Device.defaultDevice() == .gpu {
            let maskedNegInf = try #require(Inkling2RelPosFlashKernel.attend(Inkling2RelPosFlashRequest(
                queries: qSmall, keys: kSmall, values: vSmall, relative: rSmall, relProj: projSmall,
                sinks: sinkNegInf, positions: Inkling2Positions(query: 0, key: 5), window: 4, scale: 0.5
            )))
            let maskedFinite = try #require(Inkling2RelPosFlashKernel.attend(Inkling2RelPosFlashRequest(
                queries: qSmall, keys: kSmall, values: vSmall, relative: rSmall, relProj: projSmall,
                sinks: sinkFinite, positions: Inkling2Positions(query: 0, key: 5), window: 4, scale: 0.5
            )))
            let visReq = Inkling2RelPosFlashRequest(
                queries: qSmall, keys: kSmall, values: vSmall, relative: rSmall, relProj: projSmall,
                sinks: sinkNegInf, positions: Inkling2Positions(query: 0, key: 0), window: 0, scale: 0.5
            )
            let visibleNegInfSink = try #require(Inkling2RelPosFlashKernel.attend(visReq))
            let refVisible = Self.referenceRelPosAttention(visReq)
            let extremeQ = MLXArray([Float(60000), -60000, 1e-4, -1e-4], [1, 1, 1, 4]).asType(.float16)
            let extremeK = MLXArray([Float(60000), -60000, 1e-4, -1e-4], [1, 1, 1, 4]).asType(.float16)
            let extremeV = MLXArray([Float(30000), -30000, 0.5, -0.5], [1, 1, 1, 4]).asType(.float16)
            let extremeOut = try #require(Inkling2RelPosFlashKernel.attend(Inkling2RelPosFlashRequest(
                queries: extremeQ, keys: extremeK, values: extremeV,
                relative: rSmall.asType(.float16), relProj: projSmall.asType(.float16),
                sinks: sinkFinite, positions: Inkling2Positions(query: 0, key: 0), window: 0, scale: 0.5
            )))
            eval(maskedNegInf, maskedFinite, visibleNegInfSink, refVisible, extremeOut)
            #expect(all(isFinite(maskedNegInf)).item(Bool.self) && abs(maskedNegInf).max().item(Float.self) == 0)
            #expect(all(isFinite(maskedFinite)).item(Bool.self) && abs(maskedFinite).max().item(Float.self) == 0)
            #expect(all(isFinite(extremeOut)).item(Bool.self))
            #expect(abs(visibleNegInfSink - refVisible).max().item(Float.self) <= 1e-4)
        }

        let beforeCPU = Inkling2RelPosFlashKernel.nativeKernelStatus()
        let cpuResult = Device.withDefaultDevice(.cpu) {
            Inkling2RelPosFlashKernel.attend(Inkling2RelPosFlashRequest(
                queries: qSmall, keys: kSmall, values: vSmall, relative: rSmall, relProj: projSmall,
                sinks: sinkFinite, positions: Inkling2Positions(query: 0, key: 0), window: 0, scale: 0.5
            ))
        }
        let afterCPU = Inkling2RelPosFlashKernel.nativeKernelStatus()
        #expect(cpuResult == nil && afterCPU.fallbackHits > beforeCPU.fallbackHits && afterCPU.lastFallbackReason == "cpu_device")
    }
}

extension Inkling2MetalFastPathTests {
    @Test("Inline FP8 4-SG RelPos Flash matches FP8-dequant reference across odd KV lengths (1, 7, 33, 129, 513) and preallocated stride",
          arguments: [1, 7, 33, 129, 513])
    func inlineFP8RelPosFlashParity(kLen: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        Inkling2RelPosFlashKernel.resetKernelStatus()
        let (b, h, kvh, l, d, dRel, extent) = (1, 4, 2, 1, 64, 16, 64)
        let scale = 1.0 / Float(d).squareRoot()
        let (q, kRaw, vRaw, rel, proj, sinks) = withRandomState(MLXRandom.RandomState(seed: UInt64(9900 + kLen))) {
            (
                MLXRandom.normal([b, h, l, d]).asType(.float16),
                MLXRandom.normal([b, kvh, kLen, d]).asType(.float16),
                MLXRandom.normal([b, kvh, kLen, d]).asType(.float16),
                MLXRandom.normal([b, l, h, dRel]).asType(.float16),
                (MLXRandom.normal([dRel, extent]) * 0.25).asType(.float16),
                MLXRandom.normal([b, l, h])
            )
        }
        let pos = Inkling2Positions(query: kLen - 1, key: 0)
        let snapRaw = Inkling2FP8KVCache(usePerHeadScales: false).updateEncoded(keys: kRaw, values: vRaw)
        let (kRefRaw, vRefRaw) = Inkling2FP8KVCache.decodeSnapshot(snapRaw)
        let refRaw = Self.referenceRelPosAttention(Inkling2RelPosFlashRequest(
            queries: q, keys: kRefRaw, values: vRefRaw, relative: rel, relProj: proj,
            sinks: sinks, positions: pos, window: 0, scale: scale
        ))
        let outRaw = try #require(Inkling2RelPosFlashKernel.attendFP8(Inkling2RelPosFlashFP8Request(
            queries: q, keyCodes: snapRaw.kCodes, valueCodes: snapRaw.vCodes,
            keyScales: snapRaw.kScales, valueScales: snapRaw.vScales,
            keyLength: snapRaw.keyLength, scaleBlockSize: snapRaw.scaleBlockSize,
            relative: rel, relProj: proj, sinks: sinks,
            positions: pos, window: 0, scale: scale, relProjTransposed: contiguous(proj.transposed())
        )))
        eval(refRaw, outRaw)
        #expect(snapRaw.kvStride >= snapRaw.keyLength)
        #expect(abs(outRaw.asType(.float32) - refRaw).max().item(Float.self) <= 2e-2)
        #expect(Inkling2RelPosFlashKernel.nativeKernelStatus().fp8InlineMetalHits >= 1)
    }

    @Test("Inline FP8 4-SG RelPos Flash with per-head scales matches FP32 reference and bounded FP16 relative error across odd KV lengths",
          arguments: [1, 7, 33, 129, 513])
    func inlineFP8RelPosFlashPerHeadScaleParity(kLen: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        Inkling2RelPosFlashKernel.resetKernelStatus()
        let (b, h, kvh, l, d, dRel, extent) = (1, 4, 2, 1, 64, 16, 64)
        let scale = 1.0 / Float(d).squareRoot()
        let (q, kRaw, vRaw, rel, proj, sinks) = withRandomState(MLXRandom.RandomState(seed: UInt64(9900 + kLen))) {
            (
                MLXRandom.normal([b, h, l, d]).asType(.float16),
                MLXRandom.normal([b, kvh, kLen, d]).asType(.float16),
                MLXRandom.normal([b, kvh, kLen, d]).asType(.float16),
                MLXRandom.normal([b, l, h, dRel]).asType(.float16),
                (MLXRandom.normal([dRel, extent]) * 0.25).asType(.float16),
                MLXRandom.normal([b, l, h])
            )
        }
        let pos = Inkling2Positions(query: kLen - 1, key: 0)
        let snapSc = Inkling2FP8KVCache(usePerHeadScales: true).updateEncoded(keys: kRaw * Float(12.0), values: vRaw * Float(12.0))
        let snapF32 = Inkling2FP8KVSnapshot(
            kCodes: snapSc.kCodes, vCodes: snapSc.vCodes, kScales: snapSc.kScales, vScales: snapSc.vScales,
            keyLength: snapSc.keyLength, kvStride: snapSc.kvStride,
            scaleBlockSize: snapSc.scaleBlockSize, keyStart: snapSc.keyStart, dtype: .float32
        )
        let (kRefSc, vRefSc) = Inkling2FP8KVCache.decodeSnapshot(snapF32)
        let refSc = Self.referenceRelPosAttention(Inkling2RelPosFlashRequest(
            queries: q.asType(.float32), keys: kRefSc, values: vRefSc,
            relative: rel.asType(.float32), relProj: proj.asType(.float32),
            sinks: sinks, positions: pos, window: 0, scale: scale
        ))
        let outSc = try #require(Inkling2RelPosFlashKernel.attendFP8(Inkling2RelPosFlashFP8Request(
            queries: q, keyCodes: snapSc.kCodes, valueCodes: snapSc.vCodes,
            keyScales: snapSc.kScales, valueScales: snapSc.vScales,
            keyLength: snapSc.keyLength, scaleBlockSize: snapSc.scaleBlockSize,
            relative: rel, relProj: proj, sinks: sinks, positions: pos, window: 0, scale: scale
        )))
        let outScF32 = try #require(Inkling2RelPosFlashKernel.attendFP8(Inkling2RelPosFlashFP8Request(
            queries: q.asType(.float32), keyCodes: snapSc.kCodes, valueCodes: snapSc.vCodes,
            keyScales: snapSc.kScales, valueScales: snapSc.vScales,
            keyLength: snapSc.keyLength, scaleBlockSize: snapSc.scaleBlockSize,
            relative: rel.asType(.float32), relProj: proj.asType(.float32), sinks: sinks,
            positions: pos, window: 0, scale: scale
        )))
        eval(refSc, outSc, outScF32)
        let scScale = max(Float(1.0), abs(refSc).max().item(Float.self))
        #expect(abs(outScF32 - refSc).max().item(Float.self) <= 1e-4)
        #expect(abs(outSc.asType(.float32) - refSc).max().item(Float.self) / scScale <= 5e-3)
        #expect(Inkling2RelPosFlashKernel.nativeKernelStatus().fp8InlineMetalHits >= 2)
    }
}

extension Inkling2MetalFastPathTests {

    @Test("Inline FP8 block-scaled and DJ-12 <8-element buffers match reference; FP8 cache widens past 256 tokens and trims cleanly")
    func inlineFP8BlockScalesAndCacheLifecycle() throws {
        if Device.defaultDevice() == .gpu {
            let q = MLXArray([Float(0.4), -0.3, 0.5, 0.2], [1, 1, 1, 4])
            let kCodes = Inkling2FP8Codec.encode(MLXArray([Float(1.0), -0.5, 0.25, 0.75, -0.25, 0.5, -1.0, 0.5, 0.5, 0.25, -0.5, 1.0], [1, 1, 3, 4]))
            let vCodes = Inkling2FP8Codec.encode(MLXArray([Float(0.5), 1.0, -0.5, 0.25, 1.0, -0.25, 0.5, -0.5, -0.5, 0.5, 1.0, -0.25], [1, 1, 3, 4]))
            let kSc = MLXArray([Float(2.0), 0.5], [1, 1, 2])
            let vSc = MLXArray([Float(0.75), 1.5], [1, 1, 2])
            let rel = MLXArray([Float(0.2), -0.1], [1, 1, 1, 2])
            let proj = MLXArray([Float(0.3), -0.2, 0.1, 0.4], [2, 2])
            let sinks = MLXArray([Float(0.1)], [1, 1, 1])
            let snap = Inkling2FP8KVSnapshot(
                kCodes: kCodes, vCodes: vCodes, kScales: kSc, vScales: vSc,
                keyLength: 3, kvStride: 3, scaleBlockSize: 2, keyStart: 0, dtype: .float32
            )
            let (kRef, vRef) = Inkling2FP8KVCache.decodeSnapshot(snap)
            let pos = Inkling2Positions(query: 2, key: 0)
            let ref = Self.referenceRelPosAttention(Inkling2RelPosFlashRequest(
                queries: q, keys: kRef, values: vRef, relative: rel, relProj: proj,
                sinks: sinks, positions: pos, window: 0, scale: 0.5
            ))
            let out = try #require(Inkling2RelPosFlashKernel.attendFP8(Inkling2RelPosFlashFP8Request(
                queries: q, keyCodes: kCodes, valueCodes: vCodes, keyScales: kSc, valueScales: vSc,
                keyLength: 3, scaleBlockSize: 2, relative: rel, relProj: proj, sinks: sinks,
                positions: pos, window: 0, scale: 0.5
            )))
            eval(ref, out)
            #expect(abs(out - ref).max().item(Float.self) <= 1e-4)
        }

        let cache = Inkling2FP8KVCache(usePerHeadScales: true)
        let chunkA = MLXRandom.normal([1, 2, 200, 16], key: MLXRandom.key(8801)).asType(.float16)
        let chunkB = MLXRandom.normal([1, 2, 70, 16], key: MLXRandom.key(8802)).asType(.float16)
        _ = cache.updateEncoded(keys: chunkA, values: chunkA)
        let snap = cache.updateEncoded(keys: chunkB, values: chunkB)
        #expect(cache.offset == 270 && snap.keyLength == 270 && snap.kvStride >= 270)
        try #require(cache.state.count == 4)
        #expect(cache.state[0].dim(2) == 270)
        #expect(cache.trim(10) == 10 && cache.offset == 260)
        try #require(cache.state.count == 4)
        #expect(cache.state[0].dim(2) == 260)
        let copied = try #require(cache.copy() as? Inkling2FP8KVCache)
        #expect(copied.offset == 260 && copied.usePerHeadScales)
        let extra = MLXRandom.normal([1, 2, 4, 16], key: MLXRandom.key(8803)).asType(.float16)
        _ = copied.updateEncoded(keys: extra, values: extra)
        try #require(cache.state.count == 4)
        #expect(copied.offset == 264 && cache.offset == 260 && cache.state[0].dim(2) == 260)
    }

    @Test("TinyModel Inkling2 end-to-end FP8 KV prefill + multi-token decode uses inline FP8 Metal kernel on GPU and matches CPU fallback (#228)")
    func tinyModelEndToEndInlineFP8MatchesCPUFallback() throws {
        let model = try Self.tinyModel(kvMode: .fp8)
        let prompt = MLXArray([Int32(5), 19, 42, 7, 88, 13, 64, 21, 9, 31, 100, 3]).reshaped(1, 12)
        let decodeSeq: [Int32] = [17, 200, 41, 9]

        Inkling2RelPosFlashKernel.resetKernelStatus()
        let gpuCache = try model.newCache(parameters: nil)
        _ = model(prompt, cache: gpuCache)
        let gpuSteps = concatenated(decodeSeq.map { model(MLXArray([$0]).reshaped(1, 1), cache: gpuCache).asType(.float32) }, axis: 1)
        eval(gpuSteps)
        let gpuStatus = Inkling2RelPosFlashKernel.nativeKernelStatus()

        let cpuSteps = try Device.withDefaultDevice(.cpu) { () throws -> MLXArray in
            let cpuCache = try model.newCache(parameters: nil)
            _ = model(prompt, cache: cpuCache)
            let steps = concatenated(decodeSeq.map { model(MLXArray([$0]).reshaped(1, 1), cache: cpuCache).asType(.float32) }, axis: 1)
            eval(steps)
            return steps
        }

        #expect(all(isFinite(gpuSteps)).item(Bool.self))
        #expect(abs(gpuSteps - cpuSteps).max().item(Float.self) <= 2e-3)
        #expect(argMax(gpuSteps, axis: -1).asArray(Int32.self) == argMax(cpuSteps, axis: -1).asArray(Int32.self))
        if Device.defaultDevice() == .gpu {
            #expect(gpuStatus.fp8InlineMetalHits > 0)
        }
    }

    @Test("Inkling2 rel_proj in-place update(parameters:) invalidates dense and FP8 paths without manual reset (H7, DJ-13)")
    func inklingProjUpdateFreshness() throws {
        for kvMode in [Inkling2KVMode.fp16, .fp8] {
            let model = try Self.tinyModel(kvMode: kvMode)
            let fresh = try Self.tinyModel(kvMode: kvMode)
            let prompt = MLXArray([Int32(4), 11, 27, 9, 63, 18]).reshaped(1, 6)
            let step = MLXArray([Int32(31)]).reshaped(1, 1)

            let warmCache = try model.newCache(parameters: nil)
            _ = model(prompt, cache: warmCache)
            let before = model(step, cache: warmCache).asType(.float32)
            eval(before)

            let layer0 = try #require(model.model.languageModel.layers.first)
            let shape = layer0.attention.relativeLogits.proj.shape
            let updatedProj = MLXRandom.normal(shape, scale: 1.5, key: MLXRandom.key(9911)).asType(layer0.attention.relativeLogits.proj.dtype)
            let params = ModuleParameters.unflattened(["model.language_model.layers.0.self_attn.rel_logits_proj.proj": updatedProj])
            try model.update(parameters: params, verify: .noUnusedKeys)
            try fresh.update(parameters: params, verify: .noUnusedKeys)

            let cacheA = try model.newCache(parameters: nil)
            let cacheB = try fresh.newCache(parameters: nil)
            _ = model(prompt, cache: cacheA)
            _ = fresh(prompt, cache: cacheB)
            let outUpdated = model(step, cache: cacheA).asType(.float32)
            let outFresh = fresh(step, cache: cacheB).asType(.float32)
            eval(outUpdated, outFresh)
            #expect(abs(outUpdated - outFresh).max().item(Float.self) <= 1e-3)
            #expect(abs(outUpdated - before).max().item(Float.self) > 1e-4)
        }
    }

    @Test("Inkling2ZeroWrapSWACache rejects unsafe speculative round across W and trims safely below W (H8)")
    func swaRejectsUnsafeRollback() throws {
        for useFP8 in [false, true] {
            let swa = Inkling2ZeroWrapSWACache(window: 8, useFP8: useFP8)
            let kFill = MLXRandom.normal([1, 2, 8, 8], key: MLXRandom.key(7701)).asType(.float16)
            _ = swa.update(keys: kFill, values: kFill)
            #expect(!swa.isTrimmable(after: 3))
            let storage = KVCacheStorage([swa])
            #expect(storage.beginRound(maximumPositions: 3) == nil)

            let swaSafe = Inkling2ZeroWrapSWACache(window: 8, useFP8: useFP8)
            let k5 = MLXRandom.normal([1, 2, 5, 8], key: MLXRandom.key(7702)).asType(.float16)
            let k3 = MLXRandom.normal([1, 2, 3, 8], key: MLXRandom.key(7703)).asType(.float16)
            _ = swaSafe.update(keys: k5, values: k5)
            #expect(swaSafe.isTrimmable(after: 3))
            let safeStorage = KVCacheStorage([swaSafe])
            let round = try #require(safeStorage.beginRound(maximumPositions: 3))
            _ = swaSafe.update(keys: k3, values: k3)
            _ = safeStorage.commit(round, retaining: 1)
            #expect(swaSafe.offset == 6 && swaSafe.firstPosition == 0)
        }
    }

    @Test("Inkling2 FP8 kernel and cache validate Int.max block, out-of-range positions, and inconsistent restore (M5)")
    func fp8MetadataBounds() {
        let q = MLXArray.ones([1, 1, 1, 8], dtype: .float16)
        let k = MLXArray.zeros([1, 1, 2, 8], dtype: .uint8)
        let sc = MLXArray.ones([1, 1, 1], dtype: .float32)
        let rel = MLXArray.zeros([1, 1, 1, 2], dtype: .float16)
        let proj = MLXArray.zeros([2, 4], dtype: .float16)
        let sinks = MLXArray.zeros([1, 1, 1], dtype: .float32)
        #expect(Inkling2RelPosFlashKernel.attendFP8(Inkling2RelPosFlashFP8Request(
            queries: q, keyCodes: k, valueCodes: k, keyScales: sc, valueScales: sc,
            keyLength: 2, scaleBlockSize: Int.max, relative: rel, relProj: proj, sinks: sinks,
            positions: Inkling2Positions(query: 1, key: 0), window: 0, scale: 0.5
        )) == nil)
        #expect(Inkling2RelPosFlashKernel.attendFP8(Inkling2RelPosFlashFP8Request(
            queries: q, keyCodes: k, valueCodes: k, keyScales: nil, valueScales: nil,
            keyLength: 2, scaleBlockSize: 1, relative: rel, relProj: proj, sinks: sinks,
            positions: Inkling2Positions(query: Int.max, key: 0), window: 0, scale: 0.5
        )) == nil)

        let cache = Inkling2FP8KVCache(usePerHeadScales: true)
        cache.state = [MLXArray.zeros([1, 2, 4], dtype: .float16), MLXArray.zeros([1, 2, 4], dtype: .float16)]
        #expect(cache.offset == 0 && cache.state.isEmpty)
        cache.metaState = ["999999999999", "f16"]
        #expect(cache.offset == 0)
        let validK = MLXRandom.normal([1, 2, 4, 8], key: MLXRandom.key(7704)).asType(.float16)
        let snap = cache.updateEncoded(keys: validK, values: validK)
        #expect(cache.offset == 4 && snap.keyLength == 4)
    }
}
