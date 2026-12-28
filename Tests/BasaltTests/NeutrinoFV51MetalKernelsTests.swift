import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import Testing

fileprivate struct VQFixture {
    let layer: NeutrinoFV51VQMoELayer
    let metaWords: [UInt32]
    let payloadBytes: UInt64
}

@Suite("Neutrino-2 FV51MAC1 Fused Metal Kernels #228 Parity and Bounds (#1783)", .serialized)
struct NeutrinoFV51MetalKernelsTests {
    static func tolerance(for dtype: DType) -> Float { dtype == .float32 ? 1e-4 : 1e-3 }

    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        var best: Float = 0
        for (a, b) in zip(lhs, rhs) { best = Swift.max(best, Swift.abs(a - b)) }
        return best
    }

    static func makeSafeLUT(seed: Int) -> [Int8] {
        (0 ..< (NeutrinoFV51Constants.trellisLUTEntries * NeutrinoFV51Constants.trellisVectorDim)).map { idx in
            Int8(((idx * (31 + seed * 2) + 17 + seed) % 255) - 127)
        }
    }

    static func makeCB128KI8(entries: Int = NeutrinoFV51Constants.trellisCB128KEntries) -> [Int8] {
        (0 ..< (entries * 4)).map { idx in Int8(((idx * 43 + 19) % 255) - 127) }
    }

    static func makeCB128KF16(entries: Int = NeutrinoFV51Constants.trellisCB128KEntries) -> [Float16] {
        (0 ..< (entries * 4)).map { idx in Float16(Float(((idx * 37 + 11) % 201) - 100) * 0.001) }
    }

    static func makeVQCodebook(kind: NeutrinoFV51CodebookKind, cbDType: DType) -> MLXArray {
        if kind == .lutI8 { return MLXArray(makeSafeLUT(seed: 5), [NeutrinoFV51Constants.trellisLUTEntries, 4]) }
        if cbDType == .int8 { return MLXArray(makeCB128KI8(), [NeutrinoFV51Constants.trellisCB128KEntries, 4]) }
        return MLXArray(makeCB128KF16(), [NeutrinoFV51Constants.trellisCB128KEntries, 4]).asType(cbDType)
    }

    fileprivate static func makeVQFixture(
        stepBitsPerExpert: [Int], geometry: NeutrinoFV51MoEGeometry,
        codebookKind: NeutrinoFV51CodebookKind, cbDType: DType = .int8, dtype: DType
    ) throws -> VQFixture {
        var (blob, metaWords, scalesHost) = ([UInt8](), [UInt32](), [Float]())
        let scaleBase: Float = (cbDType == .int8) ? 0.0004 : 0.04
        for (e, stepBits) in stepBitsPerExpert.enumerated() {
            let spec = NeutrinoFV51LinearSpec(outFeatures: geometry.outFeatures, inFeatures: geometry.inFeatures, scheme: .trellis(stepBits: stepBits))
            let bpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: geometry.inFeatures, stepBits: stepBits)
            let seeds = (0 ..< geometry.outFeatures).map { UInt16(((e + 1) * 7919 + ($0 + 1) * 40503) & 0xFFFF) }
            let mask = UInt8((1 << stepBits) - 1)
            let transCount = geometry.outFeatures * Swift.max(0, geometry.inFeatures / 4 - 1)
            let transitions = (0 ..< transCount).map { UInt8(($0 * 29 + e * 13 + 7) & Int(mask)) }
            let packed = try NeutrinoFV51Decoder.packTrellisBitstream(seeds: seeds, transitions: transitions, spec: spec)
            let offset = UInt64(blob.count)
            blob.append(contentsOf: packed)
            metaWords.append(contentsOf: [UInt32(truncatingIfNeeded: offset), UInt32(truncatingIfNeeded: offset >> 32), UInt32(bpr), UInt32(stepBits)])
            for r in 0 ..< geometry.outFeatures { scalesHost.append(scaleBase * (1.0 + Float((r + e) % 5) * 0.1)) }
        }
        let layer = NeutrinoFV51VQMoELayer(
            payload: MLXArray(blob, [blob.count]), meta: MLXArray(metaWords, [stepBitsPerExpert.count, 4]),
            codebook: makeVQCodebook(kind: codebookKind, cbDType: cbDType), codebookKind: codebookKind,
            scales: MLXArray(scalesHost, [stepBitsPerExpert.count, geometry.outFeatures]).asType(dtype), geometry: geometry
        )
        return VQFixture(layer: layer, metaWords: metaWords, payloadBytes: UInt64(blob.count))
    }

    static func assertFiniteAndClose(_ actual: MLXArray, expected: [Float], shape: [Int], dtype: DType) throws {
        eval(actual)
        try #require(actual.shape == shape && actual.dtype == dtype)
        #expect(!isNaN(actual).any().item(Bool.self))
        #expect(!isInf(actual).any().item(Bool.self))
        let f32 = contiguous(actual.asType(.float32))
        eval(f32)
        let diff = maxAbsDiff(f32.asArray(Float.self), expected)
        #expect(diff <= tolerance(for: dtype), "dtype=\(dtype) maxAbsDiff=\(diff) > \(tolerance(for: dtype))")
    }

    @Test(
        "#228 parity: sub-2-bit VQ MoE GEMV with exp_lut_i8 matches CPU for gu_al 2D and dn_al 3D weighted paths",
        arguments: [DType.float32, .float16, .bfloat16]
    )
    func vqMoEGemvLutI8ParityAndTelemetry(dtype: DType) throws {
        let geom = NeutrinoFV51MoEGeometry(outFeatures: 17, inFeatures: 32)
        let fix = try Self.makeVQFixture(stepBitsPerExpert: [4, 5, 6, 8], geometry: geom, codebookKind: .lutI8, dtype: dtype)
        try NeutrinoFV51MetalKernels.validateVQMoEMeta(fix.metaWords, numExperts: 4, geometry: geom, payloadBytes: fix.payloadBytes)
        let (tokens, topK) = (3, 2)
        let expertIDs = MLXArray([Int32(0), 2, 1, 3, 2, 0], [tokens, topK])
        let x2d = MLXArray((0 ..< (tokens * geom.inFeatures)).map { Float(($0 * 17 % 21) - 10) * 0.008 }, [tokens, geom.inFeatures]).asType(dtype)
        let ref2d = try NeutrinoFV51MetalKernels.cpuReferenceVQMoEGemv(x: x2d, layer: fix.layer, expertIndices: expertIDs)
        let registry = NativeKernelStatusRegistry()
        let (metal2d, tel) = try NeutrinoFV51MetalKernels.withTelemetryScope(registry: registry) {
            try NeutrinoFV51MetalKernels.vqMoEGemv(x: x2d, layer: fix.layer, expertIndices: expertIDs)
        }
        try Self.assertFiniteAndClose(metal2d, expected: ref2d, shape: [tokens, topK, geom.outFeatures], dtype: dtype)
        if Device.defaultDevice() == .gpu {
            #expect(tel.vqMoEGemv.hits == 1 && tel.vqMoEGemv.fallbacks == 0 && tel.vqMoEGemv.hitRate == 1.0)
            let entry = try #require(registry.snapshot().kernels.first { $0.name == NeutrinoFV51MetalKernelKind.vqMoEGemv.rawValue })
            #expect(entry.uses64BitOffsets && entry.hitCount == 1 && entry.fallbackCount == 0 && entry.state == .loaded)
        }
        let x3d = MLXArray((0 ..< (tokens * topK * geom.inFeatures)).map { Float(($0 * 13 % 19) - 9) * 0.008 }, [tokens, topK, geom.inFeatures]).asType(dtype)
        let weights = MLXArray([Float(0.6), 0.4, 0.25, 0.75, 0.5, 0.5], [tokens, topK]).asType(dtype)
        let ref3d = try NeutrinoFV51MetalKernels.cpuReferenceVQMoEGemv(x: x3d, layer: fix.layer, expertIndices: expertIDs)
        let wHost = contiguous(weights.asType(.float32))
        eval(wHost)
        let wVals = wHost.asArray(Float.self)
        var refWeighted = [Float](repeating: 0, count: tokens * geom.outFeatures)
        for t in 0 ..< tokens {
            for k in 0 ..< topK {
                let w = wVals[t * topK + k]
                for o in 0 ..< geom.outFeatures { refWeighted[t * geom.outFeatures + o] += ref3d[(t * topK + k) * geom.outFeatures + o] * w }
            }
        }
        let (metalWeighted, fbTel) = try NeutrinoFV51MetalKernels.withTelemetryScope {
            let m = try NeutrinoFV51MetalKernels.vqMoEGemvWeighted(x: x3d, layer: fix.layer, expertIndices: expertIDs, routingWeights: weights)
            _ = try NeutrinoFV51MetalKernels.vqMoEGemv(x: x2d, layer: fix.layer, expertIndices: expertIDs, useMetal: false)
            return m
        }
        try Self.assertFiniteAndClose(metalWeighted, expected: refWeighted, shape: [tokens, geom.outFeatures], dtype: dtype)
        #expect(fbTel.vqMoEGemv.fallbacks >= 1)
    }

    @Test(
        "#228 parity: VQ MoE GEMV with exp_cb128k int8/f16 codebooks and DJ-12 small buffers (< 8 elems)",
        arguments: [DType.float32, .float16, .bfloat16]
    )
    func vqMoEGemvCB128KAndSmallBuffersParity(dtype: DType) throws {
        for cbDType in [DType.int8, .float16] {
            let geom = NeutrinoFV51MoEGeometry(outFeatures: 13, inFeatures: 32)
            let fix = try Self.makeVQFixture(stepBitsPerExpert: [5, 7], geometry: geom, codebookKind: .cb128k, cbDType: cbDType, dtype: dtype)
            let expertIDs = MLXArray([UInt32(1), 0, 0, 1], [2, 2])
            let x = MLXArray((0 ..< (2 * geom.inFeatures)).map { Float(($0 * 11 % 17) - 8) * 0.008 }, [2, geom.inFeatures]).asType(dtype)
            let ref = try NeutrinoFV51MetalKernels.cpuReferenceVQMoEGemv(x: x, layer: fix.layer, expertIndices: expertIDs)
            let out = try NeutrinoFV51MetalKernels.vqMoEGemv(x: x, layer: fix.layer, expertIndices: expertIDs)
            try Self.assertFiniteAndClose(out, expected: ref, shape: [2, 2, geom.outFeatures], dtype: dtype)
        }
        let tinyGeom = NeutrinoFV51MoEGeometry(outFeatures: 3, inFeatures: 4)
        let tinyFix = try Self.makeVQFixture(stepBitsPerExpert: [6], geometry: tinyGeom, codebookKind: .lutI8, dtype: dtype)
        let tinyX = MLXArray([Float(0.05), -0.04, 0.03, -0.02], [1, 4]).asType(dtype)
        let tinyIDs = MLXArray([Int32(0)], [1, 1])
        let tinyRef = try NeutrinoFV51MetalKernels.cpuReferenceVQMoEGemv(x: tinyX, layer: tinyFix.layer, expertIndices: tinyIDs)
        let tinyOut = try NeutrinoFV51MetalKernels.vqMoEGemv(x: tinyX, layer: tinyFix.layer, expertIndices: tinyIDs)
        try Self.assertFiniteAndClose(tinyOut, expected: tinyRef, shape: [1, 1, 3], dtype: dtype)
    }
}

extension NeutrinoFV51MetalKernelsTests {
    static func makeAttnLayer(
        spec: NeutrinoFV51LinearSpec, rank: Int?, withBias: Bool, dtype: DType
    ) throws -> NeutrinoFV51AttnNFLayer {
        guard case .normalFloat(let bits, let groupSize) = spec.scheme else {
            throw NeutrinoFV51Error.invalidMetadata("expected normalFloat spec")
        }
        let (rows, cols) = (spec.outFeatures, spec.inFeatures)
        let bpr = try NeutrinoFV51Decoder.normalFloatBytesPerRow(inFeatures: cols, bits: bits, groupSize: groupSize)
        let centroids = try NeutrinoFV51Decoder.defaultNormalFloatCentroids(bits: bits)
        let modulus = 1 << bits
        let packed = try NeutrinoFV51Decoder.packNormalFloatBitstream(
            indices: (0 ..< (rows * cols)).map { UInt8(($0 * 19 + bits * 7) % modulus) }, spec: spec
        )
        let groups = cols / groupSize
        let scales = (0 ..< (rows * groups)).map { Float(0.015 + Float($0 % 5) * 0.003) }
        let bias: MLXArray? = withBias ? MLXArray((0 ..< rows).map { Float(($0 % 7) - 3) * 0.004 }, [rows]).asType(dtype) : nil
        let eora: NeutrinoFV51EoRAAdapter? = rank.map { r in
            let a = MLXArray((0 ..< (rows * r)).map { Float((($0 * 7) % 11) - 5) * 0.004 }, [rows, r]).asType(dtype)
            let b = MLXArray((0 ..< (r * cols)).map { Float((($0 * 5) % 9) - 4) * 0.004 }, [r, cols]).asType(dtype)
            return NeutrinoFV51EoRAAdapter(a: a, b: b)
        }
        return NeutrinoFV51AttnNFLayer(
            packed: MLXArray(packed, [rows, bpr]), scales: MLXArray(scales, [rows, groups]).asType(dtype),
            centroids: MLXArray(centroids, [modulus]).asType(dtype), spec: spec, bias: bias, eora: eora
        )
    }

    @Test(
        "#228 parity: 4-bit and 5-bit attention NF GEMV + rank-32 EoRA + odd ranks + bias across dtypes",
        arguments: [4, 5], [DType.float32, .float16, .bfloat16]
    )
    func attnNFGemvWithEoRAAndBiasParity(bits: Int, dtype: DType) throws {
        let configs: [(Int, Int, Int?, Bool)] = [
            (17, 32, nil, false), (19, 64, 32, false), (13, 32, 32, true), (7, 16, 3, true),
        ]
        for (rows, cols, rank, withBias) in configs {
            let spec = NeutrinoFV51LinearSpec(outFeatures: rows, inFeatures: cols, scheme: .normalFloat(bits: bits, groupSize: 16))
            let layer = try Self.makeAttnLayer(spec: spec, rank: rank, withBias: withBias, dtype: dtype)
            let x = MLXArray((0 ..< (2 * cols)).map { Float((($0 * 13) % 17) - 8) * 0.01 }, [1, 2, cols]).asType(dtype)
            let ref = try NeutrinoFV51MetalKernels.cpuReferenceAttnNFGemv(x: x, layer: layer)
            let (out, tel) = try NeutrinoFV51MetalKernels.withTelemetryScope {
                try NeutrinoFV51MetalKernels.attnNFGemv(x: x, layer: layer)
            }
            try Self.assertFiniteAndClose(out, expected: ref, shape: [1, 2, rows], dtype: dtype)
            if Device.defaultDevice() == .gpu { #expect(tel.attnNFGemv.hits == 1 && tel.attnNFGemv.fallbacks == 0) }
        }
    }

    @Test("#228 parity: attention NF GEMV handles 1D input, non-contiguous slices, rank>64 fallback, and useMetal=false")
    func attnNFGemvShapesSlicesAndFallbackParity() throws {
        let highSpec = NeutrinoFV51LinearSpec(outFeatures: 9, inFeatures: 32, scheme: .normalFloat(bits: 5, groupSize: 16))
        let layer = try Self.makeAttnLayer(spec: highSpec, rank: 72, withBias: true, dtype: .float32)
        let sliced = MLXArray((0 ..< (4 * 32)).map { Float(($0 % 13) - 6) * 0.01 }, [4, 32])[1 ..< 3, 0...]
        let ref = try NeutrinoFV51MetalKernels.cpuReferenceAttnNFGemv(x: sliced, layer: layer)
        let (highRankOut, tel) = try NeutrinoFV51MetalKernels.withTelemetryScope {
            try NeutrinoFV51MetalKernels.attnNFGemv(x: sliced, layer: layer)
        }
        try Self.assertFiniteAndClose(highRankOut, expected: ref, shape: [2, 9], dtype: .float32)
        #expect(tel.attnNFGemv.hits == 0 && tel.attnNFGemv.fallbacks == 1)

        let smallSpec = NeutrinoFV51LinearSpec(outFeatures: 3, inFeatures: 4, scheme: .normalFloat(bits: 4, groupSize: 4))
        let smallLayer = try Self.makeAttnLayer(spec: smallSpec, rank: 2, withBias: false, dtype: .float32)
        let x1d = MLXArray([Float(0.05), -0.02, 0.03, -0.04], [4])
        let ref1d = try NeutrinoFV51MetalKernels.cpuReferenceAttnNFGemv(x: x1d, layer: smallLayer)
        let (pair, tel2) = try NeutrinoFV51MetalKernels.withTelemetryScope {
            (
                try NeutrinoFV51MetalKernels.attnNFGemv(x: x1d, layer: smallLayer, useMetal: true),
                try NeutrinoFV51MetalKernels.attnNFGemv(x: x1d, layer: smallLayer, useMetal: false)
            )
        }
        try Self.assertFiniteAndClose(pair.0, expected: ref1d, shape: [3], dtype: .float32)
        try Self.assertFiniteAndClose(pair.1, expected: ref1d, shape: [3], dtype: .float32)
        #expect(tel2.attnNFGemv.fallbacks >= 1)
    }

    static func makeTieredLayer(
        counts: NeutrinoFV51TierCounts, hidden: Int, groupSize: Int, stepBits: Int, dtype: DType
    ) throws -> (layer: NeutrinoFV51TieredVocabLayer, invPerm: [Int32]) {
        let vocab = counts.n0 + counts.n4 + counts.n3 + counts.nt
        let candidate = (0 ..< vocab).map { Int32(($0 * 7 + 3) % vocab) }
        let finalPerm: [Int32] = Set(candidate).count == vocab ? candidate : (0 ..< vocab).map { Int32((vocab - 1) - $0) }
        try #require(Set(finalPerm).count == vocab)
        let t0: MLXArray? = counts.n0 > 0
            ? MLXArray((0 ..< (counts.n0 * hidden)).map { Float((($0 * 9) % 19) - 9) * 0.008 }, [counts.n0, hidden]).asType(dtype)
            : nil
        let t1 = counts.n4 > 0 ? try makeTierNF(rows: counts.n4, hidden: hidden, bits: 4, groupSize: groupSize, dtype: dtype) : nil
        let t2 = counts.n3 > 0 ? try makeTierNF(rows: counts.n3, hidden: hidden, bits: 3, groupSize: groupSize, dtype: dtype) : nil
        let t3 = counts.nt > 0 ? try makeTierTrellis(rows: counts.nt, hidden: hidden, stepBits: stepBits, dtype: dtype) : nil
        let layer = NeutrinoFV51TieredVocabLayer(
            counts: counts, hiddenSize: hidden, invPerm: MLXArray(finalPerm, [vocab]),
            tiers: NeutrinoFV51TierPayloads(t0: t0, t1: t1, t2: t2, t3: t3)
        )
        return (layer, finalPerm)
    }

    static func makeTierNF(rows: Int, hidden: Int, bits: Int, groupSize: Int, dtype: DType) throws -> NeutrinoFV51TierNFWeights {
        let spec = NeutrinoFV51LinearSpec(outFeatures: rows, inFeatures: hidden, scheme: .normalFloat(bits: bits, groupSize: groupSize))
        let bpr = try NeutrinoFV51Decoder.normalFloatBytesPerRow(inFeatures: hidden, bits: bits, groupSize: groupSize)
        let packed = try NeutrinoFV51Decoder.packNormalFloatBitstream(
            indices: (0 ..< (rows * hidden)).map { UInt8(($0 * 11 + bits * 3) % (1 << bits)) }, spec: spec
        )
        let groups = hidden / groupSize
        let scales = MLXArray((0 ..< (rows * groups)).map { Float(0.02 + Float($0 % 4) * 0.005) }, [rows, groups]).asType(dtype)
        return NeutrinoFV51TierNFWeights(packed: MLXArray(packed, [rows, bpr]), scales: scales, bits: bits, groupSize: groupSize)
    }

    static func makeTierTrellis(rows: Int, hidden: Int, stepBits: Int, dtype: DType) throws -> NeutrinoFV51TierTrellisWeights {
        let spec = NeutrinoFV51LinearSpec(outFeatures: rows, inFeatures: hidden, scheme: .trellis(stepBits: stepBits))
        let bpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: hidden, stepBits: stepBits)
        let seeds = (0 ..< rows).map { UInt16((($0 + 1) * 3571 + 17) & 0xFFFF) }
        let mask = UInt8((1 << stepBits) - 1)
        let trans = (0 ..< (rows * Swift.max(0, hidden / 4 - 1))).map { UInt8(($0 * 23 + 5) & Int(mask)) }
        let packed = try NeutrinoFV51Decoder.packTrellisBitstream(seeds: seeds, transitions: trans, spec: spec)
        let scales = MLXArray((0 ..< rows).map { Float(0.0004 + Float($0 % 5) * 0.00008) }, [rows]).asType(dtype)
        let lut = MLXArray(makeSafeLUT(seed: 9), [NeutrinoFV51Constants.trellisLUTEntries, 4])
        return NeutrinoFV51TierTrellisWeights(packed: MLXArray(packed, [rows, bpr]), scales: scales, lutI8: lut, stepBits: stepBits)
    }
}

extension NeutrinoFV51MetalKernelsTests {
    @Test(
        "#228 parity: 4-tier mixed-precision embed and lm_head (t0/t1/t2/t3 + inv_perm) match CPU across dtypes",
        arguments: [DType.float32, .float16, .bfloat16]
    )
    func tieredEmbedAndLMHeadFullParity(dtype: DType) throws {
        let counts = NeutrinoFV51TierCounts(n0: 3, n4: 5, n3: 7, nt: 9)
        let (layer, invPerm) = try Self.makeTieredLayer(counts: counts, hidden: 32, groupSize: 16, stepBits: 6, dtype: dtype)
        try NeutrinoFV51MetalKernels.validateTieredPermutation(invPerm, counts: counts)
        let vocab = 24
        let tokenIDs2D = MLXArray((0 ..< vocab).map(Int32.init), [4, 6])
        let refEmbed = try NeutrinoFV51MetalKernels.cpuReferenceTieredEmbed(tokenIDs: tokenIDs2D, layer: layer)
        let (metalEmbed, telE) = try NeutrinoFV51MetalKernels.withTelemetryScope {
            try NeutrinoFV51MetalKernels.tieredEmbed(tokenIDs: tokenIDs2D, layer: layer, outputDType: dtype)
        }
        try Self.assertFiniteAndClose(metalEmbed, expected: refEmbed, shape: [4, 6, 32], dtype: dtype)
        let hiddenVals: [Float] = (0 ..< 64).map { Float((($0 * 13) % 19) - 9) * 0.01 }
        let xHidden = MLXArray(hiddenVals, [1, 2, 32]).asType(dtype)
        let refHead = try NeutrinoFV51MetalKernels.cpuReferenceTieredLMHead(x: xHidden, layer: layer)
        let (metalHead, telH) = try NeutrinoFV51MetalKernels.withTelemetryScope {
            try NeutrinoFV51MetalKernels.tieredLMHead(x: xHidden, layer: layer)
        }
        try Self.assertFiniteAndClose(metalHead, expected: refHead, shape: [1, 2, vocab], dtype: dtype)
        if Device.defaultDevice() == .gpu {
            #expect(telE.tieredEmbed.hits == 1 && telE.tieredEmbed.fallbacks == 0)
            #expect(telH.tieredLMHead.hits == 1 && telH.tieredLMHead.fallbacks == 0)
        }
        let u32IDs = MLXArray([UInt32(0), 5, 12, 23], [4])
        let fbEmbed = try NeutrinoFV51MetalKernels.tieredEmbed(tokenIDs: u32IDs, layer: layer, outputDType: dtype, useMetal: false)
        let fbRef = try NeutrinoFV51MetalKernels.cpuReferenceTieredEmbed(tokenIDs: u32IDs, layer: layer)
        try Self.assertFiniteAndClose(fbEmbed, expected: fbRef, shape: [4, 32], dtype: dtype)
    }

    @Test("#228 parity: 4-tier embed/lm_head handles empty tiers and DJ-12 small hidden dim (H=4)")
    func tieredEmptyTiersAndSmallBuffersParity() throws {
        let counts = NeutrinoFV51TierCounts(n0: 0, n4: 4, n3: 0, nt: 5)
        let (layer, _) = try Self.makeTieredLayer(counts: counts, hidden: 4, groupSize: 4, stepBits: 5, dtype: .float32)
        let ids = MLXArray([Int32(0), 3, 6, 8], [4])
        let refE = try NeutrinoFV51MetalKernels.cpuReferenceTieredEmbed(tokenIDs: ids, layer: layer)
        let outE = try NeutrinoFV51MetalKernels.tieredEmbed(tokenIDs: ids, layer: layer, outputDType: .float32)
        try Self.assertFiniteAndClose(outE, expected: refE, shape: [4, 4], dtype: .float32)
        let x1d = MLXArray([Float(0.05), -0.04, 0.03, -0.02], [4])
        let refH = try NeutrinoFV51MetalKernels.cpuReferenceTieredLMHead(x: x1d, layer: layer)
        let outH = try NeutrinoFV51MetalKernels.tieredLMHead(x: x1d, layer: layer)
        try Self.assertFiniteAndClose(outH, expected: refH, shape: [9], dtype: .float32)
    }

    @Test("Rejects invalid shapes, unsupported dtypes, OOB meta offsets, and OOB permutations fail-closed")
    func rejectsInvalidShapesDTypesAndOOBMetadata() throws {
        let geom = NeutrinoFV51MoEGeometry(outFeatures: 4, inFeatures: 16)
        let fix = try Self.makeVQFixture(stepBitsPerExpert: [6], geometry: geom, codebookKind: .lutI8, dtype: .float32)
        let goodX = MLXArray.zeros([1, 16], dtype: .float32)
        let goodIDs = MLXArray([Int32(0)], [1, 1])
        let f64X = goodX.asType(.float64, stream: .cpu)
        #expect(throws: NeutrinoFV51Error.self) {
            _ = try NeutrinoFV51MetalKernels.vqMoEGemv(x: f64X, layer: fix.layer, expertIndices: goodIDs)
        }
        #expect(throws: NeutrinoFV51Error.self) {
            _ = try NeutrinoFV51MetalKernels.vqMoEGemv(x: MLXArray.zeros([1, 12], dtype: .float32), layer: fix.layer, expertIndices: goodIDs)
        }
        #expect(throws: NeutrinoFV51Error.self) {
            _ = try NeutrinoFV51MetalKernels.vqMoEGemvWeighted(x: goodX, layer: fix.layer, expertIndices: goodIDs, routingWeights: MLXArray.zeros([2, 1]))
        }
        #expect(throws: NeutrinoFV51Error.self) {
            try NeutrinoFV51MetalKernels.validateVQMoEMeta([UInt32.max - 4, UInt32.max, 12, 6], numExperts: 1, geometry: geom, payloadBytes: 64)
        }
        #expect(throws: NeutrinoFV51Error.self) {
            try NeutrinoFV51MetalKernels.validateVQMoEMeta([0, 0, 99, 6], numExperts: 1, geometry: geom, payloadBytes: 1024)
        }
        let badNF3 = NeutrinoFV51AttnNFLayer(
            packed: MLXArray.zeros([4, 6], dtype: .uint8), scales: MLXArray.ones([4, 2]), centroids: MLXArray.zeros([8]),
            spec: NeutrinoFV51LinearSpec(outFeatures: 4, inFeatures: 16, scheme: .normalFloat(bits: 3, groupSize: 8))
        )
        #expect(throws: NeutrinoFV51Error.self) { _ = try NeutrinoFV51MetalKernels.attnNFGemv(x: goodX, layer: badNF3) }
        let nf4Spec = NeutrinoFV51LinearSpec(outFeatures: 4, inFeatures: 16, scheme: .normalFloat(bits: 4, groupSize: 8))
        let goodNF4 = try Self.makeAttnLayer(spec: nf4Spec, rank: 4, withBias: false, dtype: .float32)
        #expect(throws: NeutrinoFV51Error.self) {
            _ = try NeutrinoFV51MetalKernels.attnNFGemv(x: f64X, layer: goodNF4)
        }
        #expect(throws: NeutrinoFV51Error.self) {
            try NeutrinoFV51MetalKernels.validateTieredPermutation([0, 1, 99], counts: NeutrinoFV51TierCounts(n0: 1, n4: 1, n3: 1, nt: 0))
        }
        #expect(throws: NeutrinoFV51Error.self) {
            try NeutrinoFV51MetalKernels.validateTieredPermutation([-1, 0], counts: NeutrinoFV51TierCounts(n0: 2, n4: 0, n3: 0, nt: 0))
        }
        let emptyLayer = NeutrinoFV51TieredVocabLayer(
            counts: NeutrinoFV51TierCounts(n0: 0, n4: 0, n3: 0, nt: 0), hiddenSize: 8,
            invPerm: MLXArray([Int32(0)], [1]), tiers: NeutrinoFV51TierPayloads()
        )
        #expect(throws: NeutrinoFV51Error.self) {
            _ = try NeutrinoFV51MetalKernels.tieredEmbed(tokenIDs: MLXArray([Int32(0)], [1]), layer: emptyLayer)
        }
    }

    @Test("MSL bounds guards zero-out OOB GPU expert IDs, corrupt 64-bit meta offsets, OOB token IDs, and OOB inv_perm safely")
    func mslRuntimeBoundsSafetyOnOOBIndicesAndCorruptMeta() throws {
        let geom = NeutrinoFV51MoEGeometry(outFeatures: 8, inFeatures: 16)
        let fix = try Self.makeVQFixture(stepBitsPerExpert: [6], geometry: geom, codebookKind: .lutI8, dtype: .float32)
        let x = MLXArray((0 ..< 16).map { Float($0 + 1) * 0.01 }, [1, 16])
        let oobExpertIDs = MLXArray([Int32(-1), Int32(99)], [1, 2])
        let outOOB = try NeutrinoFV51MetalKernels.vqMoEGemv(x: x, layer: fix.layer, expertIndices: oobExpertIDs)
        try Self.assertFiniteAndClose(outOOB, expected: [Float](repeating: 0, count: 16), shape: [1, 2, 8], dtype: .float32)

        let corruptMeta = MLXArray([UInt32.max - 8, UInt32.max, UInt32(12), UInt32(6)], [1, 4])
        let corruptLayer = NeutrinoFV51VQMoELayer(
            payload: fix.layer.payload, meta: corruptMeta, codebook: fix.layer.codebook,
            codebookKind: .lutI8, scales: fix.layer.scales, geometry: geom
        )
        let outCorrupt = try NeutrinoFV51MetalKernels.vqMoEGemv(x: x, layer: corruptLayer, expertIndices: MLXArray([Int32(0)], [1, 1]))
        try Self.assertFiniteAndClose(outCorrupt, expected: [Float](repeating: 0, count: 8), shape: [1, 1, 8], dtype: .float32)

        let counts = NeutrinoFV51TierCounts(n0: 2, n4: 2, n3: 2, nt: 2)
        let (baseTiered, _) = try Self.makeTieredLayer(counts: counts, hidden: 16, groupSize: 8, stepBits: 6, dtype: .float32)
        let oobTokens = MLXArray([Int32(-1), Int32(999)], [2])
        let embOOB = try NeutrinoFV51MetalKernels.tieredEmbed(tokenIDs: oobTokens, layer: baseTiered, outputDType: .float32)
        try Self.assertFiniteAndClose(embOOB, expected: [Float](repeating: 0, count: 32), shape: [2, 16], dtype: .float32)

        let corruptPerm = NeutrinoFV51TieredVocabLayer(
            counts: counts, hiddenSize: 16,
            invPerm: MLXArray([Int32(-1), 99, 0, 1, 2, 3, 4, 5], [8]), tiers: baseTiered.tiers
        )
        let refHead = try NeutrinoFV51MetalKernels.cpuReferenceTieredLMHead(x: x, layer: corruptPerm)
        let outHead = try NeutrinoFV51MetalKernels.tieredLMHead(x: x, layer: corruptPerm)
        try Self.assertFiniteAndClose(outHead, expected: refHead, shape: [1, 8], dtype: .float32)
    }

    @Test("Atomic telemetry counters support reset, scoped isolation, and NativeKernelStatusRegistry reporting")
    func atomicTelemetryCountersAndReset() throws {
        let counts = NeutrinoFV51TierCounts(n0: 2, n4: 0, n3: 0, nt: 0)
        let (layer, _) = try Self.makeTieredLayer(counts: counts, hidden: 8, groupSize: 8, stepBits: 6, dtype: .float32)
        let registry = NativeKernelStatusRegistry()
        let (_, tel) = try NeutrinoFV51MetalKernels.withTelemetryScope(registry: registry) {
            NeutrinoFV51MetalKernels.resetTelemetry()
            let initial = NeutrinoFV51MetalKernels.telemetrySnapshot()
            #expect(initial.totalHits == 0 && initial.totalFallbacks == 0)
            _ = try NeutrinoFV51MetalKernels.tieredEmbed(tokenIDs: MLXArray([Int32(0)], [1]), layer: layer, useMetal: false)
            _ = try NeutrinoFV51MetalKernels.tieredLMHead(x: MLXArray.ones([1, 8]), layer: layer, useMetal: false)
        }
        #expect(tel.counter(for: .tieredEmbed).fallbacks == 1)
        #expect(tel.counter(for: .tieredLMHead).fallbacks == 1)
        #expect(tel.totalFallbacks == 2 && tel.totalHits == 0)
        #expect(registry.snapshot().customKernelFallbacks == 2)
    }
}
