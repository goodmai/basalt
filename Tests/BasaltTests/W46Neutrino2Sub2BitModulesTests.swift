import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

fileprivate struct MoEVQFixture {
    let decoder: Neutrino2VQMoEDecoder
    let gateUpDense: [[Float]]
    let downDense: [[Float]]
}

@Suite("W46Neutrino2Sub2BitModulesTests", .serialized)
struct W46Neutrino2Sub2BitModulesTests {
    @Test("VQ packing rejects overflowing dimensions before computing counts and preserves row boundaries")
    func packingGeometry() throws {
        let limit = Int(Int32.max)
        for (rows, groups) in [(Int.max, 2), (2, Int.max), (limit + 1, 1)] {
            #expect(throws: Neutrino2Sub2BitError.self) {
                _ = try Neutrino2VQBitPacking.packCodeIndices([], rows: rows, groupsPerRow: groups, codeBits: 16)
            }
        }
        let fit = try Neutrino2VQBitPacking.bytesPerRow(inDim: limit - 2, groupVecDim: 1, codeBits: 8)
        #expect(fit == limit - 2)
        #expect(throws: Neutrino2Sub2BitError.self) {
            _ = try Neutrino2VQBitPacking.bytesPerRow(inDim: limit - 1, groupVecDim: 1, codeBits: 8)
        }
        let rows = try Neutrino2VQBitPacking.packCodeIndices([7, 0, 4, 1, 2, 3], rows: 2, groupsPerRow: 3, codeBits: 3)
        #expect(rows == [7, 1, 209, 0])
    }

    @Test("Four-tier affine weights require per-group biases before MLX dispatch")
    func missingAffineBias() {
        let payloads = Neutrino2FourTierPayloads(t0: .affine(
            weight: .zeros([2, 8], dtype: .uint32), scales: .ones([2, 2]), biases: nil, groupSize: 32, bits: 4))
        let permutation = MLXArray([Int32(1), 0])
        #expect(throws: Neutrino2Sub2BitError.invalidConfiguration("t0 affine quantization requires biases")) {
            _ = try Neutrino2FourTierHead(hiddenDim: 64, tiers: payloads, invPerm: permutation)
        }
        #expect(throws: Neutrino2Sub2BitError.invalidConfiguration("hiddenDim outside MLX dimension range")) {
            _ = try Neutrino2FourTierHead(hiddenDim: Int.max - 63, tiers: payloads, invPerm: permutation)
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let gap = MLX.max(MLX.abs(lhs.asType(.float32) - rhs.asType(.float32)))
        eval(gap)
        return gap.item(Float.self)
    }

    static func maxAbsDiff(_ actual: MLXArray, _ expected: [Float]) -> Float {
        let flat = contiguous(actual.asType(.float32).reshaped([-1]))
        eval(flat)
        var best: Float = 0
        for (a, b) in zip(flat.asArray(Float.self), expected) { best = Swift.max(best, Swift.abs(a - b)) }
        return best
    }

    static func makeOrthogonalBlock(size: Int, angle: Float = 0.43) -> MLXArray {
        var values = [Float](repeating: 0, count: size * size)
        let (c, s) = (Foundation.cos(angle), Foundation.sin(angle))
        for i in 0 ..< size { values[i * size + i] = 1 }
        var pair = 0
        while pair + 1 < size {
            values[pair * size + pair] = c
            values[pair * size + pair + 1] = -s
            values[(pair + 1) * size + pair] = s
            values[(pair + 1) * size + pair + 1] = c
            pair += 2
        }
        return MLXArray(values, [size, size])
    }

    static func makeSafeLUT(seed: Int) -> [Int8] {
        (0 ..< (NeutrinoFV51Constants.trellisLUTEntries * NeutrinoFV51Constants.trellisVectorDim)).map { idx in
            Int8(((idx * (31 + seed * 2) + 19 + seed) % 255) - 127)
        }
    }

    static func cpuBlockRotate(x: [Float], tokens: Int, inDim: Int, sg: [Float], q: [Float], blockSize: Int) -> [Float] {
        let numBlocks = inDim / blockSize
        var out = [Float](repeating: 0, count: tokens * inDim)
        for t in 0 ..< tokens {
            for b in 0 ..< numBlocks {
                let base = t * inDim + b * blockSize
                for j in 0 ..< blockSize {
                    var acc: Float = 0
                    for i in 0 ..< blockSize { acc += (x[base + i] * sg[b * blockSize + i]) * q[i * blockSize + j] }
                    out[base + j] = acc
                }
            }
        }
        return out
    }

    static func cpuMatmul(x: [Float], w: [Float], tokens: Int, outDim: Int, inDim: Int) -> [Float] {
        var out = [Float](repeating: 0, count: tokens * outDim)
        for t in 0 ..< tokens {
            for o in 0 ..< outDim {
                var acc: Float = 0
                for k in 0 ..< inDim { acc += x[t * inDim + k] * w[o * inDim + k] }
                out[t * outDim + o] = acc
            }
        }
        return out
    }

    static func cpuActivate(_ gu: [Float], intermediateDim: Int, activation: Neutrino2MoEActivation, layout: Neutrino2GateUpLayout) -> [Float] {
        var mid = [Float](repeating: 0, count: intermediateDim)
        for i in 0 ..< intermediateDim {
            let (g, u) = layout == .interleaved ? (gu[2 * i], gu[2 * i + 1]) : (gu[i], gu[intermediateDim + i])
            let sig = Float(1.0 / (1.0 + Foundation.exp(-Double(g))))
            switch activation {
            case .swiGLU: mid[i] = (g * sig) * u
            case .softcappedSwiGLU(let gCap, let uCap):
                mid[i] = Foundation.tanh(g / gCap) * gCap * sig * (Foundation.tanh(u / uCap) * uCap)
            }
        }
        return mid
    }

    fileprivate static func cpuMoEReference(
        x: [Float], tokens: Int, fixture: MoEVQFixture, expertIDs: [Int], topK: Int
    ) -> [Float] {
        let config = fixture.decoder.config
        var out = [Float](repeating: 0, count: tokens * topK * config.hiddenDim)
        for t in 0 ..< tokens {
            let xRow = Array(x[(t * config.hiddenDim) ..< ((t + 1) * config.hiddenDim)])
            for k in 0 ..< topK {
                let eid = expertIDs[t * topK + k]
                guard eid >= 0, eid < config.numExperts else { continue }
                let gu = cpuMatmul(x: xRow, w: fixture.gateUpDense[eid], tokens: 1, outDim: 2 * config.intermediateDim, inDim: config.hiddenDim)
                let mid = cpuActivate(gu, intermediateDim: config.intermediateDim, activation: config.activation, layout: config.gateUpLayout)
                let dn = cpuMatmul(x: mid, w: fixture.downDense[eid], tokens: 1, outDim: config.hiddenDim, inDim: config.intermediateDim)
                out.replaceSubrange(((t * topK + k) * config.hiddenDim) ..< ((t * topK + k + 1) * config.hiddenDim), with: dn)
            }
        }
        return out
    }
}

extension W46Neutrino2Sub2BitModulesTests {
    @Test("#228 parity: Neutrino2BlockRotation matches CPU reference across 1D/2D/3D shapes and inverts cleanly")
    func blockRotationParityInverseAndValidation() throws {
        let (inDim, blockSize) = (64, 8)
        let sgHost = (0 ..< inDim).map { ($0 % 3 == 0 ? Float(-1.25) : Float(0.75)) + Float($0 % 5) * 0.05 }
        let qArr = Self.makeOrthogonalBlock(size: blockSize, angle: 0.57)
        let qCont = contiguous(qArr)
        eval(qCont)
        let qHost = qCont.asArray(Float.self)
        let rot = try Neutrino2BlockRotation(sg: MLXArray(sgHost, [inDim]), qMatrix: qArr, orthogonalityTolerance: 1e-4)
        #expect(rot.inDim == inDim && rot.blockSize == blockSize && rot.numBlocks == 8)
        #expect(rot.orthogonalityError() < 1e-5)

        for shape in [[inDim], [3, inDim], [2, 3, inDim]] {
            let tokens = shape.dropLast().reduce(1, *)
            let xHost = (0 ..< (tokens * inDim)).map { Float((($0 * 17) % 29) - 14) * 0.03 }
            let x = MLXArray(xHost, shape)
            let y = try rot.apply(x)
            let ref = Self.cpuBlockRotate(x: xHost, tokens: tokens, inDim: inDim, sg: sgHost, q: qHost, blockSize: blockSize)
            #expect(y.shape == shape && y.dtype == .float32)
            #expect(Self.maxAbsDiff(y, ref) < 1e-4)
            let restored = try rot.applyInverse(y)
            #expect(Self.maxAbsDiff(restored, xHost) < 1e-4)
        }

        let empty = MLXArray.zeros([0, inDim], dtype: .float32)
        #expect(rot(empty).shape == [0, inDim])
        #expect(throws: Neutrino2Sub2BitError.self) {
            _ = try Neutrino2BlockRotation(sg: MLXArray.ones([inDim]), qMatrix: MLXArray.ones([blockSize, blockSize]), orthogonalityTolerance: 1e-4)
        }
        let singular = try Neutrino2BlockRotation(sg: MLXArray([Float(1), 0, 1, 1], [4]), qMatrix: MLXArray.eye(2, dtype: .float32))
        #expect(throws: Neutrino2Sub2BitError.self) { _ = try singular.applyInverse(MLXArray.ones([1, 4])) }
        #expect(throws: Neutrino2Sub2BitError.self) { _ = try Neutrino2BlockRotation(sg: MLXArray.ones([10]), qMatrix: MLXArray.eye(4, dtype: .float32)) }
    }

    @Test("#228 parity: Neutrino2EoRALinear matches dense reference for quantized & FV51 bases, rank-32 EoRA, with & without bias")
    func eoraLinearRank32QuantizedAndBiasParity() throws {
        let (outDim, inDim, rank) = (48, 64, Neutrino2EoRALinear.defaultRank)
        #expect(rank == 32 && Neutrino2EoRALinear.isLoopedCoreLayer(6) && Neutrino2EoRALinear.isLoopedCoreLayer(17))
        #expect(!Neutrino2EoRALinear.isLoopedCoreLayer(5) && !Neutrino2EoRALinear.isLoopedCoreLayer(18))

        let sg = MLXArray((0 ..< inDim).map { ($0 % 2 == 0) ? Float(-1.0) : Float(1.0) }, [inDim])
        let rot = try Neutrino2BlockRotation(sg: sg, qMatrix: Self.makeOrthogonalBlock(size: 8, angle: 0.31), orthogonalityTolerance: 1e-4)
        let eoraA = MLXArray((0 ..< (rank * inDim)).map { Float((($0 * 7) % 19) - 9) * 0.005 }, [rank, inDim])
        let eoraB = MLXArray((0 ..< (outDim * rank)).map { Float((($0 * 11) % 17) - 8) * 0.005 }, [outDim, rank])
        let bias = MLXArray((0 ..< outDim).map { Float(($0 % 13) - 6) * 0.02 }, [outDim])
        let denseW = MLXArray((0 ..< (outDim * inDim)).map { Float((($0 * 13) % 23) - 11) * 0.015 }, [outDim, inDim])
        let qBase = QuantizedLinear(weight: denseW, bias: nil, groupSize: 32, bits: 4, mode: .affine)
        let deqBaseW = MLX.dequantized(qBase.weight, scales: qBase.scales, biases: qBase.biases, groupSize: 32, bits: 4, mode: .affine, dtype: .float32)

        let withBias = try Neutrino2EoRALinear(base: qBase, rotation: rot, eoraA: eoraA, eoraB: eoraB, bias: bias)
        let withoutBias = try Neutrino2EoRALinear(base: qBase, rotation: rot, eoraA: eoraA, eoraB: eoraB, bias: nil)
        #expect(withBias.rank == 32 && withoutBias.rank == 32)
        #expect(withBias.rotation !== withoutBias.rotation)

        let x = MLXArray((0 ..< (2 * 3 * inDim)).map { Float((($0 * 19) % 29) - 14) * 0.02 }, [2, 3, inDim])
        let xRot = try rot.apply(x)
        let eoraExact = matmul(x, matmul(eoraB, eoraA).T)
        let refNoBias = matmul(xRot, deqBaseW.T) + eoraExact
        let refWithBias = refNoBias + bias
        #expect(Self.maxAbsDiff(withBias.eoraResidual(for: x), eoraExact) < 1e-4)
        #expect(Self.maxAbsDiff(withoutBias(x), refNoBias) < 1e-4)
        #expect(Self.maxAbsDiff(withBias(x), refWithBias) < 1e-4)

        let x1d = MLXArray((0 ..< inDim).map { Float(($0 % 11) - 5) * 0.03 }, [inDim])
        let x1dRot = try rot.apply(x1d)
        let ref1d = matmul(x1dRot, deqBaseW.T) + matmul(x1d, matmul(eoraB, eoraA).T) + bias
        #expect(Self.maxAbsDiff(withBias(x1d), ref1d) < 1e-4)
        #expect(withBias(MLXArray.zeros([0, inDim], dtype: .float32)).shape == [0, outDim])
    }

    @Test("#228 parity: Neutrino2EoRALinear supports FV51 packed NF4 base and rejects invalid bias/pair/shape inputs")
    func eoraLinearFV51BaseAndFailureGuards() throws {
        let (outDim, inDim, rank) = (24, 32, 32)
        let spec = NeutrinoFV51LinearSpec(outFeatures: outDim, inFeatures: inDim, scheme: .normalFloat(bits: 4, groupSize: 16))
        let bpr = try NeutrinoFV51Decoder.normalFloatBytesPerRow(inFeatures: inDim, bits: 4, groupSize: 16)
        let packed = try NeutrinoFV51Decoder.packNormalFloatBitstream(indices: (0 ..< (outDim * inDim)).map { UInt8(($0 * 7 + 3) % 16) }, spec: spec)
        let scales = MLXArray((0 ..< (outDim * 2)).map { Float(0.02 + Float($0 % 5) * 0.004) }, [outDim, 2])
        let centroids = MLXArray(try NeutrinoFV51Decoder.defaultNormalFloatCentroids(bits: 4), [16])
        let fv51 = try NeutrinoFV51Linear(packed: MLXArray(packed, [outDim, bpr]), scales: scales, codebook: centroids, spec: spec)
        let eoraA = MLXArray((0 ..< (rank * inDim)).map { Float((($0 * 5) % 13) - 6) * 0.004 }, [rank, inDim])
        let eoraB = MLXArray((0 ..< (outDim * rank)).map { Float((($0 * 9) % 15) - 7) * 0.004 }, [outDim, rank])
        let bias = MLXArray((0 ..< outDim).map { Float(($0 % 7) - 3) * 0.01 }, [outDim])
        let layer = try Neutrino2EoRALinear(base: fv51, eoraA: eoraA, eoraB: eoraB, bias: bias)
        let x = MLXArray((0 ..< (4 * inDim)).map { Float((($0 * 11) % 21) - 10) * 0.02 }, [4, inDim])
        let ref = matmul(x, try fv51.dequantizedWeight(dtype: .float32).T) + matmul(matmul(x, eoraA.T), eoraB.T) + bias
        #expect(Self.maxAbsDiff(layer(x), ref) < 1e-4)

        let biasedDense = Linear(weight: MLXArray.ones([outDim, inDim]) * Float(0.05), bias: bias)
        let denseWrapped = try Neutrino2EoRALinear(base: biasedDense, eoraA: eoraA, eoraB: eoraB)
        let denseRef = biasedDense(x) + matmul(matmul(x, eoraA.T), eoraB.T)
        #expect(Self.maxAbsDiff(denseWrapped(x), denseRef) < 1e-4)
        #expect(throws: Neutrino2Sub2BitError.self) { _ = try Neutrino2EoRALinear(base: biasedDense, bias: bias) }
        #expect(throws: Neutrino2Sub2BitError.self) { _ = try Neutrino2EoRALinear(base: fv51, eoraA: eoraA, eoraB: nil) }
        #expect(throws: Neutrino2Sub2BitError.self) { _ = try Neutrino2EoRALinear(base: fv51, eoraA: MLXArray.zeros([rank, inDim - 1], dtype: .float32), eoraB: eoraB) }
        #expect(throws: Neutrino2Sub2BitError.self) { _ = try Neutrino2EoRALinear(base: fv51, eoraA: eoraA, eoraB: eoraB.T) }
    }
}

extension W46Neutrino2Sub2BitModulesTests {
    fileprivate static func makeCodebookMoEFixture(
        config: Neutrino2VQMoEConfig, bitsPerExpert: [Int], groupVecDim: Int
    ) throws -> MoEVQFixture {
        let numCodewords = 64
        let cbHost = (0 ..< (numCodewords * groupVecDim)).map { Float((($0 * 23) % 41) - 20) * 0.02 }
        let cb = MLXArray(cbHost, [numCodewords, groupVecDim])
        let (guOut, dnOut) = (2 * config.intermediateDim, config.hiddenDim)
        let (guProj, guDense) = try packCodebookMoEProjection(
            outDim: guOut, inDim: config.hiddenDim, bitsPerExpert: bitsPerExpert, cbHost: cbHost, groupVecDim: groupVecDim, seed: 3
        )
        let (dnProj, dnDense) = try packCodebookMoEProjection(
            outDim: dnOut, inDim: config.intermediateDim, bitsPerExpert: bitsPerExpert, cbHost: cbHost, groupVecDim: groupVecDim, seed: 11
        )
        let decoder = try Neutrino2VQMoEDecoder(config: config, codebook: .codebook(cb), gateUp: guProj, down: dnProj)
        return MoEVQFixture(decoder: decoder, gateUpDense: guDense, downDense: dnDense)
    }

    private static func packCodebookMoEProjection(
        outDim: Int, inDim: Int, bitsPerExpert: [Int], cbHost: [Float], groupVecDim: Int, seed: Int
    ) throws -> (Neutrino2VQProjectionWeights, [[Float]]) {
        let groups = inDim / groupVecDim
        var (blob, meta, scalesAll, denseAll) = ([UInt8](), [UInt32](), [Float](), [[Float]]())
        for (e, bits) in bitsPerExpert.enumerated() {
            let bpr = try Neutrino2VQBitPacking.bytesPerRow(inDim: inDim, groupVecDim: groupVecDim, codeBits: bits)
            let mask = (1 << bits) - 1
            let indices = (0 ..< (outDim * groups)).map { UInt16(($0 * 13 + e * 7 + seed) & mask) }
            let packed = try Neutrino2VQBitPacking.packCodeIndices(indices, rows: outDim, groupsPerRow: groups, codeBits: bits)
            let off = UInt64(blob.count)
            blob.append(contentsOf: packed)
            meta.append(contentsOf: [UInt32(truncatingIfNeeded: off), UInt32(truncatingIfNeeded: off >> 32), UInt32(bpr), UInt32(bits)])
            var dense = [Float](repeating: 0, count: outDim * inDim)
            for r in 0 ..< outDim {
                let sc = Float(0.05 + Float((r + e * 3 + seed) % 7) * 0.015)
                scalesAll.append(sc)
                for g in 0 ..< groups {
                    let cw = Int(indices[r * groups + g])
                    for lane in 0 ..< groupVecDim { dense[r * inDim + g * groupVecDim + lane] = cbHost[cw * groupVecDim + lane] * sc }
                }
            }
            denseAll.append(dense)
        }
        let proj = Neutrino2VQProjectionWeights(
            payload: MLXArray(blob, [blob.count]), meta: MLXArray(meta, [bitsPerExpert.count, 4]),
            scales: MLXArray(scalesAll, [bitsPerExpert.count, outDim])
        )
        return (proj, denseAll)
    }

    private static func packTrellisMoEProjection(
        outDim: Int, inDim: Int, stepBitsPerExpert: [Int], lutI8: [Int8], seed: Int
    ) throws -> (Neutrino2VQProjectionWeights, [[Float]]) {
        var (blob, meta, scalesAll, denseAll) = ([UInt8](), [UInt32](), [Float](), [[Float]]())
        for (e, stepBits) in stepBitsPerExpert.enumerated() {
            let spec = NeutrinoFV51LinearSpec(outFeatures: outDim, inFeatures: inDim, scheme: .trellis(stepBits: stepBits))
            let bpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: inDim, stepBits: stepBits)
            let seeds = (0 ..< outDim).map { UInt16(((e + 1) * 3571 + ($0 + 1) * 199 + seed) & 0xFFFF) }
            let mask = UInt8((1 << stepBits) - 1)
            let trans = (0 ..< (outDim * Swift.max(0, inDim / 4 - 1))).map { UInt8(($0 * 17 + e * 11 + seed) & Int(mask)) }
            let packed = try NeutrinoFV51Decoder.packTrellisBitstream(seeds: seeds, transitions: trans, spec: spec)
            let off = UInt64(blob.count)
            blob.append(contentsOf: packed)
            meta.append(contentsOf: [UInt32(truncatingIfNeeded: off), UInt32(truncatingIfNeeded: off >> 32), UInt32(bpr), UInt32(stepBits)])
            let scales = (0 ..< outDim).map { Float(0.0005 + Float(($0 + e + seed) % 5) * 0.0001) }
            scalesAll.append(contentsOf: scales)
            denseAll.append(try NeutrinoFV51Decoder.cpuDequantizeTrellis(packed: packed, scales: scales, lutI8: lutI8, spec: spec))
        }
        let proj = Neutrino2VQProjectionWeights(
            payload: MLXArray(blob, [blob.count]), meta: MLXArray(meta, [stepBitsPerExpert.count, 4]),
            scales: MLXArray(scalesAll, [stepBitsPerExpert.count, outDim])
        )
        return (proj, denseAll)
    }

    @Test(
        "#228 parity: Neutrino2VQMoEDecoder decodes ONLY active routed experts matching materialized full-expert reference across unsorted multi-token inputs",
        arguments: [(Neutrino2MoEActivation.swiGLU, Neutrino2GateUpLayout.concatenated), (.softcappedSwiGLU(gateCap: 20, upCap: 20), .interleaved)]
    )
    func vqMoEDecoderCodebookActiveOnlyParity(mode: (Neutrino2MoEActivation, Neutrino2GateUpLayout)) throws {
        let config = Neutrino2VQMoEConfig(hiddenDim: 32, intermediateDim: 16, numExperts: 12, activation: mode.0, gateUpLayout: mode.1)
        let bits = [4, 5, 6, 4, 5, 6, 6, 5, 4, 6, 5, 4]
        let fix = try Self.makeCodebookMoEFixture(config: config, bitsPerExpert: bits, groupVecDim: 4)
        let xHost = (0 ..< (6 * 32)).map { Float((($0 * 19) % 27) - 13) * 0.04 }
        let x = MLXArray(xHost, [2, 3, 32])
        let idxHost: [Int] = [9, 2, 2, 7, 11, 9, 7, 7, 2, 11, 9, 2]
        let indices = MLXArray(idxHost.map(Int32.init), [2, 3, 2])
        let wHost: [Float] = [0.65, 0.35, 0.4, 0.6, 0.7, 0.3, 0.5, 0.5, 0.25, 0.75, 0.8, 0.2]
        let weights = MLXArray(wHost, [2, 3, 2])

        let perExpert = try fix.decoder.forwardPerExpert(x, expertIndices: indices)
        #expect(fix.decoder.lastDecodedExperts == [2, 7, 9, 11])
        let refPerExpert = Self.cpuMoEReference(x: xHost, tokens: 6, fixture: fix, expertIDs: idxHost, topK: 2)
        #expect(perExpert.shape == [2, 3, 2, 32])
        #expect(Self.maxAbsDiff(perExpert, refPerExpert) < 1e-4)

        let combined = try fix.decoder(x, expertIndices: indices, routingWeights: weights)
        #expect(fix.decoder.lastDecodedExperts == [2, 7, 9, 11])
        var refCombined = [Float](repeating: 0, count: 6 * 32)
        for t in 0 ..< 6 {
            for k in 0 ..< 2 {
                let w = wHost[t * 2 + k]
                for h in 0 ..< 32 { refCombined[t * 32 + h] += refPerExpert[(t * 2 + k) * 32 + h] * w }
            }
        }
        #expect(combined.shape == [2, 3, 32])
        #expect(Self.maxAbsDiff(combined, refCombined) < 1e-4)

        let oob = try fix.decoder.forwardPerExpert(MLXArray(Array(xHost[0 ..< 32]), [1, 32]), expertIndices: MLXArray([Int32(-1), Int32(99)], [1, 2]))
        #expect(fix.decoder.lastDecodedExperts.isEmpty)
        #expect(Self.maxAbsDiff(oob, [Float](repeating: 0, count: 64)) < 1e-6)
    }

    @Test("#228 parity: Neutrino2VQMoEDecoder exp_lut_i8 trellis active-only decode matches CPU reference and rejects corrupt meta")
    func vqMoEDecoderTrellisLUTParityAndAdmission() throws {
        let config = Neutrino2VQMoEConfig(hiddenDim: 32, intermediateDim: 16, numExperts: 8, activation: .softcappedSwiGLU(gateCap: 15, upCap: 15), gateUpLayout: .interleaved)
        let lutHost = Self.makeSafeLUT(seed: 5)
        let lut = MLXArray(lutHost, [NeutrinoFV51Constants.trellisLUTEntries, 4])
        let steps = [4, 5, 6, 8, 6, 5, 4, 6]
        let (guProj, guDense) = try Self.packTrellisMoEProjection(outDim: 32, inDim: 32, stepBitsPerExpert: steps, lutI8: lutHost, seed: 1)
        let (dnProj, dnDense) = try Self.packTrellisMoEProjection(outDim: 32, inDim: 16, stepBitsPerExpert: steps, lutI8: lutHost, seed: 9)
        let decoder = try Neutrino2VQMoEDecoder(config: config, codebook: .trellisLUT(lut), gateUp: guProj, down: dnProj)

        let xHost = (0 ..< (3 * 32)).map { Float((($0 * 13) % 23) - 11) * 0.05 }
        let idxHost = [6, 1, 5, 6, 1, 5]
        let out = try decoder.forwardPerExpert(MLXArray(xHost, [3, 32]), expertIndices: MLXArray(idxHost.map(Int32.init), [3, 2]))
        #expect(decoder.lastDecodedExperts == [1, 5, 6])
        let fixture = MoEVQFixture(decoder: decoder, gateUpDense: guDense, downDense: dnDense)
        let ref = Self.cpuMoEReference(x: xHost, tokens: 3, fixture: fixture, expertIDs: idxHost, topK: 2)
        #expect(Self.maxAbsDiff(out, ref) < 1e-4)

        let badMeta = MLXArray([UInt32.max, UInt32.max, UInt32(8), UInt32(6)] + Array(repeating: UInt32(0), count: 28), [8, 4])
        let badGU = Neutrino2VQProjectionWeights(payload: guProj.payload, meta: badMeta, scales: guProj.scales)
        #expect(throws: Neutrino2Sub2BitError.self) {
            _ = try Neutrino2VQMoEDecoder(config: config, codebook: .trellisLUT(lut), gateUp: badGU, down: dnProj)
        }
    }
}

extension W46Neutrino2Sub2BitModulesTests {
    private static func makeVQVocabTier(
        rows: Int, hiddenDim: Int, codeBits: Int, groupVecDim: Int, seed: Int
    ) throws -> (spec: Neutrino2VocabTierSpec, dense: MLXArray) {
        let numCodewords = 1 << codeBits
        let cbHost = (0 ..< (numCodewords * groupVecDim)).map { Float((($0 * 29 + seed) % 51) - 25) * 0.015 }
        let cb = MLXArray(cbHost, [numCodewords, groupVecDim])
        let groups = hiddenDim / groupVecDim
        let bpr = try Neutrino2VQBitPacking.bytesPerRow(inDim: hiddenDim, groupVecDim: groupVecDim, codeBits: codeBits)
        let indices = (0 ..< (rows * groups)).map { UInt16(($0 * 11 + seed * 5) & (numCodewords - 1)) }
        let packed = try Neutrino2VQBitPacking.packCodeIndices(indices, rows: rows, groupsPerRow: groups, codeBits: codeBits)
        let scalesHost = (0 ..< rows).map { Float(0.06 + Float(($0 + seed) % 6) * 0.01) }
        var dense = [Float](repeating: 0, count: rows * hiddenDim)
        for r in 0 ..< rows {
            for g in 0 ..< groups {
                let cw = Int(indices[r * groups + g])
                for lane in 0 ..< groupVecDim { dense[r * hiddenDim + g * groupVecDim + lane] = cbHost[cw * groupVecDim + lane] * scalesHost[r] }
            }
        }
        let spec = Neutrino2VocabTierSpec.vqCodebook(
            packed: MLXArray(packed, [rows, bpr]), scales: MLXArray(scalesHost, [rows]), codebook: cb, codeBits: codeBits
        )
        return (spec, MLXArray(dense, [rows, hiddenDim]))
    }

    private static func makeTrellisVocabTier(
        rows: Int, hiddenDim: Int, stepBits: Int, seed: Int
    ) throws -> (spec: Neutrino2VocabTierSpec, dense: MLXArray) {
        let lutHost = makeSafeLUT(seed: seed)
        let specLin = NeutrinoFV51LinearSpec(outFeatures: rows, inFeatures: hiddenDim, scheme: .trellis(stepBits: stepBits))
        let bpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: hiddenDim, stepBits: stepBits)
        let seeds = (0 ..< rows).map { UInt16((($0 + 1) * 4051 + seed * 31) & 0xFFFF) }
        let mask = UInt8((1 << stepBits) - 1)
        let trans = (0 ..< (rows * (hiddenDim / 4 - 1))).map { UInt8(($0 * 19 + seed) & Int(mask)) }
        let packed = try NeutrinoFV51Decoder.packTrellisBitstream(seeds: seeds, transitions: trans, spec: specLin)
        let scales = (0 ..< rows).map { Float(0.0006 + Float(($0 + seed) % 5) * 0.0001) }
        let denseHost = try NeutrinoFV51Decoder.cpuDequantizeTrellis(packed: packed, scales: scales, lutI8: lutHost, spec: specLin)
        let spec = Neutrino2VocabTierSpec.trellisLUT(
            packed: MLXArray(packed, [rows, bpr]), scales: MLXArray(scales, [rows]),
            lutI8: MLXArray(lutHost, [NeutrinoFV51Constants.trellisLUTEntries, 4]), stepBits: stepBits
        )
        return (spec, MLXArray(denseHost, [rows, hiddenDim]))
    }

    @Test("#228 parity: Neutrino2FourTierHead embed_tokens & lm_head match dense Linear with inv_perm canonical ordering across all 4 tiers")
    func fourTierHeadEmbedLogitsAndInvPermParity() throws {
        let (hiddenDim, vocabSize) = (64, 24)
        let t0Raw = MLXArray((0 ..< (4 * hiddenDim)).map { Float((($0 * 7) % 21) - 10) * 0.02 }, [4, hiddenDim]).asType(.float16)
        let t1Raw = MLXArray((0 ..< (6 * hiddenDim)).map { Float((($0 * 11) % 23) - 11) * 0.02 }, [6, hiddenDim])
        let q1 = MLX.quantized(t1Raw, groupSize: 32, bits: 4, mode: .affine)
        let t1Dense = MLX.dequantized(q1.wq, scales: q1.scales, biases: q1.biases, groupSize: 32, bits: 4, mode: .affine, dtype: .float32)
        let (t2Spec, t2Dense) = try Self.makeVQVocabTier(rows: 6, hiddenDim: hiddenDim, codeBits: 8, groupVecDim: 4, seed: 3)
        let (t3Spec, t3Dense) = try Self.makeTrellisVocabTier(rows: 8, hiddenDim: hiddenDim, stepBits: 6, seed: 7)

        let perm = (0 ..< vocabSize).map { ($0 * 7 + 5) % vocabSize }
        var invPerm = [Int32](repeating: 0, count: vocabSize)
        for (p, canonical) in perm.enumerated() { invPerm[canonical] = Int32(p) }
        let invPermArr = MLXArray(invPerm, [vocabSize])
        let bias = MLXArray((0 ..< vocabSize).map { Float(($0 % 9) - 4) * 0.03 }, [vocabSize])

        let payloads = Neutrino2FourTierPayloads(
            t0: .dense(weight: t0Raw),
            t1: .affine(weight: q1.wq, scales: q1.scales, biases: q1.biases, groupSize: 32, bits: 4),
            t2: t2Spec,
            t3: t3Spec
        )
        let head = try Neutrino2FourTierHead(hiddenDim: hiddenDim, tiers: payloads, invPerm: invPermArr, bias: bias)
        #expect(head.vocabSize == vocabSize && head.tierRowCounts == [4, 6, 6, 8])

        let permWeight = concatenated([t0Raw.asType(.float32), t1Dense, t2Dense, t3Dense], axis: 0)
        let canonicalWeight = permWeight.take(invPermArr, axis: 0)
        #expect(Self.maxAbsDiff(head.dequantizedWeight(), canonicalWeight) < 1e-4)

        let denseLinear = Linear(weight: canonicalWeight, bias: bias)
        let x = MLXArray((0 ..< (2 * 3 * hiddenDim)).map { Float((($0 * 13) % 29) - 14) * 0.03 }, [2, 3, hiddenDim])
        let refLogits = denseLinear(x)
        let headLogits = try head.projectLogits(x, chunkRows: 3)
        let asLinearLogits = try head.asLinear(x)
        let callLogits = try head(x)
        #expect(headLogits.shape == [2, 3, vocabSize])
        #expect(Self.maxAbsDiff(headLogits, refLogits) < 1e-4)
        #expect(Self.maxAbsDiff(asLinearLogits, refLogits) < 1e-4)
        #expect(Self.maxAbsDiff(callLogits, refLogits) < 1e-4)
        let predHead = argMax(headLogits, axis: -1).asType(.int32)
        let predRef = argMax(refLogits, axis: -1).asType(.int32)
        eval(predHead, predRef)
        #expect(predHead.asArray(Int32.self) == predRef.asArray(Int32.self))

        let tokenIDs = MLXArray([Int32(0), 5, 11, 17, 23, 2, 14, 8], [2, 4])
        let emb = try head.embed(tokenIDs)
        let embCall = try head(tokenIDs)
        let refEmb = canonicalWeight.take(tokenIDs.reshaped([-1]), axis: 0).reshaped([2, 4, hiddenDim])
        #expect(emb.shape == [2, 4, hiddenDim])
        #expect(Self.maxAbsDiff(emb, refEmb) < 1e-4)
        #expect(Self.maxAbsDiff(embCall, refEmb) < 1e-4)
    }

    @Test("#228 parity: Neutrino2FourTierHead supports 8-bit/2-bit affine + 1.5-bit codebook tiers, OOB embed zeroing, and rejects corrupt inv_perm")
    func fourTierHeadAlternateTiersOOBAndPermutationValidation() throws {
        let (hiddenDim, vocabSize) = (64, 16)
        let t0Raw = MLXArray((0 ..< (4 * hiddenDim)).map { Float((($0 * 5) % 19) - 9) * 0.02 }, [4, hiddenDim])
        let t2Raw = MLXArray((0 ..< (6 * hiddenDim)).map { Float((($0 * 13) % 17) - 8) * 0.02 }, [6, hiddenDim])
        let (t3Spec, t3Dense) = try Self.makeVQVocabTier(rows: 6, hiddenDim: hiddenDim, codeBits: 6, groupVecDim: 4, seed: 13)
        let revPerm = MLXArray((0 ..< vocabSize).map { Int32(vocabSize - 1 - $0) }, [vocabSize])
        let payloads = Neutrino2FourTierPayloads(
            t0: .quantizeAffine(t0Raw, groupSize: 32, bits: 8),
            t1: nil,
            t2: .quantizeAffine(t2Raw, groupSize: 32, bits: 2),
            t3: t3Spec
        )
        let head = try Neutrino2FourTierHead(hiddenDim: hiddenDim, tiers: payloads, invPerm: revPerm, outputDType: .float32)
        #expect(head.tierRowCounts == [4, 0, 6, 6])
        let canonicalW = head.dequantizedWeight()
        #expect(Self.maxAbsDiff(canonicalW[0 ..< 6], t3Dense.take(MLXArray([Int32(5), 4, 3, 2, 1, 0]), axis: 0)) < 1e-4)

        let x = MLXArray((0 ..< (2 * hiddenDim)).map { Float((($0 * 17) % 23) - 11) * 0.02 }, [2, hiddenDim])
        let altLogits = try head.projectLogits(x)
        #expect(Self.maxAbsDiff(altLogits, Linear(weight: canonicalW, bias: nil)(x)) < 1e-4)

        let oobEmb = try head.embed(MLXArray([Int32(-1), Int32(0), Int32(999)], [3]))
        #expect(Self.maxAbsDiff(oobEmb[0], MLXArray.zeros([hiddenDim], dtype: .float32)) < 1e-6)
        #expect(Self.maxAbsDiff(oobEmb[1], canonicalW[0]) < 1e-4)
        #expect(Self.maxAbsDiff(oobEmb[2], MLXArray.zeros([hiddenDim], dtype: .float32)) < 1e-6)

        let dupPerm = MLXArray([Int32(0), 0] + (2 ..< vocabSize).map(Int32.init), [vocabSize])
        #expect(throws: Neutrino2Sub2BitError.self) {
            _ = try Neutrino2FourTierHead(hiddenDim: hiddenDim, tiers: payloads, invPerm: dupPerm)
        }
        let oobPerm = MLXArray([Int32(-1)] + (1 ..< vocabSize).map(Int32.init), [vocabSize])
        #expect(throws: Neutrino2Sub2BitError.self) {
            _ = try Neutrino2FourTierHead(hiddenDim: hiddenDim, tiers: payloads, invPerm: oobPerm)
        }
        #expect(throws: Neutrino2Sub2BitError.self) {
            _ = try Neutrino2FourTierHead(hiddenDim: hiddenDim, tiers: Neutrino2FourTierPayloads(), invPerm: revPerm)
        }
    }
}
