import Foundation
import MLX

extension UzuStagedMoEKernel {
    public static func referencePrepareRouterWeights(_ source: MLXArray) -> MLXArray {
        let experts = source.dim(0)
        let modelDim = source.dim(1)
        let rowPackets = modelDim / 8
        let flat = contiguous(source.reshaped(experts * rowPackets, 8))
        eval(flat)
        var order = [Int](repeating: 0, count: experts * rowPackets)
        for p in 0 ..< (experts * rowPackets) {
            let row = p / rowPackets
            let col = p % rowPackets
            let stripeStart = (col / 32) * 32
            let stripeWidth = min(32, rowPackets - stripeStart)
            let dst = stripeStart * experts + row * stripeWidth + (col - stripeStart)
            order[dst] = p
        }
        let idx = MLXArray(order.map { Int32($0) })
        return flat[idx].reshaped(source.shape)
    }

    public static func referencePrepareExpertWeights(_ source: MLXArray, packInt8: Bool = false) -> MLXArray {
        let experts = source.dim(0)
        let outputDim = source.dim(1)
        let stride = source.dim(2)
        let inputDim = stride * 8
        let clean = contiguous(source.asType(.uint32))
        eval(clean)
        let src = clean.asArray(UInt32.self)
        var dst = [UInt32](repeating: 0, count: src.count)
        let groups = (inputDim + 63) / 64
        let tiles = outputDim / 16
        for expert in 0 ..< experts {
            let eBase = expert * outputDim * stride
            for tile in 0 ..< tiles {
                let sTile = eBase + tile * 16 * stride
                for group in 0 ..< groups {
                    let k = group * 8
                    let slices = min(2, (stride - k) / 4)
                    let pTile = eBase + k * outputDim + tile * 16 * (slices * 4)
                    for lane in 0 ..< 32 {
                        let row = ((lane & 16) >> 2) + ((lane >> 1) & 3)
                        let col = ((lane & 8) >> 2) + (lane & 1)
                        for slice in 0 ..< slices {
                            let idx = row * stride + k + slice * 4 + col
                            let outIdx = pTile + (lane * slices + slice) * 2
                            dst[outIdx] = packNibbles(src[sTile + idx], packInt8: packInt8)
                            dst[outIdx + 1] = packNibbles(src[sTile + idx + 8 * stride], packInt8: packInt8)
                        }
                    }
                }
            }
        }
        return MLXArray(dst, source.shape)
    }

    private static func packNibbles(_ word: UInt32, packInt8: Bool) -> UInt32 {
        var out: UInt32 = 0
        if packInt8 {
            for i in 0 ..< 4 {
                let lo = (word >> (4 * i)) & 15
                let hi = (word >> (16 + 4 * i)) & 15
                out |= (lo | (hi << 4)) << (8 * i)
            }
        } else {
            for i in 0 ..< 4 {
                out |= ((word >> (8 * i)) & 15) << (4 * i)
                out |= ((word >> (8 * i + 4)) & 15) << (16 + 4 * i)
            }
        }
        return out
    }
}

extension UzuStagedMoEKernel {
    public static func referenceBucketTokens(
        logits: MLXArray,
        expertBias: MLXArray? = nil,
        config: UzuMoeRouterConfig
    ) -> UzuMoeBucketPlan {
        let numExperts = logits.dim(-1)
        let batch = logits.size / numExperts
        let topK = min(max(1, config.topK), numExperts)
        let (idsArr, scoresArr) = referenceRoute(
            logits: logits, expertBias: expertBias, config: config, batch: batch, numExperts: numExperts, topK: topK
        )
        eval(idsArr)
        let idHost = idsArr.asArray(Int32.self)
        var buckets = [[UInt32]](repeating: [], count: numExperts)
        for p in 0 ..< (batch * topK) {
            let e = Int(idHost[p])
            if e >= 0 && e < numExperts {
                let tok = UInt32(p / topK)
                let sl = UInt32(p % topK)
                buckets[e].append((tok << 8) | sl)
            }
        }
        let counts = buckets.map { UInt32($0.count) }
        var offsets = [UInt32](repeating: 0, count: numExperts + 1)
        var flatPairs: [UInt32] = []
        var chunkTriples: [UInt32] = []
        for e in 0 ..< numExperts {
            offsets[e] = UInt32(flatPairs.count)
            let pairStart = UInt32(flatPairs.count)
            flatPairs.append(contentsOf: buckets[e])
            let c = buckets[e].count
            for ci in stride(from: 0, to: c, by: config.chunkSize) {
                chunkTriples.append(contentsOf: [
                    UInt32(e), pairStart + UInt32(ci), UInt32(min(config.chunkSize, c - ci)),
                ])
            }
        }
        offsets[numExperts] = UInt32(flatPairs.count)
        let activeChunks = chunkTriples.count / 3
        let maxChunks = batch * topK + numExperts
        if activeChunks < maxChunks {
            chunkTriples.append(contentsOf: [UInt32](repeating: 0, count: (maxChunks - activeChunks) * 3))
        }
        let lead = Array(logits.shape.dropLast())
        return UzuMoeBucketPlan(
            expertIds: idsArr.reshaped(lead + [topK]),
            expertScores: scoresArr.reshaped(lead + [topK]),
            expertCounts: MLXArray(counts),
            expertOffsets: MLXArray(offsets),
            bucketedPairs: MLXArray(flatPairs),
            chunkTable: UzuMoeChunkTable(
                chunks: MLXArray(chunkTriples, [maxChunks, 3]),
                chunkCount: MLXArray([UInt32(activeChunks), 0, 0, 0, 0, 0, 0, 0]),
                maxChunks: maxChunks,
                chunkSize: config.chunkSize
            )
        )
    }

    private static func referenceRoute(
        logits: MLXArray,
        expertBias: MLXArray?,
        config: UzuMoeRouterConfig,
        batch: Int,
        numExperts: Int,
        topK: Int
    ) -> (MLXArray, MLXArray) {
        let z = logits.asType(.float32).reshaped(batch, numExperts)
        let clean = MLX.where(isNaN(z), MLXArray(-Float.infinity), z)
        if config.routingMode == .softmax {
            let indices = stopGradient(argSort(-clean, axis: -1)[0..., ..<topK]).asType(.int32)
            let probs = config.normTopkProb
                ? softmax(takeAlong(clean, indices, axis: -1), axis: -1, precise: true)
                : takeAlong(softmax(clean, axis: -1, precise: true), indices, axis: -1)
            return (indices, probs * config.weightScale)
        }
        let sig = MLX.where(clean .== -Float.infinity, MLXArray(Float(0)), sigmoid(clean))
        let bias = expertBias?.asType(.float32).reshaped(1, numExperts)
        let useGatingBias = config.routingMode == .sigmoidBiasGating || config.routingMode == .sigmoidBiasBoth
        let useWeightBias = config.routingMode == .sigmoidBiasWeights || config.routingMode == .sigmoidBiasBoth
        let keys = (useGatingBias && bias != nil) ? (sig + bias!) : sig
        let indices = stopGradient(argSort(-keys, axis: -1)[0..., ..<topK]).asType(.int32)
        let weightSource = (useWeightBias && bias != nil) ? (sig + bias!) : sig
        var selected = takeAlong(weightSource, indices, axis: -1)
        if config.normTopkProb {
            selected = selected / (sum(selected, axis: -1, keepDims: true) + Float(1e-6))
        }
        return (indices, selected * config.weightScale)
    }

    public static func referenceForwardDense(
        _ x: MLXArray,
        plan: UzuMoeBucketPlan,
        weights: UzuMoeDenseWeights
    ) -> MLXArray {
        let modelDim = x.dim(-1)
        let batch = x.size / modelDim
        let topK = plan.expertIds.dim(-1)
        let x2d = x.asType(.float32).reshaped(batch, 1, 1, modelDim)
        let ids = plan.expertIds.reshaped(batch, topK)
        let gW = weights.gateWeight.asType(.float32)[ids.reshaped(-1)].reshaped(batch, topK, -1, modelDim)
        let uW = weights.upWeight.asType(.float32)[ids.reshaped(-1)].reshaped(batch, topK, -1, modelDim)
        let dW = weights.downWeight.asType(.float32)[ids.reshaped(-1)].reshaped(batch, topK, modelDim, -1)
        let g = MLX.matmul(x2d, gW.swappedAxes(-1, -2)).squeezed(axis: -2)
        let u = MLX.matmul(x2d, uW.swappedAxes(-1, -2)).squeezed(axis: -2)
        let h = ((g * sigmoid(g)) * u).expandedDimensions(axis: -2)
        let d = MLX.matmul(h, dW.swappedAxes(-1, -2)).squeezed(axis: -2)
        let scores = plan.expertScores.asType(.float32).reshaped(batch, topK, 1)
        let routed = sum(d * scores, axis: 1).asType(x.dtype).reshaped(x.shape)
        return applySharedExpert(x: x, routedOut: routed, shared: weights.shared)
    }
}
