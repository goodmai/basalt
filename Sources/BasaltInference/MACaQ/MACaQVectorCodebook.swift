import BasaltCore
import Foundation
import MLX

extension VectorCodebookMetal {
    public static func fitCodebook(
        _ weight: MLXArray,
        groupSize: Int = 64,
        codebookSize: Int = defaultCodebookSize,
        maxSamples: Int = 262_144,
        seed: UInt64 = 0
    ) -> MLXArray {
        let clampedK = min(max(1, codebookSize), maxCodebookSize)
        guard groupSize > 0, weight.size > 0, weight.size.isMultiple(of: groupSize) else {
            return MLXArray.zeros([1, vectorDim], dtype: .bfloat16)
        }
        let rawGroups = weight.asType(.float32).reshaped(-1, groupSize)
        let groups = which(isFinite(rawGroups), rawGroups, MLXArray(Float(0)))
        let rms = sqrt(mean(groups * groups, axis: -1, keepDims: true))
        let safeScale = maximum(rms, MLXArray(Float(1e-6)))
        let vecs = (groups / safeScale).reshaped(-1, vectorDim)
        let total = vecs.dim(0)
        guard total > 0 else {
            return MLXArray.zeros([1, vectorDim], dtype: .bfloat16)
        }
        let targetK = min(clampedK, total)
        if total <= targetK {
            let clean = which(isFinite(vecs), vecs, MLXArray(Float(0)))
            eval(clean)
            return clean.asType(.bfloat16)
        }
        let sampleCap = max(targetK, maxSamples)
        let samples: MLXArray
        if total > sampleCap {
            var rng = SplitMix64(seed: seed)
            let picks = EMeansCore.sampleUniqueIndices(count: total, k: sampleCap, rng: &rng)
            samples = vecs.take(MLXArray(picks), axis: 0)
        } else {
            samples = vecs
        }
        eval(samples)
        var config = EMeansConfig(
            clusters: targetK,
            epochs: targetK >= 16_384 ? 2.0 : 2.5,
            finalizer: .lastEpochMean,
            seed: seed
        )
        if samples.dim(0) < targetK * 2 {
            config.revivalInterval = 0
        }
        guard let result = try? EMeans.fit(samples, config: config) else {
            return fallbackSampledCodebook(vecs, count: targetK, seed: seed)
        }
        let centroids = result.centroids.asType(.float32)
        eval(centroids)
        return which(isFinite(centroids), centroids, MLXArray(Float(0))).asType(.bfloat16)
    }

    public static func pvPolish(
        _ weight: MLXArray,
        initial: VectorCodebookWeights,
        steps: Int = 2
    ) -> VectorCodebookWeights {
        guard steps > 0, weight.ndim == 2, weight.size > 0,
              initial.codebook.ndim == 2, initial.codebook.dim(0) > 0 else { return initial }
        let wF32 = weight.asType(.float32)
        var best = initial
        var bestMSE = reconstructionMSE(best, target: wF32)
        guard bestMSE.isFinite else { return initial }
        for _ in 0 ..< steps {
            let candidate = pvPolishStep(weight: wF32, current: best)
            let candMSE = reconstructionMSE(candidate, target: wF32)
            if candMSE.isFinite, candMSE <= bestMSE * 1.00001 + 1e-10 {
                best = candidate
                bestMSE = candMSE
            } else {
                break
            }
        }
        return best
    }

    package static func quantizeWithPVPolish(
        frame: (weight: MLXArray, hessian: MLXArray),
        groupSize: Int,
        codebookSize: Int,
        pvPolishSteps: Int = 2,
        seed: UInt64 = 0
    ) -> (packed: MACaQPackedWeights, res: MACaQFlipResult) {
        let cb = fitCodebook(frame.weight, groupSize: groupSize, codebookSize: codebookSize, seed: seed)
        let initQ = quantized(frame.weight, codebook: cb, groupSize: groupSize)
        let lossBefore = MACaQMath.hessianLoss(
            values: dequantized(initQ, dtype: .float32), target: frame.weight, hessian: frame.hessian)
        var finalQ = initQ
        var lossAfter = lossBefore
        var flips = 0
        if pvPolishSteps > 0 {
            let polished = hessianRefineV1(
                weight: frame.weight, hessian: frame.hessian, initial: initQ,
                steps: pvPolishSteps, allowCodebookRefit: true)
            let candLoss = MACaQMath.hessianLoss(
                values: dequantized(polished, dtype: .float32), target: frame.weight, hessian: frame.hessian)
            if candLoss.isFinite, candLoss <= lossBefore * 1.00001 + 1e-10 {
                let changed = (unpackCodes(polished.codes) .!= unpackCodes(initQ.codes)).asType(.int32).sum()
                eval(changed)
                flips = Int(changed.item(Int32.self))
                finalQ = polished
                lossAfter = candLoss
            }
        }
        let packed = MACaQPackedWeights(
            weight: finalQ.codes, scales: finalQ.scales, biases: nil, levels: nil, codebook: finalQ.codebook)
        let res = MACaQFlipResult(flips: flips, sweeps: pvPolishSteps, lossBefore: lossBefore, lossAfter: lossAfter)
        return (packed, res)
    }
}

extension VectorCodebookMetal {
    package static func quantizeSwitchExperts(
        frames: [(weight: MLXArray, hessian: MLXArray)],
        groupSize: Int,
        codebookSize: Int,
        pvPolishSteps: Int = 2,
        seed: UInt64 = 0
    ) -> (codes: MLXArray, scales: MLXArray, codebook: MLXArray, flips: Int, lossBefore: Float, lossAfter: Float) {
        let stackedW = stacked(frames.map(\.weight), axis: 0)
        let sharedCB = fitCodebook(stackedW, groupSize: groupSize, codebookSize: codebookSize, seed: seed)
        var wList: [MLXArray] = []
        var sList: [MLXArray] = []
        var (flipsSum, beforeSum, afterSum) = (0, Float(0), Float(0))
        for frame in frames {
            let initQ = quantized(frame.weight, codebook: sharedCB, groupSize: groupSize)
            let loss0 = MACaQMath.hessianLoss(
                values: dequantized(initQ, dtype: .float32), target: frame.weight, hessian: frame.hessian)
            var chosen = initQ
            var loss1 = loss0
            if pvPolishSteps > 0 {
                let cand = hessianRefineV1(
                    weight: frame.weight, hessian: frame.hessian, initial: initQ,
                    steps: pvPolishSteps, allowCodebookRefit: false)
                let candLoss = MACaQMath.hessianLoss(
                    values: dequantized(cand, dtype: .float32), target: frame.weight, hessian: frame.hessian)
                if candLoss.isFinite, candLoss <= loss0 * 1.00001 + 1e-10 {
                    let changed = (unpackCodes(cand.codes) .!= unpackCodes(initQ.codes)).asType(.int32).sum()
                    eval(changed)
                    flipsSum += Int(changed.item(Int32.self))
                    chosen = cand
                    loss1 = candLoss
                }
            }
            wList.append(chosen.codes)
            sList.append(chosen.scales)
            beforeSum += loss0
            afterSum += loss1
        }
        return (stacked(wList, axis: 0), stacked(sList, axis: 0), sharedCB, flipsSum, beforeSum, afterSum)
    }

    static func buildSwitchLayer(
        item: MACaQRefiner.SwitchEntry,
        frames: [(weight: MLXArray, hessian: MLXArray)],
        preList: [MLXArray],
        bias: MLXArray?,
        vqSpec: (codebookSize: Int, groupSize: Int, hadamardBlock: Int),
        pvPolishSteps: Int
    ) -> (layer: MACaQSwitchLinear, spec: MACaQLayerSpec, flips: Int, ratio: Float) {
        let enc = quantizeSwitchExperts(
            frames: frames, groupSize: vqSpec.groupSize, codebookSize: vqSpec.codebookSize, pvPolishSteps: pvPolishSteps)
        var spec = MACaQLayerSpec(bits: 4, groupSize: vqSpec.groupSize, mode: .affine, hadamardBlock: vqSpec.hadamardBlock)
        spec.perExpertPreScale = true
        spec.scaleDType = "\(enc.scales.dtype)"
        spec.hasBias = bias != nil
        spec.codebookSize = enc.codebook.dim(0)
        let packed = MACaQPackedWeights(weight: enc.codes, scales: enc.scales, codebook: enc.codebook)
        let layer = MACaQSwitchLinear(
            geometry: .init(experts: item.numExperts, outputs: item.outFeatures, inputs: item.inFeatures),
            packed: packed, bias: bias, preScale: stacked(preList, axis: 0), spec: spec)
        eval(layer)
        let ratio = enc.lossBefore > 0 ? (enc.lossAfter / enc.lossBefore) : 1.0
        return (layer, spec, enc.flips, ratio)
    }
}

package struct MACaQV2SwitchSpec: Sendable, Equatable {
    package var layout: MACaQVQLayout
    package var groupSize: Int
    package var hadamardBlock: Int

    package init(layout: MACaQVQLayout, groupSize: Int, hadamardBlock: Int) {
        self.layout = layout
        self.groupSize = groupSize
        self.hadamardBlock = hadamardBlock
    }
}

package typealias MACaQHessianFrame = (weight: MLXArray, hessian: MLXArray)

extension VectorCodebookMetal {
    package static func applyV2SpecMetadata(
        _ spec: inout MACaQLayerSpec,
        layout: MACaQVQLayout,
        codebook: MLXArray
    ) {
        spec.bits = layout.indexBitWidth
        spec.vqLayout = layout
        spec.vectorDim = layout.vectorDim
        spec.numCodebooks = layout.numCodebooks
        spec.vqSignBits = layout.isSigned ? layout.signBits : nil
        spec.codebookSize = codebook.ndim >= 2 ? codebook.dim(codebook.ndim - 2) : codebook.dim(0)
    }

    package static func quantizeV2WithHessianRefine(
        frame: MACaQHessianFrame,
        groupSize: Int,
        layout: MACaQVQLayout,
        pvPolishSteps: Int = 2,
        seed: UInt64 = 0
    ) throws(BasaltError) -> (packed: MACaQPackedWeights, res: MACaQFlipResult) {
        let cb = MACaQVQHessianRefiner.fitCodebook(
            frame.weight, hessian: frame.hessian, groupSize: groupSize, layout: layout, seed: seed)
        let initQ = try MACaQVQHessianRefiner.quantizeInitial(
            weight: frame.weight, codebook: cb, groupSize: groupSize, layout: layout)
        let refined = try refineV2SingleFrame(
            weight: frame.weight, hessian: frame.hessian, initial: initQ,
            steps: pvPolishSteps, allowCodebookRefit: true)
        let packed = MACaQPackedWeights(
            weight: refined.weights.codes, scales: refined.weights.scales,
            biases: nil, levels: nil, codebook: refined.weights.codebook)
        let res = MACaQFlipResult(
            flips: refined.flips, sweeps: pvPolishSteps,
            lossBefore: refined.lossBefore, lossAfter: refined.lossAfter)
        return (packed, res)
    }

    package static func quantizeSwitchExpertsV2(
        frames: [MACaQHessianFrame],
        groupSize: Int,
        layout: MACaQVQLayout,
        pvPolishSteps: Int = 2,
        seed: UInt64 = 0
    ) throws(BasaltError) -> (codes: MLXArray, scales: MLXArray, codebook: MLXArray, flips: Int, lossBefore: Float, lossAfter: Float) {
        guard let first = frames.first else {
            throw .modelConfigurationInvalid(path: layout.rawValue, reason: "empty expert frames for switch V2 VQ")
        }
        let stackedW = stacked(frames.map(\.weight), axis: 0)
        let sameH = frames.allSatisfy { $0.hessian.shape == first.hessian.shape && $0.hessian.dim(-1) == first.weight.dim(-1) }
        let meanH: MLXArray? = sameH ? stacked(frames.map { $0.hessian.asType(.float32) }, axis: 0).mean(axis: 0) : nil
        let sharedCB = MACaQVQHessianRefiner.fitCodebook(
            stackedW, hessian: meanH, groupSize: groupSize, layout: layout, seed: seed)
        var (wList, sList) = ([MLXArray](), [MLXArray]())
        var (flipsSum, beforeSum, afterSum) = (0, Float(0), Float(0))
        for frame in frames {
            let initQ = try MACaQVQHessianRefiner.quantizeInitial(
                weight: frame.weight, codebook: sharedCB, groupSize: groupSize, layout: layout)
            let refined = try refineV2SingleFrame(
                weight: frame.weight, hessian: frame.hessian, initial: initQ,
                steps: pvPolishSteps, allowCodebookRefit: false)
            wList.append(refined.weights.codes)
            sList.append(refined.weights.scales)
            flipsSum += refined.flips
            beforeSum += refined.lossBefore
            afterSum += refined.lossAfter
        }
        return (stacked(wList, axis: 0), stacked(sList, axis: 0), sharedCB, flipsSum, beforeSum, afterSum)
    }

    static func buildSwitchLayerV2(
        item: MACaQRefiner.SwitchEntry,
        frames: [MACaQHessianFrame],
        preList: [MLXArray],
        bias: MLXArray?,
        vqSpec: MACaQV2SwitchSpec,
        pvPolishSteps: Int
    ) throws(BasaltError) -> (layer: MACaQSwitchLinear, spec: MACaQLayerSpec, flips: Int, ratio: Float) {
        let enc = try quantizeSwitchExpertsV2(
            frames: frames, groupSize: vqSpec.groupSize, layout: vqSpec.layout, pvPolishSteps: pvPolishSteps)
        var spec = MACaQLayerSpec(bits: 4, groupSize: vqSpec.groupSize, mode: .affine, hadamardBlock: vqSpec.hadamardBlock)
        spec.perExpertPreScale = true
        spec.scaleDType = "\(enc.scales.dtype)"
        spec.hasBias = bias != nil
        applyV2SpecMetadata(&spec, layout: vqSpec.layout, codebook: enc.codebook)
        let packed = MACaQPackedWeights(weight: enc.codes, scales: enc.scales, codebook: enc.codebook)
        let layer = MACaQSwitchLinear(
            geometry: .init(experts: item.numExperts, outputs: item.outFeatures, inputs: item.inFeatures),
            packed: packed, bias: bias, preScale: stacked(preList, axis: 0), spec: spec)
        eval(layer)
        let ratio = enc.lossBefore > 0 ? (enc.lossAfter / enc.lossBefore) : 1.0
        return (layer, spec, enc.flips, ratio)
    }

    static func buildSwitchLayerV2(
        item: MACaQRefiner.SwitchEntry,
        denseAll: MLXArray,
        bias: MLXArray?,
        vqSpec: MACaQV2SwitchSpec,
        config: MACaQConfig,
        expertHessian: (Int) -> MLXArray?
    ) throws(BasaltError) -> (layer: MACaQSwitchLinear, spec: MACaQLayerSpec, flips: Int, ratio: Float) {
        let saveDType: DType = denseAll.dtype == .float16 ? .float16 : .bfloat16
        var frames: [MACaQHessianFrame] = []
        var preList: [MLXArray] = []
        for e in 0 ..< item.numExperts {
            let hExp = expertHessian(e) ?? eye(item.inFeatures, dtype: .float32)
            let wExp = denseAll[e]
            let pre = MACaQMath.balancePreScale(
                weight: wExp, meanSquareActivation: diagonal(hExp), alpha: config.alpha).asType(saveDType)
            eval(pre)
            preList.append(pre)
            frames.append(MACaQMath.transformFrame(
                weight: wExp, hessian: hExp, preScale: pre, blockSize: vqSpec.hadamardBlock, ridge: config.ridge))
        }
        return try buildSwitchLayerV2(
            item: item, frames: frames, preList: preList, bias: bias,
            vqSpec: vqSpec, pvPolishSteps: config.pvPolishSteps)
    }
}

private extension VectorCodebookMetal {
    static func hessianRefineV1(
        weight: MLXArray,
        hessian: MLXArray,
        initial: VectorCodebookWeights,
        steps: Int,
        allowCodebookRefit: Bool
    ) -> VectorCodebookWeights {
        guard weight.ndim == 2, weight.dim(1).isMultiple(of: initial.groupSize) else {
            return allowCodebookRefit
                ? pvPolish(weight, initial: initial, steps: steps)
                : polishFixedCodebook(weight: weight.asType(.float32), current: initial, steps: steps)
        }
        let initV2 = VectorCodebookV2Weights(
            codes: initial.codes, scales: initial.scales, codebook: initial.codebook,
            groupSize: initial.groupSize, columns: weight.dim(1), layout: .singleU16)
        if let refined = try? refineV2SingleFrame(
            weight: weight, hessian: hessian, initial: initV2,
            steps: steps, allowCodebookRefit: allowCodebookRefit
        ) {
            return VectorCodebookWeights(
                codes: refined.weights.codes, scales: refined.weights.scales,
                codebook: refined.weights.codebook, groupSize: initial.groupSize)
        }
        return allowCodebookRefit
            ? pvPolish(weight, initial: initial, steps: steps)
            : polishFixedCodebook(weight: weight.asType(.float32), current: initial, steps: steps)
    }

    static func refineV2SingleFrame(
        weight: MLXArray,
        hessian: MLXArray,
        initial: VectorCodebookV2Weights,
        steps: Int,
        allowCodebookRefit: Bool
    ) throws(BasaltError) -> (weights: VectorCodebookV2Weights, flips: Int, lossBefore: Float, lossAfter: Float) {
        let wF32 = weight.asType(.float32)
        let loss0 = MACaQVQHessianRefiner.hessianLoss(
            values: try MACaQVQHessianRefiner.dequantizeV2(initial, dtype: .float32), target: wF32, hessian: hessian)
        guard steps > 0, loss0.isFinite else { return (initial, 0, loss0, loss0) }
        var best = initial
        var bestLoss = loss0
        let emCand = try MACaQVQHessianRefiner.hessianWeightedEM(
            weight: wF32, hessian: hessian, initial: best, steps: steps, allowCodebookRefit: allowCodebookRefit)
        let emLoss = MACaQVQHessianRefiner.hessianLoss(
            values: try MACaQVQHessianRefiner.dequantizeV2(emCand, dtype: .float32), target: wF32, hessian: hessian)
        if emLoss.isFinite, emLoss <= bestLoss * 1.00001 + 1e-10 {
            best = emCand
            bestLoss = emLoss
        }
        let ldlqCand = try MACaQVQHessianRefiner.quantizeBlockLDLQ(
            weight: wF32, hessian: hessian, codebook: best.codebook, groupSize: best.groupSize, layout: best.layout)
        let ldlqLoss = MACaQVQHessianRefiner.hessianLoss(
            values: try MACaQVQHessianRefiner.dequantizeV2(ldlqCand, dtype: .float32), target: wF32, hessian: hessian)
        if ldlqLoss.isFinite, ldlqLoss < bestLoss {
            best = ldlqCand
            bestLoss = ldlqLoss
        }
        let flipOut = try MACaQVQHessianRefiner.flipRefine(
            weight: wF32, hessian: hessian, initial: best, topK: 8, maxSweeps: min(steps, 4))
        if flipOut.res.lossAfter.isFinite, flipOut.res.lossAfter <= bestLoss * 1.00001 + 1e-10 {
            best = flipOut.weights
            bestLoss = flipOut.res.lossAfter
        }
        let changed = try MACaQVQHessianRefiner.countCodeChanges(old: initial, new: best)
        return (best, max(changed, flipOut.res.flips), loss0, bestLoss)
    }
}

private extension VectorCodebookMetal {
    static func pvPolishStep(weight: MLXArray, current: VectorCodebookWeights) -> VectorCodebookWeights {
        let groupSize = current.groupSize
        let vecsPerGroup = groupSize / vectorDim
        let maxCode = Int32(max(0, current.codebook.dim(0) - 1))
        let codes16 = minimum(unpackCodes(current.codes).asType(.int32), maxCode)
        let refitCB = refitCodebook(
            weight: weight, codes16: codes16, scales: current.scales,
            oldCodebook: current.codebook, vecsPerGroup: vecsPerGroup)
        let newScales = refitGroupScales(
            weight: weight, codes16: codes16, codebook: refitCB,
            oldScales: current.scales, groupSize: groupSize)
        let wGroups = weight.reshaped(-1, groupSize)
        let scaleF = newScales.asType(.float32).reshaped(-1, 1)
        let safeScale = which(abs(scaleF) .> Float(1e-12), scaleF, Float(1))
        let normVecs = (wGroups / safeScale).reshaped(-1, vectorDim)
        let reassigned = assignNearestVectors(normVecs, codebook: refitCB)
        let packed = packCodes(reassigned.reshaped(codes16.shape))
        eval(packed, newScales, refitCB)
        return VectorCodebookWeights(codes: packed, scales: newScales, codebook: refitCB, groupSize: groupSize)
    }

    static func polishFixedCodebook(
        weight: MLXArray,
        current: VectorCodebookWeights,
        steps: Int
    ) -> VectorCodebookWeights {
        var best = current
        var bestMSE = reconstructionMSE(best, target: weight)
        guard bestMSE.isFinite, best.codebook.dim(0) > 0 else { return current }
        let groupSize = current.groupSize
        let maxCode = Int32(max(0, best.codebook.dim(0) - 1))
        for _ in 0 ..< steps {
            let codes16 = minimum(unpackCodes(best.codes).asType(.int32), maxCode)
            let newScales = refitGroupScales(
                weight: weight, codes16: codes16, codebook: best.codebook,
                oldScales: best.scales, groupSize: groupSize)
            let wGroups = weight.reshaped(-1, groupSize)
            let scaleF = newScales.asType(.float32).reshaped(-1, 1)
            let safeScale = which(abs(scaleF) .> Float(1e-12), scaleF, Float(1))
            let reassigned = assignNearestVectors((wGroups / safeScale).reshaped(-1, vectorDim), codebook: best.codebook)
            let packed = packCodes(reassigned.reshaped(codes16.shape))
            eval(packed, newScales)
            let cand = VectorCodebookWeights(codes: packed, scales: newScales, codebook: best.codebook, groupSize: groupSize)
            let candMSE = reconstructionMSE(cand, target: weight)
            if candMSE.isFinite, candMSE <= bestMSE * 1.00001 + 1e-10 {
                best = cand
                bestMSE = candMSE
            } else {
                break
            }
        }
        return best
    }

    static func refitCodebook(
        weight: MLXArray,
        codes16: MLXArray,
        scales: MLXArray,
        oldCodebook: MLXArray,
        vecsPerGroup: Int
    ) -> MLXArray {
        let k = oldCodebook.dim(0)
        let codesFlat = codes16.reshaped(-1)
        let scaleVec = repeated(scales.asType(.float32), count: vecsPerGroup, axis: -1).reshaped(-1, 1)
        let wVecs = weight.reshaped(-1, vectorDim)
        let numer = MLXArray.zeros([k, vectorDim], dtype: .float32).at[codesFlat].add(wVecs * scaleVec)
        let denom = MLXArray.zeros([k], dtype: .float32).at[codesFlat].add((scaleVec * scaleVec).squeezed(axis: -1))
        let denom2D = denom.expandedDimensions(axis: -1)
        let oldF = oldCodebook.asType(.float32)
        let updated = which(denom2D .> Float(1e-12), numer / maximum(denom2D, Float(1e-12)), oldF)
        let clean = which(isFinite(updated), updated, oldF)
        eval(clean)
        return clean.asType(.bfloat16)
    }

    static func refitGroupScales(
        weight: MLXArray,
        codes16: MLXArray,
        codebook: MLXArray,
        oldScales: MLXArray,
        groupSize: Int
    ) -> MLXArray {
        let cbF = codebook.asType(.float32)
        let gathered = cbF.take(codes16, axis: 0).reshaped(-1, groupSize)
        let wGroups = weight.reshaped(-1, groupSize)
        let uu = (gathered * gathered).sum(axis: -1, keepDims: true)
        let wu = (wGroups * gathered).sum(axis: -1, keepDims: true)
        let limit = Float(Float16.greatestFiniteMagnitude)
        let candS = clip(wu / maximum(uu, Float(1e-12)), min: -limit, max: limit)
        let oldS = oldScales.asType(.float32).reshaped(-1, 1)
        return which(uu .> Float(1e-12), candS, oldS)
            .reshaped(oldScales.shape)
            .asType(oldScales.dtype)
    }

    static func fallbackSampledCodebook(_ vecs: MLXArray, count: Int, seed: UInt64) -> MLXArray {
        var rng = SplitMix64(seed: seed)
        let picks = EMeansCore.sampleUniqueIndices(count: vecs.dim(0), k: count, rng: &rng)
        let picked = vecs.take(MLXArray(picks), axis: 0)
        return which(isFinite(picked), picked, MLXArray(Float(0))).asType(.bfloat16)
    }

    static func reconstructionMSE(_ weights: VectorCodebookWeights, target: MLXArray) -> Float {
        let diff = dequantized(weights, dtype: .float32) - target
        let mse = mean(diff * diff)
        eval(mse)
        return mse.item(Float.self)
    }
}

extension MACaQVQHessianRefiner {
    package static func fitCodebook(
        _ weight: MLXArray,
        hessian: MLXArray? = nil,
        groupSize: Int = 64,
        layout: MACaQVQLayout,
        codebookSize: Int? = nil,
        seed: UInt64 = 0
    ) -> MLXArray {
        let d = layout.vectorDim
        if layout.isSigned {
            let raw = MACaQSignFactoredVQ.fitUnsignedCodebook(weight, groupSize: groupSize, layout: layout, seed: seed)
            return enforceCodebookRows(raw, targetRows: layout.expectedCodebookEntries.lowerBound, dim: d)
        }
        if layout == .singleU16 {
            return VectorCodebookMetal.fitCodebook(
                weight, groupSize: groupSize, codebookSize: codebookSize ?? VectorCodebookMetal.defaultCodebookSize, seed: seed)
        }
        let entries = layout.expectedCodebookEntries.lowerBound
        guard groupSize > 0, weight.size > 0, weight.size.isMultiple(of: groupSize), groupSize.isMultiple(of: d) else {
            return MLXArray.zeros(layout == .residual2x8 ? [2, entries, d] : [entries, d], dtype: .bfloat16)
        }
        let rawG = weight.asType(.float32).reshaped(-1, groupSize)
        let groups = which(isFinite(rawG), rawG, Float(0))
        let vecs = (groups / maximum(sqrt(mean(groups * groups, axis: -1, keepDims: true)), Float(1e-6))).reshaped(-1, d)
        if layout != .residual2x8 { return fitFixedCodebook(vecs, count: entries, seed: seed) }
        let cb0 = fitFixedCodebook(vecs, count: entries, seed: seed)
        let (cols, numVecs) = (weight.dim(-1), weight.dim(-1) / d)
        let hVec = extractHessianDiag(hessian, cols: cols).reshaped(numVecs, d)
        let c0 = assignHessianWeighted(
            vectors: vecs.reshaped(vecs.dim(0) / max(1, numVecs), numVecs, d), codebook: cb0, hVec: hVec
        ).reshaped(-1)
        let cb1 = fitFixedCodebook(vecs - cb0.asType(.float32).take(c0, axis: 0), count: entries, seed: seed ^ 0x9E37_79B9_7F4A_7C15)
        let stackedCB = stacked([cb0, cb1], axis: 0)
        eval(stackedCB)
        return stackedCB
    }

    private static func fitFixedCodebook(_ vecs: MLXArray, count: Int, seed: UInt64) -> MLXArray {
        let (total, d) = (vecs.dim(0), vecs.dim(1))
        guard total > 0 else { return MLXArray.zeros([count, d], dtype: .bfloat16) }
        if total <= count { return enforceCodebookRows(vecs, targetRows: count, dim: d) }
        var rng = SplitMix64(seed: seed)
        let cap = max(count, 262_144)
        let samples = total > cap
            ? vecs.take(MLXArray(EMeansCore.sampleUniqueIndices(count: total, k: cap, rng: &rng)), axis: 0)
            : vecs
        eval(samples)
        var config = EMeansConfig(clusters: count, epochs: 2.5, finalizer: .lastEpochMean, seed: seed)
        if samples.dim(0) < count * 2 { config.revivalInterval = 0 }
        let raw = (try? EMeans.fit(samples, config: config))?.centroids
            ?? vecs.take(MLXArray(EMeansCore.sampleUniqueIndices(count: total, k: count, rng: &rng)), axis: 0)
        return enforceCodebookRows(raw, targetRows: count, dim: d)
    }

    private static func enforceCodebookRows(_ raw: MLXArray, targetRows: Int, dim: Int) -> MLXArray {
        let clean = which(isFinite(raw.asType(.float32)), raw.asType(.float32), Float(0))
        let cur = clean.dim(0)
        let sized = cur == targetRows ? clean : (cur > targetRows ? clean[0 ..< targetRows] : (cur == 0 ? MLXArray.zeros([targetRows, dim], dtype: .float32) : concatenated([clean, MLXArray.zeros([targetRows - cur, dim], dtype: .float32)], axis: 0)))
        eval(sized)
        return sized.asType(.bfloat16)
    }
}
