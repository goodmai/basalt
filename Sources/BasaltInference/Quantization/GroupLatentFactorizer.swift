import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum GroupLatentGroupingStrategy: String, Sendable, Equatable, CaseIterable {
    case contiguous
    case cosineKMeans
}

package struct GroupLatentConfig: Sendable, Equatable {
    package var groups: Int
    package var latentRatio: Float
    package var latentRank: Int?
    package var grouping: GroupLatentGroupingStrategy
    package var subspaceRank: Int
    package var seed: UInt64
    package var kMeansIterations: Int = 16

    package init(
        groups: Int = 8,
        latentRatio: Float = 0.5,
        latentRank: Int? = nil,
        grouping: GroupLatentGroupingStrategy = .cosineKMeans,
        subspaceRank: Int = 16,
        seed: UInt64 = 6440
    ) {
        (self.groups, self.latentRatio, self.latentRank) = (groups, latentRatio, latentRank)
        (self.grouping, self.subspaceRank, self.seed) = (grouping, subspaceRank, seed)
    }

    package func resolvedLatentRank(hiddenSize: Int) -> Int {
        if let latentRank { return min(max(1, latentRank), hiddenSize) }
        return min(max(1, Int((Float(hiddenSize) * latentRatio).rounded())), hiddenSize)
    }
}

package struct GroupLatentMetrics: Sendable, Equatable {
    package let numExperts: Int
    package let groups: Int
    package let hiddenSize: Int
    package let intermediateSize: Int
    package let latentRank: Int
    package let inputEnergyRetained: Float
    package let outputEnergyRetained: Float
    package let relativeFrobeniusError: Float
    package let originalParameters: Int
    package let factorizedParameters: Int

    package var parameterCompressionRatio: Float {
        factorizedParameters > 0 ? Float(originalParameters) / Float(factorizedParameters) : 1
    }

    package var retainedParameterFraction: Float {
        originalParameters > 0 ? Float(factorizedParameters) / Float(originalParameters) : 1
    }
}

package struct GroupLatentReconstructed {
    package let gate: MLXArray
    package let up: MLXArray
    package let down: MLXArray
}

package struct SwitchLinearReader {
    package static let nvfp4ScaleDivisor: Float = 448.0 * 6.0

    package let numExperts: Int
    package let outputDims: Int
    package let inputDims: Int
    let weight: MLXArray
    let scales: MLXArray?
    let biases: MLXArray?
    let globalScale: MLXArray?
    let bias: MLXArray?
    let groupSize: Int
    let bits: Int
    let mode: QuantizationMode

    package init?(module: Module) {
        guard module is SwitchLinear else { return nil }
        let params = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        guard let weight = params["weight"], weight.ndim == 3 else { return nil }
        (self.numExperts, self.outputDims, self.weight, self.bias) = (weight.dim(0), weight.dim(1), weight, params["bias"])
        if let quantized = module as? QuantizedSwitchLinear, let scales = params["scales"] {
            self.scales = scales
            self.biases = params["biases"]
            self.globalScale = quantized.globalScale ?? params["global_scale"]
            (self.groupSize, self.bits, self.mode) = (quantized.groupSize, quantized.bits, quantized.mode)
            self.inputDims = scales.dim(2) * quantized.groupSize
        } else {
            (self.scales, self.biases, self.globalScale) = (nil, nil, nil)
            (self.groupSize, self.bits, self.mode, self.inputDims) = (0, 0, .affine, weight.dim(2))
        }
    }

    package func expert(_ index: Int) -> MLXArray {
        guard let scales else { return weight[index].asType(.float32) }
        let deq = MLX.dequantized(
            weight[index], scales: scales[index], biases: biases.map { $0[index] },
            groupSize: groupSize, bits: bits, mode: mode, dtype: .float32)
        guard let globalScale else { return deq }
        let rawScale = (globalScale.ndim >= 1 && globalScale.dim(0) == numExperts) ? globalScale[index] : globalScale
        let factor = (rawScale.asType(.float32) / Self.nvfp4ScaleDivisor).reshaped([])
        return (deq * factor).asType(.float32)
    }

    package func dequantizeAll() -> MLXArray {
        guard let scales else { return weight.asType(.float32) }
        let deq = MLX.dequantized(
            weight, scales: scales, biases: biases,
            groupSize: groupSize, bits: bits, mode: mode, dtype: .float32)
        guard let globalScale else { return deq }
        let factor = globalScale.asType(.float32) / Self.nvfp4ScaleDivisor
        let shaped = (globalScale.ndim >= 1 && globalScale.dim(0) == numExperts)
            ? factor.reshaped(numExperts, 1, 1) : factor.reshaped([])
        return (deq * shaped).asType(.float32)
    }
}

package struct GroupLatentLayer {
    package let inputBases: MLXArray
    package let outputBases: MLXArray
    package let gateCompressed: MLXArray
    package let upCompressed: MLXArray
    package let downCompressed: MLXArray
    package let gateBias: MLXArray?
    package let upBias: MLXArray?
    package let downBias: MLXArray?
    package let expertGroups: [Int]
    package let metrics: GroupLatentMetrics
    let expertGroupIndices: MLXArray

    package var inputEnergyRetained: Float { metrics.inputEnergyRetained }
    package var outputEnergyRetained: Float { metrics.outputEnergyRetained }
    package var relativeFrobeniusError: Float { metrics.relativeFrobeniusError }
    package var parameterCompressionRatio: Float { metrics.parameterCompressionRatio }

    package func reconstruct() -> GroupLatentReconstructed {
        var (gateRows, upRows, downRows) = ([MLXArray](), [MLXArray](), [MLXArray]())
        gateRows.reserveCapacity(metrics.numExperts)
        upRows.reserveCapacity(metrics.numExperts)
        downRows.reserveCapacity(metrics.numExperts)
        for expert in 0 ..< metrics.numExperts {
            let group = expertGroups[expert]
            let (dBasis, uBasis) = (inputBases[group], outputBases[group])
            gateRows.append(matmul(gateCompressed[expert], dBasis))
            upRows.append(matmul(upCompressed[expert], dBasis))
            downRows.append(matmul(uBasis, downCompressed[expert]))
        }
        let (gateHat, upHat, downHat) = (stacked(gateRows, axis: 0), stacked(upRows, axis: 0), stacked(downRows, axis: 0))
        eval(gateHat, upHat, downHat)
        return GroupLatentReconstructed(gate: gateHat, up: upHat, down: downHat)
    }

    package func forwardFactorized(
        x: MLXArray, indices: MLXArray, activation: (MLXArray) -> MLXArray = MLXNN.silu
    ) -> MLXArray {
        let (origType, d, l, gCount) = (x.dtype, metrics.hiddenSize, metrics.latentRank, metrics.groups)
        let (topK, tokens) = (indices.dim(-1), x.size / d)
        let assignments = tokens * topK
        guard assignments > 0 else { return MLXArray.zeros(indices.shape + [d], dtype: origType) }
        let computeType: DType = inputBases.dtype.isFloatingPoint ? inputBases.dtype : .float32
        let flatIdx = indices.reshaped(assignments).asType(.uint32)
        let flatGroup = expertGroupIndices.take(flatIdx, axis: 0)
        let xFlat = x.reshaped(tokens, d).asType(computeType)
        let allLatents = matmul(xFlat, inputBases.reshaped(gCount * l, d).T).reshaped(tokens * gCount, l)
        let tokenOffsets = (MLXArray.arange(tokens, dtype: .int32) * Int32(gCount)).reshaped(tokens, 1)
        let flatSlot = (tokenOffsets + flatGroup.reshaped(tokens, topK)).reshaped(assignments)
        let zRouted = allLatents.take(flatSlot, axis: 0).reshaped(assignments, 1, l)
        var xGate = MLX.gatherMM(zRouted, gateCompressed.swappedAxes(-1, -2), rhsIndices: flatIdx)
        var xUp = MLX.gatherMM(zRouted, upCompressed.swappedAxes(-1, -2), rhsIndices: flatIdx)
        if let gateBias { xGate = xGate + expandedDimensions(gateBias.take(flatIdx, axis: 0).asType(computeType), axis: -2) }
        if let upBias { xUp = xUp + expandedDimensions(upBias.take(flatIdx, axis: 0).asType(computeType), axis: -2) }
        let hidden = activation(xGate) * xUp
        let latentOut = MLX.gatherMM(hidden, downCompressed.swappedAxes(-1, -2), rhsIndices: flatIdx)
        var out = MLX.gatherMM(latentOut, outputBases.swappedAxes(-1, -2), rhsIndices: flatGroup.asType(.uint32))
        if let downBias { out = out + expandedDimensions(downBias.take(flatIdx, axis: 0).asType(computeType), axis: -2) }
        return out.reshaped(indices.shape + [d]).asType(origType)
    }
}

package final class GroupLatentSwitchGLU: SwitchGLU, UntracedModule {
    package let factorized: GroupLatentLayer
    private let activationFn: (MLXArray) -> MLXArray

    package init(factorized: GroupLatentLayer, activation: @escaping (MLXArray) -> MLXArray = MLXNN.silu) {
        self.factorized = factorized
        self.activationFn = activation
        super.init(inputDims: 1, hiddenDims: 1, numExperts: 1, bias: false)
        freeze()
    }

    public override func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        factorized.forwardFactorized(x: x, indices: indices, activation: activationFn)
    }
}

package enum GroupLatentFactorizer {
    struct ExpertWeights {
        let gate: MLXArray
        let up: MLXArray
        let down: MLXArray
    }

    struct LayerGeometry {
        let numExperts: Int
        let intermediateSize: Int
        let hiddenSize: Int
        let gateBias: MLXArray?
        let upBias: MLXArray?
        let downBias: MLXArray?
    }

    struct GroupBases {
        let inputBases: [MLXArray]
        let outputBases: [MLXArray]
        let inputEnergyRetained: Float
        let outputEnergyRetained: Float
    }

    package static func factorize(
        gate: MLXArray, up: MLXArray, down: MLXArray,
        config: GroupLatentConfig = GroupLatentConfig(),
        expertWeights: [Float]? = nil
    ) -> GroupLatentLayer {
        precondition(gate.ndim == 3 && up.ndim == 3 && down.ndim == 3)
        let (numExperts, intermediate, hidden) = (gate.dim(0), gate.dim(1), gate.dim(2))
        precondition(up.shape == [numExperts, intermediate, hidden])
        precondition(down.shape == [numExperts, hidden, intermediate])
        let geometry = LayerGeometry(
            numExperts: numExperts, intermediateSize: intermediate, hiddenSize: hidden,
            gateBias: nil, upBias: nil, downBias: nil)
        return factorizeExperts(geometry: geometry, config: config, expertWeights: expertWeights) { expert in
            ExpertWeights(
                gate: gate[expert].asType(.float32),
                up: up[expert].asType(.float32),
                down: down[expert].asType(.float32))
        }
    }

    package static func factorize(
        switchGLU: SwitchGLU,
        config: GroupLatentConfig = GroupLatentConfig(),
        expertWeights: [Float]? = nil
    ) -> GroupLatentLayer? {
        guard let readers = extractReaders(from: switchGLU) else { return nil }
        let geometry = LayerGeometry(
            numExperts: readers.gate.numExperts,
            intermediateSize: readers.gate.outputDims,
            hiddenSize: readers.gate.inputDims,
            gateBias: readers.gate.bias?.asType(.float32),
            upBias: readers.up.bias?.asType(.float32),
            downBias: readers.down.bias?.asType(.float32))
        return factorizeExperts(geometry: geometry, config: config, expertWeights: expertWeights) { expert in
            ExpertWeights(
                gate: readers.gate.expert(expert),
                up: readers.up.expert(expert),
                down: readers.down.expert(expert))
        }
    }

    package static func switchGLUModules(in root: Module) -> [(path: String, module: SwitchGLU)] {
        root.namedModules().compactMap { path, mod in
            guard !path.contains("vision"), !path.contains("audio"),
                  let glu = mod as? SwitchGLU, !(mod is GroupLatentSwitchGLU) else { return nil }
            return (path, glu)
        }
    }

    package static func factorizeModel(
        _ root: Module,
        config: GroupLatentConfig = GroupLatentConfig(),
        expertWeightsByPath: [String: [Float]] = [:]
    ) throws -> [String: GroupLatentMetrics] {
        var results: [String: GroupLatentMetrics] = [:]
        for (path, glu) in switchGLUModules(in: root) {
            guard let layer = factorize(switchGLU: glu, config: config, expertWeights: expertWeightsByPath[path]) else {
                continue
            }
            try PVTuner.swapModule(path, with: GroupLatentSwitchGLU(factorized: layer), in: root)
            results[path] = layer.metrics
        }
        return results
    }
}

extension GroupLatentFactorizer {
    package static func contiguousGroups(count: Int, groups: Int) -> [Int] {
        guard count > 0 else { return [] }
        let gCount = min(max(1, groups), count)
        var labels = [Int](repeating: 0, count: count)
        let (base, remainder) = (count / gCount, count % gCount)
        var cursor = 0
        for g in 0 ..< gCount {
            for _ in 0 ..< (base + (g < remainder ? 1 : 0)) {
                labels[cursor] = g
                cursor += 1
            }
        }
        return labels
    }

    package static func balancedKernelKMeans(
        similarity: MLXArray, groups: Int, iterations: Int = 16, seed: UInt64 = 0
    ) -> [Int] {
        let count = similarity.dim(0)
        guard groups > 1, count > groups else {
            return groups <= 1 ? [Int](repeating: 0, count: count) : Array(0 ..< count)
        }
        let centers = farthestCenters(similarity: similarity, count: count, groups: groups, seed: seed)
        let toCenters = (-similarity.take(MLXArray(centers.map(Int32.init)), axis: 1)).asArray(Float.self)
        var labels = balancedAssign(cost: toCenters, groups: groups)
        for _ in 0 ..< max(1, iterations) {
            let next = balancedAssign(cost: kernelCost(similarity, labels: labels, groups: groups), groups: groups)
            if next == labels { break }
            labels = next
        }
        return labels
    }

    private static func farthestCenters(similarity: MLXArray, count: Int, groups: Int, seed: UInt64) -> [Int] {
        let first = Int(seed % UInt64(count))
        var (centers, chosen) = ([first], Set([first]))
        while centers.count < groups {
            let nearest = similarity.take(MLXArray(centers.map(Int32.init)), axis: 1).max(axis: 1).asArray(Float.self)
            var (bestIndex, bestValue) = (-1, Float.infinity)
            for i in 0 ..< count where !chosen.contains(i) && nearest[i] < bestValue {
                (bestIndex, bestValue) = (i, nearest[i])
            }
            guard bestIndex >= 0 else { break }
            centers.append(bestIndex)
            chosen.insert(bestIndex)
        }
        return centers
    }

    private static func kernelCost(_ similarity: MLXArray, labels: [Int], groups: Int) -> [Float] {
        let ids = MLXArray(labels.map(Int32.init)).reshaped(-1, 1)
        let members = (ids .== MLXArray((0 ..< groups).map(Int32.init)).reshaped(1, -1)).asType(.float32)
        let sizes = maximum(members.sum(axis: 0), Float(1))
        let toGroup = matmul(similarity, members)
        let within = (members * toGroup).sum(axis: 0) / (sizes * sizes)
        return (within.reshaped(1, -1) - toGroup * Float(2) / sizes.reshaped(1, -1)).asArray(Float.self)
    }

    private static func balancedAssign(cost: [Float], groups: Int) -> [Int] {
        let count = cost.count / groups
        var capacity = (0 ..< groups).map { count / groups + ($0 < count % groups ? 1 : 0) }
        let order = (0 ..< count).map { item -> (item: Int, ranked: [Int], margin: Float) in
            let ranked = (0 ..< groups).sorted { lhs, rhs in
                let (a, b) = (cost[item * groups + lhs], cost[item * groups + rhs])
                return a != b ? a < b : lhs < rhs
            }
            let margin = groups > 1 ? cost[item * groups + ranked[1]] - cost[item * groups + ranked[0]] : 0
            return (item, ranked, margin)
        }.sorted { $0.margin != $1.margin ? $0.margin > $1.margin : $0.item < $1.item }
        var labels = [Int](repeating: 0, count: count)
        for entry in order {
            guard let group = entry.ranked.first(where: { capacity[$0] > 0 }) else { continue }
            labels[entry.item] = group
            capacity[group] -= 1
        }
        return labels
    }
}

extension GroupLatentFactorizer {
    private static func subspaceBasis(rows: MLXArray, rank: Int, probe: MLXArray) -> MLXArray {
        let first = MLXLinalg.qr(matmul(rows.T, matmul(rows, probe)), stream: .cpu).0
        let q = MLXLinalg.qr(matmul(rows.T, matmul(rows, first)), stream: .cpu).0
        let projected = matmul(rows, q)
        let gram = matmul(projected.T, projected)
        let vectors = MLXLinalg.eigh((gram + gram.T) * Float(0.5), stream: .cpu).1
        let cols = vectors.dim(1)
        return matmul(q, vectors[0..., (cols - rank) ..< cols]).T
    }

    private static func subspaceCosineSimilarity(_ bases: [MLXArray]) -> MLXArray {
        let (count, rank) = (bases.count, bases[0].dim(0))
        let all = concatenated(bases, axis: 0)
        let overlap = matmul(all, all.T)
        return (overlap * overlap).reshaped(count, rank, count, rank).sum(axes: [1, 3]) / Float(max(rank, 1))
    }

    fileprivate static func partitionExperts(
        geometry: LayerGeometry, groups: Int, config: GroupLatentConfig,
        readExpert: (Int) -> ExpertWeights
    ) -> [Int] {
        guard groups > 1, geometry.numExperts > groups else {
            return groups <= 1 ? [Int](repeating: 0, count: geometry.numExperts) : Array(0 ..< geometry.numExperts)
        }
        if config.grouping == .contiguous {
            return contiguousGroups(count: geometry.numExperts, groups: groups)
        }
        let inRank = min(max(1, config.subspaceRank), min(geometry.hiddenSize, 2 * geometry.intermediateSize))
        let outRank = min(max(1, config.subspaceRank), min(geometry.hiddenSize, geometry.intermediateSize))
        let probeIn = MLXRandom.normal([geometry.hiddenSize, min(inRank + 8, geometry.hiddenSize)], key: MLXRandom.key(config.seed))
        let probeOut = MLXRandom.normal([geometry.hiddenSize, min(outRank + 8, geometry.hiddenSize)], key: MLXRandom.key(config.seed &+ 1))
        var (inBases, outBases) = ([MLXArray](), [MLXArray]())
        inBases.reserveCapacity(geometry.numExperts)
        outBases.reserveCapacity(geometry.numExperts)
        for expert in 0 ..< geometry.numExperts {
            let w = readExpert(expert)
            let bIn = subspaceBasis(rows: concatenated([w.gate, w.up], axis: 0), rank: inRank, probe: probeIn)
            let bOut = subspaceBasis(rows: w.down.T, rank: outRank, probe: probeOut)
            eval(bIn, bOut)
            inBases.append(bIn)
            outBases.append(bOut)
        }
        let sim = subspaceCosineSimilarity(inBases) * Float(2.0 / 3.0)
            + subspaceCosineSimilarity(outBases) * Float(1.0 / 3.0)
        eval(sim)
        return balancedKernelKMeans(
            similarity: sim, groups: groups, iterations: config.kMeansIterations, seed: config.seed)
    }

    fileprivate static func extractReaders(
        from switchGLU: SwitchGLU
    ) -> (gate: SwitchLinearReader, up: SwitchLinearReader, down: SwitchLinearReader)? {
        let children = Dictionary(switchGLU.namedModules(), uniquingKeysWith: { first, _ in first })
        guard let gateMod = children["gate_proj"], let upMod = children["up_proj"], let downMod = children["down_proj"],
              let gate = SwitchLinearReader(module: gateMod),
              let up = SwitchLinearReader(module: upMod),
              let down = SwitchLinearReader(module: downMod) else { return nil }
        guard gate.numExperts > 0, gate.outputDims > 0, gate.inputDims > 0,
              up.numExperts == gate.numExperts, down.numExperts == gate.numExperts,
              up.outputDims == gate.outputDims, down.inputDims == gate.outputDims,
              up.inputDims == gate.inputDims, down.outputDims == gate.inputDims else { return nil }
        return (gate, up, down)
    }
}

extension GroupLatentFactorizer {
    private static func sanitizeWeights(_ expertWeights: [Float]?, labels: [Int], groups: Int) -> [Float] {
        let count = labels.count
        var weights: [Float]
        if let expertWeights {
            precondition(expertWeights.count == count)
            weights = expertWeights.map { max($0, Float(0)) }
        } else {
            weights = [Float](repeating: 1, count: count)
        }
        for group in 0 ..< groups {
            let groupSum = (0 ..< count).reduce(Float(0)) { acc, e in labels[e] == group ? acc + weights[e] : acc }
            if groupSum <= 0 {
                for e in 0 ..< count where labels[e] == group { weights[e] = 1 }
            }
        }
        return weights
    }

    private static func topEigenvectors(
        gram: MLXArray, order: MLXArray, rank: Int
    ) -> (vectors: MLXArray, keptEnergy: Float, totalEnergy: Float) {
        let (vals, vecs) = MLXLinalg.eigh((gram + gram.T) * Float(0.5), stream: .cpu)
        eval(vals, vecs)
        let hostVals = vals.asArray(Float.self).map { max($0, Float(0)) }
        let top = vecs.take(order, axis: 1)
        eval(top)
        return (top, hostVals.suffix(rank).reduce(0, +), hostVals.reduce(0, +))
    }

    private static func computeGroupBases(
        geometry: LayerGeometry, latentRank: Int, labels: [Int], weights: [Float],
        readExpert: (Int) -> ExpertWeights
    ) -> GroupBases {
        let (d, groups) = (geometry.hiddenSize, (labels.max() ?? 0) + 1)
        var inGrams = (0 ..< groups).map { _ in MLXArray.zeros([d, d], dtype: .float32) }
        var outGrams = (0 ..< groups).map { _ in MLXArray.zeros([d, d], dtype: .float32) }
        for e in 0 ..< geometry.numExperts where weights[e] > 0 {
            let (g, expert, w) = (labels[e], readExpert(e), weights[e])
            inGrams[g] = inGrams[g] + (matmul(expert.gate.T, expert.gate) + matmul(expert.up.T, expert.up)) * w
            outGrams[g] = outGrams[g] + matmul(expert.down, expert.down.T) * w
            eval(inGrams[g], outGrams[g])
        }
        let order = MLXArray(((d - latentRank) ..< d).reversed().map(Int32.init))
        var (dBases, uBases) = ([MLXArray](), [MLXArray]())
        var (keptIn, totalIn, keptOut, totalOut) = (Float(0), Float(0), Float(0), Float(0))
        for g in 0 ..< groups {
            let inSpec = topEigenvectors(gram: inGrams[g], order: order, rank: latentRank)
            let outSpec = topEigenvectors(gram: outGrams[g], order: order, rank: latentRank)
            dBases.append(inSpec.vectors.T)
            uBases.append(outSpec.vectors)
            (keptIn, totalIn) = (keptIn + inSpec.keptEnergy, totalIn + inSpec.totalEnergy)
            (keptOut, totalOut) = (keptOut + outSpec.keptEnergy, totalOut + outSpec.totalEnergy)
        }
        return GroupBases(
            inputBases: dBases, outputBases: uBases,
            inputEnergyRetained: totalIn > 1e-12 ? keptIn / totalIn : 1,
            outputEnergyRetained: totalOut > 1e-12 ? keptOut / totalOut : 1)
    }

    private static func projectExperts(
        count: Int, labels: [Int], bases: GroupBases,
        readExpert: (Int) -> ExpertWeights
    ) -> (gate: MLXArray, up: MLXArray, down: MLXArray, relativeError: Float) {
        var (gateList, upList, downList) = ([MLXArray](), [MLXArray](), [MLXArray]())
        var (errSqSum, refSqSum) = (Double(0), Double(0))
        for e in 0 ..< count {
            let (dBasis, uBasis) = (bases.inputBases[labels[e]], bases.outputBases[labels[e]])
            let expert = readExpert(e)
            let gComp = matmul(expert.gate, dBasis.T)
            let uComp = matmul(expert.up, dBasis.T)
            let dComp = matmul(uBasis.T, expert.down)
            let gErr = expert.gate - matmul(gComp, dBasis)
            let uErr = expert.up - matmul(uComp, dBasis)
            let dErr = expert.down - matmul(uBasis, dComp)
            let eSq = (gErr * gErr).sum() + (uErr * uErr).sum() + (dErr * dErr).sum()
            let rSq = (expert.gate * expert.gate).sum() + (expert.up * expert.up).sum() + (expert.down * expert.down).sum()
            eval(gComp, uComp, dComp, eSq, rSq)
            gateList.append(gComp)
            upList.append(uComp)
            downList.append(dComp)
            errSqSum += Double(eSq.item(Float.self))
            refSqSum += Double(rSq.item(Float.self))
        }
        let relFrob = refSqSum > 1e-18 ? Float((errSqSum / refSqSum).squareRoot()) : 0
        let (gateC, upC, downC) = (stacked(gateList, axis: 0), stacked(upList, axis: 0), stacked(downList, axis: 0))
        eval(gateC, upC, downC)
        return (gateC, upC, downC, relFrob)
    }

    fileprivate static func factorizeExperts(
        geometry: LayerGeometry, config: GroupLatentConfig, expertWeights: [Float]?,
        readExpert: (Int) -> ExpertWeights
    ) -> GroupLatentLayer {
        let groups = min(max(1, config.groups), geometry.numExperts)
        let latentRank = config.resolvedLatentRank(hiddenSize: geometry.hiddenSize)
        let labels = partitionExperts(geometry: geometry, groups: groups, config: config, readExpert: readExpert)
        let weights = sanitizeWeights(expertWeights, labels: labels, groups: groups)
        let bases = computeGroupBases(
            geometry: geometry, latentRank: latentRank, labels: labels, weights: weights, readExpert: readExpert)
        let projected = projectExperts(
            count: geometry.numExperts, labels: labels, bases: bases, readExpert: readExpert)
        let (inputBases, outputBases) = (stacked(bases.inputBases, axis: 0), stacked(bases.outputBases, axis: 0))
        let groupIndices = MLXArray(labels.map(Int32.init))
        eval(inputBases, outputBases, groupIndices)
        let origParams = 3 * geometry.numExperts * geometry.intermediateSize * geometry.hiddenSize
        let factParams = 3 * geometry.numExperts * geometry.intermediateSize * latentRank
            + 2 * groups * latentRank * geometry.hiddenSize
        let metrics = GroupLatentMetrics(
            numExperts: geometry.numExperts, groups: groups,
            hiddenSize: geometry.hiddenSize, intermediateSize: geometry.intermediateSize,
            latentRank: latentRank,
            inputEnergyRetained: bases.inputEnergyRetained,
            outputEnergyRetained: bases.outputEnergyRetained,
            relativeFrobeniusError: projected.relativeError,
            originalParameters: origParams, factorizedParameters: factParams)
        return GroupLatentLayer(
            inputBases: inputBases, outputBases: outputBases,
            gateCompressed: projected.gate, upCompressed: projected.up, downCompressed: projected.down,
            gateBias: geometry.gateBias, upBias: geometry.upBias, downBias: geometry.downBias,
            expertGroups: labels, metrics: metrics, expertGroupIndices: groupIndices)
    }
}
