import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct DualNullLoRASpec: Sendable, Equatable {
    public let rank: Int
    public let adapterScale: Float
    public let useRSLoRA: Bool
    public let seed: UInt64

    public init(rank: Int, adapterScale: Float, useRSLoRA: Bool = false, seed: UInt64 = 42) {
        self.rank = rank
        self.adapterScale = adapterScale
        self.useRSLoRA = useRSLoRA
        self.seed = seed
    }

    public static func resolvedScale(alpha: Float, rank: Int, useRSLoRA: Bool) -> Float {
        guard rank > 0, alpha.isFinite else { return 0 }
        return useRSLoRA ? alpha / Float(rank).squareRoot() : alpha / Float(rank)
    }
}

public struct DualNullSubspaces: Sendable, Equatable {
    public let left: CognitiveNullspace?
    public let right: CognitiveNullspace?

    public init(left: CognitiveNullspace? = nil, right: CognitiveNullspace? = nil) {
        self.left = left
        self.right = right
    }
}

public struct DualNullProjectionRequest {
    public let linear: Linear
    public let loraA: MLXArray
    public let loraB: MLXArray
    public let doraMagnitude: MLXArray?
    public let spec: DualNullLoRASpec
    public let subspaces: DualNullSubspaces

    public var leftNullspace: CognitiveNullspace? { subspaces.left }
    public var rightNullspace: CognitiveNullspace? { subspaces.right }

    public init(
        linear: Linear, loraA: MLXArray, loraB: MLXArray, doraMagnitude: MLXArray? = nil,
        spec: DualNullLoRASpec, subspaces: DualNullSubspaces = DualNullSubspaces()
    ) {
        self.linear = linear
        self.loraA = loraA
        self.loraB = loraB
        self.doraMagnitude = doraMagnitude
        self.spec = spec
        self.subspaces = subspaces
    }
}

public struct DualNullProjectionResult {
    public let loraA: MLXArray
    public let loraB: MLXArray
    public let projectedDeltaInOut: MLXArray
    public let projectedDeltaOutIn: MLXArray
    public let effectiveOutputScale: Float
    public let computeDType: DType
    public let leftLeakNorm: Float
    public let rightLeakNorm: Float
}

public enum DualNullLoRAMLX {
    public static func projectAdapter(_ request: DualNullProjectionRequest) throws(BasaltError) -> DualNullProjectionResult {
        let (outDim, inDim) = try validateProjectionRequest(request)
        let pair = SuperAdapterComposer.LoadedPair(a: request.loraA, b: request.loraB, m: request.doraMagnitude)
        var deltaOutIn = SuperAdapterComposer.effectiveDelta(
            pair: pair, adapterScale: request.spec.adapterScale, linear: request.linear
        ).transposed()
        let leftU = request.leftNullspace.flatMap { $0.basis.isEmpty ? nil : basisMatrix($0.basis) }
        let rightU = request.rightNullspace.flatMap { $0.basis.isEmpty ? nil : basisMatrix($0.basis) }
        if let leftU {
            deltaOutIn = projectLeft(deltaOutIn, u: leftU)
        }
        if let rightU {
            deltaOutIn = projectRight(deltaOutIn, u: rightU)
        }
        let projectedInOut = stopGradient(deltaOutIn.transposed())
        let (rawA, rawB) = try AdapterMergeComposer.factorizeDeltaToLoRA(
            projectedInOut, rank: request.spec.rank, seed: request.spec.seed
        )
        let computeDType = PEFTLoRAReader.computeType(of: request.linear)
        let factorA = stopGradient(rawA.asType(computeDType))
        let factorB = stopGradient(rawB.asType(computeDType))
        let detachedOutIn = stopGradient(deltaOutIn)
        let leftLeak = leftU.map { leakNormLeft(detachedOutIn, u: $0) } ?? 0
        let rightLeak = rightU.map { leakNormRight(detachedOutIn, u: $0) } ?? 0
        eval(factorA, factorB, projectedInOut, detachedOutIn)
        guard leftLeak.isFinite, rightLeak.isFinite else {
            throw .invalidRequestStructure(details: "dual-null LoRA: non-finite leak norm")
        }
        guard outDim == detachedOutIn.dim(0), inDim == detachedOutIn.dim(1) else {
            throw .invalidRequestStructure(details: "dual-null LoRA: unexpected projected shape \(detachedOutIn.shape)")
        }
        return DualNullProjectionResult(
            loraA: factorA, loraB: factorB, projectedDeltaInOut: projectedInOut,
            projectedDeltaOutIn: detachedOutIn, effectiveOutputScale: 1.0,
            computeDType: computeDType, leftLeakNorm: leftLeak, rightLeakNorm: rightLeak
        )
    }

    public static func applyProjectedDelta(to linear: Linear, deltaWeight: MLXArray) throws(BasaltError) -> Linear {
        guard MLXInferenceEngine.restorableForLoRA(linear) else {
            throw .invalidRequestStructure(details: "dual-null LoRA: unsupported linear type \(type(of: linear))")
        }
        let (outDim, inDim) = linear.shape
        guard deltaWeight.ndim == 2, deltaWeight.dim(0) == outDim, deltaWeight.dim(1) == inDim else {
            throw .invalidRequestStructure(details: "dual-null LoRA: deltaWeight must have shape [\(outDim), \(inDim)]")
        }
        let finite = MLX.all(MLX.isFinite(deltaWeight))
        eval(finite)
        guard finite.item(Bool.self) else {
            throw .invalidRequestStructure(details: "dual-null LoRA: deltaWeight contains non-finite values")
        }
        let isCustom = (linear is NF4Linear) || (linear is Raon1GlobalScaledLinear) || (linear is QuantizedLinear)
        let fused = BasisLayerSupport.fusedCustomBaseLinear(
            linear: linear, customBase: isCustom ? linear : nil, deltaWeight: deltaWeight
        )
        guard let result = fused as? Linear else {
            throw .invalidRequestStructure(details: "dual-null LoRA: unexpected fused type \(type(of: fused))")
        }
        return result
    }

    public static func finalizeModel(_ model: Module) {
        model.unfreeze()
        PHMAdapterApplicator.reFreezeQuantizedModules(in: model)
        QATAdapterLinear.invalidateAllInferenceCaches(in: model)
        BasaltCompiledTraceSeam.invalidateCompiledTraces(in: model)
    }
}

extension DualNullLoRAMLX {
    private static func validateProjectionRequest(_ request: DualNullProjectionRequest) throws(BasaltError) -> (Int, Int) {
        guard MLXInferenceEngine.restorableForLoRA(request.linear) else {
            throw .invalidRequestStructure(details: "dual-null LoRA: unsupported linear type \(type(of: request.linear))")
        }
        let (outDim, inDim) = request.linear.shape
        guard request.spec.rank > 0, request.spec.adapterScale.isFinite else {
            throw .invalidRequestStructure(details: "dual-null LoRA: rank must be positive and adapterScale finite")
        }
        guard request.loraA.ndim == 2, request.loraB.ndim == 2,
              request.loraA.dim(0) == inDim, request.loraB.dim(1) == outDim,
              request.loraA.dim(1) == request.loraB.dim(0)
        else {
            throw .invalidRequestStructure(details: "dual-null LoRA: expected A [\(inDim), r] and B [r, \(outDim)]")
        }
        if let left = request.leftNullspace, left.dimension != outDim {
            throw .invalidRequestStructure(details: "dual-null LoRA: left nullspace dim \(left.dimension) != outDim \(outDim)")
        }
        if let right = request.rightNullspace, right.dimension != inDim {
            throw .invalidRequestStructure(details: "dual-null LoRA: right nullspace dim \(right.dimension) != inDim \(inDim)")
        }
        return (outDim, inDim)
    }

    private static func basisMatrix(_ basis: [[Float]]) -> MLXArray {
        let dim = basis[0].count
        var flat: [Float] = []
        flat.reserveCapacity(basis.count * dim)
        for row in basis { flat.append(contentsOf: row) }
        return MLXArray(flat, [basis.count, dim])
    }

    private static func projectLeft(_ delta: MLXArray, u: MLXArray) -> MLXArray {
        var work = delta.asType(.float32)
        for _ in 0 ..< 2 { work = work - matmul(u.T, matmul(u, work)) }
        return work
    }

    private static func projectRight(_ delta: MLXArray, u: MLXArray) -> MLXArray {
        var work = delta.asType(.float32)
        for _ in 0 ..< 2 { work = work - matmul(matmul(work, u.T), u) }
        return work
    }

    private static func leakNormLeft(_ delta: MLXArray, u: MLXArray) -> Float {
        let norm = MLXLinalg.norm(matmul(u, delta.asType(.float32)))
        eval(norm)
        return norm.item(Float.self)
    }

    private static func leakNormRight(_ delta: MLXArray, u: MLXArray) -> Float {
        let norm = MLXLinalg.norm(matmul(delta.asType(.float32), u.T))
        eval(norm)
        return norm.item(Float.self)
    }
}

public struct RECAPSwapConfig: Sendable, Equatable {
    public let alpha: Double
    public let maxRecoveryRatio: Double
    public let minNegativeRenyiMargin: Double

    public init(alpha: Double = -2.0, maxRecoveryRatio: Double = 0.25, minNegativeRenyiMargin: Double = 0.05) {
        self.alpha = alpha
        self.maxRecoveryRatio = maxRecoveryRatio
        self.minNegativeRenyiMargin = minNegativeRenyiMargin
    }
}

public struct RECAPSwapHooks {
    public let swapWeights: () -> Void
    public let restoreWeights: () -> Void
    public let evaluatePostAttackLogits: () -> MLXArray

    public init(
        swapWeights: @escaping () -> Void,
        restoreWeights: @escaping () -> Void,
        evaluatePostAttackLogits: @escaping () -> MLXArray
    ) {
        self.swapWeights = swapWeights
        self.restoreWeights = restoreWeights
        self.evaluatePostAttackLogits = evaluatePostAttackLogits
    }
}

public enum RenyiUnlearningMLX {
    public static func softmaxProbabilities(_ logits: MLXArray) throws(DiagnosticsProbeMathError) -> [Double] {
        guard logits.size > 0 else { throw .emptyDistribution }
        let f32 = logits.asType(.float32).reshaped([-1])
        eval(f32)
        let raw = f32.asArray(Float.self)
        var doubles: [Double] = []
        doubles.reserveCapacity(raw.count)
        for value in raw {
            let d = Double(value)
            guard d.isFinite else { throw .nonFiniteValue(label: "logits") }
            doubles.append(d)
        }
        return try RenyiUnlearningCore.normalizedProbabilities(fromLogits: doubles, label: "logits")
    }

    public static func evaluateRECAPWithSwap(
        model: Module, config: RECAPSwapConfig, baselineLogits: MLXArray,
        unlearnedLogits: MLXArray, hooks: RECAPSwapHooks
    ) -> RECAPEvaluationReport {
        do {
            let baseProbs = try softmaxProbabilities(baselineLogits)
            let unlearnedProbs = try softmaxProbabilities(unlearnedLogits)
            hooks.swapWeights()
            QATAdapterLinear.invalidateAllInferenceCaches(in: model)
            BasaltCompiledTraceSeam.invalidateCompiledTraces(in: model)
            defer {
                hooks.restoreWeights()
                QATAdapterLinear.invalidateAllInferenceCaches(in: model)
                BasaltCompiledTraceSeam.invalidateCompiledTraces(in: model)
            }
            let attackedProbs = try softmaxProbabilities(hooks.evaluatePostAttackLogits())
            return RECAPEvaluator.evaluate(RECAPEvaluationRequest(
                baselineForgetProbabilities: baseProbs, unlearnedForgetProbabilities: unlearnedProbs,
                postAttackForgetProbabilities: attackedProbs, alpha: config.alpha,
                maxRecoveryRatio: config.maxRecoveryRatio, minNegativeRenyiMargin: config.minNegativeRenyiMargin
            ))
        } catch {
            return RECAPEvaluationReport(
                verdict: .failedClosed(reason: "\(error)"), unlearnedRenyi: nil,
                postAttackRenyi: nil, recoveryRatio: nil, renyiDrift: nil
            )
        }
    }
}

public struct SSMHealthLayerSnapshot: Sendable, Codable, Equatable {
    public let baseHealth: LayerStateHealth
    public let slotAudits: [SSMHealthAuditReport]
    public let betaGuardTriggerRate: Double?
}

public enum SSMHealthMLX {
    public static func inspectCaches(
        _ caches: [any KVCache], previousCaches: [any KVCache]? = nil,
        arraysCacheSlotCount: Int = 4, baselineNorms: [Int: Double] = [:], betaGuardRates: [Int: Double] = [:]
    ) throws(DiagnosticsProbeMathError) -> (snapshot: RecurrentStateHealthSnapshot, layers: [SSMHealthLayerSnapshot]) {
        let baseSnapshot = RecurrentStateInspector.inspect(caches, baselineNorms: baselineNorms, betaGuardRates: betaGuardRates)
        var byIndex: [Int: LayerStateHealth] = [:]
        for layer in baseSnapshot.layers { byIndex[layer.layerIndex] = layer }
        var results: [SSMHealthLayerSnapshot] = []
        for idx in caches.indices {
            guard let arraysCache = caches[idx] as? ArraysCache else { continue }
            let previous = previousCaches.flatMap { idx < $0.count ? ($0[idx] as? ArraysCache) : nil }
            let audits = try auditArraysCacheSlots(arraysCache, previous: previous, slotCount: max(0, arraysCacheSlotCount), layerIndex: idx)
            let baseHealth = byIndex[idx] ?? LayerStateHealth(layerIndex: idx, cacheKind: "arrays")
            results.append(SSMHealthLayerSnapshot(baseHealth: baseHealth, slotAudits: audits, betaGuardTriggerRate: betaGuardRates[idx]))
        }
        return (baseSnapshot, results)
    }

    public static func betaGuardTriggerRate(erase: MLXArray, key: MLXArray, decay: MLXArray) -> Double {
        RecurrentStateInspector.betaGuardTriggerRate(erase: erase, key: key, decay: decay)
    }

    private static func auditArraysCacheSlots(
        _ current: ArraysCache, previous: ArraysCache?, slotCount: Int, layerIndex: Int
    ) throws(DiagnosticsProbeMathError) -> [SSMHealthAuditReport] {
        var reports: [SSMHealthAuditReport] = []
        let curMap = slotMap(for: current)
        let prevMap = previous.map(slotMap(for:)) ?? [:]
        for slot in curMap.keys.sorted() where slot < slotCount {
            guard let curTensor = curMap[slot], curTensor.size > 0 else { continue }
            let cur32 = curTensor.asType(.float32).reshaped([-1])
            let prevTensor = prevMap[slot]
            let prev32: MLXArray
            let delta32: MLXArray
            if let prevTensor, prevTensor.shape == curTensor.shape {
                prev32 = prevTensor.asType(.float32).reshaped([-1])
                delta32 = cur32 - prev32
            } else {
                prev32 = cur32
                delta32 = MLXArray.zeros(like: cur32)
            }
            eval(prev32, delta32)
            let stateDoubles = prev32.asArray(Float.self).map(Double.init)
            let deltaDoubles = delta32.asArray(Float.self).map(Double.init)
            reports.append(try SSMHealthAuditor.audit(states: stateDoubles, deltas: deltaDoubles, layerIndex: layerIndex))
        }
        return reports
    }

    private static func slotMap(for cache: ArraysCache) -> [Int: MLXArray] {
        let values = cache.innerState()
        let meta = cache.metaState
        guard meta.count >= 2, let physicalCount = Int(meta[0]), physicalCount >= 0 else {
            return Dictionary(uniqueKeysWithValues: values.enumerated().map { ($0.offset, $0.element) })
        }
        let indices = meta[1].isEmpty ? [] : meta[1].split(separator: ",").compactMap { Int($0) }
        var map: [Int: MLXArray] = [:]
        for (valueIndex, slotIndex) in indices.enumerated() where slotIndex >= 0 && slotIndex < physicalCount && valueIndex < values.count {
            map[slotIndex] = values[valueIndex]
        }
        return map
    }
}

public enum OSEOrderExplorationMLX {
    public static func samplePermutations(
        sequenceLength: Int, candidateCount: Int, seed: UInt64
    ) throws(DiagnosticsProbeMathError) -> OSEExplorationPlan {
        guard sequenceLength > 0, candidateCount > 0 else {
            throw .invalidPermutation(reason: "sequenceLength and candidateCount must be positive")
        }
        var permutations: [[Int]] = [Array(0 ..< sequenceLength)]
        permutations.reserveCapacity(candidateCount)
        if candidateCount > 1 {
            var rows: [MLXArray] = []
            rows.reserveCapacity(candidateCount - 1)
            for offset in 1 ..< candidateCount {
                let key = MLXRandom.key(seed &+ UInt64(offset))
                let noise = MLXRandom.uniform(Float(0) ..< Float(1), [sequenceLength], key: key)
                rows.append(MLX.argSort(noise, axis: -1).asType(.int32))
            }
            let batched = MLX.stacked(rows, axis: 0)
            eval(batched)
            let flat = batched.asArray(Int32.self)
            for rowIdx in 0 ..< (candidateCount - 1) {
                let start = rowIdx * sequenceLength
                permutations.append(flat[start ..< (start + sequenceLength)].map(Int.init))
            }
        }
        return OSEExplorationPlan(sequenceLength: sequenceLength, candidateCount: candidateCount, permutations: permutations)
    }

    public static func selectUnmaskPositions(
        order: [Int], confidences: MLXArray, maskedMask: [Bool], config: BlockDiffusionConfig
    ) throws(DiagnosticsProbeMathError) -> [Int] {
        try OSEOrderPlanner.validatePermutation(order, expectedLength: maskedMask.count)
        guard confidences.size == maskedMask.count else {
            throw .lengthMismatch(expected: maskedMask.count, actual: confidences.size)
        }
        let conf32 = confidences.asType(.float32).reshaped([-1])
        eval(conf32)
        let budget = FastDLLMUnmasker.selectPositions(confidences: conf32.asArray(Float.self), maskedMask: maskedMask, config: config)
        return try OSEOrderPlanner.unmaskSchedule(order: order, maskedMask: maskedMask, maxPositions: budget.count)
    }
}
