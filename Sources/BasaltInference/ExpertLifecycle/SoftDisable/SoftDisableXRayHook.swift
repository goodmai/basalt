import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

public struct NullspaceResidualHook: Sendable, Equatable {
    public var layerIndex: Int
    public var suppressBasis: [[Float]]
    public var preserveBasis: [[Float]]
    public var strength: Float

    public init(layerIndex: Int, suppressBasis: [[Float]], preserveBasis: [[Float]] = [], strength: Float = 1.0) {
        self.layerIndex = layerIndex
        self.suppressBasis = suppressBasis
        self.preserveBasis = preserveBasis
        self.strength = strength
    }
}

public final class SoftDisableRoutingProbe: ForwardProbe {
    private var topKIndicesByLayer: [Int: [MLXArray]] = [:]
    private var topKGatesByLayer: [Int: [MLXArray]] = [:]
    private var routerLogitsByLayer: [Int: [MLXArray]] = [:]
    private let nullspaceHooks: [Int: NullspaceResidualHook]
    private let recordLogits: Bool

    public init(nullspaceHooks: [NullspaceResidualHook] = [], recordLogits: Bool = false) {
        var hooks: [Int: NullspaceResidualHook] = [:]
        for hook in nullspaceHooks { hooks[hook.layerIndex] = hook }
        self.nullspaceHooks = hooks
        self.recordLogits = recordLogits
    }

    public func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        guard let hook = nullspaceHooks[layer], !hook.suppressBasis.isEmpty else { return hidden }
        let hiddenF32 = hidden.asType(.float32)
        var projected = hiddenF32
        for basis in hook.suppressBasis {
            let clean = orthogonalize(basis, against: hook.preserveBasis)
            let norm = sqrt(clean.reduce(0.0) { $0 + Double($1) * Double($1) })
            guard norm > 1e-12 else { continue }
            let unit = MLXArray(clean.map { Float(Double($0) / norm) })
            let coeff = matmul(projected, unit).expandedDimensions(axis: -1)
            projected = projected - hook.strength * coeff * unit
        }
        return projected.asType(hidden.dtype)
    }

    public func attentionWeights(layer: Int, _ weights: MLXArray) {}

    public func wantsAttention(layer: Int) -> Bool { false }

    public func headMask(layer: Int) -> MLXArray? { nil }

    public func routerLogits(layer: Int, _ logits: MLXArray) {
        guard recordLogits else { return }
        routerLogitsByLayer[layer, default: []].append(logits.asType(.float32))
    }

    public func expertMask(layer: Int) -> MLXArray? { nil }

    public func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        topKIndicesByLayer[layer, default: []].append(indices.asType(.int32))
        topKGatesByLayer[layer, default: []].append(gates.asType(.float32))
    }

    public func buildHistograms(numExpertsByLayer: [Int: Int]) -> [Int: ExpertUtilizationHistogram] {
        var result: [Int: ExpertUtilizationHistogram] = [:]
        for (layer, indexArrays) in topKIndicesByLayer {
            guard let numExperts = numExpertsByLayer[layer], numExperts > 0,
                  let gateArrays = topKGatesByLayer[layer], gateArrays.count == indexArrays.count
            else { continue }
            result[layer] = Self.aggregateLayerHistogram(
                layer: layer,
                numExperts: numExperts,
                indexArrays: indexArrays,
                gateArrays: gateArrays
            )
        }
        return result
    }

    private static func aggregateLayerHistogram(
        layer: Int,
        numExperts: Int,
        indexArrays: [MLXArray],
        gateArrays: [MLXArray]
    ) -> ExpertUtilizationHistogram {
        var counts = Array(repeating: 0, count: numExperts)
        var weightSums = Array(repeating: 0.0, count: numExperts)
        var totalTokens = 0
        for (idxArr, gateArr) in zip(indexArrays, gateArrays) {
            let k = max(idxArr.dim(-1), 1)
            let flatIdx = idxArr.reshaped(-1, k)
            let flatGate = gateArr.reshaped(-1, k)
            eval(flatIdx, flatGate)
            totalTokens += flatIdx.dim(0)
            let idxVals = flatIdx.asArray(Int32.self)
            let gateVals = flatGate.asArray(Float.self)
            for pos in 0 ..< min(idxVals.count, gateVals.count) {
                let expert = Int(idxVals[pos])
                guard (0 ..< numExperts).contains(expert) else { continue }
                let weight = Double(gateVals[pos])
                if weight > 0 {
                    counts[expert] += 1
                    weightSums[expert] += weight
                }
            }
        }
        let denom = Double(max(totalTokens, 1))
        return ExpertUtilizationHistogram(
            layerIndex: layer,
            numExperts: numExperts,
            tokenCount: totalTokens,
            selectionCounts: counts,
            selectionFrequencies: counts.map { Double($0) / denom },
            meanGateWeights: weightSums.map { $0 / denom }
        )
    }

    public func routerProbabilities(layer: Int) -> [[Float]] {
        guard let logitBatches = routerLogitsByLayer[layer] else { return [] }
        var rows: [[Float]] = []
        for batch in logitBatches {
            let experts = batch.dim(-1)
            let probs = softmax(batch.reshaped(-1, experts), axis: -1)
            eval(probs)
            let flat = probs.asArray(Float.self)
            let count = probs.dim(0)
            for rowIdx in 0 ..< count {
                let start = rowIdx * experts
                rows.append(Array(flat[start ..< (start + experts)]))
            }
        }
        return rows
    }

    private func orthogonalize(_ vector: [Float], against preserve: [[Float]]) -> [Float] {
        var current = vector.map(Double.init)
        for keep in preserve where keep.count == current.count {
            let keepD = keep.map(Double.init)
            let denom = keepD.reduce(0.0) { $0 + $1 * $1 }
            guard denom > 1e-12 else { continue }
            let dotVal = zip(current, keepD).reduce(0.0) { $0 + $1.0 * $1.1 }
            let scale = dotVal / denom
            for i in current.indices { current[i] -= scale * keepD[i] }
        }
        return current.map(Float.init)
    }
}

public struct LayerRouterCalibration: Sendable, Equatable {
    public var layerIndex: Int
    public var numExperts: Int
    public var hiddenStates: [[Float]]
    public var routerProbabilities: [[Float]]
    public var routerWeight: [[Float]]

    public init(
        layerIndex: Int,
        numExperts: Int,
        hiddenStates: [[Float]],
        routerProbabilities: [[Float]],
        routerWeight: [[Float]]
    ) {
        self.layerIndex = layerIndex
        self.numExperts = numExperts
        self.hiddenStates = hiddenStates
        self.routerProbabilities = routerProbabilities
        self.routerWeight = routerWeight
    }
}

private final class RouterInputCaptureTap: Linear {
    private let recordHidden: (MLXArray) -> Void

    init(wrapping original: Linear, recordHidden: @escaping (MLXArray) -> Void) {
        self.recordHidden = recordHidden
        super.init(weight: original.weight, bias: original.bias)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        recordHidden(x.asType(.float32))
        return super.callAsFunction(x)
    }
}

public enum SoftDisableCalibrationCollector {
    public static func collect(
        model: any LanguageModel,
        layers: [Int],
        tokenSequences: [[Int]]
    ) throws(SoftDisableError) -> [Int: LayerRouterCalibration] {
        guard !tokenSequences.isEmpty, tokenSequences.allSatisfy({ !$0.isEmpty }) else {
            throw .emptyCalibrationInput("calibration tokenSequences")
        }
        let routers = Dictionary(
            SoftDisableOverlayManager.discoverMoERouterPaths(in: model).map { ($0.layerIndex, $0) },
            uniquingKeysWith: { first, _ in first }
        )
        var capturedHidden: [Int: [MLXArray]] = [:]
        var weightsByLayer: [Int: [[Float]]] = [:]
        var swapped: [(parentPath: [String], key: String, original: Linear)] = []
        defer { restoreTaps(swapped, on: model) }
        let sortedLayers = Array(Set(layers)).sorted()
        for layer in sortedLayers {
            let tapEntry = try installTap(
                layer: layer,
                routers: routers,
                on: model,
                onCapture: { capturedHidden[layer, default: []].append($0) }
            )
            weightsByLayer[layer] = tapEntry.weights
            swapped.append((tapEntry.parentPath, tapEntry.key, tapEntry.original))
        }
        model.invalidateCompiledTraces()
        let probe = SoftDisableRoutingProbe(recordLogits: true)
        for sequence in tokenSequences {
            _ = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: sequence, probe: probe)
        }
        var output: [Int: LayerRouterCalibration] = [:]
        for layer in sortedLayers {
            guard let router = routers[layer], let weightRows = weightsByLayer[layer] else { continue }
            output[layer] = LayerRouterCalibration(
                layerIndex: layer,
                numExperts: router.numExperts,
                hiddenStates: flattenRows(capturedHidden[layer] ?? []),
                routerProbabilities: probe.routerProbabilities(layer: layer),
                routerWeight: weightRows
            )
        }
        return output
    }

    private static func installTap(
        layer: Int,
        routers: [Int: DiscoveredMoERouter],
        on model: any LanguageModel,
        onCapture: @escaping (MLXArray) -> Void
    ) throws(SoftDisableError) -> (parentPath: [String], key: String, original: Linear, weights: [[Float]]) {
        guard let router = routers[layer] else { throw .missingRouterModule(layer: layer) }
        var parentPath = router.pathComponents
        guard let key = parentPath.popLast(),
              let parent = SoftDisableOverlayManager.resolveModule(pathComponents: parentPath, in: model),
              let live = SoftDisableOverlayManager.resolveModule(pathComponents: router.pathComponents, in: model) as? Linear
        else {
            throw .missingRouterModule(layer: layer)
        }
        let weights = extractRouterWeightRows(live)
        let tap: Linear = if let quantized = live as? QuantizedLinear {
            QuantizedRouterInputCaptureTap(wrapping: quantized, recordHidden: onCapture)
        } else {
            RouterInputCaptureTap(wrapping: live, recordHidden: onCapture)
        }
        do {
            try parent.update(modules: ModuleChildren.unflattened([(key, tap as Module)]), verify: .noUnusedKeys)
        } catch {
            throw .liveModuleMismatch(path: router.path)
        }
        return (parentPath, key, live, weights)
    }

    private static func restoreTaps(
        _ swapped: [(parentPath: [String], key: String, original: Linear)],
        on model: any LanguageModel
    ) {
        for entry in swapped.reversed() {
            if let parent = SoftDisableOverlayManager.resolveModule(pathComponents: entry.parentPath, in: model) {
                _ = try? parent.update(
                    modules: ModuleChildren.unflattened([(entry.key, entry.original as Module)]),
                    verify: .noUnusedKeys
                )
            }
        }
        model.invalidateCompiledTraces()
    }

    private static func extractRouterWeightRows(_ linear: Linear) -> [[Float]] {
        let matrix: MLXArray
        if let q = linear as? QuantizedLinear {
            matrix = dequantized(
                q.weight,
                scales: q.scales,
                biases: q.biases,
                groupSize: q.groupSize,
                bits: q.bits,
                mode: q.mode,
                globalScale: q.globalScale
            ).asType(.float32)
        } else {
            matrix = linear.weight.asType(.float32)
        }
        eval(matrix)
        let rows = matrix.dim(0)
        let cols = matrix.dim(1)
        let flat = matrix.asArray(Float.self)
        var result: [[Float]] = []
        result.reserveCapacity(rows)
        for r in 0 ..< rows {
            result.append(Array(flat[(r * cols) ..< ((r + 1) * cols)]))
        }
        return result
    }

    private static func flattenRows(_ batches: [MLXArray]) -> [[Float]] {
        var rows: [[Float]] = []
        for batch in batches {
            let dim = batch.dim(-1)
            let flat2D = batch.reshaped(-1, dim)
            eval(flat2D)
            let raw = flat2D.asArray(Float.self)
            let count = flat2D.dim(0)
            for idx in 0 ..< count {
                rows.append(Array(raw[(idx * dim) ..< ((idx + 1) * dim)]))
            }
        }
        return rows
    }
}

public enum SoftDisableXRayEvaluator {
    public static func evaluateShift(
        model: any LanguageModel,
        plan: SoftDisablePlan,
        retainedSequences: [[Int]],
        collapsePolicy: CollapseGuardPolicy = CollapseGuardPolicy()
    ) throws(SoftDisableError) -> (report: RoutingShiftReport, snapshot: SoftDisableActiveOverlaySnapshot) {
        guard !retainedSequences.isEmpty, retainedSequences.allSatisfy({ $0.count >= 2 }) else {
            throw .emptyCalibrationInput("retainedSequences must have at least one sequence of length >= 2")
        }
        let numExpertsByLayer = Dictionary(
            SoftDisableOverlayManager.discoverMoERouterPaths(in: model).map { ($0.layerIndex, $0.numExperts) },
            uniquingKeysWith: { first, _ in first }
        )
        let baseEval = try runBatchEvaluation(model: model, sequences: retainedSequences, numExpertsByLayer: numExpertsByLayer)
        let session = try SoftDisableOverlayManager.install(plan, on: model)
        let snapshot = SoftDisableOverlayManager.activeSnapshot(of: session, on: model)
        let overlayEval: BatchEvalResult
        do {
            overlayEval = try runBatchEvaluation(model: model, sequences: retainedSequences, numExpertsByLayer: numExpertsByLayer)
        } catch {
            try? SoftDisableOverlayManager.undo(session, on: model)
            throw error
        }
        try SoftDisableOverlayManager.undo(session, on: model)
        let report = try buildShiftReport(
            plan: plan,
            base: baseEval,
            overlay: overlayEval,
            collapsePolicy: collapsePolicy
        )
        return (report, snapshot)
    }

    public static func greedyTokens(
        model: any LanguageModel,
        promptTokens: [Int],
        maxTokens: Int,
        probe: (any ForwardProbe)? = nil
    ) throws(SoftDisableError) -> [Int] {
        guard !promptTokens.isEmpty, maxTokens > 0 else {
            throw .emptyCalibrationInput("greedyTokens prompt or maxTokens")
        }
        do {
            let cache = try model.newCache(parameters: nil)
            var state: LMOutput.State?
            var input = promptTokens
            var generated: [Int] = []
            generated.reserveCapacity(maxTokens)
            for _ in 0 ..< maxTokens {
                let logits = forwardLogitsWithCache(model: model, tokens: input, cache: cache, state: &state, probe: probe)
                let nextToken = argMax(logits[0, -1], axis: -1)
                eval(nextToken)
                let nextID = nextToken.item(Int.self)
                generated.append(nextID)
                input = [nextID]
            }
            return generated
        } catch let error as SoftDisableError {
            throw error
        } catch {
            throw .collapseGuardTriggered("greedy forward failed: \(error.localizedDescription)")
        }
    }

    public static func forwardLogits(
        model: any LanguageModel,
        tokens: [Int],
        probe: (any ForwardProbe)? = nil
    ) throws(SoftDisableError) -> MLXArray {
        guard !tokens.isEmpty else { throw .emptyCalibrationInput("forwardLogits tokens") }
        do {
            let cache = try model.newCache(parameters: nil)
            var state: LMOutput.State?
            let logits = forwardLogitsWithCache(model: model, tokens: tokens, cache: cache, state: &state, probe: probe)
            eval(logits)
            return logits
        } catch {
            throw .collapseGuardTriggered("forward pass failed: \(error.localizedDescription)")
        }
    }

    private struct BatchEvalResult {
        let histograms: [Int: ExpertUtilizationHistogram]
        let logProbBatches: [MLXArray]
        let perplexity: Double
    }

    private static func runBatchEvaluation(
        model: any LanguageModel,
        sequences: [[Int]],
        numExpertsByLayer: [Int: Int]
    ) throws(SoftDisableError) -> BatchEvalResult {
        let probe = SoftDisableRoutingProbe()
        var logProbBatches: [MLXArray] = []
        var totalNLL = 0.0
        var totalTokens = 0
        for sequence in sequences {
            let logits = try forwardLogits(model: model, tokens: sequence, probe: probe)
            let sliced = logits[0, 0 ..< (sequence.count - 1)]
            let logProbs = LogitDrift.normalizedLogProbabilities(sliced)
            let targets = MLXArray(sequence.dropFirst().map(Int32.init))[0..., .newAxis]
            let picked = takeAlong(logProbs, targets, axis: -1).squeezed(axis: -1)
            eval(logProbs, picked)
            let values = picked.asArray(Float.self)
            for value in values {
                guard value.isFinite else { throw .nonFiniteParameter("evaluation log probability") }
                totalNLL -= Double(value)
                totalTokens += 1
            }
            logProbBatches.append(logProbs)
        }
        let ppl = totalTokens > 0 ? exp(totalNLL / Double(totalTokens)) : Double.infinity
        return BatchEvalResult(
            histograms: probe.buildHistograms(numExpertsByLayer: numExpertsByLayer),
            logProbBatches: logProbBatches,
            perplexity: ppl
        )
    }

    private static func buildShiftReport(
        plan: SoftDisablePlan,
        base: BatchEvalResult,
        overlay: BatchEvalResult,
        collapsePolicy: CollapseGuardPolicy
    ) throws(SoftDisableError) -> RoutingShiftReport {
        var klSum = 0.0
        for (logP, logQ) in zip(base.logProbBatches, overlay.logProbBatches) {
            let metrics = LogitDrift.metrics(logP: logP, logQ: logQ)
            guard metrics.klDivergence.isFinite else { throw .nonFiniteParameter("retainedDomainKL") }
            klSum += Double(metrics.klDivergence)
        }
        let retainedKL = klSum / Double(max(base.logProbBatches.count, 1))
        var histKL: [Int: Double] = [:]
        var maxDisabledWeight = 0.0
        for spec in plan.layers {
            if let beforeH = base.histograms[spec.layerIndex], let afterH = overlay.histograms[spec.layerIndex] {
                histKL[spec.layerIndex] = try SoftDisableRoutingMath.computeHistogramKL(before: beforeH, after: afterH)
                for expert in spec.effectiveHardDisabledExperts where afterH.meanGateWeights.indices.contains(expert) {
                    maxDisabledWeight = max(maxDisabledWeight, afterH.meanGateWeights[expert])
                }
            }
        }
        let guardInput = CollapseGuardInput(
            beforeHistograms: base.histograms,
            afterHistograms: overlay.histograms,
            retainedKL: retainedKL,
            baselinePerplexity: base.perplexity,
            overlayPerplexity: overlay.perplexity
        )
        let outcome = SoftDisableRoutingMath.evaluateCollapseGuard(policy: collapsePolicy, input: guardInput)
        let pplRatio = base.perplexity > 0 ? overlay.perplexity / base.perplexity : Double.infinity
        let metrics = RetainedDomainShiftMetrics(
            retainedDomainKL: retainedKL,
            retainedBaselinePerplexity: base.perplexity,
            retainedOverlayPerplexity: overlay.perplexity,
            perplexityRatio: pplRatio,
            maxDisabledExpertWeight: maxDisabledWeight
        )
        return RoutingShiftReport(
            overlayID: plan.overlayID,
            beforeHistograms: base.histograms,
            afterHistograms: overlay.histograms,
            perLayerHistogramKL: histKL,
            retainedMetrics: metrics,
            collapseGuard: outcome
        )
    }

    private static func forwardLogitsWithCache(
        model: any LanguageModel,
        tokens: [Int],
        cache: [KVCache],
        state: inout LMOutput.State?,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let input = LMInput.Text(tokens: MLXArray(tokens.map(Int32.init)).reshaped(1, -1))
        return withBasaltForwardProbe(probe) {
            let out = model(input, cache: cache, state: state)
            state = out.state
            return out.logits
        }
    }
}

public actor SoftDisableXRayRegistry {
    private var activeSnapshots: [String: SoftDisableActiveOverlaySnapshot] = [:]
    private var shiftReports: [String: RoutingShiftReport] = [:]

    public init() {}

    public func registerActive(_ snapshot: SoftDisableActiveOverlaySnapshot) {
        activeSnapshots[snapshot.overlayID] = snapshot
    }

    public func recordShiftReport(_ report: RoutingShiftReport) {
        shiftReports[report.overlayID] = report
    }

    public func markUndone(overlayID: String) {
        activeSnapshots.removeValue(forKey: overlayID)
    }

    public func snapshot() -> SoftDisableXRayStateSnapshot {
        let ordered = activeSnapshots.values.sorted { lhs, rhs in
            if lhs.installedAtEpochSeconds != rhs.installedAtEpochSeconds {
                return lhs.installedAtEpochSeconds < rhs.installedAtEpochSeconds
            }
            return lhs.overlayID < rhs.overlayID
        }
        return SoftDisableXRayStateSnapshot(activeOverlays: ordered, recentShiftReports: shiftReports)
    }
}

private final class QuantizedRouterInputCaptureTap: QuantizedLinear {
    private let recordHidden: (MLXArray) -> Void

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        recordHidden(x.asType(.float32))
        return super.callAsFunction(x)
    }

    init(wrapping original: QuantizedLinear, recordHidden: @escaping (MLXArray) -> Void) {
        self.recordHidden = recordHidden
        super.init(
            weight: original.weight, bias: original.bias, scales: original.scales, biases: original.biases,
            groupSize: original.groupSize, bits: original.bits, mode: original.mode, globalScale: original.globalScale
        )
        train(original.training)
    }
}
