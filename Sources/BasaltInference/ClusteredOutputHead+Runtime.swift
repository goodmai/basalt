import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct ClusteredHeadConsistencyMetadata: Sendable, Codable, Equatable, Hashable {
    public let rowsEvaluated: Int
    public let topK: Int
    public let exactArgMaxMatches: Int
    public let exactTopKMatches: Int
    public let top1Recall: Double
    public let topKRecall: Double
    public let maxCandidateLogitDelta: Float
    public let maxCandidateLogProbDelta: Float
    public let maxFullLogProbDelta: Float

    public var allArgMaxMatched: Bool {
        rowsEvaluated > 0 && exactArgMaxMatches == rowsEvaluated
    }

    public var allTopKMatched: Bool {
        rowsEvaluated > 0 && exactTopKMatches == rowsEvaluated
    }
}

public struct ClusteredHeadAttachmentReport: Sendable, Codable, Equatable, Hashable {
    public let attached: Bool
    public let reason: String?
    public let vocabSize: Int
    public let hiddenDimensions: Int
    public let clusters: Int
    public let probes: Int
    public let reduction: String
    public let slotCount: Int
    public let slotWidth: Int
    public let quantized: Bool
    public let headPath: String?
    public let consistency: ClusteredHeadConsistencyMetadata?

    public static func skipped(
        reason: String, spec: ClusteredHeadRuntimeSpec, vocabSize: Int = 0,
        hiddenDimensions: Int = 0, quantized: Bool = false, headPath: String? = nil
    ) -> ClusteredHeadAttachmentReport {
        ClusteredHeadAttachmentReport(
            attached: false, reason: reason, vocabSize: vocabSize, hiddenDimensions: hiddenDimensions,
            clusters: spec.clusters, probes: spec.probes,
            reduction: ClusteredHeadRuntimeSpec.canonicalReduction(spec.reduction) ?? spec.reduction,
            slotCount: 0, slotWidth: 0, quantized: quantized, headPath: headPath, consistency: nil
        )
    }

    public func withConsistency(_ consistency: ClusteredHeadConsistencyMetadata) -> ClusteredHeadAttachmentReport {
        ClusteredHeadAttachmentReport(
            attached: attached, reason: reason, vocabSize: vocabSize, hiddenDimensions: hiddenDimensions,
            clusters: clusters, probes: probes, reduction: reduction, slotCount: slotCount,
            slotWidth: slotWidth, quantized: quantized, headPath: headPath, consistency: consistency
        )
    }
}

extension ClusteredHeadReduction {
    init?(runtimeSpecReduction raw: String) {
        switch ClusteredHeadRuntimeSpec.canonicalReduction(raw) {
        case "raw": self = .rawRows
        case "normalized": self = .normalizedRows
        case "ipa": self = .innerProductAugmented
        default: return nil
        }
    }
}

public struct ClusteredOutputHeadRuntime {
    public let spec: ClusteredHeadRuntimeSpec
    let head: ClusteredOutputHead
    public let report: ClusteredHeadAttachmentReport

    public var vocabSize: Int { head.weight.rows }
    public var hiddenDimensions: Int { head.weight.dimensions }
    public var slotCount: Int { head.slotCount }
    public var slotWidth: Int { head.layout.slotWidth }

    public var probes: Int {
        get { head.probes }
        set { head.probes = newValue }
    }

    public static func build(
        spec: ClusteredHeadRuntimeSpec, weight: MLXArray, seed: UInt64 = 0
    ) throws(BasaltError) -> ClusteredOutputHeadRuntime {
        guard weight.ndim == 2 else {
            throw .invalidRequestStructure(details: "clustered head weight must be 2-D [vocab, dim], got \(weight.ndim)-D")
        }
        return try build(spec: spec, headWeight: ClusteredHeadWeight(dense: weight), headPath: nil, seed: seed)
    }

    public static func build(
        spec: ClusteredHeadRuntimeSpec, head: Linear?, embedding: Embedding? = nil,
        headPath: String? = nil, seed: UInt64 = 0
    ) throws(BasaltError) -> ClusteredOutputHeadRuntime {
        guard let headWeight = ClusteredHeadWeight(head: head, embedding: embedding) else {
            throw .invalidRequestStructure(details: "output head or tied embedding is not compatible with clustered output head")
        }
        return try build(spec: spec, headWeight: headWeight, headPath: headPath, seed: seed)
    }

    static func build(
        spec: ClusteredHeadRuntimeSpec, headWeight: ClusteredHeadWeight, headPath: String?, seed: UInt64
    ) throws(BasaltError) -> ClusteredOutputHeadRuntime {
        let validated = try spec.validated()
        guard let reduction = ClusteredHeadReduction(runtimeSpecReduction: validated.reduction) else {
            throw .invalidRequestStructure(details: "unsupported clustered head reduction '\(validated.reduction)'")
        }
        let config = ClusteredHeadConfig(clusters: validated.clusters, probes: validated.probes, reduction: reduction, seed: seed)
        let built: ClusteredOutputHead
        do throws(EMeansError) {
            built = try ClusteredOutputHead.build(headWeight, config: config)
        } catch {
            throw .invalidRequestStructure(details: error.localizedDescription)
        }
        let report = ClusteredHeadAttachmentReport(
            attached: true, reason: nil, vocabSize: built.weight.rows, hiddenDimensions: built.weight.dimensions,
            clusters: built.layout.clusters, probes: built.probes, reduction: validated.reduction,
            slotCount: built.slotCount, slotWidth: built.layout.slotWidth,
            quantized: built.weight.scales != nil, headPath: headPath, consistency: nil
        )
        return ClusteredOutputHeadRuntime(spec: validated, head: built, report: report)
    }

    public func sparseLogits(_ hidden: MLXArray) -> MLXArray { head.sparseLogits(hidden) }

    public func sparseLogProbs(_ hidden: MLXArray) -> MLXArray {
        MLXNN.logSoftmax(head.sparseLogits(hidden).asType(.float32), axis: -1)
    }

    public func argMax(_ hidden: MLXArray) -> MLXArray { head.argMax(hidden) }

    public func candidates(_ hidden: MLXArray) -> (tokens: MLXArray, logits: MLXArray) { head.candidates(hidden) }

    public func topK(_ hidden: MLXArray, k: Int) -> (tokens: [Int32], logits: [Float]) {
        let row = hidden.reshaped(1, -1)
        let sparse = head.sparseLogits(row).reshaped(-1).asType(.float32)
        let indices = Self.topKIndices(in: sparse, k: k)
        let values = sparse.asArray(Float.self)
        return (indices.map(Int32.init), indices.map { values[$0] })
    }
}

extension ClusteredOutputHeadRuntime {
    public func validateConsistency(
        hiddenStates: MLXArray, denseHead: Linear, topK: Int = 8
    ) throws(BasaltError) -> ClusteredHeadConsistencyMetadata {
        try validateConsistency(hiddenStates: hiddenStates, denseLogits: denseHead(hiddenStates), topK: topK)
    }

    public func validateConsistency(
        hiddenStates: MLXArray, embedding: Embedding, topK: Int = 8
    ) throws(BasaltError) -> ClusteredHeadConsistencyMetadata {
        try validateConsistency(hiddenStates: hiddenStates, denseLogits: embedding.asLinear(hiddenStates), topK: topK)
    }

    public func validateConsistency(
        hiddenStates: MLXArray, denseLogits: MLXArray, topK: Int = 8
    ) throws(BasaltError) -> ClusteredHeadConsistencyMetadata {
        let dim = head.weight.dimensions
        let vocab = head.weight.rows
        guard hiddenStates.ndim >= 1, hiddenStates.dim(-1) == dim, hiddenStates.size > 0, hiddenStates.size.isMultiple(of: dim) else {
            throw .invalidRequestStructure(details: "hiddenStates must have trailing dimension \(dim) and at least one row")
        }
        let rowCount = hiddenStates.size / dim
        guard denseLogits.ndim >= 1, denseLogits.dim(-1) == vocab, denseLogits.size == rowCount * vocab else {
            throw .invalidRequestStructure(details: "denseLogits must have \(rowCount) rows of width \(vocab)")
        }
        guard topK >= 1, topK <= vocab else {
            throw .invalidRequestStructure(details: "topK must be in 1...\(vocab), got \(topK)")
        }
        return aggregateConsistency(
            flatHidden: hiddenStates.reshaped(rowCount, dim), flatDense: denseLogits.reshaped(rowCount, vocab),
            rowCount: rowCount, topK: topK
        )
    }

    private func aggregateConsistency(
        flatHidden: MLXArray, flatDense: MLXArray, rowCount: Int, topK: Int
    ) -> ClusteredHeadConsistencyMetadata {
        var accumulator = ConsistencyAccumulator(rowCount: rowCount, topK: topK)
        for index in 0 ..< rowCount {
            accumulator.record(rowConsistencyMetrics(
                rowHidden: flatHidden[index ..< (index + 1)], denseRowLogits: flatDense[index], topK: topK
            ))
        }
        return accumulator.finalize()
    }

    private func rowConsistencyMetrics(rowHidden: MLXArray, denseRowLogits: MLXArray, topK: Int) -> RowConsistency {
        let sparseRowLogits = head.sparseLogits(rowHidden).reshaped(-1).asType(.float32)
        let denseTopK = Self.topKIndices(in: denseRowLogits, k: topK)
        let sparseTopK = Self.topKIndices(in: sparseRowLogits, k: topK)
        let (tokensArray, candLogitsArray) = head.candidates(rowHidden)
        let validPairs = zip(tokensArray.asArray(Int32.self), candLogitsArray.asArray(Float.self)).filter { $0.0 >= 0 }
        let candidateSet = Set(validPairs.map(\.0))
        let deltas = Self.logProbDeltas(
            validPairs: validPairs,
            denseValues: denseRowLogits.asType(.float32).asArray(Float.self),
            sparseValues: sparseRowLogits.asArray(Float.self)
        )
        return RowConsistency(
            argMaxMatched: sparseTopK.first == denseTopK.first,
            topKMatched: sparseTopK == denseTopK,
            top1InCandidates: denseTopK.first.map { candidateSet.contains(Int32($0)) } ?? false,
            topKInCandidates: denseTopK.filter { candidateSet.contains(Int32($0)) }.count,
            maxLogitDelta: deltas.logit,
            maxCandidateLogProbDelta: deltas.candidateLogProb,
            maxFullLogProbDelta: deltas.fullLogProb
        )
    }

    private static func logProbDeltas(
        validPairs: [(Int32, Float)], denseValues: [Float], sparseValues: [Float]
    ) -> (logit: Float, candidateLogProb: Float, fullLogProb: Float) {
        guard !validPairs.isEmpty else { return (0, 0, 0) }
        let candDenseLogits = validPairs.map { denseValues[Int($0.0)] }
        let candSparseLogits = validPairs.map(\.1)
        let candDenseLP = logSoftmaxValues(candDenseLogits)
        let candSparseLP = logSoftmaxValues(candSparseLogits)
        let fullDenseLP = logSoftmaxValues(denseValues)
        let fullSparseLP = logSoftmaxValues(sparseValues)
        var maxLogit: Float = 0, maxCandLP: Float = 0, maxFullLP: Float = 0
        for index in validPairs.indices {
            let token = Int(validPairs[index].0)
            maxLogit = max(maxLogit, abs(candSparseLogits[index] - candDenseLogits[index]))
            maxCandLP = max(maxCandLP, abs(candSparseLP[index] - candDenseLP[index]))
            maxFullLP = max(maxFullLP, abs(fullSparseLP[token] - fullDenseLP[token]))
        }
        return (maxLogit, maxCandLP, maxFullLP)
    }

    private static func topKIndices(in rowLogits: MLXArray, k: Int) -> [Int] {
        let flat = rowLogits.reshaped(-1).asType(.float32)
        let count = flat.dim(0)
        let clampedK = min(max(1, k), count)
        if clampedK == count {
            return argSort(-flat, axis: -1).asType(.int32).asArray(Int32.self).map(Int.init)
        }
        let top = argPartition(-flat, kth: clampedK - 1, axis: -1)[..<clampedK]
        let ranked = top.take(argSort(-flat.take(top, axis: 0), axis: -1), axis: 0)
        return ranked.asType(.int32).asArray(Int32.self).map(Int.init)
    }

    private static func logSoftmaxValues(_ logits: [Float]) -> [Float] {
        guard let peak = logits.filter(\.isFinite).max() else {
            return [Float](repeating: -.infinity, count: logits.count)
        }
        var sumExp = 0.0
        for value in logits where value.isFinite { sumExp += exp(Double(value - peak)) }
        let logZ = Double(peak) + log(max(1e-30, sumExp))
        return logits.map { $0.isFinite ? Float(Double($0) - logZ) : -.infinity }
    }
}

extension ClusteredOutputHeadRuntime {
    private enum AttachmentPreflight {
        case ready(resolved: ResolvedOutputHead, weight: ClusteredHeadWeight, spec: ClusteredHeadRuntimeSpec)
        case skip(ClusteredHeadAttachmentReport)
    }

    static func attach(
        to drafter: any MTPDrafterModel, target: any LanguageModel, spec: ClusteredHeadRuntimeSpec, seed: UInt64 = 0
    ) -> (drafter: any MTPDrafterModel, report: ClusteredHeadAttachmentReport) {
        switch preflightAttachment(drafter: drafter, target: target, spec: spec) {
        case .skip(let report):
            return (drafter, report)
        case .ready(let resolved, let headWeight, let validated):
            let quantized = headWeight.scales != nil
            do throws(BasaltError) {
                let runtime = try build(spec: validated, headWeight: headWeight, headPath: resolved.path, seed: seed)
                guard let wrapped = ClusteredOutputHead.wrap(drafter: drafter, head: runtime.head, target: target) else {
                    return (drafter, .skipped(
                        reason: "failed to wrap drafter with clustered output head at \(resolved.path)",
                        spec: validated, vocabSize: headWeight.rows, hiddenDimensions: headWeight.dimensions, quantized: quantized, headPath: resolved.path
                    ))
                }
                return (wrapped, runtime.report)
            } catch {
                return (drafter, .skipped(
                    reason: error.localizedDescription, spec: validated, vocabSize: headWeight.rows,
                    hiddenDimensions: headWeight.dimensions, quantized: quantized, headPath: resolved.path
                ))
            }
        }
    }

    static func attachIfEnabled(
        to drafter: any MTPDrafterModel, target: any LanguageModel, spec: ClusteredHeadRuntimeSpec, logger: BasaltLogger
    ) -> any MTPDrafterModel {
        guard spec.enabled else { return drafter }
        let outcome = attach(to: drafter, target: target, spec: spec)
        if outcome.report.attached {
            logger.info("Clustered output head attached (\(outcome.report.clusters) clusters, \(outcome.report.probes) probes, reduction=\(outcome.report.reduction), slots=\(outcome.report.slotCount)x\(outcome.report.slotWidth))")
        } else if let reason = outcome.report.reason {
            logger.warn("Clustered output head skipped: \(reason)")
        }
        return outcome.drafter
    }

    static func report(
        for drafter: (any MTPDrafterModel)?, target: any LanguageModel, spec: ClusteredHeadRuntimeSpec
    ) -> ClusteredHeadAttachmentReport {
        guard spec.enabled else { return .skipped(reason: "clustered head is disabled", spec: spec) }
        guard let drafter else { return .skipped(reason: "no compatible MTP drafter loaded", spec: spec) }
        if let wrapped = wrappedHead(from: drafter) {
            let canonical = ClusteredHeadRuntimeSpec.canonicalReduction(spec.reduction) ?? spec.reduction
            return ClusteredHeadAttachmentReport(
                attached: true, reason: nil, vocabSize: wrapped.head.weight.rows, hiddenDimensions: wrapped.head.weight.dimensions,
                clusters: wrapped.head.layout.clusters, probes: wrapped.head.probes, reduction: canonical,
                slotCount: wrapped.head.slotCount, slotWidth: wrapped.head.layout.slotWidth,
                quantized: wrapped.head.weight.scales != nil, headPath: wrapped.resolved.path, consistency: nil
            )
        }
        switch preflightAttachment(drafter: drafter, target: target, spec: spec) {
        case .skip(let report): return report
        case .ready(let resolved, let headWeight, let validated):
            return .skipped(
                reason: "failed to wrap drafter with clustered output head at \(resolved.path)",
                spec: validated, vocabSize: headWeight.rows, hiddenDimensions: headWeight.dimensions,
                quantized: headWeight.scales != nil, headPath: resolved.path
            )
        }
    }

    private static func preflightAttachment(
        drafter: any MTPDrafterModel, target: any LanguageModel, spec: ClusteredHeadRuntimeSpec
    ) -> AttachmentPreflight {
        guard spec.enabled else { return .skip(.skipped(reason: "clustered head is disabled", spec: spec)) }
        let validated: ClusteredHeadRuntimeSpec
        do throws(BasaltError) {
            validated = try spec.validated()
        } catch {
            return .skip(.skipped(reason: error.localizedDescription, spec: spec))
        }
        guard let resolved = ClusteredOutputHead.draftOutputHead(for: drafter, target: target),
              let headWeight = resolved.weight else {
            return .skip(.skipped(reason: "drafter has no compatible stock lm_head or tied embed_tokens", spec: validated))
        }
        let quantized = headWeight.scales != nil
        guard headWeight.rows >= validated.vocabThreshold else {
            return .skip(.skipped(
                reason: "vocabulary size \(headWeight.rows) is below vocabThreshold \(validated.vocabThreshold)",
                spec: validated, vocabSize: headWeight.rows, hiddenDimensions: headWeight.dimensions, quantized: quantized, headPath: resolved.path
            ))
        }
        guard validated.clusters <= headWeight.rows else {
            return .skip(.skipped(
                reason: "cluster count \(validated.clusters) exceeds vocabulary size \(headWeight.rows)",
                spec: validated, vocabSize: headWeight.rows, hiddenDimensions: headWeight.dimensions, quantized: quantized, headPath: resolved.path
            ))
        }
        return .ready(resolved: resolved, weight: headWeight, spec: validated)
    }

    private static func wrappedHead(from drafter: any MTPDrafterModel) -> (resolved: ResolvedOutputHead, head: ClusteredOutputHead)? {
        let pair: (ResolvedOutputHead, Module)? = if let stateful = drafter as? ClusteredHeadStatefulMTPDrafter {
            (stateful.resolved, stateful.draftModule)
        } else if let shared = drafter as? ClusteredHeadSharedKVDrafter {
            (shared.resolved, shared.draftModule)
        } else {
            nil
        }
        guard let (resolved, module) = pair else { return nil }
        if let linear = module as? ClusteredDraftHeadLinear { return (resolved, linear.clusteredHead) }
        if let embedding = module as? ClusteredDraftEmbedding { return (resolved, embedding.clusteredHead) }
        return nil
    }
}

private struct RowConsistency {
    let argMaxMatched: Bool
    let topKMatched: Bool
    let top1InCandidates: Bool
    let topKInCandidates: Int
    let maxLogitDelta: Float
    let maxCandidateLogProbDelta: Float
    let maxFullLogProbDelta: Float
}

private struct ConsistencyAccumulator {
    let rowCount: Int
    let topK: Int
    var exactArgMaxMatches = 0
    var exactTopKMatches = 0
    var top1CandidateHits = 0
    var topKCandidateHits = 0
    var maxLogitDelta: Float = 0
    var maxCandidateLogProbDelta: Float = 0
    var maxFullLogProbDelta: Float = 0

    mutating func record(_ row: RowConsistency) {
        if row.argMaxMatched { exactArgMaxMatches += 1 }
        if row.topKMatched { exactTopKMatches += 1 }
        if row.top1InCandidates { top1CandidateHits += 1 }
        topKCandidateHits += row.topKInCandidates
        maxLogitDelta = max(maxLogitDelta, row.maxLogitDelta)
        maxCandidateLogProbDelta = max(maxCandidateLogProbDelta, row.maxCandidateLogProbDelta)
        maxFullLogProbDelta = max(maxFullLogProbDelta, row.maxFullLogProbDelta)
    }

    func finalize() -> ClusteredHeadConsistencyMetadata {
        let rows = Double(max(1, rowCount))
        return ClusteredHeadConsistencyMetadata(
            rowsEvaluated: rowCount,
            topK: topK,
            exactArgMaxMatches: exactArgMaxMatches,
            exactTopKMatches: exactTopKMatches,
            top1Recall: Double(top1CandidateHits) / rows,
            topKRecall: Double(topKCandidateHits) / Double(max(1, rowCount * topK)),
            maxCandidateLogitDelta: maxLogitDelta,
            maxCandidateLogProbDelta: maxCandidateLogProbDelta,
            maxFullLogProbDelta: maxFullLogProbDelta
        )
    }
}

extension MLXInferenceEngine {
    public var clusteredHeadReport: ClusteredHeadAttachmentReport? {
        modelFacts.clusteredHeadReport
    }

    func recordClusteredHeadOutcome(from loaded: ModelContainer, epoch: ModelEpoch) async {
        let spec = configuration.clusteredHead
        guard spec.enabled else { return }
        let report = await loaded.perform { ClusteredOutputHeadRuntime.report(for: $0.mtpDrafter, target: $0.model, spec: spec) }
        record(.learned(epoch) { $0.clusteredHeadReport = report })
    }

    func recordSkippedClusteredHead(reason: String, epoch: ModelEpoch) {
        guard configuration.clusteredHead.enabled else { return }
        logger.warn(reason)
        let report = ClusteredHeadAttachmentReport.skipped(reason: reason, spec: configuration.clusteredHead)
        record(.learned(epoch) { $0.clusteredHeadReport = report })
    }
}
