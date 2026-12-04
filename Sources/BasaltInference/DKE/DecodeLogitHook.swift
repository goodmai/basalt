import Foundation
import MLX
import MLXLMCommon

public protocol DecodeHiddenObserver: AnyObject {
    var observedLayer: Int { get }
    func observeResidual(_ hidden: MLXArray)
}

public enum DecodeHookPlacement: Sendable, Equatable {
    case rawLogits
    case postPenalty
}

public protocol DecodeLogitHook: LogitProcessor {
    var hiddenObserver: (any DecodeHiddenObserver)? { get }
    var bypassesStochasticFilters: Bool { get }
    var hookPlacement: DecodeHookPlacement { get }
    mutating func prefetchTokens(_ tokens: Span<UInt32>)
}

extension DecodeLogitHook {
    public var bypassesStochasticFilters: Bool { false }
    public var hookPlacement: DecodeHookPlacement { .postPenalty }
}

private enum BasaltForwardProbeSlot {
    static let key = "basalt.inference.currentForwardProbe"

    static var current: (any ForwardProbe)? {
        Thread.current.threadDictionary[key] as? any ForwardProbe
    }

    static func withValue<R>(_ probe: (any ForwardProbe)?, _ body: () throws -> R) rethrows -> R {
        let dict = Thread.current.threadDictionary
        let previous = dict[key]
        if probe == nil && previous == nil {
            return try body()
        }
        if let probe {
            dict[key] = probe
        } else {
            dict.removeObject(forKey: key)
        }
        defer {
            if let previous {
                dict[key] = previous
            } else {
                dict.removeObject(forKey: key)
            }
        }
        return try body()
    }
}

package func withBasaltForwardProbe<R>(_ probe: (any ForwardProbe)?, _ body: () throws -> R) rethrows -> R {
    try BasaltForwardProbeSlot.withValue(probe) {
        try withForwardProbe(probe, body)
    }
}

package var currentBasaltForwardProbe: (any ForwardProbe)? {
    BasaltForwardProbeSlot.current
}

final class DecodeForwardProbe: ForwardProbe {
    private let base: (any ForwardProbe)?
    private let observersByLayer: [Int: [any DecodeHiddenObserver]]

    init(base: (any ForwardProbe)?, observers: [any DecodeHiddenObserver]) {
        self.base = base
        var grouped: [Int: [any DecodeHiddenObserver]] = [:]
        for observer in observers {
            grouped[observer.observedLayer, default: []].append(observer)
        }
        self.observersByLayer = grouped
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        let current = base?.residual(layer: layer, hidden) ?? hidden
        if let observers = observersByLayer[layer] {
            let observed = current.ndim == 3 && current.dim(1) > 1
                ? current[0..., (current.dim(1) - 1)..., 0...]
                : current
            for observer in observers {
                observer.observeResidual(observed)
            }
        }
        return current
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {
        base?.attentionWeights(layer: layer, weights)
    }

    func wantsAttention(layer: Int) -> Bool {
        base?.wantsAttention(layer: layer) ?? false
    }

    func headMask(layer: Int) -> MLXArray? {
        base?.headMask(layer: layer)
    }

    func routerLogits(layer: Int, _ logits: MLXArray) {
        base?.routerLogits(layer: layer, logits)
    }

    func expertMask(layer: Int) -> MLXArray? {
        base?.expertMask(layer: layer)
    }

    func headOutputs(layer: Int, _ perHead: MLXArray) {
        base?.headOutputs(layer: layer, perHead)
    }

    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        base?.routerTopK(layer: layer, indices: indices, gates: gates)
    }
}

struct BatchRowProbeInput {
    let base: (any ForwardProbe)?
    let observers: [any DecodeHiddenObserver]
}

final class BatchDecodeForwardProbe: ForwardProbe {
    private let rowBases: [(row: Int, probe: any ForwardProbe)]
    private let observersByLayer: [Int: [(row: Int, observer: any DecodeHiddenObserver)]]
    private let rowCount: Int

    init(
        rowCount: Int,
        rowBases: [(row: Int, probe: any ForwardProbe)],
        observersByLayer: [Int: [(row: Int, observer: any DecodeHiddenObserver)]]
    ) {
        self.rowCount = rowCount
        self.rowBases = rowBases
        self.observersByLayer = observersByLayer
    }

    static func make(rows: [BatchRowProbeInput]) -> BatchDecodeForwardProbe? {
        var bases: [(row: Int, probe: any ForwardProbe)] = []
        var grouped: [Int: [(row: Int, observer: any DecodeHiddenObserver)]] = [:]
        for (index, row) in rows.enumerated() {
            if let base = row.base {
                bases.append((index, base))
            }
            for observer in row.observers {
                grouped[observer.observedLayer, default: []].append((index, observer))
            }
        }
        guard !bases.isEmpty || !grouped.isEmpty else { return nil }
        return BatchDecodeForwardProbe(rowCount: rows.count, rowBases: bases, observersByLayer: grouped)
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        let canSlice = hidden.ndim >= 1 && hidden.dim(0) == rowCount
        var current = hidden
        if !rowBases.isEmpty {
            current = applyRowBases(layer: layer, hidden: current, canSlice: canSlice)
        }
        if canSlice, let targets = observersByLayer[layer] {
            for (row, observer) in targets {
                let slice = current[row ..< row + 1]
                let observed = slice.ndim == 3 && slice.dim(1) > 1
                    ? slice[0..., (slice.dim(1) - 1)..., 0...]
                    : slice
                observer.observeResidual(observed)
            }
        }
        return current
    }

    private func applyRowBases(layer: Int, hidden: MLXArray, canSlice: Bool) -> MLXArray {
        if rowBases.count == rowCount, rowBases.allSatisfy({ $0.probe === rowBases[0].probe }) {
            return rowBases[0].probe.residual(layer: layer, hidden)
        }
        guard canSlice else { return hidden }
        var baseMap: [Int: any ForwardProbe] = [:]
        for entry in rowBases { baseMap[entry.row] = entry.probe }
        let slices = (0 ..< rowCount).map { row -> MLXArray in
            let slice = hidden[row ..< row + 1]
            return baseMap[row]?.residual(layer: layer, slice) ?? slice
        }
        return concatenated(slices, axis: 0)
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {
        for entry in rowBases { entry.probe.attentionWeights(layer: layer, weights) }
    }

    func wantsAttention(layer: Int) -> Bool {
        rowBases.contains { $0.probe.wantsAttention(layer: layer) }
    }

    func headMask(layer: Int) -> MLXArray? {
        rowBases.first?.probe.headMask(layer: layer)
    }

    func routerLogits(layer: Int, _ logits: MLXArray) {
        for entry in rowBases { entry.probe.routerLogits(layer: layer, logits) }
    }

    func expertMask(layer: Int) -> MLXArray? {
        rowBases.first?.probe.expertMask(layer: layer)
    }

    func headOutputs(layer: Int, _ perHead: MLXArray) {
        for entry in rowBases { entry.probe.headOutputs(layer: layer, perHead) }
    }

    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        for entry in rowBases { entry.probe.routerTopK(layer: layer, indices: indices, gates: gates) }
    }
}

enum DecodeHookPipeline {
    static func hasHooks(_ processor: (any LogitProcessor)?) -> Bool {
        switch processor {
        case let anchored as PromptAnchoredProcessor:
            anchored.chain.hasDecodeHook
        case let chain as LogitProcessorChain:
            chain.hasDecodeHook
        case is any DecodeLogitHook:
            true
        default:
            false
        }
    }

    static func observers(in processor: (any LogitProcessor)?) -> [any DecodeHiddenObserver] {
        switch processor {
        case let anchored as PromptAnchoredProcessor:
            anchored.chain.hiddenObservers
        case let chain as LogitProcessorChain:
            chain.hiddenObservers
        case let hook as any DecodeLogitHook:
            hook.hiddenObserver.map { [$0] } ?? []
        default:
            []
        }
    }

    static func makeProbe(base: (any ForwardProbe)?, processor: (any LogitProcessor)?) -> (any ForwardProbe)? {
        let found = observers(in: processor)
        guard !found.isEmpty else { return base }
        return DecodeForwardProbe(base: base, observers: found)
    }

    static func prefetch(_ processor: inout (any LogitProcessor)?, tokens: Span<UInt32>) {
        if var anchored = processor as? PromptAnchoredProcessor {
            anchored.prefetchTokens(tokens)
            processor = anchored
        } else if var chain = processor as? LogitProcessorChain {
            chain.prefetchTokens(tokens)
            processor = chain
        } else if var hook = processor as? any DecodeLogitHook {
            hook.prefetchTokens(tokens)
            processor = hook
        }
    }

    static func prefetchPrompt(_ processor: inout (any LogitProcessor)?, promptTokens: MLXArray) {
        guard hasHooks(processor) else { return }
        if var anchored = processor as? PromptAnchoredProcessor {
            let empty: [UInt32] = []
            anchored.prefetchTokens(empty.span)
            processor = anchored
            return
        }
        let ids = promptTokens.asType(.uint32).asArray(UInt32.self)
        prefetch(&processor, tokens: ids.span)
    }

    static func prefetchSingle(_ processor: inout (any LogitProcessor)?, token: Int) {
        guard hasHooks(processor) else { return }
        let single: InlineArray<1, UInt32> = [UInt32(clamping: token)]
        prefetch(&processor, tokens: single.span)
    }

    static func prefetchTokens(_ processor: inout (any LogitProcessor)?, tokens: [Int]) {
        guard hasHooks(processor), !tokens.isEmpty else { return }
        let ids = tokens.map { UInt32(clamping: $0) }
        prefetch(&processor, tokens: ids.span)
    }

    static func prefetchDraft(_ processor: inout (any LogitProcessor)?, last: Int, draft: [Int]) -> [Int] {
        let fed = [last] + draft
        prefetchTokens(&processor, tokens: fed)
        return fed
    }

    static func forwardWithProbe(
        model: any LanguageModel,
        tokens: MLXArray,
        cache: [any KVCache]?,
        state: inout LMOutput.State?,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        if let probe, state == nil, let probable = model as? any BasaltProbableModel {
            return probable.forwardWithProbe(tokens, cache: cache, probe: probe)
        }
        return withBasaltForwardProbe(probe) {
            let out = model(LMInput.Text(tokens: tokens), cache: cache, state: state)
            state = out.state
            return out.logits
        }
    }
}
