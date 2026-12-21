import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct HNetLayerState {
    public var primary: MLXArray?
    public var secondary: MLXArray?
    public var offset: Int

    public init(primary: MLXArray? = nil, secondary: MLXArray? = nil, offset: Int = 0) {
        self.primary = primary
        self.secondary = secondary
        self.offset = offset
    }

    public var keys: MLXArray? { get { primary } set { primary = newValue } }
    public var values: MLXArray? { get { secondary } set { secondary = newValue } }
    public var convState: MLXArray? { get { primary } set { primary = newValue } }
    public var ssmState: MLXArray? { get { secondary } set { secondary = newValue } }

    public func detachedCopy() -> HNetLayerState {
        HNetLayerState(
            primary: primary.map { stopGradient(contiguous($0)) },
            secondary: secondary.map { stopGradient(contiguous($0)) },
            offset: offset
        )
    }
}

public struct HNetStageState {
    public var lastRoutingKey: MLXArray?
    public var lastEMAState: MLXArray?
    public var lastSelectedMainOutput: MLXArray?
    public var tokenOffset: Int
    public var chunkOffset: Int
    public var encoderState: [HNetLayerState]
    public var decoderState: [HNetLayerState]

    public init(encoderLayers: Int, decoderLayers: Int) {
        self.lastRoutingKey = nil
        self.lastEMAState = nil
        self.lastSelectedMainOutput = nil
        self.tokenOffset = 0
        self.chunkOffset = 0
        self.encoderState = Array(repeating: HNetLayerState(), count: Swift.max(0, encoderLayers))
        self.decoderState = Array(repeating: HNetLayerState(), count: Swift.max(0, decoderLayers))
    }

    public func detachedCopy() -> HNetStageState {
        var copy = HNetStageState(encoderLayers: encoderState.count, decoderLayers: decoderState.count)
        copy.lastRoutingKey = lastRoutingKey.map { stopGradient(contiguous($0)) }
        copy.lastEMAState = lastEMAState.map { stopGradient(contiguous($0)) }
        copy.lastSelectedMainOutput = lastSelectedMainOutput.map { stopGradient(contiguous($0)) }
        copy.tokenOffset = tokenOffset
        copy.chunkOffset = chunkOffset
        copy.encoderState = encoderState.map { $0.detachedCopy() }
        copy.decoderState = decoderState.map { $0.detachedCopy() }
        return copy
    }
}

public struct HNetCacheSnapshot {
    public let tokenOffset: Int
    public let stages: [HNetStageState]
    public let trunkState: [HNetLayerState]

    public init(tokenOffset: Int, stages: [HNetStageState], trunkState: [HNetLayerState]) {
        self.tokenOffset = tokenOffset
        self.stages = stages
        self.trunkState = trunkState
    }
}

private struct HNetSnapshotLayout {
    let config: HNetConfiguration
    let batch: Int

    func accepts(_ snapshot: HNetCacheSnapshot) -> Bool {
        guard (try? config.validated()) != nil, snapshot.stages.count == config.stages,
              snapshot.tokenOffset >= 0, Int32(exactly: snapshot.tokenOffset) != nil,
              snapshot.tokenOffset == 0 || batch > 0 else { return false }
        var offset = snapshot.tokenOffset
        for (depth, stage) in snapshot.stages.enumerated() {
            guard stage.tokenOffset == offset, stage.chunkOffset <= offset,
                  stage.chunkOffset >= (offset == 0 ? 0 : 1),
                  validRouting(stage, width: config.dModel[depth]),
                  validLayers(stage.encoderState, config.encoderLayout(at: depth), depth: depth, offset: offset),
                  validLayers(stage.decoderState, config.decoderLayout(at: depth), depth: depth, offset: offset)
            else { return false }
            offset = stage.chunkOffset
        }
        return validLayers(snapshot.trunkState, config.trunkLayout(), depth: config.stages, offset: offset)
    }

    private func validRouting(_ stage: HNetStageState, width: Int) -> Bool {
        let shape = stage.tokenOffset > 0 ? [batch, 1, width] : nil
        return matches(stage.lastRoutingKey, shape) && matches(stage.lastEMAState, shape)
            && matches(stage.lastSelectedMainOutput, shape)
    }

    private func validLayers(
        _ states: [HNetLayerState], _ layout: [HNetLayerSpec], depth: Int, offset: Int
    ) -> Bool {
        var index = 0
        for spec in layout {
            guard spec.count <= states.count - index else { return false }
            for _ in 0 ..< spec.count {
                let state = states[index]
                guard state.offset == offset, validState(state, depth: depth, ssm: spec.isSSM) else { return false }
                index += 1
            }
        }
        return index == states.count
    }

    private func validState(_ state: HNetLayerState, depth: Int, ssm: Bool) -> Bool {
        guard state.offset > 0 else { return state.primary == nil && state.secondary == nil }
        let width = config.dModel[depth]
        let heads = config.numHeads[depth]
        let headDim = width / heads
        if ssm {
            let conv = config.dConv > 1 ? [batch, config.dConv - 1, width] : nil
            return matches(state.convState, conv) && matches(state.ssmState, [batch, 1, heads, headDim])
        }
        let shape = [batch, config.numKVHeads[depth], state.offset, headDim]
        return matches(state.keys, shape) && matches(state.values, shape)
    }

    private func matches(_ tensor: MLXArray?, _ shape: [Int]?) -> Bool {
        guard let shape else { return tensor == nil }
        guard let tensor else { return false }
        return [DType.float16, .bfloat16, .float32].contains(tensor.dtype) && tensor.shape == shape
    }
}

public final class HNetCache: KVCache {
    public let configuration: HNetConfiguration
    public var stages: [HNetStageState]
    public var trunkState: [HNetLayerState]
    public let maxRollbackHistory: Int
    private var history: [HNetCacheSnapshot] = []

    public convenience init(configuration: HNetConfiguration, maxRollbackHistory: Int = 64) throws(BasaltError) {
        self.init(validated: try configuration.validated(), maxRollbackHistory: maxRollbackHistory)
    }

    package init(validated configuration: HNetConfiguration, maxRollbackHistory: Int = 64) {
        self.configuration = configuration
        self.maxRollbackHistory = Swift.max(1, maxRollbackHistory)
        self.stages = Self.makeEmptyStages(configuration)
        let trunkCount = configuration.trunkLayout().reduce(0) { $0 + $1.count }
        self.trunkState = Array(repeating: HNetLayerState(), count: trunkCount)
    }

    public var offset: Int {
        stages.first?.tokenOffset ?? 0
    }

    public var maxSize: Int? { nil }
    public var isTrimmable: Bool { false }
    public func isTrimmable(after _: Int) -> Bool { false }
    public var rollbackPointCount: Int { history.count }

    public func innerState() -> [MLXArray] {
        var arrays: [MLXArray] = []
        for stage in stages {
            if let k = stage.lastRoutingKey { arrays.append(k) }
            if let ema = stage.lastEMAState { arrays.append(ema) }
            if let sel = stage.lastSelectedMainOutput { arrays.append(sel) }
            Self.appendLayerArrays(stage.encoderState, into: &arrays)
            Self.appendLayerArrays(stage.decoderState, into: &arrays)
        }
        Self.appendLayerArrays(trunkState, into: &arrays)
        return arrays
    }

    private static func appendLayerArrays(_ layers: [HNetLayerState], into arrays: inout [MLXArray]) {
        for layer in layers {
            if let a = layer.primary { arrays.append(a) }
            if let b = layer.secondary { arrays.append(b) }
        }
    }

    public var state: [MLXArray] { get { innerState() } set { _ = newValue } }

    public var metaState: [String] {
        get {
            var meta: [String] = [String(offset)]
            for stage in stages {
                meta.append("\(stage.tokenOffset):\(stage.chunkOffset)")
            }
            return meta
        }
        set {
            guard newValue.count >= 1 + stages.count else { return }
            for idx in 0 ..< stages.count {
                let parts = newValue[idx + 1].split(separator: ":")
                if parts.count == 2, let tok = Int(parts[0]), let chk = Int(parts[1]) {
                    stages[idx].tokenOffset = Swift.max(0, tok)
                    stages[idx].chunkOffset = Swift.max(0, chk)
                }
            }
        }
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (keys, values)
    }

    public func makeMask(
        n: Int,
        windowSize: Int?,
        returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n == 1 { return .none }
        if returnArray || (windowSize != nil && n > windowSize!) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    public func copy() -> any KVCache {
        let copied = HNetCache(validated: configuration, maxRollbackHistory: maxRollbackHistory)
        guard copied.applySnapshot(captureSnapshot()) else { return copied }
        copied.history = history.map { snap in
            HNetCacheSnapshot(
                tokenOffset: snap.tokenOffset,
                stages: snap.stages.map { $0.detachedCopy() },
                trunkState: snap.trunkState.map { $0.detachedCopy() }
            )
        }
        return copied
    }
}

extension HNetCache {
    public func captureSnapshot() -> HNetCacheSnapshot {
        HNetCacheSnapshot(
            tokenOffset: offset,
            stages: stages.map { $0.detachedCopy() },
            trunkState: trunkState.map { $0.detachedCopy() }
        )
    }

    public func restore(from snapshot: HNetCacheSnapshot) {
        guard applySnapshot(snapshot) else { return }
        history.removeAll(keepingCapacity: true)
    }

    @discardableResult
    private func applySnapshot(_ snapshot: HNetCacheSnapshot) -> Bool {
        let batch = snapshot.stages.first?.lastRoutingKey?.shape.first ?? 0
        if snapshot.tokenOffset > 0, let currentBatch = stages.first?.lastRoutingKey?.shape.first,
           batch != currentBatch { return false }
        guard HNetSnapshotLayout(config: configuration, batch: batch).accepts(snapshot) else { return false }
        let nextStages = snapshot.stages.map { $0.detachedCopy() }
        let nextTrunk = snapshot.trunkState.map { $0.detachedCopy() }
        stages = nextStages
        trunkState = nextTrunk
        return true
    }

    public func recordRollbackPoint() {
        let snap = captureSnapshot()
        if let last = history.last, last.tokenOffset == snap.tokenOffset {
            history[history.count - 1] = snap
            return
        }
        history.append(snap)
        if history.count > maxRollbackHistory {
            history.removeFirst(history.count - maxRollbackHistory)
        }
    }

    @discardableResult
    public func rollback(toOffset targetOffset: Int) -> Bool {
        guard targetOffset >= 0, targetOffset <= offset else {
            return false
        }
        if targetOffset == offset {
            return true
        }
        if targetOffset == 0 {
            stages = Self.makeEmptyStages(configuration)
            let trunkCount = configuration.trunkLayout().reduce(0) { $0 + $1.count }
            trunkState = Array(repeating: HNetLayerState(), count: trunkCount)
            history.removeAll(keepingCapacity: true)
            return true
        }
        guard let matchIdx = history.lastIndex(where: { $0.tokenOffset == targetOffset }) else {
            return false
        }
        let targetSnap = history[matchIdx]
        guard applySnapshot(targetSnap) else { return false }
        if matchIdx + 1 < history.count {
            history.removeSubrange((matchIdx + 1) ..< history.count)
        }
        return true
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        guard n > 0 else { return 0 }
        let current = offset
        let target = Swift.max(0, current - n)
        guard rollback(toOffset: target) else { return 0 }
        return current - target
    }

    private static func makeEmptyStages(_ config: HNetConfiguration) -> [HNetStageState] {
        (0 ..< config.stages).map { stageIdx in
            let encCount = config.encoderLayout(at: stageIdx).reduce(0) { $0 + $1.count }
            let decCount = config.decoderLayout(at: stageIdx).reduce(0) { $0 + $1.count }
            return HNetStageState(encoderLayers: encCount, decoderLayers: decCount)
        }
    }
}

package enum HNetLayerSlotTarget {
    case encoder(stage: Int, layer: Int)
    case decoder(stage: Int, layer: Int)
    case trunk(layer: Int)
}

package final class HNetAttentionSlotCache: KVCache {
    weak var owner: HNetCache?
    let target: HNetLayerSlotTarget

    init(owner: HNetCache?, target: HNetLayerSlotTarget) {
        self.owner = owner
        self.target = target
    }

    package var offset: Int {
        get { readState()?.offset ?? 0 }
        set {
            guard var st = readState() else { return }
            st.offset = newValue
            writeState(st)
        }
    }

    package var maxSize: Int? { nil }
    package var isTrimmable: Bool { false }
    package func isTrimmable(after positions: Int) -> Bool { false }
    package func innerState() -> [MLXArray] { [] }
    package var state: [MLXArray] { get { [] } set {} }
    package var metaState: [String] { get { [String(offset)] } set {} }

    package func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        guard var st = readState() else { return (keys, values) }
        let nextK = st.keys.map { concatenated([$0, keys], axis: 2) } ?? keys
        let nextV = st.values.map { concatenated([$0, values], axis: 2) } ?? values
        st.keys = nextK
        st.values = nextV
        st.offset = nextK.dim(2)
        writeState(st)
        return (nextK, nextV)
    }

    @discardableResult
    package func trim(_ n: Int) -> Int { 0 }

    package func makeMask(
        n: Int,
        windowSize: Int?,
        returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n == 1 { return .none }
        if returnArray || (windowSize != nil && n > windowSize!) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    package func copy() -> any KVCache {
        HNetAttentionSlotCache(owner: owner, target: target)
    }

    private func readState() -> HNetLayerState? {
        guard let owner else { return nil }
        switch target {
        case .encoder(let stage, let layer): return owner.stages[stage].encoderState[layer]
        case .decoder(let stage, let layer): return owner.stages[stage].decoderState[layer]
        case .trunk(let layer): return owner.trunkState[layer]
        }
    }

    private func writeState(_ newState: HNetLayerState) {
        guard let owner else { return }
        switch target {
        case .encoder(let stage, let layer): owner.stages[stage].encoderState[layer] = newState
        case .decoder(let stage, let layer): owner.stages[stage].decoderState[layer] = newState
        case .trunk(let layer): owner.trunkState[layer] = newState
        }
    }
}

extension Array where Element == any KVCache {
    public var hnetCache: HNetCache? {
        count == 1 ? (first as? HNetCache) : nil
    }

    public func captureHNetSnapshot() -> HNetCacheSnapshot? {
        hnetCache?.captureSnapshot()
    }

    public func restoreHNetSnapshot(_ snapshot: HNetCacheSnapshot) {
        hnetCache?.restore(from: snapshot)
    }

    @discardableResult
    public func rollbackHNetCache(toOffset targetOffset: Int) -> Bool {
        hnetCache?.rollback(toOffset: targetOffset) ?? false
    }
}
