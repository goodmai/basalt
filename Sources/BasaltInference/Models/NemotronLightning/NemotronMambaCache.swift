import Foundation
import MLX
import MLXLMCommon

public final class NemotronMambaCache: KVCache {
    public static let maximumRewind = 16

    private struct Checkpoint {
        let convState: MLXArray?
        let recurrentState: MLXArray?
        let offset: Int
    }

    package let inner: MambaCache
    private var checkpoints: [Checkpoint] = []
    private var rewindArmed = false
    private var roundWritten = 0

    public init(wrapping inner: MambaCache = MambaCache()) {
        self.inner = inner
    }

    public var offset: Int {
        get { inner.offset }
        set { inner.offset = newValue }
    }

    public var maxSize: Int? { nil }

    public var isTrimmable: Bool {
        checkpoints.count > 1
    }

    public func canTrimNow(_ n: Int) -> Bool {
        n > 0 && checkpoints.count > n
    }

    public func isTrimmable(after positions: Int) -> Bool {
        if positions == 0 { return true }
        guard rewindArmed, !checkpoints.isEmpty, positions > 0, roundWritten <= Self.maximumRewind else {
            return false
        }
        return positions <= Self.maximumRewind - roundWritten && makeSSMMask(N: 1) == nil
    }

    package var isRewindArmed: Bool {
        rewindArmed
    }

    package var armedWrittenCount: Int {
        roundWritten
    }

    package var hasCheckpoints: Bool {
        !checkpoints.isEmpty
    }

    package var checkpointCount: Int {
        checkpoints.count
    }

    public subscript(_ index: Int) -> MLXArray? {
        get { inner[index] }
        set { inner[index] = newValue }
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (keys, values)
    }

    public func innerState() -> [MLXArray] {
        inner.innerState()
    }

    public var state: [MLXArray] {
        get { inner.state }
        set {
            inner.state = newValue
            disarmRewind()
        }
    }

    public var metaState: [String] {
        get { inner.metaState }
        set {
            if newValue.count == 1, let parsed = Int(newValue[0]) {
                inner.offset = parsed
            }
        }
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        .none
    }

    package func makeSSMMask(N: Int) -> MLXArray? {
        inner.makeMask(N: N)
    }

    public func prepare(lengths: [Int]?) {
        inner.prepare(lengths: lengths)
    }

    public func prepare(lengths: MLXArray?) {
        inner.prepare(lengths: lengths)
    }

    public func finalize() {
        inner.finalize()
    }

    public func copy() -> any KVCache {
        let copiedInner = (inner.copy() as? MambaCache) ?? MambaCache()
        copiedInner.offset = inner.offset
        return NemotronMambaCache(wrapping: copiedInner)
    }

    public func armRewind() {
        rewindArmed = true
        roundWritten = 0
        checkpoints.removeAll(keepingCapacity: true)
        pushCheckpoint()
    }

    public func disarmRewind() {
        rewindArmed = false
        roundWritten = 0
        checkpoints.removeAll(keepingCapacity: true)
    }

    package func canAcceptArmedWrite(_ count: Int) -> Bool {
        guard rewindArmed, !checkpoints.isEmpty, count > 0, roundWritten <= Self.maximumRewind else {
            return false
        }
        return count <= Self.maximumRewind - roundWritten && makeSSMMask(N: 1) == nil
    }

    package func recordArmedStep() {
        inner.offset += 1
        roundWritten += 1
        pushCheckpoint()
    }

    package func recordArmedSteps(convStates: [MLXArray], recurrentStates: [MLXArray]) {
        let steps = min(convStates.count, recurrentStates.count)
        guard steps > 0 else { return }
        for idx in 0 ..< steps {
            let conv = contiguous(convStates[idx])
            let ssm = contiguous(recurrentStates[idx])
            inner[0] = conv
            inner[1] = ssm
            inner.offset += 1
            roundWritten += 1
            pushCheckpoint()
        }
    }

    private func pushCheckpoint() {
        checkpoints.append(Checkpoint(
            convState: inner[0].map { contiguous($0) },
            recurrentState: inner[1].map { contiguous($0) },
            offset: inner.offset
        ))
        let limit = Self.maximumRewind + 1
        if checkpoints.count > limit {
            checkpoints.removeFirst(checkpoints.count - limit)
        }
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        guard canTrimNow(n) else { return 0 }
        checkpoints.removeLast(n)
        guard let restored = checkpoints.last else { return 0 }
        inner[0] = restored.convState
        inner[1] = restored.recurrentState
        inner.offset = restored.offset
        if rewindArmed {
            roundWritten = max(0, roundWritten - n)
        }
        return n
    }
}
