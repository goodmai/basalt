import Foundation
import MLX
import MLXLMCommon

public final class Inkling2ZeroWrapSWACache: KVCache {
    public let window: Int
    public let useFP8: Bool
    private var ringK: MLXArray?
    private var ringV: MLXArray?
    public private(set) var offset: Int = 0
    public private(set) var firstPosition: Int = 0
    public private(set) var lastKeyStart: Int = 0
    public private(set) var ringCommitCount: Int = 0
    private var storedDType: DType = .float16

    public init(window: Int, useFP8: Bool = false) {
        self.window = max(1, window)
        self.useFP8 = useFP8
    }

    public var maxSize: Int? { window }
    public var isTrimmable: Bool { firstPosition == 0 }
    public func isTrimmable(after positions: Int) -> Bool {
        firstPosition == 0 && offset >= 0 && offset <= window
            && positions >= 0 && positions <= window - offset
    }

    public func innerState() -> [MLXArray] {
        [ringK, ringV].compactMap { $0 }
    }

    public var state: [MLXArray] {
        get { [ringK, ringV].compactMap { $0 } }
        set {
            guard newValue.count == 2,
                  let (k, v) = validatedStatePair(newValue[0], newValue[1]) else {
                resetToEmpty()
                return
            }
            (ringK, ringV) = (k, v)
            if !useFP8 { storedDType = k.dtype }
            let held = k.dim(2)
            if offset < held || offset >= Int(Int32.max) {
                offset = held
                firstPosition = 0
                lastKeyStart = 0
            } else {
                firstPosition = offset - held
                lastKeyStart = firstPosition
            }
        }
    }

    public var metaState: [String] {
        get { [String(offset), String(firstPosition)] }
        set {
            guard newValue.count == 2,
                  let stored = Int(newValue[0]),
                  let first = Int(newValue[1]) else { return }
            let held = ringK?.dim(2) ?? 0
            guard stored >= 0, first >= 0, first <= stored,
                  stored - first == held,
                  stored < Int(Int32.max) else { return }
            (offset, firstPosition, lastKeyStart) = (stored, first, first)
        }
    }

    func updateEncoded(keys newKeys: MLXArray, values newValues: MLXArray) -> Inkling2FP8KVSnapshot {
        storedDType = newKeys.dtype
        let length = newKeys.dim(2)
        guard let nextOffset = checkedNextOffset(adding: length) else {
            let heldK = ringK ?? MLXArray.zeros(newKeys.shape, dtype: .uint8)
            let heldV = ringV ?? MLXArray.zeros(newValues.shape, dtype: .uint8)
            return Inkling2FP8KVSnapshot(
                kCodes: heldK, vCodes: heldV,
                kScales: nil, vScales: nil,
                keyLength: ringK?.dim(2) ?? 0, kvStride: heldK.dim(2),
                scaleBlockSize: 1, keyStart: firstPosition, dtype: storedDType
            )
        }
        let encK = Inkling2FP8Codec.encode(newKeys)
        let encV = Inkling2FP8Codec.encode(newValues)
        let tailCount = min(window - 1, ringK?.dim(2) ?? 0)
        let prefixStart = (ringK?.dim(2) ?? 0) - tailCount
        let linearK: MLXArray
        let linearV: MLXArray
        if let rk = ringK, let rv = ringV, tailCount > 0 {
            linearK = contiguous(concatenated([rk[0..., 0..., prefixStart..., 0...], encK], axis: 2))
            linearV = contiguous(concatenated([rv[0..., 0..., prefixStart..., 0...], encV], axis: 2))
        } else {
            linearK = contiguous(encK)
            linearV = contiguous(encV)
        }
        lastKeyStart = offset - tailCount
        offset = nextOffset
        commitStoredTail(storeK: encK, storeV: encV, length: length)
        return Inkling2FP8KVSnapshot(
            kCodes: linearK, vCodes: linearV,
            kScales: nil, vScales: nil,
            keyLength: linearK.dim(2), kvStride: linearK.dim(2),
            scaleBlockSize: 1, keyStart: lastKeyStart, dtype: storedDType
        )
    }

    public func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        if useFP8 {
            return Inkling2FP8KVCache.decodeSnapshot(updateEncoded(keys: newKeys, values: newValues))
        }
        storedDType = newKeys.dtype
        let length = newKeys.dim(2)
        guard let nextOffset = checkedNextOffset(adding: length) else {
            return (ringK ?? newKeys, ringV ?? newValues)
        }
        let tailCount = min(window - 1, ringK?.dim(2) ?? 0)
        let prefixStart = (ringK?.dim(2) ?? 0) - tailCount
        let linearK: MLXArray
        let linearV: MLXArray
        if let rk = ringK, let rv = ringV, tailCount > 0 {
            linearK = concatenated([rk[0..., 0..., prefixStart..., 0...], newKeys], axis: 2)
            linearV = concatenated([rv[0..., 0..., prefixStart..., 0...], newValues], axis: 2)
        } else {
            linearK = newKeys
            linearV = newValues
        }
        lastKeyStart = offset - tailCount
        offset = nextOffset
        commitStoredTail(storeK: newKeys, storeV: newValues, length: length)
        return (linearK, linearV)
    }
}

extension Inkling2ZeroWrapSWACache {
    private func resetToEmpty() {
        (ringK, ringV, offset, firstPosition, lastKeyStart) = (nil, nil, 0, 0, 0)
    }

    private func validatedStatePair(_ k: MLXArray, _ v: MLXArray) -> (MLXArray, MLXArray)? {
        guard k.ndim == 4, v.ndim == 4, k.shape == v.shape,
              k.dim(0) > 0, k.dim(1) > 0, k.dim(2) > 0, k.dim(2) <= window, k.dim(3) > 0 else {
            return nil
        }
        if useFP8 {
            guard k.dtype == .uint8, v.dtype == .uint8 else { return nil }
        } else {
            guard k.dtype == v.dtype,
                  k.dtype == .float16 || k.dtype == .bfloat16 || k.dtype == .float32 else { return nil }
        }
        return (k, v)
    }

    private func checkedNextOffset(adding length: Int) -> Int? {
        guard length >= 0 else { return nil }
        let (next, overflow) = offset.addingReportingOverflow(length)
        guard !overflow, next >= 0, next <= Int(Int32.max) else { return nil }
        return next
    }

    private func commitStoredTail(storeK: MLXArray, storeV: MLXArray, length: Int) {
        if length >= window {
            let keepStart = length - window
            ringK = contiguous(storeK[0..., 0..., keepStart..., 0...])
            ringV = contiguous(storeV[0..., 0..., keepStart..., 0...])
            firstPosition = offset - window
            ringCommitCount += window
            return
        }
        let combinedK = ringK.map { concatenated([$0, storeK], axis: 2) } ?? storeK
        let combinedV = ringV.map { concatenated([$0, storeV], axis: 2) } ?? storeV
        let held = combinedK.dim(2)
        if held > window {
            let keepStart = held - window
            ringK = contiguous(combinedK[0..., 0..., keepStart..., 0...])
            ringV = contiguous(combinedV[0..., 0..., keepStart..., 0...])
            firstPosition = offset - window
        } else {
            ringK = combinedK
            ringV = combinedV
        }
        ringCommitCount += length
    }

    public func trim(_ n: Int) -> Int {
        guard n > 0, let rk = ringK, let rv = ringV else { return 0 }
        let removable = firstPosition == 0 ? min(n, rk.dim(2)) : min(n, max(0, rk.dim(2) - (window - 1)))
        let remaining = rk.dim(2) - removable
        if remaining == 0 {
            ringK = nil
            ringV = nil
            lastKeyStart = firstPosition
        } else {
            ringK = rk[0..., 0..., ..<remaining, 0...]
            ringV = rv[0..., 0..., ..<remaining, 0...]
        }
        offset -= removable
        return removable
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        n > 1 ? .causal : .none
    }

    public func copy() -> any KVCache {
        let copied = Inkling2ZeroWrapSWACache(window: window, useFP8: useFP8)
        copied.ringK = ringK
        copied.ringV = ringV
        copied.offset = offset
        copied.firstPosition = firstPosition
        copied.lastKeyStart = lastKeyStart
        copied.ringCommitCount = ringCommitCount
        copied.storedDType = storedDType
        return copied
    }
}
