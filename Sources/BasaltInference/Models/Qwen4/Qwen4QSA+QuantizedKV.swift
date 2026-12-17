import Foundation
import MLX
import MLXLMCommon

public enum Qwen4QSAKVQuantMode: String, Sendable, CaseIterable {
    case fp16
    case k8v8
    case k8v4
    case fwhtK4V4

    public static func recommended(maxCells: Int, preferK4: Bool = false) -> Qwen4QSAKVQuantMode {
        if preferK4 { return .fwhtK4V4 }
        if maxCells >= 200_000 { return .k8v4 }
        return .fp16
    }

    package var rawModeID: Int {
        switch self {
        case .fp16: 0
        case .k8v8: 1
        case .k8v4: 2
        case .fwhtK4V4: 3
        }
    }

    package var kGroupSize: Int {
        switch self {
        case .fp16: 1
        case .k8v8, .k8v4: 64
        case .fwhtK4V4: 32
        }
    }

    package var vGroupSize: Int {
        switch self {
        case .fp16: 1
        case .k8v8, .k8v4: 64
        case .fwhtK4V4: 32
        }
    }

    package var isK4Bit: Bool { self == .fwhtK4V4 }
    package var isV4Bit: Bool { self == .k8v4 || self == .fwhtK4V4 }
}

package struct Qwen4QuantizedKVStorage {
    package let mode: Qwen4QSAKVQuantMode
    package var kCodes: MLXArray?
    package var kScales: MLXArray?
    package var vCodes: MLXArray?
    package var vScales: MLXArray?
    package var length: Int = 0
    package var capacity: Int = 0

    package init(mode: Qwen4QSAKVQuantMode) {
        self.mode = mode
    }

    package mutating func append(keys: MLXArray, values: MLXArray) -> Bool {
        guard let q = Qwen4QSAMetalKernel.quantizeKV(keys: keys, values: values, mode: mode) else {
            return false
        }
        let step = keys.dim(2)
        let prev = length
        let nextLen = prev + step
        if kCodes == nil || nextLen > capacity {
            growCapacity(to: nextLen, sample: q)
        }
        kCodes![0..., 0..., prev ..< nextLen, 0...] = q.kCodes
        kScales![0..., 0..., prev ..< nextLen, 0...] = q.kScales
        vCodes![0..., 0..., prev ..< nextLen, 0...] = q.vCodes
        vScales![0..., 0..., prev ..< nextLen, 0...] = q.vScales
        length = nextLen
        return true
    }

    package func activeArrays() -> Qwen4QuantizedKVSlice? {
        guard let kc = kCodes, let ks = kScales, let vc = vCodes, let vs = vScales, length > 0 else {
            return nil
        }
        if length == capacity {
            return Qwen4QuantizedKVSlice(kCodes: kc, kScales: ks, vCodes: vc, vScales: vs)
        }
        return Qwen4QuantizedKVSlice(
            kCodes: kc[0..., 0..., ..<length, 0...],
            kScales: ks[0..., 0..., ..<length, 0...],
            vCodes: vc[0..., 0..., ..<length, 0...],
            vScales: vs[0..., 0..., ..<length, 0...]
        )
    }

    package func dequantized(outDType: DType) -> (keys: MLXArray, values: MLXArray)? {
        guard let slice = activeArrays() else { return nil }
        return Qwen4QSAMetalKernel.dequantizeKV(slice, mode: mode, outDType: outDType)
    }

    package mutating func trim(_ n: Int) -> Int {
        guard n > 0 else { return 0 }
        let removed = min(n, length)
        length -= removed
        return removed
    }

    package func copy() -> Qwen4QuantizedKVStorage {
        var cloned = Qwen4QuantizedKVStorage(mode: mode)
        cloned.length = length
        cloned.capacity = length
        if let active = activeArrays() {
            cloned.kCodes = contiguous(active.kCodes)
            cloned.kScales = contiguous(active.kScales)
            cloned.vCodes = contiguous(active.vCodes)
            cloned.vScales = contiguous(active.vScales)
        }
        return cloned
    }

    package func innerState() -> [MLXArray] {
        guard let active = activeArrays() else { return [] }
        return [active.kCodes, active.kScales, active.vCodes, active.vScales]
    }

    private mutating func growCapacity(to minLength: Int, sample: Qwen4QuantizedKVSlice) {
        let step = 256
        let newCap = max(minLength, max(capacity * 2, ((minLength + step - 1) / step) * step))
        let b = sample.kCodes.dim(0)
        let kvH = sample.kCodes.dim(1)
        let newKC = MLXArray.zeros([b, kvH, newCap, sample.kCodes.dim(3)], dtype: sample.kCodes.dtype)
        let newKS = MLXArray.zeros([b, kvH, newCap, sample.kScales.dim(3)], dtype: sample.kScales.dtype)
        let newVC = MLXArray.zeros([b, kvH, newCap, sample.vCodes.dim(3)], dtype: sample.vCodes.dtype)
        let newVS = MLXArray.zeros([b, kvH, newCap, sample.vScales.dim(3)], dtype: sample.vScales.dtype)
        if length > 0, let cur = activeArrays() {
            newKC[0..., 0..., ..<length, 0...] = cur.kCodes
            newKS[0..., 0..., ..<length, 0...] = cur.kScales
            newVC[0..., 0..., ..<length, 0...] = cur.vCodes
            newVS[0..., 0..., ..<length, 0...] = cur.vScales
        }
        kCodes = newKC
        kScales = newKS
        vCodes = newVC
        vScales = newVS
        capacity = newCap
    }
}

package struct Qwen4QuantizedKVSlice {
    package let kCodes: MLXArray
    package let kScales: MLXArray
    package let vCodes: MLXArray
    package let vScales: MLXArray
}

extension Qwen4QSACache {
    func updateQuantized(keys: MLXArray, values: MLXArray) -> Bool {
        if quantKV == nil {
            quantKV = Qwen4QuantizedKVStorage(mode: kvQuantMode)
        }
        guard quantKV?.append(keys: keys, values: values) == true else {
            return false
        }
        offset = quantKV?.length ?? 0
        return true
    }

    func dequantizedKV(outDType: DType) -> (keys: MLXArray, values: MLXArray)? {
        quantKV?.dequantized(outDType: outDType)
    }

    func copyStorage(into cloned: Qwen4QSACache, kv: KVCacheSimple, clonedKV: KVCacheSimple) {
        let kvState = kv.state
        if !kvState.isEmpty {
            clonedKV.state = kvState.map { contiguous($0) }
        }
        cloned.quantKV = quantKV?.copy()
        cloned.offset = kvQuantMode != .fp16 ? (cloned.quantKV?.length ?? 0) : clonedKV.offset
        cloned.compressedKeys = compressedKeys?[.ellipsis]
        cloned.tailKeys = tailKeys?[.ellipsis]
        cloned.tailCos = tailCos?[.ellipsis]
        cloned.tailSin = tailSin?[.ellipsis]
        cloned.pleHistory = pleHistory
    }
}
