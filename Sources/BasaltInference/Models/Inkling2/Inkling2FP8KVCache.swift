import Foundation
import MLX
import MLXLMCommon

public enum Inkling2KVMode: String, Codable, Sendable, CaseIterable {
    case auto
    case fp16
    case fp8
    case k8v8
    case k8v4
}

public struct Inkling2KVAutoInput: Sendable, Equatable {
    public var parallel: Int
    public var vramBytes: UInt64
    public var hasFP8: Bool
    public var fp8ByDefault: Bool
    public var fp8FromSlots: Int
    public var fp8SlotsCardCap: UInt64

    public init(
        parallel: Int = 1,
        vramBytes: UInt64 = 0,
        hasFP8: Bool = true,
        fp8ByDefault: Bool = false,
        fp8FromSlots: Int = 0,
        fp8SlotsCardCap: UInt64 = 0
    ) {
        self.parallel = parallel
        self.vramBytes = vramBytes
        self.hasFP8 = hasFP8
        self.fp8ByDefault = fp8ByDefault
        self.fp8FromSlots = fp8FromSlots
        self.fp8SlotsCardCap = fp8SlotsCardCap
    }

    public static let metalDefault = Inkling2KVAutoInput(
        parallel: 1, vramBytes: 0, hasFP8: true, fp8ByDefault: false, fp8FromSlots: 0, fp8SlotsCardCap: 0
    )
}

public enum Inkling2KVAutoRule {
    public static func resolve(_ input: Inkling2KVAutoInput) -> (kind: Inkling2KVMode, reason: String) {
        guard input.hasFP8 else {
            return (.fp16, "FP8 K/V is not available on this backend")
        }
        if input.fp8ByDefault {
            return (.fp8, "default")
        }
        if input.fp8FromSlots > 0,
           input.parallel >= input.fp8FromSlots,
           input.fp8SlotsCardCap == 0 || input.vramBytes == 0 || input.vramBytes <= input.fp8SlotsCardCap
        {
            return (.fp8, "--parallel \(input.parallel) >= \(input.fp8FromSlots)")
        }
        return (.fp16, "FP16 is the default of this backend")
    }

    public static func choiceLine(backend: String, kind: Inkling2KVMode, given: Bool, reason: String) -> String {
        let suffix = given ? "(--kv given)" : "(auto: \(reason))"
        return "[kv] \(backend): K/V cache \(kind.rawValue) \(suffix)"
    }
}

private let fp8KernelHeader = """
    #include <metal_math>

    static inline uchar ink2_f32_to_e4m3(float x) {
        const uint u = as_type<uint>(x);
        const uint sign = (u >> 24) & 0x80u;
        const float ax = fabs(x);
        if (!(ax > 0.0f)) return uchar(sign);
        if (ax >= 448.0f) return uchar(sign | 0x7Eu);
        if (ax < 0.015625f) {
            const uint m = min(7u, uint(rint(ax * 512.0f)));
            return uchar(sign | m);
        }
        const uint ua = as_type<uint>(ax);
        int exp = int((ua >> 23) & 0xFFu) - 120;
        uint frac = ua & 0x7FFFFFu;
        uint man = frac >> 20;
        uint rem = frac & 0xFFFFFu;
        if (rem > 0x80000u || (rem == 0x80000u && (man & 1u))) {
            ++man;
            if (man >= 8u) { man = 0u; ++exp; }
        }
        if (exp >= 15 && man >= 7u) return uchar(sign | 0x7Eu);
        if (exp <= 0) return uchar(sign);
        return uchar(sign | (uint(exp) << 3) | man);
    }

    static inline float ink2_e4m3_to_f32(uint c) {
        const uint mag = c & 0x7Fu;
        if (mag == 0x7Fu) return 0.0f;
        const uint exp = mag >> 3;
        const uint man = mag & 7u;
        const float v = (exp == 0u) ? (float(man) * (1.0f / 512.0f))
                                    : as_type<float>(((exp + 120u) << 23) | (man << 20));
        return (c & 0x80u) ? -v : v;
    }
    """

private let ink2EncodeE4M3Kernel = MLXFast.metalKernel(
    name: "ink2_encode_e4m3",
    inputNames: ["x"],
    outputNames: ["codes"],
    source: """
        const uint tid = uint(thread_position_in_grid.x);
        if (tid >= uint(N)) { return; }
        codes[tid] = ink2_f32_to_e4m3(float(x[tid]));
        """,
    header: fp8KernelHeader
)

private let ink2DecodeE4M3Kernel = MLXFast.metalKernel(
    name: "ink2_decode_e4m3",
    inputNames: ["codes"],
    outputNames: ["out"],
    source: """
        const uint tid = uint(thread_position_in_grid.x);
        if (tid >= uint(N)) { return; }
        out[tid] = T(ink2_e4m3_to_f32(uint(codes[tid])));
        """,
    header: fp8KernelHeader
)

public enum Inkling2FP8Codec {
    public static func encodeScalar(_ x: Float) -> UInt8 {
        let sign = UInt8((x.bitPattern >> 24) & 0x80)
        let ax = abs(x)
        if !(ax > 0) { return sign }
        if ax >= 448.0 { return sign | 0x7E }
        if ax < 0.015625 {
            let m = min(7, Int((ax * 512.0).rounded(.toNearestOrEven)))
            return sign | UInt8(m)
        }
        let ua = ax.bitPattern
        var exp = Int((ua >> 23) & 0xFF) - 120
        let frac = ua & 0x7F_FFFF
        var man = frac >> 20
        let rem = frac & 0xF_FFFF
        if rem > 0x8_0000 || (rem == 0x8_0000 && (man & 1) != 0) {
            man += 1
            if man >= 8 { man = 0; exp += 1 }
        }
        if exp >= 15 && man >= 7 { return sign | 0x7E }
        if exp <= 0 { return sign }
        return sign | UInt8(exp << 3) | UInt8(man)
    }

    public static func decodeScalar(_ code: UInt8) -> Float {
        let mag = code & 0x7F
        if mag == 0x7F { return 0.0 }
        let exp = UInt32(mag >> 3)
        let man = UInt32(mag & 7)
        let value: Float = exp == 0
            ? Float(man) * (1.0 / 512.0)
            : Float(bitPattern: ((exp + 120) << 23) | (man << 20))
        return (code & 0x80) != 0 ? -value : value
    }

    public static func encode(_ x: MLXArray) -> MLXArray {
        guard x.size > 0 else { return MLXArray.zeros(x.shape, dtype: .uint8) }
        if Device.defaultDevice() == .gpu, x.size >= 8 {
            let flat = contiguous(x.reshaped(-1))
            let tg = min(256, max(32, ((flat.size + 31) / 32) * 32))
            let gridX = ((flat.size + tg - 1) / tg) * tg
            let out = ink2EncodeE4M3Kernel(
                [flat],
                template: [("T", flat.dtype), ("N", flat.size)],
                grid: (gridX, 1, 1),
                threadGroup: (tg, 1, 1),
                outputShapes: [[flat.size]],
                outputDTypes: [.uint8]
            )[0]
            return out.reshaped(x.shape)
        }
        let values = x.asType(.float32).asArray(Float.self)
        return MLXArray(values.map(encodeScalar)).reshaped(x.shape)
    }

    public static func decode(_ codes: MLXArray, dtype: DType = .float16) -> MLXArray {
        guard codes.size > 0 else { return MLXArray.zeros(codes.shape, dtype: dtype) }
        if Device.defaultDevice() == .gpu, codes.size >= 8 {
            let flat = contiguous(codes.reshaped(-1))
            let tg = min(256, max(32, ((flat.size + 31) / 32) * 32))
            let gridX = ((flat.size + tg - 1) / tg) * tg
            let out = ink2DecodeE4M3Kernel(
                [flat],
                template: [("T", dtype), ("N", flat.size)],
                grid: (gridX, 1, 1),
                threadGroup: (tg, 1, 1),
                outputShapes: [[flat.size]],
                outputDTypes: [dtype]
            )[0]
            return out.reshaped(codes.shape)
        }
        let raw = codes.asArray(UInt8.self)
        return MLXArray(raw.map(decodeScalar)).reshaped(codes.shape).asType(dtype)
    }

    public static func roundTrip(_ x: MLXArray) -> MLXArray {
        decode(encode(x), dtype: x.dtype)
    }
}

public final class Inkling2FP8KVCache: KVCache {
    private var kCodes: MLXArray?
    private var vCodes: MLXArray?
    private var storedDType: DType = .float16
    public private(set) var offset: Int = 0

    public init() {}

    public var maxSize: Int? { nil }
    public var isTrimmable: Bool { true }
    public func isTrimmable(after positions: Int) -> Bool { positions >= 0 }

    public func innerState() -> [MLXArray] {
        [kCodes, vCodes].compactMap { $0 }
    }

    public var state: [MLXArray] {
        get { [kCodes, vCodes].compactMap { $0 } }
        set {
            guard newValue.count == 2 else {
                (kCodes, vCodes, offset) = (nil, nil, 0)
                return
            }
            (kCodes, vCodes) = (newValue[0], newValue[1])
            offset = newValue[0].dim(2)
        }
    }

    public var metaState: [String] {
        get { [String(offset), storedDType == .float32 ? "f32" : "f16"] }
        set {
            if let first = newValue.first, let parsed = Int(first) {
                offset = parsed
            }
            if newValue.count >= 2, newValue[1] == "f32" {
                storedDType = .float32
            } else {
                storedDType = .float16
            }
        }
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        storedDType = keys.dtype
        let encodedK = Inkling2FP8Codec.encode(keys)
        let encodedV = Inkling2FP8Codec.encode(values)
        if let kCodes, let vCodes {
            self.kCodes = concatenated([kCodes, encodedK], axis: 2)
            self.vCodes = concatenated([vCodes, encodedV], axis: 2)
        } else {
            (kCodes, vCodes) = (encodedK, encodedV)
        }
        offset += keys.dim(2)
        return (
            Inkling2FP8Codec.decode(self.kCodes!, dtype: storedDType),
            Inkling2FP8Codec.decode(self.vCodes!, dtype: storedDType)
        )
    }

    public func trim(_ n: Int) -> Int {
        guard n > 0, offset > 0, let kCodes, let vCodes else { return 0 }
        let removed = min(n, offset)
        let keep = offset - removed
        if keep == 0 {
            self.kCodes = nil
            self.vCodes = nil
        } else {
            self.kCodes = kCodes[0..., 0..., ..<keep, 0...]
            self.vCodes = vCodes[0..., 0..., ..<keep, 0...]
        }
        offset = keep
        return removed
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        n > 1 ? .causal : .none
    }

    public func copy() -> any KVCache {
        let copied = Inkling2FP8KVCache()
        copied.kCodes = kCodes
        copied.vCodes = vCodes
        copied.offset = offset
        copied.storedDType = storedDType
        return copied
    }
}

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
    public func isTrimmable(after positions: Int) -> Bool { positions >= 0 }

    public func innerState() -> [MLXArray] {
        [ringK, ringV].compactMap { $0 }
    }

    public var state: [MLXArray] {
        get { [ringK, ringV].compactMap { $0 } }
        set {
            guard newValue.count == 2 else {
                (ringK, ringV, firstPosition, lastKeyStart) = (nil, nil, 0, 0)
                return
            }
            (ringK, ringV) = (newValue[0], newValue[1])
            firstPosition = max(0, offset - newValue[0].dim(2))
            lastKeyStart = firstPosition
        }
    }

    public var metaState: [String] {
        get { [String(offset), String(firstPosition)] }
        set {
            guard newValue.count == 2, let stored = Int(newValue[0]), let first = Int(newValue[1]) else { return }
            (offset, firstPosition, lastKeyStart) = (stored, first, first)
        }
    }

    public func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        storedDType = newKeys.dtype
        let length = newKeys.dim(2)
        let incomingK = useFP8 ? Inkling2FP8Codec.roundTrip(newKeys) : newKeys
        let incomingV = useFP8 ? Inkling2FP8Codec.roundTrip(newValues) : newValues
        let tailCount = min(window - 1, ringK?.dim(2) ?? 0)
        let prefixStart = (ringK?.dim(2) ?? 0) - tailCount
        let linearK: MLXArray
        let linearV: MLXArray
        if let rk = ringK, let rv = ringV, tailCount > 0 {
            let pastK = useFP8 ? Inkling2FP8Codec.decode(rk[0..., 0..., prefixStart..., 0...], dtype: storedDType) : rk[0..., 0..., prefixStart..., 0...]
            let pastV = useFP8 ? Inkling2FP8Codec.decode(rv[0..., 0..., prefixStart..., 0...], dtype: storedDType) : rv[0..., 0..., prefixStart..., 0...]
            linearK = concatenated([pastK, incomingK], axis: 2)
            linearV = concatenated([pastV, incomingV], axis: 2)
        } else {
            linearK = incomingK
            linearV = incomingV
        }
        lastKeyStart = offset - tailCount
        offset += length
        commitTail(incomingK: incomingK, incomingV: incomingV, length: length)
        return (linearK, linearV)
    }

    private func commitTail(incomingK: MLXArray, incomingV: MLXArray, length: Int) {
        let storeK = useFP8 ? Inkling2FP8Codec.encode(incomingK) : incomingK
        let storeV = useFP8 ? Inkling2FP8Codec.encode(incomingV) : incomingV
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
