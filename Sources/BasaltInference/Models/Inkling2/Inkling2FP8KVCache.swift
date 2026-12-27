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

    template <typename P>
    inline ulong ink2_fp8_u64(P ptr) {
        return ulong(uint(ptr[0])) | (ulong(uint(ptr[1])) << 32ul);
    }

    template <typename P>
    inline float ink2_fp8_f32(P ptr, ulong idx) {
        return float(ptr[idx]);
    }

    template <typename P>
    inline uint ink2_fp8_u8(P ptr, ulong idx) {
        return uint(ptr[idx]);
    }

    static inline uchar ink2_f32_to_e4m3(float x) {
        const uint u = as_type<uint>(x);
        const uint sign = (u >> 24) & 0x80u;
        const uint abs_u = u & 0x7FFFFFFFu;
        if (abs_u == 0u || abs_u > 0x7F800000u) return uchar(sign);
        const float ax = as_type<float>(abs_u);
        if (ax >= 448.0f) return uchar(sign | 0x7Eu);
        if (ax < 0.015625f) {
            const uint m = min(7u, uint(rint(ax * 512.0f)));
            return uchar(sign | m);
        }
        int exp = int((abs_u >> 23) & 0xFFu) - 120;
        uint frac = abs_u & 0x7FFFFFu;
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
    inputNames: ["x", "params"],
    outputNames: ["codes"],
    source: """
        const ulong n = ink2_fp8_u64(params);
        const ulong tid = ulong(thread_position_in_grid.x);
        if (tid >= n) { return; }
        codes[tid] = ink2_f32_to_e4m3(ink2_fp8_f32(x, tid));
        """,
    header: fp8KernelHeader
)

private let ink2DecodeE4M3Kernel = MLXFast.metalKernel(
    name: "ink2_decode_e4m3",
    inputNames: ["codes", "params"],
    outputNames: ["out"],
    source: """
        const ulong n = ink2_fp8_u64(params);
        const ulong tid = ulong(thread_position_in_grid.x);
        if (tid >= n) { return; }
        out[tid] = T(ink2_e4m3_to_f32(ink2_fp8_u8(codes, tid)));
        """,
    header: fp8KernelHeader
)

struct Inkling2FP8KVSnapshot {
    let kCodes: MLXArray
    let vCodes: MLXArray
    let kScales: MLXArray?
    let vScales: MLXArray?
    let keyLength: Int
    let kvStride: Int
    let scaleBlockSize: Int
    let keyStart: Int
    let dtype: DType
}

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

    private static func countParams(_ count: Int) -> MLXArray {
        let u = UInt64(max(0, count))
        return MLXArray([
            UInt32(u & 0xFFFF_FFFF), UInt32(u >> 32),
            UInt32(0), UInt32(0), UInt32(0), UInt32(0), UInt32(0), UInt32(0),
        ])
    }

    public static func encode(_ x: MLXArray) -> MLXArray {
        guard x.size > 0 else { return MLXArray.zeros(x.shape, dtype: .uint8) }
        if Device.defaultDevice() == .gpu {
            let flat = contiguous(x.reshaped(-1))
            let tg = min(256, max(32, ((flat.size + 31) / 32) * 32))
            let gridX = ((flat.size + tg - 1) / tg) * tg
            let out = ink2EncodeE4M3Kernel(
                [flat, countParams(flat.size)],
                template: [("T", flat.dtype)],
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
        if Device.defaultDevice() == .gpu {
            let flat = contiguous(codes.reshaped(-1))
            let tg = min(256, max(32, ((flat.size + 31) / 32) * 32))
            let gridX = ((flat.size + tg - 1) / tg) * tg
            let out = ink2DecodeE4M3Kernel(
                [flat, countParams(flat.size)],
                template: [("T", dtype)],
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
    private static let step = 256
    public let usePerHeadScales: Bool
    private var kCodes: MLXArray?
    private var vCodes: MLXArray?
    private var kScales: MLXArray?
    private var vScales: MLXArray?
    private var storedDType: DType = .float16
    public private(set) var offset: Int = 0

    public init(usePerHeadScales: Bool = false) {
        self.usePerHeadScales = usePerHeadScales
    }

    public var maxSize: Int? { nil }
    public var isTrimmable: Bool { true }
    public func isTrimmable(after positions: Int) -> Bool { positions >= 0 }

    public func innerState() -> [MLXArray] {
        usePerHeadScales
            ? [kCodes, vCodes, kScales, vScales].compactMap { $0 }
            : [kCodes, vCodes].compactMap { $0 }
    }

    public var state: [MLXArray] {
        get {
            guard offset > 0, let kCodes, let vCodes else { return [] }
            let kSlice = kCodes[0..., 0..., ..<offset, 0...]
            let vSlice = vCodes[0..., 0..., ..<offset, 0...]
            if usePerHeadScales, let kScales, let vScales {
                return [kSlice, vSlice, kScales[0..., 0..., ..<offset], vScales[0..., 0..., ..<offset]]
            }
            return [kSlice, vSlice]
        }
        set {
            if usePerHeadScales, newValue.count == 4 {
                let (kc, vc, ks, vs) = (newValue[0], newValue[1], newValue[2], newValue[3])
                guard kc.ndim == 4, vc.ndim == 4, kc.dtype == .uint8, vc.dtype == .uint8,
                      kc.shape == vc.shape, ks.ndim == 3, vs.ndim == 3,
                      ks.shape == [kc.dim(0), kc.dim(1), kc.dim(2)],
                      vs.shape == ks.shape
                else {
                    (kCodes, vCodes, kScales, vScales, offset) = (nil, nil, nil, nil, 0)
                    return
                }
                kCodes = contiguous(kc)
                vCodes = contiguous(vc)
                kScales = contiguous(ks.asType(.float32))
                vScales = contiguous(vs.asType(.float32))
                offset = kc.dim(2)
                return
            }
            guard !usePerHeadScales, newValue.count == 2 else {
                (kCodes, vCodes, kScales, vScales, offset) = (nil, nil, nil, nil, 0)
                return
            }
            let (kc, vc) = (newValue[0], newValue[1])
            guard kc.ndim == 4, vc.ndim == 4, kc.dtype == .uint8, vc.dtype == .uint8,
                  kc.shape == vc.shape
            else {
                (kCodes, vCodes, kScales, vScales, offset) = (nil, nil, nil, nil, 0)
                return
            }
            (kCodes, vCodes, kScales, vScales) = (contiguous(kc), contiguous(vc), nil, nil)
            offset = kc.dim(2)
        }
    }

    public var metaState: [String] {
        get {
            let tag = storedDType == .float32 ? "f32" : (storedDType == .bfloat16 ? "bf16" : "f16")
            return [String(offset), tag]
        }
        set {
            if let first = newValue.first, let parsed = Int(first), isValidRestoredOffset(parsed) {
                offset = parsed
            }
            if newValue.count >= 2 {
                storedDType = newValue[1] == "f32" ? .float32 : (newValue[1] == "bf16" ? .bfloat16 : .float16)
            } else {
                storedDType = .float16
            }
        }
    }

    private func isValidRestoredOffset(_ candidate: Int) -> Bool {
        guard candidate >= 0 else { return false }
        guard let kc = kCodes, let vc = vCodes else { return candidate == 0 }
        guard candidate <= kc.dim(2), candidate <= vc.dim(2) else { return false }
        if usePerHeadScales {
            guard let ks = kScales, let vs = vScales,
                  candidate <= ks.dim(2), candidate <= vs.dim(2) else { return false }
        }
        return true
    }

    func updateEncoded(keys: MLXArray, values: MLXArray) -> Inkling2FP8KVSnapshot {
        storedDType = keys.dtype
        let incoming = keys.dim(2)
        guard incoming > 0 else {
            return Inkling2FP8KVSnapshot(
                kCodes: kCodes ?? MLXArray.zeros(keys.shape, dtype: .uint8),
                vCodes: vCodes ?? MLXArray.zeros(values.shape, dtype: .uint8),
                kScales: kScales, vScales: vScales,
                keyLength: offset, kvStride: kCodes?.dim(2) ?? 0,
                scaleBlockSize: 1, keyStart: 0, dtype: storedDType
            )
        }
        let prev = isValidRestoredOffset(offset) ? offset : 0
        let (end, endOverflow) = prev.addingReportingOverflow(incoming)
        guard !endOverflow, end > 0 else {
            return Inkling2FP8KVSnapshot(
                kCodes: kCodes ?? MLXArray.zeros(keys.shape, dtype: .uint8),
                vCodes: vCodes ?? MLXArray.zeros(values.shape, dtype: .uint8),
                kScales: kScales, vScales: vScales,
                keyLength: prev, kvStride: kCodes?.dim(2) ?? 0,
                scaleBlockSize: 1, keyStart: 0, dtype: storedDType
            )
        }
        let (encK, encV, newKSc, newVSc) = encodeIncoming(keys: keys, values: values)
        if kCodes == nil || end > kCodes!.dim(2) {
            let chunks = 1 + (end - 1) / Self.step
            let (roundedCap, capOverflow) = chunks.multipliedReportingOverflow(by: Self.step)
            let cap = capOverflow ? end : roundedCap
            kCodes = Self.widen(kCodes, used: prev, to: cap, like: encK)
            vCodes = Self.widen(vCodes, used: prev, to: cap, like: encV)
            if let newKSc, let newVSc {
                kScales = Self.widen(kScales, used: prev, to: cap, like: newKSc)
                vScales = Self.widen(vScales, used: prev, to: cap, like: newVSc)
            }
        }
        kCodes![0..., 0..., prev ..< end, 0...] = encK
        vCodes![0..., 0..., prev ..< end, 0...] = encV
        if let newKSc, let newVSc {
            kScales![0..., 0..., prev ..< end] = newKSc
            vScales![0..., 0..., prev ..< end] = newVSc
        }
        offset = end
        return Inkling2FP8KVSnapshot(
            kCodes: kCodes!, vCodes: vCodes!,
            kScales: kScales, vScales: vScales,
            keyLength: offset, kvStride: kCodes!.dim(2),
            scaleBlockSize: 1, keyStart: 0, dtype: storedDType
        )
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        Self.decodeSnapshot(updateEncoded(keys: keys, values: values))
    }

    public func trim(_ n: Int) -> Int {
        guard n > 0, offset > 0, kCodes != nil, vCodes != nil else { return 0 }
        let removed = min(n, offset)
        let keep = offset - removed
        if keep == 0 {
            (kCodes, vCodes, kScales, vScales) = (nil, nil, nil, nil)
        }
        offset = keep
        return removed
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        n > 1 ? .causal : .none
    }

    public func copy() -> any KVCache {
        let copied = Inkling2FP8KVCache(usePerHeadScales: usePerHeadScales)
        copied.state = state
        copied.metaState = metaState
        return copied
    }
}

extension Inkling2FP8KVCache {
    private func encodeIncoming(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray, MLXArray?, MLXArray?) {
        guard usePerHeadScales else {
            return (Inkling2FP8Codec.encode(keys), Inkling2FP8Codec.encode(values), nil, nil)
        }
        let kf = keys.asType(.float32)
        let vf = values.asType(.float32)
        let kSc = maximum(abs(kf).max(axis: -1), MLXArray(Float(1e-6))) / Float(448.0)
        let vSc = maximum(abs(vf).max(axis: -1), MLXArray(Float(1e-6))) / Float(448.0)
        let encK = Inkling2FP8Codec.encode(kf / kSc.expandedDimensions(axis: -1))
        let encV = Inkling2FP8Codec.encode(vf / vSc.expandedDimensions(axis: -1))
        return (encK, encV, kSc, vSc)
    }

    private static func widen(_ array: MLXArray?, used: Int, to capacity: Int, like template: MLXArray) -> MLXArray {
        var shape = template.shape
        shape[2] = capacity - used
        let room = MLXArray.zeros(shape, dtype: template.dtype)
        guard let array, used > 0 else { return room }
        let prefix = array.ndim == 4 ? array[0..., 0..., ..<used, 0...] : array[0..., 0..., ..<used]
        return contiguous(concatenated([prefix, room], axis: 2))
    }

    static func decodeSnapshot(_ snapshot: Inkling2FP8KVSnapshot) -> (MLXArray, MLXArray) {
        guard snapshot.keyLength > 0 else {
            let shape = [snapshot.kCodes.dim(0), snapshot.kCodes.dim(1), 0, snapshot.kCodes.dim(3)]
            return (MLXArray.zeros(shape, dtype: snapshot.dtype), MLXArray.zeros(shape, dtype: snapshot.dtype))
        }
        let kSlice = snapshot.kCodes[0..., 0..., ..<snapshot.keyLength, 0...]
        let vSlice = snapshot.vCodes[0..., 0..., ..<snapshot.keyLength, 0...]
        let kDec = Inkling2FP8Codec.decode(kSlice, dtype: snapshot.dtype)
        let vDec = Inkling2FP8Codec.decode(vSlice, dtype: snapshot.dtype)
        guard let kSc = snapshot.kScales, let vSc = snapshot.vScales else {
            return (kDec, vDec)
        }
        let blk = max(1, snapshot.scaleBlockSize)
        let ks: MLXArray
        let vs: MLXArray
        if blk == 1 {
            ks = kSc[0..., 0..., ..<snapshot.keyLength].expandedDimensions(axis: -1)
            vs = vSc[0..., 0..., ..<snapshot.keyLength].expandedDimensions(axis: -1)
        } else {
            let idx = MLXArray((0 ..< snapshot.keyLength).map { Int32($0 / blk) })
            ks = kSc[0..., 0..., idx].expandedDimensions(axis: -1)
            vs = vSc[0..., 0..., idx].expandedDimensions(axis: -1)
        }
        return (
            (kDec.asType(.float32) * ks.asType(.float32)).asType(snapshot.dtype),
            (vDec.asType(.float32) * vs.asType(.float32)).asType(snapshot.dtype)
        )
    }
}
