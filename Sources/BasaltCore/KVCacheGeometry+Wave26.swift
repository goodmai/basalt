import Foundation

extension KVPrecision {
    public static let kivi2: KVPrecision = {
        var precision = KVPrecision(keyBits: 2, valueBits: 2)
        precision.isKIVI2 = true
        return precision
    }()

    public static let fp8E4M3: KVPrecision = {
        var precision = KVPrecision(keyBits: 8, valueBits: 8)
        precision.fp8Format = .e4m3fn
        return precision
    }()

    public static let fp8E5M2: KVPrecision = {
        var precision = KVPrecision(keyBits: 8, valueBits: 8)
        precision.fp8Format = .e5m2
        return precision
    }()

    public var isFP8: Bool { fp8Format != nil }

    var wave26Description: String? {
        if isKIVI2 { return "kivi2" }
        switch fp8Format {
        case .e4m3fn: return "fp8_e4m3"
        case .e5m2: return "fp8_e5m2"
        case nil: return nil
        }
    }

    static func wave26FlagConflict(fixed: KVPrecision?, zones: Bool) -> String? {
        guard let fixed, zones else { return nil }
        if fixed.isKIVI2 {
            return "--kv-bits kivi2 replaces each full-attention cache with the KIVI 2-bit asymmetric cache, so it does not combine with --kv-zones"
        }
        if fixed.isFP8 {
            return "--kv-bits \(fixed) replaces each full-attention cache with the FP8 paged KV cache, so it does not combine with --kv-zones"
        }
        return nil
    }
}

extension KVCacheGeometry {
    func wave26BytesPerToken(_ precision: KVPrecision) -> Double? {
        if precision.isKIVI2 {
            return elementsPerToken * Self.bytesPerElement(kvBits: 2, groupSize: quantizedGroupSize)
        }
        if precision.isFP8 {
            return elementsPerToken * (1.0 + 4.0 / Double(max(1, quantizedGroupSize)))
        }
        return nil
    }
}
