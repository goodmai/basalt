import Foundation

public struct NativePackedRateDescriptor: Sendable, Equatable {
    public let format: String
    public let nominalBits: Int
    public let effectiveBitsPerWeight: Double
    public let bytesPerWeight: Double
    public let groupSize: Int?

    public init(
        format: String,
        nominalBits: Int,
        effectiveBitsPerWeight: Double,
        bytesPerWeight: Double? = nil,
        groupSize: Int? = nil
    ) {
        self.format = format
        self.nominalBits = nominalBits
        self.effectiveBitsPerWeight = effectiveBitsPerWeight
        self.bytesPerWeight = bytesPerWeight ?? (effectiveBitsPerWeight / 8.0)
        self.groupSize = groupSize
    }
}

public enum StrataSKSuperblockFormat: String, Sendable, Equatable, CaseIterable {
    case s1_5 = "S1.5"
    case s2K = "S2_K"
    case s2E8P = "S2_E8P"
    case s3K = "S3_K"
    case s4K = "S4_K"
    case s5K = "S5_K"
    case s6K = "S6_K"
    case s8K = "S8_K"

    public static let superblockElements = 256
    public static let subblocksPerSuperblock = 4
    public static let headerScaleBytes = 6

    public var superblockBytes: Int {
        switch self {
        case .s1_5: 58
        case .s2K, .s2E8P: 70
        case .s3K: 102
        case .s4K: 134
        case .s5K: 166
        case .s6K: 198
        case .s8K: 262
        }
    }

    public var payloadBytesPerSuperblock: Int {
        superblockBytes - Self.headerScaleBytes
    }

    public var bytesPerWeight: Double {
        Double(superblockBytes) / Double(Self.superblockElements)
    }

    public var effectiveBitsPerWeight: Double {
        Double(superblockBytes * 8) / Double(Self.superblockElements)
    }

    public var nominalBits: Int {
        switch self {
        case .s1_5, .s2K, .s2E8P: 2
        case .s3K: 3
        case .s4K: 4
        case .s5K: 5
        case .s6K: 6
        case .s8K: 8
        }
    }

    public var rateDescriptor: NativePackedRateDescriptor {
        NativePackedRateDescriptor(
            format: "strata-sk:\(rawValue)",
            nominalBits: nominalBits,
            effectiveBitsPerWeight: effectiveBitsPerWeight,
            bytesPerWeight: bytesPerWeight,
            groupSize: Self.superblockElements
        )
    }

    public init?(configName: String) {
        switch configName.trimmingCharacters(in: .whitespacesAndNewlines).uppercased() {
        case "S1.5": self = .s1_5
        case "S2_K", "S2K": self = .s2K
        case "S2_E8P", "S2E8P": self = .s2E8P
        case "S3_K", "S3K": self = .s3K
        case "S4_K", "S4K": self = .s4K
        case "S5_K", "S5K": self = .s5K
        case "S6_K", "S6K": self = .s6K
        case "S8_K", "S8K": self = .s8K
        default: return nil
        }
    }

    public static func nearest(forBPW targetBPW: Double) -> Self {
        let candidates: [Self] = [.s1_5, .s2K, .s3K, .s4K, .s5K, .s6K, .s8K]
        return candidates.min {
            abs($0.effectiveBitsPerWeight - targetBPW) < abs($1.effectiveBitsPerWeight - targetBPW)
        } ?? .s3K
    }
}

extension ModelFitAnalyzer {
    public static func nominalBitWidth(for ggmlType: GGMLType) -> Int {
        switch ggmlType {
        case .iq1S, .iq1M: 1
        case .q2_0, .q2K, .iq2XXS, .iq2XS, .iq2S: 2
        case .q3K, .iq3XXS, .iq3S: 3
        case .q4_0, .q4K, .iq4NL, .iq4XS, .mxfp4: 4
        case .q5K: 5
        case .q6K: 6
        case .q8_0: 8
        case .f16, .bf16: 16
        case .f32: 32
        }
    }

    public static func rateDescriptor(for ggmlType: GGMLType) -> NativePackedRateDescriptor {
        let block = ggmlType.block
        let bytesPerWeight = Double(block.bytes) / Double(block.elements)
        return NativePackedRateDescriptor(
            format: "gguf:\(ggmlType.name)",
            nominalBits: nominalBitWidth(for: ggmlType),
            effectiveBitsPerWeight: ggmlType.bitsPerWeight,
            bytesPerWeight: bytesPerWeight,
            groupSize: block.elements > 1 ? block.elements : nil
        )
    }

    public static func neutrino2RateDescriptor(
        header: Neutrino2ContainerHeader,
        averageBPW: Double? = nil
    ) -> NativePackedRateDescriptor? {
        let verdict = ModelInspector.validateNeutrino2Header(header, averageBPW: averageBPW)
        guard verdict != .invalid else { return nil }
        let bpw = averageBPW ?? ModelInspector.defaultNeutrino2AverageBPW(for: header)
        return NativePackedRateDescriptor(
            format: header.kind == .fv51Mac1 ? "fv51" : "feag3m01",
            nominalBits: verdict.bits,
            effectiveBitsPerWeight: bpw,
            bytesPerWeight: bpw / 8.0,
            groupSize: nil
        )
    }

    public static func packedRateDescriptor(from config: [String: Any]?) -> NativePackedRateDescriptor? {
        let resolution = ModelInspector.resolvePackedManifest(config)
        return rateDescriptor(for: resolution, config: config)
    }

    public static func packedRateDescriptor(
        forTensorKey key: String,
        config: [String: Any]?
    ) -> NativePackedRateDescriptor? {
        switch ModelInspector.resolvePackedManifest(config) {
        case .gguf(let modules):
            let base = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
            for candidate in LayerPathCandidates.candidates(for: base) {
                if let type = modules[candidate] {
                    return rateDescriptor(for: type)
                }
            }
            return nil
        case .native(let native):
            return native.rateDescriptor
        case .packed(let layout):
            return rateDescriptor(for: layout)
        case .none:
            return neutrino2ConfigRate(config)
        case .conflict, .invalid:
            return nil
        }
    }

    public static func estimatedPackedWeightBytes(
        parameterBillions: Double,
        rate: NativePackedRateDescriptor,
        overheadFraction: Double = 0.15
    ) -> ByteCount? {
        guard parameterBillions.isFinite, parameterBillions > 0,
              rate.bytesPerWeight.isFinite, rate.bytesPerWeight > 0,
              overheadFraction.isFinite, overheadFraction >= 0
        else { return nil }
        let bytes = (parameterBillions * 1_000_000_000.0 * rate.bytesPerWeight * (1.0 + overheadFraction)).rounded()
        guard bytes.isFinite, bytes > 0, let exact = Int64(exactly: bytes) else { return nil }
        return ByteCount(exact)
    }

    public static func estimatedWeightMB(
        parametersBillions: Double,
        rate: NativePackedRateDescriptor,
        overheadFraction: Double = 0.15
    ) -> Double? {
        guard parametersBillions.isFinite, parametersBillions > 0,
              rate.bytesPerWeight.isFinite, rate.bytesPerWeight > 0,
              overheadFraction.isFinite, overheadFraction >= 0
        else { return nil }
        let mb = parametersBillions * rate.bytesPerWeight * (1.0 + overheadFraction) * 1e9 / 1_048_576.0
        return mb.isFinite && mb > 0 ? mb : nil
    }
}

extension ModelFitAnalyzer {
    package static func packedRateDescriptor(
        from config: [String: Any]?,
        tensors: [String: ModelInspector.Tensor]
    ) -> NativePackedRateDescriptor? {
        packedRateDescriptor(from: config, tensors: tensors, floating: .init())
    }

    static func packedRateDescriptor(
        from config: [String: Any]?,
        tensors: [String: ModelInspector.Tensor],
        floating: ModelInspector.FloatingHeaders
    ) -> NativePackedRateDescriptor? {
        let resolution = ModelInspector.resolvePackedManifest(config, floating: floating)
        switch resolution {
        case .gguf(let modules):
            return weightedGGUFRate(modules: modules, tensors: tensors)
        case .native(let native):
            guard native.measure(tensors) != .invalid else { return nil }
            return native.rateDescriptor
        case .packed(let layout):
            guard layout.measure(tensors) != .invalid else { return nil }
            return rateDescriptor(for: layout)
        case .none:
            return neutrino2ConfigRate(config)
        case .conflict, .invalid:
            return nil
        }
    }

    static func rateDescriptor(
        for resolution: ModelInspector.PackedManifestResolution,
        config: [String: Any]?
    ) -> NativePackedRateDescriptor? {
        switch resolution {
        case .gguf(let modules):
            return manifestGGUFRate(modules)
        case .native(let native):
            return native.rateDescriptor
        case .packed(let layout):
            return rateDescriptor(for: layout)
        case .none:
            return neutrino2ConfigRate(config)
        case .conflict, .invalid:
            return nil
        }
    }

    private static func manifestGGUFRate(_ modules: [String: GGMLType]) -> NativePackedRateDescriptor? {
        guard !modules.isEmpty else { return nil }
        let unique = Set(modules.values)
        if unique.count == 1, let single = unique.first {
            return rateDescriptor(for: single)
        }
        let sorted = modules.keys.sorted().compactMap { modules[$0] }
        let sumBytesPerWeight = sorted.reduce(0.0) { $0 + Double($1.block.bytes) / Double($1.block.elements) }
        let meanBytesPerWeight = sumBytesPerWeight / Double(sorted.count)
        let nominal = ModelInspector.mostCommon(sorted.map { nominalBitWidth(for: $0) }) ?? 4
        return NativePackedRateDescriptor(
            format: "gguf:mixed",
            nominalBits: nominal,
            effectiveBitsPerWeight: meanBytesPerWeight * 8.0,
            bytesPerWeight: meanBytesPerWeight,
            groupSize: nil
        )
    }

    private static func weightedGGUFRate(
        modules: [String: GGMLType],
        tensors: [String: ModelInspector.Tensor]
    ) -> NativePackedRateDescriptor? {
        guard !modules.isEmpty else { return nil }
        var totalBytes = 0.0
        var totalElements = 0.0
        var matchedTypes: [GGMLType] = []
        for moduleKey in modules.keys.sorted() {
            guard let type = modules[moduleKey],
                  let tensor = matchedWeightTensor(for: moduleKey, in: tensors),
                  let blocks = validatedGGUFBlockCount(tensor, type: type)
            else { return nil }
            totalBytes += Double(tensor.byteSpan)
            totalElements += Double(blocks) * Double(type.block.elements)
            matchedTypes.append(type)
        }
        guard totalElements.isFinite, totalBytes.isFinite, totalElements > 0, !matchedTypes.isEmpty else { return nil }
        let unique = Set(matchedTypes)
        if unique.count == 1, let single = unique.first {
            return rateDescriptor(for: single)
        }
        let bytesPerWeight = totalBytes / totalElements
        let nominal = ModelInspector.mostCommon(matchedTypes.map { nominalBitWidth(for: $0) }) ?? 4
        return NativePackedRateDescriptor(
            format: "gguf:mixed",
            nominalBits: nominal,
            effectiveBitsPerWeight: bytesPerWeight * 8.0,
            bytesPerWeight: bytesPerWeight,
            groupSize: nil
        )
    }
}

extension ModelFitAnalyzer {
    private static func matchedWeightTensor(
        for moduleKey: String,
        in tensors: [String: ModelInspector.Tensor]
    ) -> ModelInspector.Tensor? {
        for candidate in LayerPathCandidates.candidates(for: moduleKey) {
            if let tensor = tensors[candidate + ".weight"] {
                return tensor
            }
        }
        return nil
    }

    private static func validatedGGUFBlockCount(_ tensor: ModelInspector.Tensor, type: GGMLType) -> Int? {
        let block = type.block
        guard block.elements > 1,
              (2 ... 3).contains(tensor.shape.count),
              let rowBytes = NativePackedSpanMath.rowByteSpan(tensor, allowedDTypes: ["U8"]),
              rowBytes % block.bytes == 0,
              tensor.byteSpan % block.bytes == 0
        else { return nil }
        return tensor.byteSpan / block.bytes
    }

    private static func rateDescriptor(for layout: ModelInspector.PackedLayout) -> NativePackedRateDescriptor? {
        switch layout {
        case .d4s4:
            NativePackedRateDescriptor(format: "d4s4", nominalBits: 2, effectiveBitsPerWeight: 2.125, groupSize: D4S4Constants.columnsPerLadderScale)
        case .fp8:
            NativePackedRateDescriptor(format: "fp8", nominalBits: 8, effectiveBitsPerWeight: 8.0, bytesPerWeight: 1.0)
        case .mxFP8:
            NativePackedRateDescriptor(format: "mxfp8", nominalBits: 8, effectiveBitsPerWeight: 8.25, bytesPerWeight: 33.0 / 32.0, groupSize: FP8CodecCore.mxfp8BlockSize)
        case .hiFloat4:
            NativePackedRateDescriptor(format: "hifloat4", nominalBits: 4, effectiveBitsPerWeight: FisherQuantHiFloat4Core.effectiveBitsPerWeight, groupSize: HiFloat4Config.defaultGroup1Size)
        case .mxfp6(let fmt):
            NativePackedRateDescriptor(format: fmt.configTag, nominalBits: 6, effectiveBitsPerWeight: MXFP6Constants.effectiveBitsPerWeight, groupSize: MXFP6Constants.blockSize)
        case .lamq(let method, let allowed):
            lamqRateDescriptor(method: method, allowed: allowed)
        case .invalid:
            nil
        }
    }

    private static func lamqRateDescriptor(method: String, allowed: [Int]) -> NativePackedRateDescriptor? {
        guard let bits = allowed.first else { return nil }
        if method == "rtr0p5" || bits == 0 {
            return NativePackedRateDescriptor(format: "lamq:rtr0p5", nominalBits: 1, effectiveBitsPerWeight: 0.55)
        }
        let overhead = method == "lm" ? 0.25 : 0.08
        return NativePackedRateDescriptor(format: "lamq:\(method)", nominalBits: bits, effectiveBitsPerWeight: Double(bits) + overhead)
    }

    private static func neutrino2ConfigRate(_ config: [String: Any]?) -> NativePackedRateDescriptor? {
        guard let config, NeutrinoModelDetectionCore.isNeutrinoModelType(NeutrinoModelDetectionCore.extractModelType(from: config)) else {
            return nil
        }
        let bpw = NeutrinoModelDetectionCore.defaultEffectiveBPW
        return NativePackedRateDescriptor(format: "fv51", nominalBits: 2, effectiveBitsPerWeight: bpw, bytesPerWeight: bpw / 8.0)
    }
}
