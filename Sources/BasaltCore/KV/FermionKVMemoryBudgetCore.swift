import Foundation

public enum FermionKVBudgetError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidGroupSize(Int)
    case invalidBits(Int)
    case invalidGeometry(String)
    case invalidContextTokens(Int)
    case contextExceedsLimit(requested: Int, limit: Int)
    case budgetOverflow(String)
    case exceedsMemoryEnvelope(requiredBytes: Int64, envelopeBytes: Int64)
    case exceedsPhysicalWorkingSet(requiredBytes: Int64, workingSetBytes: Int64)

    public var description: String {
        switch self {
        case .invalidGroupSize(let size):
            "Fermion-KV groupSize \(size) is unsupported (expected 32, 64, or 128)"
        case .invalidBits(let bits):
            "Fermion-KV bit-width \(bits) is unsupported (expected 4, 8, or 16)"
        case .invalidGeometry(let reason):
            "Fermion-KV geometry invalid: \(reason)"
        case .invalidContextTokens(let tokens):
            "Fermion-KV context length \(tokens) must be non-negative"
        case .contextExceedsLimit(let requested, let limit):
            "Fermion-KV context length \(requested) exceeds configured limit \(limit)"
        case .budgetOverflow(let detail):
            "Fermion-KV byte budget overflow: \(detail)"
        case .exceedsMemoryEnvelope(let required, let envelope):
            "Fermion-KV footprint \(required) bytes exceeds compact envelope \(envelope) bytes"
        case .exceedsPhysicalWorkingSet(let required, let workingSet):
            "Fermion-KV footprint \(required) bytes exceeds physical working-set cap \(workingSet) bytes"
        }
    }
}

public struct FermionKVArchitecture: Sendable, Codable, Equatable {
    public static let maxVisits = 1 << 16
    public static let maxWindow = 1 << 24

    public let globalVisits: Int
    public let localVisits: Int
    public let localWindow: Int
    public let kvHeads: Int
    public let headDim: Int

    public init(
        globalVisits: Int = 8,
        localVisits: Int = 40,
        localWindow: Int = 1024,
        kvHeads: Int = 8,
        headDim: Int = 128
    ) throws(FermionKVBudgetError) {
        guard (0 ... Self.maxVisits).contains(globalVisits),
              (0 ... Self.maxVisits).contains(localVisits),
              globalVisits + localVisits > 0
        else {
            throw .invalidGeometry("visits global=\(globalVisits), local=\(localVisits)")
        }
        guard (0 ... Self.maxWindow).contains(localWindow) else {
            throw .invalidGeometry("localWindow \(localWindow) outside 0...\(Self.maxWindow)")
        }
        guard (1 ... KVCacheGeometry.maxDimension).contains(kvHeads),
              (1 ... KVCacheGeometry.maxDimension).contains(headDim)
        else {
            throw .invalidGeometry("kvHeads=\(kvHeads), headDim=\(headDim)")
        }
        (self.globalVisits, self.localVisits, self.localWindow) = (globalVisits, localVisits, localWindow)
        (self.kvHeads, self.headDim) = (kvHeads, headDim)
    }

    init(uncheckedGlobalVisits: Int, localVisits: Int, localWindow: Int, kvHeads: Int, headDim: Int) {
        (self.globalVisits, self.localVisits, self.localWindow) = (uncheckedGlobalVisits, localVisits, localWindow)
        (self.kvHeads, self.headDim) = (kvHeads, headDim)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let gv = try c.decode(Int.self, forKey: .globalVisits)
        let lv = try c.decode(Int.self, forKey: .localVisits)
        let lw = try c.decode(Int.self, forKey: .localWindow)
        let kh = try c.decode(Int.self, forKey: .kvHeads)
        let hd = try c.decode(Int.self, forKey: .headDim)
        do {
            self = try FermionKVArchitecture(globalVisits: gv, localVisits: lv, localWindow: lw, kvHeads: kh, headDim: hd)
        } catch {
            throw DecodingError.dataCorrupted(DecodingError.Context(codingPath: decoder.codingPath, debugDescription: error.description))
        }
    }

    public static let neutrino2 = FermionKVArchitecture(
        uncheckedGlobalVisits: 8, localVisits: 40, localWindow: 1024, kvHeads: 8, headDim: 128
    )
}

public struct FermionKVQuantizationSpec: Sendable, Codable, Equatable {
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]
    public static let supportedBits: Set<Int> = [4, 8, 16]

    public let globalBits: Int
    public let localBits: Int
    public let groupSize: Int
    public let sinkTokens: Int
    public let hotTailTokens: Int

    public init(
        globalBits: Int = 4,
        localBits: Int = 4,
        groupSize: Int = 64,
        sinkTokens: Int = 0,
        hotTailTokens: Int = 0
    ) throws(FermionKVBudgetError) {
        guard Self.supportedBits.contains(globalBits) else { throw .invalidBits(globalBits) }
        guard Self.supportedBits.contains(localBits) else { throw .invalidBits(localBits) }
        guard Self.supportedGroupSizes.contains(groupSize) else { throw .invalidGroupSize(groupSize) }
        guard sinkTokens >= 0, hotTailTokens >= 0 else {
            throw .invalidGeometry("sinkTokens=\(sinkTokens), hotTailTokens=\(hotTailTokens)")
        }
        let (_, overflow) = sinkTokens.addingReportingOverflow(hotTailTokens)
        guard !overflow else { throw .budgetOverflow("sinkTokens + hotTailTokens") }
        (self.globalBits, self.localBits, self.groupSize) = (globalBits, localBits, groupSize)
        (self.sinkTokens, self.hotTailTokens) = (sinkTokens, hotTailTokens)
    }

    init(uncheckedGlobalBits: Int, localBits: Int, groupSize: Int, sinkTokens: Int, hotTailTokens: Int) {
        (self.globalBits, self.localBits, self.groupSize) = (uncheckedGlobalBits, localBits, groupSize)
        (self.sinkTokens, self.hotTailTokens) = (sinkTokens, hotTailTokens)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let gb = try c.decode(Int.self, forKey: .globalBits)
        let lb = try c.decode(Int.self, forKey: .localBits)
        let gs = try c.decode(Int.self, forKey: .groupSize)
        let sk = try c.decode(Int.self, forKey: .sinkTokens)
        let ht = try c.decode(Int.self, forKey: .hotTailTokens)
        do {
            self = try FermionKVQuantizationSpec(globalBits: gb, localBits: lb, groupSize: gs, sinkTokens: sk, hotTailTokens: ht)
        } catch {
            throw DecodingError.dataCorrupted(DecodingError.Context(codingPath: decoder.codingPath, debugDescription: error.description))
        }
    }

    public var unquantizedPreservedTokens: Int { sinkTokens + hotTailTokens }

    public static let compact4BitG64 = FermionKVQuantizationSpec(
        uncheckedGlobalBits: 4, localBits: 4, groupSize: 64, sinkTokens: 0, hotTailTokens: 0
    )

    public static let compact4BitG32 = FermionKVQuantizationSpec(
        uncheckedGlobalBits: 4, localBits: 4, groupSize: 32, sinkTokens: 0, hotTailTokens: 0
    )
}

public struct FermionKVFootprintLimits: Sendable, Codable, Equatable {
    public let weightBytes: Int64
    public let draftHeadBytes: Int64
    public let fixedConvStateBytes: Int64
    public let envelopeBytes: Int64
    public let physicalRAMBytes: Int64

    public init(
        weightBytes: Int64 = FermionKVMemoryBudgetCore.neutrino2WeightBytes,
        draftHeadBytes: Int64 = FermionKVMemoryBudgetCore.neutrino2DraftHeadBytes,
        fixedConvStateBytes: Int64 = FermionKVMemoryBudgetCore.neutrino2ShortConvFixedStateBytes,
        envelopeBytes: Int64 = FermionKVMemoryBudgetCore.neutrino2CompactEnvelopeBytes,
        physicalRAMBytes: Int64 = FermionKVMemoryBudgetCore.mac16GBBytes
    ) throws(FermionKVBudgetError) {
        guard weightBytes >= 0, draftHeadBytes >= 0, fixedConvStateBytes >= 0 else {
            throw .invalidGeometry("negative static weight or fixed state bytes")
        }
        guard envelopeBytes > 0, physicalRAMBytes > 0 else {
            throw .invalidGeometry("envelopeBytes=\(envelopeBytes) and physicalRAMBytes=\(physicalRAMBytes) must be > 0")
        }
        let staticSum = Int128(weightBytes) + Int128(draftHeadBytes) + Int128(fixedConvStateBytes)
        guard staticSum <= Int128(Int64.max) else { throw .budgetOverflow("static footprint sum") }
        (self.weightBytes, self.draftHeadBytes, self.fixedConvStateBytes) = (weightBytes, draftHeadBytes, fixedConvStateBytes)
        (self.envelopeBytes, self.physicalRAMBytes) = (envelopeBytes, physicalRAMBytes)
    }

    init(
        uncheckedWeightBytes: Int64,
        draftHeadBytes: Int64,
        fixedConvStateBytes: Int64,
        envelopeBytes: Int64,
        physicalRAMBytes: Int64
    ) {
        (self.weightBytes, self.draftHeadBytes, self.fixedConvStateBytes) = (uncheckedWeightBytes, draftHeadBytes, fixedConvStateBytes)
        (self.envelopeBytes, self.physicalRAMBytes) = (envelopeBytes, physicalRAMBytes)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let wb = try c.decode(Int64.self, forKey: .weightBytes)
        let db = try c.decode(Int64.self, forKey: .draftHeadBytes)
        let fb = try c.decode(Int64.self, forKey: .fixedConvStateBytes)
        let eb = try c.decode(Int64.self, forKey: .envelopeBytes)
        let pb = try c.decode(Int64.self, forKey: .physicalRAMBytes)
        do {
            self = try FermionKVFootprintLimits(
                weightBytes: wb, draftHeadBytes: db, fixedConvStateBytes: fb,
                envelopeBytes: eb, physicalRAMBytes: pb
            )
        } catch {
            throw DecodingError.dataCorrupted(DecodingError.Context(codingPath: decoder.codingPath, debugDescription: error.description))
        }
    }

    public var workingSetBudgetBytes: Int64 { physicalRAMBytes / 4 * 3 }

    public static let neutrino2Mac16GB = FermionKVFootprintLimits(
        uncheckedWeightBytes: FermionKVMemoryBudgetCore.neutrino2WeightBytes,
        draftHeadBytes: FermionKVMemoryBudgetCore.neutrino2DraftHeadBytes,
        fixedConvStateBytes: FermionKVMemoryBudgetCore.neutrino2ShortConvFixedStateBytes,
        envelopeBytes: FermionKVMemoryBudgetCore.neutrino2CompactEnvelopeBytes,
        physicalRAMBytes: FermionKVMemoryBudgetCore.mac16GBBytes
    )
}

public struct FermionKVBudgetConfig: Sendable, Codable, Equatable {
    public let architecture: FermionKVArchitecture
    public let quantization: FermionKVQuantizationSpec
    public let footprint: FermionKVFootprintLimits
    public let maxContextTokens: Int

    public init(
        architecture: FermionKVArchitecture = .neutrino2,
        quantization: FermionKVQuantizationSpec = .compact4BitG64,
        footprint: FermionKVFootprintLimits = .neutrino2Mac16GB,
        maxContextTokens: Int = FermionKVMemoryBudgetCore.neutrino2TargetContextTokens
    ) throws(FermionKVBudgetError) {
        guard maxContextTokens >= 1 else {
            throw .invalidGeometry("maxContextTokens \(maxContextTokens) must be >= 1")
        }
        if quantization.globalBits != 16 || quantization.localBits != 16 {
            guard architecture.headDim.isMultiple(of: quantization.groupSize) else {
                throw .invalidGeometry("headDim \(architecture.headDim) must be divisible by groupSize \(quantization.groupSize)")
            }
        }
        (self.architecture, self.quantization, self.footprint, self.maxContextTokens) =
            (architecture, quantization, footprint, maxContextTokens)
    }

    init(
        uncheckedArchitecture: FermionKVArchitecture,
        quantization: FermionKVQuantizationSpec,
        footprint: FermionKVFootprintLimits,
        maxContextTokens: Int
    ) {
        (self.architecture, self.quantization, self.footprint, self.maxContextTokens) =
            (uncheckedArchitecture, quantization, footprint, maxContextTokens)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let arch = try c.decode(FermionKVArchitecture.self, forKey: .architecture)
        let quant = try c.decode(FermionKVQuantizationSpec.self, forKey: .quantization)
        let foot = try c.decode(FermionKVFootprintLimits.self, forKey: .footprint)
        let maxCtx = try c.decode(Int.self, forKey: .maxContextTokens)
        do {
            self = try FermionKVBudgetConfig(architecture: arch, quantization: quant, footprint: foot, maxContextTokens: maxCtx)
        } catch {
            throw DecodingError.dataCorrupted(DecodingError.Context(codingPath: decoder.codingPath, debugDescription: error.description))
        }
    }

    public static let neutrino2Mac16GB = FermionKVBudgetConfig(
        uncheckedArchitecture: .neutrino2,
        quantization: .compact4BitG64,
        footprint: .neutrino2Mac16GB,
        maxContextTokens: FermionKVMemoryBudgetCore.neutrino2TargetContextTokens
    )
}

public struct FermionKVBudgetEstimate: Sendable, Codable, Equatable {
    public struct KVBreakdown: Sendable, Codable, Equatable {
        enum CodingKeys: String, CodingKey {
            case globalBytes, localBytes, fixedConvBytes, bf16EquivalentBytes
        }

        public let globalBytes: Int64
        public let localBytes: Int64
        public let fixedConvBytes: Int64
        public let bf16EquivalentBytes: Int64

        public init(globalBytes: Int64, localBytes: Int64, fixedConvBytes: Int64, bf16EquivalentBytes: Int64) {
            (self.globalBytes, self.localBytes, self.fixedConvBytes, self.bf16EquivalentBytes) =
                (globalBytes, localBytes, fixedConvBytes, bf16EquivalentBytes)
        }

        public var attentionBytes: Int64 { Int64(clamping: Int128(globalBytes) + Int128(localBytes)) }
        public var totalBytes: Int64 { Int64(clamping: Int128(globalBytes) + Int128(localBytes) + Int128(fixedConvBytes)) }
    }

    public struct MemorySummary: Sendable, Codable, Equatable {
        enum CodingKeys: String, CodingKey {
            case weightBytes, draftHeadBytes, envelopeBytes, physicalRAMBytes
        }

        public let weightBytes: Int64
        public let draftHeadBytes: Int64
        public let envelopeBytes: Int64
        public let physicalRAMBytes: Int64

        public init(weightBytes: Int64, draftHeadBytes: Int64, envelopeBytes: Int64, physicalRAMBytes: Int64) {
            (self.weightBytes, self.draftHeadBytes, self.envelopeBytes, self.physicalRAMBytes) =
                (weightBytes, draftHeadBytes, envelopeBytes, physicalRAMBytes)
        }
    }

    public let contextTokens: Int
    public let kv: KVBreakdown
    public let memory: MemorySummary

    public init(contextTokens: Int, kv: KVBreakdown, memory: MemorySummary) {
        (self.contextTokens, self.kv, self.memory) = (contextTokens, kv, memory)
    }

    public var globalKVBytes: Int64 { kv.globalBytes }
    public var localKVBytes: Int64 { kv.localBytes }
    public var fixedConvStateBytes: Int64 { kv.fixedConvBytes }
    public var bf16EquivalentKVBytes: Int64 { kv.bf16EquivalentBytes }
    public var attentionKVBytes: Int64 { kv.attentionBytes }
    public var totalKVBytes: Int64 { kv.totalBytes }
    public var weightBytes: Int64 { memory.weightBytes }
    public var draftHeadBytes: Int64 { memory.draftHeadBytes }
    public var envelopeBytes: Int64 { memory.envelopeBytes }
    public var physicalRAMBytes: Int64 { memory.physicalRAMBytes }
    public var workingSetBudgetBytes: Int64 { max(0, memory.physicalRAMBytes) / 4 * 3 }

    public var totalBytes: Int64 {
        Int64(clamping: Int128(memory.weightBytes) + Int128(memory.draftHeadBytes) + Int128(kv.totalBytes))
    }

    public var kvRatioVsBF16: Double {
        kv.bf16EquivalentBytes > 0 ? Double(kv.attentionBytes) / Double(kv.bf16EquivalentBytes) : 0
    }

    public var fitsEnvelope: Bool { totalBytes <= memory.envelopeBytes }

    public var fitLevel: FitLevel {
        MemoryEvaluator.fitLevel(required: ByteCount(totalBytes), budget: ByteCount(workingSetBudgetBytes))
    }

    public var fits16GBMacEnvelope: Bool { fitsEnvelope && fitLevel.fitsResident }
}

public enum FermionKVMemoryBudgetCore: Sendable {
    public static let neutrino2WeightBytes: Int64 = 4_841_920_896
    public static let neutrino2DraftHeadBytes: Int64 = 137_539_456
    public static let neutrino2ShortConvFixedStateBytes: Int64 = 1_916_928
    public static let neutrino2CompactEnvelopeBytes: Int64 = 6_300_000_000
    public static let neutrino2TargetContextTokens = 131_072
    public static let mac16GBBytes: Int64 = 16 * 1_073_741_824
    public static let scaleAndBiasBytesPerGroup: Int64 = 4
    public static let bf16ElementBytes: Int64 = 2

    public static func bytesPerVisitToken(
        kvHeads: Int,
        headDim: Int,
        bits: Int = 4,
        groupSize: Int = 64
    ) throws(FermionKVBudgetError) -> Int64 {
        guard (1 ... KVCacheGeometry.maxDimension).contains(kvHeads),
              (1 ... KVCacheGeometry.maxDimension).contains(headDim)
        else {
            throw .invalidGeometry("kvHeads=\(kvHeads), headDim=\(headDim)")
        }
        guard FermionKVQuantizationSpec.supportedBits.contains(bits) else { throw .invalidBits(bits) }
        guard FermionKVQuantizationSpec.supportedGroupSizes.contains(groupSize) else { throw .invalidGroupSize(groupSize) }
        let elements = Int128(2) * Int128(kvHeads) * Int128(headDim)
        if bits == 16 {
            return try checkedInt64(elements * Int128(bf16ElementBytes), label: "bf16 visit bytes")
        }
        guard headDim.isMultiple(of: groupSize) else {
            throw .invalidGeometry("headDim \(headDim) must be divisible by groupSize \(groupSize)")
        }
        let packed = (elements * Int128(bits)) / 8
        let groups = Int128(2) * Int128(kvHeads) * Int128(headDim / groupSize)
        let metadata = groups * Int128(scaleAndBiasBytesPerGroup)
        return try checkedInt64(packed + metadata, label: "quantized visit bytes")
    }

    public static func estimate(
        contextTokens: Int,
        config: FermionKVBudgetConfig = .neutrino2Mac16GB,
        includeDraftHead: Bool = true
    ) throws(FermionKVBudgetError) -> FermionKVBudgetEstimate {
        guard contextTokens >= 0 else { throw .invalidContextTokens(contextTokens) }
        let arch = config.architecture
        let quant = config.quantization
        let bf16Visit = try bytesPerVisitToken(kvHeads: arch.kvHeads, headDim: arch.headDim, bits: 16, groupSize: quant.groupSize)
        let globalVisit = try bytesPerVisitToken(kvHeads: arch.kvHeads, headDim: arch.headDim, bits: quant.globalBits, groupSize: quant.groupSize)
        let localVisit = try bytesPerVisitToken(kvHeads: arch.kvHeads, headDim: arch.headDim, bits: quant.localBits, groupSize: quant.groupSize)
        let preserved = min(contextTokens, quant.unquantizedPreservedTokens)
        let quantizedGlobal = contextTokens - preserved
        let globalBytes128 = Int128(arch.globalVisits) * (Int128(preserved) * Int128(bf16Visit) + Int128(quantizedGlobal) * Int128(globalVisit))
        let localHeld = min(contextTokens, arch.localWindow)
        let localBytes128 = Int128(arch.localVisits) * Int128(localHeld) * Int128(localVisit)
        let bf16Eq128 = (Int128(arch.globalVisits) * Int128(contextTokens) + Int128(arch.localVisits) * Int128(localHeld)) * Int128(bf16Visit)
        let globalBytes = try checkedInt64(globalBytes128, label: "globalKVBytes")
        let localBytes = try checkedInt64(localBytes128, label: "localKVBytes")
        let bf16EqBytes = try checkedInt64(bf16Eq128, label: "bf16EquivalentKVBytes")
        let draftBytes = includeDraftHead ? config.footprint.draftHeadBytes : 0
        let total128 = Int128(config.footprint.weightBytes) + Int128(draftBytes)
            + globalBytes128 + localBytes128 + Int128(config.footprint.fixedConvStateBytes)
        _ = try checkedInt64(total128, label: "totalBytes")
        let kv = FermionKVBudgetEstimate.KVBreakdown(
            globalBytes: globalBytes, localBytes: localBytes,
            fixedConvBytes: config.footprint.fixedConvStateBytes, bf16EquivalentBytes: bf16EqBytes
        )
        let mem = FermionKVBudgetEstimate.MemorySummary(
            weightBytes: config.footprint.weightBytes, draftHeadBytes: draftBytes,
            envelopeBytes: config.footprint.envelopeBytes, physicalRAMBytes: config.footprint.physicalRAMBytes
        )
        return FermionKVBudgetEstimate(contextTokens: contextTokens, kv: kv, memory: mem)
    }

    public static func admit(
        contextTokens: Int,
        config: FermionKVBudgetConfig = .neutrino2Mac16GB,
        includeDraftHead: Bool = true
    ) throws(FermionKVBudgetError) -> FermionKVBudgetEstimate {
        guard contextTokens >= 0 else { throw .invalidContextTokens(contextTokens) }
        guard contextTokens <= config.maxContextTokens else {
            throw .contextExceedsLimit(requested: contextTokens, limit: config.maxContextTokens)
        }
        let est = try estimate(contextTokens: contextTokens, config: config, includeDraftHead: includeDraftHead)
        guard est.totalBytes <= config.footprint.envelopeBytes else {
            throw .exceedsMemoryEnvelope(requiredBytes: est.totalBytes, envelopeBytes: config.footprint.envelopeBytes)
        }
        guard est.totalBytes <= est.workingSetBudgetBytes else {
            throw .exceedsPhysicalWorkingSet(requiredBytes: est.totalBytes, workingSetBytes: est.workingSetBudgetBytes)
        }
        return est
    }

    public static func maxAdmissibleContextTokens(
        config: FermionKVBudgetConfig = .neutrino2Mac16GB,
        includeDraftHead: Bool = true
    ) throws(FermionKVBudgetError) -> Int {
        let cap = min(config.footprint.envelopeBytes, config.footprint.workingSetBudgetBytes)
        let draftBytes = includeDraftHead ? config.footprint.draftHeadBytes : 0
        let fixed = Int128(config.footprint.weightBytes) + Int128(draftBytes) + Int128(config.footprint.fixedConvStateBytes)
        guard fixed <= Int128(cap) else { return 0 }
        var low = 0
        var high = config.maxContextTokens
        while low < high {
            let mid = high - (high - low) / 2
            do throws(FermionKVBudgetError) {
                let est = try estimate(contextTokens: mid, config: config, includeDraftHead: includeDraftHead)
                if est.totalBytes <= cap {
                    low = mid
                } else {
                    high = mid - 1
                }
            } catch .budgetOverflow {
                high = mid - 1
            } catch {
                throw error
            }
        }
        return low
    }

    private static func checkedInt64(_ value: Int128, label: String) throws(FermionKVBudgetError) -> Int64 {
        guard value >= 0, value <= Int128(Int64.max) else {
            throw .budgetOverflow(label)
        }
        return Int64(value)
    }
}

extension FermionKVBudgetEstimate.KVBreakdown {
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let g = try c.decode(Int64.self, forKey: .globalBytes)
        let l = try c.decode(Int64.self, forKey: .localBytes)
        let f = try c.decode(Int64.self, forKey: .fixedConvBytes)
        let b = try c.decode(Int64.self, forKey: .bf16EquivalentBytes)
        guard g >= 0, l >= 0, f >= 0, b >= 0, Int128(g) + Int128(l) + Int128(f) <= Int128(Int64.max) else {
            throw DecodingError.dataCorrupted(DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "invalid KVBreakdown"))
        }
        self.init(globalBytes: g, localBytes: l, fixedConvBytes: f, bf16EquivalentBytes: b)
    }
}

extension FermionKVBudgetEstimate.MemorySummary {
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let w = try c.decode(Int64.self, forKey: .weightBytes)
        let d = try c.decode(Int64.self, forKey: .draftHeadBytes)
        let e = try c.decode(Int64.self, forKey: .envelopeBytes)
        let p = try c.decode(Int64.self, forKey: .physicalRAMBytes)
        guard w >= 0, d >= 0, e > 0, p > 0, Int128(w) + Int128(d) <= Int128(Int64.max) else {
            throw DecodingError.dataCorrupted(
                DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "invalid MemorySummary")
            )
        }
        self.init(weightBytes: w, draftHeadBytes: d, envelopeBytes: e, physicalRAMBytes: p)
    }
}
