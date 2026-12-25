import Foundation

public enum ModelContainerFormat: String, Sendable, CaseIterable, Codable, Equatable {
    case safetensors
    case bslt
    case strata

    public var displayTitle: String {
        switch self {
        case .safetensors: "Safetensors"
        case .bslt: "BSLT (.bslt)"
        case .strata: "Strata (.strata)"
        }
    }
}

public enum PVTunePreset: String, Sendable, CaseIterable, Codable {
    case fast
    case balanced
    case thorough

    public var calibrationBatches: Int {
        switch self {
        case .fast: 16
        case .balanced: 40
        case .thorough: 64
        }
    }

    public var globalContinuousSteps: Int {
        switch self {
        case .fast: 8
        case .balanced: 24
        case .thorough: 32
        }
    }

    public var maxLayerGroups: Int? {
        switch self {
        case .fast: 2
        case .balanced: 3
        case .thorough: nil
        }
    }
}

public enum LAMQTrellisVariant: String, Sendable, CaseIterable, Codable, Equatable {
    case rtr
    case ht
    case rtr0p5

    public var displayTitle: String {
        switch self {
        case .rtr: "Row Trellis (rtr)"
        case .ht: "Hash Trellis (ht)"
        case .rtr0p5: "Row Trellis 0.5-bit (rtr0p5)"
        }
    }

    public var allowedBits: [Int] {
        switch self {
        case .rtr: [2, 3, 4]
        case .ht: [2, 3]
        case .rtr0p5: [0]
        }
    }
}

public enum QuantizationTarget: Sendable, Equatable, Codable {
    case denseBF16
    case denseFP16
    case affine(bits: Int, groupSize: Int)
    case mixed(lowBits: Int, highBits: Int, groupSize: Int)
    case mxfp4
    case nvfp4
    case nf4(groupSize: Int)
    case macaqAffine(bits: Int, groupSize: Int)
    case macaqLearnedLevels(groupSize: Int)
    case macaqVectorCodebook(codebookSize: Int, groupSize: Int)
    case macaqMXFP4
    case macaqMoEBudget(bpw: Double)
    case flatQuant(bits: Int, groupSize: Int)
    case lirQuant(bits: Int, groupSize: Int, subspaceDim: Int)
    case qtip(bpw: Double)
    case qtipBudget(bpw: Double)
    case gsqRCO(bpw: Double)
    case ggufQ2_0
    case ggufKQuant(GGUFKQuantPreset)
    case d4s4
    case gaugeRoPE
    case tucker3dGaugeRoPE(latentHeads: Int, ropeRank: Int?, valueRank: Int?)
    case lamqTrellis(bits: Int, variant: LAMQTrellisVariant)
    case lamqRowTrellis05
    case lamqLloydMax(bits: Int)
    case lamqNested4
    case strataSK(bpw: Double)
    case hiFloat4
    case tfq(rateX2: Int)
    case fp8(format: FP8Format, granularity: FP8ScaleGranularity)
    case mxfp8
    case mxfp6(format: MXFP6Format)

    public var specString: String {
        switch self {
        case .denseBF16: "dense:bf16"
        case .denseFP16: "dense:f16"
        case .affine(let b, let g): "affine:\(b):\(g)"
        case .mixed(let lo, let hi, let g): "mixed:\(lo):\(hi):\(g)"
        case .mxfp4: "mxfp4"
        case .nvfp4: "nvfp4"
        case .nf4(let g): "nf4:\(g)"
        case .macaqAffine(let b, let g): "macaq:affine:\(b):\(g)"
        case .macaqLearnedLevels(let g): "macaq-lv:4:\(g)"
        case .macaqVectorCodebook(let cb, let g): "macaq-vq:\(cb):\(g)"
        case .macaqMXFP4: "macaq:mxfp4"
        case .macaqMoEBudget(let bpw): "macaq:moe:\(Self.formatBPW(bpw))"
        case .flatQuant(let b, let g): "flatquant:\(b):\(g)"
        case .lirQuant(let b, let g, let k): "lirquant:\(b):\(g):\(k)"
        case .qtip(let bpw): String(format: "qtip:%.1f", bpw)
        case .qtipBudget(let bpw): String(format: "qtip-budget:%.2f", bpw)
        case .gsqRCO(let bpw): String(format: "gsq-rco:%.2f", bpw)
        case .ggufQ2_0: "q2_0"
        case .ggufKQuant(let preset): preset.specString
        case .d4s4: "d4s4"
        case .gaugeRoPE: "gaugerope"
        case .tucker3dGaugeRoPE(let rH, let rr, let rv):
            if rr == nil && rv == nil {
                rH == 2 ? "tucker3d-gaugerope" : "tucker3d-gaugerope:\(rH)"
            } else {
                "tucker3d-gaugerope:\(rH):\(rr ?? 0):\(rv ?? 0)"
            }
        case .lamqTrellis(let b, let variant): "lamq:\(variant.rawValue)\(b)"
        case .lamqRowTrellis05: "lamq:rtr0p5"
        case .lamqLloydMax(let b): "lamq:lm\(b)"
        case .lamqNested4: "lamq:nested4"
        case .strataSK(let bpw): String(format: "strata-sk:%.2f", bpw)
        case .hiFloat4: "hifloat4"
        case .tfq(let r): String(format: "tfq:%.1f", Double(r) * 0.5)
        case .fp8(let fmt, let gran): "fp8:\(fmt.hfFormatName):\(gran.rawValue)"
        case .mxfp8: "mxfp8"
        case .mxfp6(let fmt): fmt.specName
        }
    }

    public var suggestedTag: String {
        switch self {
        case .denseBF16: "BF16"
        case .denseFP16: "FP16"
        case .affine(let b, _): "\(b)bit"
        case .mixed(let lo, let hi, _): "Mixed-\(lo)-\(hi)bit"
        case .mxfp4: "MXFP4"
        case .nvfp4: "NVFP4"
        case .nf4(let g): "NF4-g\(g)"
        case .macaqAffine(let b, _): "MACaQ-\(b)bit"
        case .macaqLearnedLevels(let g): "MACaQ-LV-g\(g)"
        case .macaqVectorCodebook(let cb, let g): cb == 65_536 ? "MACaQ-VQ-g\(g)" : "MACaQ-VQ-\(cb)-g\(g)"
        case .macaqMXFP4: "MACaQ-MXFP4"
        case .macaqMoEBudget(let bpw): "MACaQ-MoE-\(Self.formatBPW(bpw))bpw"
        case .flatQuant(let b, _): "FlatQuant-\(b)bit"
        case .lirQuant(let b, _, let k): "LIRQuant-\(b)bit-k\(k)"
        case .qtip(let bpw): String(format: "QTIP-%.1fbpw", bpw)
        case .qtipBudget(let bpw): String(format: "QTIP-%.2fbpw", bpw)
        case .gsqRCO(let bpw): String(format: "GSQ-%.2fbpw", bpw)
        case .ggufQ2_0: "Q2_0"
        case .ggufKQuant(let preset): preset.suggestedTag
        case .d4s4: "D4S4"
        case .gaugeRoPE: "GaugeRoPE"
        case .tucker3dGaugeRoPE(let rH, _, _): "Tucker3D-GaugeRoPE-rH\(rH)"
        case .lamqTrellis(let b, let variant): "LAMQ-\(variant.rawValue.uppercased())\(b)"
        case .lamqRowTrellis05: "LAMQ-RTR0P5"
        case .lamqLloydMax(let b): "LAMQ-LM\(b)"
        case .lamqNested4: "LAMQ-Nested4"
        case .strataSK(let bpw): String(format: "Strata-SK-%.2fbpw", bpw)
        case .hiFloat4: "HiFloat4"
        case .tfq(let r): String(format: "TFQ-%.1fbpw", Double(r) * 0.5)
        case .fp8(let fmt, _): "FP8-\(fmt.hfFormatName.uppercased())"
        case .mxfp8: "MXFP8"
        case .mxfp6(let fmt): fmt == .e3m2 ? "MXFP6-E3M2" : "MXFP6-E2M3"
        }
    }

    public var isLAMQ: Bool {
        switch self {
        case .lamqTrellis, .lamqRowTrellis05, .lamqLloydMax, .lamqNested4: true
        default: false
        }
    }

    public var isDense: Bool {
        switch self {
        case .denseBF16, .denseFP16: true
        default: false
        }
    }

    public var supportsPVTune: Bool {
        switch self {
        case .denseBF16, .denseFP16, .macaqLearnedLevels, .macaqVectorCodebook, .gsqRCO, .ggufQ2_0, .ggufKQuant, .d4s4, .gaugeRoPE, .tucker3dGaugeRoPE, .lamqTrellis, .lamqRowTrellis05, .lamqLloydMax, .lamqNested4, .strataSK, .hiFloat4, .tfq, .fp8, .mxfp8, .mxfp6: false
        default: true
        }
    }

    public var supportsQAT: Bool {
        switch self {
        case .affine, .mixed, .mxfp4, .nvfp4, .nf4, .macaqAffine, .macaqLearnedLevels, .macaqMXFP4, .macaqMoEBudget:
            true
        case .denseBF16, .denseFP16, .macaqVectorCodebook, .flatQuant, .lirQuant, .qtip, .qtipBudget, .gsqRCO, .ggufQ2_0, .ggufKQuant, .d4s4, .gaugeRoPE, .tucker3dGaugeRoPE, .lamqTrellis, .lamqRowTrellis05, .lamqLloydMax, .lamqNested4, .strataSK, .hiFloat4, .tfq, .fp8, .mxfp8, .mxfp6:
            false
        }
    }

    public var effectiveBitsPerWeight: Double {
        switch self {
        case .denseBF16, .denseFP16, .gaugeRoPE, .tucker3dGaugeRoPE: 16.0
        case .affine(let b, let g): Double(b) + 32.0 / Double(g)
        case .mixed(let lo, let hi, let g): Double(lo + hi) * 0.5 + 32.0 / Double(g)
        case .mxfp4: 4.25
        case .nvfp4: 4.5
        case .nf4(let g): 4.0 + 16.0 / Double(g)
        case .macaqAffine(let b, let g): Double(b) + 32.0 / Double(g) + 0.02
        case .macaqLearnedLevels(let g): 4.0 + 32.0 / Double(g) + 0.02
        case .macaqVectorCodebook(_, let g): 4.0 + 16.0 / Double(g) + 0.08
        case .macaqMXFP4: 4.27
        case .ggufQ2_0: 2.25
        case .ggufKQuant(let preset): preset.effectiveBitsPerWeight
        case .d4s4: 2.125
        case .flatQuant(let b, let g): Double(b) + 32.0 / Double(g) + 0.02
        case .lirQuant(let b, let g, _): Double(b) + 32.0 / Double(g) + 0.03
        case .macaqMoEBudget(let bpw), .qtip(let bpw), .qtipBudget(let bpw), .gsqRCO(let bpw), .strataSK(let bpw): bpw
        case .lamqTrellis(let b, _): Double(b) + 0.08
        case .lamqRowTrellis05: 0.55
        case .lamqLloydMax(let b): Double(b) + 0.25
        case .lamqNested4: 4.08
        case .hiFloat4: FisherQuantHiFloat4Core.effectiveBitsPerWeight
        case .tfq(let r): Double(r) * 0.5 + 0.001
        case .fp8: 8.0
        case .mxfp8: 8.25
        case .mxfp6: MXFP6Constants.effectiveBitsPerWeight
        }
    }

    public static var standardCatalogSpecs: [String] {
        [
            "affine:2:64", "affine:3:64", "affine:4:64", "affine:6:64", "affine:8:64",
            "mixed:3:4:64", "mxfp4", "nvfp4", "nf4:64",
            "macaq:affine:2:64", "macaq:affine:3:64", "macaq:affine:4:64", "macaq-lv:4:64", "macaq-vq:65536:64", "macaq:mxfp4", "macaq:moe:2.8",
            "flatquant:3:64", "flatquant:4:64", "lirquant:3:64:128", "lirquant:4:64:128",
            "qtip:2.0", "qtip:2.5", "qtip:3.0", "qtip-budget:2.75", "gsq-rco:3.0", "strata-sk:3.0", "hifloat4", "q2_0", "d4s4",
            "gguf:q8_0", "gguf:q4_k_m", "gguf:q5_k_m", "gguf:q6_k", "gguf:iq4_xs",
            "tfq:0.5", "tfq:1.0", "tfq:1.5", "tfq:2.0", "tfq:2.5", "tfq:3.0",
            "tfq:3.5", "tfq:4.0", "tfq:4.5", "tfq:5.0", "tfq:5.5", "tfq:6.0",
            "fp8:e4m3:channel", "fp8:e4m3:tensor", "fp8:e5m2:channel", "fp8:e5m2:tensor", "mxfp8", "mxfp6:e3m2", "mxfp6:e2m3",
            "lamq:rtr0p5", "lamq:rtr2", "lamq:rtr3", "lamq:rtr4", "lamq:ht2", "lamq:ht3",
            "lamq:lm4", "lamq:lm5", "lamq:lm6", "lamq:lm8", "lamq:nested4",
            "dense:bf16", "dense:f16", "gaugerope", "tucker3d-gaugerope",
        ]
    }
}

extension QuantizationTarget {
    private static func formatBPW(_ bpw: Double) -> String {
        abs(bpw * 10.0 - (bpw * 10.0).rounded()) < 1e-6
            ? String(format: "%.1f", bpw)
            : String(format: "%.2f", bpw)
    }
    public static func parse(_ raw: String) throws(BasaltError) -> QuantizationTarget {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let parts = trimmed.split(separator: ":").map(String.init)
        guard let head = parts.first else {
            throw .invalidRequestStructure(details: "convert: target specification must not be empty")
        }
        if let parsed = parseStandard(head: head, parts: parts)
            ?? parseBasisTransform(head: head, parts: parts)
            ?? parseCalibrated(head: head, parts: parts)
            ?? parseLAMQ(head: head, parts: parts)
            ?? parseStrataSK(head: head, parts: parts)
            ?? parseTFQ(head: head, parts: parts)
            ?? parseGGUFKQuant(head: head, parts: parts) {
            return parsed
        }
        throw .invalidRequestStructure(details: "convert: unsupported target '\(raw)'")
    }

    private static func parseBasisTransform(head: String, parts: [String]) -> QuantizationTarget? {
        switch head {
        case "flatquant" where parts.count == 3:
            guard let b = Int(parts[1]), let g = Int(parts[2]),
                  [2, 3, 4, 8].contains(b), [32, 64, 128].contains(g) else { return nil }
            return .flatQuant(bits: b, groupSize: g)
        case "lirquant" where parts.count == 3 || parts.count == 4:
            guard let b = Int(parts[1]), let g = Int(parts[2]),
                  [2, 3, 4, 8].contains(b), [32, 64, 128].contains(g) else { return nil }
            let k = parts.count == 4 ? Int(parts[3]) : 128
            guard let k, [32, 64, 128, 256].contains(k) else { return nil }
            return .lirQuant(bits: b, groupSize: g, subspaceDim: k)
        case "gaugerope" where parts.count == 1:
            return .gaugeRoPE
        case "tucker3d-gaugerope":
            return parseTucker3DGaugeRoPE(parts: parts)
        default:
            return nil
        }
    }

    private static func parseTucker3DGaugeRoPE(parts: [String]) -> QuantizationTarget? {
        if parts.count == 1 {
            return .tucker3dGaugeRoPE(latentHeads: 2, ropeRank: nil, valueRank: nil)
        }
        if parts.count == 2, let rH = Int(parts[1]), rH >= 1 {
            return .tucker3dGaugeRoPE(latentHeads: rH, ropeRank: nil, valueRank: nil)
        }
        if parts.count == 4, let rH = Int(parts[1]), let rr = Int(parts[2]), let rv = Int(parts[3]),
           rH >= 1, (rr == 0 || (rr >= 2 && rr.isMultiple(of: 2))), rv >= 0 {
            return .tucker3dGaugeRoPE(
                latentHeads: rH,
                ropeRank: rr == 0 ? nil : rr,
                valueRank: rv == 0 ? nil : rv)
        }
        return nil
    }

    private static let fixedTargets: [String: QuantizationTarget] = [
        "dense:bf16": .denseBF16,
        "dense:bfloat16": .denseBF16,
        "bf16": .denseBF16,
        "dense:f16": .denseFP16,
        "dense:fp16": .denseFP16,
        "dense:float16": .denseFP16,
        "f16": .denseFP16,
        "fp16": .denseFP16,
        "mxfp4": .mxfp4,
        "nvfp4": .nvfp4,
        "q2_0": .ggufQ2_0,
        "gguf:q2_0": .ggufQ2_0,
        "d4s4": .d4s4,
        "lattice:d4": .d4s4,
        "uzu:d4s4": .d4s4,
        "hifloat4": .hiFloat4,
        "hif4": .hiFloat4,
        "fp8": .fp8(format: .e4m3fn, granularity: .perChannel),
        "fp8_e4m3": .fp8(format: .e4m3fn, granularity: .perChannel),
        "fp8:e4m3": .fp8(format: .e4m3fn, granularity: .perChannel),
        "fp8:e4m3:channel": .fp8(format: .e4m3fn, granularity: .perChannel),
        "fp8:e4m3:tensor": .fp8(format: .e4m3fn, granularity: .perTensor),
        "fp8_e5m2": .fp8(format: .e5m2, granularity: .perChannel),
        "fp8:e5m2": .fp8(format: .e5m2, granularity: .perChannel),
        "fp8:e5m2:channel": .fp8(format: .e5m2, granularity: .perChannel),
        "fp8:e5m2:tensor": .fp8(format: .e5m2, granularity: .perTensor),
        "mxfp8": .mxfp8,
        "mxfp6": .mxfp6(format: .e3m2),
        "mxfp6:e3m2": .mxfp6(format: .e3m2),
        "mxfp6_e3m2": .mxfp6(format: .e3m2),
        "mxfp6:e2m3": .mxfp6(format: .e2m3),
        "mxfp6_e2m3": .mxfp6(format: .e2m3),
    ]
    private static func parseStandard(head: String, parts: [String]) -> QuantizationTarget? {
        if let fixed = fixedTargets[parts.joined(separator: ":")] {
            return fixed
        }
        switch head {
        case "nf4" where parts.count == 2:
            guard let g = Int(parts[1]), [32, 64, 128].contains(g) else { return nil }
            return .nf4(groupSize: g)
        case "affine" where parts.count == 3:
            guard let b = Int(parts[1]), let g = Int(parts[2]),
                  [2, 3, 4, 5, 6, 8].contains(b), [32, 64, 128].contains(g) else { return nil }
            return .affine(bits: b, groupSize: g)
        default:
            return nil
        }
    }

    private static func parseCalibrated(head: String, parts: [String]) -> QuantizationTarget? {
        switch head {
        case "mixed" where parts.count == 4:
            guard let lo = Int(parts[1]), let hi = Int(parts[2]), let g = Int(parts[3]),
                  [2, 3, 4, 5, 6, 8].contains(lo), [2, 3, 4, 5, 6, 8].contains(hi),
                  lo < hi, [32, 64, 128].contains(g) else { return nil }
            return .mixed(lowBits: lo, highBits: hi, groupSize: g)
        case "macaq-lv":
            return parseMACaQLearnedLevels(parts: parts)
        case "macaq-vq":
            return parseMACaQVectorCodebook(parts: parts)
        case "macaq":
            if parts.count == 2, parts[1] == "mxfp4" { return .macaqMXFP4 }
            if parts.count == 3, parts[1] == "moe",
               let bpw = Double(parts[2]), bpw.isFinite, (2.0 ... 4.5).contains(bpw) {
                return .macaqMoEBudget(bpw: bpw)
            }
            guard parts.count == 4, parts[1] == "affine",
                  let b = Int(parts[2]), let g = Int(parts[3]),
                  [2, 3, 4].contains(b), [32, 64, 128].contains(g) else { return nil }
            return .macaqAffine(bits: b, groupSize: g)
        case "qtip" where parts.count == 2:
            guard let bpw = Double(parts[1]), [2.0, 2.5, 3.0].contains(bpw) else { return nil }
            return .qtip(bpw: bpw)
        case "qtip-budget" where parts.count == 2:
            guard let bpw = Double(parts[1]), bpw.isFinite, (2.0 ... 4.0).contains(bpw) else { return nil }
            return .qtipBudget(bpw: bpw)
        case "gsq-rco" where parts.count == 2:
            guard let bpw = Double(parts[1]), bpw.isFinite, (1.5625 ... 8.5).contains(bpw) else { return nil }
            return .gsqRCO(bpw: bpw)
        default:
            return nil
        }
    }

    private static func parseLAMQ(head: String, parts: [String]) -> QuantizationTarget? {
        guard head == "lamq", parts.count == 2 else { return nil }
        return lamqTargets[parts[1]]
    }
}

extension QuantizationTarget {
    private static func parseStrataSK(head: String, parts: [String]) -> QuantizationTarget? {
        guard head == "strata-sk" || head == "strata" else { return nil }
        if parts.count == 1 { return .strataSK(bpw: 3.0) }
        guard parts.count == 2, let bpw = Double(parts[1]), bpw.isFinite, (1.5 ... 8.5).contains(bpw) else { return nil }
        return .strataSK(bpw: bpw)
    }

    private static let tfqTierAliases: [String: Int] = [
        "micro": 4, "tiny": 4, "20": 4, "tfq-20": 4,
        "compact": 5, "25": 5, "tfq-25": 5,
        "balanced": 6, "home": 6, "30": 6, "tfq-30": 6,
        "35": 7, "tfq-35": 7,
        "pro": 8, "high": 8, "40": 8, "tfq-40": 8,
        "ultra": 9, "45": 9, "tfq-45": 9,
    ]

    private static func parseTFQ(head: String, parts: [String]) -> QuantizationTarget? {
        guard head == "tfq" || head == "tfq6" || head == "tfp6" else { return nil }
        if parts.count == 1 { return .tfq(rateX2: 6) }
        guard parts.count == 2 else { return nil }
        let token = parts[1]
        if let aliasRate = tfqTierAliases[token] { return .tfq(rateX2: aliasRate) }
        guard let bpw = Double(token), bpw.isFinite, (0.5 ... 6.0).contains(bpw) else { return nil }
        let scaled = bpw * 2.0
        let rx2Double = scaled.rounded()
        guard abs(scaled - rx2Double) < 1e-6,
              let rx2 = Int(exactly: rx2Double),
              TFQ6Constants.validRatesX2.contains(rx2) else { return nil }
        return .tfq(rateX2: rx2)
    }

    private static let lamqTargets: [String: QuantizationTarget] = [
        "rtr0p5": .lamqRowTrellis05,
        "rtr2": .lamqTrellis(bits: 2, variant: .rtr),
        "rtr3": .lamqTrellis(bits: 3, variant: .rtr),
        "rtr4": .lamqTrellis(bits: 4, variant: .rtr),
        "ht2": .lamqTrellis(bits: 2, variant: .ht),
        "ht3": .lamqTrellis(bits: 3, variant: .ht),
        "lm4": .lamqLloydMax(bits: 4),
        "lm5": .lamqLloydMax(bits: 5),
        "lm6": .lamqLloydMax(bits: 6),
        "lm8": .lamqLloydMax(bits: 8),
        "nested4": .lamqNested4,
    ]

    private static func parseMACaQLearnedLevels(parts: [String]) -> QuantizationTarget? {
        if parts.count == 1 { return .macaqLearnedLevels(groupSize: 64) }
        if parts.count == 2, let g = Int(parts[1]), [32, 64, 128].contains(g) {
            return .macaqLearnedLevels(groupSize: g)
        }
        if parts.count == 3, parts[1] == "4", let g = Int(parts[2]), [32, 64, 128].contains(g) {
            return .macaqLearnedLevels(groupSize: g)
        }
        return nil
    }

    private static func parseMACaQVectorCodebook(parts: [String]) -> QuantizationTarget? {
        if parts.count == 1 { return .macaqVectorCodebook(codebookSize: 65_536, groupSize: 64) }
        if parts.count == 2, let val = Int(parts[1]) {
            if [32, 64, 128].contains(val) {
                return .macaqVectorCodebook(codebookSize: 65_536, groupSize: val)
            }
            if (16 ... 65_536).contains(val) {
                return .macaqVectorCodebook(codebookSize: val, groupSize: 64)
            }
        }
        if parts.count == 3, let cb = Int(parts[1]), let g = Int(parts[2]),
           (16 ... 65_536).contains(cb), [32, 64, 128].contains(g) {
            return .macaqVectorCodebook(codebookSize: cb, groupSize: g)
        }
        return nil
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        self = try Self.parse(raw)
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(specString)
    }
}
