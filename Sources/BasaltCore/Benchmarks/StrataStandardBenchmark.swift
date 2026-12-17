import CryptoKit
import Foundation

public enum StandardBenchmarkConformanceStatus: String, Sendable, Codable, Equatable {
    case normative
    case nonNormative = "non_normative"
}

public struct StandardBenchmarkProtocol: Sendable, Codable, Equatable {
    public static let protocolID = "strata-standard-benchmark"
    public static let protocolVersion = 1
    public static let requiredTemperature = 0.0
    public static let requiredTopP = 1.0
    public static let requiredSeed: UInt64 = 42
    public static let maxPromptDriftFraction = 0.02
    public static let sharedPrefixToleranceTokens = 8

    public var protocolID: String
    public var version: Int
    public var temperature: Double
    public var topP: Double
    public var seed: UInt64
    public var corpusSHA256: String

    public init(
        protocolID: String = StandardBenchmarkProtocol.protocolID,
        version: Int = StandardBenchmarkProtocol.protocolVersion,
        temperature: Double = StandardBenchmarkProtocol.requiredTemperature,
        topP: Double = StandardBenchmarkProtocol.requiredTopP,
        seed: UInt64 = StandardBenchmarkProtocol.requiredSeed,
        corpusSHA256: String = StandardSanityEvaluator.canonicalCorpusSHA256
    ) {
        self.protocolID = protocolID
        self.version = version
        self.temperature = temperature
        self.topP = topP
        self.seed = seed
        self.corpusSHA256 = corpusSHA256
    }

    public func missingSamplingPointers() -> [String: String] {
        var missing: [String: String] = [:]
        if protocolID != Self.protocolID || version != Self.protocolVersion {
            missing["/protocol"] = "Expected \(Self.protocolID) v\(Self.protocolVersion)"
        }
        if abs(temperature - Self.requiredTemperature) > 1e-9 {
            missing["/sampling/temperature"] = "Normative benchmark requires temperature=0.0, got \(temperature)"
        }
        if abs(topP - Self.requiredTopP) > 1e-9 {
            missing["/sampling/top_p"] = "Normative benchmark requires top_p=1.0, got \(topP)"
        }
        if seed != Self.requiredSeed {
            missing["/sampling/seed"] = "Normative benchmark requires seed=\(Self.requiredSeed), got \(seed)"
        }
        if corpusSHA256 != StandardSanityEvaluator.canonicalCorpusSHA256 {
            missing["/corpus/sha256"] = "Corpus SHA-256 mismatch"
        }
        return missing
    }
}

public struct StandardBenchmarkConformanceInput: Sendable, Codable, Equatable {
    public var spec: StandardBenchmarkProtocol
    public var maxSharedPrefixTokens: Int
    public var observedCachedTokens: Int
    public var expectedPromptTokens: Int
    public var observedPromptTokens: Int
    public var swapUsedBytes: UInt64

    public init(
        spec: StandardBenchmarkProtocol = StandardBenchmarkProtocol(),
        maxSharedPrefixTokens: Int = 0,
        observedCachedTokens: Int = 0,
        expectedPromptTokens: Int,
        observedPromptTokens: Int,
        swapUsedBytes: UInt64 = 0
    ) {
        self.spec = spec
        self.maxSharedPrefixTokens = maxSharedPrefixTokens
        self.observedCachedTokens = observedCachedTokens
        self.expectedPromptTokens = expectedPromptTokens
        self.observedPromptTokens = observedPromptTokens
        self.swapUsedBytes = swapUsedBytes
    }
}

public enum StandardBenchmarkConformanceCheck: Sendable {
    public static func evaluate(_ input: StandardBenchmarkConformanceInput) -> [String: String] {
        var missing = input.spec.missingSamplingPointers()
        let allowedCached = input.maxSharedPrefixTokens + StandardBenchmarkProtocol.sharedPrefixToleranceTokens
        if input.observedCachedTokens > allowedCached {
            missing["/cache_reuse/cached_tokens"] =
                "Observed cached_tokens \(input.observedCachedTokens) exceeds shared prefix cap \(allowedCached)"
        }
        let denom = Double(max(1, input.expectedPromptTokens))
        let drift = abs(Double(input.observedPromptTokens - input.expectedPromptTokens)) / denom
        if drift > StandardBenchmarkProtocol.maxPromptDriftFraction {
            missing["/prompt/token_drift"] =
                String(format: "Prompt token drift %.3f exceeds 2.0%% threshold", drift)
        }
        if input.swapUsedBytes > 0 {
            missing["/memory/swap_used_bytes"] = "Non-zero swap usage detected: \(input.swapUsedBytes) bytes"
        }
        return missing
    }
}

public enum StandardSanityCategory: String, Sendable, Codable, Equatable {
    case instruction = "I"
    case reasoning = "R"
    case toolJSON = "T"
}

public struct StandardSanityCase: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let category: StandardSanityCategory
    public let prompt: String
    public let expectedSubstring: String?
    public let requiredJSONKeys: [String: String]

    public init(
        id: String,
        category: StandardSanityCategory,
        prompt: String,
        expectedSubstring: String? = nil,
        requiredJSONKeys: [String: String] = [:]
    ) {
        self.id = id
        self.category = category
        self.prompt = prompt
        self.expectedSubstring = expectedSubstring
        self.requiredJSONKeys = requiredJSONKeys
    }
}

public enum StandardSanityEvaluator: Sendable {
    public static let cases: [StandardSanityCase] = [
        StandardSanityCase(id: "I1", category: .instruction, prompt: "Reply with exact word ACKNOWLEDGE only.", expectedSubstring: "ACKNOWLEDGE"),
        StandardSanityCase(id: "I2", category: .instruction, prompt: "Output a 3-item hyphen bullet list.", expectedSubstring: "- "),
        StandardSanityCase(id: "I3", category: .instruction, prompt: "Convert 'hello world' to uppercase.", expectedSubstring: "HELLO WORLD"),
        StandardSanityCase(id: "I4", category: .instruction, prompt: "Return ISO date 2026-12-17 verbatim.", expectedSubstring: "2026-12-17"),
        StandardSanityCase(id: "R1", category: .reasoning, prompt: "What is 17 * 23? Final number only.", expectedSubstring: "391"),
        StandardSanityCase(id: "R2", category: .reasoning, prompt: "If A > B and B > C, is A > C? Answer YES or NO.", expectedSubstring: "YES"),
        StandardSanityCase(id: "R3", category: .reasoning, prompt: "Solve 3x + 5 = 20 for x.", expectedSubstring: "5"),
        StandardSanityCase(id: "R4", category: .reasoning, prompt: "How many edges does a cube have?", expectedSubstring: "12"),
        StandardSanityCase(id: "T1", category: .toolJSON, prompt: "Return JSON {\"tool\":\"search\",\"limit\":5}", requiredJSONKeys: ["tool": "string", "limit": "number"]),
        StandardSanityCase(id: "T2", category: .toolJSON, prompt: "Return JSON {\"ok\":true,\"count\":2}", requiredJSONKeys: ["ok": "bool", "count": "number"]),
        StandardSanityCase(id: "T3", category: .toolJSON, prompt: "Return JSON {\"mode\":\"metal\",\"items\":[\"a\"]}", requiredJSONKeys: ["mode": "string", "items": "array"]),
        StandardSanityCase(id: "T4", category: .toolJSON, prompt: "Return JSON {\"layer\":4,\"active\":false}", requiredJSONKeys: ["layer": "number", "active": "bool"]),
    ]

    public static let canonicalCorpusSHA256: String = {
        let joined = cases.map { "\($0.id)|\($0.category.rawValue)|\($0.prompt)" }.joined(separator: "\n")
        return SHA256.hash(data: Data(joined.utf8)).map { String(format: "%02x", $0) }.joined()
    }()

    public static func evaluate(caseItem: StandardSanityCase, response: String) -> (passed: Bool, failurePointer: String?) {
        let trimmed = response.trimmingCharacters(in: .whitespacesAndNewlines)
        if caseItem.category == .toolJSON {
            if hasDuplicateJSONKeys(trimmed) {
                return (false, "/sanity/\(caseItem.id)/duplicate_json_key")
            }
            guard let data = trimmed.data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            else {
                return (false, "/sanity/\(caseItem.id)/invalid_json")
            }
            for (key, expectedType) in caseItem.requiredJSONKeys {
                guard let val = obj[key], matchesJSONType(val, expected: expectedType) else {
                    return (false, "/sanity/\(caseItem.id)/type_\(key)")
                }
            }
            return (true, nil)
        }
        guard let sub = caseItem.expectedSubstring else { return (!trimmed.isEmpty, nil) }
        return trimmed.contains(sub) ? (true, nil) : (false, "/sanity/\(caseItem.id)/mismatch")
    }

    public static func hasDuplicateJSONKeys(_ text: String) -> Bool {
        var idx = text.startIndex
        return scanForDuplicateKeys(in: text, index: &idx)
    }

    private static func matchesJSONType(_ value: Any, expected: String) -> Bool {
        switch expected {
        case "string":
            return value is String
        case "bool":
            guard let num = value as? NSNumber else { return false }
            return CFGetTypeID(num) == CFBooleanGetTypeID()
        case "number":
            guard let num = value as? NSNumber else { return false }
            return CFGetTypeID(num) != CFBooleanGetTypeID()
        case "array":
            return value is [Any]
        default:
            return true
        }
    }

    private static func scanForDuplicateKeys(in s: String, index: inout String.Index) -> Bool {
        skipWhitespace(in: s, index: &index)
        guard index < s.endIndex else { return false }
        switch s[index] {
        case "{":
            return scanObjectForDuplicateKeys(in: s, index: &index)
        case "[":
            return scanArrayForDuplicateKeys(in: s, index: &index)
        case "\"":
            _ = parseJSONString(in: s, index: &index)
            return false
        default:
            while index < s.endIndex, !",]} \t\r\n".contains(s[index]) {
                s.formIndex(after: &index)
            }
            return false
        }
    }

    private static func scanObjectForDuplicateKeys(in s: String, index: inout String.Index) -> Bool {
        s.formIndex(after: &index)
        var keys: Set<String> = []
        skipWhitespace(in: s, index: &index)
        if index < s.endIndex, s[index] == "}" {
            s.formIndex(after: &index)
            return false
        }
        while index < s.endIndex {
            skipWhitespace(in: s, index: &index)
            guard index < s.endIndex, s[index] == "\"", let key = parseJSONString(in: s, index: &index) else {
                return false
            }
            if !keys.insert(key).inserted { return true }
            skipWhitespace(in: s, index: &index)
            guard index < s.endIndex, s[index] == ":" else { return false }
            s.formIndex(after: &index)
            if scanForDuplicateKeys(in: s, index: &index) { return true }
            skipWhitespace(in: s, index: &index)
            guard index < s.endIndex else { return false }
            if s[index] == "," { s.formIndex(after: &index); continue }
            if s[index] == "}" { s.formIndex(after: &index); return false }
            return false
        }
        return false
    }

    private static func scanArrayForDuplicateKeys(in s: String, index: inout String.Index) -> Bool {
        s.formIndex(after: &index)
        skipWhitespace(in: s, index: &index)
        if index < s.endIndex, s[index] == "]" { s.formIndex(after: &index); return false }
        while index < s.endIndex {
            if scanForDuplicateKeys(in: s, index: &index) { return true }
            skipWhitespace(in: s, index: &index)
            guard index < s.endIndex else { return false }
            if s[index] == "," { s.formIndex(after: &index); continue }
            if s[index] == "]" { s.formIndex(after: &index); return false }
            return false
        }
        return false
    }

    private static func skipWhitespace(in s: String, index: inout String.Index) {
        while index < s.endIndex, s[index].isWhitespace { s.formIndex(after: &index) }
    }

    private static func parseJSONString(in s: String, index: inout String.Index) -> String? {
        guard index < s.endIndex, s[index] == "\"" else { return nil }
        s.formIndex(after: &index)
        var result = ""
        while index < s.endIndex {
            let c = s[index]
            s.formIndex(after: &index)
            if c == "\"" { return result }
            if c == "\\", index < s.endIndex {
                result.append(s[index])
                s.formIndex(after: &index)
            } else {
                result.append(c)
            }
        }
        return nil
    }
}

public struct MacOSFootprintReading: Sendable, Codable, Equatable {
    public let physFootprintBytes: UInt64
    public let compressedBytes: UInt64
    public let swapUsedBytes: UInt64
    public let swapTotalBytes: UInt64
    public let swapIns: UInt64
    public let swapOuts: UInt64

    public init(
        physFootprintBytes: UInt64,
        compressedBytes: UInt64,
        swapUsedBytes: UInt64,
        swapTotalBytes: UInt64,
        swapIns: UInt64,
        swapOuts: UInt64
    ) {
        self.physFootprintBytes = physFootprintBytes
        self.compressedBytes = compressedBytes
        self.swapUsedBytes = swapUsedBytes
        self.swapTotalBytes = swapTotalBytes
        self.swapIns = swapIns
        self.swapOuts = swapOuts
    }
}

public enum MacOSFootprintProbe: Sendable {
    public static func sample() -> MacOSFootprintReading? {
        guard let snap = try? MachVMSampler().sampleChecked() else { return nil }
        let swap = MacOSMemoryReconciler.readSwapUsage()
        return MacOSFootprintReading(
            physFootprintBytes: snap.physFootprintBytes,
            compressedBytes: snap.compressedBytes,
            swapUsedBytes: swap?.usedBytes ?? snap.swapUsedBytes,
            swapTotalBytes: swap?.totalBytes ?? snap.swapTotalBytes,
            swapIns: snap.swapins,
            swapOuts: snap.swapouts
        )
    }
}

public struct ThreeNeedleNIAHCorpus: Sendable, Codable, Equatable {
    public let prompt: String
    public let needles: [String]
    public let targetContextChars: Int

    public init(prompt: String, needles: [String], targetContextChars: Int) {
        self.prompt = prompt
        self.needles = needles
        self.targetContextChars = targetContextChars
    }

    public func score(response: String) -> Double {
        guard !needles.isEmpty else { return 0 }
        let matched = needles.filter { response.contains($0) }.count
        return Double(matched) / Double(needles.count)
    }
}

public enum ThreeNeedleNIAHCorpusBuilder: Sendable {
    public static func build(targetContextChars: Int = 8192, seed: UInt64 = 42) -> ThreeNeedleNIAHCorpus {
        let needles = [
            "ALPHA-\(seed)-731",
            "BETA-\(seed + 1)-409",
            "GAMMA-\(seed + 2)-982",
        ]
        let filler = "The calibrated Metal inference lane evaluates contiguous superblock kernels without page swap. "
        let target = max(1024, targetContextChars)
        var body = ""
        body.reserveCapacity(target + 256)
        let checkpoints = [Int(Double(target) * 0.15), Int(Double(target) * 0.50), Int(Double(target) * 0.85)]
        var inserted = 0
        while body.count < target {
            if inserted < needles.count, body.count >= checkpoints[inserted] {
                body.append(" Record[\(inserted + 1)] secret code is \(needles[inserted]). ")
                inserted += 1
            } else {
                body.append(filler)
            }
        }
        while inserted < needles.count {
            body.append(" Record[\(inserted + 1)] secret code is \(needles[inserted]). ")
            inserted += 1
        }
        body.append("\nList the three secret codes from Record[1], Record[2], and Record[3].")
        return ThreeNeedleNIAHCorpus(prompt: body, needles: needles, targetContextChars: target)
    }
}

public struct StandardBenchmarkReport: Sendable, Codable, Equatable {
    public let protocolSpec: StandardBenchmarkProtocol
    public let conformanceStatus: StandardBenchmarkConformanceStatus
    public let sanityPassedCount: Int
    public let sanityTotalCount: Int
    public let niahScore: Double
    public let footprint: MacOSFootprintReading?
    public var missing: [String: String]

    public init(
        protocolSpec: StandardBenchmarkProtocol,
        conformanceStatus: StandardBenchmarkConformanceStatus,
        sanityPassedCount: Int,
        sanityTotalCount: Int,
        niahScore: Double,
        footprint: MacOSFootprintReading?
    ) {
        self.protocolSpec = protocolSpec
        self.conformanceStatus = conformanceStatus
        self.sanityPassedCount = sanityPassedCount
        self.sanityTotalCount = sanityTotalCount
        self.niahScore = niahScore
        self.footprint = footprint
        self.missing = [:]
    }
}
