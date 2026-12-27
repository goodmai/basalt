import Foundation

public struct ModelFacetMetadata: Sendable, Equatable {
    public var author: String?
    public var sizeBytes: Int64?
    public var modifiedAt: Date?
    public var createdAt: Date?
    public var downloads: Int?
    public var likes: Int?
    public var safetensorsTotal: Int64?

    public init() {}

    public init(
        sizeBytes: Int64? = nil,
        modifiedAt: Date? = nil,
        createdAt: Date? = nil,
        downloads: Int? = nil,
        likes: Int? = nil
    ) {
        self.sizeBytes = sizeBytes
        self.modifiedAt = modifiedAt
        self.createdAt = createdAt
        self.downloads = downloads
        self.likes = likes
    }
}

public struct ModelDescriptorFacets: Sendable, Codable, Equatable {
    public var id: String
    public var author: String
    public var name: String
    public var quantization: String?
    public var quantizationAliases: [String] = []
    public var bitWidth: Double?
    public var parameterBillions: Double?
    public var activeParameterBillions: Double?
    public var sizeBytes: Int64?
    public var modifiedAt: Date?
    public var createdAt: Date?
    public var downloads: Int?
    public var likes: Int?
    public var tags: [String] = []

    public init(id: String, author: String, name: String) {
        self.id = id
        self.author = author
        self.name = name
    }

    public var effectiveDate: Date? {
        modifiedAt ?? createdAt
    }

    public var formattedParameterSize: String? {
        guard let params = parameterBillions, params.isFinite, params > 0, params <= 1_000_000 else { return nil }
        if params < 0.5 {
            let scaled = (params * 1_000.0).rounded()
            guard let millions = Int(exactly: scaled) else { return nil }
            return "\(max(1, millions))M"
        }
        let rounded = params.rounded()
        if abs(params - rounded) < 0.001, let integer = Int(exactly: rounded) {
            return "\(integer)B"
        }
        return "\(Self.trimDecimal(params))B"
    }

    public var formattedBitWidth: String? {
        guard let bits = bitWidth, bits.isFinite, bits > 0 else { return nil }
        return Self.trimDecimal(bits)
    }

    public var estimatedRequiredRAMBytes: Int64? {
        if let sizeBytes, sizeBytes > 0 {
            let scaled = (Double(sizeBytes) * 1.15).rounded()
            guard scaled.isFinite, scaled > 0, let exact = Int64(exactly: scaled) else { return nil }
            return exact
        }
        if let params = parameterBillions, params.isFinite, params > 0 {
            let bits = (bitWidth.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }) ?? 16.0
            let estimated = (params * 1_000_000_000.0 * (bits / 8.0) * 1.2).rounded()
            guard estimated.isFinite, estimated > 0, let exact = Int64(exactly: estimated) else { return nil }
            return exact
        }
        return nil
    }

    public static func trimDecimal(_ value: Double) -> String {
        guard value.isFinite else { return "0" }
        let rounded = value.rounded()
        if abs(value - rounded) < 0.000_1, let integer = Int(exactly: rounded) {
            return "\(integer)"
        }
        var formatted = String(format: "%.2f", value)
        while formatted.hasSuffix("0") { formatted.removeLast() }
        if formatted.hasSuffix(".") { formatted.removeLast() }
        return formatted
    }
}

public enum ModelFacetExtractor {
    struct QuantExtraction {
        var quant: String?
        var bits: Double?
        var aliases: [String] = []
        var isPacked = false
    }

    public static func extract(
        id: String,
        tags: [String] = [],
        config: [String: Any]? = nil,
        metadata: ModelFacetMetadata = .init()
    ) -> ModelDescriptorFacets {
        let (author, name) = splitAuthorAndName(id: id, explicitAuthor: metadata.author)
        var facets = ModelDescriptorFacets(id: id, author: author, name: name)
        facets.tags = tags
        facets.sizeBytes = metadata.sizeBytes
        facets.modifiedAt = metadata.modifiedAt
        facets.createdAt = metadata.createdAt
        facets.downloads = metadata.downloads
        facets.likes = metadata.likes

        let nameQuant = extractQuantFromNameAndTags(name: name, tags: tags)
        let configQuant = extractQuantFromConfig(config)
        let merged = mergeQuant(nameQuant: nameQuant, configQuant: configQuant, config: config)
        facets.quantization = merged.quant
        facets.bitWidth = merged.bits
        facets.quantizationAliases = merged.aliases

        let params = extractParameters(name: name, safetensorsTotal: metadata.safetensorsTotal)
        facets.parameterBillions = params.total
        facets.activeParameterBillions = params.active
        return facets
    }

    public static func normalizeQuantToken(_ raw: String) -> String {
        let lowered = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch lowered {
        case "bfloat16": return "bf16"
        case "float16", "f16": return "fp16"
        case "float32", "f32": return "fp32"
        case "float8", "f8", "float8_e4m3fn", "float8_e5m2", "fbgemm_fp8": return "fp8"
        default:
            if lowered.hasSuffix("-bit") {
                return String(lowered.dropLast(4)) + "bit"
            }
            return lowered
        }
    }

    static func tokenize(_ raw: String, splitUnderscore: Bool) -> [String] {
        let chars = Array(raw.lowercased())
        var tokens: [String] = []
        var current = ""
        for idx in chars.indices {
            let ch = chars[idx]
            let isSep: Bool
            if ch == "-" || ch == "/" || ch.isWhitespace || (splitUnderscore && ch == "_") {
                isSep = true
            } else if ch == "." {
                let prevDigit = idx > 0 && chars[idx - 1].isNumber
                let nextDigit = idx + 1 < chars.count && chars[idx + 1].isNumber
                isSep = !(prevDigit && nextDigit)
            } else {
                isSep = false
            }
            if isSep {
                if !current.isEmpty {
                    tokens.append(current)
                    current = ""
                }
            } else {
                current.append(ch)
            }
        }
        if !current.isEmpty { tokens.append(current) }
        return tokens
    }

    static func deduplicate(_ list: [String]) -> [String] {
        var out: [String] = []
        var seen: Set<String> = []
        for item in list {
            let key = item.lowercased()
            if seen.insert(key).inserted { out.append(key) }
        }
        return out
    }

    private static func splitAuthorAndName(id: String, explicitAuthor: String?) -> (String, String) {
        let trimmedExplicit = explicitAuthor?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if let slash = id.firstIndex(of: "/") {
            let prefix = String(id[..<slash])
            let suffix = String(id[id.index(after: slash)...])
            return (trimmedExplicit.isEmpty ? prefix : trimmedExplicit, suffix)
        }
        return (trimmedExplicit, id)
    }
}

extension ModelFacetExtractor {
    static func extractQuantFromNameAndTags(name: String, tags: [String]) -> QuantExtraction {
        let underscoreTokens = tokenize(name, splitUnderscore: false)
        let flatTokens = tokenize(name, splitUnderscore: true)
        var result = QuantExtraction()
        var aliases: [String] = []

        if let bpw = extractBPW(from: flatTokens) {
            result.bits = bpw
            aliases.append("\(ModelDescriptorFacets.trimDecimal(bpw))bpw")
        }
        if let bitSpec = extractExplicitBitToken(from: flatTokens) {
            if result.bits == nil { result.bits = bitSpec.bits }
            aliases.append(bitSpec.label)
        }
        if let gguf = extractGGUFToken(from: underscoreTokens) {
            result.quant = gguf.quant
            if result.bits == nil { result.bits = gguf.bits }
            aliases.append(contentsOf: gguf.aliases)
        }
        applyNamedFormatTokens(flatTokens, into: &result, aliases: &aliases)
        applyTagFallback(tags, into: &result, aliases: &aliases)
        if result.quant == nil {
            result.quant = aliases.first
        }
        result.aliases = deduplicate(aliases)
        return result
    }

    private static func extractBPW(from tokens: [String]) -> Double? {
        for (idx, token) in tokens.enumerated() {
            if token.hasSuffix("bpw") {
                let prefix = String(token.dropLast(3))
                if let val = Double(prefix), val.isFinite, val > 0, val <= 64 {
                    return val
                }
            }
            if token == "bpw", idx > 0, let val = Double(tokens[idx - 1]), val.isFinite, val > 0, val <= 64 {
                return val
            }
        }
        return nil
    }

    private static func extractExplicitBitToken(from tokens: [String]) -> (label: String, bits: Double)? {
        for idx in stride(from: tokens.count - 1, through: 0, by: -1) {
            let token = tokens[idx]
            if token.hasSuffix("bit"), token.count > 3 {
                let num = String(token.dropLast(3))
                if let val = Double(num), val.isFinite, val > 0, val <= 64 {
                    return ("\(ModelDescriptorFacets.trimDecimal(val))bit", val)
                }
            }
            if token == "bit", idx > 0, let val = Double(tokens[idx - 1]), val.isFinite, val > 0, val <= 64 {
                return ("\(ModelDescriptorFacets.trimDecimal(val))bit", val)
            }
        }
        return nil
    }

    private static func extractGGUFToken(from tokens: [String]) -> (quant: String, bits: Double, aliases: [String])? {
        for token in tokens {
            if token.hasPrefix("iq"), token.count >= 5 {
                let rest = token.dropFirst(2)
                if let digit = rest.first?.wholeNumberValue, (1...4).contains(digit), rest.dropFirst().hasPrefix("_") {
                    return (token, Double(digit), [token, "iq\(digit)", "gguf"])
                }
            }
            if token.hasPrefix("q"), token.count >= 4 {
                let rest = token.dropFirst(1)
                if let digit = rest.first?.wholeNumberValue, (2...8).contains(digit), rest.dropFirst().hasPrefix("_") {
                    let suffix = String(rest.dropFirst(2))
                    if suffix == "0" || suffix == "1" || suffix == "k" || suffix.hasPrefix("k_") {
                        var list = [token, "q\(digit)", "gguf"]
                        if suffix.hasPrefix("k_") { list.insert("q\(digit)_k", at: 1) }
                        return (token, Double(digit), list)
                    }
                }
            }
        }
        return nil
    }

    private static func applyNamedFormatTokens(
        _ tokens: [String],
        into result: inout QuantExtraction,
        aliases: inout [String]
    ) {
        let priority: [(String, String, Double?)] = [
            ("macaq", "macaq", nil), ("photon", "photon", nil), ("sinq", "sinq", nil), ("qtip", "qtip", nil),
            ("nvfp4", "nvfp4", 4.0), ("mxfp4", "mxfp4", 4.0), ("mxfp8", "mxfp8", 8.0),
            ("blockfp8", "blockfp8", 8.0), ("dq", "dq", nil), ("fp8", "fp8", 8.0), ("float8", "fp8", 8.0),
            ("bf16", "bf16", 16.0), ("bfloat16", "bf16", 16.0), ("fp16", "fp16", 16.0), ("float16", "fp16", 16.0),
            ("fp32", "fp32", 32.0), ("float32", "fp32", 32.0), ("oq4e", "oq4e", 4.0), ("oq6e", "oq6e", 6.0),
            ("oq8e", "oq8e", 8.0), ("awq", "awq", 4.0), ("gptq", "gptq", 4.0), ("nf4", "nf4", 4.0),
            ("int4", "int4", 4.0), ("int8", "int8", 8.0),
        ]
        let tokenSet = Set(tokens)
        for (needle, canonical, defaultBits) in priority where tokenSet.contains(needle) {
            if result.quant == nil { result.quant = canonical }
            if result.bits == nil { result.bits = defaultBits }
            aliases.append(canonical)
            if canonical == "blockfp8" { aliases.append("fp8") }
        }
        for extra in ["affine", "mlx", "gguf"] where tokenSet.contains(extra) {
            aliases.append(extra)
            if extra == "affine", result.quant == nil { result.quant = "affine" }
        }
    }

    private static func applyTagFallback(
        _ tags: [String],
        into result: inout QuantExtraction,
        aliases: inout [String]
    ) {
        let knownFormats: Set<String> = [
            "macaq", "photon", "sinq", "qtip", "blockfp8", "nvfp4", "mxfp4", "mxfp8",
            "fp8", "bf16", "fp16", "awq", "gptq", "affine",
        ]
        for tag in tags {
            let norm = normalizeQuantToken(tag)
            if norm == "gguf" || norm == "mlx" {
                aliases.append(norm)
                if norm == "gguf", result.quant == nil { result.quant = "gguf" }
            } else if let bitSpec = extractExplicitBitToken(from: [norm]) {
                aliases.append(bitSpec.label)
                if result.quant == nil { result.quant = bitSpec.label }
                if result.bits == nil { result.bits = bitSpec.bits }
            } else if knownFormats.contains(norm) {
                aliases.append(norm)
                if norm == "blockfp8" { aliases.append("fp8") }
                if result.quant == nil { result.quant = norm }
                if result.bits == nil { result.bits = defaultBitsForMethod(norm) }
            }
        }
    }
}

extension ModelFacetExtractor {
    private static func packedQuantization(_ section: [String: Any]) -> QuantExtraction? {
        if let macaq = section["macaq_quantization"] as? [String: Any],
           let modules = macaq["modules"] as? [String: [String: Any]], !modules.isEmpty {
            let bits = readBits(from: macaq) ?? uniformBits(modules)
            return packedFormat("macaq", bits: bits)
        }
        if let qtip = section["qtip_quantization"] as? [String: Any], let bits = readBits(from: qtip) {
            return packedFormat("qtip", bits: bits)
        }
        guard let modules = section["gguf_quantization"] as? [String: [String: Any]], !modules.isEmpty else { return nil }
        var names = Set<String>()
        for module in modules.values {
            guard let name = module["type"] as? String, name.utf8.count <= 8 else { return nil }
            if names.insert(name).inserted, ggufFormat(name) == nil { return nil }
        }
        guard names.count == 1, let name = names.first else {
            return QuantExtraction(quant: "gguf", aliases: ["gguf"])
        }
        return ggufFormat(name)
    }

    private static func packedFormat(_ name: String, bits: Double?) -> QuantExtraction {
        var aliases = [name]
        if let bits {
            let width = ModelDescriptorFacets.trimDecimal(bits)
            aliases.append(contentsOf: [width + "bit", width + "bpw"])
        }
        return QuantExtraction(quant: name, bits: bits, aliases: aliases)
    }

    private static func uniformBits(_ modules: [String: [String: Any]]) -> Double? {
        guard let first = modules.values.first, let width = readBits(from: first),
              modules.values.allSatisfy({ readBits(from: $0) == width }) else { return nil }
        return width
    }

    private static func ggufFormat(_ name: String) -> QuantExtraction? {
        guard let type = GGMLType(name: name) else { return nil }
        if type == .mxfp4 {
            return QuantExtraction(quant: "mxfp4", bits: 4, aliases: ["gguf", "mxfp4", "4bit"])
        }
        let raw = name.lowercased()
        var token = raw
        if let suffix = name.firstIndex(where: \.isUppercase) {
            token = String(name[..<suffix]) + "_" + name[suffix...].lowercased()
        }
        guard let format = extractGGUFToken(from: [token]) else { return nil }
        let aliases = deduplicate(format.aliases + [raw, ModelDescriptorFacets.trimDecimal(format.bits) + "bit"])
        return QuantExtraction(quant: format.quant, bits: format.bits, aliases: aliases)
    }
}

extension ModelFacetExtractor {
    static func extractQuantFromConfig(_ config: [String: Any]?) -> QuantExtraction {
        guard let config else { return QuantExtraction() }
        let direct = extractQuantSection(config)
        if direct.quant != nil || direct.bits != nil {
            return direct
        }
        if let textConfig = config["text_config"] as? [String: Any] {
            return extractQuantSection(textConfig)
        }
        return QuantExtraction()
    }

    static func defaultBitsForMethod(_ method: String) -> Double? {
        switch method {
        case "nvfp4", "mxfp4", "nf4", "awq", "gptq", "int4": return 4.0
        case "mxfp8", "fp8", "blockfp8", "int8": return 8.0
        case "bf16", "fp16": return 16.0
        case "fp32": return 32.0
        default: return nil
        }
    }

    static func mergeQuant(
        nameQuant: QuantExtraction,
        configQuant: QuantExtraction,
        config: [String: Any]?
    ) -> QuantExtraction {
        if configQuant.isPacked { return configQuant }
        if configQuant.quant != nil || configQuant.bits != nil {
            var merged = configQuant
            if merged.quant == nil { merged.quant = nameQuant.quant }
            let staleDType = ["bf16", "fp16", "fp32"].contains(nameQuant.quant ?? "")
            if merged.bits == nil, !staleDType { merged.bits = nameQuant.bits }
            let extraAliases = configQuant.bits != nil
                ? nameQuant.aliases.filter { !$0.hasSuffix("bit") && !$0.hasSuffix("bpw") }
                : nameQuant.aliases
            merged.aliases = deduplicate(configQuant.aliases + extraAliases.filter { !["bf16", "fp16", "fp32"].contains($0) })
            return merged
        }
        if nameQuant.quant != nil || nameQuant.bits != nil {
            return nameQuant
        }
        if let dtype = (config?["torch_dtype"] as? String) ?? (config?["dtype"] as? String) {
            let norm = normalizeQuantToken(dtype)
            if let bits = defaultBitsForMethod(norm) {
                return QuantExtraction(quant: norm, bits: bits, aliases: [norm])
            }
        }
        return QuantExtraction()
    }

    private static func extractQuantSection(_ section: [String: Any]) -> QuantExtraction {
        if var packed = packedQuantization(section) {
            packed.isPacked = true
            return packed
        }
        var result = QuantExtraction()
        var aliases: [String] = []
        if let macaq = section["macaq"] as? [String: Any] {
            result.quant = "macaq"
            result.bits = readBits(from: macaq)
            aliases.append("macaq")
        }
        if let quant = section["quantization"] as? [String: Any] {
            applyConfigDict(quant, into: &result, aliases: &aliases)
        }
        if let quantConfig = section["quantization_config"] as? [String: Any] {
            applyConfigDict(quantConfig, into: &result, aliases: &aliases)
        }
        result.aliases = deduplicate(aliases)
        return result
    }

    private static func applyConfigDict(
        _ dict: [String: Any],
        into result: inout QuantExtraction,
        aliases: inout [String]
    ) {
        if let bits = readBits(from: dict) {
            result.bits = bits
            aliases.append("\(ModelDescriptorFacets.trimDecimal(bits))bit")
        }
        let rawMethod = (dict["quant_method"] as? String) ?? (dict["mode"] as? String)
        if let rawMethod, !rawMethod.isEmpty {
            let norm = normalizeQuantToken(rawMethod)
            if norm == "affine" || norm == "mlx" {
                aliases.append(norm)
            } else {
                result.quant = norm
                aliases.append(norm)
                if norm == "blockfp8" { aliases.append("fp8") }
            }
            if result.bits == nil {
                result.bits = defaultBitsForMethod(norm)
            }
        }
        if result.quant == nil, let bits = result.bits {
            result.quant = "\(ModelDescriptorFacets.trimDecimal(bits))bit"
        }
    }

    private static func readBits(from dict: [String: Any]) -> Double? {
        for key in ["avg_bits", "effective_bits", "moe_bpw", "bpw", "bits", "w_bit"] {
            if let value = numericDouble(dict[key]), value > 0, value <= 64 {
                return value
            }
        }
        return nil
    }

    private static func numericDouble(_ raw: Any?) -> Double? {
        guard let raw else { return nil }
        if let number = raw as? NSNumber {
            if CFGetTypeID(number) == CFBooleanGetTypeID() { return nil }
            let value = number.doubleValue
            return value.isFinite ? value : nil
        }
        if let text = raw as? String, let value = Double(text), value.isFinite {
            return value
        }
        return nil
    }
}

extension ModelFacetExtractor {
    static func extractParameters(
        name: String,
        safetensorsTotal: Int64?
    ) -> (total: Double?, active: Double?) {
        let tokens = tokenize(name, splitUnderscore: true)
        var total: Double?
        var active: Double?
        for token in tokens {
            if let moe = parseMoEProductToken(token) {
                if total == nil { total = moe }
            } else if let activeVal = parseActiveParamToken(token) {
                if active == nil { active = activeVal }
            } else if let effectiveVal = parseEffectiveParamToken(token) {
                if total == nil { total = effectiveVal }
            } else if let plain = parsePlainParamToken(token) {
                if total == nil { total = plain }
            }
        }
        if total == nil, let safetensorsTotal, safetensorsTotal > 0 {
            let billions = Double(safetensorsTotal) / 1_000_000_000.0
            if billions.isFinite, billions > 0, billions <= 10_000 {
                total = billions
            }
        }
        return (total, active)
    }

    private static func parseMoEProductToken(_ token: String) -> Double? {
        guard token.hasSuffix("b"), let xIndex = token.firstIndex(of: "x") else { return nil }
        let left = token[..<xIndex]
        let right = token[token.index(after: xIndex)..<token.index(before: token.endIndex)]
        guard let experts = Double(left), let perExpert = Double(right),
              experts.isFinite, perExpert.isFinite,
              experts >= 2, experts <= 512, perExpert > 0, perExpert <= 10_000 else { return nil }
        let total = experts * perExpert
        return total.isFinite && total <= 10_000 ? total : nil
    }

    private static func parseActiveParamToken(_ token: String) -> Double? {
        guard token.hasPrefix("a"), token.hasSuffix("b"), token.count >= 3 else { return nil }
        let mid = String(token.dropFirst().dropLast())
        guard let val = Double(mid), val.isFinite, val > 0, val <= 10_000 else { return nil }
        return val
    }

    private static func parseEffectiveParamToken(_ token: String) -> Double? {
        guard token.hasPrefix("e"), token.hasSuffix("b"), token.count >= 3 else { return nil }
        let mid = String(token.dropFirst().dropLast())
        guard let val = Double(mid), val.isFinite, val > 0, val <= 10_000 else { return nil }
        return val
    }

    private static func parsePlainParamToken(_ token: String) -> Double? {
        guard let first = token.first, first.isNumber, let last = token.last else { return nil }
        let body = String(token.dropLast())
        guard let val = Double(body), val.isFinite, val > 0 else { return nil }
        switch last {
        case "b": return val <= 10_000 ? val : nil
        case "m": return val >= 1 && val <= 100_000 ? val / 1_000.0 : nil
        case "t": return val <= 100 ? val * 1_000.0 : nil
        default: return nil
        }
    }
}
