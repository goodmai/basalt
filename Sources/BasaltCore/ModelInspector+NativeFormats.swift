import Foundation

enum NativePackedSpanMath: Sendable {
    static let floatDTypes: Set<String> = ["F16", "BF16", "F32"]
    static let packedIntDTypes: Set<String> = ["U8", "I8", "U16", "I16", "U32", "I32"]
    static let signDTypes: Set<String> = ["F16", "BF16", "F32", "I8", "U8"]
    static let tfq6SignDTypes: Set<String> = ["U8", "I8", "U32", "F16", "BF16", "F32"]
    static let strataScaleDTypes: Set<String> = ["F16", "BF16", "F32", "U8"]

    static func byteWidth(forDType dtype: String) -> Int? {
        switch dtype {
        case "U8", "I8", "BOOL", "F8_E4M3", "F8_E5M2": 1
        case "BF16", "F16", "U16", "I16": 2
        case "U32", "I32", "F32": 4
        case "U64", "I64", "F64": 8
        default: nil
        }
    }

    static func verifiedElementCount(_ tensor: ModelInspector.Tensor, allowedDTypes: Set<String>) -> Int? {
        guard allowedDTypes.contains(tensor.dtype),
              tensor.begin >= 0,
              tensor.end >= tensor.begin,
              let elemBytes = byteWidth(forDType: tensor.dtype),
              tensor.byteSpan > 0,
              tensor.byteSpan % elemBytes == 0
        else { return nil }
        let total = tensor.byteSpan / elemBytes
        var remaining = total
        for extent in tensor.shape {
            guard extent > 0, remaining % extent == 0 else { return nil }
            remaining /= extent
        }
        return remaining == 1 ? total : nil
    }

    static func rowByteSpan(_ tensor: ModelInspector.Tensor, allowedDTypes: Set<String>) -> Int? {
        guard !tensor.shape.isEmpty, verifiedElementCount(tensor, allowedDTypes: allowedDTypes) != nil else {
            return nil
        }
        var remaining = tensor.byteSpan
        for extent in tensor.shape.dropLast() {
            guard extent > 0, remaining % extent == 0 else { return nil }
            remaining /= extent
        }
        return remaining > 0 ? remaining : nil
    }

    static func ceilDiv(_ numerator: Int, by divisor: Int) -> Int? {
        guard numerator > 0, divisor > 0 else { return nil }
        let (quotient, remainder) = numerator.quotientAndRemainder(dividingBy: divisor)
        return remainder == 0 ? quotient : quotient + 1
    }

    static func exactInt(_ raw: Any?) -> Int? {
        guard let number = raw as? NSNumber, case .integer(let value) = JSONNumber(number) else { return nil }
        return value
    }

    static func finiteDouble(_ raw: Any?) -> Double? {
        guard let number = raw as? NSNumber else { return nil }
        switch JSONNumber(number) {
        case .boolean: return nil
        case .integer(let value): return Double(value)
        case .floating(let value): return value.isFinite ? value : nil
        }
    }

    static func strictBool(_ raw: Any?) -> Bool? {
        guard let number = raw as? NSNumber, case .boolean(let flag) = JSONNumber(number) else { return nil }
        return flag
    }

    static func strictObject(_ dict: [String: Any], key: String) -> (present: Bool, object: [String: Any]?) {
        guard let raw = dict[key] else { return (false, nil) }
        guard !(raw is NSNull), let object = raw as? [String: Any] else { return (true, nil) }
        return (true, object)
    }
}

extension ModelInspector {
    package struct NF4Spec: Sendable, Equatable {
        package let blockSize: Int
        package let useDoubleQuant: Bool?
        package let nestedBlockSize: Int

        package init(blockSize: Int = 64, useDoubleQuant: Bool? = nil, nestedBlockSize: Int = 256) {
            self.blockSize = blockSize
            self.useDoubleQuant = useDoubleQuant
            self.nestedBlockSize = nestedBlockSize
        }

        package var rateDescriptor: NativePackedRateDescriptor {
            let bnb = BitsAndBytesConfig(
                mode: .fourBit,
                quantType: .nf4,
                useDoubleQuant: useDoubleQuant ?? false,
                blockLayout: BitsAndBytesBlockLayout(blockSize: blockSize, nestedBlockSize: nestedBlockSize)
            )
            let bpw = bnb.effectiveBPW
            return NativePackedRateDescriptor(
                format: (useDoubleQuant ?? false) ? "nf4:dq" : "nf4",
                nominalBits: 4,
                effectiveBitsPerWeight: bpw,
                bytesPerWeight: bpw / 8.0,
                groupSize: blockSize
            )
        }
    }

    package struct QTIPModuleSpec: Sendable, Equatable {
        package let outFeatures: Int?
        package let inFeatures: Int?
        package let bpw: Double?
        package let hasBias: Bool?

        package init(outFeatures: Int? = nil, inFeatures: Int? = nil, bpw: Double? = nil, hasBias: Bool? = nil) {
            self.outFeatures = outFeatures
            self.inFeatures = inFeatures
            self.bpw = bpw
            self.hasBias = hasBias
        }
    }

    package struct QTIPSpec: Sendable, Equatable {
        package let bpw: Double
        package let modules: [String: QTIPModuleSpec]

        package init(bpw: Double, modules: [String: QTIPModuleSpec] = [:]) {
            self.bpw = bpw
            self.modules = modules
        }

        package var rateDescriptor: NativePackedRateDescriptor {
            NativePackedRateDescriptor(
                format: "qtip",
                nominalBits: max(1, Int(bpw.rounded(.down))),
                effectiveBitsPerWeight: bpw,
                bytesPerWeight: bpw / 8.0,
                groupSize: 16
            )
        }
    }

    package struct TFQ6Spec: Sendable, Equatable {
        package let rateX2: Int
        package var bpw: Double { Double(rateX2) * 0.5 }

        package init(rateX2: Int) {
            self.rateX2 = rateX2
        }

        package var rateDescriptor: NativePackedRateDescriptor {
            let bytesPerWeight = Double(1024 * rateX2 + 2) / 16_384.0
            return NativePackedRateDescriptor(
                format: "tfq6",
                nominalBits: max(1, rateX2 / 2),
                effectiveBitsPerWeight: bytesPerWeight * 8.0,
                bytesPerWeight: bytesPerWeight,
                groupSize: 128
            )
        }
    }

    package struct StrataSKSpec: Sendable, Equatable {
        package let bpw: Double
        package let code: StrataSKSuperblockFormat
        package let fwhtBlock: Int?

        package var rateDescriptor: NativePackedRateDescriptor { code.rateDescriptor }
    }
}

extension ModelInspector {
    package enum NativePackedLayout: Sendable, Equatable {
        case nf4(NF4Spec)
        case qtip(QTIPSpec)
        case tfq6(TFQ6Spec)
        case strataSK(StrataSKSpec)
        case invalid

        package var rateDescriptor: NativePackedRateDescriptor? {
            switch self {
            case .nf4(let spec): spec.rateDescriptor
            case .qtip(let spec): spec.rateDescriptor
            case .tfq6(let spec): spec.rateDescriptor
            case .strataSK(let spec): spec.rateDescriptor
            case .invalid: nil
            }
        }

        func measure(_ tensors: [String: Tensor]) -> BitWidth {
            switch self {
            case .nf4(let spec): spec.measure(tensors)
            case .qtip(let spec): spec.measure(tensors)
            case .tfq6(let spec): spec.measure(tensors)
            case .strataSK(let spec): spec.measure(tensors)
            case .invalid: .invalid
            }
        }
    }

    enum PackedManifestResolution: Sendable, Equatable {
        case none
        case packed(PackedLayout)
        case native(NativePackedLayout)
        case gguf([String: GGMLType])
        case conflict(String)
        case invalid(String)
    }
}

extension ModelInspector {
    private static let objectManifestKeys = [
        "quantization", "quantization_config", "gguf_quantization",
        "qtip_quantization", "lamq_quantization", "macaq_quantization",
        "flatquant_quantization", "lirquant_quantization",
    ]

    static func resolvePackedManifest(
        _ config: [String: Any]?,
        floating: FloatingHeaders = .init()
    ) -> PackedManifestResolution {
        guard let config else {
            return (!floating.fp8Modes.isEmpty || !floating.descriptors.isEmpty || floating.conflict)
                ? .invalid("floating packed headers without config.json")
                : .none
        }
        let textEntry = NativePackedSpanMath.strictObject(config, key: "text_config")
        if textEntry.present, textEntry.object == nil {
            return .invalid("text_config must be a JSON object")
        }
        let hasRootQuant = objectManifestKeys.contains { config[$0] != nil }
        if !hasRootQuant, let textConfig = textEntry.object {
            return resolveSingleScope(textConfig, floating: floating)
        }
        let rootRes = resolveSingleScope(config, floating: floating)
        let textRes = textEntry.object.map { resolveSingleScope($0, floating: .init()) } ?? .none
        return mergeScopeResolutions(rootRes, textRes)
    }

    static func measureNativePacked(
        tensors: [String: Tensor],
        config: [String: Any]?,
        floating: FloatingHeaders = .init()
    ) -> BitWidth? {
        switch resolvePackedManifest(config, floating: floating) {
        case .none, .gguf: nil
        case .packed(let layout): layout.measure(tensors)
        case .native(let layout): layout.measure(tensors)
        case .conflict, .invalid: .invalid
        }
    }

    private static func mergeScopeResolutions(
        _ root: PackedManifestResolution,
        _ text: PackedManifestResolution
    ) -> PackedManifestResolution {
        if case .invalid = root { return root }
        if case .invalid = text { return text }
        if case .conflict = root { return root }
        if case .conflict = text { return text }
        if root == .none { return text }
        if text == .none || root == text { return root }
        return .conflict("conflicting packed quantization manifests between root and text_config")
    }

    private static func resolveSingleScope(
        _ json: [String: Any],
        floating: FloatingHeaders
    ) -> PackedManifestResolution {
        if let badKey = invalidManifestObjectKey(in: json) {
            return .invalid("\(badKey) must be a JSON object")
        }
        let collected = collectScopeCandidates(json, floating: floating)
        switch collected {
        case .failure(let terminal): return terminal
        case .success(let candidates):
            if candidates.isEmpty { return .none }
            return candidates.count == 1 ? candidates[0] : .conflict("conflicting packed quantization manifests coexist")
        }
    }

    private static func invalidManifestObjectKey(in json: [String: Any]) -> String? {
        for key in objectManifestKeys {
            let checked = NativePackedSpanMath.strictObject(json, key: key)
            if checked.present, checked.object == nil { return key }
        }
        return nil
    }

    private enum ScopeCollectResult {
        case success([PackedManifestResolution])
        case failure(PackedManifestResolution)
    }

    private static func collectScopeCandidates(
        _ json: [String: Any],
        floating: FloatingHeaders
    ) -> ScopeCollectResult {
        var candidates: [PackedManifestResolution] = []
        if let ggufRaw = json["gguf_quantization"] as? [String: Any] {
            guard let parsed = parseGGUFManifest(ggufRaw) else { return .failure(.invalid("malformed gguf_quantization")) }
            candidates.append(.gguf(parsed))
        }
        if let packedRes = resolvePackedLayoutCandidate(json, floating: floating) {
            if case .invalid = packedRes { return .failure(packedRes) }
            candidates.append(packedRes)
        }
        if let qtipRaw = json["qtip_quantization"] as? [String: Any] {
            guard let spec = QTIPSpec.parse(qtipRaw) else { return .failure(.invalid("malformed qtip_quantization")) }
            candidates.append(.native(.qtip(spec)))
        }
        let sectionRes = resolveQuantSections(json)
        switch sectionRes {
        case .none: break
        case .conflict, .invalid: return .failure(sectionRes)
        case .native, .packed, .gguf: candidates.append(sectionRes)
        }
        return .success(candidates)
    }

    private static func resolvePackedLayoutCandidate(
        _ json: [String: Any],
        floating: FloatingHeaders
    ) -> PackedManifestResolution? {
        if let packed = PackedLayout(json, floating: floating) {
            return packed == .invalid ? .invalid("invalid packed quantization layout") : .packed(packed)
        }
        if json["lamq_quantization"] != nil { return .invalid("malformed lamq_quantization") }
        if json["quantization"] != nil, let legacy = json["quantization_config"] as? [String: Any],
           let legacyPacked = PackedLayout(["quantization_config": legacy], floating: .init()) {
            return legacyPacked == .invalid ? .invalid("invalid packed quantization layout") : .packed(legacyPacked)
        }
        return nil
    }
}

extension ModelInspector {
    private static func parseGGUFManifest(_ raw: [String: Any]) -> [String: GGMLType]? {
        guard !raw.isEmpty else { return nil }
        var modules: [String: GGMLType] = [:]
        modules.reserveCapacity(raw.count)
        for (name, value) in raw {
            guard !name.isEmpty,
                  let entry = value as? [String: Any],
                  let typeName = entry["type"] as? String,
                  let type = GGMLType(name: typeName),
                  type.block.elements > 1
            else { return nil }
            modules[name] = type
        }
        return modules
    }

    private static func resolveQuantSections(_ json: [String: Any]) -> PackedManifestResolution {
        let primary = (json["quantization"] as? [String: Any]).map(parseNativeSection) ?? .none
        let legacy = (json["quantization_config"] as? [String: Any]).map(parseNativeSection) ?? .none
        return mergeScopeResolutions(primary, legacy)
    }

    private static func parseNativeSection(_ q: [String: Any]) -> PackedManifestResolution {
        if let rawMethod = q["quant_method"], !(rawMethod is String) { return .invalid("quant_method must be a string") }
        if let rawMode = q["mode"], !(rawMode is String) { return .invalid("mode must be a string") }
        let tags = Set([q["quant_method"] as? String, q["mode"] as? String].compactMap {
            $0?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        })
        let nf4 = !tags.isDisjoint(with: ["nf4", "bitsandbytes"])
        let tfq6 = !tags.isDisjoint(with: ["tfq6", "tfp6"])
        let strata = !tags.isDisjoint(with: ["strata-sk", "strata_sk"])
        guard [nf4, tfq6, strata].count(where: { $0 }) <= 1 else {
            return .conflict("quant_method and mode declare different packed formats")
        }
        if nf4 {
            return NF4Spec.parse(q, isBitsAndBytes: tags.contains("bitsandbytes") && !tags.contains("nf4"))
        }
        if tfq6 {
            return TFQ6Spec.parse(q).map { .native(.tfq6($0)) } ?? .invalid("malformed tfq6 quantization section")
        }
        if strata {
            return StrataSKSpec.parse(q).map { .native(.strataSK($0)) } ?? .invalid("malformed strata-sk quantization section")
        }
        return .none
    }
}

extension ModelInspector {
    static func defaultNeutrino2AverageBPW(for header: Neutrino2ContainerHeader) -> Double {
        let nativeNF4 = header.kind == .feag3M01 && header.version == 2
            && header.headerEndOffset >= header.headerLength
            && header.headerEndOffset - header.headerLength == NeutrinoFV51Constants.prefixBytes
        return nativeNF4 ? 4 : NeutrinoModelDetectionCore.defaultEffectiveBPW
    }

    static func validateNeutrino2Header(
        _ header: Neutrino2ContainerHeader,
        averageBPW: Double? = nil
    ) -> BitWidth {
        let bpw = averageBPW ?? defaultNeutrino2AverageBPW(for: header)
        guard bpw.isFinite, NeutrinoFV51Constants.validAverageBPWRange.contains(bpw),
              header.kind.supportedVersions.contains(header.version),
              header.headerEndOffset <= header.fileSize,
              !header.tensors.isEmpty
        else { return .invalid }
        let sorted = header.tensors.sorted { $0.offset == $1.offset ? $0.name < $1.name : $0.offset < $1.offset }
        var cursor = header.headerEndOffset
        var seenNames = Set<String>()
        for tensor in sorted {
            guard seenNames.insert(tensor.name).inserted,
                  tensor.offset >= cursor,
                  tensor.nbytes > 0,
                  let end = try? tensor.checkedEndOffset(),
                  end <= header.fileSize,
                  validNeutrino2Span(tensor)
            else { return .invalid }
            cursor = end
        }
        let nominalBits = max(1, Int(bpw.rounded(.up)))
        let label = header.kind == .fv51Mac1 ? "FV51MAC1 Neutrino-2 container" : "FEAG3M01 Neutrino-2 draft container"
        return BitWidth(
            bits: nominalBits,
            description: String(format: "%.2f-bit %@ (nominal %d-bit, %d tensors)", bpw, label, nominalBits, header.tensors.count)
        )
    }

    static func inspectNeutrino2Weights(
        at fileURL: URL,
        under directory: URL? = nil,
        averageBPW: Double? = nil
    ) -> BitWidth {
        guard let header = try? Neutrino2ContainerReader.readHeader(at: fileURL, under: directory) else {
            return .invalid
        }
        return validateNeutrino2Header(header, averageBPW: averageBPW)
    }

    static func inspectNeutrino2Header(
        prefix rawPrefix: RawSpan,
        headerJSON: Data,
        fileSize: UInt64,
        averageBPW: Double? = nil
    ) -> BitWidth {
        guard let header = try? Neutrino2ContainerReader.parseHeader(
            prefix: rawPrefix, headerJSON: headerJSON, fileSize: fileSize
        ) else { return .invalid }
        return validateNeutrino2Header(header, averageBPW: averageBPW)
    }

    private static func validNeutrino2Span(_ tensor: Neutrino2TensorDescriptor) -> Bool {
        guard !tensor.shape.isEmpty, tensor.shape.allSatisfy({ $0 > 0 }) else { return false }
        guard let dt = NeutrinoFV51DType(wireName: tensor.dtype) else { return true }
        let width = UInt64(dt.byteWidth)
        guard tensor.nbytes % width == 0 else { return false }
        var remaining = tensor.nbytes / width
        for extent in tensor.shape {
            let dim = UInt64(extent)
            guard remaining % dim == 0 else { return false }
            remaining /= dim
        }
        return remaining == 1
    }
}
