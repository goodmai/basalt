import Foundation

public enum SolverBTXMacroFamily: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case combinatorialPermutation = "combinatorial_permutation"
    case deterministicTactical = "deterministic_tactical"
    case stochasticEquity = "stochastic_equity"

    public var index: Int {
        switch self {
        case .combinatorialPermutation: 0
        case .deterministicTactical: 1
        case .stochasticEquity: 2
        }
    }

    public var defaultHeadFamily: SolverBTXHeadFamily {
        switch self {
        case .combinatorialPermutation, .deterministicTactical: .policyValue
        case .stochasticEquity: .cubelessEquity5
        }
    }
}

public enum SolverBTXHeadFamily: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case policyValue = "policy_value"
    case cubelessEquity5 = "cubeless_equity_5"

    public var index: Int {
        switch self {
        case .policyValue: 0
        case .cubelessEquity5: 1
        }
    }

    public var outputCount: Int {
        switch self {
        case .policyValue: 1
        case .cubelessEquity5: 5
        }
    }
}

public enum SolverBTXDomain: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case rubik
    case chess
    case chess960
    case draughts100
    case checkers
    case backgammon
    case narde

    public var macroFamily: SolverBTXMacroFamily {
        switch self {
        case .rubik: .combinatorialPermutation
        case .chess, .chess960, .draughts100, .checkers: .deterministicTactical
        case .backgammon, .narde: .stochasticEquity
        }
    }

    public var headFamily: SolverBTXHeadFamily {
        macroFamily.defaultHeadFamily
    }
}

public enum SolverBTXUpcyclingError: Error, Sendable, Equatable {
    case invalidRouterDims(String)
    case invalidAdapterSpec(String)
    case duplicateSlot(Int)
    case slotOutOfRange(Int, expertCount: Int)
    case incompleteSlotCoverage(missing: [Int])
    case headRoutingMismatch(domain: SolverBTXDomain, expected: SolverBTXHeadFamily, actual: SolverBTXHeadFamily)
    case adapterDomainMismatch(slot: Int, expected: SolverBTXDomain, actual: SolverBTXDomain)
    case duplicateAdapterName(String)
    case adapterSpecMismatch(slot: Int)
    case missingDoRAMagnitude(String)
    case unsupportedDType(tensor: String, dtype: String)
    case shapeMismatch(tensor: String, expected: [Int], actual: [Int])
    case nonFiniteTensor(String)
    case externalAdaptersForbidden([String])
    case invalidManifest(String)
}

public struct SolverBTXMacroRouterDims: Sendable, Codable, Equatable {
    public let latentDimensions, hiddenDimensions, macroFamilyCount, headFamilyCount: Int
    public let valueOutputCount, cubelessEquityOutputCount: Int

    enum CodingKeys: String, CodingKey {
        case latentDimensions = "latent_dimensions", hiddenDimensions = "hidden_dimensions"
        case macroFamilyCount = "macro_family_count", headFamilyCount = "head_family_count"
        case valueOutputCount = "value_output_count", cubelessEquityOutputCount = "cubeless_equity_output_count"
    }

    public init(
        latentDimensions: Int,
        hiddenDimensions: Int,
        macroFamilyCount: Int = SolverBTXMacroFamily.allCases.count,
        headFamilyCount: Int = SolverBTXHeadFamily.allCases.count,
        valueOutputCount: Int = SolverBTXHeadFamily.policyValue.outputCount,
        cubelessEquityOutputCount: Int = SolverBTXHeadFamily.cubelessEquity5.outputCount
    ) {
        self.latentDimensions = latentDimensions; self.hiddenDimensions = hiddenDimensions
        self.macroFamilyCount = macroFamilyCount; self.headFamilyCount = headFamilyCount
        self.valueOutputCount = valueOutputCount; self.cubelessEquityOutputCount = cubelessEquityOutputCount
    }
}

public struct SolverBTXTokenRouterDims: Sendable, Codable, Equatable {
    public let latentDimensions, moeIntermediateSize, condLayers: Int
    public let numSharedExperts, numRoutedExperts, tokenTopK: Int

    enum CodingKeys: String, CodingKey {
        case latentDimensions = "latent_dimensions", moeIntermediateSize = "moe_intermediate_size"
        case condLayers = "cond_layers", numSharedExperts = "num_shared_experts"
        case numRoutedExperts = "num_routed_experts", tokenTopK = "token_top_k"
    }

    public init(
        latentDimensions: Int,
        moeIntermediateSize: Int,
        condLayers: Int,
        numSharedExperts: Int = 2,
        numRoutedExperts: Int = 14,
        tokenTopK: Int = 2
    ) {
        self.latentDimensions = latentDimensions; self.moeIntermediateSize = moeIntermediateSize
        self.condLayers = condLayers; self.numSharedExperts = numSharedExperts
        self.numRoutedExperts = numRoutedExperts; self.tokenTopK = tokenTopK
    }
}

public struct SolverBTXRouterDims: Sendable, Codable, Equatable {
    public let macro: SolverBTXMacroRouterDims
    public let token: SolverBTXTokenRouterDims
    public let attentionHeads, operatorDimensions, actionCount: Int

    enum CodingKeys: String, CodingKey {
        case macro, token, attentionHeads = "attention_heads"
        case operatorDimensions = "operator_dimensions", actionCount = "action_count"
    }

    public init(
        macro: SolverBTXMacroRouterDims,
        token: SolverBTXTokenRouterDims,
        attentionHeads: Int,
        operatorDimensions: Int,
        actionCount: Int = 4672
    ) {
        self.macro = macro; self.token = token
        self.attentionHeads = attentionHeads; self.operatorDimensions = operatorDimensions
        self.actionCount = actionCount
    }

    public func validate() throws(SolverBTXUpcyclingError) {
        let d = macro.latentDimensions
        guard d > 0, d == token.latentDimensions else {
            throw .invalidRouterDims("macro and token latentDimensions must be positive and equal")
        }
        guard macro.hiddenDimensions == max(32, d) else {
            throw .invalidRouterDims("macro hiddenDimensions must equal max(32, latentDimensions)")
        }
        guard macro.macroFamilyCount == SolverBTXMacroFamily.allCases.count,
              macro.headFamilyCount == SolverBTXHeadFamily.allCases.count else {
            throw .invalidRouterDims("macroFamilyCount and headFamilyCount must match enum cases")
        }
        guard macro.valueOutputCount == SolverBTXHeadFamily.policyValue.outputCount,
              macro.cubelessEquityOutputCount == SolverBTXHeadFamily.cubelessEquity5.outputCount else {
            throw .invalidRouterDims("head output counts must be 1 for policy_value and 5 for cubeless_equity_5")
        }
        guard attentionHeads > 0, d % attentionHeads == 0,
              operatorDimensions > 0, operatorDimensions < d, actionCount > 0 else {
            throw .invalidRouterDims("invalid attentionHeads, operatorDimensions, or actionCount")
        }
        guard token.condLayers > 0, token.condLayers <= 128,
              token.moeIntermediateSize > 0, token.moeIntermediateSize <= 65_536,
              token.numSharedExperts > 0, token.numSharedExperts <= 64,
              token.numRoutedExperts > 0, token.numRoutedExperts <= 512,
              d <= 16_384,
              token.tokenTopK > 0, token.tokenTopK <= token.numRoutedExperts else {
            throw .invalidRouterDims("token MoE layer or expert dimensions exceed canonical bounds")
        }
        let (perExpert, o1) = token.moeIntermediateSize.multipliedReportingOverflow(by: d)
        let (perLayer, o2) = perExpert.multipliedReportingOverflow(by: token.numRoutedExperts)
        let (allLayers, o3) = perLayer.multipliedReportingOverflow(by: token.condLayers)
        let (totalBytes, o4) = allLayers.multipliedReportingOverflow(by: 12)
        guard !o1, !o2, !o3, !o4, totalBytes <= 68_719_476_736 else {
            throw .invalidRouterDims("stacked expert tensor byte budget overflows or exceeds 64 GiB")
        }
    }
}

public struct SolverBTXAdapterSpec: Sendable, Codable, Equatable {
    public static let validRankRange = 1 ... 256
    public static let maxAlpha: Float = 1024.0

    public let domain: SolverBTXDomain
    public let adapterName: String
    public let rank: Int
    public let alpha: Float
    public let useDoRA: Bool
    public let useRsLoRA: Bool

    enum CodingKeys: String, CodingKey {
        case domain, adapterName = "adapter_name", rank, alpha
        case useDoRA = "use_dora", useRsLoRA = "use_rslora"
    }

    public init(
        domain: SolverBTXDomain,
        adapterName: String,
        rank: Int,
        alpha: Float,
        useDoRA: Bool = true,
        useRsLoRA: Bool = false
    ) {
        self.domain = domain; self.adapterName = adapterName; self.rank = rank
        self.alpha = alpha; self.useDoRA = useDoRA; self.useRsLoRA = useRsLoRA
    }

    public var scale: Float {
        let denom = useRsLoRA ? Foundation.sqrt(Float(max(1, rank))) : Float(max(1, rank))
        return alpha / denom
    }

    public func validate() throws(SolverBTXUpcyclingError) {
        guard SolverBTXUpcyclingPlanner.isSafeIdentifier(adapterName) else {
            throw .invalidAdapterSpec("unsafe adapterName '\(adapterName)'")
        }
        guard Self.validRankRange.contains(rank) else {
            throw .invalidAdapterSpec("rank \(rank) outside \(Self.validRankRange)")
        }
        guard alpha.isFinite, alpha > 0, alpha <= Self.maxAlpha else {
            throw .invalidAdapterSpec("alpha \(alpha) must be finite in (0, \(Self.maxAlpha)]")
        }
    }
}

public struct SolverBTXSlotAssignmentRequest: Sendable, Codable, Equatable {
    public let slotIndex: Int
    public let domain: SolverBTXDomain
    public let headFamily: SolverBTXHeadFamily
    public let adapter: SolverBTXAdapterSpec

    enum CodingKeys: String, CodingKey {
        case slotIndex = "slot_index", domain, headFamily = "head_family", adapter
    }

    public init(slotIndex: Int, domain: SolverBTXDomain, headFamily: SolverBTXHeadFamily, adapter: SolverBTXAdapterSpec) {
        self.slotIndex = slotIndex; self.domain = domain; self.headFamily = headFamily; self.adapter = adapter
    }
}

public struct SolverBTXExpertSlotAssignment: Sendable, Codable, Equatable {
    public let slotIndex: Int
    public let domain: SolverBTXDomain
    public let macroFamily: SolverBTXMacroFamily
    public let headFamily: SolverBTXHeadFamily
    public let adapter: SolverBTXAdapterSpec

    enum CodingKeys: String, CodingKey {
        case slotIndex = "slot_index", domain, macroFamily = "macro_family"
        case headFamily = "head_family", adapter
    }

    public init(
        slotIndex: Int,
        domain: SolverBTXDomain,
        macroFamily: SolverBTXMacroFamily,
        headFamily: SolverBTXHeadFamily,
        adapter: SolverBTXAdapterSpec
    ) {
        self.slotIndex = slotIndex; self.domain = domain; self.macroFamily = macroFamily
        self.headFamily = headFamily; self.adapter = adapter
    }
}

public struct SolverBTXModelIdentity: Sendable, Codable, Equatable {
    public let schemaVersion, tensorCount: Int
    public let modelType, architecture, baseModelId, weightsFilename: String

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version", modelType = "model_type", architecture
        case baseModelId = "base_model_id", weightsFilename = "weights_filename", tensorCount = "tensor_count"
    }

    public init(
        schemaVersion: Int = SolverBTXUpcyclingPlanner.requiredSchemaVersion,
        modelType: String = SolverBTXUpcyclingPlanner.requiredModelType,
        architecture: String = SolverBTXUpcyclingPlanner.requiredArchitecture,
        baseModelId: String = SolverBTXUpcyclingPlanner.defaultBaseModelId,
        weightsFilename: String = "model.safetensors",
        tensorCount: Int
    ) {
        self.schemaVersion = schemaVersion; self.modelType = modelType; self.architecture = architecture
        self.baseModelId = baseModelId; self.weightsFilename = weightsFilename; self.tensorCount = tensorCount
    }
}

public struct SolverBTXUpcyclingPlan: Sendable, Codable, Equatable {
    public let baseModelId: String
    public let routerDims: SolverBTXRouterDims
    public let slotAssignments: [SolverBTXExpertSlotAssignment]
    public let externalAdapters: [String]

    enum CodingKeys: String, CodingKey {
        case baseModelId = "base_model_id", routerDims = "router_dims"
        case slotAssignments = "slot_assignments", externalAdapters = "external_adapters"
    }

    public init(
        baseModelId: String,
        routerDims: SolverBTXRouterDims,
        slotAssignments: [SolverBTXExpertSlotAssignment],
        externalAdapters: [String] = []
    ) {
        self.baseModelId = baseModelId; self.routerDims = routerDims
        self.slotAssignments = slotAssignments; self.externalAdapters = externalAdapters
    }
}

public struct SolverBTXUpcyclingManifest: Sendable, Codable, Equatable {
    public let identity: SolverBTXModelIdentity
    public let requiresExternalAdapters: Bool
    public let externalAdapters: [String]
    public let routerDims: SolverBTXRouterDims
    public let slotAssignments: [SolverBTXExpertSlotAssignment]
    public let layerPrefixes: [String]

    enum CodingKeys: String, CodingKey {
        case identity, requiresExternalAdapters = "requires_external_adapters"
        case externalAdapters = "external_adapters", routerDims = "router_dims"
        case slotAssignments = "slot_assignments", layerPrefixes = "layer_prefixes"
    }

    public init(
        identity: SolverBTXModelIdentity,
        requiresExternalAdapters: Bool = false,
        externalAdapters: [String] = [],
        routerDims: SolverBTXRouterDims,
        slotAssignments: [SolverBTXExpertSlotAssignment],
        layerPrefixes: [String]
    ) {
        self.identity = identity; self.requiresExternalAdapters = requiresExternalAdapters
        self.externalAdapters = externalAdapters; self.routerDims = routerDims
        self.slotAssignments = slotAssignments; self.layerPrefixes = layerPrefixes
    }
}

public enum SolverBTXUpcyclingPlanner: Sendable {
    public static let requiredSchemaVersion = 4
    public static let requiredModelType = "basalt-ts-v4-dualrouter"
    public static let requiredArchitecture = "TS-LAJEPA-MoE-v4"
    public static let defaultBaseModelId = "TS-20"

    public static func plan(
        baseModelId: String = defaultBaseModelId,
        routerDims: SolverBTXRouterDims,
        requests: [SolverBTXSlotAssignmentRequest]
    ) throws(SolverBTXUpcyclingError) -> SolverBTXUpcyclingPlan {
        guard isSafeIdentifier(baseModelId) else {
            throw .invalidManifest("unsafe baseModelId '\(baseModelId)'")
        }
        try routerDims.validate()
        let validated = try validateAndBuildSlots(requests, expertCount: routerDims.token.numRoutedExperts)
        let plan = SolverBTXUpcyclingPlan(
            baseModelId: baseModelId,
            routerDims: routerDims,
            slotAssignments: validated,
            externalAdapters: []
        )
        try validatePlan(plan)
        return plan
    }

    public static func planDefault(
        baseModelId: String = defaultBaseModelId,
        routerDims: SolverBTXRouterDims,
        adapters: [SolverBTXAdapterSpec]
    ) throws(SolverBTXUpcyclingError) -> SolverBTXUpcyclingPlan {
        try routerDims.validate()
        let expertCount = routerDims.token.numRoutedExperts
        guard !adapters.isEmpty, expertCount >= adapters.count else {
            throw .invalidManifest("default BTX planning requires 1...\(expertCount) adapters")
        }
        let ordered = try orderUniqueDomainAdapters(adapters)
        let baseQuota = expertCount / ordered.count
        let remainder = expertCount % ordered.count
        var requests: [SolverBTXSlotAssignmentRequest] = []
        requests.reserveCapacity(expertCount)
        var nextSlot = 0
        for (idx, adapter) in ordered.enumerated() {
            let count = baseQuota + (idx < remainder ? 1 : 0)
            for _ in 0 ..< count {
                requests.append(SolverBTXSlotAssignmentRequest(
                    slotIndex: nextSlot,
                    domain: adapter.domain,
                    headFamily: adapter.domain.headFamily,
                    adapter: adapter
                ))
                nextSlot += 1
            }
        }
        return try plan(baseModelId: baseModelId, routerDims: routerDims, requests: requests)
    }

    public static func buildManifest(
        plan: SolverBTXUpcyclingPlan,
        weightsFilename: String = "model.safetensors",
        tensorCount: Int
    ) throws(SolverBTXUpcyclingError) -> SolverBTXUpcyclingManifest {
        try validatePlan(plan)
        var prefixes: [String] = []
        prefixes.reserveCapacity(plan.routerDims.token.condLayers)
        for idx in 0 ..< plan.routerDims.token.condLayers {
            prefixes.append("blocks.\(idx).moe")
        }
        let identity = SolverBTXModelIdentity(
            baseModelId: plan.baseModelId,
            weightsFilename: weightsFilename,
            tensorCount: tensorCount
        )
        let manifest = SolverBTXUpcyclingManifest(
            identity: identity,
            requiresExternalAdapters: false,
            externalAdapters: [],
            routerDims: plan.routerDims,
            slotAssignments: plan.slotAssignments,
            layerPrefixes: prefixes
        )
        try validateManifest(manifest)
        return manifest
    }
}

extension SolverBTXUpcyclingPlanner {
    public static func validatePlan(_ plan: SolverBTXUpcyclingPlan) throws(SolverBTXUpcyclingError) {
        guard isSafeIdentifier(plan.baseModelId) else {
            throw .invalidManifest("unsafe baseModelId '\(plan.baseModelId)'")
        }
        guard plan.externalAdapters.isEmpty else {
            throw .externalAdaptersForbidden(plan.externalAdapters)
        }
        try plan.routerDims.validate()
        let requests = plan.slotAssignments.map {
            SolverBTXSlotAssignmentRequest(
                slotIndex: $0.slotIndex, domain: $0.domain, headFamily: $0.headFamily, adapter: $0.adapter
            )
        }
        let checked = try validateAndBuildSlots(requests, expertCount: plan.routerDims.token.numRoutedExperts)
        guard checked == plan.slotAssignments.sorted(by: { $0.slotIndex < $1.slotIndex }) else {
            throw .invalidManifest("slotAssignments macroFamily does not match domain")
        }
    }

    public static func validateManifest(_ manifest: SolverBTXUpcyclingManifest) throws(SolverBTXUpcyclingError) {
        let id = manifest.identity
        guard id.schemaVersion >= requiredSchemaVersion,
              id.modelType == requiredModelType,
              id.architecture == requiredArchitecture,
              isSafeIdentifier(id.baseModelId),
              isSafeFilename(id.weightsFilename),
              id.tensorCount > 0 else {
            throw .invalidManifest("manifest identity violates TS-LAJEPA-MoE-v4 contract")
        }
        guard !manifest.requiresExternalAdapters else {
            throw .externalAdaptersForbidden(manifest.externalAdapters)
        }
        guard manifest.externalAdapters.isEmpty else {
            throw .externalAdaptersForbidden(manifest.externalAdapters)
        }
        let plan = SolverBTXUpcyclingPlan(
            baseModelId: id.baseModelId,
            routerDims: manifest.routerDims,
            slotAssignments: manifest.slotAssignments,
            externalAdapters: manifest.externalAdapters
        )
        try validatePlan(plan)
        guard manifest.layerPrefixes.count == manifest.routerDims.token.condLayers else {
            throw .invalidManifest("layerPrefixes count must match condLayers")
        }
        for (idx, prefix) in manifest.layerPrefixes.enumerated() where prefix != "blocks.\(idx).moe" {
            throw .invalidManifest("unexpected layer prefix '\(prefix)' at layer \(idx)")
        }
    }

    public static func isSafeIdentifier(_ value: String) -> Bool {
        guard !value.isEmpty, value.count <= 64 else { return false }
        for scalar in value.unicodeScalars {
            let ok = (scalar.value >= 48 && scalar.value <= 57)
                || (scalar.value >= 65 && scalar.value <= 90)
                || (scalar.value >= 97 && scalar.value <= 122)
                || scalar == "_" || scalar == "-"
            if !ok { return false }
        }
        return true
    }

    public static func isSafeFilename(_ value: String) -> Bool {
        !value.isEmpty && !value.contains("\0") && !value.contains("/") && !value.contains("\\")
            && value != "." && value != ".."
            && value.unicodeScalars.allSatisfy { $0.value >= 0x20 && $0.value != 0x7F }
    }

    private static func orderUniqueDomainAdapters(
        _ adapters: [SolverBTXAdapterSpec]
    ) throws(SolverBTXUpcyclingError) -> [SolverBTXAdapterSpec] {
        var byDomain: [SolverBTXDomain: SolverBTXAdapterSpec] = [:]
        var namesSeen: Set<String> = []
        for adapter in adapters {
            try adapter.validate()
            guard byDomain[adapter.domain] == nil else {
                throw .invalidManifest("duplicate adapter for domain '\(adapter.domain.rawValue)'")
            }
            guard namesSeen.insert(adapter.adapterName).inserted else {
                throw .duplicateAdapterName(adapter.adapterName)
            }
            byDomain[adapter.domain] = adapter
        }
        var ordered: [SolverBTXAdapterSpec] = []
        ordered.reserveCapacity(byDomain.count)
        for domain in SolverBTXDomain.allCases {
            if let adapter = byDomain[domain] {
                ordered.append(adapter)
            }
        }
        return ordered
    }

    private static func validateAndBuildSlots(
        _ requests: [SolverBTXSlotAssignmentRequest],
        expertCount: Int
    ) throws(SolverBTXUpcyclingError) -> [SolverBTXExpertSlotAssignment] {
        var slotsSeen: [Int: SolverBTXExpertSlotAssignment] = [:]
        var adapterDomain: [String: SolverBTXDomain] = [:]
        for req in requests {
            guard req.slotIndex >= 0, req.slotIndex < expertCount else {
                throw .slotOutOfRange(req.slotIndex, expertCount: expertCount)
            }
            guard slotsSeen[req.slotIndex] == nil else {
                throw .duplicateSlot(req.slotIndex)
            }
            try req.adapter.validate()
            guard req.adapter.domain == req.domain else {
                throw .adapterDomainMismatch(slot: req.slotIndex, expected: req.domain, actual: req.adapter.domain)
            }
            guard req.headFamily == req.domain.headFamily else {
                throw .headRoutingMismatch(domain: req.domain, expected: req.domain.headFamily, actual: req.headFamily)
            }
            if let existing = adapterDomain[req.adapter.adapterName], existing != req.domain {
                throw .duplicateAdapterName(req.adapter.adapterName)
            }
            adapterDomain[req.adapter.adapterName] = req.domain
            slotsSeen[req.slotIndex] = SolverBTXExpertSlotAssignment(
                slotIndex: req.slotIndex,
                domain: req.domain,
                macroFamily: req.domain.macroFamily,
                headFamily: req.headFamily,
                adapter: req.adapter
            )
        }
        var missing: [Int] = []
        var ordered: [SolverBTXExpertSlotAssignment] = []
        ordered.reserveCapacity(expertCount)
        for idx in 0 ..< expertCount {
            if let assignment = slotsSeen[idx] {
                ordered.append(assignment)
            } else {
                missing.append(idx)
            }
        }
        guard missing.isEmpty else {
            throw .incompleteSlotCoverage(missing: missing)
        }
        return ordered
    }
}
