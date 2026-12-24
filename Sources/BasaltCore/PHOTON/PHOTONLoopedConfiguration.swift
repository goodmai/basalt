import Foundation

public struct PHOTONLoopedSpec: Codable, Sendable, Equatable, Hashable {
    public static let supportedMaxLoops = 1 ... 4
    public static let supportedAdaLNRank = 1 ... 512
    public static let maxAdaLNParameterCount = 67_108_864

    public var maxLoops: Int
    public var earlyExitThreshold: Float
    public var useBlockAttnRes: Bool
    public var adalnRank: Int

    enum CodingKeys: String, CodingKey {
        case maxLoops = "max_loops"
        case earlyExitThreshold = "early_exit_threshold"
        case useBlockAttnRes = "use_block_attn_res"
        case adalnRank = "adaln_rank"
    }

    public init(
        maxLoops: Int = 4,
        earlyExitThreshold: Float = 0.02,
        useBlockAttnRes: Bool = true,
        adalnRank: Int = 32
    ) {
        self.maxLoops = maxLoops
        self.earlyExitThreshold = earlyExitThreshold
        self.useBlockAttnRes = useBlockAttnRes
        self.adalnRank = adalnRank
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        maxLoops = try c.decodeIfPresent(Int.self, forKey: .maxLoops) ?? 4
        earlyExitThreshold = try c.decodeIfPresent(Float.self, forKey: .earlyExitThreshold) ?? 0.02
        useBlockAttnRes = try c.decodeIfPresent(Bool.self, forKey: .useBlockAttnRes) ?? true
        adalnRank = try c.decodeIfPresent(Int.self, forKey: .adalnRank) ?? 32
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(maxLoops, forKey: .maxLoops)
        try c.encode(earlyExitThreshold, forKey: .earlyExitThreshold)
        try c.encode(useBlockAttnRes, forKey: .useBlockAttnRes)
        try c.encode(adalnRank, forKey: .adalnRank)
    }

    public func validated(path: String = PHOTONConfiguration.modelType, hiddenDim: Int? = nil) throws(BasaltError) -> PHOTONLoopedSpec {
        guard Self.supportedMaxLoops.contains(maxLoops) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "photon max_loops (\(maxLoops)) must be in 1...4"
            )
        }
        guard earlyExitThreshold.isFinite, earlyExitThreshold >= 0 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "photon early_exit_threshold (\(earlyExitThreshold)) must be finite and >= 0"
            )
        }
        guard Self.supportedAdaLNRank.contains(adalnRank) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "photon adaln_rank (\(adalnRank)) must be in 1...\(Self.supportedAdaLNRank.upperBound)"
            )
        }
        if let hiddenDim {
            try validateAdaLNBudget(hiddenDim: hiddenDim, path: path)
        }
        return self
    }

    private func validateAdaLNBudget(hiddenDim: Int, path: String) throws(BasaltError) {
        guard hiddenDim > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "photon hidden_size (\(hiddenDim)) must be > 0 for adaln_rank check")
        }
        let (downCount, downOverflow) = hiddenDim.multipliedReportingOverflow(by: adalnRank)
        let (threeHidden, threeOverflow) = hiddenDim.multipliedReportingOverflow(by: 3)
        let (upCount, upOverflow) = adalnRank.multipliedReportingOverflow(by: threeHidden)
        let (total, sumOverflow) = downCount.addingReportingOverflow(upCount)
        guard !downOverflow, !threeOverflow, !upOverflow, !sumOverflow, total <= Self.maxAdaLNParameterCount else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "photon adaln_rank (\(adalnRank)) exceeds parameter budget \(Self.maxAdaLNParameterCount) for hidden_size \(hiddenDim)"
            )
        }
    }
}

public struct PVMACaQByteBudgetEstimate: Codable, Sendable, Equatable, Hashable {
    public let bf16TotalBytes: Int64
    public let quantizedTotalBytes: Int64
    public let protectedBridgeBytes: Int64
    public let trunkBytes: Int64
    public let routedExpertBytes: Int64
    public let savedBytes: Int64
    public let compressionRatio: Double
    public let savingsPercent: Double
}

public struct PVMACaQProtectedBridgeSpec: Codable, Sendable, Equatable, Hashable {
    public static let supportedQuantizedBits: Set<Int> = [3, 4]
    public static let supportedProtectedBits: Set<Int> = [8, 16]

    public var routedExpertBits: Int
    public var trunkBits: Int
    public var protectedBridgeBits: Int
    public var customProtectedPatterns: [String]

    enum CodingKeys: String, CodingKey {
        case routedExpertBits = "routed_expert_bits"
        case trunkBits = "trunk_bits"
        case protectedBridgeBits = "protected_bridge_bits"
        case customProtectedPatterns = "custom_protected_patterns"
    }

    public init(
        routedExpertBits: Int = 3,
        trunkBits: Int = 4,
        protectedBridgeBits: Int = 16,
        customProtectedPatterns: [String] = []
    ) {
        self.routedExpertBits = routedExpertBits
        self.trunkBits = trunkBits
        self.protectedBridgeBits = protectedBridgeBits
        self.customProtectedPatterns = customProtectedPatterns
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        routedExpertBits = try c.decodeIfPresent(Int.self, forKey: .routedExpertBits) ?? 3
        trunkBits = try c.decodeIfPresent(Int.self, forKey: .trunkBits) ?? 4
        protectedBridgeBits = try c.decodeIfPresent(Int.self, forKey: .protectedBridgeBits) ?? 16
        customProtectedPatterns = try c.decodeIfPresent([String].self, forKey: .customProtectedPatterns) ?? []
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(routedExpertBits, forKey: .routedExpertBits)
        try c.encode(trunkBits, forKey: .trunkBits)
        try c.encode(protectedBridgeBits, forKey: .protectedBridgeBits)
        try c.encode(customProtectedPatterns, forKey: .customProtectedPatterns)
    }

    public func validated(path: String = PHOTONConfiguration.modelType) throws(BasaltError) -> PVMACaQProtectedBridgeSpec {
        guard Self.supportedQuantizedBits.contains(routedExpertBits) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "pv_macaq routed_expert_bits (\(routedExpertBits)) must be 3 or 4"
            )
        }
        guard Self.supportedQuantizedBits.contains(trunkBits) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "pv_macaq trunk_bits (\(trunkBits)) must be 3 or 4"
            )
        }
        guard Self.supportedProtectedBits.contains(protectedBridgeBits) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "pv_macaq protected_bridge_bits (\(protectedBridgeBits)) must be 8 or 16"
            )
        }
        return self
    }

    public func isProtectedTensorKey(_ key: String) -> Bool {
        let lower = key.lowercased()
        let staticProtectedFragments = [
            "embed", "lm_head", "engram",
            "chunker", "converter", "start_latent", "bos_latent", "l0_bridge", "l1_bridge",
            "sparse_copy_bypass", "gate_alpha", "sink_logit", "layer_scalar", "hc_trunk",
            "router", "e_loop", "loop_adaln", "adaln", "loop_gate",
            "stable_stop", "block_attn_res", "attn_res", "attnres", "norm"
        ]
        if staticProtectedFragments.contains(where: { lower.contains($0) }) {
            return true
        }
        if lower.contains(".mlp.gate.") || lower.contains(".moe.gate.")
            || lower.hasSuffix(".gate.weight") || lower.hasSuffix(".gate.bias")
        {
            return true
        }
        return customProtectedPatterns.contains { !$0.isEmpty && lower.contains($0.lowercased()) }
    }

    public func isRoutedExpertTensorKey(_ key: String) -> Bool {
        let lower = key.lowercased()
        return lower.contains(".experts.") || lower.contains(".switch_mlp.")
    }

    public func bitWidth(forTensorKey key: String) -> Int {
        if isProtectedTensorKey(key) {
            return protectedBridgeBits
        }
        if isRoutedExpertTensorKey(key) {
            return routedExpertBits
        }
        return trunkBits
    }

    public func estimateByteBudget(
        protectedParameters: Int64,
        trunkParameters: Int64,
        routedExpertParameters: Int64,
        groupSize: Int = 64
    ) -> PVMACaQByteBudgetEstimate {
        let safeProtected = max(0, protectedParameters)
        let safeTrunk = max(0, trunkParameters)
        let safeExperts = max(0, routedExpertParameters)
        let totalParams = safeProtected + safeTrunk + safeExperts
        let bf16Bytes = totalParams * 2
        let protectedBytes = Self.bytesForParameters(safeProtected, bits: protectedBridgeBits, groupSize: groupSize)
        let trunkBytes = Self.bytesForParameters(safeTrunk, bits: trunkBits, groupSize: groupSize)
        let expertBytes = Self.bytesForParameters(safeExperts, bits: routedExpertBits, groupSize: groupSize)
        let quantizedBytes = protectedBytes + trunkBytes + expertBytes
        let savedBytes = max(0, bf16Bytes - quantizedBytes)
        let ratio = quantizedBytes > 0 ? Double(bf16Bytes) / Double(quantizedBytes) : 1.0
        let percent = bf16Bytes > 0 ? (Double(savedBytes) / Double(bf16Bytes)) * 100.0 : 0.0
        return PVMACaQByteBudgetEstimate(
            bf16TotalBytes: bf16Bytes,
            quantizedTotalBytes: quantizedBytes,
            protectedBridgeBytes: protectedBytes,
            trunkBytes: trunkBytes,
            routedExpertBytes: expertBytes,
            savedBytes: savedBytes,
            compressionRatio: ratio,
            savingsPercent: percent
        )
    }

    public func estimateByteBudget(
        namedParameterCounts: [(key: String, parameterCount: Int64)],
        groupSize: Int = 64
    ) -> PVMACaQByteBudgetEstimate {
        var protectedParams: Int64 = 0
        var trunkParams: Int64 = 0
        var expertParams: Int64 = 0
        for entry in namedParameterCounts {
            let count = max(0, entry.parameterCount)
            if isProtectedTensorKey(entry.key) {
                protectedParams += count
            } else if isRoutedExpertTensorKey(entry.key) {
                expertParams += count
            } else {
                trunkParams += count
            }
        }
        return estimateByteBudget(
            protectedParameters: protectedParams,
            trunkParameters: trunkParams,
            routedExpertParameters: expertParams,
            groupSize: groupSize
        )
    }

    private static func bytesForParameters(_ count: Int64, bits: Int, groupSize: Int) -> Int64 {
        guard count > 0 else { return 0 }
        let payloadBytes = (count * Int64(bits) + 7) / 8
        guard bits < 16, groupSize > 0 else { return payloadBytes }
        let groups = (count + Int64(groupSize) - 1) / Int64(groupSize)
        return payloadBytes + groups * 4
    }
}

public struct PHOTONLoopedConfiguration: Codable, Sendable, Equatable, Hashable {
    public var base: PHOTONConfiguration
    public var loopSpec: PHOTONLoopedSpec
    public var protectionSpec: PVMACaQProtectedBridgeSpec

    enum CodingKeys: String, CodingKey {
        case base
        case loopSpec = "loop_spec"
        case protectionSpec = "protection_spec"
    }

    public init(
        base: PHOTONConfiguration = PHOTONConfiguration(),
        loopSpec: PHOTONLoopedSpec = PHOTONLoopedSpec(),
        protectionSpec: PVMACaQProtectedBridgeSpec = PVMACaQProtectedBridgeSpec()
    ) {
        self.base = base
        self.loopSpec = loopSpec
        self.protectionSpec = protectionSpec
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        if c.contains(.base) {
            base = try c.decode(PHOTONConfiguration.self, forKey: .base)
        } else {
            base = try PHOTONConfiguration(from: decoder)
        }
        loopSpec = try c.decodeIfPresent(PHOTONLoopedSpec.self, forKey: .loopSpec) ?? PHOTONLoopedSpec()
        protectionSpec = try c.decodeIfPresent(PVMACaQProtectedBridgeSpec.self, forKey: .protectionSpec)
            ?? PVMACaQProtectedBridgeSpec()
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(base, forKey: .base)
        try c.encode(loopSpec, forKey: .loopSpec)
        try c.encode(protectionSpec, forKey: .protectionSpec)
    }

    public func validated() throws(BasaltError) -> PHOTONLoopedConfiguration {
        let validBase = try base.validated()
        let validLoop = try loopSpec.validated(path: validBase.modelType, hiddenDim: validBase.hiddenDim)
        let validProtection = try protectionSpec.validated(path: validBase.modelType)
        return PHOTONLoopedConfiguration(
            base: validBase,
            loopSpec: validLoop,
            protectionSpec: validProtection
        )
    }
}
