import Foundation

public struct ResolvedLoopedSettings: Sendable, Equatable, Hashable, Codable {
    public let activePasses: Int
    public let cdOmega: Float
    public let cdThinking: Bool
    public let thinkStartTokenId: Int32
    public let thinkEndTokenId: Int32

    public init(
        activePasses: Int,
        cdOmega: Float,
        cdThinking: Bool,
        thinkStartTokenId: Int32 = 248_068,
        thinkEndTokenId: Int32 = 248_069
    ) {
        self.activePasses = max(1, activePasses)
        self.cdOmega = self.activePasses <= 1 ? 0 : cdOmega
        self.cdThinking = self.activePasses <= 1 ? false : cdThinking
        self.thinkStartTokenId = thinkStartTokenId
        self.thinkEndTokenId = thinkEndTokenId
    }

    public var loopKey: UInt64 {
        Self.cacheKey(
            loaded: true,
            activePasses: activePasses,
            cdOmega: cdOmega,
            cdThinking: cdThinking,
            thinkStartTokenId: thinkStartTokenId,
            thinkEndTokenId: thinkEndTokenId
        )
    }

    public var cacheTag: String {
        guard activePasses > 1 else { return "loop:t1" }
        return String(
            format: "loop:p=%d,w=%.4f,t=%d,ids=%d:%d",
            activePasses,
            cdOmega,
            cdThinking ? 1 : 0,
            thinkStartTokenId,
            thinkEndTokenId
        )
    }

    public static func cacheKey(
        loaded: Bool,
        activePasses: Int,
        cdOmega: Float,
        cdThinking: Bool,
        thinkStartTokenId: Int32,
        thinkEndTokenId: Int32
    ) -> UInt64 {
        guard loaded else { return 0 }
        guard activePasses > 1 else { return 1 }
        let omegaBits: UInt32 = cdOmega == 0 ? 0 : cdOmega.bitPattern
        let thinkingActive = omegaBits != 0 && cdThinking
        var hash: UInt64 = 1_469_598_103_934_665_603
        func mix(_ value: UInt64) {
            for shift in 0 ..< 8 {
                hash ^= (value >> (shift * 8)) & 0xff
                hash &*= 1_099_511_628_211
            }
        }
        mix(UInt64(bitPattern: Int64(activePasses)))
        mix(UInt64(omegaBits))
        mix(thinkingActive ? 1 : 0)
        if thinkingActive {
            mix(UInt64(UInt32(bitPattern: thinkStartTokenId)))
            mix(UInt64(UInt32(bitPattern: thinkEndTokenId)))
        }
        return hash < 2 ? hash + 2 : hash
    }

    public static func appendingLoopTag(_ tag: String?, to namespace: String) -> String {
        guard let tag, !tag.isEmpty else { return namespace }
        return "\(namespace)|\(tag)"
    }
}

public struct LoopedRequestConfig: Sendable, Equatable, Hashable, Codable {
    public var loopPasses: Int?
    public var loopCDOmega: Float?
    public var loopCDThinking: Bool?
    public var loopDirectT1: Bool
    public var enableThinking: Bool?
    public var reasoningEffort: String?
    public var thinkStartTokenId: Int32
    public var thinkEndTokenId: Int32

    public init(
        loopPasses: Int? = nil,
        loopCDOmega: Float? = nil,
        loopCDThinking: Bool? = nil,
        loopDirectT1: Bool = false,
        enableThinking: Bool? = nil,
        reasoningEffort: String? = nil
    ) {
        self.loopPasses = loopPasses
        self.loopCDOmega = loopCDOmega
        self.loopCDThinking = loopCDThinking
        self.loopDirectT1 = loopDirectT1
        self.enableThinking = enableThinking
        self.reasoningEffort = reasoningEffort
        self.thinkStartTokenId = 248_068
        self.thinkEndTokenId = 248_069
    }

    public var isDirectNonThinking: Bool {
        if enableThinking == false { return true }
        if let effort = reasoningEffort?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           effort == "none" {
            return true
        }
        return false
    }

    public func resolved(
        defaultPasses: Int,
        maxPasses: Int = 8,
        defaultCDOmega: Float,
        defaultCDThinking: Bool,
        directT1: Bool? = nil
    ) -> ResolvedLoopedSettings {
        let bypass = (directT1 ?? loopDirectT1) && isDirectNonThinking && loopPasses == nil
        let activePasses: Int
        if bypass {
            activePasses = 1
        } else {
            let requested = loopPasses ?? defaultPasses
            activePasses = min(max(1, requested), max(1, maxPasses))
        }
        let cdOmega = activePasses <= 1 ? 0 : (loopCDOmega ?? defaultCDOmega)
        let cdThinking = activePasses <= 1 ? false : (loopCDThinking ?? defaultCDThinking)
        return ResolvedLoopedSettings(
            activePasses: activePasses,
            cdOmega: cdOmega,
            cdThinking: cdThinking,
            thinkStartTokenId: thinkStartTokenId,
            thinkEndTokenId: thinkEndTokenId
        )
    }
}
