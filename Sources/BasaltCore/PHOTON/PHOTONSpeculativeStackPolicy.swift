import Foundation

public enum PHOTONSpeculativeStackMode: String, CaseIterable, Codable, Sendable, Equatable, Hashable {
    case standard
    case dflash4
    case weaver
    case ultraFast = "ultra_fast"
}

public struct PHOTONStackVocabPolicy: Codable, Sendable, Equatable {
    public var sharedVocabSize: Int?
    public var drafterTokenizer: String?
    public var targetTokenizer: String?
    public var codec: VocabCodec
    public var useFusedTop2Argmax: Bool

    public init(
        sharedVocabSize: Int? = nil,
        drafterTokenizer: String? = nil,
        targetTokenizer: String? = nil,
        codec: VocabCodec = .full,
        useFusedTop2Argmax: Bool = false
    ) {
        self.sharedVocabSize = sharedVocabSize
        self.drafterTokenizer = drafterTokenizer
        self.targetTokenizer = targetTokenizer
        self.codec = codec
        self.useFusedTop2Argmax = useFusedTop2Argmax
    }
}

public struct PHOTONSpeculativeStackPolicy: Codable, Sendable, Equatable {
    public static let supportedDraftLengths: [Int] = [4, 8, 16]
    public static let `default` = PHOTONSpeculativeStackPolicy()

    public var draftChunkK: Int
    public var enableDFlash4: Bool
    public var enableWeaver: Bool
    public var enableUltraFast: Bool
    public var vocab: PHOTONStackVocabPolicy
    public var decodeBoost: PHOTONDecodeBoostOptions

    public var sharedVocabSize: Int? {
        get { vocab.sharedVocabSize }
        set { vocab.sharedVocabSize = newValue }
    }

    public var vocabCodec: VocabCodec {
        get { vocab.codec }
        set { vocab.codec = newValue }
    }

    public var useFusedTop2Argmax: Bool {
        get { vocab.useFusedTop2Argmax }
        set { vocab.useFusedTop2Argmax = newValue }
    }

    public var effectiveUseFusedTop2Argmax: Bool {
        vocab.useFusedTop2Argmax || decodeBoost.useFusedTop2Argmax
    }

    public var resolvedMode: PHOTONSpeculativeStackMode {
        if enableWeaver { return .weaver }
        if enableUltraFast { return .ultraFast }
        if enableDFlash4 { return .dflash4 }
        return .standard
    }

    public init(
        draftChunkK: Int = 8,
        enableDFlash4: Bool = false,
        enableWeaver: Bool = false,
        enableUltraFast: Bool = false,
        vocab: PHOTONStackVocabPolicy = PHOTONStackVocabPolicy(),
        decodeBoost: PHOTONDecodeBoostOptions = .disabled
    ) {
        self.draftChunkK = draftChunkK
        self.enableDFlash4 = enableDFlash4
        self.enableWeaver = enableWeaver
        self.enableUltraFast = enableUltraFast
        self.vocab = vocab
        self.decodeBoost = decodeBoost
    }

    public func validated() throws(BasaltError) -> PHOTONSpeculativeStackPolicy {
        guard Self.supportedDraftLengths.contains(draftChunkK) else {
            let allowed = Self.supportedDraftLengths.map(String.init).joined(separator: ", ")
            throw .invalidRequestStructure(
                details: "PHOTON draft chunk length K must be one of {\(allowed)}, got \(draftChunkK)"
            )
        }
        _ = try decodeBoost.validated()
        try validateModeConflicts()
        try validateVocabComposition()
        return self
    }

    public func validateCompatibility(
        drafterVocabSize: Int,
        targetVocabSize: Int,
        drafterTokenizer: String? = nil,
        targetTokenizer: String? = nil
    ) throws(BasaltError) {
        try Self.validateCompatibility(
            drafterVocabSize: drafterVocabSize,
            targetVocabSize: targetVocabSize,
            expectedSharedVocabSize: vocab.sharedVocabSize,
            drafterTokenizer: drafterTokenizer ?? vocab.drafterTokenizer,
            targetTokenizer: targetTokenizer ?? vocab.targetTokenizer
        )
    }

    public static func validateCompatibility(
        drafterVocabSize: Int,
        targetVocabSize: Int,
        expectedSharedVocabSize: Int? = nil,
        drafterTokenizer: String? = nil,
        targetTokenizer: String? = nil
    ) throws(BasaltError) {
        guard drafterVocabSize > 0, targetVocabSize > 0 else {
            throw .modelConfigurationInvalid(
                path: "photon-speculative-stack",
                reason: "Invalid vocabulary size (drafter=\(drafterVocabSize), target=\(targetVocabSize))"
            )
        }
        guard drafterVocabSize == targetVocabSize else {
            throw .modelConfigurationInvalid(
                path: "photon-speculative-stack",
                reason: "Vocabulary size mismatch between PHOTON drafter (\(drafterVocabSize)) and target (\(targetVocabSize))"
            )
        }
        if let expected = expectedSharedVocabSize {
            guard expected > 0, expected == drafterVocabSize else {
                throw .modelConfigurationInvalid(
                    path: "photon-speculative-stack",
                    reason: "Configured sharedVocabSize (\(expected)) does not match model vocabulary (\(drafterVocabSize))"
                )
            }
        }
        try validateTokenizerPair(drafterTokenizer, targetTokenizer)
    }

    private func validateModeConflicts() throws(BasaltError) {
        if enableWeaver && enableDFlash4 {
            throw .invalidRequestStructure(
                details: "PHOTON Weaver and DFlash-4 are mutually exclusive"
            )
        }
        if enableWeaver && enableUltraFast {
            throw .invalidRequestStructure(
                details: "PHOTON Weaver cannot be combined with ultra-fast mode (ultra-fast uses DFlash-4)"
            )
        }
        let hasStackMode = enableDFlash4 || enableWeaver || enableUltraFast
        if hasStackMode && decodeBoost.parallelL0 != .off {
            throw .invalidRequestStructure(
                details: "PHOTONDecodeBoostOptions.parallelL0 ('\(decodeBoost.parallelL0.rawValue)') cannot be combined with \(resolvedMode.rawValue) speculative stack mode"
            )
        }
    }

    private func validateVocabComposition() throws(BasaltError) {
        if let shared = vocab.sharedVocabSize, shared <= 0 {
            throw .modelConfigurationInvalid(
                path: "photon-speculative-stack",
                reason: "sharedVocabSize must be positive, got \(shared)"
            )
        }
        try Self.validateTokenizerPair(vocab.drafterTokenizer, vocab.targetTokenizer)
        if enableWeaver && vocab.codec != .full {
            throw .invalidRequestStructure(
                details: "PHOTON Weaver verifies full-vocabulary logits and cannot be combined with vocab codec '\(vocab.codec.rawValue)'"
            )
        }
        if enableWeaver && effectiveUseFusedTop2Argmax {
            throw .invalidRequestStructure(
                details: "PHOTON Weaver cannot be combined with fused top-2 lm_head argmax"
            )
        }
        if vocab.codec != .full && decodeBoost.lmHeadShortlistSize != nil {
            throw .invalidRequestStructure(
                details: "Vocab codec '\(vocab.codec.rawValue)' cannot be combined with PHOTONDecodeBoostOptions.lmHeadShortlistSize"
            )
        }
    }

    private static func validateTokenizerPair(
        _ drafterTokenizer: String?,
        _ targetTokenizer: String?
    ) throws(BasaltError) {
        if let dTok = normalizeTokenizerID(drafterTokenizer),
           let tTok = normalizeTokenizerID(targetTokenizer),
           dTok != tTok
        {
            throw .modelConfigurationInvalid(
                path: "photon-speculative-stack",
                reason: "Tokenizer mismatch between PHOTON drafter ('\(dTok)') and target ('\(tTok)')"
            )
        }
    }

    private static func normalizeTokenizerID(_ raw: String?) -> String? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else {
            return nil
        }
        return trimmed
    }
}
