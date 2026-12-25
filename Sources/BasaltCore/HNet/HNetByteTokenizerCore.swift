public enum HNetByteTokenizerError: Error, Sendable, Equatable {
    case vocabTooSmall(vocabSize: Int, minimum: Int)
    case specialTokenInByteRange(name: String, id: Int32)
    case specialTokenOutOfBounds(name: String, id: Int32, vocabSize: Int)
    case duplicateSpecialTokenID(Int32)
}

public struct HNetByteTokenizerCore: Sendable, Equatable {
    public static let rawByteCount = 256
    public static let defaultBOSTokenID: Int32 = 256
    public static let defaultEOSTokenID: Int32 = 257
    public static let defaultPADTokenID: Int32 = 258
    public static let defaultVocabSize = 259

    public let vocabSize: Int
    public let bosTokenID: Int32
    public let eosTokenID: Int32
    public let padTokenID: Int32?

    public init() {
        self.vocabSize = Self.defaultVocabSize
        self.bosTokenID = Self.defaultBOSTokenID
        self.eosTokenID = Self.defaultEOSTokenID
        self.padTokenID = Self.defaultPADTokenID
    }

    public init(
        vocabSize: Int,
        bosTokenID: Int32,
        eosTokenID: Int32,
        padTokenID: Int32? = nil
    ) throws(HNetByteTokenizerError) {
        let minimumVocab = Self.rawByteCount + (padTokenID == nil ? 2 : 3)
        guard vocabSize >= minimumVocab else {
            throw .vocabTooSmall(vocabSize: vocabSize, minimum: minimumVocab)
        }
        try Self.validateSpecialToken(name: "bosTokenID", id: bosTokenID, vocabSize: vocabSize)
        try Self.validateSpecialToken(name: "eosTokenID", id: eosTokenID, vocabSize: vocabSize)
        if let padTokenID {
            try Self.validateSpecialToken(name: "padTokenID", id: padTokenID, vocabSize: vocabSize)
        }
        if bosTokenID == eosTokenID {
            throw .duplicateSpecialTokenID(bosTokenID)
        }
        if let padTokenID, padTokenID == bosTokenID || padTokenID == eosTokenID {
            throw .duplicateSpecialTokenID(padTokenID)
        }
        self.vocabSize = vocabSize
        self.bosTokenID = bosTokenID
        self.eosTokenID = eosTokenID
        self.padTokenID = padTokenID
    }

    private static func validateSpecialToken(
        name: String,
        id: Int32,
        vocabSize: Int
    ) throws(HNetByteTokenizerError) {
        if id < 0 || Int(id) >= vocabSize {
            throw .specialTokenOutOfBounds(name: name, id: id, vocabSize: vocabSize)
        }
        if id < Int32(Self.rawByteCount) {
            throw .specialTokenInByteRange(name: name, id: id)
        }
    }

    public func isSpecialToken(_ tokenID: Int32) -> Bool {
        if tokenID == bosTokenID || tokenID == eosTokenID {
            return true
        }
        return padTokenID == tokenID
    }

    public func encode(_ text: String, addBOS: Bool = false, addEOS: Bool = false) -> [Int32] {
        var ids: [Int32] = []
        ids.reserveCapacity(text.utf8.count + (addBOS ? 1 : 0) + (addEOS ? 1 : 0))
        if addBOS {
            ids.append(bosTokenID)
        }
        for byte in text.utf8 {
            ids.append(Int32(byte))
        }
        if addEOS {
            ids.append(eosTokenID)
        }
        return ids
    }

    public func decode(_ ids: [Int32], skipSpecialTokens: Bool = true) -> String {
        var decoder = makeStreamDecoder(skipSpecialTokens: skipSpecialTokens)
        return decoder.push(ids) + decoder.finish()
    }

    public func makeStreamDecoder(skipSpecialTokens: Bool = true) -> HNetByteStreamDecoder {
        HNetByteStreamDecoder(tokenizer: self, skipSpecialTokens: skipSpecialTokens)
    }
}

public struct HNetByteStreamDecoder: Sendable, Equatable {
    public let tokenizer: HNetByteTokenizerCore
    public let skipSpecialTokens: Bool
    private var pending: [UInt8] = []

    public init(
        tokenizer: HNetByteTokenizerCore = HNetByteTokenizerCore(),
        skipSpecialTokens: Bool = true
    ) {
        self.tokenizer = tokenizer
        self.skipSpecialTokens = skipSpecialTokens
    }

    public mutating func push(_ tokenID: Int32) -> String {
        var output = ""
        appendToken(tokenID, into: &output)
        output.append(drainComplete())
        return output
    }

    public mutating func push(_ tokenIDs: [Int32]) -> String {
        guard !tokenIDs.isEmpty else { return "" }
        var output = ""
        pending.reserveCapacity(pending.count + tokenIDs.count)
        for tokenID in tokenIDs {
            appendToken(tokenID, into: &output)
        }
        output.append(drainComplete())
        return output
    }

    public mutating func finish() -> String {
        guard !pending.isEmpty else { return "" }
        let decoded = String(decoding: pending, as: UTF8.self)
        pending.removeAll(keepingCapacity: true)
        return decoded
    }

    private mutating func appendToken(_ tokenID: Int32, into output: inout String) {
        if tokenizer.isSpecialToken(tokenID) {
            if !pending.isEmpty {
                output.append(String(decoding: pending, as: UTF8.self))
                pending.removeAll(keepingCapacity: true)
            }
            if !skipSpecialTokens, tokenID >= 0, tokenID < Int32(HNetByteTokenizerCore.rawByteCount) {
                pending.append(UInt8(tokenID))
            }
            return
        }
        if tokenID >= 0, tokenID < Int32(HNetByteTokenizerCore.rawByteCount) {
            pending.append(UInt8(tokenID))
        }
    }

    private mutating func drainComplete() -> String {
        let keep = Self.incompletePrefixLength(pending)
        let emitCount = pending.count - keep
        guard emitCount > 0 else { return "" }
        let decoded = String(decoding: pending[..<emitCount], as: UTF8.self)
        if keep == 0 {
            pending.removeAll(keepingCapacity: true)
        } else {
            pending.removeFirst(emitCount)
        }
        return decoded
    }

    private static func incompletePrefixLength(_ bytes: [UInt8]) -> Int {
        let count = bytes.count
        if count >= 3, isValidFourBytePrefix(bytes[count - 3], bytes[count - 2], bytes[count - 1]) {
            return 3
        }
        if count >= 2, isValidThreeOrFourByteLeadPair(bytes[count - 2], bytes[count - 1]) {
            return 2
        }
        if count >= 1, (0xC2 ... 0xF4).contains(bytes[count - 1]) {
            return 1
        }
        return 0
    }

    private static func isValidThreeOrFourByteLeadPair(_ b0: UInt8, _ b1: UInt8) -> Bool {
        switch b0 {
        case 0xE0:
            (0xA0 ... 0xBF).contains(b1)
        case 0xE1 ... 0xEC, 0xEE ... 0xEF:
            (0x80 ... 0xBF).contains(b1)
        case 0xED:
            (0x80 ... 0x9F).contains(b1)
        case 0xF0:
            (0x90 ... 0xBF).contains(b1)
        case 0xF1 ... 0xF3:
            (0x80 ... 0xBF).contains(b1)
        case 0xF4:
            (0x80 ... 0x8F).contains(b1)
        default:
            false
        }
    }

    private static func isValidFourBytePrefix(_ b0: UInt8, _ b1: UInt8, _ b2: UInt8) -> Bool {
        guard (0xF0 ... 0xF4).contains(b0), (0x80 ... 0xBF).contains(b2) else {
            return false
        }
        return isValidThreeOrFourByteLeadPair(b0, b1)
    }
}
