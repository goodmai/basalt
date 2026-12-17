import CryptoKit
import Foundation

public struct LogitBiasEntry: Sendable, Codable, Equatable {
    public let tokenId: Int32
    public let bias: Float

    public init(tokenId: Int32, bias: Float) {
        self.tokenId = tokenId
        self.bias = bias
    }
}

public struct ValidatedLogitBias: Sendable, Codable, Equatable {
    public static let minBias: Double = -100.0
    public static let maxBias: Double = 100.0

    public let entries: [LogitBiasEntry]
    public let cacheKey: String

    public init(entries: [LogitBiasEntry]) {
        let sorted = entries.sorted { $0.tokenId < $1.tokenId }
        self.entries = sorted
        var hasher = SHA256()
        for entry in sorted {
            var id = entry.tokenId.littleEndian
            var bits = entry.bias.bitPattern.littleEndian
            withUnsafeBytes(of: &id) { hasher.update(bufferPointer: $0) }
            withUnsafeBytes(of: &bits) { hasher.update(bufferPointer: $0) }
        }
        self.cacheKey = hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    public func denseVector(vocabSize: Int) -> [Float] {
        var dense = [Float](repeating: 0.0, count: max(0, vocabSize))
        for entry in entries {
            let idx = Int(entry.tokenId)
            if idx >= 0, idx < dense.count {
                dense[idx] = entry.bias
            }
        }
        return dense
    }

    public static func parse(_ raw: Any?, vocabSize: Int? = nil) throws(BasaltError) -> ValidatedLogitBias? {
        guard let raw, !(raw is NSNull) else { return nil }
        let entries: [LogitBiasEntry]
        if let dict = raw as? [String: Any] {
            entries = try parseDictionary(dict, vocabSize: vocabSize)
        } else if let list = raw as? [Any] {
            entries = try parsePairList(list, vocabSize: vocabSize)
        } else {
            throw .invalidRequestStructure(details: "logit_bias must be an object {token_id: bias} or pair list [[token_id, bias|bool]]")
        }
        if let vocabSize, vocabSize > 0 {
            let hardBanned = entries.filter { $0.bias == -.infinity }.count
            if hardBanned >= vocabSize {
                throw .invalidRequestStructure(details: "logit_bias cannot ban every token in the vocabulary (\(vocabSize))")
            }
        }
        return entries.isEmpty ? nil : ValidatedLogitBias(entries: entries)
    }

    private static func parseDictionary(
        _ dict: [String: Any],
        vocabSize: Int?
    ) throws(BasaltError) -> [LogitBiasEntry] {
        var entries: [LogitBiasEntry] = []
        entries.reserveCapacity(dict.count)
        for (rawKey, rawVal) in dict {
            guard let tokenId = Int32(rawKey), String(tokenId) == rawKey, tokenId >= 0 else {
                throw .invalidRequestStructure(details: "logit_bias key '\(rawKey)' must be a non-negative token id string")
            }
            try validateTokenRange(tokenId, vocabSize: vocabSize)
            let bias = try parseBiasValue(rawVal, tokenId: tokenId)
            entries.append(LogitBiasEntry(tokenId: tokenId, bias: bias))
        }
        return entries
    }

    private static func parsePairList(
        _ list: [Any],
        vocabSize: Int?
    ) throws(BasaltError) -> [LogitBiasEntry] {
        var seen: Set<Int32> = []
        var entries: [LogitBiasEntry] = []
        entries.reserveCapacity(list.count)
        for item in list {
            guard let pair = item as? [Any], pair.count == 2 else {
                throw .invalidRequestStructure(details: "logit_bias pair-list entries must have exactly 2 elements [token_id, bias|bool]")
            }
            let tokenId = try parsePairTokenId(pair[0])
            try validateTokenRange(tokenId, vocabSize: vocabSize)
            guard seen.insert(tokenId).inserted else {
                throw .invalidRequestStructure(details: "duplicate token id \(tokenId) in logit_bias pair list")
            }
            let bias = try parseBiasValue(pair[1], tokenId: tokenId)
            entries.append(LogitBiasEntry(tokenId: tokenId, bias: bias))
        }
        return entries
    }

    private static func parsePairTokenId(_ raw: Any) throws(BasaltError) -> Int32 {
        if let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() {
            let d = num.doubleValue
            guard d.isFinite, d.rounded() == d, d >= 0, d <= Double(Int32.max) else {
                throw .invalidRequestStructure(details: "logit_bias token id must be a non-negative integer")
            }
            return Int32(d)
        }
        throw .invalidRequestStructure(details: "logit_bias token id must be an integer")
    }

    private static func validateTokenRange(_ tokenId: Int32, vocabSize: Int?) throws(BasaltError) {
        if let vocabSize, Int(tokenId) >= vocabSize {
            throw .invalidRequestStructure(details: "logit_bias token id \(tokenId) is out of vocabulary range [0, \(vocabSize))")
        }
    }

    private static func parseBiasValue(_ raw: Any, tokenId: Int32) throws(BasaltError) -> Float {
        if let num = raw as? NSNumber {
            if CFGetTypeID(num) == CFBooleanGetTypeID() {
                return num.boolValue ? 0.0 : -.infinity
            }
            let d = num.doubleValue
            guard d.isFinite, (minBias ... maxBias).contains(d) else {
                throw .invalidRequestStructure(details: "logit_bias for token \(tokenId) must be finite in [-100, 100]")
            }
            return d <= minBias ? -.infinity : Float(d)
        }
        throw .invalidRequestStructure(details: "logit_bias value for token \(tokenId) must be a finite number or boolean")
    }
}
