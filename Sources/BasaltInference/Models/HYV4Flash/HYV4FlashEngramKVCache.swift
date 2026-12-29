import Foundation
import MLX
import MLXLMCommon

package final class HYV4FlashEngramKVCache: KVCache {
    package static let metaPrefix = "hy41_engram:"
    package private(set) var base: any KVCache
    package var tokenHistory: [[Int32]]

    package init(base: any KVCache, tokenHistory: [[Int32]] = []) {
        self.base = base
        self.tokenHistory = tokenHistory
    }

    package var offset: Int { base.offset }
    package var ropeOffset: RoPEOffset { base.ropeOffset }
    package var maxSize: Int? { base.maxSize }
    package var isTrimmable: Bool { base.isTrimmable }

    package func isTrimmable(after positions: Int) -> Bool {
        base.isTrimmable(after: positions)
    }

    package func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        base.update(keys: keys, values: values)
    }

    package var state: [MLXArray] {
        get { base.state }
        set { base.state = newValue }
    }

    package var metaState: [String] {
        get {
            var meta = base.metaState
            if let encoded = encodedHistory() {
                meta.append(encoded)
            }
            return meta
        }
        set {
            var baseMeta: [String] = []
            baseMeta.reserveCapacity(newValue.count)
            var foundHistory: String?
            for entry in newValue {
                if entry.hasPrefix(Self.metaPrefix) {
                    foundHistory = entry
                } else {
                    baseMeta.append(entry)
                }
            }
            base.metaState = baseMeta
            tokenHistory = foundHistory.map(Self.decodeHistory) ?? []
        }
    }

    @discardableResult
    package func trim(_ n: Int) -> Int {
        let trimmed = base.trim(n)
        if trimmed > 0 {
            for idx in tokenHistory.indices {
                tokenHistory[idx].removeLast(min(trimmed, tokenHistory[idx].count))
            }
        }
        return trimmed
    }

    package func makeMask(
        n: Int, windowSize: Int?, returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        base.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
    }

    package func copy() -> any KVCache {
        HYV4FlashEngramKVCache(base: base.copy(), tokenHistory: tokenHistory)
    }

    package func prepare(lengths: [Int]?) {
        base.prepare(lengths: lengths)
    }

    package func prepare(lengths: MLXArray?) {
        base.prepare(lengths: lengths)
    }

    package func finalize() {
        base.finalize()
    }

    package func innerState() -> [MLXArray] {
        base.innerState()
    }

    package func previousSuffix(row: Int, maxCount: Int) -> [Int32] {
        guard maxCount > 0, offset > 0, row < tokenHistory.count else { return [] }
        let rowTokens = tokenHistory[row]
        if rowTokens.count <= maxCount { return rowTokens }
        return Array(rowTokens.suffix(maxCount))
    }

    package func appendTokens(_ rows: [[Int32]]) {
        if offset == 0 || tokenHistory.count != rows.count {
            tokenHistory = rows
            return
        }
        for idx in rows.indices {
            tokenHistory[idx].append(contentsOf: rows[idx])
        }
    }

    private func encodedHistory() -> String? {
        guard !tokenHistory.isEmpty else { return nil }
        return Self.metaPrefix + tokenHistory.map {
            $0.map(String.init).joined(separator: ",")
        }.joined(separator: ";")
    }

    private static func decodeHistory(_ entry: String) -> [[Int32]] {
        let payload = entry.dropFirst(metaPrefix.count)
        return payload.split(separator: ";", omittingEmptySubsequences: false).map { row in
            row.isEmpty ? [] : row.split(separator: ",").compactMap { Int32($0) }
        }
    }
}
