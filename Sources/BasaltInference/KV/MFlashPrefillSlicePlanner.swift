import Foundation

public struct MFlashPrefillGeometry: Sendable, Equatable {
    public let blockCells: Int
    public let maxBatchBlocks: Int
    public let logicalBlockCount: Int

    public init(blockCells: Int, maxBatchBlocks: Int, logicalBlockCount: Int) {
        self.blockCells = blockCells
        self.maxBatchBlocks = maxBatchBlocks
        self.logicalBlockCount = logicalBlockCount
    }
}

public struct MFlashPrefillSliceRequest: Sendable, Equatable {
    public let pos0: Int
    public let totalTokens: Int
    public let selectedIds: [Int32]
    public let budget: Int
    public let geometry: MFlashPrefillGeometry

    public var blockCells: Int { geometry.blockCells }
    public var maxBatchBlocks: Int { geometry.maxBatchBlocks }
    public var logicalBlockCount: Int { geometry.logicalBlockCount }

    public init(
        pos0: Int,
        totalTokens: Int,
        selectedIds: [Int32],
        budget: Int,
        geometry: MFlashPrefillGeometry
    ) {
        self.pos0 = pos0
        self.totalTokens = totalTokens
        self.selectedIds = selectedIds
        self.budget = budget
        self.geometry = geometry
    }
}

public enum MFlashPrefillSlicePlanner {
    public static func nextSlice(from startToken: Int, request: MFlashPrefillSliceRequest) -> Int {
        guard startToken < request.totalTokens,
              request.budget > 0,
              request.blockCells > 0,
              request.maxBatchBlocks > 0
        else {
            return max(0, min(1, request.totalTokens - startToken))
        }
        let words = max(1, (request.logicalBlockCount + 63) / 64)
        var seen = [UInt64](repeating: 0, count: words)
        var uniqueCount = 0
        var t = startToken
        while t < request.totalTokens {
            let rowBase = t * request.budget
            let width = min(request.pos0 + t + 1, request.budget)
            let added = scanRow(
                request: request,
                rowBase: rowBase,
                width: width,
                seen: &seen,
                commit: false
            )
            if t > startToken && uniqueCount + added > request.maxBatchBlocks {
                break
            }
            uniqueCount += scanRow(
                request: request,
                rowBase: rowBase,
                width: width,
                seen: &seen,
                commit: true
            )
            t += 1
        }
        return max(1, t - startToken)
    }

    public static func partitionSlices(request: MFlashPrefillSliceRequest) -> [Range<Int>] {
        guard request.totalTokens > 0 else { return [] }
        var slices: [Range<Int>] = []
        var cursor = 0
        while cursor < request.totalTokens {
            let count = nextSlice(from: cursor, request: request)
            let end = min(request.totalTokens, cursor + max(1, count))
            slices.append(cursor ..< end)
            cursor = end
        }
        return slices
    }

    private static func scanRow(
        request: MFlashPrefillSliceRequest,
        rowBase: Int,
        width: Int,
        seen: inout [UInt64],
        commit: Bool
    ) -> Int {
        var added = 0
        var prevBlock = -1
        for c in 0 ..< width {
            let idx = rowBase + c
            guard idx < request.selectedIds.count else { break }
            let cell = Int(request.selectedIds[idx])
            if cell < 0 { continue }
            let block = cell / request.blockCells
            if block == prevBlock { continue }
            prevBlock = block
            let word = block >> 6
            let bit = UInt64(1) << (block & 63)
            if word < seen.count && (seen[word] & bit) == 0 {
                if commit { seen[word] |= bit }
                added += 1
            }
        }
        return added
    }
}
