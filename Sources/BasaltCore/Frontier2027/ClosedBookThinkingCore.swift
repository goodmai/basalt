import Foundation

public enum ClosedBookBlockRole: String, Sendable, Equatable, Codable {
    case systemPrompt
    case sourceDocument
    case verifiedNote
    case activeNote
    case recentWindow
    case assistantOutput
}

public struct ClosedBookKVBlock: Sendable, Equatable, Codable {
    public let blockIndex: Int
    public let tokenRange: Range<Int>
    public let role: ClosedBookBlockRole
    public let isVerifiedClosed: Bool
    public let noteGroupID: UInt64?

    public var tokenCount: Int {
        max(0, tokenRange.upperBound - tokenRange.lowerBound)
    }

    public init(
        blockIndex: Int,
        tokenRange: Range<Int>,
        role: ClosedBookBlockRole,
        isVerifiedClosed: Bool = false,
        noteGroupID: UInt64? = nil
    ) {
        self.blockIndex = blockIndex
        self.tokenRange = tokenRange
        self.role = role
        self.isVerifiedClosed = isVerifiedClosed
        self.noteGroupID = noteGroupID
    }
}

public struct ClosedBookPlanConfig: Sendable, Equatable, Codable {
    public let systemPromptProtectedTokens: Int
    public let recentWindowTokens: Int
    public let requireVerifiedNoteClosure: Bool
    public let openNoteTag: String
    public let closeNoteTag: String

    public init(
        systemPromptProtectedTokens: Int = 0,
        recentWindowTokens: Int = 0,
        requireVerifiedNoteClosure: Bool = true,
        openNoteTag: String = "<note>",
        closeNoteTag: String = "</note>"
    ) {
        self.systemPromptProtectedTokens = systemPromptProtectedTokens
        self.recentWindowTokens = recentWindowTokens
        self.requireVerifiedNoteClosure = requireVerifiedNoteClosure
        self.openNoteTag = openNoteTag
        self.closeNoteTag = closeNoteTag
    }
}

public struct ClosedBookSkipPlan: Sendable, Equatable, Codable {
    public let skipBlockRanges: [Range<Int>]
    public let skipTokenRanges: [Range<Int>]
    public let protectedBlockIndices: [Int]
    public let pinTokenRanges: [Range<Int>]
    public let skippedTokenCount: Int
    public let retainedTokenCount: Int

    public init(
        skipBlockRanges: [Range<Int>],
        skipTokenRanges: [Range<Int>],
        protectedBlockIndices: [Int],
        pinTokenRanges: [Range<Int>],
        skippedTokenCount: Int,
        retainedTokenCount: Int
    ) {
        self.skipBlockRanges = skipBlockRanges
        self.skipTokenRanges = skipTokenRanges
        self.protectedBlockIndices = protectedBlockIndices
        self.pinTokenRanges = pinTokenRanges
        self.skippedTokenCount = skippedTokenCount
        self.retainedTokenCount = retainedTokenCount
    }
}

public enum ClosedBookPlanError: Error, Sendable, Equatable, LocalizedError {
    case invalidTotalTokens
    case invalidBlockRange(blockIndex: Int)
    case duplicateBlockIndex(Int)
    case overlappingOrUnsortedBlocks
    case invalidProtectedWindow
    case invalidNoteTags

    public var errorDescription: String? {
        switch self {
        case .invalidTotalTokens: "totalTokens must be non-negative"
        case .invalidBlockRange(let idx): "block \(idx) has an invalid index or token range"
        case .duplicateBlockIndex(let idx): "duplicate blockIndex \(idx)"
        case .overlappingOrUnsortedBlocks: "blocks must be sorted by non-overlapping token ranges"
        case .invalidProtectedWindow: "protected system or recent window sizes must be non-negative"
        case .invalidNoteTags: "note open and close tags must be non-empty"
        }
    }
}

public enum ClosedBookNotePlanner: Sendable {
    public static func hasClosedNoteBlock(
        in text: String,
        openTag: String = "<note>",
        closeTag: String = "</note>"
    ) -> Bool {
        guard !openTag.isEmpty, !closeTag.isEmpty,
              let openRange = text.range(of: openTag),
              let closeRange = text.range(of: closeTag, range: openRange.upperBound ..< text.endIndex) else {
            return false
        }
        let inner = text[openRange.upperBound ..< closeRange.lowerBound]
        return inner.contains { !$0.isWhitespace }
    }

    public static func plan(
        blocks: [ClosedBookKVBlock],
        totalTokens: Int,
        closedNoteGroupIDs: Set<UInt64>,
        config: ClosedBookPlanConfig = ClosedBookPlanConfig()
    ) throws(ClosedBookPlanError) -> ClosedBookSkipPlan {
        try validateInputs(blocks: blocks, totalTokens: totalTokens, config: config)
        let verifiedGroups = collectVerifiedGroups(blocks: blocks, closedNoteGroupIDs: closedNoteGroupIDs, config: config)
        let activeGroups = collectActiveGroups(blocks: blocks)
        let systemEnd = min(totalTokens, config.systemPromptProtectedTokens)
        let recentStart = max(0, totalTokens - config.recentWindowTokens)

        var rawSkipBlocks: [Range<Int>] = []
        var rawSkipTokens: [Range<Int>] = []
        var rawPinTokens: [Range<Int>] = []
        var protectedIndices: [Int] = []
        var skippedTokens = 0

        for block in blocks {
            if block.role == .systemPrompt || (block.role == .verifiedNote && block.isVerifiedClosed) {
                rawPinTokens.append(block.tokenRange)
            }
            if isSkippable(
                block: block,
                verifiedGroups: verifiedGroups,
                activeGroups: activeGroups,
                systemEnd: systemEnd,
                recentStart: recentStart
            ) {
                rawSkipBlocks.append(block.blockIndex ..< (block.blockIndex + 1))
                rawSkipTokens.append(block.tokenRange)
                skippedTokens += block.tokenCount
            } else {
                protectedIndices.append(block.blockIndex)
            }
        }

        let sortedSkipBlocks = mergeRanges(rawSkipBlocks.sorted { $0.lowerBound < $1.lowerBound })
        let mergedSkipTokens = mergeRanges(rawSkipTokens)
        let mergedPins = mergeRanges(rawPinTokens)
        return ClosedBookSkipPlan(
            skipBlockRanges: sortedSkipBlocks,
            skipTokenRanges: mergedSkipTokens,
            protectedBlockIndices: protectedIndices,
            pinTokenRanges: mergedPins,
            skippedTokenCount: skippedTokens,
            retainedTokenCount: max(0, totalTokens - skippedTokens)
        )
    }

    private static func validateInputs(
        blocks: [ClosedBookKVBlock],
        totalTokens: Int,
        config: ClosedBookPlanConfig
    ) throws(ClosedBookPlanError) {
        guard totalTokens >= 0 else { throw .invalidTotalTokens }
        guard config.systemPromptProtectedTokens >= 0, config.recentWindowTokens >= 0 else {
            throw .invalidProtectedWindow
        }
        guard !config.openNoteTag.isEmpty, !config.closeNoteTag.isEmpty else {
            throw .invalidNoteTags
        }
        var seenIndices = Set<Int>()
        var previousUpper = 0
        for block in blocks {
            guard block.blockIndex >= 0,
                  block.tokenRange.lowerBound >= 0,
                  block.tokenRange.lowerBound < block.tokenRange.upperBound,
                  block.tokenRange.upperBound <= totalTokens
            else {
                throw .invalidBlockRange(blockIndex: block.blockIndex)
            }
            guard seenIndices.insert(block.blockIndex).inserted else {
                throw .duplicateBlockIndex(block.blockIndex)
            }
            guard block.tokenRange.lowerBound >= previousUpper else {
                throw .overlappingOrUnsortedBlocks
            }
            previousUpper = block.tokenRange.upperBound
        }
    }

    private static func collectVerifiedGroups(
        blocks: [ClosedBookKVBlock],
        closedNoteGroupIDs: Set<UInt64>,
        config: ClosedBookPlanConfig
    ) -> Set<UInt64> {
        guard config.requireVerifiedNoteClosure else { return closedNoteGroupIDs }
        var verified = Set<UInt64>()
        for block in blocks where block.role == .verifiedNote && block.isVerifiedClosed {
            if let groupID = block.noteGroupID, closedNoteGroupIDs.contains(groupID) {
                verified.insert(groupID)
            }
        }
        return verified
    }

    private static func collectActiveGroups(blocks: [ClosedBookKVBlock]) -> Set<UInt64> {
        var active = Set<UInt64>()
        for block in blocks where block.role == .activeNote {
            if let groupID = block.noteGroupID {
                active.insert(groupID)
            }
        }
        return active
    }

    private static func isSkippable(
        block: ClosedBookKVBlock,
        verifiedGroups: Set<UInt64>,
        activeGroups: Set<UInt64>,
        systemEnd: Int,
        recentStart: Int
    ) -> Bool {
        guard block.role == .sourceDocument,
              let groupID = block.noteGroupID,
              verifiedGroups.contains(groupID),
              !activeGroups.contains(groupID)
        else { return false }
        if block.tokenRange.lowerBound < systemEnd { return false }
        if block.tokenRange.upperBound > recentStart { return false }
        return true
    }

    private static func mergeRanges(_ ranges: [Range<Int>]) -> [Range<Int>] {
        guard !ranges.isEmpty else { return [] }
        var merged: [Range<Int>] = []
        merged.reserveCapacity(ranges.count)
        var current = ranges[0]
        for idx in 1 ..< ranges.count {
            let next = ranges[idx]
            if next.lowerBound <= current.upperBound {
                current = current.lowerBound ..< max(current.upperBound, next.upperBound)
            } else {
                merged.append(current)
                current = next
            }
        }
        merged.append(current)
        return merged
    }
}
