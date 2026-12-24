import Foundation

public enum EmbedKVAndStrideKVError: Error, Sendable, Equatable {
    case invalidBlockSize
    case invalidHeadDim
    case invalidMaxBitsPerElement
    case invalidTargetBitsPerElement
    case shapeMismatch
    case nonFiniteValue
    case invalidStride
    case invalidStepIndex
    case invalidTopK
    case invalidSinkOrRecent
    case invalidSeqLen
}

public struct EmbedKVConfig: Sendable, Codable, Equatable {
    public let headDim: Int
    public let blockSize: Int
    public let maxBitsPerElement: Int

    public init(headDim: Int, blockSize: Int = 16, maxBitsPerElement: Int = 4) {
        self.headDim = headDim
        self.blockSize = blockSize
        self.maxBitsPerElement = maxBitsPerElement
    }

    public func validate() throws(EmbedKVAndStrideKVError) {
        guard headDim > 0 else { throw .invalidHeadDim }
        guard blockSize >= 2, (blockSize & (blockSize - 1)) == 0, headDim.isMultiple(of: blockSize) else {
            throw .invalidBlockSize
        }
        guard (1 ... 8).contains(maxBitsPerElement) else { throw .invalidMaxBitsPerElement }
    }
}

public struct EmbedKVEncodedStream: Sendable, Equatable {
    public let config: EmbedKVConfig
    public let rowCount: Int
    public let scales: [Float]
    public let packedPlanes: [UInt8]
    public let bytesPerRow: Int

    public init(
        config: EmbedKVConfig,
        rowCount: Int,
        scales: [Float],
        packedPlanes: [UInt8],
        bytesPerRow: Int
    ) {
        self.config = config
        self.rowCount = rowCount
        self.scales = scales
        self.packedPlanes = packedPlanes
        self.bytesPerRow = bytesPerRow
    }
}

public enum EmbedKVCodecCore: Sendable {
    public static func encodeHost(
        rows: [Float],
        config: EmbedKVConfig
    ) throws(EmbedKVAndStrideKVError) -> EmbedKVEncodedStream {
        try config.validate()
        let headDim = config.headDim
        guard rows.count.isMultiple(of: headDim) else { throw .shapeMismatch }
        let rowCount = rows.count / headDim
        let (bitsPerRow, bOv) = headDim.multipliedReportingOverflow(by: config.maxBitsPerElement)
        guard !bOv else { throw .invalidHeadDim }
        let (bytesNum, byOv) = bitsPerRow.addingReportingOverflow(7)
        guard !byOv else { throw .invalidHeadDim }
        let bytesPerRow = bytesNum / 8
        let (packedCount, pOv) = rowCount.multipliedReportingOverflow(by: bytesPerRow)
        guard !pOv else { throw .shapeMismatch }
        var scales = [Float](repeating: 0, count: rowCount)
        var packed = [UInt8](repeating: 0, count: packedCount)

        for rowIdx in 0 ..< rowCount {
            let srcBase = rowIdx * headDim
            let dstBase = rowIdx * bytesPerRow
            let scale = try computeRowScale(rows: rows, base: srcBase, headDim: headDim)
            scales[rowIdx] = scale
            guard scale > 0 else { continue }
            packRowPlanes(
                rows: rows,
                srcBase: srcBase,
                scale: scale,
                config: config,
                packed: &packed,
                dstBase: dstBase
            )
        }

        return EmbedKVEncodedStream(
            config: config,
            rowCount: rowCount,
            scales: scales,
            packedPlanes: packed,
            bytesPerRow: bytesPerRow
        )
    }

    public static func decodeHostPrefix(
        stream: EmbedKVEncodedStream,
        targetBPE: Double
    ) throws(EmbedKVAndStrideKVError) -> [Float] {
        try stream.config.validate()
        let headDim = stream.config.headDim
        let maxBits = stream.config.maxBitsPerElement
        guard targetBPE.isFinite, targetBPE >= 0.0, targetBPE <= Double(maxBits) else {
            throw .invalidTargetBitsPerElement
        }
        let (bitsPerRow, bOv) = headDim.multipliedReportingOverflow(by: maxBits)
        guard !bOv else { throw .invalidHeadDim }
        let (bytesNum, byOv) = bitsPerRow.addingReportingOverflow(7)
        guard !byOv else { throw .invalidHeadDim }
        let expectedBytesPerRow = bytesNum / 8
        guard stream.rowCount >= 0 else { throw .shapeMismatch }
        let (expectedPacked, pOv) = stream.rowCount.multipliedReportingOverflow(by: stream.bytesPerRow)
        let (totalElements, tOv) = stream.rowCount.multipliedReportingOverflow(by: headDim)
        guard !pOv, !tOv,
              stream.bytesPerRow == expectedBytesPerRow,
              stream.scales.count == stream.rowCount,
              stream.packedPlanes.count == expectedPacked
        else {
            throw .shapeMismatch
        }

        guard totalElements > 0 else { return [] }
        for scale in stream.scales {
            guard scale.isFinite, scale >= 0.0 else { throw .nonFiniteValue }
        }
        let bitBudget = min(bitsPerRow, max(0, Int((targetBPE * Double(headDim)).rounded(.down))))
        guard bitBudget > 0 else {
            return [Float](repeating: 0, count: totalElements)
        }

        var output = [Float](repeating: 0, count: totalElements)
        let fullPlanes = bitBudget / headDim
        let remainder = bitBudget % headDim

        for rowIdx in 0 ..< stream.rowCount {
            let scale = stream.scales[rowIdx]
            guard scale.isFinite else { throw .nonFiniteValue }
            guard scale > 0 else { continue }
            let srcBase = rowIdx * stream.bytesPerRow
            let dstBase = rowIdx * headDim
            let context = RowUnpackContext(
                srcBase: srcBase,
                dstBase: dstBase,
                scale: scale,
                headDim: headDim,
                fullPlanes: fullPlanes,
                remainder: remainder
            )
            unpackRowPrefix(packed: stream.packedPlanes, context: context, output: &output)
        }
        return output
    }

    private static func computeRowScale(
        rows: [Float],
        base: Int,
        headDim: Int
    ) throws(EmbedKVAndStrideKVError) -> Float {
        var maxAbs: Double = 0.0
        var sumSq: Double = 0.0
        for col in 0 ..< headDim {
            let value = rows[base + col]
            guard value.isFinite else { throw .nonFiniteValue }
            let absVal = abs(Double(value))
            if absVal > maxAbs { maxAbs = absVal }
            sumSq += absVal * absVal
        }
        let rms = Foundation.sqrt(sumSq / Double(headDim))
        let minNormal = Double(Float.leastNormalMagnitude)
        guard maxAbs >= minNormal, rms >= minNormal, rms.isFinite else { return 0.0 }
        let clipped = min(maxAbs, 2.0 * rms)
        let scale = Float(clipped)
        return (scale.isFinite && scale >= Float.leastNormalMagnitude) ? scale : 0.0
    }

    private static func packRowPlanes(
        rows: [Float],
        srcBase: Int,
        scale: Float,
        config: EmbedKVConfig,
        packed: inout [UInt8],
        dstBase: Int
    ) {
        let headDim = config.headDim
        let maxBits = config.maxBitsPerElement
        let levels = 1 << maxBits
        let invScale = 1.0 / Double(scale)
        let halfLevels = 0.5 * Double(levels)

        for col in 0 ..< headDim {
            let normalized = min(max(Double(rows[srcBase + col]) * invScale, -1.0), 1.0)
            let rawCode = Int(((normalized + 1.0) * halfLevels).rounded(.down))
            let code = min(max(rawCode, 0), levels - 1)
            for plane in 0 ..< maxBits {
                let bit = (code >> (maxBits - 1 - plane)) & 1
                if bit != 0 {
                    let bitOffset = plane * headDim + col
                    packed[dstBase + (bitOffset >> 3)] |= UInt8(1) << UInt8(bitOffset & 7)
                }
            }
        }
    }

    private struct RowUnpackContext {
        let srcBase: Int
        let dstBase: Int
        let scale: Float
        let headDim: Int
        let fullPlanes: Int
        let remainder: Int
    }

    private static func unpackRowPrefix(
        packed: [UInt8],
        context: RowUnpackContext,
        output: inout [Float]
    ) {
        let scaleDouble = Double(context.scale)
        for col in 0 ..< context.headDim {
            let planesForCol = col < context.remainder ? (context.fullPlanes + 1) : context.fullPlanes
            guard planesForCol > 0 else { continue }
            var prefix = 0
            for plane in 0 ..< planesForCol {
                let bitOffset = plane * context.headDim + col
                let byte = packed[context.srcBase + (bitOffset >> 3)]
                let bit = Int((byte >> UInt8(bitOffset & 7)) & 1)
                prefix = (prefix << 1) | bit
            }
            let subLevels = Double(1 << planesForCol)
            let center01 = (Double(prefix) + 0.5) / subLevels
            output[context.dstBase + col] = Float((center01 * 2.0 - 1.0) * scaleDouble)
        }
    }
}

public struct StrideKVConfig: Sendable, Codable, Equatable {
    public let blockTokens: Int
    public let sinkTokens: Int
    public let recentTokens: Int
    public let topK: Int
    public let refreshStride: Int

    public init(
        blockTokens: Int = 64,
        sinkTokens: Int = 128,
        recentTokens: Int = 256,
        topK: Int = 4,
        refreshStride: Int = 4
    ) {
        self.blockTokens = blockTokens
        self.sinkTokens = sinkTokens
        self.recentTokens = recentTokens
        self.topK = topK
        self.refreshStride = refreshStride
    }

    public func validate() throws(EmbedKVAndStrideKVError) {
        guard blockTokens > 0 else { throw .invalidBlockSize }
        guard sinkTokens >= 0, recentTokens >= 0 else { throw .invalidSinkOrRecent }
        guard topK >= 0 else { throw .invalidTopK }
        guard refreshStride > 0 else { throw .invalidStride }
    }
}

public struct StrideKVSequenceState: Sendable, Equatable {
    public var lastSeqLen: Int
    public var lastRefreshStep: Int?
    public var cachedMiddleBlocks: [Int32]?
    public var cachedBatch: Int?
    public var cachedKVHeads: Int?

    public init(
        lastSeqLen: Int = 0,
        lastRefreshStep: Int? = nil,
        cachedMiddleBlocks: [Int32]? = nil,
        cachedBatch: Int? = nil,
        cachedKVHeads: Int? = nil
    ) {
        self.lastSeqLen = lastSeqLen
        self.lastRefreshStep = lastRefreshStep
        self.cachedMiddleBlocks = cachedMiddleBlocks
        self.cachedBatch = cachedBatch
        self.cachedKVHeads = cachedKVHeads
    }
}

public struct StrideKVStepPlan: Sendable, Equatable {
    public let middleRange: Range<Int>
    public let shouldRefresh: Bool
    public let useDenseBypass: Bool
    public let sinkAndRecentOnly: Bool
    public let invalidatedCache: Bool
    public let selectedMiddleBlocks: [Int32]?

    public init(
        middleRange: Range<Int>,
        shouldRefresh: Bool,
        useDenseBypass: Bool,
        sinkAndRecentOnly: Bool,
        invalidatedCache: Bool,
        selectedMiddleBlocks: [Int32]?
    ) {
        self.middleRange = middleRange
        self.shouldRefresh = shouldRefresh
        self.useDenseBypass = useDenseBypass
        self.sinkAndRecentOnly = sinkAndRecentOnly
        self.invalidatedCache = invalidatedCache
        self.selectedMiddleBlocks = selectedMiddleBlocks
    }
}

public enum StrideKVReusePlanner: Sendable {
    public static func plan(
        seqLen: Int,
        stepIndex: Int,
        config: StrideKVConfig,
        state: inout StrideKVSequenceState
    ) throws(EmbedKVAndStrideKVError) -> StrideKVStepPlan {
        try config.validate()
        guard stepIndex >= 0 else { throw .invalidStepIndex }
        guard seqLen >= 0 else { throw .invalidSeqLen }

        let invalidated = seqLen < state.lastSeqLen
        if invalidated { clearCache(&state) }
        let (middle, insideFixedWindow) = computeMiddleBounds(seqLen: seqLen, config: config)
        if config.topK == 0 || insideFixedWindow || middle.count <= config.topK {
            state.lastSeqLen = seqLen
            clearCache(&state)
            return StrideKVStepPlan(
                middleRange: middle,
                shouldRefresh: false,
                useDenseBypass: insideFixedWindow || config.topK > 0,
                sinkAndRecentOnly: config.topK == 0,
                invalidatedCache: invalidated,
                selectedMiddleBlocks: nil
            )
        }
        let cached = validatedCache(state.cachedMiddleBlocks, middle: middle)
        let strideDue = state.lastRefreshStep.map { $0 < 0 || stepIndex < $0 || (stepIndex - $0) >= config.refreshStride } ?? true
        let shouldRefresh = cached == nil || strideDue
        state.lastSeqLen = seqLen
        if shouldRefresh { state.cachedMiddleBlocks = nil }
        return StrideKVStepPlan(
            middleRange: middle,
            shouldRefresh: shouldRefresh,
            useDenseBypass: false,
            sinkAndRecentOnly: false,
            invalidatedCache: invalidated,
            selectedMiddleBlocks: shouldRefresh ? nil : cached
        )
    }

    public static func recordRefresh(
        blocks: [Int32],
        seqLen: Int,
        stepIndex: Int,
        state: inout StrideKVSequenceState
    ) {
        guard stepIndex >= 0, seqLen >= 0 else {
            clearCache(&state)
            return
        }
        state.lastSeqLen = seqLen
        state.lastRefreshStep = stepIndex
        state.cachedMiddleBlocks = blocks
    }

    private static func clearCache(_ state: inout StrideKVSequenceState) {
        state.cachedMiddleBlocks = nil
        state.lastRefreshStep = nil
        state.cachedBatch = nil
        state.cachedKVHeads = nil
    }

    private static func computeMiddleBounds(seqLen: Int, config: StrideKVConfig) -> (Range<Int>, Bool) {
        let firstMiddle = config.sinkTokens == 0 ? 0 : ((config.sinkTokens - 1) / config.blockTokens) + 1
        let tail = max(0, seqLen - config.recentTokens)
        let lastMiddle = max(firstMiddle, tail / config.blockTokens)
        let (fixedSum, ov) = config.sinkTokens.addingReportingOverflow(config.recentTokens)
        let insideFixed = ov || seqLen <= fixedSum
        return (firstMiddle ..< lastMiddle, insideFixed)
    }

    private static func validatedCache(_ cached: [Int32]?, middle: Range<Int>) -> [Int32]? {
        guard let cached, !cached.isEmpty,
              let lo = Int32(exactly: middle.lowerBound),
              let hi = Int32(exactly: middle.upperBound) else { return nil }
        guard cached.allSatisfy({ $0 >= lo && $0 < hi }) else { return nil }
        return cached
    }
}
