import CryptoKit
import Foundation

public enum CutsceneMotionLivenessClass: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case tooStatic = "too_static", healthy = "healthy", tooChaotic = "too_chaotic"
}

public struct CutsceneMotionLivenessAttempt: Sendable, Codable, Equatable, Hashable {
    public let attempt: Int
    public let seed: UInt64
    public let oceanMAE: Double
    public let classification: CutsceneMotionLivenessClass
    enum CodingKeys: String, CodingKey { case attempt, seed, classification, oceanMAE = "ocean_mae" }
    public init(attempt: Int, seed: UInt64, oceanMAE: Double, classification: CutsceneMotionLivenessClass) {
        (self.attempt, self.seed, self.oceanMAE, self.classification) = (attempt, seed, oceanMAE, classification)
    }
}

public enum CutsceneMotionRetryDecision: Sendable, Codable, Equatable, Hashable {
    case accept(CutsceneMotionLivenessAttempt)
    case retry(nextAttempt: Int, nextSeed: UInt64, lastAttempt: CutsceneMotionLivenessAttempt)
    case rejectExhausted(lastAttempt: CutsceneMotionLivenessAttempt)
}

public struct CutsceneMotionLivenessGate: Sendable, Codable, Equatable, Hashable {
    public static let maxFrames = 1_024
    public static let maxFramePixels = 33_177_600
    public static let maxTotalSamples = 256_000_000
    public let policy: CutsceneMotionGatePolicy
    public let baseSeed: UInt64
    public private(set) var records: [CutsceneMotionLivenessAttempt]
    public private(set) var bestHealthy: CutsceneMotionLivenessAttempt?

    public init(policy: CutsceneMotionGatePolicy, baseSeed: UInt64) throws(BasaltError) {
        try Self.validatePolicy(policy)
        _ = try policy.deterministicSeeds(baseSeed: baseSeed)
        (self.policy, self.baseSeed, self.records, self.bestHealthy) = (policy, baseSeed, [], nil)
    }

    public var attemptsUsed: Int { records.count }
    public var remainingRetries: Int { max(0, policy.maxRetries - max(0, records.count - 1)) }

    public func nextSeed(forAttempt attempt: Int) throws(BasaltError) -> UInt64 {
        try Self.validatePolicy(policy)
        guard (0 ... policy.maxRetries).contains(attempt) else { throw .invalidRequestStructure(details: "cutscene liveness: attempt exceeds maxRetries") }
        return try policy.deterministicSeeds(baseSeed: baseSeed)[attempt]
    }

    public mutating func record(oceanMAE: Double) throws(BasaltError) -> CutsceneMotionRetryDecision {
        try Self.validatePolicy(policy)
        let attemptIndex = records.count
        guard attemptIndex <= policy.maxRetries else {
            throw .invalidRequestStructure(details: "cutscene liveness: retry cap \(policy.maxRetries) exhausted")
        }
        let kind = try Self.classify(oceanMAE: oceanMAE, policy: policy)
        let entry = CutsceneMotionLivenessAttempt(attempt: attemptIndex, seed: try nextSeed(forAttempt: attemptIndex), oceanMAE: oceanMAE, classification: kind)
        records.append(entry)
        if kind == .healthy {
            let target = 0.5 * (policy.minMAE + policy.maxMAE)
            if bestHealthy.map({ abs(entry.oceanMAE - target) < abs($0.oceanMAE - target) }) ?? true { bestHealthy = entry }
            return .accept(entry)
        }
        if attemptIndex < policy.maxRetries {
            return .retry(nextAttempt: attemptIndex + 1, nextSeed: try nextSeed(forAttempt: attemptIndex + 1), lastAttempt: entry)
        }
        return bestHealthy.map { .accept($0) } ?? .rejectExhausted(lastAttempt: entry)
    }

    public mutating func evaluate(frames: [[Double]], width: Int, height: Int, mask: [Bool]) throws(BasaltError) -> CutsceneMotionRetryDecision {
        let mae = try Self.computeOceanMAE(frames: frames, width: width, height: height, mask: mask)
        return try record(oceanMAE: mae)
    }
    public mutating func evaluate(frames: [[Double]], width: Int, height: Int) throws(BasaltError) -> CutsceneMotionRetryDecision {
        let mae = try Self.computeOceanMAE(frames: frames, width: width, height: height, roi: policy.roi)
        return try record(oceanMAE: mae)
    }
    public func finalize() throws(BasaltError) -> CutsceneMotionLivenessAttempt {
        try Self.validatePolicy(policy)
        guard let bestHealthy, bestHealthy.classification == .healthy,
              bestHealthy.oceanMAE.isFinite, bestHealthy.oceanMAE >= policy.minMAE, bestHealthy.oceanMAE <= policy.maxMAE else {
            throw .modelInferenceError(details: "cutscene liveness: no healthy ocean_MAE within \(records.count) attempts")
        }
        return bestHealthy
    }
}

extension CutsceneMotionLivenessGate {
    public static func validatePolicy(_ policy: CutsceneMotionGatePolicy) throws(BasaltError) {
        guard policy.minMAE.isFinite, policy.maxMAE.isFinite, policy.minMAE >= 0.0, policy.minMAE < policy.maxMAE,
              policy.measureBeforeGrain, policy.roi.isValid,
              (0 ... CutsceneMotionGatePolicy.maxAllowedRetries).contains(policy.maxRetries), policy.seedStride > 0 else {
            throw .invalidRequestStructure(details: "cutscene liveness: invalid motion gate policy")
        }
    }

    public static func classify(oceanMAE: Double, policy: CutsceneMotionGatePolicy) throws(BasaltError) -> CutsceneMotionLivenessClass {
        try validatePolicy(policy)
        guard oceanMAE.isFinite, oceanMAE >= 0.0 else {
            throw .invalidRequestStructure(details: "cutscene liveness: ocean_MAE must be finite and >= 0")
        }
        return oceanMAE < policy.minMAE ? .tooStatic : (oceanMAE > policy.maxMAE ? .tooChaotic : .healthy)
    }

    public static func roiMask(width: Int, height: Int, rect: CutsceneNormalizedRect) throws(BasaltError) -> [Bool] {
        guard rect.isValid else { throw .invalidRequestStructure(details: "cutscene liveness: invalid normalized ROI") }
        let pixelCount = try checkedFramePixelCount(width: width, height: height)
        let x0 = min(max(0, Int((rect.x * Double(width)).rounded())), width - 1)
        let y0 = min(max(0, Int((rect.y * Double(height)).rounded())), height - 1)
        let x1 = min(width, max(x0 + 1, Int(((rect.x + rect.width) * Double(width)).rounded())))
        let y1 = min(height, max(y0 + 1, Int(((rect.y + rect.height) * Double(height)).rounded())))
        var mask = [Bool](repeating: false, count: pixelCount)
        for y in y0 ..< y1 { for x in x0 ..< x1 { mask[y * width + x] = true } }
        return mask
    }

    public static func computeOceanMAE(frames: [[Double]], width: Int, height: Int, mask: [Bool]) throws(BasaltError) -> Double {
        let pixelCount = try validateFrameBuffers(frames, width: width, height: height)
        guard mask.count == pixelCount else { throw .invalidRequestStructure(details: "cutscene liveness: mask length mismatch") }
        let active = (0 ..< pixelCount).filter { mask[$0] }
        guard !active.isEmpty else { throw .invalidRequestStructure(details: "cutscene liveness: ROI mask selects zero pixels") }
        var sum = 0.0
        for idx in 1 ..< frames.count {
            let (prev, curr) = (frames[idx - 1], frames[idx])
            for px in active { sum += abs(curr[px] - prev[px]) }
        }
        let mae = sum / (Double(frames.count - 1) * Double(active.count))
        guard mae.isFinite, mae >= 0.0 else { throw .invalidRequestStructure(details: "cutscene liveness: non-finite ocean_MAE") }
        return mae
    }

    public static func computeOceanMAE(frames: [[Double]], width: Int, height: Int, roi: CutsceneNormalizedRect) throws(BasaltError) -> Double {
        let mask = try roiMask(width: width, height: height, rect: roi)
        return try computeOceanMAE(frames: frames, width: width, height: height, mask: mask)
    }

    private static func checkedFramePixelCount(width: Int, height: Int) throws(BasaltError) -> Int {
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        guard width >= 1, height >= 1, !overflow, pixelCount <= maxFramePixels else {
            throw .invalidRequestStructure(details: "cutscene liveness: frame dimensions invalid or exceed pre-allocation cap")
        }
        return pixelCount
    }

    private static func validateFrameBuffers(_ frames: [[Double]], width: Int, height: Int) throws(BasaltError) -> Int {
        guard (2 ... maxFrames).contains(frames.count) else {
            throw .invalidRequestStructure(details: "cutscene liveness: frame count must be in 2...\(maxFrames)")
        }
        let pixelCount = try checkedFramePixelCount(width: width, height: height)
        let (totalSamples, overflow) = frames.count.multipliedReportingOverflow(by: pixelCount)
        guard !overflow, totalSamples <= maxTotalSamples else {
            throw .invalidRequestStructure(details: "cutscene liveness: total frame samples exceed pre-allocation cap")
        }
        for (idx, frame) in frames.enumerated() {
            guard frame.count == pixelCount, frame.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "cutscene liveness: frame \(idx) invalid length or non-finite value")
            }
        }
        return pixelCount
    }
}

public enum CutsceneMasterCodec: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case h264High = "h264_high", hevcMain = "hevc_main"
}

public struct CutscenePixelRect: Sendable, Codable, Equatable, Hashable {
    public let x, y, width, height: Int
    public init(x: Int, y: Int, width: Int, height: Int) { (self.x, self.y, self.width, self.height) = (x, y, width, height) }
    public var maxX: Int { x + width }
    public var maxY: Int { y + height }
    public var pixelCount: Int { width * height }
}

public struct CutsceneTileMargins: Sendable, Codable, Equatable, Hashable {
    public let left, right, top, bottom: Int
    public init(left: Int, right: Int, top: Int, bottom: Int) { (self.left, self.right, self.top, self.bottom) = (left, right, top, bottom) }
}

public struct CutsceneMasteringTile: Sendable, Codable, Equatable, Hashable {
    public let row, col: Int
    public let sourceRect, upscaledRect, coreUpscaledRect: CutscenePixelRect
    public let seamBlendMargins: CutsceneTileMargins
    public init(row: Int, col: Int, sourceRect: CutscenePixelRect, upscaledRect: CutscenePixelRect, coreUpscaledRect: CutscenePixelRect, seamBlendMargins: CutsceneTileMargins) {
        (self.row, self.col, self.sourceRect, self.upscaledRect, self.coreUpscaledRect, self.seamBlendMargins) = (row, col, sourceRect, upscaledRect, coreUpscaledRect, seamBlendMargins)
    }
}

public struct CutsceneMasteringTileConfig: Sendable, Codable, Equatable, Hashable {
    public struct TileLayout: Sendable, Codable, Equatable, Hashable {
        public var rows, cols, inputOverlapPixels: Int
        public init(rows: Int = 2, cols: Int = 2, inputOverlapPixels: Int = 16) { (self.rows, self.cols, self.inputOverlapPixels) = (rows, cols, inputOverlapPixels) }
    }

    public struct CodecPolicy: Sendable, Codable, Equatable, Hashable {
        public var codec: CutsceneMasterCodec
        public var fps, frameCount, gopSize, bFrames: Int
        public init(codec: CutsceneMasterCodec = .h264High, fps: Int = 30, frameCount: Int = 160, gopSize: Int = 15, bFrames: Int = 0) {
            (self.codec, self.fps, self.frameCount, self.gopSize, self.bFrames) = (codec, fps, frameCount, gopSize, bFrames)
        }
    }

    public static let defaultSource = VideoDimensions(width: 1_280, height: 720)
    public static let defaultTarget = VideoDimensions(width: 1_920, height: 1_080)
    public static let ultraSharp4x1080p = CutsceneMasteringTileConfig()
    public var source, target: VideoDimensions
    public var upscaleFactor: Int
    public var tileLayout: TileLayout
    public var codecPolicy: CodecPolicy
    public init(source: VideoDimensions = Self.defaultSource, upscaleFactor: Int = 4, target: VideoDimensions = Self.defaultTarget, tileLayout: TileLayout = TileLayout(), codecPolicy: CodecPolicy = CodecPolicy()) {
        (self.source, self.upscaleFactor, self.target, self.tileLayout, self.codecPolicy) = (source, upscaleFactor, target, tileLayout, codecPolicy)
    }
}

public struct CutsceneMasteringTilePlan: Sendable, Codable, Equatable, Hashable {
    public let sourceDimensions, upscaledDimensions, targetDimensions: VideoDimensions
    public let upscaleFactor, tileRows, tileCols: Int
    public let downsampleRatioX, downsampleRatioY: Double
    public let tiles: [CutsceneMasteringTile]
    public let estimatedFrameWorkingBytes: Int64
    public let ffmpegCodecArguments: [String]
}

public enum CutsceneMasteringTilePlanner: Sendable {
    public static let maxUpscaledPixels = 33_177_600
    public static let maxTilePixels = 16_777_216
    public static let maxFrameCount = 32_768
    public static let maxWorkingBufferBytes: Int64 = 512 * 1024 * 1024
    public static let maxTotalOutputPixels: Int64 = 128_000_000_000

    public static func plan(_ config: CutsceneMasteringTileConfig) throws(BasaltError) -> CutsceneMasteringTilePlan {
        let (upscaled, workingBytes) = try validateConfigAndCaps(config)
        let rowSpans = try buildAxisSpans(length: config.source.height, count: config.tileLayout.rows, overlap: config.tileLayout.inputOverlapPixels)
        let colSpans = try buildAxisSpans(length: config.source.width, count: config.tileLayout.cols, overlap: config.tileLayout.inputOverlapPixels)
        var tiles: [CutsceneMasteringTile] = []
        tiles.reserveCapacity(rowSpans.count * colSpans.count)
        for (r, rowSpan) in rowSpans.enumerated() {
            for (c, colSpan) in colSpans.enumerated() { tiles.append(try makeTile(row: r, col: c, rowSpan: rowSpan, colSpan: colSpan, scale: config.upscaleFactor)) }
        }
        let codecArgs = buildCodecArguments(target: config.target, policy: config.codecPolicy)
        try validateFFmpegArguments(codecArgs)
        return CutsceneMasteringTilePlan(
            sourceDimensions: config.source, upscaledDimensions: upscaled, targetDimensions: config.target,
            upscaleFactor: config.upscaleFactor, tileRows: config.tileLayout.rows, tileCols: config.tileLayout.cols,
            downsampleRatioX: Double(upscaled.width) / Double(config.target.width), downsampleRatioY: Double(upscaled.height) / Double(config.target.height),
            tiles: tiles, estimatedFrameWorkingBytes: workingBytes, ffmpegCodecArguments: codecArgs
        )
    }

    public static func ffmpegEncodeArguments(for plan: CutsceneMasteringTilePlan, inputPath: String, outputPath: String) throws(BasaltError) -> [String] {
        try validateFFmpegPath(inputPath, label: "inputPath")
        try validateFFmpegPath(outputPath, label: "outputPath")
        let args = ["-nostdin", "-y", "-i", inputPath] + Array(plan.ffmpegCodecArguments.dropFirst()) + [outputPath]
        try validateFFmpegArguments(args)
        return args
    }
    public static func losslessConcatFFmpegArguments(concatListPath: String, outputPath: String) throws(BasaltError) -> [String] {
        try validateFFmpegPath(concatListPath, label: "concatListPath")
        try validateFFmpegPath(outputPath, label: "outputPath")
        let args = ["-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", concatListPath, "-c", "copy", "-movflags", "+faststart", outputPath]
        try validateFFmpegArguments(args)
        return args
    }
    public static func validateFFmpegArguments(_ arguments: [String]) throws(BasaltError) {
        guard arguments.first == "-nostdin", arguments.allSatisfy({ !$0.contains("\0") && !CutsceneSafeArtifactLayout.containsControlCharacters($0) }) else {
            throw .invalidRequestStructure(details: "cutscene ffmpeg: arguments must begin with -nostdin and contain no control bytes")
        }
        if let bfIdx = arguments.firstIndex(of: "-bf"), !(bfIdx + 1 < arguments.count && arguments[bfIdx + 1] == "0") {
            throw .invalidRequestStructure(details: "cutscene ffmpeg: -bf must be 0 for closed-IDR seek")
        }
        if let gIdx = arguments.firstIndex(of: "-g"), !(gIdx + 1 < arguments.count && (Int(arguments[gIdx + 1]) ?? 0) > 0) {
            throw .invalidRequestStructure(details: "cutscene ffmpeg: -g must specify a positive GOP size")
        }
    }

    public static func verifyFullCoverage(_ plan: CutsceneMasteringTilePlan) -> Bool {
        let (rows, cols) = (plan.tileRows, plan.tileCols)
        guard rows > 0, cols > 0, plan.tiles.count == rows * cols else { return false }
        var expectedY = 0
        for r in 0 ..< rows {
            var expectedX = 0
            let rowHeight = plan.tiles[r * cols].coreUpscaledRect.height
            guard rowHeight > 0 else { return false }
            for c in 0 ..< cols {
                let tile = plan.tiles[r * cols + c]
                guard isValidCoveredTile(tile, plan: plan, expectedX: expectedX, expectedY: expectedY, rowHeight: rowHeight) else { return false }
                expectedX = tile.coreUpscaledRect.maxX
            }
            guard expectedX == plan.upscaledDimensions.width else { return false }
            expectedY += rowHeight
        }
        return expectedY == plan.upscaledDimensions.height
    }
}

private struct AxisTileSpan {
    let core, padded: Range<Int>
    let leadingOverlap, trailingOverlap: Int
}

private extension CutsceneMasteringTilePlanner {
    static func validateConfigAndCaps(_ config: CutsceneMasteringTileConfig) throws(BasaltError) -> (VideoDimensions, Int64) {
        let gridRange = CutsceneMasteringSpec.allowedTileGridRange
        guard CutsceneMasteringSpec.supportedUpscaleFactors.contains(config.upscaleFactor),
              gridRange.contains(config.tileLayout.rows), gridRange.contains(config.tileLayout.cols), config.tileLayout.inputOverlapPixels >= 0,
              config.source.width >= config.tileLayout.cols, config.source.height >= config.tileLayout.rows,
              config.target.width >= 2, config.target.height >= 2, config.target.width.isMultiple(of: 2), config.target.height.isMultiple(of: 2),
              (1 ... CutsceneMasteringSpec.maxTargetFPS).contains(config.codecPolicy.fps),
              (1 ... maxFrameCount).contains(config.codecPolicy.frameCount),
              config.codecPolicy.gopSize >= 1, config.codecPolicy.bFrames == 0 else {
            throw .invalidRequestStructure(details: "cutscene mastering: invalid grid, even codec dimensions, or policy")
        }
        let (upW, ow) = config.source.width.multipliedReportingOverflow(by: config.upscaleFactor)
        let (upH, oh) = config.source.height.multipliedReportingOverflow(by: config.upscaleFactor)
        let (upPx, opx) = upW.multipliedReportingOverflow(by: upH)
        let (workBytes, ob) = Int64(upPx).multipliedReportingOverflow(by: 16)
        let (outFramePx, ofp) = Int64(config.target.width).multipliedReportingOverflow(by: Int64(config.target.height))
        let (totalOutPx, otp) = outFramePx.multipliedReportingOverflow(by: Int64(config.codecPolicy.frameCount))
        guard !ow, !oh, !opx, !ob, !ofp, !otp, config.target.width <= upW, config.target.height <= upH,
              upPx <= maxUpscaledPixels, workBytes <= maxWorkingBufferBytes, totalOutPx <= maxTotalOutputPixels else {
            throw .invalidRequestStructure(details: "cutscene mastering: dimensions or frame budget exceed pre-allocation cap")
        }
        return (VideoDimensions(width: upW, height: upH), workBytes)
    }

    static func buildAxisSpans(length: Int, count: Int, overlap: Int) throws(BasaltError) -> [AxisTileSpan] {
        if count == 1 {
            guard overlap <= length else { throw .invalidRequestStructure(details: "cutscene mastering: overlap exceeds axis length") }
            return [AxisTileSpan(core: 0 ..< length, padded: 0 ..< length, leadingOverlap: 0, trailingOverlap: 0)]
        }
        let cores = (0 ..< count).map { (($0 * length) / count) ..< ((($0 + 1) * length) / count) }
        let minCore = cores.map(\.count).min() ?? 0
        guard overlap <= minCore else { throw .invalidRequestStructure(details: "cutscene mastering: inputOverlapPixels \(overlap) > \(minCore)") }
        let (padBefore, padAfter) = (overlap / 2, overlap - overlap / 2)
        let padded = (0 ..< count).map { i in (i == 0 ? 0 : max(0, cores[i].lowerBound - padBefore)) ..< (i == count - 1 ? length : min(length, cores[i].upperBound + padAfter)) }
        return (0 ..< count).map { i in
            let lead = i == 0 ? 0 : max(0, padded[i - 1].upperBound - padded[i].lowerBound)
            let trail = i == count - 1 ? 0 : max(0, padded[i].upperBound - padded[i + 1].lowerBound)
            return AxisTileSpan(core: cores[i], padded: padded[i], leadingOverlap: lead, trailingOverlap: trail)
        }
    }

    static func makeTile(row: Int, col: Int, rowSpan: AxisTileSpan, colSpan: AxisTileSpan, scale: Int) throws(BasaltError) -> CutsceneMasteringTile {
        let src = CutscenePixelRect(x: colSpan.padded.lowerBound, y: rowSpan.padded.lowerBound, width: colSpan.padded.count, height: rowSpan.padded.count)
        let up = CutscenePixelRect(x: src.x * scale, y: src.y * scale, width: src.width * scale, height: src.height * scale)
        let (tilePx, opx) = up.width.multipliedReportingOverflow(by: up.height)
        guard !opx, tilePx <= maxTilePixels else { throw .invalidRequestStructure(details: "cutscene mastering: tile exceeds maxTilePixels cap") }
        let core = CutscenePixelRect(x: colSpan.core.lowerBound * scale, y: rowSpan.core.lowerBound * scale, width: colSpan.core.count * scale, height: rowSpan.core.count * scale)
        let margins = CutsceneTileMargins(left: colSpan.leadingOverlap * scale, right: colSpan.trailingOverlap * scale, top: rowSpan.leadingOverlap * scale, bottom: rowSpan.trailingOverlap * scale)
        return CutsceneMasteringTile(row: row, col: col, sourceRect: src, upscaledRect: up, coreUpscaledRect: core, seamBlendMargins: margins)
    }

    static func buildCodecArguments(target: VideoDimensions, policy: CutsceneMasteringTileConfig.CodecPolicy) -> [String] {
        let (codecName, profile) = policy.codec == .hevcMain ? ("libx265", "main") : ("libx264", "high")
        return ["-nostdin", "-vf", "scale=\(target.width):\(target.height):flags=area", "-c:v", codecName, "-profile:v", profile,
                "-pix_fmt", "yuv420p", "-bf", "\(policy.bFrames)", "-g", "\(policy.gopSize)", "-keyint_min", "\(policy.gopSize)", "-sc_threshold", "0", "-r", "\(policy.fps)"]
    }
    static func validateFFmpegPath(_ path: String, label: String) throws(BasaltError) {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed == path, !path.hasPrefix("-"), !path.contains("\0"), !path.contains("\\"),
              !CutsceneSafeArtifactLayout.containsControlCharacters(path), !path.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .invalidRequestStructure(details: "cutscene ffmpeg: unsafe \(label) '\(path)'")
        }
    }
    static func isValidCoveredTile(_ tile: CutsceneMasteringTile, plan: CutsceneMasteringTilePlan, expectedX: Int, expectedY: Int, rowHeight: Int) -> Bool {
        let (up, core, m) = (tile.upscaledRect, tile.coreUpscaledRect, tile.seamBlendMargins)
        guard core.x == expectedX, core.y == expectedY, core.width > 0, core.height == rowHeight,
              up.x <= core.x, up.y <= core.y, up.maxX >= core.maxX, up.maxY >= core.maxY,
              up.x >= 0, up.y >= 0, up.maxX <= plan.upscaledDimensions.width, up.maxY <= plan.upscaledDimensions.height,
              m.left >= 0, m.right >= 0, m.top >= 0, m.bottom >= 0, m.left + m.right <= up.width, m.top + m.bottom <= up.height else { return false }
        return (up.x > 0 || m.left == 0) && (up.maxX < plan.upscaledDimensions.width || m.right == 0)
            && (up.y > 0 || m.top == 0) && (up.maxY < plan.upscaledDimensions.height || m.bottom == 0)
    }
}

public struct CutsceneManifestSegmentInput: Sendable, Codable, Equatable, Hashable {
    public var edgeID, startState, endState, fileName: String
    public var mode: CutsceneTransitionMode
    public var frameCount: Int
    public var metrics: CutsceneSegmentQualityMetrics
    public init(edgeID: String, from startState: String, to endState: String, mode: CutsceneTransitionMode, frameCount: Int, metrics: CutsceneSegmentQualityMetrics) {
        (self.edgeID, self.startState, self.endState, self.mode, self.fileName, self.frameCount, self.metrics) = (edgeID, startState, endState, mode, "\(edgeID).mp4", frameCount, metrics)
    }
}

public struct CutsceneManifestSegmentEntry: Sendable, Codable, Equatable, Hashable {
    public let edgeID, startState, endState, fileName, segmentSHA256: String
    public let mode: CutsceneTransitionMode
    public let startFrame, endFrame, frameCount, retryCount: Int
    public let startPTSSeconds, endPTSSeconds, oceanMAE, seamErrorL1: Double
    public let idrFrames: [Int]
    public let finalSeed: UInt64
    enum CodingKeys: String, CodingKey {
        case edgeID = "edge_id", startState = "start_state", endState = "end_state", mode, fileName = "file_name"
        case startFrame = "start_frame", endFrame = "end_frame", frameCount = "frame_count"
        case startPTSSeconds = "start_pts_seconds", endPTSSeconds = "end_pts_seconds", idrFrames = "idr_frames"
        case oceanMAE = "ocean_mae", seamErrorL1 = "seam_error_l1", retryCount = "retry_count", finalSeed = "final_seed", segmentSHA256 = "segment_sha256"
    }
    public init(input: CutsceneManifestSegmentInput, frameRange: Range<Int>, timebase: Int, idrFrames: [Int]) {
        (self.edgeID, self.startState, self.endState, self.mode, self.fileName) = (input.edgeID, input.startState, input.endState, input.mode, input.fileName)
        (self.startFrame, self.endFrame, self.frameCount, self.idrFrames) = (frameRange.lowerBound, frameRange.upperBound, frameRange.count, idrFrames)
        (self.startPTSSeconds, self.endPTSSeconds) = (Double(frameRange.lowerBound) / Double(timebase), Double(frameRange.upperBound) / Double(timebase))
        (self.oceanMAE, self.seamErrorL1, self.retryCount, self.finalSeed, self.segmentSHA256) = (
            input.metrics.nativeMotionMAE, input.metrics.seamErrorL1, input.metrics.retryCount, input.metrics.finalSeed, input.metrics.segmentSHA256
        )
    }
}

public struct CutsceneStateTransitionLink: Sendable, Codable, Equatable, Hashable {
    public let targetState, edgeID: String
    public let mode: CutsceneTransitionMode
    public let startFrame, endFrame: Int
    public let startPTSSeconds: Double
    enum CodingKeys: String, CodingKey {
        case targetState = "target_state", edgeID = "edge_id", mode, startFrame = "start_frame", endFrame = "end_frame", startPTSSeconds = "start_pts_seconds"
    }
    public init(entry: CutsceneManifestSegmentEntry) {
        (self.targetState, self.edgeID, self.mode, self.startFrame, self.endFrame, self.startPTSSeconds) = (entry.endState, entry.edgeID, entry.mode, entry.startFrame, entry.endFrame, entry.startPTSSeconds)
    }
}

public struct CutsceneSceneManifestBuildRequest: Sendable, Codable, Equatable, Hashable {
    public let sceneID: String
    public let states, requiredExtraSegmentIDs: [String]
    public let segments: [CutsceneManifestSegmentInput]
    public let timebase, gopSize: Int
    public init(sceneID: String, states: [String], segments: [CutsceneManifestSegmentInput], timebase: Int = 30, gopSize: Int = 15, requiredExtraSegmentIDs: [String] = []) {
        (self.sceneID, self.states, self.segments, self.timebase, self.gopSize, self.requiredExtraSegmentIDs) = (sceneID, states, segments, timebase, gopSize, requiredExtraSegmentIDs)
    }
}

public struct CutsceneSceneGraphManifest: Sendable, Codable, Equatable, Hashable {
    public static let currentVersion = 1
    public let manifestVersion, timebase, gopSize, totalFrames: Int
    public let sceneID, concatList: String
    public let totalDurationSeconds: Double
    public let states: [String]
    public let segments: [CutsceneManifestSegmentEntry]
    public let stateGraph: [String: [CutsceneStateTransitionLink]]
    enum CodingKeys: String, CodingKey {
        case manifestVersion = "manifest_version", sceneID = "scene_id", timebase, gopSize = "gop_size", totalFrames = "total_frames"
        case totalDurationSeconds = "total_duration_seconds", states, segments, stateGraph = "state_graph", concatList = "concat_list"
    }

    public func toSceneManifest() throws(BasaltError) -> SceneManifest {
        try CutsceneSceneManifestBuilder.validate(self)
        let provenances = segments.map { seg in
            let timing = CutsceneSegmentEdge.Timing(rawFrameCount: seg.frameCount, interpolationFactor: 1, timebase: timebase, endpointRule: .inclusiveStandalone)
            let edge = CutsceneSegmentEdge(id: seg.edgeID, startState: seg.startState, endState: seg.endState, mode: seg.mode, timing: timing, baseSeed: seg.finalSeed)
            let metrics = CutsceneSegmentQualityMetrics(nativeMotionMAE: seg.oceanMAE, seamErrorL1: seg.seamErrorL1, retryCount: seg.retryCount, finalSeed: seg.finalSeed, segmentSHA256: seg.segmentSHA256)
            return CutsceneSegmentProvenance(edge: edge, tickRange: seg.startFrame ..< seg.endFrame, idrFrames: seg.idrFrames, metrics: metrics)
        }
        let manifest = SceneManifest(sceneID: sceneID, timebase: timebase, totalFrames: totalFrames, edges: provenances)
        try CutsceneSceneManifestValidator.validate(manifest)
        return manifest
    }
}

public enum CutsceneSceneManifestBuilder: Sendable {
    public static func sha256Hex(of data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }

    public static func build(_ request: CutsceneSceneManifestBuildRequest) throws(BasaltError) -> CutsceneSceneGraphManifest {
        try validateHeader(sceneID: request.sceneID, timebase: request.timebase, gopSize: request.gopSize)
        _ = try validateStates(request.states)
        guard !request.segments.isEmpty else { throw .invalidRequestStructure(details: "cutscene manifest: segments must not be empty") }
        var (entries, concatLines, cursor) = ([CutsceneManifestSegmentEntry](), [String](), 0)
        var stateGraph: [String: [CutsceneStateTransitionLink]] = [:]
        for state in request.states { stateGraph[state] = [] }
        for input in request.segments {
            guard (1 ... CutsceneMasteringTilePlanner.maxFrameCount).contains(input.frameCount) else {
                throw .invalidRequestStructure(details: "cutscene manifest: invalid frameCount \(input.frameCount)")
            }
            let (endFrame, overflow) = cursor.addingReportingOverflow(input.frameCount)
            guard !overflow else { throw .invalidRequestStructure(details: "cutscene manifest: total frames overflow Int") }
            let entry = CutsceneManifestSegmentEntry(
                input: input, frameRange: cursor ..< endFrame, timebase: request.timebase,
                idrFrames: buildIDRFrames(start: cursor, count: input.frameCount, gopSize: request.gopSize)
            )
            entries.append(entry)
            stateGraph[entry.startState, default: []].append(CutsceneStateTransitionLink(entry: entry))
            concatLines.append("file '\(entry.fileName)'")
            cursor = endFrame
        }
        let manifest = CutsceneSceneGraphManifest(
            manifestVersion: CutsceneSceneGraphManifest.currentVersion, timebase: request.timebase, gopSize: request.gopSize,
            totalFrames: cursor, sceneID: request.sceneID, concatList: concatLines.joined(separator: "\n") + "\n",
            totalDurationSeconds: Double(cursor) / Double(request.timebase), states: request.states, segments: entries, stateGraph: stateGraph
        )
        try validate(manifest, requiredExtraSegmentIDs: request.requiredExtraSegmentIDs)
        return manifest
    }

    public static func validate(_ manifest: CutsceneSceneGraphManifest, requiredExtraSegmentIDs: [String] = []) throws(BasaltError) {
        guard manifest.manifestVersion == CutsceneSceneGraphManifest.currentVersion else {
            throw .invalidRequestStructure(details: "cutscene manifest: unsupported version \(manifest.manifestVersion)")
        }
        try validateHeader(sceneID: manifest.sceneID, timebase: manifest.timebase, gopSize: manifest.gopSize)
        let stateSet = try validateStates(manifest.states)
        guard !manifest.segments.isEmpty, manifest.totalFrames > 0, manifest.totalDurationSeconds.isFinite, manifest.totalDurationSeconds > 0.0 else {
            throw .invalidRequestStructure(details: "cutscene manifest: empty segments or invalid duration")
        }
        let (seenIDs, coveredPairs) = try validateContiguousSegments(manifest, stateSet: stateSet)
        try validateGraphCompleteness(states: manifest.states, coveredPairs: coveredPairs, seenIDs: seenIDs, requiredExtraSegmentIDs: requiredExtraSegmentIDs)
    }

    public static func encodeCanonicalJSON(_ manifest: CutsceneSceneGraphManifest) throws(BasaltError) -> Data {
        try validate(manifest)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        do { return try encoder.encode(manifest) }
        catch { throw .invalidRequestStructure(details: "cutscene manifest: JSON encoding failed: \(error.localizedDescription)") }
    }
}

private extension CutsceneSceneManifestBuilder {
    static func validateHeader(sceneID: String, timebase: Int, gopSize: Int) throws(BasaltError) {
        guard sceneID.trimmingCharacters(in: .whitespacesAndNewlines) == sceneID, HubPathContainment.isSafePathComponent(sceneID),
              !CutsceneSafeArtifactLayout.containsControlCharacters(sceneID), (1 ... CutsceneMasteringSpec.maxTargetFPS).contains(timebase), gopSize >= 1 else {
            throw .invalidRequestStructure(details: "cutscene manifest: invalid sceneID, timebase, or gopSize")
        }
    }
    static func validateStates(_ states: [String]) throws(BasaltError) -> Set<String> {
        guard !states.isEmpty else { throw .invalidRequestStructure(details: "cutscene manifest: states must not be empty") }
        var uniqueStates: Set<String> = []
        for state in states {
            let trimmed = state.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, trimmed == state, !CutsceneSafeArtifactLayout.containsControlCharacters(state), uniqueStates.insert(state).inserted else {
                throw .invalidRequestStructure(details: "cutscene manifest: invalid or duplicate state '\(state)'")
            }
        }
        return uniqueStates
    }
    static func buildIDRFrames(start: Int, count: Int, gopSize: Int) -> [Int] {
        var (idrs, offset) = ([Int](), 0)
        while offset < count {
            idrs.append(start + offset)
            let (next, overflow) = offset.addingReportingOverflow(gopSize)
            if overflow { break }
            offset = next
        }
        return idrs
    }
    static func validateContiguousSegments(_ manifest: CutsceneSceneGraphManifest, stateSet: Set<String>) throws(BasaltError) -> (Set<String>, Set<String>) {
        var (seenIDs, seenFiles, coveredPairs): (Set<String>, Set<String>, Set<String>) = ([], [], [])
        var expectedGraph: [String: [CutsceneStateTransitionLink]] = [:]
        for state in manifest.states { expectedGraph[state] = [] }
        var (expectedLines, expectedFrame) = ([String](), 0)
        for seg in manifest.segments {
            guard HubPathContainment.isSafePathComponent(seg.edgeID), !CutsceneSafeArtifactLayout.containsControlCharacters(seg.edgeID),
                  seenIDs.insert(seg.edgeID).inserted else {
                throw .invalidRequestStructure(details: "cutscene manifest: invalid or duplicate edge_id '\(seg.edgeID)'")
            }
            try CutsceneSafeArtifactLayout.validateSafeFileName(seg.fileName)
            let (expectedEnd, endOverflow) = seg.startFrame.addingReportingOverflow(seg.frameCount)
            let (startPTS, endPTS) = (Double(seg.startFrame) / Double(manifest.timebase), Double(seg.endFrame) / Double(manifest.timebase))
            guard !endOverflow, seg.fileName.hasSuffix(".mp4"), !seg.fileName.contains("'"), !seg.fileName.hasPrefix("-"),
                  seenFiles.insert(seg.fileName).inserted, stateSet.contains(seg.startState), stateSet.contains(seg.endState),
                  seg.startFrame == expectedFrame, (1 ... CutsceneMasteringTilePlanner.maxFrameCount).contains(seg.frameCount),
                  seg.endFrame == expectedEnd, seg.idrFrames == buildIDRFrames(start: seg.startFrame, count: seg.frameCount, gopSize: manifest.gopSize),
                  seg.startPTSSeconds.isFinite, seg.endPTSSeconds.isFinite,
                  abs(seg.startPTSSeconds - startPTS) <= 1e-9, abs(seg.endPTSSeconds - endPTS) <= 1e-9,
                  seg.oceanMAE.isFinite, seg.oceanMAE >= 0.0, seg.seamErrorL1.isFinite, seg.seamErrorL1 >= 0.0,
                  (0 ... CutsceneMotionGatePolicy.maxAllowedRetries).contains(seg.retryCount),
                  CutsceneSceneManifestValidator.isValidSHA256Hex(seg.segmentSHA256) else {
                throw .invalidRequestStructure(details: "cutscene manifest: segment '\(seg.edgeID)' failed integrity checks")
            }
            coveredPairs.insert("\(seg.startState)\u{0}\(seg.endState)")
            expectedGraph[seg.startState, default: []].append(CutsceneStateTransitionLink(entry: seg))
            expectedLines.append("file '\(seg.fileName)'")
            expectedFrame = seg.endFrame
        }
        guard expectedFrame == manifest.totalFrames, abs(manifest.totalDurationSeconds - Double(expectedFrame) / Double(manifest.timebase)) <= 1e-9,
              manifest.stateGraph == expectedGraph, manifest.concatList == expectedLines.joined(separator: "\n") + "\n" else {
            throw .invalidRequestStructure(details: "cutscene manifest: timeline totals, state_graph, or concat_list mismatch")
        }
        return (seenIDs, coveredPairs)
    }

    static func validateGraphCompleteness(states: [String], coveredPairs: Set<String>, seenIDs: Set<String>, requiredExtraSegmentIDs: [String]) throws(BasaltError) {
        for from in states {
            for to in states where !coveredPairs.contains("\(from)\u{0}\(to)") {
                let kind = from == to ? "state loop" : "directed transition"
                throw .invalidRequestStructure(details: "cutscene manifest: missing required \(kind) '\(from)' -> '\(to)'")
            }
        }
        for requiredID in requiredExtraSegmentIDs where !seenIDs.contains(requiredID) {
            throw .invalidRequestStructure(details: "cutscene manifest: missing required extra segment '\(requiredID)'")
        }
    }
}
