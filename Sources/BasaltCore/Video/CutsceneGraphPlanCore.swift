import Foundation

public enum CutsceneEndpointRule: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case halfOpenSharedEndpoint = "half_open_shared_endpoint"
    case inclusiveStandalone = "inclusive_standalone"
}

public enum CutsceneTransitionMode: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case flf2vLoop = "flf2v_loop"
    case flf2vTransition = "flf2v_transition"
    case i2vCrossfade = "i2v_crossfade"
}

public struct CutsceneNormalizedRect: Sendable, Codable, Equatable, Hashable {
    public static let fullFrame = CutsceneNormalizedRect(x: 0.0, y: 0.0, width: 1.0, height: 1.0)

    public var x: Double
    public var y: Double
    public var width: Double
    public var height: Double

    public init(x: Double = 0.0, y: Double = 0.0, width: Double = 1.0, height: Double = 1.0) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }

    public var hasFiniteCoordinates: Bool {
        x.isFinite && y.isFinite && width.isFinite && height.isFinite
    }

    public var isValid: Bool {
        guard hasFiniteCoordinates else { return false }
        let validOrigin = x >= 0.0 && x < 1.0 && y >= 0.0 && y < 1.0
        let validExtent = width > 0.0 && height > 0.0 && (x + width) <= 1.0 && (y + height) <= 1.0
        return validOrigin && validExtent
    }
}

public struct CutsceneMotionGatePolicy: Sendable, Codable, Equatable, Hashable {
    public static let maxAllowedRetries = 16

    public var minMAE: Double
    public var maxMAE: Double
    public var roi: CutsceneNormalizedRect
    public var maxRetries: Int
    public var seedStride: UInt64
    public var measureBeforeGrain: Bool

    public init(
        minMAE: Double = 0.008,
        maxMAE: Double = 0.18,
        roi: CutsceneNormalizedRect = .fullFrame,
        maxRetries: Int = 3,
        seedStride: UInt64 = 1_009,
        measureBeforeGrain: Bool = true
    ) {
        self.minMAE = minMAE
        self.maxMAE = maxMAE
        self.roi = roi
        self.maxRetries = maxRetries
        self.seedStride = seedStride
        self.measureBeforeGrain = measureBeforeGrain
    }

    public func deterministicSeeds(baseSeed: UInt64) throws(BasaltError) -> [UInt64] {
        guard (0 ... Self.maxAllowedRetries).contains(maxRetries) else {
            throw .invalidRequestStructure(
                details: "cutscene: motionGate.maxRetries must be in 0...\(Self.maxAllowedRetries), got \(maxRetries)"
            )
        }
        guard seedStride > 0 else {
            throw .invalidRequestStructure(details: "cutscene: motionGate.seedStride must be > 0")
        }
        var seeds: [UInt64] = []
        seeds.reserveCapacity(maxRetries + 1)
        for attempt in 0 ... maxRetries {
            let (offset, mulOverflow) = UInt64(attempt).multipliedReportingOverflow(by: seedStride)
            guard !mulOverflow else {
                throw .invalidRequestStructure(details: "cutscene: seed stride multiplication overflow at attempt \(attempt)")
            }
            let (seed, addOverflow) = baseSeed.addingReportingOverflow(offset)
            guard !addOverflow else {
                throw .invalidRequestStructure(details: "cutscene: deterministic seed overflow at attempt \(attempt)")
            }
            seeds.append(seed)
        }
        return seeds
    }
}

public struct CutsceneMasteringSpec: Sendable, Codable, Equatable, Hashable {
    public static let supportedUpscaleFactors: Set<Int> = [1, 2, 4]
    public static let supportedCodecs: Set<String> = ["h264_videotoolbox_high", "hevc_videotoolbox"]
    public static let allowedTileGridRange = 1 ... 8
    public static let maxTargetFPS = 240
    public static let defaultOutputDimensions = VideoDimensions(width: 2_560, height: 1_440)

    public struct TileGrid: Sendable, Codable, Equatable, Hashable {
        public var rows: Int
        public var cols: Int
        public var overlapPixels: Int

        public init(rows: Int = 2, cols: Int = 2, overlapPixels: Int = 64) {
            self.rows = rows
            self.cols = cols
            self.overlapPixels = overlapPixels
        }
    }

    public struct EncodingConfig: Sendable, Codable, Equatable, Hashable {
        public var targetFPS: Int
        public var bFrames: Int
        public var gopSize: Int
        public var codec: String

        public init(
            targetFPS: Int = 30,
            bFrames: Int = 0,
            gopSize: Int = 15,
            codec: String = "h264_videotoolbox_high"
        ) {
            self.targetFPS = targetFPS
            self.bFrames = bFrames
            self.gopSize = gopSize
            self.codec = codec
        }
    }

    public struct PostProcessConfig: Sendable, Codable, Equatable, Hashable {
        public var temporalDenoiseStrength: Double
        public var filmGrainStrength: Double

        public init(temporalDenoiseStrength: Double = 0.0, filmGrainStrength: Double = 0.0) {
            self.temporalDenoiseStrength = temporalDenoiseStrength
            self.filmGrainStrength = filmGrainStrength
        }
    }

    public var upscaleFactor: Int
    public var tileGridRows: Int
    public var tileGridCols: Int
    public var overlapPixels: Int
    public var outputWidth: Int
    public var outputHeight: Int
    public var targetFPS: Int
    public var bFrames: Int
    public var gopSize: Int
    public var codec: String
    public var temporalDenoiseStrength: Double
    public var filmGrainStrength: Double

    public init(
        upscaleFactor: Int = 2,
        outputDimensions: VideoDimensions = Self.defaultOutputDimensions,
        tileGrid: TileGrid = TileGrid(),
        encoding: EncodingConfig = EncodingConfig(),
        postProcess: PostProcessConfig = PostProcessConfig()
    ) {
        self.upscaleFactor = upscaleFactor
        self.tileGridRows = tileGrid.rows
        self.tileGridCols = tileGrid.cols
        self.overlapPixels = tileGrid.overlapPixels
        self.outputWidth = outputDimensions.width
        self.outputHeight = outputDimensions.height
        self.targetFPS = encoding.targetFPS
        self.bFrames = encoding.bFrames
        self.gopSize = encoding.gopSize
        self.codec = encoding.codec
        self.temporalDenoiseStrength = postProcess.temporalDenoiseStrength
        self.filmGrainStrength = postProcess.filmGrainStrength
    }

    public func checkedTileDimensions() throws(BasaltError) -> VideoDimensions {
        guard Self.allowedTileGridRange.contains(tileGridRows),
              Self.allowedTileGridRange.contains(tileGridCols) else {
            throw .invalidRequestStructure(
                details: "cutscene: tile grid \(tileGridRows)x\(tileGridCols) must lie within 1...8"
            )
        }
        guard outputWidth > 0, outputHeight > 0 else {
            throw .invalidRequestStructure(details: "cutscene: mastering output dimensions must be positive")
        }
        guard overlapPixels >= 0 else {
            throw .invalidRequestStructure(details: "cutscene: mastering.overlapPixels must be >= 0")
        }
        let (doubleOverlap, overlapOverflow) = overlapPixels.multipliedReportingOverflow(by: 2)
        guard !overlapOverflow else {
            throw .invalidRequestStructure(details: "cutscene: mastering.overlapPixels overflows tile padding")
        }
        let baseTileWidth = (outputWidth - 1) / tileGridCols + 1
        let baseTileHeight = (outputHeight - 1) / tileGridRows + 1
        let (paddedWidth, wOverflow) = baseTileWidth.addingReportingOverflow(doubleOverlap)
        let (paddedHeight, hOverflow) = baseTileHeight.addingReportingOverflow(doubleOverlap)
        guard !wOverflow, !hOverflow else {
            throw .invalidRequestStructure(details: "cutscene: padded tile dimensions overflow Int")
        }
        let (tilePixels, pxOverflow) = paddedWidth.multipliedReportingOverflow(by: paddedHeight)
        let (_, bytesOverflow) = tilePixels.multipliedReportingOverflow(by: 16)
        guard !pxOverflow, !bytesOverflow else {
            throw .invalidRequestStructure(details: "cutscene: tile pixel buffer byte count overflows Int")
        }
        return VideoDimensions(width: paddedWidth, height: paddedHeight)
    }
}

public struct CutsceneSegmentEdge: Sendable, Codable, Equatable, Hashable {
    static let supportedFrameCounts = 2 ... VideoGenerationRequest.maxFrames

    public struct Timing: Sendable, Codable, Equatable, Hashable {
        public var rawFrameCount: Int
        public var interpolationFactor: Int
        public var timebase: Int
        public var endpointRule: CutsceneEndpointRule

        public init(
            rawFrameCount: Int = 81,
            interpolationFactor: Int = 2,
            timebase: Int = 30,
            endpointRule: CutsceneEndpointRule = .halfOpenSharedEndpoint
        ) {
            self.rawFrameCount = rawFrameCount
            self.interpolationFactor = interpolationFactor
            self.timebase = timebase
            self.endpointRule = endpointRule
        }
    }

    public var id: String
    public var startState: String
    public var endState: String
    public var mode: CutsceneTransitionMode
    public var rawFrameCount: Int
    public var interpolationFactor: Int
    public var timebase: Int
    public var endpointRule: CutsceneEndpointRule
    public var baseSeed: UInt64

    public init(
        id: String,
        startState: String,
        endState: String,
        mode: CutsceneTransitionMode = .flf2vTransition,
        timing: Timing = Timing(),
        baseSeed: UInt64 = 42
    ) {
        self.id = id
        self.startState = startState
        self.endState = endState
        self.mode = mode
        self.rawFrameCount = timing.rawFrameCount
        self.interpolationFactor = timing.interpolationFactor
        self.timebase = timing.timebase
        self.endpointRule = timing.endpointRule
        self.baseSeed = baseSeed
    }

    public var interpolatedSampleCount: Int {
        guard rawFrameCount >= 2, interpolationFactor >= 1 else { return max(0, rawFrameCount) }
        let (intervals, mulOverflow) = (rawFrameCount - 1).multipliedReportingOverflow(by: interpolationFactor)
        if mulOverflow { return Int.max }
        let (samples, addOverflow) = intervals.addingReportingOverflow(1)
        return addOverflow ? Int.max : samples
    }

    public var emittedFrameCount: Int {
        let samples = interpolatedSampleCount
        return endpointRule == .halfOpenSharedEndpoint ? max(0, samples - 1) : samples
    }

    public func tickRange(startingAt startTick: Int) -> Range<Int> {
        let (endTick, overflow) = startTick.addingReportingOverflow(emittedFrameCount)
        return startTick ..< (overflow ? Int.max : endTick)
    }

    public func alignedKeyframes(gopSize: Int, startingAt startTick: Int = 0) -> [Int] {
        guard gopSize > 0, startTick >= 0,
              Self.supportedFrameCounts.contains(rawFrameCount),
              CutsceneGraphValidator.supportedInterpolationFactors.contains(interpolationFactor) else { return [] }
        let count = emittedFrameCount
        let (_, endOverflow) = startTick.addingReportingOverflow(count)
        guard !endOverflow else { return [startTick] }
        var ticks: [Int] = []
        ticks.reserveCapacity((count - 1) / gopSize + 1)
        var offset = 0
        while offset < count {
            ticks.append(startTick + offset)
            let (nextOffset, overflow) = offset.addingReportingOverflow(gopSize)
            if overflow { break }
            offset = nextOffset
        }
        return ticks
    }
}

public struct CutsceneMemoryProfile: Sendable, Codable, Equatable, Hashable {
    public static let safeUMAFraction = 0.85

    public static let default64GB = CutsceneMemoryProfile(
        id: "mac_64gb_phased",
        hostUMAGiB: 64,
        strictPhasedTeardown: true,
        stagePeakGiB: [
            "text_encoder": 18.0,
            "video_dit": 42.0,
            "rife_interp": 4.0,
            "tiled_upscaler": 6.0,
        ],
        transitionHeadroomGiB: 2.0
    )

    public var id: String
    public var hostUMAGiB: Int
    public var strictPhasedTeardown: Bool
    public var stagePeakGiB: [String: Double]
    public var transitionHeadroomGiB: Double

    enum CodingKeys: String, CodingKey {
        case id
        case hostUMAGiB
        case strictPhasedTeardown
        case stagePeakGiB
        case transitionHeadroomGiB
    }

    public init(
        id: String,
        hostUMAGiB: Int,
        strictPhasedTeardown: Bool = true,
        stagePeakGiB: [String: Double],
        transitionHeadroomGiB: Double = 0.0
    ) {
        self.id = id
        self.hostUMAGiB = hostUMAGiB
        self.strictPhasedTeardown = strictPhasedTeardown
        self.stagePeakGiB = stagePeakGiB
        self.transitionHeadroomGiB = transitionHeadroomGiB
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try container.decode(String.self, forKey: .id)
        self.hostUMAGiB = try container.decode(Int.self, forKey: .hostUMAGiB)
        self.strictPhasedTeardown = try container.decode(Bool.self, forKey: .strictPhasedTeardown)
        self.stagePeakGiB = try container.decode([String: Double].self, forKey: .stagePeakGiB)
        self.transitionHeadroomGiB = try container.decodeIfPresent(Double.self, forKey: .transitionHeadroomGiB) ?? 0.0
    }

    public var maxSafeWorkingSetGiB: Double {
        Double(hostUMAGiB) * Self.safeUMAFraction
    }

    public var peakStageGiB: Double {
        stagePeakGiB.values.max() ?? 0.0
    }

    public var effectivePeakGiB: Double {
        let stageBudget = strictPhasedTeardown
            ? peakStageGiB
            : stagePeakGiB.values.reduce(0.0, +)
        return stageBudget + transitionHeadroomGiB
    }
}

public struct CutsceneCanvasSpec: Sendable, Codable, Equatable, Hashable {
    public var width: Int
    public var height: Int
    public var spatialDivisor: Int
    public var temporalDivisor: Int

    public init(
        width: Int = 1_280,
        height: Int = 720,
        spatialDivisor: Int = 16,
        temporalDivisor: Int = 4
    ) {
        self.width = width
        self.height = height
        self.spatialDivisor = spatialDivisor
        self.temporalDivisor = temporalDivisor
    }
}

public struct CutscenePipelinePolicy: Sendable, Codable, Equatable, Hashable {
    public var motionGate: CutsceneMotionGatePolicy
    public var mastering: CutsceneMasteringSpec
    public var memoryProfile: CutsceneMemoryProfile

    public init(
        motionGate: CutsceneMotionGatePolicy = CutsceneMotionGatePolicy(),
        mastering: CutsceneMasteringSpec = CutsceneMasteringSpec(),
        memoryProfile: CutsceneMemoryProfile = .default64GB
    ) {
        self.motionGate = motionGate
        self.mastering = mastering
        self.memoryProfile = memoryProfile
    }
}

public struct CutsceneGraphSpec: Sendable, Codable, Equatable, Hashable {
    public var sceneID: String
    public var outputDirectory: String
    public var width: Int
    public var height: Int
    public var spatialDivisor: Int
    public var temporalDivisor: Int
    public var states: [String]
    public var edges: [CutsceneSegmentEdge]
    public var motionGate: CutsceneMotionGatePolicy
    public var mastering: CutsceneMasteringSpec
    public var memoryProfile: CutsceneMemoryProfile

    public init(
        sceneID: String,
        outputDirectory: String,
        canvas: CutsceneCanvasSpec = CutsceneCanvasSpec(),
        states: [String],
        edges: [CutsceneSegmentEdge],
        policy: CutscenePipelinePolicy = CutscenePipelinePolicy()
    ) {
        self.sceneID = sceneID
        self.outputDirectory = outputDirectory
        self.width = canvas.width
        self.height = canvas.height
        self.spatialDivisor = canvas.spatialDivisor
        self.temporalDivisor = canvas.temporalDivisor
        self.states = states
        self.edges = edges
        self.motionGate = policy.motionGate
        self.mastering = policy.mastering
        self.memoryProfile = policy.memoryProfile
    }
}

public struct CutsceneSegmentQualityMetrics: Sendable, Codable, Equatable, Hashable {
    public var nativeMotionMAE: Double
    public var seamErrorL1: Double
    public var retryCount: Int
    public var finalSeed: UInt64
    public var segmentSHA256: String

    public init(
        nativeMotionMAE: Double,
        seamErrorL1: Double,
        retryCount: Int,
        finalSeed: UInt64,
        segmentSHA256: String
    ) {
        self.nativeMotionMAE = nativeMotionMAE
        self.seamErrorL1 = seamErrorL1
        self.retryCount = retryCount
        self.finalSeed = finalSeed
        self.segmentSHA256 = segmentSHA256
    }
}

public struct CutsceneSegmentProvenance: Sendable, Codable, Equatable, Hashable {
    public var edgeID: String
    public var startState: String
    public var endState: String
    public var mode: CutsceneTransitionMode
    public var startTick: Int
    public var endTick: Int
    public var idrFrames: [Int]
    public var nativeMotionMAE: Double
    public var seamErrorL1: Double
    public var retryCount: Int
    public var finalSeed: UInt64
    public var segmentSHA256: String

    enum CodingKeys: String, CodingKey {
        case edgeID = "edge_id"
        case startState = "start_state"
        case endState = "end_state"
        case mode
        case startTick = "start_tick"
        case endTick = "end_tick"
        case idrFrames = "idr_frames"
        case nativeMotionMAE = "native_motion_mae"
        case seamErrorL1 = "seam_error_l1"
        case retryCount = "retry_count"
        case finalSeed = "final_seed"
        case segmentSHA256 = "segment_sha256"
    }

    public init(
        edge: CutsceneSegmentEdge,
        tickRange: Range<Int>,
        idrFrames: [Int],
        metrics: CutsceneSegmentQualityMetrics
    ) {
        self.edgeID = edge.id
        self.startState = edge.startState
        self.endState = edge.endState
        self.mode = edge.mode
        self.startTick = tickRange.lowerBound
        self.endTick = tickRange.upperBound
        self.idrFrames = idrFrames
        self.nativeMotionMAE = metrics.nativeMotionMAE
        self.seamErrorL1 = metrics.seamErrorL1
        self.retryCount = metrics.retryCount
        self.finalSeed = metrics.finalSeed
        self.segmentSHA256 = metrics.segmentSHA256
    }

    public var frameCount: Int {
        CutsceneGraphValidator.tickRange(from: startTick, to: endTick).count
    }
}

public struct SceneManifest: Sendable, Codable, Equatable, Hashable {
    public static let currentVersion = 1

    public var sceneID: String
    public var timebase: Int
    public var totalFrames: Int
    public var edges: [CutsceneSegmentProvenance]
    public var manifestVersion: Int

    enum CodingKeys: String, CodingKey {
        case sceneID = "scene_id"
        case timebase
        case totalFrames = "total_frames"
        case edges
        case manifestVersion = "manifest_version"
    }

    public init(
        sceneID: String,
        timebase: Int,
        totalFrames: Int,
        edges: [CutsceneSegmentProvenance],
        manifestVersion: Int = Self.currentVersion
    ) {
        self.sceneID = sceneID
        self.timebase = timebase
        self.totalFrames = totalFrames
        self.edges = edges
        self.manifestVersion = manifestVersion
    }
}
