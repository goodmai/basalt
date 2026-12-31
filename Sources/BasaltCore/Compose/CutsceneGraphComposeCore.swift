import CryptoKit
import Foundation

public enum CutsceneWeatherState: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case sunny, golden, night, storm

    public var isChaotic: Bool { self == .storm }
    public var keyframeFileName: String { "\(rawValue)_keyframe.png" }
}

public struct CutsceneFrameShape: Sendable, Codable, Equatable, Hashable {
    public let frames, height, width, channels: Int

    public init(frames: Int, height: Int, width: Int, channels: Int = 3) {
        (self.frames, self.height, self.width, self.channels) = (frames, height, width, channels)
    }

    public func validatedTotalElements() throws(BasaltError) -> Int {
        guard (2 ... CutsceneMotionLivenessGate.maxFrames).contains(frames),
              height >= 1, width >= 1, (1 ... 4).contains(channels) else {
            throw .invalidRequestStructure(details: "cutscene ocean_MAE: invalid frame volume \(frames)x\(height)x\(width)x\(channels)")
        }
        let (framePixels, o1) = width.multipliedReportingOverflow(by: height)
        let (totalPixels, o2) = framePixels.multipliedReportingOverflow(by: frames)
        let (totalElements, o3) = totalPixels.multipliedReportingOverflow(by: channels)
        guard !o1, !o2, !o3,
              framePixels <= CutsceneMotionLivenessGate.maxFramePixels,
              totalPixels <= CutsceneMotionLivenessGate.maxTotalSamples else {
            throw .invalidRequestStructure(details: "cutscene ocean_MAE: frame volume exceeds pre-allocation bounds")
        }
        return totalElements
    }
}

public struct CutsceneSegmentSpec: Sendable, Codable, Equatable, Hashable, Identifiable {
    public static let stormCrossfadeSegmentID = "storm_i2v_xfade"

    public struct Format: Sendable, Codable, Equatable, Hashable {
        public static let standard720p81 = Format()
        public var width, height, frames, interpolationFactor, fps: Int

        public init(width: Int = 1_280, height: Int = 720, frames: Int = 81, interpolationFactor: Int = 2, fps: Int = 30) {
            (self.width, self.height, self.frames, self.interpolationFactor, self.fps) = (width, height, frames, interpolationFactor, fps)
        }
    }

    public let id: String
    public let from, to: CutsceneWeatherState
    public let mode: CutsceneTransitionMode
    public let format: Format
    public let baseSeed: UInt64

    public var width: Int { format.width }
    public var height: Int { format.height }
    public var frames: Int { format.frames }
    public var interpolationFactor: Int { format.interpolationFactor }
    public var fps: Int { format.fps }
    public var isSelfLoop: Bool { from == to }
    public var isStormCrossfadeVariant: Bool { from == .storm && to == .storm && mode == .i2vCrossfade }

    public var emittedFrameCount: Int {
        guard frames >= 2, interpolationFactor >= 1 else { return 0 }
        let (count, overflow) = (frames - 1).multipliedReportingOverflow(by: interpolationFactor)
        return overflow ? Int.max : count
    }

    public var durationSeconds: Double { fps > 0 ? Double(emittedFrameCount) / Double(fps) : 0.0 }

    public init(id: String, from: CutsceneWeatherState, to: CutsceneWeatherState, mode: CutsceneTransitionMode, format: Format = .standard720p81, baseSeed: UInt64 = 1_000) {
        (self.id, self.from, self.to, self.mode, self.format, self.baseSeed) = (id, from, to, mode, format, baseSeed)
    }

    public func toSegmentEdge() -> CutsceneSegmentEdge {
        let timing = CutsceneSegmentEdge.Timing(rawFrameCount: frames, interpolationFactor: interpolationFactor, timebase: fps, endpointRule: .halfOpenSharedEndpoint)
        return CutsceneSegmentEdge(id: id, startState: from.rawValue, endState: to.rawValue, mode: mode, timing: timing, baseSeed: baseSeed)
    }

    public static func canonical17Segments(format: Format = .standard720p81, baseSeed: UInt64 = 1_000, seedStep: UInt64 = 10_000) -> [CutsceneSegmentSpec] {
        var result: [CutsceneSegmentSpec] = []
        result.reserveCapacity(17)
        var nextSeed = baseSeed
        for state in CutsceneWeatherState.allCases {
            result.append(CutsceneSegmentSpec(id: "\(state.rawValue)_loop", from: state, to: state, mode: .flf2vLoop, format: format, baseSeed: nextSeed))
            nextSeed = nextSeed &+ seedStep
        }
        for source in CutsceneWeatherState.allCases {
            for target in CutsceneWeatherState.allCases where source != target {
                result.append(CutsceneSegmentSpec(id: "\(source.rawValue)_to_\(target.rawValue)", from: source, to: target, mode: .flf2vTransition, format: format, baseSeed: nextSeed))
                nextSeed = nextSeed &+ seedStep
            }
        }
        result.append(CutsceneSegmentSpec(id: stormCrossfadeSegmentID, from: .storm, to: .storm, mode: .i2vCrossfade, format: format, baseSeed: nextSeed))
        return result
    }
}

public struct OceanMAEGateConfig: Sendable, Codable, Equatable, Hashable {
    public static let defaultWaterROI = CutsceneNormalizedRect(x: 0.0, y: 0.5, width: 1.0, height: 0.5)
    public var minMAE, maxMAE: Double
    public var waterROI: CutsceneNormalizedRect
    public var maxRetries: Int
    public var seedIncrement: UInt64
    public var measureBeforeGrain: Bool

    enum CodingKeys: String, CodingKey {
        case minMAE = "min_mae", maxMAE = "max_mae", waterROI = "water_roi"
        case maxRetries = "max_retries", seedIncrement = "seed_increment", measureBeforeGrain = "measure_before_grain"
    }

    public init(minMAE: Double = 0.012, maxMAE: Double = 0.18, waterROI: CutsceneNormalizedRect = Self.defaultWaterROI, maxRetries: Int = 3, seedIncrement: UInt64 = 1_009, measureBeforeGrain: Bool = true) {
        (self.minMAE, self.maxMAE, self.waterROI, self.maxRetries, self.seedIncrement, self.measureBeforeGrain) = (minMAE, maxMAE, waterROI, maxRetries, seedIncrement, measureBeforeGrain)
    }

    public func validated() throws(BasaltError) -> OceanMAEGateConfig {
        guard minMAE.isFinite, maxMAE.isFinite, minMAE >= 0.0, minMAE < maxMAE,
              waterROI.isValid, (0 ... CutsceneMotionGatePolicy.maxAllowedRetries).contains(maxRetries),
              seedIncrement > 0, measureBeforeGrain else {
            throw .invalidRequestStructure(details: "cutscene ocean_MAE: invalid threshold band, waterROI, retry budget, or grain ordering")
        }
        return self
    }

    public func toMotionGatePolicy() -> CutsceneMotionGatePolicy {
        CutsceneMotionGatePolicy(minMAE: minMAE, maxMAE: maxMAE, roi: waterROI, maxRetries: maxRetries, seedStride: seedIncrement, measureBeforeGrain: measureBeforeGrain)
    }
}

public enum OceanMAEGateDecision: Sendable, Codable, Equatable, Hashable {
    case accept(mae: Double, attempt: Int, seed: UInt64)
    case retry(mae: Double, classification: CutsceneMotionLivenessClass, nextAttempt: Int, nextSeed: UInt64)
    case rejectExhausted(mae: Double, classification: CutsceneMotionLivenessClass, attemptsUsed: Int, lastSeed: UInt64)
}

public struct OceanMAEGateEvaluator: Sendable, Equatable {
    public let config: OceanMAEGateConfig

    public init(config: OceanMAEGateConfig) throws(BasaltError) {
        self.config = try config.validated()
    }

    public static func pixelROI(width: Int, height: Int, roi: CutsceneNormalizedRect) throws(BasaltError) -> (y: Range<Int>, x: Range<Int>) {
        guard roi.isValid, width >= 1, height >= 1, width <= Int(Int32.max), height <= Int(Int32.max) else {
            throw .invalidRequestStructure(details: "cutscene ocean_MAE: invalid water ROI or frame dimensions")
        }
        let y0 = Swift.min(Swift.max(0, Int((roi.y * Double(height)).rounded())), height - 1)
        let x0 = Swift.min(Swift.max(0, Int((roi.x * Double(width)).rounded())), width - 1)
        let y1 = Swift.min(height, Swift.max(y0 + 1, Int(((roi.y + roi.height) * Double(height)).rounded())))
        let x1 = Swift.min(width, Swift.max(x0 + 1, Int(((roi.x + roi.width) * Double(width)).rounded())))
        return (y: y0 ..< y1, x: x0 ..< x1)
    }

    public static func computeWaterROIMAE(frames: [Float], shape: CutsceneFrameShape, roi: CutsceneNormalizedRect) throws(BasaltError) -> Double {
        let expected = try shape.validatedTotalElements()
        guard frames.count == expected else {
            throw .invalidRequestStructure(details: "cutscene ocean_MAE: expected \(expected) samples, got \(frames.count)")
        }
        for sample in frames where !sample.isFinite {
            throw .invalidRequestStructure(details: "cutscene ocean_MAE: frame buffer contains non-finite value")
        }
        let bounds = try pixelROI(width: shape.width, height: shape.height, roi: roi)
        let frameStride = shape.height * shape.width * shape.channels
        var absDiffSum = 0.0
        var count = 0
        for t in 1 ..< shape.frames {
            let (currBase, prevBase) = (t * frameStride, (t - 1) * frameStride)
            for y in bounds.y {
                let rowOffset = y * shape.width
                for x in bounds.x {
                    let px = (rowOffset + x) * shape.channels
                    for ch in 0 ..< shape.channels {
                        absDiffSum += abs(Double(frames[currBase + px + ch]) - Double(frames[prevBase + px + ch]))
                        count += 1
                    }
                }
            }
        }
        let mae = absDiffSum / Double(count)
        guard count > 0, mae.isFinite, mae >= 0.0 else {
            throw .invalidRequestStructure(details: "cutscene ocean_MAE: computed invalid MAE")
        }
        return mae
    }

    public func seedForAttempt(_ attempt: Int, baseSeed: UInt64) throws(BasaltError) -> UInt64 {
        guard (0 ... config.maxRetries).contains(attempt) else {
            throw .invalidRequestStructure(details: "cutscene ocean_MAE: attempt \(attempt) outside 0...\(config.maxRetries)")
        }
        let (offset, o1) = UInt64(attempt).multipliedReportingOverflow(by: config.seedIncrement)
        let (seed, o2) = baseSeed.addingReportingOverflow(offset)
        guard !o1, !o2 else { throw .invalidRequestStructure(details: "cutscene ocean_MAE: deterministic seed overflow") }
        return seed
    }

    public func classify(mae: Double) throws(BasaltError) -> CutsceneMotionLivenessClass {
        guard mae.isFinite, mae >= 0.0 else { throw .invalidRequestStructure(details: "cutscene ocean_MAE: MAE must be finite and >= 0") }
        return mae < config.minMAE ? .tooStatic : (mae > config.maxMAE ? .tooChaotic : .healthy)
    }

    public func evaluate(mae: Double, baseSeed: UInt64, attempt: Int) throws(BasaltError) -> OceanMAEGateDecision {
        let seed = try seedForAttempt(attempt, baseSeed: baseSeed)
        let kind = try classify(mae: mae)
        if kind == .healthy { return .accept(mae: mae, attempt: attempt, seed: seed) }
        if attempt < config.maxRetries {
            let nextSeed = try seedForAttempt(attempt + 1, baseSeed: baseSeed)
            return .retry(mae: mae, classification: kind, nextAttempt: attempt + 1, nextSeed: nextSeed)
        }
        return .rejectExhausted(mae: mae, classification: kind, attemptsUsed: attempt + 1, lastSeed: seed)
    }

    public func evaluate(frames: [Float], shape: CutsceneFrameShape, baseSeed: UInt64, attempt: Int) throws(BasaltError) -> OceanMAEGateDecision {
        let mae = try Self.computeWaterROIMAE(frames: frames, shape: shape, roi: config.waterROI)
        return try evaluate(mae: mae, baseSeed: baseSeed, attempt: attempt)
    }
}

public struct CutsceneCodecProfileMetadata: Sendable, Codable, Equatable, Hashable {
    public static let defaultOutputDimensions = VideoDimensions(width: 1_920, height: 1_080)
    public let codec, profile: String
    public let dimensions: VideoDimensions
    public let fps, bFrames, gopSize: Int
    public var width: Int { dimensions.width }
    public var height: Int { dimensions.height }

    enum CodingKeys: String, CodingKey {
        case codec, profile, dimensions, fps, bFrames = "b_frames", gopSize = "gop_size"
    }

    public init(codec: String = "h264_videotoolbox_high", profile: String = "high", dimensions: VideoDimensions = Self.defaultOutputDimensions, fps: Int = 30, bFrames: Int = 0, gopSize: Int = 15) {
        (self.codec, self.profile, self.dimensions, self.fps, self.bFrames, self.gopSize) = (codec, profile, dimensions, fps, bFrames, gopSize)
    }

    public func validated() throws(BasaltError) {
        guard CutsceneMasteringSpec.supportedCodecs.contains(codec),
              !profile.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              dimensions.width >= 2, dimensions.height >= 2,
              dimensions.width.isMultiple(of: 2), dimensions.height.isMultiple(of: 2),
              (1 ... CutsceneMasteringSpec.maxTargetFPS).contains(fps), bFrames == 0, gopSize >= 1 else {
            throw .invalidRequestStructure(details: "cutscene codec: invalid codec '\(codec)', even output dimensions, fps, bFrames, or gopSize")
        }
    }
}

public struct CutsceneSceneGraphDocument: Sendable, Codable, Equatable, Hashable {
    public static let currentSchemaVersion = 1
    public let schemaVersion: Int
    public let hardwareProfileID, manifestSHA256: String
    public let nodes: [CutsceneWeatherState]
    public let codecProfile: CutsceneCodecProfileMetadata
    public let manifest: CutsceneSceneGraphManifest

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version", hardwareProfileID = "hardware_profile_id", nodes
        case codecProfile = "codec_profile", manifest, manifestSHA256 = "manifest_sha256"
    }

    public init(schemaVersion: Int = Self.currentSchemaVersion, hardwareProfileID: String, nodes: [CutsceneWeatherState], codecProfile: CutsceneCodecProfileMetadata, manifest: CutsceneSceneGraphManifest, manifestSHA256: String) {
        (self.schemaVersion, self.hardwareProfileID, self.nodes, self.codecProfile, self.manifest, self.manifestSHA256) = (schemaVersion, hardwareProfileID, nodes, codecProfile, manifest, manifestSHA256)
    }

    public static func build(hardwareProfileID: String, codecProfile: CutsceneCodecProfileMetadata, manifest: CutsceneSceneGraphManifest, requiredExtraSegmentIDs: [String] = []) throws(BasaltError) -> CutsceneSceneGraphDocument {
        try codecProfile.validated()
        try CutsceneSceneManifestBuilder.validate(manifest, requiredExtraSegmentIDs: requiredExtraSegmentIDs)
        var parsedNodes: [CutsceneWeatherState] = []
        parsedNodes.reserveCapacity(manifest.states.count)
        for label in manifest.states {
            guard let state = CutsceneWeatherState(rawValue: label) else {
                throw .invalidRequestStructure(details: "cutscene scene.json: unknown weather state '\(label)'")
            }
            parsedNodes.append(state)
        }
        let encodedManifest = try CutsceneSceneManifestBuilder.encodeCanonicalJSON(manifest)
        let digest = CutsceneSceneManifestBuilder.sha256Hex(of: encodedManifest)
        let doc = CutsceneSceneGraphDocument(hardwareProfileID: hardwareProfileID, nodes: parsedNodes, codecProfile: codecProfile, manifest: manifest, manifestSHA256: digest)
        return try doc.validated(requiredExtraSegmentIDs: requiredExtraSegmentIDs)
    }

    public func validated(requiredExtraSegmentIDs: [String] = []) throws(BasaltError) -> CutsceneSceneGraphDocument {
        guard schemaVersion == Self.currentSchemaVersion, !hardwareProfileID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "cutscene scene.json: invalid schema_version or hardware_profile_id")
        }
        try codecProfile.validated()
        try CutsceneSceneManifestBuilder.validate(manifest, requiredExtraSegmentIDs: requiredExtraSegmentIDs)
        guard nodes.map(\.rawValue) == manifest.states else {
            throw .invalidRequestStructure(details: "cutscene scene.json: nodes mismatch manifest.states")
        }
        let encodedManifest = try CutsceneSceneManifestBuilder.encodeCanonicalJSON(manifest)
        let expected = CutsceneSceneManifestBuilder.sha256Hex(of: encodedManifest)
        guard CutsceneSceneManifestValidator.isValidSHA256Hex(manifestSHA256), manifestSHA256 == expected else {
            throw .invalidRequestStructure(details: "cutscene scene.json: manifest_sha256 verification failed")
        }
        return self
    }

    public func encodeCanonicalJSON(requiredExtraSegmentIDs: [String] = []) throws(BasaltError) -> Data {
        _ = try validated(requiredExtraSegmentIDs: requiredExtraSegmentIDs)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        do { return try encoder.encode(self) }
        catch { throw .invalidRequestStructure(details: "cutscene scene.json: encode failed: \(error.localizedDescription)") }
    }

    public static func decodeAndValidate(from data: Data, requiredExtraSegmentIDs: [String] = []) throws(BasaltError) -> CutsceneSceneGraphDocument {
        let decoded: CutsceneSceneGraphDocument
        do { decoded = try JSONDecoder().decode(CutsceneSceneGraphDocument.self, from: data) }
        catch { throw .invalidRequestStructure(details: "cutscene scene.json: decode failed: \(error.localizedDescription)") }
        return try decoded.validated(requiredExtraSegmentIDs: requiredExtraSegmentIDs)
    }
}

extension CutsceneSceneGraphManifest {
    public var segmentDurationsSeconds: [String: Double] {
        var out: [String: Double] = [:]
        out.reserveCapacity(segments.count)
        for seg in segments { out[seg.edgeID] = seg.endPTSSeconds - seg.startPTSSeconds }
        return out
    }

    public var verificationDigests: [String: String] {
        var out: [String: String] = [:]
        out.reserveCapacity(segments.count)
        for seg in segments { out[seg.edgeID] = seg.segmentSHA256 }
        return out
    }

    public var hasCompleteFourWeatherGraph: Bool {
        let expected = Set(CutsceneWeatherState.allCases.map(\.rawValue))
        guard states.count == expected.count, Set(states) == expected else { return false }
        let required = CutsceneSegmentSpec.canonical17Segments()
        guard segments.count >= required.count else { return false }
        return required.allSatisfy { edge in
            segments.contains {
                $0.startState == edge.from.rawValue && $0.endState == edge.to.rawValue && $0.mode == edge.mode
            }
        }
    }
}

public struct CutscenePipelineConfig: Sendable, Codable, Equatable, Hashable {
    public struct Stages: Sendable, Codable, Equatable, Hashable {
        public static let defaultStages = Stages()
        public var stage1: Stage1BasePhoto
        public var stage2: Stage2LogoOverlay
        public var stage3: Stage3WeatherKeyframes
        public var stage4: Stage4VideoSegments
        public var stage5: Stage5Mastering

        public init(stage1: Stage1BasePhoto = Stage1BasePhoto(), stage2: Stage2LogoOverlay = Stage2LogoOverlay(), stage3: Stage3WeatherKeyframes = Stage3WeatherKeyframes(), stage4: Stage4VideoSegments = Stage4VideoSegments(), stage5: Stage5Mastering = Stage5Mastering()) {
            (self.stage1, self.stage2, self.stage3, self.stage4, self.stage5) = (stage1, stage2, stage3, stage4, stage5)
        }
    }

    public var sceneID, outputDirectory, hardwareProfileID: String
    public var stages: Stages
    public var stage1: Stage1BasePhoto { get { stages.stage1 } set { stages.stage1 = newValue } }
    public var stage2: Stage2LogoOverlay { get { stages.stage2 } set { stages.stage2 = newValue } }
    public var stage3: Stage3WeatherKeyframes { get { stages.stage3 } set { stages.stage3 = newValue } }
    public var stage4: Stage4VideoSegments { get { stages.stage4 } set { stages.stage4 = newValue } }
    public var stage5: Stage5Mastering { get { stages.stage5 } set { stages.stage5 = newValue } }

    public init(sceneID: String = "cutscene_sail_weather_v1", outputDirectory: String = "scenes/cutscene_graph", hardwareProfileID: String = "cutscene-graph-64gb-plus", stages: Stages = Stages.defaultStages) {
        (self.sceneID, self.outputDirectory, self.hardwareProfileID, self.stages) = (sceneID, outputDirectory, hardwareProfileID, stages)
    }
}

extension CutscenePipelineConfig {
    public struct Stage1BasePhoto: Sendable, Codable, Equatable, Hashable {
        public static let defaultDimensions = ImageDimensions(width: 1_344, height: 768)
        public var modelID, vaeID: String
        public var dimensions: ImageDimensions
        public var steps: Int
        public var guidanceScale: Double
        public var baseSeed: UInt64
        public var width: Int { dimensions.width }
        public var height: Int { dimensions.height }

        public init(modelID: String = "goodmai/FLUX.1-Krea-dev-MXFP6-E3M2-MLX", vaeID: String = "unsloth/FLUX.2-VAE", dimensions: ImageDimensions = Self.defaultDimensions, steps: Int = 24, guidanceScale: Double = 3.5, baseSeed: UInt64 = 42) {
            (self.modelID, self.vaeID, self.dimensions, self.steps, self.guidanceScale, self.baseSeed) = (modelID, vaeID, dimensions, steps, guidanceScale, baseSeed)
        }
    }

    public struct Stage2LogoOverlay: Sendable, Codable, Equatable, Hashable {
        public static let defaultTargetRect = CutsceneNormalizedRect(x: 0.35, y: 0.22, width: 0.30, height: 0.32)
        public var enabled: Bool
        public var blendMode, warpMode, inpaintModelID: String
        public var denoise: Double
        public var targetRect: CutsceneNormalizedRect

        public init(enabled: Bool = true, blendMode: String = "multiply", warpMode: String = "parabolic_surface", inpaintModelID: String = "goodmai/FLUX.1-Krea-dev-MXFP6-E3M2-MLX", denoise: Double = 0.28, targetRect: CutsceneNormalizedRect = Self.defaultTargetRect) {
            (self.enabled, self.blendMode, self.warpMode, self.inpaintModelID, self.denoise, self.targetRect) = (enabled, blendMode, warpMode, inpaintModelID, denoise, targetRect)
        }
    }

    public struct Stage3WeatherKeyframes: Sendable, Codable, Equatable, Hashable {
        public var modelID, referenceMode: String
        public var states: [CutsceneWeatherState]
        public var lockCameraAndMask, preserveAspectOneToOne: Bool

        public init(modelID: String = "goodmai/FLUX.1-Kontext-dev-MXFP6-E3M2-MLX", referenceMode: String = "reference_latent", states: [CutsceneWeatherState] = CutsceneWeatherState.allCases, lockCameraAndMask: Bool = true, preserveAspectOneToOne: Bool = true) {
            (self.modelID, self.referenceMode, self.states, self.lockCameraAndMask, self.preserveAspectOneToOne) = (modelID, referenceMode, states, lockCameraAndMask, preserveAspectOneToOne)
        }
    }
}

extension CutscenePipelineConfig {
    public struct Stage4VideoSegments: Sendable, Codable, Equatable, Hashable {
        public struct Models: Sendable, Codable, Equatable, Hashable {
            public static let defaultModels = Models()
            public var highNoiseModelID, lowNoiseModelID, loraID, interpolatorModelID: String
            public var steps: Int
            public var vaeDecodeTiled: Bool

            public init(highNoiseModelID: String = "goodmai/Wan2.2-14B-High-MXFP6-E3M2-MLX", lowNoiseModelID: String = "goodmai/Wan2.2-14B-Low-MXFP6-E3M2-MLX", loraID: String = "lightx2v/Wan2.2-LightX2V-8step-LoRA", interpolatorModelID: String = "basalt-native/rife-4.9-fp16-mlx", steps: Int = 8, vaeDecodeTiled: Bool = true) {
                (self.highNoiseModelID, self.lowNoiseModelID, self.loraID, self.interpolatorModelID, self.steps, self.vaeDecodeTiled) = (highNoiseModelID, lowNoiseModelID, loraID, interpolatorModelID, steps, vaeDecodeTiled)
            }
        }

        public var models: Models
        public var format: CutsceneSegmentSpec.Format
        public var stormCrossfadeFrames: Int
        public var oceanMAEGate: OceanMAEGateConfig
        public var segments: [CutsceneSegmentSpec]

        public init(models: Models = Models.defaultModels, format: CutsceneSegmentSpec.Format = .standard720p81, stormCrossfadeFrames: Int = 8, oceanMAEGate: OceanMAEGateConfig = OceanMAEGateConfig(), segments: [CutsceneSegmentSpec]? = nil) {
            (self.models, self.format, self.stormCrossfadeFrames, self.oceanMAEGate) = (models, format, stormCrossfadeFrames, oceanMAEGate)
            self.segments = segments ?? CutsceneSegmentSpec.canonical17Segments(format: format)
        }
    }

    public struct Stage5Mastering: Sendable, Codable, Equatable, Hashable {
        public struct TileSpec: Sendable, Codable, Equatable, Hashable {
            public static let defaultTiles = TileSpec()
            public var upscalerModelID, downscaleFilter: String
            public var upscaleFactor, tileRows, tileCols, inputOverlapPixels: Int

            public init(upscalerModelID: String = "basalt-native/4x-ultrasharp-fp16-mlx", upscaleFactor: Int = 4, tileRows: Int = 2, tileCols: Int = 2, inputOverlapPixels: Int = 16, downscaleFilter: String = "area") {
                (self.upscalerModelID, self.upscaleFactor, self.tileRows, self.tileCols, self.inputOverlapPixels, self.downscaleFilter) = (upscalerModelID, upscaleFactor, tileRows, tileCols, inputOverlapPixels, downscaleFilter)
            }
        }

        public struct PostAndCodec: Sendable, Codable, Equatable, Hashable {
            public static let defaultPostAndCodec = PostAndCodec()
            public var temporalDenoiseStrength, filmGrainStrength: Double
            public var codec, codecProfile: String
            public var gopSize, bFrames: Int

            public init(temporalDenoiseStrength: Double = 1.5, filmGrainStrength: Double = 0.015, codec: String = "h264_videotoolbox_high", codecProfile: String = "high", gopSize: Int = 15, bFrames: Int = 0) {
                (self.temporalDenoiseStrength, self.filmGrainStrength, self.codec, self.codecProfile, self.gopSize, self.bFrames) = (temporalDenoiseStrength, filmGrainStrength, codec, codecProfile, gopSize, bFrames)
            }
        }

        public var tiles: TileSpec
        public var outputDimensions: VideoDimensions
        public var postAndCodec: PostAndCodec
        public var losslessConcat: Bool
        public var manifestFileName: String

        public init(tiles: TileSpec = TileSpec.defaultTiles, outputDimensions: VideoDimensions = CutsceneCodecProfileMetadata.defaultOutputDimensions, postAndCodec: PostAndCodec = PostAndCodec.defaultPostAndCodec, losslessConcat: Bool = true, manifestFileName: String = "scene.json") {
            (self.tiles, self.outputDimensions, self.postAndCodec, self.losslessConcat, self.manifestFileName) = (tiles, outputDimensions, postAndCodec, losslessConcat, manifestFileName)
        }
    }
}

extension CutscenePipelineConfig {
    public func validated() throws(BasaltError) -> CutscenePipelineConfig {
        try validateIdentifiers()
        try validateStage1And2()
        try validateStage3And4()
        try validateStage5()
        return self
    }

    public func toGraphSpec(memoryProfile: CutsceneMemoryProfile = .default64GB) throws(BasaltError) -> CutsceneGraphSpec {
        _ = try validated()
        let mastering = CutsceneMasteringSpec(
            upscaleFactor: stage5.tiles.upscaleFactor,
            outputDimensions: stage5.outputDimensions,
            tileGrid: CutsceneMasteringSpec.TileGrid(rows: stage5.tiles.tileRows, cols: stage5.tiles.tileCols, overlapPixels: stage5.tiles.inputOverlapPixels * stage5.tiles.upscaleFactor),
            encoding: CutsceneMasteringSpec.EncodingConfig(targetFPS: stage4.format.fps, bFrames: stage5.postAndCodec.bFrames, gopSize: stage5.postAndCodec.gopSize, codec: stage5.postAndCodec.codec),
            postProcess: CutsceneMasteringSpec.PostProcessConfig(temporalDenoiseStrength: stage5.postAndCodec.temporalDenoiseStrength, filmGrainStrength: stage5.postAndCodec.filmGrainStrength)
        )
        let spec = CutsceneGraphSpec(
            sceneID: sceneID,
            outputDirectory: outputDirectory,
            canvas: CutsceneCanvasSpec(width: stage4.format.width, height: stage4.format.height),
            states: stage3.states.map(\.rawValue),
            edges: stage4.segments.map { $0.toSegmentEdge() },
            policy: CutscenePipelinePolicy(motionGate: stage4.oceanMAEGate.toMotionGatePolicy(), mastering: mastering, memoryProfile: memoryProfile)
        )
        try CutsceneGraphValidator.validate(spec)
        return spec
    }

    public func toMasteringTileConfig() -> CutsceneMasteringTileConfig {
        let masterCodec: CutsceneMasterCodec = stage5.postAndCodec.codec == "hevc_videotoolbox" ? .hevcMain : .h264High
        let frameCount = max(1, stage4.segments.first?.emittedFrameCount ?? 160)
        return CutsceneMasteringTileConfig(
            source: VideoDimensions(width: stage4.format.width, height: stage4.format.height),
            upscaleFactor: stage5.tiles.upscaleFactor,
            target: stage5.outputDimensions,
            tileLayout: CutsceneMasteringTileConfig.TileLayout(rows: stage5.tiles.tileRows, cols: stage5.tiles.tileCols, inputOverlapPixels: stage5.tiles.inputOverlapPixels),
            codecPolicy: CutsceneMasteringTileConfig.CodecPolicy(codec: masterCodec, fps: stage4.format.fps, frameCount: frameCount, gopSize: stage5.postAndCodec.gopSize, bFrames: stage5.postAndCodec.bFrames)
        )
    }

    public func codecProfileMetadata() -> CutsceneCodecProfileMetadata {
        CutsceneCodecProfileMetadata(codec: stage5.postAndCodec.codec, profile: stage5.postAndCodec.codecProfile, dimensions: stage5.outputDimensions, fps: stage4.format.fps, bFrames: stage5.postAndCodec.bFrames, gopSize: stage5.postAndCodec.gopSize)
    }
}

private extension CutscenePipelineConfig {
    func validateIdentifiers() throws(BasaltError) {
        let trimmedScene = sceneID.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedDir = outputDirectory.trimmingCharacters(in: .whitespacesAndNewlines)
        let parts = outputDirectory.split(separator: "/", omittingEmptySubsequences: false)
        guard trimmedScene == sceneID, HubPathContainment.isSafePathComponent(sceneID), !CutsceneSafeArtifactLayout.containsControlCharacters(sceneID),
              !trimmedDir.isEmpty, trimmedDir == outputDirectory, !outputDirectory.contains("\0"), !outputDirectory.contains("\\"),
              !CutsceneSafeArtifactLayout.containsControlCharacters(outputDirectory), !parts.contains(".."),
              !hardwareProfileID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "cutscene pipeline: unsafe sceneID, outputDirectory, or hardwareProfileID")
        }
    }

    func validateStage1And2() throws(BasaltError) {
        let imgRange = ImageGenerationRequest.minDimension ... ImageGenerationRequest.maxDimension
        guard !stage1.modelID.isEmpty, !stage1.vaeID.isEmpty, imgRange.contains(stage1.width), imgRange.contains(stage1.height),
              stage1.width.isMultiple(of: 16), stage1.height.isMultiple(of: 16), (1 ... 100).contains(stage1.steps),
              stage1.guidanceScale.isFinite, stage1.guidanceScale > 0.0 else {
            throw .invalidRequestStructure(details: "cutscene stage1: invalid T2I model, dimensions, steps, or guidance")
        }
        guard stage2.blendMode == "multiply", (stage2.warpMode == "parabolic_surface" || stage2.warpMode == "bilinear_mesh"),
              !stage2.inpaintModelID.isEmpty, stage2.targetRect.isValid,
              stage2.denoise.isFinite, stage2.denoise > 0.0, stage2.denoise <= 1.0 else {
            throw .invalidRequestStructure(details: "cutscene stage2: invalid overlay warp or denoise (must lie in (0, 1])")
        }
    }

    func validateStage3And4() throws(BasaltError) {
        let vidRange = VideoGenerationRequest.minDimension ... VideoGenerationRequest.maxDimension
        guard !stage3.modelID.isEmpty, stage3.referenceMode == "reference_latent", !stage3.states.isEmpty,
              Set(stage3.states).count == stage3.states.count,
              !stage4.models.highNoiseModelID.isEmpty, !stage4.models.lowNoiseModelID.isEmpty,
              !stage4.models.interpolatorModelID.isEmpty, (1 ... 100).contains(stage4.models.steps),
              vidRange.contains(stage4.format.width), vidRange.contains(stage4.format.height),
              stage4.format.width.isMultiple(of: 16), stage4.format.height.isMultiple(of: 16),
              CutsceneSegmentEdge.supportedFrameCounts.contains(stage4.format.frames),
              (stage4.format.frames - 1).isMultiple(of: 4),
              CutsceneGraphValidator.supportedInterpolationFactors.contains(stage4.format.interpolationFactor),
              (1 ... CutsceneMasteringSpec.maxTargetFPS).contains(stage4.format.fps), stage4.stormCrossfadeFrames >= 1 else {
            throw .invalidRequestStructure(details: "cutscene stage3/4: invalid Kontext or video segment configuration")
        }
        _ = try stage4.oceanMAEGate.validated()
        try validateWeatherGraphConnectivity()
    }

    func validateWeatherGraphConnectivity() throws(BasaltError) {
        guard !stage4.segments.isEmpty else {
            throw .invalidRequestStructure(details: "cutscene stage4: segment graph must not be empty")
        }
        let declared = Set(stage3.states)
        var (seenIDs, coveredPairs): (Set<String>, Set<String>) = ([], [])
        let evaluator = try OceanMAEGateEvaluator(config: stage4.oceanMAEGate)
        for seg in stage4.segments {
            guard HubPathContainment.isSafePathComponent(seg.id), !CutsceneSafeArtifactLayout.containsControlCharacters(seg.id),
                  seenIDs.insert(seg.id).inserted, declared.contains(seg.from), declared.contains(seg.to),
                  seg.format == stage4.format else {
                throw .invalidRequestStructure(details: "cutscene stage4: invalid, duplicate, or mismatched segment '\(seg.id)'")
            }
            if seg.isStormCrossfadeVariant, stage4.stormCrossfadeFrames > seg.emittedFrameCount / 2 {
                throw .invalidRequestStructure(details: "cutscene stage4: storm crossfade exceeds half the emitted frames")
            }
            _ = try evaluator.seedForAttempt(stage4.oceanMAEGate.maxRetries, baseSeed: seg.baseSeed)
            coveredPairs.insert("\(seg.from.rawValue)->\(seg.to.rawValue)")
        }
        for source in stage3.states {
            for target in stage3.states where !coveredPairs.contains("\(source.rawValue)->\(target.rawValue)") {
                throw .invalidRequestStructure(details: "cutscene stage4: missing weather edge '\(source.rawValue) -> \(target.rawValue)'")
            }
        }
    }

    func validateStage5() throws(BasaltError) {
        guard !stage5.tiles.upscalerModelID.isEmpty, stage5.tiles.downscaleFilter == "area",
              stage5.postAndCodec.temporalDenoiseStrength.isFinite, stage5.postAndCodec.temporalDenoiseStrength >= 0.0,
              stage5.postAndCodec.filmGrainStrength.isFinite, stage5.postAndCodec.filmGrainStrength >= 0.0 else {
            throw .invalidRequestStructure(details: "cutscene stage5: invalid upscaler, downscaleFilter, denoise, or grain")
        }
        try codecProfileMetadata().validated()
        try CutsceneSafeArtifactLayout.validateSafeFileName(stage5.manifestFileName)
        guard stage5.manifestFileName.hasSuffix(".json") else {
            throw .invalidRequestStructure(details: "cutscene stage5: manifestFileName must end with .json")
        }
        _ = try CutsceneMasteringTilePlanner.plan(toMasteringTileConfig())
    }
}
