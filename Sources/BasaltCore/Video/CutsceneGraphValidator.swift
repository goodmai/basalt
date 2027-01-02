import Foundation

public struct CutscenePlannedSegment: Sendable, Codable, Equatable, Hashable {
    public let edgeID: String
    public let startState: String
    public let endState: String
    public let mode: CutsceneTransitionMode
    public let startTick: Int
    public let endTick: Int
    public let interpolatedSampleCount: Int
    public let emittedFrameCount: Int
    public let timebase: Int
    public let idrFrames: [Int]
    public let seedSchedule: [UInt64]

    public var tickRange: Range<Int> {
        CutsceneGraphValidator.tickRange(from: startTick, to: endTick)
    }

    public init(
        edge: CutsceneSegmentEdge,
        tickRange: Range<Int>,
        idrFrames: [Int],
        seedSchedule: [UInt64]
    ) {
        self.edgeID = edge.id
        self.startState = edge.startState
        self.endState = edge.endState
        self.mode = edge.mode
        self.startTick = tickRange.lowerBound
        self.endTick = tickRange.upperBound
        self.interpolatedSampleCount = edge.interpolatedSampleCount
        self.emittedFrameCount = edge.emittedFrameCount
        self.timebase = edge.timebase
        self.idrFrames = idrFrames
        self.seedSchedule = seedSchedule
    }
}

public struct CutsceneTimelinePlan: Sendable, Codable, Equatable, Hashable {
    public let sceneID: String
    public let timebase: Int
    public let totalFrames: Int
    public let segments: [CutscenePlannedSegment]
    public let forcedBoundaryIDRFrames: [Int]
    public let allIDRFrames: [Int]
    public let tileDimensions: VideoDimensions

    public init(
        sceneID: String,
        timebase: Int,
        segments: [CutscenePlannedSegment],
        tileDimensions: VideoDimensions
    ) {
        self.sceneID = sceneID
        self.timebase = timebase
        self.segments = segments
        self.totalFrames = segments.last?.endTick ?? 0
        self.forcedBoundaryIDRFrames = segments.map(\.startTick)
        self.allIDRFrames = segments.flatMap(\.idrFrames)
        self.tileDimensions = tileDimensions
    }
}

public enum CutsceneGraphValidator: Sendable {
    public static let supportedInterpolationFactors: Set<Int> = [1, 2, 4]

    static func tickRange(from start: Int, to end: Int) -> Range<Int> {
        guard start >= 0, end >= start else { return 0 ..< 0 }
        return start ..< end
    }

    public static func validate(_ spec: CutsceneGraphSpec) throws(BasaltError) {
        try validateIdentifiersAndPaths(sceneID: spec.sceneID, outputDirectory: spec.outputDirectory)
        try validateCanvas(spec)
        try validateStatesAndEdges(spec)
        try validateMotionGate(spec.motionGate)
        for edge in spec.edges {
            _ = try spec.motionGate.deterministicSeeds(baseSeed: edge.baseSeed)
        }
        _ = try validateMastering(spec.mastering, sourceWidth: spec.width, sourceHeight: spec.height)
        try validateMemoryProfile(spec.memoryProfile)
    }

    public static func planTimeline(_ spec: CutsceneGraphSpec) throws(BasaltError) -> CutsceneTimelinePlan {
        try validate(spec)
        let tileDimensions = try spec.mastering.checkedTileDimensions()
        var cursor = 0
        var planned: [CutscenePlannedSegment] = []
        planned.reserveCapacity(spec.edges.count)
        for edge in spec.edges {
            let emitted = try checkedEmittedFrameCount(for: edge)
            let (endTick, overflow) = cursor.addingReportingOverflow(emitted)
            guard !overflow else {
                throw .invalidRequestStructure(details: "cutscene: cumulative timeline ticks overflow Int at edge '\(edge.id)'")
            }
            let tickRange = cursor ..< endTick
            let idrFrames = edge.alignedKeyframes(gopSize: spec.mastering.gopSize, startingAt: cursor)
            let seeds = try spec.motionGate.deterministicSeeds(baseSeed: edge.baseSeed)
            planned.append(
                CutscenePlannedSegment(
                    edge: edge,
                    tickRange: tickRange,
                    idrFrames: idrFrames,
                    seedSchedule: seeds
                )
            )
            cursor = endTick
        }
        return CutsceneTimelinePlan(
            sceneID: spec.sceneID,
            timebase: spec.edges[0].timebase,
            segments: planned,
            tileDimensions: tileDimensions
        )
    }
}

private extension CutsceneGraphValidator {
    static func validateIdentifiersAndPaths(sceneID: String, outputDirectory: String) throws(BasaltError) {
        let trimmedScene = sceneID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmedScene == sceneID,
              HubPathContainment.isSafePathComponent(sceneID),
              !containsControlCharacters(sceneID) else {
            throw .invalidRequestStructure(details: "cutscene: sceneID '\(sceneID)' must be a safe single path segment")
        }
        let trimmedDir = outputDirectory.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedDir.isEmpty,
              trimmedDir == outputDirectory,
              !outputDirectory.contains("\0"),
              !outputDirectory.contains("\\"),
              !containsControlCharacters(outputDirectory) else {
            throw .invalidRequestStructure(details: "cutscene: outputDirectory '\(outputDirectory)' contains unsafe characters")
        }
        let segments = outputDirectory.split(separator: "/", omittingEmptySubsequences: false)
        guard !segments.contains("..") else {
            throw .invalidRequestStructure(details: "cutscene: outputDirectory '\(outputDirectory)' must not contain '..' traversal")
        }
    }

    static func containsControlCharacters(_ text: String) -> Bool {
        text.unicodeScalars.contains { $0.value < 0x20 || $0.value == 0x7F }
    }

    static func validateCanvas(_ spec: CutsceneGraphSpec) throws(BasaltError) {
        guard spec.spatialDivisor > 0 else {
            throw .invalidRequestStructure(details: "cutscene: spatialDivisor must be > 0, got \(spec.spatialDivisor)")
        }
        guard spec.temporalDivisor >= 1 else {
            throw .invalidRequestStructure(details: "cutscene: temporalDivisor must be >= 1, got \(spec.temporalDivisor)")
        }
        guard spec.width > 0, spec.height > 0 else {
            throw .invalidRequestStructure(details: "cutscene: dimensions \(spec.width)x\(spec.height) must be positive")
        }
        guard spec.width.isMultiple(of: spec.spatialDivisor),
              spec.height.isMultiple(of: spec.spatialDivisor) else {
            throw .invalidRequestStructure(
                details: "cutscene: dimensions \(spec.width)x\(spec.height) must be divisible by spatialDivisor \(spec.spatialDivisor)"
            )
        }
        let (_, pixelOverflow) = spec.width.multipliedReportingOverflow(by: spec.height)
        guard !pixelOverflow else {
            throw .invalidRequestStructure(details: "cutscene: canvas pixel count overflows Int")
        }
    }
}

private extension CutsceneGraphValidator {
    static func validateStatesAndEdges(_ spec: CutsceneGraphSpec) throws(BasaltError) {
        let stateSet = try validateStates(spec.states)
        guard !spec.edges.isEmpty else {
            throw .invalidRequestStructure(details: "cutscene: edges must not be empty")
        }
        var seenEdgeIDs: Set<String> = []
        seenEdgeIDs.reserveCapacity(spec.edges.count)
        let expectedTimebase = spec.edges[0].timebase
        for edge in spec.edges {
            try validateEdge(
                edge,
                validStates: stateSet,
                temporalDivisor: spec.temporalDivisor,
                expectedTimebase: expectedTimebase,
                seenEdgeIDs: &seenEdgeIDs
            )
        }
    }

    static func validateStates(_ states: [String]) throws(BasaltError) -> Set<String> {
        guard !states.isEmpty else {
            throw .invalidRequestStructure(details: "cutscene: states must not be empty")
        }
        var stateSet: Set<String> = []
        stateSet.reserveCapacity(states.count)
        for state in states {
            let trimmed = state.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, trimmed == state, !containsControlCharacters(state) else {
                throw .invalidRequestStructure(details: "cutscene: state '\(state)' must be non-empty without control bytes")
            }
            guard stateSet.insert(state).inserted else {
                throw .invalidRequestStructure(details: "cutscene: duplicate state '\(state)'")
            }
        }
        return stateSet
    }

    static func validateEdge(
        _ edge: CutsceneSegmentEdge,
        validStates: Set<String>,
        temporalDivisor: Int,
        expectedTimebase: Int,
        seenEdgeIDs: inout Set<String>
    ) throws(BasaltError) {
        guard HubPathContainment.isSafePathComponent(edge.id), !containsControlCharacters(edge.id) else {
            throw .invalidRequestStructure(details: "cutscene: edge id '\(edge.id)' must be a safe path segment")
        }
        guard seenEdgeIDs.insert(edge.id).inserted else {
            throw .invalidRequestStructure(details: "cutscene: duplicate edge id '\(edge.id)'")
        }
        guard validStates.contains(edge.startState), validStates.contains(edge.endState) else {
            throw .invalidRequestStructure(
                details: "cutscene: edge '\(edge.id)' references unknown state '\(edge.startState)' -> '\(edge.endState)'"
            )
        }
        try validateEdgeTiming(edge, temporalDivisor: temporalDivisor, expectedTimebase: expectedTimebase)
    }

    static func validateEdgeTiming(
        _ edge: CutsceneSegmentEdge,
        temporalDivisor: Int,
        expectedTimebase: Int
    ) throws(BasaltError) {
        let frameCounts = CutsceneSegmentEdge.supportedFrameCounts
        guard frameCounts.contains(edge.rawFrameCount) else {
            throw .invalidRequestStructure(
                details: "cutscene: edge '\(edge.id)' rawFrameCount must be in \(frameCounts), got \(edge.rawFrameCount)"
            )
        }
        if temporalDivisor > 1 {
            guard (edge.rawFrameCount - 1).isMultiple(of: temporalDivisor) else {
                throw .invalidRequestStructure(
                    details: "cutscene: edge '\(edge.id)' (rawFrameCount - 1) must be divisible by temporalDivisor \(temporalDivisor)"
                )
            }
        }
        guard supportedInterpolationFactors.contains(edge.interpolationFactor) else {
            throw .invalidRequestStructure(
                details: "cutscene: edge '\(edge.id)' interpolationFactor must be 1, 2, or 4, got \(edge.interpolationFactor)"
            )
        }
        guard (1 ... CutsceneMasteringSpec.maxTargetFPS).contains(edge.timebase), edge.timebase == expectedTimebase else {
            throw .invalidRequestStructure(
                details: "cutscene: edge '\(edge.id)' timebase \(edge.timebase) must be in 1...\(CutsceneMasteringSpec.maxTargetFPS) and uniform across graph"
            )
        }
        _ = try checkedEmittedFrameCount(for: edge)
    }

    static func checkedEmittedFrameCount(for edge: CutsceneSegmentEdge) throws(BasaltError) -> Int {
        let (intervals, mulOverflow) = (edge.rawFrameCount - 1).multipliedReportingOverflow(by: edge.interpolationFactor)
        guard !mulOverflow else {
            throw .invalidRequestStructure(details: "cutscene: edge '\(edge.id)' interpolated frame count overflows Int")
        }
        let (samples, addOverflow) = intervals.addingReportingOverflow(1)
        guard !addOverflow else {
            throw .invalidRequestStructure(details: "cutscene: edge '\(edge.id)' interpolated sample count overflows Int")
        }
        let emitted = edge.endpointRule == .halfOpenSharedEndpoint ? samples - 1 : samples
        guard emitted > 0 else {
            throw .invalidRequestStructure(details: "cutscene: edge '\(edge.id)' emittedFrameCount must be > 0")
        }
        return emitted
    }
}

private extension CutsceneGraphValidator {
    static func validateMotionGate(_ gate: CutsceneMotionGatePolicy) throws(BasaltError) {
        guard gate.minMAE.isFinite, gate.maxMAE.isFinite else {
            throw .invalidRequestStructure(details: "cutscene: motionGate minMAE and maxMAE must be finite")
        }
        guard gate.minMAE >= 0.0, gate.minMAE < gate.maxMAE else {
            throw .invalidRequestStructure(
                details: "cutscene: motionGate requires 0 <= minMAE < maxMAE, got [\(gate.minMAE), \(gate.maxMAE)]"
            )
        }
        guard gate.measureBeforeGrain else {
            throw .invalidRequestStructure(details: "cutscene: motionGate.measureBeforeGrain must be true")
        }
        guard gate.roi.isValid else {
            throw .invalidRequestStructure(details: "cutscene: motionGate.roi lies outside [0, 1] unit bounds")
        }
        guard (0 ... CutsceneMotionGatePolicy.maxAllowedRetries).contains(gate.maxRetries) else {
            throw .invalidRequestStructure(
                details: "cutscene: motionGate.maxRetries must be in 0...\(CutsceneMotionGatePolicy.maxAllowedRetries), got \(gate.maxRetries)"
            )
        }
        guard gate.seedStride > 0 else {
            throw .invalidRequestStructure(details: "cutscene: motionGate.seedStride must be > 0")
        }
    }

    static func validateMastering(
        _ mastering: CutsceneMasteringSpec,
        sourceWidth: Int,
        sourceHeight: Int
    ) throws(BasaltError) -> VideoDimensions {
        guard CutsceneMasteringSpec.supportedUpscaleFactors.contains(mastering.upscaleFactor) else {
            throw .invalidRequestStructure(
                details: "cutscene: mastering.upscaleFactor must be 1, 2, or 4, got \(mastering.upscaleFactor)"
            )
        }
        let (scaledWidth, swOverflow) = sourceWidth.multipliedReportingOverflow(by: mastering.upscaleFactor)
        let (scaledHeight, shOverflow) = sourceHeight.multipliedReportingOverflow(by: mastering.upscaleFactor)
        let (_, outPxOverflow) = mastering.outputWidth.multipliedReportingOverflow(by: mastering.outputHeight)
        guard !swOverflow, !shOverflow, !outPxOverflow else {
            throw .invalidRequestStructure(details: "cutscene: mastering scaled dimensions overflow Int")
        }
        guard mastering.outputWidth <= scaledWidth, mastering.outputHeight <= scaledHeight else {
            throw .invalidRequestStructure(details: "cutscene: area downsampling cannot enlarge the upscaled frame")
        }
        guard mastering.bFrames == 0 else {
            throw .invalidRequestStructure(details: "cutscene: mastering.bFrames must be 0 for closed-IDR seek, got \(mastering.bFrames)")
        }
        guard mastering.gopSize > 0 else {
            throw .invalidRequestStructure(details: "cutscene: mastering.gopSize must be > 0, got \(mastering.gopSize)")
        }
        guard (1 ... CutsceneMasteringSpec.maxTargetFPS).contains(mastering.targetFPS) else {
            throw .invalidRequestStructure(details: "cutscene: mastering.targetFPS must be in 1...\(CutsceneMasteringSpec.maxTargetFPS)")
        }
        guard CutsceneMasteringSpec.supportedCodecs.contains(mastering.codec) else {
            throw .invalidRequestStructure(details: "cutscene: unsupported mastering codec '\(mastering.codec)'")
        }
        guard mastering.temporalDenoiseStrength.isFinite, mastering.temporalDenoiseStrength >= 0.0 else {
            throw .invalidRequestStructure(details: "cutscene: mastering.temporalDenoiseStrength must be finite and >= 0")
        }
        guard mastering.filmGrainStrength.isFinite, mastering.filmGrainStrength >= 0.0 else {
            throw .invalidRequestStructure(details: "cutscene: mastering.filmGrainStrength must be finite and >= 0")
        }
        return try mastering.checkedTileDimensions()
    }

    static func validateMemoryProfile(_ profile: CutsceneMemoryProfile) throws(BasaltError) {
        guard !profile.id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "cutscene: memoryProfile.id must not be empty")
        }
        guard profile.hostUMAGiB > 0 else {
            throw .invalidRequestStructure(details: "cutscene: memoryProfile.hostUMAGiB must be > 0, got \(profile.hostUMAGiB)")
        }
        guard profile.transitionHeadroomGiB.isFinite, profile.transitionHeadroomGiB >= 0.0 else {
            throw .invalidRequestStructure(details: "cutscene: memoryProfile.transitionHeadroomGiB must be finite and >= 0")
        }
        guard !profile.stagePeakGiB.isEmpty else {
            throw .invalidRequestStructure(details: "cutscene: memoryProfile.stagePeakGiB must not be empty")
        }
        let stageBudgetGiB = try checkedStageBudgetGiB(profile)
        let requiredPeakGiB = stageBudgetGiB + profile.transitionHeadroomGiB
        let safeBudgetGiB = profile.maxSafeWorkingSetGiB
        guard requiredPeakGiB.isFinite else {
            throw .invalidRequestStructure(details: "cutscene: memoryProfile effective peak is non-finite")
        }
        guard requiredPeakGiB <= safeBudgetGiB else {
            let requestedMB = Int(min((requiredPeakGiB * 1_024.0).rounded(.up), Double(Int.max / 2)))
            let availableMB = Int(min((safeBudgetGiB * 1_024.0).rounded(.down), Double(Int.max / 2)))
            throw .outOfMemory(requestedMB: requestedMB, availableMB: availableMB)
        }
    }

    static func checkedStageBudgetGiB(_ profile: CutsceneMemoryProfile) throws(BasaltError) -> Double {
        var maxStage = 0.0
        var sumStage = 0.0
        for (stage, peak) in profile.stagePeakGiB {
            guard !stage.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidRequestStructure(details: "cutscene: memoryProfile contains blank stage name")
            }
            guard peak.isFinite, peak >= 0.0 else {
                throw .invalidRequestStructure(details: "cutscene: memoryProfile stage '\(stage)' peak must be finite and >= 0")
            }
            if peak > maxStage { maxStage = peak }
            sumStage += peak
            guard sumStage.isFinite else {
                throw .invalidRequestStructure(details: "cutscene: memoryProfile cumulative stage peak overflows finite Double")
            }
        }
        return profile.strictPhasedTeardown ? maxStage : sumStage
    }
}
