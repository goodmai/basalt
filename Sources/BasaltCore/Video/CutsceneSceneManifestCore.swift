import CryptoKit
import Darwin
import Foundation

public struct CutsceneStateArtifactRef: Sendable, Codable, Equatable, Hashable {
    public let index: Int
    public let label: String
    public let safeKey: String
    public let fileName: String

    enum CodingKeys: String, CodingKey {
        case index, label
        case safeKey = "safe_key"
        case fileName = "file_name"
    }

    public init(index: Int, label: String, safeKey: String, fileName: String) {
        (self.index, self.label, self.safeKey, self.fileName) = (index, label, safeKey, fileName)
    }
}

public struct CutsceneEdgeArtifactRef: Sendable, Codable, Equatable, Hashable {
    public let index: Int
    public let edgeID: String
    public let startStateKey: String
    public let endStateKey: String
    public let safeKey: String
    public let fileName: String

    enum CodingKeys: String, CodingKey {
        case index
        case edgeID = "edge_id"
        case startStateKey = "start_state_key"
        case endStateKey = "end_state_key"
        case safeKey = "safe_key"
        case fileName = "file_name"
    }

    public init(index: Int, edgeID: String, startStateKey: String, endStateKey: String, safeKey: String, fileName: String) {
        self.index = index
        self.edgeID = edgeID
        self.startStateKey = startStateKey
        self.endStateKey = endStateKey
        self.safeKey = safeKey
        self.fileName = fileName
    }
}

public enum CutscenePipelineStage: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case stage1Master = "stage1_master"
    case stage2OverlayInpaint = "stage2_overlay_inpaint"
    case stage3Keyframes = "stage3_keyframes"
    case stage4Segments = "stage4_segments"
    case stage5Mastering = "stage5_mastering"
}

public struct CutsceneStageTelemetry: Sendable, Codable, Equatable, Hashable {
    public let stage: CutscenePipelineStage
    public let elapsedMs: Int
    public let itemsProcessed: Int
    public let retryCount: Int
    public let cacheCleared: Bool

    enum CodingKeys: String, CodingKey {
        case stage
        case elapsedMs = "elapsed_ms"
        case itemsProcessed = "items_processed"
        case retryCount = "retry_count"
        case cacheCleared = "cache_cleared"
    }

    public init(stage: CutscenePipelineStage, elapsedMs: Int, itemsProcessed: Int, retryCount: Int = 0, cacheCleared: Bool = false) {
        self.stage = stage
        self.elapsedMs = max(0, elapsedMs)
        self.itemsProcessed = max(0, itemsProcessed)
        self.retryCount = max(0, retryCount)
        self.cacheCleared = cacheCleared
    }
}

public struct CutsceneSafeArtifactLayout: Sendable, Codable, Equatable, Hashable {
    public let sceneID: String
    public let outputDirectory: String
    public let manifestFileName: String
    public let masterFileName: String
    public let overlayFileName: String
    public let maskFileName: String
    public let combinedVideoFileName: String
    public let states: [CutsceneStateArtifactRef]
    public let edges: [CutsceneEdgeArtifactRef]

    enum CodingKeys: String, CodingKey {
        case sceneID = "scene_id"
        case outputDirectory = "output_directory"
        case manifestFileName = "manifest_file_name"
        case masterFileName = "master_file_name"
        case overlayFileName = "overlay_file_name"
        case maskFileName = "mask_file_name"
        case combinedVideoFileName = "combined_video_file_name"
        case states, edges
    }

    public static func stateKey(at index: Int) -> String { String(format: "state_%03d", index) }
    public static func edgeKey(at index: Int) -> String { String(format: "edge_%03d", index) }

    public init(spec: CutsceneGraphSpec, manifestFileName: String = "scene.json") throws(BasaltError) {
        try CutsceneGraphValidator.validate(spec)
        try Self.validateSafeFileName(manifestFileName)
        guard manifestFileName.hasSuffix(".json") else {
            throw .invalidRequestStructure(details: "cutscene: manifestFileName '\(manifestFileName)' must end with .json")
        }
        var stateRefs: [CutsceneStateArtifactRef] = []
        stateRefs.reserveCapacity(spec.states.count)
        var stateKeyMap: [String: String] = [:]
        stateKeyMap.reserveCapacity(spec.states.count)
        for (index, label) in spec.states.enumerated() {
            let safeKey = Self.stateKey(at: index)
            stateKeyMap[label] = safeKey
            stateRefs.append(CutsceneStateArtifactRef(index: index, label: label, safeKey: safeKey, fileName: "\(safeKey).png"))
        }
        var edgeRefs: [CutsceneEdgeArtifactRef] = []
        edgeRefs.reserveCapacity(spec.edges.count)
        for (index, edge) in spec.edges.enumerated() {
            guard let startKey = stateKeyMap[edge.startState], let endKey = stateKeyMap[edge.endState] else {
                throw .invalidRequestStructure(details: "cutscene: edge '\(edge.id)' references unmapped state")
            }
            let safeKey = Self.edgeKey(at: index)
            edgeRefs.append(
                CutsceneEdgeArtifactRef(
                    index: index, edgeID: edge.id, startStateKey: startKey,
                    endStateKey: endKey, safeKey: safeKey, fileName: "\(safeKey).mp4"
                )
            )
        }
        self.sceneID = spec.sceneID
        self.outputDirectory = spec.outputDirectory
        self.manifestFileName = manifestFileName
        self.masterFileName = "master.png"
        self.overlayFileName = "master_overlay.png"
        self.maskFileName = "master_mask.png"
        self.combinedVideoFileName = "scene.mp4"
        self.states = stateRefs
        self.edges = edgeRefs
    }

    public func stateRef(forLabel label: String) -> CutsceneStateArtifactRef? { states.first { $0.label == label } }
    public func edgeRef(forID edgeID: String) -> CutsceneEdgeArtifactRef? { edges.first { $0.edgeID == edgeID } }
    public func fileURL(named fileName: String, in rootURL: URL) throws(BasaltError) -> URL {
        try Self.resolveContainedFile(named: fileName, in: rootURL)
    }
}

extension CutsceneSafeArtifactLayout {
    static func containsControlCharacters(_ text: String) -> Bool {
        text.unicodeScalars.contains { $0.value < 0x20 || $0.value == 0x7F }
    }

    public static func validateSafeFileName(_ fileName: String) throws(BasaltError) {
        let trimmed = fileName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed == fileName, HubPathContainment.isSafePathComponent(fileName), !containsControlCharacters(fileName) else {
            throw .invalidRequestStructure(details: "cutscene: unsafe artifact file name '\(fileName)'")
        }
    }

    public static func validateDirectoryPath(_ directoryURL: URL) throws(BasaltError) {
        let path = directoryURL.path
        guard directoryURL.isFileURL, !path.isEmpty, !path.contains("\0"), !path.contains("\\"),
              !containsControlCharacters(path),
              !path.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .invalidRequestStructure(details: "cutscene: unsafe output directory path '\(path)'")
        }
    }

    public static func ensureContainedOutputDirectory(_ directoryURL: URL) throws(BasaltError) -> URL {
        try validateDirectoryPath(directoryURL)
        let standardized = directoryURL.standardizedFileURL
        if PosixIO.lstat(path: standardized.path) != nil {
            guard PosixIO.isDirectoryNoFollow(path: standardized.path), let canonical = PosixIO.realpath(standardized.path) else {
                throw .invalidRequestStructure(details: "cutscene: output directory '\(standardized.path)' must be a real directory")
            }
            return URL(fileURLWithPath: canonical)
        }
        var ancestor = standardized.deletingLastPathComponent()
        while PosixIO.lstat(path: ancestor.path) == nil {
            let parent = ancestor.deletingLastPathComponent()
            if parent.path == ancestor.path { break }
            ancestor = parent
        }
        guard PosixIO.isDirectoryNoFollow(path: ancestor.path) else {
            throw .invalidRequestStructure(details: "cutscene: output ancestor '\(ancestor.path)' is not a real directory")
        }
        do {
            try FileManager.default.createDirectory(at: standardized, withIntermediateDirectories: true)
        } catch {
            throw .invalidRequestStructure(details: "cutscene: cannot create output directory: \(error.localizedDescription)")
        }
        guard HubPathContainment.isContainedDirectory(standardized, under: ancestor),
              let canonical = PosixIO.realpath(standardized.path) else {
            throw .invalidRequestStructure(details: "cutscene: output directory '\(standardized.path)' failed containment check")
        }
        return URL(fileURLWithPath: canonical)
    }

    public static func resolveContainedFile(named fileName: String, in directoryURL: URL) throws(BasaltError) -> URL {
        try validateSafeFileName(fileName)
        try validateDirectoryPath(directoryURL)
        let rootStd = directoryURL.standardizedFileURL
        let candidate = rootStd.appendingPathComponent(fileName)
        guard candidate.deletingLastPathComponent().standardizedFileURL.path == rootStd.path else {
            throw .invalidRequestStructure(details: "cutscene: artifact '\(fileName)' escapes output directory")
        }
        guard PosixIO.lstat(path: rootStd.path) != nil else { return candidate }
        guard PosixIO.isDirectoryNoFollow(path: rootStd.path), let canonicalRoot = PosixIO.realpath(rootStd.path) else {
            throw .invalidRequestStructure(details: "cutscene: output directory '\(rootStd.path)' is not a real directory")
        }
        let resolved = URL(fileURLWithPath: canonicalRoot).appendingPathComponent(fileName)
        if let st = PosixIO.lstat(path: resolved.path) {
            let prefix = canonicalRoot.hasSuffix("/") ? canonicalRoot : canonicalRoot + "/"
            guard (st.st_mode & S_IFMT) == S_IFREG,
                  let canonicalFile = PosixIO.realpath(resolved.path),
                  canonicalFile.hasPrefix(prefix) else {
                throw .invalidRequestStructure(details: "cutscene: target '\(fileName)' must be a contained regular file")
            }
        }
        return resolved
    }
}

extension CutsceneSafeArtifactLayout {
    public static func publishStagedFile(tempName: String, to fileName: String, in directoryURL: URL) throws(BasaltError) -> URL {
        try validateSafeFileName(tempName)
        try validateSafeFileName(fileName)
        guard tempName != fileName else {
            throw .invalidRequestStructure(details: "cutscene: staged entry '\(tempName)' must differ from target '\(fileName)'")
        }
        let root = try ensureContainedOutputDirectory(directoryURL)
        let targetURL = try resolveContainedFile(named: fileName, in: root)
        try withTaskCancellationShield { () throws(BasaltError) in
            let dirFD = try PosixIO.openDirectory(path: root.path, allowSymlinks: false)
            try publishStaged(tempName: tempName, to: fileName, inDirFD: dirFD, unlinkTempOnFailure: false)
        }
        return targetURL
    }

    public static func writeContainedAtomic(
        _ data: Data,
        named fileName: String,
        in directoryURL: URL,
        mode: mode_t = S_IRUSR | S_IWUSR
    ) throws(BasaltError) -> URL {
        let root = try ensureContainedOutputDirectory(directoryURL)
        let targetURL = try resolveContainedFile(named: fileName, in: root)
        let tempName = ".tmp-\(UUID().uuidString)"
        try withTaskCancellationShield { () throws(BasaltError) in
            let dirFD = try PosixIO.openDirectory(path: root.path, allowSymlinks: false)
            let tempFD = try PosixIO.openAt(
                directory: dirFD, name: tempName, flags: O_WRONLY | O_CREAT | O_EXCL | O_NONBLOCK, mode: mode
            )
            do throws(BasaltError) {
                try tempFD.writeAll(data, path: tempName)
                guard Darwin.fsync(tempFD.rawValue) == 0 else {
                    throw .invalidRequestStructure(details: "cutscene: fsync failed on \(tempName)")
                }
                tempFD.close()
            } catch {
                tempFD.close()
                _ = Darwin.unlinkat(dirFD.rawValue, tempName, 0)
                throw error
            }
            try publishStaged(tempName: tempName, to: fileName, inDirFD: dirFD, unlinkTempOnFailure: true)
        }
        return targetURL
    }

    private static func publishStaged(
        tempName: String,
        to fileName: String,
        inDirFD dirFD: borrowing PosixFileDescriptor,
        unlinkTempOnFailure: Bool
    ) throws(BasaltError) {
        var staged = Darwin.stat()
        guard Darwin.fstatat(dirFD.rawValue, tempName, &staged, AT_SYMLINK_NOFOLLOW) == 0,
              (staged.st_mode & S_IFMT) == S_IFREG else {
            throw .invalidRequestStructure(details: "cutscene: staged entry '\(tempName)' must be a regular file")
        }
        var existing = Darwin.stat()
        if Darwin.fstatat(dirFD.rawValue, fileName, &existing, AT_SYMLINK_NOFOLLOW) == 0 {
            if (existing.st_mode & S_IFMT) != S_IFREG {
                if unlinkTempOnFailure { _ = Darwin.unlinkat(dirFD.rawValue, tempName, 0) }
                throw .invalidRequestStructure(details: "cutscene: refusing to overwrite non-regular file '\(fileName)'")
            }
            if existing.st_dev == staged.st_dev && existing.st_ino == staged.st_ino {
                throw .invalidRequestStructure(details: "cutscene: staged entry '\(tempName)' aliases target '\(fileName)'")
            }
        }
        guard Darwin.renameat(dirFD.rawValue, tempName, dirFD.rawValue, fileName) == 0 else {
            if unlinkTempOnFailure { _ = Darwin.unlinkat(dirFD.rawValue, tempName, 0) }
            throw .invalidRequestStructure(details: "cutscene: renameat failed for '\(fileName)'")
        }
        _ = Darwin.fsync(dirFD.rawValue)
    }
}

extension CutsceneMasteringSpec {
    public func inputTileOverlapPixels() throws(BasaltError) -> Int {
        guard Self.supportedUpscaleFactors.contains(upscaleFactor) else {
            throw .invalidRequestStructure(details: "cutscene: unsupported mastering upscaleFactor \(upscaleFactor)")
        }
        guard overlapPixels >= 0 else {
            throw .invalidRequestStructure(details: "cutscene: mastering.overlapPixels must be >= 0")
        }
        guard tileGridRows > 1 || tileGridCols > 1, overlapPixels > 0 else { return 0 }
        return max(1, overlapPixels / upscaleFactor)
    }
}

public enum CutsceneSceneManifestValidator: Sendable {
    public static let defaultMaxSegmentBytes = 512 * 1024 * 1024

    public static func isValidSHA256Hex(_ value: String) -> Bool {
        value.utf8.count == 64 && value.utf8.allSatisfy { ($0 >= 48 && $0 <= 57) || ($0 >= 97 && $0 <= 102) }
    }

    public static func validate(_ manifest: SceneManifest) throws(BasaltError) {
        guard manifest.manifestVersion == SceneManifest.currentVersion else {
            throw .invalidRequestStructure(details: "cutscene manifest: unsupported manifest_version \(manifest.manifestVersion)")
        }
        let trimmedScene = manifest.sceneID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmedScene == manifest.sceneID,
              HubPathContainment.isSafePathComponent(manifest.sceneID),
              !CutsceneSafeArtifactLayout.containsControlCharacters(manifest.sceneID) else {
            throw .invalidRequestStructure(details: "cutscene manifest: invalid scene_id '\(manifest.sceneID)'")
        }
        guard (1 ... CutsceneMasteringSpec.maxTargetFPS).contains(manifest.timebase),
              !manifest.edges.isEmpty, manifest.totalFrames > 0 else {
            throw .invalidRequestStructure(details: "cutscene manifest: invalid timebase, total_frames, or empty edges")
        }
        var seenEdgeIDs: Set<String> = []
        seenEdgeIDs.reserveCapacity(manifest.edges.count)
        var expectedTick = 0
        for edge in manifest.edges {
            try validateProvenance(edge, expectedStartTick: expectedTick, seenEdgeIDs: &seenEdgeIDs)
            expectedTick = edge.endTick
        }
        guard expectedTick == manifest.totalFrames else {
            throw .invalidRequestStructure(
                details: "cutscene manifest: total_frames (\(manifest.totalFrames)) mismatches final end_tick (\(expectedTick))"
            )
        }
    }

    public static func validate(_ manifest: SceneManifest, against plan: CutsceneTimelinePlan) throws(BasaltError) {
        try validate(manifest)
        guard manifest.sceneID == plan.sceneID,
              manifest.timebase == plan.timebase,
              manifest.totalFrames == plan.totalFrames,
              manifest.edges.count == plan.segments.count else {
            throw .invalidRequestStructure(details: "cutscene manifest: header or edge count mismatches compiled plan")
        }
        for (provenance, planned) in zip(manifest.edges, plan.segments) {
            try validatePlanMatch(provenance, planned: planned)
        }
    }

    public static func verifySegmentFiles(
        _ manifest: SceneManifest,
        in directoryURL: URL,
        maxSegmentBytes: Int = defaultMaxSegmentBytes
    ) throws(BasaltError) {
        try validate(manifest)
        guard maxSegmentBytes > 0 else {
            throw .invalidRequestStructure(details: "cutscene manifest: maxSegmentBytes must be > 0")
        }
        for (index, edge) in manifest.edges.enumerated() {
            let fileName = "\(CutsceneSafeArtifactLayout.edgeKey(at: index)).mp4"
            let fileURL = try CutsceneSafeArtifactLayout.resolveContainedFile(named: fileName, in: directoryURL)
            let digest = try sha256RegularFile(at: fileURL, maxBytes: maxSegmentBytes)
            guard digest == edge.segmentSHA256 else {
                throw .invalidRequestStructure(details: "cutscene manifest: '\(fileName)' SHA-256 mismatch for '\(edge.edgeID)'")
            }
        }
    }

    public static func sha256RegularFile(at fileURL: URL, maxBytes: Int) throws(BasaltError) -> String {
        let descriptor = try PosixIO.openRegularReadOnly(path: fileURL.path, allowSymlinks: false)
        let beforeStat = try descriptor.stat()
        guard (beforeStat.st_mode & S_IFMT) == S_IFREG, beforeStat.st_size > 0, beforeStat.st_size <= Int64(maxBytes) else {
            throw .invalidRequestStructure(details: "cutscene manifest: '\(fileURL.lastPathComponent)' size invalid or empty")
        }
        let expectedSize = Int(beforeStat.st_size)
        var hasher = SHA256()
        var buffer = [UInt8](repeating: 0, count: 65_536)
        var totalRead = 0
        while totalRead < expectedSize {
            let toRead = min(buffer.count, expectedSize - totalRead)
            let count = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.read(descriptor.rawValue, base, toRead)
            }
            if count < 0, errno == EINTR { continue }
            guard count > 0 else {
                throw .invalidRequestStructure(details: "cutscene manifest: short read on '\(fileURL.lastPathComponent)'")
            }
            buffer.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    hasher.update(bufferPointer: UnsafeRawBufferPointer(start: base, count: count))
                }
            }
            totalRead += count
        }
        let afterStat = try descriptor.stat()
        guard afterStat.st_size == beforeStat.st_size,
              afterStat.st_mtimespec.tv_sec == beforeStat.st_mtimespec.tv_sec,
              afterStat.st_mtimespec.tv_nsec == beforeStat.st_mtimespec.tv_nsec else {
            throw .invalidRequestStructure(details: "cutscene manifest: '\(fileURL.lastPathComponent)' changed while hashing")
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

private extension CutsceneSceneManifestValidator {
    static func validateProvenance(
        _ edge: CutsceneSegmentProvenance,
        expectedStartTick: Int,
        seenEdgeIDs: inout Set<String>
    ) throws(BasaltError) {
        guard HubPathContainment.isSafePathComponent(edge.edgeID),
              !CutsceneSafeArtifactLayout.containsControlCharacters(edge.edgeID),
              seenEdgeIDs.insert(edge.edgeID).inserted else {
            throw .invalidRequestStructure(details: "cutscene manifest: unsafe or duplicate edge_id '\(edge.edgeID)'")
        }
        for state in [edge.startState, edge.endState] {
            let trimmed = state.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, trimmed == state, !CutsceneSafeArtifactLayout.containsControlCharacters(state) else {
                throw .invalidRequestStructure(details: "cutscene manifest: edge '\(edge.edgeID)' has invalid state label")
            }
        }
        guard edge.startTick >= 0, edge.endTick > edge.startTick else {
            throw .invalidRequestStructure(
                details: "cutscene manifest: edge '\(edge.edgeID)' has empty or reversed range [\(edge.startTick), \(edge.endTick))"
            )
        }
        let range = edge.startTick ..< edge.endTick
        guard !range.isEmpty, edge.frameCount == range.count, edge.frameCount > 0, edge.startTick == expectedStartTick else {
            throw .invalidRequestStructure(
                details: "cutscene manifest: edge '\(edge.edgeID)' breaks tick continuity at \(edge.startTick) (expected \(expectedStartTick))"
            )
        }
        try validateIDRFrames(edge.idrFrames, edgeID: edge.edgeID, range: range)
        guard edge.nativeMotionMAE.isFinite, edge.nativeMotionMAE >= 0.0,
              edge.seamErrorL1.isFinite, edge.seamErrorL1 >= 0.0,
              (0 ... CutsceneMotionGatePolicy.maxAllowedRetries).contains(edge.retryCount),
              isValidSHA256Hex(edge.segmentSHA256) else {
            throw .invalidRequestStructure(details: "cutscene manifest: edge '\(edge.edgeID)' has invalid quality metrics or SHA-256")
        }
    }

    static func validateIDRFrames(_ idrFrames: [Int], edgeID: String, range: Range<Int>) throws(BasaltError) {
        guard let first = idrFrames.first, first == range.lowerBound else {
            throw .invalidRequestStructure(details: "cutscene manifest: edge '\(edgeID)' must start with IDR at \(range.lowerBound)")
        }
        var previous = first
        for tick in idrFrames.dropFirst() {
            guard tick > previous, range.contains(tick) else {
                throw .invalidRequestStructure(details: "cutscene manifest: edge '\(edgeID)' has invalid IDR tick \(tick)")
            }
            previous = tick
        }
    }

    static func validatePlanMatch(_ provenance: CutsceneSegmentProvenance, planned: CutscenePlannedSegment) throws(BasaltError) {
        guard !planned.tickRange.isEmpty,
              provenance.frameCount == planned.tickRange.count,
              provenance.edgeID == planned.edgeID,
              provenance.startState == planned.startState,
              provenance.endState == planned.endState,
              provenance.mode == planned.mode,
              provenance.startTick == planned.startTick,
              provenance.endTick == planned.endTick,
              provenance.idrFrames == planned.idrFrames,
              provenance.retryCount < planned.seedSchedule.count,
              provenance.finalSeed == planned.seedSchedule[provenance.retryCount] else {
            throw .invalidRequestStructure(details: "cutscene manifest: edge '\(provenance.edgeID)' mismatches compiled plan")
        }
    }
}

public enum CutsceneSceneManifestStore: Sendable {
    public static let maxManifestBytes = 16 * 1024 * 1024

    public static func encode(_ manifest: SceneManifest, plan: CutsceneTimelinePlan? = nil) throws(BasaltError) -> Data {
        if let plan {
            try CutsceneSceneManifestValidator.validate(manifest, against: plan)
        } else {
            try CutsceneSceneManifestValidator.validate(manifest)
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        do {
            return try encoder.encode(manifest)
        } catch {
            throw .invalidRequestStructure(details: "cutscene manifest: JSON encode failed: \(error.localizedDescription)")
        }
    }

    public static func save(
        _ manifest: SceneManifest,
        named fileName: String = "scene.json",
        in outputDirectory: URL,
        plan: CutsceneTimelinePlan? = nil
    ) throws(BasaltError) -> URL {
        try CutsceneSafeArtifactLayout.validateSafeFileName(fileName)
        guard fileName.hasSuffix(".json") else {
            throw .invalidRequestStructure(details: "cutscene manifest: file name '\(fileName)' must end with .json")
        }
        let data = try encode(manifest, plan: plan)
        return try CutsceneSafeArtifactLayout.writeContainedAtomic(data, named: fileName, in: outputDirectory)
    }

    public static func load(
        from manifestURL: URL,
        plan: CutsceneTimelinePlan? = nil,
        verifySegmentFiles: Bool = false
    ) throws(BasaltError) -> SceneManifest {
        try CutsceneSafeArtifactLayout.validateDirectoryPath(manifestURL.deletingLastPathComponent())
        try CutsceneSafeArtifactLayout.validateSafeFileName(manifestURL.lastPathComponent)
        let raw = try PosixIO.readRegularFile(path: manifestURL.path, maxBytes: maxManifestBytes, allowSymlinks: false)
        let manifest: SceneManifest
        do {
            manifest = try JSONDecoder().decode(SceneManifest.self, from: raw)
        } catch {
            throw .invalidRequestStructure(details: "cutscene manifest: JSON decode failed: \(error.localizedDescription)")
        }
        if let plan {
            try CutsceneSceneManifestValidator.validate(manifest, against: plan)
        } else {
            try CutsceneSceneManifestValidator.validate(manifest)
        }
        if verifySegmentFiles {
            try CutsceneSceneManifestValidator.verifySegmentFiles(manifest, in: manifestURL.deletingLastPathComponent())
        }
        return manifest
    }
}
