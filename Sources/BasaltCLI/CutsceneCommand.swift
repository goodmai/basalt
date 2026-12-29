import ArgumentParser
import BasaltCore
import Foundation

public struct CutsceneUMASummary: Sendable, Codable, Equatable {
    public let profileID: String
    public let hostUMAGiB: Int
    public let strictPhasedTeardown: Bool
    public let maxSafeWorkingSetGiB: Double
    public let effectivePeakGiB: Double
    public let fits: Bool

    enum CodingKeys: String, CodingKey {
        case profileID = "profile_id"
        case hostUMAGiB = "host_uma_gib"
        case strictPhasedTeardown = "strict_phased_teardown"
        case maxSafeWorkingSetGiB = "max_safe_working_set_gib"
        case effectivePeakGiB = "effective_peak_gib"
        case fits
    }

    public init(profile: CutsceneMemoryProfile) {
        self.profileID = profile.id
        self.hostUMAGiB = profile.hostUMAGiB
        self.strictPhasedTeardown = profile.strictPhasedTeardown
        self.maxSafeWorkingSetGiB = profile.maxSafeWorkingSetGiB
        self.effectivePeakGiB = profile.effectivePeakGiB
        self.fits = profile.effectivePeakGiB <= profile.maxSafeWorkingSetGiB
    }
}

public struct CutsceneCLIPlanReport: Sendable, Codable, Equatable {
    public let sceneID: String
    public let composeFile: String
    public let composeVersion: String
    public let outputDirectory: String
    public let manifestFile: String
    public let tileInputOverlapPixels: Int
    public let umaSummary: CutsceneUMASummary
    public let umaProfile: CutsceneMemoryProfile
    public let artifactLayout: CutsceneSafeArtifactLayout
    public let timeline: CutsceneTimelinePlan

    enum CodingKeys: String, CodingKey {
        case sceneID = "scene_id"
        case composeFile = "compose_file"
        case composeVersion = "compose_version"
        case outputDirectory = "output_directory"
        case manifestFile = "manifest_file"
        case tileInputOverlapPixels = "tile_input_overlap_pixels"
        case umaSummary = "uma_summary"
        case umaProfile = "uma_profile"
        case artifactLayout = "artifact_layout"
        case timeline
    }
}

public struct CutsceneCLIVerifyReport: Sendable, Codable, Equatable {
    public let valid: Bool
    public let manifestPath: String
    public let sceneID: String
    public let manifestVersion: Int
    public let timebase: Int
    public let totalFrames: Int
    public let edgeCount: Int
    public let checkedPlan: Bool
    public let checkedFiles: Bool

    enum CodingKeys: String, CodingKey {
        case valid
        case manifestPath = "manifest_path"
        case sceneID = "scene_id"
        case manifestVersion = "manifest_version"
        case timebase
        case totalFrames = "total_frames"
        case edgeCount = "edge_count"
        case checkedPlan = "checked_plan"
        case checkedFiles = "checked_files"
    }
}

public struct CutsceneCommand: AsyncParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "cutscene",
        abstract: "Plan Compose v2.3 cutscene graphs and verify scene.json manifests",
        subcommands: [Plan.self, VerifyManifest.self]
    )

    public init() {}
}

extension CutsceneCommand {
    public struct Plan: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "plan",
            abstract: "Parse a Compose v2.3 cutscene graph, validate bounds, and print the JSON timeline and UMA profile"
        )

        @Argument(help: "Path to a Compose v2.3 YAML file containing cutscene_graph")
        public var composeFile: String

        @Option(name: .customLong("host-uma-gb"), help: "Override host unified memory in GiB")
        public var hostUMAGiB: Int?

        @Flag(name: .long, help: "Disable strict phased teardown when evaluating the UMA budget")
        public var resident: Bool = false

        public init() {}

        public func run() async throws {
            do {
                let report = try Self.buildPlanReport(
                    composePath: composeFile,
                    hostUMAGiB: hostUMAGiB,
                    forceResident: resident
                )
                print(try CutsceneCommand.encodeJSON(report))
            } catch {
                fputs("[cutscene plan] \(error.localizedDescription)\n", stderr)
                throw ExitCode.failure
            }
        }

        public static func buildPlanReport(
            composePath: String,
            hostUMAGiB: Int? = nil,
            forceResident: Bool = false
        ) throws -> CutsceneCLIPlanReport {
            let spec = try CutsceneCommand.loadComposeSpec(at: composePath)
            guard let cutscene = spec.cutsceneGraph else {
                throw BasaltError.invalidRequestStructure(
                    details: "cutscene plan: '\(composePath)' does not declare a cutscene_graph section"
                )
            }
            let profile = CutsceneCommand.resolveMemoryProfile(
                for: spec,
                hostUMAGiB: hostUMAGiB,
                forceResident: forceResident
            )
            let postProcess = CutsceneMasteringSpec.PostProcessConfig(
                temporalDenoiseStrength: cutscene.mastering.temporalDenoise == "hqdn3d_metal" ? 1.5 : 0.0,
                filmGrainStrength: cutscene.mastering.filmGrain == "35mm_subtle" ? 0.015 : 0.0
            )
            let graph = try cutscene.sceneGraph(sceneID: spec.name, memoryProfile: profile, postProcess: postProcess)
            let timeline = try CutsceneGraphValidator.planTimeline(graph)
            let layout = try CutsceneSafeArtifactLayout(spec: graph, manifestFileName: cutscene.mastering.manifest)
            let inputOverlap = try graph.mastering.inputTileOverlapPixels()
            return CutsceneCLIPlanReport(
                sceneID: graph.sceneID,
                composeFile: composePath,
                composeVersion: "\(spec.version).\(spec.schemaMinorVersion)",
                outputDirectory: graph.outputDirectory,
                manifestFile: cutscene.mastering.manifest,
                tileInputOverlapPixels: inputOverlap,
                umaSummary: CutsceneUMASummary(profile: profile),
                umaProfile: profile,
                artifactLayout: layout,
                timeline: timeline
            )
        }
    }
}

extension CutsceneCommand {
    public struct VerifyManifest: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "verify-manifest",
            abstract: "Safely load scene.json and verify non-empty ranges, tick continuity, SHA-256 digests, and optional plan alignment"
        )

        @Argument(help: "Path to a scene.json manifest file")
        public var manifestPath: String

        @Option(name: .long, help: "Optional Compose v2.3 YAML file to verify plan-to-manifest continuity")
        public var compose: String?

        @Option(name: .customLong("host-uma-gb"), help: "Host unified memory in GiB when checking against --compose")
        public var hostUMAGiB: Int?

        @Flag(name: .long, help: "Verify that every numbered edge_NNN.mp4 file exists and matches its SHA-256")
        public var checkFiles: Bool = false

        public init() {}

        public func run() async throws {
            do {
                let report = try Self.verify(
                    manifestPath: manifestPath,
                    composePath: compose,
                    hostUMAGiB: hostUMAGiB,
                    checkFiles: checkFiles
                )
                print(try CutsceneCommand.encodeJSON(report))
            } catch {
                fputs("[cutscene verify-manifest] \(error.localizedDescription)\n", stderr)
                throw ExitCode.failure
            }
        }

        public static func verify(
            manifestPath: String,
            composePath: String? = nil,
            hostUMAGiB: Int? = nil,
            checkFiles: Bool = false
        ) throws -> CutsceneCLIVerifyReport {
            let expanded = (manifestPath as NSString).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded)
            let expectedPlan: CutsceneTimelinePlan?
            if let composePath {
                expectedPlan = try Plan.buildPlanReport(
                    composePath: composePath,
                    hostUMAGiB: hostUMAGiB,
                    forceResident: false
                ).timeline
            } else {
                expectedPlan = nil
            }
            let manifest = try CutsceneSceneManifestStore.load(
                from: url,
                plan: expectedPlan,
                verifySegmentFiles: checkFiles
            )
            return CutsceneCLIVerifyReport(
                valid: true,
                manifestPath: url.path,
                sceneID: manifest.sceneID,
                manifestVersion: manifest.manifestVersion,
                timebase: manifest.timebase,
                totalFrames: manifest.totalFrames,
                edgeCount: manifest.edges.count,
                checkedPlan: expectedPlan != nil,
                checkedFiles: checkFiles
            )
        }
    }
}

private extension CutsceneCommand {
    static func loadComposeSpec(at reference: String) throws -> ComposeSpec {
        if let bundled = ComposeFile.bundled[reference] {
            return try ComposeFile.parse(bundled, file: "\(reference) (bundled)", context: .machine)
        }
        let expanded = (reference as NSString).expandingTildeInPath
        let data = try PosixIO.readRegularFile(
            path: expanded,
            maxBytes: ServeConfigFile.maxBytes,
            allowSymlinks: false
        )
        let yaml = String(decoding: data, as: UTF8.self)
        return try ComposeFile.parse(yaml, file: expanded, context: ComposeContext.machine.with(base: expanded))
    }

    static func resolveMemoryProfile(
        for spec: ComposeSpec,
        hostUMAGiB: Int?,
        forceResident: Bool
    ) -> CutsceneMemoryProfile {
        if let preset = ComposeProfileCatalog.cutsceneVideoPresets.first(where: { $0.id == spec.name }) {
            let host = hostUMAGiB ?? preset.minMemoryGB
            let phased = !forceResident && spec.memory != .resident
            let peak = preset.estimatedPeakGB
            let stages: [String: Double] = phased
                ? [
                    "master_t2i": (peak * 0.55 * 10.0).rounded() / 10.0,
                    "reference_edit": (peak * 0.65 * 10.0).rounded() / 10.0,
                    "video_dit": peak,
                    "rife_interp": 2.0,
                    "tiled_upscaler": 3.0,
                ]
                : ["resident_stack": peak]
            return CutsceneMemoryProfile(
                id: preset.id,
                hostUMAGiB: host,
                strictPhasedTeardown: phased,
                stagePeakGiB: stages,
                transitionHeadroomGiB: phased ? 1.0 : 0.0
            )
        }
        var fallback = CutsceneMemoryProfile.default64GB
        if let hostUMAGiB { fallback.hostUMAGiB = hostUMAGiB }
        if forceResident || spec.memory == .resident { fallback.strictPhasedTeardown = false }
        return fallback
    }

    static func encodeJSON<T: Encodable>(_ value: T) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        let data = try encoder.encode(value)
        return String(decoding: data, as: UTF8.self)
    }
}
