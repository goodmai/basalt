import Foundation

public struct CutsceneVideoComposePreset: Sendable, Equatable, Codable, Identifiable {
    public struct Budget: Sendable, Equatable, Codable {
        public let id: String
        public let tier: ComposeMemoryTier
        public let title: String
        public let memoryMode: PipelineMemory
        public let executionMode: VideoExecutionMode
        public let estimatedPeakGB: Double

        public init(
            id: String,
            tier: ComposeMemoryTier,
            title: String,
            memoryMode: PipelineMemory,
            executionMode: VideoExecutionMode,
            estimatedPeakGB: Double
        ) {
            self.id = id
            self.tier = tier
            self.title = title
            self.memoryMode = memoryMode
            self.executionMode = executionMode
            self.estimatedPeakGB = estimatedPeakGB
        }
    }

    public struct VideoSchedule: Sendable, Equatable, Codable {
        public let frames: Int
        public let fps: Int
        public let vaeTiling: Bool
        public let imageSteps: Int
        public let imageSize: String
        public let teacacheThreshold: Double

        public init(
            frames: Int,
            fps: Int,
            vaeTiling: Bool,
            imageSteps: Int,
            imageSize: String,
            teacacheThreshold: Double
        ) {
            self.frames = frames
            self.fps = fps
            self.vaeTiling = vaeTiling
            self.imageSteps = imageSteps
            self.imageSize = imageSize
            self.teacacheThreshold = teacacheThreshold
        }
    }

    public struct Models: Sendable, Equatable, Codable {
        public let director: String
        public let masterT2I: String
        public let referenceEdit: String
        public let videoFLF2V: String
        public let vae: String
        public let upscaler: String

        public init(
            director: String,
            masterT2I: String,
            referenceEdit: String,
            videoFLF2V: String,
            vae: String,
            upscaler: String
        ) {
            self.director = director
            self.masterT2I = masterT2I
            self.referenceEdit = referenceEdit
            self.videoFLF2V = videoFLF2V
            self.vae = vae
            self.upscaler = upscaler
        }
    }

    public struct StageQuants: Sendable, Equatable, Codable {
        public let imageMaster: String
        public let referenceEdit: String
        public let videoFLF2V: String
        public let postProcessPrecision: String

        public init(
            imageMaster: String,
            referenceEdit: String,
            videoFLF2V: String,
            postProcessPrecision: String = "dense:f16"
        ) {
            self.imageMaster = imageMaster
            self.referenceEdit = referenceEdit
            self.videoFLF2V = videoFLF2V
            self.postProcessPrecision = postProcessPrecision
        }

        public var allSpecs: [String] {
            [imageMaster, referenceEdit, videoFLF2V, postProcessPrecision]
        }
    }

    public struct VideoToolboxPolicy: Sendable, Equatable, Codable {
        public let codec: VideoCodecKind
        public let bFrames: Int
        public let gopSize: Int

        public init(codec: VideoCodecKind, bFrames: Int = 0, gopSize: Int = 15) {
            self.codec = codec
            self.bFrames = bFrames
            self.gopSize = gopSize
        }
    }

    public struct MasteringPolicy: Sendable, Equatable, Codable {
        public let rifeFactor: Int
        public let rifeEnsemble: Bool
        public let upscaleFactor: Int
        public let tileGrid: String
        public let targetResolution: Int
        public let videoToolbox: VideoToolboxPolicy

        public init(
            rifeFactor: Int = 2,
            rifeEnsemble: Bool,
            upscaleFactor: Int = 4,
            tileGrid: String = "2x2",
            targetResolution: Int,
            videoToolbox: VideoToolboxPolicy
        ) {
            self.rifeFactor = rifeFactor
            self.rifeEnsemble = rifeEnsemble
            self.upscaleFactor = upscaleFactor
            self.tileGrid = tileGrid
            self.targetResolution = targetResolution
            self.videoToolbox = videoToolbox
        }
    }

    public let budget: Budget
    public let schedule: VideoSchedule
    public let models: Models
    public let quants: StageQuants
    public let mastering: MasteringPolicy
    public let badges: [String]
    public let yaml: String

    public var id: String { budget.id }
    public var tier: ComposeMemoryTier { budget.tier }
    public var minMemoryGB: Int { budget.tier.minimumRecommendedGB }
    public var title: String { budget.title }
    public var memoryMode: PipelineMemory { budget.memoryMode }
    public var executionMode: VideoExecutionMode { budget.executionMode }
    public var estimatedPeakGB: Double { budget.estimatedPeakGB }
    public var frames: Int { schedule.frames }
    public var fps: Int { schedule.fps }
    public var vaeTiling: Bool { schedule.vaeTiling }

    public init(
        budget: Budget,
        schedule: VideoSchedule,
        models: Models,
        quants: StageQuants,
        mastering: MasteringPolicy,
        badges: [String]
    ) {
        self.budget = budget
        self.schedule = schedule
        self.models = models
        self.quants = quants
        self.mastering = mastering
        self.badges = badges
        self.yaml = Self.renderYAML(
            budget: budget,
            schedule: schedule,
            models: models,
            targetResolution: mastering.targetResolution
        )
    }
}

extension CutsceneVideoComposePreset {
    public var specialist: V22ComposeSpecialist {
        V22ComposeSpecialist(
            id: id,
            tier: tier,
            archetype: .videoStudio,
            primaryModel: models.videoFLF2V,
            estimatedPeakGB: estimatedPeakGB,
            badges: badges,
            yaml: yaml
        )
    }

    static func renderModels(version: String, budget: Budget, models: Models) -> String {
        let resident = budget.memoryMode == .resident
        let directorKeep = resident ? "\n    keep: resident" : ""
        let sidecarKeep = resident ? "    keep: resident" : "    keep: on-demand\n    idle_unload: 120s"
        return """
            version: "\(version)"
            name: \(budget.id)
            memory: \(budget.memoryMode.rawValue)
            models:
              director:
                source: \(models.director)\(directorKeep)
              master_t2i:
                source: \(models.masterT2I)
            \(sidecarKeep)
              reference_edit:
                source: \(models.referenceEdit)
            \(sidecarKeep)
              video_flf2v:
                source: \(models.videoFLF2V)
            \(sidecarKeep)
              vae:
                source: \(models.vae)
            \(sidecarKeep)
              upscaler:
                source: \(models.upscaler)
            \(sidecarKeep)
            """
    }

    private static func renderYAML(
        budget: Budget,
        schedule: VideoSchedule,
        models: Models,
        targetResolution: Int
    ) -> String {
        """
            \(renderModels(version: "2.2", budget: budget, models: models))
            video:
              model: video_flf2v
              vae_tiling: \(schedule.vaeTiling ? "true" : "false")
              sta_sparse: true
              fps: \(schedule.fps)
              frames: \(schedule.frames)
            pipeline:
              answer: director
              imagine:
                chain: [master_t2i, reference_edit]
                upsample_via: director
                decoder_via: vae
                kv_cache_references: true
                steps: \(schedule.imageSteps)
                size: \(schedule.imageSize)
                format: png
                teacache_threshold: \(schedule.teacacheThreshold)
                on_gpu_busy: queue
                upscale:
                  model: upscaler
                  steps: 1
                  target_resolution: \(targetResolution)
            """
    }
}

extension ComposeProfileCatalog {
    public static let cutsceneVideoPresets: [CutsceneVideoComposePreset] = [
        makeCutscene16GBEdge(),
        makeCutscene24GBBalanced(),
        makeCutscene48GBStudio(),
        makeCutscene96GBMaster(),
        makeCutsceneWan22Compat(),
    ]

    public static let cutsceneVideoProfiles: [V22ComposeSpecialist] =
        cutsceneVideoPresets.map(\.specialist)

    public static var cutsceneVideoYAML: [String: String] {
        Dictionary(uniqueKeysWithValues: cutsceneVideoPresets.map { ($0.id, $0.yaml) })
    }

    private static func makeCutscene16GBEdge() -> CutsceneVideoComposePreset {
        CutsceneVideoComposePreset(
            budget: .init(
                id: "cutscene-16gb-edge",
                tier: .gb16,
                title: "Cutscene 5-Stage Edge (16 GB)",
                memoryMode: .sequential,
                executionMode: .strictPhasedTeardown,
                estimatedPeakGB: 11.4
            ),
            schedule: .init(
                frames: 49,
                fps: 30,
                vaeTiling: true,
                imageSteps: 8,
                imageSize: "1344x768",
                teacacheThreshold: 0.14
            ),
            models: .init(
                director: "mlx-community/Qwen3.5-4B-4bit",
                masterT2I: "goodmai/FLUX.3-klein-MACaQ-4bit-Affine-MLX",
                referenceEdit: "goodmai/FLUX.2-klein-4B-Edit-MACaQ-4bit-Affine-MLX",
                videoFLF2V: "goodmai/Kandinsky-6.0-3B-Lite-MACaQ-4bit-Affine-MLX",
                vae: "black-forest-labs/FLUX.2-small-decoder",
                upscaler: "basalt-native/4x-ultrasharp-fp16-mlx"
            ),
            quants: .init(
                imageMaster: "macaq:affine:4:64",
                referenceEdit: "macaq:affine:4:64",
                videoFLF2V: "macaq:affine:4:64"
            ),
            mastering: .init(
                rifeEnsemble: false,
                targetResolution: 1920,
                videoToolbox: .init(codec: .h264)
            ),
            badges: ["5-Stage Cutscene", "Phased 16 GB", "RIFE 2x + 4x"]
        )
    }

    private static func makeCutscene24GBBalanced() -> CutsceneVideoComposePreset {
        CutsceneVideoComposePreset(
            budget: .init(
                id: "cutscene-24gb-balanced",
                tier: .gb24,
                title: "Cutscene 5-Stage Balanced (24 GB)",
                memoryMode: .sequential,
                executionMode: .strictPhasedTeardown,
                estimatedPeakGB: 16.4
            ),
            schedule: .init(
                frames: 81,
                fps: 30,
                vaeTiling: true,
                imageSteps: 16,
                imageSize: "1344x768",
                teacacheThreshold: 0.12
            ),
            models: .init(
                director: "goodmai/gemma-4-12B-it-PV-MACaQ-4bit-MXFP4-MLX",
                masterT2I: "goodmai/FLUX.3-klein-MXFP6-E3M2-MLX",
                referenceEdit: "goodmai/FLUX.2-Kontext-MACaQ-MXFP4-MLX",
                videoFLF2V: "goodmai/LTX-2.5-22B-Distilled-PV-MACaQ-MXFP4-MLX",
                vae: "unsloth/FLUX.2-VAE",
                upscaler: "basalt-native/4x-ultrasharp-fp16-mlx"
            ),
            quants: .init(
                imageMaster: "mxfp6:e3m2",
                referenceEdit: "macaq:mxfp4",
                videoFLF2V: "macaq:mxfp4"
            ),
            mastering: .init(
                rifeEnsemble: true,
                targetResolution: 1920,
                videoToolbox: .init(codec: .h264)
            ),
            badges: ["5-Stage Cutscene", "LTX-2.5 FLF2V", "RIFE 2x + 4x"]
        )
    }
}

extension ComposeProfileCatalog {
    private static func makeCutscene48GBStudio() -> CutsceneVideoComposePreset {
        CutsceneVideoComposePreset(
            budget: .init(
                id: "cutscene-48gb-studio",
                tier: .gb48,
                title: "Cutscene 5-Stage Studio (48 GB)",
                memoryMode: .auto,
                executionMode: .hybridPhasedDiT,
                estimatedPeakGB: 28.4
            ),
            schedule: .init(
                frames: 81,
                fps: 30,
                vaeTiling: true,
                imageSteps: 28,
                imageSize: "1344x768",
                teacacheThreshold: 0.1
            ),
            models: .init(
                director: "goodmai/gemma-4-26B-A4B-it-qat-4bit",
                masterT2I: "goodmai/FLUX.3-klein-base-MXFP6-E3M2-MLX",
                referenceEdit: "goodmai/FLUX.2-Kontext-MXFP6-E3M2-MLX",
                videoFLF2V: "goodmai/Wan2.2-A14B-PV-MACaQ-MXFP4-MLX",
                vae: "Felldude/FLUX.2-HDR-VAE",
                upscaler: "basalt-native/4x-ultrasharp-fp16-mlx"
            ),
            quants: .init(
                imageMaster: "mxfp6:e3m2",
                referenceEdit: "mxfp6:e3m2",
                videoFLF2V: "macaq:mxfp4"
            ),
            mastering: .init(
                rifeEnsemble: true,
                targetResolution: 2160,
                videoToolbox: .init(codec: .hevc)
            ),
            badges: ["5-Stage Cutscene", "Wan 2.2 / LTX-2.5", "HEVC 4K"]
        )
    }

    private static func makeCutscene96GBMaster() -> CutsceneVideoComposePreset {
        CutsceneVideoComposePreset(
            budget: .init(
                id: "cutscene-96gb-master",
                tier: .gb96,
                title: "Cutscene 5-Stage Resident Master (96 GB)",
                memoryMode: .resident,
                executionMode: .resident,
                estimatedPeakGB: 71.5
            ),
            schedule: .init(
                frames: 121,
                fps: 30,
                vaeTiling: false,
                imageSteps: 36,
                imageSize: "1344x768",
                teacacheThreshold: 0.0
            ),
            models: .init(
                director: "goodmai/Qwen3.6-35B-A3B-8bit",
                masterT2I: "goodmai/FLUX.3-klein-base-FP8-E4M3-MLX",
                referenceEdit: "goodmai/FLUX.2-Kontext-FP8-E4M3-MLX",
                videoFLF2V: "goodmai/LTX-2.5-22B-Dev-FP8-E4M3-MLX",
                vae: "Felldude/FLUX.2-HDR-VAE",
                upscaler: "basalt-native/4x-ultrasharp-fp16-mlx"
            ),
            quants: .init(
                imageMaster: "fp8:e4m3",
                referenceEdit: "fp8:e4m3",
                videoFLF2V: "fp8:e4m3"
            ),
            mastering: .init(
                rifeEnsemble: true,
                targetResolution: 3840,
                videoToolbox: .init(codec: .hevc)
            ),
            badges: ["5-Stage Cutscene", "Resident 96 GB", "FP8 Master"]
        )
    }

    private static func makeCutsceneWan22Compat() -> CutsceneVideoComposePreset {
        CutsceneVideoComposePreset(
            budget: .init(
                id: "cutscene-wan22-compat",
                tier: .gb48,
                title: "Cutscene Wan 2.2 14B LightX2V Compat (48 GB)",
                memoryMode: .auto,
                executionMode: .hybridPhasedDiT,
                estimatedPeakGB: 31.2
            ),
            schedule: .init(
                frames: 81,
                fps: 30,
                vaeTiling: true,
                imageSteps: 24,
                imageSize: "1344x768",
                teacacheThreshold: 0.1
            ),
            models: .init(
                director: "goodmai/gemma-4-26B-A4B-it-qat-4bit",
                masterT2I: "goodmai/FLUX.1-dev-MXFP6-E3M2-MLX",
                referenceEdit: "goodmai/FLUX.1-Kontext-MXFP6-E3M2-MLX",
                videoFLF2V: "goodmai/Wan2.2-A14B-LightX2V-PV-MACaQ-MXFP4-MLX",
                vae: "unsloth/FLUX.2-VAE",
                upscaler: "basalt-native/4x-ultrasharp-fp16-mlx"
            ),
            quants: .init(
                imageMaster: "mxfp6:e3m2",
                referenceEdit: "mxfp6:e3m2",
                videoFLF2V: "macaq:mxfp4"
            ),
            mastering: .init(
                rifeEnsemble: true,
                targetResolution: 1920,
                videoToolbox: .init(codec: .h264)
            ),
            badges: ["Wan 2.2 14B", "LightX2V 8-Step", "FLF2V Compat"]
        )
    }
}
