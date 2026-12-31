import Foundation

public enum CutsceneHardwareTier: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case unified24GB = "24gb"
    case unified36GB = "36gb"
    case unified64GBPlus = "64gb+"

    public var hostUMAGiB: Int {
        switch self {
        case .unified24GB: 24
        case .unified36GB: 36
        case .unified64GBPlus: 64
        }
    }

    public var composeMemoryTier: ComposeMemoryTier {
        switch self {
        case .unified24GB: .gb24
        case .unified36GB: .gb36
        case .unified64GBPlus: .gb64
        }
    }

    public var safeWorkingSetGiB: Double {
        Double(hostUMAGiB) * CutsceneMemoryProfile.safeUMAFraction
    }

    public var displayName: String {
        switch self {
        case .unified24GB: "Apple Silicon 24 GB Unified"
        case .unified36GB: "Apple Silicon 36 GB Unified"
        case .unified64GBPlus: "Apple Silicon 64 GB+ Unified"
        }
    }

    public static func select(forHostUMAGiB ramGB: Int) -> CutsceneHardwareTier {
        switch ramGB {
        case ..<32: .unified24GB
        case 32 ..< 56: .unified36GB
        default: .unified64GBPlus
        }
    }
}

public struct CutsceneHardwareProfile: Sendable, Codable, Equatable, Hashable, Identifiable {
    public let id, title: String
    public let tier: CutsceneHardwareTier
    public let memory: MemorySpec
    public let models: StageModels
    public let render: RenderSpec

    public var hostUMAGiB: Int { memory.hostUMAGiB }
    public var effectivePeakGiB: Double { memoryProfile.effectivePeakGiB }
    public var maxSafeWorkingSetGiB: Double { memoryProfile.maxSafeWorkingSetGiB }
    public var fitsHostUMA: Bool { effectivePeakGiB <= maxSafeWorkingSetGiB }

    public var memoryProfile: CutsceneMemoryProfile {
        CutsceneMemoryProfile(
            id: id,
            hostUMAGiB: memory.hostUMAGiB,
            strictPhasedTeardown: memory.strictPhasedTeardown,
            stagePeakGiB: memory.stagePeakGiB,
            transitionHeadroomGiB: memory.transitionHeadroomGiB
        )
    }

    public init(id: String, tier: CutsceneHardwareTier, title: String, memory: MemorySpec, models: StageModels, render: RenderSpec) {
        (self.id, self.tier, self.title, self.memory, self.models, self.render) = (id, tier, title, memory, models, render)
    }
}

extension CutsceneHardwareProfile {
    public struct MemorySpec: Sendable, Codable, Equatable, Hashable {
        public let hostUMAGiB: Int
        public let executionMode: VideoExecutionMode
        public let memoryMode: PipelineMemory
        public let strictPhasedTeardown: Bool
        public let stagePeakGiB: [String: Double]
        public let transitionHeadroomGiB: Double

        public init(hostUMAGiB: Int, executionMode: VideoExecutionMode, memoryMode: PipelineMemory, strictPhasedTeardown: Bool, stagePeakGiB: [String: Double], transitionHeadroomGiB: Double) {
            (self.hostUMAGiB, self.executionMode, self.memoryMode, self.strictPhasedTeardown, self.stagePeakGiB, self.transitionHeadroomGiB) = (hostUMAGiB, executionMode, memoryMode, strictPhasedTeardown, stagePeakGiB, transitionHeadroomGiB)
        }
    }

    public struct ImageModels: Sendable, Codable, Equatable, Hashable {
        public let directorModel, t2iModel, t2iQuant, vaeModel, kontextModel, kontextQuant: String

        public init(directorModel: String, t2iModel: String, t2iQuant: String, vaeModel: String, kontextModel: String, kontextQuant: String) {
            (self.directorModel, self.t2iModel, self.t2iQuant, self.vaeModel, self.kontextModel, self.kontextQuant) = (directorModel, t2iModel, t2iQuant, vaeModel, kontextModel, kontextQuant)
        }
    }

    public struct VideoModels: Sendable, Codable, Equatable, Hashable {
        public let highNoiseModel, lowNoiseModel, videoQuant, loraModel, interpolatorModel, upscalerModel: String

        public init(highNoiseModel: String, lowNoiseModel: String, videoQuant: String, loraModel: String, interpolatorModel: String, upscalerModel: String) {
            (self.highNoiseModel, self.lowNoiseModel, self.videoQuant, self.loraModel, self.interpolatorModel, self.upscalerModel) = (highNoiseModel, lowNoiseModel, videoQuant, loraModel, interpolatorModel, upscalerModel)
        }
    }

    public struct StageModels: Sendable, Codable, Equatable, Hashable {
        public let image: ImageModels
        public let video: VideoModels
        public let codec: String

        public var quantSpecs: [String] { [image.t2iQuant, image.kontextQuant, video.videoQuant] }

        public init(image: ImageModels, video: VideoModels, codec: String) {
            (self.image, self.video, self.codec) = (image, video, codec)
        }
    }

    public struct RenderSpec: Sendable, Codable, Equatable, Hashable {
        public let t2iSteps, tileRows, tileCols: Int
        public let vaeDecodeTiled: Bool
        public let outputDimensions: VideoDimensions
        public let codecProfile: String

        public init(t2iSteps: Int, vaeDecodeTiled: Bool, tileRows: Int, tileCols: Int, outputDimensions: VideoDimensions, codecProfile: String) {
            (self.t2iSteps, self.vaeDecodeTiled, self.tileRows, self.tileCols, self.outputDimensions, self.codecProfile) = (t2iSteps, vaeDecodeTiled, tileRows, tileCols, outputDimensions, codecProfile)
        }
    }
}

extension CutsceneHardwareProfile {
    public func buildPipelineConfig(
        sceneID: String = "cutscene_sail_weather_v1",
        outputDirectory: String = "scenes/cutscene_graph"
    ) throws(BasaltError) -> CutscenePipelineConfig {
        let stages = CutscenePipelineConfig.Stages(
            stage1: makeStage1Config(),
            stage2: CutscenePipelineConfig.Stage2LogoOverlay(inpaintModelID: models.image.t2iModel),
            stage3: CutscenePipelineConfig.Stage3WeatherKeyframes(modelID: models.image.kontextModel),
            stage4: makeStage4Config(),
            stage5: makeStage5Config()
        )
        let config = CutscenePipelineConfig(sceneID: sceneID, outputDirectory: outputDirectory, hardwareProfileID: id, stages: stages)
        return try config.validated()
    }

    public func renderYAML(
        sceneID: String = "cutscene_sail_weather_v1",
        outputDirectory: String = "scenes/cutscene_graph"
    ) -> String {
        "\(renderModelsYAML(sceneID: sceneID))\n\(renderCutsceneGraphYAML(outputDirectory: outputDirectory))"
    }

    public func renderJSON(
        sceneID: String = "cutscene_sail_weather_v1",
        outputDirectory: String = "scenes/cutscene_graph"
    ) throws(BasaltError) -> Data {
        let config = try buildPipelineConfig(sceneID: sceneID, outputDirectory: outputDirectory)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        do { return try encoder.encode(config) }
        catch { throw .invalidRequestStructure(details: "cutscene profile JSON encode failed: \(error.localizedDescription)") }
    }

    private func makeStage1Config() -> CutscenePipelineConfig.Stage1BasePhoto {
        CutscenePipelineConfig.Stage1BasePhoto(modelID: models.image.t2iModel, vaeID: models.image.vaeModel, steps: render.t2iSteps)
    }

    private func makeStage4Config() -> CutscenePipelineConfig.Stage4VideoSegments {
        let stage4Models = CutscenePipelineConfig.Stage4VideoSegments.Models(
            highNoiseModelID: models.video.highNoiseModel,
            lowNoiseModelID: models.video.lowNoiseModel,
            loraID: models.video.loraModel,
            interpolatorModelID: models.video.interpolatorModel,
            steps: 8,
            vaeDecodeTiled: render.vaeDecodeTiled
        )
        return CutscenePipelineConfig.Stage4VideoSegments(models: stage4Models)
    }

    private func makeStage5Config() -> CutscenePipelineConfig.Stage5Mastering {
        let tiles = CutscenePipelineConfig.Stage5Mastering.TileSpec(
            upscalerModelID: models.video.upscalerModel,
            upscaleFactor: 4,
            tileRows: render.tileRows,
            tileCols: render.tileCols,
            inputOverlapPixels: 16,
            downscaleFilter: "area"
        )
        let post = CutscenePipelineConfig.Stage5Mastering.PostAndCodec(
            temporalDenoiseStrength: 1.5,
            filmGrainStrength: 0.015,
            codec: models.codec,
            codecProfile: render.codecProfile,
            gopSize: 15,
            bFrames: 0
        )
        return CutscenePipelineConfig.Stage5Mastering(tiles: tiles, outputDimensions: render.outputDimensions, postAndCodec: post)
    }

    private func renderModelsYAML(sceneID: String) -> String {
        let keep = memory.memoryMode == .resident ? "resident" : "on-demand"
        return """
            version: "2.3"
            name: \(sceneID)
            memory: \(memory.memoryMode.rawValue)
            models:
              director:
                source: \(models.image.directorModel)
              master_t2i:
                source: \(models.image.t2iModel)
                keep: \(keep)
              reference_edit:
                source: \(models.image.kontextModel)
                keep: \(keep)
              video_flf2v:
                source: \(models.video.highNoiseModel)
                keep: \(keep)
              vae:
                source: \(models.image.vaeModel)
                keep: \(keep)
              upscaler:
                source: \(models.video.upscalerModel)
                keep: \(keep)
              interpolator:
                source: \(models.video.interpolatorModel)
                keep: \(keep)
            """
    }

    private func renderCutsceneGraphYAML(outputDirectory: String) -> String {
        let downscale = render.outputDimensions.width > 1_920 ? "area_2160p" : "area_1080p"
        return """
            cutscene_graph:
              output_dir: \(outputDirectory)
              stage1_master:
                model: master_t2i
                vae: vae
                size: 1344x768
                steps: \(render.t2iSteps)
              stage2_overlay_inpaint:
                enabled: true
                blend: multiply
                warp: parabolic_surface
                inpaint_model: master_t2i
                denoise: 0.28
              stage3_keyframes:
                model: reference_edit
                reference_mode: reference_latent
                states: [sunny, golden, night, storm]
                lock_camera_and_mask: true
              stage4_segments:
                model: video_flf2v
                lora: \(models.video.loraModel)
                size: 1280x720
                frames: 81
                steps: 8
                vae_tiling: \(render.vaeDecodeTiled)
                sta_sparse: true
                modes:
                  loop: flf2v_self
                  transition: flf2v_ab
                  chaotic_states: [storm]
                  chaotic_mode: i2v_xfade
                interpolate:
                  model: interpolator
                  factor: 2
                  ensemble: true
                  target_fps: 30
                quality_gate:
                  metric: roi_motion_mae
                  min_mae: 0.012
                  max_mae: 0.18
                  max_retries: 3
                  seed_stride: 1009
              stage5_mastering:
                upscaler: upscaler
                tile_grid: \(render.tileRows)x\(render.tileCols)
                downscale: \(downscale)
                temporal_denoise: hqdn3d_metal
                film_grain: 35mm_subtle
                codec: \(models.codec)
                b_frames: 0
                gop_size: 15
                lossless_concat: true
                manifest: scene.json
            """
    }
}

public enum CutsceneGraphProfiles: Sendable {
    public static let profile24GB = makeProfile24GB()
    public static let profile36GB = makeProfile36GB()
    public static let profile64GBPlus = makeProfile64GBPlus()
    public static let all: [CutsceneHardwareProfile] = [profile24GB, profile36GB, profile64GBPlus]

    public static func profile(for tier: CutsceneHardwareTier) -> CutsceneHardwareProfile {
        switch tier {
        case .unified24GB: profile24GB
        case .unified36GB: profile36GB
        case .unified64GBPlus: profile64GBPlus
        }
    }

    public static func recommended(forHostUMAGiB ramGB: Int) -> CutsceneHardwareProfile {
        profile(for: CutsceneHardwareTier.select(forHostUMAGiB: ramGB))
    }

    public static func profile(id: String) -> CutsceneHardwareProfile? {
        all.first { $0.id == id }
    }

    private static func makeProfile24GB() -> CutsceneHardwareProfile {
        let memory = CutsceneHardwareProfile.MemorySpec(
            hostUMAGiB: 24,
            executionMode: .strictPhasedTeardown,
            memoryMode: .sequential,
            strictPhasedTeardown: true,
            stagePeakGiB: ["stage1_t2i": 9.2, "stage2_inpaint": 9.6, "stage3_kontext": 10.4, "stage4_video_dit": 15.8, "stage4_rife_interp": 2.4, "stage5_tiled_upscale": 3.6],
            transitionHeadroomGiB: 1.5
        )
        let image = CutsceneHardwareProfile.ImageModels(
            directorModel: "mlx-community/Qwen3.5-4B-4bit",
            t2iModel: "goodmai/FLUX.2-klein-4B-MACaQ-4bit-Affine-MLX",
            t2iQuant: "macaq:affine:4:64",
            vaeModel: "unsloth/FLUX.2-VAE",
            kontextModel: "goodmai/FLUX.1-Kontext-dev-MACaQ-4bit-Affine-MLX",
            kontextQuant: "macaq:affine:4:64"
        )
        let video = CutsceneHardwareProfile.VideoModels(
            highNoiseModel: "goodmai/LTX-2.5-22B-Distilled-PV-MACaQ-MXFP4-MLX",
            lowNoiseModel: "goodmai/LTX-2.5-22B-Distilled-PV-MACaQ-MXFP4-MLX",
            videoQuant: "macaq:mxfp4",
            loraModel: "lightx2v/LightX2V-8step-LoRA",
            interpolatorModel: "basalt-native/rife-4.9-fp16-mlx",
            upscalerModel: "basalt-native/4x-ultrasharp-fp16-mlx"
        )
        let models = CutsceneHardwareProfile.StageModels(image: image, video: video, codec: "h264_videotoolbox_high")
        let render = CutsceneHardwareProfile.RenderSpec(t2iSteps: 16, vaeDecodeTiled: true, tileRows: 2, tileCols: 2, outputDimensions: VideoDimensions(width: 1_920, height: 1_080), codecProfile: "high")
        return CutsceneHardwareProfile(id: "cutscene-graph-24gb", tier: .unified24GB, title: "5-Stage Cutscene Graph (24 GB Unified Phased)", memory: memory, models: models, render: render)
    }

    private static func makeProfile36GB() -> CutsceneHardwareProfile {
        let memory = CutsceneHardwareProfile.MemorySpec(
            hostUMAGiB: 36,
            executionMode: .strictPhasedTeardown,
            memoryMode: .sequential,
            strictPhasedTeardown: true,
            stagePeakGiB: ["stage1_t2i": 12.6, "stage2_inpaint": 13.0, "stage3_kontext": 14.2, "stage4_video_dit": 22.8, "stage4_rife_interp": 2.8, "stage5_tiled_upscale": 4.4],
            transitionHeadroomGiB: 2.0
        )
        let image = CutsceneHardwareProfile.ImageModels(
            directorModel: "goodmai/gemma-4-12B-it-PV-MACaQ-4bit-MXFP4-MLX",
            t2iModel: "goodmai/FLUX.1-Krea-dev-MXFP6-E3M2-MLX",
            t2iQuant: "mxfp6:e3m2",
            vaeModel: "unsloth/FLUX.2-VAE",
            kontextModel: "goodmai/FLUX.1-Kontext-dev-MXFP6-E3M2-MLX",
            kontextQuant: "mxfp6:e3m2"
        )
        let video = CutsceneHardwareProfile.VideoModels(
            highNoiseModel: "goodmai/Wan2.2-14B-High-PV-MACaQ-MXFP4-MLX",
            lowNoiseModel: "goodmai/Wan2.2-14B-Low-PV-MACaQ-MXFP4-MLX",
            videoQuant: "macaq:mxfp4",
            loraModel: "lightx2v/Wan2.2-LightX2V-8step-LoRA",
            interpolatorModel: "basalt-native/rife-4.9-fp16-mlx",
            upscalerModel: "basalt-native/4x-ultrasharp-fp16-mlx"
        )
        let models = CutsceneHardwareProfile.StageModels(image: image, video: video, codec: "h264_videotoolbox_high")
        let render = CutsceneHardwareProfile.RenderSpec(t2iSteps: 24, vaeDecodeTiled: true, tileRows: 2, tileCols: 2, outputDimensions: VideoDimensions(width: 1_920, height: 1_080), codecProfile: "high")
        return CutsceneHardwareProfile(id: "cutscene-graph-36gb", tier: .unified36GB, title: "5-Stage Cutscene Graph (36 GB Unified Pro)", memory: memory, models: models, render: render)
    }

    private static func makeProfile64GBPlus() -> CutsceneHardwareProfile {
        let memory = CutsceneHardwareProfile.MemorySpec(
            hostUMAGiB: 64,
            executionMode: .hybridPhasedDiT,
            memoryMode: .auto,
            strictPhasedTeardown: true,
            stagePeakGiB: ["stage1_t2i": 14.4, "stage2_inpaint": 14.8, "stage3_kontext": 16.4, "stage4_video_dit": 38.6, "stage4_rife_interp": 3.4, "stage5_tiled_upscale": 5.6],
            transitionHeadroomGiB: 2.5
        )
        let image = CutsceneHardwareProfile.ImageModels(
            directorModel: "goodmai/gemma-4-26B-A4B-it-qat-4bit",
            t2iModel: "goodmai/FLUX.1-Krea-dev-MXFP6-E3M2-MLX",
            t2iQuant: "mxfp6:e3m2",
            vaeModel: "Felldude/FLUX.2-HDR-VAE",
            kontextModel: "goodmai/FLUX.1-Kontext-dev-MXFP6-E3M2-MLX",
            kontextQuant: "mxfp6:e3m2"
        )
        let video = CutsceneHardwareProfile.VideoModels(
            highNoiseModel: "goodmai/Wan2.2-14B-High-MXFP6-E3M2-MLX",
            lowNoiseModel: "goodmai/Wan2.2-14B-Low-MXFP6-E3M2-MLX",
            videoQuant: "mxfp6:e3m2",
            loraModel: "lightx2v/Wan2.2-LightX2V-8step-LoRA",
            interpolatorModel: "basalt-native/rife-4.9-fp16-mlx",
            upscalerModel: "basalt-native/4x-ultrasharp-fp16-mlx"
        )
        let models = CutsceneHardwareProfile.StageModels(image: image, video: video, codec: "hevc_videotoolbox")
        let render = CutsceneHardwareProfile.RenderSpec(t2iSteps: 28, vaeDecodeTiled: true, tileRows: 2, tileCols: 2, outputDimensions: VideoDimensions(width: 1_920, height: 1_080), codecProfile: "main")
        return CutsceneHardwareProfile(id: "cutscene-graph-64gb-plus", tier: .unified64GBPlus, title: "5-Stage Cutscene Graph (64 GB+ Unified Studio)", memory: memory, models: models, render: render)
    }
}
