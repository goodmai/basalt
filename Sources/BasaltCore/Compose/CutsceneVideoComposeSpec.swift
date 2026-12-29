import Foundation

public struct CutsceneVideoComposeSpec: Sendable, Codable, Equatable {
    public struct Master: Sendable, Codable, Equatable {
        public let model: String
        public let vae: String
        public let size: String
        public let steps: Int
    }

    public struct Overlay: Sendable, Codable, Equatable {
        public let enabled: Bool
        public let blend: String
        public let warp: String
        public let inpaintModel: String
        public let denoise: Double

        enum CodingKeys: String, CodingKey {
            case enabled, blend, warp, denoise
            case inpaintModel = "inpaint_model"
        }
    }

    public struct Keyframes: Sendable, Codable, Equatable {
        public let model: String
        public let referenceMode: String
        public let states: [String]
        public let lockCameraAndMask: Bool

        enum CodingKeys: String, CodingKey {
            case model, states
            case referenceMode = "reference_mode"
            case lockCameraAndMask = "lock_camera_and_mask"
        }
    }

    public struct Modes: Sendable, Codable, Equatable {
        public let loop: String
        public let transition: String
        public let chaoticStates: [String]
        public let chaoticMode: String

        enum CodingKeys: String, CodingKey {
            case loop, transition
            case chaoticStates = "chaotic_states"
            case chaoticMode = "chaotic_mode"
        }
    }

    public struct Interpolation: Sendable, Codable, Equatable {
        public let model: String
        public let factor: Int
        public let ensemble: Bool
        public let targetFPS: Int

        enum CodingKeys: String, CodingKey {
            case model, factor, ensemble
            case targetFPS = "target_fps"
        }
    }

    public struct QualityGate: Sendable, Codable, Equatable {
        public let metric: String
        public let minMAE: Double
        public let maxMAE: Double
        public let maxRetries: Int
        public let seedStride: UInt64

        enum CodingKeys: String, CodingKey {
            case metric
            case minMAE = "min_mae"
            case maxMAE = "max_mae"
            case maxRetries = "max_retries"
            case seedStride = "seed_stride"
        }
    }

    public struct Segments: Sendable, Codable, Equatable {
        public let model: String
        public let lora: String?
        public let size: String
        public let frames: Int
        public let steps: Int
        public let vaeTiling: Bool
        public let staSparse: Bool
        public let modes: Modes
        public let interpolate: Interpolation
        public let qualityGate: QualityGate

        enum CodingKeys: String, CodingKey {
            case model, lora, size, frames, steps, modes, interpolate
            case vaeTiling = "vae_tiling"
            case staSparse = "sta_sparse"
            case qualityGate = "quality_gate"
        }
    }

    public struct Mastering: Sendable, Codable, Equatable {
        public let upscaler: String
        public let tileGrid: String
        public let downscale: String
        public let temporalDenoise: String
        public let filmGrain: String
        public let codec: String
        public let bFrames: Int
        public let gopSize: Int
        public let losslessConcat: Bool
        public let manifest: String

        enum CodingKeys: String, CodingKey {
            case upscaler, downscale, codec, manifest
            case tileGrid = "tile_grid"
            case temporalDenoise = "temporal_denoise"
            case filmGrain = "film_grain"
            case bFrames = "b_frames"
            case gopSize = "gop_size"
            case losslessConcat = "lossless_concat"
        }
    }

    public let outputDirectory: String
    public let master: Master
    public let overlay: Overlay
    public let keyframes: Keyframes
    public let segments: Segments
    public let mastering: Mastering

    enum CodingKeys: String, CodingKey {
        case outputDirectory = "output_dir"
        case master = "stage1_master"
        case overlay = "stage2_overlay_inpaint"
        case keyframes = "stage3_keyframes"
        case segments = "stage4_segments"
        case mastering = "stage5_mastering"
    }

    var modelReferences: [(String, String)] {
        [
            ("stage1_master.model", master.model),
            ("stage1_master.vae", master.vae),
            ("stage2_overlay_inpaint.inpaint_model", overlay.inpaintModel),
            ("stage3_keyframes.model", keyframes.model),
            ("stage4_segments.model", segments.model),
            ("stage4_segments.interpolate.model", segments.interpolate.model),
            ("stage5_mastering.upscaler", mastering.upscaler),
        ]
    }
}
