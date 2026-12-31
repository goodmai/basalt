import Foundation

public enum Qwen4AudioProjectorKind: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case autMMProj = "aut_mmproj"
    case o4NativeSVE3 = "o4_native_sve3"
}

public enum Qwen4AudioProjectorModalityLayout: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case audioOnly = "audio_only"
    case visionAndAudio = "vision_and_audio"
}

public enum Qwen4AudioProjectorPrecision: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case f16 = "F16"
    case bf16 = "BF16"
    case q8_0 = "Q8_0"
    case mlx4Bit = "MLX4"
}

public struct Qwen4AudioProjectorContract: Sendable, Codable, Equatable {
    public static let celsusOmniInputRepoID = "LibraryofCelsus/Qwen4-35B-A3B-Omni-Input-mmproj"
    public static let o4NativePrepreviewRepoID = "lilillk233/qwen4-35b-a3b-audio-encoder-prepreview"
    public static let knownQwen4HiddenSizes: Set<Int> = [2048, 2560, 3584, 4096]
    public static let o4NativeGraftLayerIndex = 2

    public var kind: Qwen4AudioProjectorKind = .autMMProj
    public var sourceRepoID: String = Qwen4AudioProjectorContract.celsusOmniInputRepoID
    public var modalityLayout: Qwen4AudioProjectorModalityLayout = .visionAndAudio
    public var precision: Qwen4AudioProjectorPrecision = .f16
    public var encoderDim: Int = 1280
    public var targetQwen4HiddenSize: Int = 2048
    public var graftLayerIndex: Int = 0
    public var sve3ResidualDim: Int? = nil
    public var targetNumLayers: Int = 40

    public var openWeightStatus: QwenAudio4OpenWeightStatus { .communityProjector }

    public init(
        kind: Qwen4AudioProjectorKind = .autMMProj,
        sourceRepoID: String = Qwen4AudioProjectorContract.celsusOmniInputRepoID,
        _ configure: (inout Self) -> Void = { _ in }
    ) {
        self.kind = kind
        self.sourceRepoID = sourceRepoID
        configure(&self)
    }

    public static func celsusQwen435BAuT(
        layout: Qwen4AudioProjectorModalityLayout = .visionAndAudio,
        precision: Qwen4AudioProjectorPrecision = .f16,
        targetHiddenSize: Int = 2048
    ) -> Qwen4AudioProjectorContract {
        Qwen4AudioProjectorContract(kind: .autMMProj, sourceRepoID: celsusOmniInputRepoID) {
            $0.modalityLayout = layout
            $0.precision = precision
            $0.encoderDim = 1280
            $0.targetQwen4HiddenSize = targetHiddenSize
            $0.graftLayerIndex = 0
            $0.sve3ResidualDim = nil
            $0.targetNumLayers = 40
        }
    }

    public static func o4NativeSVE3Layer2(
        precision: Qwen4AudioProjectorPrecision = .bf16,
        targetHiddenSize: Int = 2048
    ) -> Qwen4AudioProjectorContract {
        Qwen4AudioProjectorContract(kind: .o4NativeSVE3, sourceRepoID: o4NativePrepreviewRepoID) {
            $0.modalityLayout = .audioOnly
            $0.precision = precision
            $0.encoderDim = 1280
            $0.targetQwen4HiddenSize = targetHiddenSize
            $0.graftLayerIndex = o4NativeGraftLayerIndex
            $0.sve3ResidualDim = targetHiddenSize
            $0.targetNumLayers = 40
        }
    }

    public static func detect(
        repoID: String,
        filename: String? = nil,
        modelType: String? = nil
    ) -> Qwen4AudioProjectorContract? {
        let lowerRepo = repoID.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let lowerFile = filename?.lowercased() ?? ""
        let lowerType = modelType?.lowercased() ?? ""
        if lowerRepo.contains("qwen4-35b-a3b-audio-encoder") || lowerType == "o4_native" || lowerType.hasPrefix("qwen4_o4_") || lowerFile.contains("sve3") {
            let precision: Qwen4AudioProjectorPrecision = lowerFile.contains("q8") ? .q8_0 : (lowerFile.contains("f16") ? .f16 : .bf16)
            return o4NativeSVE3Layer2(precision: precision)
        }
        if lowerRepo.contains("omni-input-mmproj") || QwenAudio4Variant.auTProjectorModelTypes.contains(lowerType) {
            let layout: Qwen4AudioProjectorModalityLayout = lowerFile.contains("audio-only") || lowerFile.contains("audio_only")
                ? .audioOnly : .visionAndAudio
            let precision: Qwen4AudioProjectorPrecision = lowerFile.contains("q8_0") || lowerFile.contains("q8") ? .q8_0 : .f16
            return celsusQwen435BAuT(layout: layout, precision: precision)
        }
        return nil
    }

    public func validated(
        againstTargetHiddenSize expectedHiddenSize: Int? = nil,
        targetLayerCount: Int? = nil,
        path: String = "qwen4_audio_projector"
    ) throws(BasaltError) -> Qwen4AudioProjectorContract {
        guard !sourceRepoID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen4 audio projector requires non-empty sourceRepoID")
        }
        guard encoderDim > 0, encoderDim.isMultiple(of: 2), targetQwen4HiddenSize > 0, targetNumLayers > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen4 audio projector requires positive even encoderDim, targetQwen4HiddenSize, and targetNumLayers")
        }
        if let expectedHiddenSize, targetQwen4HiddenSize != expectedHiddenSize {
            throw .modelConfigurationInvalid(path: path, reason: "qwen4 audio projector output dim (\(targetQwen4HiddenSize)) != target Qwen4 hidden_size (\(expectedHiddenSize))")
        }
        let effectiveLayers = targetLayerCount ?? targetNumLayers
        guard effectiveLayers > 0, graftLayerIndex >= 0, graftLayerIndex < effectiveLayers else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen4 audio projector graftLayerIndex (\(graftLayerIndex)) out of bounds for \(effectiveLayers) layers")
        }
        try validateKindGeometry(path: path)
        return self
    }

    private func validateKindGeometry(path: String) throws(BasaltError) {
        switch kind {
        case .autMMProj:
            guard graftLayerIndex == 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "qwen4 AuT mmproj must attach at graftLayerIndex 0, got \(graftLayerIndex)")
            }
            guard sve3ResidualDim == nil else {
                throw .modelConfigurationInvalid(path: path, reason: "qwen4 AuT mmproj must not specify sve3ResidualDim")
            }
        case .o4NativeSVE3:
            guard graftLayerIndex == Self.o4NativeGraftLayerIndex else {
                throw .modelConfigurationInvalid(path: path, reason: "o4_native SVE3 bridge must attach at graftLayerIndex \(Self.o4NativeGraftLayerIndex), got \(graftLayerIndex)")
            }
            guard sve3ResidualDim == targetQwen4HiddenSize else {
                throw .modelConfigurationInvalid(path: path, reason: "o4_native SVE3 bridge sve3ResidualDim must match targetQwen4HiddenSize (\(targetQwen4HiddenSize))")
            }
            guard modalityLayout == .audioOnly else {
                throw .modelConfigurationInvalid(path: path, reason: "o4_native SVE3 bridge supports audio_only modality layout")
            }
        }
    }
}
