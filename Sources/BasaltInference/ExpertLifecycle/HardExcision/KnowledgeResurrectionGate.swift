import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum KnowledgeResurrectionGate {
    public static func quantizeAndDequantizeFourBit(
        _ weight: MLXArray,
        config: KnowledgeResurrectionConfig = KnowledgeResurrectionConfig()
    ) throws(HardExcisionError) -> MLXArray {
        try MoEHardExcision.validateFinite(weight, name: "editedWeight")
        guard weight.ndim == 2 || weight.ndim == 3 else {
            throw .shapeMismatch(expected: "2D or 3D weight matrix", actual: "\(weight.shape)")
        }
        guard config.quantizationBits == 4 else {
            throw .unsupportedQuantizedFormat(format: "resurrection gate requires 4-bit quantization, got \(config.quantizationBits)")
        }
        let src = weight.asType(.float32)
        let inDim = src.dim(-1)
        let effectiveGroup = resolveGroupSize(requested: config.groupSize, width: inDim)
        let paddedWidth = ((inDim + effectiveGroup - 1) / effectiveGroup) * effectiveGroup
        let inputToQuant: MLXArray
        if paddedWidth == inDim {
            inputToQuant = src
        } else {
            var padShape = src.shape
            padShape[padShape.count - 1] = paddedWidth - inDim
            let zeros = MLXArray.zeros(padShape, dtype: .float32)
            inputToQuant = MLX.concatenated([src, zeros], axis: -1)
        }
        let (packed, scales, biases) = MLX.quantized(
            inputToQuant,
            groupSize: effectiveGroup,
            bits: 4,
            mode: .affine
        )
        let dequantized = MLX.dequantized(
            packed,
            scales: scales,
            biases: biases,
            groupSize: effectiveGroup,
            bits: 4,
            mode: .affine,
            dtype: .float32
        )
        let restored: MLXArray
        if paddedWidth == inDim {
            restored = dequantized
        } else if src.ndim == 2 {
            restored = dequantized[0..., 0 ..< inDim]
        } else {
            restored = dequantized[0..., 0..., 0 ..< inDim]
        }
        eval(restored)
        return restored
    }

    public static func evaluateWeightResurrection(
        originalWeight: MLXArray,
        editedWeight: MLXArray,
        targetDirection: MLXArray,
        side: AblationSide = .write,
        config: KnowledgeResurrectionConfig = KnowledgeResurrectionConfig()
    ) throws(HardExcisionError) -> KnowledgeResurrectionVerdict {
        guard targetDirection.ndim == 1 else {
            throw .shapeMismatch(expected: "1D targetDirection", actual: "\(targetDirection.shape)")
        }
        let basis = targetDirection.reshaped([1, targetDirection.dim(0)])
        return try evaluateSubspaceResurrection(
            originalWeight: originalWeight,
            editedWeight: editedWeight,
            eraseBasis: basis,
            side: side,
            config: config
        )
    }

    public static func evaluateSubspaceResurrection(
        originalWeight: MLXArray,
        editedWeight: MLXArray,
        eraseBasis: MLXArray,
        side: AblationSide = .write,
        config: KnowledgeResurrectionConfig = KnowledgeResurrectionConfig()
    ) throws(HardExcisionError) -> KnowledgeResurrectionVerdict {
        try MoEHardExcision.validateFinite(originalWeight, name: "originalWeight")
        try MoEHardExcision.validateFinite(editedWeight, name: "editedWeight")
        try MoEHardExcision.validateFinite(eraseBasis, name: "eraseBasis")
        guard originalWeight.ndim == 2, editedWeight.shape == originalWeight.shape, eraseBasis.ndim == 2 else {
            throw .shapeMismatch(
                expected: "matching 2D weights and 2D eraseBasis [k, d]",
                actual: "orig=\(originalWeight.shape), edited=\(editedWeight.shape), basis=\(eraseBasis.shape)"
            )
        }
        let orthonormal = try orthonormalizeBasisRows(eraseBasis)
        let quantDequant = try quantizeAndDequantizeFourBit(editedWeight, config: config)
        let baselineEnergy = try subspaceProjectionEnergy(weight: originalWeight, basis: orthonormal, side: side)
        let postEditEnergy = try subspaceProjectionEnergy(weight: editedWeight, basis: orthonormal, side: side)
        let postQuantEnergy = try subspaceProjectionEnergy(weight: quantDequant, basis: orthonormal, side: side)
        return ResurrectionGateCore.evaluateVerdict(
            baselineEnergy: baselineEnergy,
            postEditEnergy: postEditEnergy,
            postQuantEnergy: postQuantEnergy,
            config: config
        )
    }

    public static func enforceGate(
        originalWeight: MLXArray,
        editedWeight: MLXArray,
        targetDirection: MLXArray,
        side: AblationSide = .write,
        config: KnowledgeResurrectionConfig = KnowledgeResurrectionConfig()
    ) throws(HardExcisionError) -> KnowledgeResurrectionVerdict {
        let verdict = try evaluateWeightResurrection(
            originalWeight: originalWeight,
            editedWeight: editedWeight,
            targetDirection: targetDirection,
            side: side,
            config: config
        )
        guard verdict.passed else {
            throw .resurrectionGateFailed(
                score: verdict.resurrectionScore,
                threshold: verdict.threshold,
                reason: verdict.reason
            )
        }
        return verdict
    }

    public static func enforceModelLayerGate(
        originalWeight: MLXArray,
        editedModel: Module,
        modulePath: String,
        targetDirection: MLXArray,
        side: AblationSide = .write,
        config: KnowledgeResurrectionConfig = KnowledgeResurrectionConfig()
    ) throws(HardExcisionError) -> KnowledgeResurrectionVerdict {
        guard let module = MoEHardExcision.resolveModule(at: modulePath, in: editedModel) else {
            throw .resurrectionGateFailed(
                score: 1.0,
                threshold: config.maxResurrectionRatio,
                reason: "module at path \(modulePath) not found (fail-closed)"
            )
        }
        let (editedDense, _) = try MoEHardExcision.extractDenseWeight(from: module)
        return try enforceGate(
            originalWeight: originalWeight,
            editedWeight: editedDense,
            targetDirection: targetDirection,
            side: side,
            config: config
        )
    }

    private static func resolveGroupSize(requested: Int, width: Int) -> Int {
        let validGroups = [128, 64, 32]
        if validGroups.contains(requested), width >= requested, width % requested == 0 {
            return requested
        }
        for candidate in validGroups where candidate <= requested && width >= candidate && width % candidate == 0 {
            return candidate
        }
        return validGroups.contains(requested) ? requested : 32
    }

    private static func orthonormalizeBasisRows(_ basis: MLXArray) throws(HardExcisionError) -> MLXArray {
        let b32 = basis.asType(.float32)
        let (qMat, _) = MLXLinalg.qr(b32.T, stream: .cpu)
        let ortho = qMat.T
        eval(ortho)
        try MoEHardExcision.validateFinite(ortho, name: "orthonormalBasis")
        return ortho
    }

    private static func subspaceProjectionEnergy(
        weight: MLXArray,
        basis: MLXArray,
        side: AblationSide
    ) throws(HardExcisionError) -> Double {
        let w = weight.asType(.float32)
        let proj: MLXArray
        switch side {
        case .write:
            guard basis.dim(1) == w.dim(0) else {
                throw .shapeMismatch(expected: "basis width \(w.dim(0))", actual: "\(basis.dim(1))")
            }
            proj = MLX.matmul(basis, w)
        case .read:
            guard basis.dim(1) == w.dim(1) else {
                throw .shapeMismatch(expected: "basis width \(w.dim(1))", actual: "\(basis.dim(1))")
            }
            proj = MLX.matmul(w, basis.T)
        }
        let energy = MLX.sum(proj * proj)
        eval(energy)
        return Double(energy.item(Float.self))
    }
}
