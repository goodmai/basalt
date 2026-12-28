import BasaltCore
import Foundation
import MLX
import MLXNN

public struct PHOTONSCBCheckpointReport: Sendable, Equatable, Codable {
    public let scbDeclared: Bool
    public let validatedTensorCount: Int
    public let tensorShapes: [String: [Int]]
    public let hasSink: Bool
    public let perHeadGate: Bool

    public init(
        scbDeclared: Bool,
        validatedTensorCount: Int,
        tensorShapes: [String: [Int]],
        hasSink: Bool,
        perHeadGate: Bool
    ) {
        self.scbDeclared = scbDeclared
        self.validatedTensorCount = validatedTensorCount
        self.tensorShapes = tensorShapes
        self.hasSink = hasSink
        self.perHeadGate = perHeadGate
    }
}

public enum PHOTONSCBCheckpointValidator {
    public static let keyPrefix = "sparse_copy_bypass."
    public static let kConvWeightKey = "sparse_copy_bypass.k_conv.weight"
    public static let gateAlphaKey = "sparse_copy_bypass.gate_alpha"
    public static let sinkLogitKey = "sparse_copy_bypass.sink_logit"
    package static let validationFailureSentinelKey = "__basalt_scb_checkpoint_invalid__"
    package static let validFloatingDTypes: Set<DType> = [.bfloat16, .float16, .float32]

    public static func isSCBKey(_ key: String) -> Bool {
        key == "sparse_copy_bypass"
            || key.hasPrefix(keyPrefix)
            || key.contains(".\(keyPrefix)")
            || key.hasSuffix(".sparse_copy_bypass")
    }

    public static func expectedTensorShapes(for configuration: PHOTONConfiguration) -> [String: [Int]] {
        guard let spec = configuration.sparseCopyBypass, spec.enabled else { return [:] }
        let hidden = configuration.hiddenDim
        var shapes: [String: [Int]] = [
            "\(keyPrefix)q_in_norm.weight": [hidden],
            "\(keyPrefix)q_proj.weight": [spec.queryWidth, hidden],
            "\(keyPrefix)k_proj.weight": [spec.keyValueWidth, hidden],
            "\(keyPrefix)v_proj.weight": [spec.keyValueWidth, hidden],
            kConvWeightKey: [spec.keyValueWidth, spec.convolutionWidth, 1],
            "\(keyPrefix)q_norm.weight": [spec.headDimension],
            "\(keyPrefix)k_norm.weight": [spec.headDimension],
            "\(keyPrefix)o_proj.weight": [hidden, spec.queryWidth],
            gateAlphaKey: spec.perHeadGate ? [spec.queryHeads] : [],
        ]
        if spec.hasSink {
            shapes[sinkLogitKey] = [spec.queryHeads]
        }
        return shapes
    }

    public static func validate(
        weights: [String: MLXArray],
        configuration: PHOTONConfiguration,
        path: String = PHOTONConfiguration.modelType
    ) throws(BasaltError) -> PHOTONSCBCheckpointReport {
        var presentSCBKeys: [String] = []
        for key in weights.keys where isSCBKey(key) {
            presentSCBKeys.append(key)
        }
        presentSCBKeys.sort()
        guard let spec = configuration.sparseCopyBypass, spec.enabled else {
            if !presentSCBKeys.isEmpty {
                let preview = presentSCBKeys.prefix(4).joined(separator: ", ")
                throw .weightsCorrupted(
                    path: path,
                    reason: "Checkpoint contains \(presentSCBKeys.count) sparse_copy_bypass tensor(s) (\(preview)) but config.sparse_copy_bypass is absent or disabled; refusing silent drop"
                )
            }
            return PHOTONSCBCheckpointReport(
                scbDeclared: false,
                validatedTensorCount: 0,
                tensorShapes: [:],
                hasSink: false,
                perHeadGate: false
            )
        }
        try validateSpecGeometry(spec, configuration: configuration, path: path)
        let expected = expectedTensorShapes(for: configuration)
        let orderedKeys = expected.keys.sorted()
        try validateKeyInventory(presentSCBKeys: presentSCBKeys, expected: expected, orderedKeys: orderedKeys, path: path)
        try validateTensorDTypesAndShapes(
            weights: weights,
            expected: expected,
            orderedKeys: orderedKeys,
            spec: spec,
            path: path
        )
        try validateTensorFiniteness(weights: weights, orderedKeys: orderedKeys, path: path)
        return PHOTONSCBCheckpointReport(
            scbDeclared: true,
            validatedTensorCount: expected.count,
            tensorShapes: expected,
            hasSink: spec.hasSink,
            perHeadGate: spec.perHeadGate
        )
    }

    public static func validateInstalledModule(
        in model: PHOTONModel,
        path: String = PHOTONConfiguration.modelType
    ) throws(BasaltError) -> PHOTONSCBCheckpointReport {
        let configDeclaresSCB = model.configuration.sparseCopyBypass?.enabled == true
        if !configDeclaresSCB {
            guard model.sparseCopyBypass == nil else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "PHOTONModel installed sparse_copy_bypass module while config.sparse_copy_bypass is disabled"
                )
            }
            return PHOTONSCBCheckpointReport(
                scbDeclared: false,
                validatedTensorCount: 0,
                tensorShapes: [:],
                hasSink: false,
                perHeadGate: false
            )
        }
        guard let bypass = model.sparseCopyBypass else {
            throw .weightsCorrupted(
                path: path,
                reason: "PHOTONModel missing sparse_copy_bypass module while config.sparse_copy_bypass.enabled is true"
            )
        }
        var scbWeights: [String: MLXArray] = [:]
        for (subKey, tensor) in bypass.parameters().flattened() {
            scbWeights["\(keyPrefix)\(subKey)"] = tensor
        }
        return try validate(weights: scbWeights, configuration: model.configuration, path: path)
    }
}

private extension PHOTONSCBCheckpointValidator {
    static func validateSpecGeometry(
        _ spec: PHOTONSparseCopySpec,
        configuration: PHOTONConfiguration,
        path: String
    ) throws(BasaltError) {
        guard configuration.hiddenDim > 0,
              spec.queryHeads > 0,
              spec.keyValueHeads > 0,
              spec.headDimension > 0,
              spec.convolutionWidth > 0,
              spec.queryHeads.isMultiple(of: spec.keyValueHeads)
        else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "Invalid PHOTON sparse_copy_bypass dimensions for checkpoint validation"
            )
        }
    }

    static func validateKeyInventory(
        presentSCBKeys: [String],
        expected: [String: [Int]],
        orderedKeys: [String],
        path: String
    ) throws(BasaltError) {
        let presentSet = Set(presentSCBKeys)
        var missing: [String] = []
        for key in orderedKeys where !presentSet.contains(key) {
            missing.append(key)
        }
        if !missing.isEmpty {
            let joined = missing.joined(separator: ", ")
            throw .weightsCorrupted(
                path: path,
                reason: "Missing required sparse_copy_bypass tensor(s) [\(missing.count)/\(expected.count)]: \(joined); refusing silent warm-start fallback"
            )
        }
        var unexpected: [String] = []
        for key in presentSCBKeys where expected[key] == nil {
            unexpected.append(key)
        }
        if !unexpected.isEmpty {
            let joined = unexpected.joined(separator: ", ")
            throw .weightsCorrupted(
                path: path,
                reason: "Unexpected sparse_copy_bypass tensor(s): \(joined)"
            )
        }
    }

    static func validateTensorDTypesAndShapes(
        weights: [String: MLXArray],
        expected: [String: [Int]],
        orderedKeys: [String],
        spec: PHOTONSparseCopySpec,
        path: String
    ) throws(BasaltError) {
        for key in orderedKeys {
            guard let tensor = weights[key], let expectedShape = expected[key] else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "Missing required sparse_copy_bypass tensor '\(key)'; refusing silent warm-start fallback"
                )
            }
            guard validFloatingDTypes.contains(tensor.dtype) else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "Unsupported dtype \(tensor.dtype) on sparse_copy_bypass tensor '\(key)'; expected float16, bfloat16, or float32"
                )
            }
            if tensor.shape != expectedShape {
                throw .weightsCorrupted(
                    path: path,
                    reason: shapeMismatchReason(key: key, actual: tensor.shape, expected: expectedShape, spec: spec)
                )
            }
        }
    }

    static func validateTensorFiniteness(
        weights: [String: MLXArray],
        orderedKeys: [String],
        path: String
    ) throws(BasaltError) {
        var checks: [MLXArray] = []
        checks.reserveCapacity(orderedKeys.count)
        for key in orderedKeys {
            if let tensor = weights[key] {
                checks.append(MLX.isFinite(tensor.asType(.float32)).reshaped(-1).all())
            }
        }
        if !checks.isEmpty {
            eval(checks)
        }
        for (idx, key) in orderedKeys.enumerated() where idx < checks.count {
            if !checks[idx].item(Bool.self) {
                throw .weightsCorrupted(
                    path: path,
                    reason: "Non-finite value(s) detected in sparse_copy_bypass tensor '\(key)'"
                )
            }
        }
    }

    static func shapeMismatchReason(
        key: String,
        actual: [Int],
        expected: [Int],
        spec: PHOTONSparseCopySpec
    ) -> String {
        if key == kConvWeightKey,
           spec.convolutionWidth > 1,
           actual == [spec.keyValueWidth, 1, spec.convolutionWidth]
        {
            return "Shape mismatch on '\(key)': got PyTorch Conv1d layout \(actual), expected MLX layout \(expected)"
        }
        return "Shape mismatch on '\(key)': got \(actual), expected \(expected)"
    }
}
