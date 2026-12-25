import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension TFQ6NativeLoader {
    static func validateLinearGeometry(meta: TFQ6TensorMeta, target: Linear, path: String) throws {
        guard target.weight.ndim == 2,
              target.weight.dim(0) == meta.effectiveOrigRows,
              target.weight.dim(1) == meta.effectiveOrigCols else {
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "TFQ6 Linear shape \(meta.effectiveOrigRows)x\(meta.effectiveOrigCols) != \(target.weight.shape)"
            )
        }
    }

    static func validateMetaSliceBounds(_ meta: TFQ6TensorMeta, shard: TFQ6ParsedShard) throws {
        let (rows, cols) = (Int(meta.rows), Int(meta.cols))
        guard rows > 0, cols > 0, rows.isMultiple(of: 128), cols.isMultiple(of: 128) else {
            throw BasaltError.modelConfigurationInvalid(path: meta.name, reason: "invalid TFQ6 dimensions \(rows)x\(cols)")
        }
        let sPer = (rows / 128) * (cols / 128)
        let (wEnd, wOv) = meta.wordOff.addingReportingOverflow(meta.wordCount)
        guard !wOv, wEnd <= UInt64(shard.words.count) else {
            throw BasaltError.modelConfigurationInvalid(path: meta.name, reason: "TFQ6 words slice out of bounds")
        }
        let (sEnd, sOv) = UInt64(meta.scOff).addingReportingOverflow(UInt64(sPer))
        guard !sOv, sEnd <= UInt64(shard.scales.count) else {
            throw BasaltError.modelConfigurationInvalid(path: meta.name, reason: "TFQ6 scales slice out of bounds")
        }
        if meta.hasSU {
            let (suEnd, ov) = UInt64(meta.suOff).addingReportingOverflow(UInt64(cols))
            guard !ov, suEnd <= UInt64(shard.suSv.count) else {
                throw BasaltError.modelConfigurationInvalid(path: meta.name, reason: "TFQ6 su slice out of bounds")
            }
        }
        if meta.hasSV {
            let (svEnd, ov) = UInt64(meta.svOff).addingReportingOverflow(UInt64(rows))
            guard !ov, svEnd <= UInt64(shard.suSv.count) else {
                throw BasaltError.modelConfigurationInvalid(path: meta.name, reason: "TFQ6 sv slice out of bounds")
            }
        }
    }

    static func validateExpertConsistency(
        _ m: TFQ6TensorMeta, ref: TFQ6TensorMeta, shard: TFQ6ParsedShard, path: String, expert: Int
    ) throws {
        guard !m.isMixed, m.rows == ref.rows, m.cols == ref.cols,
              m.effectiveOrigRows == ref.effectiveOrigRows, m.effectiveOrigCols == ref.effectiveOrigCols,
              m.rateX2 == ref.rateX2, m.flags == ref.flags, m.wordCount == ref.wordCount else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 MoE expert \(expert) geometry/rate/flags mismatch")
        }
        try validateMetaSliceBounds(m, shard: shard)
    }

    static func validateResidualShapes(_ weights: [String: MLXArray], on model: Module, path: String) throws {
        let expected = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        for (key, value) in weights {
            guard let target = expected[key] else { continue }
            guard target.shape == value.shape else {
                throw BasaltError.modelConfigurationInvalid(path: path, reason: "residual shape mismatch for \(key): \(value.shape) != \(target.shape)")
            }
        }
    }

    static func verifyModelCompleteness(
        model: Module, coveredTFQPaths: Set<String>, loadedResidualKeys: Set<String>, path: String
    ) throws {
        let missing = model.parameters().flattened().compactMap { key, _ -> String? in
            if loadedResidualKeys.contains(key) { return nil }
            if coveredTFQPaths.contains(where: { key.hasPrefix("\($0).") }) { return nil }
            return key
        }.sorted()
        guard missing.isEmpty else {
            let preview = missing.prefix(8).joined(separator: ", ")
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "TFQ6 incomplete checkpoint: \(missing.count) missing parameter(s), e.g. \(preview)"
            )
        }
    }
}
