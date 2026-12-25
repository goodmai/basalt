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
        requiredKeys: Set<String>, coveredTFQPaths: Set<String>, loadedResidualKeys: Set<String>, path: String
    ) throws {
        let tfqWeights = Set(coveredTFQPaths.map { "\($0).weight" })
        let overlaps = tfqWeights.intersection(loadedResidualKeys).sorted()
        guard overlaps.isEmpty else {
            throw BasaltError.modelConfigurationInvalid(
                path: path, reason: "TFQ6 weight overlaps residual key(s): \(overlaps.prefix(8).joined(separator: ", "))"
            )
        }
        let missing = requiredKeys.filter { !loadedResidualKeys.contains($0) && !tfqWeights.contains($0) }.sorted()
        guard missing.isEmpty else {
            let preview = missing.prefix(8).joined(separator: ", ")
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "TFQ6 incomplete checkpoint: \(missing.count) missing parameter(s), e.g. \(preview)"
            )
        }
    }

    package static func resolveModulePath(_ raw: String, in named: [String: Module]) -> String? {
        if named[raw] != nil { return raw }
        let alt = raw.hasPrefix("language_model.")
            ? String(raw.dropFirst("language_model.".count))
            : "language_model.\(raw)"
        return named[alt] != nil ? alt : nil
    }

    package static func parseMoELayerIndex(_ filename: String) -> Int? {
        guard filename.hasPrefix("moe_L"), filename.hasSuffix(".tffp6") else { return nil }
        return Int(filename.dropFirst("moe_L".count).dropLast(".tffp6".count))
    }

    static func moeSwitchPrefix(in named: [String: Module], layerNum: Int) -> String {
        let candidates = [
            "language_model.model.layers.\(layerNum).mlp.switch_mlp",
            "language_model.model.layers.\(layerNum).mlp.experts",
            "model.layers.\(layerNum).mlp.switch_mlp",
            "model.layers.\(layerNum).mlp.experts",
        ]
        for candidate in candidates where named["\(candidate).gate_proj"] != nil || named["\(candidate).up_proj"] != nil {
            return candidate
        }
        return "model.layers.\(layerNum).mlp.experts"
    }

    static func resolveMoETargetPath(
        rawProj: String, prefix: String, named: [String: Module], entry: TFQ6MoEManifestEntry?, shardName: String
    ) throws -> String {
        if let entry {
            guard let resolved = resolveModulePath(entry.base, in: named) else {
                throw BasaltError.modelConfigurationInvalid(
                    path: shardName, reason: "unresolved TFQ6 MoE manifest base \(entry.base)"
                )
            }
            return resolved
        }
        let mapped = switch rawProj {
        case "gate": "gate_proj"
        case "up": "up_proj"
        case "down": "down_proj"
        default: rawProj
        }
        return "\(prefix).\(mapped)"
    }
}
