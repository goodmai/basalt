import BasaltCore
import Foundation
import MLX

package struct HiFloat4TensorMeta: Sendable, Codable, Equatable {
    package var layout: HiFloat4Layout
    package var originalDType: String
    package var is3D: Bool?

    package init(layout: HiFloat4Layout, originalDType: String, is3D: Bool? = nil) {
        self.layout = layout
        self.originalDType = originalDType
        self.is3D = is3D
    }

    package var resolvedDType: DType {
        switch originalDType.lowercased() {
        case "float16", "f16": .float16
        case "float32", "f32": .float32
        default: .bfloat16
        }
    }

    package static func dtypeTag(_ dtype: DType) -> String {
        switch dtype {
        case .float16: "float16"
        case .float32: "float32"
        default: "bfloat16"
        }
    }
}

package enum FisherQuantHiFloat4MLX {
    package static let metadataPrefix = "hifloat4."
    package static let codesSuffix = ".codes"
    package static let s0Suffix = ".s0"
    package static let s1Suffix = ".s1"
    package static let s2Suffix = ".s2"

    package static func isEligibleWeight(key: String, shape: [Int], dtypeString: String) -> Bool {
        guard key.hasSuffix(".weight"), shape.count == 2 || shape.count == 3 else { return false }
        let upper = dtypeString.uppercased()
        guard upper == "BF16" || upper == "F16" || upper == "F32" else { return false }
        guard shape.allSatisfy({ $0 > 0 }) else { return false }
        let lower = key.lowercased()
        return !lower.contains("norm") && !lower.contains("router")
    }

    package static func encodeWeight(
        baseKey: String,
        weight: MLXArray,
        fisher: MLXArray? = nil,
        config: HiFloat4Config = .init()
    ) throws(FisherQuantError) -> (arrays: [String: MLXArray], meta: HiFloat4TensorMeta) {
        guard weight.ndim == 2 || weight.ndim == 3,
              weight.dtype == .bfloat16 || weight.dtype == .float16 || weight.dtype == .float32 else {
            throw .invalidDimensions(rows: weight.ndim > 0 ? weight.dim(0) : 0, columns: weight.ndim > 1 ? weight.dim(1) : 0)
        }
        let wf = weight.asType(.float32)
        eval(wf)
        let hostW = wf.asArray(Float.self)
        var hostF: [Float]?
        if let fisher {
            guard fisher.shape == weight.shape, fisher.dtype.isFloatingPoint else {
                throw .countMismatch(expected: hostW.count, actual: fisher.size)
            }
            let ff = fisher.asType(.float32)
            eval(ff)
            hostF = ff.asArray(Float.self)
        }
        let quantized: HiFloat4Tensor = if weight.ndim == 2 {
            try FisherQuantHiFloat4Core.quantize2D(hostW, rows: weight.dim(0), columns: weight.dim(1), fisher: hostF, config: config)
        } else {
            try FisherQuantHiFloat4Core.quantize3D(hostW, experts: weight.dim(0), rows: weight.dim(1), columns: weight.dim(2), fisher: hostF, config: config)
        }
        let layout = quantized.layout
        let is3D = weight.ndim == 3
        let codeShape = is3D ? [layout.experts, layout.originalRows, layout.paddedColumns / 2] : [layout.originalRows, layout.paddedColumns / 2]
        let g1Shape = is3D ? [layout.experts, layout.originalRows, layout.paddedColumns / layout.group1Size] : [layout.originalRows, layout.paddedColumns / layout.group1Size]
        let g2Shape = is3D ? [layout.experts, layout.originalRows, layout.paddedColumns / layout.group2Size] : [layout.originalRows, layout.paddedColumns / layout.group2Size]
        let out: [String: MLXArray] = [
            baseKey + codesSuffix: MLXArray(quantized.packedCodes, codeShape),
            baseKey + s0Suffix: MLXArray(quantized.tensorScales, [layout.experts]).asType(.float32),
            baseKey + s1Suffix: MLXArray(quantized.group1ScalesE8M0, g1Shape),
            baseKey + s2Suffix: MLXArray(quantized.group2ScalesFP16, g2Shape),
        ]
        return (out, HiFloat4TensorMeta(layout: layout, originalDType: HiFloat4TensorMeta.dtypeTag(weight.dtype), is3D: is3D))
    }

    static func validateStorage(
        codes: MLXArray, s0: MLXArray, s1: MLXArray, s2: MLXArray, meta: HiFloat4TensorMeta
    ) throws(FisherQuantError) {
        guard codes.dtype == .uint8, s0.dtype == .float32, s1.dtype == .uint8, s2.dtype == .uint16 else {
            throw .corruptedPayload(reason: "unexpected tensor dtype")
        }
        let layout = meta.layout
        let is3D = meta.is3D ?? (layout.experts > 1)
        let padded = try FisherQuantHiFloat4Core.paddedColumnCount(columns: layout.originalColumns, group1Size: layout.group1Size)
        guard layout.paddedColumns == padded, padded.isMultiple(of: 2), layout.group2Size > 0,
              layout.experts > 0, layout.originalRows > 0, is3D || layout.experts == 1,
              layout.paddedColumns.isMultiple(of: layout.group1Size),
              layout.group1Size.isMultiple(of: layout.group2Size) else {
            throw .corruptedPayload(reason: "invalid HiFloat4 layout")
        }
        let codeShape = is3D ? [layout.experts, layout.originalRows, layout.paddedColumns / 2] : [layout.originalRows, layout.paddedColumns / 2]
        let g1Shape = is3D ? [layout.experts, layout.originalRows, layout.paddedColumns / layout.group1Size] : [layout.originalRows, layout.paddedColumns / layout.group1Size]
        let g2Shape = is3D ? [layout.experts, layout.originalRows, layout.paddedColumns / layout.group2Size] : [layout.originalRows, layout.paddedColumns / layout.group2Size]
        guard codes.shape == codeShape, s0.shape == [layout.experts], s1.shape == g1Shape, s2.shape == g2Shape else {
            throw .corruptedPayload(reason: "unexpected HiFloat4 tensor shape")
        }
    }

    package static func decodeWeight(
        codes: MLXArray,
        s0: MLXArray,
        s1: MLXArray,
        s2: MLXArray,
        meta: HiFloat4TensorMeta,
        outputDType: DType? = nil
    ) throws(FisherQuantError) -> MLXArray {
        try validateStorage(codes: codes, s0: s0, s1: s1, s2: s2, meta: meta)
        let layout = meta.layout
        let is3D = meta.is3D ?? (layout.experts > 1)
        eval(codes, s0, s1, s2)
        let payload = HiFloat4Tensor(
            layout: layout,
            packedCodes: codes.asArray(UInt8.self),
            tensorScales: s0.asArray(Float.self),
            group1ScalesE8M0: s1.asArray(UInt8.self),
            group2ScalesFP16: s2.asArray(UInt16.self),
            weightedMSE: 0.0
        )
        let flat = try FisherQuantHiFloat4Core.dequantize(payload)
        let targetShape = is3D
            ? [layout.experts, layout.originalRows, layout.originalColumns]
            : [layout.originalRows, layout.originalColumns]
        let restored = MLXArray(flat, targetShape)
        let targetDType = outputDType ?? meta.resolvedDType
        return restored.dtype == targetDType ? restored : restored.asType(targetDType)
    }
}
