import BasaltCore
import Foundation
import MLX

extension HFExternalQuantImporter {
    package static func dequantizeEXL2(
        qWeight: MLXArray,
        qGroups: MLXArray,
        qScale: MLXArray,
        qScaleMax: MLXArray,
        qInvPerm: MLXArray? = nil,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        let input = try buildEXL2DecodeInput(
            qWeight: qWeight, qGroups: qGroups, qScale: qScale, qScaleMax: qScaleMax, qInvPerm: qInvPerm
        )
        let dense = try EXL2DecoderCore.dequantize(input)
        return MLXArray(dense, [input.outFeatures, input.inFeatures]).asType(dtype)
    }

    private static func buildEXL2DecodeInput(
        qWeight: MLXArray,
        qGroups: MLXArray,
        qScale: MLXArray,
        qScaleMax: MLXArray,
        qInvPerm: MLXArray?
    ) throws(BasaltError) -> EXL2DecodeInput {
        guard qWeight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "exl2:q_weight", reason: "expected 2D q_weight, got \(qWeight.shape)")
        }
        let invPermValues = try qInvPerm.map { array throws(BasaltError) -> [Int32] in
            guard array.ndim == 1 else {
                throw .modelConfigurationInvalid(path: "exl2:q_invperm", reason: "expected 1D q_invperm, got \(array.shape)")
            }
            let evaluated = array.asType(.int32)
            eval(evaluated)
            return evaluated.asArray(Int32.self)
        }
        let rawGroups = qGroups.asType(.int32)
        let wordArr = qWeight.dtype == .int32 ? qWeight.view(dtype: .uint32) : qWeight.asType(.uint32)
        let scaleMaxArr = qScaleMax.asType(.float32)
        eval(rawGroups, wordArr, scaleMaxArr)
        let groupPairs = rawGroups.asArray(Int32.self)
        let (groups, inFeatures) = try EXL2DecoderCore.parseGroupSpecs(qGroups: groupPairs, packedRows: qWeight.dim(0))
        if let invPermValues, invPermValues.count != inFeatures {
            throw .modelConfigurationInvalid(path: "exl2:q_invperm", reason: "q_invperm length \(invPermValues.count) != inFeatures \(inFeatures)")
        }
        let scales = decodeEXL2ScaleTable(qScale)
        return EXL2DecodeInput(
            qWeight: wordArr.asArray(UInt32.self),
            groups: groups,
            scales: scales,
            qScaleMax: scaleMaxArr.asArray(Float.self),
            qInvPerm: invPermValues,
            shape: EXL2MatrixShape(inFeatures: inFeatures, outFeatures: qWeight.dim(1))
        )
    }

    private static func decodeEXL2ScaleTable(_ qScale: MLXArray) -> EXL2ScaleTable {
        if qScale.dtype == .uint32 || qScale.dtype == .int32 {
            let words = qScale.dtype == .int32 ? qScale.view(dtype: .uint32) : qScale.asType(.uint32)
            eval(words)
            return .quadraticNibble(words.asArray(UInt32.self))
        }
        let floats = qScale.asType(.float32)
        eval(floats)
        return .linearFloat(floats.asArray(Float.self))
    }

    package static func dequantizeEXL3Transform(
        _ rotated: MLXArray,
        suh: MLXArray,
        svh: MLXArray,
        blockSize: Int,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard rotated.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "exl3", reason: "expected 2D matrix, got \(rotated.shape)")
        }
        let (rows, cols) = (rotated.dim(0), rotated.dim(1))
        let rotF = rotated.asType(.float32)
        let suhF = suh.asType(.float32)
        let svhF = svh.asType(.float32)
        eval(rotF, suhF, svhF)
        let dense = try EXL3HadamardCore.inverse2D(
            rotF.asArray(Float.self), rows: rows, cols: cols,
            suh: suhF.asArray(Float.self), svh: svhF.asArray(Float.self), blockSize: blockSize
        )
        return MLXArray(dense, [rows, cols]).asType(dtype)
    }
}

extension HFExternalQuantImporter {
    package static func dequantizeTorchAOInt4(
        packed: MLXArray,
        scales: MLXArray,
        zeroPoints: MLXArray? = nil,
        groupSize: Int,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard packed.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "torchao:int4", reason: "expected 2D packed weight, got \(packed.shape)")
        }
        let (rows, cols) = (packed.dim(0), packed.dim(1) * 2)
        let byteArr = packed.dtype == .int8 ? packed.view(dtype: .uint8) : packed.asType(.uint8)
        let scaleArr = scales.asType(.float32)
        eval(byteArr, scaleArr)
        let zpValues = zeroPoints.map { array -> [Float] in
            let zpArr = array.asType(.float32)
            eval(zpArr)
            return zpArr.asArray(Float.self)
        }
        let dense = try TorchAODecoderCore.decodeInt4WeightOnly(
            packed: byteArr.asArray(UInt8.self), scales: scaleArr.asArray(Float.self),
            zeroPoints: zpValues, rows: rows, cols: cols, groupSize: groupSize
        )
        return MLXArray(dense, [rows, cols]).asType(dtype)
    }

    package static func dequantizeTorchAOInt8(weight: MLXArray, scales: MLXArray, dtype: DType = .bfloat16) throws(BasaltError) -> MLXArray {
        guard weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "torchao:int8", reason: "expected 2D int8 weight, got \(weight.shape)")
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        let wArr = weight.dtype == .uint8 ? weight.view(dtype: .int8) : weight.asType(.int8)
        let sArr = scales.asType(.float32)
        eval(wArr, sArr)
        let dense = try TorchAODecoderCore.decodeInt8(weights: wArr.asArray(Int8.self), scales: sArr.asArray(Float.self), rows: rows, cols: cols)
        return MLXArray(dense, [rows, cols]).asType(dtype)
    }

    package static func dequantizeTorchAOFloat8(
        weight: MLXArray,
        scales: MLXArray,
        sanitizeNonFinite: Bool = false,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "torchao:fp8", reason: "expected 2D fp8 weight, got \(weight.shape)")
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        let bArr = weight.dtype == .int8 ? weight.view(dtype: .uint8) : weight.asType(.uint8)
        let sArr = scales.asType(.float32)
        eval(bArr, sArr)
        let dense = try TorchAODecoderCore.decodeFloat8WeightOnly(
            bytes: bArr.asArray(UInt8.self), scales: sArr.asArray(Float.self), rows: rows, cols: cols, sanitizeNonFinite: sanitizeNonFinite
        )
        return MLXArray(dense, [rows, cols]).asType(dtype)
    }

    package static func dequantizeSmoothQuantInt8(
        weight: MLXArray,
        scales: MLXArray,
        perChannel: Bool = true,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "smoothquant", reason: "expected 2D int8 weight, got \(weight.shape)")
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        let wArr = weight.dtype == .uint8 ? weight.view(dtype: .int8) : weight.asType(.int8)
        let sArr = scales.asType(.float32)
        eval(wArr, sArr)
        let dense = try SmoothQuantFBGEMMCore.dequantizeInt8W8A8(
            weights: wArr.asArray(Int8.self), scales: sArr.asArray(Float.self), rows: rows, cols: cols, perChannel: perChannel
        )
        return MLXArray(dense, [rows, cols]).asType(dtype)
    }

    package static func dequantizeFBGEMMFP8(
        weight: MLXArray,
        weightScale: MLXArray,
        sanitizeNonFinite: Bool = false,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "fbgemm_fp8", reason: "expected 2D fp8 weight, got \(weight.shape)")
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        let bArr = weight.dtype == .int8 ? weight.view(dtype: .uint8) : weight.asType(.uint8)
        let sArr = weightScale.asType(.float32)
        eval(bArr, sArr)
        let dense = try SmoothQuantFBGEMMCore.dequantizeFBGEMMFP8(
            bytes: bArr.asArray(UInt8.self), weightScale: sArr.asArray(Float.self), rows: rows, cols: cols, sanitizeNonFinite: sanitizeNonFinite
        )
        return MLXArray(dense, [rows, cols]).asType(dtype)
    }
}
