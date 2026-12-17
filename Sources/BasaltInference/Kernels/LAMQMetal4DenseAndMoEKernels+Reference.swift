import Foundation
import MLX

extension LAMQMetal4DenseAndMoEKernels {
    public static func referenceUnifiedMoE(_ request: LAMQUnifiedMoERequest) -> MLXArray {
        let g = request.geometry, ns = request.expertIndices.size
        guard ns > 0, g.outFeatures > 0 else { return MLXArray.zeros([max(0, ns), max(0, g.outFeatures)], dtype: .float32) }
        let rowsPerGroup = g.outFeatures / g.rowGroups
        let numExperts = max(1, request.expertMap.formatIDs.size / max(1, g.rowGroups))
        let xF16 = (request.x.dtype == .float16 ? request.x : request.x.asType(.float16)).reshaped(-1, g.inFeatures)
        let eidArr = request.expertIndices.asType(.int32).reshaped(-1)
        let kfArr = request.expertMap.formatIDs.asType(.uint32).reshaped(-1)
        let coArr = request.expertMap.codeOffsets.asType(.uint64).reshaped(-1)
        let soArr = request.expertMap.scaleOffsets.asType(.uint64).reshaped(-1)
        let loArr = request.expertMap.lutOffsets.asType(.uint64).reshaped(-1)
        eval(xF16, eidArr, kfArr, coArr, soArr, loArr)
        let (eids, kfs) = (eidArr.asArray(Int32.self), kfArr.asArray(UInt32.self))
        let (cos, sos, los) = (coArr.asArray(UInt64.self), soArr.asArray(UInt64.self), loArr.asArray(UInt64.self))
        var cachedWeights: [Int: MLXArray] = [:]
        var out = [Float](repeating: 0, count: ns * g.outFeatures)
        for slot in 0 ..< ns {
            let e = Int(eids[slot])
            guard e >= 0 && e < numExperts && e < 1024 else { continue }
            let xRow = xF16[slot / g.xDivisor].asType(.float32).reshaped(1, g.inFeatures)
            for rg in 0 ..< g.rowGroups {
                let idx = e * g.rowGroups + rg
                let w = cachedWeights[idx] ?? {
                    let fmt = LAMQStageFormat(rawValue: kfs[idx]) ?? .rtr4
                    let slice = LAMQDenseStageSlice(
                        format: fmt, rows: rowsPerGroup,
                        offsets: LAMQSliceOffsets(code: cos[idx], scale: sos[idx], lut: Int(los[idx])))
                    let mat = dequantizeMatrixReference(slice: slice, weights: request.weights, inFeatures: g.inFeatures).asType(.float32)
                    cachedWeights[idx] = mat
                    return mat
                }()
                let yPart = matmul(xRow, w.T).reshaped(-1)
                eval(yPart)
                let vals = yPart.asArray(Float.self)
                let dstBase = slot * g.outFeatures + rg * rowsPerGroup
                for r in 0 ..< rowsPerGroup { out[dstBase + r] = vals[r] }
            }
        }
        return MLXArray(out, [ns, g.outFeatures])
    }
}
