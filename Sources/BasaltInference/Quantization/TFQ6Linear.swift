import BasaltCore
import Foundation
import MLX
import MLXNN

package final class TFQ6Linear: Linear, Quantized {
    @ParameterInfo(key: "words") package var words: MLXArray
    @ParameterInfo(key: "scales") package var scales: MLXArray
    @ParameterInfo(key: "rb_rates") package var rbRates: MLXArray
    @ParameterInfo(key: "rb_woffs") package var rbWOffs: MLXArray
    @ParameterInfo(key: "su") package var su: MLXArray?
    @ParameterInfo(key: "sv") package var sv: MLXArray?
    @ParameterInfo(key: "bias") package var biasParam: MLXArray?

    package let params: TFQ6LayerParams

    package var groupSize: Int { 128 }
    package var bits: Int { max(1, (params.fixedRateX2 > 0 ? params.fixedRateX2 : 4) / 2) }
    package var mode: QuantizationMode { .affine }

    package init(
        words: MLXArray,
        scales: MLXArray,
        rbRates: MLXArray,
        rbWOffs: MLXArray,
        su: MLXArray? = nil,
        sv: MLXArray? = nil,
        bias: MLXArray? = nil,
        params: TFQ6LayerParams
    ) {
        self._words.wrappedValue = words
        self._scales.wrappedValue = scales
        self._rbRates.wrappedValue = rbRates
        self._rbWOffs.wrappedValue = rbWOffs
        self._su.wrappedValue = su
        self._sv.wrappedValue = sv
        self._biasParam.wrappedValue = bias
        let placeholder = MLXArray.zeros([1, 1], dtype: .float16)
        self.params = params
        super.init(weight: placeholder, bias: nil)
    }

    package var denseBuffers: TFQ6DenseBuffers {
        TFQ6DenseBuffers(words: words, scales: scales, rbRates: rbRates, rbWOffs: rbWOffs, su: su, sv: sv, params: params)
    }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = TFQ6MetalKernels.matmul(x, buffers: denseBuffers)
        if let biasParam {
            y = y + biasParam.asType(y.dtype)
        }
        return y
    }

    package static func fromEncoded(_ encoded: TFQ6EncodedMatrix, bias: MLXArray? = nil, useA8: Bool = false) -> TFQ6Linear {
        let nbr = encoded.rows / 128
        let rbRates = MLXArray([UInt8](repeating: UInt8(encoded.rateX2), count: nbr))
        let strideWords = UInt64(encoded.cols / 128) * 256 * UInt64(encoded.rateX2)
        var offs = [UInt64]()
        offs.reserveCapacity(nbr)
        for br in 0 ..< nbr { offs.append(UInt64(br) * strideWords) }
        let rbWOffs = MLXArray(offs)
        let params = TFQ6LayerParams(
            rows: encoded.rows,
            cols: encoded.cols,
            origRows: encoded.origRows,
            origCols: encoded.origCols,
            fixedRateX2: encoded.rateX2,
            hasSU: encoded.su != nil,
            hasSV: encoded.sv != nil,
            useA8: useA8
        )
        return TFQ6Linear(
            words: encoded.words,
            scales: encoded.scales,
            rbRates: rbRates,
            rbWOffs: rbWOffs,
            su: encoded.su,
            sv: encoded.sv,
            bias: bias,
            params: params
        )
    }
}

package final class TFQ6SwitchLinear: SwitchLinear {
    @ParameterInfo(key: "words") package var words: MLXArray
    @ParameterInfo(key: "scales") package var scales: MLXArray
    @ParameterInfo(key: "rb_rates") package var rbRates: MLXArray
    @ParameterInfo(key: "su") package var su: MLXArray?
    @ParameterInfo(key: "sv") package var sv: MLXArray?

    package let params: TFQ6LayerParams
    package let expertCount: Int

    package init(
        words: MLXArray,
        scales: MLXArray,
        rbRates: MLXArray,
        su: MLXArray? = nil,
        sv: MLXArray? = nil,
        expertCount: Int,
        params: TFQ6LayerParams
    ) {
        self._words.wrappedValue = words
        self._scales.wrappedValue = scales
        self._rbRates.wrappedValue = rbRates
        self._su.wrappedValue = su
        self._sv.wrappedValue = sv
        self.expertCount = expertCount
        self.params = params
        super.init(inputDims: params.origCols, outputDims: params.origRows, numExperts: expertCount, bias: false)
    }

    package var switchBuffers: TFQ6SwitchBuffers {
        TFQ6SwitchBuffers(words: words, scales: scales, rates: rbRates, su: su, sv: sv, params: params)
    }

    package override func callAsFunction(
        _ x: MLXArray,
        _ indices: MLXArray,
        sortedIndices: Bool = false
    ) -> MLXArray {
        _ = sortedIndices
        return TFQ6MetalKernels.switchLinear(x: x, expertInds: indices, buffers: switchBuffers)
    }
}
