import BasaltCore
import Foundation
import MLX
import MLXNN

package final class StaticW4A8Linear: QuantizedLinear {
    @ParameterInfo(key: "act_scales") package var actScales: MLXArray?

    package init(replacing layer: QuantizedLinear, actScales: MLXArray? = nil) {
        self._actScales.wrappedValue = actScales
        super.init(
            weight: layer.weight, bias: layer.bias, scales: layer.scales,
            biases: layer.biases, groupSize: layer.groupSize, bits: layer.bits)
        freeze()
        train(false)
    }

    private init(
        weight: MLXArray, scales: MLXArray, biases: MLXArray,
        actScales: MLXArray?, groupSize: Int, bits: Int
    ) {
        self._actScales.wrappedValue = actScales
        super.init(
            weight: weight, bias: nil, scales: scales,
            biases: biases, groupSize: groupSize, bits: bits)
        freeze()
        train(false)
    }

    package static func placeholder(
        replacing linear: Linear,
        actScales: MLXArray?,
        groupSize: Int,
        bits: Int
    ) -> StaticW4A8Linear {
        let (outputs, inputs) = linear.shape
        let layer = StaticW4A8Linear(
            weight: MLXArray.zeros([outputs, (inputs * bits) / 32], dtype: .uint32),
            scales: MLXArray.zeros([outputs, inputs / groupSize], dtype: .bfloat16),
            biases: MLXArray.zeros([outputs, inputs / groupSize], dtype: .bfloat16),
            actScales: actScales, groupSize: groupSize, bits: bits)
        if let bias = linear.bias {
            layer.bias = bias
        }
        return layer
    }

    package func validateActScales() throws(BasaltError) {
        let (_, inputs) = shape
        guard let actScales else {
            throw .invalidRequestStructure(details: "static W4A8: missing act_scales for layer with inputs \(inputs)")
        }
        guard actScales.dtype.isFloatingPoint else {
            throw .invalidRequestStructure(details: "static W4A8: act_scales must be floating-point, got \(actScales.dtype)")
        }
        _ = try QATStaticActivationSpec.inferredGranularity(shape: actScales.shape, inputs: inputs)
        let values = actScales.asType(.float32).asArray(Float.self)
        try QATStaticActivationSpec.validateScaleValues(values)
    }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard !training, let actScales else { return super.callAsFunction(x) }
        return StaticW4A8Matmul.linear(x, layer: self, actScales: actScales)
    }
}

package enum StaticW4A8Matmul {
    package static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]
    package static let supportedBits: Set<Int> = [4, 8]
    package static let supportedGroups: Set<Int> = [32, 64, 128]
    static let rowsPerThreadgroup = 4

    package static func supports(_ x: MLXArray, layer: QuantizedLinear, actScales: MLXArray) -> Bool {
        let (outputs, inputs) = layer.shape
        return canDispatch(x, layer: layer, actScales: actScales, k: inputs, nOut: outputs) != nil
    }

    package static func linear(_ x: MLXArray, layer: QuantizedLinear, actScales: MLXArray) -> MLXArray {
        if Device.defaultDevice() == .gpu,
           [x, layer.weight, layer.scales, layer.biases, layer.bias, actScales].contains(where: { $0?.dtype == .float64 }) {
            return Device.withDefaultDevice(.cpu) { linear(x, layer: layer, actScales: actScales) }
        }
        let origType = x.dtype
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let nOut = layer.weight.ndim >= 2 ? layer.weight.dim(0) : 0
        let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [nOut]
        guard k > 0, nOut > 0, x.size > 0 else {
            let zeros = MLXArray.zeros(outShape, dtype: origType)
            return layer.bias.map { zeros + $0.asType(origType) } ?? zeros
        }
        guard let (actMode, actGroup) = canDispatch(x, layer: layer, actScales: actScales, k: k, nOut: nOut),
              let biases = layer.biases else {
            return fallback(x, layer: layer, actScales: actScales)
        }
        let rows = x.size / k
        let mTile = MACaQFusedMatmul.selectMTile(rows: rows)
        let mBlocks = (rows + mTile - 1) / mTile
        let nGroups = (nOut + rowsPerThreadgroup - 1) / rowsPerThreadgroup
        let dummy = MLXArray.zeros([2], dtype: origType)
        let sClean = MACaQFusedMatmul.cleanDType(layer.scales)
        let qbClean = MACaQFusedMatmul.cleanDType(biases)
        let asClean = MACaQFusedMatmul.cleanDType(actScales).reshaped(max(1, actScales.size))
        let bClean = layer.bias.map(MACaQFusedMatmul.cleanDType) ?? dummy
        let shapeInfo = MLXArray([Int32(rows), Int32(nOut), Int32(k), Int32(layer.weight.dim(1))])
        let out = staticW4A8Kernel(
            [x.reshaped(rows, k), layer.weight, sClean, qbClean, asClean, bClean.reshaped(bClean.size), shapeInfo],
            template: [
                ("T", origType), ("TS", sClean.dtype), ("TQB", qbClean.dtype),
                ("TAS", asClean.dtype), ("TB", bClean.dtype),
                ("BITS", layer.bits), ("G", layer.groupSize),
                ("ACT_MODE", actMode), ("ACT_G", actGroup),
                ("HAS_BIAS", layer.bias != nil), ("MTILE", mTile),
            ],
            grid: (32, nGroups * rowsPerThreadgroup, mBlocks),
            threadGroup: (32, rowsPerThreadgroup, 1),
            outputShapes: [[rows, nOut]],
            outputDTypes: [origType]
        )[0]
        return out.reshaped(outShape)
    }

    private static func canDispatch(
        _ x: MLXArray, layer: QuantizedLinear, actScales: MLXArray, k: Int, nOut: Int
    ) -> (mode: Int, groupSize: Int)? {
        guard Device.defaultDevice() == .gpu,
              x.ndim >= 1, x.dim(-1) == k, k > 0, nOut > 0,
              supportedDTypes.contains(x.dtype),
              layer.mode == .affine, layer.globalScale == nil,
              supportedBits.contains(layer.bits),
              supportedGroups.contains(layer.groupSize),
              k.isMultiple(of: layer.groupSize),
              layer.weight.ndim == 2, layer.weight.dtype == .uint32,
              layer.weight.dim(0) == nOut, layer.weight.dim(1) == (k * layer.bits) / 32,
              layer.scales.shape == [nOut, k / layer.groupSize],
              layer.biases?.shape == [nOut, k / layer.groupSize],
              actScales.dtype.isFloatingPoint,
              layer.bias.map({ $0.ndim == 1 && $0.dim(0) == nOut }) ?? true,
              let spec = try? QATStaticActivationSpec.inferredGranularity(shape: actScales.shape, inputs: k) else {
            return nil
        }
        return switch spec.granularity {
        case .perTensor: (0, 1)
        case .perChannel: (1, 1)
        case .perGroup: (2, spec.groupSize)
        }
    }

    private static func fallback(_ x: MLXArray, layer: QuantizedLinear, actScales: MLXArray) -> MLXArray {
        let origType = x.dtype
        let k = x.ndim > 0 ? x.dim(-1) : 0
        guard k > 0, let spec = try? QATStaticActivationSpec.inferredGranularity(shape: actScales.shape, inputs: k) else {
            return quantizedFallback(x, layer: layer, origType: origType)
        }
        let hostX = x.asType(.float32).asArray(Float.self)
        let scales = actScales.asType(.float32).asArray(Float.self)
        var qx = [Float](repeating: 0, count: hostX.count)
        for i in 0 ..< hostX.count {
            let col = i % k
            let sc: Float = switch spec.granularity {
            case .perTensor: scales[0]
            case .perChannel: scales[col]
            case .perGroup: scales[col / spec.groupSize]
            }
            qx[i] = BasaltMetalSubstrate.cpuFP8E4M3QuantDequant(hostX[i], scale: sc)
        }
        return quantizedFallback(MLXArray(qx, x.shape).asType(.float32), layer: layer, origType: origType)
    }

    private static func quantizedFallback(_ x: MLXArray, layer: QuantizedLinear, origType: DType) -> MLXArray {
        let xIn = supportedDTypes.contains(x.dtype) ? x : x.asType(.float32)
        let sIn = supportedDTypes.contains(layer.scales.dtype) ? layer.scales : layer.scales.asType(.float32)
        let bIn = layer.biases.map { supportedDTypes.contains($0.dtype) ? $0 : $0.asType(.float32) }
        var out = MLX.quantizedMM(
            xIn, layer.weight, scales: sIn, biases: bIn,
            transpose: true, groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode)
        if let bias = layer.bias {
            out = out + bias.asType(out.dtype)
        }
        return out.dtype == origType ? out : out.asType(origType)
    }
}

private enum StaticW4A8MSL {
    static let source = """
        const int M = int(shapes[0]);
        const int N = int(shapes[1]);
        const int K = int(shapes[2]);
        const int WPR = int(shapes[3]);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int n = int(threadgroup_position_in_grid.y) * 4 + sg;
        const int m0 = int(threadgroup_position_in_grid.z) * MTILE;
        if (n >= N || m0 >= M) { return; }
        const int KG = K / G;
        auto w_row = w + size_t(n) * size_t(WPR);
        auto s_row = scales + size_t(n) * size_t(KG);
        auto b_row = qbiases + size_t(n) * size_t(KG);
        float acc[MTILE];
        for (int r = 0; r < MTILE; ++r) { acc[r] = 0.0f; }
        for (int base = 0; base < K; base += 32) {
            const int col = base + lane;
            const float sc = (ACT_MODE == 0) ? float(act_scales[0])
                : ((ACT_MODE == 1) ? float(act_scales[col]) : float(act_scales[col / ACT_G]));
            const int g = col / G;
            const float s = float(s_row[g]);
            const float b = float(b_row[g]);
            const bool validScale = isfinite(sc) && sc > 0.0f;
            float wv;
            if (BITS == 4) {
                const uint nib = (w_row[col >> 3] >> uint((col & 7) * 4)) & 15u;
                const float wf = float(as_type<half>(ushort(0x6400u | nib)));
                wv = fma(s, wf, fma(-1024.0f, s, b));
            } else {
                const uint q = (w_row[col >> 2] >> uint((col & 3) * 8)) & 255u;
                wv = fma(float(q), s, b);
            }
            for (int r = 0; r < MTILE; ++r) {
                const int mr = m0 + r;
                const float xv = (mr < M) ? float(x[size_t(mr) * size_t(K) + size_t(col)]) : 0.0f;
                const float xq = (mr < M && validScale) ? basalt_quant_dequant_fp8_e4m3(xv, sc) : 0.0f;
                acc[r] = fma(xq, wv, acc[r]);
            }
        }
        for (int r = 0; r < MTILE; ++r) {
            const float total = simd_sum(acc[r]);
            const int mr = m0 + r;
            if (lane == 0 && mr < M) {
                float val = total;
                if (HAS_BIAS) { val += float(bias[n]); }
                out[size_t(mr) * size_t(N) + size_t(n)] = static_cast<T>(val);
            }
        }
        """
}

private let staticW4A8Kernel = MLXFast.metalKernel(
    name: "static_w4a8_qmm",
    inputNames: ["x", "w", "scales", "qbiases", "act_scales", "bias", "shapes"],
    outputNames: ["out"],
    source: StaticW4A8MSL.source,
    header: BasaltMetalSubstrate.combinedHeader
)
