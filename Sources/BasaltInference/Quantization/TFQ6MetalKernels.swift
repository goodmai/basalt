import BasaltCore
import Foundation
import MLX

package struct TFQ6LayerParams: Sendable {
    package struct Shape: Sendable {
        package let rows: Int
        package let cols: Int
        package init(_ rows: Int, _ cols: Int) { self.rows = rows; self.cols = cols }
    }

    package struct Flags: Sendable {
        package let hasSU: Bool
        package let hasSV: Bool
        package let useA8: Bool
        package static let none = Flags(hasSU: false, hasSV: false, useA8: false)
        package init(hasSU: Bool, hasSV: Bool, useA8: Bool) {
            self.hasSU = hasSU; self.hasSV = hasSV; self.useA8 = useA8
        }
    }

    package let rows: Int
    package let cols: Int
    package let origRows: Int
    package let origCols: Int
    package let fixedRateX2: Int
    package let hasSU: Bool
    package let hasSV: Bool
    package let useA8: Bool

    package init(
        padded: Shape,
        orig: Shape,
        fixedRateX2: Int,
        flags: Flags = .none
    ) {
        self.rows = padded.rows
        self.cols = padded.cols
        self.origRows = orig.rows
        self.origCols = orig.cols
        self.fixedRateX2 = fixedRateX2
        self.hasSU = flags.hasSU
        self.hasSV = flags.hasSV
        self.useA8 = flags.useA8
    }
}

package enum TFQ6MetalKernels {
    package static func fwhtX(
        _ x: MLXArray,
        paddedCols: Int,
        su: MLXArray? = nil
    ) -> MLXArray {
        let origK = x.dim(-1)
        let rows = x.size / max(1, origK)
        let x2d = contiguous(x.reshaped(rows, origK))
        let suArr = su.map { contiguous($0.asType(.float16)) } ?? MLXArray([Float16(1.0)])
        let meta = MLXArray([UInt32(rows), UInt32(paddedCols), UInt32(origK), UInt32(su != nil ? 1 : 0)])
        let nbc = paddedCols / 128
        return tfq6FwhtXKernel(
            [x2d, suArr, meta],
            template: [("T", x2d.dtype)],
            grid: (nbc * 32, rows, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[rows, paddedCols]],
            outputDTypes: [.float32]
        )[0]
    }

    package static func dequantizeMatrix(_ buffers: TFQ6DenseBuffers, outputDType: DType = .float32) -> MLXArray {
        let params = buffers.params
        let nbr = params.rows / 128
        let nbc = params.cols / 128
        let suArr = buffers.su.map { contiguous($0.asType(.float16)) } ?? MLXArray([Float16(1.0)])
        let svArr = buffers.sv.map { contiguous($0.asType(.float16)) } ?? MLXArray([Float16(1.0)])
        let meta = MLXArray([UInt32(params.rows), UInt32(params.cols), UInt32(params.origRows), UInt32(params.origCols)])
        let tmp = tfq6DequantRowKernel(
            [
                contiguous(buffers.words.asType(.uint32)),
                contiguous(buffers.scales.asType(.float16)),
                contiguous(buffers.rbRates.asType(.uint8)),
                contiguous(buffers.rbWOffs.asType(.uint64)),
                meta,
            ],
            template: [],
            grid: (nbc * 256, nbr, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[params.rows, params.cols]],
            outputDTypes: [.float32]
        )[0]
        return tfq6DequantColKernel(
            [tmp, suArr, svArr, meta],
            template: [
                ("T", outputDType),
                ("has_su_val", params.hasSU),
                ("has_sv_val", params.hasSV),
            ],
            grid: (nbr * 32, params.cols, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[params.origRows, params.origCols]],
            outputDTypes: [outputDType]
        )[0]
    }

    package static func matmul(_ x: MLXArray, buffers: TFQ6DenseBuffers) -> MLXArray {
        let params = buffers.params
        let leading = Array(x.shape.dropLast())
        let origC = x.dim(-1)
        let tokens = x.size / max(1, origC)
        let outType: DType = (x.dtype == .float16 || x.dtype == .bfloat16 || x.dtype == .float32) ? x.dtype : .float32
        let xClean = contiguous((x.dtype == outType ? x : x.asType(outType)).reshaped(tokens, origC))
        let suArr = buffers.su.map { contiguous($0.asType(.float16)) } ?? MLXArray([Float16(1.0)])
        let svArr = buffers.sv.map { contiguous($0.asType(.float16)) } ?? MLXArray([Float16(1.0)])
        let meta = MLXArray([
            UInt32(tokens), UInt32(params.rows), UInt32(params.cols),
            UInt32(params.origRows), UInt32(params.origCols),
        ])
        let nbr = params.rows / 128
        let template: [(String, any KernelTemplateArg)] = [
            ("T", outType), ("FIXED_RATE", params.fixedRateX2),
            ("HAS_SU", params.hasSU), ("HAS_SV", params.hasSV), ("USE_A8", params.useA8),
        ]
        let inputs = [
            xClean,
            contiguous(buffers.words.asType(.uint32)),
            contiguous(buffers.scales.asType(.float16)),
            contiguous(buffers.rbRates.asType(.uint8)),
            contiguous(buffers.rbWOffs.asType(.uint64)),
            suArr, svArr, meta,
        ]
        let rawOut: MLXArray
        if tokens == 1, !params.useA8, params.fixedRateX2 >= 1 {
            rawOut = fastDecodeMatmul(xClean, buffers: buffers, suArr: suArr, svArr: svArr, outType: outType)
        } else if tokens >= 16, !params.useA8, params.fixedRateX2 >= 1 {
            rawOut = fastPrefillMatmul(xClean, buffers: buffers, suArr: suArr, svArr: svArr, outType: outType)
        } else if tokens == 1 {
            rawOut = tfq6GemvFusedKernel(
                inputs, template: template,
                grid: (nbr * 256, tokens, 1), threadGroup: (256, 1, 1),
                outputShapes: [[tokens, params.origRows]], outputDTypes: [outType]
            )[0]
        } else {
            rawOut = tfq6GemmPrefillKernel(
                inputs, template: template,
                grid: (nbr * 256, (tokens + 7) / 8, 1), threadGroup: (256, 1, 1),
                outputShapes: [[tokens, params.origRows]], outputDTypes: [outType]
            )[0]
        }
        return (rawOut.dtype == x.dtype ? rawOut : rawOut.asType(x.dtype)).reshaped(leading + [params.origRows])
    }

    private static func moeGateUpSiLU(
        x: MLXArray, expertInds: MLXArray, gate: TFQ6SwitchBuffers, up: TFQ6SwitchBuffers
    ) -> MLXArray {
        let origC = x.dim(-1)
        let rows = x.size / max(1, origC)
        let topK = expertInds.dim(-1)
        let outType: DType = (x.dtype == .float16 || x.dtype == .bfloat16 || x.dtype == .float32) ? x.dtype : .float32
        let xClean = contiguous((x.dtype == outType ? x : x.asType(outType)).reshaped(rows, origC))
        let suArr = gate.su.map { contiguous($0.asType(.float16)) } ?? MLXArray([Float16(1.0)])
        let gsvArr = gate.sv.map { contiguous($0.asType(.float16)) } ?? MLXArray([Float16(1.0)])
        let usvArr = up.sv.map { contiguous($0.asType(.float16)) } ?? MLXArray([Float16(1.0)])
        let p = gate.params
        let numExperts = min(gate.rates.size, up.rates.size) / max(1, p.rows / 128)
        let meta = MLXArray([
            UInt32(rows), UInt32(topK), UInt32(p.rows), UInt32(p.cols),
            UInt32(p.origRows), UInt32(p.origCols), UInt32(numExperts), UInt32(0),
        ])
        let res = tfq6MoeGateUpSiLUKernel(
            [
                xClean, sanitizeExpertInds(expertInds, rows: rows, topK: topK, numExperts: numExperts),
                contiguous(gate.words.asType(.uint32)), contiguous(up.words.asType(.uint32)),
                contiguous(gate.scales.asType(.float16)), contiguous(up.scales.asType(.float16)),
                contiguous(gate.rates.asType(.uint8)), suArr, gsvArr, usvArr, meta,
            ],
            template: [("T", outType), ("HAS_SU", p.hasSU), ("HAS_SV", p.hasSV)],
            grid: ((p.rows / 128) * 256, topK, rows), threadGroup: (256, 1, 1),
            outputShapes: [[rows, topK, p.origRows]], outputDTypes: [outType]
        )[0]
        return res.dtype == x.dtype ? res : res.asType(x.dtype)
    }

    private static func moeDownSum(
        act: MLXArray, expertInds: MLXArray, routerWeights: MLXArray, down: TFQ6SwitchBuffers
    ) -> MLXArray {
        let origC = act.dim(-1)
        let topK = expertInds.dim(-1)
        let rows = expertInds.size / max(1, topK)
        let outType: DType = (act.dtype == .float16 || act.dtype == .bfloat16 || act.dtype == .float32) ? act.dtype : .float32
        let actClean = contiguous((act.dtype == outType ? act : act.asType(outType)).reshaped(rows, topK, origC))
        let suArr = down.su.map { contiguous($0.asType(.float16)) } ?? MLXArray([Float16(1.0)])
        let svArr = down.sv.map { contiguous($0.asType(.float16)) } ?? MLXArray([Float16(1.0)])
        let p = down.params
        let numExperts = down.rates.size / max(1, p.rows / 128)
        let meta = MLXArray([
            UInt32(rows), UInt32(topK), UInt32(p.rows), UInt32(p.cols),
            UInt32(p.origRows), UInt32(p.origCols), UInt32(numExperts), UInt32(0),
        ])
        let res = tfq6MoeDownSumKernel(
            [
                actClean, sanitizeExpertInds(expertInds, rows: rows, topK: topK, numExperts: numExperts),
                contiguous(routerWeights.asType(.float32).reshaped(rows, topK)),
                contiguous(down.words.asType(.uint32)), contiguous(down.scales.asType(.float16)),
                contiguous(down.rates.asType(.uint8)), suArr, svArr, meta,
            ],
            template: [("T", outType), ("HAS_SU", p.hasSU), ("HAS_SV", p.hasSV)],
            grid: ((p.rows / 128) * 256, rows, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows, p.origRows]], outputDTypes: [outType]
        )[0]
        return res.dtype == act.dtype ? res : res.asType(act.dtype)
    }
}

private let tfq6FwhtXKernel = MLXFast.metalKernel(
    name: "tfq6_fwht128_x", inputNames: ["x", "su", "meta"],
    outputNames: ["x_rot"], source: TFQ6MetalSource.fwhtXSource, header: TFQ6MetalSource.header)
private let tfq6DequantRowKernel = MLXFast.metalKernel(
    name: "tfq6_dequant_row", inputNames: ["words", "scales", "rb_rates", "rb_woffs", "meta"],
    outputNames: ["tmp"], source: TFQ6MetalSource.dequantRowSource, header: TFQ6MetalSource.header)
private let tfq6DequantColKernel = MLXFast.metalKernel(
    name: "tfq6_dequant_col", inputNames: ["tmp", "su", "sv", "meta"],
    outputNames: ["out"], source: TFQ6MetalSource.dequantColSource, header: TFQ6MetalSource.header)
private let tfq6GemvFusedKernel = MLXFast.metalKernel(
    name: "tfq6_gemv_fused", inputNames: ["x", "words", "scales", "rb_rates", "rb_woffs", "su", "sv", "meta"],
    outputNames: ["y"], source: TFQ6MetalSource.gemvFusedSource, header: TFQ6MetalSource.header)
private let tfq6GemmPrefillKernel = MLXFast.metalKernel(
    name: "tfq6_gemm_prefill", inputNames: ["x", "words", "scales", "rb_rates", "rb_woffs", "su", "sv", "meta"],
    outputNames: ["y"], source: TFQ6MetalSource.gemmPrefillSource, header: TFQ6MetalSource.header)
private let tfq6MoeGateUpSiLUKernel = MLXFast.metalKernel(
    name: "tfq6_moe_gate_up_silu",
    inputNames: ["x", "expert_inds", "gate_words", "up_words", "gate_scales", "up_scales", "rates", "su", "gate_sv", "up_sv", "meta"],
    outputNames: ["out"], source: TFQ6MetalSource.moeGateUpSiLUSource, header: TFQ6MetalSource.header)
package struct TFQ6SwitchBuffers {
    package let words: MLXArray
    package let scales: MLXArray
    package let rates: MLXArray
    package let su: MLXArray?
    package let sv: MLXArray?
    package let params: TFQ6LayerParams

    package init(
        words: MLXArray, scales: MLXArray, rates: MLXArray,
        su: MLXArray? = nil, sv: MLXArray? = nil, params: TFQ6LayerParams
    ) {
        self.words = words
        self.scales = scales
        self.rates = rates
        self.su = su
        self.sv = sv
        self.params = params
    }
}

package struct TFQ6DenseBuffers {
    package struct Equilibration {
        package let su: MLXArray?
        package let sv: MLXArray?
        package static var none: Equilibration { Equilibration(su: nil, sv: nil) }
        package init(su: MLXArray? = nil, sv: MLXArray? = nil) { self.su = su; self.sv = sv }
    }

    package let words: MLXArray
    package let scales: MLXArray
    package let rbRates: MLXArray
    package let rbWOffs: MLXArray
    package let su: MLXArray?
    package let sv: MLXArray?
    package let params: TFQ6LayerParams

    package init(
        words: MLXArray, scales: MLXArray, rbRates: MLXArray, rbWOffs: MLXArray,
        equilibration: Equilibration = .none, params: TFQ6LayerParams
    ) {
        self.words = words
        self.scales = scales
        self.rbRates = rbRates
        self.rbWOffs = rbWOffs
        self.su = equilibration.su
        self.sv = equilibration.sv
        self.params = params
    }
}

extension TFQ6MetalKernels {
    private static func sanitizeExpertInds(
        _ expertInds: MLXArray,
        rows: Int,
        topK: Int,
        numExperts: Int
    ) -> MLXArray {
        if expertInds.dtype == .int32 || expertInds.dtype == .uint32 {
            return contiguous(expertInds.asType(.uint32).reshaped(rows, topK))
        }
        let sentinel = MLXArray(UInt32.max)
        let valid: MLXArray
        if expertInds.dtype == .uint64 {
            valid = expertInds .< MLXArray(UInt64(max(0, numExperts)))
        } else {
            let i64 = expertInds.asType(.int64)
            valid = (i64 .>= Int64(0)) .&& (i64 .< Int64(max(0, numExperts)))
        }
        return contiguous(which(valid, expertInds.asType(.uint32), sentinel).reshaped(rows, topK))
    }

    package static func switchLinear(
        x: MLXArray,
        expertInds: MLXArray,
        buffers: TFQ6SwitchBuffers
    ) -> MLXArray {
        let origC = x.dim(-1)
        let topK = expertInds.dim(-1)
        let rows = expertInds.size / max(1, topK)
        let xRows = x.size / max(1, origC)
        let xPerSlot: UInt32 = xRows == expertInds.size ? 1 : 0
        let outType: DType = (x.dtype == .float16 || x.dtype == .bfloat16 || x.dtype == .float32) ? x.dtype : .float32
        let xClean = contiguous((x.dtype == outType ? x : x.asType(outType)).reshaped(xRows, origC))
        let suArr = buffers.su.map { contiguous($0.asType(.float16)) } ?? MLXArray([Float16(1.0)])
        let svArr = buffers.sv.map { contiguous($0.asType(.float16)) } ?? MLXArray([Float16(1.0)])
        let numExperts = buffers.rates.size / max(1, buffers.params.rows / 128)
        let meta = MLXArray([
            UInt32(rows), UInt32(topK), UInt32(buffers.params.rows), UInt32(buffers.params.cols),
            UInt32(buffers.params.origRows), UInt32(buffers.params.origCols), xPerSlot, UInt32(numExperts),
        ])
        let nbr = buffers.params.rows / 128
        let res = tfq6SwitchLinearKernel(
            [
                xClean,
                sanitizeExpertInds(expertInds, rows: rows, topK: topK, numExperts: numExperts),
                contiguous(buffers.words.asType(.uint32)),
                contiguous(buffers.scales.asType(.float16)),
                contiguous(buffers.rates.asType(.uint8)),
                suArr, svArr, meta,
            ],
            template: [("T", outType), ("HAS_SU", buffers.params.hasSU), ("HAS_SV", buffers.params.hasSV)],
            grid: (nbr * 256, topK, rows),
            threadGroup: (256, 1, 1),
            outputShapes: [Array(expertInds.shape) + [buffers.params.origRows]],
            outputDTypes: [outType]
        )[0]
        return res.dtype == x.dtype ? res : res.asType(x.dtype)
    }

    package static func canUseSharedFusedGateUp(
        gate: TFQ6SwitchBuffers,
        up: TFQ6SwitchBuffers
    ) -> Bool {
        let gp = gate.params
        let upP = up.params
        return !gp.hasSU && !upP.hasSU
            && !gp.useA8 && !upP.useA8
            && gp.rows == upP.rows && gp.cols == upP.cols
            && gp.origRows == upP.origRows && gp.origCols == upP.origCols
            && gp.fixedRateX2 > 0 && gp.fixedRateX2 == upP.fixedRateX2
            && gp.hasSV == upP.hasSV
    }

    package static func fusedMoE(
        x: MLXArray,
        expertInds: MLXArray,
        routerWeights: MLXArray,
        gate: TFQ6SwitchBuffers,
        up: TFQ6SwitchBuffers,
        down: TFQ6SwitchBuffers
    ) -> MLXArray {
        let act: MLXArray
        if canUseSharedFusedGateUp(gate: gate, up: up) {
            act = moeGateUpSiLU(x: x, expertInds: expertInds, gate: gate, up: up)
        } else {
            let gOut = switchLinear(x: x, expertInds: expertInds, buffers: gate)
            let uOut = switchLinear(x: x, expertInds: expertInds, buffers: up)
            let g32 = gOut.asType(.float32)
            act = (g32 * sigmoid(g32)).asType(gOut.dtype) * uOut
        }
        return moeDownSum(act: act, expertInds: expertInds, routerWeights: routerWeights, down: down)
    }
}

private let tfq6SwitchLinearKernel = MLXFast.metalKernel(
    name: "tfq6_switch_linear",
    inputNames: ["x", "expert_inds", "words", "scales", "rates", "su", "sv", "meta"],
    outputNames: ["out"], source: TFQ6MetalSource.switchLinearSource, header: TFQ6MetalSource.header)

private let tfq6MoeDownSumKernel = MLXFast.metalKernel(
    name: "tfq6_moe_down_sum",
    inputNames: ["act", "expert_inds", "router_weights", "words", "scales", "rates", "su", "sv", "meta"],
    outputNames: ["out"], source: TFQ6MetalSource.moeDownSumSource, header: TFQ6MetalSource.header)
