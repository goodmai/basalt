import BasaltCore
import Foundation
import MLX
@_spi(GemmaEncoder) import MLXLLM
@_spi(GemmaEncoder) import MLXLMCommon
import MLXNN
import Synchronization

public enum LAMQFusedMatrix {
    case dense(weight: MLXArray, bias: MLXArray? = nil)
    case affine(AffineQuantizedWeights)
    case lloydMax(codes: MLXArray, scales: MLXArray, levels: MLXArray, signsIn: MLXArray, signsOut: MLXArray? = nil, bias: MLXArray? = nil, bits: Int)

    private var descriptor: (kind: LAMQFusedMatrixKind, inF: Int, outF: Int, bits: Int, gs: Int, wpr: Int, bytes: Int, bias: MLXArray?) {
        switch self {
        case .dense(let w, let bias):
            let (outF, inF) = w.ndim >= 2 ? (w.dim(0), w.dim(1)) : (0, 0)
            return (.dense, inF, outF, 16, 1, inF, max(1, w.size * 2), bias)
        case .affine(let w):
            let inF = w.groupSize > 0 && w.scales.ndim >= 2 ? w.scales.dim(1) * w.groupSize : 0
            let outF = w.scales.ndim >= 2 ? w.scales.dim(0) : 0
            let wpr = w.weight.ndim >= 2 ? w.weight.dim(1) : 0
            return (.affine, inF, outF, w.bits, w.groupSize, wpr, max(1, w.weight.size * 4), w.bias)
        case .lloydMax(let codes, let scales, _, let signsIn, _, let bias, let bits):
            let inF = signsIn.size
            let wpr = codes.dtype == .uint8 ? ((inF / 32) * bits) : (codes.ndim >= 2 ? codes.dim(1) : 0)
            return (.lloydMax, inF, scales.size, bits, 32, wpr, max(1, codes.size * (codes.dtype == .uint8 ? 1 : 4)), bias)
        }
    }

    public var kind: LAMQFusedMatrixKind { descriptor.kind }
    public var inFeatures: Int { descriptor.inF }
    public var outFeatures: Int { descriptor.outF }
    public var bits: Int { descriptor.bits }
    public var groupSize: Int { descriptor.gs }
    public var bias: MLXArray? { descriptor.bias }
    var codeWordWidth: Int { descriptor.wpr }
    var estimatedBytes: Int { descriptor.bytes }

    package static func fromModule(_ module: Module) -> LAMQFusedMatrix? {
        if let lamq = module as? LAMQTrellisLinear, lamq.format.isLloydMax {
            return .lloydMax(codes: lamq.weight, scales: lamq.scales, levels: lamq.lut, signsIn: lamq.signsIn, signsOut: lamq.signsOut, bias: lamq.bias, bits: lamq.bits)
        }
        if let ql = module as? QuantizedLinear, type(of: module) == QuantizedLinear.self {
            let weights = AffineQuantizedWeights(ql)
            return (weights.mode == .affine && weights.globalScale == nil) ? .affine(weights) : nil
        }
        if let linear = module as? Linear, type(of: module) == Linear.self {
            return .dense(weight: linear.weight, bias: linear.bias)
        }
        return nil
    }
}

public struct LAMQFusedStage {
    struct NormWeights { let wa, wb, scl: MLXArray? }
    struct PreparedDispatch {
        let kernel: MLXFast.MLXFastKernel
        let template: [(String, any KernelTemplateArg)]
        let fixedInputs: [MLXArray]
        let gridTGCount: Int
        let outFeatures: [Int]
        let outRotations: [SylvesterPaleyRHTFactors?]
        let biases: [MLXArray?]
    }

    private static let kernelCache = Synchronization::Mutex<[LAMQStageKernelSpec: MLXFast.MLXFastKernel]>([:])
    private static let maxBudgetDefault = 80
    private static let narrowBudgetDefault = 160

    public let mode: LAMQFusedStageMode
    public let matrices: [LAMQFusedMatrix]
    public let wa, wb, layerScale: MLXArray?
    public let eps: Float
    public let inFeatures: Int
    public let isMetalEligible: Bool
    private let prepared: PreparedDispatch?

    public init(mode: LAMQFusedStageMode, matrices: [LAMQFusedMatrix], wa: MLXArray? = nil, wb: MLXArray? = nil, layerScale: MLXArray? = nil, eps: Float = 1e-6) {
        (self.mode, self.matrices, self.wa, self.wb, self.layerScale, self.eps) = (mode, matrices, wa, wb, layerScale, eps)
        self.inFeatures = matrices.first?.inFeatures ?? 0
        self.prepared = Self.prepareDispatch(mode: mode, matrices: matrices, norms: NormWeights(wa: wa, wb: wb, scl: layerScale), eps: eps)
        self.isMetalEligible = self.prepared != nil
    }

    public func callAsFunction(_ x0: MLXArray, _ x1: MLXArray? = nil, useMetal: Bool = true) -> LAMQFusedStageOutput {
        guard useMetal, Device.defaultDevice() == .gpu, let prepared,
              x0.ndim >= 1, x0.dim(-1) == inFeatures, x0.size == inFeatures,
              Self.secondInputMatches(mode: mode, x0: x0, x1: x1)
        else {
            let reason = Device.defaultDevice() == .gpu ? "ineligible_stage_or_shape" : "cpu_device"
            NativeKernelStatusRegistry.shared.recordKernelFallback("lamq_fused_decode_fastpath", category: "lamq_decode", reason: reason)
            return reference(x0, x1)
        }
        var ins: [MLXArray] = [contiguous(x0.reshaped(-1).asType(.bfloat16))]
        if let x1, (mode.emitsHidden || mode == .geglu) { ins.append(contiguous(x1.reshaped(-1).asType(.bfloat16))) }
        ins.append(contentsOf: prepared.fixedInputs)
        let tgThreads = LAMQFusedDecodeMSL.rowsPerTG * 32
        let shapes = (mode.emitsHidden ? [[inFeatures]] : []) + prepared.outFeatures.map { [$0] }
        let raw = prepared.kernel(
            ins, template: prepared.template,
            grid: (prepared.gridTGCount * tgThreads, 1, 1), threadGroup: (tgThreads, 1, 1),
            outputShapes: shapes, outputDTypes: [DType](repeating: .bfloat16, count: shapes.count)
        )
        NativeKernelStatusRegistry.shared.recordKernelHit("lamq_fused_decode_fastpath", category: "lamq_decode", uses64BitOffsets: true)
        return postprocessOutputs(raw: raw, inputShape: x0.shape, prepared: prepared)
    }

    public func reference(_ x0: MLXArray, _ x1: MLXArray? = nil) -> LAMQFusedStageOutput {
        Device.defaultDevice() == .gpu && x0.dtype == .float64
            ? Device.withDefaultDevice(.cpu) { computeReference(x0, x1) }
            : computeReference(x0, x1)
    }

    static func rmsNormBF16(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
        let xf = x.asType(.float32)
        let denom = mean(xf * xf, axis: -1, keepDims: true) + eps
        let inv = MLX.where(denom .> 0, rsqrt(denom), MLXArray(Float(0)))
        let normed = (xf * inv).asType(.bfloat16)
        return (normed.asType(.float32) * weight.asType(.bfloat16).asType(.float32)).asType(.bfloat16)
    }
}

private extension LAMQFusedStage {
    struct StageBuildMeta {
        let bufDType: DType
        let hasLM: Bool
        let lvn, pmSize, lpr, width: Int
        let layout: LAMQFusedRotationLayout?
        let dims: [UInt32]
    }

    func postprocessOutputs(raw: [MLXArray], inputShape: [Int], prepared: PreparedDispatch) -> LAMQFusedStageOutput {
        let leading = Array(inputShape.dropLast())
        let hidden = mode.emitsHidden ? raw[0].reshaped(inputShape) : nil
        let start = mode.emitsHidden ? 1 : 0
        let outs: [MLXArray] = (0 ..< prepared.outFeatures.count).map { idx in
            var y = raw[start + idx]
            let bias = prepared.biases[idx]
            if let outRot = prepared.outRotations[idx] {
                y = SylvesterPaleyRHT.inverse(y.asType(.float32), factors: outRot, bias: bias, outputDType: .bfloat16)
            } else if let bias {
                y = (y.asType(.float32) + bias.asType(.float32)).asType(.bfloat16)
            }
            return y.reshaped(leading + [prepared.outFeatures[idx]])
        }
        return LAMQFusedStageOutput(hidden: hidden, outputs: outs)
    }

    static func secondInputMatches(mode: LAMQFusedStageMode, x0: MLXArray, x1: MLXArray?) -> Bool {
        switch mode {
        case .plain, .norm: true
        case .resid, .geglu: x1.map { $0.shape == x0.shape } ?? false
        }
    }

    static func lanesPerRow(_ width: Int) -> Int {
        let g = width / 32
        return g >= 96 ? 32 : (g >= 24 ? 16 : (g >= 8 ? 8 : 4))
    }

    static func prepareDispatch(mode: LAMQFusedStageMode, matrices: [LAMQFusedMatrix], norms: NormWeights, eps: Float) -> PreparedDispatch? {
        guard !matrices.isEmpty, matrices.count <= 3, eps.isFinite, eps >= 0 else { return nil }
        let width = matrices[0].inFeatures
        guard width > 0, matrices.allSatisfy({ validMatrix($0, expectedWidth: width) }),
              normsValid(mode: mode, width: width, norms: norms)
        else { return nil }
        let hasLM = matrices.contains { $0.kind == .lloydMax }
        let layout = hasLM ? LAMQFusedRotationLayout.build(for: width) : nil
        if hasLM && layout == nil { return nil }
        let maxLMBits = matrices.filter { $0.kind == .lloydMax }.map(\.bits).max() ?? 1
        let lvn = hasLM ? (1 << maxLMBits) : 1
        let pmSize = (hasLM && (layout?.c ?? 1) > 1) ? ((layout?.c ?? 1) * (layout?.c ?? 1)) : 1
        guard let bufDType = selectBufferDType(width: width, lvn: lvn, pmSize: pmSize) else { return nil }
        let lpr = width >= 32 ? lanesPerRow(width) : 4
        let tgPlan = buildThreadgroupPlan(matrices: matrices, width: width, lpr: lpr)
        let meta = StageBuildMeta(bufDType: bufDType, hasLM: hasLM, lvn: lvn, pmSize: pmSize, lpr: lpr, width: width, layout: layout, dims: tgPlan.dims)
        let outRots = matrices.map { matrix -> SylvesterPaleyRHTFactors? in
            guard case .lloydMax(_, _, _, _, let sOut?, _, _) = matrix else { return nil }
            return SylvesterPaleyRHT.factors(dimension: matrix.outFeatures, signs: sOut)
        }
        return PreparedDispatch(
            kernel: cachedKernel(for: LAMQStageKernelSpec(mode: mode, kinds: matrices.map(\.kind), rotate: hasLM, eps: eps)),
            template: buildTemplate(meta: meta, matrices: matrices),
            fixedInputs: buildFixedInputs(mode: mode, matrices: matrices, norms: norms, meta: meta),
            gridTGCount: tgPlan.totalTG, outFeatures: matrices.map(\.outFeatures), outRotations: outRots, biases: matrices.map(\.bias)
        )
    }

    static func validMatrix(_ matrix: LAMQFusedMatrix, expectedWidth: Int) -> Bool {
        guard matrix.inFeatures == expectedWidth, matrix.outFeatures > 0 else { return false }
        switch matrix {
        case .dense(let w, _): return w.ndim == 2 && [.float16, .bfloat16, .float32].contains(w.dtype)
        case .affine(let w): return validAffine(w, expectedWidth: expectedWidth)
        case .lloydMax(let codes, let scales, let levels, _, _, _, let bits):
            return validLloydMax(codes: codes, scales: scales, levels: levels, bits: bits, width: expectedWidth)
        }
    }

    static func validAffine(_ w: AffineQuantizedWeights, expectedWidth: Int) -> Bool {
        let gs = w.groupSize
        let validDTypes: Set<DType> = [.float16, .bfloat16, .float32]
        return w.mode == .affine && w.globalScale == nil && w.weight.dtype == .uint32
            && [2, 3, 4, 5, 6, 8].contains(w.bits) && gs >= 32 && gs.isMultiple(of: 32)
            && expectedWidth.isMultiple(of: gs) && w.weight.ndim == 2 && w.scales.ndim == 2
            && validDTypes.contains(w.scales.dtype) && w.weight.dim(1) == (expectedWidth * w.bits) / 32
            && (w.biases.map { $0.shape == w.scales.shape && validDTypes.contains($0.dtype) } ?? false)
    }

    static func validLloydMax(codes: MLXArray, scales: MLXArray, levels: MLXArray, bits: Int, width: Int) -> Bool {
        let validDTypes: Set<DType> = [.float16, .bfloat16, .float32]
        return width >= 32 && width.isMultiple(of: 32) && [2, 3, 4, 5, 6, 8].contains(bits)
            && codes.ndim == 2 && codes.dim(0) == scales.size && validDTypes.contains(scales.dtype)
            && (codes.dtype == .uint32 || codes.dtype == .uint8) && levels.size >= (1 << bits)
    }

    static func normsValid(mode: LAMQFusedStageMode, width: Int, norms: NormWeights) -> Bool {
        switch mode {
        case .plain, .geglu: true
        case .norm: (norms.wa?.size ?? 0) == width
        case .resid(let secondNorm, let hasScale):
            (norms.wa?.size ?? 0) == width && (!secondNorm || (norms.wb?.size ?? 0) == width) && (!hasScale || (norms.scl?.size ?? 0) >= 1)
        }
    }
}

private extension LAMQFusedStage {
    static func selectBufferDType(width: Int, lvn: Int, pmSize: Int) -> DType? {
        let xsSlots = ((width + 31) / 32) * LAMQFusedDecodeMSL.strideXP
        let fixedBytes = (lvn + 2 * LAMQFusedDecodeMSL.rowsPerTG + pmSize) * 4
        if xsSlots * 4 + fixedBytes <= LAMQFusedDecodeMSL.maxSRAMBytes { return .float32 }
        return xsSlots * 2 + fixedBytes <= LAMQFusedDecodeMSL.maxSRAMBytes ? .float16 : nil
    }

    static func buildThreadgroupPlan(matrices: [LAMQFusedMatrix], width: Int, lpr: Int) -> (dims: [UInt32], totalTG: Int) {
        let baseBudget = (width <= 2048 ? narrowBudgetDefault : maxBudgetDefault) * matrices.count
        let totalBytes = max(1, matrices.reduce(0) { $0 + $1.estimatedBytes })
        let codedRPT = LAMQFusedDecodeMSL.rowsPerTG * (32 / lpr)
        var (tg0, dims) = (0, [UInt32]())
        for matrix in matrices {
            let rpt = matrix.kind == .dense ? LAMQFusedDecodeMSL.rowsPerTG : codedRPT
            let blocks = max(1, (matrix.outFeatures + rpt - 1) / rpt)
            let share = Int((Double(baseBudget) * Double(matrix.estimatedBytes) / Double(totalBytes)).rounded())
            let ntg = max(1, min(blocks, share))
            dims.append(contentsOf: [UInt32(matrix.outFeatures), UInt32(matrix.codeWordWidth), UInt32(tg0), UInt32(ntg)])
            tg0 += ntg
        }
        while dims.count < 8 { dims.append(0) }
        return (dims, tg0)
    }

    static func buildFixedInputs(mode: LAMQFusedStageMode, matrices: [LAMQFusedMatrix], norms: NormWeights, meta: StageBuildMeta) -> [MLXArray] {
        var fixed: [MLXArray] = []
        if let wa = norms.wa, case .norm = mode { fixed.append(contiguous(wa.reshaped(-1).asType(.bfloat16))) }
        if let wa = norms.wa, case .resid = mode { fixed.append(contiguous(wa.reshaped(-1).asType(.bfloat16))) }
        if let wb = norms.wb, mode.hasSecondNorm { fixed.append(contiguous(wb.reshaped(-1).asType(.bfloat16))) }
        if let scl = norms.scl, mode.hasScale { fixed.append(contiguous(scl.reshaped(-1).asType(.bfloat16))) }
        if meta.hasLM {
            var levels = [Float](repeating: 0, count: matrices.count * 256)
            for (idx, matrix) in matrices.enumerated() {
                if case .lloydMax(_, _, let lv, _, _, _, let bits) = matrix {
                    let lvF = contiguous(lv.asType(.float32).reshaped(-1))
                    eval(lvF)
                    let host = lvF.asArray(Float.self)
                    levels.replaceSubrange((idx * 256) ..< (idx * 256 + min(1 << bits, host.count)), with: host.prefix(1 << bits))
                }
            }
            fixed.append(contentsOf: [MLXArray(levels), MLXArray(meta.layout?.pmFlat ?? [Float(1.0)])])
        }
        fixed.append(MLXArray(meta.dims))
        appendMatrixBuffers(matrices, into: &fixed)
        return fixed
    }

    static func appendMatrixBuffers(_ matrices: [LAMQFusedMatrix], into fixed: inout [MLXArray]) {
        for matrix in matrices {
            switch matrix {
            case .dense(let weight, _): fixed.append(contiguous(weight.asType(.bfloat16)))
            case .affine(let w): fixed.append(contentsOf: [contiguous(w.weight), contiguous(w.scales), contiguous(w.biases ?? w.scales)])
            case .lloydMax(let codes, let scales, _, let signsIn, _, _, _):
                let u32 = codes.dtype == .uint8 ? contiguous(codes).view(dtype: .uint32) : contiguous(codes)
                fixed.append(contentsOf: [u32, contiguous(scales.asType(.float16).reshaped(-1)), contiguous(signsIn.asType(.float32).reshaped(-1))])
            }
        }
    }

    static func buildTemplate(meta: StageBuildMeta, matrices: [LAMQFusedMatrix]) -> [(String, any KernelTemplateArg)] {
        var template: [(String, any KernelTemplateArg)] = [
            ("BUF", meta.bufDType), ("LVN", meta.lvn), ("PM_SIZE", meta.pmSize), ("ROWS", LAMQFusedDecodeMSL.rowsPerTG),
            ("LPR", meta.lpr), ("R", meta.layout?.r ?? 1), ("C", meta.layout?.c ?? 1), ("MAXJ", meta.layout?.maxJ ?? 1),
            ("N", meta.width), ("XP", LAMQFusedDecodeMSL.strideXP),
        ]
        for (idx, matrix) in matrices.enumerated() {
            if matrix.kind != .dense { template.append(("BITS\(idx)", matrix.bits)) }
            if matrix.kind == .affine { template.append(("GS\(idx)", matrix.groupSize)) }
        }
        return template
    }

    static func cachedKernel(for spec: LAMQStageKernelSpec) -> MLXFast.MLXFastKernel {
        kernelCache.withLock { cache in
            if let existing = cache[spec] { return existing }
            let kindTag = spec.kinds.map { String($0.rawValue.prefix(2)) }.joined()
            let built = MLXFast.metalKernel(
                name: "lamq_fused_\(cache.count)_\(kindTag)",
                inputNames: LAMQFusedDecodeMSL.inputNames(for: spec), outputNames: LAMQFusedDecodeMSL.outputNames(for: spec),
                source: LAMQFusedDecodeMSL.stageSource(for: spec), header: LAMQFusedDecodeMSL.header, ensureRowContiguous: true
            )
            cache[spec] = built
            NativeKernelStatusRegistry.shared.recordKernelCompile("lamq_fused_decode_fastpath", category: "lamq_decode", uses64BitOffsets: true)
            return built
        }
    }
}

private extension LAMQFusedStage {
    func computeReference(_ x0: MLXArray, _ x1: MLXArray?) -> LAMQFusedStageOutput {
        let (x0BF, x1BF) = (x0.asType(.bfloat16), x1?.asType(.bfloat16))
        let hidden: MLXArray?
        let stageInput: MLXArray
        switch mode {
        case .plain: (hidden, stageInput) = (nil, x0BF)
        case .norm: (hidden, stageInput) = (nil, Self.rmsNormBF16(x0BF, weight: wa!, eps: eps))
        case .resid(let secondNorm, let hasScale):
            let normed = Self.rmsNormBF16(x1BF!, weight: wa!, eps: eps)
            var h = (x0BF.asType(.float32) + normed.asType(.float32)).asType(.bfloat16)
            if hasScale, let layerScale { h = (h.asType(.float32) * layerScale.asType(.bfloat16).asType(.float32)).asType(.bfloat16) }
            hidden = h
            stageInput = secondNorm ? Self.rmsNormBF16(h, weight: wb!, eps: eps) : h
        case .geglu: (hidden, stageInput) = (nil, (geluApproximate(x0BF).asType(.float32) * x1BF!.asType(.float32)).asType(.bfloat16))
        }
        return LAMQFusedStageOutput(hidden: hidden, outputs: matrices.map { Self.referenceMatmul(stageInput, matrix: $0) })
    }

    static func referenceMatmul(_ x: MLXArray, matrix: LAMQFusedMatrix) -> MLXArray {
        let lead = Array(x.shape.dropLast())
        guard matrix.inFeatures > 0, matrix.outFeatures > 0 else { return MLXArray.zeros(lead + [max(0, matrix.outFeatures)], dtype: .bfloat16) }
        let x2d = x.reshaped(-1, matrix.inFeatures)
        var y: MLXArray
        switch matrix {
        case .dense(let w, _): y = matmul(x2d.asType(.float32), w.asType(.bfloat16).asType(.float32).T)
        case .affine(let w):
            y = matmul(x2d.asType(.float32), dequantized(w.weight, scales: w.scales, biases: w.biases, groupSize: w.groupSize, bits: w.bits, mode: .affine, dtype: .float32).T)
        case .lloydMax(let codes, let scales, let levels, let signsIn, let signsOut, _, let bits):
            let xr = SylvesterPaleyRHT.forward(x2d.asType(.float32), signs: signsIn, outputDType: .float32)
            y = matmul(xr, dequantizeLloydMaxU32(codes: codes, scales: scales, levels: levels, bits: bits, inFeatures: matrix.inFeatures).T)
            if let signsOut { y = SylvesterPaleyRHT.inverse(y, signs: signsOut, outputDType: .float32) }
        }
        if let bias = matrix.bias { y = y + bias.asType(.float32) }
        return y.asType(.bfloat16).reshaped(lead + [matrix.outFeatures])
    }

    static func dequantizeLloydMaxU32(codes: MLXArray, scales: MLXArray, levels: MLXArray, bits: Int, inFeatures: Int) -> MLXArray {
        let outFeatures = scales.size
        let u32 = (codes.dtype == .uint8 ? contiguous(codes).view(dtype: .uint32) : contiguous(codes)).reshaped(outFeatures, inFeatures / 32, bits)
        let mask = UInt32((1 << bits) - 1)
        let cols: [MLXArray] = (0 ..< 32).map { k in
            let (wi, off) = ((k * bits) >> 5, (k * bits) & 31)
            var c = u32[0..., 0..., wi] >> UInt32(off)
            if off + bits > 32 { c = c | (u32[0..., 0..., wi + 1] << UInt32(32 - off)) }
            return (c & mask).asType(.int32)
        }
        let idx = stacked(cols, axis: -1).reshaped(outFeatures, inFeatures)
        return levels.asType(.float32).take(idx.reshaped(-1)).reshaped(outFeatures, inFeatures) * scales.asType(.float16).asType(.float32).reshaped(outFeatures, 1)
    }
}

public struct LAMQFusedDecoderLayer {
    public let plan: LAMQLayerDecodePlan
    let qkvFirst, oStage, gateUp, down: LAMQFusedStage
    let qkvAfter, pleGate, pleProj: LAMQFusedStage?
    let qNormWeight, postFFNNormWeight, layerScalar: MLXArray
    let kNormWeight, postPLENormWeight: MLXArray?
    let rope: RoPELayer
    let numHeads, numKVHeads, headDim: Int
    let eps: Float
    let useKeqV: Bool

    public var isMetalEligible: Bool {
        [qkvFirst, qkvAfter, oStage, gateUp, down, pleGate, pleProj].compactMap { $0 }.allSatisfy(\.isMetalEligible)
    }

    public func step(hidden: MLXArray, carry: LAMQFusedLayerCarry? = nil, context: LAMQFusedLayerContext, useMetal: Bool = true) -> LAMQFusedLayerOutput {
        let (x, ys): (MLXArray, [MLXArray]) = {
            if let carry, let qkvAfter {
                let res = qkvAfter(carry.hidden.reshaped(1, 1, -1), carry.pleOutput.reshaped(1, 1, -1), useMetal: useMetal)
                return (res.hidden!, res.outputs)
            }
            return (hidden.reshaped(1, 1, -1), qkvFirst(hidden.reshaped(1, 1, -1), useMetal: useMetal).outputs)
        }()
        let (attnOut, kvState, activeOffset) = runAttention(ys: ys, context: context)
        let gu = gateUp(x, oStage(attnOut, useMetal: useMetal).outputs[0], useMetal: useMetal)
        let d = down(gu.outputs[0], gu.outputs[1], useMetal: useMetal).outputs[0]
        if let pleGate, let pleProj, let perLayerInput = context.perLayerInput {
            let pg = pleGate(gu.hidden!, d, useMetal: useMetal)
            let p = pleProj(pg.outputs[0], perLayerInput.reshaped(1, 1, -1), useMetal: useMetal).outputs[0]
            return LAMQFusedLayerOutput(hidden: nil, carry: LAMQFusedLayerCarry(hidden: pg.hidden!, pleOutput: p), kvState: kvState, positionOffset: activeOffset)
        }
        let summed = (gu.hidden!.asType(.float32) + LAMQFusedStage.rmsNormBF16(d, weight: postFFNNormWeight, eps: eps).asType(.float32)).asType(.bfloat16)
        let scaled = (summed.asType(.float32) * layerScalar.asType(.bfloat16).asType(.float32)).asType(.bfloat16)
        return LAMQFusedLayerOutput(hidden: scaled, carry: nil, kvState: kvState, positionOffset: activeOffset)
    }

    public func flushCarry(_ carry: LAMQFusedLayerCarry) -> MLXArray {
        guard let postPLENormWeight else { return carry.hidden.reshaped(1, 1, -1) }
        let sum = (carry.hidden.asType(.float32) + LAMQFusedStage.rmsNormBF16(carry.pleOutput, weight: postPLENormWeight, eps: eps).asType(.float32)).asType(.bfloat16)
        return (sum.asType(.float32) * layerScalar.asType(.bfloat16).asType(.float32)).asType(.bfloat16).reshaped(1, 1, -1)
    }

    private func runAttention(ys: [MLXArray], context: LAMQFusedLayerContext) -> (MLXArray, Gemma4SharedKVState, RoPEOffset?) {
        var q = LAMQFusedStage.rmsNormBF16(ys[0].reshaped(1, 1, numHeads, headDim), weight: qNormWeight, eps: eps).transposed(0, 2, 1, 3)
        let activeOffset = context.positionOffset ?? context.cache?.ropeOffset
        let kvState = resolveKVState(ys: ys, cache: context.cache, sharedKV: context.sharedKV, offset: activeOffset)
        q = applyRotaryPosition(rope, to: q, offset: activeOffset)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = {
            guard let m = context.mask else { return .none }
            if case .array(let arr) = m, arr.dim(-1) != kvState.sequenceLength { return .array(arr[.ellipsis, 0 ..< kvState.sequenceLength]) }
            return m
        }()
        let attn: MLXArray
        switch kvState {
        case .regular(let keys, let values):
            attn = attentionWithCacheUpdate(queries: q, keys: keys, values: values, cache: nil, scale: 1.0, mask: mask)
        case .quantized(let keys, let values, let gs, let bits, let mode):
            attn = quantizedScaledDotProductAttention(queries: q, quantizedKeys: keys, quantizedValues: values, scale: 1.0, mask: mask, groupSize: gs, bits: bits, mode: mode)
        }
        return (attn.transposed(0, 2, 1, 3).reshaped(1, 1, numHeads * headDim), kvState, activeOffset)
    }

    private func resolveKVState(ys: [MLXArray], cache: KVCache?, sharedKV: Gemma4SharedKVState?, offset: RoPEOffset?) -> Gemma4SharedKVState {
        if let sharedKV { return sharedKV }
        let kRaw = ys[1].reshaped(1, 1, numKVHeads, headDim)
        let k = applyRotaryPosition(rope, to: LAMQFusedStage.rmsNormBF16(kRaw, weight: kNormWeight!, eps: eps).transposed(0, 2, 1, 3), offset: offset)
        let v = MLXFast.rmsNorm(useKeqV ? kRaw : ys[2].reshaped(1, 1, numKVHeads, headDim), weight: MLXArray.mlxNone, eps: eps).transposed(0, 2, 1, 3)
        if let qCache = cache as? QuantizedKVCacheProtocol {
            let (qk, qv) = qCache.updateQuantized(keys: k, values: v)
            return .quantized(keys: qk, values: qv, groupSize: qCache.groupSize, bits: qCache.bits, mode: qCache.mode)
        }
        if let cache {
            let (uk, uv) = cache.update(keys: k, values: v)
            return .regular(keys: uk, values: uv)
        }
        return .regular(keys: k, values: v)
    }
}

public struct LAMQFusedGemma4Stack {
    public let model: Gemma4TextModel
    public let layers: [LAMQFusedDecoderLayer]
    let config: ConfigFields
    let layerTypes: [String]
    let previousKVs: [Int]

    public static func from(model: Gemma4TextModel) -> LAMQFusedGemma4Stack? {
        guard let data = try? JSONEncoder().encode(model.model.config),
              let cfg = try? JSONDecoder().decode(ConfigFields.self, from: data),
              !(cfg.enableMoEBlock ?? false), !model.model.layers.isEmpty
        else { return nil }
        let pat = max(1, cfg.slidingWindowPattern)
        let types = (cfg.layerTypes?.count ?? 0) >= model.model.layers.count
            ? (cfg.layerTypes ?? []) : (0 ..< model.model.layers.count).map { ($0 % pat == pat - 1) ? "full_attention" : "sliding_attention" }
        let prevKVs = buildPreviousKVs(count: model.model.layers.count, sharedCount: cfg.numKvSharedLayers, types: types)
        var (built, prevLayer) = ([LAMQFusedDecoderLayer](), nil as Gemma4DecoderLayer?)
        for (idx, layer) in model.model.layers.enumerated() {
            guard let fused = buildLayer(layer: layer, prevLayer: prevLayer, index: idx, cfg: cfg, layerType: types[idx]) else { return nil }
            built.append(fused)
            prevLayer = layer
        }
        return LAMQFusedGemma4Stack(model: model, layers: built, config: cfg, layerTypes: types, previousKVs: prevKVs)
    }

    public func decodeStep(tokens: MLXArray, cache: [KVCache]?, useMetal: Bool = true) -> MLXArray {
        guard tokens.ndim == 2, tokens.dim(0) == 1, tokens.dim(1) == 1 else { return model(tokens, cache: cache) }
        let inner = model.model
        let leafMap = Dictionary(inner.leafModules().flattened(), uniquingKeysWith: { _, latest in latest })
        var h = (inner.embedTokens(tokens) * inner.embedScale).asType(.bfloat16)
        let pleInputs = computePLE(leafMap: leafMap, tokens: tokens, hidden: h)
        let fullCache: [KVCache?] = (0 ..< layers.count).map { (cache != nil && $0 < cache!.count) ? cache![$0] : nil }
        let masks = buildMasks(h: h, cache: fullCache)
        var intermediates = [(kv: Gemma4SharedKVState?, offset: RoPEOffset?)](repeating: (nil, nil), count: layers.count)
        var carry: LAMQFusedLayerCarry?
        for idx in 0 ..< layers.count {
            let prev = previousKVs[idx]
            let ctx = LAMQFusedLayerContext(
                mask: masks[layerTypes[idx]], cache: fullCache[idx], perLayerInput: pleInputs[idx],
                sharedKV: intermediates[prev].kv, positionOffset: intermediates[prev].offset
            )
            let out = layers[idx].step(hidden: h, carry: carry, context: ctx, useMetal: useMetal)
            if let nextCarry = out.carry { carry = nextCarry } else { h = out.hidden!; carry = nil }
            intermediates[idx] = (out.kvState, out.positionOffset)
        }
        if let carry { h = layers.last!.flushCarry(carry) }
        let outLeafMap = Dictionary(model.leafModules().flattened(), uniquingKeysWith: { _, l in l })
        let normed = inner.norm(h)
        let logits = (outLeafMap["lm_head"] as? UnaryLayer)?(normed) ?? inner.embedTokens.asLinear(normed)
        return tanh(logits / config.finalLogitSoftcapping) * config.finalLogitSoftcapping
    }
}

private extension LAMQFusedGemma4Stack {
    struct CoreLayerModules {
        let q, o, gate, up, down: LAMQFusedMatrix
        let inNorm, postAttnNorm, preFFNNorm, postFFNNorm, qNormW: MLXArray
    }

    static func buildPreviousKVs(count: Int, sharedCount: Int, types: [String]) -> [Int] {
        var map = Array(0 ..< count)
        let firstShared = count - sharedCount
        guard sharedCount > 0, firstShared > 0 else { return map }
        var lastByType: [String: Int] = [:]
        for i in 0 ..< firstShared { lastByType[types[i]] = i }
        for j in firstShared ..< count { if let donor = lastByType[types[j]] { map[j] = donor } }
        return map
    }

    static func buildLayer(layer: Gemma4DecoderLayer, prevLayer: Gemma4DecoderLayer?, index: Int, cfg: ConfigFields, layerType: String) -> LAMQFusedDecoderLayer? {
        let mods = Dictionary(layer.leafModules().flattened(), uniquingKeysWith: { _, latest in latest })
        let params = Dictionary(layer.parameters().flattened(), uniquingKeysWith: { _, latest in latest })
        guard let core = extractCoreLayerModules(mods: mods) else { return nil }
        let kMat = mods["self_attn.k_proj"].flatMap(LAMQFusedMatrix.fromModule)
        let vMat = mods["self_attn.v_proj"].flatMap(LAMQFusedMatrix.fromModule)
        let qkvMats = [core.q] + (kMat.map { [$0] } ?? []) + (vMat.map { [$0] } ?? [])
        let (pleGateMat, pleProjMat) = (mods["per_layer_input_gate"].flatMap(LAMQFusedMatrix.fromModule), mods["per_layer_projection"].flatMap(LAMQFusedMatrix.fromModule))
        let (isSliding, effHeadDim) = (layerType == "sliding_attention", (layerType == "sliding_attention") ? cfg.headDim : cfg.globalHeadDim)
        let useKeqV = cfg.attentionKeqV && !isSliding
        let qkvAfter = buildQKVAfterStage(prevLayer: prevLayer, qkvMats: qkvMats, inNorm: core.inNorm, eps: cfg.rmsNormEps)
        let plan = LAMQDecodeStagePlanner.planLayer(layerIndex: index, hasKV: kMat != nil, hasPLE: pleGateMat != nil && pleProjMat != nil, fusesPrecedingTail: qkvAfter != nil)
        let sTheta = cfg.ropeParameters?["sliding_attention"]?["rope_theta"]?.floatValue ?? cfg.slidingRopeTheta ?? 10000.0
        let fTheta = cfg.ropeParameters?["full_attention"]?["rope_theta"]?.floatValue ?? cfg.fullRopeTheta ?? 1_000_000.0
        let fPartial = cfg.ropeParameters?["full_attention"]?["partial_rotary_factor"]?.floatValue ?? cfg.globalPartialRotaryFactor ?? cfg.fullPartialRotaryFactor ?? 0.25
        let rope = isSliding
            ? initializeRope(dims: effHeadDim, base: sTheta, traditional: false, scalingConfig: nil, maxPositionEmbeddings: nil)
            : initializeRope(dims: effHeadDim, base: fTheta, traditional: false, scalingConfig: ["type": .string("proportional"), "partial_rotary_factor": .float(fPartial)], maxPositionEmbeddings: nil)
        return LAMQFusedDecoderLayer(
            plan: plan, qkvFirst: LAMQFusedStage(mode: .norm, matrices: qkvMats, wa: core.inNorm, eps: cfg.rmsNormEps),
            oStage: LAMQFusedStage(mode: .plain, matrices: [core.o], eps: cfg.rmsNormEps),
            gateUp: LAMQFusedStage(mode: .resid(secondNorm: true, hasScale: false), matrices: [core.gate, core.up], wa: core.postAttnNorm, wb: core.preFFNNorm, eps: cfg.rmsNormEps),
            down: LAMQFusedStage(mode: .geglu, matrices: [core.down], eps: cfg.rmsNormEps),
            qkvAfter: qkvAfter,
            pleGate: pleGateMat.map { LAMQFusedStage(mode: .resid(secondNorm: false, hasScale: false), matrices: [$0], wa: core.postFFNNorm, eps: cfg.rmsNormEps) },
            pleProj: pleProjMat.map { LAMQFusedStage(mode: .geglu, matrices: [$0], eps: cfg.rmsNormEps) },
            qNormWeight: core.qNormW,
            postFFNNormWeight: core.postFFNNorm,
            layerScalar: params["layer_scalar"] ?? MLXArray.ones([1], dtype: .bfloat16),
            kNormWeight: (mods["self_attn.k_norm"] as? RMSNorm)?.weight,
            postPLENormWeight: (mods["post_per_layer_input_norm"] as? RMSNorm)?.weight,
            rope: rope,
            numHeads: cfg.numAttentionHeads, numKVHeads: (useKeqV ? cfg.numGlobalKeyValueHeads : nil) ?? cfg.numKeyValueHeads,
            headDim: effHeadDim, eps: cfg.rmsNormEps, useKeqV: useKeqV
        )
    }

    static func extractCoreLayerModules(mods: [String: Module]) -> CoreLayerModules? {
        guard let q = mods["self_attn.q_proj"].flatMap(LAMQFusedMatrix.fromModule),
              let o = mods["self_attn.o_proj"].flatMap(LAMQFusedMatrix.fromModule),
              let gate = mods["mlp.gate_proj"].flatMap(LAMQFusedMatrix.fromModule),
              let up = mods["mlp.up_proj"].flatMap(LAMQFusedMatrix.fromModule),
              let down = mods["mlp.down_proj"].flatMap(LAMQFusedMatrix.fromModule),
              let inNorm = (mods["input_layernorm"] as? RMSNorm)?.weight,
              let postAttnNorm = (mods["post_attention_layernorm"] as? RMSNorm)?.weight,
              let preFFNNorm = (mods["pre_feedforward_layernorm"] as? RMSNorm)?.weight,
              let postFFNNorm = (mods["post_feedforward_layernorm"] as? RMSNorm)?.weight,
              let qNormW = (mods["self_attn.q_norm"] as? RMSNorm)?.weight
        else { return nil }
        return CoreLayerModules(q: q, o: o, gate: gate, up: up, down: down, inNorm: inNorm, postAttnNorm: postAttnNorm, preFFNNorm: preFFNNorm, postFFNNorm: postFFNNorm, qNormW: qNormW)
    }

    static func buildQKVAfterStage(prevLayer: Gemma4DecoderLayer?, qkvMats: [LAMQFusedMatrix], inNorm: MLXArray, eps: Float) -> LAMQFusedStage? {
        guard let prevLayer else { return nil }
        let prevMods = Dictionary(prevLayer.leafModules().flattened(), uniquingKeysWith: { _, l in l })
        let prevParams = Dictionary(prevLayer.parameters().flattened(), uniquingKeysWith: { _, l in l })
        guard let prevPLENorm = (prevMods["post_per_layer_input_norm"] as? RMSNorm)?.weight else { return nil }
        return LAMQFusedStage(
            mode: .resid(secondNorm: true, hasScale: true), matrices: qkvMats,
            wa: prevPLENorm, wb: inNorm, layerScale: prevParams["layer_scalar"] ?? MLXArray.ones([1], dtype: .bfloat16), eps: eps
        )
    }

    func computePLE(leafMap: [String: Module], tokens: MLXArray, hidden: MLXArray) -> [MLXArray?] {
        guard config.hiddenSizePerLayerInput > 0,
              let embedPLE = leafMap["embed_tokens_per_layer"] as? Embedding,
              let modelProj = leafMap["per_layer_model_projection"] as? UnaryLayer,
              let projNorm = leafMap["per_layer_projection_norm"] as? UnaryLayer
        else { return Array(repeating: nil, count: layers.count) }
        let tokenPLE = (embedPLE(tokens) * Float(config.hiddenSizePerLayerInput).squareRoot()).reshaped(1, 1, layers.count, config.hiddenSizePerLayerInput)
        let modelPLE = (modelProj(hidden) * pow(Float(config.hiddenSize), -0.5)).reshaped(1, 1, layers.count, config.hiddenSizePerLayerInput)
        let combined = ((projNorm(modelPLE) + tokenPLE) * pow(Float(2.0), -0.5)).asType(.bfloat16)
        return (0 ..< layers.count).map { combined[.ellipsis, $0, 0...] }
    }

    func buildMasks(h: MLXArray, cache: [KVCache?]) -> [String: MLXFast.ScaledDotProductAttentionMaskMode] {
        var map: [String: MLXFast.ScaledDotProductAttentionMaskMode] = [:]
        for (idx, lt) in layerTypes.enumerated() where map[lt] == nil {
            map[lt] = lt == "sliding_attention" ? createAttentionMask(h: h, cache: cache[idx], windowSize: config.slidingWindow) : createAttentionMask(h: h, cache: cache[idx])
        }
        return map
    }
}
