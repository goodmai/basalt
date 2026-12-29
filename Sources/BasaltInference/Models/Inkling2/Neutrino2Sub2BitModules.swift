import BasaltCore
import Foundation
import MLX
import MLXNN

public enum Neutrino2Sub2BitError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidShape(name: String, shape: [Int], expected: String), unsupportedDType(name: String, dtype: String)
    case nonFinite(String), nonOrthogonalRotation(maxError: Float, tolerance: Float), singularSignScale(String)
    case invalidConfiguration(String), outOfBounds(name: String, detail: String), invalidPermutation(String), invalidCodebook(String)

    public var description: String {
        switch self {
        case .invalidShape(let n, let s, let e): "Neutrino2 \(n) shape \(s) != \(e)"
        case .unsupportedDType(let n, let d): "Neutrino2 \(n) unsupported dtype \(d)"
        case .nonFinite(let n): "Neutrino2 \(n) contains NaN or Inf"
        case .nonOrthogonalRotation(let e, let t): "Neutrino2 rotation non-orthogonal: \(e) > \(t)"
        case .singularSignScale(let n): "Neutrino2 sign/scale \(n) contains zero"
        case .invalidConfiguration(let d): "Neutrino2 invalid configuration: \(d)"
        case .outOfBounds(let n, let d): "Neutrino2 \(n) out of bounds: \(d)"
        case .invalidPermutation(let d): "Neutrino2 invalid permutation: \(d)"
        case .invalidCodebook(let d): "Neutrino2 invalid codebook: \(d)"
        }
    }
}

fileprivate enum Neutrino2Checks {
    static func requireRealFloat(_ x: MLXArray, name: String) throws(Neutrino2Sub2BitError) {
        guard NeutrinoFV51MetalKernels.supportedFloatDTypes.contains(x.dtype) else { throw .unsupportedDType(name: name, dtype: "\(x.dtype)") }
    }
    static func requireFiniteFloat(_ x: MLXArray, name: String) throws(Neutrino2Sub2BitError) {
        try requireRealFloat(x, name: name)
        guard x.size > 0 else { return }
        let ok = isFinite(x).all(); eval(ok)
        guard ok.item(Bool.self) else { throw .nonFinite(name) }
    }
    static func requireIndex(_ x: MLXArray, name: String) throws(Neutrino2Sub2BitError) {
        guard x.dtype == .int32 || x.dtype == .uint32 || x.dtype == .int64 else { throw .unsupportedDType(name: name, dtype: "\(x.dtype)") }
    }
    static func requireValidCodebook(_ cb: MLXArray, name: String) throws(Neutrino2Sub2BitError) {
        guard cb.dtype == .int8 || NeutrinoFV51MetalKernels.supportedFloatDTypes.contains(cb.dtype) else { throw .unsupportedDType(name: name, dtype: "\(cb.dtype)") }
        guard cb.ndim == 2, cb.dim(0) > 0, cb.dim(1) > 0 else { throw .invalidCodebook("\(name) shape \(cb.shape) invalid") }
        if cb.dtype != .int8 { try requireFiniteFloat(cb, name: name) }
    }
    static func requireValidTrellisLUT(_ lut: MLXArray, name: String) throws(Neutrino2Sub2BitError) {
        let exp = [NeutrinoFV51Constants.trellisLUTEntries, NeutrinoFV51Constants.trellisVectorDim]
        guard lut.dtype == .int8, lut.shape == exp else { throw .invalidCodebook("\(name) expected int8 \(exp)") }
        let hasMin = MLX.any(lut .== Int8.min); eval(hasMin)
        guard !hasMin.item(Bool.self) else { throw .invalidCodebook("\(name) contains forbidden -128") }
    }
    static func detach(_ x: MLXArray) -> MLXArray { stopGradient(contiguous(x)) }
    static func castOutput(_ yF32: MLXArray, to dtype: DType) -> MLXArray { dtype == .float32 ? yF32 : yF32.asType(dtype) }
}

public enum Neutrino2VQBitPacking {
    public static func bytesPerRow(inDim: Int, groupVecDim: Int, codeBits: Int) throws(Neutrino2Sub2BitError) -> Int {
        guard inDim > 0, inDim <= Int(Int32.max), groupVecDim > 0, inDim.isMultiple(of: groupVecDim) else { throw .invalidShape(name: "vq_pack", shape: [inDim, groupVecDim], expected: "inDim multiple of groupVecDim") }
        guard (1 ... 16).contains(codeBits) else { throw .invalidConfiguration("codeBits \(codeBits) outside 1...16") }
        let bytes = ((inDim / groupVecDim) * codeBits + 7) / 8
        guard bytes <= Int(Int32.max) - 2 else { throw .invalidConfiguration("padded code row exceeds MLX dimension limit") }
        return bytes
    }

    public static func packCodeIndices(_ indices: [UInt16], rows: Int, groupsPerRow: Int, codeBits: Int) throws(Neutrino2Sub2BitError) -> [UInt8] {
        guard rows > 0, rows <= Int(Int32.max) else { throw .invalidConfiguration("invalid pack row count") }
        let bpr = try bytesPerRow(inDim: groupsPerRow, groupVecDim: 1, codeBits: codeBits)
        guard indices.count == rows * groupsPerRow else { throw .invalidShape(name: "vq_indices", shape: [indices.count], expected: "[\(rows * groupsPerRow)]") }
        let maxCode = UInt16((1 << codeBits) - 1)
        var packed = [UInt8](repeating: 0, count: rows * bpr)
        for row in 0 ..< rows {
            for g in 0 ..< groupsPerRow {
                let code = indices[row * groupsPerRow + g]
                guard code <= maxCode else { throw .invalidCodebook("code \(code) exceeds \(codeBits)-bit max \(maxCode)") }
                for bit in 0 ..< codeBits where ((code >> bit) & 1) != 0 {
                    let pos = g * codeBits + bit
                    packed[row * bpr + (pos >> 3)] |= UInt8(1 << (pos & 7))
                }
            }
        }
        return packed
    }

    static func unpackCodebookRows(packed: MLXArray, scales: MLXArray, codebook: MLXArray, inDim: Int, codeBits: Int) -> MLXArray {
        let (rows, groups) = (packed.dim(0), inDim / codebook.dim(1))
        let padded = concatenated([packed.asType(.uint32), MLXArray.zeros([rows, 2], dtype: .uint32)], axis: -1)
        let idx0 = MLXArray((0 ..< groups).map { Int32(($0 * codeBits) >> 3) })
        let shifts = MLXArray((0 ..< groups).map { UInt32(($0 * codeBits) & 7) }).reshaped([1, groups])
        let word = (padded.take(idx0, axis: -1) | (padded.take(idx0 + Int32(1), axis: -1) << UInt32(8))
            | (padded.take(idx0 + Int32(2), axis: -1) << UInt32(16))) >> shifts
        let codes = (word & UInt32((1 << codeBits) - 1)).asType(.int32)
        return codebook.asType(.float32).take(codes, axis: 0).reshaped([rows, inDim]) * scales.asType(.float32).reshaped([rows, 1])
    }
}

public final class Neutrino2BlockRotation: Module, UnaryLayer {
    @ParameterInfo(key: "sg") public var sg: MLXArray
    @ParameterInfo(key: "Q") public var qMatrix: MLXArray
    public var inDim: Int { sg.dim(0) }
    public var blockSize: Int { qMatrix.dim(0) }
    public var numBlocks: Int { inDim / blockSize }

    private init(detachedSG: MLXArray, detachedQ: MLXArray) {
        self._sg.wrappedValue = detachedSG; self._qMatrix.wrappedValue = detachedQ
        super.init()
        if training { freeze(); train(false) }
    }

    public init(sg: MLXArray, qMatrix: MLXArray, orthogonalityTolerance: Float? = nil) throws(Neutrino2Sub2BitError) {
        try Neutrino2Checks.requireFiniteFloat(sg, name: "sg")
        try Neutrino2Checks.requireFiniteFloat(qMatrix, name: "Q")
        guard sg.ndim == 1, sg.dim(0) > 0 else { throw .invalidShape(name: "sg", shape: sg.shape, expected: "[inDim]") }
        guard qMatrix.ndim == 2, qMatrix.dim(0) > 0, qMatrix.dim(0) == qMatrix.dim(1), sg.dim(0).isMultiple(of: qMatrix.dim(0)) else {
            throw .invalidShape(name: "Q", shape: qMatrix.shape, expected: "[blockSize, blockSize] dividing \(sg.dim(0))")
        }
        self._sg.wrappedValue = Neutrino2Checks.detach(sg); self._qMatrix.wrappedValue = Neutrino2Checks.detach(qMatrix)
        super.init()
        if training { freeze(); train(false) }
        if let tol = orthogonalityTolerance {
            guard tol.isFinite, tol >= 0 else { throw .invalidConfiguration("orthogonalityTolerance \(tol)") }
            let err = orthogonalityError()
            guard err.isFinite, err <= tol else { throw .nonOrthogonalRotation(maxError: err, tolerance: tol) }
        }
    }
}

extension Neutrino2BlockRotation {
    func detached() -> Neutrino2BlockRotation { Neutrino2BlockRotation(detachedSG: Neutrino2Checks.detach(sg), detachedQ: Neutrino2Checks.detach(qMatrix)) }
    public func orthogonalityError() -> Float {
        let q = qMatrix.asType(.float32)
        let diff = MLX.max(MLX.abs(matmul(q.T, q) - MLXArray.eye(blockSize, dtype: .float32))); eval(diff)
        return diff.item(Float.self)
    }
    func applyF32(_ xF32: MLXArray) -> MLXArray {
        let scaled = xF32 * sg.asType(.float32)
        return matmul(scaled.reshaped([-1, numBlocks, blockSize]), qMatrix.asType(.float32)).reshaped(Array(xF32.shape.dropLast()) + [inDim])
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray { x.size > 0 ? Neutrino2Checks.castOutput(applyF32(x.asType(.float32)), to: x.dtype) : x }
    public func apply(_ x: MLXArray) throws(Neutrino2Sub2BitError) -> MLXArray {
        try Neutrino2Checks.requireRealFloat(x, name: "x")
        guard x.ndim >= 1, x.dim(-1) == inDim else { throw .invalidShape(name: "x", shape: x.shape, expected: "[..., \(inDim)]") }
        return callAsFunction(x)
    }
    public func applyInverse(_ y: MLXArray) throws(Neutrino2Sub2BitError) -> MLXArray {
        try Neutrino2Checks.requireRealFloat(y, name: "y")
        guard y.ndim >= 1, y.dim(-1) == inDim else { throw .invalidShape(name: "y", shape: y.shape, expected: "[..., \(inDim)]") }
        let sgF32 = sg.asType(.float32)
        let minAbs = MLX.abs(sgF32).min(); eval(minAbs)
        guard minAbs.item(Float.self) > 0 else { throw .singularSignScale("sg") }
        guard y.size > 0 else { return y }
        let unrot = matmul(y.asType(.float32).reshaped([-1, numBlocks, blockSize]), qMatrix.asType(.float32).T).reshaped(Array(y.shape.dropLast()) + [inDim])
        return Neutrino2Checks.castOutput(unrot / sgF32, to: y.dtype)
    }
}

public final class Neutrino2EoRALinear: Module, UnaryLayer {
    public static let defaultRank = 32, loopedCoreLayers: ClosedRange<Int> = 6 ... 17
    @ModuleInfo(key: "base") public var base: Linear
    @ModuleInfo(key: "rotation") public var rotation: Neutrino2BlockRotation?
    @ParameterInfo(key: "eora_A") public var eoraA: MLXArray?
    @ParameterInfo(key: "eora_B") public var eoraB: MLXArray?
    @ParameterInfo(key: "bias") public var bias: MLXArray?
    public let outDim: Int, inDim: Int
    public var rank: Int { eoraA?.dim(0) ?? 0 }

    public init(
        base: Linear, rotation: Neutrino2BlockRotation? = nil,
        eoraA: MLXArray? = nil, eoraB: MLXArray? = nil, bias: MLXArray? = nil
    ) throws(Neutrino2Sub2BitError) {
        let (outD, inD) = base.shape
        guard outD > 0, inD > 0 else { throw .invalidShape(name: "base", shape: [outD, inD], expected: "positive [outDim, inDim]") }
        if base.bias != nil, bias != nil { throw .invalidConfiguration("base linear already carries bias; omit outer bias") }
        if let rotation, rotation.inDim != inD { throw .invalidShape(name: "rotation.sg", shape: [rotation.inDim], expected: "[\(inD)]") }
        try Self.validateEoRA(eoraA: eoraA, eoraB: eoraB, outDim: outD, inDim: inD)
        if let bias {
            try Neutrino2Checks.requireFiniteFloat(bias, name: "bias")
            guard bias.shape == [outD] else { throw .invalidShape(name: "bias", shape: bias.shape, expected: "[\(outD)]") }
        }
        self.outDim = outD; self.inDim = inD
        self._base.wrappedValue = base; self._rotation.wrappedValue = rotation?.detached()
        self._eoraA.wrappedValue = eoraA.map(Neutrino2Checks.detach); self._eoraB.wrappedValue = eoraB.map(Neutrino2Checks.detach)
        self._bias.wrappedValue = bias.map(Neutrino2Checks.detach)
        super.init()
        if training { freeze(); train(false) }
    }
}

extension Neutrino2EoRALinear {
    public static func isLoopedCoreLayer(_ layerIndex: Int) -> Bool { loopedCoreLayers.contains(layerIndex) }
    public func eoraResidual(for x: MLXArray) -> MLXArray {
        guard x.size > 0, let eoraA, let eoraB else { return MLXArray.zeros(Array(x.shape.dropLast()) + [outDim], dtype: x.dtype) }
        return Neutrino2Checks.castOutput(matmul(matmul(x.asType(.float32), eoraA.asType(.float32).T), eoraB.asType(.float32).T), to: x.dtype)
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let lead = Array(x.shape.dropLast())
        guard x.size > 0 else { return MLXArray.zeros(lead + [outDim], dtype: x.dtype) }
        let x2dF32 = x.reshaped([-1, inDim]).asType(.float32)
        var y = evaluateBase(rotation?.applyF32(x2dF32) ?? x2dF32, inputDType: x.dtype)
        if let eoraA, let eoraB { y = y + matmul(matmul(x2dF32, eoraA.asType(.float32).T), eoraB.asType(.float32).T) }
        if let bias { y = y + bias.asType(.float32) }
        return Neutrino2Checks.castOutput(y.reshaped(lead + [outDim]), to: x.dtype)
    }
    private func evaluateBase(_ xRotF32: MLXArray, inputDType: DType) -> MLXArray {
        if type(of: base) == Linear.self {
            let y = matmul(xRotF32, base.weight.asType(.float32).T)
            return base.bias.map { y + $0.asType(.float32) } ?? y
        }
        if type(of: base) == QuantizedLinear.self, let q = base as? QuantizedLinear, q.mode == .affine {
            let sc = q.scales.dtype == .float32 ? q.scales : q.scales.asType(.float32)
            let bi = q.biases.map { $0.dtype == .float32 ? $0 : $0.asType(.float32) }
            let y = quantizedMM(xRotF32, q.weight, scales: sc, biases: bi, transpose: true, groupSize: q.groupSize, bits: q.bits, mode: .affine)
            return q.bias.map { y + $0.asType(.float32) } ?? y
        }
        return base(inputDType == .float32 ? xRotF32 : xRotF32.asType(inputDType)).asType(.float32)
    }
    private static func validateEoRA(eoraA: MLXArray?, eoraB: MLXArray?, outDim: Int, inDim: Int) throws(Neutrino2Sub2BitError) {
        guard (eoraA == nil) == (eoraB == nil) else { throw .invalidConfiguration("eora_A and eora_B must both be set or nil") }
        guard let a = eoraA, let b = eoraB else { return }
        try Neutrino2Checks.requireFiniteFloat(a, name: "eora_A"); try Neutrino2Checks.requireFiniteFloat(b, name: "eora_B")
        guard a.ndim == 2, b.ndim == 2, a.dim(0) > 0, a.dim(1) == inDim, b.dim(0) == outDim, b.dim(1) == a.dim(0) else {
            throw .invalidShape(name: "eora_A/B", shape: a.shape + b.shape, expected: "[rank, \(inDim)] and [\(outDim), rank]")
        }
    }
}

public enum Neutrino2GateUpLayout: Sendable, Equatable { case interleaved, concatenated }
public enum Neutrino2MoEActivation: Sendable, Equatable { case swiGLU, softcappedSwiGLU(gateCap: Float, upCap: Float) }
public enum Neutrino2VQCodebook { case codebook(MLXArray), trellisLUT(MLXArray) }

public struct Neutrino2VQMoEConfig: Sendable, Equatable {
    public let hiddenDim: Int, intermediateDim: Int, numExperts: Int
    public let activation: Neutrino2MoEActivation, gateUpLayout: Neutrino2GateUpLayout
    public init(hiddenDim: Int, intermediateDim: Int, numExperts: Int, activation: Neutrino2MoEActivation = .swiGLU, gateUpLayout: Neutrino2GateUpLayout = .interleaved) {
        self.hiddenDim = hiddenDim; self.intermediateDim = intermediateDim; self.numExperts = numExperts
        self.activation = activation; self.gateUpLayout = gateUpLayout
    }
}

public struct Neutrino2VQProjectionWeights {
    public let payload: MLXArray, meta: MLXArray, scales: MLXArray
    public init(payload: MLXArray, meta: MLXArray, scales: MLXArray) { self.payload = payload; self.meta = meta; self.scales = scales }
}

fileprivate struct Neutrino2VQExpertEntry { let offset: Int, bytesPerRow: Int, bits: Int }
fileprivate struct Neutrino2VQMetaContext { let numExperts: Int, vecDim: Int, isTrellis: Bool, cbCount: Int, outDim: Int, inDim: Int, label: String }
fileprivate struct Neutrino2VQCodebookInfo { let vecDim: Int, isTrellis: Bool, cbCount: Int, cb: MLXArray?, lut: MLXArray? }

public final class Neutrino2VQMoEDecoder: Module {
    public let config: Neutrino2VQMoEConfig, groupVecDim: Int, usesTrellisLUT: Bool
    @ParameterInfo(key: "exp_cb") public var expCB: MLXArray?
    @ParameterInfo(key: "exp_lut_i8") public var expLutI8: MLXArray?
    @ParameterInfo(key: "gu_pay") public var guPay: MLXArray
    @ParameterInfo(key: "dn_pay") public var dnPay: MLXArray
    @ParameterInfo(key: "gu_meta") public var guMeta: MLXArray
    @ParameterInfo(key: "dn_meta") public var dnMeta: MLXArray
    @ParameterInfo(key: "gu_al") public var guAl: MLXArray
    @ParameterInfo(key: "dn_al") public var dnAl: MLXArray
    private let guEntries: [Neutrino2VQExpertEntry], dnEntries: [Neutrino2VQExpertEntry]
    private var decodedExpertsBuffer: [Int] = []
    public var lastDecodedExperts: [Int] { decodedExpertsBuffer }

    public init(
        config: Neutrino2VQMoEConfig, codebook: Neutrino2VQCodebook,
        gateUp: Neutrino2VQProjectionWeights, down: Neutrino2VQProjectionWeights
    ) throws(Neutrino2Sub2BitError) {
        try Self.validateConfig(config)
        let info = try Self.validateCodebook(codebook, config: config)
        let guCtx = Neutrino2VQMetaContext(numExperts: config.numExperts, vecDim: info.vecDim, isTrellis: info.isTrellis, cbCount: info.cbCount, outDim: 2 * config.intermediateDim, inDim: config.hiddenDim, label: "gu")
        let dnCtx = Neutrino2VQMetaContext(numExperts: config.numExperts, vecDim: info.vecDim, isTrellis: info.isTrellis, cbCount: info.cbCount, outDim: config.hiddenDim, inDim: config.intermediateDim, label: "dn")
        self.guEntries = try Self.validateProjection(gateUp, ctx: guCtx); self.dnEntries = try Self.validateProjection(down, ctx: dnCtx)
        self.config = config; self.groupVecDim = info.vecDim; self.usesTrellisLUT = info.isTrellis
        self._expCB.wrappedValue = info.cb.map(Neutrino2Checks.detach); self._expLutI8.wrappedValue = info.lut.map(Neutrino2Checks.detach)
        self._guPay.wrappedValue = Neutrino2Checks.detach(gateUp.payload); self._dnPay.wrappedValue = Neutrino2Checks.detach(down.payload)
        self._guMeta.wrappedValue = Neutrino2Checks.detach(gateUp.meta); self._dnMeta.wrappedValue = Neutrino2Checks.detach(down.meta)
        self._guAl.wrappedValue = Neutrino2Checks.detach(gateUp.scales); self._dnAl.wrappedValue = Neutrino2Checks.detach(down.scales)
        super.init()
        if training { freeze(); train(false) }
    }
}

extension Neutrino2VQMoEDecoder {
    public func decodeExpertWeights(expertID: Int) throws(Neutrino2Sub2BitError) -> (gateUp: MLXArray, down: MLXArray) {
        guard (0 ..< config.numExperts).contains(expertID) else { throw .outOfBounds(name: "expertID", detail: "\(expertID)") }
        return (decodeMatrix(guPay, guEntries[expertID], guAl[expertID], 2 * config.intermediateDim, config.hiddenDim),
                decodeMatrix(dnPay, dnEntries[expertID], dnAl[expertID], config.hiddenDim, config.intermediateDim))
    }
    public func forwardPerExpert(_ x: MLXArray, expertIndices: MLXArray) throws(Neutrino2Sub2BitError) -> MLXArray {
        try Neutrino2Checks.requireRealFloat(x, name: "x"); try Neutrino2Checks.requireIndex(expertIndices, name: "expertIndices")
        guard x.ndim >= 1, x.dim(-1) == config.hiddenDim else { throw .invalidShape(name: "x", shape: x.shape, expected: "[..., \(config.hiddenDim)]") }
        let lead = Array(x.shape.dropLast())
        guard expertIndices.ndim == x.ndim, Array(expertIndices.shape.dropLast()) == lead, expertIndices.dim(-1) > 0 else {
            throw .invalidShape(name: "expertIndices", shape: expertIndices.shape, expected: "\(lead + [-1])")
        }
        guard expertIndices.size < Int(Int32.max) else { throw .invalidConfiguration("flattened routing slots exceed MLX dimension limit") }
        let topK = expertIndices.dim(-1)
        guard x.size > 0 else { decodedExpertsBuffer = []; return MLXArray.zeros(lead + [topK, config.hiddenDim], dtype: x.dtype) }
        let tokens = x.size / config.hiddenDim
        let perSlot = runActiveExperts(x.reshaped([tokens, config.hiddenDim]).asType(.float32), indices: expertIndices, tokens: tokens, topK: topK)
        return Neutrino2Checks.castOutput(perSlot.reshaped(lead + [topK, config.hiddenDim]), to: x.dtype)
    }
    public func callAsFunction(_ x: MLXArray, expertIndices: MLXArray, routingWeights: MLXArray) throws(Neutrino2Sub2BitError) -> MLXArray {
        try Neutrino2Checks.requireRealFloat(routingWeights, name: "routingWeights")
        guard routingWeights.shape == expertIndices.shape else { throw .invalidShape(name: "routingWeights", shape: routingWeights.shape, expected: "\(expertIndices.shape)") }
        let perExpert = try forwardPerExpert(x, expertIndices: expertIndices)
        return Neutrino2Checks.castOutput((perExpert.asType(.float32) * routingWeights.asType(.float32).expandedDimensions(axis: -1)).sum(axis: -2), to: x.dtype)
    }
    private func decodeMatrix(_ payload: MLXArray, _ entry: Neutrino2VQExpertEntry, _ scalesRow: MLXArray, _ outDim: Int, _ inDim: Int) -> MLXArray {
        let slice = payload[entry.offset ..< (entry.offset + outDim * entry.bytesPerRow)].reshaped([outDim, entry.bytesPerRow])
        if usesTrellisLUT, let lut = expLutI8 {
            let spec = NeutrinoFV51LinearSpec(outFeatures: outDim, inFeatures: inDim, scheme: .trellis(stepBits: entry.bits))
            return NeutrinoFV51Decoder.dequantizeTrellisUnchecked(packed: slice, scales: scalesRow, lutI8: lut, spec: spec, dtype: .float32)
        }
        return Neutrino2VQBitPacking.unpackCodebookRows(packed: slice, scales: scalesRow, codebook: expCB!, inDim: inDim, codeBits: entry.bits)
    }
    private func applyActivation(_ guF32: MLXArray) -> MLXArray {
        let (gate, up): (MLXArray, MLXArray) = switch config.gateUpLayout {
        case .interleaved: (guF32[.ellipsis, .stride(by: 2)], guF32[.ellipsis, .stride(from: 1, by: 2)])
        case .concatenated: (guF32[.ellipsis, ..<config.intermediateDim], guF32[.ellipsis, config.intermediateDim...])
        }
        switch config.activation {
        case .swiGLU: return (gate * MLX.sigmoid(gate)) * up
        case .softcappedSwiGLU(let g, let u): return MLX.tanh(gate / g) * g * MLX.sigmoid(gate) * (MLX.tanh(up / u) * u)
        }
    }
    private func runActiveExperts(_ xF32: MLXArray, indices: MLXArray, tokens: Int, topK: Int) -> MLXArray {
        let flatIDs = contiguous(indices.reshaped([tokens * topK]).asType(.int64)); eval(flatIDs)
        var slotsByExpert: [Int: [(token: Int, flatSlot: Int)]] = [:]
        for (slot, raw) in flatIDs.asArray(Int64.self).enumerated() where raw >= 0 && raw < Int64(config.numExperts) {
            slotsByExpert[Int(raw), default: []].append((slot / topK, slot))
        }
        let activeIDs = slotsByExpert.keys.sorted()
        decodedExpertsBuffer = activeIDs
        guard !activeIDs.isEmpty else { return MLXArray.zeros([tokens, topK, config.hiddenDim], dtype: .float32) }
        var (chunks, slotToRow, nextRow) = ([MLXArray.zeros([1, config.hiddenDim], dtype: .float32)], [Int32](repeating: 0, count: tokens * topK), 1)
        for eid in activeIDs {
            guard let slots = slotsByExpert[eid] else { continue }
            let xActive = xF32.take(MLXArray(slots.map { Int32($0.token) }), axis: 0)
            let wGU = decodeMatrix(guPay, guEntries[eid], guAl[eid], 2 * config.intermediateDim, config.hiddenDim)
            let wDN = decodeMatrix(dnPay, dnEntries[eid], dnAl[eid], config.hiddenDim, config.intermediateDim)
            chunks.append(matmul(applyActivation(matmul(xActive, wGU.T)), wDN.T))
            for item in slots { slotToRow[item.flatSlot] = Int32(nextRow); nextRow += 1 }
        }
        return concatenated(chunks, axis: 0).take(MLXArray(slotToRow), axis: 0).reshaped([tokens, topK, config.hiddenDim])
    }
}

extension Neutrino2VQMoEDecoder {
    private static func validateConfig(_ config: Neutrino2VQMoEConfig) throws(Neutrino2Sub2BitError) {
        let cap = Int(Int32.max)
        guard config.hiddenDim > 0, config.hiddenDim <= cap, config.intermediateDim > 0, config.intermediateDim <= cap / 2, config.numExperts > 0, config.numExperts <= cap else { throw .invalidConfiguration("dims and numExperts out of range") }
        if case .softcappedSwiGLU(let g, let u) = config.activation {
            guard g.isFinite, g > 0, u.isFinite, u > 0 else { throw .invalidConfiguration("softcap limits must be positive") }
        }
    }
    private static func validateCodebook(_ codebook: Neutrino2VQCodebook, config: Neutrino2VQMoEConfig) throws(Neutrino2Sub2BitError) -> Neutrino2VQCodebookInfo {
        switch codebook {
        case .codebook(let cb):
            try Neutrino2Checks.requireValidCodebook(cb, name: "exp_cb")
            guard config.hiddenDim.isMultiple(of: cb.dim(1)), config.intermediateDim.isMultiple(of: cb.dim(1)) else { throw .invalidConfiguration("dims not divisible by groupVecDim") }
            return Neutrino2VQCodebookInfo(vecDim: cb.dim(1), isTrellis: false, cbCount: cb.dim(0), cb: cb, lut: nil)
        case .trellisLUT(let lut):
            try Neutrino2Checks.requireValidTrellisLUT(lut, name: "exp_lut_i8")
            let v = NeutrinoFV51Constants.trellisVectorDim
            guard config.hiddenDim.isMultiple(of: v), config.intermediateDim.isMultiple(of: v) else { throw .invalidConfiguration("trellis requires dims divisible by 4") }
            return Neutrino2VQCodebookInfo(vecDim: v, isTrellis: true, cbCount: NeutrinoFV51Constants.trellisLUTEntries, cb: nil, lut: lut)
        }
    }
    private static func validateProjection(_ proj: Neutrino2VQProjectionWeights, ctx: Neutrino2VQMetaContext) throws(Neutrino2Sub2BitError) -> [Neutrino2VQExpertEntry] {
        guard proj.payload.dtype == .uint8, proj.payload.ndim == 1, proj.payload.size > 0 else { throw .invalidShape(name: "\(ctx.label)_pay", shape: proj.payload.shape, expected: "1D uint8") }
        guard proj.meta.dtype == .uint32, proj.meta.shape == [ctx.numExperts, 4] else { throw .invalidShape(name: "\(ctx.label)_meta", shape: proj.meta.shape, expected: "uint32 [\(ctx.numExperts), 4]") }
        try Neutrino2Checks.requireFiniteFloat(proj.scales, name: "\(ctx.label)_al")
        guard proj.scales.shape == [ctx.numExperts, ctx.outDim] else { throw .invalidShape(name: "\(ctx.label)_al", shape: proj.scales.shape, expected: "[\(ctx.numExperts), \(ctx.outDim)]") }
        let hostMeta = contiguous(proj.meta); eval(hostMeta)
        let (words, limit) = (hostMeta.asArray(UInt32.self), UInt64(proj.payload.size))
        var entries: [Neutrino2VQExpertEntry] = []; entries.reserveCapacity(ctx.numExperts)
        for e in 0 ..< ctx.numExperts { entries.append(try parseMeta(words: words, expert: e, limit: limit, ctx: ctx)) }
        return entries
    }
    private static func parseMeta(words: [UInt32], expert: Int, limit: UInt64, ctx: Neutrino2VQMetaContext) throws(Neutrino2Sub2BitError) -> Neutrino2VQExpertEntry {
        let b = expert * 4
        let offset64 = UInt64(words[b]) | (UInt64(words[b + 1]) << 32)
        let (bpr, bits) = (Int(words[b + 2]), Int(words[b + 3]))
        let expectedBpr: Int
        if ctx.isTrellis {
            do throws(NeutrinoFV51Error) { expectedBpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: ctx.inDim, stepBits: bits) }
            catch { throw .invalidConfiguration("\(ctx.label)[\(expert)]: \(error.description)") }
        } else {
            expectedBpr = try Neutrino2VQBitPacking.bytesPerRow(inDim: ctx.inDim, groupVecDim: ctx.vecDim, codeBits: bits)
            guard (1 << bits) <= ctx.cbCount else { throw .invalidCodebook("\(ctx.label)[\(expert)] bits \(bits) > cb \(ctx.cbCount)") }
        }
        guard bpr == expectedBpr else { throw .invalidConfiguration("\(ctx.label)[\(expert)] bpr \(bpr) != \(expectedBpr)") }
        let (rowBytes, ov1) = UInt64(ctx.outDim).multipliedReportingOverflow(by: UInt64(bpr))
        let (end64, ov2) = offset64.addingReportingOverflow(rowBytes)
        guard !ov1, !ov2, end64 <= limit, let start = Int(exactly: offset64), Int(exactly: end64) != nil else { throw .outOfBounds(name: "\(ctx.label)_pay[\(expert)]", detail: "\(offset64)..<\(end64) > \(limit)") }
        return Neutrino2VQExpertEntry(offset: start, bytesPerRow: bpr, bits: bits)
    }
}

public enum Neutrino2VocabTierSpec {
    case dense(weight: MLXArray)
    case affine(weight: MLXArray, scales: MLXArray, biases: MLXArray?, groupSize: Int, bits: Int)
    case vqCodebook(packed: MLXArray, scales: MLXArray, codebook: MLXArray, codeBits: Int)
    case trellisLUT(packed: MLXArray, scales: MLXArray, lutI8: MLXArray, stepBits: Int)
    public static func quantizeAffine(_ denseRows: MLXArray, groupSize: Int = 64, bits: Int) -> Neutrino2VocabTierSpec {
        let q = MLX.quantized(denseRows, groupSize: groupSize, bits: bits, mode: .affine)
        return .affine(weight: q.wq, scales: q.scales, biases: q.biases, groupSize: groupSize, bits: bits)
    }
}

public struct Neutrino2FourTierPayloads {
    public let t0: Neutrino2VocabTierSpec?, t1: Neutrino2VocabTierSpec?, t2: Neutrino2VocabTierSpec?, t3: Neutrino2VocabTierSpec?
    public init(t0: Neutrino2VocabTierSpec? = nil, t1: Neutrino2VocabTierSpec? = nil, t2: Neutrino2VocabTierSpec? = nil, t3: Neutrino2VocabTierSpec? = nil) {
        self.t0 = t0; self.t1 = t1; self.t2 = t2; self.t3 = t3
    }
}

final class Neutrino2TierSlot: Module {
    enum Kind { case dense, affine(groupSize: Int, bits: Int), vqCodebook(codeBits: Int), trellisLUT(stepBits: Int) }
    let kind: Kind, rowCount: Int, hiddenDim: Int
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "scales") var scales: MLXArray?
    @ParameterInfo(key: "biases") var biases: MLXArray?
    @ParameterInfo(key: "codebook") var codebook: MLXArray?

    init(spec: Neutrino2VocabTierSpec, hiddenDim: Int, label: String) throws(Neutrino2Sub2BitError) {
        let built = try Self.validate(spec: spec, hiddenDim: hiddenDim, label: label)
        self.kind = built.kind; self.rowCount = built.rows; self.hiddenDim = hiddenDim
        self._weight.wrappedValue = Neutrino2Checks.detach(built.weight); self._scales.wrappedValue = built.scales.map(Neutrino2Checks.detach)
        self._biases.wrappedValue = built.biases.map(Neutrino2Checks.detach); self._codebook.wrappedValue = built.codebook.map(Neutrino2Checks.detach)
        super.init()
        if training { freeze(); train(false) }
    }
}

extension Neutrino2TierSlot {
    private struct Built { let kind: Kind, rows: Int, weight: MLXArray, scales: MLXArray?, biases: MLXArray?, codebook: MLXArray? }
    private struct AffineSpec { let gSize: Int, bits: Int, hidden: Int, label: String }

    func decodeRows(_ idx: MLXArray) -> MLXArray { decodeSubset(w: weight.take(idx, axis: 0), sc: scales?.take(idx, axis: 0), bi: biases?.take(idx, axis: 0), rows: idx.size) }
    func decodeRange(_ r: Range<Int>) -> MLXArray { decodeSubset(w: weight[r.lowerBound ..< r.upperBound], sc: scales?[r.lowerBound ..< r.upperBound], bi: biases?[r.lowerBound ..< r.upperBound], rows: r.count) }
    func project(_ x2dF32: MLXArray, chunkRows: Int) -> MLXArray {
        switch kind {
        case .dense: return matmul(x2dF32, weight.asType(.float32).T)
        case .affine(let gSize, let bits):
            let sc = scales!.dtype == .float32 ? scales! : scales!.asType(.float32)
            let bi = biases.map { $0.dtype == .float32 ? $0 : $0.asType(.float32) }
            return quantizedMM(x2dF32, weight, scales: sc, biases: bi, transpose: true, groupSize: gSize, bits: bits, mode: .affine)
        case .vqCodebook, .trellisLUT:
            let step = Swift.max(1, chunkRows)
            let parts = stride(from: 0, to: rowCount, by: step).map { matmul(x2dF32, decodeRange($0 ..< Swift.min($0 + step, rowCount)).T) }
            return parts.count == 1 ? parts[0] : concatenated(parts, axis: -1)
        }
    }
    private func decodeSubset(w: MLXArray, sc: MLXArray?, bi: MLXArray?, rows: Int) -> MLXArray {
        switch kind {
        case .dense: return w.asType(.float32)
        case .affine(let gSize, let bits): return MLX.dequantized(w, scales: sc!, biases: bi, groupSize: gSize, bits: bits, mode: .affine, dtype: .float32)
        case .vqCodebook(let codeBits): return Neutrino2VQBitPacking.unpackCodebookRows(packed: w, scales: sc!, codebook: codebook!, inDim: hiddenDim, codeBits: codeBits)
        case .trellisLUT(let stepBits):
            let spec = NeutrinoFV51LinearSpec(outFeatures: rows, inFeatures: hiddenDim, scheme: .trellis(stepBits: stepBits))
            return NeutrinoFV51Decoder.dequantizeTrellisUnchecked(packed: w, scales: sc!, lutI8: codebook!, spec: spec, dtype: .float32)
        }
    }
    private static func validate(spec: Neutrino2VocabTierSpec, hiddenDim: Int, label: String) throws(Neutrino2Sub2BitError) -> Built {
        switch spec {
        case .dense(let w):
            try Neutrino2Checks.requireFiniteFloat(w, name: "\(label).weight")
            guard w.ndim == 2, w.dim(0) > 0, w.dim(1) == hiddenDim else { throw .invalidShape(name: "\(label).weight", shape: w.shape, expected: "[rows, \(hiddenDim)]") }
            return Built(kind: .dense, rows: w.dim(0), weight: w, scales: nil, biases: nil, codebook: nil)
        case .affine(let w, let sc, let bi, let gSize, let bits):
            try validateAffine(w: w, sc: sc, bi: bi, spec: AffineSpec(gSize: gSize, bits: bits, hidden: hiddenDim, label: label))
            return Built(kind: .affine(groupSize: gSize, bits: bits), rows: w.dim(0), weight: w, scales: sc, biases: bi, codebook: nil)
        case .vqCodebook(let p, let sc, let cb, let bits):
            try Neutrino2Checks.requireValidCodebook(cb, name: "\(label).codebook")
            let bpr = try Neutrino2VQBitPacking.bytesPerRow(inDim: hiddenDim, groupVecDim: cb.dim(1), codeBits: bits)
            guard (1 << bits) <= cb.dim(0) else { throw .invalidCodebook("\(label) codeBits=\(bits) > cb \(cb.dim(0))") }
            try validatePackedRows(packed: p, sc: sc, bpr: bpr, label: label)
            return Built(kind: .vqCodebook(codeBits: bits), rows: p.dim(0), weight: p, scales: sc, biases: nil, codebook: cb)
        case .trellisLUT(let p, let sc, let lut, let stepBits):
            try Neutrino2Checks.requireValidTrellisLUT(lut, name: "\(label).lut_i8")
            let bpr: Int
            do throws(NeutrinoFV51Error) { bpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: hiddenDim, stepBits: stepBits) }
            catch { throw .invalidConfiguration("\(label) trellis: \(error.description)") }
            try validatePackedRows(packed: p, sc: sc, bpr: bpr, label: label)
            return Built(kind: .trellisLUT(stepBits: stepBits), rows: p.dim(0), weight: p, scales: sc, biases: nil, codebook: lut)
        }
    }
    private static func validateAffine(w: MLXArray, sc: MLXArray, bi: MLXArray?, spec: AffineSpec) throws(Neutrino2Sub2BitError) {
        guard [2, 3, 4, 6, 8].contains(spec.bits), [32, 64, 128].contains(spec.gSize),
              spec.hidden.isMultiple(of: spec.gSize), (spec.hidden * spec.bits).isMultiple(of: 32) else {
            throw .invalidConfiguration("\(spec.label) affine bits=\(spec.bits) group=\(spec.gSize) invalid")
        }
        guard w.dtype == .uint32, w.ndim == 2, w.dim(0) > 0, w.dim(1) == (spec.hidden * spec.bits) / 32 else {
            throw .invalidShape(name: "\(spec.label).weight", shape: w.shape, expected: "uint32 [rows, \((spec.hidden * spec.bits) / 32)]")
        }
        try Neutrino2Checks.requireFiniteFloat(sc, name: "\(spec.label).scales")
        guard sc.shape == [w.dim(0), spec.hidden / spec.gSize] else { throw .invalidShape(name: "\(spec.label).scales", shape: sc.shape, expected: "[\(w.dim(0)), \(spec.hidden / spec.gSize)]") }
        guard let bi else { throw .invalidConfiguration("\(spec.label) affine quantization requires biases") }
        try Neutrino2Checks.requireFiniteFloat(bi, name: "\(spec.label).biases")
        guard bi.shape == sc.shape else { throw .invalidShape(name: "\(spec.label).biases", shape: bi.shape, expected: "\(sc.shape)") }
    }
    private static func validatePackedRows(packed: MLXArray, sc: MLXArray, bpr: Int, label: String) throws(Neutrino2Sub2BitError) {
        guard packed.dtype == .uint8, packed.ndim == 2, packed.dim(0) > 0, packed.dim(1) == bpr else { throw .invalidShape(name: "\(label).packed", shape: packed.shape, expected: "uint8 [rows, \(bpr)]") }
        try Neutrino2Checks.requireFiniteFloat(sc, name: "\(label).scales")
        guard sc.shape == [packed.dim(0)] else { throw .invalidShape(name: "\(label).scales", shape: sc.shape, expected: "[\(packed.dim(0))]") }
    }
}

public final class Neutrino2FourTierHead: Module {
    public static let defaultProjectionChunkRows = 4096
    public let vocabSize: Int, hiddenDim: Int, outputDType: DType, tierRowCounts: [Int]
    private let tierStarts: [Int]
    @ModuleInfo(key: "tiers") var tierSlots: [Neutrino2TierSlot]
    @ParameterInfo(key: "inv_perm") public var invPerm: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray?

    public init(
        hiddenDim: Int, tiers: Neutrino2FourTierPayloads, invPerm: MLXArray,
        bias: MLXArray? = nil, outputDType: DType = .float32
    ) throws(Neutrino2Sub2BitError) {
        guard hiddenDim > 0, hiddenDim <= Int(Int32.max) else { throw .invalidConfiguration("hiddenDim outside MLX dimension range") }
        guard NeutrinoFV51MetalKernels.supportedFloatDTypes.contains(outputDType) else { throw .unsupportedDType(name: "outputDType", dtype: "\(outputDType)") }
        let (slots, counts, starts, total) = try Self.buildSlots(tiers, hiddenDim: hiddenDim)
        let validatedPerm = try Self.validatePermutation(invPerm, vocabSize: total)
        if let bias {
            try Neutrino2Checks.requireFiniteFloat(bias, name: "bias")
            guard bias.shape == [total] else { throw .invalidShape(name: "bias", shape: bias.shape, expected: "[\(total)]") }
        }
        self.vocabSize = total; self.hiddenDim = hiddenDim; self.outputDType = outputDType; self.tierRowCounts = counts; self.tierStarts = starts
        self._tierSlots.wrappedValue = slots; self._invPerm.wrappedValue = Neutrino2Checks.detach(validatedPerm)
        self._bias.wrappedValue = bias.map(Neutrino2Checks.detach)
        super.init()
        if training { freeze(); train(false) }
    }
}

extension Neutrino2FourTierHead {
    public func embed(_ tokenIDs: MLXArray, outputDType overrideDType: DType? = nil) throws(Neutrino2Sub2BitError) -> MLXArray {
        try Neutrino2Checks.requireIndex(tokenIDs, name: "tokenIDs")
        guard tokenIDs.ndim >= 1 else { throw .invalidShape(name: "tokenIDs", shape: tokenIDs.shape, expected: "ndim >= 1") }
        let targetDType = overrideDType ?? outputDType
        guard NeutrinoFV51MetalKernels.supportedFloatDTypes.contains(targetDType) else { throw .unsupportedDType(name: "outputDType", dtype: "\(targetDType)") }
        guard tokenIDs.size > 0 else { return MLXArray.zeros(tokenIDs.shape + [hiddenDim], dtype: targetDType) }
        let flat64 = tokenIDs.reshaped([-1]).asType(.int64)
        let valid = (flat64 .>= Int64(0)) .&& (flat64 .< Int64(vocabSize))
        let permRows = invPerm.take(which(valid, flat64, Int64(0)).asType(.int32), axis: 0)
        var acc = MLXArray.zeros([flat64.size, hiddenDim], dtype: .float32)
        for (slot, start) in zip(tierSlots, tierStarts) {
            let inTier = valid .&& (permRows .>= Int32(start)) .&& (permRows .< Int32(start + slot.rowCount))
            let decoded = slot.decodeRows(which(inTier, permRows - Int32(start), Int32(0)))
            acc = acc + which(inTier.expandedDimensions(axis: -1), decoded, Float(0))
        }
        return Neutrino2Checks.castOutput(acc.reshaped(tokenIDs.shape + [hiddenDim]), to: targetDType)
    }
    public func projectLogits(_ hiddenStates: MLXArray, chunkRows: Int = defaultProjectionChunkRows) throws(Neutrino2Sub2BitError) -> MLXArray {
        try Neutrino2Checks.requireRealFloat(hiddenStates, name: "hiddenStates")
        guard hiddenStates.ndim >= 1, hiddenStates.dim(-1) == hiddenDim else { throw .invalidShape(name: "hiddenStates", shape: hiddenStates.shape, expected: "[..., \(hiddenDim)]") }
        let lead = Array(hiddenStates.shape.dropLast())
        guard hiddenStates.size > 0 else { return MLXArray.zeros(lead + [vocabSize], dtype: hiddenStates.dtype) }
        let x2dF32 = hiddenStates.reshaped([-1, hiddenDim]).asType(.float32)
        let tierLogits = tierSlots.map { $0.project(x2dF32, chunkRows: chunkRows) }
        let permLogits = tierLogits.count == 1 ? tierLogits[0] : concatenated(tierLogits, axis: -1)
        var canonical = permLogits.take(invPerm, axis: -1)
        if let bias { canonical = canonical + bias.asType(.float32) }
        return Neutrino2Checks.castOutput(canonical.reshaped(lead + [vocabSize]), to: hiddenStates.dtype)
    }
    public func asLinear(_ hiddenStates: MLXArray) throws(Neutrino2Sub2BitError) -> MLXArray { try projectLogits(hiddenStates) }
    public func callAsFunction(_ input: MLXArray) throws(Neutrino2Sub2BitError) -> MLXArray { input.dtype.isInteger ? try embed(input) : try projectLogits(input) }
    public func dequantizedWeight(dtype: DType = .float32) -> MLXArray {
        let parts = tierSlots.map { $0.decodeRange(0 ..< $0.rowCount) }
        let permTable = parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
        return Neutrino2Checks.castOutput(permTable.take(invPerm, axis: 0), to: dtype)
    }
    private static func buildSlots(_ tiers: Neutrino2FourTierPayloads, hiddenDim: Int) throws(Neutrino2Sub2BitError) -> ([Neutrino2TierSlot], [Int], [Int], Int) {
        var (slots, counts, starts, cursor) = ([Neutrino2TierSlot](), [Int](), [Int](), 0)
        for (label, maybeSpec) in [("t0", tiers.t0), ("t1", tiers.t1), ("t2", tiers.t2), ("t3", tiers.t3)] {
            if let spec = maybeSpec {
                let slot = try Neutrino2TierSlot(spec: spec, hiddenDim: hiddenDim, label: label)
                slots.append(slot); starts.append(cursor); counts.append(slot.rowCount); cursor += slot.rowCount
            } else { counts.append(0) }
        }
        guard cursor > 0, cursor <= Int(Int32.max) else { throw .invalidConfiguration("vocabulary outside MLX dimension range") }
        return (slots, counts, starts, cursor)
    }
    private static func validatePermutation(_ invPerm: MLXArray, vocabSize: Int) throws(Neutrino2Sub2BitError) -> MLXArray {
        try Neutrino2Checks.requireIndex(invPerm, name: "inv_perm")
        guard invPerm.shape == [vocabSize] else { throw .invalidShape(name: "inv_perm", shape: invPerm.shape, expected: "[\(vocabSize)]") }
        let host = contiguous(invPerm.asType(.int64)); eval(host)
        var (seen, out) = ([Bool](repeating: false, count: vocabSize), [Int32](repeating: 0, count: vocabSize))
        for (idx, mapped) in host.asArray(Int64.self).enumerated() {
            guard mapped >= 0, mapped < Int64(vocabSize) else { throw .invalidPermutation("inv_perm[\(idx)]=\(mapped) outside 0..<\(vocabSize)") }
            let pos = Int(mapped)
            guard !seen[pos] else { throw .invalidPermutation("inv_perm duplicates permuted row \(pos)") }
            seen[pos] = true; out[idx] = Int32(pos)
        }
        return MLXArray(out, [vocabSize])
    }
}
