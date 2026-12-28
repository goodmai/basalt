import BasaltCore
import Foundation
import MLX
import MLXNN

public enum Inkling2NeutrinoFV51Keys {
    public static let stepBitsSuffix = "fv51_step_bits"
}

public final class Inkling2NeutrinoFV51Linear: Linear, Quantized {
    public let spec: NeutrinoFV51LinearSpec
    public let useMetal: Bool
    @ParameterInfo(key: "scales") public var scales: MLXArray
    @ParameterInfo(key: "codebook") public var codebook: MLXArray
    @ParameterInfo(key: "sg") public var sg: MLXArray?
    @ParameterInfo(key: "q_rot") public var qRot: MLXArray?
    @ParameterInfo(key: "eora_a") public var eoraA: MLXArray?
    @ParameterInfo(key: "eora_b") public var eoraB: MLXArray?
    private let trellisMeta: MLXArray?

    public var groupSize: Int { spec.scheme.nominalGroupSize }
    public var bits: Int { spec.scheme.quantBits }
    public var mode: QuantizationMode { .affine }
    public override var shape: (Int, Int) { (spec.outFeatures, spec.inFeatures) }

    public init(
        packed: MLXArray,
        scales: MLXArray,
        codebook: MLXArray,
        spec: NeutrinoFV51LinearSpec,
        extras: NeutrinoFV51LinearExtras = .none,
        useMetal: Bool = true
    ) throws(NeutrinoFV51Error) {
        try Self.validateParameters(packed: packed, scales: scales, codebook: codebook, spec: spec, extras: extras)
        self.spec = spec
        self.useMetal = useMetal
        self.trellisMeta = try Self.makeTrellisMeta(for: spec)
        self._scales.wrappedValue = stopGradient(contiguous(scales))
        self._codebook.wrappedValue = stopGradient(contiguous(codebook))
        self._sg.wrappedValue = extras.basis.map { stopGradient(contiguous($0.sg)) }
        self._qRot.wrappedValue = extras.basis.map { stopGradient(contiguous($0.qMatrix)) }
        self._eoraA.wrappedValue = extras.eora.map { stopGradient(contiguous($0.a)) }
        self._eoraB.wrappedValue = extras.eora.map { stopGradient(contiguous($0.b)) }
        super.init(weight: stopGradient(contiguous(packed)), bias: extras.bias.map { stopGradient(contiguous($0)) })
        freeze()
        train(false)
    }

    public convenience init(
        wrapping linear: NeutrinoFV51Linear,
        eoraOverride: NeutrinoFV51EoRAAdapter? = nil,
        useMetal: Bool = true
    ) throws(NeutrinoFV51Error) {
        let basis = linear.sg.flatMap { s in linear.qRot.map { NeutrinoFV51BasisRotation(sg: s, qMatrix: $0) } }
        let existingEoRA = linear.eoraA.flatMap { a in linear.eoraB.map { NeutrinoFV51EoRAAdapter(a: a, b: $0) } }
        let extras = NeutrinoFV51LinearExtras(bias: linear.bias, basis: basis, eora: eoraOverride ?? existingEoRA)
        try self.init(
            packed: linear.weight,
            scales: linear.scales,
            codebook: linear.codebook,
            spec: linear.spec,
            extras: extras,
            useMetal: useMetal
        )
    }

    public func withEoRA(_ eora: NeutrinoFV51EoRAAdapter) throws(NeutrinoFV51Error) -> Inkling2NeutrinoFV51Linear {
        let basis = sg.flatMap { s in qRot.map { NeutrinoFV51BasisRotation(sg: s, qMatrix: $0) } }
        return try Inkling2NeutrinoFV51Linear(
            packed: weight,
            scales: scales,
            codebook: codebook,
            spec: spec,
            extras: NeutrinoFV51LinearExtras(bias: bias, basis: basis, eora: eora),
            useMetal: useMetal
        )
    }

    public func dequantizedWeight(dtype: DType = .float32) throws(NeutrinoFV51Error) -> MLXArray {
        switch spec.scheme {
        case .trellis:
            return try NeutrinoFV51Decoder.dequantizeTrellis(packed: weight, scales: scales, lutI8: codebook, spec: spec, dtype: dtype)
        case .normalFloat:
            return try NeutrinoFV51Decoder.dequantizeNormalFloat(packed: weight, scales: scales, centroids: codebook, spec: spec, dtype: dtype)
        }
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        try validateUpdate(parameters, verify: verify)
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let lead = Array(x.shape.dropLast())
        guard x.size > 0 else { return MLXArray.zeros(lead + [spec.outFeatures], dtype: x.dtype) }
        guard !training, x.ndim >= 1, NeutrinoFV51MetalKernels.supportedFloatDTypes.contains(x.dtype),
              x.dim(-1) == spec.inFeatures else {
            return denseForward(x)
        }
        switch spec.scheme {
        case .normalFloat(let bits, _) where bits == 4 || bits == 5:
            return forwardAttnNF(x)
        case .trellis:
            return forwardTrellis(x, lead: lead)
        case .normalFloat:
            return denseForward(x)
        }
    }
}

extension Inkling2NeutrinoFV51Linear {
    public static func load(
        from container: NeutrinoFV51Container,
        data: Data,
        spec: NeutrinoFV51LinearSpec,
        tensorNames: NeutrinoFV51LinearTensorNames,
        useMetal: Bool = true
    ) throws(NeutrinoFV51Error) -> Inkling2NeutrinoFV51Linear {
        let base = try NeutrinoFV51Linear.load(from: container, data: data, spec: spec, tensorNames: tensorNames)
        return try Inkling2NeutrinoFV51Linear(wrapping: base, useMetal: useMetal)
    }

    private static func makeTrellisMeta(for spec: NeutrinoFV51LinearSpec) throws(NeutrinoFV51Error) -> MLXArray? {
        guard case .trellis(let stepBits) = spec.scheme else { return nil }
        let bpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: spec.inFeatures, stepBits: stepBits)
        return MLXArray([UInt32(0), UInt32(0), UInt32(bpr), UInt32(stepBits)], [1, 4])
    }

    private static func requireRealFloat(_ array: MLXArray, name: String) throws(NeutrinoFV51Error) {
        guard NeutrinoFV51MetalKernels.supportedFloatDTypes.contains(array.dtype) else {
            throw .invalidMetadata("\(name) dtype \(array.dtype) must be float16, bfloat16, or float32")
        }
    }

    static func validateParameters(
        packed: MLXArray,
        scales: MLXArray,
        codebook: MLXArray,
        spec: NeutrinoFV51LinearSpec,
        extras: NeutrinoFV51LinearExtras
    ) throws(NeutrinoFV51Error) {
        try NeutrinoFV51Linear.validateParameters(
            packed: packed, scales: scales, codebook: codebook, spec: spec, extras: extras
        )
        _ = try NeutrinoFV51MetalKernels.checkedGridGroups(spec.outFeatures, perGroup: 4, label: "fv51_linear.grid")
        try requireRealFloat(scales, name: "scales")
        if case .normalFloat = spec.scheme { try requireRealFloat(codebook, name: "codebook") }
        if let bias = extras.bias { try requireRealFloat(bias, name: "bias") }
        if let basis = extras.basis {
            try requireRealFloat(basis.sg, name: "sg")
            try requireRealFloat(basis.qMatrix, name: "q_rot")
        }
        if let eora = extras.eora {
            try requireRealFloat(eora.a, name: "eora_a")
            try requireRealFloat(eora.b, name: "eora_b")
        }
    }

    private func validateUpdate(_ changes: ModuleParameters, verify: VerifyUpdate) throws(NeutrinoFV51Error) {
        let current = parameters()
        try Self.validateKeys(changes: changes, current: current, verify: verify)
        let nextSG = changes[unwrapping: "sg"] ?? sg
        let nextQ = changes[unwrapping: "q_rot"] ?? qRot
        let nextA = changes[unwrapping: "eora_a"] ?? eoraA
        let nextB = changes[unwrapping: "eora_b"] ?? eoraB
        guard (nextSG == nil) == (nextQ == nil) else { throw .invalidMetadata("incomplete basis rotation update") }
        guard (nextA == nil) == (nextB == nil) else { throw .invalidMetadata("incomplete EoRA update") }
        let basis = nextSG.flatMap { s in nextQ.map { NeutrinoFV51BasisRotation(sg: s, qMatrix: $0) } }
        let eora = nextA.flatMap { a in nextB.map { NeutrinoFV51EoRAAdapter(a: a, b: $0) } }
        try Self.validateParameters(
            packed: changes[unwrapping: "weight"] ?? weight,
            scales: changes[unwrapping: "scales"] ?? scales,
            codebook: changes[unwrapping: "codebook"] ?? codebook,
            spec: spec,
            extras: NeutrinoFV51LinearExtras(bias: changes[unwrapping: "bias"] ?? bias, basis: basis, eora: eora)
        )
    }

    private static func validateKeys(
        changes: ModuleParameters,
        current: ModuleParameters,
        verify: VerifyUpdate
    ) throws(NeutrinoFV51Error) {
        if verify.contains(.allModelKeysSet) {
            for key in current.keys where changes[unwrapping: key] == nil {
                throw .invalidMetadata("missing linear parameter \(key)")
            }
        }
        for (key, item) in changes {
            guard let prior = current[unwrapping: key] else {
                if verify.contains(.noUnusedKeys) { throw .invalidMetadata("unknown linear parameter \(key)") }
                continue
            }
            if case .none = item { continue }
            guard case .value(let value) = item else { throw .invalidMetadata("invalid linear parameter \(key)") }
            if verify.contains(.shapeMismatch), value.shape != prior.shape {
                throw .invalidDimensions(name: key, shape: value.shape)
            }
        }
    }
}

extension Inkling2NeutrinoFV51Linear {
    private func forwardAttnNF(_ x: MLXArray) -> MLXArray {
        let eora = eoraA.flatMap { a in eoraB.map { NeutrinoFV51EoRAAdapter(a: a, b: $0) } }
        if let sg, let qRot {
            let xF32 = x.asType(.float32)
            let xRot = Self.applyBasisRotation(xF32, sg: sg, qRot: qRot)
            let xIn = x.dtype == .float32 ? xRot : xRot.asType(x.dtype)
            let layer = NeutrinoFV51AttnNFLayer(
                packed: weight, scales: scales, centroids: codebook, spec: spec, bias: bias, eora: nil
            )
            let baseOut: MLXArray
            do throws(NeutrinoFV51Error) {
                baseOut = try NeutrinoFV51MetalKernels.attnNFGemv(x: xIn, layer: layer, useMetal: useMetal)
            } catch {
                return denseForward(x)
            }
            guard let eora else { return baseOut }
            let combined = baseOut.asType(.float32) + matmul(matmul(xF32, eora.b.asType(.float32).T), eora.a.asType(.float32).T)
            return x.dtype == .float32 ? combined : combined.asType(x.dtype)
        }
        let layer = NeutrinoFV51AttnNFLayer(
            packed: weight, scales: scales, centroids: codebook, spec: spec, bias: bias, eora: eora
        )
        do throws(NeutrinoFV51Error) {
            return try NeutrinoFV51MetalKernels.attnNFGemv(x: x, layer: layer, useMetal: useMetal)
        } catch {
            return denseForward(x)
        }
    }

    private func forwardTrellis(_ x: MLXArray, lead: [Int]) -> MLXArray {
        guard let meta = trellisMeta else { return denseForward(x) }
        let tokens = x.size / spec.inFeatures
        let xF32 = x.asType(.float32)
        let xIn: MLXArray
        if let sg, let qRot {
            let rotated = Self.applyBasisRotation(xF32, sg: sg, qRot: qRot)
            xIn = x.dtype == .float32 ? rotated : rotated.asType(x.dtype)
        } else {
            xIn = x
        }
        let vqLayer = NeutrinoFV51VQMoELayer(
            payload: contiguous(weight).reshaped([-1]),
            meta: meta,
            codebook: codebook,
            codebookKind: .lutI8,
            scales: scales.reshaped([1, spec.outFeatures]),
            geometry: NeutrinoFV51MoEGeometry(outFeatures: spec.outFeatures, inFeatures: spec.inFeatures)
        )
        let expertIDs = MLXArray.zeros([tokens, 1], dtype: .int32)
        let rawOut: MLXArray
        do throws(NeutrinoFV51Error) {
            rawOut = try NeutrinoFV51MetalKernels.vqMoEGemv(
                x: xIn.reshaped([tokens, spec.inFeatures]), layer: vqLayer, expertIndices: expertIDs, useMetal: useMetal
            )
        } catch {
            return denseForward(x)
        }
        let reshaped = rawOut.reshaped(lead + [spec.outFeatures])
        guard eoraA != nil || bias != nil else { return reshaped }
        var y = reshaped.asType(.float32)
        if let eoraA, let eoraB {
            y = y + matmul(matmul(xF32, eoraB.asType(.float32).T), eoraA.asType(.float32).T)
        }
        if let bias { y = y + bias.asType(.float32) }
        return x.dtype == .float32 ? y : y.asType(x.dtype)
    }

    private func denseForward(_ x: MLXArray) -> MLXArray {
        let xF32 = x.asType(.float32)
        let xRot = if let sg, let qRot {
            Self.applyBasisRotation(xF32, sg: sg, qRot: qRot)
        } else { xF32 }
        let denseW: MLXArray = switch spec.scheme {
        case .trellis:
            NeutrinoFV51Decoder.dequantizeTrellisUnchecked(packed: weight, scales: scales, lutI8: codebook, spec: spec, dtype: .float32)
        case .normalFloat:
            NeutrinoFV51Decoder.dequantizeNormalFloatUnchecked(packed: weight, scales: scales, centroids: codebook, spec: spec, dtype: .float32)
        }
        var y = matmul(xRot, denseW.T)
        if let eoraA, let eoraB {
            y = y + matmul(matmul(xF32, eoraB.asType(.float32).T), eoraA.asType(.float32).T)
        }
        if let bias { y = y + bias.asType(.float32) }
        return x.dtype == .float32 ? y : y.asType(x.dtype)
    }

    private static func applyBasisRotation(_ xF32: MLXArray, sg: MLXArray, qRot: MLXArray) -> MLXArray {
        let lead = Array(xF32.shape.dropLast())
        let inFeatures = xF32.dim(-1)
        let blocks = qRot.dim(0)
        let scaled = xF32 * sg.asType(.float32)
        return matmul(qRot.asType(.float32), scaled.reshaped([-1, blocks, inFeatures / blocks])).reshaped(lead + [inFeatures])
    }
}

extension NeutrinoFV51Linear {
    public func metalAccelerated(useMetal: Bool = true) throws(NeutrinoFV51Error) -> Inkling2NeutrinoFV51Linear {
        try Inkling2NeutrinoFV51Linear(wrapping: self, useMetal: useMetal)
    }
}

enum Inkling2NeutrinoFV51Installer {
    static func installMatching(in root: Module, weights: inout [String: MLXArray], useMetal: Bool = true) -> [String] {
        guard weights.values.contains(where: { $0.dtype == .uint8 }) else { return [] }
        var updates: [(String, Module)] = []
        var strippedKeys: [String] = []
        for (path, module) in root.leafModules().flattened() {
            guard module is Linear, !(module is any Quantized),
                  case .value(let unquantizedWeight) = module.parameters()["weight"],
                  weights["\(path).weight"]?.dtype == .uint8,
                  weights["\(path).scales"] != nil,
                  weights["\(path).codebook"] != nil else { continue }
            guard let built = try? buildLinear(path: path, unquantizedWeight: unquantizedWeight, weights: weights, useMetal: useMetal) else {
                continue
            }
            updates.append((path, built))
            strippedKeys.append("\(path).\(Inkling2NeutrinoFV51Keys.stepBitsSuffix)")
        }
        guard !updates.isEmpty else { return [] }
        FlintModel.applyLeafModuleUpdates(updates, in: root)
        for key in strippedKeys { weights.removeValue(forKey: key) }
        return updates.map(\.0).sorted()
    }

    static func installStrict(
        in root: Module,
        weights: [String: MLXArray],
        useMetal: Bool = true
    ) throws(NeutrinoFV51Error) -> [String] {
        var updates: [(String, Module)] = []
        for (path, module) in root.leafModules().flattened().sorted(by: { $0.0 < $1.0 }) {
            guard module is Linear, !(module is any Quantized),
                  case .value(let unquantizedWeight) = module.parameters()["weight"],
                  weights["\(path).weight"]?.dtype == .uint8 else { continue }
            let built = try buildLinear(path: path, unquantizedWeight: unquantizedWeight, weights: weights, useMetal: useMetal)
            updates.append((path, built))
        }
        guard !updates.isEmpty else { return [] }
        FlintModel.applyLeafModuleUpdates(updates, in: root)
        return updates.map(\.0)
    }

    private struct LinearDims {
        let out: Int
        let input: Int
        let bpr: Int
    }

    private static func buildLinear(
        path: String,
        unquantizedWeight: MLXArray,
        weights: [String: MLXArray],
        useMetal: Bool
    ) throws(NeutrinoFV51Error) -> Inkling2NeutrinoFV51Linear {
        guard let packed = weights["\(path).weight"] else { throw .missingTensor("\(path).weight") }
        guard let scales = weights["\(path).scales"] else { throw .missingTensor("\(path).scales") }
        guard let codebook = weights["\(path).codebook"] else { throw .missingTensor("\(path).codebook") }
        guard unquantizedWeight.ndim == 2 else { throw .invalidDimensions(name: path, shape: unquantizedWeight.shape) }
        let (outFeatures, inFeatures) = (unquantizedWeight.dim(0), unquantizedWeight.dim(1))
        guard packed.dtype == .uint8, packed.ndim == 2, packed.dim(0) == outFeatures, packed.dim(1) > 0 else {
            throw .invalidDimensions(name: "\(path).weight", shape: packed.shape)
        }
        let dims = LinearDims(out: outFeatures, input: inFeatures, bpr: packed.dim(1))
        let scheme = try inferScheme(path: path, dims: dims, scales: scales, codebook: codebook, weights: weights)
        let extras = try extractExtras(path: path, weights: weights)
        let spec = NeutrinoFV51LinearSpec(outFeatures: outFeatures, inFeatures: inFeatures, scheme: scheme)
        return try Inkling2NeutrinoFV51Linear(
            packed: packed, scales: scales, codebook: codebook, spec: spec, extras: extras, useMetal: useMetal
        )
    }

    private static func inferScheme(
        path: String,
        dims: LinearDims,
        scales: MLXArray,
        codebook: MLXArray,
        weights: [String: MLXArray]
    ) throws(NeutrinoFV51Error) -> NeutrinoFV51WeightScheme {
        if codebook.dtype == .int8 {
            let stepBits = try resolveTrellisStepBits(
                path: path, inFeatures: dims.input, packedBytesPerRow: dims.bpr, weights: weights
            )
            return .trellis(stepBits: stepBits)
        }
        guard NeutrinoFV51MetalKernels.supportedFloatDTypes.contains(codebook.dtype), codebook.ndim == 1 else {
            throw .invalidCodebook("\(path).codebook expected 1D float centroids or int8 trellis LUT")
        }
        let bits: Int
        switch codebook.dim(0) {
        case 8: bits = 3
        case 16: bits = 4
        case 32: bits = 5
        default: throw .invalidCodebook("\(path).codebook length \(codebook.dim(0)) must be 8, 16, or 32")
        }
        guard scales.ndim == 2, scales.dim(0) == dims.out, scales.dim(1) > 0, dims.input.isMultiple(of: scales.dim(1)) else {
            throw .invalidDimensions(name: "\(path).scales", shape: scales.shape)
        }
        return .normalFloat(bits: bits, groupSize: dims.input / scales.dim(1))
    }

    private static func resolveTrellisStepBits(
        path: String,
        inFeatures: Int,
        packedBytesPerRow: Int,
        weights: [String: MLXArray]
    ) throws(NeutrinoFV51Error) -> Int {
        if let hint = weights["\(path).\(Inkling2NeutrinoFV51Keys.stepBitsSuffix)"] {
            guard hint.size == 1 else { throw .invalidDimensions(name: "\(path).fv51_step_bits", shape: hint.shape) }
            guard hint.dtype.isInteger || NeutrinoFV51MetalKernels.supportedFloatDTypes.contains(hint.dtype),
                  let stepBits = Int(exactly: hint.asType(.float32, stream: .cpu).item(Float.self)) else {
                throw .invalidMetadata("\(path).fv51_step_bits must be an exact integer")
            }
            let expected = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: inFeatures, stepBits: stepBits)
            guard expected == packedBytesPerRow else {
                throw .byteSizeMismatch(name: "\(path).weight", expected: UInt64(expected), actual: UInt64(packedBytesPerRow))
            }
            return stepBits
        }
        var matches: [Int] = []
        for candidate in NeutrinoFV51Constants.supportedTrellisStepBits {
            if (try? NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: inFeatures, stepBits: candidate)) == packedBytesPerRow {
                matches.append(candidate)
            }
        }
        guard matches.count == 1, let resolved = matches.first else {
            throw .invalidMetadata("\(path) trellis bytes-per-row \(packedBytesPerRow) is ambiguous or invalid for inFeatures=\(inFeatures)")
        }
        return resolved
    }

    private static func extractExtras(
        path: String,
        weights: [String: MLXArray]
    ) throws(NeutrinoFV51Error) -> NeutrinoFV51LinearExtras {
        let bias = weights["\(path).bias"]
        let sg = weights["\(path).sg"]
        let qRot = weights["\(path).q_rot"]
        guard (sg == nil) == (qRot == nil) else {
            throw .invalidMetadata("incomplete basis rotation pair at \(path)")
        }
        let eoraA = weights["\(path).eora_a"]
        let eoraB = weights["\(path).eora_b"]
        guard (eoraA == nil) == (eoraB == nil) else {
            throw .invalidMetadata("incomplete EoRA adapter pair at \(path)")
        }
        let basis = sg.flatMap { s in qRot.map { NeutrinoFV51BasisRotation(sg: s, qMatrix: $0) } }
        let eora = eoraA.flatMap { a in eoraB.map { NeutrinoFV51EoRAAdapter(a: a, b: $0) } }
        return NeutrinoFV51LinearExtras(bias: bias, basis: basis, eora: eora)
    }
}

extension Inkling2NeutrinoRuntime {
    public static func preflightCheckpoint(
        in directory: URL,
        modelType: String? = NeutrinoModelDetectionCore.modelType,
        path: String? = nil
    ) throws(BasaltError) -> Inkling2NeutrinoPreflight {
        try Inkling2Checkpoint.preflightNeutrino(in: directory, modelType: modelType, path: path)
    }

    public static func installFV51Linears(
        in model: Inkling2Model,
        weights: [String: MLXArray],
        useMetal: Bool = true
    ) throws(NeutrinoFV51Error) -> [String] {
        try Inkling2NeutrinoFV51Installer.installStrict(in: model, weights: weights, useMetal: useMetal)
    }
}
