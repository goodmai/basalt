import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public protocol PALAdapterLayer: ParameterEfficientLayer, UnaryLayer {
    var maskState: PALRowMaskState { get }
    var rowDelta: MLXArray { get set }
    var lockedDelta: MLXArray { get }
    func activateRows(_ indices: [Int]) throws(AdapterNumericsError)
    func lockActiveRows()
    func exportUnscaledState() -> (parameters: [String: MLXArray], scale: Float)
}

public protocol NGLoRAAdapterLayer: ParameterEfficientLayer, UnaryLayer {
    var loraA: MLXArray { get set }
    var loraB: MLXArray { get set }
    var stepCount: Int { get }
    func applyNaturalGradientStep(fisher: [[Double]], gradA: MLXArray, gradB: MLXArray, learningRate: Double, config: NGLoRASolverConfig) throws(AdapterNumericsError)
    func exportUnscaledState() -> (parameters: [String: MLXArray], scale: Float)
}

struct PALRowBuffer {
    private(set) var maskState: PALRowMaskState
    private(set) var lockedDelta: MLXArray
    private(set) var activeRowMask: MLXArray

    init(outDim: Int, inDim: Int, activeRows: [Int]) throws(BasaltError) {
        let state = try PALNGSupport.makeMaskState(outDim: outDim, inDim: inDim, activeRows: activeRows)
        self.maskState = state
        self.lockedDelta = MLXArray.zeros([outDim, inDim], dtype: .float32)
        self.activeRowMask = PALNGSupport.makeMaskArray(state.activeMask, outDim: outDim)
    }

    mutating func activate(_ indices: [Int], outDim: Int) throws(AdapterNumericsError) {
        try maskState.activate(rows: indices)
        activeRowMask = PALNGSupport.makeMaskArray(maskState.activeMask, outDim: outDim)
    }

    mutating func lock(rowDelta: MLXArray, outDim: Int) -> MLXArray {
        let delta32 = rowDelta.asType(.float32)
        let merged = PALNGSupport.snapshot(lockedDelta + delta32 * activeRowMask)
        let kept = PALNGSupport.snapshot(delta32 * (Float(1.0) - activeRowMask))
        lockedDelta = merged
        maskState.lockAndRelease()
        activeRowMask = PALNGSupport.makeMaskArray(maskState.activeMask, outDim: outDim)
        return kept
    }

    func effectiveDelta(rowDelta: MLXArray, scale: Float) -> MLXArray {
        (lockedDelta + rowDelta.asType(.float32) * activeRowMask) * MLXArray(scale)
    }

    func exported(rowDelta: MLXArray, scale: Float) -> (parameters: [String: MLXArray], scale: Float) {
        (["row_delta": PALNGSupport.snapshot(rowDelta), "locked_delta": PALNGSupport.snapshot(lockedDelta)], scale)
    }
}

struct QuantizedSnapshot {
    let weight: MLXArray; let bias: MLXArray?; let scales: MLXArray; let biases: MLXArray?; let globalScale: MLXArray?
    init(_ linear: QuantizedLinear) {
        self.weight = PALNGSupport.snapshot(linear.weight); self.bias = linear.bias.map(PALNGSupport.snapshot)
        self.scales = PALNGSupport.snapshot(linear.scales); self.biases = linear.biases.map(PALNGSupport.snapshot)
        self.globalScale = linear.globalScale.map(PALNGSupport.snapshot)
    }
}

struct NGStepRequest {
    let loraA: MLXArray; let loraB: MLXArray; let fisher: [[Double]]; let gradA: MLXArray; let gradB: MLXArray
    let learningRate: Double; let stepCount: Int; let config: NGLoRASolverConfig
}

private struct SnapshotBox {
    let module: Module
}

private struct CustomLinearBox {
    let linear: Linear
}

public enum PALNGSupport {
    public static let palTrainableKeys: Set<String> = ["row_delta"]
    public static let ngTrainableKeys: Set<String> = ["lora_a", "lora_b"]

    public static func snapshot(_ array: MLXArray) -> MLXArray {
        let detached = stopGradient(array)
        eval(detached)
        return detached
    }
    public static func safeL2Norm(_ tensor: MLXArray, axis: Int) -> MLXArray {
        sqrt(maximum(sum(square(tensor.asType(.float32)), axis: axis), MLXArray(Float(1e-16))))
    }
    public static func applyUpdates(in root: Module, updates: [(String, Module)]) {
        PHMAdapterApplicator.updateLeafModules(in: root, updates: updates)
        QATAdapterLinear.invalidateAllInferenceCaches(in: root)
        BasaltCompiledTraceSeam.invalidateCompiledTraces(in: root)
        MLXInferenceEngine.settle(root)
    }
    @discardableResult
    public static func revert(in root: Module) -> [String] {
        let updates: [(String, Module)] = root.namedModules().compactMap { path, module in
            guard !path.isEmpty else { return nil }
            if let pal = module as? any PALAdapterLayer { return (path, pal.reverted()) }
            if let ng = module as? any NGLoRAAdapterLayer { return (path, ng.reverted()) }
            return nil
        }
        PHMAdapterApplicator.updateLeafModules(in: root, updates: updates)
        root.unfreeze()
        PHMAdapterApplicator.reFreezeQuantizedModules(in: root)
        QATAdapterLinear.invalidateAllInferenceCaches(in: root)
        BasaltCompiledTraceSeam.invalidateCompiledTraces(in: root)
        MLXInferenceEngine.settle(root)
        return updates.map(\.0)
    }
    public static func makePAL(linear: Linear, scale: Float = 1.0, activeRows: [Int] = []) throws(BasaltError) -> any PALAdapterLayer {
        if let ql = linear as? QuantizedLinear { return try QuantizedPALRowSparseLinear(linear: ql, scale: scale, activeRows: activeRows) }
        return try PALRowSparseLinear(linear: linear, scale: scale, activeRows: activeRows)
    }
    public static func makeNGLoRA(linear: Linear, rank: Int, scale: Float = 1.0, seed: UInt64 = 42) throws(BasaltError) -> any NGLoRAAdapterLayer {
        if let ql = linear as? QuantizedLinear { return try QuantizedNGLoRALinear(linear: ql, rank: rank, scale: scale, seed: seed) }
        return try NGLoRALinear(linear: linear, rank: rank, scale: scale, seed: seed)
    }
    static func validateCustomOrDense(_ linear: Linear, method: String) throws(BasaltError) -> Linear? {
        if linear is any PALAdapterLayer || linear is any NGLoRAAdapterLayer {
            throw .invalidRequestStructure(details: "\(method): layer is already wrapped by an adapter")
        }
        if linear is NF4Linear || linear is Raon1GlobalScaledLinear { return linear }
        if linear is any Quantized { throw .invalidRequestStructure(details: "\(method): unsupported quantized linear type \(type(of: linear))") }
        return nil
    }
    static func snapshotBase(_ linear: Linear, customBase: Linear?) -> Module {
        if let nf4 = customBase as? NF4Linear {
            let b = nf4.bias.map(snapshot)
            if let restored = try? NF4Linear(weight: snapshot(nf4.weight), bias: b, scales: snapshot(nf4.scales), groupSize: nf4.groupSize) { return restored }
            return NF4Linear(dense: SpectralLoRAMath.baseDenseWeight(of: nf4), bias: b, groupSize: nf4.groupSize)
        }
        if let rgs = customBase as? Raon1GlobalScaledLinear {
            return Raon1GlobalScaledLinear(weight: snapshot(rgs.weight), scales: snapshot(rgs.scales), globalScale: snapshot(rgs.globalScale), bias: rgs.bias.map(snapshot))
        }
        if let ql = linear as? QuantizedLinear {
            let snap = QuantizedSnapshot(ql)
            let restored = QuantizedLinear(weight: snap.weight, bias: snap.bias, scales: snap.scales, biases: snap.biases, groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode, globalScale: snap.globalScale)
            restored.freeze()
            return restored
        }
        return Linear(weight: snapshot(linear.weight), bias: linear.bias.map(snapshot))
    }
    static func fuseBase(linear: Linear, customBase: Linear?, delta: MLXArray) -> Module {
        if let customBase { return BasisLayerSupport.fusedCustomBaseLinear(linear: linear, customBase: customBase, deltaWeight: delta) }
        if let ql = linear as? QuantizedLinear {
            let fused = BasisLayerSupport.fusedQuantizedMergedLinear(ql, merged: SpectralLoRAMath.baseDenseWeight(of: ql) + delta)
            fused.freeze()
            return fused
        }
        return BasisLayerSupport.fusedDenseLinear(linear: linear, deltaWeight: delta)
    }
    static func makeMaskArray(_ mask: [Bool], outDim: Int) -> MLXArray {
        let arr = MLXArray(mask.map { $0 ? Float(1.0) : Float(0.0) }, [outDim, 1]); eval(arr); return arr
    }
    static func makeMaskState(outDim: Int, inDim: Int, activeRows: [Int]) throws(BasaltError) -> PALRowMaskState {
        do {
            var state = try PALRowMaskState(rowCount: outDim, colCount: inDim)
            try state.activate(rows: activeRows)
            return state
        } catch { throw .invalidRequestStructure(details: "pal: \(error.localizedDescription)") }
    }
}

extension PALNGSupport {
    static func stepFactors(_ request: NGStepRequest) throws(AdapterNumericsError) -> (MLXArray, MLXArray) {
        let lr = Float(request.learningRate)
        guard request.learningRate.isFinite, request.learningRate >= 0, lr.isFinite else { throw .invalidDamping }
        guard request.loraA.ndim == 2, request.loraB.ndim == 2,
              request.gradA.shape == request.loraA.shape, request.gradB.shape == request.loraB.shape else { throw .dimensionMismatch }
        let preconditioner = try NGLoRASolverCore.preparePreconditioner(
            fisher: request.fisher, stepCount: request.stepCount, config: request.config
        )
        let natA = try preconditionMatrix(request.gradA, axis: 1, preconditioner: preconditioner)
        let natB = try preconditionMatrix(request.gradB, axis: 0, preconditioner: preconditioner)
        let nextA = snapshot((request.loraA.asType(.float32) - lr * natA).asType(request.loraA.dtype))
        let nextB = snapshot((request.loraB.asType(.float32) - lr * natB).asType(request.loraB.dtype))
        guard isFinite(nextA).all().item(Bool.self), isFinite(nextB).all().item(Bool.self) else { throw .nonFiniteSolution }
        return (nextA, nextB)
    }
    private static func preconditionMatrix(_ grad: MLXArray, axis: Int, preconditioner: NGLoRAPreconditioner) throws(AdapterNumericsError) -> MLXArray {
        let f32 = grad.asType(.float32); eval(f32)
        let (rows, cols) = (f32.dim(0), f32.dim(1))
        var out = f32.asArray(Float.self)
        let (count, dim) = axis == 1 ? (rows, cols) : (cols, rows)
        var vec = Array(repeating: 0.0, count: dim)
        for idx in 0 ..< count {
            for k in 0 ..< dim { vec[k] = Double(out[axis == 1 ? (idx * cols + k) : (k * cols + idx)]) }
            let solved = try preconditioner.solve(gradient: vec)
            for k in 0 ..< dim { out[axis == 1 ? (idx * cols + k) : (k * cols + idx)] = Float(solved.naturalGradient[k]) }
        }
        return MLXArray(out, [rows, cols])
    }
}

public final class PALRowSparseLinear: Linear, PALAdapterLayer {
    public let adapterScale: Float
    public var loraEnabled: Bool = true
    private var rowBuffer: PALRowBuffer
    private let customBaseBox: CustomLinearBox?
    private let originalSnapshotBox: SnapshotBox
    @ParameterInfo(key: "row_delta") public var rowDelta: MLXArray
    public var maskState: PALRowMaskState { rowBuffer.maskState }
    public var lockedDelta: MLXArray { rowBuffer.lockedDelta }
    public override var shape: (Int, Int) { customBaseBox?.linear.shape ?? super.shape }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        try super.freeze(recursive: recursive, keys: BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: PALNGSupport.palTrainableKeys, explicitKeys: keys), strict: strict)
        customBaseBox?.linear.freeze()
    }
    public func activateRows(_ indices: [Int]) throws(AdapterNumericsError) { try rowBuffer.activate(indices, outDim: shape.0) }
    public func lockActiveRows() {
        let kept = rowBuffer.lock(rowDelta: rowDelta, outDim: shape.0)
        update(parameters: .unflattened(["row_delta": kept]))
    }
    public func materializeDeltaWeight() -> MLXArray { rowBuffer.effectiveDelta(rowDelta: rowDelta, scale: adapterScale) }
    public func exportUnscaledState() -> (parameters: [String: MLXArray], scale: Float) { rowBuffer.exported(rowDelta: rowDelta, scale: adapterScale) }
    public func fused() -> Module { PALNGSupport.fuseBase(linear: self, customBase: customBaseBox?.linear, delta: materializeDeltaWeight()) }
    public func reverted() -> Module { originalSnapshotBox.module }
    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let adapterInput = customBaseBox == nil ? BasisLayerSupport.castIfNeeded(x, to: weight.dtype) : x
        let baseOut = customBaseBox.map { $0.linear(x) } ?? super.callAsFunction(adapterInput)
        guard loraEnabled else { return baseOut }
        return baseOut + BasisLayerSupport.castIfNeeded(matmul(adapterInput.asType(.float32), materializeDeltaWeight().T), to: baseOut.dtype)
    }
    public convenience init(linear: Linear, scale: Float = 1.0, activeRows: [Int] = []) throws(BasaltError) {
        let custom = try PALNGSupport.validateCustomOrDense(linear, method: "pal")
        guard scale.isFinite, scale > 0 else { throw .invalidRequestStructure(details: "pal: scale must be finite and positive") }
        let (outDim, inDim) = linear.shape
        let buffer = try PALRowBuffer(outDim: outDim, inDim: inDim, activeRows: activeRows)
        self.init(validated: linear, customBase: custom, scale: scale, buffer: buffer, shape: (outDim, inDim))
    }
    private init(validated linear: Linear, customBase: Linear?, scale: Float, buffer: PALRowBuffer, shape: (Int, Int)) {
        self.rowBuffer = buffer; self.adapterScale = scale; self.customBaseBox = customBase.map(CustomLinearBox.init)
        self.originalSnapshotBox = SnapshotBox(module: PALNGSupport.snapshotBase(linear, customBase: customBase))
        self._rowDelta.wrappedValue = PALNGSupport.snapshot(MLXArray.zeros([shape.0, shape.1], dtype: .float32))
        super.init(weight: PALNGSupport.snapshot(linear.weight), bias: linear.bias.map(PALNGSupport.snapshot))
        train(linear.training); freeze()
    }
}

public final class QuantizedPALRowSparseLinear: QuantizedLinear, PALAdapterLayer {
    public let adapterScale: Float
    public var loraEnabled: Bool = true
    private var rowBuffer: PALRowBuffer
    private let originalSnapshotBox: SnapshotBox
    @ParameterInfo(key: "row_delta") public var rowDelta: MLXArray
    public var maskState: PALRowMaskState { rowBuffer.maskState }
    public var lockedDelta: MLXArray { rowBuffer.lockedDelta }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        try super.freeze(recursive: recursive, keys: BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: PALNGSupport.palTrainableKeys, explicitKeys: keys), strict: strict)
    }
    public func activateRows(_ indices: [Int]) throws(AdapterNumericsError) { try rowBuffer.activate(indices, outDim: shape.0) }
    public func lockActiveRows() {
        let kept = rowBuffer.lock(rowDelta: rowDelta, outDim: shape.0)
        update(parameters: .unflattened(["row_delta": kept]))
    }
    public func materializeDeltaWeight() -> MLXArray { rowBuffer.effectiveDelta(rowDelta: rowDelta, scale: adapterScale) }
    public func exportUnscaledState() -> (parameters: [String: MLXArray], scale: Float) { rowBuffer.exported(rowDelta: rowDelta, scale: adapterScale) }
    public func fused() -> Module { PALNGSupport.fuseBase(linear: self, customBase: nil, delta: materializeDeltaWeight()) }
    public func reverted() -> Module { originalSnapshotBox.module }
    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        return baseOut + BasisLayerSupport.castIfNeeded(matmul(baseInput.asType(.float32), materializeDeltaWeight().T), to: baseOut.dtype)
    }
    public convenience init(linear: QuantizedLinear, scale: Float = 1.0, activeRows: [Int] = []) throws(BasaltError) {
        guard scale.isFinite, scale > 0 else { throw .invalidRequestStructure(details: "pal: scale must be finite and positive") }
        let (outDim, inDim) = linear.shape
        let buffer = try PALRowBuffer(outDim: outDim, inDim: inDim, activeRows: activeRows)
        self.init(validated: linear, scale: scale, buffer: buffer, shape: (outDim, inDim))
    }
    private init(validated linear: QuantizedLinear, scale: Float, buffer: PALRowBuffer, shape: (Int, Int)) {
        let snap = QuantizedSnapshot(linear)
        self.rowBuffer = buffer; self.adapterScale = scale
        self.originalSnapshotBox = SnapshotBox(module: PALNGSupport.snapshotBase(linear, customBase: nil))
        self._rowDelta.wrappedValue = PALNGSupport.snapshot(MLXArray.zeros([shape.0, shape.1], dtype: .float32))
        super.init(weight: snap.weight, bias: snap.bias, scales: snap.scales, biases: snap.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode, globalScale: snap.globalScale)
        train(linear.training); freeze()
    }
}

public final class NGLoRALinear: Linear, NGLoRAAdapterLayer {
    public let adapterScale: Float
    public var loraEnabled: Bool = true
    public private(set) var stepCount: Int = 0
    private let customBaseBox: CustomLinearBox?
    private let originalSnapshotBox: SnapshotBox
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    public override var shape: (Int, Int) { customBaseBox?.linear.shape ?? super.shape }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        try super.freeze(recursive: recursive, keys: BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: PALNGSupport.ngTrainableKeys, explicitKeys: keys), strict: strict)
        customBaseBox?.linear.freeze()
    }
    public func applyNaturalGradientStep(fisher: [[Double]], gradA: MLXArray, gradB: MLXArray, learningRate: Double, config: NGLoRASolverConfig = NGLoRASolverConfig()) throws(AdapterNumericsError) {
        let req = NGStepRequest(loraA: loraA, loraB: loraB, fisher: fisher, gradA: gradA, gradB: gradB, learningRate: learningRate, stepCount: stepCount, config: config)
        let (nextA, nextB) = try PALNGSupport.stepFactors(req)
        update(parameters: .unflattened(["lora_a": nextA, "lora_b": nextB])); stepCount += 1
    }
    public func materializeDeltaWeight() -> MLXArray { SpectralLoRAMath.factorProduct(a: loraA, b: loraB, scale: adapterScale) }
    public func exportUnscaledState() -> (parameters: [String: MLXArray], scale: Float) { (["lora_a": PALNGSupport.snapshot(loraA), "lora_b": PALNGSupport.snapshot(loraB)], adapterScale) }
    public func fused() -> Module { PALNGSupport.fuseBase(linear: self, customBase: customBaseBox?.linear, delta: materializeDeltaWeight()) }
    public func reverted() -> Module { originalSnapshotBox.module }
    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let adapterInput = customBaseBox == nil ? BasisLayerSupport.castIfNeeded(x, to: weight.dtype) : x
        let baseOut = customBaseBox.map { $0.linear(x) } ?? super.callAsFunction(adapterInput)
        guard loraEnabled else { return baseOut }
        let aIn = BasisLayerSupport.castIfNeeded(adapterInput, to: loraA.dtype)
        return baseOut + BasisLayerSupport.castIfNeeded(matmul(matmul(aIn, loraA), loraB) * MLXArray(adapterScale).asType(loraA.dtype), to: baseOut.dtype)
    }
    public convenience init(linear: Linear, rank: Int, scale: Float = 1.0, seed: UInt64 = 42) throws(BasaltError) {
        let custom = try PALNGSupport.validateCustomOrDense(linear, method: "ng_lora")
        guard rank > 0, scale.isFinite, scale > 0 else { throw .invalidRequestStructure(details: "ng_lora: rank must be positive and scale finite positive") }
        self.init(validated: linear, customBase: custom, rank: rank, scale: scale, seed: seed)
    }
    private init(validated linear: Linear, customBase: Linear?, rank: Int, scale: Float, seed: UInt64) {
        let (outDim, inDim) = linear.shape
        let dtype = PEFTLoRAReader.computeType(of: linear)
        self.adapterScale = scale; self.customBaseBox = customBase.map(CustomLinearBox.init)
        self.originalSnapshotBox = SnapshotBox(module: PALNGSupport.snapshotBase(linear, customBase: customBase))
        self._loraA.wrappedValue = PALNGSupport.snapshot(BasisLayerSupport.kaimingUniformA(inDim: inDim, rank: rank, seed: seed).asType(dtype))
        self._loraB.wrappedValue = PALNGSupport.snapshot(MLXArray.zeros([rank, outDim], dtype: dtype))
        super.init(weight: PALNGSupport.snapshot(linear.weight), bias: linear.bias.map(PALNGSupport.snapshot))
        train(linear.training); freeze()
    }
}

public final class QuantizedNGLoRALinear: QuantizedLinear, NGLoRAAdapterLayer {
    public let adapterScale: Float
    public var loraEnabled: Bool = true
    public private(set) var stepCount: Int = 0
    private let originalSnapshotBox: SnapshotBox
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        try super.freeze(recursive: recursive, keys: BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: PALNGSupport.ngTrainableKeys, explicitKeys: keys), strict: strict)
    }
    public func applyNaturalGradientStep(fisher: [[Double]], gradA: MLXArray, gradB: MLXArray, learningRate: Double, config: NGLoRASolverConfig = NGLoRASolverConfig()) throws(AdapterNumericsError) {
        let req = NGStepRequest(loraA: loraA, loraB: loraB, fisher: fisher, gradA: gradA, gradB: gradB, learningRate: learningRate, stepCount: stepCount, config: config)
        let (nextA, nextB) = try PALNGSupport.stepFactors(req)
        update(parameters: .unflattened(["lora_a": nextA, "lora_b": nextB])); stepCount += 1
    }
    public func materializeDeltaWeight() -> MLXArray { SpectralLoRAMath.factorProduct(a: loraA, b: loraB, scale: adapterScale) }
    public func exportUnscaledState() -> (parameters: [String: MLXArray], scale: Float) { (["lora_a": PALNGSupport.snapshot(loraA), "lora_b": PALNGSupport.snapshot(loraB)], adapterScale) }
    public func fused() -> Module { PALNGSupport.fuseBase(linear: self, customBase: nil, delta: materializeDeltaWeight()) }
    public func reverted() -> Module { originalSnapshotBox.module }
    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        let aIn = BasisLayerSupport.castIfNeeded(baseInput, to: loraA.dtype)
        return baseOut + BasisLayerSupport.castIfNeeded(matmul(matmul(aIn, loraA), loraB) * MLXArray(adapterScale).asType(loraA.dtype), to: baseOut.dtype)
    }
    public convenience init(linear: QuantizedLinear, rank: Int, scale: Float = 1.0, seed: UInt64 = 42) throws(BasaltError) {
        guard rank > 0, scale.isFinite, scale > 0 else { throw .invalidRequestStructure(details: "ng_lora: rank must be positive and scale finite positive") }
        self.init(validated: linear, rank: rank, scale: scale, seed: seed)
    }
    private init(validated linear: QuantizedLinear, rank: Int, scale: Float, seed: UInt64) {
        let (outDim, inDim) = linear.shape
        let dtype = PEFTLoRAReader.computeType(of: linear)
        let snap = QuantizedSnapshot(linear)
        self.adapterScale = scale
        self.originalSnapshotBox = SnapshotBox(module: PALNGSupport.snapshotBase(linear, customBase: nil))
        self._loraA.wrappedValue = PALNGSupport.snapshot(BasisLayerSupport.kaimingUniformA(inDim: inDim, rank: rank, seed: seed).asType(dtype))
        self._loraB.wrappedValue = PALNGSupport.snapshot(MLXArray.zeros([rank, outDim], dtype: dtype))
        super.init(weight: snap.weight, bias: snap.bias, scales: snap.scales, biases: snap.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode, globalScale: snap.globalScale)
        train(linear.training); freeze()
    }
}
