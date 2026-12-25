import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum QuantizedPEFTFixtureTopology: String, Sendable, Codable, Equatable, CaseIterable {
    case dense
    case moe
    case hybrid
}

public struct QuantizedPEFTMatrixRow: Sendable, Codable, Equatable {
    public let fixtureName: String
    public let topology: QuantizedPEFTFixtureTopology
    public let method: String
    public let appliedLayers: Int
    public let trainableParamCount: Int
    public let mergeMaxAbsDiff: Float
    public let peakMemoryDeltaBytes: Int64
    public let stepLatencyMs: Double
    public let allFinite: Bool
    public let zeroDequantVerified: Bool
}

public struct QuantizedPEFTMatrixReport: Sendable, Codable, Equatable {
    public let seed: UInt64
    public let bits: Int
    public let groupSize: Int
    public let rank: Int
    public let rows: [QuantizedPEFTMatrixRow]

    public var allFinite: Bool {
        rows.allSatisfy(\.allFinite)
    }

    public init(seed: UInt64, bits: Int, groupSize: Int, rank: Int, rows: [QuantizedPEFTMatrixRow]) {
        self.seed = seed
        self.bits = bits
        self.groupSize = groupSize
        self.rank = rank
        self.rows = rows
    }
}

public struct QuantizedPEFTMatrixOptions: Sendable, Equatable {
    public var seed: UInt64
    public var rank: Int
    public var groupSize: Int
    public var bits: Int
    public var learningRate: Float
    public var methods: [MoEHybridPEFTKind]

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        self.seed = 1277
        self.rank = 4
        self.groupSize = 32
        self.bits = 4
        self.learningRate = 5e-3
        self.methods = [.qpissa, .qdora, .qaLoRA]
        configure(&self)
    }
}

public struct QuantizedPEFTFixtureSpec: Sendable, Equatable {
    public let name: String
    public let topology: QuantizedPEFTFixtureTopology
    public let targetSuffixes: [String]

    public init(name: String, topology: QuantizedPEFTFixtureTopology, targetSuffixes: [String]) {
        self.name = name
        self.topology = topology
        self.targetSuffixes = targetSuffixes
    }
}

public struct QuantizedPEFTMatrixFixture {
    public let spec: QuantizedPEFTFixtureSpec
    public let sampleInput: MLXArray
    public let buildModel: () throws -> Module
    public let forward: (Module, MLXArray) -> MLXArray

    public init(
        spec: QuantizedPEFTFixtureSpec,
        sampleInput: MLXArray,
        buildModel: @escaping () throws -> Module,
        forward: @escaping (Module, MLXArray) -> MLXArray
    ) {
        self.spec = spec
        self.sampleInput = sampleInput
        self.buildModel = buildModel
        self.forward = forward
    }
}

private final class TinyDensePEFTModule: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(dim: Int = 64) {
        self._qProj.wrappedValue = Linear(weight: MLXRandom.normal([dim, dim], dtype: .float32) * 0.1)
        self._oProj.wrappedValue = Linear(weight: MLXRandom.normal([dim, dim], dtype: .float32) * 0.1)
        super.init()
    }

    func forward(_ x: MLXArray) -> MLXArray {
        oProj(MLXNN.silu(qProj(x)))
    }
}

private final class TinyMoEPEFTModule: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    init(dim: Int = 64, numExperts: Int = 4) {
        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: dim, outputDims: dim, numExperts: numExperts,
            weight: MLXRandom.normal([numExperts, dim, dim], dtype: .float32) * 0.1
        )
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: dim, outputDims: dim, numExperts: numExperts,
            weight: MLXRandom.normal([numExperts, dim, dim], dtype: .float32) * 0.1
        )
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: dim, outputDims: dim, numExperts: numExperts,
            weight: MLXRandom.normal([numExperts, dim, dim], dtype: .float32) * 0.1
        )
        super.init()
    }

    func forward(_ x: MLXArray, indices: MLXArray) -> MLXArray {
        gateProj(x, indices) + upProj(x, indices) + downProj(x, indices)
    }
}

private final class TinyHybridPEFTModule: Module {
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    init(dim: Int = 64, numExperts: Int = 4) {
        self._inProj.wrappedValue = Linear(weight: MLXRandom.normal([dim, dim], dtype: .float32) * 0.1)
        self._outProj.wrappedValue = Linear(weight: MLXRandom.normal([dim, dim], dtype: .float32) * 0.1)
        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: dim, outputDims: dim, numExperts: numExperts,
            weight: MLXRandom.normal([numExperts, dim, dim], dtype: .float32) * 0.1
        )
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: dim, outputDims: dim, numExperts: numExperts,
            weight: MLXRandom.normal([numExperts, dim, dim], dtype: .float32) * 0.1
        )
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: dim, outputDims: dim, numExperts: numExperts,
            weight: MLXRandom.normal([numExperts, dim, dim], dtype: .float32) * 0.1
        )
        super.init()
    }

    func forward(_ x: MLXArray, indices: MLXArray) -> MLXArray {
        let hidden = outProj(MLXNN.silu(inProj(x)))
        return gateProj(hidden, indices) + upProj(hidden, indices) + downProj(hidden, indices)
    }
}

public enum QuantizedPEFTMatrixBenchmark {
    private struct StepMeasurement {
        let loss: Float
        let latencyMs: Double
        let gradsFinite: Bool
    }

    public static func defaultFixtures(seed: UInt64 = 1277) -> [QuantizedPEFTMatrixFixture] {
        let denseInput = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let x = MLXRandom.normal([2, 64], dtype: .float32) * 0.25
            eval(x)
            return x
        }
        let moeInput = withRandomState(MLXRandom.RandomState(seed: seed &+ 1)) {
            let x = MLXRandom.normal([1, 2, 1, 1, 64], dtype: .float32) * 0.25
            eval(x)
            return x
        }
        let indices = MLXArray([UInt32(0), 2, 1, 3], [1, 2, 2])
        eval(indices)
        return [
            QuantizedPEFTMatrixFixture(
                spec: QuantizedPEFTFixtureSpec(name: "tiny-dense", topology: .dense, targetSuffixes: ["q_proj", "o_proj"]),
                sampleInput: denseInput, buildModel: { TinyDensePEFTModule() },
                forward: { module, input in
                    guard let dense = module as? TinyDensePEFTModule else {
                        preconditionFailure("expected TinyDensePEFTModule, got \(type(of: module))")
                    }
                    return dense.forward(input)
                }
            ),
            QuantizedPEFTMatrixFixture(
                spec: QuantizedPEFTFixtureSpec(name: "tiny-moe", topology: .moe, targetSuffixes: ["gate_proj", "up_proj", "down_proj"]),
                sampleInput: moeInput, buildModel: { TinyMoEPEFTModule() },
                forward: { module, input in
                    guard let moe = module as? TinyMoEPEFTModule else {
                        preconditionFailure("expected TinyMoEPEFTModule, got \(type(of: module))")
                    }
                    return moe.forward(input, indices: indices)
                }
            ),
            QuantizedPEFTMatrixFixture(
                spec: QuantizedPEFTFixtureSpec(
                    name: "tiny-hybrid",
                    topology: .hybrid,
                    targetSuffixes: ["in_proj", "out_proj", "gate_proj", "up_proj", "down_proj"]
                ),
                sampleInput: moeInput, buildModel: { TinyHybridPEFTModule() },
                forward: { module, input in
                    guard let hybrid = module as? TinyHybridPEFTModule else {
                        preconditionFailure("expected TinyHybridPEFTModule, got \(type(of: module))")
                    }
                    return hybrid.forward(input, indices: indices)
                }
            ),
        ]
    }

    public static func run(
        fixtures: [QuantizedPEFTMatrixFixture] = defaultFixtures(),
        options: QuantizedPEFTMatrixOptions = QuantizedPEFTMatrixOptions()
    ) throws -> QuantizedPEFTMatrixReport {
        var rows: [QuantizedPEFTMatrixRow] = []
        rows.reserveCapacity(fixtures.count * options.methods.count)
        for fixture in fixtures {
            for method in options.methods {
                rows.append(try runRow(fixture: fixture, method: method, options: options))
            }
        }
        return QuantizedPEFTMatrixReport(
            seed: options.seed,
            bits: options.bits,
            groupSize: options.groupSize,
            rank: options.rank,
            rows: rows
        )
    }

    private static func prepareModel(
        fixture: QuantizedPEFTMatrixFixture,
        method: MoEHybridPEFTKind,
        options: QuantizedPEFTMatrixOptions
    ) throws -> (model: Module, appliedCount: Int) {
        let model = try withRandomState(MLXRandom.RandomState(seed: options.seed)) {
            let built = try fixture.buildModel()
            MLXNN.quantize(model: built, groupSize: options.groupSize, bits: options.bits, mode: .affine)
            MLXInferenceEngine.settle(built)
            return built
        }
        let config = MoEHybridPEFTConfig(
            kind: method,
            rank: options.rank,
            groupSize: method == .qaLoRA ? options.groupSize : nil,
            options: MoEHybridPEFTOptions {
                $0.useRSLoRA = true
                $0.loraAlpha = Float(options.rank * 2)
                $0.niterSVD = 2
                $0.loraPlusRatio = 4.0
                $0.targetSuffixes = fixture.spec.targetSuffixes
                $0.seed = options.seed
            }
        )
        let applied = try withRandomState(MLXRandom.RandomState(seed: options.seed &+ 1)) {
            try MoEHybridPEFTApplicator.apply(to: model, config: config)
        }
        return (model, applied.count)
    }

    private static func runRow(
        fixture: QuantizedPEFTMatrixFixture,
        method: MoEHybridPEFTKind,
        options: QuantizedPEFTMatrixOptions
    ) throws -> QuantizedPEFTMatrixRow {
        Memory.clearCache()
        let baseMemory = Int64(clamping: Memory.activeMemory)
        Memory.peakMemory = 0

        let (model, appliedCount) = try prepareModel(fixture: fixture, method: method, options: options)
        let trainableParamCount = model.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
        let optimizer = try MoEHybridPEFTApplicator.makeOptimizer(baseLR: options.learningRate, loraPlusRatio: 4.0)
        let step = executeStep(model: model, fixture: fixture, optimizer: optimizer)

        let adaptedOut = fixture.forward(model, fixture.sampleInput)
        eval(adaptedOut)
        let zeroDequantVerified = try applyMerge(to: model, method: method)
        let fusedOut = fixture.forward(model, fixture.sampleInput)
        eval(fusedOut)

        let mergeMaxAbsDiff = abs(fusedOut.asType(.float32) - adaptedOut.asType(.float32)).max().item(Float.self)
        let peakMemoryDeltaBytes = max(0, Int64(clamping: Memory.peakMemory) - baseMemory)
        let allFinite = step.loss.isFinite
            && step.gradsFinite
            && mergeMaxAbsDiff.isFinite
            && step.latencyMs.isFinite
            && step.latencyMs >= 0
            && allElementsFinite(adaptedOut)
            && allElementsFinite(fusedOut)

        return QuantizedPEFTMatrixRow(
            fixtureName: fixture.spec.name,
            topology: fixture.spec.topology,
            method: method.rawValue,
            appliedLayers: appliedCount,
            trainableParamCount: trainableParamCount,
            mergeMaxAbsDiff: mergeMaxAbsDiff,
            peakMemoryDeltaBytes: peakMemoryDeltaBytes,
            stepLatencyMs: step.latencyMs,
            allFinite: allFinite,
            zeroDequantVerified: zeroDequantVerified
        )
    }

    private static func executeStep(
        model: Module,
        fixture: QuantizedPEFTMatrixFixture,
        optimizer: TrainingOptimizer
    ) -> StepMeasurement {
        let wasTraining = model.training
        model.train(true)
        defer { model.train(wasTraining) }
        let gradFn = valueAndGrad(model: model) { current, arrays in
            let logits = fixture.forward(current, arrays[0]).asType(.float32)
            return [(logits * logits).mean()]
        }
        let clock = ContinuousClock()
        let start = clock.now
        let (values, grads) = gradFn(model, [fixture.sampleInput])
        optimizer.update(model: model, gradients: grads)
        let updatedParams = model.trainableParameters().flattened().map(\.1)
        eval(values, optimizer.innerState(), grads, updatedParams)
        let elapsed = start.duration(to: clock.now)
        let latencyMs = Double(elapsed.components.seconds) * 1e3 + Double(elapsed.components.attoseconds) / 1e15
        let gradsFinite = grads.flattened().allSatisfy { allElementsFinite($0.1) }
        return StepMeasurement(loss: values[0].item(Float.self), latencyMs: latencyMs, gradsFinite: gradsFinite)
    }

    private static func applyMerge(to model: Module, method: MoEHybridPEFTKind) throws(BasaltError) -> Bool {
        if method == .qaLoRA {
            let reports = try MoEHybridPEFTApplicator.fuseZeroDequant(in: model)
            return !reports.isEmpty && reports.allSatisfy { $0.weightBitIdentical && $0.scalesBitIdentical }
        }
        _ = MoEHybridPEFTApplicator.fuse(in: model)
        return false
    }

    private static func allElementsFinite(_ array: MLXArray) -> Bool {
        isFinite(array.asType(.float32)).all().item(Bool.self)
    }
}
