import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN

extension SolverBTXMacroFamily {
    public var tsv4Family: MacroCognitiveFamily {
        switch self {
        case .combinatorialPermutation: .combinatorialPermutation
        case .deterministicTactical: .deterministicTactical
        case .stochasticEquity: .stochasticEquity
        }
    }
}

extension SolverBTXHeadFamily {
    public var tsv4HeadFamily: TSV4OutputHeadFamily {
        switch self {
        case .policyValue: .policyValue
        case .cubelessEquity5: .cubelessEquity5
        }
    }
}

extension SolverBTXDomain {
    public var tsv4Family: MacroCognitiveFamily { macroFamily.tsv4Family }
    public var tsv4HeadFamily: TSV4OutputHeadFamily { headFamily.tsv4HeadFamily }
}

extension SolverBTXRouterDims {
    public init(config: TSV4DualRouterConfig) {
        let d = config.latentDimensions
        let macro = SolverBTXMacroRouterDims(
            latentDimensions: d,
            hiddenDimensions: max(32, d),
            macroFamilyCount: config.macroFamilyCount,
            headFamilyCount: config.headFamilyCount
        )
        let token = SolverBTXTokenRouterDims(
            latentDimensions: d,
            moeIntermediateSize: config.moeIntermediateSize,
            condLayers: config.condLayers,
            numSharedExperts: config.numSharedExperts,
            numRoutedExperts: config.numRoutedExperts,
            tokenTopK: config.tokenTopK
        )
        self.init(
            macro: macro,
            token: token,
            attentionHeads: config.attentionHeads,
            operatorDimensions: config.operatorDimensions,
            actionCount: config.actionCount
        )
    }
}

public struct SolverBTXProjectionDoRA {
    public let loraA: MLXArray
    public let loraB: MLXArray
    public let doraMagnitude: MLXArray?

    public init(loraA: MLXArray, loraB: MLXArray, doraMagnitude: MLXArray? = nil) {
        self.loraA = loraA
        self.loraB = loraB
        self.doraMagnitude = doraMagnitude
    }
}

public struct SolverBTXExpertDoRAAdapter {
    public let spec: SolverBTXAdapterSpec
    public let gate: SolverBTXProjectionDoRA
    public let up: SolverBTXProjectionDoRA
    public let down: SolverBTXProjectionDoRA

    public init(
        spec: SolverBTXAdapterSpec,
        gate: SolverBTXProjectionDoRA,
        up: SolverBTXProjectionDoRA,
        down: SolverBTXProjectionDoRA
    ) {
        self.spec = spec
        self.gate = gate
        self.up = up
        self.down = down
    }
}

public struct SolverBTXBaseExpertWeights {
    public let gateWeight: MLXArray
    public let upWeight: MLXArray
    public let downWeight: MLXArray

    public init(gateWeight: MLXArray, upWeight: MLXArray, downWeight: MLXArray) {
        self.gateWeight = gateWeight
        self.upWeight = upWeight
        self.downWeight = downWeight
    }

    public init(expert: SolverSwiGLUExpert) {
        self.gateWeight = stopGradient(expert.gateProj.weight)
        self.upWeight = stopGradient(expert.upProj.weight)
        self.downWeight = stopGradient(expert.downProj.weight)
    }
}

public struct SolverBTXFoldedLayerResult {
    public let layerIndex: Int
    public let layerPrefix: String
    public let tensors: [String: MLXArray]
    public let experts: [TSV4BTXExpertWeights]

    public func install(into model: SolverDualRouterV4Model) throws(SolverBTXUpcyclingError) {
        guard layerIndex >= 0, layerIndex < model.blocks.count else {
            throw .invalidManifest("layerIndex \(layerIndex) out of bounds for model with \(model.blocks.count) blocks")
        }
        let cfg = model.config
        let gateKey = "\(layerPrefix).switch_mlp.gate_proj.weight"
        let upKey = "\(layerPrefix).switch_mlp.up_proj.weight"
        let downKey = "\(layerPrefix).switch_mlp.down_proj.weight"
        guard let gate = tensors[gateKey], let up = tensors[upKey], let down = tensors[downKey] else {
            throw .invalidManifest("missing stacked expert tensors for \(layerPrefix)")
        }
        let interShape = [cfg.numRoutedExperts, cfg.moeIntermediateSize, cfg.latentDimensions]
        let downShape = [cfg.numRoutedExperts, cfg.latentDimensions, cfg.moeIntermediateSize]
        guard gate.shape == interShape else { throw .shapeMismatch(tensor: gateKey, expected: interShape, actual: gate.shape) }
        guard up.shape == interShape else { throw .shapeMismatch(tensor: upKey, expected: interShape, actual: up.shape) }
        guard down.shape == downShape else { throw .shapeMismatch(tensor: downKey, expected: downShape, actual: down.shape) }
        let switchMLP = model.blocks[layerIndex].moe.switchMLP
        do {
            try switchMLP.update(
                parameters: ModuleParameters.unflattened([
                    ("gate_proj.weight", stopGradient(gate.asType(.float32))),
                    ("up_proj.weight", stopGradient(up.asType(.float32))),
                    ("down_proj.weight", stopGradient(down.asType(.float32))),
                ]),
                verify: .all
            )
        } catch {
            throw .invalidManifest("failed updating switchMLP at \(layerPrefix): \(error)")
        }
        eval(switchMLP)
    }
}

public struct SolverBTXUpcycledCheckpoint {
    public let btxManifest: SolverBTXUpcyclingManifest
    public let tsv4Manifest: TSV4CheckpointManifest
    public let layerResults: [SolverBTXFoldedLayerResult]
    public let packedTensors: [String: MLXArray]
}

private struct SwitchMLPBackup {
    struct Entry {
        let key: String
        let shape: [Int]
        let dtype: DType
        let data: Data
    }

    let entries: [Entry]

    static let keys: Set<String> = ["gate_proj.weight", "up_proj.weight", "down_proj.weight"]

    static func capture(from switchMLP: SolverSwitchGLU) -> SwitchMLPBackup {
        let entries = switchMLP.parameters().flattened().compactMap { key, array -> Entry? in
            guard keys.contains(key) else { return nil }
            eval(array)
            return Entry(key: key, shape: array.shape, dtype: array.dtype, data: array.asData(access: .copy).data)
        }
        return SwitchMLPBackup(entries: entries)
    }

    func restore(into switchMLP: SolverSwitchGLU) {
        let pairs = entries.map { ($0.key, MLXArray($0.data, $0.shape, dtype: $0.dtype)) }
        switchMLP.update(parameters: ModuleParameters.unflattened(pairs))
        eval(switchMLP)
    }
}

public enum SolverBTXUpcycler: Sendable {
    public static let normFloorSquared: Float = 1e-16

    public static func foldLinearProjection(
        base: MLXArray,
        projection: SolverBTXProjectionDoRA,
        spec: SolverBTXAdapterSpec,
        label: String
    ) throws(SolverBTXUpcyclingError) -> MLXArray {
        try spec.validate()
        guard base.ndim == 2 else {
            throw .shapeMismatch(tensor: "\(label).base", expected: [-1, -1], actual: base.shape)
        }
        let outDim = base.dim(0)
        let inDim = base.dim(1)
        try validateRealFinite(base, name: "\(label).base", expectedShape: [outDim, inDim])
        try validateRealFinite(projection.loraA, name: "\(label).lora_a", expectedShape: [spec.rank, inDim])
        try validateRealFinite(projection.loraB, name: "\(label).lora_b", expectedShape: [outDim, spec.rank])
        let deltaW = matmul(projection.loraB.asType(.float32), projection.loraA.asType(.float32)) * MLXArray(spec.scale)
        let combined = base.asType(.float32) + deltaW
        let folded: MLXArray
        if spec.useDoRA {
            guard let magnitude = projection.doraMagnitude else {
                throw .missingDoRAMagnitude("\(label).dora_m")
            }
            try validateRealFinite(magnitude, name: "\(label).dora_m", expectedShape: [outDim])
            let rowMax = stopGradient(MLX.max(MLX.abs(combined), axis: 1, keepDims: true))
            let safeScale = stopGradient(MLX.where(rowMax .> Float(0), rowMax, MLXArray(Float(1))))
            let scaled = combined / safeScale
            let scaledNormSq = MLX.sum(scaled * scaled, axis: 1, keepDims: true)
            let scaledUnit = scaled / stopGradient(MLX.sqrt(MLX.maximum(scaledNormSq, MLXArray(normFloorSquared))))
            let unitDir = stopGradient(MLX.where(rowMax .> Float(0), scaledUnit, MLXArray.zeros(like: combined)))
            folded = stopGradient(unitDir * magnitude.asType(.float32).expandedDimensions(axis: 1))
        } else {
            folded = stopGradient(combined)
        }
        guard SolverDualRouterV4Loader.isFiniteArray(folded) else {
            throw .nonFiniteTensor("\(label).folded")
        }
        return folded
    }

    public static func foldExpert(
        base: SolverBTXBaseExpertWeights,
        adapter: SolverBTXExpertDoRAAdapter,
        label: String
    ) throws(SolverBTXUpcyclingError) -> TSV4BTXExpertWeights {
        let gateW = try foldLinearProjection(base: base.gateWeight, projection: adapter.gate, spec: adapter.spec, label: "\(label).gate_proj")
        let upW = try foldLinearProjection(base: base.upWeight, projection: adapter.up, spec: adapter.spec, label: "\(label).up_proj")
        let downW = try foldLinearProjection(base: base.downWeight, projection: adapter.down, spec: adapter.spec, label: "\(label).down_proj")
        return TSV4BTXExpertWeights(family: adapter.spec.domain.tsv4Family, gateWeight: gateW, upWeight: upW, downWeight: downW)
    }

    public static func foldAndPackLayer(
        layerIndex: Int,
        plan: SolverBTXUpcyclingPlan,
        base: SolverBTXBaseExpertWeights,
        adaptersBySlot: [Int: SolverBTXExpertDoRAAdapter]
    ) throws(SolverBTXUpcyclingError) -> SolverBTXFoldedLayerResult {
        try SolverBTXUpcyclingPlanner.validatePlan(plan)
        let tokenDims = plan.routerDims.token
        guard layerIndex >= 0, layerIndex < tokenDims.condLayers else {
            throw .invalidManifest("layerIndex \(layerIndex) outside 0..<\(tokenDims.condLayers)")
        }
        let interShape = [tokenDims.moeIntermediateSize, tokenDims.latentDimensions]
        let downShape = [tokenDims.latentDimensions, tokenDims.moeIntermediateSize]
        try validateRealFinite(base.gateWeight, name: "blocks.\(layerIndex).base.gate_proj", expectedShape: interShape)
        try validateRealFinite(base.upWeight, name: "blocks.\(layerIndex).base.up_proj", expectedShape: interShape)
        try validateRealFinite(base.downWeight, name: "blocks.\(layerIndex).base.down_proj", expectedShape: downShape)
        let layerPrefix = "blocks.\(layerIndex).moe"
        let sortedSlots = plan.slotAssignments.sorted { $0.slotIndex < $1.slotIndex }
        var foldedExperts: [TSV4BTXExpertWeights] = []
        foldedExperts.reserveCapacity(sortedSlots.count)
        for assignment in sortedSlots {
            guard let adapter = adaptersBySlot[assignment.slotIndex], adapter.spec == assignment.adapter else {
                throw .adapterSpecMismatch(slot: assignment.slotIndex)
            }
            let folded = try foldExpert(base: base, adapter: adapter, label: "\(layerPrefix).slot_\(assignment.slotIndex)")
            foldedExperts.append(folded)
        }
        let packed: [String: MLXArray]
        do {
            packed = try TSV4BTXExpertPackingSpec.packRoutedExperts(foldedExperts, layerPrefix: layerPrefix)
        } catch {
            throw .invalidManifest("failed packing routed experts at \(layerPrefix): \(error)")
        }
        return SolverBTXFoldedLayerResult(layerIndex: layerIndex, layerPrefix: layerPrefix, tensors: packed, experts: foldedExperts)
    }

    public static func upcycle(
        plan: SolverBTXUpcyclingPlan,
        model: SolverDualRouterV4Model,
        baseExpertsByLayer: [SolverBTXBaseExpertWeights],
        adaptersByLayer: [[Int: SolverBTXExpertDoRAAdapter]],
        weightsFilename: String = SolverDualRouterV4Loader.defaultWeightsFilename
    ) throws(SolverBTXUpcyclingError) -> SolverBTXUpcycledCheckpoint {
        try SolverBTXUpcyclingPlanner.validatePlan(plan)
        let modelDims = SolverBTXRouterDims(config: model.config)
        guard modelDims == plan.routerDims else {
            throw .invalidRouterDims("model config router dims do not match upcycling plan")
        }
        let layers = model.blocks.count
        guard baseExpertsByLayer.count == layers, adaptersByLayer.count == layers else {
            throw .invalidManifest("base experts and adapter maps must match layer count (\(layers))")
        }
        let manifests = try buildManifests(plan: plan, model: model, weightsFilename: weightsFilename)
        var results: [SolverBTXFoldedLayerResult] = []
        results.reserveCapacity(layers)
        var packedTensors: [String: MLXArray] = [:]
        for layerIdx in 0 ..< layers {
            let result = try foldAndPackLayer(
                layerIndex: layerIdx,
                plan: plan,
                base: baseExpertsByLayer[layerIdx],
                adaptersBySlot: adaptersByLayer[layerIdx]
            )
            results.append(result)
            for (key, value) in result.tensors {
                packedTensors[key] = value
            }
        }
        try installLayers(results, into: model)
        eval(model)
        return SolverBTXUpcycledCheckpoint(
            btxManifest: manifests.btx,
            tsv4Manifest: manifests.tsv4,
            layerResults: results,
            packedTensors: packedTensors
        )
    }

    package static func installLayers(
        _ results: [SolverBTXFoldedLayerResult],
        into model: SolverDualRouterV4Model
    ) throws(SolverBTXUpcyclingError) {
        let backups = model.blocks.map { SwitchMLPBackup.capture(from: $0.moe.switchMLP) }
        var touchedIndices: [Int] = []
        touchedIndices.reserveCapacity(results.count)
        do {
            for result in results {
                if result.layerIndex >= 0, result.layerIndex < backups.count {
                    touchedIndices.append(result.layerIndex)
                }
                try result.install(into: model)
            }
        } catch {
            for idx in touchedIndices.reversed() {
                backups[idx].restore(into: model.blocks[idx].moe.switchMLP)
            }
            throw error
        }
    }

    private static func buildManifests(
        plan: SolverBTXUpcyclingPlan,
        model: SolverDualRouterV4Model,
        weightsFilename: String
    ) throws(SolverBTXUpcyclingError) -> (btx: SolverBTXUpcyclingManifest, tsv4: TSV4CheckpointManifest) {
        let tensorCount = model.parameters().flattened().count + model.blocks.count
        let btxManifest = try SolverBTXUpcyclingPlanner.buildManifest(
            plan: plan, weightsFilename: weightsFilename, tensorCount: tensorCount
        )
        let familyAssignments = plan.slotAssignments.sorted { $0.slotIndex < $1.slotIndex }.map(\.macroFamily.tsv4Family)
        let packingSpecs = TSV4BTXExpertPackingSpec.defaultLayerSpecs(
            config: model.config, familyAssignments: familyAssignments
        )
        let tsv4Manifest = TSV4CheckpointManifest(
            config: model.config,
            tensorCount: tensorCount,
            perLayerRouterLoadBias: model.blocks.map(\.moe.routerLoadBias),
            btxPacking: packingSpecs,
            weightsFilename: weightsFilename
        )
        do {
            try tsv4Manifest.validate()
        } catch {
            throw .invalidManifest("TSV4 manifest validation failed: \(error)")
        }
        return (btxManifest, tsv4Manifest)
    }

    private static func validateRealFinite(
        _ array: MLXArray,
        name: String,
        expectedShape: [Int]
    ) throws(SolverBTXUpcyclingError) {
        switch array.dtype {
        case .float16, .bfloat16, .float32:
            break
        default:
            throw .unsupportedDType(tensor: name, dtype: "\(array.dtype)")
        }
        guard array.shape == expectedShape else {
            throw .shapeMismatch(tensor: name, expected: expectedShape, actual: array.shape)
        }
        guard SolverDualRouterV4Loader.isFiniteArray(array) else {
            throw .nonFiniteTensor(name)
        }
    }
}
