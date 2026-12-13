import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct SwiGLUMLXBiases {
    public let gate: MLXArray?
    public let up: MLXArray?
    public let down: MLXArray?

    public init(gate: MLXArray? = nil, up: MLXArray? = nil, down: MLXArray? = nil) {
        self.gate = gate
        self.up = up
        self.down = down
    }
}

public struct SwiGLUExpertBundle {
    public let domainName: String
    public let gateWeight: MLXArray
    public let upWeight: MLXArray
    public let downWeight: MLXArray
    public let gateBias: MLXArray?
    public let upBias: MLXArray?
    public let downBias: MLXArray?

    public init(
        domainName: String,
        gateWeight: MLXArray,
        upWeight: MLXArray,
        downWeight: MLXArray,
        biases: SwiGLUMLXBiases = SwiGLUMLXBiases()
    ) {
        self.domainName = domainName
        self.gateWeight = gateWeight
        self.upWeight = upWeight
        self.downWeight = downWeight
        self.gateBias = biases.gate
        self.upBias = biases.up
        self.downBias = biases.down
    }
}

public enum RouterGraftMode {
    case gateFPZeroForgetting(suppressionBias: Float = -1e4)
    case scaleMatched(donorRows: MLXArray, donorBias: MLXArray? = nil, suppressionBias: Float = 0.0)
}

public struct MoEExpertGraftBackup {
    let routerPath: String
    let routerModule: Linear
    let gateProjPath: String
    let gateProjModule: SwitchLinear
    let upProjPath: String
    let upProjModule: SwitchLinear
    let downProjPath: String
    let downProjModule: SwitchLinear
}

public struct MoEExpertGraftHandle {
    public let manifest: ExpertGraftManifest
    let backups: [MoEExpertGraftBackup]

    public func rollback(in model: Module) throws(BasaltError) {
        for backup in backups.reversed() {
            try MLXInferenceEngine.replace(backup.routerPath, with: backup.routerModule, in: model)
            try MLXInferenceEngine.replace(backup.gateProjPath, with: backup.gateProjModule, in: model)
            try MLXInferenceEngine.replace(backup.upProjPath, with: backup.upProjModule, in: model)
            try MLXInferenceEngine.replace(backup.downProjPath, with: backup.downProjModule, in: model)
        }
        MLXInferenceEngine.settle(model)
        eval(model)
    }
}

public struct TSLAJEPARouterExpansionOutput {
    public let router: Linear
    public let manifest: ExpertGraftManifest
}

public enum MoEExpertGrafter {
    public static func graft(
        experts: [SwiGLUExpertBundle],
        into model: Module,
        mode: RouterGraftMode = .gateFPZeroForgetting(),
        trainedScaleRule: TrainedScaleRule,
        layerIndices: [Int]? = nil
    ) throws(BasaltError) -> MoEExpertGraftHandle {
        guard !experts.isEmpty else {
            throw .invalidRequestStructure(details: "graft requires at least one SwiGLUExpertBundle")
        }
        let sites = discoverMoELayers(in: model, filter: layerIndices)
        guard !sites.isEmpty else {
            throw .modelConfigurationInvalid(path: "model", reason: "no graftable MoE switch_mlp + gate layers discovered")
        }
        var backups: [MoEExpertGraftBackup] = []
        var layerManifests: [ExpertGraftLayerManifest] = []
        var baseExpertCount = 0
        for site in sites {
            let result = try graftLayer(site: site, experts: experts, mode: mode, in: model)
            baseExpertCount = result.baseExpertCount
            backups.append(result.backup)
            layerManifests.append(result.manifest)
        }
        MLXInferenceEngine.settle(model)
        eval(model)
        let manifest: ExpertGraftManifest
        do {
            let baseNames = (0 ..< baseExpertCount).map { "expert_\($0)" }
            let scope = try ExpertGraftScope(
                baseExpertCount: baseExpertCount,
                graftedExpertCount: experts.count,
                baseBucketNames: baseNames,
                graftedBucketNames: experts.map(\.domainName))
            manifest = try ExpertGraftManifest(
                scope: scope, trainedScaleRule: trainedScaleRule,
                layers: layerManifests, reversible: true)
        } catch {
            throw .invalidRequestStructure(details: "manifest build failed: \(error)")
        }
        return MoEExpertGraftHandle(manifest: manifest, backups: backups)
    }

    public static func expandTSLAJEPARouter(
        baseRouter: Linear,
        expansion: TSLAJEPABucketExpansion,
        mode: RouterGraftMode,
        trainedScaleRule: TrainedScaleRule,
        scale: Float = 1.0
    ) throws(BasaltError) -> TSLAJEPARouterExpansionOutput {
        let dec = try QuantizedProjectionCodec.decodeLinear(baseRouter, scale: scale)
        guard dec.weight.dim(0) == expansion.baseCount else {
            throw .invalidRequestStructure(
                details: "TS-LAJEPA router has \(dec.weight.dim(0)) rows, expected \(expansion.baseCount)")
        }
        let expanded = try buildExpandedRouter(decoded: dec, graftCount: expansion.graftedCount, mode: mode)
        let router: Linear
        if let ql = baseRouter as? QuantizedLinear,
           let direct = try QuantizedProjectionCodec.appendQuantizedLinearRows(
            base: ql, newRows: expanded.newRows, mergedBias: expanded.bias, scale: scale) {
            router = direct
        } else {
            router = try QuantizedProjectionCodec.encodeLinear(
                weight: expanded.weight, bias: expanded.bias, scale: scale,
                quantSpec: dec.quantSpec, targetDType: dec.originalDType)
        }
        let layerManifest = ExpertGraftLayerManifest(
            layerIndex: 0,
            routerPath: "ts_lajepa.router",
            switchPrefix: "ts_lajepa.buckets",
            routerQuantization: QuantizedProjectionCodec.formatLabel(for: dec.quantSpec),
            switchQuantization: "bucket_heads",
            routerScale: RouterScaleSnapshot(
                rowNormBefore: expanded.normBefore,
                rowNormAfter: expanded.normAfter,
                graftedSuppressionBias: expanded.suppressionBias))
        let manifest: ExpertGraftManifest
        do {
            manifest = try expansion.buildManifest(trainedScaleRule: trainedScaleRule, layers: [layerManifest])
        } catch {
            throw .invalidRequestStructure(details: "TS-LAJEPA manifest build failed: \(error)")
        }
        return TSLAJEPARouterExpansionOutput(router: router, manifest: manifest)
    }

    private struct MoELayerSite {
        let layerIndex: Int
        let routerPath: String
        let switchPrefix: String
        let router: Linear
        let gateProj: SwitchLinear
        let upProj: SwitchLinear
        let downProj: SwitchLinear
    }

    private static func discoverMoELayers(in model: Module, filter: [Int]?) -> [MoELayerSite] {
        let modules = model.namedModules()
        let byPath = Dictionary(modules, uniquingKeysWith: { first, _ in first })
        let filterSet = filter.map(Set.init)
        var sites: [MoELayerSite] = []
        for (path, mod) in modules {
            guard path.hasSuffix(".mlp.gate"), let router = mod as? Linear,
                  let layerIdx = PVTuner.textBlockIndex(path) else { continue }
            if let filterSet, !filterSet.contains(layerIdx) { continue }
            let prefix = String(path.dropLast(".gate".count)) + ".switch_mlp"
            guard let gateProj = byPath["\(prefix).gate_proj"] as? SwitchLinear,
                  let upProj = byPath["\(prefix).up_proj"] as? SwitchLinear,
                  let downProj = byPath["\(prefix).down_proj"] as? SwitchLinear else { continue }
            sites.append(MoELayerSite(
                layerIndex: layerIdx, routerPath: path, switchPrefix: prefix,
                router: router, gateProj: gateProj, upProj: upProj, downProj: downProj))
        }
        return sites.sorted { $0.layerIndex < $1.layerIndex }
    }
}

extension MoEExpertGrafter {
    private static func graftLayer(
        site: MoELayerSite,
        experts: [SwiGLUExpertBundle],
        mode: RouterGraftMode,
        in model: Module
    ) throws(BasaltError) -> (baseExpertCount: Int, backup: MoEExpertGraftBackup, manifest: ExpertGraftLayerManifest) {
        let backup = MoEExpertGraftBackup(
            routerPath: site.routerPath,
            routerModule: QuantizedProjectionCodec.cloneLinearSnapshot(site.router),
            gateProjPath: "\(site.switchPrefix).gate_proj",
            gateProjModule: try QuantizedProjectionCodec.cloneSwitchSnapshot(site.gateProj),
            upProjPath: "\(site.switchPrefix).up_proj",
            upProjModule: try QuantizedProjectionCodec.cloneSwitchSnapshot(site.upProj),
            downProjPath: "\(site.switchPrefix).down_proj",
            downProjModule: try QuantizedProjectionCodec.cloneSwitchSnapshot(site.downProj))

        let decRouter = try QuantizedProjectionCodec.decodeLinear(site.router)
        let decGate = try QuantizedProjectionCodec.decodeSwitch(site.gateProj)
        let decUp = try QuantizedProjectionCodec.decodeSwitch(site.upProj)
        let decDown = try QuantizedProjectionCodec.decodeSwitch(site.downProj)
        let baseN = decRouter.weight.dim(0)
        guard decGate.weight.dim(0) == baseN, decUp.weight.dim(0) == baseN, decDown.weight.dim(0) == baseN else {
            throw .invalidRequestStructure(details: "router and switch_mlp expert count mismatch at layer \(site.layerIndex)")
        }

        let newGate = try appendExpertsToSwitch(
            original: site.gateProj, decoded: decGate, weights: experts.map(\.gateWeight), biases: experts.map(\.gateBias))
        let newUp = try appendExpertsToSwitch(
            original: site.upProj, decoded: decUp, weights: experts.map(\.upWeight), biases: experts.map(\.upBias))
        let newDown = try appendExpertsToSwitch(
            original: site.downProj, decoded: decDown, weights: experts.map(\.downWeight), biases: experts.map(\.downBias))
        let expandedRouter = try buildExpandedRouter(decoded: decRouter, graftCount: experts.count, mode: mode)
        let newRouter: Linear
        if let ql = site.router as? QuantizedLinear,
           let direct = try QuantizedProjectionCodec.appendQuantizedLinearRows(
            base: ql, newRows: expandedRouter.newRows, mergedBias: expandedRouter.bias, scale: 1.0) {
            newRouter = direct
        } else {
            newRouter = try QuantizedProjectionCodec.encodeLinear(
                weight: expandedRouter.weight, bias: expandedRouter.bias,
                scale: 1.0, quantSpec: decRouter.quantSpec, targetDType: decRouter.originalDType)
        }

        try MLXInferenceEngine.replace(site.routerPath, with: newRouter, in: model)
        try MLXInferenceEngine.replace("\(site.switchPrefix).gate_proj", with: newGate, in: model)
        try MLXInferenceEngine.replace("\(site.switchPrefix).up_proj", with: newUp, in: model)
        try MLXInferenceEngine.replace("\(site.switchPrefix).down_proj", with: newDown, in: model)

        let manifest = ExpertGraftLayerManifest(
            layerIndex: site.layerIndex,
            routerPath: site.routerPath,
            switchPrefix: site.switchPrefix,
            routerQuantization: QuantizedProjectionCodec.formatLabel(for: decRouter.quantSpec),
            switchQuantization: QuantizedProjectionCodec.formatLabel(for: decGate.quantSpec),
            routerScale: RouterScaleSnapshot(
                rowNormBefore: expandedRouter.normBefore,
                rowNormAfter: expandedRouter.normAfter,
                graftedSuppressionBias: expandedRouter.suppressionBias))
        return (baseN, backup, manifest)
    }

    private static func appendExpertsToSwitch(
        original: SwitchLinear,
        decoded: DecodedSwitchProjection,
        weights: [MLXArray],
        biases: [MLXArray?]
    ) throws(BasaltError) -> SwitchLinear {
        let outDims = decoded.weight.dim(1)
        let inDims = decoded.weight.dim(2)
        var stackedWeights: [MLXArray] = []
        stackedWeights.reserveCapacity(weights.count)
        for w in weights {
            guard w.shape == [outDims, inDims] else {
                throw .invalidRequestStructure(details: "grafted expert weight shape \(w.shape) != [\(outDims), \(inDims)]")
            }
            stackedWeights.append(w.asType(.float32))
        }
        let appendedW = MLX.stacked(stackedWeights, axis: 0)
        let hasAnyBias = decoded.bias != nil || biases.contains { $0 != nil }
        let mergedB: MLXArray?
        if hasAnyBias {
            let baseB = decoded.bias ?? MLXArray.zeros([decoded.weight.dim(0), outDims], dtype: .float32)
            let extraB = biases.map { b -> MLXArray in
                b?.asType(.float32) ?? MLXArray.zeros([outDims], dtype: .float32)
            }
            mergedB = concatenated([baseB, MLX.stacked(extraB, axis: 0)], axis: 0)
        } else {
            mergedB = nil
        }
        if let qsw = original as? QuantizedSwitchLinear,
           let direct = try QuantizedProjectionCodec.appendQuantizedSwitchExperts(
            base: qsw, appendedWeights: appendedW, mergedBias: mergedB, scale: decoded.scale) {
            return direct
        }
        let mergedW = concatenated([decoded.weight, appendedW], axis: 0)
        return try QuantizedProjectionCodec.encodeSwitch(
            weight: mergedW, bias: mergedB, scale: decoded.scale,
            quantSpec: decoded.quantSpec, targetDType: decoded.originalDType)
    }
}

extension MoEExpertGrafter {
    private struct ExpandedRouterWeights {
        let weight: MLXArray
        let newRows: MLXArray
        let bias: MLXArray?
        let normBefore: Double
        let normAfter: Double
        let suppressionBias: Double
    }

    private static func buildExpandedRouter(
        decoded: DecodedLinearProjection,
        graftCount: Int,
        mode: RouterGraftMode
    ) throws(BasaltError) -> ExpandedRouterWeights {
        let baseN = decoded.weight.dim(0)
        let hidden = decoded.weight.dim(1)
        let baseDoubles = QuantizedProjectionCodec.toDoubles(decoded.weight)
        let normBefore = HARCRouterCalibrator.meanRowL2Norm(rows: baseDoubles, rowCount: baseN, hiddenSize: hidden)
        let (newRows, extraBias, suppression) = try computeGraftedRouterRows(
            baseDoubles: baseDoubles, baseCount: baseN, graftCount: graftCount, hidden: hidden, mode: mode)
        let mergedW = concatenated([decoded.weight, newRows], axis: 0)
        let mergedB: MLXArray?
        if decoded.bias != nil || extraBias != nil {
            let baseB = decoded.bias ?? MLXArray.zeros([baseN], dtype: .float32)
            let tailB = extraBias ?? MLXArray.zeros([graftCount], dtype: .float32)
            mergedB = concatenated([baseB, tailB], axis: 0)
        } else {
            mergedB = nil
        }
        let mergedDoubles = QuantizedProjectionCodec.toDoubles(mergedW)
        let normAfter = HARCRouterCalibrator.meanRowL2Norm(rows: mergedDoubles, rowCount: baseN + graftCount, hiddenSize: hidden)
        return ExpandedRouterWeights(
            weight: mergedW, newRows: newRows, bias: mergedB,
            normBefore: normBefore, normAfter: normAfter, suppressionBias: suppression)
    }

    private static func computeGraftedRouterRows(
        baseDoubles: [Double],
        baseCount: Int,
        graftCount: Int,
        hidden: Int,
        mode: RouterGraftMode
    ) throws(BasaltError) -> (newRows: MLXArray, extraBias: MLXArray?, suppression: Double) {
        switch mode {
        case .gateFPZeroForgetting(let suppressionBias):
            guard suppressionBias.isFinite, suppressionBias <= 0 else {
                throw .invalidRequestStructure(details: "Gate-FP suppressionBias must be finite and non-positive")
            }
            let rows = MLXArray.zeros([graftCount, hidden], dtype: .float32)
            let bias = MLXArray.full([graftCount], values: MLXArray(suppressionBias, dtype: .float32))
            return (rows, bias, Double(suppressionBias))
        case .scaleMatched(let donorRows, let donorBias, let suppressionBias):
            guard donorRows.shape == [graftCount, hidden] else {
                throw .invalidRequestStructure(details: "donorRows shape \(donorRows.shape) != [\(graftCount), \(hidden)]")
            }
            let donorDoubles = QuantizedProjectionCodec.toDoubles(donorRows)
            let scaledDoubles: [Double]
            do {
                scaledDoubles = try HARCRouterCalibrator.scaleMatchRouterRows(
                    baseRows: baseDoubles, baseCount: baseCount,
                    donorRows: donorDoubles, donorCount: graftCount, hiddenSize: hidden)
            } catch {
                throw .invalidRequestStructure(details: "router scale match failed: \(error)")
            }
            let rows = QuantizedProjectionCodec.fromDoubles(scaledDoubles, shape: [graftCount, hidden])
            let extraBias: MLXArray?
            if let donorBias {
                guard donorBias.shape == [graftCount] else {
                    throw .invalidRequestStructure(details: "donorBias shape \(donorBias.shape) != [\(graftCount)]")
                }
                extraBias = donorBias.asType(.float32) + MLXArray(suppressionBias, dtype: .float32)
            } else if suppressionBias != 0 {
                extraBias = MLXArray.full([graftCount], values: MLXArray(suppressionBias, dtype: .float32))
            } else {
                extraBias = nil
            }
            return (rows, extraBias, Double(suppressionBias))
        }
    }
}
