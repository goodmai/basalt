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
        do {
            for site in sites {
                let result = try graftLayer(site: site, experts: experts, mode: mode, in: model)
                baseExpertCount = result.baseExpertCount
                backups.append(result.backup)
                layerManifests.append(result.manifest)
            }
            MLXInferenceEngine.settle(model)
            eval(model)
            let baseNames = (0 ..< baseExpertCount).map { "expert_\($0)" }
            let scope = try ExpertGraftScope(
                baseExpertCount: baseExpertCount,
                graftedExpertCount: experts.count,
                baseBucketNames: baseNames,
                graftedBucketNames: experts.map(\.domainName))
            let manifest = try ExpertGraftManifest(
                scope: scope, trainedScaleRule: trainedScaleRule,
                layers: layerManifests, reversible: true)
            return MoEExpertGraftHandle(manifest: manifest, backups: backups)
        } catch let error as BasaltError {
            rollbackBestEffort(backups, in: model)
            throw error
        } catch {
            rollbackBestEffort(backups, in: model)
            throw .invalidRequestStructure(details: "manifest build failed: \(error)")
        }
    }

    private static func rollbackBestEffort(_ backups: [MoEExpertGraftBackup], in model: Module) {
        guard !backups.isEmpty else { return }
        for backup in backups.reversed() {
            restoreLayerBackup(backup, in: model)
        }
        MLXInferenceEngine.settle(model)
        eval(model)
    }

    private static func restoreLayerBackup(_ backup: MoEExpertGraftBackup, in model: Module) {
        _ = try? MLXInferenceEngine.replace(backup.routerPath, with: backup.routerModule, in: model)
        _ = try? MLXInferenceEngine.replace(backup.gateProjPath, with: backup.gateProjModule, in: model)
        _ = try? MLXInferenceEngine.replace(backup.upProjPath, with: backup.upProjModule, in: model)
        _ = try? MLXInferenceEngine.replace(backup.downProjPath, with: backup.downProjModule, in: model)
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
        let router = try encodeExpandedRouter(
            baseRouter: baseRouter, expanded: expanded, decoded: dec, scale: scale)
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
    private static func captureLayerBackup(for site: MoELayerSite) throws(BasaltError) -> MoEExpertGraftBackup {
        MoEExpertGraftBackup(
            routerPath: site.routerPath,
            routerModule: QuantizedProjectionCodec.cloneLinearSnapshot(site.router),
            gateProjPath: "\(site.switchPrefix).gate_proj",
            gateProjModule: try QuantizedProjectionCodec.cloneSwitchSnapshot(site.gateProj),
            upProjPath: "\(site.switchPrefix).up_proj",
            upProjModule: try QuantizedProjectionCodec.cloneSwitchSnapshot(site.upProj),
            downProjPath: "\(site.switchPrefix).down_proj",
            downProjModule: try QuantizedProjectionCodec.cloneSwitchSnapshot(site.downProj))
    }

    private static func graftLayer(
        site: MoELayerSite,
        experts: [SwiGLUExpertBundle],
        mode: RouterGraftMode,
        in model: Module
    ) throws(BasaltError) -> (baseExpertCount: Int, backup: MoEExpertGraftBackup, manifest: ExpertGraftLayerManifest) {
        let backup = try captureLayerBackup(for: site)

        let decRouter = try QuantizedProjectionCodec.decodeLinear(site.router)
        let decGate = try QuantizedProjectionCodec.decodeSwitch(site.gateProj)
        let decUp = try QuantizedProjectionCodec.decodeSwitch(site.upProj)
        let decDown = try QuantizedProjectionCodec.decodeSwitch(site.downProj)
        let baseN = decRouter.weight.dim(0)
        guard decGate.weight.dim(0) == baseN, decUp.weight.dim(0) == baseN, decDown.weight.dim(0) == baseN else {
            throw .invalidRequestStructure(details: "router and switch_mlp expert count mismatch at layer \(site.layerIndex)")
        }

        let newGate = try appendExpertsToSwitch(
            original: site.gateProj, decoded: decGate, weights: experts.map(\.gateWeight),
            biases: experts.map(\.gateBias), projectionName: "gate_proj")
        let newUp = try appendExpertsToSwitch(
            original: site.upProj, decoded: decUp, weights: experts.map(\.upWeight),
            biases: experts.map(\.upBias), projectionName: "up_proj")
        let newDown = try appendExpertsToSwitch(
            original: site.downProj, decoded: decDown, weights: experts.map(\.downWeight),
            biases: experts.map(\.downBias), projectionName: "down_proj")
        let expandedRouter = try buildExpandedRouter(decoded: decRouter, graftCount: experts.count, mode: mode)
        let newRouter = try encodeExpandedRouter(
            baseRouter: site.router, expanded: expandedRouter, decoded: decRouter, scale: 1.0)

        do {
            try MLXInferenceEngine.replace(site.routerPath, with: newRouter, in: model)
            try MLXInferenceEngine.replace("\(site.switchPrefix).gate_proj", with: newGate, in: model)
            try MLXInferenceEngine.replace("\(site.switchPrefix).up_proj", with: newUp, in: model)
            try MLXInferenceEngine.replace("\(site.switchPrefix).down_proj", with: newDown, in: model)
        } catch {
            restoreLayerBackup(backup, in: model)
            MLXInferenceEngine.settle(model)
            throw error
        }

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
        biases: [MLXArray?],
        projectionName: String
    ) throws(BasaltError) -> SwitchLinear {
        guard biases.count == weights.count else {
            throw .invalidRequestStructure(
                details: "\(projectionName) bias count \(biases.count) != weight count \(weights.count)")
        }
        let outDims = decoded.weight.dim(1)
        let inDims = decoded.weight.dim(2)
        var stackedWeights: [MLXArray] = []
        stackedWeights.reserveCapacity(weights.count)
        for (index, weight) in weights.enumerated() {
            stackedWeights.append(try convertDonorTensorToFloat32(
                weight,
                expectedShape: [outDims, inDims],
                label: "\(projectionName) expert[\(index)] weight"))
        }
        let mergedB = try buildMergedSwitchBias(
            decodedBias: decoded.bias,
            baseExpertCount: decoded.weight.dim(0),
            outDims: outDims,
            biases: biases,
            projectionName: projectionName)
        let appendedW = MLX.stacked(stackedWeights, axis: 0)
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

    private static func buildMergedSwitchBias(
        decodedBias: MLXArray?,
        baseExpertCount: Int,
        outDims: Int,
        biases: [MLXArray?],
        projectionName: String
    ) throws(BasaltError) -> MLXArray? {
        guard decodedBias != nil || biases.contains(where: { $0 != nil }) else {
            return nil
        }
        var extraB: [MLXArray] = []
        extraB.reserveCapacity(biases.count)
        for (index, bias) in biases.enumerated() {
            if let bias {
                extraB.append(try convertDonorTensorToFloat32(
                    bias,
                    expectedShape: [outDims],
                    label: "\(projectionName) expert[\(index)] bias"))
            } else {
                extraB.append(MLXArray.zeros([outDims], dtype: .float32))
            }
        }
        let baseB = decodedBias ?? MLXArray.zeros([baseExpertCount, outDims], dtype: .float32)
        return concatenated([baseB, MLX.stacked(extraB, axis: 0)], axis: 0)
    }
}

extension MoEExpertGrafter {
    fileprivate struct ExpandedRouterWeights {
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
            guard suppressionBias.isFinite else {
                throw .invalidRequestStructure(details: "scaleMatched suppressionBias must be finite")
            }
            guard donorRows.shape == [graftCount, hidden] else {
                throw .invalidRequestStructure(details: "donorRows shape \(donorRows.shape) != [\(graftCount), \(hidden)]")
            }
            guard isSupportedRealFloatDType(donorRows.dtype) else {
                throw .invalidRequestStructure(details: "donorRows has unsupported dtype \(donorRows.dtype)")
            }
            let donorDoubles = QuantizedProjectionCodec.toDoubles(donorRows)
            guard donorDoubles.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "scaleMatched donorRows must be finite")
            }
            let scaledDoubles: [Double]
            do {
                scaledDoubles = try HARCRouterCalibrator.scaleMatchRouterRows(
                    baseRows: baseDoubles, baseCount: baseCount,
                    donorRows: donorDoubles, donorCount: graftCount, hiddenSize: hidden)
            } catch {
                throw .invalidRequestStructure(details: "router scale match failed: \(error)")
            }
            guard scaledDoubles.allSatisfy({ $0.isFinite && Float($0).isFinite }) else {
                throw .invalidRequestStructure(details: "scaleMatched router rows produced non-finite values")
            }
            let rows = QuantizedProjectionCodec.fromDoubles(scaledDoubles, shape: [graftCount, hidden])
            let extraBias = try buildScaleMatchedBias(
                donorBias: donorBias, graftCount: graftCount, suppressionBias: suppressionBias)
            return (rows, extraBias, Double(suppressionBias))
        }
    }

    private static func buildScaleMatchedBias(
        donorBias: MLXArray?,
        graftCount: Int,
        suppressionBias: Float
    ) throws(BasaltError) -> MLXArray? {
        if let donorBias {
            let donorBias32 = try convertDonorTensorToFloat32(
                donorBias,
                expectedShape: [graftCount],
                label: "donorBias")
            let combined = donorBias32 + MLXArray(suppressionBias, dtype: .float32)
            let hasBad = (isNaN(combined) .|| isInf(combined)).any()
            eval(hasBad)
            guard !hasBad.item(Bool.self) else {
                throw .invalidRequestStructure(details: "scaleMatched combined bias contains non-finite values")
            }
            return combined
        }
        if suppressionBias != 0 {
            return MLXArray.full([graftCount], values: MLXArray(suppressionBias, dtype: .float32))
        }
        return nil
    }
}

private extension MoEExpertGrafter {
    static func isSupportedRealFloatDType(_ dtype: DType) -> Bool {
        switch dtype {
        case .float16, .bfloat16, .float32, .float64:
            true
        default:
            false
        }
    }

    static func encodeExpandedRouter(
        baseRouter: Linear,
        expanded: ExpandedRouterWeights,
        decoded: DecodedLinearProjection,
        scale: Float
    ) throws(BasaltError) -> Linear {
        if let ql = baseRouter as? QuantizedLinear,
           let direct = try QuantizedProjectionCodec.appendQuantizedLinearRows(
            base: ql, newRows: expanded.newRows, mergedBias: expanded.bias, scale: scale) {
            return direct
        }
        return try QuantizedProjectionCodec.encodeLinear(
            weight: expanded.weight, bias: expanded.bias, scale: scale,
            quantSpec: decoded.quantSpec, targetDType: decoded.originalDType)
    }

    static func convertDonorTensorToFloat32(
        _ tensor: MLXArray,
        expectedShape: [Int],
        label: String
    ) throws(BasaltError) -> MLXArray {
        guard tensor.shape == expectedShape else {
            throw .invalidRequestStructure(details: "\(label) shape \(tensor.shape) != \(expectedShape)")
        }
        let cast: MLXArray
        switch tensor.dtype {
        case .float16, .bfloat16, .float32:
            cast = tensor.asType(.float32)
        case .float64:
            cast = Device.withDefaultDevice(.cpu) {
                let f32 = tensor.asType(.float32)
                eval(f32)
                return f32
            }
        default:
            throw .invalidRequestStructure(details: "\(label) has unsupported dtype \(tensor.dtype)")
        }
        let hasBad = (isNaN(cast) .|| isInf(cast)).any()
        eval(hasBad)
        guard !hasBad.item(Bool.self) else {
            throw .invalidRequestStructure(details: "\(label) contains non-finite values")
        }
        return cast
    }
}
