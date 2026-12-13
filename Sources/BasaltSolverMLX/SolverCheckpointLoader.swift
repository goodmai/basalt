import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct SolverCheckpointConfig: Codable, Sendable, Equatable {
    public let vocabSize: Int
    public let goalVocabSize: Int
    public let observationLength: Int
    public let goalLength: Int
    public let actionCount: Int
    public let latentDimensions: Int
    public let operatorDimensions: Int
    public let attentionHeads: Int
    public let condLayers: Int
    public let goalLayers: Int
    public let rolloutHorizon: Int?
    public let ksClusters: Int
    public let koClusters: Int
    public let tacticalCount: Int
    public let structuralCount: Int
    public let topK: Int
    public let biasInsideSoftmax: Bool?
    public let depthRegulatorSigmaD: Float?
    public let depthRegulatorDCap: Float?
    public let routerLoadBias: [Float]?
    public let step: Int?
    public let stageIndex: Int?
    public let stageName: String?

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size"
        case goalVocabSize = "goal_vocab_size"
        case observationLength = "observation_length"
        case goalLength = "goal_length"
        case actionCount = "action_count"
        case latentDimensions = "latent_dimensions"
        case operatorDimensions = "operator_dimensions"
        case attentionHeads = "attention_heads"
        case condLayers = "cond_layers"
        case goalLayers = "goal_layers"
        case rolloutHorizon = "rollout_horizon"
        case ksClusters = "ks_clusters"
        case koClusters = "ko_clusters"
        case tacticalCount = "tactical_count"
        case structuralCount = "structural_count"
        case topK = "top_k"
        case biasInsideSoftmax = "bias_inside_softmax"
        case depthRegulatorSigmaD = "depth_regulator_sigma_d"
        case depthRegulatorDCap = "depth_regulator_d_cap"
        case routerLoadBias = "router_load_bias"
        case step
        case stageIndex = "stage_index"
        case stageName = "stage_name"
    }
}

public struct LoadedSolverCheckpoint {
    public let config: SolverCheckpointConfig
    public let modelConfig: SolverModelConfig
    public let model: SolverSystemTwoModel
    public let bankS: OnlineSphericalEMeansBank
    public let bankO: OnlineSphericalEMeansBank
    public let depthRegulator: DepthRegulatorModule
    public let muError: Float
    public let sigmaErrorSq: Float
    public let domainAdapterDiagnostics: SolverDomainAdapterMergeDiagnostics?

    public func depthConfig() -> DepthRegulatorConfig {
        depthRegulator.snapshotConfig()
    }
}

public struct SolverParityReport: Sendable, Equatable {
    public let maxAbsDiff: Float
    public let routerIndicesMatch: Bool
    public let perTensorMaxDiff: [String: Float]

    public init(maxAbsDiff: Float, routerIndicesMatch: Bool, perTensorMaxDiff: [String: Float]) {
        self.maxAbsDiff = maxAbsDiff
        self.routerIndicesMatch = routerIndicesMatch
        self.perTensorMaxDiff = perTensorMaxDiff
    }

    public var passed: Bool {
        routerIndicesMatch && maxAbsDiff <= 1e-4 && maxAbsDiff.isFinite
    }
}

public enum SolverCheckpointError: Error, Sendable, Equatable {
    case missingFile(String)
    case missingTensor(String)
    case invalidConfig(String)
}

public enum SolverCheckpointLoader {
    public static func downloadCheckpoint(
        repoId: String,
        subfolder: String? = nil,
        token: String? = nil,
        domainAdapter: String? = nil
    ) async throws -> URL {
        let effectiveSubfolder = subfolder.flatMap { $0.isEmpty ? nil : $0 }
        let hub = HuggingFaceHub()
        let directory = try await hub.downloadSnapshotNative(
            repoId: repoId,
            subfolder: effectiveSubfolder,
            rootOnly: effectiveSubfolder == nil,
            token: token
        ) { _, _, _ in }
        let target = OptionalAdapterFetchTarget(
            repoId: repoId, subfolder: effectiveSubfolder, directory: directory,
            domainAdapter: domainAdapter, token: token)
        await fetchOptionalDomainAdapterFiles(hub: hub, target: target)
        return directory
    }

    public static func filterSnapshotFilenames(_ names: [String], subfolder: String? = nil) -> [String] {
        let effectiveSubfolder = subfolder.flatMap { $0.isEmpty ? nil : $0 }
        return HubRequest.downloadable(names, subfolder: effectiveSubfolder, rootOnly: effectiveSubfolder == nil)
    }

    public static func loadActor(
        from directory: URL,
        domainAdapter: String? = nil
    ) throws -> (actor: SolverLatentActor, config: SolverCheckpointConfig, depthConfig: DepthRegulatorConfig) {
        let loaded = try load(from: directory, domainAdapter: domainAdapter)
        let cfg = loaded.config
        let snapped = loaded.depthConfig()
        let actor = SolverLatentActor(checkpoint: loaded)
        return (actor, cfg, snapped)
    }

    public static func load(
        from directory: URL,
        domainAdapter: String? = nil
    ) throws -> LoadedSolverCheckpoint {
        let raw = try loadRaw(from: directory, domainAdapter: domainAdapter)
        return LoadedSolverCheckpoint(
            config: raw.cfg, modelConfig: raw.modelCfg, model: raw.model,
            bankS: raw.bankS, bankO: raw.bankO, depthRegulator: raw.depthReg,
            muError: raw.mu, sigmaErrorSq: raw.sig2,
            domainAdapterDiagnostics: raw.adapterDiagnostics)
    }

    static func loadRaw(
        from directory: URL,
        domainAdapter: String? = nil
    ) throws -> (
        cfg: SolverCheckpointConfig, modelCfg: SolverModelConfig, model: SolverSystemTwoModel,
        bankS: OnlineSphericalEMeansBank, bankO: OnlineSphericalEMeansBank,
        depthReg: DepthRegulatorModule, mu: Float, sig2: Float,
        adapterDiagnostics: SolverDomainAdapterMergeDiagnostics?
    ) {
        let (cfg, modelCfg, routerCfg, depthCfg) = try parseConfig(from: directory)
        let phase1 = SolverDualLatentModel(
            config: modelCfg, condLayers: cfg.condLayers, goalLayers: cfg.goalLayers, seed: 1)
        let model = SolverSystemTwoModel(phase1: phase1, routerConfig: routerCfg, freezeActionHead: false)
        let bankS = OnlineSphericalEMeansBank(
            config: SphericalEMeansConfig(clusters: cfg.ksClusters, dimensions: cfg.latentDimensions, totalSteps: 100))
        let bankO = OnlineSphericalEMeansBank(
            config: SphericalEMeansConfig(clusters: cfg.koClusters, dimensions: cfg.operatorDimensions, totalSteps: 100))
        let depthReg = DepthRegulatorModule(config: depthCfg)
        let source = PopulateSource(directory: directory, cfg: cfg, domainAdapter: domainAdapter)
        let (mu, sig2, adapterDiag) = try populate(
            model: model, bankS: bankS, bankO: bankO, depthReg: depthReg, source: source)
        return (cfg, modelCfg, model, bankS, bankO, depthReg, mu, sig2, adapterDiag)
    }

    private static func parseConfig(from directory: URL) throws -> (
        cfg: SolverCheckpointConfig, modelCfg: SolverModelConfig,
        routerCfg: SystemTwoRouterConfig, depthCfg: DepthRegulatorConfig
    ) {
        let cfgURL = directory.appending(path: "config.json")
        guard FileManager.default.fileExists(atPath: cfgURL.path) else {
            throw SolverCheckpointError.missingFile(cfgURL.path)
        }
        let cfg = try JSONDecoder().decode(SolverCheckpointConfig.self, from: Data(contentsOf: cfgURL))
        let (modelCfg, routerCfg, depthCfg) = try buildConfigs(from: cfg)
        return (cfg, modelCfg, routerCfg, depthCfg)
    }

    private struct PopulateSource {
        let directory: URL
        let cfg: SolverCheckpointConfig
        let domainAdapter: String?
    }

    private static func populate(
        model: SolverSystemTwoModel,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank,
        depthReg: DepthRegulatorModule,
        source: PopulateSource
    ) throws -> (mu: Float, sig2: Float, adapterDiagnostics: SolverDomainAdapterMergeDiagnostics?) {
        let weightsURL = source.directory.appending(path: "model.safetensors")
        guard FileManager.default.fileExists(atPath: weightsURL.path) else {
            throw SolverCheckpointError.missingFile(weightsURL.path)
        }
        let allTensors = try MLX.loadArrays(url: weightsURL)
        let baseModelWeights = allTensors.filter { key, _ in
            !key.hasPrefix("ema_s.") && !key.hasPrefix("ema_o.")
                && !key.hasPrefix("depth_regulator.") && !key.hasPrefix("stats.")
        }
        let (modelWeights, adapterDiagnostics) = try mergeDomainAdapterIfPresent(
            baseModelWeights: baseModelWeights,
            directory: source.directory,
            domainAdapter: source.domainAdapter
        )
        try model.update(parameters: ModuleParameters.unflattened(modelWeights), verify: .all)
        if let loadBias = source.cfg.routerLoadBias, loadBias.count == model.router.expertCount {
            model.router.loadBias = loadBias
        }
        bankS.loadArrays(allTensors, prefix: "ema_s")
        bankO.loadArrays(allTensors, prefix: "ema_o")
        guard let dW = allTensors["depth_regulator.weights"], let dB = allTensors["depth_regulator.bias"] else {
            throw SolverCheckpointError.missingTensor("depth_regulator.weights / depth_regulator.bias")
        }
        try depthReg.update(parameters: ModuleParameters.unflattened(["weights": dW, "bias": dB]), verify: .all)
        eval(model, bankS.sums, bankS.weights, bankO.sums, bankO.weights, depthReg)
        let mu = allTensors["stats.mu_e"]?.asType(.float32).asArray(Float.self).first ?? 0
        let sig2 = allTensors["stats.sigma_e2"]?.asType(.float32).asArray(Float.self).first ?? 1
        return (mu, sig2, adapterDiagnostics)
    }

    private static func buildConfigs(
        from cfg: SolverCheckpointConfig
    ) throws -> (SolverModelConfig, SystemTwoRouterConfig, DepthRegulatorConfig) {
        let spec = EnvSpec(
            actionCount: cfg.actionCount,
            observationLength: cfg.observationLength,
            vocabSize: cfg.vocabSize,
            goalLength: cfg.goalLength,
            goalVocabSize: cfg.goalVocabSize,
            isTwoPlayer: false)
        var modelCfg = SolverModelConfig(spec: spec)
        modelCfg.latentDimensions = cfg.latentDimensions
        modelCfg.operatorDimensions = cfg.operatorDimensions
        modelCfg.attentionHeads = cfg.attentionHeads
        modelCfg.rolloutHorizon = cfg.rolloutHorizon ?? 8
        try modelCfg.validate()
        let routerCfg = SystemTwoRouterConfig(
            ksClusters: cfg.ksClusters,
            tacticalCount: cfg.tacticalCount,
            structuralCount: cfg.structuralCount,
            topK: cfg.topK,
            biasInsideSoftmax: cfg.biasInsideSoftmax ?? false)
        let depthCfg = DepthRegulatorConfig(
            sigmaD: cfg.depthRegulatorSigmaD ?? 0.68,
            dCap: cfg.depthRegulatorDCap ?? 32.0)
        return (modelCfg, routerCfg, depthCfg)
    }
}

extension SolverCheckpointLoader {
    public static func verifyParity(checkpoint: LoadedSolverCheckpoint, fixtureURL: URL) throws -> SolverParityReport {
        guard FileManager.default.fileExists(atPath: fixtureURL.path) else {
            throw SolverCheckpointError.missingFile(fixtureURL.path)
        }
        let f = try MLX.loadArrays(url: fixtureURL)
        let obs = try requireTensor("obs_tokens", in: f).asType(.int32)
        let goal = try requireTensor("goal_tokens", in: f).asType(.int32)
        let mot = try requireTensor("motivation", in: f).asType(.float32)
        let maskArr = try requireTensor("legal_mask", in: f)
        let model = checkpoint.model
        let zCond = model.phase1.emaCondEncoder(obs)
        let hGoal = model.phase1.goalEncoder.encodeGoalTokens(goal)
        let z0Goal = SolverMath.rmsNorm0(MLX.mean(hGoal, axis: 1))
        let zSubInit = model.projectGoalToConditionSpace(z0Goal)
        let hasShift = (mot[0..., 2] .> MLXArray(Float(0.5))).any().item(Bool.self)
        let out = model.forwardStep(
            input: SystemTwoInput(zCond: zCond, zSub: zSubInit, z0Goal: z0Goal, motivation: mot),
            bankS: checkpoint.bankS, bankO: checkpoint.bankO, subgoalActive: hasShift)
        let rawLogits = model.phase1.actionClassifier(out.operatorVector).asType(.float32)
        let masks = buildMasks(maskArr: maskArr, batch: obs.dim(0), actionCount: checkpoint.config.actionCount)
        let (maskedLogits, probs) = try model.decodePolicy(operatorVector: out.operatorVector, legalMasks: masks)
        let normDist = clip(out.dWin / MLXArray(max(Float(1), checkpoint.depthRegulator.dCap)), min: 0, max: 1)
        let normEnt = out.router.entropy / MLXArray(max(Float(1e-6), Foundation.log(Float(max(2, model.router.expertCount)))))
        let dFeats = stacked([normDist, MLXArray(Float(1)) - mot[0..., 0], mot[0..., 1], normEnt], axis: -1)
        let depthPsi = checkpoint.depthRegulator.psi(features: dFeats)
        let allowed = MLXArray([Bool](repeating: true, count: obs.dim(0) * 6)).reshaped(obs.dim(0), 6)
        let depthLogProbs = checkpoint.depthRegulator.logProbabilities(features: dFeats, allowedMask: allowed)
        eval(
            zCond, z0Goal, zSubInit, out.zTildeCond, out.zTildeSub, out.delta, out.operatorVector,
            out.router.selectedIndices, out.router.mixtureWeights, rawLogits, maskedLogits, probs,
            out.value, out.dWin, out.dLoss, out.updatedSubgoal, depthPsi, depthLogProbs)
        let pairs: [(String, MLXArray)] = [
            ("expected_z_cond", zCond), ("expected_z0_goal", z0Goal), ("expected_z_sub_init", zSubInit),
            ("expected_z_tilde_cond", out.zTildeCond), ("expected_z_tilde_sub", out.zTildeSub),
            ("expected_delta", out.delta), ("expected_operator_vector", out.operatorVector),
            ("expected_router_mixture_weights", out.router.mixtureWeights),
            ("expected_raw_logits", rawLogits), ("expected_masked_logits", maskedLogits),
            ("expected_probs", probs), ("expected_value", out.value), ("expected_d_win", out.dWin),
            ("expected_d_loss", out.dLoss), ("expected_updated_subgoal", out.updatedSubgoal),
            ("expected_depth_psi", depthPsi), ("expected_depth_log_probs", depthLogProbs),
        ]
        var diffs: [String: Float] = [:]
        var overall: Float = 0
        for (key, actual) in pairs {
            let expected = try requireTensor(key, in: f)
            let d = maxFiniteAbsDiff(actual: actual, expected: expected)
            diffs[key] = d
            if d > overall || !d.isFinite { overall = d }
        }
        let expIdx = try requireTensor("expected_router_selected_indices", in: f).asType(.int32).asArray(Int32.self)
        let actIdx = out.router.selectedIndices.asType(.int32).asArray(Int32.self)
        return SolverParityReport(maxAbsDiff: overall, routerIndicesMatch: expIdx == actIdx, perTensorMaxDiff: diffs)
    }

    private static func requireTensor(_ key: String, in map: [String: MLXArray]) throws -> MLXArray {
        guard let arr = map[key] else { throw SolverCheckpointError.missingTensor(key) }
        return arr
    }

    private static func buildMasks(maskArr: MLXArray, batch: Int, actionCount: Int) -> [ActionMask] {
        let raw = maskArr.asType(.bool).asArray(Bool.self)
        var masks: [ActionMask] = []
        masks.reserveCapacity(batch)
        for row in 0 ..< batch {
            var m = ActionMask()
            let base = row * actionCount
            for act in 0 ..< actionCount where raw[base + act] { m.insert(act) }
            masks.append(m)
        }
        return masks
    }

    private static func maxFiniteAbsDiff(actual: MLXArray, expected: MLXArray) -> Float {
        let a = actual.asType(.float32).asArray(Float.self)
        let e = expected.asType(.float32).asArray(Float.self)
        guard a.count == e.count else { return .infinity }
        var maxDiff: Float = 0
        for i in a.indices {
            if a[i].isInfinite || e[i].isInfinite {
                if a[i] != e[i] { return .infinity }
                continue
            }
            let diff = abs(a[i] - e[i])
            if diff.isNaN { return .infinity }
            if diff > maxDiff { maxDiff = diff }
        }
        return maxDiff
    }
}

extension SolverCheckpointLoader {
    private struct OptionalAdapterFetchTarget {
        let repoId: String
        let subfolder: String?
        let directory: URL
        let domainAdapter: String?
        let token: String?
    }

    public static func availableDomainAdapters(in directory: URL) throws -> SolverDomainAdaptersConfig? {
        try SolverDomainAdapterMerger.loadConfig(from: directory)
    }

    public static func optionalDomainAdapterPaths(
        domainAdapter: String?,
        config: SolverDomainAdaptersConfig?,
        subfolder: String? = nil
    ) -> [String] {
        var filenames = [SolverDomainAdapterMerger.configFilename]
        if let requested = domainAdapter, !requested.isEmpty {
            let resolved = config?.resolvedAdapterName(for: requested) ?? requested
            if SolverDomainAdapterMerger.isSafeAdapterName(resolved) {
                filenames.append(SolverDomainAdapterMerger.adapterFilename(for: resolved))
            }
        }
        guard let sub = subfolder, !sub.isEmpty else { return filenames }
        return filenames.map { "\(sub)/\($0)" }
    }

    static func mergeDomainAdapterIfPresent(
        baseModelWeights: [String: MLXArray],
        directory: URL,
        domainAdapter: String?
    ) throws -> ([String: MLXArray], SolverDomainAdapterMergeDiagnostics?) {
        guard let requested = domainAdapter, !requested.isEmpty else {
            return (baseModelWeights, nil)
        }
        guard let adapterConfig = try SolverDomainAdapterMerger.loadConfig(from: directory) else {
            return (baseModelWeights, nil)
        }
        let resolved = adapterConfig.resolvedAdapterName(for: requested)
        if adapterConfig.isIdentityBypassed(resolved) {
            let diag = SolverDomainAdapterMergeDiagnostics(
                adapterName: resolved, mergedLayers: 0, unmatchedKeys: [], usedDoRA: false, bypassed: true)
            return (baseModelWeights, diag)
        }
        guard adapterConfig.supportsAdapter(requested),
              let adapterURL = SolverDomainAdapterMerger.resolveAdapterFile(in: directory, adapterName: resolved) else {
            return (baseModelWeights, nil)
        }
        let adapterTensors = try MLX.loadArrays(url: adapterURL)
        let result = try SolverDomainAdapterMerger.merge(
            baseWeights: baseModelWeights,
            adapterWeights: adapterTensors,
            adapterName: resolved,
            config: adapterConfig
        )
        return (result.weights, result.diagnostics)
    }

    private static func fetchOptionalDomainAdapterFiles(
        hub: HuggingFaceHub,
        target: OptionalAdapterFetchTarget
    ) async {
        let cfgURL = target.directory.appending(path: SolverDomainAdapterMerger.configFilename)
        if !FileManager.default.fileExists(atPath: cfgURL.path) {
            guard target.domainAdapter != nil else { return }
            let cfgRemote = remotePath(SolverDomainAdapterMerger.configFilename, subfolder: target.subfolder)
            if let (data, _) = try? await hub.fetch(repoId: target.repoId, path: cfgRemote, token: target.token) {
                try? data.write(to: cfgURL, options: .atomic)
            }
        }
        guard let cfg = try? SolverDomainAdapterMerger.loadConfig(from: target.directory),
              let requested = target.domainAdapter, !requested.isEmpty else {
            return
        }
        let resolved = cfg.resolvedAdapterName(for: requested)
        guard cfg.supportsAdapter(requested),
              SolverDomainAdapterMerger.resolveAdapterFile(in: target.directory, adapterName: resolved) == nil,
              SolverDomainAdapterMerger.isSafeAdapterName(resolved) else {
            return
        }
        let filename = SolverDomainAdapterMerger.adapterFilename(for: resolved)
        let remote = remotePath(filename, subfolder: target.subfolder)
        if let (data, _) = try? await hub.fetch(repoId: target.repoId, path: remote, token: target.token) {
            try? data.write(to: target.directory.appending(path: filename), options: .atomic)
        }
    }

    private static func remotePath(_ filename: String, subfolder: String?) -> String {
        guard let subfolder, !subfolder.isEmpty else { return filename }
        return "\(subfolder)/\(filename)"
    }
}
