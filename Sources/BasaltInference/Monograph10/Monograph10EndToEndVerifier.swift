import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct Monograph10EndToEndConfig: Sendable, Codable, Equatable {
    public let commitSHA: String
    public let subjectID: String
    public let tier: Monograph10VerificationTier
    public let verifiedAtEpochSeconds: Int64
    public let seed: UInt64

    public init(
        commitSHA: String,
        subjectID: String,
        tier: Monograph10VerificationTier = .fixture,
        verifiedAtEpochSeconds: Int64,
        seed: UInt64 = 55
    ) {
        self.commitSHA = commitSHA
        self.subjectID = subjectID
        self.tier = tier
        self.verifiedAtEpochSeconds = verifiedAtEpochSeconds
        self.seed = seed
    }

    public func validate() throws(BasaltError) {
        guard Monograph10VerificationMatrixCore.isValidCommitSHA(commitSHA) else {
            throw .invalidRequestStructure(details: "monograph10 verifier: invalid commitSHA '\(commitSHA)'")
        }
        guard !subjectID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "monograph10 verifier: subjectID must be non-empty")
        }
        guard verifiedAtEpochSeconds > 0 else {
            throw .invalidRequestStructure(details: "monograph10 verifier: verifiedAtEpochSeconds must be > 0")
        }
    }

    public enum CodingKeys: String, CodingKey {
        case tier, seed
        case commitSHA = "commit_sha"
        case subjectID = "subject_id"
        case verifiedAtEpochSeconds = "verified_at_epoch_seconds"
    }
}

public struct Monograph10ModelProbeSummary: Sendable, Codable, Equatable {
    public let targetLayerPath: String
    public let capturedLayerCount, vocabSize, kvCacheBytes: Int
    public let weightsRestoredBitExact: Bool

    public init(
        targetLayerPath: String,
        capturedLayerCount: Int,
        vocabSize: Int,
        kvCacheBytes: Int,
        weightsRestoredBitExact: Bool
    ) {
        self.targetLayerPath = targetLayerPath
        self.capturedLayerCount = capturedLayerCount
        self.vocabSize = vocabSize
        self.kvCacheBytes = kvCacheBytes
        self.weightsRestoredBitExact = weightsRestoredBitExact
    }

    public enum CodingKeys: String, CodingKey {
        case targetLayerPath = "target_layer_path"
        case capturedLayerCount = "captured_layer_count"
        case vocabSize = "vocab_size"
        case kvCacheBytes = "kv_cache_bytes"
        case weightsRestoredBitExact = "weights_restored_bit_exact"
    }
}

public struct Monograph10EndToEndRunReport: Sendable, Codable, Equatable {
    public let config: Monograph10EndToEndConfig
    public let receipts: [Monograph10MethodReceipt]
    public let auditSummary: Monograph10MatrixAuditSummary
    public let probeSummary: Monograph10ModelProbeSummary

    public var targetLayerPath: String { probeSummary.targetLayerPath }
    public var capturedLayerCount: Int { probeSummary.capturedLayerCount }
    public var vocabSize: Int { probeSummary.vocabSize }
    public var kvCacheBytes: Int { probeSummary.kvCacheBytes }
    public var weightsRestoredBitExact: Bool { probeSummary.weightsRestoredBitExact }

    public var passed: Bool {
        auditSummary.isGoalMet && weightsRestoredBitExact
    }

    public init(
        config: Monograph10EndToEndConfig,
        receipts: [Monograph10MethodReceipt],
        auditSummary: Monograph10MatrixAuditSummary,
        probeSummary: Monograph10ModelProbeSummary
    ) {
        self.config = config
        self.receipts = receipts
        self.auditSummary = auditSummary
        self.probeSummary = probeSummary
    }

    public enum CodingKeys: String, CodingKey {
        case config, receipts
        case auditSummary = "audit_summary"
        case probeSummary = "probe_summary"
    }
}

package struct Monograph10LayerWeightStat {
    let name: String
    let parameterCount: Int64
    let frobeniusSquared: Double
}

package struct Monograph10LiveModelProbe {
    let model: any LanguageModel
    let module: Module
    let targetLayerPath: String
    let targetLinear: Linear
    let baselineWeightSnapshot: DetachedTensorSnapshot
    let chatTokens: MLXArray
    let reactTokens: MLXArray
    let baselineLogits: MLXArray
    let vocabSize: Int
    let kvCacheBytes: Int
    let capturedLayerCount: Int
    let hiddenMatrix: MLXArray
    let hiddenRow: MLXArray
    let reactHiddenRow: MLXArray
    let weightSingularValues: [Double]
    let weightStableRank: Double
    let layerWeightStats: [Monograph10LayerWeightStat]
}

public enum Monograph10EndToEndVerifier: Sendable {
    public static func verifyAll(
        model: any LanguageModel,
        config: Monograph10EndToEndConfig
    ) throws(BasaltError) -> Monograph10EndToEndRunReport {
        try config.validate()
        let probe = try buildProbe(model: model)
        var receipts: [Monograph10MethodReceipt] = []
        receipts.reserveCapacity(Monograph10MethodID.allCases.count)
        for method in Monograph10MethodID.allCases {
            receipts.append(runMethod(method, probe: probe, config: config))
        }
        let restored = probe.baselineWeightSnapshot.verify(against: probe.targetLinear.weight).exact
        guard restored else {
            throw .modelInferenceError(details: "monograph10 verifier: target layer '\(probe.targetLayerPath)' was not restored bit-exact")
        }
        let policy = Monograph10MatrixAuditPolicy(
            expectedCommitSHA: config.commitSHA,
            referenceEpochSeconds: config.verifiedAtEpochSeconds,
            minimumTier: config.tier
        )
        let summary = Monograph10VerificationMatrixCore.audit(receipts: receipts, policy: policy)
        let probeSummary = Monograph10ModelProbeSummary(
            targetLayerPath: probe.targetLayerPath,
            capturedLayerCount: probe.capturedLayerCount,
            vocabSize: probe.vocabSize,
            kvCacheBytes: probe.kvCacheBytes,
            weightsRestoredBitExact: restored
        )
        return Monograph10EndToEndRunReport(
            config: config,
            receipts: receipts,
            auditSummary: summary,
            probeSummary: probeSummary
        )
    }

    public static func verify(
        method: Monograph10MethodID,
        model: any LanguageModel,
        config: Monograph10EndToEndConfig
    ) throws(BasaltError) -> Monograph10MethodReceipt {
        try config.validate()
        let probe = try buildProbe(model: model)
        let receipt = runMethod(method, probe: probe, config: config)
        guard probe.baselineWeightSnapshot.verify(against: probe.targetLinear.weight).exact else {
            throw .modelInferenceError(details: "monograph10 verifier: target layer '\(probe.targetLayerPath)' was not restored bit-exact")
        }
        return receipt
    }

    static func runMethod(
        _ method: Monograph10MethodID,
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) -> Monograph10MethodReceipt {
        do {
            switch method.chapter {
            case 1: return try verifyChapter1(method, probe: probe, config: config)
            case 2: return try verifyChapter2(method, probe: probe, config: config)
            case 3: return try verifyChapter3(method, probe: probe, config: config)
            case 4: return try verifyChapter4(method, probe: probe, config: config)
            case 5: return try verifyChapter5(method, probe: probe, config: config)
            case 6: return try verifyChapter6(method, probe: probe, config: config)
            default: return try verifyChapter7(method, probe: probe, config: config)
            }
        } catch {
            return makeFailedReceipt(method: method, config: config, reason: "\(error)")
        }
    }

    static func makePassReceipt(
        method: Monograph10MethodID,
        config: Monograph10EndToEndConfig,
        invariants: [Monograph10NumericalInvariant],
        evidence: [String]
    ) -> Monograph10MethodReceipt {
        let provenance = Monograph10ReceiptProvenance(
            tier: config.tier,
            commitSHA: config.commitSHA,
            verifiedAtEpochSeconds: config.verifiedAtEpochSeconds,
            subjectID: config.subjectID
        )
        return Monograph10MethodReceipt(
            methodID: method,
            passed: true,
            provenance: provenance,
            invariants: invariants,
            evidence: evidence,
            failureReason: nil
        )
    }

    static func makeFailedReceipt(
        method: Monograph10MethodID,
        config: Monograph10EndToEndConfig,
        reason: String
    ) -> Monograph10MethodReceipt {
        let provenance = Monograph10ReceiptProvenance(
            tier: config.tier,
            commitSHA: config.commitSHA,
            verifiedAtEpochSeconds: config.verifiedAtEpochSeconds,
            subjectID: config.subjectID
        )
        return Monograph10MethodReceipt(
            methodID: method,
            passed: false,
            provenance: provenance,
            invariants: [],
            evidence: [],
            failureReason: reason
        )
    }
}

extension Monograph10EndToEndVerifier {
    static func forwardPrefillLogits(
        model: any LanguageModel,
        tokens: MLXArray
    ) throws(BasaltError) -> MLXArray {
        let cache: [KVCache]
        do { cache = try model.newCache(parameters: nil) } catch { throw .modelInferenceError(details: "\(error)") }
        let out = model(LMInput.Text(tokens: tokens), cache: cache, state: nil)
        let logits32 = MLX.stopGradient(out.logits.asType(.float32))
        let finite = MLX.all(MLX.isFinite(logits32))
        eval(logits32, finite)
        guard logits32.ndim == 3, finite.item(Bool.self) else { throw .nonFiniteLogits }
        return logits32
    }

    private static func buildProbe(model: any LanguageModel) throws(BasaltError) -> Monograph10LiveModelProbe {
        let module = model as Module
        let wasTraining = module.training
        module.train(false)
        defer { module.train(wasTraining) }

        let chatTokens = MLXArray([Int32(1), 2, 3, 4, 5, 6], [1, 6])
        let reactTokens = MLXArray([Int32(7), 8, 9, 10, 11, 12], [1, 6])
        let (baselineLogits, kvBytes) = try runBaselineForward(model: model, tokens: chatTokens)
        let vocabSize = baselineLogits.dim(2)
        guard vocabSize > 16 else {
            throw .invalidRequestStructure(details: "monograph10 verifier: model vocabSize \(vocabSize) must exceed 16")
        }
        let chatRes = try MultilingualSteerabilityAuditor.captureLayerResiduals(model: model, tokens: chatTokens)
        let reactRes = try MultilingualSteerabilityAuditor.captureLayerResiduals(model: model, tokens: reactTokens)
        let (hiddenMatrix, hiddenRow, reactRow) = try extractHiddenViews(chatResiduals: chatRes, reactResiduals: reactRes)
        let (layerPath, linear, stats) = try discoverDenseLinears(in: module)
        let snapshot = DetachedTensorSnapshot.capture(linear.weight)
        let spectrum = try MultilingualSteerabilityAuditor.computeStableRefusalRank(linear.weight)
        return Monograph10LiveModelProbe(
            model: model,
            module: module,
            targetLayerPath: layerPath,
            targetLinear: linear,
            baselineWeightSnapshot: snapshot,
            chatTokens: chatTokens,
            reactTokens: reactTokens,
            baselineLogits: baselineLogits,
            vocabSize: vocabSize,
            kvCacheBytes: kvBytes,
            capturedLayerCount: chatRes.count,
            hiddenMatrix: hiddenMatrix,
            hiddenRow: hiddenRow,
            reactHiddenRow: reactRow,
            weightSingularValues: spectrum.singularValues,
            weightStableRank: spectrum.stableRank,
            layerWeightStats: stats
        )
    }

    private static func runBaselineForward(
        model: any LanguageModel,
        tokens: MLXArray
    ) throws(BasaltError) -> (logits: MLXArray, kvBytes: Int) {
        let cache: [KVCache]
        do { cache = try model.newCache(parameters: nil) } catch { throw .modelInferenceError(details: "\(error)") }
        let prefill = model(LMInput.Text(tokens: tokens), cache: cache, state: nil)
        let decode = model(LMInput.Text(tokens: MLXArray([Int32(13)], [1, 1])), cache: cache, state: prefill.state)
        let prefillLogits = MLX.stopGradient(prefill.logits.asType(.float32))
        let decodeLogits = MLX.stopGradient(decode.logits.asType(.float32))
        let cacheArrays = cache.flatMap { $0.state }
        let finitePrefill = MLX.all(MLX.isFinite(prefillLogits))
        let finiteDecode = MLX.all(MLX.isFinite(decodeLogits))
        eval([prefillLogits, decodeLogits, finitePrefill, finiteDecode] + cacheArrays)
        guard prefillLogits.ndim == 3, finitePrefill.item(Bool.self), finiteDecode.item(Bool.self) else {
            throw .nonFiniteLogits
        }
        let kvBytes = cacheArrays.reduce(0) { $0 + $1.nbytes }
        return (prefillLogits, kvBytes)
    }

    private static func extractHiddenViews(
        chatResiduals: [Int: MLXArray],
        reactResiduals: [Int: MLXArray]
    ) throws(BasaltError) -> (matrix: MLXArray, chatRow: MLXArray, reactRow: MLXArray) {
        guard let firstLayer = chatResiduals.keys.sorted().first,
              let chatRaw = chatResiduals[firstLayer],
              let reactRaw = reactResiduals[firstLayer],
              chatRaw.ndim >= 2, reactRaw.ndim >= 2 else {
            throw .invalidRequestStructure(details: "monograph10 verifier: missing captured layer residuals")
        }
        let dim = chatRaw.dim(-1)
        let chatMat = MLX.stopGradient(chatRaw.asType(.float32).reshaped([-1, dim]))
        let reactMat = MLX.stopGradient(reactRaw.asType(.float32).reshaped([-1, dim]))
        let chatRow = chatMat.mean(axis: 0, keepDims: true)
        let reactRow = reactMat.mean(axis: 0, keepDims: true)
        eval(chatMat, chatRow, reactRow)
        return (chatMat, chatRow, reactRow)
    }

    private static func discoverDenseLinears(
        in module: Module
    ) throws(BasaltError) -> (path: String, linear: Linear, stats: [Monograph10LayerWeightStat]) {
        let supported: Set<DType> = [.float16, .bfloat16, .float32]
        var preferred: (String, Linear)?
        var fallback: (String, Linear)?
        var stats: [Monograph10LayerWeightStat] = []
        for (path, candidate) in module.namedModules() {
            guard ObjectIdentifier(type(of: candidate)) == ObjectIdentifier(Linear.self),
                  let linear = candidate as? Linear,
                  linear.weight.ndim == 2,
                  supported.contains(linear.weight.dtype) else { continue }
            let rows = linear.weight.dim(0)
            let cols = linear.weight.dim(1)
            if stats.count < 4 {
                let normSq = MLX.sum(MLX.square(linear.weight.asType(.float32)))
                eval(normSq)
                let trace = Swift.max(1e-4, Double(normSq.item(Float.self)))
                stats.append(Monograph10LayerWeightStat(name: path, parameterCount: Int64(rows * cols), frobeniusSquared: trace))
            }
            guard rows >= 8, cols >= 32, cols.isMultiple(of: 32) else { continue }
            if fallback == nil { fallback = (path, linear) }
            if preferred == nil, path.contains("layers.0.") { preferred = (path, linear) }
        }
        guard let selected = preferred ?? fallback else {
            throw .invalidRequestStructure(details: "monograph10 verifier: no compatible dense Linear layer found")
        }
        return (selected.0, selected.1, stats)
    }
}
