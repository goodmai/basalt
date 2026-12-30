import BasaltCore
import Darwin
import Foundation
import MLX

public struct CaleDonorLayerWeights {
    public let gateProj, upProj, downProj: MLXArray
    public let activations, recoveryWeights: MLXArray?
    public init(gateProj: MLXArray, upProj: MLXArray, downProj: MLXArray, activations: MLXArray? = nil, recoveryWeights: MLXArray? = nil) {
        (self.gateProj, self.upProj, self.downProj, self.activations, self.recoveryWeights) = (gateProj, upProj, downProj, activations, recoveryWeights)
    }
}

public struct CaleDonorMoEWeights {
    public let layers: [CaleDonorLayerWeights]
    public let expertScores, recoveryScores: [[[Float]]]?
    public init(layers: [CaleDonorLayerWeights], expertScores: [[[Float]]]? = nil, recoveryScores: [[[Float]]]? = nil) {
        (self.layers, self.expertScores, self.recoveryScores) = (layers, expertScores, recoveryScores)
    }
}

public struct CaleCarveSpec: Sendable, Codable, Equatable {
    public var alias, sourceCheckpoint: String
    public var carveTraces, evalPrompts: [String]
    public var ngramSize: Int
    public var geometry: CaleCartridgeGeometry
    public var donorWeightsPath, activationsPath, recoveryWeightsPath, gramVaultPath: String?
    public var expertScores, recoveryScores: [[[Float]]]?
    public var floorPerExpert: Int?
    public var accordionFlat: Bool?
    public var bucketWidths: [Int]?
    public var recoveryAlpha: Double?
    enum CodingKeys: String, CodingKey {
        case alias, geometry, sourceCheckpoint = "source_ckpt", carveTraces = "carve_traces", evalPrompts = "eval_prompts"
        case ngramSize = "ngram_size", donorWeightsPath = "donor_weights_path", activationsPath = "activations_path"
        case recoveryWeightsPath = "recovery_weights_path", gramVaultPath = "gram_vault_path", expertScores = "expert_scores", recoveryScores = "recovery_scores"
        case floorPerExpert = "floor_per_expert", accordionFlat = "accordion_flat", bucketWidths = "bucket_widths", recoveryAlpha = "recovery_alpha"
    }
    public init(
        alias: String, sourceCheckpoint: String? = nil, carveTraces: [String], evalPrompts: [String],
        ngramSize: Int = CaleZeroOverlapAuditCore.defaultNgramSize, geometry: CaleCartridgeGeometry = .qwen435B
    ) {
        (self.alias, self.sourceCheckpoint, self.carveTraces, self.evalPrompts, self.ngramSize, self.geometry) =
            (alias, sourceCheckpoint ?? alias, carveTraces, evalPrompts, ngramSize, geometry)
    }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        alias = try c.decode(String.self, forKey: .alias)
        sourceCheckpoint = try c.decodeIfPresent(String.self, forKey: .sourceCheckpoint) ?? alias
        (carveTraces, evalPrompts) = (try c.decode([String].self, forKey: .carveTraces), try c.decode([String].self, forKey: .evalPrompts))
        ngramSize = try c.decodeIfPresent(Int.self, forKey: .ngramSize) ?? CaleZeroOverlapAuditCore.defaultNgramSize
        geometry = try c.decodeIfPresent(CaleCartridgeGeometry.self, forKey: .geometry) ?? .qwen435B
        donorWeightsPath = try c.decodeIfPresent(String.self, forKey: .donorWeightsPath)
        activationsPath = try c.decodeIfPresent(String.self, forKey: .activationsPath)
        recoveryWeightsPath = try c.decodeIfPresent(String.self, forKey: .recoveryWeightsPath)
        gramVaultPath = try c.decodeIfPresent(String.self, forKey: .gramVaultPath)
        expertScores = try c.decodeIfPresent([[[Float]]].self, forKey: .expertScores)
        recoveryScores = try c.decodeIfPresent([[[Float]]].self, forKey: .recoveryScores)
        floorPerExpert = try c.decodeIfPresent(Int.self, forKey: .floorPerExpert)
        accordionFlat = try c.decodeIfPresent(Bool.self, forKey: .accordionFlat)
        bucketWidths = try c.decodeIfPresent([Int].self, forKey: .bucketWidths)
        recoveryAlpha = try c.decodeIfPresent(Double.self, forKey: .recoveryAlpha)
    }
}

public struct CaleCarveWrittenArtifacts: Sendable, Codable, Equatable {
    public let outputDirectory, safetensorsPath, manifestPath: String
    public let packedTensorCount: Int
    public let safetensorsBytes: Int64
    enum CodingKeys: String, CodingKey {
        case outputDirectory = "output_directory", safetensorsPath = "safetensors_path", manifestPath = "manifest_path"
        case packedTensorCount = "packed_tensor_count", safetensorsBytes = "safetensors_bytes"
    }
    public init(outputDirectory: String, safetensorsPath: String, manifestPath: String, packedTensorCount: Int, safetensorsBytes: Int64) {
        (self.outputDirectory, self.safetensorsPath, self.manifestPath, self.packedTensorCount, self.safetensorsBytes) =
            (outputDirectory, safetensorsPath, manifestPath, packedTensorCount, safetensorsBytes)
    }
}

public struct CaleCarveExecutionReport: Sendable, Codable, Equatable {
    public let alias: String; public let mode: CaleCarveMode; public let auditOnly: Bool
    public let auditReport: CaleOverlapAuditReport; public let plan: CaleCarvePlan?; public let artifacts: CaleCarveWrittenArtifacts?
    public var gramVaultVerified: Bool = false; public var reloadVerification: CaleCarveReloadVerification?
    enum CodingKeys: String, CodingKey {
        case alias, mode, plan, artifacts, auditOnly = "audit_only", auditReport = "audit_report"
        case gramVaultVerified = "gram_vault_verified", reloadVerification = "reload_verification"
    }
    public init(
        alias: String, mode: CaleCarveMode, auditOnly: Bool, auditReport: CaleOverlapAuditReport,
        plan: CaleCarvePlan? = nil, artifacts: CaleCarveWrittenArtifacts? = nil
    ) {
        (self.alias, self.mode, self.auditOnly, self.auditReport, self.plan, self.artifacts) = (alias, mode, auditOnly, auditReport, plan, artifacts)
    }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        (alias, mode, auditOnly, auditReport) = (try c.decode(String.self, forKey: .alias), try c.decode(CaleCarveMode.self, forKey: .mode), try c.decode(Bool.self, forKey: .auditOnly), try c.decode(CaleOverlapAuditReport.self, forKey: .auditReport))
        (plan, artifacts) = (try c.decodeIfPresent(CaleCarvePlan.self, forKey: .plan), try c.decodeIfPresent(CaleCarveWrittenArtifacts.self, forKey: .artifacts))
        gramVaultVerified = try c.decodeIfPresent(Bool.self, forKey: .gramVaultVerified) ?? false
        reloadVerification = try c.decodeIfPresent(CaleCarveReloadVerification.self, forKey: .reloadVerification)
    }
    public var outputDirectory: String? { artifacts?.outputDirectory }; public var safetensorsPath: String? { artifacts?.safetensorsPath }
    public var manifestPath: String? { artifacts?.manifestPath }; public var packedTensorCount: Int { artifacts?.packedTensorCount ?? 0 }
    public var safetensorsBytes: Int64 { artifacts?.safetensorsBytes ?? 0 }
}

public enum CaleCircuitCarverMLX: Sendable {
    public static let shardFilename = "packed_moe-00001-of-00001.safetensors"
    public static let manifestFilename = "cartridge_meta.json"
    public static let maxSpecBytes = 16 * 1024 * 1024
    public static let maxInputSafetensorsBytes = 512 * 1024 * 1024
    private static let allowedFloatDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    public static func collectPullbackGrams(
        activations: [MLXArray], downProjections: [MLXArray], recoveryWeights: [MLXArray]? = nil
    ) throws(BasaltError) -> [[[Float]]] {
        guard !activations.isEmpty, activations.count <= CaleCheckpointManifestCore.maxLayerCount,
              activations.count == downProjections.count, recoveryWeights == nil || recoveryWeights?.count == activations.count else {
            throw .invalidRequestStructure(details: "cale: invalid pullback Gram layer counts")
        }
        var result: [[[Float]]] = []
        var expectedShape: (experts: Int, neurons: Int)?
        for l in 0 ..< activations.count {
            result.append(try computeLayerPullbackScores(l, activations[l], downProjections[l], recoveryWeights?[l], &expectedShape))
        }
        return result
    }
    public static func auditOverlap(spec: CaleCarveSpec) throws(BasaltError) -> CaleOverlapAuditReport {
        let report = CaleZeroOverlapAuditCore.audit(carveTraces: spec.carveTraces, evalPrompts: spec.evalPrompts, ngramSize: spec.ngramSize)
        guard report.isClean else {
            throw .invalidRequestStructure(details: "cale: zero-overlap audit failed: \(report.failureReason ?? "detected \(report.collisionCount) collision(s)")")
        }
        return report
    }
    public static func carve(
        spec: CaleCarveSpec, donorWeights: CaleDonorMoEWeights? = nil, config: CaleCarveConfig = CaleCarveConfig(),
        auditOnly: Bool = false, outputDirectory: URL? = nil, allowedRoots: [URL] = []
    ) throws(BasaltError) -> CaleCarveExecutionReport {
        try validateSpecAndConfig(spec: spec, config: config)
        let auditReport = try auditOverlap(spec: spec)
        if auditOnly { return CaleCarveExecutionReport(alias: spec.alias, mode: config.mode, auditOnly: true, auditReport: auditReport) }
        guard let donorWeights, let outputDirectory else { throw .invalidRequestStructure(details: "cale: donorWeights and outputDirectory are required") }
        let targetDir = try validateOutputDirectory(outputDirectory, allowedRoots: allowedRoots)
        let donorShape = try validateDonorWeights(donorWeights, geometry: spec.geometry)
        let (scores, recoveryScores) = try resolveCarveScores(spec: spec, donorWeights: donorWeights, donorShape: donorShape)
        let plan: CaleCarvePlan
        do throws(CaleCarveError) {
            plan = try CaleSubNeuronCarverCore.carve(expertScores: scores, recoveryScores: recoveryScores, config: config, geometry: spec.geometry, alias: spec.alias)
        } catch { throw .invalidRequestStructure(details: "cale: sub-neuron carve failed: \(error.localizedDescription)") }
        let packed = try packCarvedTensors(plan: plan, donorWeights: donorWeights, geometry: spec.geometry, donorShape: donorShape)
        let payload = try encodeCarveArtifacts(spec: spec, auditReport: auditReport, plan: plan, packed: packed, donorShape: donorShape)
        let artifacts = try publishArtifacts(targetDir: targetDir, payload: payload, packedTensorCount: packed.count)
        return CaleCarveExecutionReport(alias: spec.alias, mode: config.mode, auditOnly: false, auditReport: auditReport, plan: plan, artifacts: artifacts)
    }
    public static func loadSpec(from specPath: String, allowedRoots: [URL]) throws(BasaltError) -> CaleCarveSpec {
        let data = try VerifyPathPolicy.readRegularFile(specPath, allowedRoots: allowedRoots, maxBytes: maxSpecBytes)
        do { return try JSONDecoder().decode(CaleCarveSpec.self, from: data) }
        catch { throw .invalidRequestStructure(details: "cale: invalid carve spec JSON: \(error.localizedDescription)") }
    }
    public static func loadDonorWeights(from spec: CaleCarveSpec, specPath: String, allowedRoots: [URL]) throws(BasaltError) -> CaleDonorMoEWeights {
        guard let rawWeightsPath = spec.donorWeightsPath else { throw .invalidRequestStructure(details: "cale: spec missing donor_weights_path") }
        let baseDir = URL(fileURLWithPath: specPath).deletingLastPathComponent()
        let weights = try loadOptionalSafetensors(rawWeightsPath, baseDir: baseDir, allowedRoots: allowedRoots)
        let acts = try loadOptionalSafetensors(spec.activationsPath, baseDir: baseDir, allowedRoots: allowedRoots)
        let recs = try loadOptionalSafetensors(spec.recoveryWeightsPath, baseDir: baseDir, allowedRoots: allowedRoots)
        return CaleDonorMoEWeights(layers: try assembleDonorLayers(weights: weights, activations: acts, recovery: recs), expertScores: spec.expertScores, recoveryScores: spec.recoveryScores)
    }
}

private extension CaleCircuitCarverMLX {
    struct DonorGeometry: Sendable { let layers, experts, neurons, hiddenDim: Int }
    struct EncodedArtifacts: Sendable { let safetensorsData, manifestData: Data }
    struct ContainedOutputTarget: Sendable { let rootCanonical: String; let relativeComponents: [String]; let finalCanonicalPath: String }

    static func validateSpecAndConfig(spec: CaleCarveSpec, config: CaleCarveConfig) throws(BasaltError) {
        try CaleCartridgeCatalog.validateAlias(spec.alias)
        do throws(CaleCarveError) { try config.validate(); try spec.geometry.validate() }
        catch { throw .invalidRequestStructure(details: "cale: \(error.localizedDescription)") }
        guard BucketedRaggedPlan.supportedBits.contains(spec.geometry.quantBits),
              BucketedRaggedPlan.supportedGroupSizes.contains(spec.geometry.groupSize) else {
            throw .invalidRequestStructure(details: "cale: unsupported quantization bits=\(spec.geometry.quantBits) groupSize=\(spec.geometry.groupSize)")
        }
    }

    static func computeLayerPullbackScores(
        _ layerIndex: Int, _ activation: MLXArray, _ downProjection: MLXArray,
        _ recoveryWeight: MLXArray?, _ expectedShape: inout (experts: Int, neurons: Int)?
    ) throws(BasaltError) -> [[Float]] {
        let dims = try validatePullbackLayerTensors(layerIndex, activation, downProjection, &expectedShape)
        let (actF32, downF32) = (activation.asType(.float32), downProjection.asType(.float32))
        let inputsFinite = MLX.isFinite(actF32).all() .&& MLX.isFinite(downF32).all()
        MLX.eval(inputsFinite)
        guard inputsFinite.item(Bool.self) else { throw .invalidRequestStructure(details: "cale: non-finite input at layer \(layerIndex)") }
        let actEnergy: MLXArray
        if let recoveryWeight {
            let wF32 = try validateRecoveryWeight(recoveryWeight, layerIndex: layerIndex, experts: dims.experts, samples: dims.samples)
            actEnergy = (actF32 * actF32 * wF32).sum(axis: 1)
        } else { actEnergy = (actF32 * actF32).sum(axis: 1) }
        let downEnergy = (downF32 * downF32).sum(axis: 1)
        let scores = actEnergy * downEnergy
        let scoresFinite = MLX.isFinite(actEnergy).all() .&& MLX.isFinite(downEnergy).all() .&& MLX.isFinite(scores).all()
        MLX.eval(scores, scoresFinite)
        guard scoresFinite.item(Bool.self) else { throw .invalidRequestStructure(details: "cale: non-finite pullback Gram score at layer \(layerIndex)") }
        let flat = scores.asArray(Float.self)
        return (0 ..< dims.experts).map { e in (0 ..< dims.neurons).map { c in let v = flat[e * dims.neurons + c]; return v == 0.0 ? 0.0 : v } }
    }

    static func validatePullbackLayerTensors(
        _ layerIndex: Int, _ activation: MLXArray, _ downProjection: MLXArray, _ expectedShape: inout (experts: Int, neurons: Int)?
    ) throws(BasaltError) -> (experts: Int, samples: Int, neurons: Int) {
        guard allowedFloatDTypes.contains(activation.dtype), allowedFloatDTypes.contains(downProjection.dtype),
              activation.ndim == 3, downProjection.ndim == 3 else {
            throw .invalidRequestStructure(details: "cale: pullback Gram requires 3D FP16/BF16/FP32 tensors at layer \(layerIndex)")
        }
        let (experts, samples, neurons, hiddenDim) = (activation.dim(0), activation.dim(1), activation.dim(2), downProjection.dim(1))
        guard experts > 0, samples > 0, neurons > 0, hiddenDim > 0,
              experts <= CaleCheckpointManifestCore.maxExpertsPerLayer, neurons <= CaleCheckpointManifestCore.maxBucketWidth,
              hiddenDim <= CaleCheckpointManifestCore.maxPLERowWidth, downProjection.dim(0) == experts, downProjection.dim(2) == neurons else {
            throw .invalidRequestStructure(details: "cale: invalid pullback tensor geometry at layer \(layerIndex)")
        }
        if let expected = expectedShape {
            guard expected.experts == experts, expected.neurons == neurons else {
                throw .invalidRequestStructure(details: "cale: ragged layer shape at layer \(layerIndex)")
            }
        } else { expectedShape = (experts, neurons) }
        return (experts, samples, neurons)
    }

    static func validateRecoveryWeight(_ weight: MLXArray, layerIndex: Int, experts: Int, samples: Int) throws(BasaltError) -> MLXArray {
        guard allowedFloatDTypes.contains(weight.dtype) else { throw .invalidRequestStructure(details: "cale: invalid recoveryWeights dtype") }
        let reshaped: MLXArray
        if weight.shape == [samples] { reshaped = weight.asType(.float32).reshaped(1, samples, 1) }
        else if weight.shape == [experts, samples] || weight.shape == [experts, samples, 1] { reshaped = weight.asType(.float32).reshaped(experts, samples, 1) }
        else { throw .invalidRequestStructure(details: "cale: invalid recoveryWeights shape at layer \(layerIndex)") }
        let valid = (MLX.isFinite(reshaped) .&& (reshaped .>= Float(0))).all()
        MLX.eval(valid)
        guard valid.item(Bool.self) else { throw .invalidRequestStructure(details: "cale: non-finite or negative recoveryWeights") }
        return reshaped
    }
}

private extension CaleCircuitCarverMLX {
    static func validateDonorWeights(_ donorWeights: CaleDonorMoEWeights, geometry: CaleCartridgeGeometry) throws(BasaltError) -> DonorGeometry {
        guard !donorWeights.layers.isEmpty, donorWeights.layers.count <= CaleCheckpointManifestCore.maxLayerCount,
              geometry.hiddenDim.isMultiple(of: geometry.groupSize), donorWeights.layers[0].gateProj.ndim == 3 else {
            throw .invalidRequestStructure(details: "cale: invalid donor layer count or hiddenDim geometry")
        }
        let first = donorWeights.layers[0].gateProj
        let shape = DonorGeometry(layers: donorWeights.layers.count, experts: first.dim(0), neurons: first.dim(1), hiddenDim: first.dim(2))
        guard shape.experts > 0, shape.neurons > 0, shape.hiddenDim == geometry.hiddenDim,
              shape.experts <= CaleCheckpointManifestCore.maxExpertsPerLayer, shape.neurons <= CaleCheckpointManifestCore.maxBucketWidth else {
            throw .invalidRequestStructure(details: "cale: donor dimensions mismatch geometry hiddenDim=\(geometry.hiddenDim)")
        }
        for (l, layer) in donorWeights.layers.enumerated() {
            guard allowedFloatDTypes.contains(layer.gateProj.dtype), allowedFloatDTypes.contains(layer.upProj.dtype),
                  allowedFloatDTypes.contains(layer.downProj.dtype),
                  layer.gateProj.shape == [shape.experts, shape.neurons, shape.hiddenDim],
                  layer.upProj.shape == [shape.experts, shape.neurons, shape.hiddenDim],
                  layer.downProj.shape == [shape.experts, shape.hiddenDim, shape.neurons] else {
                throw .invalidRequestStructure(details: "cale: donor weight shape or dtype invalid at layer \(l)")
            }
            let finite = MLX.isFinite(layer.gateProj.asType(.float32)).all()
                .&& MLX.isFinite(layer.upProj.asType(.float32)).all()
                .&& MLX.isFinite(layer.downProj.asType(.float32)).all()
            MLX.eval(finite)
            guard finite.item(Bool.self) else { throw .invalidRequestStructure(details: "cale: non-finite donor weight at layer \(l)") }
        }
        return shape
    }

    static func resolveCarveScores(
        spec: CaleCarveSpec, donorWeights: CaleDonorMoEWeights, donorShape: DonorGeometry
    ) throws(BasaltError) -> (scores: [[[Double]]], recovery: [[[Double]]]?) {
        let actCount = donorWeights.layers.count(where: { $0.activations != nil })
        let floatScores: [[[Float]]]
        if actCount == donorShape.layers {
            let recCount = donorWeights.layers.count(where: { $0.recoveryWeights != nil })
            guard recCount == 0 || recCount == donorShape.layers else {
                throw .invalidRequestStructure(details: "cale: recoveryWeights must be provided on all layers or none")
            }
            let recWeights: [MLXArray]? = recCount == donorShape.layers ? donorWeights.layers.compactMap(\.recoveryWeights) : nil
            floatScores = try collectPullbackGrams(
                activations: donorWeights.layers.compactMap(\.activations),
                downProjections: donorWeights.layers.map(\.downProj), recoveryWeights: recWeights
            )
        } else if actCount > 0 {
            throw .invalidRequestStructure(details: "cale: activations must be provided on all layers or none")
        } else if let provided = donorWeights.expertScores ?? spec.expertScores {
            floatScores = provided
        } else {
            throw .invalidRequestStructure(details: "cale: carving requires activations or expert_scores")
        }
        let mainDouble = try convertValidatedScores(floatScores, shape: donorShape, label: "expert_scores")
        var recDouble: [[[Double]]]?
        if let recFloat = donorWeights.recoveryScores ?? spec.recoveryScores {
            recDouble = try convertValidatedScores(recFloat, shape: donorShape, label: "recovery_scores")
        }
        return (mainDouble, recDouble)
    }

    static func convertValidatedScores(_ scores: [[[Float]]], shape: DonorGeometry, label: String) throws(BasaltError) -> [[[Double]]] {
        guard scores.count == shape.layers else { throw .invalidRequestStructure(details: "cale: \(label) layer count mismatch") }
        var out: [[[Double]]] = []
        for l in 0 ..< shape.layers {
            guard scores[l].count == shape.experts else { throw .invalidRequestStructure(details: "cale: \(label) expert count mismatch") }
            var layerOut: [[Double]] = []
            for e in 0 ..< shape.experts {
                guard scores[l][e].count == shape.neurons else { throw .invalidRequestStructure(details: "cale: \(label) neuron count mismatch") }
                var row: [Double] = []
                for c in 0 ..< shape.neurons {
                    let v = Double(scores[l][e][c])
                    guard v.isFinite, v >= 0.0 else { throw .invalidRequestStructure(details: "cale: non-finite or negative \(label)") }
                    row.append(v == 0.0 ? 0.0 : v)
                }
                layerOut.append(row)
            }
            out.append(layerOut)
        }
        return out
    }
}

private extension CaleCircuitCarverMLX {
    struct PackedLayerMetaDocument: Encodable {
        let nBuckets, numExperts: Int
        let guFmt, dnFmt: CaleCarveQuantFormat
        let stats: CaleCarveLayerStats
        let remap, activeMaskShapes: [[Int]]
        enum CodingKeys: String, CodingKey {
            case nBuckets = "n_buckets", numExperts = "num_experts", guFmt = "gu_fmt", dnFmt = "dn_fmt", stats, remap, activeMaskShapes = "active_mask_shapes"
        }
    }

    struct PackedCartridgeMetaDocument: Encodable {
        let format, alias, sourceCkpt, kind, auditDigestSHA256: String
        let numHiddenLayers, numExperts, hiddenSize: Int
        let moeShards: [String]
        let diskGB: Double
        let spec: CaleCarveCartridgeSpec
        let budget: CaleCarveCartridgeBudget
        let layers: [String: PackedLayerMetaDocument]
        enum CodingKeys: String, CodingKey {
            case format, alias, kind, spec, budget, layers, sourceCkpt = "source_ckpt", numHiddenLayers = "num_hidden_layers"
            case numExperts = "num_experts", hiddenSize = "hidden_size", moeShards = "moe_shards", diskGB = "disk_gb", auditDigestSHA256 = "audit_digest_sha256"
        }
    }

    static func layerKey(_ index: Int) -> String { index < 10 ? "L0\(index)" : "L\(index)" }

    static func packCarvedTensors(
        plan: CaleCarvePlan, donorWeights: CaleDonorMoEWeights, geometry: CaleCartridgeGeometry, donorShape: DonorGeometry
    ) throws(BasaltError) -> [String: MLXArray] {
        var packed: [String: MLXArray] = [:]
        for layerPlan in plan.layers {
            let key = layerKey(layerPlan.layerIndex), donor = donorWeights.layers[layerPlan.layerIndex]
            packed["\(key).expert_bucket_index"] = MLXArray(layerPlan.expertBucketIndices.map(Int32.init))
            packed["\(key).remap"] = MLXArray(layerPlan.remap.map(Int32.init))
            for bucket in layerPlan.buckets { try packBucket(bucket, layerPlan, donor, geometry, donorShape, into: &packed) }
        }
        MLX.eval(Array(packed.values))
        return packed
    }

    static func packBucket(
        _ bucket: CaleCarveBucketAssignment, _ layerPlan: CaleCarveLayerPlan, _ donor: CaleDonorLayerWeights,
        _ geometry: CaleCartridgeGeometry, _ donorShape: DonorGeometry, into packed: inout [String: MLXArray]
    ) throws(BasaltError) {
        let prefix = "\(layerKey(layerPlan.layerIndex)).b\(bucket.bucketIndex)", width = bucket.paddedWidth, d = donorShape.hiddenDim
        var guExperts: [MLXArray] = [], dnExperts: [MLXArray] = []
        for expertIdx in bucket.liveExperts {
            let kept = (0 ..< donorShape.neurons).filter { layerPlan.activeMasks[expertIdx][$0] }
            let idxArr = MLXArray(kept.map(Int32.init)), pad = width - kept.count
            let g0 = donor.gateProj[expertIdx].take(idxArr, axis: 0).asType(.bfloat16)
            let u0 = donor.upProj[expertIdx].take(idxArr, axis: 0).asType(.bfloat16)
            let d0 = donor.downProj[expertIdx].take(idxArr, axis: 1).asType(.bfloat16)
            let g = pad > 0 ? MLX.concatenated([g0, MLXArray.zeros([pad, d], dtype: .bfloat16)], axis: 0) : g0
            let u = pad > 0 ? MLX.concatenated([u0, MLXArray.zeros([pad, d], dtype: .bfloat16)], axis: 0) : u0
            guExperts.append(MLX.concatenated([g, u], axis: 0))
            dnExperts.append(pad > 0 ? MLX.concatenated([d0, MLXArray.zeros([d, pad], dtype: .bfloat16)], axis: 1) : d0)
        }
        let guDense = MLX.stacked(guExperts, axis: 0), dnDense = MLX.stacked(dnExperts, axis: 0)
        let (guW, guS, guBOpt) = MLX.quantized(guDense, groupSize: geometry.groupSize, bits: geometry.quantBits, mode: .affine)
        let dnSource = width.isMultiple(of: geometry.groupSize) ? dnDense : dnDense.swappedAxes(-1, -2)
        let (dnW, dnS, dnBOpt) = MLX.quantized(dnSource, groupSize: geometry.groupSize, bits: geometry.quantBits, mode: .affine)
        guard let guB = guBOpt, let dnB = dnBOpt else { throw .inferenceError("cale: affine quantization omitted biases for \(prefix)") }
        (packed["\(prefix).gu.weight"], packed["\(prefix).gu.scales"], packed["\(prefix).gu.biases"]) = (guW, guS, guB)
        (packed["\(prefix).dn.weight"], packed["\(prefix).dn.scales"], packed["\(prefix).dn.biases"]) = (dnW, dnS, dnB)
        packed["\(prefix).remap"] = MLXArray(bucket.remap.map(Int32.init))
        packed["\(prefix).active"] = MLXArray(bucket.activeMask.flatMap { $0 }, [bucket.liveExperts.count, width])
    }

    static func encodeCarveArtifacts(
        spec: CaleCarveSpec, auditReport: CaleOverlapAuditReport, plan: CaleCarvePlan, packed: [String: MLXArray], donorShape: DonorGeometry
    ) throws(BasaltError) -> EncodedArtifacts {
        let meta = ["format": CaleCarveCartridgeMeta.schemaFormat, "alias": spec.alias, "mask_sha256": plan.maskSHA256, "audit_digest_sha256": auditReport.auditDigestSHA256]
        let safetensorsData: Data
        do { safetensorsData = try MLX.saveToData(arrays: packed, metadata: meta) }
        catch { throw .inferenceError("cale: failed to serialize packed safetensors: \(error.localizedDescription)") }
        var layerDocs: [String: PackedLayerMetaDocument] = [:]
        for layerPlan in plan.layers {
            let key = layerKey(layerPlan.layerIndex)
            guard let base = plan.cartridgeMeta.layers[key] else { throw .inferenceError("cale: missing layer metadata for \(key)") }
            layerDocs[key] = PackedLayerMetaDocument(
                nBuckets: base.nBuckets, numExperts: donorShape.experts, guFmt: base.guFmt, dnFmt: base.dnFmt,
                stats: base.stats, remap: layerPlan.buckets.map(\.remap),
                activeMaskShapes: layerPlan.buckets.map { [$0.liveExperts.count, $0.paddedWidth] }
            )
        }
        let doc = PackedCartridgeMetaDocument(
            format: CaleCarveCartridgeMeta.schemaFormat, alias: spec.alias, sourceCkpt: spec.sourceCheckpoint,
            kind: plan.cartridgeMeta.kind, auditDigestSHA256: auditReport.auditDigestSHA256,
            numHiddenLayers: donorShape.layers, numExperts: donorShape.experts, hiddenSize: donorShape.hiddenDim,
            moeShards: [shardFilename], diskGB: (Double(safetensorsData.count) / 1e9 * 1_000.0).rounded() / 1_000.0,
            spec: plan.cartridgeMeta.spec, budget: plan.cartridgeMeta.budget, layers: layerDocs
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        let manifestData: Data
        do { manifestData = try encoder.encode(doc) }
        catch { throw .inferenceError("cale: failed to encode cartridge_meta.json: \(error.localizedDescription)") }
        do throws(CaleManifestError) { _ = try CaleCheckpointManifestCore.parse(manifestData: manifestData) }
        catch { throw .modelConfigurationInvalid(path: manifestFilename, reason: error.localizedDescription) }
        return EncodedArtifacts(safetensorsData: safetensorsData, manifestData: manifestData)
    }
}

private extension CaleCircuitCarverMLX {
    static func canonicalPath(_ path: String) -> String {
        HubPathContainment.canonicalPath(path) ?? URL(fileURLWithPath: path).resolvingSymlinksInPath().standardizedFileURL.path
    }
    static func validateOutputDirectory(_ directory: URL, allowedRoots: [URL]) throws(BasaltError) -> ContainedOutputTarget {
        let raw = directory.path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty, !raw.contains("\\"), !raw.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }),
              !raw.split(separator: "/", omittingEmptySubsequences: false).contains(".."), !allowedRoots.isEmpty else {
            throw .invalidRequestStructure(details: "cale: invalid outputDirectory or empty allowedRoots")
        }
        let std = URL(fileURLWithPath: (raw as NSString).expandingTildeInPath).standardizedFileURL.path
        let canonicalRoots = allowedRoots.map { canonicalPath($0.standardizedFileURL.path) }
        guard let matched = matchAllowedRoot(standardized: std, allowedRoots: allowedRoots, canonicalRoots: canonicalRoots) else {
            throw .invalidRequestStructure(details: "cale: outputDirectory '\(raw)' is outside allowed roots")
        }
        try verifyExistingOutputComponents(rootCanonical: matched.rootCanonical, components: matched.relativeComponents)
        let finalPath = matched.relativeComponents.isEmpty ? matched.rootCanonical
            : (matched.rootCanonical == "/" ? "/" : matched.rootCanonical + "/") + matched.relativeComponents.joined(separator: "/")
        guard VerifyPathPolicy.isContained(finalPath, under: canonicalRoots) else {
            throw .invalidRequestStructure(details: "cale: outputDirectory escapes allowed roots")
        }
        return ContainedOutputTarget(rootCanonical: matched.rootCanonical, relativeComponents: matched.relativeComponents, finalCanonicalPath: finalPath)
    }
    static func matchAllowedRoot(standardized: String, allowedRoots: [URL], canonicalRoots: [String]) -> (rootCanonical: String, relativeComponents: [String])? {
        for (index, root) in allowedRoots.enumerated() {
            let rootCan = canonicalRoots[index]
            for candidate in [root.standardizedFileURL.path, rootCan] {
                if standardized == candidate { return (rootCan, []) }
                let prefix = candidate.hasSuffix("/") ? candidate : candidate + "/"
                if standardized.hasPrefix(prefix) {
                    let parts = standardized.dropFirst(prefix.count).split(separator: "/").map(String.init)
                    return parts.contains("..") ? nil : (rootCan, parts)
                }
            }
        }
        let canonicalSet = Set(canonicalRoots)
        let parts = standardized.split(separator: "/").map(String.init)
        for k in 0 ... parts.count {
            let resolved = canonicalPath(k == 0 ? "/" : "/" + parts.prefix(k).joined(separator: "/"))
            if canonicalSet.contains(resolved) { return (resolved, Array(parts.dropFirst(k))) }
        }
        return nil
    }
    static func verifyExistingOutputComponents(rootCanonical: String, components: [String]) throws(BasaltError) {
        var st = Darwin.stat()
        guard Darwin.lstat(rootCanonical, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else {
            throw .invalidRequestStructure(details: "cale: allowed root is not an accessible directory")
        }
        var cursor = rootCanonical
        for component in components {
            cursor = cursor == "/" ? "/\(component)" : "\(cursor)/\(component)"
            if Darwin.lstat(cursor, &st) == 0 {
                guard (st.st_mode & S_IFMT) == S_IFDIR else { throw .invalidRequestStructure(details: "cale: non-directory or symlink at '\(cursor)'") }
            } else if errno == ENOENT { return }
            else { throw .invalidRequestStructure(details: "cale: lstat failed at '\(cursor)': \(PosixIO.errnoMessage())") }
        }
    }
    static func publishArtifacts(targetDir: ContainedOutputTarget, payload: EncodedArtifacts, packedTensorCount: Int) throws(BasaltError) -> CaleCarveWrittenArtifacts {
        try withTaskCancellationShield { () throws(BasaltError) in
            let dirFD = try openOrCreateOutputDirectory(targetDir)
            try ensureLeafRegularOrMissing(dirFD: dirFD, leaf: shardFilename)
            try ensureLeafRegularOrMissing(dirFD: dirFD, leaf: manifestFilename)
            let (tmpShard, tmpMeta) = (".tmp-\(UUID().uuidString).safetensors", ".tmp-\(UUID().uuidString).meta.json")
            do throws(BasaltError) {
                try stageFile(dirFD: dirFD, tempName: tmpShard, data: payload.safetensorsData)
                try stageFile(dirFD: dirFD, tempName: tmpMeta, data: payload.manifestData)
                guard Darwin.renameat(dirFD.rawValue, tmpShard, dirFD.rawValue, shardFilename) == 0,
                      Darwin.renameat(dirFD.rawValue, tmpMeta, dirFD.rawValue, manifestFilename) == 0 else {
                    throw .invalidRequestStructure(details: "cale: atomic publish renameat failed: \(PosixIO.errnoMessage())")
                }
                _ = Darwin.fsync(dirFD.rawValue)
            } catch {
                _ = Darwin.unlinkat(dirFD.rawValue, tmpShard, 0); _ = Darwin.unlinkat(dirFD.rawValue, tmpMeta, 0); throw error
            }
            let prefix = targetDir.finalCanonicalPath.hasSuffix("/") ? targetDir.finalCanonicalPath : targetDir.finalCanonicalPath + "/"
            return CaleCarveWrittenArtifacts(
                outputDirectory: targetDir.finalCanonicalPath, safetensorsPath: prefix + shardFilename,
                manifestPath: prefix + manifestFilename, packedTensorCount: packedTensorCount, safetensorsBytes: Int64(payload.safetensorsData.count)
            )
        }
    }
    static func openOrCreateOutputDirectory(_ target: ContainedOutputTarget) throws(BasaltError) -> PosixFileDescriptor {
        var current = try PosixIO.openDirectory(path: target.rootCanonical, allowSymlinks: false)
        for (index, segment) in target.relativeComponents.enumerated() {
            var created = false
            var st = Darwin.stat()
            if Darwin.fstatat(current.rawValue, segment, &st, AT_SYMLINK_NOFOLLOW) != 0 {
                guard errno == ENOENT else { throw .invalidRequestStructure(details: "cale: fstatat(\(segment)) failed") }
                if Darwin.mkdirat(current.rawValue, segment, S_IRWXU) != 0, errno != EEXIST {
                    throw .invalidRequestStructure(details: "cale: mkdirat(\(segment)) failed: \(PosixIO.errnoMessage())")
                }
                created = true
            } else if (st.st_mode & S_IFMT) != S_IFDIR {
                throw .invalidRequestStructure(details: "cale: output path component '\(segment)' is not a directory")
            }
            current = try PosixIO.openAt(directory: current, name: segment, flags: O_RDONLY | O_DIRECTORY | O_NONBLOCK)
            if (created || index == target.relativeComponents.count - 1), Darwin.fchmod(current.rawValue, S_IRWXU) != 0 {
                throw .invalidRequestStructure(details: "cale: fchmod 0700 failed: \(PosixIO.errnoMessage())")
            }
        }
        if target.relativeComponents.isEmpty, Darwin.fchmod(current.rawValue, S_IRWXU) != 0 {
            throw .invalidRequestStructure(details: "cale: fchmod 0700 failed: \(PosixIO.errnoMessage())")
        }
        return current
    }
    static func ensureLeafRegularOrMissing(dirFD: borrowing PosixFileDescriptor, leaf: String) throws(BasaltError) {
        var st = Darwin.stat()
        guard Darwin.fstatat(dirFD.rawValue, leaf, &st, AT_SYMLINK_NOFOLLOW) == 0 else { return }
        guard (st.st_mode & S_IFMT) == S_IFREG else { throw .invalidRequestStructure(details: "cale: refusing non-regular destination '\(leaf)'") }
    }
    static func stageFile(dirFD: borrowing PosixFileDescriptor, tempName: String, data: Data) throws(BasaltError) {
        let fd = try PosixIO.openAt(directory: dirFD, name: tempName, flags: O_WRONLY | O_CREAT | O_EXCL | O_NONBLOCK, mode: S_IRUSR | S_IWUSR)
        try fd.writeAll(data, path: tempName)
        guard Darwin.fchmod(fd.rawValue, S_IRUSR | S_IWUSR) == 0, Darwin.fsync(fd.rawValue) == 0 else {
            throw .invalidRequestStructure(details: "cale: stage fchmod/fsync failed on \(tempName): \(PosixIO.errnoMessage())")
        }
        fd.close()
    }
}

private extension CaleCircuitCarverMLX {
    static func loadOptionalSafetensors(_ rawPath: String?, baseDir: URL, allowedRoots: [URL]) throws(BasaltError) -> [String: MLXArray] {
        guard let rawPath else { return [:] }
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\\"), !trimmed.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }),
              !trimmed.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .invalidRequestStructure(details: "cale: invalid tensor path '\(rawPath)' in spec")
        }
        let resolved = (trimmed.hasPrefix("/") || trimmed.hasPrefix("~")) ? trimmed : baseDir.appending(path: trimmed).standardizedFileURL.path
        let data = try VerifyPathPolicy.readRegularFile(resolved, allowedRoots: allowedRoots, maxBytes: maxInputSafetensorsBytes)
        do { return try MLX.loadArrays(data: data, stream: .cpu) }
        catch { throw .weightsCorrupted(path: resolved, reason: "cale: failed to decode safetensors: \(error.localizedDescription)") }
    }
    static func assembleDonorLayers(weights: [String: MLXArray], activations: [String: MLXArray], recovery: [String: MLXArray]) throws(BasaltError) -> [CaleDonorLayerWeights] {
        let indices = Set(weights.keys.compactMap(parseGateLayerIndex)).sorted()
        guard !indices.isEmpty, indices == Array(0 ..< indices.count) else {
            throw .invalidRequestStructure(details: "cale: donor safetensors must contain contiguous gate_proj layers 0..<L")
        }
        var layers: [CaleDonorLayerWeights] = []
        for l in indices {
            guard let gate = lookupLayerTensor(in: weights, layer: l, role: "gate_proj"),
                  let up = lookupLayerTensor(in: weights, layer: l, role: "up_proj"),
                  let down = lookupLayerTensor(in: weights, layer: l, role: "down_proj") else {
                throw .invalidRequestStructure(details: "cale: missing gate_proj, up_proj, or down_proj at layer \(l)")
            }
            let act = lookupLayerTensor(in: activations, layer: l, role: "activations") ?? lookupLayerTensor(in: weights, layer: l, role: "activations")
            let rec = lookupLayerTensor(in: recovery, layer: l, role: "recovery_weights")
                ?? lookupLayerTensor(in: activations, layer: l, role: "recovery_weights")
                ?? lookupLayerTensor(in: weights, layer: l, role: "recovery_weights")
            layers.append(CaleDonorLayerWeights(gateProj: gate, upProj: up, downProj: down, activations: act, recoveryWeights: rec))
        }
        return layers
    }
    static func lookupLayerTensor(in map: [String: MLXArray], layer: Int, role: String) -> MLXArray? {
        let s = layerKey(layer)
        return ["\(s).\(role)", "\(s).\(role).weight", "layers.\(layer).\(role)", "layers.\(layer).\(role).weight", "model.layers.\(layer).mlp.switch_mlp.\(role).weight"].lazy.compactMap { map[$0] }.first
    }
    static func parseGateLayerIndex(_ key: String) -> Int? {
        if key.hasPrefix("L"), let dot = key.firstIndex(of: ".") {
            let suffix = String(key[key.index(after: dot)...])
            guard suffix == "gate_proj" || suffix == "gate_proj.weight" else { return nil }
            let digits = key[key.index(after: key.startIndex) ..< dot]
            return !digits.isEmpty && digits.allSatisfy({ $0.isASCII && $0.isNumber }) ? Int(digits) : nil
        }
        let parts = key.split(separator: ".")
        if parts.count >= 3, parts[0] == "layers", parts[2] == "gate_proj", let idx = Int(parts[1]), idx >= 0 { return idx }
        if parts.count >= 6, parts[0] == "model", parts[1] == "layers", parts[5] == "gate_proj", let idx = Int(parts[2]), idx >= 0 { return idx }
        return nil
    }
}
