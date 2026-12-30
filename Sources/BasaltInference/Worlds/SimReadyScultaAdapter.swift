import BasaltCore
import Foundation
import MLX
import MLXNN

public struct SimReadyPhysicsDescriptor: Sendable, Codable, Equatable {
    public static let continuousFeatureCount = 8
    public static let regressionFeatureCount = 6
    public let mass, staticFriction, dynamicFriction, restitution: Double
    public let boundingBoxExtents: SIMD3<Double>
    public let jointCount, semanticCategoryID: Int

    public init(
        mass: Double, material: SimReadyPhysicsMaterial,
        boundingBoxExtents: SIMD3<Double>, jointCount: Int, semanticCategoryID: Int = 0
    ) {
        (self.mass, self.staticFriction, self.dynamicFriction, self.restitution) = (mass, material.staticFriction, material.dynamicFriction, material.restitution)
        (self.boundingBoxExtents, self.jointCount, self.semanticCategoryID) = (boundingBoxExtents, jointCount, semanticCategoryID)
    }

    public func validate(semanticVocabSize: Int? = nil) throws(BasaltError) {
        for (v, name) in [(mass, "mass"), (staticFriction, "staticFriction"), (dynamicFriction, "dynamicFriction")] {
            guard v.isFinite, v >= 0.0, Float(v).isFinite else {
                throw .invalidRequestStructure(details: "simready_physics: \(name) must be finite >= 0")
            }
        }
        guard restitution.isFinite, (0.0 ... 1.0).contains(restitution) else {
            throw .invalidRequestStructure(details: "simready_physics: restitution must be finite in [0, 1]")
        }
        for (v, axis) in [(boundingBoxExtents.x, "x"), (boundingBoxExtents.y, "y"), (boundingBoxExtents.z, "z")] {
            guard v.isFinite, v > 0.0, Float(v).isFinite, Float(v) > 0.0 else {
                throw .invalidRequestStructure(details: "simready_physics: boundingBoxExtents.\(axis) must be finite > 0")
            }
        }
        guard (0 ... (1 << 24)).contains(jointCount), semanticCategoryID >= 0, Int32(exactly: semanticCategoryID) != nil else {
            throw .invalidRequestStructure(details: "simready_physics: expected jointCount in 0...16777216 and a nonnegative Int32 category")
        }
        if let vocab = semanticVocabSize, !(vocab >= 1 && semanticCategoryID < vocab) {
            throw .invalidRequestStructure(details: "simready_physics: semanticCategoryID \(semanticCategoryID) out of 0..<\(vocab)")
        }
    }

    public func continuousFeaturesFP32() throws(BasaltError) -> [Float] {
        try validate()
        return [Float(mass), Float(staticFriction), Float(dynamicFriction), Float(restitution),
                Float(boundingBoxExtents.x), Float(boundingBoxExtents.y), Float(boundingBoxExtents.z), Float(jointCount)]
    }

    public static func from(
        manifest: SimReadySceneManifest, semanticCategoryID: Int? = nil,
        categoryTable: [String: Int] = [:], semanticVocabSize: Int = SimReadyPhysicsEncoderConfig.defaultSemanticVocabSize
    ) throws(BasaltError) -> SimReadyPhysicsDescriptor {
        guard semanticVocabSize >= 1 else { throw .invalidRequestStructure(details: "simready_physics: semanticVocabSize must be >= 1") }
        try SimReadyScultaCompiler.validateArticulatedScene(manifest)
        let sorted = manifest.parts.sorted { $0.partIndex < $1.partIndex }
        let (totalMass, material, extents) = try aggregateParts(sorted, upAxis: manifest.upAxis)
        let catID = resolveCategoryID(explicit: semanticCategoryID, sortedParts: sorted, categoryTable: categoryTable, semanticVocabSize: semanticVocabSize)
        let descriptor = SimReadyPhysicsDescriptor(mass: totalMass, material: material, boundingBoxExtents: extents, jointCount: manifest.joints.count, semanticCategoryID: catID)
        try descriptor.validate(semanticVocabSize: semanticVocabSize)
        return descriptor
    }

    private static func aggregateParts(
        _ parts: [SimReadyPrimNode], upAxis: SimReadyUpAxis
    ) throws(BasaltError) -> (Double, SimReadyPhysicsMaterial, SIMD3<Double>) {
        var totalMass = 0.0, sfSum = 0.0, dfSum = 0.0, restSum = 0.0, matCount = 0
        var lo = SIMD3<Double>(repeating: .infinity), hi = SIMD3<Double>(repeating: -.infinity)
        for part in parts {
            if let m = part.massKg {
                guard m.isFinite, m >= 0.0, Float(m).isFinite else {
                    throw .invalidRequestStructure(details: "simready_physics: part '\(part.primPath)' massKg invalid")
                }
                totalMass += m
            }
            if let mat = part.material {
                guard mat.restitution.isFinite, (0.0 ... 1.0).contains(mat.restitution) else {
                    throw .invalidRequestStructure(details: "simready_physics: part '\(part.primPath)' restitution out of [0, 1]")
                }
                sfSum += mat.staticFriction; dfSum += mat.dynamicFriction; restSum += mat.restitution; matCount += 1
            }
            let s = upAxis == .y ? SIMD3(part.sizeMeters.x, part.sizeMeters.z, part.sizeMeters.y) : part.sizeMeters
            let c = upAxis == .y ? SIMD3(part.centerMeters.x, -part.centerMeters.z, part.centerMeters.y) : part.centerMeters
            let half = s * 0.5
            lo = SIMD3(min(lo.x, c.x - half.x), min(lo.y, c.y - half.y), min(lo.z, c.z - half.z))
            hi = SIMD3(max(hi.x, c.x + half.x), max(hi.y, c.y + half.y), max(hi.z, c.z + half.z))
        }
        let inv = matCount > 0 ? 1.0 / Double(matCount) : 0.0
        return (totalMass, SimReadyPhysicsMaterial(staticFriction: sfSum * inv, dynamicFriction: dfSum * inv, restitution: restSum * inv), hi - lo)
    }

    private static func resolveCategoryID(
        explicit: Int?, sortedParts: [SimReadyPrimNode], categoryTable: [String: Int], semanticVocabSize: Int
    ) -> Int {
        if let explicit { return explicit }
        for part in sortedParts {
            guard let raw = (part.semanticClass ?? part.wikidataID)?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { continue }
            if let mapped = categoryTable[raw] { return mapped }
            guard semanticVocabSize > 1 else { return 0 }
            var hash: UInt64 = 14_695_981_039_346_656_037
            for byte in raw.utf8 { hash = (hash ^ UInt64(byte)) &* 1_099_511_628_211 }
            return 1 + Int(hash % UInt64(semanticVocabSize - 1))
        }
        return 0
    }
}

public struct SimReadyPhysicsEncoderConfig: Sendable, Codable, Equatable {
    public static let defaultSemanticVocabSize = 512
    public var condDim, hiddenDim, semanticVocabSize, semanticEmbedDim: Int
    public var normEps: Float

    public init(
        condDim: Int = 64, hiddenDim: Int = 128,
        semanticVocabSize: Int = defaultSemanticVocabSize, semanticEmbedDim: Int = 16, normEps: Float = 1e-5
    ) {
        (self.condDim, self.hiddenDim, self.semanticVocabSize, self.semanticEmbedDim, self.normEps) =
            (condDim, hiddenDim, semanticVocabSize, semanticEmbedDim, normEps)
    }

    public func validate() throws(BasaltError) {
        guard (2 ... 4096).contains(condDim), (2 ... 8192).contains(hiddenDim),
              (1 ... 65_536).contains(semanticVocabSize), (1 ... 1024).contains(semanticEmbedDim),
              normEps.isFinite, normEps > 0.0, normEps <= 1e-1 else {
            throw .invalidRequestStructure(details: "simready_encoder: invalid encoder configuration bounds")
        }
    }
}

public final class SimReadyPhysicsEncoder: Module {
    public static let continuousFeatureCount = SimReadyPhysicsDescriptor.continuousFeatureCount
    public let config: SimReadyPhysicsEncoderConfig
    @ModuleInfo(key: "semantic_embedding") public var semanticEmbedding: Embedding
    @ModuleInfo(key: "input_proj") public var inputProj: Linear
    @ModuleInfo(key: "hidden_proj") public var hiddenProj: Linear
    @ModuleInfo(key: "output_norm") public var outputNorm: LayerNorm
    @ParameterInfo(key: "feature_scale") public var featureScale: MLXArray
    @ParameterInfo(key: "feature_bias") public var featureBias: MLXArray

    public init(config: SimReadyPhysicsEncoderConfig = SimReadyPhysicsEncoderConfig(), seed: UInt64? = nil) throws(BasaltError) {
        try config.validate()
        self.config = config
        let l = Self.buildLayers(config: config, seed: seed)
        self._semanticEmbedding.wrappedValue = l.0; self._inputProj.wrappedValue = l.1
        self._hiddenProj.wrappedValue = l.2; self._outputNorm.wrappedValue = l.3
        self._featureScale.wrappedValue = MLXArray.ones([Self.continuousFeatureCount], dtype: .float32)
        self._featureBias.wrappedValue = MLXArray.zeros([Self.continuousFeatureCount], dtype: .float32)
        super.init()
        MLX.eval(self)
    }
}

public enum SimReadyScultaTokenizer {
    public static let bosTokenID: Int32 = 256, eosTokenID: Int32 = 257, padTokenID: Int32 = 258
    public static let vocabSize = 259, tokenLimit = 16_384

    public static func encode(_ bundle: SimReadyScultaBundle, maxTokens: Int = SimReadyScultaTokenizer.tokenLimit) throws(BasaltError) -> [Int32] {
        let body = bundle.scultaSource.utf8
        guard (2 ... tokenLimit).contains(maxTokens), body.count <= maxTokens - 2 else {
            throw .invalidRequestStructure(details: "simready_tokenizer: full program with BOS and EOS must fit maxTokens in 2...16384")
        }
        var tokens = Array(repeating: eosTokenID, count: body.count + 2)
        tokens[0] = bosTokenID
        for (index, byte) in body.enumerated() { tokens[index + 1] = Int32(byte) }
        return tokens
    }
}

extension SimReadyPhysicsEncoder {
    public func callAsFunction(continuousPhysics: MLXArray, semanticCategoryIDs: MLXArray) -> MLXArray {
        let scaled = MLX.log1p(continuousPhysics.asType(.float32)) * featureScale.asType(.float32) + featureBias.asType(.float32)
        let semEmbed = semanticEmbedding(semanticCategoryIDs.asType(.int32)).asType(.float32)
        let hidden = MLXNN.silu(inputProj(MLX.concatenated([scaled, semEmbed], axis: -1)).asType(.float32))
        return outputNorm(hiddenProj(hidden).asType(.float32)).asType(.float32)
    }

    public func encode(_ descriptors: [SimReadyPhysicsDescriptor]) throws(BasaltError) -> MLXArray {
        guard !descriptors.isEmpty else {
            throw .invalidRequestStructure(details: "simready_encoder: descriptors must not be empty")
        }
        var flat: [Float] = [], ids: [Int32] = []
        flat.reserveCapacity(descriptors.count * Self.continuousFeatureCount); ids.reserveCapacity(descriptors.count)
        for d in descriptors {
            try d.validate(semanticVocabSize: config.semanticVocabSize)
            flat.append(contentsOf: try d.continuousFeaturesFP32()); ids.append(Int32(d.semanticCategoryID))
        }
        return callAsFunction(
            continuousPhysics: MLXArray(flat, [descriptors.count, Self.continuousFeatureCount]),
            semanticCategoryIDs: MLXArray(ids, [descriptors.count])
        )
    }

    public func encode(continuousPhysics: MLXArray, semanticCategoryIDs: MLXArray) throws(BasaltError) -> MLXArray {
        try validateRawInputs(continuousPhysics: continuousPhysics, semanticCategoryIDs: semanticCategoryIDs)
        return callAsFunction(continuousPhysics: continuousPhysics, semanticCategoryIDs: semanticCategoryIDs)
    }

    func validateRawInputs(continuousPhysics: MLXArray, semanticCategoryIDs: MLXArray) throws(BasaltError) {
        guard continuousPhysics.dtype.isInteger || [.float16, .float32, .bfloat16, .float64].contains(continuousPhysics.dtype),
              continuousPhysics.dtype != .float64 || Device.defaultDevice() == .cpu,
              continuousPhysics.ndim == 2, continuousPhysics.dim(0) >= 1, continuousPhysics.dim(1) == Self.continuousFeatureCount,
              semanticCategoryIDs.ndim == 1, semanticCategoryIDs.dim(0) == continuousPhysics.dim(0) else {
            throw .invalidRequestStructure(details: "simready_encoder: expected [B, \(Self.continuousFeatureCount)] real physics (Float64 on CPU only) and [B] categories")
        }
        let phys32 = continuousPhysics.asType(.float32)
        MLX.eval(phys32, semanticCategoryIDs)
        let v = phys32.asArray(Float.self), cats = try readCategoryIDs(semanticCategoryIDs)
        for row in 0 ..< continuousPhysics.dim(0) {
            let b = row * Self.continuousFeatureCount, rawJoints = v[b + 7]
            guard let jointCount = Int(exactly: rawJoints) else {
                throw .invalidRequestStructure(details: "simready_encoder: jointCount must be an integer")
            }
            let mat = SimReadyPhysicsMaterial(staticFriction: Double(v[b + 1]), dynamicFriction: Double(v[b + 2]), restitution: Double(v[b + 3]))
            let desc = SimReadyPhysicsDescriptor(
                mass: Double(v[b]), material: mat,
                boundingBoxExtents: SIMD3(Double(v[b + 4]), Double(v[b + 5]), Double(v[b + 6])),
                jointCount: jointCount, semanticCategoryID: cats[row]
            )
            try desc.validate(semanticVocabSize: config.semanticVocabSize)
        }
        if continuousPhysics.dtype == .float64 || continuousPhysics.dtype.isInteger {
            guard (continuousPhysics[0..., 7] .== phys32[0..., 7].asType(continuousPhysics.dtype)).all().item(Bool.self) else {
                throw .invalidRequestStructure(details: "simready_encoder: jointCount loses precision in FP32")
            }
        }
    }

    private func readCategoryIDs(_ ids: MLXArray) throws(BasaltError) -> [Int] {
        let raw: [Int64]
        switch ids.dtype {
        case .int32: raw = ids.asArray(Int32.self).map { Int64($0) }
        case .int64: raw = ids.asArray(Int64.self)
        case .uint32: raw = ids.asArray(UInt32.self).map { Int64($0) }
        default: throw .invalidRequestStructure(details: "simready_encoder: semanticCategoryIDs must use integer dtype")
        }
        for value in raw where value < 0 || value >= Int64(config.semanticVocabSize) {
            throw .invalidRequestStructure(details: "simready_encoder: semanticCategoryID \(value) out of range")
        }
        return raw.map(Int.init)
    }

    private static func buildLayers(config: SimReadyPhysicsEncoderConfig, seed: UInt64?) -> (Embedding, Linear, Linear, LayerNorm) {
        let make = {
            (Embedding(embeddingCount: config.semanticVocabSize, dimensions: config.semanticEmbedDim),
             Linear(Self.continuousFeatureCount + config.semanticEmbedDim, config.hiddenDim, bias: true),
             Linear(config.hiddenDim, config.condDim, bias: true),
             LayerNorm(dimensions: config.condDim, eps: config.normEps, affine: true, bias: true))
        }
        return seed.map { withRandomState(MLXRandom.RandomState(seed: $0), body: make) } ?? make()
    }
}

public struct SimReadyScultaSample: Sendable, Equatable {
    public let assetID: String
    public let tokenIDs: [Int32]
    public let physics: SimReadyPhysicsDescriptor
    public let partHullValid: [Bool]
    public var isCollisionHullValid: Bool { !partHullValid.isEmpty && partHullValid.allSatisfy { $0 } }

    public init(assetID: String, tokenIDs: [Int32], physics: SimReadyPhysicsDescriptor, partHullValid: [Bool]) throws(BasaltError) {
        let trimmed = assetID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, tokenIDs.count >= 2, partHullValid.count <= PartGroundCore.maxParts else {
            throw .invalidRequestStructure(details: "simready_sample: invalid assetID, tokenIDs (< 2), or partHullValid")
        }
        try physics.validate()
        (self.assetID, self.tokenIDs, self.physics, self.partHullValid) = (trimmed, tokenIDs, physics, partHullValid)
    }

    public static func from(
        manifest: SimReadySceneManifest, pose: SimReadyArticulationPose = .neutral,
        semanticCategoryID: Int? = nil, categoryTable: [String: Int] = [:],
        semanticVocabSize: Int = SimReadyPhysicsEncoderConfig.defaultSemanticVocabSize, maxTokens: Int = SimReadyScultaTokenizer.tokenLimit
    ) throws(BasaltError) -> SimReadyScultaSample {
        let bundle = try SimReadyScultaCompiler.compile(manifest, pose: pose)
        let physics = try SimReadyPhysicsDescriptor.from(
            manifest: manifest, semanticCategoryID: semanticCategoryID,
            categoryTable: categoryTable, semanticVocabSize: semanticVocabSize
        )
        let tokens = try SimReadyScultaTokenizer.encode(bundle, maxTokens: maxTokens)
        let hullValid = bundle.program.parts.map { p in
            PartGroundCore.sizeRange.contains(p.size.x) && PartGroundCore.sizeRange.contains(p.size.y)
                && PartGroundCore.sizeRange.contains(p.size.z) && PartGroundCore.centerRange.contains(p.center.x)
                && PartGroundCore.centerRange.contains(p.center.y) && PartGroundCore.centerRange.contains(p.center.z) && p.center.z >= 0
        }
        return try SimReadyScultaSample(assetID: manifest.assetID, tokenIDs: tokens, physics: physics, partHullValid: hullValid)
    }

    public static func fromUSDA(
        assetID: String, baseUSDA: String, physicsUSDA: String? = nil,
        newtonUSDA: String? = nil, metadataJSON: Data? = nil, pose: SimReadyArticulationPose = .neutral
    ) throws(BasaltError) -> SimReadyScultaSample {
        let manifest = try SimReadyUSDAParser.parse(
            assetID: assetID, baseUSDA: baseUSDA, physicsUSDA: physicsUSDA, newtonUSDA: newtonUSDA, metadataJSON: metadataJSON
        )
        return try from(manifest: manifest, pose: pose)
    }
}

public enum SimReadyBatchOrder: Sendable, Equatable {
    case sortedByAssetID, preserveOrder, seededShuffle(UInt64)
}

public struct SimReadyScultaBatch {
    public let assetIDs: [String]
    public let inputTokens, targetTokens, tokenMask: MLXArray
    public let physicsFeatures, semanticCategoryIDs, collisionHullMask, assetHullValidMask: MLXArray
    public let sequenceLengths: [Int]
}

public struct SimReadyScultaBatcher: Sendable, Equatable {
    public let batchSize, maxSequenceLength, vocabSize, semanticVocabSize, maxParts: Int
    public let padTokenID: Int32

    public init(
        batchSize: Int, maxSequenceLength: Int = SimReadyScultaTokenizer.tokenLimit, vocabSize: Int = SimReadyScultaTokenizer.vocabSize,
        semanticVocabSize: Int = SimReadyPhysicsEncoderConfig.defaultSemanticVocabSize,
        padTokenID: Int32 = SimReadyScultaTokenizer.padTokenID, maxParts: Int = PartGroundCore.maxParts
    ) throws(BasaltError) {
        guard (1 ... 1024).contains(batchSize), (1 ... SimReadyScultaTokenizer.tokenLimit).contains(maxSequenceLength),
              vocabSize >= 2, semanticVocabSize >= 1, padTokenID >= 0, Int(padTokenID) < vocabSize,
              (1 ... PartGroundCore.maxParts).contains(maxParts) else {
            throw .invalidRequestStructure(details: "simready_batcher: invalid batcher configuration bounds")
        }
        (self.batchSize, self.maxSequenceLength, self.vocabSize, self.semanticVocabSize, self.padTokenID, self.maxParts) =
            (batchSize, maxSequenceLength, vocabSize, semanticVocabSize, padTokenID, maxParts)
    }

    public func makeBatches(
        from samples: [SimReadyScultaSample], order: SimReadyBatchOrder = .sortedByAssetID,
        dropLast: Bool = false, padToMultipleOf: Int = 1
    ) throws(BasaltError) -> [SimReadyScultaBatch] {
        guard !samples.isEmpty, (1 ... maxSequenceLength).contains(padToMultipleOf) else {
            throw .invalidRequestStructure(details: "simready_batcher: samples non-empty and valid padToMultipleOf required")
        }
        try validateSamples(samples)
        let ordered = orderSamples(samples, order: order)
        var batches: [SimReadyScultaBatch] = [], offset = 0
        while offset < ordered.count {
            let end = min(offset + batchSize, ordered.count), slice = Array(ordered[offset ..< end])
            offset = end
            if dropLast, slice.count < batchSize { break }
            batches.append(try collate(slice, padToMultipleOf: padToMultipleOf))
        }
        return batches
    }

    private func validateSamples(_ samples: [SimReadyScultaSample]) throws(BasaltError) {
        var seenIDs: Set<String> = []
        seenIDs.reserveCapacity(samples.count)
        for sample in samples {
            guard seenIDs.insert(sample.assetID).inserted else { throw .invalidRequestStructure(details: "simready_batcher: duplicate assetID '\(sample.assetID)'") }
            try sample.physics.validate(semanticVocabSize: semanticVocabSize)
            guard (1 ... maxSequenceLength).contains(sample.tokenIDs.count - 1), sample.partHullValid.count <= maxParts else {
                throw .invalidRequestStructure(details: "simready_batcher: invalid token or part count for '\(sample.assetID)'")
            }
            for token in sample.tokenIDs where token < 0 || Int(token) >= vocabSize {
                throw .invalidRequestStructure(details: "simready_batcher: token \(token) out of range 0..<\(vocabSize)")
            }
        }
    }

    private func orderSamples(_ samples: [SimReadyScultaSample], order: SimReadyBatchOrder) -> [SimReadyScultaSample] {
        switch order {
        case .preserveOrder: return samples
        case .sortedByAssetID: return samples.sorted { $0.assetID < $1.assetID }
        case .seededShuffle(let seed):
            var copy = samples.sorted { $0.assetID < $1.assetID }
            guard copy.count > 1 else { return copy }
            var state = seed
            for idx in stride(from: copy.count - 1, through: 1, by: -1) {
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = (state ^ (state >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                copy.swapAt(idx, Int((z ^ (z >> 31)) % UInt64(idx + 1)))
            }
            return copy
        }
    }

    private func collate(_ chunk: [SimReadyScultaSample], padToMultipleOf: Int) throws(BasaltError) -> SimReadyScultaBatch {
        let count = chunk.count, lengths = chunk.map { $0.tokenIDs.count - 1 }
        let seqLen = min(maxSequenceLength, max(1, (((lengths.max() ?? 1) + padToMultipleOf - 1) / padToMultipleOf) * padToMultipleOf))
        var inputs = Array(repeating: padTokenID, count: count * seqLen), targets = inputs
        var tokMask = Array(repeating: Float(0), count: count * seqLen), hullMask = Array(repeating: Float(0), count: count * maxParts)
        var physFlat: [Float] = [], catIDs: [Int32] = [], assetMask: [Float] = []
        physFlat.reserveCapacity(count * SimReadyPhysicsDescriptor.continuousFeatureCount)
        for row in 0 ..< count {
            let s = chunk[row], active = lengths[row], rBase = row * seqLen, hBase = row * maxParts
            for pos in 0 ..< active {
                inputs[rBase + pos] = s.tokenIDs[pos]; targets[rBase + pos] = s.tokenIDs[pos + 1]; tokMask[rBase + pos] = 1.0
            }
            physFlat.append(contentsOf: try s.physics.continuousFeaturesFP32())
            catIDs.append(Int32(s.physics.semanticCategoryID))
            for i in s.partHullValid.indices where s.partHullValid[i] { hullMask[hBase + i] = 1.0 }
            assetMask.append(s.isCollisionHullValid ? 1.0 : 0.0)
        }
        return SimReadyScultaBatch(
            assetIDs: chunk.map(\.assetID), inputTokens: MLXArray(inputs, [count, seqLen]),
            targetTokens: MLXArray(targets, [count, seqLen]), tokenMask: MLXArray(tokMask, [count, seqLen]),
            physicsFeatures: MLXArray(physFlat, [count, SimReadyPhysicsDescriptor.continuousFeatureCount]),
            semanticCategoryIDs: MLXArray(catIDs, [count]), collisionHullMask: MLXArray(hullMask, [count, maxParts]),
            assetHullValidMask: MLXArray(assetMask, [count]), sequenceLengths: lengths
        )
    }
}

public struct SimReadyPhysicsConsistencyConfig: Sendable, Codable, Equatable {
    public var tokenWeight, massWeight, frictionWeight, extentsWeight, huberDelta: Float

    public init(
        tokenWeight: Float = 1.0, massWeight: Float = 0.5, frictionWeight: Float = 0.25,
        extentsWeight: Float = 0.5, huberDelta: Float = 1.0
    ) {
        (self.tokenWeight, self.massWeight, self.frictionWeight, self.extentsWeight, self.huberDelta) =
            (tokenWeight, massWeight, frictionWeight, extentsWeight, huberDelta)
    }

    public func validate() throws(BasaltError) {
        guard tokenWeight.isFinite, tokenWeight >= 0, massWeight.isFinite, massWeight >= 0,
              frictionWeight.isFinite, frictionWeight >= 0, extentsWeight.isFinite, extentsWeight >= 0,
              huberDelta.isFinite, huberDelta > 0 else {
            throw .invalidRequestStructure(details: "simready_loss: weights must be finite >= 0 and huberDelta finite > 0")
        }
    }
}

public struct SimReadyPhysicsConsistencyOutput {
    public let totalLoss, tokenCrossEntropyLoss, massLoss, frictionLoss, extentsLoss, physicsLoss: MLXArray
}

public enum SimReadyPhysicsConsistencyLoss {
    public static let regressionFeatureCount = SimReadyPhysicsDescriptor.regressionFeatureCount
    struct Inputs { let tokenLogits, targetTokens, tokenMask, predictedLogPhysics, physicsFeatures, assetMask: MLXArray }

    public static func extractLogRegressionTargets(from physicsFeatures: MLXArray) -> MLXArray {
        let logP = MLX.log1p(physicsFeatures.asType(.float32))
        return MLX.concatenated([logP[0..., 0 ..< 3], logP[0..., 4 ..< 7]], axis: -1)
    }

    public static func huberElementwise(predicted: MLXArray, target: MLXArray, delta: Float) -> MLXArray {
        let diff = predicted.asType(.float32) - target.asType(.float32), absDiff = MLX.abs(diff), d = MLXArray(delta)
        return MLX.where(absDiff .<= d, MLXArray(Float(0.5)) * MLX.square(diff), d * (absDiff - MLXArray(Float(0.5)) * d))
    }

    public static func compute(
        tokenLogits: MLXArray, predictedLogPhysics: MLXArray, batch: SimReadyScultaBatch,
        config: SimReadyPhysicsConsistencyConfig = SimReadyPhysicsConsistencyConfig()
    ) throws(BasaltError) -> SimReadyPhysicsConsistencyOutput {
        try config.validate()
        try validateShapes(logits: tokenLogits, targets: batch.targetTokens, predicted: predictedLogPhysics, physics: batch.physicsFeatures)
        guard batch.tokenMask.shape == batch.targetTokens.shape,
              batch.assetHullValidMask.ndim == 1, batch.assetHullValidMask.dim(0) == tokenLogits.dim(0) else {
            throw .invalidRequestStructure(details: "simready_loss: mask shapes must match batch dimensions")
        }
        let x = Inputs(tokenLogits: tokenLogits, targetTokens: batch.targetTokens, tokenMask: batch.tokenMask, predictedLogPhysics: predictedLogPhysics, physicsFeatures: batch.physicsFeatures, assetMask: batch.assetHullValidMask)
        return computeCore(x, config: config)
    }

    public static func compute(
        tokenLogits: MLXArray, targetTokens: MLXArray, predictedLogPhysics: MLXArray,
        targetPhysicsFeatures: MLXArray, config: SimReadyPhysicsConsistencyConfig = SimReadyPhysicsConsistencyConfig()
    ) throws(BasaltError) -> SimReadyPhysicsConsistencyOutput {
        try config.validate()
        try validateShapes(logits: tokenLogits, targets: targetTokens, predicted: predictedLogPhysics, physics: targetPhysicsFeatures)
        let x = Inputs(tokenLogits: tokenLogits, targetTokens: targetTokens, tokenMask: MLXArray.ones(targetTokens.shape, dtype: .float32), predictedLogPhysics: predictedLogPhysics, physicsFeatures: targetPhysicsFeatures, assetMask: MLXArray.ones([tokenLogits.dim(0)], dtype: .float32))
        return computeCore(x, config: config)
    }

    static func computeCore(_ x: Inputs, config: SimReadyPhysicsConsistencyConfig) -> SimReadyPhysicsConsistencyOutput {
        let perTokenCE = MLXNN.crossEntropy(logits: x.tokenLogits.asType(.float32), targets: x.targetTokens.asType(.int32), axis: -1, reduction: .none).asType(.float32)
        let tokMask = MLX.maximum(x.tokenMask.asType(.float32), MLXArray(Float(0)))
        let tokenCE = maskedMean(perTokenCE, mask: tokMask, maskSum: MLX.sum(tokMask))
        let elem = huberElementwise(predicted: x.predictedLogPhysics, target: MLX.stopGradient(extractLogRegressionTargets(from: x.physicsFeatures)), delta: config.huberDelta)
        let aMask = MLX.maximum(x.assetMask.asType(.float32), MLXArray(Float(0))), aSum = MLX.sum(aMask)
        let massL = maskedMean(elem[0..., 0], mask: aMask, maskSum: aSum)
        let fricL = maskedMean(MLX.mean(elem[0..., 1 ..< 3], axis: -1), mask: aMask, maskSum: aSum)
        let extL = maskedMean(MLX.mean(elem[0..., 3 ..< 6], axis: -1), mask: aMask, maskSum: aSum)
        let physL = MLXArray(config.massWeight) * massL + MLXArray(config.frictionWeight) * fricL + MLXArray(config.extentsWeight) * extL
        return SimReadyPhysicsConsistencyOutput(
            totalLoss: MLXArray(config.tokenWeight) * tokenCE + physL,
            tokenCrossEntropyLoss: tokenCE, massLoss: massL, frictionLoss: fricL, extentsLoss: extL, physicsLoss: physL
        )
    }

    private static func validateShapes(logits: MLXArray, targets: MLXArray, predicted: MLXArray, physics: MLXArray) throws(BasaltError) {
        guard logits.ndim == 3, logits.dim(0) >= 1, logits.dim(1) >= 1, logits.dim(2) >= 2,
              targets.ndim == 2, targets.dim(0) == logits.dim(0), targets.dim(1) == logits.dim(1),
              predicted.ndim == 2, predicted.dim(0) == logits.dim(0), predicted.dim(1) == regressionFeatureCount,
              physics.ndim == 2, physics.dim(0) == logits.dim(0), physics.dim(1) == SimReadyPhysicsDescriptor.continuousFeatureCount else {
            throw .invalidRequestStructure(details: "simready_loss: mismatched tensor shapes")
        }
        try validateTokenIDs(targets, vocabSize: logits.dim(2))
    }

    fileprivate static func validateTokenIDs(_ ids: MLXArray, vocabSize: Int) throws(BasaltError) {
        guard ids.dtype.isInteger else { throw .invalidRequestStructure(details: "simready: expected integer token IDs") }
        let values = ids.dtype == .int32 ? ids : ids.asType(.int64)
        if ((values .< 0) .|| (values .>= vocabSize)).any().item(Bool.self) {
            throw .invalidRequestStructure(details: "simready: token ID outside 0..<\(vocabSize)")
        }
    }

    private static func maskedMean(_ values: MLXArray, mask: MLXArray, maskSum: MLXArray) -> MLXArray {
        MLX.where(maskSum .> Float(0), MLX.sum(values * mask) / MLX.maximum(maskSum, MLXArray(Float(1))), MLXArray(Float(0)))
    }
}

public struct SimReadyScultaAdapterConfig: Sendable, Codable, Equatable {
    public var vocabSize, modelDim: Int
    public var physicsEncoder: SimReadyPhysicsEncoderConfig
    public var normEps: Float

    public init(
        vocabSize: Int = SimReadyScultaTokenizer.vocabSize, modelDim: Int = 64,
        physicsEncoder: SimReadyPhysicsEncoderConfig = SimReadyPhysicsEncoderConfig(), normEps: Float = 1e-5
    ) {
        (self.vocabSize, self.modelDim, self.physicsEncoder, self.normEps) = (vocabSize, modelDim, physicsEncoder, normEps)
    }

    public func validate() throws(BasaltError) {
        guard (2 ... 262_144).contains(vocabSize), (2 ... 4096).contains(modelDim),
              normEps.isFinite, normEps > 0, normEps <= 1e-1 else {
            throw .invalidRequestStructure(details: "simready_adapter: invalid vocabSize, modelDim, or normEps")
        }
        try physicsEncoder.validate()
    }
}

public final class SimReadyScultaAdapter: Module {
    public let config: SimReadyScultaAdapterConfig
    @ModuleInfo(key: "physics_encoder") public var physicsEncoder: SimReadyPhysicsEncoder
    @ModuleInfo(key: "token_embedding") public var tokenEmbedding: Embedding
    @ModuleInfo(key: "cond_proj") public var condProj: Linear
    @ModuleInfo(key: "adapter_norm") public var adapterNorm: LayerNorm
    @ModuleInfo(key: "token_head") public var tokenHead: Linear
    @ModuleInfo(key: "physics_head") public var physicsHead: Linear

    public init(config: SimReadyScultaAdapterConfig = SimReadyScultaAdapterConfig(), seed: UInt64? = nil) throws(BasaltError) {
        try config.validate()
        self.config = config
        self._physicsEncoder.wrappedValue = try SimReadyPhysicsEncoder(config: config.physicsEncoder, seed: seed)
        let l = Self.buildLayers(config: config, seed: seed.map { $0 &+ 1 })
        self._tokenEmbedding.wrappedValue = l.0; self._condProj.wrappedValue = l.1
        self._adapterNorm.wrappedValue = l.2; self._tokenHead.wrappedValue = l.3; self._physicsHead.wrappedValue = l.4
        super.init()
        MLX.eval(self)
    }
}

public struct SimReadyScultaForwardOutput {
    public let conditioning, tokenLogits, predictedLogPhysics: MLXArray
}

extension SimReadyScultaAdapter {
    public func callAsFunction(_ batch: SimReadyScultaBatch) -> SimReadyScultaForwardOutput {
        let cond = physicsEncoder(continuousPhysics: batch.physicsFeatures, semanticCategoryIDs: batch.semanticCategoryIDs)
        let tokEmb = tokenEmbedding(batch.inputTokens.asType(.int32)).asType(.float32)
        let hidden = adapterNorm(MLXNN.silu(tokEmb + condProj(cond).asType(.float32).expandedDimensions(axis: 1))).asType(.float32)
        let mask = MLX.maximum(batch.tokenMask.asType(.float32), MLXArray(Float(0))).expandedDimensions(axis: -1)
        let maskSum = MLX.sum(mask, axis: 1)
        let pooled = MLX.where(maskSum .> Float(0), MLX.sum(hidden * mask, axis: 1) / MLX.maximum(maskSum, MLXArray(Float(1))), MLX.mean(hidden, axis: 1))
        return SimReadyScultaForwardOutput(conditioning: cond, tokenLogits: tokenHead(hidden).asType(.float32), predictedLogPhysics: physicsHead(pooled).asType(.float32))
    }

    public func valueAndGradStep(
        batch: SimReadyScultaBatch, lossConfig: SimReadyPhysicsConsistencyConfig = SimReadyPhysicsConsistencyConfig()
    ) throws(BasaltError) -> (totalLoss: MLXArray, gradients: ModuleParameters) {
        try lossConfig.validate()
        guard batch.inputTokens.ndim == 2, batch.inputTokens.dim(0) >= 1, batch.inputTokens.dim(1) >= 1,
              batch.targetTokens.shape == batch.inputTokens.shape, batch.tokenMask.shape == batch.inputTokens.shape,
              batch.physicsFeatures.shape == [batch.inputTokens.dim(0), SimReadyPhysicsDescriptor.continuousFeatureCount],
              batch.semanticCategoryIDs.shape == [batch.inputTokens.dim(0)], batch.assetHullValidMask.shape == [batch.inputTokens.dim(0)] else {
            throw .invalidRequestStructure(details: "simready_adapter: inconsistent batch tensor shapes")
        }
        try SimReadyPhysicsConsistencyLoss.validateTokenIDs(batch.inputTokens, vocabSize: config.vocabSize)
        try SimReadyPhysicsConsistencyLoss.validateTokenIDs(batch.targetTokens, vocabSize: config.vocabSize)
        try physicsEncoder.validateRawInputs(continuousPhysics: batch.physicsFeatures, semanticCategoryIDs: batch.semanticCategoryIDs)
        let wasTraining = training; train(true); defer { train(wasTraining) }
        let stepFn = MLXNN.valueAndGrad(model: self) { module, _ in
            let fwd = module(batch)
            let x = SimReadyPhysicsConsistencyLoss.Inputs(
                tokenLogits: fwd.tokenLogits, targetTokens: batch.targetTokens, tokenMask: batch.tokenMask,
                predictedLogPhysics: fwd.predictedLogPhysics, physicsFeatures: batch.physicsFeatures, assetMask: batch.assetHullValidMask
            )
            return [SimReadyPhysicsConsistencyLoss.computeCore(x, config: lossConfig).totalLoss]
        }
        let (values, grads) = stepFn(self, [])
        return (values[0], grads)
    }

    private static func buildLayers(config: SimReadyScultaAdapterConfig, seed: UInt64?) -> (Embedding, Linear, LayerNorm, Linear, Linear) {
        let make = {
            (Embedding(embeddingCount: config.vocabSize, dimensions: config.modelDim),
             Linear(config.physicsEncoder.condDim, config.modelDim, bias: true),
             LayerNorm(dimensions: config.modelDim, eps: config.normEps, affine: true, bias: true),
             Linear(config.modelDim, config.vocabSize, bias: true),
             Linear(config.modelDim, SimReadyPhysicsConsistencyLoss.regressionFeatureCount, bias: true))
        }
        return seed.map { withRandomState(MLXRandom.RandomState(seed: $0), body: make) } ?? make()
    }
}
