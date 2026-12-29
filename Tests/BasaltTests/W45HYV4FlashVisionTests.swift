import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

private enum W45HYV4FlashVisionFixtures {
    static func tinyConfig() -> HYV4FlashVisionConfig {
        HYV4FlashVisionConfig {
            $0.hiddenSize = 32
            $0.intermediateSize = 64
            $0.numHiddenLayers = 2
            $0.numAttentionHeads = 4
            $0.patchSize = 4
            $0.spatialMergeSize = 2
            $0.minResolution = 16
            $0.maxResolution = 64
        }
    }

    static func makeSeededTower(
        config: HYV4FlashVisionConfig = tinyConfig(),
        textHiddenSize: Int = 48,
        seed: UInt64 = 45701
    ) throws -> HYV4FlashVisionTower {
        try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let tower = HYV4FlashVisionTower(visionConfig: config, textHiddenSize: textHiddenSize)
            let newline = MLXArray(0 ..< textHiddenSize).asType(.float32) * Float(0.05) + Float(1.25)
            try tower.update(
                parameters: ModuleParameters.unflattened(["perceive.image_newline": newline]),
                verify: [.noUnusedKeys]
            )
            eval(tower)
            return tower
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }
}

@Suite("W45HYV4FlashVisionTests", .serialized)
struct W45HYV4FlashVisionTests {
    @Test("AnyRes planner handles square, small, oversized, ultra-wide, and tall images with 32px alignment")
    func anyResPlannerSquareWideAndTall() throws {
        let config = HYV4FlashVisionConfig()
        let unit = config.patchSize * config.spatialMergeSize

        let square = try HYV4FlashAnyResPlanner.plan(imageWidth: 1024, imageHeight: 1024, config: config)
        #expect(square.height == 1024 && square.width == 1024)
        #expect(square.patchRows == 64 && square.patchCols == 64)
        #expect(square.mergedRows == 32 && square.mergedCols == 32)
        #expect(square.visualTokenCount == 32 * 33)

        let small = try HYV4FlashAnyResPlanner.plan(imageWidth: 256, imageHeight: 256, config: config)
        #expect(small.height == 512 && small.width == 512)
        #expect(small.visualTokenCount == 16 * 17)

        let huge = try HYV4FlashAnyResPlanner.plan(imageWidth: 4096, imageHeight: 4096, config: config)
        #expect(huge.height == 2048 && huge.width == 2048)
        #expect(huge.visualTokenCount == 64 * 65)

        let ultraWide = try HYV4FlashAnyResPlanner.plan(imageWidth: 4096, imageHeight: 512, config: config)
        #expect(ultraWide.width == 2048 && ultraWide.height == 256)
        #expect(ultraWide.width % unit == 0 && ultraWide.height % unit == 0)
        #expect(ultraWide.width > ultraWide.height)
        #expect(ultraWide.visualTokenCount == ultraWide.mergedRows * (ultraWide.mergedCols + 1))

        let tall = try HYV4FlashAnyResPlanner.plan(imageWidth: 512, imageHeight: 4096, config: config)
        #expect(tall.height == 2048 && tall.width == 256)
        #expect(tall.width % unit == 0 && tall.height % unit == 0)
        #expect(tall.height > tall.width)
        #expect(tall.visualTokenCount == tall.mergedRows * (tall.mergedCols + 1))

        let unaligned = try HYV4FlashAnyResPlanner.plan(imageWidth: 1000, imageHeight: 750, config: config)
        #expect(unaligned.width % unit == 0 && unaligned.height % unit == 0)
        #expect(max(unaligned.width, unaligned.height) >= config.minResolution)
        #expect(max(unaligned.width, unaligned.height) <= config.maxResolution)
        let plannedRatio = Double(unaligned.width) / Double(unaligned.height)
        #expect(abs(plannedRatio - (1000.0 / 750.0)) < 0.1)
    }

    @Test("AnyRes planner rejects zero, negative, oversized, and degenerate aspect-ratio inputs (DJ-16)")
    func anyResPlannerRejectsInvalidDimensions() {
        let config = HYV4FlashVisionConfig()
        let invalidInputs: [(Int, Int)] = [
            (0, 512),
            (512, 0),
            (0, 0),
            (-1, 512),
            (512, -1),
            (-128, -256),
            (100_000, 512),
            (5000, 1),
            (1, 5000),
        ]
        for (width, height) in invalidInputs {
            #expect(throws: BasaltError.self) {
                _ = try HYV4FlashAnyResPlanner.plan(imageWidth: width, imageHeight: height, config: config)
            }
        }
        let brokenConfig = HYV4FlashVisionConfig {
            $0.minResolution = 1024
            $0.maxResolution = 512
        }
        #expect(throws: BasaltError.self) {
            _ = try HYV4FlashAnyResPlanner.plan(imageWidth: 512, imageHeight: 512, config: brokenConfig)
        }
    }

    @Test("AnyRes imageTokenSequence emits exact start, row-wise image tokens with newline, and end")
    func anyResImageTokenSequenceLayout() throws {
        let config = W45HYV4FlashVisionFixtures.tinyConfig()
        let grid = try HYV4FlashAnyResPlanner.plan(imageWidth: 24, imageHeight: 16, config: config)
        #expect(grid.mergedRows == 2 && grid.mergedCols == 3)
        #expect(grid.visualTokenCount == 8)

        let sequence = HYV4FlashAnyResPlanner.imageTokenSequence(for: grid, config: config)
        #expect(sequence.count == 2 + grid.visualTokenCount)
        #expect(sequence.first == Int32(config.imageStartTokenId))
        #expect(sequence.last == Int32(config.imageEndTokenId))

        let start = Int32(config.imageStartTokenId)
        let img = Int32(config.imageTokenId)
        let nl = Int32(config.imageNewlineTokenId)
        let end = Int32(config.imageEndTokenId)
        let expected: [Int32] = [start, img, img, img, nl, img, img, img, nl, end]
        #expect(sequence == expected)
    }

    @Test("sanitizeVisionWeights transposes OIHW patch_embedding to OHWI (DJ-18) and remaps vit keys")
    func sanitizeVisionWeightsDJ18TranspositionAndKeyRemap() throws {
        let config = W45HYV4FlashVisionFixtures.tinyConfig()
        let cOut = config.hiddenSize
        let patch = config.patchSize
        let merged = cOut * 4
        var rawValues = [Float](repeating: 0, count: cOut * 3 * patch * patch)
        for co in 0 ..< cOut {
            for ci in 0 ..< 3 {
                for kh in 0 ..< patch {
                    for kw in 0 ..< patch {
                        rawValues[((co * 3 + ci) * patch + kh) * patch + kw] = Float(co * 1000 + ci * 100 + kh * 10 + kw)
                    }
                }
            }
        }
        let expectedPatchShape = [cOut, patch, patch, 3]
        let rawWeights: [String: MLXArray] = [
            "vit.embeddings.patch_embedding.weight": MLXArray(rawValues, [cOut, 3, patch, patch]),
            "vit.embeddings.position_embedding.weight": MLXArray.ones([257, cOut]),
            "vit.layers.0.self_attn.q_proj.weight": MLXArray.ones([cOut, cOut]),
            "vit.perceive.proj.0.weight": MLXArray(0 ..< (merged * merged)).asType(.float32).reshaped(merged, cOut, 2, 2),
            "vit.perceive.proj.2.weight": MLXArray(0 ..< (48 * merged)).asType(.float32).reshaped(48, merged, 1, 1),
            "vit.perceive.norm.weight": MLXArray.ones([cOut]),
            "vit.perceive.image_newline": MLXArray.zeros([48]),
            "model.layers.0.self_attn.q_a_proj.weight": MLXArray.ones([8, 8]),
        ]

        let sanitized = HYV4FlashVisionTower.sanitizeVisionWeights(rawWeights, expectedPatchShape: expectedPatchShape)
        let ohwi = try #require(sanitized["vit.patch_embedding.weight"])
        eval(ohwi)
        #expect(ohwi.shape == expectedPatchShape)
        let flatOhwi = ohwi.asArray(Float.self)
        for co in [0, cOut - 1] {
            for kh in 0 ..< patch {
                for kw in 0 ..< patch {
                    for ci in 0 ..< 3 {
                        let idx = ((co * patch + kh) * patch + kw) * 3 + ci
                        #expect(flatOhwi[idx] == Float(co * 1000 + ci * 100 + kh * 10 + kw))
                    }
                }
            }
        }

        let idempotent = HYV4FlashVisionTower.sanitizeVisionWeights(sanitized, expectedPatchShape: expectedPatchShape)
        #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(try #require(idempotent["vit.patch_embedding.weight"]), ohwi) == 0)
        #expect(idempotent["vit.position_embedding.weight"]?.shape == [257, cOut])
        #expect(sanitized["vit.blocks.0.self_attn.q_proj.weight"] != nil)
        #expect(sanitized["vit.perceive.proj_0.weight"]?.shape == [merged, merged])
        #expect(sanitized["vit.perceive.proj_1.weight"]?.shape == [48, merged])
        #expect(sanitized["vit.perceive.norm.weight"] != nil && sanitized["vit.perceive.image_newline"] != nil)
        #expect(sanitized["model.layers.0.self_attn.q_a_proj.weight"] != nil)

        let proj1Mapped = HYV4FlashVisionTower.sanitizeVisionWeights(
            ["vit.perceive.proj.1.weight": MLXArray.ones([48, 48])],
            expectedPatchShape: expectedPatchShape
        )
        #expect(proj1Mapped["vit.perceive.proj_1.weight"]?.shape == [48, 48])
    }
}

extension W45HYV4FlashVisionTests {
    @Test("sanitizeVisionWeights round-trips a complete HYV4FlashVisionTower checkpoint with exact forward parity")
    func sanitizeVisionWeightsFullTowerRoundTrip() throws {
        let config = W45HYV4FlashVisionFixtures.tinyConfig()
        let expectedPatchShape = [config.hiddenSize, config.patchSize, config.patchSize, 3]
        let reference = try W45HYV4FlashVisionFixtures.makeSeededTower(config: config, textHiddenSize: 48, seed: 45702)
        var checkpoint: [String: MLXArray] = [:]
        for (key, value) in reference.parameters().flattened() {
            if key == "patch_embedding.weight" {
                checkpoint["vit.embeddings.patch_embedding.weight"] = value.transposed(0, 3, 1, 2)
            } else if key == "patch_embedding.bias" || key == "position_embedding.weight" {
                checkpoint["vit.embeddings." + key] = value
            } else if key.hasPrefix("blocks.") {
                checkpoint["vit.layers." + key.dropFirst("blocks.".count)] = value
            } else if key == "perceive.proj_0.weight" {
                checkpoint["vit.perceive.proj.0.weight"] = value.reshaped(128, 2, 2, 32).transposed(0, 3, 1, 2)
            } else if key == "perceive.proj_1.weight" {
                checkpoint["vit.perceive.proj.2.weight"] = value.reshaped(48, 128, 1, 1)
            } else if key == "perceive.proj_0.bias" || key == "perceive.proj_1.bias" {
                checkpoint[key == "perceive.proj_0.bias" ? "vit.perceive.proj.0.bias" : "vit.perceive.proj.2.bias"] = value
            } else {
                checkpoint["vit." + key] = value
            }
        }
        #expect(checkpoint.count == 9 + 16 * config.numHiddenLayers)
        #expect(checkpoint["vit.perceive.norm.bias"] == nil)
        #expect(checkpoint["vit.perceive.proj.0.bias"]?.shape == [128])
        let cleaned = HYV4FlashVisionTower.sanitizeVisionWeights(checkpoint, expectedPatchShape: expectedPatchShape)
        var stripped: [String: MLXArray] = [:]
        for (key, value) in cleaned where key.hasPrefix("vit.") {
            stripped[String(key.dropFirst("vit.".count))] = value
        }
        let restored = HYV4FlashVisionTower(visionConfig: config, textHiddenSize: 48)
        try restored.update(parameters: ModuleParameters.unflattened(stripped), verify: [.all])
        eval(restored)

        let probeImg = withRandomState(MLXRandom.RandomState(seed: 45703)) {
            MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.25)
        }
        let refOut = reference(probeImg)
        let restoredOut = restored(probeImg)
        eval(refOut, restoredOut)
        #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(refOut, restoredOut) < 1e-5)
    }

    @Test("Vision tower inserts image_newline per merged row with exact token count and NHWC/NCHW parity")
    func visionTowerImageNewlineCountAndLayoutParity() throws {
        let config = W45HYV4FlashVisionFixtures.tinyConfig()
        let textDim = 48
        let tower = try W45HYV4FlashVisionFixtures.makeSeededTower(config: config, textHiddenSize: textDim, seed: 45704)
        let (nhwc, oddImg) = withRandomState(MLXRandom.RandomState(seed: 45705)) {
            (
                MLXRandom.normal([1, 16, 24, 3], dtype: .float32) * Float(0.3),
                MLXRandom.normal([1, 12, 12, 3], dtype: .float32) * Float(0.2)
            )
        }
        let nchw = nhwc.transposed(0, 3, 1, 2)
        let outNHWC = tower(nhwc)
        let outNCHW = tower(nchw)
        let outWithTHW = tower(nhwc, gridTHW: [(1, 4, 6)])
        let oddGridOut = tower(oddImg)
        eval(outNHWC, outNCHW, outWithTHW, oddGridOut)

        let mergedRows = 2
        let mergedCols = 3
        let expectedTokens = mergedRows * (mergedCols + 1)
        #expect(outNHWC.shape == [1, expectedTokens, textDim])
        #expect(all(isFinite(outNHWC)).item(Bool.self))
        #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(outNHWC, outNCHW) < 1e-5)
        #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(outNHWC, outWithTHW) < 1e-5)
        #expect(oddGridOut.shape == [1, 2 * (2 + 1), textDim])

        for row in 0 ..< mergedRows {
            let newlineIdx = row * (mergedCols + 1) + mergedCols
            let rowEndToken = outNHWC[0, newlineIdx, 0...]
            #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(rowEndToken, tower.perceive.imageNewline) < 1e-5)
            let patchToken = outNHWC[0, row * (mergedCols + 1), 0...]
            #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(patchToken, tower.perceive.imageNewline) > 1e-3)
        }
    }

    @Test("Vision tower satisfies DJ-21 image sensitivity and FP32 2D RoPE norm preservation")
    func visionTowerImageSensitivityDJ21() throws {
        let config = W45HYV4FlashVisionFixtures.tinyConfig()
        let textDim = 48
        let tower = try W45HYV4FlashVisionFixtures.makeSeededTower(config: config, textHiddenSize: textDim, seed: 45706)
        let (imageA, imageB) = withRandomState(MLXRandom.RandomState(seed: 45707)) {
            (
                MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.5) + Float(0.75),
                MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.5) - Float(0.75)
            )
        }
        let outA = tower(imageA)
        let outB = tower(imageB)
        eval(outA, outB)

        #expect(outA.shape == [1, 6, textDim] && outB.shape == [1, 6, textDim])
        #expect(all(isFinite(outA)).item(Bool.self) && all(isFinite(outB)).item(Bool.self))
        #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(outA, outB) > 1e-3)

        let rope = HYV4FlashVisionRoPE2D(headDim: 8, ropeTheta: config.ropeTheta)
        let (cos, sin) = rope.sinCos(rows: 4, cols: 4)
        let query = withRandomState(MLXRandom.RandomState(seed: 45708)) {
            MLXRandom.normal([1, 4, 16, 8], dtype: .bfloat16)
        }
        let rotated = HYV4FlashVisionRoPE2D.apply(query, cos: cos, sin: sin)
        let normBefore = sqrt((query.asType(.float32) * query.asType(.float32)).sum(axis: -1))
        let normAfter = sqrt((rotated.asType(.float32) * rotated.asType(.float32)).sum(axis: -1))
        eval(rotated, normBefore, normAfter)
        #expect(rotated.dtype == .bfloat16)
        #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(normBefore, normAfter) < 5e-2)
        #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(query, rotated) > 1e-2)
    }
}

extension W45HYV4FlashVisionTests {
    @Test("Learned positions skip CLS and match half-pixel bilinear interpolation at non-square resolutions")
    func learnedPositionsMatchReference() throws {
        var config = W45HYV4FlashVisionFixtures.tinyConfig()
        config.maxResolution = 8
        config.minResolution = 8
        let tower = HYV4FlashVisionTower(visionConfig: config, textHiddenSize: 48)
        let samples = MLXArray([Float(999), 1, 2, 3, 5]).reshaped(5, 1)
        let table = MLX.broadcast(samples, to: [5, config.hiddenSize])
        try tower.update(parameters: ModuleParameters.unflattened(["position_embedding.weight": table]), verify: [.noUnusedKeys])
        let expected = MLXArray([
            Float(1), 1.23170733, 1.71951222, 2,
            1.93548381, 2.27557039, 2.99154210, 3.40322566,
            3, 3.46341467, 4.43902397, 5
        ])
        let actual = tower.patchPositions(rows: 3, cols: 4)
        #expect(actual.shape == [1, 12, 32])
        #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(actual[0, 0..., 0], expected) < 1e-6)
        let native = tower.patchPositions(rows: 2, cols: 2)
        #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(native[0], table[1...]) == 0)
    }

    @Test("Tiny HYV4Flash merger matches biasless RMS and both stock stride and pointwise convolutions")
    func perceiveMatchesConvolutions() throws {
        let model = try #require(try TinyModel.make(.hyV4Flash) as? HYV4FlashModel)
        let tower = try #require(model.vit)
        let merger = tower.perceive
        let config = tower.visionConfig
        let dim = config.hiddenSize
        let out = merger.textHiddenSize
        let merged = dim * 4
        try #require(config.spatialMergeSize == 2 && merger.proj0.weight.shape == [merged, merged])
        try #require(merger.proj1.weight.shape == [out, merged])
        let b0 = try #require(merger.proj0.bias)
        let b1 = try #require(merger.proj1.bias)
        let x = MLX.sin(MLXArray(0 ..< (4 * 6 * dim)).asType(.float32) / Float(17)).reshaped(1, 4, 6, dim)
        let normalized = x * rsqrt((x * x).mean(axis: -1, keepDims: true) + config.layerNormEps) * merger.norm.weight
        let w0 = merger.proj0.weight.reshaped(merged, 2, 2, dim)
        let w1 = merger.proj1.weight.reshaped(out, 1, 1, merged)
        let hidden = MLXNN.gelu(MLX.conv2d(normalized, w0, stride: 2) + b0)
        let patches = MLX.conv2d(hidden, w1) + b1
        let newline = MLX.broadcast(merger.imageNewline, to: [1, 2, 1, out])
        let reference = MLX.concatenated([patches, newline], axis: 2).reshaped(1, 8, out)
        let result = merger(x.reshaped(1, 24, dim), patchRows: 4, patchCols: 6)
        #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(result, reference) < 1e-5)
    }

    @Test("HYV4Flash uses learned positions by default and rotates only when use_2d_rope is explicit")
    func rotationsAreOptIn() throws {
        let defaults = try JSONDecoder().decode(HYV4FlashVisionConfig.self, from: Data(#"{"rope_2d_theta":10000}"#.utf8))
        let enabled = try JSONDecoder().decode(HYV4FlashVisionConfig.self, from: Data(#"{"use_2d_rope":true}"#.utf8))
        #expect(!defaults.use2DRoPE && enabled.use2DRoPE)
        #expect(defaults.positionEdge == 128 && defaults.layerNormEps == 1e-5)
        var config = W45HYV4FlashVisionFixtures.tinyConfig()
        let plain = try W45HYV4FlashVisionFixtures.makeSeededTower(config: config)
        config.use2DRoPE = enabled.use2DRoPE
        let rotated = try W45HYV4FlashVisionFixtures.makeSeededTower(config: config)
        let x = MLX.sin(MLXArray(0 ..< 768).asType(.float32)).reshaped(1, 16, 16, 3)
        let initial = plain.patchEmbedding(x).reshaped(1, 16, 32) + plain.patchPositions(rows: 4, cols: 4)
        let states = plain.blocks.reduce(initial) { $1($0, rotation: nil) }
        let reference = plain.perceive(states, patchRows: 4, patchCols: 4)
        #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(plain(x), reference) < 1e-5)
        #expect(W45HYV4FlashVisionFixtures.maxAbsDiff(rotated(x), reference) > 1e-4)
    }
}

extension W45HYV4FlashVisionTests {
    @Test("Reject invalid image grids before computing the positional table or merged projection size")
    func malformedGeometryRejected() throws {
        let data = Data(TinyModel.Family.hyV4FlashConfig.utf8)
        let base = try HYV4FlashConfiguration.decodeFlexible(from: data)
        let original = try #require(base.visionConfig)
        for key in [\HYV4FlashVisionConfig.maxResolution, \.patchSize, \.spatialMergeSize, \.hiddenSize] {
            var broken = base
            var vision = original
            vision[keyPath: key] = Int.max
            broken.visionConfig = vision
            #expect(throws: BasaltError.self) {
                _ = try broken.validated()
            }
        }
    }
}
