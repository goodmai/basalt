import Foundation
import Testing
import MLX
import MLXNN
import MLXLMCommon
import MLXVLM
@testable import BasaltCore
@testable import BasaltInference

@Suite("Muse Glimmer 1.5 vision IJ positions and video pooling numerical parity (#1489)", .serialized)
struct MuseGlimmer15ParityTests {
    private static func makeSyncedModels() throws -> (
        config: MuseGlimmerConfiguration,
        stock: MuseGlimmer,
        v1: MuseGlimmerVLM,
        v15: MuseGlimmerVLM,
        v15NoPool: MuseGlimmerVLM
    ) {
        let data = Data(TinyModel.Family.museGlimmer.config.utf8)
        let config = try JSONDecoder.json5().decode(MuseGlimmerConfiguration.self, from: data)
        let stock = MuseGlimmer(config)
        let fixture = try TinyModel.make(.museGlimmer)
        try stock.update(parameters: fixture.parameters(), verify: [.all])
        try stock.prepare()
        eval(stock)

        let rawWeights = Dictionary(uniqueKeysWithValues: stock.parameters().flattened())
        let v1Meta = MuseGlimmerVisionMetadata(useIJPosEncoding: false, videoCompressionRatio: 1)
        let v15Meta = MuseGlimmerVisionMetadata(useIJPosEncoding: true, videoCompressionRatio: 4)
        let v15NoPoolMeta = MuseGlimmerVisionMetadata(useIJPosEncoding: true, videoCompressionRatio: 1)

        func makeBasalt(_ meta: MuseGlimmerVisionMetadata) throws -> MuseGlimmerVLM {
            let model = MuseGlimmerVLM(config, visionMetadata: meta)
            try model.update(parameters: ModuleParameters.unflattened(model.sanitize(weights: rawWeights)), verify: [.all])
            try model.prepare()
            eval(model)
            return model
        }
        return (config, stock, try makeBasalt(v1Meta), try makeBasalt(v15Meta), try makeBasalt(v15NoPoolMeta))
    }

    @Test("MuseGlimmerVisionMetadata validates nested and flat video_compression_ratio without Int.max square overflow")
    func videoCompressionRatioOverflowAndPerfectSquareValidation() throws {
        let nestedValid = try MuseGlimmerVisionMetadata.decodeFlexible(
            from: Data(#"{"vision_config": {"video_compression_ratio": 4}}"#.utf8)
        )
        #expect(nestedValid.videoCompressionRatio == 4 && nestedValid.videoPoolFactor == 2)

        let flatValid = try MuseGlimmerVisionMetadata.decodeFlexible(
            from: Data(#"{"video_compression_ratio": 4}"#.utf8)
        )
        #expect(flatValid.videoCompressionRatio == 4 && flatValid.videoPoolFactor == 2)

        let invalidPayloads = [
            #"{"vision_config": {"video_compression_ratio": 3}}"#,
            #"{"video_compression_ratio": 3}"#,
            "{\"vision_config\": {\"video_compression_ratio\": \(Int.max)}}",
            "{\"video_compression_ratio\": \(Int.max)}",
        ]
        for payload in invalidPayloads {
            #expect(throws: BasaltError.self) {
                _ = try MuseGlimmerVisionMetadata.decodeFlexible(from: Data(payload.utf8))
            }
        }
    }

    @Test("Bilinear position interpolation applies IJ row-major order for 1.5 and legacy XY swap for 1.0 on non-square grids")
    func bilinearPositionOrderingV1VsV15() {
        let side = 32
        let table = (MLXArray(0 ..< Int32(4096)).asType(.float32) / 1000.0).reshaped(side * side, 4)
        let ijValues = MuseGlimmerVisionMath.interpolatedPositions(
            grid: [THW(1, 2, 3)],
            side: side,
            useIJPosEncoding: true
        ) { table[$0] }
        let expectedIJ: [Float] = [
            0.9793334, 0.9803333, 0.9813334, 0.9823334,
            1.0220001, 1.0230000, 1.0240001, 1.0250000,
            1.0646666, 1.0656667, 1.0666666, 1.0676668,
            3.0273333, 3.0283332, 3.0293334, 3.0303335,
            3.0699999, 3.0709999, 3.0720000, 3.0730000,
            3.1126669, 3.1136668, 3.1146665, 3.1156669,
        ]
        let actualIJ = ijValues.reshaped(-1).asArray(Float.self)
        #expect(actualIJ.count == expectedIJ.count)
        for (actual, expected) in zip(actualIJ, expectedIJ) {
            #expect(abs(actual - expected) < 1e-5)
        }

        let xyValues = MuseGlimmerVisionMath.interpolatedPositions(
            grid: [THW(1, 2, 3)],
            side: side,
            useIJPosEncoding: false
        ) { table[$0] }
        let swappedReference = MuseGlimmerVisionMath.interpolatedPositions(
            grid: [THW(1, 3, 2)],
            side: side,
            useIJPosEncoding: true
        ) { table[$0] }
        #expect(abs(xyValues - swappedReference).max().item(Float.self) < 1e-6)
        #expect(abs(ijValues - xyValues).max().item(Float.self) > 0.3)

        let sqIJ = MuseGlimmerVisionMath.interpolatedPositions(
            grid: [THW(1, 4, 4)],
            side: side,
            useIJPosEncoding: true
        ) { table[$0] }
        let sqXY = MuseGlimmerVisionMath.interpolatedPositions(
            grid: [THW(1, 4, 4)],
            side: side,
            useIJPosEncoding: false
        ) { table[$0] }
        #expect(abs(sqIJ - sqXY).max().item(Float.self) < 1e-6)
    }

    @Test("Non-square image preserves Glimmer 1.5 IJ parity with stock VLM and diverges from legacy 1.0 XY ordering")
    func nonSquareImageIJParity() throws {
        let (config, stock, v1, v15, _) = try Self.makeSyncedModels()
        let vCfg = config.visionConfiguration
        let patchDim = vCfg.patchTemporal * 3 * vCfg.patchSize * vCfg.patchSize
        let textHidden = config.textConfiguration.hiddenSize

        let sqGrid = THW(1, 4, 4)
        let sqPixels = MLXArray((0 ..< (sqGrid.product * patchDim)).map { Float(($0 % 23) - 11) * 0.04 }, [sqGrid.product, patchDim])
        let v1Sq = try v1.encodeVision(sqPixels, grid: [sqGrid])
        let v15Sq = try v15.encodeVision(sqPixels, grid: [sqGrid])
        #expect(v1Sq.shape == [4, textHidden] && v15Sq.shape == [4, textHidden])
        #expect(abs(v1Sq.asType(.float32) - v15Sq.asType(.float32)).max().item(Float.self) < 1e-5)

        let rectGrid = THW(1, 2, 4)
        let rectPixels = MLXArray((0 ..< (rectGrid.product * patchDim)).map { Float(($0 % 29) - 14) * 0.05 }, [rectGrid.product, patchDim])
        let v1Rect = try v1.encodeVision(rectPixels, grid: [rectGrid])
        let v15Rect = try v15.encodeVision(rectPixels, grid: [rectGrid])
        #expect(v1Rect.shape == [2, textHidden] && v15Rect.shape == [2, textHidden])
        #expect(abs(v1Rect.asType(.float32) - v15Rect.asType(.float32)).max().item(Float.self) > 1e-4)

        let imgTokens = MLXArray([Int32(3), Int32(config.imageTokenId), Int32(config.imageTokenId), Int32(17)]).reshaped(1, 4)
        let imgInput = LMInput(text: .init(tokens: imgTokens), image: .init(pixels: rectPixels, frames: [rectGrid]))
        let stockImg = try stock.prepare(imgInput, cache: stock.newCache(parameters: nil), state: nil, prefill: .init())
        let v15Img = try v15.prepare(imgInput, cache: v15.newCache(parameters: nil), state: nil, prefill: .init())
        if case .logits(let sOut) = stockImg, case .logits(let bOut) = v15Img {
            #expect(abs(sOut.logits.asType(.float32) - bOut.logits.asType(.float32)).max().item(Float.self) < 1e-5)
        } else {
            Issue.record("expected .logits PrepareResult for non-square image parity")
        }
    }

    @Test("Short video applies Glimmer 1.5 video_compression_ratio=4 spatial pooling to exact reference embeddings and token counts")
    func shortVideoPoolingParity() throws {
        let (config, _, v1, v15, v15NoPool) = try Self.makeSyncedModels()
        let vCfg = config.visionConfiguration
        let patchDim = vCfg.patchTemporal * 3 * vCfg.patchSize * vCfg.patchSize
        let textHidden = config.textConfiguration.hiddenSize

        let videoGrid = THW(2, 4, 8)
        let videoPixels = MLXArray((0 ..< (videoGrid.product * patchDim)).map { Float(($0 % 31) - 15) * 0.03 }, [videoGrid.product, patchDim])
        let v1Video = try v1.encodeVision(videoPixels, grid: [videoGrid], isVideo: true)
        let v15Video = try v15.encodeVision(videoPixels, grid: [videoGrid], isVideo: true)
        #expect(v1Video.shape == [16, textHidden])
        #expect(v15Video.shape == [4, textHidden])

        let towerDtype = v15NoPool.visionTower.patchEmbedder.patchEmbedding.weight.dtype
        let unpooledShuffled = try v15NoPool.visionTower(videoPixels.asType(towerDtype), grid: [videoGrid], isVideo: false)
        let pooledPatches = unpooledShuffled
            .reshaped(videoGrid.t, videoGrid.h / 2, videoGrid.w / 2, vCfg.hiddenSize, 4)
            .asType(.float32)
            .mean(axis: -1)
            .asType(unpooledShuffled.dtype)
        let refShuffled = pooledPatches
            .reshaped(videoGrid.t, videoGrid.h / 4, 2, videoGrid.w / 4, 2, vCfg.hiddenSize)
            .transposed(0, 1, 3, 5, 2, 4)
            .reshaped(4, vCfg.hiddenSize * 4)
        let refProjected = v15.perceptionEmbNorm(v15.visionProjection(v15.visionAdapter(refShuffled)))
        #expect(abs(v15Video.asType(.float32) - refProjected.asType(.float32)).max().item(Float.self) < 1e-5)

        let vidIds: [Int32] = [3] + Array(repeating: Int32(config.videoTokenId), count: 4) + [42]
        let vidInput = LMInput(text: .init(tokens: MLXArray(vidIds).reshaped(1, vidIds.count)), video: .init(pixels: videoPixels, frames: [videoGrid]))
        let vidCache = try v15.newCache(parameters: nil)
        let vidPrepared = try v15.prepare(vidInput, cache: vidCache, state: nil, prefill: .init())
        if case .logits(let out) = vidPrepared {
            #expect(out.logits.dim(1) == 1)
            #expect(vidCache.first?.offset == vidIds.count)
            let allFinite = out.logits.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
            #expect(allFinite)
        } else {
            Issue.record("expected .logits PrepareResult for Glimmer 1.5 short video")
        }

        let wrongCountIds: [Int32] = [3] + Array(repeating: Int32(config.videoTokenId), count: 16) + [42]
        let wrongCountInput = LMInput(text: .init(tokens: MLXArray(wrongCountIds).reshaped(1, wrongCountIds.count)), video: .init(pixels: videoPixels, frames: [videoGrid]))
        #expect(throws: VLMError.self) {
            _ = try v15.prepare(wrongCountInput, cache: v15.newCache(parameters: nil), state: nil, prefill: .init())
        }

        let badVideoGrid = THW(2, 2, 4)
        let badVideoPixels = MLXArray.zeros([badVideoGrid.product, patchDim], dtype: .float32)
        #expect(throws: VLMError.self) {
            _ = try v15.encodeVision(badVideoPixels, grid: [badVideoGrid], isVideo: true)
        }
    }
}

extension MuseGlimmer15ParityTests {
    private static func prepareLogits(_ model: MuseGlimmerVLM, _ input: LMInput) throws -> MLXArray {
        let result = try model.prepare(input, cache: model.newCache(parameters: nil), state: nil, prefill: .init())
        guard case .logits(let output) = result else {
            Issue.record("expected .logits PrepareResult")
            return MLXArray.zeros([0])
        }
        return output.logits.asType(.float32)
    }

    @Test("Batched prepare scatters row-0-only and row-1-only placeholders independently and preserves text-only batch parity (#1602)")
    func batchedRowAwareScatterAndTextOnlyBatchParity() throws {
        let (config, _, _, v15, _) = try Self.makeSyncedModels()
        let vCfg = config.visionConfiguration
        let patchDim = vCfg.patchTemporal * 3 * vCfg.patchSize * vCfg.patchSize
        let grid = THW(1, 2, 2)
        let pixels = MLXArray((0 ..< (grid.product * patchDim)).map { Float(($0 % 19) - 9) * 0.05 }, [grid.product, patchDim])
        let image = LMInput.ProcessedImage(pixels: pixels, frames: [grid])
        let imgId = Int32(config.imageTokenId)

        let mmRow: [Int32] = [3, imgId, 17, 42]
        let textRowA: [Int32] = [5, 11, 19, 23]
        let textRowB: [Int32] = [7, 13, 29, 31]

        let refMM = try Self.prepareLogits(v15, LMInput(text: .init(tokens: MLXArray(mmRow).reshaped(1, 4)), image: image))
        let refTextA = try Self.prepareLogits(v15, LMInput(text: .init(tokens: MLXArray(textRowA).reshaped(1, 4))))
        let refTextB = try Self.prepareLogits(v15, LMInput(text: .init(tokens: MLXArray(textRowB).reshaped(1, 4))))

        let row0Out = try Self.prepareLogits(v15, LMInput(text: .init(tokens: MLXArray(mmRow + textRowA).reshaped(2, 4)), image: image))
        #expect(row0Out.shape == [2, 1, config.vocabularySize])
        #expect(abs(row0Out[0 ..< 1] - refMM).max().item(Float.self) < 1e-5)
        #expect(abs(row0Out[1 ..< 2] - refTextA).max().item(Float.self) < 1e-5)

        let row1Out = try Self.prepareLogits(v15, LMInput(text: .init(tokens: MLXArray(textRowA + mmRow).reshaped(2, 4)), image: image))
        #expect(row1Out.shape == [2, 1, config.vocabularySize])
        #expect(abs(row1Out[0 ..< 1] - refTextA).max().item(Float.self) < 1e-5)
        #expect(abs(row1Out[1 ..< 2] - refMM).max().item(Float.self) < 1e-5)

        let textBatchOut = try Self.prepareLogits(v15, LMInput(text: .init(tokens: MLXArray(textRowA + textRowB).reshaped(2, 4))))
        #expect(textBatchOut.shape == [2, 1, config.vocabularySize])
        #expect(abs(textBatchOut[0 ..< 1] - refTextA).max().item(Float.self) < 1e-5)
        #expect(abs(textBatchOut[1 ..< 2] - refTextB).max().item(Float.self) < 1e-5)
    }

    @Test("encodeVision preflights pixel rows, negative time, overflow and empty grids before MLX evaluation (#1602)")
    func visionPreflightRejectsInvalidInputsBeforeMLX() throws {
        let (config, _, _, v15, _) = try Self.makeSyncedModels()
        let vCfg = config.visionConfiguration
        let patchDim = vCfg.patchTemporal * 3 * vCfg.patchSize * vCfg.patchSize

        let invalidCases: [(MLXArray, [THW])] = [
            (MLXArray.zeros([1, patchDim], dtype: .float32), [THW(1, 2, 2)]),
            (MLXArray.zeros([8, patchDim], dtype: .float32), [THW(1, 2, 2)]),
            (MLXArray.zeros([4, patchDim], dtype: .float32), [THW(-1, 2, 2)]),
            (MLXArray.zeros([4, patchDim], dtype: .float32), [THW(Int.max, 2, 2)]),
            (MLXArray.zeros([4, patchDim], dtype: .float32), [THW(Int.max / 4, 2, 2), THW(Int.max / 4, 2, 2)]),
            (MLXArray.zeros([0, patchDim], dtype: .float32), []),
            (MLXArray.zeros([1, 4, patchDim], dtype: .float32), [THW(1, 2, 2)]),
            (MLXArray.zeros([4, patchDim + 1], dtype: .float32), [THW(1, 2, 2)]),
        ]
        for (pixels, grid) in invalidCases {
            #expect(throws: VLMError.self) {
                _ = try v15.encodeVision(pixels, grid: grid)
            }
        }
    }

    @Test("Mixed-media prepare rejects stray placeholders without mutating cache offset and splices valid image+video inputs (#1602)")
    func mixedMediaPlaceholderValidationAndCachePreservation() throws {
        let (config, _, _, v15, _) = try Self.makeSyncedModels()
        let vCfg = config.visionConfiguration
        let patchDim = vCfg.patchTemporal * 3 * vCfg.patchSize * vCfg.patchSize
        let imgGrid = THW(1, 2, 4)
        let imgPixels = MLXArray((0 ..< (imgGrid.product * patchDim)).map { Float(($0 % 23) - 11) * 0.04 }, [imgGrid.product, patchDim])
        let vidGrid = THW(2, 4, 8)
        let vidPixels = MLXArray((0 ..< (vidGrid.product * patchDim)).map { Float(($0 % 31) - 15) * 0.03 }, [vidGrid.product, patchDim])
        let imgId = Int32(config.imageTokenId)
        let vidId = Int32(config.videoTokenId)

        let cacheA = try v15.newCache(parameters: nil)
        _ = try v15.prepare(LMInput(text: .init(tokens: MLXArray([Int32(5), Int32(9)]).reshaped(1, 2))), cache: cacheA, state: nil, prefill: .init())
        #expect(cacheA.first?.offset == 2)
        let missingVidInput = LMInput(
            text: .init(tokens: MLXArray([Int32(3), imgId, imgId, vidId, Int32(17)]).reshaped(1, 5)),
            image: .init(pixels: imgPixels, frames: [imgGrid])
        )
        #expect(throws: VLMError.self) {
            _ = try v15.prepare(missingVidInput, cache: cacheA, state: nil, prefill: .init())
        }
        #expect(cacheA.first?.offset == 2)

        let cacheB = try v15.newCache(parameters: nil)
        let missingImgInput = LMInput(
            text: .init(tokens: MLXArray([Int32(3), imgId, vidId, vidId, vidId, vidId, Int32(17)]).reshaped(1, 7)),
            video: .init(pixels: vidPixels, frames: [vidGrid])
        )
        #expect(throws: VLMError.self) {
            _ = try v15.prepare(missingImgInput, cache: cacheB, state: nil, prefill: .init())
        }
        #expect(cacheB.first?.offset == 0)

        let mixedIds: [Int32] = [3, imgId, imgId, 11, vidId, vidId, vidId, vidId, 42]
        let mixedTokens = MLXArray(mixedIds).reshaped(1, mixedIds.count)
        let mixedInput = LMInput(
            text: .init(tokens: mixedTokens),
            image: .init(pixels: imgPixels, frames: [imgGrid]),
            video: .init(pixels: vidPixels, frames: [vidGrid])
        )
        let mixedCache = try v15.newCache(parameters: nil)
        let prepared = try v15.prepare(mixedInput, cache: mixedCache, state: nil, prefill: .init())
        guard case .logits(let out) = prepared else {
            Issue.record("expected .logits PrepareResult for mixed image+video input")
            return
        }
        #expect(out.logits.shape == [1, 1, config.vocabularySize])
        #expect(mixedCache.first?.offset == mixedIds.count)
        let mixedFinite = out.logits.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
        #expect(mixedFinite)

        let imgFeat = try v15.encodeVision(imgPixels, grid: [imgGrid], isVideo: false)
        let vidFeat = try v15.encodeVision(vidPixels, grid: [vidGrid], isVideo: true)
        let textEmbeds = v15.languageModel.model.embedNorm(v15.languageModel.model.embedTokens(mixedTokens))
        let refEmbeds = concatenated([
            textEmbeds[0..., 0 ..< 1, 0...],
            imgFeat.asType(textEmbeds.dtype).expandedDimensions(axis: 0),
            textEmbeds[0..., 3 ..< 4, 0...],
            vidFeat.asType(textEmbeds.dtype).expandedDimensions(axis: 0),
            textEmbeds[0..., 8 ..< 9, 0...],
        ], axis: 1)
        let refLogits = v15.languageModel.forward(inputs: nil, cache: nil, inputEmbedding: refEmbeds)[0..., 8..., 0...]
        #expect(abs(out.logits.asType(.float32) - refLogits.asType(.float32)).max().item(Float.self) < 1e-5)
    }
}
