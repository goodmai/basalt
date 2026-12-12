import BasaltCore
import Foundation
import MLX
import MLXNN
import Tokenizers

public actor Flux3KleinSynthesizer: ImageStepRunner {
    struct ActiveSession {
        let request: ImageGenerationRequest
        let scheduler: Flux3FlowMapScheduler
        let seed: UInt64
        let epoch: Int
        let wantsAlpha: Bool
        var state: MLXArray
        let latentHeight: Int
        let latentWidth: Int
        let imgIDs: MLXArray
        let condTokens: MLXArray
        let condIDsText: MLXArray
        let condVec: MLXArray
        let uncondTokens: MLXArray?
        let uncondIDsText: MLXArray?
        let refHiddenStates: MLXArray?
        let refIDs: MLXArray?
        let primaryRefImage: MLXArray?
        let pixelMask: MLXArray?
    }

    public nonisolated let modelIdentifier: String
    public nonisolated let descriptor: ImageModelDescriptor
    public nonisolated let configuration: Flux3KleinConfiguration
    package nonisolated let strictLoadReport: ImageStrictLoadReport?
    package nonisolated let loadedRealVAE: Bool
    let tokenizer: DiffusionPromptTokenizer
    private let tokenizerDirectory: URL?
    private var upstreamTokenizer: (any Tokenizers.Tokenizer)?
    private let sharedTextEmbedder: (@Sendable (String) async throws -> [Float])?
    private var model: Flux3KleinModel?
    private var textEncoder: Flux3KleinQwen3TextEncoder?
    private var vae: DiffusionAutoencoderKL?
    private var vaeLatentNorm: Flux3KleinVAELatentNorm?
    private var sessions: [Int: ActiveSession] = [:]
    private var nextSessionID = 0
    private var epoch = 0

    package nonisolated var hasLoadedTokenizers: Bool {
        tokenizer.hasLoadedVocabulary || hasTokenizerJSON(in: tokenizerDirectory)
    }

    package var hasLoadedTextEncoder: Bool {
        textEncoder != nil
    }

    package init(
        descriptor: ImageModelDescriptor = .flux3Klein(),
        configuration: Flux3KleinConfiguration = Flux3KleinConfiguration {
            $0.inChannels = 64
            $0.condInChannels = 64
            $0.numLayers = 1
            $0.numSingleLayers = 2
            $0.attentionHeadDim = 16
            $0.numAttentionHeads = 4
            $0.jointAttentionDim = 64
            $0.timestepChannels = 16
            $0.axesDimsRope = [4, 4, 4, 4]
        },
        sharedTextEmbedder: (@Sendable (String) async throws -> [Float])? = nil,
        tokenizer: DiffusionPromptTokenizer? = nil
    ) {
        self.modelIdentifier = descriptor.id
        self.descriptor = descriptor
        self.configuration = configuration
        self.strictLoadReport = nil
        self.loadedRealVAE = false
        self.tokenizer = tokenizer ?? DiffusionPromptTokenizer(vocabSize: 320)
        self.tokenizerDirectory = nil
        self.upstreamTokenizer = nil
        self.sharedTextEmbedder = sharedTextEmbedder
        let latCh = max(4, configuration.inChannels / 4)
        let built = withRandomState(MLXRandom.RandomState(seed: 1259)) {
            (
                Flux3KleinModel(configuration),
                DiffusionAutoencoderKL(DiffusionVAEConfig.tiny(latentChannels: latCh, decoderChannels: 24))
            )
        }
        eval(built.0, built.1)
        self.model = built.0
        self.textEncoder = nil
        self.vae = built.1
        self.vaeLatentNorm = nil
    }

    public init(
        directory: URL,
        identifier: String,
        sharedTextEmbedder: (@Sendable (String) async throws -> [Float])? = nil,
        externalDecoderDirectory: URL? = nil,
        requireStrictTokenizers: Bool = false
    ) throws(BasaltError) {
        let cfg = try Flux3KleinConfiguration.load(from: directory)
        let (loadedModel, report) = try Flux3KleinLoader.loadTransformer(directory: directory, config: cfg)
        let loadedTextEncoder = try Flux3KleinTextEncoderLoader.loadIfPresent(in: directory)
        let (builtVAE, loadedNorm, isRealVAE) = try Flux3KleinVAELoader.loadVAEIfPresent(
            directory: directory,
            externalDecoderDirectory: externalDecoderDirectory,
            modelConfig: cfg
        )
        let tok: DiffusionPromptTokenizer
        if requireStrictTokenizers {
            tok = try DiffusionPromptTokenizer.loadStrict(
                in: directory,
                subdirectories: ["tokenizer", "text_encoder"],
                fallbackVocabSize: 151_936
            )
        } else {
            tok = DiffusionPromptTokenizer.load(
                in: directory,
                subdirectories: ["tokenizer", "text_encoder"],
                fallbackVocabSize: 151_936
            )
        }
        self.modelIdentifier = identifier
        self.descriptor = ImageModelDescriptor.detect(identifier: identifier)
        self.configuration = cfg
        self.strictLoadReport = report
        self.loadedRealVAE = isRealVAE
        self.tokenizer = tok
        self.tokenizerDirectory = Self.resolveTokenizerDirectory(in: directory)
        self.upstreamTokenizer = nil
        self.sharedTextEmbedder = sharedTextEmbedder
        self.model = loadedModel
        self.textEncoder = loadedTextEncoder
        self.vae = builtVAE
        self.vaeLatentNorm = loadedNorm
    }

    package func warmUpstreamTokenizerIfPresent() async {
        guard upstreamTokenizer == nil, let tokDir = tokenizerDirectory else { return }
        if let loaded = try? await MLXInferenceEngine.upstreamTokenizer(at: tokDir) {
            upstreamTokenizer = loaded
        }
    }

    public func unload() async {
        epoch &+= 1
        sessions.removeAll()
        model = nil
        textEncoder = nil
        vae = nil
        vaeLatentNorm = nil
        upstreamTokenizer = nil
        Memory.clearCache()
    }

    public func generate(_ request: ImageGenerationRequest) async throws -> AsyncThrowingStream<ImageGenerationEvent, any Error> {
        try request.validate()
        guard model != nil, vae != nil else { throw BasaltError.modelNotLoaded }
        let capturedEpoch = epoch
        let vectors = try await ImageRunnerCore.resolveOptionalSharedVectors(
            request: request,
            sharedEmbedder: sharedTextEmbedder
        )
        guard model != nil, vae != nil, epoch == capturedEpoch else { throw BasaltError.modelNotLoaded }
        return ImageRunnerCore.makeGenerationStream(
            runner: self,
            request: request,
            promptVectors: vectors,
            expectedEpoch: capturedEpoch
        )
    }

    package func predictVelocityOnce(_ request: Flux3ForwardRequest) throws(BasaltError) -> MLXArray {
        guard let model else { throw .modelNotLoaded }
        let vel = model.predictVelocity(request)
        eval(vel)
        return vel
    }

    private nonisolated func hasTokenizerJSON(in dir: URL?) -> Bool {
        guard let dir else { return false }
        return ImageStrictWeightLoader.isRegularFile(dir.appending(component: "tokenizer.json"))
    }
}

extension Flux3KleinSynthesizer {
    func beginCandidateSession(
        request: ImageGenerationRequest,
        promptVectors: PromptVectorPair,
        seed: UInt64,
        expectedEpoch: Int
    ) async throws(BasaltError) -> Int {
        await warmUpstreamTokenizerIfPresent()
        guard model != nil, let vae, epoch == expectedEpoch else { throw .modelNotLoaded }
        let hLat = max(2, ((request.height / 8 + 1) / 2) * 2)
        let wLat = max(2, ((request.width / 8 + 1) / 2) * 2)
        let latCh = max(4, configuration.inChannels / 4)
        let rawNoise = MLXRandom.normal([1, hLat, wLat, latCh], dtype: .float32, key: MLXRandom.key(seed))
        let stateTokens = Flux3KleinModel.packLatents(rawNoise)
        let imgIDs = Flux3PosEmbed.buildImageIDs(
            height: hLat / 2,
            width: wLat / 2,
            ropeScale: configuration.imageRopeScale,
            streamIndex: 0,
            referenceAxis: 0
        )
        let (refHidden, refIDs, primaryRef, mask) = try encodeReferenceImages(
            request: request,
            vae: vae,
            targetH: hLat,
            targetW: wLat
        )
        let (condTokens, condIDsText, condVec) = encodeTextConditioning(
            prompt: request.effectivePrompt,
            sharedVector: promptVectors.hasSharedVector ? promptVectors.positive : nil
        )
        let uncond = encodeNegativeConditioning(request: request, promptVectors: promptVectors)
        let scheduler = Flux3FlowMapScheduler(steps: request.steps, alpha: configuration.flowAlpha)
        let wantsAlpha = resolveWantsAlpha(request: request, vae: vae)
        eval(stateTokens, condTokens, condVec)
        if let uTok = uncond?.0 { eval(uTok) }
        Memory.clearCache()
        nextSessionID += 1
        sessions[nextSessionID] = ActiveSession(
            request: request,
            scheduler: scheduler,
            seed: seed,
            epoch: expectedEpoch,
            wantsAlpha: wantsAlpha,
            state: stateTokens,
            latentHeight: hLat,
            latentWidth: wLat,
            imgIDs: imgIDs,
            condTokens: condTokens,
            condIDsText: condIDsText,
            condVec: condVec,
            uncondTokens: uncond?.0,
            uncondIDsText: uncond?.1,
            refHiddenStates: refHidden,
            refIDs: refIDs,
            primaryRefImage: primaryRef,
            pixelMask: mask
        )
        return nextSessionID
    }

    func stepCandidateSession(_ sessionID: Int, step: Int, emitPreview: Bool) async throws(BasaltError) -> ImagePartialFrame? {
        guard let model, var session = sessions[sessionID], epoch == session.epoch else {
            throw .modelNotLoaded
        }
        let tCur = session.scheduler.timesteps[min(step, session.scheduler.timesteps.count - 1)]
        let tNext = session.scheduler.timesteps[min(step + 1, session.scheduler.timesteps.count - 1)]
        let tArr = MLXArray([tCur], [1])
        let targetArr: MLXArray? = configuration.flowMap ? MLXArray([tNext], [1]) : nil
        let vPos = model.predictVelocity(
            Flux3ForwardRequest(
                hiddenStates: session.state,
                imgIDs: session.imgIDs,
                encoderHiddenStates: session.condTokens,
                txtIDs: session.condIDsText,
                timestep: tArr,
                conditioning: .init(targetTimestep: targetArr, hiddenStates: session.refHiddenStates, ids: session.refIDs)
            )
        )
        let guidance = Float(max(0.0, session.request.config.guidanceScale))
        let velocity: MLXArray
        if !configuration.flowMap, let uTok = session.uncondTokens, let uIDs = session.uncondIDsText, guidance > 1.0 {
            let vNeg = model.predictVelocity(
                Flux3ForwardRequest(
                    hiddenStates: session.state,
                    imgIDs: session.imgIDs,
                    encoderHiddenStates: uTok,
                    txtIDs: uIDs,
                    timestep: tArr,
                    conditioning: .init(targetTimestep: nil, hiddenStates: session.refHiddenStates, ids: session.refIDs)
                )
            )
            velocity = vNeg.asType(.float32) + guidance * (vPos.asType(.float32) - vNeg.asType(.float32))
        } else {
            velocity = vPos
        }
        let nextTokens = session.scheduler.step(latents: session.state, velocity: velocity, stepIndex: step)
        eval(nextTokens)
        session.state = nextTokens
        sessions[sessionID] = session
        guard emitPreview else { return nil }
        let denorm = denormalizePackedLatents(nextTokens)
        let grid = Flux3KleinModel.unpackLatents(denorm, height: session.latentHeight, width: session.latentWidth)
        return try TinyAutoencoderPreview.makePartialFrame(
            state: grid, step: step, request: session.request, isLatent: true, includeAlpha: session.wantsAlpha
        )
    }
}

extension Flux3KleinSynthesizer {
    func finalizeCandidateSession(_ sessionID: Int) async throws(BasaltError) -> CandidateOutcome {
        guard let vae, let session = sessions[sessionID], epoch == session.epoch else {
            throw .modelNotLoaded
        }
        let denorm = denormalizePackedLatents(session.state)
        let latentGrid = Flux3KleinModel.unpackLatents(denorm, height: session.latentHeight, width: session.latentWidth)
        Memory.clearCache()
        let rawDecoded = vae.decode(latentGrid, includeAlpha: session.wantsAlpha, tileLatentSize: Int.max)
        let decoded = rawDecoded[0..., ..<session.request.height, ..<session.request.width, 0...]
        let composited = ImageRunnerCore.compositeMaskedPixels(
            generated: decoded,
            reference: session.primaryRefImage,
            mask: session.pixelMask,
            includeAlpha: session.wantsAlpha
        )
        eval(composited)
        let pixels = composited[0].asType(.float32).asArray(Float.self)
        let channels = composited.dim(3)
        let dims = ImageDimensions(width: session.request.width, height: session.request.height)
        let encoded = try ImagePNGCodec.encodePixels(
            pixels,
            dimensions: dims,
            channels: channels,
            format: session.request.outputFormat,
            forceOpaque: !session.wantsAlpha
        )
        let score = ImageRunnerCore.scoreConditionedPixels(
            pixels: pixels,
            dimensions: dims,
            channels: channels,
            condVec: session.condVec
        )
        var outcome = CandidateOutcome(
            encoded: encoded,
            seed: session.seed,
            stepsExecuted: session.request.steps,
            teacacheSkippedSteps: 0,
            alignmentScore: score
        )
        outcome.dimensions = dims
        outcome.referenceKVReused = false
        return outcome
    }

    func releaseCandidateSession(_ sessionID: Int) async {
        sessions.removeValue(forKey: sessionID)
    }
}

extension Flux3KleinSynthesizer {
    private func resolveWantsAlpha(request: ImageGenerationRequest, vae: DiffusionAutoencoderKL) -> Bool {
        guard request.outputFormat != .jpeg else { return false }
        if request.config.background == .transparent { return true }
        return vae.config.outChannels >= 4 && ImageRunnerCore.wantsNativeAlpha(request: request, descriptor: descriptor)
    }

    private func encodeReferenceImages(
        request: ImageGenerationRequest,
        vae: DiffusionAutoencoderKL,
        targetH: Int,
        targetW: Int
    ) throws(BasaltError) -> (tokens: MLXArray?, ids: MLXArray?, primary: MLXArray?, mask: MLXArray?) {
        guard !request.config.referenceImages.isEmpty else {
            let mask = try request.config.maskImage != nil ? ImageRunnerCore.decodeReferencesAndMask(request: request).mask : nil
            return (nil, nil, nil, mask)
        }
        let (refs, mask) = try ImageRunnerCore.decodeReferencesAndMask(request: request)
        var condTokenList: [MLXArray] = []
        var condIDList: [MLXArray] = []
        for (idx, refImg) in refs.enumerated() {
            let encoded = vae.encode(refImg)
            let snapH = max(2, (min(encoded.dim(1), targetH) / 2) * 2)
            let snapW = max(2, (min(encoded.dim(2), targetW) / 2) * 2)
            let aligned = encoded[0..., ..<snapH, ..<snapW, 0...]
            let packed = normalizePackedLatents(Flux3KleinModel.packLatents(aligned))
            let ids = Flux3PosEmbed.buildImageIDs(
                height: snapH / 2,
                width: snapW / 2,
                ropeScale: configuration.imageRopeScale,
                streamIndex: 0,
                referenceAxis: -Int32(1 + idx)
            )
            condTokenList.append(packed)
            condIDList.append(ids)
        }
        return (
            concatenated(condTokenList, axis: 1),
            concatenated(condIDList, axis: 0),
            refs.first,
            mask
        )
    }

    private func encodeNegativeConditioning(
        request: ImageGenerationRequest,
        promptVectors: PromptVectorPair
    ) -> (MLXArray, MLXArray)? {
        let trimmed = request.negativePrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let needsEmptyCFG = !configuration.flowMap && request.config.guidanceScale > 1.0
        guard !trimmed.isEmpty || needsEmptyCFG else { return nil }
        let encoded = encodeTextConditioning(
            prompt: trimmed,
            sharedVector: promptVectors.hasSharedVector ? promptVectors.negative : nil
        )
        return (encoded.tokens, encoded.ids)
    }

    private func encodeTextConditioning(
        prompt: String,
        sharedVector: [Float]?
    ) -> (tokens: MLXArray, ids: MLXArray, vec: MLXArray) {
        if let textEncoder {
            let formatted = Flux3KleinTextEncoderLoader.formatChatMLPrompt(prompt)
            let tokenIDs = encodePromptTokenIDs(formatted)
            let (features, pooled) = textEncoder.extractFeatures(
                tokenIDs: tokenIDs,
                tapLayers: configuration.textEncoderLayers,
                padMultiple: configuration.textPadMultiple,
                maxTokens: configuration.textMaxTokens,
                expectedFeatureDim: configuration.jointAttentionDim
            )
            let ids = Flux3PosEmbed.buildTextIDs(length: features.dim(1))
            return (features, ids, MLXArray(pooled).reshaped(1, -1))
        }
        return encodeFallbackTextConditioning(prompt: prompt, sharedVector: sharedVector)
    }

    private func encodePromptTokenIDs(_ formattedPrompt: String) -> [Int32] {
        if let upstreamTokenizer {
            let raw = upstreamTokenizer.encode(text: formattedPrompt, addSpecialTokens: false)
            let capped = raw.prefix(configuration.textMaxTokens).map(Int32.init)
            if !capped.isEmpty { return Array(capped) }
        }
        let tokenized = tokenizer.encode(formattedPrompt, maxLength: min(512, configuration.textMaxTokens))
        var active: [Int32] = []
        active.reserveCapacity(tokenized.ids.count)
        for idx in tokenized.ids.indices {
            if idx < tokenized.attentionMask.count && tokenized.attentionMask[idx] <= 0 { continue }
            active.append(tokenized.ids[idx])
        }
        return active.isEmpty ? [Int32(0)] : active
    }

    private func encodeFallbackTextConditioning(
        prompt: String,
        sharedVector: [Float]?
    ) -> (tokens: MLXArray, ids: MLXArray, vec: MLXArray) {
        let tokenized = tokenizer.encode(prompt, maxLength: 64)
        let seqLen = max(1, tokenized.ids.count)
        let jointDim = configuration.jointAttentionDim
        let raw = sharedVector ?? FourierTextEmbedder.embed(prompt, dimension: 256)
        let vecArr = MLXArray(FourierTextEmbedder.projectAndNormalize(raw, to: min(256, jointDim))).reshaped(1, -1)
        var tokData = [Float](repeating: 0, count: seqLen * jointDim)
        let idHash = tokenized.ids.reduce(0) { ($0 &* 31) &+ Int($1) }
        for row in 0 ..< seqLen {
            let tokSeed = Float((Int(tokenized.ids[row]) + idHash + row) % 97) / 97.0
            let maskWeight = row < tokenized.attentionMask.count ? tokenized.attentionMask[row] : 1.0
            for col in 0 ..< jointDim {
                let srcVal = raw[col % max(1, raw.count)]
                tokData[row * jointDim + col] = (srcVal + tokSeed * 0.05) * maskWeight
            }
        }
        let tokens = MLXArray(tokData, [1, seqLen, jointDim])
        let ids = Flux3PosEmbed.buildTextIDs(length: seqLen)
        return (tokens, ids, vecArr)
    }

    private func normalizePackedLatents(_ tokens: MLXArray) -> MLXArray {
        guard let norm = vaeLatentNorm else { return tokens }
        return (tokens.asType(.float32) - norm.mean) / norm.std
    }

    private func denormalizePackedLatents(_ tokens: MLXArray) -> MLXArray {
        guard let norm = vaeLatentNorm else { return tokens }
        return tokens.asType(.float32) * norm.std + norm.mean
    }
}

extension Flux3KleinSynthesizer {
    private static func resolveTokenizerDirectory(in directory: URL) -> URL? {
        for sub in ["tokenizer", "text_encoder"] {
            let candidate = directory.appending(component: sub)
            if ImageStrictWeightLoader.isRegularFile(candidate.appending(component: "tokenizer.json")) {
                return candidate
            }
        }
        if ImageStrictWeightLoader.isRegularFile(directory.appending(component: "tokenizer.json")) {
            return directory
        }
        return nil
    }
}
