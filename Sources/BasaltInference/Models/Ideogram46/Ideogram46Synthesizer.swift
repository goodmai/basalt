import BasaltCore
import Foundation
import MLX
import MLXNN

public actor Ideogram46Synthesizer: ImageStepRunner {
    struct ActiveSession {
        let request: ImageGenerationRequest
        let sigmas: [Float]
        let seed: UInt64
        let epoch: Int
        let wantsAlpha: Bool
        var state: MLXArray
        let latentHeight: Int
        let latentWidth: Int
        let textFeatures: MLXArray
        let uncondFeatures: MLXArray?
        let condVec: MLXArray
        let refTokens: MLXArray?
        let primaryRefImage: MLXArray?
        let pixelMask: MLXArray?
    }

    public nonisolated let modelIdentifier: String
    public nonisolated let descriptor: ImageModelDescriptor
    public nonisolated let configuration: Ideogram46Configuration
    package nonisolated let strictLoadReport: ImageStrictLoadReport?
    let tokenizer: DiffusionPromptTokenizer
    private let sharedTextEmbedder: (@Sendable (String) async throws -> [Float])?
    private var model: Ideogram46Model?
    private var vae: DiffusionAutoencoderKL?
    private var sessions: [Int: ActiveSession] = [:]
    private var nextSessionID = 0
    private var epoch = 0

    package nonisolated var hasLoadedTokenizers: Bool {
        tokenizer.hasLoadedVocabulary
    }

    package init(
        descriptor: ImageModelDescriptor = .ideogram46Dev(),
        configuration: Ideogram46Configuration = Ideogram46Configuration {
            $0.numLayers = 2
            $0.numAttentionHeads = 4
            $0.attentionHeadDim = 16
            $0.intermediateSize = 128
            $0.inChannels = 16
            $0.outChannels = 16
            $0.refInChannels = 64
            $0.adalnDim = 32
            $0.llmFeaturesDim = 64
            $0.mropeSection = [4, 2, 2]
        },
        sharedTextEmbedder: (@Sendable (String) async throws -> [Float])? = nil,
        tokenizer: DiffusionPromptTokenizer? = nil
    ) {
        self.modelIdentifier = descriptor.id
        self.descriptor = descriptor
        self.configuration = configuration
        self.strictLoadReport = nil
        self.tokenizer = tokenizer ?? DiffusionPromptTokenizer(vocabSize: 320)
        self.sharedTextEmbedder = sharedTextEmbedder
        let patchArea = max(1, configuration.patchSize * configuration.patchSize)
        let latCh = max(4, configuration.inChannels / patchArea)
        let built = withRandomState(MLXRandom.RandomState(seed: 12541)) {
            (
                Ideogram46Model(configuration),
                DiffusionAutoencoderKL(DiffusionVAEConfig.tiny(latentChannels: latCh, decoderChannels: 24))
            )
        }
        eval(built.0, built.1)
        self.model = built.0
        self.vae = built.1
    }

    public init(
        directory: URL,
        identifier: String,
        sharedTextEmbedder: (@Sendable (String) async throws -> [Float])? = nil,
        externalDecoderDirectory: URL? = nil,
        requireStrictTokenizers: Bool = false
    ) throws(BasaltError) {
        let cfg = try Ideogram46Configuration.load(from: directory)
        let (loadedModel, report) = try Ideogram46Loader.loadTransformer(directory: directory, config: cfg)
        let builtVAE = try Self.loadVAEIfPresent(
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
        self.tokenizer = tok
        self.sharedTextEmbedder = sharedTextEmbedder
        self.model = loadedModel
        self.vae = builtVAE
    }

    public func unload() async {
        epoch &+= 1
        sessions.removeAll()
        model = nil
        vae = nil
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

    package func predictVelocityOnce(_ request: Ideogram46ForwardRequest) throws(BasaltError) -> MLXArray {
        guard let model else { throw .modelNotLoaded }
        let vel = model.predictVelocity(request)
        eval(vel)
        return vel
    }

    package func debugEncodePrompt(_ prompt: String) -> [Float] {
        encodeTextConditioning(prompt: prompt, sharedVector: nil).pooled
    }
}

extension Ideogram46Synthesizer {
    func beginCandidateSession(
        request: ImageGenerationRequest,
        promptVectors: PromptVectorPair,
        seed: UInt64,
        expectedEpoch: Int
    ) async throws(BasaltError) -> Int {
        guard model != nil, let vae, epoch == expectedEpoch else { throw .modelNotLoaded }
        let p = max(1, configuration.patchSize)
        let hLat = max(p, ((request.height / 8 + p - 1) / p) * p)
        let wLat = max(p, ((request.width / 8 + p - 1) / p) * p)
        let latCh = max(4, configuration.inChannels / (p * p))
        let rawNoise = MLXRandom.normal([1, hLat, wLat, latCh], dtype: .float32, key: MLXRandom.key(seed))
        let stateTokens = Ideogram46Model.packLatents(rawNoise, patchSize: p)
        let (refTokens, primaryRef, mask) = try encodeReferenceImages(request: request, vae: vae, targetH: hLat, targetW: wLat)
        let cond = encodeTextConditioning(
            prompt: request.effectivePrompt,
            sharedVector: promptVectors.hasSharedVector ? promptVectors.positive : nil
        )
        let uncond = request.negativePrompt.flatMap { neg -> MLXArray? in
            let trimmed = neg.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return nil }
            return encodeTextConditioning(
                prompt: trimmed,
                sharedVector: promptVectors.hasSharedVector ? promptVectors.negative : nil
            ).tokens
        }
        let sigmas = RectifiedFlowSchedule.zImageSigmas(steps: request.steps, shift: configuration.flowShift)
        eval(stateTokens, cond.tokens, cond.vec)
        nextSessionID += 1
        sessions[nextSessionID] = ActiveSession(
            request: request,
            sigmas: sigmas,
            seed: seed,
            epoch: expectedEpoch,
            wantsAlpha: ImageRunnerCore.wantsNativeAlpha(request: request, descriptor: descriptor),
            state: stateTokens,
            latentHeight: hLat,
            latentWidth: wLat,
            textFeatures: cond.tokens,
            uncondFeatures: uncond,
            condVec: cond.vec,
            refTokens: refTokens,
            primaryRefImage: primaryRef,
            pixelMask: mask
        )
        return nextSessionID
    }

    func stepCandidateSession(_ sessionID: Int, step: Int, emitPreview: Bool) async throws(BasaltError) -> ImagePartialFrame? {
        guard let model, var session = sessions[sessionID], epoch == session.epoch else {
            throw .modelNotLoaded
        }
        let p = max(1, configuration.patchSize)
        let gridH = max(1, session.latentHeight / p)
        let gridW = max(1, session.latentWidth / p)
        let tCur = session.sigmas[min(step, session.sigmas.count - 1)]
        let tNext = session.sigmas[min(step + 1, session.sigmas.count - 1)]
        let dt = tNext - tCur
        let tArr = MLXArray([tCur], [1])
        let vPos = model.predictVelocity(
            Ideogram46ForwardRequest(
                hiddenStates: session.state,
                textFeatures: session.textFeatures,
                timestep: tArr,
                referenceLatents: session.refTokens,
                gridHeight: gridH,
                gridWidth: gridW
            )
        )
        let guidance = Float(max(0.0, session.request.config.guidanceScale))
        let velocity: MLXArray
        if let uTok = session.uncondFeatures, guidance > 1.0 {
            let vNeg = model.predictVelocity(
                Ideogram46ForwardRequest(
                    hiddenStates: session.state,
                    textFeatures: uTok,
                    timestep: tArr,
                    referenceLatents: session.refTokens,
                    gridHeight: gridH,
                    gridWidth: gridW
                )
            )
            velocity = vNeg.asType(.float32) + guidance * (vPos.asType(.float32) - vNeg.asType(.float32))
        } else {
            velocity = vPos.asType(.float32)
        }
        let nextTokens = (session.state.asType(.float32) + dt * velocity).asType(session.state.dtype)
        eval(nextTokens)
        session.state = nextTokens
        sessions[sessionID] = session
        guard emitPreview else { return nil }
        let grid = Ideogram46Model.unpackLatents(nextTokens, height: session.latentHeight, width: session.latentWidth, patchSize: p)
        return try TinyAutoencoderPreview.makePartialFrame(
            state: grid, step: step, request: session.request, isLatent: true, includeAlpha: session.wantsAlpha
        )
    }

    func finalizeCandidateSession(_ sessionID: Int) async throws(BasaltError) -> CandidateOutcome {
        guard let vae, let session = sessions[sessionID], epoch == session.epoch else {
            throw .modelNotLoaded
        }
        let p = max(1, configuration.patchSize)
        let latentGrid = Ideogram46Model.unpackLatents(
            session.state, height: session.latentHeight, width: session.latentWidth, patchSize: p
        )
        let rawDecoded = vae.decode(latentGrid, includeAlpha: session.wantsAlpha)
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

extension Ideogram46Synthesizer {
    private func encodeReferenceImages(
        request: ImageGenerationRequest,
        vae: DiffusionAutoencoderKL,
        targetH: Int,
        targetW: Int
    ) throws(BasaltError) -> (tokens: MLXArray?, primary: MLXArray?, mask: MLXArray?) {
        guard let model else { throw .modelNotLoaded }
        guard !request.config.referenceImages.isEmpty else {
            let mask = try request.config.maskImage != nil ? ImageRunnerCore.decodeReferencesAndMask(request: request).mask : nil
            return (nil, nil, mask)
        }
        let (refs, mask) = try ImageRunnerCore.decodeReferencesAndMask(request: request)
        let p = max(1, configuration.patchSize)
        var refTokenList: [MLXArray] = []
        for refImg in refs {
            let encoded = vae.encode(refImg)
            let aligned = encoded[0..., ..<targetH, ..<targetW, 0...]
            let packed = Ideogram46Model.packLatents(aligned, patchSize: p)
            refTokenList.append(model.adaptReferenceTokens(packed))
        }
        return (concatenated(refTokenList, axis: 1), refs.first, mask)
    }

    private func encodeTextConditioning(
        prompt: String,
        sharedVector: [Float]?
    ) -> (tokens: MLXArray, vec: MLXArray, pooled: [Float]) {
        let tokenized = tokenizer.encode(prompt, maxLength: 64)
        let seqLen = max(1, tokenized.ids.count)
        let featDim = configuration.llmFeaturesDim
        let raw = sharedVector ?? FourierTextEmbedder.embed(prompt, dimension: 256)
        let pooled = FourierTextEmbedder.projectAndNormalize(raw, to: min(256, featDim))
        let vecArr = MLXArray(pooled).reshaped(1, -1)
        var tokData = [Float](repeating: 0, count: seqLen * featDim)
        let idHash = tokenized.ids.reduce(0) { ($0 &* 31) &+ Int($1) }
        for row in 0 ..< seqLen {
            let tokSeed = Float((Int(tokenized.ids[row]) + idHash + row) % 97) / 97.0
            let maskWeight = row < tokenized.attentionMask.count ? tokenized.attentionMask[row] : 1.0
            for col in 0 ..< featDim {
                let srcVal = raw[col % max(1, raw.count)]
                tokData[row * featDim + col] = (srcVal + tokSeed * 0.05) * maskWeight
            }
        }
        return (MLXArray(tokData, [1, seqLen, featDim]), vecArr, pooled)
    }
}

extension Ideogram46Synthesizer {
    private static func loadVAEIfPresent(
        directory: URL,
        externalDecoderDirectory: URL?,
        modelConfig: Ideogram46Configuration
    ) throws(BasaltError) -> DiffusionAutoencoderKL {
        let patchArea = max(1, modelConfig.patchSize * modelConfig.patchSize)
        let latCh = max(4, modelConfig.inChannels / patchArea)
        let vaeCfg = resolveVAEConfig(
            directory: directory,
            externalDecoderDirectory: externalDecoderDirectory,
            fallbackLatentChannels: latCh
        )
        let builtVAE = DiffusionAutoencoderKL(vaeCfg)
        let vaeDirs = [
            externalDecoderDirectory?.appending(component: "vae"),
            externalDecoderDirectory,
            directory.appending(component: "vae"),
        ].compactMap { $0 }
        guard let activeVAEDir = vaeDirs.first(where: { !MediaDiTStrictLoader.safetensorsFiles(in: $0).isEmpty }) else {
            return builtVAE
        }
        let (rawVAE, vaePath) = try MediaDiTStrictLoader.loadDirectoryTensors(in: activeVAEDir, tag: "ideogram_4_6.vae")
        let isFlux2 = rawVAE.keys.contains {
            $0.hasPrefix("bn.") || $0.hasPrefix("quant_conv.") || $0.hasPrefix("post_quant_conv.")
        }
        if !isFlux2 {
            _ = try ImageStrictWeightLoader.loadStrict(
                directory: externalDecoderDirectory ?? directory,
                into: builtVAE,
                vaeModule: builtVAE,
                externalDecoderDirectory: externalDecoderDirectory,
                family: "ideogram_4_6.vae"
            )
            return builtVAE
        }
        try loadFlux2VAEWeights(rawVAE, into: builtVAE, path: vaePath)
        return builtVAE
    }

    private static func loadFlux2VAEWeights(
        _ rawVAE: [String: MLXArray],
        into vae: DiffusionAutoencoderKL,
        path: String
    ) throws(BasaltError) {
        let expected = Dictionary(uniqueKeysWithValues: vae.parameters().flattened())
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(expected.count)
        for (rawKey, tensor) in rawVAE {
            if rawKey.hasPrefix("bn.") || rawKey.hasPrefix("quant_conv.") || rawKey.hasPrefix("post_quant_conv.") {
                continue
            }
            let prefixed = rawKey.hasPrefix("vae.") ? rawKey : "vae." + rawKey
            let remapped = ImageStrictWeightLoader.remapDiffusersKey(prefixed)
            let localKey = remapped.hasPrefix("vae.") ? String(remapped.dropFirst("vae.".count)) : remapped
            guard let target = expected[localKey] else { continue }
            if target.shape == tensor.shape {
                mapped[localKey] = tensor.dtype == target.dtype ? tensor : tensor.asType(target.dtype)
            } else if tensor.ndim == 4, target.ndim == 4,
                      [tensor.dim(0), tensor.dim(2), tensor.dim(3), tensor.dim(1)] == target.shape {
                let nhwc = tensor.transposed(0, 2, 3, 1)
                mapped[localKey] = nhwc.dtype == target.dtype ? nhwc : nhwc.asType(target.dtype)
            }
        }
        guard mapped.count == expected.count else {
            let missing = Set(expected.keys).subtracting(mapped.keys).sorted().prefix(6).joined(separator: ", ")
            throw .weightsCorrupted(
                path: path,
                reason: "ideogram_4_6.vae: AutoencoderKLFlux2 parameter mismatch (loaded \(mapped.count)/\(expected.count), missing: [\(missing)])"
            )
        }
        do {
            try vae.update(parameters: ModuleParameters.unflattened(Array(mapped)), verify: .all)
        } catch {
            throw .weightsCorrupted(path: path, reason: "ideogram_4_6.vae: \(error.localizedDescription)")
        }
        eval(vae)
    }

    private static func resolveVAEConfig(
        directory: URL,
        externalDecoderDirectory: URL?,
        fallbackLatentChannels: Int
    ) -> DiffusionVAEConfig {
        let candidates = [
            externalDecoderDirectory?.appending(component: "config.json"),
            externalDecoderDirectory?.appending(path: "vae/config.json"),
            directory.appending(path: "vae/config.json"),
        ].compactMap { $0 }
        for cfgURL in candidates where ImageStrictWeightLoader.isRegularFile(cfgURL) {
            guard let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let blocks = json["block_out_channels"] as? [Int], blocks.count == 4 else {
                continue
            }
            var cfg = DiffusionVAEConfig(
                inChannels: json["in_channels"] as? Int ?? 3,
                outChannels: json["out_channels"] as? Int ?? 3,
                latentChannels: json["latent_channels"] as? Int ?? fallbackLatentChannels,
                blockOutChannels: blocks,
                layersPerBlock: json["layers_per_block"] as? Int ?? 1,
                normNumGroups: json["norm_num_groups"] as? Int ?? 32
            )
            let isDiffusersKL = (json["_class_name"] as? String)?.lowercased().contains("autoencoderkl") == true
                || json["up_block_types"] != nil
            if let explicitDoubleZ = json["double_z"] as? Bool {
                cfg.doubleZ = explicitDoubleZ
            } else if isDiffusersKL || json["use_quant_conv"] as? Bool == true {
                cfg.doubleZ = true
            }
            if let decLayers = json["decoder_layers_per_block"] as? Int, decLayers >= 1 {
                cfg.decoderLayersPerBlock = decLayers
            } else if isDiffusersKL {
                cfg.decoderLayersPerBlock = cfg.layersPerBlock + 1
            }
            return cfg
        }
        return DiffusionVAEConfig.tiny(latentChannels: fallbackLatentChannels, decoderChannels: 24)
    }
}
