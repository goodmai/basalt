import Foundation
import BasaltCore
import MLX
import MLXNN

public final class ResidualVQAudioTokenizer: Module {
    public let latentDim: Int
    public let numCodebooks: Int
    public let codebookSize: Int
    public let commitmentWeight: Float

    @ModuleInfo(key: "codebooks") public var codebooks: [Embedding]

    public init(
        latentDim: Int = 128,
        numCodebooks: Int = 8,
        codebookSize: Int = 2048,
        commitmentWeight: Float = 0.25
    ) throws(BasaltError) {
        guard latentDim > 0, numCodebooks >= 1, codebookSize >= 2 else {
            throw .modelConfigurationInvalid(
                path: "residual_vq",
                reason: "latentDim, numCodebooks, and codebookSize must be valid positive dimensions"
            )
        }
        guard commitmentWeight.isFinite, commitmentWeight >= 0 else {
            throw .modelConfigurationInvalid(
                path: "residual_vq",
                reason: "commitmentWeight must be finite and non-negative"
            )
        }
        self.latentDim = latentDim
        self.numCodebooks = numCodebooks
        self.codebookSize = codebookSize
        self.commitmentWeight = commitmentWeight
        self._codebooks.wrappedValue = (0 ..< numCodebooks).map { _ in
            Embedding(embeddingCount: codebookSize, dimensions: latentDim)
        }
        super.init()
    }

    public func callAsFunction(
        _ z: MLXArray
    ) -> (quantized: MLXArray, codes: MLXArray, commitmentLoss: MLXArray) {
        var residual = z.asType(.float32)
        var zQTotal = MLXArray.zeros(like: residual)
        var commitLoss = MLXArray(Float(0))
        var codesAll: [MLXArray] = []
        codesAll.reserveCapacity(numCodebooks)

        for cb in codebooks {
            let weight = cb.weight.asType(.float32)
            let rNormSq = (residual * residual).sum(axis: -1, keepDims: true)
            let wNormSq = (weight * weight).sum(axis: -1)
            let dist = rNormSq - Float(2.0) * matmul(residual, weight.T) + wNormSq
            let idx = stopGradient(dist.argMin(axis: -1).asType(.int32))
            let q = cb(idx).asType(.float32)
            let encLoss = mseLoss(predictions: residual, targets: stopGradient(q), reduction: .mean)
            let cbLoss = mseLoss(predictions: stopGradient(residual), targets: q, reduction: .mean)
            commitLoss = commitLoss + encLoss + commitmentWeight * cbLoss
            zQTotal = zQTotal + (residual + stopGradient(q - residual))
            residual = residual - stopGradient(q)
            codesAll.append(idx)
        }

        return (zQTotal, stacked(codesAll, axis: -1), commitLoss)
    }

    public func stageResidualNorms(_ z: MLXArray) -> [Float] {
        var residual = z.asType(.float32)
        var norms: [Float] = []
        norms.reserveCapacity(numCodebooks + 1)
        let initialNormSq = (residual * residual).sum()
        eval(initialNormSq)
        norms.append(initialNormSq.item(Float.self).squareRoot())
        for cb in codebooks {
            let weight = cb.weight.asType(.float32)
            let rNormSq = (residual * residual).sum(axis: -1, keepDims: true)
            let wNormSq = (weight * weight).sum(axis: -1)
            let dist = rNormSq - Float(2.0) * matmul(residual, weight.T) + wNormSq
            let idx = dist.argMin(axis: -1).asType(.int32)
            residual = residual - cb(idx).asType(.float32)
            let stageNormSq = (residual * residual).sum()
            eval(stageNormSq)
            norms.append(stageNormSq.item(Float.self).squareRoot())
        }
        return norms
    }
}

public final class FiniteScalarQuantizerMLX: Module {
    public let inputDim: Int
    public let levels: [Int]
    private let halfWidths: [Float]
    private let radixBases: [Float]
    private let maxDigits: [Float]

    @ModuleInfo(key: "proj_down") public var projDown: Linear
    @ModuleInfo(key: "proj_up") public var projUp: Linear

    public init(inputDim: Int = 256, levels: [Int] = [8, 5, 5, 5]) throws(BasaltError) {
        guard inputDim > 0, !levels.isEmpty else {
            throw .modelConfigurationInvalid(path: "fsq", reason: "inputDim must be positive and levels non-empty")
        }
        var halfW: [Float] = []
        var bases: [Float] = []
        var digits: [Float] = []
        var runningBase = 1
        for (i, level) in levels.enumerated() {
            guard level >= 2 else {
                throw .modelConfigurationInvalid(path: "fsq", reason: "FSQ level[\(i)] must be >= 2, got \(level)")
            }
            halfW.append(Float(level - 1) * 0.5)
            bases.append(Float(runningBase))
            digits.append(Float(level - 1))
            let (nextBase, overflow) = runningBase.multipliedReportingOverflow(by: level)
            guard !overflow, nextBase <= Int(Int32.max) else {
                throw .modelConfigurationInvalid(path: "fsq", reason: "FSQ codebook product exceeds Int32.max at level[\(i)]")
            }
            runningBase = nextBase
        }
        self.inputDim = inputDim
        self.levels = levels
        self.halfWidths = halfW
        self.radixBases = bases
        self.maxDigits = digits
        self._projDown.wrappedValue = Linear(inputDim, levels.count)
        self._projUp.wrappedValue = Linear(levels.count, inputDim)
        super.init()
    }

    public func quantizeLatent(_ projected: MLXArray) -> (quantized: MLXArray, indices: MLXArray) {
        let halfW = MLXArray(halfWidths)
        let bases = MLXArray(radixBases)
        let maxD = MLXArray(maxDigits)
        let scaled = (MLX.tanh(projected.asType(.float32)) + Float(1.0)) * halfW
        let roundedDigit = clip(scaled.round(), min: Float(0), max: maxD)
        let continuous = scaled - halfW
        let discrete = roundedDigit - halfW
        let zQ = continuous + stopGradient(discrete - continuous)
        let indices = (roundedDigit * bases).sum(axis: -1).asType(.int32)
        return (zQ, indices)
    }

    public func callAsFunction(_ h: MLXArray) -> (output: MLXArray, indices: MLXArray) {
        let (zQ, indices) = quantizeLatent(projDown(h.asType(.float32)))
        return (projUp(zQ), indices)
    }
}

public typealias TDTPredictionStep<State> = (Int, State) -> (MLXArray, State)
public typealias TDTJoinerStep = (MLXArray, MLXArray) -> (tokenLogits: MLXArray, durationLogits: MLXArray)

public struct TDTFrameSkippingDecoder: Sendable {
    public let blankId: Int
    public let durations: [Int]

    public init(
        blankId: Int = 0,
        durations: [Int] = ListingB12Reference.defaultTDTDurations
    ) throws(BasaltError) {
        guard blankId >= 0, !durations.isEmpty else {
            throw .modelConfigurationInvalid(path: "tdt", reason: "blankId must be >= 0 and durations non-empty")
        }
        self.blankId = blankId
        self.durations = durations
    }

    public func decode(tokenLogits: MLXArray, durationLogits: MLXArray) throws(BasaltError) -> [Int] {
        guard tokenLogits.ndim == 2, durationLogits.ndim == 2 else {
            throw .invalidRequestStructure(details: "TDT decode expects 2D [T, V] and [T, D] logits")
        }
        let frameCount = tokenLogits.dim(0)
        guard tokenLogits.dim(1) > 0, durationLogits.dim(0) == frameCount, durationLogits.dim(1) == durations.count else {
            throw .invalidRequestStructure(details: "TDT tokenLogits/durationLogits shape mismatch")
        }
        guard frameCount > 0 else { return [] }
        let tokIds = tokenLogits.argMax(axis: -1).asType(.int32)
        let durIds = durationLogits.argMax(axis: -1).asType(.int32)
        eval(tokIds, durIds)
        let tokList = tokIds.asArray(Int32.self)
        let durList = durIds.asArray(Int32.self)
        var t = 0
        var transcript: [Int] = []
        while t < frameCount {
            let tok = Int(tokList[t])
            let skip = durations[Int(durList[t])]
            if tok != blankId {
                transcript.append(tok)
            }
            t += max(1, skip)
        }
        return transcript
    }

    public func decode<State>(
        encFrames: MLXArray,
        initialState: State,
        predStep: TDTPredictionStep<State>,
        joiner: TDTJoinerStep
    ) throws(BasaltError) -> [Int] {
        guard encFrames.ndim >= 2 else {
            throw .invalidRequestStructure(details: "TDT encFrames must be at least 2D [T, D]")
        }
        let frameCount = encFrames.dim(0)
        var t = 0
        var predState = initialState
        var lastToken = blankId
        var transcript: [Int] = []
        while t < frameCount {
            let (predVec, candState) = predStep(lastToken, predState)
            let (tokLogits, durLogits) = joiner(encFrames[t], predVec)
            let tokArr = tokLogits.argMax(axis: -1).asType(.int32)
            let durArr = durLogits.argMax(axis: -1).asType(.int32)
            eval(tokArr, durArr)
            let tok = Int(tokArr.item(Int32.self))
            let durIdx = min(durations.count - 1, max(0, Int(durArr.item(Int32.self))))
            let skip = durations[durIdx]
            if tok != blankId {
                transcript.append(tok)
                lastToken = tok
                predState = candState
            }
            t += max(1, skip)
        }
        return transcript
    }
}

public struct FullDuplexStepOutput {
    public let agentTextToken: MLXArray
    public let agentAudioCodes: MLXArray
    public let temporalHidden: MLXArray
    public let textLogits: MLXArray

    public init(
        agentTextToken: MLXArray,
        agentAudioCodes: MLXArray,
        temporalHidden: MLXArray,
        textLogits: MLXArray
    ) {
        self.agentTextToken = agentTextToken
        self.agentAudioCodes = agentAudioCodes
        self.temporalHidden = temporalHidden
        self.textLogits = textLogits
    }
}

public final class FullDuplexPersonaModel: Module {
    public let config: FullDuplexPersonaConfig

    @ModuleInfo(key: "user_embs") public var userEmbs: [Embedding]
    @ModuleInfo(key: "agent_embs") public var agentEmbs: [Embedding]
    @ModuleInfo(key: "text_emb") public var textEmb: Embedding
    @ModuleInfo(key: "temporal_cell") public var temporalCell: GRU
    @ModuleInfo(key: "inner_monologue_head") public var innerMonologueHead: Linear
    @ModuleInfo(key: "to_depth") public var toDepth: Linear
    @ModuleInfo(key: "depth_cell") public var depthCell: GRU
    @ModuleInfo(key: "cb_emb_depth") public var cbEmbDepth: [Embedding]
    @ModuleInfo(key: "cb_heads") public var cbHeads: [Linear]

    public init(config: FullDuplexPersonaConfig = FullDuplexPersonaConfig()) throws(BasaltError) {
        let valid = try config.validated()
        self.config = valid
        self._userEmbs.wrappedValue = (0 ..< valid.numCodebooks).map { _ in
            Embedding(embeddingCount: valid.audioVocabSize, dimensions: valid.temporalDim)
        }
        self._agentEmbs.wrappedValue = (0 ..< valid.numCodebooks).map { _ in
            Embedding(embeddingCount: valid.audioVocabSize, dimensions: valid.temporalDim)
        }
        self._textEmb.wrappedValue = Embedding(embeddingCount: valid.textVocabSize, dimensions: valid.temporalDim)
        self._temporalCell.wrappedValue = GRU(inputSize: valid.temporalDim, hiddenSize: valid.temporalDim)
        self._innerMonologueHead.wrappedValue = Linear(valid.temporalDim, valid.textVocabSize)
        self._toDepth.wrappedValue = Linear(valid.temporalDim, valid.depthDim)
        self._depthCell.wrappedValue = GRU(inputSize: valid.depthDim, hiddenSize: valid.depthDim)
        self._cbEmbDepth.wrappedValue = (0 ..< valid.numCodebooks).map { _ in
            Embedding(embeddingCount: valid.audioVocabSize, dimensions: valid.depthDim)
        }
        self._cbHeads.wrappedValue = (0 ..< valid.numCodebooks).map { _ in
            Linear(valid.depthDim, valid.audioVocabSize)
        }
        super.init()
    }

    public func initialTemporalState(batchSize: Int = 1) -> MLXArray {
        MLXArray.zeros([max(1, batchSize), config.temporalDim], dtype: .float32)
    }

    public func conditionOnPersona(
        _ prompt: PersonaHybridPrompt,
        batchSize: Int = 1
    ) throws(BasaltError) -> MLXArray {
        let validPrompt = try prompt.validated(
            textVocabSize: config.textVocabSize,
            audioVocabSize: config.audioVocabSize,
            numCodebooks: config.numCodebooks
        )
        let b = max(1, batchSize)
        var h = initialTemporalState(batchSize: b)
        for token in validPrompt.textPromptTokens {
            let tokBatch = MLXArray(Array(repeating: token, count: b))
            h = gruStep(temporalCell, input: textEmb(tokBatch).asType(.float32), hidden: h)
        }
        for frame in validPrompt.voiceFrames {
            var frameSum = MLXArray.zeros([b, config.temporalDim], dtype: .float32)
            for q in 0 ..< config.numCodebooks {
                let codeBatch = MLXArray(Array(repeating: frame[q], count: b))
                frameSum = frameSum + agentEmbs[q](codeBatch).asType(.float32)
            }
            h = gruStep(temporalCell, input: frameSum, hidden: h)
        }
        return h
    }

    public func step80ms(
        userCodes: MLXArray,
        prevAgentCodes: MLXArray,
        prevTextToken: MLXArray,
        temporalHidden: MLXArray,
        injectedToolToken: MLXArray? = nil
    ) throws(BasaltError) -> FullDuplexStepOutput {
        guard userCodes.ndim == 2, prevAgentCodes.ndim == 2,
              userCodes.dim(1) == config.numCodebooks,
              prevAgentCodes.dim(1) == config.numCodebooks,
              userCodes.dim(0) == prevAgentCodes.dim(0) else {
            throw .invalidRequestStructure(
                details: "step80ms expects [B, \(config.numCodebooks)] user and agent codebook tensors"
            )
        }
        let b = userCodes.dim(0)
        guard prevTextToken.ndim == 1, prevTextToken.dim(0) == b,
              temporalHidden.ndim == 2,
              temporalHidden.dim(0) == b,
              temporalHidden.dim(1) == config.temporalDim else {
            throw .invalidRequestStructure(details: "step80ms batch or temporalDim mismatch")
        }
        var uSum = MLXArray.zeros([b, config.temporalDim], dtype: .float32)
        var aSum = MLXArray.zeros([b, config.temporalDim], dtype: .float32)
        for q in 0 ..< config.numCodebooks {
            uSum = uSum + userEmbs[q](userCodes[0..., q]).asType(.float32)
            aSum = aSum + agentEmbs[q](prevAgentCodes[0..., q]).asType(.float32)
        }
        var temporalInput = uSum + aSum + textEmb(prevTextToken).asType(.float32)
        if let injectedToolToken {
            guard injectedToolToken.ndim == 1, injectedToolToken.dim(0) == b else {
                throw .invalidRequestStructure(details: "step80ms injectedToolToken must have shape [\(b)]")
            }
            temporalInput = temporalInput + textEmb(injectedToolToken).asType(.float32)
        }
        let nextTemporal = gruStep(temporalCell, input: temporalInput, hidden: temporalHidden.asType(.float32))
        let textLogits = innerMonologueHead(nextTemporal).asType(.float32)
        let agentTextTok = injectedToolToken?.asType(.int32) ?? textLogits.argMax(axis: -1).asType(.int32)
        let agentCodes = decodeDepthCodebooks(temporalHidden: nextTemporal, agentTextToken: agentTextTok)
        return FullDuplexStepOutput(
            agentTextToken: agentTextTok,
            agentAudioCodes: agentCodes,
            temporalHidden: nextTemporal,
            textLogits: textLogits
        )
    }

    private func decodeDepthCodebooks(temporalHidden: MLXArray, agentTextToken: MLXArray) -> MLXArray {
        var hDepth = toDepth(temporalHidden).asType(.float32)
        let firstIdx = (agentTextToken % Int32(config.audioVocabSize)).asType(.int32)
        var depthInput = cbEmbDepth[0](firstIdx).asType(.float32)
        var codesOut: [MLXArray] = []
        codesOut.reserveCapacity(config.numCodebooks)
        for q in 0 ..< config.numCodebooks {
            hDepth = gruStep(depthCell, input: depthInput, hidden: hDepth)
            let codeQ = cbHeads[q](hDepth).argMax(axis: -1).asType(.int32)
            codesOut.append(codeQ)
            depthInput = cbEmbDepth[q](codeQ).asType(.float32)
        }
        return stacked(codesOut, axis: -1)
    }

    private func gruStep(_ gru: GRU, input: MLXArray, hidden: MLXArray) -> MLXArray {
        gru(input.expandedDimensions(axis: 1), hidden: hidden).squeezed(axis: 1).asType(.float32)
    }
}

public final class QwenOmniThinkerTalkerMLX: Module {
    public let config: QwenOmniThinkerTalkerConfig

    @ModuleInfo(key: "thinker_text_embed") public var thinkerTextEmbed: Embedding
    @ModuleInfo(key: "thinker_audio_proj") public var thinkerAudioProj: Linear
    @ModuleInfo(key: "thinker_vision_proj") public var thinkerVisionProj: Linear
    @ModuleInfo(key: "thinker_lm_head") public var thinkerLMHead: Linear
    @ModuleInfo(key: "thinker_to_talker") public var thinkerToTalker: Linear
    @ModuleInfo(key: "talker_text_embed") public var talkerTextEmbed: Embedding
    @ModuleInfo(key: "talker_state_proj") public var talkerStateProj: Linear
    @ModuleInfo(key: "talker_codebook_heads") public var talkerCodebookHeads: [Linear]
    @ModuleInfo(key: "code2wav_codebook_embeds") public var code2wavCodebookEmbeds: [Embedding]
    @ModuleInfo(key: "code2wav_wave_head") public var code2wavWaveHead: Linear

    public init(config: QwenOmniThinkerTalkerConfig = QwenOmniThinkerTalkerConfig()) throws(BasaltError) {
        let valid = try config.validated()
        self.config = valid
        self._thinkerTextEmbed.wrappedValue = Embedding(
            embeddingCount: valid.textVocabSize,
            dimensions: valid.thinkerHiddenSize
        )
        self._thinkerAudioProj.wrappedValue = Linear(valid.audioFeatureDim, valid.thinkerHiddenSize)
        self._thinkerVisionProj.wrappedValue = Linear(valid.visionFeatureDim, valid.thinkerHiddenSize)
        self._thinkerLMHead.wrappedValue = Linear(valid.thinkerHiddenSize, valid.textVocabSize)
        self._thinkerToTalker.wrappedValue = Linear(valid.thinkerHiddenSize, valid.talkerHiddenSize)
        self._talkerTextEmbed.wrappedValue = Embedding(
            embeddingCount: valid.textVocabSize,
            dimensions: valid.talkerHiddenSize
        )
        self._talkerStateProj.wrappedValue = Linear(valid.talkerHiddenSize, valid.talkerHiddenSize, bias: false)
        self._talkerCodebookHeads.wrappedValue = (0 ..< valid.numCodebooks).map { _ in
            Linear(valid.talkerHiddenSize, valid.codebookSize, bias: false)
        }
        self._code2wavCodebookEmbeds.wrappedValue = (0 ..< valid.numCodebooks).map { _ in
            Embedding(embeddingCount: valid.codebookSize, dimensions: valid.talkerHiddenSize)
        }
        self._code2wavWaveHead.wrappedValue = Linear(valid.talkerHiddenSize, valid.samplesPerPacket)
        super.init()
    }

    public func initialTalkerHidden(batchSize: Int = 1) -> MLXArray {
        MLXArray.zeros([max(1, batchSize), config.talkerHiddenSize], dtype: .float32)
    }

    public func encodeThinkerStep(
        textToken: MLXArray,
        audioFeatures: MLXArray? = nil,
        visionFeatures: MLXArray? = nil
    ) throws(BasaltError) -> (hidden: MLXArray, nextTextToken: MLXArray) {
        guard textToken.ndim == 1, textToken.dim(0) > 0 else {
            throw .invalidRequestStructure(details: "encodeThinkerStep expects 1D [B] textToken")
        }
        let b = textToken.dim(0)
        var combined = thinkerTextEmbed(textToken).asType(.float32)
        if let audioFeatures {
            guard audioFeatures.ndim == 2,
                  audioFeatures.dim(0) == b,
                  audioFeatures.dim(1) == config.audioFeatureDim else {
                throw .invalidRequestStructure(
                    details: "encodeThinkerStep audioFeatures shape mismatch, expected [\(b), \(config.audioFeatureDim)]"
                )
            }
            combined = combined + thinkerAudioProj(audioFeatures.asType(.float32))
        }
        if let visionFeatures {
            guard visionFeatures.ndim == 2,
                  visionFeatures.dim(0) == b,
                  visionFeatures.dim(1) == config.visionFeatureDim else {
                throw .invalidRequestStructure(
                    details: "encodeThinkerStep visionFeatures shape mismatch, expected [\(b), \(config.visionFeatureDim)]"
                )
            }
            combined = combined + thinkerVisionProj(visionFeatures.asType(.float32))
        }
        let hidden = MLX.tanh(combined)
        let nextToken = thinkerLMHead(hidden).argMax(axis: -1).asType(.int32)
        return (hidden, nextToken)
    }

    public func stepTalkerAndCode2Wav(
        thinkerHidden: MLXArray,
        textToken: MLXArray,
        talkerHidden: MLXArray
    ) throws(BasaltError) -> (nextTalkerHidden: MLXArray, codecTokens: MLXArray, pcmPacket: MLXArray) {
        guard thinkerHidden.ndim == 2, thinkerHidden.dim(1) == config.thinkerHiddenSize else {
            throw .invalidRequestStructure(details: "stepTalkerAndCode2Wav thinkerHidden shape mismatch")
        }
        let b = thinkerHidden.dim(0)
        guard textToken.ndim == 1, textToken.dim(0) == b,
              talkerHidden.ndim == 2,
              talkerHidden.dim(0) == b,
              talkerHidden.dim(1) == config.talkerHiddenSize else {
            throw .invalidRequestStructure(details: "stepTalkerAndCode2Wav batch or talkerHidden mismatch")
        }
        let projected = thinkerToTalker(thinkerHidden.asType(.float32))
        let textEmb = talkerTextEmbed(textToken).asType(.float32)
        let recurrent = talkerStateProj(talkerHidden.asType(.float32))
        let nextHidden = MLX.tanh(projected + textEmb + recurrent)
        var codes: [MLXArray] = []
        codes.reserveCapacity(config.numCodebooks)
        var wavLatent = MLXArray.zeros([b, config.talkerHiddenSize], dtype: .float32)
        for q in 0 ..< config.numCodebooks {
            let tokenQ = talkerCodebookHeads[q](nextHidden).argMax(axis: -1).asType(.int32)
            codes.append(tokenQ)
            let embQ = code2wavCodebookEmbeds[q](tokenQ).asType(.float32)
            let scale = Float(1.0 / Double(q + 1))
            wavLatent = wavLatent + embQ * scale
        }
        let pcmPacket = MLX.tanh(code2wavWaveHead(wavLatent)).asType(.float32)
        return (nextHidden, stacked(codes, axis: -1), pcmPacket)
    }

    public func streamStep(
        packetIndex: Int,
        inputTextToken: Int32,
        audioFeatures: MLXArray? = nil,
        visionFeatures: MLXArray? = nil,
        talkerHidden: inout MLXArray
    ) throws(BasaltError) -> QwenOmniStreamPacket {
        let clampedInput = Int32(min(config.textVocabSize - 1, max(0, Int(inputTextToken))))
        let (thinkerHidden, emittedText) = try encodeThinkerStep(
            textToken: MLXArray([clampedInput]),
            audioFeatures: audioFeatures,
            visionFeatures: visionFeatures
        )
        let (nextHidden, codecTokens, pcmPacket) = try stepTalkerAndCode2Wav(
            thinkerHidden: thinkerHidden,
            textToken: emittedText,
            talkerHidden: talkerHidden
        )
        eval(nextHidden, emittedText, codecTokens, pcmPacket)
        talkerHidden = nextHidden
        return QwenOmniStreamPacket(
            packetIndex: packetIndex,
            textToken: emittedText[0].item(Int32.self),
            codecTokens: codecTokens[0].asArray(Int32.self),
            pcmSamples: pcmPacket[0].asArray(Float.self),
            sampleRate: config.sampleRate
        )
    }
}
