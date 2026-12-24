import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct TriADSVDDeltaFactors {
    public let leftFactor: MLXArray
    public let rightFactor: MLXArray
    public let singularValues: [Double]
    public let quality: TriADSVDQualityReport
    public let sourceShape: [Int]

    public func reconstructedDelta() -> MLXArray {
        stopGradient(matmul(leftFactor.asType(.float32), rightFactor.asType(.float32)))
    }
}

public struct TriADDecodeRequest: Equatable, Sendable {
    public let promptTokens: [Int]
    public let maxNewTokens: Int
    public let blockConfig: BlockDiffusionConfig
    public let eosTokenId: Int?
    public let stopTokenIds: Set<Int>

    public init(
        promptTokens: [Int],
        maxNewTokens: Int,
        blockConfig: BlockDiffusionConfig,
        eosTokenId: Int? = nil,
        stopTokenIds: Set<Int> = []
    ) {
        self.promptTokens = promptTokens
        self.maxNewTokens = maxNewTokens
        self.blockConfig = blockConfig
        self.eosTokenId = eosTokenId
        self.stopTokenIds = stopTokenIds
    }
}

public struct TriADDecodeStepOutput {
    public let mode: TriADDecodingMode
    public let fullTokens: [Int]
    public let generatedTokens: [Int]
    public let lastLogits: MLXArray?
    public let forwardEvaluations: Int
    public let denoisingSteps: Int
    public let remaskedTokenCount: Int
    public let cacheRealigned: Bool
    public let epoch: UInt64
}

public enum TriADUnifiedDecoderMLX {
    public static let maxAllowedNewTokens = 16_384
    public static let maxCombinedTokens = 32_768
    public static let maxStepsPerBlockCap = 1_024

    public static func fullDiffusionConfig(from base: BlockDiffusionConfig, spanLength: Int) -> BlockDiffusionConfig {
        let span = min(max(1, spanLength), maxAllowedNewTokens)
        var config = base
        config.blockSize = span
        config.maxStepsPerBlock = max(min(base.maxStepsPerBlock, maxStepsPerBlockCap), span)
        config.dualCacheEnabled = false
        return boundedDiffusionConfig(from: config, maxNewTokens: span)
    }

    public static func boundedDiffusionConfig(from base: BlockDiffusionConfig, maxNewTokens: Int) -> BlockDiffusionConfig {
        var config = base
        let effectiveNew = min(max(1, maxNewTokens), maxAllowedNewTokens)
        let boundedBlock = min(max(1, base.blockSize), effectiveNew)
        config.blockSize = boundedBlock
        let stepCap = base.remaskThreshold == nil ? min(boundedBlock, maxStepsPerBlockCap) : maxStepsPerBlockCap
        config.maxStepsPerBlock = min(max(1, base.maxStepsPerBlock), stepCap)
        config.maxSuffixLength = nil
        return config
    }

    public static func compressModeDelta(
        _ delta: MLXArray,
        rank: Int,
        seed: UInt64 = 42
    ) throws(TriADError) -> TriADSVDDeltaFactors {
        guard delta.ndim == 2, delta.dim(0) > 0, delta.dim(1) > 0 else {
            throw .shapeMismatch("triad: delta must be a non-empty 2D tensor, got shape \(delta.shape)")
        }
        let (outDim, inDim) = (delta.dim(0), delta.dim(1))
        guard rank > 0, rank <= min(outDim, inDim) else {
            throw .invalidRank(rank)
        }
        let delta32 = stopGradient(delta.asType(.float32))
        let allFinite = MLX.all(MLX.isFinite(delta32))
        let maxAbs = MLX.max(MLX.abs(delta32))
        eval(allFinite, maxAbs)
        guard allFinite.item(Bool.self) else {
            throw .nonFiniteTensor("triad: delta contains non-finite values")
        }
        let maxAbsVal = Double(maxAbs.item(Float.self))
        if maxAbsVal == 0.0 {
            let zeroQuality = try TriADModeSchedulerCore.evaluateSVDSpectrum(singularValues: [], rank: rank)
            let leftZero = stopGradient(MLXArray.zeros([outDim, rank], dtype: .float32))
            let rightZero = stopGradient(MLXArray.zeros([rank, inDim], dtype: .float32))
            eval(leftZero, rightZero)
            return TriADSVDDeltaFactors(
                leftFactor: leftZero,
                rightFactor: rightZero,
                singularValues: [],
                quality: zeroQuality,
                sourceShape: [outDim, inDim]
            )
        }
        let (left, right, sigma) = factorizeOriented(delta32, rank: rank, seed: seed)
        let scaledDelta = delta32 / Float(maxAbsVal)
        let residual = scaledDelta - matmul(left, right) / Float(maxAbsVal)
        let totalScaledSq = MLX.sum(scaledDelta * scaledDelta)
        let residScaledSq = MLX.sum(residual * residual)
        eval(left, right, sigma, totalScaledSq, residScaledSq)
        let singularValues = try extractSingularValues(sigma)
        let quality = try buildSpectrumQuality(
            singularValues: singularValues,
            rank: rank,
            totalScaledSq: Double(totalScaledSq.item(Float.self)),
            residScaledSq: Double(residScaledSq.item(Float.self)),
            maxAbs: maxAbsVal
        )
        return TriADSVDDeltaFactors(
            leftFactor: left,
            rightFactor: right,
            singularValues: singularValues,
            quality: quality,
            sourceShape: [outDim, inDim]
        )
    }

    public static func applyLowRankDelta(
        to linear: Linear,
        factors: TriADSVDDeltaFactors,
        scale: Float = 1.0
    ) throws(TriADError) -> Linear {
        guard MLXInferenceEngine.restorableForLoRA(linear) else {
            throw .unsupportedLayer("triad: unsupported linear layer type \(type(of: linear))")
        }
        guard scale.isFinite else {
            throw .nonFiniteTensor("triad: low-rank delta scale must be finite")
        }
        let (outDim, inDim) = linear.shape
        guard factors.leftFactor.ndim == 2,
              factors.rightFactor.ndim == 2,
              factors.leftFactor.dim(0) == outDim,
              factors.rightFactor.dim(1) == inDim,
              factors.leftFactor.dim(1) == factors.rightFactor.dim(0),
              factors.leftFactor.dim(1) > 0
        else {
            throw .shapeMismatch("triad: factor shapes \(factors.leftFactor.shape) and \(factors.rightFactor.shape) do not match [\(outDim), \(inDim)]")
        }
        let delta = stopGradient(matmul(factors.leftFactor.asType(.float32), factors.rightFactor.asType(.float32)) * MLXArray(scale))
        let base = SpectralLoRAMath.baseDenseWeight(of: linear)
        let merged = stopGradient(base + delta)
        let finiteCheck = MLX.all(MLX.isFinite(delta)) .&& MLX.all(MLX.isFinite(merged))
        eval(finiteCheck)
        guard finiteCheck.item(Bool.self) else {
            throw .nonFiniteTensor("triad: merged weight delta contains non-finite values")
        }
        return makeDetachedLinear(matching: linear, merged: merged)
    }

    public static func buildAttentionMask(
        mode: TriADDecodingMode,
        sequenceLength: Int,
        blockSize: Int
    ) throws(TriADError) -> MLXArray {
        let matrix = try TriADModeSchedulerCore.attentionMaskMatrix(
            mode: mode,
            sequenceLength: sequenceLength,
            blockSize: blockSize
        )
        guard sequenceLength > 0 else {
            return MLXArray.zeros([0, 0], type: Bool.self)
        }
        var flat: [Bool] = []
        flat.reserveCapacity(sequenceLength * sequenceLength)
        for row in matrix {
            flat.append(contentsOf: row)
        }
        return MLXArray(flat, [sequenceLength, sequenceLength])
    }

    public static func decodeStep(
        model: any LanguageModel,
        mode: TriADDecodingMode,
        request: TriADDecodeRequest,
        epoch: UInt64 = 0,
        cacheRealigned: Bool = false
    ) throws(TriADError) -> TriADDecodeStepOutput {
        let vocabSize = try resolveVocabSize(of: model)
        try validateDecodeRequest(request, validateMask: mode != .autoregressive, vocabSize: vocabSize)
        guard request.maxNewTokens > 0 else {
            return TriADDecodeStepOutput(
                mode: mode,
                fullTokens: request.promptTokens,
                generatedTokens: [],
                lastLogits: nil,
                forwardEvaluations: 0,
                denoisingSteps: 0,
                remaskedTokenCount: 0,
                cacheRealigned: cacheRealigned,
                epoch: epoch
            )
        }
        return switch mode {
        case .autoregressive:
            try decodeAutoregressive(model: model, request: request, epoch: epoch, cacheRealigned: cacheRealigned)
        case .blockDiffusion:
            try decodeDiffusion(model: model, mode: .blockDiffusion, request: request, config: request.blockConfig, epoch: epoch, cacheRealigned: cacheRealigned)
        case .fullDiffusion:
            try decodeDiffusion(
                model: model,
                mode: .fullDiffusion,
                request: request,
                config: fullDiffusionConfig(from: request.blockConfig, spanLength: request.maxNewTokens),
                epoch: epoch,
                cacheRealigned: cacheRealigned
            )
        }
    }
}

extension TriADUnifiedDecoderMLX {
    public static func runScheduledDecode(
        model: any LanguageModel,
        initialState: TriADSchedulerState,
        observations: [TriADStepObservation],
        request: TriADDecodeRequest,
        config: TriADSchedulerConfig
    ) throws(TriADError) -> (state: TriADSchedulerState, decisions: [TriADModeDecision], outputs: [TriADDecodeStepOutput]) {
        _ = try config.validated()
        let vocabSize = try resolveVocabSize(of: model)
        try validateDecodeRequest(request, validateMask: false, vocabSize: vocabSize)
        var state = initialState
        var decisions: [TriADModeDecision] = []
        var outputs: [TriADDecodeStepOutput] = []
        var runningTokens = request.promptTokens
        var remaining = request.maxNewTokens
        let stopSet = request.stopTokenIds.union(request.eosTokenId.map { [$0] } ?? [])
        for observation in observations {
            let (nextState, decision) = try TriADModeSchedulerCore.step(state: state, observation: observation, config: config)
            state = nextState
            decisions.append(decision)
            let budget = min(remaining, decision.effectiveBlockSize)
            guard budget > 0 else { break }
            let stepRequest = TriADDecodeRequest(
                promptTokens: runningTokens,
                maxNewTokens: budget,
                blockConfig: request.blockConfig,
                eosTokenId: request.eosTokenId,
                stopTokenIds: request.stopTokenIds
            )
            let output = try decodeStep(
                model: model,
                mode: decision.selectedMode,
                request: stepRequest,
                epoch: decision.epoch,
                cacheRealigned: decision.requiresCacheRealign
            )
            outputs.append(output)
            runningTokens = output.fullTokens
            remaining = max(0, remaining - output.generatedTokens.count)
            if output.generatedTokens.contains(where: stopSet.contains) || remaining == 0 {
                break
            }
        }
        return (state, decisions, outputs)
    }
}

extension TriADUnifiedDecoderMLX {
    private static func factorizeOriented(
        _ delta32: MLXArray,
        rank: Int,
        seed: UInt64
    ) -> (MLXArray, MLXArray, MLXArray) {
        let (rows, cols) = (delta32.dim(0), delta32.dim(1))
        if rows < cols {
            let (leftT, rightT, sigma) = factorizeTall(delta32.transposed(), rank: rank, seed: seed)
            return (stopGradient(rightT.transposed()), stopGradient(leftT.transposed()), stopGradient(sigma))
        }
        return factorizeTall(delta32, rank: rank, seed: seed)
    }

    private static func factorizeTall(
        _ matrix: MLXArray,
        rank: Int,
        seed: UInt64
    ) -> (MLXArray, MLXArray, MLXArray) {
        let (rows, cols) = (matrix.dim(0), matrix.dim(1))
        let activeRank = min(rank, cols)
        let sketchRank = min(cols, activeRank + AdapterMergeComposer.randomizedOversampling)
        let (u, sigma, vt): (MLXArray, MLXArray, MLXArray)
        if cols <= max(AdapterMergeComposer.exactSVDThreshold, 2 * sketchRank) {
            eval(matrix)
            if rows > cols {
                let (q, r) = MLXLinalg.qr(matrix, stream: .cpu)
                let (uR, sR, vtR) = MLXLinalg.svd(r, stream: .cpu)
                (u, sigma, vt) = (matmul(q, uR), sR, vtR)
            } else {
                (u, sigma, vt) = MLXLinalg.svd(matrix, stream: .cpu)
            }
        } else {
            (u, sigma, vt) = AdapterMergeComposer.randomizedSVD(matrix, sketchRank: sketchRank, seed: seed)
        }
        let rootSigma = sqrt(maximum(sigma[..<activeRank], MLXArray(Float(0))))
        let leftCore = u[0..., ..<activeRank] * rootSigma.expandedDimensions(axis: 0)
        let rightCore = rootSigma.expandedDimensions(axis: 1) * vt[..<activeRank, 0...]
        guard rank > activeRank else {
            return (stopGradient(leftCore), stopGradient(rightCore), stopGradient(sigma))
        }
        let pad = rank - activeRank
        let leftPad = concatenated([leftCore, MLXArray.zeros([rows, pad], dtype: .float32)], axis: 1)
        let rightPad = concatenated([rightCore, MLXArray.zeros([pad, cols], dtype: .float32)], axis: 0)
        return (stopGradient(leftPad), stopGradient(rightPad), stopGradient(sigma))
    }

    private static func buildSpectrumQuality(
        singularValues: [Double],
        rank: Int,
        totalScaledSq: Double,
        residScaledSq: Double,
        maxAbs: Double
    ) throws(TriADError) -> TriADSVDQualityReport {
        guard totalScaledSq.isFinite, residScaledSq.isFinite, maxAbs.isFinite else {
            throw .nonFiniteTensor("triad: Frobenius energy computation overflowed")
        }
        let maxSq = maxAbs * maxAbs
        let totalEnergy = totalScaledSq * maxSq
        guard totalEnergy.isFinite, totalEnergy > 0.0 else {
            throw .invalidSpectrum("triad: invalid total Frobenius energy \(totalEnergy)")
        }
        let residRatio = min(max(residScaledSq / max(totalScaledSq, Double.leastNonzeroMagnitude), 0.0), 1.0)
        let explained = min(max(1.0 - residRatio, 0.0), 1.0)
        let retainedNonZero = singularValues.prefix(rank).filter { $0 > 0.0 }.count
        return TriADSVDQualityReport(
            requestedRank: rank,
            retainedRank: retainedNonZero,
            totalEnergy: totalEnergy,
            retainedEnergy: totalEnergy * explained,
            explainedEnergyRatio: explained,
            relativeFrobeniusError: residRatio.squareRoot()
        )
    }
}

extension TriADUnifiedDecoderMLX {
    private static func resolveVocabSize(of model: any LanguageModel) throws(TriADError) -> Int {
        if let m = model as? RWKV7Model { return m.vocabularySize }
        if let m = model as? Qwen3Model { return m.vocabularySize }
        if let m = model as? LLaDAModel { return m.vocabularySize }
        if let m = model as? LLaDA2MoEModel { return m.vocabularySize }
        let suffixes = ["embeddings.weight", "embed_tokens.weight", "tok_embeddings.weight", "wte.weight", "lm_head.weight"]
        var dims: Set<Int> = []
        for (name, value) in model.parameters().flattened() where value.ndim == 2 && value.dim(0) > 0 {
            if suffixes.contains(where: { name.hasSuffix($0) }) { dims.insert(value.dim(0)) }
        }
        guard dims.count == 1, let resolved = dims.first else {
            throw .invalidConfiguration("triad: unable to determine unambiguous model vocabulary size (found \(dims.sorted()))")
        }
        return resolved
    }

    private static func validateTokenID(_ token: Int, label: String, vocabSize: Int) throws(TriADError) {
        guard token >= 0, Int32(exactly: token) != nil else {
            throw .invalidConfiguration("triad: \(label) token \(token) must be non-negative Int32")
        }
        if token >= vocabSize {
            throw .invalidConfiguration("triad: \(label) token \(token) exceeds vocabSize \(vocabSize)")
        }
    }

    private static func validateDecodeRequest(_ request: TriADDecodeRequest, validateMask: Bool, vocabSize: Int) throws(TriADError) {
        guard request.maxNewTokens >= 0, request.maxNewTokens <= maxAllowedNewTokens else {
            throw .invalidObservation("triad: maxNewTokens \(request.maxNewTokens) out of 0...\(maxAllowedNewTokens)")
        }
        do { _ = try request.blockConfig.validated() } catch {
            throw .invalidConfiguration("triad: invalid block diffusion config \(error)")
        }
        if let maxSuffix = request.blockConfig.maxSuffixLength, maxSuffix < 0 {
            throw .invalidConfiguration("triad: maxSuffixLength must be non-negative")
        }
        let (combined, overflow) = request.promptTokens.count.addingReportingOverflow(request.maxNewTokens)
        guard !overflow, combined <= maxCombinedTokens else {
            throw .invalidObservation("triad: combined token budget exceeds \(maxCombinedTokens)")
        }
        if request.maxNewTokens > 0 && request.promptTokens.isEmpty {
            throw .invalidObservation("triad: promptTokens must not be empty when maxNewTokens > 0")
        }
        for tok in request.promptTokens { try validateTokenID(tok, label: "prompt", vocabSize: vocabSize) }
        if let eos = request.eosTokenId { try validateTokenID(eos, label: "eos", vocabSize: vocabSize) }
        for stop in request.stopTokenIds { try validateTokenID(stop, label: "stop", vocabSize: vocabSize) }
        if validateMask {
            try validateTokenID(request.blockConfig.maskTokenId, label: "mask", vocabSize: vocabSize)
        }
    }
}

extension TriADUnifiedDecoderMLX {
    private static func extractSingularValues(_ sigma: MLXArray) throws(TriADError) -> [Double] {
        let raw = sigma.asType(.float32).asArray(Float.self)
        var result: [Double] = []
        result.reserveCapacity(raw.count)
        for value in raw {
            guard value.isFinite else {
                throw .nonFiniteTensor("triad: SVD produced a non-finite singular value")
            }
            result.append(max(0.0, Double(value)))
        }
        return result
    }

    private static func makeDetachedLinear(matching linear: Linear, merged: MLXArray) -> Linear {
        let detachedBias = linear.bias.map(PALNGSupport.snapshot)
        if let nf4 = linear as? NF4Linear {
            let fused = NF4Linear(dense: merged, bias: detachedBias, groupSize: nf4.groupSize)
            fused.train(nf4.training)
            return fused
        }
        if let rgs = linear as? Raon1GlobalScaledLinear {
            let dtype = PEFTLoRAReader.computeType(of: rgs)
            let pack = QuantAlignedQuantizer.repackNVFP4(merged, dtype: dtype, directGlobalScale: true)
            let fused = Raon1GlobalScaledLinear(
                weight: PALNGSupport.snapshot(pack.wq),
                scales: PALNGSupport.snapshot(pack.scales),
                globalScale: PALNGSupport.snapshot(pack.globalScale),
                bias: detachedBias
            )
            fused.train(rgs.training)
            fused.freeze()
            return fused
        }
        if let ql = linear as? QuantizedLinear {
            let temp = BasisLayerSupport.fusedQuantizedMergedLinear(ql, merged: merged)
            let snap = QuantizedSnapshot(temp)
            let fused = QuantizedLinear(
                weight: snap.weight,
                bias: detachedBias,
                scales: snap.scales,
                biases: snap.biases,
                groupSize: temp.groupSize,
                bits: temp.bits,
                mode: temp.mode,
                globalScale: snap.globalScale
            )
            fused.train(ql.training)
            fused.freeze()
            return fused
        }
        let fused = Linear(weight: PALNGSupport.snapshot(merged.asType(linear.weight.dtype)), bias: detachedBias)
        fused.train(linear.training)
        return fused
    }
}

extension TriADUnifiedDecoderMLX {
    private static func decodeAutoregressive(
        model: any LanguageModel,
        request: TriADDecodeRequest,
        epoch: UInt64,
        cacheRealigned: Bool
    ) throws(TriADError) -> TriADDecodeStepOutput {
        let caches: [any KVCache]
        do {
            caches = try model.newCache(parameters: nil)
        } catch {
            throw .modelError("triad: failed to allocate KV cache \(error)")
        }
        let stopSet = request.stopTokenIds.union(request.eosTokenId.map { [$0] } ?? [])
        let promptInt32 = request.promptTokens.map(Int32.init)
        var currentTokens = MLXArray(promptInt32)[.newAxis, 0...]
        var state: LMOutput.State?
        var generated: [Int] = []
        generated.reserveCapacity(request.maxNewTokens)
        var lastLogits: MLXArray?
        var forwardCount = 0
        for _ in 0 ..< request.maxNewTokens {
            let output = model(LMInput.Text(tokens: currentTokens), cache: caches, state: state)
            state = output.state
            forwardCount += 1
            let seqLen = output.logits.dim(1)
            let stepLogits = stopGradient(output.logits[0..., (seqLen - 1) ..< seqLen, 0...])
            let finiteLogits = MLX.all(MLX.isFinite(stepLogits))
            let nextTokenArr = MLX.argMax(stepLogits[0, 0].asType(.float32), axis: -1)
            eval(stepLogits, finiteLogits, nextTokenArr)
            guard finiteLogits.item(Bool.self) else {
                throw .nonFiniteTensor("triad: autoregressive logits contain non-finite values")
            }
            let nextToken = Int(nextTokenArr.item(Int32.self))
            guard nextToken >= 0, Int32(exactly: nextToken) != nil, nextToken < stepLogits.dim(-1) else {
                throw .invalidConfiguration("triad: generated token \(nextToken) out of vocabulary bounds")
            }
            generated.append(nextToken)
            lastLogits = stepLogits
            if stopSet.contains(nextToken) {
                break
            }
            currentTokens = MLXArray([Int32(nextToken)])[.newAxis, 0...]
        }
        return TriADDecodeStepOutput(
            mode: .autoregressive,
            fullTokens: request.promptTokens + generated,
            generatedTokens: generated,
            lastLogits: lastLogits,
            forwardEvaluations: forwardCount,
            denoisingSteps: 0,
            remaskedTokenCount: 0,
            cacheRealigned: cacheRealigned,
            epoch: epoch
        )
    }

    private static func decodeDiffusion(
        model: any LanguageModel,
        mode: TriADDecodingMode,
        request: TriADDecodeRequest,
        config: BlockDiffusionConfig,
        epoch: UInt64,
        cacheRealigned: Bool
    ) throws(TriADError) -> TriADDecodeStepOutput {
        let adapter: LanguageModelBlockAdapter
        do {
            adapter = try LanguageModelBlockAdapter(model)
        } catch {
            throw .modelError("triad: failed to adapt model for Fast-dLLM \(error)")
        }
        var fastRequest = FastDLLMRequest(
            promptTokens: request.promptTokens,
            maxNewTokens: request.maxNewTokens,
            eosTokenId: request.eosTokenId
        )
        fastRequest.stopTokenIds = request.stopTokenIds
        let boundedConfig = boundedDiffusionConfig(from: config, maxNewTokens: request.maxNewTokens)
        let result = FastDLLMRunner.generate(model: adapter, request: fastRequest, config: boundedConfig)
        return TriADDecodeStepOutput(
            mode: mode,
            fullTokens: result.tokens,
            generatedTokens: result.generatedTokens,
            lastLogits: nil,
            forwardEvaluations: result.forwardEvaluations,
            denoisingSteps: result.denoisingSteps,
            remaskedTokenCount: result.remaskedTokenCount,
            cacheRealigned: cacheRealigned,
            epoch: epoch
        )
    }
}
