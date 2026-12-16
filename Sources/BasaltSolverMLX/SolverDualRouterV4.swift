import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct MacroDomainRouterOutput {
    public let familyLogits: MLXArray
    public let familyProbs: MLXArray
    public let headLogits: MLXArray
    public let headProbs: MLXArray
    public let macroSlotBias: MLXArray
    public let predictedFamilies: MLXArray
    public let predictedHeadFamilies: MLXArray
}

public struct TokenMoEBlockV4Output {
    public let output: MLXArray
    public let routerLogits: MLXArray
    public let cleanScores: MLXArray
    public let selectedIndices: MLXArray
    public let mixtureWeights: MLXArray
    public let entropy: MLXArray
}

public struct DualRouterV4ForwardOutput {
    public let pooledLatent: MLXArray
    public let operatorVector: MLXArray
    public let macroOutput: MacroDomainRouterOutput
    public let layerMoEOutputs: [TokenMoEBlockV4Output]
    public let policyLogits: MLXArray
    public let policyProbs: MLXArray
    public let value: MLXArray
    public let cubelessEquityLogits: MLXArray
    public let cubelessEquity5: MLXArray
    public let cubelessEquityScalar: MLXArray
    public let effectiveValue: MLXArray
}

public final class SolverSwiGLUExpert: Module {
    @ModuleInfo(key: "gate_proj") public var gateProj: Linear
    @ModuleInfo(key: "up_proj") public var upProj: Linear
    @ModuleInfo(key: "down_proj") public var downProj: Linear

    public init(dimensions: Int, intermediateDimensions: Int) {
        _gateProj.wrappedValue = Linear(dimensions, intermediateDimensions, bias: false)
        _upProj.wrappedValue = Linear(dimensions, intermediateDimensions, bias: false)
        _downProj.wrappedValue = Linear(intermediateDimensions, dimensions, bias: false)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let f = x.asType(.float32)
        return downProj(silu(gateProj(f)) * upProj(f))
    }
}

public final class SolverSwitchLinear: Module {
    @ParameterInfo(key: "weight") public var weight: MLXArray

    public let inputDims: Int
    public let outputDims: Int
    public let numExperts: Int

    public init(inputDims: Int, outputDims: Int, numExperts: Int, seed: UInt64 = 1) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts
        let bound = 1.0 / sqrt(Float(max(1, inputDims)))
        _weight.wrappedValue = MLXRandom.uniform(
            low: -bound,
            high: bound,
            [numExperts, outputDims, inputDims],
            dtype: .float32,
            key: MLXRandom.key(seed)
        )
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, indices: MLXArray) -> MLXArray {
        MLX.gatherMM(
            x.asType(.float32),
            weight.asType(.float32).swappedAxes(-1, -2),
            rhsIndices: indices.asType(.uint32),
            sortedIndices: false
        )
    }
}

public final class SolverSwitchGLU: Module {
    @ModuleInfo(key: "gate_proj") public var gateProj: SolverSwitchLinear
    @ModuleInfo(key: "up_proj") public var upProj: SolverSwitchLinear
    @ModuleInfo(key: "down_proj") public var downProj: SolverSwitchLinear

    public let inputDims: Int
    public let intermediateDims: Int
    public let numExperts: Int

    public init(inputDims: Int, intermediateDims: Int, numExperts: Int, seed: UInt64 = 1) {
        self.inputDims = inputDims
        self.intermediateDims = intermediateDims
        self.numExperts = numExperts
        _gateProj.wrappedValue = SolverSwitchLinear(
            inputDims: inputDims, outputDims: intermediateDims, numExperts: numExperts, seed: seed)
        _upProj.wrappedValue = SolverSwitchLinear(
            inputDims: inputDims, outputDims: intermediateDims, numExperts: numExperts, seed: seed &+ 1)
        _downProj.wrappedValue = SolverSwitchLinear(
            inputDims: intermediateDims, outputDims: inputDims, numExperts: numExperts, seed: seed &+ 2)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray {
        let leading = Array(x.shape.dropLast())
        let xExp = x.asType(.float32).reshaped(leading + [1, 1, inputDims])
        let gate = gateProj(xExp, indices: indices)
        let up = upProj(xExp, indices: indices)
        let mid = silu(gate) * up
        let expertsOut = downProj(mid, indices: indices).squeezed(axis: -2)
        return MLX.sum(expertsOut * weights.asType(.float32).expandedDimensions(axis: -1), axis: -2)
    }
}

public final class SolverMacroDomainRouter: Module {
    @ModuleInfo(key: "trunk") public var trunk: Linear
    @ModuleInfo(key: "family_gate") public var familyGate: Linear
    @ModuleInfo(key: "head_gate") public var headGate: Linear
    @ModuleInfo(key: "slot_bias_proj") public var slotBiasProj: Linear

    public let numRoutedExperts: Int
    public let macroSlotBiasScale: Float

    public init(config: TSV4DualRouterConfig, macroSlotBiasScale: Float = 0.25) {
        let d = config.latentDimensions
        let hidden = max(32, d)
        self.numRoutedExperts = config.numRoutedExperts
        self.macroSlotBiasScale = macroSlotBiasScale
        _trunk.wrappedValue = Linear(d, hidden)
        _familyGate.wrappedValue = Linear(hidden, config.macroFamilyCount)
        _headGate.wrappedValue = Linear(hidden, config.headFamilyCount)
        _slotBiasProj.wrappedValue = Linear(config.macroFamilyCount, config.numRoutedExperts, bias: false)
        super.init()
    }

    public func callAsFunction(_ latent: MLXArray, domainHint: MLXArray? = nil) -> MacroDomainRouterOutput {
        let h = silu(trunk(latent.asType(.float32)))
        var famLogits = familyGate(h).asType(.float32)
        if let domainHint {
            famLogits = famLogits + domainHint.asType(.float32)
        }
        let famProbs = softmax(famLogits, axis: -1)
        let hdLogits = headGate(h).asType(.float32)
        let hdProbs = softmax(hdLogits, axis: -1)
        let rawSlot = tanh(slotBiasProj(famProbs).asType(.float32)) * MLXArray(macroSlotBiasScale)
        let centeredSlot = rawSlot - MLX.mean(rawSlot, axis: -1, keepDims: true)
        let predFam = stopGradient(argMax(famProbs, axis: -1)).asType(.int32)
        let predHead = stopGradient(argMax(hdProbs, axis: -1)).asType(.int32)
        return MacroDomainRouterOutput(
            familyLogits: famLogits,
            familyProbs: famProbs,
            headLogits: hdLogits,
            headProbs: hdProbs,
            macroSlotBias: centeredSlot,
            predictedFamilies: predFam,
            predictedHeadFamilies: predHead
        )
    }
}

public final class SolverTokenMoEBlockV4: Module {
    @ModuleInfo(key: "gate") public var gate: Linear
    @ModuleInfo(key: "switch_mlp") public var switchMLP: SolverSwitchGLU
    @ModuleInfo(key: "shared_experts") public var sharedExperts: [SolverSwiGLUExpert]

    public let numSharedExperts: Int
    public let numRoutedExperts: Int
    public let tokenTopK: Int
    public let biasUpdateRate: Float
    public let maxLoadBias: Float
    public var routerLoadBias: [Float]

    public init(config: TSV4DualRouterConfig, seed: UInt64 = 1) {
        let d = config.latentDimensions
        self.numSharedExperts = config.numSharedExperts
        self.numRoutedExperts = config.numRoutedExperts
        self.tokenTopK = min(config.tokenTopK, config.numRoutedExperts)
        self.biasUpdateRate = config.biasUpdateRate
        self.maxLoadBias = config.maxRouterLoadBias
        self.routerLoadBias = TSV4LoadBiasMath.projectZeroMeanBounded(
            config.routerLoadBias,
            maxBias: config.maxRouterLoadBias
        )
        _gate.wrappedValue = Linear(d, config.numRoutedExperts, bias: false)
        _switchMLP.wrappedValue = SolverSwitchGLU(
            inputDims: d,
            intermediateDims: config.moeIntermediateSize,
            numExperts: config.numRoutedExperts,
            seed: seed
        )
        _sharedExperts.wrappedValue = (0 ..< config.numSharedExperts).map { _ in
            SolverSwiGLUExpert(dimensions: d, intermediateDimensions: config.moeIntermediateSize)
        }
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, macroSlotBias: MLXArray? = nil) -> TokenMoEBlockV4Output {
        let f = x.asType(.float32)
        let rawLogits = gate(f).asType(.float32)
        let cleanScores = softmax(rawLogits, axis: -1)
        let entropy = -MLX.sum(cleanScores * MLX.log(MLX.maximum(cleanScores, MLXArray(Float(1e-12)))), axis: -1)
        var selectionScores = cleanScores + MLXArray(routerLoadBias)
        let alignedMacro = macroSlotBias.map { broadcast(alignMacroBias($0, xRank: f.ndim), to: rawLogits.shape) }
        if let alignedMacro {
            selectionScores = selectionScores + alignedMacro
        }
        let selectedIndices = stopGradient(argSort(-selectionScores, axis: -1)[.ellipsis, ..<tokenTopK]).asType(.int32)
        var topScores = takeAlong(cleanScores, selectedIndices, axis: -1)
        if let alignedMacro {
            let selectedMacro = takeAlong(alignedMacro, selectedIndices, axis: -1)
            topScores = topScores * sigmoid(selectedMacro)
        }
        let denom = MLX.maximum(MLX.sum(topScores, axis: -1, keepDims: true), MLXArray(Float(1e-12)))
        let mixtureWeights = topScores / denom
        let routedOut = switchMLP(f, indices: selectedIndices, weights: mixtureWeights)
        var sharedOut = MLXArray.zeros(like: routedOut)
        for expert in sharedExperts {
            sharedOut = sharedOut + expert(f)
        }
        return TokenMoEBlockV4Output(
            output: routedOut + sharedOut,
            routerLogits: rawLogits,
            cleanScores: cleanScores,
            selectedIndices: selectedIndices,
            mixtureWeights: mixtureWeights,
            entropy: entropy
        )
    }

    private func alignMacroBias(_ bias: MLXArray, xRank: Int) -> MLXArray {
        let f = bias.asType(.float32)
        if xRank == 3, f.ndim == 2 {
            return f.expandedDimensions(axis: 1)
        }
        return f
    }
}

extension SolverTokenMoEBlockV4 {
    public func dispatchCounts(selectedIndices: MLXArray) -> (counts: [Int], totalTokens: Int) {
        let flat = selectedIndices.asType(.int32).asArray(Int32.self)
        var counts = [Int](repeating: 0, count: numRoutedExperts)
        for rawIdx in flat {
            let idx = Int(rawIdx)
            if idx >= 0, idx < numRoutedExperts {
                counts[idx] += 1
            }
        }
        let tokens = max(0, flat.count / max(1, tokenTopK))
        return (counts, tokens)
    }

    public func telemetry(selectedIndices: MLXArray) -> TSV4RouterTelemetry {
        let (counts, tokens) = dispatchCounts(selectedIndices: selectedIndices)
        return TSV4LoadBiasMath.evaluateTelemetry(counts: counts, totalTokens: tokens)
    }

    @discardableResult
    public func updateLoadBias(selectedIndices: MLXArray, stepRate: Float? = nil) -> TSV4RouterTelemetry {
        let (counts, tokens) = dispatchCounts(selectedIndices: selectedIndices)
        routerLoadBias = TSV4LoadBiasMath.updateLoadBias(
            bias: routerLoadBias,
            counts: counts,
            stepRate: stepRate ?? biasUpdateRate,
            maxBias: maxLoadBias
        )
        return TSV4LoadBiasMath.evaluateTelemetry(counts: counts, totalTokens: tokens)
    }

    public func setLoadBias(_ newBias: [Float]) {
        guard newBias.count == numRoutedExperts else { return }
        routerLoadBias = TSV4LoadBiasMath.projectZeroMeanBounded(newBias, maxBias: maxLoadBias)
    }
}

public final class SolverV4TransformerMoEBlock: Module {
    @ModuleInfo(key: "norm1") public var norm1: RMSNorm
    @ModuleInfo(key: "attn") public var attn: SolverAttention
    @ModuleInfo(key: "norm2") public var norm2: RMSNorm
    @ModuleInfo(key: "moe") public var moe: SolverTokenMoEBlockV4

    public init(config: TSV4DualRouterConfig, seed: UInt64 = 1) {
        let d = config.latentDimensions
        _norm1.wrappedValue = RMSNorm(dimensions: d)
        _attn.wrappedValue = SolverAttention(dimensions: d, heads: config.attentionHeads)
        _norm2.wrappedValue = RMSNorm(dimensions: d)
        _moe.wrappedValue = SolverTokenMoEBlockV4(config: config, seed: seed)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, macroSlotBias: MLXArray? = nil) -> (hidden: MLXArray, moeOutput: TokenMoEBlockV4Output) {
        let n1 = norm1(x)
        let h = x + attn(n1, keysValues: n1)
        let moeOut = moe(norm2(h), macroSlotBias: macroSlotBias)
        return (h + moeOut.output, moeOut)
    }
}

public final class SolverDualRouterV4Model: Module {
    public let config: TSV4DualRouterConfig

    @ModuleInfo(key: "token_embed") public var tokenEmbed: Embedding
    @ParameterInfo(key: "pos_embed") public var posEmbed: MLXArray
    @ModuleInfo(key: "goal_embed") public var goalEmbed: Embedding
    @ParameterInfo(key: "goal_pos") public var goalPos: MLXArray
    @ModuleInfo(key: "macro_router") public var macroRouter: SolverMacroDomainRouter
    @ModuleInfo(key: "blocks") public var blocks: [SolverV4TransformerMoEBlock]
    @ModuleInfo(key: "final_norm") public var finalNorm: RMSNorm
    @ModuleInfo(key: "operator_proj") public var operatorProj: Linear
    @ModuleInfo(key: "action_head") public var actionHead: Linear
    @ModuleInfo(key: "value_head") public var valueHead: Linear
    @ModuleInfo(key: "cubeless_equity_head") public var cubelessEquityHead: Linear

    public init(config: TSV4DualRouterConfig, seed: UInt64 = 1) {
        self.config = config
        let d = config.latentDimensions
        _tokenEmbed.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: d)
        _posEmbed.wrappedValue = MLXArray(Float(0.25)) * MLXRandom.normal(
            [1, config.observationLength, d], dtype: .float32, key: MLXRandom.key(seed))
        _goalEmbed.wrappedValue = Embedding(embeddingCount: config.goalVocabSize, dimensions: d)
        _goalPos.wrappedValue = MLXArray(Float(0.25)) * MLXRandom.normal(
            [1, config.goalLength, d], dtype: .float32, key: MLXRandom.key(seed &+ 1))
        _macroRouter.wrappedValue = SolverMacroDomainRouter(config: config)
        _blocks.wrappedValue = (0 ..< config.condLayers).map { idx in
            SolverV4TransformerMoEBlock(config: config, seed: seed &+ UInt64(idx * 17 + 10))
        }
        _finalNorm.wrappedValue = RMSNorm(dimensions: d)
        _operatorProj.wrappedValue = Linear(d, config.operatorDimensions)
        _actionHead.wrappedValue = Linear(config.operatorDimensions, config.actionCount, bias: false)
        _valueHead.wrappedValue = Linear(d, 1)
        _cubelessEquityHead.wrappedValue = Linear(d, 5)
        super.init()
    }
}

extension SolverDualRouterV4Model {
    public func encodeInitialLatent(tokens: MLXArray, goalTokens: MLXArray? = nil) -> (sequence: MLXArray, latent: MLXArray) {
        let seq = tokenEmbed(tokens).asType(.float32) + posEmbed
        let obsLatent = SolverMath.rmsNorm0(MLX.mean(seq, axis: 1))
        guard let goalTokens else {
            return (seq, obsLatent)
        }
        let goalSeq = goalEmbed(goalTokens).asType(.float32) + goalPos
        let goalLatent = SolverMath.rmsNorm0(MLX.mean(goalSeq, axis: 1))
        return (seq, SolverMath.rmsNorm0(obsLatent + goalLatent))
    }

    public func forwardUnmasked(
        tokens: MLXArray,
        goalTokens: MLXArray? = nil,
        domainHint: MLXArray? = nil,
        updateLoadBias: Bool = false
    ) -> DualRouterV4ForwardOutput {
        let (seq, routerLatent) = encodeInitialLatent(tokens: tokens, goalTokens: goalTokens)
        let macroOut = macroRouter(routerLatent, domainHint: domainHint)
        var h = seq
        var layerOutputs: [TokenMoEBlockV4Output] = []
        layerOutputs.reserveCapacity(blocks.count)
        for block in blocks {
            let step = block(h, macroSlotBias: macroOut.macroSlotBias)
            h = step.hidden
            layerOutputs.append(step.moeOutput)
        }
        if updateLoadBias {
            _ = updateAllLoadBiases(from: layerOutputs)
        }
        let pooled = SolverMath.rmsNorm0(MLX.mean(finalNorm(h), axis: 1))
        let opVec = SolverMath.l2Normalize(operatorProj(pooled))
        let rawPolicy = actionHead(opVec).asType(.float32)
        let policyProbs = softmax(rawPolicy, axis: -1)
        let value = tanh(valueHead(pooled).asType(.float32).squeezed(axis: -1))
        let equityLogits = cubelessEquityHead(pooled).asType(.float32)
        let (equity5, equityScalar) = Self.decodeCubelessEquity5(equityLogits)
        let effectiveValue = macroOut.headProbs[0..., 0] * value + macroOut.headProbs[0..., 1] * equityScalar
        return DualRouterV4ForwardOutput(
            pooledLatent: pooled,
            operatorVector: opVec,
            macroOutput: macroOut,
            layerMoEOutputs: layerOutputs,
            policyLogits: rawPolicy,
            policyProbs: policyProbs,
            value: value,
            cubelessEquityLogits: equityLogits,
            cubelessEquity5: equity5,
            cubelessEquityScalar: equityScalar,
            effectiveValue: effectiveValue
        )
    }

    public func forward(
        tokens: MLXArray,
        goalTokens: MLXArray? = nil,
        legalMasks: [ActionMask]? = nil,
        domainHint: MLXArray? = nil,
        updateLoadBias: Bool = false
    ) throws -> DualRouterV4ForwardOutput {
        let raw = forwardUnmasked(
            tokens: tokens, goalTokens: goalTokens, domainHint: domainHint, updateLoadBias: updateLoadBias)
        guard let legalMasks else { return raw }
        let (maskedLogits, maskedProbs) = try resolvePolicy(logits: raw.policyLogits, legalMasks: legalMasks)
        return DualRouterV4ForwardOutput(
            pooledLatent: raw.pooledLatent,
            operatorVector: raw.operatorVector,
            macroOutput: raw.macroOutput,
            layerMoEOutputs: raw.layerMoEOutputs,
            policyLogits: maskedLogits,
            policyProbs: maskedProbs,
            value: raw.value,
            cubelessEquityLogits: raw.cubelessEquityLogits,
            cubelessEquity5: raw.cubelessEquity5,
            cubelessEquityScalar: raw.cubelessEquityScalar,
            effectiveValue: raw.effectiveValue
        )
    }

    public static func decodeCubelessEquity5(_ logits: MLXArray) -> (probs5: MLXArray, scalarEquity: MLXArray) {
        let f = logits.asType(.float32)
        let pWin = sigmoid(f[0..., 0 ..< 1])
        let pGammon = pWin * sigmoid(f[0..., 1 ..< 2])
        let pBackgammon = pGammon * sigmoid(f[0..., 2 ..< 3])
        let pLoseGammon = (MLXArray(Float(1)) - pWin) * sigmoid(f[0..., 3 ..< 4])
        let pLoseBackgammon = pLoseGammon * sigmoid(f[0..., 4 ..< 5])
        let probs5 = concatenated([pWin, pGammon, pBackgammon, pLoseGammon, pLoseBackgammon], axis: -1)
        let scalar = (MLXArray(Float(2)) * pWin - MLXArray(Float(1)))
            + (pGammon - pLoseGammon)
            + (pBackgammon - pLoseBackgammon)
        return (probs5, scalar.squeezed(axis: -1))
    }

    public func perLayerTelemetry(from outputs: [TokenMoEBlockV4Output]) -> [TSV4RouterTelemetry] {
        zip(blocks, outputs).map { block, output in
            block.moe.telemetry(selectedIndices: output.selectedIndices)
        }
    }

    @discardableResult
    public func updateAllLoadBiases(from outputs: [TokenMoEBlockV4Output], stepRate: Float? = nil) -> [TSV4RouterTelemetry] {
        zip(blocks, outputs).map { block, output in
            block.moe.updateLoadBias(selectedIndices: output.selectedIndices, stepRate: stepRate)
        }
    }

    private func resolvePolicy(logits: MLXArray, legalMasks: [ActionMask]?) throws -> (logits: MLXArray, probs: MLXArray) {
        guard let legalMasks else {
            return (logits, softmax(logits, axis: -1))
        }
        let b = logits.dim(0)
        guard legalMasks.count == b else { throw SolverDecodeError.batchSizeMismatch }
        var maskArray = [Bool](repeating: false, count: b * config.actionCount)
        for (row, mask) in legalMasks.enumerated() {
            var validInRow = 0
            mask.forEach { act in
                if act >= 0 && act < config.actionCount {
                    maskArray[row * config.actionCount + act] = true
                    validInRow += 1
                }
            }
            guard validInRow > 0 else { throw SolverDecodeError.emptyLegalMask }
        }
        let boolTensor = MLXArray(maskArray).reshaped(b, config.actionCount)
        let masked = MLX.where(boolTensor, logits, MLXArray(-Float.infinity, dtype: .float32))
        return (masked, softmax(masked, axis: -1))
    }
}
