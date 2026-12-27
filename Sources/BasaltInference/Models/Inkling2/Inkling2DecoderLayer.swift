import Foundation
import MLX
import MLXLMCommon
import MLXNN

private let compiledResidual = compile(shapeless: true) { (residual: MLXArray, update: MLXArray) -> MLXArray in
    (residual + update.asType(.float32)).asType(update.dtype)
}

final class Inkling2DecoderLayer: Module, CompiledTraceInvalidating {
    let index: Int
    let global: Bool
    let blockBoundary: Bool
    let kernel: Int
    let steps = Inkling2CompiledSteps()
    var parameterGeneration: UInt64 = 0

    var combinedParameterGeneration: UInt64 {
        parameterGeneration &+ attention.relativeLogits.parameterGeneration
    }

    func invalidate() {
        parameterGeneration &+= 1
        steps.reset(to: [], fusedRelPos: false, generation: 0)
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        do {
            let updated = try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
            updated.invalidateCompiledTraces()
            return updated
        } catch {
            invalidateCompiledTraces()
            throw error
        }
    }

    @discardableResult
    override func update(
        modules: ModuleChildren,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        do {
            let updated = try super.update(modules: modules, verify: verify, path: path, modulePath: modulePath)
            updated.invalidateCompiledTraces()
            return updated
        } catch {
            invalidateCompiledTraces()
            throw error
        }
    }

    @ModuleInfo(key: "attention_input") var attentionInput: Inkling2Query?
    @ModuleInfo(key: "mlp_input") var mlpInput: Inkling2Query
    @ModuleInfo(key: "self_attn") var attention: Inkling2Attention
    @ModuleInfo(key: "mlp") var mlp: Inkling2SparseMoE
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "post_attention_convolution") var postAttentionConv: Inkling2ShortConvolution
    @ModuleInfo(key: "post_mlp_convolution") var postMLPConv: Inkling2ShortConvolution
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm?
    @ModuleInfo(key: "q_input_layernorm") var queryNorm: RMSNorm?
    @ModuleInfo(key: "k_input_layernorm") var keyNorm: RMSNorm?
    @ModuleInfo(key: "v_input_layernorm") var valueNorm: RMSNorm?
    @ModuleInfo(key: "q_message_gate") var queryGate: Inkling2MessageGate?
    @ModuleInfo(key: "k_message_gate") var keyGate: Inkling2MessageGate?
    @ModuleInfo(key: "v_message_gate") var valueGate: Inkling2MessageGate?
    @ModuleInfo(key: "mlp_message_gate") var mlpGate: Inkling2MessageGate?

    init(_ config: Inkling2Configuration, index: Int) {
        self.index = index
        global = !config.localLayers.contains(index)
        blockBoundary = index.isMultiple(of: config.layersPerResidualBlock)
        kernel = config.shortConvKernel
        let dims = config.hiddenSize
        if index > 0 { _attentionInput.wrappedValue = Inkling2Query(rows: global ? 3 : 1, dims: dims) }
        _mlpInput.wrappedValue = Inkling2Query(rows: 1, dims: dims)
        _attention.wrappedValue = Inkling2Attention(config, global: global)
        _mlp.wrappedValue = Inkling2SparseMoE(config)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: dims, eps: config.rmsNormEps)
        _postAttentionConv.wrappedValue = Inkling2ShortConvolution(dims: dims, kernel: kernel)
        _postMLPConv.wrappedValue = Inkling2ShortConvolution(dims: dims, kernel: kernel)
        if global {
            _queryNorm.wrappedValue = RMSNorm(dimensions: dims, eps: config.rmsNormEps)
            _keyNorm.wrappedValue = RMSNorm(dimensions: dims, eps: config.rmsNormEps)
            _valueNorm.wrappedValue = RMSNorm(dimensions: dims, eps: config.rmsNormEps)
        } else {
            _inputNorm.wrappedValue = RMSNorm(dimensions: dims, eps: config.rmsNormEps)
        }
        if let loop = config.loop, (loop.coreStart ..< loop.coreEnd).contains(index) {
            _queryGate.wrappedValue = Inkling2MessageGate(dims: dims, rank: loop.gateRank)
            _keyGate.wrappedValue = Inkling2MessageGate(dims: dims, rank: loop.gateRank)
            _valueGate.wrappedValue = Inkling2MessageGate(dims: dims, rank: loop.gateRank)
            _mlpGate.wrappedValue = Inkling2MessageGate(dims: dims, rank: loop.gateRank)
        }
    }

    func callAsFunction(
        _ hidden: MLXArray,
        blocks: MLXArray?,
        cache: KVCache?,
        conv: ArraysCache?,
        messages: MLXArray?,
        probe: (any ForwardProbe)? = nil
    ) -> (MLXArray, MLXArray?) {
        let ctx = probe.map { Inkling2VisitContext(probe: $0) }
        return callAsFunction(
            hidden, blocks: blocks, cache: cache, conv: conv,
            messages: messages, visitContext: ctx
        )
    }

    func callAsFunction(
        _ hidden: MLXArray,
        blocks: MLXArray?,
        cache: KVCache?,
        conv: ArraysCache?,
        messages: MLXArray?,
        visitContext: Inkling2VisitContext?
    ) -> (MLXArray, MLXArray?) {
        let skipActive = visitContext?.isTailSkipActive == true
        let probe = visitContext?.probe
        if probe == nil, !skipActive, (1 ... Self.compiledRows).contains(hidden.dim(1)), !training,
           let out = compiledDecodeFast(hidden, blocks: blocks, cache: cache, conv: conv, messages: messages) { return out }
        return eager(
            hidden, blocks: blocks, cache: cache, conv: conv,
            messages: messages, visitContext: visitContext
        )
    }

    static let compiledRows = 8

    func eager(
        _ hidden: MLXArray,
        blocks: MLXArray?,
        cache: KVCache?,
        conv: ArraysCache?,
        messages: MLXArray?,
        visitContext: Inkling2VisitContext? = nil
    ) -> (MLXArray, MLXArray?) {
        let probe = visitContext?.probe
        let dtype = hidden.dtype
        var states: [MLXArray?] = (0 ..< 4).map { conv?[$0] }
        let normedResidual = Inkling2Ops.unitRMS(hidden)
        let inputs = attentionInputs(hidden, mixed: attentionInput.map { $0(blocks!, normedResidual) }, messages: messages, dtype: dtype)
        let attended = attendEager(inputs, cache: cache, conv: &states)
        let (afterAttention, attentionWindow) = postAttentionConv(attended, state: states[2])
        states[2] = attentionWindow
        var blocks = blocks
        var residual = afterAttention.asType(.float32)
        if blockBoundary {
            let block = normedResidual.expandedDimensions(axis: 0)
            blocks = blocks.map { concatenated([$0, block], axis: 0) } ?? block
        } else {
            residual = hidden.asType(.float32) + residual
        }
        var x = mlpInput(blocks!, Inkling2Ops.unitRMS(residual))[.ellipsis, 0, 0...]
        if let mlpGate, let messages { x = mlpGate(x, message: messages[.ellipsis, 3, 0...]) }
        let mlpInputHidden = postAttentionNorm(x).asType(dtype)
        let mlpOut = (visitContext?.isTailSkipActive == true)
            ? mlp.forwardTailSkipGPU(mlpInputHidden, probe: probe, layer: index, visitContext: visitContext!)
            : mlp(mlpInputHidden, probe: probe, layer: index, visitContext: visitContext)
        let (afterMLP, mlpWindow) = postMLPConv(mlpOut, state: states[3])
        states[3] = mlpWindow
        if let conv {
            let windows = states.compactMap { $0 }
            Inkling2Ops.commit(windows.map { Inkling2Ops.convState($0, kernel: kernel) }, windows: windows, count: hidden.dim(1), to: conv)
        }
        return (compiledResidual(residual, afterMLP), blocks)
    }

    func attentionInputs(_ hidden: MLXArray, mixed: MLXArray?, messages: MLXArray?, dtype: DType) -> Inkling2AttentionInputs {
        var (q, k, v) = global
            ? (mixed?[.ellipsis, 0, 0...] ?? hidden, mixed?[.ellipsis, 1, 0...] ?? hidden, mixed?[.ellipsis, 2, 0...] ?? hidden)
            : (mixed?[.ellipsis, 0, 0...] ?? hidden, mixed?[.ellipsis, 0, 0...] ?? hidden, mixed?[.ellipsis, 0, 0...] ?? hidden)
        if let messages, let queryGate, let keyGate, let valueGate {
            q = queryGate(q, message: messages[.ellipsis, 0, 0...])
            k = keyGate(k, message: messages[.ellipsis, 1, 0...])
            v = valueGate(v, message: messages[.ellipsis, 2, 0...])
        }
        if let queryNorm, let keyNorm, let valueNorm {
            return Inkling2AttentionInputs(query: queryNorm(q).asType(dtype), key: keyNorm(k).asType(dtype), value: valueNorm(v).asType(dtype))
        }
        let norm = inputNorm!
        return Inkling2AttentionInputs(query: norm(q).asType(dtype), key: norm(k).asType(dtype), value: norm(v).asType(dtype))
    }
}

extension Inkling2DecoderLayer {
    private static func isFP8InlineCache(_ cache: KVCache?) -> Bool {
        if cache is Inkling2FP8KVCache { return true }
        if let swa = cache as? Inkling2ZeroWrapSWACache, swa.useFP8 { return true }
        return false
    }

    private static func storeFP8Encoded(_ k: MLXArray, _ v: MLXArray, in cache: KVCache?) -> Inkling2FP8KVSnapshot? {
        if let fp8 = cache as? Inkling2FP8KVCache { return fp8.updateEncoded(keys: k, values: v) }
        if let swa = cache as? Inkling2ZeroWrapSWACache, swa.useFP8 { return swa.updateEncoded(keys: k, values: v) }
        return nil
    }

    func attendEager(_ inputs: Inkling2AttentionInputs, cache: KVCache?, conv: inout [MLXArray?]) -> MLXArray {
        guard !training, attention.supportsFusedRelPos || Self.isFP8InlineCache(cache) else {
            return attention(inputs, cache: cache, conv: &conv)
        }
        let length = inputs.query.dim(1)
        let start = cache?.offset ?? 0
        let (prepared, keyWindow, valueWindow) = attention.prepare(
            inputs, keyState: conv[0], valueState: conv[1], positions: Inkling2Attention.positions(start, length)
        )
        (conv[0], conv[1]) = (keyWindow, valueWindow)
        return finishStoredAttention(prepared, keysIn: prepared.keys, valuesIn: prepared.values, cache: cache, start: start)
    }

    fileprivate func finishStoredAttention(
        _ prepared: Inkling2Prepared,
        keysIn: MLXArray,
        valuesIn: MLXArray,
        cache: KVCache?,
        start: Int
    ) -> MLXArray {
        if let snapshot = Self.storeFP8Encoded(keysIn, valuesIn, in: cache) {
            return finishInlineFP8(prepared, snapshot: snapshot, start: start)
        }
        let (keys, values, keyStart) = Inkling2Attention.store(keysIn, valuesIn, in: cache, start: start)
        return finishCachedRelPos(prepared, keys: keys, values: values, positions: Inkling2Positions(query: start, key: keyStart))
    }

    private func finishInlineFP8(_ prepared: Inkling2Prepared, snapshot: Inkling2FP8KVSnapshot, start: Int) -> MLXArray {
        let positions = Inkling2Positions(query: start, key: snapshot.keyStart)
        if !training, snapshot.keyLength > 0, let relative = prepared.relative,
           let fused = Inkling2RelPosFlashKernel.attendFP8(Inkling2RelPosFlashFP8Request(
               queries: prepared.queries, keyCodes: snapshot.kCodes, valueCodes: snapshot.vCodes,
               keyScales: snapshot.kScales, valueScales: snapshot.vScales,
               keyLength: snapshot.keyLength, scaleBlockSize: snapshot.scaleBlockSize,
               relative: relative, relProj: attention.relativeLogits.proj, sinks: prepared.sinks,
               positions: positions, window: attention.window, scale: attention.scale,
               relProjTransposed: nil
           ))
        {
            return applyGateAndOutProj(fused, prepared: prepared)
        }
        let (keys, values) = Inkling2FP8KVCache.decodeSnapshot(snapshot)
        return attention.finish(prepared, keys: keys, values: values, positions: positions)
    }

    private func finishCachedRelPos(
        _ prepared: Inkling2Prepared, keys: MLXArray, values: MLXArray, positions: Inkling2Positions
    ) -> MLXArray {
        if !training, keys.dim(2) > 0, let relative = prepared.relative,
           let fused = Inkling2RelPosFlashKernel.attend(Inkling2RelPosFlashRequest(
               queries: prepared.queries, keys: keys, values: values,
               relative: relative, relProj: attention.relativeLogits.proj, sinks: prepared.sinks,
               positions: positions, window: attention.window, scale: attention.scale,
               relProjTransposed: nil
           ))
        {
            return applyGateAndOutProj(fused, prepared: prepared)
        }
        return attention.finish(prepared, keys: keys, values: values, positions: positions)
    }

    private func applyGateAndOutProj(_ out: MLXArray, prepared: Inkling2Prepared) -> MLXArray {
        let (batch, length) = (prepared.queries.dim(0), prepared.queries.dim(2))
        let gated = out.reshaped(batch, length, -1).asType(.float32) * sigmoid(prepared.gate.asType(.float32))
        return attention.oProj(gated.asType(prepared.gate.dtype))
    }
}

extension Inkling2DecoderLayer {
    func compiledDecodeFast(
        _ hidden: MLXArray,
        blocks: MLXArray?,
        cache: KVCache?,
        conv: ArraysCache?,
        messages: MLXArray?
    ) -> (MLXArray, MLXArray?)? {
        guard let print = stepFingerprint() else { return nil }
        let fusedRelPos = attention.supportsFusedRelPos
        let generation = combinedParameterGeneration
        if print != steps.fingerprint || steps.fusedRelPos != fusedRelPos || steps.generation != generation {
            steps.reset(to: print, fusedRelPos: fusedRelPos, generation: generation)
        }
        let hasMessages = messages != nil
        let start = cache?.offset ?? 0
        let length = hidden.dim(1)
        let states: [MLXArray?] = (0 ..< 4).map { conv?[$0] }
        let pre = cachedPreStep(hasMessages)(compiledPreArgs(hidden, blocks: blocks, messages: messages, states: states, start: start))
        let prepared = preparedFromPre(pre, fusedRelPos: fusedRelPos)
        let attended = finishStoredAttention(prepared, keysIn: pre[1], valuesIn: pre[2], cache: cache, start: start)
        let baseIdx = fusedRelPos ? 5 : 6
        let postArgs = compiledPostArgs(attended: attended, hidden: hidden, normed: pre[baseIdx + 2], blocks: blocks, messages: messages, states: states)
        let post = cachedPostStep(hasMessages)(postArgs)
        if let conv {
            let windows = [pre[baseIdx], pre[baseIdx + 1], post[2], post[3]]
            Inkling2Ops.commit(windows.map { Inkling2Ops.convState($0, kernel: kernel) }, windows: windows, count: length, to: conv)
        }
        return (post[0], post[1])
    }

    private func compiledPreArgs(
        _ hidden: MLXArray, blocks: MLXArray?, messages: MLXArray?, states: [MLXArray?], start: Int
    ) -> [MLXArray] {
        let kvDims = attention.kvHeads * attention.headDim
        let zeroKV = { MLXArray.zeros([hidden.dim(0), self.kernel - 1, kvDims], dtype: .float32) }
        var args = [hidden]
        if index > 0 { args.append(blocks!) }
        if let messages { args.append(messages) }
        args.append(contentsOf: [states[0] ?? zeroKV(), states[1] ?? zeroKV(), Inkling2Attention.positions(start, hidden.dim(1))])
        return args
    }

    private func compiledPostArgs(
        attended: MLXArray, hidden: MLXArray, normed: MLXArray, blocks: MLXArray?, messages: MLXArray?, states: [MLXArray?]
    ) -> [MLXArray] {
        let zeroH = { MLXArray.zeros([hidden.dim(0), self.kernel - 1, hidden.dim(-1)], dtype: .float32) }
        var args = [attended, hidden, normed]
        if index > 0 { args.append(blocks!) }
        if let messages { args.append(messages) }
        args.append(contentsOf: [states[2] ?? zeroH(), states[3] ?? zeroH()])
        return args
    }

    private func preparedFromPre(_ pre: [MLXArray], fusedRelPos: Bool) -> Inkling2Prepared {
        Inkling2Prepared(
            queries: pre[0], keys: pre[1], values: pre[2],
            bias: fusedRelPos ? nil : pre[3],
            sinks: fusedRelPos ? pre[3] : pre[4],
            gate: fusedRelPos ? pre[4] : pre[5],
            relative: fusedRelPos ? pre[8] : pre[9]
        )
    }

    private func cachedPreStep(_ hasMessages: Bool) -> ([MLXArray]) -> [MLXArray] {
        if let step = steps.pre[hasMessages] { return step }
        let step = compile(inputs: [], outputs: []) { [unowned self] (arrays: [MLXArray]) -> [MLXArray] in
            var rest = arrays[...]
            let hidden = rest.removeFirst()
            let blocks = self.index > 0 ? rest.removeFirst() : nil
            let messages = hasMessages ? rest.removeFirst() : nil
            let (keyState, valueState, positions) = (rest.removeFirst(), rest.removeFirst(), rest.removeFirst())
            let normed = Inkling2Ops.unitRMS(hidden)
            let inputs = self.attentionInputs(hidden, mixed: self.attentionInput.map { $0(blocks!, normed) }, messages: messages, dtype: hidden.dtype)
            let (prepared, keyWindow, valueWindow) = self.attention.prepare(inputs, keyState: keyState, valueState: valueState, positions: positions)
            if let bias = prepared.bias {
                return [prepared.queries, prepared.keys, prepared.values, bias, prepared.sinks, prepared.gate, keyWindow, valueWindow, normed, prepared.relative!]
            }
            return [prepared.queries, prepared.keys, prepared.values, prepared.sinks, prepared.gate, keyWindow, valueWindow, normed, prepared.relative!]
        }
        steps.pre[hasMessages] = step
        return step
    }

    private func cachedPostStep(_ hasMessages: Bool) -> ([MLXArray]) -> [MLXArray] {
        if let step = steps.post[hasMessages] { return step }
        let step = compile(inputs: [], outputs: []) { [unowned self] (arrays: [MLXArray]) -> [MLXArray] in
            var rest = arrays[...]
            let (attended, hidden, normed) = (rest.removeFirst(), rest.removeFirst(), rest.removeFirst())
            var blocks = self.index > 0 ? rest.removeFirst() : nil
            let messages = hasMessages ? rest.removeFirst() : nil
            let (attentionState, mlpState) = (rest.removeFirst(), rest.removeFirst())
            let (afterAttention, attentionWindow) = self.postAttentionConv(attended, state: attentionState)
            var residual = afterAttention.asType(.float32)
            if self.blockBoundary {
                let block = normed.expandedDimensions(axis: 0)
                blocks = blocks.map { concatenated([$0, block], axis: 0) } ?? block
            } else {
                residual = hidden.asType(.float32) + residual
            }
            var x = self.mlpInput(blocks!, Inkling2Ops.unitRMS(residual))[.ellipsis, 0, 0...]
            if let mlpGate = self.mlpGate, let messages { x = mlpGate(x, message: messages[.ellipsis, 3, 0...]) }
            let (afterMLP, mlpWindow) = self.postMLPConv(self.mlp(self.postAttentionNorm(x).asType(hidden.dtype)), state: mlpState)
            return [(residual + afterMLP.asType(.float32)).asType(hidden.dtype), blocks!, attentionWindow, mlpWindow]
        }
        steps.post[hasMessages] = step
        return step
    }
}
