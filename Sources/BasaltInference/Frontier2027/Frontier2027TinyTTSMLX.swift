import BasaltCore
import Foundation
import MLX
import MLXNN

public final class TinyTTSStreamingCodecMLX: Module {
    public let config: TinyTTSCodecConfig
    public let dtype: DType
    @ModuleInfo(key: "codebooks") public var codebooks: [Embedding]
    @ModuleInfo(key: "in_proj") public var inProj: Conv1d
    @ModuleInfo(key: "res_blocks") public var resBlocks: [Conv1d]
    @ModuleInfo(key: "out_proj") public var outProj: Conv1d

    public init(weights: TinyTTSCodecWeights, dtype: DType = .float32) throws(BasaltError) {
        try weights.validate()
        guard dtype == .float32 || dtype == .float16 || dtype == .bfloat16 else {
            throw .invalidRequestStructure(details: "tiny tts mlx: unsupported dtype \(dtype)")
        }
        let cfg = weights.config
        self.config = cfg
        self.dtype = dtype
        var tables: [Embedding] = []
        tables.reserveCapacity(cfg.numQuantizers)
        for table in weights.codebooks {
            let arr = MLXArray(table, [cfg.codebookSize, cfg.codeDim]).asType(dtype)
            tables.append(Embedding(weight: arr))
        }
        self._codebooks.wrappedValue = tables
        self._inProj.wrappedValue = try Self.makeLoadedConv(weights.inProj, dtype: dtype)
        var blocks: [Conv1d] = []
        blocks.reserveCapacity(cfg.numResidualBlocks)
        for block in weights.resBlocks {
            blocks.append(try Self.makeLoadedConv(block, dtype: dtype))
        }
        self._resBlocks.wrappedValue = blocks
        self._outProj.wrappedValue = try Self.makeLoadedConv(weights.outProj, dtype: dtype)
        super.init()
        let count = try parameterCount()
        guard count <= TinyTTSCodecConfig.maxParameters else {
            throw .invalidRequestStructure(details: "tiny tts mlx: parameter count \(count) exceeds cap \(TinyTTSCodecConfig.maxParameters)")
        }
        eval(self.parameters().flattenedValues())
    }

    public func parameterCount() throws(BasaltError) -> Int {
        var total = 0
        for array in parameters().flattenedValues() {
            let (next, overflow) = total.addingReportingOverflow(array.size)
            guard !overflow else {
                throw .invalidRequestStructure(details: "tiny tts mlx: integer overflow in parameter count")
            }
            total = next
        }
        return total
    }

    private static func makeLoadedConv(_ spec: TinyTTSConv1dWeights, dtype: DType) throws(BasaltError) -> Conv1d {
        let layer = Conv1d(
            inputChannels: spec.inChannels,
            outputChannels: spec.outChannels,
            kernelSize: spec.kernelSize,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
            bias: true
        )
        let weight = MLXArray(spec.weight, [spec.outChannels, spec.kernelSize, spec.inChannels]).asType(dtype)
        let bias = MLXArray(spec.bias, [spec.outChannels]).asType(dtype)
        do {
            try layer.update(parameters: .unflattened(["weight": weight, "bias": bias]), verify: .all)
        } catch {
            throw .modelConfigurationInvalid(path: "tiny_tts_conv1d", reason: "failed to load conv1d parameters: \(error.localizedDescription)")
        }
        return layer
    }
}

public struct TinyTTSStreamingState {
    public internal(set) var histories: [MLXArray]
    public internal(set) var processedFrames: Int
    public let dtype: DType

    public static func initial(config: TinyTTSCodecConfig, dtype: DType = .float32) throws(BasaltError) -> TinyTTSStreamingState {
        try config.validate()
        guard dtype == .float32 || dtype == .float16 || dtype == .bfloat16 else {
            throw .invalidRequestStructure(details: "tiny tts mlx: unsupported state dtype \(dtype)")
        }
        let pad = config.kernelSize - 1
        var histories: [MLXArray] = [MLXArray.zeros([1, pad, config.codeDim], dtype: dtype)]
        for _ in 0 ..< config.numResidualBlocks {
            histories.append(MLXArray.zeros([1, pad, config.hiddenChannels], dtype: dtype))
        }
        histories.append(MLXArray.zeros([1, pad, config.hiddenChannels], dtype: dtype))
        return TinyTTSStreamingState(histories: histories, processedFrames: 0, dtype: dtype)
    }

    public func forked() -> TinyTTSStreamingState {
        let copied = histories.map { stopGradient($0 + MLXArray(0, dtype: $0.dtype)) }
        return TinyTTSStreamingState(histories: copied, processedFrames: processedFrames, dtype: dtype)
    }
}

public enum TinyTTSCodecRunnerMLX {
    public static func decodeBatch(
        model: TinyTTSStreamingCodecMLX,
        indices: [[Int]]
    ) throws(BasaltError) -> MLXArray {
        let count = try model.parameterCount()
        guard count <= TinyTTSCodecConfig.maxParameters else {
            throw .invalidRequestStructure(details: "tiny tts mlx: parameter count \(count) exceeds cap \(TinyTTSCodecConfig.maxParameters)")
        }
        try TinyTTSReferenceCodec.validateRVQIndices(indices, config: model.config)
        let initial = try TinyTTSStreamingState.initial(config: model.config, dtype: model.dtype)
        let step = forward(model: model, indices: indices, histories: initial.histories)
        eval(step.waveform)
        try ensureFinite(step.waveform, label: "waveform")
        return step.waveform
    }

    public static func decodeStreaming(
        model: TinyTTSStreamingCodecMLX,
        indices: [[Int]],
        state: inout TinyTTSStreamingState,
        planner: inout TinyTTSStreamPlanner,
        targetSampleRate: Int? = nil,
        isFinal: Bool = false
    ) throws(BasaltError) -> (waveform: MLXArray, plan: TinyTTSStreamChunkPlan) {
        let cfg = model.config
        let count = try model.parameterCount()
        guard count <= TinyTTSCodecConfig.maxParameters else {
            throw .invalidRequestStructure(details: "tiny tts mlx: parameter count \(count) exceeds cap \(TinyTTSCodecConfig.maxParameters)")
        }
        try TinyTTSReferenceCodec.validateRVQIndices(indices, config: cfg)
        try validateState(state, config: cfg, expectedDType: model.dtype)
        let frames = indices[0].count
        let nextProcessed = try cfg.checkedAdd(state.processedFrames, frames)
        guard nextProcessed <= cfg.maxStreamFrames else {
            throw .invalidRequestStructure(details: "tiny tts mlx: stream exceeds maxStreamFrames \(cfg.maxStreamFrames)")
        }
        var nextPlanner = planner
        let plan = try nextPlanner.planNextChunk(frameCount: frames, targetSampleRate: targetSampleRate, isFinal: isFinal)
        let step = forward(model: model, indices: indices, histories: state.histories)
        eval([step.waveform] + step.nextHistories)
        try ensureFinite(step.waveform, label: "streaming waveform")
        state = TinyTTSStreamingState(histories: step.nextHistories, processedFrames: nextProcessed, dtype: state.dtype)
        planner = nextPlanner
        return (step.waveform, plan)
    }

    public static func dualPivotExpertBias(
        logits: MLXArray,
        spec: SovereignPivotRoutingSpec,
        applyPivotBias: Bool = true
    ) throws(BasaltError) -> (biasedLogits: MLXArray, topKIndices: [Int]) {
        try spec.validate()
        guard logits.ndim == 1, logits.dim(0) == spec.expertCount else {
            throw .invalidRequestStructure(details: "dual-pivot routing: expected 1D logits of length \(spec.expertCount)")
        }
        let baseLogits = logits.asType(.float32)
        eval(baseLogits)
        try ensureFinite(baseLogits, label: "dual-pivot input logits")
        let biasValues = applyPivotBias ? try spec.biasVector() : [Float](repeating: 0.0, count: spec.expertCount)
        let biased = baseLogits + MLXArray(biasValues, [spec.expertCount]).asType(.float32)
        eval(biased)
        try ensureFinite(biased, label: "dual-pivot biased logits")
        let topK = try spec.selectTopKExperts(logits: biased.asArray(Float.self), applyPivotBias: false)
        return (biased, topK)
    }

    private static func validateState(
        _ state: TinyTTSStreamingState,
        config: TinyTTSCodecConfig,
        expectedDType: DType
    ) throws(BasaltError) {
        let expectedLayers = config.numResidualBlocks + 2
        let pad = config.kernelSize - 1
        guard state.dtype == expectedDType, state.histories.count == expectedLayers, state.processedFrames >= 0 else {
            throw .invalidRequestStructure(details: "tiny tts mlx: invalid streaming state")
        }
        for idx in 0 ..< expectedLayers {
            let expectedC = idx == 0 ? config.codeDim : config.hiddenChannels
            let h = state.histories[idx]
            guard h.dtype == expectedDType, h.shape == [1, pad, expectedC] else {
                throw .invalidRequestStructure(details: "tiny tts mlx: invalid history tensor at layer \(idx)")
            }
        }
    }

    private static func forward(
        model: TinyTTSStreamingCodecMLX,
        indices: [[Int]],
        histories: [MLXArray]
    ) -> (waveform: MLXArray, nextHistories: [MLXArray]) {
        let cfg = model.config
        let frames = indices[0].count
        let pad = cfg.kernelSize - 1
        var embedded = MLXArray.zeros([1, frames, cfg.codeDim], dtype: model.dtype)
        for q in 0 ..< cfg.numQuantizers {
            let tokenIDs = MLXArray(indices[q].map(Int32.init), [1, frames])
            embedded = embedded + model.codebooks[q](tokenIDs)
        }
        var nextHistories: [MLXArray] = []
        nextHistories.reserveCapacity(histories.count)
        let inStep = causalConvStep(embedded, layer: model.inProj, history: histories[0], pad: pad, dtype: model.dtype)
        nextHistories.append(inStep.nextHistory)
        var hidden = MLX.tanh(inStep.output)
        for idx in 0 ..< model.resBlocks.count {
            let step = causalConvStep(hidden, layer: model.resBlocks[idx], history: histories[idx + 1], pad: pad, dtype: model.dtype)
            nextHistories.append(step.nextHistory)
            hidden = hidden + MLX.tanh(step.output)
        }
        let outStep = causalConvStep(hidden, layer: model.outProj, history: histories[model.resBlocks.count + 1], pad: pad, dtype: model.dtype)
        nextHistories.append(outStep.nextHistory)
        let waveform = MLX.tanh(outStep.output).reshaped([frames * cfg.hopSamples])
        return (waveform, nextHistories)
    }

    private static func causalConvStep(
        _ input: MLXArray,
        layer: Conv1d,
        history: MLXArray,
        pad: Int,
        dtype: DType
    ) -> (output: MLXArray, nextHistory: MLXArray) {
        let seq = pad > 0 ? concatenated([history, input], axis: 1) : input
        let output = layer(seq)
        let nextHist = pad > 0
            ? stopGradient(seq[0..., (seq.dim(1) - pad)..., 0...])
            : MLXArray.zeros([1, 0, input.dim(2)], dtype: dtype)
        return (output, nextHist)
    }

    private static func ensureFinite(_ array: MLXArray, label: String) throws(BasaltError) {
        let ok = MLX.all(MLX.isFinite(array))
        eval(ok)
        guard ok.item(Bool.self) else {
            throw .modelInferenceError(details: "tiny tts mlx: non-finite values in \(label)")
        }
    }
}
