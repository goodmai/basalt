import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private enum FWEMCPUReference {
    static func unitRMS(_ x: [Double], eps: Double = 1e-6) -> [Double] {
        let meanSq = x.reduce(0.0) { $0 + $1 * $1 } / Double(x.count)
        let inv = 1.0 / sqrt(meanSq + eps)
        return x.map { $0 * inv }
    }

    static func gelu(_ x: Double) -> Double {
        0.5 * x * (1.0 + Foundation.erf(x / sqrt(2.0)))
    }

    static func silu(_ x: Double) -> Double {
        x / (1.0 + exp(-x))
    }

    static func linear(_ x: [Double], weight: [[Double]], bias: [Double]? = nil) -> [Double] {
        weight.enumerated().map { idx, row in
            var acc = bias?[idx] ?? 0.0
            for (a, b) in zip(x, row) { acc += a * b }
            return acc
        }
    }

    static func toMatrix(_ array: MLXArray) -> [[Double]] {
        let rows = array.dim(0)
        let cols = array.dim(1)
        let flat = array.asType(.float32).asArray(Float.self).map(Double.init)
        return (0 ..< rows).map { r in Array(flat[(r * cols) ..< ((r + 1) * cols)]) }
    }

    static func toVector(_ array: MLXArray) -> [Double] {
        array.asType(.float32).asArray(Float.self).map(Double.init)
    }

    static func maxAbsDiff(_ a: [Double], _ b: [Double]) -> Double {
        zip(a, b).map { abs($0 - $1) }.max() ?? 0.0
    }
}

@Suite("FWEM Configuration, Scheduler, and CLI Validation")
struct FWEMCoreValidationTests {
    @Test("Validates real FWEM-Qwen3.5-4B-v1 geometry and rejects overflow or bad fields")
    func configValidationAndOverflowGuards() throws {
        let qwen35Config = FWEMCheckpointConfig(
            format: FWEMCheckpointConfig.supportedFormat,
            step: 400,
            model: FWEMModelConfig(
                lm: "Qwen/Qwen3.5-4B",
                revision: "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                expansion: 4,
                writer: FWEMWriterDimensions(embHidden: 5120, headHidden: 10240, headLayers: 2, layerHeads: 20, layerHidden: 6912),
                reads: FWEMReadLimits(maxReads: 64, answerReads: 128),
                lora: FWEMLoRASpec(rank: 16, alpha: 32, targets: ["q_proj", "in_proj_qkv"])
            )
        )
        let geom = try qwen35Config.validated(hiddenSize: 2560)
        #expect(geom.neuronCount == 10240)
        #expect(geom.headDim == 128)
        #expect(geom.memoryBytes(for: .bfloat16) == 104_857_600)
        #expect(geom.memoryBytes(for: .float32) == 209_715_200)
        #expect(qwen35Config.model.loraScale == 2.0)

        let badFormat = FWEMCheckpointConfig(format: "fwem-v999", model: qwen35Config.model)
        #expect(throws: BasaltError.self) { _ = try badFormat.validated(hiddenSize: 2560) }

        let overflowConfig = FWEMCheckpointConfig(
            model: FWEMModelConfig(
                lm: "x", expansion: Int.max / 4,
                writer: FWEMWriterDimensions(embHidden: 64, headHidden: 64, layerHeads: 4, layerHidden: 64)
            )
        )
        #expect(throws: BasaltError.self) { _ = try overflowConfig.validated(hiddenSize: 2560) }

        let badHeads = FWEMCheckpointConfig(
            model: FWEMModelConfig(
                lm: "x", expansion: 2,
                writer: FWEMWriterDimensions(embHidden: 32, headHidden: 32, layerHeads: 7, layerHidden: 32)
            )
        )
        #expect(throws: BasaltError.self) { _ = try badHeads.validated(hiddenSize: 64) }

        let badReads = FWEMCheckpointConfig(
            model: FWEMModelConfig(
                lm: "x", expansion: 2,
                writer: FWEMWriterDimensions(embHidden: 32, headHidden: 32, layerHeads: 4, layerHidden: 32),
                reads: FWEMReadLimits(maxReads: 16, answerReads: 8)
            )
        )
        #expect(throws: BasaltError.self) { _ = try badReads.validated(hiddenSize: 64) }
    }

    @Test("Eviction planner keeps active window and slices overflow into chunks")
    func evictionPlannerChunking() {
        let noEvict = FWEMEvictionPlanner.plan(tokenCount: 8192, activeWindow: 8192, evictChunkSize: 4096)
        #expect(!noEvict.hasEvictions)
        #expect(noEvict.evictedTokenCount == 0)
        #expect(noEvict.retainedWindow == 0 ..< 8192)

        let multiChunk = FWEMEvictionPlanner.plan(tokenCount: 18000, activeWindow: 8192, evictChunkSize: 4096)
        #expect(multiChunk.evictedChunks == [0 ..< 4096, 4096 ..< 8192, 8192 ..< 9808])
        #expect(multiChunk.retainedWindow == 9808 ..< 18000)
        #expect(multiChunk.evictedTokenCount == 9808)
    }

    @Test("Read gate enforces consecutive cap, total cap, threshold, and fails closed on non-finite logits")
    func readGateStateMachine() {
        var gate = FWEMReadGateState(maxConsecutiveReads: 2, maxAnswerReads: 3, gateThreshold: 0.25)
        #expect(gate.step(gateLogit: 0.24) == .emitTextToken)
        #expect(gate.step(gateLogit: 0.25) == .readMemoryToken)
        #expect(gate.step(gateLogit: 1.50) == .readMemoryToken)
        #expect(gate.step(gateLogit: 2.00) == .emitTextToken)
        #expect(gate.consecutiveReads == 0)
        #expect(gate.step(gateLogit: .nan) == .emitTextToken)
        #expect(gate.step(gateLogit: .infinity) == .emitTextToken)
        #expect(gate.step(gateLogit: 0.50) == .readMemoryToken)
        #expect(gate.step(gateLogit: 0.90) == .emitTextToken)
        #expect(gate.totalReads == 3)
        #expect(gate.gateOpenRate > 0.3 && gate.gateOpenRate < 0.4)
    }

    @Test("CLI FWEM options reject conflicting modes and invalid bounds")
    func cliOptionsValidation() throws {
        var opts = try FWEMServeOptions.parse(["--fwem-adapter", "/tmp/fwem", "--fwem-window", "4096", "--fwem-chunk", "2048", "--fwem-dtype", "fp32"])
        try opts.validate(dllm: false, dflash: false)
        var engineCfg = EngineConfiguration.standard
        try opts.configure(&engineCfg)
        #expect(engineCfg.fwem?.statePrecision == .float32)
        #expect(!engineCfg.allowsAutoSpeculative)

        #expect(throws: Error.self) { try opts.validate(dllm: true, dflash: false) }
        #expect(throws: Error.self) { try opts.validate(dllm: false, dflash: true) }
        #expect(throws: Error.self) { try opts.validate(dllm: false, dflash: false, ringAttention: 2) }

        opts.maxReads = 32
        opts.answerReads = 16
        #expect(throws: Error.self) { try opts.validate(dllm: false, dflash: false) }
    }
}

@Suite("FWEM MLX-to-CPU Reference Parity", .serialized)
struct FWEMParityTests {
    @Test("Empty fast-weight memory acts as exact residual identity and non-empty MLP matches CPU reference")
    func residualMLPIdentityAndCPUParity() throws {
        let cfg = FWEMCheckpointConfig(
            model: FWEMModelConfig(
                lm: "tiny", expansion: 2,
                writer: FWEMWriterDimensions(embHidden: 16, headHidden: 16, headLayers: 1, layerHeads: 2, layerHidden: 16)
            )
        )
        let geom = try cfg.validated(hiddenSize: 8)
        var state = FWEMMemoryState.empty(geometry: geom, precision: .float32, seed: 7)
        let q = withRandomState(MLXRandom.RandomState(seed: 11)) { MLXRandom.normal([8]) }

        let emptyOut = state.applyResidualMLP(q)
        eval(emptyOut, q)
        let identityDiff = FWEMCPUReference.maxAbsDiff(FWEMCPUReference.toVector(emptyOut), FWEMCPUReference.toVector(q))
        #expect(identityDiff == 0.0)

        let delta = withRandomState(MLXRandom.RandomState(seed: 13)) { MLXRandom.normal([geom.neuronCount, 2 * geom.hiddenSize]) }
        state.applyResidualUpdate(delta, evictedTokens: 12)
        #expect(state.writeCount == 1)
        #expect(state.evictedTokens == 12)
        #expect(state.diagnostics().allFinite)

        let mlpOut = state.applyResidualMLP(q)
        eval(mlpOut)
        let qVec = FWEMCPUReference.toVector(q)
        let qNorm = FWEMCPUReference.unitRMS(qVec)
        let w1Mat = FWEMCPUReference.toMatrix(state.w1)
        let w2Mat = FWEMCPUReference.toMatrix(state.w2)
        let h = FWEMCPUReference.linear(qNorm, weight: w1Mat).map(FWEMCPUReference.gelu)
        let dOut = FWEMCPUReference.linear(h, weight: w2Mat)
        let expected = zip(qVec, dOut).map(+)
        let diff = FWEMCPUReference.maxAbsDiff(FWEMCPUReference.toVector(mlpOut), expected)
        #expect(diff <= 1e-4)
    }

    @Test("FWEM writer embedWeights matches pure CPU Float64 reference and predictDelta emits finite update")
    func writerCPUParity() throws {
        let cfg = FWEMCheckpointConfig(
            model: FWEMModelConfig(
                lm: "tiny", expansion: 2,
                writer: FWEMWriterDimensions(embHidden: 12, headHidden: 12, headLayers: 1, layerHeads: 2, layerHidden: 12)
            )
        )
        let geom = try cfg.validated(hiddenSize: 8)
        let writer = withRandomState(MLXRandom.RandomState(seed: 21)) {
            FWEMWriterModule(config: cfg.model, geometry: geom)
        }
        var state = FWEMMemoryState.empty(geometry: geom, precision: .float32, seed: 23)
        state.applyResidualUpdate(withRandomState(MLXRandom.RandomState(seed: 24)) { MLXRandom.normal([geom.neuronCount, 16]) })

        let targetRMS: Float = 0.75
        let neuronRow = state.concatenatedNeuronWeights()[0]
        let embMLX = writer.embedWeights(neuronRow, targetRMS: targetRMS)
        eval(embMLX)
        let embNorm = FWEMCPUReference.unitRMS(FWEMCPUReference.toVector(neuronRow))
        let embH = FWEMCPUReference.linear(
            embNorm,
            weight: FWEMCPUReference.toMatrix(writer.emb0.weight),
            bias: writer.emb0.bias.map(FWEMCPUReference.toVector)
        ).map(FWEMCPUReference.gelu)
        let embRaw = FWEMCPUReference.linear(
            embH,
            weight: FWEMCPUReference.toMatrix(writer.emb2.weight),
            bias: writer.emb2.bias.map(FWEMCPUReference.toVector)
        )
        let embExpected = FWEMCPUReference.unitRMS(embRaw).map { $0 * Double(targetRMS) }
        #expect(FWEMCPUReference.maxAbsDiff(FWEMCPUReference.toVector(embMLX), embExpected) <= 1e-4)

        let writerIn = withRandomState(MLXRandom.RandomState(seed: 26)) { MLXRandom.normal([1, geom.neuronCount, geom.hiddenSize]) }
        let deltaOut = writer.predictDelta(writerIn)
        eval(deltaOut)
        #expect(deltaOut.shape == [1, geom.neuronCount, 2 * geom.hiddenSize])
        let finite = all(logicalNot(isNaN(deltaOut)) .&& logicalNot(isInf(deltaOut)))
        eval(finite)
        #expect(finite.item(Bool.self))
    }

    @Test("FWEM reader gateLogit and readMemoryToken match pure CPU Float64 reference")
    func readerCPUParity() throws {
        let cfg = FWEMCheckpointConfig(
            model: FWEMModelConfig(
                lm: "tiny", expansion: 2,
                writer: FWEMWriterDimensions(embHidden: 12, headHidden: 12, headLayers: 1, layerHeads: 2, layerHidden: 12)
            )
        )
        let geom = try cfg.validated(hiddenSize: 8)
        let reader = withRandomState(MLXRandom.RandomState(seed: 22)) {
            FWEMReaderModule(hiddenSize: geom.hiddenSize)
        }
        var state = FWEMMemoryState.empty(geometry: geom, precision: .float32, seed: 23)
        state.applyResidualUpdate(withRandomState(MLXRandom.RandomState(seed: 24)) { MLXRandom.normal([geom.neuronCount, 16]) })

        let targetRMS: Float = 0.75
        let hState = withRandomState(MLXRandom.RandomState(seed: 25)) { MLXRandom.normal([8]) }
        let gateMLX = reader.gateLogit(hiddenState: hState)
        let readMLX = reader.readMemoryToken(hiddenState: hState, memory: state, targetRMS: targetRMS)
        eval(gateMLX, readMLX)

        let hNorm = FWEMCPUReference.unitRMS(FWEMCPUReference.toVector(hState))
        let gateExpected = FWEMCPUReference.linear(
            hNorm,
            weight: FWEMCPUReference.toMatrix(reader.gate.weight),
            bias: reader.gate.bias.map(FWEMCPUReference.toVector)
        )
        #expect(FWEMCPUReference.maxAbsDiff(FWEMCPUReference.toVector(gateMLX), gateExpected) <= 1e-4)

        let qCPU = FWEMCPUReference.linear(hNorm, weight: FWEMCPUReference.toMatrix(reader.query.weight))
        let qUnit = FWEMCPUReference.unitRMS(qCPU)
        let mlpH = FWEMCPUReference.linear(qUnit, weight: FWEMCPUReference.toMatrix(state.w1)).map(FWEMCPUReference.gelu)
        let mlpD = FWEMCPUReference.linear(mlpH, weight: FWEMCPUReference.toMatrix(state.w2))
        let qPlus = zip(qCPU, mlpD).map(+)
        let outRaw = FWEMCPUReference.linear(qPlus, weight: FWEMCPUReference.toMatrix(reader.out.weight))
        let outExpected = FWEMCPUReference.unitRMS(outRaw).map { $0 * Double(targetRMS) }
        #expect(FWEMCPUReference.maxAbsDiff(FWEMCPUReference.toVector(readMLX), outExpected) <= 1e-4)
    }
}
