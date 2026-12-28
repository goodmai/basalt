import Foundation
import MLX
import MLXLMCommon
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class StubMemoryPressureSource: MemoryPressureSource, Sendable {
    private let state: Mutex<MemoryPressure>

    init(_ initial: MemoryPressure = .normal) {
        self.state = Mutex(initial)
    }

    func set(_ pressure: MemoryPressure) {
        state.withLock { $0 = pressure }
    }

    func sample() -> MemorySample {
        let current = state.withLock { $0 }
        return MemorySample(pressure: current, availableBytes: current == .normal ? 16_000_000_000 : 128_000_000)
    }
}

private final class StubClock: Sendable {
    private let state: Mutex<ContinuousClock.Instant>

    init(_ initial: ContinuousClock.Instant = ContinuousClock.now) {
        self.state = Mutex(initial)
    }

    func now() -> ContinuousClock.Instant {
        state.withLock { $0 }
    }

    func advance(by duration: Duration) {
        state.withLock { $0 = $0 + duration }
    }
}

private struct CustomOpaqueLogitProcessor: LogitProcessor {
    mutating func prompt(_ prompt: MLXArray) {}
    func process(logits: MLXArray) -> MLXArray { logits }
    mutating func didSample(token: MLXArray) {}
}

@Suite("Phase A1/A3/A4 runtime wiring: PartitionedTopK GPU sampler, ResidencyKeepAlive, MLX CB coalescing, F_NOCACHE PLE, and 24 GB dynamic arena (#1777)", .serialized)
struct SamplerAndResidencyWiringTests {
    private static func waitUntilCancelled(_: Duration) async throws {
        let (stream, continuation) = AsyncStream<Void>.makeStream()
        try await withTaskCancellationHandler {
            for await _ in stream {}
            try Task.checkCancellation()
        } onCancel: {
            continuation.finish()
        }
    }

    private static func gib(_ value: Double) -> ByteCount {
        ByteCount(Int64((value * Double(ExpertArenaPlanner.gib)).rounded()))
    }

    @Test("DecodingSettings routes eligible filtered GPU sampling to PartitionedTopKSampler while preserving greedy ArgMax, pure Categorical, and custom processor fallbacks")
    func decodingSettingsSamplerSelectionAndProcessorFiltering() {
        let greedy = DecodingSettings(processor: nil, parameters: GenerateParameters(temperature: 0.0, topP: 0.9, topK: 40))
        #expect(greedy.sampler is ArgMaxSampler)

        let pureTemp = DecodingSettings(processor: nil, parameters: GenerateParameters(temperature: 0.8, topP: 1.0, topK: 0, minP: 0.0))
        #expect(pureTemp.sampler is CategoricalSampler)

        let overTopK = DecodingSettings(processor: nil, parameters: GenerateParameters(temperature: 0.8, topP: 0.9, topK: 100))
        #expect(overTopK.sampler is TopPSampler)

        let eligible = DecodingSettings(
            processor: NonFiniteLogitGuard(alarm: NonFiniteLogitAlarm()),
            parameters: GenerateParameters(temperature: 0.7, topP: 1.0, topK: 40, minP: 0.05, seed: 42)
        )
        #expect(eligible.sampler is PartitionedTopKSampler)

        let activeTopP = DecodingSettings(
            processor: nil,
            parameters: GenerateParameters(temperature: 0.7, topP: 0.9, topK: 40, minP: 0.05, seed: 42)
        )
        #expect(activeTopP.sampler is TopPSampler)

        let repChain = LogitProcessorChain(processors: [
            RepetitionContext(repetitionPenalty: 1.1, repetitionContextSize: 16),
            NonFiniteLogitGuard(alarm: NonFiniteLogitAlarm()),
        ])
        let withRepetition = DecodingSettings(
            processor: PromptAnchoredProcessor(base: repChain, prompt: MLXArray([Int32(1), 2, 3])),
            parameters: GenerateParameters(temperature: 0.7, topP: 1.0, topK: 32)
        )
        #expect(withRepetition.sampler is PartitionedTopKSampler)

        let finiteBias = ValidatedLogitBias(entries: [LogitBiasEntry(tokenId: 3, bias: 1.5)])
        let withFiniteBias = DecodingSettings(
            processor: LogitBiasProcessor(bias: finiteBias),
            parameters: GenerateParameters(temperature: 0.7, topP: 1.0, topK: 16)
        )
        #expect(withFiniteBias.sampler is PartitionedTopKSampler)

        let banningBias = ValidatedLogitBias(entries: [LogitBiasEntry(tokenId: 3, bias: -.infinity)])
        let withBanningBias = DecodingSettings(
            processor: LogitBiasProcessor(bias: banningBias),
            parameters: GenerateParameters(temperature: 0.7, topP: 1.0, topK: 16)
        )
        #expect(withBanningBias.sampler is TopPSampler)

        let withXTC = DecodingSettings(
            processor: ExcludeTopChoices(threshold: 0.1, probability: 0.5, seed: 7),
            parameters: GenerateParameters(temperature: 0.7, topP: 1.0, topK: 16)
        )
        #expect(withXTC.sampler is TopPSampler)

        let withCustom = DecodingSettings(
            processor: CustomOpaqueLogitProcessor(),
            parameters: GenerateParameters(temperature: 0.7, topP: 1.0, topK: 16)
        )
        #expect(withCustom.sampler is TopPSampler)
    }

    @Test("PartitionedTopKSampler dispatches GPU kernel deterministically with exact reference parity and falls back cleanly on CPU or small vocab")
    func partitionedSamplerGPUParityAndCPUFallback() throws {
        let vocab = 4300
        var raw = [Float](repeating: -8.0, count: vocab)
        raw[17] = 6.5
        raw[4200] = 6.2
        raw[1024] = 5.9
        let logits = MLXArray(raw, [1, vocab])
        let params = GenerateParameters(temperature: 0.8, topP: 1.0, topK: 16, minP: 0.05, seed: 777)

        let first = try #require(DecodingSettings(processor: nil, parameters: params).sampler as? PartitionedTopKSampler)
        let second = try #require(DecodingSettings(processor: nil, parameters: params).sampler as? PartitionedTopKSampler)
        var seqA: [Int32] = []
        var seqB: [Int32] = []
        for step in 0 ..< 6 {
            let tokA = first.sample(logits: logits)
            let tokB = second.sample(logits: logits)
            let refConfig = PartitionedTopKSamplerConfig(
                topK: 16, topP: 1.0, minP: 0.05, temperature: 0.8, seed: 777
            ).withPosition(UInt64(step))
            let ref = PartitionedTopKSamplerKernel.referenceSample(logits: logits, config: refConfig)
            eval(tokA, tokB, ref)
            let valA = tokA.asArray(Int32.self)[0]
            let valB = tokB.asArray(Int32.self)[0]
            let valRef = ref.asArray(Int32.self)[0]
            #expect(valA == valB)
            #expect(valA == valRef)
            #expect([Int32(17), Int32(4200), Int32(1024)].contains(valA))
            seqA.append(valA)
            seqB.append(valB)
        }
        #expect(seqA == seqB)
        #expect(first.kernelDispatchCount == 6 && first.fallbackDispatchCount == 0)

        let tinyVocab = MLXArray([Float](repeating: 0.0, count: 64), [1, 64])
        let tinyTok = first.sample(logits: tinyVocab)
        eval(tinyTok)
        #expect(first.fallbackDispatchCount == 1)

        let cpuSampler = try #require(DecodingSettings(processor: nil, parameters: params).sampler as? PartitionedTopKSampler)
        let cpuToken = Device.withDefaultDevice(.cpu) {
            let sampled = cpuSampler.sample(logits: logits)
            eval(sampled)
            return sampled.item(Int.self)
        }
        #expect(cpuToken >= 0 && cpuToken < vocab)
        #expect(cpuSampler.kernelDispatchCount == 0 && cpuSampler.fallbackDispatchCount == 1)

        let topPOnly = DecodingSettings(processor: nil, parameters: GenerateParameters(temperature: 0.7, topP: 0.9, topK: 0, seed: 11)).sampler
        #expect(topPOnly is TopPSampler)
        let seededTopKOnly = try #require(
            DecodingSettings(processor: nil, parameters: GenerateParameters(temperature: 0.7, topP: 1.0, topK: 16, seed: 11)).sampler
                as? PartitionedTopKSampler
        )
        let tiny128 = MLXArray([Float](repeating: 0.0, count: 128), [1, 128])
        #expect(!seededTopKOnly.shouldUseKernel(logits: tiny128, device: .gpu))
        #expect(seededTopKOnly.shouldUseKernel(logits: logits, device: .gpu))
    }
}

extension SamplerAndResidencyWiringTests {
    private static func runTwoRowBatchedSampled(
        model: any LanguageModel,
        promptA: [Int],
        promptB: [Int],
        seedA: UInt64,
        seedB: UInt64
    ) throws -> (tokensA: [Int], tokensB: [Int], kernelCallsA: Int, kernelCallsB: Int) {
        let core = BatchCore(model: model, slots: 2)
        let seatA = try #require(core.decoder.seat(on: core))
        let seatB = try #require(core.decoder.seat(on: core))
        let decA = DecodingSettings(
            processor: nil,
            parameters: GenerateParameters(maxTokens: 6, temperature: 0.7, topP: 1.0, topK: 16, seed: seedA)
        )
        let decB = DecodingSettings(
            processor: nil,
            parameters: GenerateParameters(maxTokens: 6, temperature: 0.7, topP: 1.0, topK: 16, seed: seedB)
        )
        let sampA = try #require(decA.sampler as? PartitionedTopKSampler)
        let sampB = try #require(decB.sampler as? PartitionedTopKSampler)
        var iterA = try BatchedTokenIterator(
            input: LMInput(tokens: MLXArray(promptA.map(Int32.init))),
            model: model,
            layers: try #require(BatchedTokenIterator.batchableLayers(try model.newCache(parameters: nil))),
            decoding: decA,
            stopTokens: [],
            seat: seatA
        )
        var iterB = try BatchedTokenIterator(
            input: LMInput(tokens: MLXArray(promptB.map(Int32.init))),
            model: model,
            layers: try #require(BatchedTokenIterator.batchableLayers(try model.newCache(parameters: nil))),
            decoding: decB,
            stopTokens: [],
            seat: seatB
        )
        var outA: [Int] = []
        var outB: [Int] = []
        for _ in 0 ..< 6 {
            if let token = iterA.next() { outA.append(token) }
            if let token = iterB.next() { outB.append(token) }
        }
        return (outA, outB, sampA.kernelDispatchCount, sampB.kernelDispatchCount)
    }

    @Test("BatchedDecoder routes eligible stochastic rows through PartitionedTopKSampler deterministically while keeping greedy parity intact")
    func batchedDecoderRoutesPartitionedTopKAndPreservesGreedy() throws {
        let model = try TinyModel.make(.qwen3Small)
        let promptA = BatchFixture.prompts[0]
        let promptB = BatchFixture.prompts[1]

        let greedyExpected = try BatchFixture.soloGreedy(model, promptA, steps: 8)
        let greedyCore = BatchCore(model: model, slots: 2)
        let greedySeat = try #require(greedyCore.decoder.seat(on: greedyCore))
        let greedyDecoding = DecodingSettings(processor: nil, parameters: GenerateParameters(maxTokens: 8, temperature: 0.0))
        #expect(greedyDecoding.sampler is ArgMaxSampler)
        var greedyIter = try BatchedTokenIterator(
            input: LMInput(tokens: MLXArray(promptA.map(Int32.init))),
            model: model,
            layers: try #require(BatchedTokenIterator.batchableLayers(try model.newCache(parameters: nil))),
            decoding: greedyDecoding,
            stopTokens: [],
            seat: greedySeat
        )
        var greedyActual: [Int] = []
        while let token = greedyIter.next() { greedyActual.append(token) }
        #expect(greedyActual == greedyExpected)

        let run1 = try Self.runTwoRowBatchedSampled(model: model, promptA: promptA, promptB: promptB, seedA: 42, seedB: 99)
        let run2 = try Self.runTwoRowBatchedSampled(model: model, promptA: promptA, promptB: promptB, seedA: 42, seedB: 99)
        #expect(run1.tokensA == run2.tokensA && run1.tokensB == run2.tokensB)
        #expect(run1.tokensA.count == 6 && run1.tokensB.count == 6)
        #expect(run1.kernelCallsA >= 6 && run1.kernelCallsB >= 6)
    }
}

extension SamplerAndResidencyWiringTests {
    @Test("MetalResidencyKeepAlive registers resident model tensors on attach, touches them under normal pressure when idle, pauses on warning pressure, and releases on unload")
    func residencyKeepAliveTracksResidentModelTensorsAndStopsOnUnload() async throws {
        let clock = StubClock()
        let pressure = StubMemoryPressureSource(.normal)
        let observedCounts = Mutex<[Int]>([])
        let keepAlive = MetalResidencyKeepAlive(
            config: MetalKeepAliveConfig(pulseInterval: .milliseconds(250), windowDuration: .seconds(120)),
            pressureSource: pressure,
            now: { clock.now() },
            sleep: { try await Self.waitUntilCancelled($0) },
            customPulseHook: { count in observedCounts.withLock { $0.append(count) } }
        )

        let engine = MLXInferenceEngine()
        await engine.attach(try TinyModel.container(.qwen3Small))
        await engine.attachResidencyKeepAlive(using: keepAlive)

        let attachedTelemetry = try #require(await engine.residencyKeepAliveTelemetry())
        #expect(attachedTelemetry.isRunning)
        #expect(attachedTelemetry.trackedBufferCount > 0)
        #expect(attachedTelemetry.trackedBufferCount <= MLXInferenceEngine.maxKeepAliveResidentTensors)
        #expect(attachedTelemetry.pulseCount == 0 && attachedTelemetry.residentTouchCount == 0)

        #expect(await keepAlive.stepOnce() == false)
        clock.advance(by: .milliseconds(300))
        #expect(await keepAlive.stepOnce() == true)

        let afterPulse = try #require(await engine.residencyKeepAliveTelemetry())
        #expect(afterPulse.pulseCount == 1)
        #expect(afterPulse.residentTouchCount == 1)
        #expect(observedCounts.withLock { $0 } == [attachedTelemetry.trackedBufferCount])

        pressure.set(.warning)
        clock.advance(by: .milliseconds(300))
        #expect(await keepAlive.stepOnce() == false)
        let afterPause = try #require(await engine.residencyKeepAliveTelemetry())
        #expect(afterPause.pausedByPressureCount == 1)
        #expect(afterPause.residentTouchCount == 1)

        await engine.unload()
        #expect(await engine.residencyKeepAliveTelemetry() == nil)
        let stoppedStats = await keepAlive.telemetry()
        #expect(!stoppedStats.isRunning)
        #expect(stoppedStats.trackedBufferCount == 0)
        pressure.set(.normal)
        clock.advance(by: .milliseconds(300))
        #expect(await keepAlive.stepOnce() == false)
    }

    @Test("Residency refresh defaults disable C++ periodic refresh (MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=0) with overwrite=0 while preserving user overrides and CB pipelining")
    func mlxResidencyEnvironmentDefaultsPreserveCommandBufferPipelining() {
        var env: [String: String] = ["MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS": "250"]
        var overwriteFlags: [String: Int32] = [:]
        MLXInferenceEngine.applyEnvironmentDefaults(MLXInferenceEngine.residencyRefreshEnvironment) { name, value, overwrite in
            overwriteFlags[name] = overwrite
            if overwrite != 0 || env[name] == nil {
                env[name] = value
            }
            return 0
        }
        #expect(overwriteFlags == ["MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS": 0])
        #expect(env["MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS"] == "250")
        #expect(env["MLX_MAX_OPS_PER_BUFFER"] == nil)
        #expect(env["MLX_MAX_MB_PER_BUFFER"] == nil)

        var emptyEnv: [String: String] = [:]
        MLXInferenceEngine.applyEnvironmentDefaults(MLXInferenceEngine.residencyRefreshEnvironment) { name, value, overwrite in
            if overwrite != 0 || emptyEnv[name] == nil {
                emptyEnv[name] = value
            }
            return 0
        }
        #expect(emptyEnv == ["MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS": "0"])
    }
}

extension SamplerAndResidencyWiringTests {
    @Test("DiskEmbeddingLoader defaults to F_NOCACHE (bypassOSPageCache == true) on config and loaded Gemma 4 PLE checkpoint")
    func diskEmbeddingLoaderDefaultsToFNOCACHE() async throws {
        #expect(DiskEmbeddingLoader.defaultBypassOSPageCache)
        let cfg = DiskEmbeddingLoader.rowStoreConfig(tablePrefix: "model.\(DiskEmbeddingLoader.tableName)", quantization: nil)
        #expect(cfg.bypassOSPageCache)
        #expect(cfg.maxCacheBytes == DiskEmbeddingLoader.defaultRowCacheBytes)

        let directory = try DiskEmbeddingTests.checkpoint(quantized: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let container = try #require(
            try await DiskEmbeddingLoader.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader())
        )
        let bypassFlag = await container.perform { context in
            context.model.namedModules().lazy.compactMap { $0.1 as? DiskEmbedding }.first?.bypassOSPageCache
        }
        #expect(bypassFlag == true)
    }

    @Test("ExpertArenaPlanner dynamicWorkingSet reclaims >= 2 GiB safe capacity on 24 GB Macs with 512 MiB stepping while keeping conservative defaults intact")
    func expertArenaPlannerDynamic24GBCapReclaimsCapacity() {
        let host24 = ExpertArenaHost(
            totalRAMBytes: Self.gib(24),
            availableMemoryBytes: Self.gib(20),
            metalWorkingSetBytes: Self.gib(18)
        )
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: Self.gib(3.6),
            kvCacheBytes: Self.gib(0.5),
            scratchOverheadBytes: Self.gib(1.5),
            expertBytesTotal: Self.gib(34.0),
            ngramRowCacheBytes: ModelFitAnalyzer.defaultNGramRowCacheBytes
        )
        let conservative = ExpertArenaPlanner.plan(ExpertArenaInput(host: host24, workload: workload))
        let dynamic = ExpertArenaPlanner.planDynamic(ExpertArenaInput(host: host24, workload: workload))

        #expect(conservative.workingSetCapBytes == Self.gib(14))
        #expect(conservative.arenaBytes.rawValue % ExpertArenaPlanner.stepBytes.rawValue == 0)

        #expect(dynamic.mode == .streaming)
        #expect(dynamic.workingSetCapBytes == Self.gib(16))
        #expect(dynamic.workingSetCapBytes <= host24.metalWorkingSetBytes - ExpertArenaPlanner.dynamicWorkingSetReserve)
        #expect(dynamic.workingSetCapBytes <= host24.totalRAMBytes - dynamic.macOSReserveBytes)
        #expect(dynamic.arenaBytes.rawValue % ExpertArenaPlanner.dynamicStepBytes.rawValue == 0)
        #expect(dynamic.arenaBytes - conservative.arenaBytes >= Self.gib(2.0))
        #expect(dynamic.projectedFootprintBytes <= dynamic.workingSetCapBytes && dynamic.fitsBudget)
    }

    @Test("ExpertArenaPlanner dynamicWorkingSet preserves macOS reserve, zero-metal fallback, arenaShrink policy, and legacy JSON Codable compatibility")
    func expertArenaPlannerDynamicGuardsShrinkAndLegacyCodable() throws {
        let host24 = ExpertArenaHost(
            totalRAMBytes: Self.gib(24),
            availableMemoryBytes: Self.gib(20),
            metalWorkingSetBytes: Self.gib(18)
        )
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: Self.gib(3.6),
            kvCacheBytes: Self.gib(0.5),
            scratchOverheadBytes: Self.gib(1.5),
            expertBytesTotal: Self.gib(34.0),
            ngramRowCacheBytes: ModelFitAnalyzer.defaultNGramRowCacheBytes
        )
        let host16 = ExpertArenaHost(totalRAMBytes: Self.gib(16), availableMemoryBytes: Self.gib(14), metalWorkingSetBytes: Self.gib(12))
        let plan16 = ExpertArenaPlanner.planDynamic(ExpertArenaInput(host: host16, workload: workload))
        #expect(plan16.workingSetCapBytes == host16.totalRAMBytes - plan16.macOSReserveBytes)
        #expect(plan16.projectedFootprintBytes <= plan16.workingSetCapBytes)

        let zeroMetalHost = ExpertArenaHost(totalRAMBytes: Self.gib(24), availableMemoryBytes: Self.gib(20), metalWorkingSetBytes: .zero)
        let fallbackPlan = ExpertArenaPlanner.planDynamic(ExpertArenaInput(host: zeroMetalHost, workload: workload))
        #expect(fallbackPlan.workingSetCapBytes == ExpertArenaPlanner.cap24GB)

        let tinyHost = ExpertArenaHost(totalRAMBytes: Self.gib(4), availableMemoryBytes: Self.gib(2), metalWorkingSetBytes: Self.gib(3))
        let tinyPlan = ExpertArenaPlanner.planDynamic(ExpertArenaInput(host: tinyHost, workload: workload))
        #expect(tinyPlan.arenaBytes == .zero && tinyPlan.workingSetCapBytes == .zero && !tinyPlan.fitsBudget)

        let dynamicInput = ExpertArenaInput(host: host24, workload: workload, sizingPolicy: .dynamicWorkingSet)
        let dynamic = ExpertArenaPlanner.plan(dynamicInput)
        let shrunk = ExpertArenaPlanner.arenaShrink(planned: dynamic.arenaBytes, input: dynamicInput, availableNow: Self.gib(11))
        #expect(shrunk < dynamic.arenaBytes && shrunk.rawValue % ExpertArenaPlanner.dynamicStepBytes.rawValue == 0)

        let encoded = try JSONEncoder().encode(ExpertArenaInput(host: host24, workload: workload))
        var rawDict = try #require(try JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        rawDict.removeValue(forKey: "sizingPolicy")
        let legacyData = try JSONSerialization.data(withJSONObject: rawDict)
        let decoded = try JSONDecoder().decode(ExpertArenaInput.self, from: legacyData)
        #expect(decoded.sizingPolicy == .conservative)
    }
}
