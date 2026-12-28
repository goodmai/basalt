import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Synchronization
import Testing

private final class ResidencyTestClock: Sendable {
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

private final class ResidencyTestPressure: MemoryPressureSource, Sendable {
    private let state: Mutex<MemoryPressure>

    init(_ initial: MemoryPressure = .normal) {
        self.state = Mutex(initial)
    }

    func sample() -> MemorySample {
        let pressure = state.withLock { $0 }
        return MemorySample(pressure: pressure, availableBytes: 16_000_000_000)
    }
}

private enum ResidencyLoadGuardError: Error {
    case simulatedFailure
}

@Suite("ResidencyRefreshLoadPolicy pure-CPU decisions and load-guard pause/resume (#1780)")
struct ResidencyRefreshLoadPolicyTests {
    private static let wired24GB: Int64 = 18_186 * 1_048_576

    private static func waitUntilCancelled(_: Duration) async throws {
        let (stream, continuation) = AsyncStream<Void>.makeStream()
        try await withTaskCancellationHandler {
            for await _ in stream {}
            try Task.checkCancellation()
        } onCancel: {
            continuation.finish()
        }
    }

    @Test("Respects any explicit user-provided MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS across bulk load and near-wired-limit models")
    func preservesExplicitUserOverrideAcrossAllStates() {
        let tightBulk = ResidencyRefreshLoadRequest(
            estimatedModelBytes: 16_740_000_000,
            estimatedDrafterBytes: 1_400_000_000,
            wiredLimitBytes: Self.wired24GB,
            isBulkLoading: true,
            wiresWorkingSet: true
        )
        let comfortablePost = ResidencyRefreshLoadRequest(
            estimatedModelBytes: 7_200_000_000,
            estimatedDrafterBytes: 0,
            wiredLimitBytes: Self.wired24GB,
            isBulkLoading: false,
            wiresWorkingSet: false
        )
        for overrideVal in ["250", "1000", "0", ""] {
            let d1 = ResidencyRefreshLoadPolicy.evaluate(tightBulk, userOverride: overrideVal)
            let d2 = ResidencyRefreshLoadPolicy.evaluate(comfortablePost, userOverride: overrideVal)
            #expect(d1 == .preserveUserOverride(value: overrideVal))
            #expect(d2 == .preserveUserOverride(value: overrideVal))
            #expect(!d1.shouldModifyEnvironment && !d1.shouldEnableRefresh && !d1.shouldSuppress)
            #expect(d1.environmentValue == overrideVal)
        }

        var userEnv = [ResidencyRefreshLoadPolicy.environmentKey: "500"]
        var overwriteFlags: [String: Int32] = [:]
        MLXInferenceEngine.applyEnvironmentDefaults(MLXInferenceEngine.residencyRefreshEnvironment) { name, value, overwrite in
            overwriteFlags[name] = overwrite
            if overwrite != 0 || userEnv[name] == nil { userEnv[name] = value }
            return 0
        }
        #expect(overwriteFlags == [ResidencyRefreshLoadPolicy.environmentKey: 0])
        #expect(userEnv[ResidencyRefreshLoadPolicy.environmentKey] == "500")

        var defaultEnv: [String: String] = [:]
        MLXInferenceEngine.applyEnvironmentDefaults(MLXInferenceEngine.residencyRefreshEnvironment) { name, value, overwrite in
            if overwrite != 0 || defaultEnv[name] == nil { defaultEnv[name] = value }
            return 0
        }
        #expect(defaultEnv[ResidencyRefreshLoadPolicy.environmentKey] == "0")
    }

    @Test("Suppresses residency refresh for 18.14 GB Muse-Glimmer + DFlash-2 near 18,186 MB wired limit and suppresses comfortable models only during bulk load")
    func suppressesNearWiredLimitAndBulkLoadThenEnablesWhenComfortable() throws {
        let glimmerWithDrafter = ResidencyRefreshLoadRequest(
            estimatedModelBytes: 16_740_000_000,
            estimatedDrafterBytes: 1_400_000_000,
            wiredLimitBytes: Self.wired24GB,
            isBulkLoading: true,
            wiresWorkingSet: true
        )
        let duringTight = ResidencyRefreshLoadPolicy.evaluate(glimmerWithDrafter)
        let afterTight = ResidencyRefreshLoadPolicy.evaluate(
            ResidencyRefreshLoadRequest(
                estimatedModelBytes: 16_740_000_000,
                estimatedDrafterBytes: 1_400_000_000,
                wiredLimitBytes: Self.wired24GB,
                isBulkLoading: false,
                wiresWorkingSet: true
            )
        )
        #expect(duringTight == .suppress(reason: .approachingWiredLimit))
        #expect(afterTight == .suppress(reason: .approachingWiredLimit))
        #expect(afterTight.shouldSuppress && !afterTight.shouldEnableRefresh && afterTight.environmentValue == "0")

        let comfortableDuring = ResidencyRefreshLoadPolicy.evaluate(
            ResidencyRefreshLoadRequest(
                estimatedModelBytes: 7_200_000_000,
                estimatedDrafterBytes: 0,
                wiredLimitBytes: Self.wired24GB,
                isBulkLoading: true,
                wiresWorkingSet: true
            )
        )
        let comfortableAfter = ResidencyRefreshLoadPolicy.evaluate(
            ResidencyRefreshLoadRequest(
                estimatedModelBytes: 7_200_000_000,
                estimatedDrafterBytes: 0,
                wiredLimitBytes: Self.wired24GB,
                isBulkLoading: false,
                wiresWorkingSet: true
            )
        )
        #expect(comfortableDuring == .suppress(reason: .bulkWeightLoading))
        #expect(comfortableAfter == .enableRefresh(intervalMS: 1_000))
        #expect(comfortableAfter.shouldEnableRefresh && comfortableAfter.environmentValue == "1000")

        let encoded = try JSONEncoder().encode(comfortableAfter)
        let decoded = try JSONDecoder().decode(ResidencyRefreshLoadDecision.self, from: encoded)
        #expect(decoded == comfortableAfter)
    }

    @Test("Invalid memory budgets, overflows, and disabled wired limits fail closed without touching unmanaged environments")
    func invalidBudgetsAndDisabledWiredLimitFailClosed() {
        let invalidCases: [ResidencyRefreshLoadRequest] = [
            ResidencyRefreshLoadRequest(estimatedModelBytes: 1_000, wiredLimitBytes: 0, isBulkLoading: false),
            ResidencyRefreshLoadRequest(estimatedModelBytes: -1, wiredLimitBytes: Self.wired24GB, isBulkLoading: false),
            ResidencyRefreshLoadRequest(
                estimatedModelBytes: Int64.max, estimatedDrafterBytes: 1, wiredLimitBytes: Self.wired24GB, isBulkLoading: false
            ),
        ]
        for request in invalidCases {
            #expect(ResidencyRefreshLoadPolicy.evaluate(request) == .suppress(reason: .invalidMemoryBudget))
        }
        let disabled = ResidencyRefreshLoadRequest(
            estimatedModelBytes: 4_000_000_000, wiredLimitBytes: Self.wired24GB, isBulkLoading: false, wiresWorkingSet: false
        )
        #expect(ResidencyRefreshLoadPolicy.evaluate(disabled) == .suppress(reason: .wiredLimitDisabled))

        let badThresholds = ResidencyRefreshLoadThresholds(maxWiredFraction: 1.5, minHeadroomBytes: 0, refreshIntervalMS: 1_000)
        let validReq = ResidencyRefreshLoadRequest(
            estimatedModelBytes: 4_000_000_000, wiredLimitBytes: Self.wired24GB, isBulkLoading: false, wiresWorkingSet: true
        )
        #expect(ResidencyRefreshLoadPolicy.evaluate(validReq, thresholds: badThresholds) == .suppress(reason: .invalidMemoryBudget))
    }

    @Test("Handles Int64.max wired limits at maxWiredFraction 1.0, nextDown, and 0.85 without float-to-Int64 overflow trap (codex #11684)")
    func int64MaxWiredLimitFractionOverflowSafe() {
        let fullFraction = ResidencyRefreshLoadThresholds(maxWiredFraction: 1.0, minHeadroomBytes: 1_000, refreshIntervalMS: 1_000)
        let comfortableMax = ResidencyRefreshLoadRequest(
            estimatedModelBytes: Int64.max - 2_000, wiredLimitBytes: .max, isBulkLoading: false, wiresWorkingSet: true
        )
        let fullAtMax = ResidencyRefreshLoadRequest(
            estimatedModelBytes: .max, wiredLimitBytes: .max, isBulkLoading: false, wiresWorkingSet: true
        )
        #expect(ResidencyRefreshLoadPolicy.evaluate(comfortableMax, thresholds: fullFraction) == .enableRefresh(intervalMS: 1_000))
        #expect(ResidencyRefreshLoadPolicy.evaluate(fullAtMax, thresholds: fullFraction) == .suppress(reason: .approachingWiredLimit))

        let nearOne = ResidencyRefreshLoadThresholds(maxWiredFraction: Double(1.0).nextDown, minHeadroomBytes: 0, refreshIntervalMS: 1_000)
        let halfMax = ResidencyRefreshLoadRequest(
            estimatedModelBytes: Int64.max / 2, wiredLimitBytes: .max, isBulkLoading: false, wiresWorkingSet: true
        )
        #expect(ResidencyRefreshLoadPolicy.evaluate(halfMax, thresholds: nearOne) == .enableRefresh(intervalMS: 1_000))
        #expect(ResidencyRefreshLoadPolicy.evaluate(fullAtMax, thresholds: nearOne) == .suppress(reason: .approachingWiredLimit))

        let eightyFive = ResidencyRefreshLoadThresholds(maxWiredFraction: 0.85, minHeadroomBytes: 0, refreshIntervalMS: 1_000)
        let ninetyPctMax = ResidencyRefreshLoadRequest(
            estimatedModelBytes: (Int64.max / 10) * 9, wiredLimitBytes: .max, isBulkLoading: false, wiresWorkingSet: true
        )
        #expect(ResidencyRefreshLoadPolicy.evaluate(halfMax, thresholds: eightyFive) == .enableRefresh(intervalMS: 1_000))
        #expect(ResidencyRefreshLoadPolicy.evaluate(ninetyPctMax, thresholds: eightyFive) == .suppress(reason: .approachingWiredLimit))
    }
}

extension ResidencyRefreshLoadPolicyTests {
    @Test("withResidencyLoadGuard pauses MetalResidencyKeepAlive during bulk load and resumes via defer on comfortable success while staying stopped on failure")
    func loadGuardPausesKeepAliveAcrossLoadAndResumesViaDefer() async throws {
        let tempDir = FileManager.default.temporaryDirectory.appending(component: "residency_guard_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        try Data(repeating: 0, count: 4_096).write(to: tempDir.appending(component: "model.safetensors"))

        let clock = ResidencyTestClock()
        let keepAlive = MetalResidencyKeepAlive(
            config: MetalKeepAliveConfig(pulseInterval: .milliseconds(250), windowDuration: .seconds(120)),
            pressureSource: ResidencyTestPressure(.normal),
            now: { clock.now() },
            sleep: { try await Self.waitUntilCancelled($0) }
        )
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: true))
        await engine.attach(try TinyModel.container(.qwen3Small))
        await engine.attachResidencyKeepAlive(using: keepAlive)
        #expect(await keepAlive.telemetry().isRunning)

        let observedPausedDuringLoad = await engine.withResidencyLoadGuard(
            directory: tempDir,
            estimatedDrafterBytes: 0,
            wiredLimitBytes: Self.wired24GB
        ) {
            let insideStats = await keepAlive.telemetry()
            clock.advance(by: .milliseconds(300))
            let pulsedInside = await keepAlive.stepOnce()
            return !insideStats.isRunning && !pulsedInside
        }
        #expect(observedPausedDuringLoad)
        #expect(await keepAlive.telemetry().isRunning)

        do {
            _ = try await engine.withResidencyLoadGuard(
                directory: tempDir,
                estimatedDrafterBytes: 0,
                wiredLimitBytes: Self.wired24GB
            ) { () async throws -> Int in
                throw ResidencyLoadGuardError.simulatedFailure
            }
            Issue.record("Expected simulated load failure to propagate")
        } catch ResidencyLoadGuardError.simulatedFailure {
            #expect(!(await keepAlive.telemetry().isRunning))
        }
        await engine.unload()
    }

    @Test("withResidencyLoadGuard keeps MetalResidencyKeepAlive stopped post-load when model plus drafter approaches wired limit or epoch changes")
    func loadGuardKeepsKeepAliveStoppedNearWiredLimitAndOnEpochMismatch() async throws {
        let tempDir = FileManager.default.temporaryDirectory.appending(component: "residency_tight_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        try Data(repeating: 0, count: 4_096).write(to: tempDir.appending(component: "model.safetensors"))

        let clock = ResidencyTestClock()
        let keepAlive = MetalResidencyKeepAlive(
            config: MetalKeepAliveConfig(pulseInterval: .milliseconds(250), windowDuration: .seconds(120)),
            pressureSource: ResidencyTestPressure(.normal),
            now: { clock.now() },
            sleep: { try await Self.waitUntilCancelled($0) }
        )
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: true))
        await engine.attach(try TinyModel.container(.qwen3Small))
        await engine.attachResidencyKeepAlive(using: keepAlive)

        let pausedInside = await engine.withResidencyLoadGuard(
            directory: tempDir,
            estimatedDrafterBytes: 17_500_000_000,
            wiredLimitBytes: Self.wired24GB
        ) {
            !(await keepAlive.telemetry().isRunning)
        }
        #expect(pausedInside)
        #expect(!(await keepAlive.telemetry().isRunning))

        await engine.attachResidencyKeepAlive(using: keepAlive)
        #expect(await keepAlive.telemetry().isRunning)
        let staleToken = await engine.beginResidencyLoadGuard(directory: tempDir, wiredLimitBytes: Self.wired24GB)
        await engine.unload()
        _ = await engine.endResidencyLoadGuard(staleToken, succeeded: true)
        #expect(!(await keepAlive.telemetry().isRunning))
    }

    @Test("startResidencyKeepAliveIfNeeded respects configuration.wiresWorkingSet and does not start keepAlive when disabled (codex #11689)")
    func startResidencyKeepAliveRespectsWiresWorkingSetConfiguration() async throws {
        let disabledEngine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        await disabledEngine.attach(try TinyModel.container(.qwen3Small))
        await disabledEngine.startResidencyKeepAliveIfNeeded()
        #expect(await disabledEngine.residencyKeepAliveTelemetry() == nil)
        await disabledEngine.unload()

        let enabledEngine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: true))
        await enabledEngine.attach(try TinyModel.container(.qwen3Small))
        await enabledEngine.startResidencyKeepAliveIfNeeded()
        let telemetry = try #require(await enabledEngine.residencyKeepAliveTelemetry())
        #expect(telemetry.isRunning)
        await enabledEngine.unload()
    }
}

private enum MuseGlimmerLiveParityHelpers {
    static func scaledMaxError(_ actual: MLXArray, _ reference: MLXArray) -> Float {
        let a = actual.asType(.float32)
        let r = reference.asType(.float32)
        return (abs(a - r) / (Float(1.0) + abs(r))).max().item(Float.self)
    }

    static func assertLogitAndArgMaxParity(
        actual: MLXArray,
        reference: MLXArray,
        tolerance: Float
    ) throws {
        eval(actual, reference)
        try #require(actual.shape == reference.shape && actual.dtype == reference.dtype)
        #expect(isFinite(actual.asType(.float32)).all().item(Bool.self))
        let err = scaledMaxError(actual, reference)
        #expect(err <= tolerance, "scaledMaxError \(err) exceeded \(tolerance)")
        let aIds = actual.argMax(axis: -1).asArray(Int32.self)
        let rIds = reference.argMax(axis: -1).asArray(Int32.self)
        if aIds != rIds {
            let refF = reference.asType(.float32).reshaped(-1, reference.dim(-1))
            let actF = actual.asType(.float32).reshaped(-1, actual.dim(-1))
            let maxAbs = abs(actF - refF).max().item(Float.self)
            for row in 0 ..< aIds.count where aIds[row] != rIds[row] {
                let rv = refF[row].asArray(Float.self)
                let gap = rv[Int(rIds[row])] - rv[Int(aIds[row])]
                #expect(gap <= 2.0 * maxAbs, "non-tie argMax mismatch at row \(row): gap \(gap) > 2*maxAbs \(2.0 * maxAbs)")
            }
        }
    }
}

@Suite("MuseGlimmer live CPU embed offload and PulsarDecodeDispatch #228 TinyModel parity (#1790)", .serialized)
struct MuseGlimmerLiveOffloadAndResidencyTests {
    @Test("MuseGlimmerTextModel live CPU embed offload matches GPU logits and greedy tokens for dense BF16 and affine Q4 on TinyModel (#228)")
    func liveCPUEmbedOffloadParityDenseAndAffineQ4() throws {
        let model = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        model.train(false)
        model.update(parameters: model.parameters().mapValues { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 })
        eval(model)
        #expect(!model.isCPUEmbedOffloadEnabled)

        let ids1 = MLXArray([Int32(42)]).reshaped(1, 1)
        let ids4 = MLXArray([Int32(5), 17, 42, 108]).reshaped(1, 4)
        let promptTokens = MLXArray([Int32(5), 17, 42, 108])
        let genParams = GenerateParameters(maxTokens: 6, temperature: 0)

        let gpuDense1 = model(ids1, cache: nil)
        let gpuDense4 = model(ids4, cache: nil)
        eval(gpuDense1, gpuDense4)
        let gpuDenseGreedy = Array(try TokenIterator(input: LMInput(tokens: promptTokens), model: model, parameters: genParams))

        let thresholds = CPUEmbeddingOffloadThresholds(minThresholdBytes: 4_096, targetHeadroomBytes: 1_000_000)
        let tightMemory = CPUEmbeddingMemorySnapshot(recommendedWorkingSetBytes: 1_500_000, residentModelBytes: 1_000_000)
        #expect(MuseGlimmerCPUEmbedOffload.shouldOffload(for: model, memory: tightMemory, thresholds: thresholds))
        let denseDecision = model.configureCPUEmbedOffload(memory: tightMemory, thresholds: thresholds)
        try #require(denseDecision.shouldOffload && model.isCPUEmbedOffloadEnabled)

        let denseRegistry = NativeKernelStatusRegistry()
        let (denseOut, denseTel) = try MuseGlimmerCPUEmbedOffload.withTelemetryScope(registry: denseRegistry) {
            let out1 = model(ids1, cache: nil)
            let out4 = model(ids4, cache: nil)
            let greedy = Array(try TokenIterator(input: LMInput(tokens: promptTokens), model: model, parameters: genParams))
            return (out1, out4, greedy)
        }
        try MuseGlimmerLiveParityHelpers.assertLogitAndArgMaxParity(actual: denseOut.0, reference: gpuDense1, tolerance: 2e-2)
        try MuseGlimmerLiveParityHelpers.assertLogitAndArgMaxParity(actual: denseOut.1, reference: gpuDense4, tolerance: 2e-2)
        #expect(denseOut.2 == gpuDenseGreedy)
        #expect(denseTel.cpuDenseGatherHits >= 3 && denseTel.gpuFallbackHits == 0)
        #expect(!native_kernel_status(registry: denseRegistry).silentFallbackDetected)

        model.setCPUEmbedOffload(nil)
        #expect(!model.isCPUEmbedOffloadEnabled)
        let qEmb = QuantizedEmbedding(model.model.embedTokens, groupSize: 64, bits: 4, mode: .affine)
        model.model.update(modules: ModuleChildren(values: ["embed_tokens": .value(qEmb)]))
        eval(model)

        let gpuQ1 = model(ids1, cache: nil)
        let gpuQ4 = model(ids4, cache: nil)
        eval(gpuQ1, gpuQ4)
        let gpuQGreedy = Array(try TokenIterator(input: LMInput(tokens: promptTokens), model: model, parameters: genParams))

        let qDecision = model.configureCPUEmbedOffload(memory: tightMemory, thresholds: thresholds)
        try #require(qDecision.shouldOffload && model.isCPUEmbedOffloadEnabled)
        let qRegistry = NativeKernelStatusRegistry()
        let (qOut, qTel) = try MuseGlimmerCPUEmbedOffload.withTelemetryScope(registry: qRegistry) {
            let out1 = model(ids1, cache: nil)
            let out4 = model(ids4, cache: nil)
            let greedy = Array(try TokenIterator(input: LMInput(tokens: promptTokens), model: model, parameters: genParams))
            return (out1, out4, greedy)
        }
        try MuseGlimmerLiveParityHelpers.assertLogitAndArgMaxParity(actual: qOut.0, reference: gpuQ1, tolerance: 2e-2)
        try MuseGlimmerLiveParityHelpers.assertLogitAndArgMaxParity(actual: qOut.1, reference: gpuQ4, tolerance: 2e-2)
        #expect(qOut.2 == gpuQGreedy)
        #expect(qTel.cpuAffineGatherHits >= 3 && qTel.gpuFallbackHits == 0)
        #expect(!native_kernel_status(registry: qRegistry).silentFallbackDetected)
    }

    @Test("Live CPU embed offload preserves hardened affine metadata gate and refuses ineligible groupSize, MXFP4, or tied embeddings")
    func preservesHardenedAffineMetadataGate() throws {
        let model = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        model.train(false)
        model.update(parameters: model.parameters().mapValues { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 })
        eval(model)
        let baseEmbed = model.model.embedTokens
        let thresholds = CPUEmbeddingOffloadThresholds(minThresholdBytes: 4_096, targetHeadroomBytes: 1_000_000)
        let tightMemory = CPUEmbeddingMemorySnapshot(recommendedWorkingSetBytes: 1_500_000, residentModelBytes: 1_000_000)

        let g32Emb = QuantizedEmbedding(baseEmbed, groupSize: 32, bits: 4, mode: .affine)
        model.model.update(modules: ModuleChildren(values: ["embed_tokens": .value(g32Emb)]))
        eval(model)
        #expect(!MuseGlimmerCPUEmbedOffload.shouldOffload(for: model, memory: tightMemory, thresholds: thresholds))
        let g32Decision = model.configureCPUEmbedOffload(memory: tightMemory, thresholds: thresholds)
        #expect(g32Decision == .keepOnGPU(reason: .invalidTableGeometry) && !model.isCPUEmbedOffloadEnabled)

        let mxfp4Emb = QuantizedEmbedding(weight: baseEmbed.weight, groupSize: 32, bits: 4, mode: .mxfp4)
        model.model.update(modules: ModuleChildren(values: ["embed_tokens": .value(mxfp4Emb)]))
        eval(model)
        model.setCPUEmbedOffload(.offloadToCPU(savedMetalBytes: 16_384, projectedHeadroomBytes: 500_000))
        #expect(!model.isCPUEmbedOffloadEnabled)
        #expect(model.cpuEmbedOffloadDecision == .keepOnGPU(reason: .invalidTableGeometry))

        let tied = try #require(
            try TinyModel.make(.museGlimmerText, adding: "\"tie_word_embeddings\": true, ") as? MuseGlimmerTextModel
        )
        tied.update(parameters: tied.parameters().mapValues { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 })
        #expect(!MuseGlimmerCPUEmbedOffload.shouldOffload(for: tied, memory: tightMemory, thresholds: thresholds))
        #expect(tied.configureCPUEmbedOffload(memory: tightMemory, thresholds: thresholds) == .keepOnGPU(reason: .tiedWordEmbeddings))
        #expect(!tied.isCPUEmbedOffloadEnabled)
    }
}

extension MuseGlimmerLiveOffloadAndResidencyTests {
    @Test("MuseGlimmerTextLayers live PulsarDecodeDispatch matches stock MLX.quantizedMM across M=1,4,12,20,40 and greedy decode on TinyModel (#228)")
    func livePulsarDecodeDispatchParityAndTelemetry() throws {
        let model = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        model.train(false)
        model.update(parameters: model.parameters().mapValues { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 })
        quantize(model: model, groupSize: 64, bits: 4, mode: .affine)
        try model.prepare()
        model.train(false)
        eval(model)
        #expect(model.isPulsarDecodeEnabled)

        let rowSizes = [1, 4, 12, 20, 40]
        let batches: [MLXArray] = rowSizes.map { rows in
            MLXArray((0 ..< rows).map { Int32(($0 * 17 + 9) % 256) }).reshaped(1, rows)
        }
        let prompt12 = MLXArray((0 ..< 12).map { Int32(($0 * 19 + 5) % 256) })
        let params = GenerateParameters(maxTokens: 6, temperature: 0)

        model.setPulsarDecodeEnabled(false)
        #expect(!model.isPulsarDecodeEnabled)
        let refOutputs = batches.map { model($0, cache: nil) }
        let refGreedy = Array(try TokenIterator(input: LMInput(tokens: prompt12), model: model, parameters: params))
        eval(refOutputs)

        model.setPulsarDecodeEnabled(true)
        #expect(model.isPulsarDecodeEnabled)
        let registry = NativeKernelStatusRegistry()
        let (liveResult, telemetry) = try PulsarDecodeDispatch.withTelemetryScope(registry: registry) {
            let outs = batches.map { model($0, cache: nil) }
            let greedy = Array(try TokenIterator(input: LMInput(tokens: prompt12), model: model, parameters: params))
            return (outs, greedy)
        }
        for (idx, actual) in liveResult.0.enumerated() {
            try MuseGlimmerLiveParityHelpers.assertLogitAndArgMaxParity(
                actual: actual, reference: refOutputs[idx], tolerance: 2e-2
            )
        }
        #expect(liveResult.1 == refGreedy)
        #expect(telemetry.stockFallbackHits == 0)
        #expect(!native_kernel_status(registry: registry).silentFallbackDetected)
        if Device.defaultDevice() == .gpu {
            #expect(telemetry.smallMRowTableHits > 0)
            if PulsarDecodeDispatch.currentHardware().gpuFamily == .apple9 && Apple9Q4SGMatrixKernel.isApple9OrNewer() {
                #expect(telemetry.apple9SGMatrixHits > 0)
            }
        }
    }

    @Test("MuseGlimmerTextLayers live PulsarDecodeDispatch falls back cleanly on CPU, Apple10 NAX override, and dense models without silent fallback alarms")
    func livePulsarCleanFallbackWhenIneligible() throws {
        let model = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        model.train(false)
        model.update(parameters: model.parameters().mapValues { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 })
        let tokens1 = MLXArray([Int32(19)]).reshaped(1, 1)

        let denseRegistry = NativeKernelStatusRegistry()
        let (_, denseTel) = PulsarDecodeDispatch.withTelemetryScope(registry: denseRegistry) {
            let out = model(tokens1, cache: nil)
            eval(out)
            return out
        }
        #expect(denseTel.totalDispatches == 0)
        #expect(!native_kernel_status(registry: denseRegistry).silentFallbackDetected)

        quantize(model: model, groupSize: 64, bits: 4, mode: .affine)
        try model.prepare()
        model.train(false)
        eval(model)

        let cpuRef = Device.withDefaultDevice(.cpu) {
            let out = model(tokens1, cache: nil)
            eval(out)
            return out
        }
        model.invalidateCompiledTraces()
        let a10Profile = PulsarHardwareProfile(gpuFamily: .apple10OrNewer, gpuCores: 20)
        let a10Registry = NativeKernelStatusRegistry()
        let (a10Out, a10Tel) = PulsarDecodeDispatch.withTelemetryScope(registry: a10Registry) {
            PulsarDecodeDispatch.$hardwareOverride.withValue(a10Profile) {
                let out = model(tokens1, cache: nil)
                eval(out)
                return out
            }
        }
        try MuseGlimmerLiveParityHelpers.assertLogitAndArgMaxParity(actual: a10Out, reference: cpuRef, tolerance: 2e-2)
        #expect(a10Tel.apple9SGMatrixHits == 0 && a10Tel.stockFallbackHits == 0)
        #expect(!native_kernel_status(registry: a10Registry).silentFallbackDetected)
    }

    @Test("Telemetry snapshots saturate on Int.max overflow, reject negative JSON counters, and clamp nativeHitRate to [0, 1] (codex #11674)")
    func telemetrySnapshotOverflowSaturationAndNegativeDecodeRejection() throws {
        let maxEmbed = MuseGlimmerCPUEmbedTelemetrySnapshot(
            cpuDenseGatherHits: .max, cpuAffineGatherHits: 1, gpuFallbackHits: .max
        )
        #expect(maxEmbed.totalCPUHits == .max && maxEmbed.totalLookups == .max)

        let clampedEmbed = MuseGlimmerCPUEmbedTelemetrySnapshot(
            cpuDenseGatherHits: -5, cpuAffineGatherHits: 3, gpuFallbackHits: -2
        )
        #expect(clampedEmbed.cpuDenseGatherHits == 0 && clampedEmbed.gpuFallbackHits == 0)
        #expect(clampedEmbed.totalCPUHits == 3 && clampedEmbed.totalLookups == 3)

        let badEmbedJSON = Data(#"{"cpu_dense_gather_hits":-1,"cpu_affine_gather_hits":0,"gpu_fallback_hits":2}"#.utf8)
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(MuseGlimmerCPUEmbedTelemetrySnapshot.self, from: badEmbedJSON)
        }

        let maxPulsar = PulsarDecodeTelemetrySnapshot(
            apple9SGMatrixHits: .max, smallMRowTableHits: 1, stockFallbackHits: .max
        )
        #expect(maxPulsar.totalNativeHits == .max && maxPulsar.totalDispatches == .max)
        #expect(maxPulsar.nativeHitRate.isFinite && maxPulsar.nativeHitRate >= 0.0 && maxPulsar.nativeHitRate <= 1.0)
        #expect(abs(maxPulsar.nativeHitRate - 0.5) < 1e-6)

        let emptyPulsar = PulsarDecodeTelemetrySnapshot()
        #expect(emptyPulsar.totalNativeHits == 0 && emptyPulsar.totalDispatches == 0 && emptyPulsar.nativeHitRate == 0.0)

        let clampedPulsar = PulsarDecodeTelemetrySnapshot(
            apple9SGMatrixHits: -1, smallMRowTableHits: 0, stockFallbackHits: 2
        )
        #expect(clampedPulsar.apple9SGMatrixHits == 0 && clampedPulsar.totalNativeHits == 0)
        #expect(clampedPulsar.totalDispatches == 2 && clampedPulsar.nativeHitRate == 0.0)

        let badPulsarJSON = Data(#"{"apple9_sgmatrix_hits":-1,"smallm_row_table_hits":0,"stock_fallback_hits":2}"#.utf8)
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(PulsarDecodeTelemetrySnapshot.self, from: badPulsarJSON)
        }
    }
}
