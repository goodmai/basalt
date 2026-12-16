import Darwin
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import Testing
@testable import BasaltCore
@testable import BasaltServer

@Suite("Magnitude #1-#3, #7: Swap/Compressor Reconciliation, Memory Cap & Sleep/Wake, Decode-Debt Fairness, Exact Math (#1433)")
struct MagnitudeMemoryFairness1433Tests {
    private typealias App = Application<RouterResponder<BasicRequestContext>>

    private static func makeApp(
        loadInitialModel: Bool = true,
        apiKey: String? = nil,
        virtualKeys: [VirtualKey] = []
    ) async throws -> (App, MockInferenceEngine, ModelOrchestratorActor<MockInferenceEngine>) {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, maxTokens: 4096, telemetry: TelemetryTracker())
        await orchestrator.setFreeMemoryProbe { 32 << 30 }
        if loadInitialModel {
            try await orchestrator.loadModel(path: "mock/model")
            await orchestrator.setModelId("org/mock-model")
        }
        let config = try ServerConfig(
            modelPath: "org/mock-model",
            restPort: 8080,
            host: "127.0.0.1",
            apiKey: apiKey,
            access: .init(virtualKeys: virtualKeys)
        )
        let server = RESTServer(orchestrator: orchestrator, config: config)
        return (Application(router: server.makeRouter()), engine, orchestrator)
    }

    @Test("MachVMSampler reads vm.swapusage and validates xsw_usage struct bounds")
    func machVMSamplerAndSwapUsage() throws {
        let liveSnapshot = try MachVMSampler().sampleChecked()
        let liveSwap = try MacOSMemoryReconciler.readSwapUsageChecked()
        #expect(liveSwap.pageSizeBytes >= 4096)
        #expect(liveSnapshot.swapTotalBytes == liveSwap.totalBytes)

        var synthetic = xsw_usage()
        synthetic.xsu_total = 4_000_000
        synthetic.xsu_used = 1_000_000
        synthetic.xsu_avail = 3_000_000
        synthetic.xsu_pagesize = 16_384
        let parsed = try MacOSMemoryReconciler.readSwapUsage { ptr, size in
            size = MemoryLayout<xsw_usage>.size
            withUnsafeBytes(of: synthetic) { raw in
                ptr.copyMemory(from: raw.baseAddress!, byteCount: MemoryLayout<xsw_usage>.size)
            }
            return 0
        }
        #expect(parsed.usedBytes == 1_000_000)
        #expect(parsed.totalBytes == 4_000_000)

        #expect(throws: MachVMSamplerError.hostStatisticsFailed(kernReturn: KERN_FAILURE)) {
            _ = try MacOSMemoryReconciler.readSwapUsage { _, size in
                size = 4
                return 0
            }
        }
    }

    @Test("MacOSMemoryReconciler admits swap-free compressor under normal pressure and bounds unwired shortfall")
    func macOSMemoryCompressorAdmissionAndUnwiredShortfall() {
        let pageSize: Int64 = 16_384
        let gib = ExpertArenaPlanner.gib
        let pagesPerGiB = gib / pageSize
        let totalRAM = 32 * gib
        let pages = ExpertArenaHost.VMPageCounts(
            internalPages: 8 * pagesPerGiB,
            purgeablePages: 1 * pagesPerGiB,
            wiredPages: 4 * pagesPerGiB,
            compressedPages: 8 * pagesPerGiB
        )
        #expect(ExpertArenaHost.reclaimableBytes(totalRAM: totalRAM, pageSize: pageSize, pages: pages) == 13 * gib)

        let swapFreeSnap = MachVMSnapshot(
            swapins: 0,
            swapouts: 10,
            compressorPageCount: UInt64(8 * pagesPerGiB),
            pageSizeBytes: UInt64(pageSize),
            physFootprintBytes: UInt64(2 * gib),
            compressedBytes: UInt64(1 * gib)
        ).withSwap(usedBytes: 0, totalBytes: UInt64(2 * gib))

        let normalResult = ExpertArenaHost.reconciledReclaimableBytes(
            MemoryReconciliationInput(totalRAMBytes: totalRAM, pageSizeBytes: pageSize, pages: pages, snapshot: swapFreeSnap)
                .withWiredGrant(limitBytes: 24 * gib, processWiredBytes: 6 * gib)
        )
        #expect(normalResult.compressorAdmitted)
        #expect(normalResult.admittedCompressorBytes == 7 * gib)
        #expect(normalResult.availableRAMBytes == 20 * gib)
        #expect(normalResult.metalHeadroomBytes == 18 * gib)
        #expect(normalResult.effectiveHeadroomBytes == 18 * gib)

        let unwiredResult = MacOSMemoryReconciler.reconcile(
            MemoryReconciliationInput(totalRAMBytes: totalRAM, pageSizeBytes: pageSize, pages: pages, snapshot: swapFreeSnap)
                .withWiredGrant(limitBytes: 10 * gib, processWiredBytes: 12 * gib)
        )
        #expect(unwiredResult.unwiredShortfallBytes == 2 * gib)
        #expect(unwiredResult.availableRAMBytes == 18 * gib)
        #expect(unwiredResult.metalHeadroomBytes == 0)
        #expect(unwiredResult.effectiveHeadroomBytes == 0)
    }

    @Test("MacOSMemoryReconciler preserves warning, critical, swap-active, and swap-growth compressor vetoes")
    func macOSMemoryCompressorVetoes() {
        let pageSize: Int64 = 16_384
        let gib = ExpertArenaPlanner.gib
        let pagesPerGiB = gib / pageSize
        let totalRAM = 32 * gib
        let pages = ExpertArenaHost.VMPageCounts(
            internalPages: 8 * pagesPerGiB,
            purgeablePages: 1 * pagesPerGiB,
            wiredPages: 4 * pagesPerGiB,
            compressedPages: 8 * pagesPerGiB
        )
        let snap = MachVMSnapshot(
            swapouts: 10,
            compressorPageCount: UInt64(8 * pagesPerGiB),
            pageSizeBytes: UInt64(pageSize),
            compressedBytes: UInt64(1 * gib)
        )

        let warnResult = MacOSMemoryReconciler.reconcile(
            MemoryReconciliationInput(totalRAMBytes: totalRAM, pageSizeBytes: pageSize, pages: pages, snapshot: snap, pressure: .warning)
        )
        #expect(!warnResult.compressorAdmitted)
        #expect(warnResult.availableRAMBytes == 13 * gib)

        let swapActive = MacOSMemoryReconciler.reconcile(
            MemoryReconciliationInput(
                totalRAMBytes: totalRAM,
                pageSizeBytes: pageSize,
                pages: pages,
                snapshot: snap.withSwap(usedBytes: 64_000_000)
            )
        )
        #expect(!swapActive.compressorAdmitted)
        #expect(swapActive.availableRAMBytes == 13 * gib)

        let swapGrowth = MacOSMemoryReconciler.reconcile(
            MemoryReconciliationInput(totalRAMBytes: totalRAM, pageSizeBytes: pageSize, pages: pages, snapshot: snap)
                .withSwapBaseline(previousSwapUsedBytes: 0, previousSwapouts: 5)
        )
        #expect(swapGrowth.swapGrowthDetected)
        #expect(!swapGrowth.compressorAdmitted)
    }
}

extension MagnitudeMemoryFairness1433Tests {
    @Test("MemoryYieldRanker ranks across subsystems by secondsSavedPerByte with zero decay and respects floors")
    func memoryYieldRankerOrderingAndFloors() {
        let candidates = [
            CacheYieldCandidate(id: "hot-kv", subsystem: .retainedPrefix, heldBytes: 1_000_000, secondsSaved: 5.0),
            CacheYieldCandidate(id: "cold-vision", subsystem: .idleVisionEncoder, heldBytes: 1_000_000, secondsSaved: 0.2)
                .withBehavior(isIdle: true),
            CacheYieldCandidate(id: "idle-drafter", subsystem: .idleDrafter, heldBytes: 2_000_000, secondsSaved: 0.8)
                .withBehavior(isIdle: true),
            CacheYieldCandidate(id: "spare", subsystem: .spareGranules, heldBytes: 500_000, secondsSaved: 0.0)
                .withBehavior(isIdle: true, canTrimPartially: true),
            CacheYieldCandidate(id: "expert-ram", subsystem: .expertRAMSlab, heldBytes: 4_000_000, floorBytes: 1_000_000, secondsSaved: 2.0)
                .withBehavior(canTrimPartially: true),
        ]
        let ranked = MemoryYieldRanker.rank(candidates)
        #expect(ranked.map(\.id) == ["spare", "cold-vision", "idle-drafter", "expert-ram", "hot-kv"])

        let plan = MemoryYieldRanker.planToCap(candidates: candidates, currentBytes: 8_500_000, capBytes: 5_000_000)
        #expect(plan.targetReclaimBytes == 3_500_000)
        #expect(plan.reclaimedBytes == 3_500_000)
        #expect(plan.remainingShortfallBytes == 0)
        #expect(plan.actions.map(\.id) == ["spare", "cold-vision", "idle-drafter"])

        let overFloorPlan = MemoryYieldRanker.planYield(candidates: [candidates[4]], targetReclaimBytes: 3_500_000)
        #expect(overFloorPlan.reclaimedBytes == 3_000_000)
        #expect(overFloorPlan.remainingShortfallBytes == 500_000)
        #expect(overFloorPlan.actions.first?.postYieldHeldBytes == 1_000_000)
    }

    @Test("REST /v1/memory/cap validates atomically, updates cap, and enforces virtual-key admin auth")
    func memoryCapRESTValidationAndAuth() async throws {
        let (app, engine, _) = try await Self.makeApp(
            apiKey: "master-secret",
            virtualKeys: [VirtualKey(key: "vk-user", id: "user-1")]
        )
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/memory/cap",
                method: .post,
                headers: [.authorization: "Bearer vk-user", .contentType: "application/json"],
                body: ByteBuffer(string: #"{"cap_bytes":1000000}"#)
            ) { #expect($0.status == .forbidden) }

            let validBody = #"{"cap_bytes":1000000,"candidates":[{"id":"cold-v","subsystem":"idle_vision_encoder","held_bytes":800000,"seconds_saved":0.1},{"id":"hot-kv","subsystem":"retained_prefix","held_bytes":800000,"seconds_saved":4.0}]}"#
            try await client.execute(
                uri: "/v1/memory/cap",
                method: .post,
                headers: [.authorization: "Bearer master-secret", .contentType: "application/json"],
                body: ByteBuffer(string: validBody)
            ) { response in
                #expect(response.status == .ok)
                let body = String(buffer: response.body)
                #expect(body.contains("\"cap_bytes\":1000000"))
                #expect(body.contains("\"reclaimed_bytes\":800000"))
                #expect(body.contains("\"cold-v\""))
            }
            #expect(await engine.releasedCaches == 1)
            #expect(await engine.appliedDirectives.last == .tight)

            try await client.execute(
                uri: "/v1/memory/cap",
                method: .post,
                headers: [.authorization: "Bearer master-secret", .contentType: "application/json"],
                body: ByteBuffer(string: #"{"cap_bytes":-5}"#)
            ) { #expect($0.status == .badRequest) }

            try await client.execute(
                uri: "/v1/memory/cap",
                method: .get,
                headers: [.authorization: "Bearer master-secret"]
            ) { response in
                #expect(response.status == .ok)
                #expect(String(buffer: response.body).contains("\"cap_bytes\":1000000"))
            }

            try await client.execute(
                uri: "/v1/memory/cap",
                method: .post,
                headers: [.authorization: "Bearer master-secret", .contentType: "application/json"],
                body: ByteBuffer(string: #"{"clear":true}"#)
            ) { #expect($0.status == .ok) }
            #expect(await engine.appliedDirectives.last == .relaxed)
        }
    }

    @Test("REST /v1/models/sleep and /v1/models/wake park and reload models and enforce admin auth")
    func sleepAndWakeRESTRoutes() async throws {
        let (app, engine, _) = try await Self.makeApp(
            apiKey: "master-secret",
            virtualKeys: [VirtualKey(key: "vk-user", id: "user-1")]
        )
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/models/sleep",
                method: .post,
                headers: [.authorization: "Bearer vk-user", .contentType: "application/json"],
                body: ByteBuffer(string: "{}")
            ) { response in
                #expect(response.status == .forbidden)
            }

            try await client.execute(
                uri: "/v1/models/sleep",
                method: .post,
                headers: [.authorization: "Bearer master-secret", .contentType: "application/json"],
                body: ByteBuffer(string: "{}")
            ) { response in
                #expect(response.status == .ok)
                let decoded = try JSONDecoder().decode(ModelSleepStatus.self, from: Data(buffer: response.body))
                #expect(decoded.sleeping)
                #expect(decoded.modelId == "org/mock-model")
            }
            let loadedAfterSleep = await engine.isLoaded
            #expect(!loadedAfterSleep)
            #expect(await engine.persistCount >= 1)

            try await client.execute(
                uri: "/v1/models/wake",
                method: .post,
                headers: [.authorization: "Bearer master-secret", .contentType: "application/json"],
                body: ByteBuffer(string: "{}")
            ) { response in
                #expect(response.status == .ok)
                let body = String(buffer: response.body)
                #expect(body.contains("\"sleeping\":false"))
                #expect(body.contains("\"status\":\"awake\""))
            }
            #expect(await engine.isLoaded)
        }

        let (unloadedApp, _, _) = try await Self.makeApp(loadInitialModel: false)
        try await unloadedApp.test(.router) { client in
            try await client.execute(
                uri: "/v1/models/wake",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: "{}")
            ) { response in
                #expect(response.status == .serviceUnavailable)
            }
        }
    }
}

extension MagnitudeMemoryFairness1433Tests {
    @Test("ForwardFairnessState tracks Duration decode debt and repays it before prefill")
    func durationDecodeDebtScheduling() async throws {
        let policy = ForwardFairnessPolicy(
            prefillChunkTokens: 256,
            maxConsecutivePrefillTicks: 1,
            decodeBurstTicks: 1
        ).withDebtBounds(maxDecodeDebt: .seconds(5), maxPrefillStarvationWait: .milliseconds(500))
        var state = ForwardFairnessState(policy: policy)
        state.enqueue(id: "dec", promptTokens: 0)
        state.enqueue(id: "pref", promptTokens: 2048)

        _ = state.nextDecision()
        let firstPrefill = state.nextDecision()
        #expect(firstPrefill == .prefillChunk(id: "pref", tokens: 256))
        state.recordObservedStep(decision: firstPrefill, elapsed: .milliseconds(400))
        #expect(state.decodeDebt == .milliseconds(400))

        for _ in 0 ..< 10 {
            let next = state.nextDecision()
            #expect(next == .decodeStep(ids: ["dec"]))
            state.recordObservedStep(decision: next, elapsed: .milliseconds(20))
        }
        #expect(state.decodeDebt == .milliseconds(200))
        #expect(state.slots["pref"]?.waitedDuration == .milliseconds(200))

        let starvingNext = state.nextDecision()
        #expect(starvingNext == .decodeStep(ids: ["dec"]))
        state.recordObservedStep(decision: starvingNext, elapsed: .milliseconds(350))
        #expect(state.decodeDebt == .zero)

        state.recordObservedDuration(id: "pref", isDecode: false, elapsed: .milliseconds(15))
        #expect(state.decodeDebt == .milliseconds(15))
        state.recordObservedDuration(id: "dec", isDecode: true, elapsed: .milliseconds(20))
        #expect(state.decodeDebt == .zero)

        let (_, _, orchestrator) = try await Self.makeApp()
        _ = try await orchestrator.generate(request: GenerationRequest(prompt: "hello", maxTokens: 4))
        let orchSnapshot = await orchestrator.fairnessSnapshot()
        #expect(orchSnapshot.slots.isEmpty)
    }

    @Test("PreemptionVictimScorer orders victims deterministically and protects recovery slots")
    func preemptionVictimScoringOrder() {
        let victims = [
            PreemptionVictimCandidate(id: "protected", isOutputBlocked: true, preemptionDebt: 0, exclusiveBytes: 900_000, replayedInputTokens: 100, accumulatedService: .milliseconds(5)).withProtectedRecovery(true),
            PreemptionVictimCandidate(id: "blocked", isOutputBlocked: true, preemptionDebt: 1, exclusiveBytes: 100_000, replayedInputTokens: 100, accumulatedService: .milliseconds(200)),
            PreemptionVictimCandidate(id: "high-bytes-per-tok", isOutputBlocked: false, preemptionDebt: 0, exclusiveBytes: 500_000, replayedInputTokens: 100, accumulatedService: .milliseconds(50)),
            PreemptionVictimCandidate(id: "low-service", isOutputBlocked: false, preemptionDebt: 0, exclusiveBytes: 200_000, replayedInputTokens: 100, accumulatedService: .milliseconds(10)),
            PreemptionVictimCandidate(id: "high-service", isOutputBlocked: false, preemptionDebt: 0, exclusiveBytes: 200_000, replayedInputTokens: 100, accumulatedService: .milliseconds(100)),
            PreemptionVictimCandidate(id: "prev-preempted", isOutputBlocked: false, preemptionDebt: 2, exclusiveBytes: 800_000, replayedInputTokens: 100, accumulatedService: .milliseconds(5)),
        ]
        let ordered = PreemptionVictimScorer.rankVictims(victims)
        #expect(ordered.map(\.id) == ["blocked", "high-bytes-per-tok", "low-service", "high-service", "prev-preempted", "protected"])

        let plan = PreemptionVictimScorer.selectVictims(from: victims, targetReclaimBytes: 1_900_000)
        #expect(!plan.victims.contains(where: { $0.id == "protected" }))
        #expect(plan.reclaimedBytes == 1_800_000)
        #expect(plan.remainingShortfallBytes == 100_000)
    }

    @Test("ExactConversionMath performs deterministic Decimal IEEE-754 rounding and RoPE inverse frequencies")
    func exactConversionMathPrecisionAndRounding() {
        let samples: [Float] = [0, 0.5, 1, 2, 10, 50, 87.3, 95, 103.2789]
        for x in samples {
            let exact = ExactConversionMath.negativeExpF32(x)
            let reference = Foundation.expf(-x)
            #expect(exact.bitPattern == reference.bitPattern)
        }
        #expect(ExactConversionMath.negativeExpF32(.nan).isNaN)
        #expect(ExactConversionMath.negativeExpF32(.infinity) == 0)
        #expect(ExactConversionMath.negativeExpF32(-.infinity) == .infinity)
        #expect(ExactConversionMath.expF32(89.5) == .infinity)

        var onePlusEps = Decimal(1)
        var eps = Decimal(1)
        var rhs = Decimal(1 << 24)
        var temp = Decimal()
        _ = NSDecimalDivide(&temp, &eps, &rhs, .bankers)
        var lhs = Decimal(1)
        _ = NSDecimalAdd(&onePlusEps, &lhs, &temp, .bankers)
        var three = Decimal(3)
        var threeEps = Decimal()
        _ = NSDecimalMultiply(&threeEps, &three, &temp, .bankers)
        var onePlusThreeEps = Decimal()
        _ = NSDecimalAdd(&onePlusThreeEps, &lhs, &threeEps, .bankers)

        #expect(ExactConversionMath.roundToFloat(onePlusEps, mode: .bankers) == 1.0)
        #expect(ExactConversionMath.roundToFloat(onePlusEps, mode: .plain) == Float(1.0) + Float(2.0 / Double(1 << 24)))
        #expect(ExactConversionMath.roundToFloat(onePlusThreeEps, mode: .bankers) == Float(1.0) + Float(4.0 / Double(1 << 24)))

        let rope = ExactConversionMath.ropeInvFreqF32(headDim: 128, theta: Decimal(10_000))
        #expect(rope.count == 64)
        #expect(rope[0] == 1.0)
        #expect(rope.last! > 0)
        for i in 1 ..< rope.count {
            #expect(rope[i] < rope[i - 1])
        }

        let scale = ExactConversionMath.quantizationScaleF32(
            maxAbs: Decimal(string: "6.0")!,
            maxQuantLevel: Decimal(127)
        )
        #expect(abs(scale - Float(6.0 / 127.0)) < 1e-7)
        #expect(ExactConversionMath.roundDecimal(Decimal(string: "1.235")!, scale: 2, mode: .bankers) == Decimal(string: "1.24")!)
    }
}

extension MagnitudeMemoryFairness1433Tests {
    @Test("DeviceLineCalibrator caches by HardwareFingerprint, persists safely to disk, and bounds live Metal probe")
    func deviceLineCalibratorCachingAndProbe() async {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-calibrator-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let cacheURL = dir.appendingPathComponent("cal.json")

        let fp1 = HardwareFingerprint(
            osVersion: "macOS 26.2",
            gpuName: "Apple M4 Pro",
            gpuArchitecture: "applegpu_g16p",
            gpuCoreCount: 20,
            physicalMemoryBytes: 48 * ExpertArenaPlanner.gib
        )
        let fp2 = HardwareFingerprint(
            osVersion: "macOS 26.2",
            gpuName: "Apple M5 Max",
            gpuArchitecture: "applegpu_g17x",
            gpuCoreCount: 40,
            physicalMemoryBytes: 128 * ExpertArenaPlanner.gib
        )

        struct StubProbe: DeviceLineProbing {
            func measure(fingerprint: HardwareFingerprint, budget: Duration) -> DeviceLineCalibration {
                let bw = fingerprint.gpuCoreCount >= 40 ? 520.0 : 260.0
                return DeviceLineCalibration(
                    fingerprint: fingerprint,
                    dramStreamGBs: bw,
                    launchLatencyMicroseconds: 35.0,
                    matrixCeilingTFLOPS: DeviceLineCalibratorCore.estimateMatrixCeilingTFLOPS(fingerprint: fingerprint),
                    weightRatesByBits: DeviceLineCalibratorCore.weightRates(dramStreamGBs: bw),
                    calibrationDurationMs: 4.5
                )
            }
        }

        let calibrator = DeviceLineCalibrator(probe: StubProbe(), cacheFileURL: cacheURL)
        let first = await calibrator.calibrate(fingerprint: fp1)
        #expect(!first.isCached)
        #expect(first.dramStreamGBs == 260.0)
        #expect(first.stepFloorMicroseconds(weightBytes: 1_000_000, bits: 4) > 35.0)

        let second = await calibrator.calibrate(fingerprint: fp1)
        #expect(second.isCached)
        #expect(second.dramStreamGBs == 260.0)

        let reloadedCalibrator = DeviceLineCalibrator(probe: StubProbe(), cacheFileURL: cacheURL)
        let fromDisk = await reloadedCalibrator.calibrate(fingerprint: fp1)
        #expect(fromDisk.isCached)
        #expect(fromDisk.fingerprint == fp1)

        let secondFP = await calibrator.calibrate(fingerprint: fp2)
        #expect(!secondFP.isCached)
        #expect(secondFP.dramStreamGBs == 520.0)

        let liveCalibrator = DeviceLineCalibrator(budget: .milliseconds(250))
        let live = await liveCalibrator.calibrate()
        #expect(live.dramStreamGBs > 0)
        #expect(live.launchLatencyMicroseconds >= 0)
        #expect(live.calibrationDurationMs < 5_000.0)
    }
}

extension MagnitudeMemoryFairness1433Tests {
    @Test("ExactConversionMath directed rounding handles NaN, underflow, overflow and saturating MemoryYieldRanker")
    func exactConversionDirectedRoundingAndYieldOverflow() {
        #expect(ExactConversionMath.roundToFloat(Decimal.nan).isNaN)
        let tiny = Decimal(string: "1e-50")!
        #expect(ExactConversionMath.roundToFloat(tiny, mode: .up) == Float.leastNonzeroMagnitude)
        #expect(ExactConversionMath.roundToFloat(-tiny, mode: .down) == -Float.leastNonzeroMagnitude)
        let huge = Decimal(string: "1e40")!
        #expect(ExactConversionMath.roundToFloat(huge, mode: .down) == Float.greatestFiniteMagnitude)
        #expect(ExactConversionMath.roundToFloat(-huge, mode: .up) == -Float.greatestFiniteMagnitude)

        let c1 = CacheYieldCandidate(id: "a", subsystem: .retainedPrefix, heldBytes: Int64.max - 1, secondsSaved: 1.0)
        let c2 = CacheYieldCandidate(id: "b", subsystem: .idleDrafter, heldBytes: Int64.max - 1, secondsSaved: 2.0)
        let plan = MemoryYieldRanker.planYield(candidates: [c1, c2], targetReclaimBytes: Int64.max)
        #expect(plan.reclaimedBytes == Int64.max)
    }
}
