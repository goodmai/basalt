import BasaltCore
@testable import BasaltInference
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

private struct StubRDMAProbe: RDMAInterconnectProbing {
    let report: RDMAProbeReport
    func probeThunderboltRDMA() -> RDMAProbeReport { report }
}

private enum ClusterTestFixtureBuilder {
    static func syntheticModelTensors(layers: Int, bytesPerLayer: UInt64) -> [SafetensorsTensorSlice] {
        var slices: [SafetensorsTensorSlice] = []
        var offset: UInt64 = 1024
        slices.append(
            SafetensorsTensorSlice(
                name: "model.embed_tokens.weight",
                layerIndex: nil,
                span: SafetensorsByteSpan(shardFile: "model-00001.safetensors", dataOffset: offset, byteLength: bytesPerLayer),
                shape: [1024, 256],
                dtype: "BF16"
            )
        )
        offset &+= bytesPerLayer
        for layer in 0 ..< layers {
            let shard = "model-\(String(format: "%05d", (layer / 8) + 1)).safetensors"
            let gateUpBytes = bytesPerLayer / 2
            let attnBytes = bytesPerLayer - gateUpBytes
            slices.append(
                SafetensorsTensorSlice(
                    name: "model.layers.\(layer).self_attn.q_proj.weight",
                    layerIndex: layer,
                    span: SafetensorsByteSpan(shardFile: shard, dataOffset: offset, byteLength: attnBytes),
                    shape: [256, 256],
                    dtype: "BF16"
                )
            )
            offset &+= attnBytes
            slices.append(
                SafetensorsTensorSlice(
                    name: "model.layers.\(layer).mlp.gate_up_proj.weight",
                    layerIndex: layer,
                    span: SafetensorsByteSpan(shardFile: shard, dataOffset: offset, byteLength: gateUpBytes),
                    shape: [512, 256],
                    dtype: "BF16"
                )
            )
            offset &+= gateUpBytes
        }
        slices.append(
            SafetensorsTensorSlice(
                name: "lm_head.weight",
                layerIndex: nil,
                span: SafetensorsByteSpan(shardFile: "model-00003.safetensors", dataOffset: offset, byteLength: bytesPerLayer),
                shape: [1024, 256],
                dtype: "BF16"
            )
        )
        return slices
    }

    static func writeMinimalSafetensors(to url: URL) throws {
        let headerObj: [String: Any] = [
            "__metadata__": ["format": "mlx"],
            "model.layers.0.mlp.gate_up_proj.weight": [
                "dtype": "BF16",
                "shape": [16, 8],
                "data_offsets": [0, 256],
            ],
            "model.layers.1.self_attn.q_proj.weight": [
                "dtype": "BF16",
                "shape": [8, 8],
                "data_offsets": [256, 384],
            ],
        ]
        let headerData = try JSONSerialization.data(withJSONObject: headerObj, options: [.sortedKeys])
        var lenLE = UInt64(headerData.count).littleEndian
        var fileData = Data(bytes: &lenLE, count: 8)
        fileData.append(headerData)
        fileData.append(Data(count: 384))
        try fileData.write(to: url)
    }

    static func unequalFourMacSpecs(gbScale: UInt64 = 1_073_741_824) -> [ClusterRankNodeSpec] {
        [
            ClusterRankNodeSpec(rank: 0, peerId: "mac-m4-max", host: "127.0.0.1", usableMemoryBytes: 128 * gbScale, computeWeight: 2.0, linkBandwidthGbps: 80),
            ClusterRankNodeSpec(rank: 1, peerId: "mac-m3-max", host: "127.0.0.1", usableMemoryBytes: 64 * gbScale, computeWeight: 1.5, linkBandwidthGbps: 80),
            ClusterRankNodeSpec(rank: 2, peerId: "mac-m4-pro", host: "127.0.0.1", usableMemoryBytes: 36 * gbScale, computeWeight: 1.0, linkBandwidthGbps: 80),
            ClusterRankNodeSpec(rank: 3, peerId: "mac-m3-pro", host: "127.0.0.1", usableMemoryBytes: 24 * gbScale, computeWeight: 0.8, linkBandwidthGbps: 40),
        ]
    }
}

@Suite("ClusterMLAAccel1338Metal", .serialized)
struct ClusterMLAAccel1338MetalTests {
    @Test func steelSparseMLAParityAcrossDTypesOddShapesAndSmallConstantBuffers() {
        #expect(SteelSparseMLAKernel.uses64BitOffsets)
        #expect(SteelSparseMLAKernel.mslSource.contains("ulong("))
        #expect(SteelSparseMLAKernel.mslHeader.contains("template <typename P>"))

        let registry = NativeKernelStatusRegistry()
        let cases: [(DType, Int, Int, Int, Int, Int, Int, Int, Float)] = [
            (.float32, 1, 1, 1, 4, 0, 5, 3, 1e-4),
            (.bfloat16, 1, 4, 5, 33, 16, 23, 7, 3e-2),
            (.float16, 2, 3, 7, 65, 33, 41, 35, 3e-2),
            (.float32, 1, 2, 3, 17, 8, 19, 11, 2e-4),
        ]
        for (idx, item) in cases.enumerated() {
            let (dtype, batch, heads, lQ, dc, dr, lK, topK, tol) = item
            let seed = UInt64(133800 + idx * 17)
            let qAbs = (MLXRandom.normal([batch, heads, lQ, dc], key: MLXRandom.key(seed)) * Float(0.3)).asType(dtype)
            let cKV = (MLXRandom.normal([batch, 1, lK, dc], key: MLXRandom.key(seed + 1)) * Float(0.3)).asType(dtype)
            let qPe: MLXArray? = dr > 0 ? (MLXRandom.normal([batch, heads, lQ, dr], key: MLXRandom.key(seed + 2)) * Float(0.2)).asType(dtype) : nil
            let kPe: MLXArray? = dr > 0 ? (MLXRandom.normal([batch, 1, lK, dr], key: MLXRandom.key(seed + 3)) * Float(0.2)).asType(dtype) : nil
            let rawIdx = (MLXRandom.uniform(low: 0, high: Float(lK), [batch, lQ, topK], key: MLXRandom.key(seed + 4))).asType(.int32)
            let vGate: MLXArray? = idx == 2 ? sigmoid(MLXRandom.normal([batch, heads, lK], key: MLXRandom.key(seed + 5))).asType(dtype) : nil
            let inputs = SteelSparseMLAInputs(qAbsorbed: qAbs, qPe: qPe, cKV: cKV, kPe: kPe, topIndices: rawIdx, valueHeadGate: vGate)
            let opts = SteelSparseMLAOptions(scale: 1.0 / sqrt(Float(dc + dr)), causal: true, qOffset: lK - lQ, useMetal: true, blockK: 16, registry: registry)

            let got = SteelSparseMLAKernel.attend(inputs, options: opts).asType(.float32)
            let ref = SteelSparseMLAKernel.referenceAttend(inputs, options: opts).asType(.float32)
            eval(got, ref)
            #expect(got.shape == ref.shape)
            let diff = abs(got - ref).max().item(Float.self)
            #expect(diff.isFinite && diff < tol)
        }
        let status = native_kernel_status(registry: registry)
        let entry = status.kernels.first { $0.name == SteelSparseMLAKernel.kernelName }
        #expect(entry != nil)
        #expect(entry?.uses64BitOffsets == true)
        #expect((entry?.hitCount ?? 0) == UInt64(cases.count))
    }

    @Test func steelSparseMLAAllMaskedNegInfSafetyAndCPUFallback() {
        let registry = NativeKernelStatusRegistry()
        let qAbs = MLXRandom.normal([1, 2, 3, 16], key: MLXRandom.key(133840)).asType(.float32)
        let cKV = MLXRandom.normal([1, 1, 8, 16], key: MLXRandom.key(133841)).asType(.float32)
        let allInvalidIdx = MLXArray([Int32](repeating: -1, count: 12)).reshaped(1, 3, 4)
        let futureIdx = MLXArray([Int32](repeating: 7, count: 12)).reshaped(1, 3, 4)

        let invalidInputs = SteelSparseMLAInputs(qAbsorbed: qAbs, cKV: cKV, topIndices: allInvalidIdx)
        let opts = SteelSparseMLAOptions(scale: 0.25, causal: true, qOffset: 0, useMetal: true, registry: registry)
        let outInvalid = SteelSparseMLAKernel.attend(invalidInputs, options: opts)
        let outFuture = SteelSparseMLAKernel.attend(SteelSparseMLAInputs(qAbsorbed: qAbs, cKV: cKV, topIndices: futureIdx), options: opts)
        eval(outInvalid, outFuture)

        #expect(!isNaN(outInvalid).any().item(Bool.self))
        #expect(!isInf(outInvalid).any().item(Bool.self))
        #expect(abs(outInvalid).max().item(Float.self) == 0.0)
        #expect(!isNaN(outFuture).any().item(Bool.self))
        #expect(!isInf(outFuture).any().item(Bool.self))
        #expect(abs(outFuture).max().item(Float.self) == 0.0)

        let cpuRegistry = NativeKernelStatusRegistry()
        let cpuOut = Device.withDefaultDevice(.cpu) {
            let validIdx = MLXArray([Int32(0), Int32(1), Int32(0), Int32(1), Int32(0), Int32(2)]).reshaped(1, 3, 2)
            let cpuOpts = SteelSparseMLAOptions(scale: 0.25, causal: true, qOffset: 0, useMetal: true, registry: cpuRegistry)
            return SteelSparseMLAKernel.attend(SteelSparseMLAInputs(qAbsorbed: qAbs, cKV: cKV, topIndices: validIdx), options: cpuOpts)
        }
        eval(cpuOut)
        #expect(!isNaN(cpuOut).any().item(Bool.self))
        let cpuSnap = native_kernel_status(registry: cpuRegistry)
        #expect(cpuSnap.customKernelFallbacks == 1)
    }

    @Test func steelSparseMLAAbsorbedParityOnGatedMLAAndTinyModel() throws {
        let model = try TinyModel.make(.bailingHybrid)
        model.train(false)
        let cache = try model.newCache(parameters: nil)
        let prompt = MLXArray([Int32(1), Int32(4), Int32(9), Int32(15)]).reshaped(1, 4)
        let tinyLogits = model(prompt, cache: cache)[0..., -1, 0...]
        eval(tinyLogits)
        #expect(!isNaN(tinyLogits).any().item(Bool.self))

        var cfg = GatedMLAConfiguration(hiddenSize: 64, numHeads: 4, kvLoraRank: 32, qkNopeHeadDim: 16, qkRopeHeadDim: 8, vHeadDim: 16)
        cfg.outputGate = .none
        let mla = GatedMLAAttention(cfg)
        mla.train(false)

        let x = (MLXRandom.normal([1, 6, 64], key: MLXRandom.key(133860)) * Float(0.2)).asType(.float32)
        let (qNopeOpt, qPe, _) = mla.projectQuery(x, batch: 1, length: 6, offset: nil)
        let qNope = try #require(qNopeOpt)
        let (cKV, kPe) = mla.projectLatentKV(x, batch: 1, length: 6, offset: nil)
        let topIdx = MLXArray([
            Int32(0), Int32(-1), Int32(-1),
            Int32(0), Int32(1), Int32(-1),
            Int32(0), Int32(1), Int32(2),
            Int32(1), Int32(2), Int32(3),
            Int32(2), Int32(3), Int32(4),
            Int32(3), Int32(4), Int32(5),
        ]).reshaped(1, 6, 3)

        let registry = NativeKernelStatusRegistry()
        let steelOpts = SteelSparseMLAOptions(scale: mla.scale, causal: true, qOffset: 0, useMetal: true, registry: registry)
        let steelReq = SteelSparseMLAKernel.AbsorbedMLARequest(qNope: qNope, qPe: qPe, cKV: cKV, kPe: kPe, topIndices: topIdx)
        let steelOut = try #require(SteelSparseMLAKernel.attendAbsorbedMLA(steelReq, kvBProj: mla.kvBProj, config: cfg, options: steelOpts))
        let qAbs = try #require(BailingHybridMLAAbsorption.embedQuery(qNope, kvBProj: mla.kvBProj, heads: cfg.numHeads, nopeDim: cfg.qkNopeHeadDim, vDim: cfg.vHeadDim))
        let stockLatent = DSALightningIndexerMetal.sparseLatentAttention(
            DSALightningIndexerMetal.SparseLatentInputs(qAbsorbed: qAbs, qPe: qPe, cKV: cKV, kPe: kPe, topIndices: topIdx),
            options: DSALightningIndexerMetal.SparseLatentOptions(scale: mla.scale, causal: true, qOffset: 0, useMetal: false)
        )
        let stockOut = try #require(BailingHybridMLAAbsorption.unembedOutput(stockLatent, kvBProj: mla.kvBProj, heads: cfg.numHeads, nopeDim: cfg.qkNopeHeadDim, vDim: cfg.vHeadDim))
        eval(steelOut, stockOut)
        let maxDiff = abs(steelOut - stockOut).max().item(Float.self)
        #expect(maxDiff < 1e-4)
        #expect(argMax(steelOut.reshaped(-1), axis: -1).item(Int.self) == argMax(stockOut.reshaped(-1), axis: -1).item(Int.self))
    }

    @Test func metalFENAXOneTokenParityCanaryGate() {
        let live = HeterogeneousPrefillANEPlanner.evaluateCanaryGate(seed: 1338)
        #expect(live.passed)
        #expect(!live.gpuArchitecture.isEmpty)
        #expect(live.maxAbsDiff <= 2e-2)

        let fakeFail = MetalFENAXCanaryResult(
            passed: false,
            metrics: MetalFENAXCanaryMetrics(maxAbsDiff: 0.5, e8m0MaxAbsDiff: 0.0, tolerance: 2e-2, gpuTokenID: 1, cpuTokenID: 2),
            stamp: MetalToolchainStamp(
                device: MetalDeviceStamp(chipModel: "M4 Pro", gpuName: "Apple M4 Pro", gpuArchitecture: "applegpu_g16s", naxHardwareAvailable: false),
                compiler: MetalCompilerStamp(macOSVersion: "16.0", xcodeVersion: "27.0", metalFEVersion: "metalfe-test"),
                capturedAtISO8601: "2026-12-13T00:00:00Z"
            ),
            failureReason: "greedy_token_mismatch"
        )
        let gated = HeterogeneousPrefillANEPlanner.evaluateCanaryGate(overrideResult: fakeFail)
        #expect(!gated.passed)
        let decision = HeterogeneousPrefillANEPlanner.routeProjection(
            kind: .tokenLocalZGate,
            policy: ANEPrefillPolicy(optInEnabled: true, requireCanaryPass: true),
            hasNAX: false,
            canaryPassed: gated.passed
        )
        #expect(!decision.aneEnabled)
        #expect(decision.target == .metalGPU)
        #expect(decision.disableReason == .canaryFailed)
    }
}

@Suite("ClusterMLAAccel1338CPU")
struct ClusterMLAAccel1338CPUTests {
    @Test func shardBeforeLoadParsesSafetensorsAndBoundsNode0PeakRAM() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appending(component: "basalt-f6-1338-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let fileURL = tmpDir.appending(component: "model-00001.safetensors")
        try ClusterTestFixtureBuilder.writeMinimalSafetensors(to: fileURL)

        let parsed = try ShardBeforeLoadPlanner.parseSafetensorsHeader(at: fileURL, under: tmpDir)
        #expect(parsed.count == 2)
        #expect(parsed[0].layerIndex == 0)
        #expect(parsed[1].layerIndex == 1)
        #expect(throws: ShardPlanError.self) {
            _ = try ShardBeforeLoadPlanner.parseSafetensorsHeader(at: URL(fileURLWithPath: "/etc/hosts"), under: tmpDir)
        }

        let tensors = ClusterTestFixtureBuilder.syntheticModelTensors(layers: 24, bytesPerLayer: 100 * 1_048_576)
        let specs = Array(ClusterTestFixtureBuilder.unequalFourMacSpecs().prefix(3))
        let plan = try ShardBeforeLoadPlanner.plan(tensors: tensors, totalLayers: 24, nodes: specs, streamBufferBytes: 8 * 1_048_576)

        #expect(plan.assignments.count == 3)
        #expect(plan.assignments[0].layerRange.count > plan.assignments[2].layerRange.count)
        #expect(plan.node0ProjectedPeakBytes < plan.modelTotalBytes)
        let allSSHAcceptNew = plan.sshLaunchCommands.allSatisfy { $0.contains("StrictHostKeyChecking=accept-new") }
        #expect(allSSHAcceptNew)
        for assignment in plan.assignments {
            #expect(!assignment.gateUpSplits.isEmpty)
            let allSymmetric = assignment.gateUpSplits.allSatisfy { $0.isSymmetric }
            #expect(allSymmetric)
        }

        let metrics = try ShardBeforeLoadPlanner.streamDistribute(
            plan: plan,
            readSlice: { req in Data(count: Int(min(req.chunkLength, 4096))) },
            deliverChunk: { _, _ in }
        )
        #expect(metrics.node0PeakResidentBytes < plan.modelTotalBytes)
        #expect(metrics.chunksTransferred > 24)
    }

    @Test func oddGateUpRowsAndThreeMacMeshReachabilityGuards() throws {
        let badTensor = SafetensorsTensorSlice(
            name: "model.layers.0.mlp.gate_up_proj.weight",
            layerIndex: 0,
            span: SafetensorsByteSpan(shardFile: "s.safetensors", dataOffset: 0, byteLength: 1024),
            shape: [17, 8],
            dtype: "BF16"
        )
        let specs = Array(ClusterTestFixtureBuilder.unequalFourMacSpecs().prefix(3))
        #expect(throws: ShardPlanError.oddFusedGateUpRows(tensor: badTensor.name, rows: 17)) {
            _ = try ShardBeforeLoadPlanner.plan(tensors: [badTensor], totalLayers: 1, nodes: specs)
        }

        let fullMesh: Set<String> = [
            "mac-m4-max->mac-m3-max", "mac-m3-max->mac-m4-max",
            "mac-m4-max->mac-m4-pro", "mac-m4-pro->mac-m4-max",
            "mac-m3-max->mac-m4-pro", "mac-m4-pro->mac-m3-max",
        ]
        try ShardBeforeLoadPlanner.verifyMeshReachability(nodes: specs, reachablePairs: fullMesh)
        var brokenMesh = fullMesh
        brokenMesh.remove("mac-m4-pro->mac-m3-max")
        #expect(throws: ShardPlanError.meshUnreachable(from: "mac-m3-max", to: "mac-m4-pro")) {
            try ShardBeforeLoadPlanner.verifyMeshReachability(nodes: specs, reachablePairs: brokenMesh)
        }
    }

    @Test func tb5RDMAToTCPFallbackPostSleepReconnectAndWeightTeardown() {
        let readyProbe = StubRDMAProbe(report: RDMAProbeReport(
            interfaceName: "rdma0", rdmaSupported: true, deviceAvailable: true, linkUp: true, measuredGbps: 80.0
        ))
        let readyDecision = ClusterTransportSelector.select(probe: readyProbe, preferRDMA: true)
        #expect(readyDecision.selectedTransport == .tb5RDMA)
        #expect(!readyDecision.fellBackToTCP)

        let unavailableProbe = StubRDMAProbe(report: RDMAProbeReport(
            interfaceName: "bridge0", rdmaSupported: false, deviceAvailable: false, linkUp: false, measuredGbps: 0, failureReason: "tb5_rdma_missing"
        ))
        let fallbackDecision = ClusterTransportSelector.select(probe: unavailableProbe, preferRDMA: true)
        #expect(fallbackDecision.selectedTransport == .tcpFallback)
        #expect(fallbackDecision.fellBackToTCP)

        #expect(ClusterTransportSelector.classifyError(exitStatus: 255, message: "ssh broken pipe after wake") == .postSleepTransientSSH)
        #expect(ClusterTransportSelector.classifyError(errnoCode: ECONNRESET, message: "Connection reset") == .transientSocketReset)
        #expect(ClusterTransportSelector.classifyError(message: "Permission denied (publickey)") == .authenticationFailed)

        var core = ClusterReconnectCore(initialTransport: .tb5RDMA, epoch: 1, maxTransientRetries: 2)
        #expect(core.reduce(.linkError(kind: .rdmaHandshakeFailed, epoch: 1)) == .fallbackToTCPAndReconnect(attempt: 1, epoch: 1))
        #expect(core.reduce(.reconnectSucceeded(transport: .tcpFallback, epoch: 1)) == .markConnected(transport: .tcpFallback, epoch: 1))
        #expect(core.reduce(.linkError(kind: .postSleepTransientSSH, epoch: 99)) == .none)
        #expect(core.reduce(.linkError(kind: .postSleepTransientSSH, epoch: 1)) == .reconnect(transport: .tcpFallback, attempt: 1, epoch: 1))
        #expect(core.reduce(.linkError(kind: .authenticationFailed, epoch: 1)) == .evictPeer(reason: "authentication_failed"))

        let ledger = RankWeightLedger(rank: 2, residentBytes: 4_000_000_000, assignedLayerCount: 8)
        let freed = ledger.releaseRankWeights()
        #expect(freed == 4_000_000_000)
    }

    @Test func localhostFourRankClusterParallelToolBurstAndExplicitTeardown() async throws {
        let specs = ClusterTestFixtureBuilder.unequalFourMacSpecs()
        let unavailableRDMA = StubRDMAProbe(report: RDMAProbeReport(
            interfaceName: "bridge0", rdmaSupported: false, deviceAvailable: false, linkUp: false, measuredGbps: 0, failureReason: "tb5_rdma_unavailable"
        ))
        let cluster = LocalhostMultiRankCluster(specs: specs, rdmaProbe: unavailableRDMA, preferRDMA: true)
        let tensors = ClusterTestFixtureBuilder.syntheticModelTensors(layers: 16, bytesPerLayer: 1_048_576)
        let dist = try await cluster.bootstrapShardBeforeLoad(tensors: tensors, totalLayers: 16, streamBufferBytes: 262_144)

        let totalModelBytes = tensors.reduce(UInt64(0)) { $0 &+ $1.byteLength }
        #expect(dist.node0PeakResidentBytes < totalModelBytes)

        let snapBefore = await cluster.snapshot()
        #expect(snapBefore.activeTransport == .tcpFallback)
        #expect(snapBefore.fellBackToTCP)
        #expect(snapBefore.residentBytesByRank.count == 4)

        let burst: [ClusterToolRequest] = (0 ..< 24).map { idx in
            let reqId = String(format: "subagent-%02d", idx)
            let tokens: [Int32] = [Int32(10 + idx), Int32(20 + idx), Int32(30 + idx)]
            let toolName: String? = idx.isMultiple(of: 3) ? nil : "search_codebase"
            return ClusterToolRequest(
                requestId: reqId,
                promptTokens: tokens,
                requestedToolName: toolName,
                toolArgumentsJSON: "{\"shard\": \(idx)}"
            )
        }
        let outcomes = try await cluster.runParallelToolBurst(burst)
        #expect(outcomes.count == 24)
        for outcome in outcomes {
            #expect(outcome.ranksVisited == [0, 1, 2, 3])
            #expect(outcome.transportUsed == ClusterLinkTransport.tcpFallback)
            #expect(outcome.obeysToolEnvelopeInvariant)
        }

        let reconnectAction = await cluster.simulatePostSleepDisconnect(rank: 2, errnoCode: ECONNRESET, message: "Connection reset by peer")
        #expect(reconnectAction == .reconnect(transport: .tcpFallback, attempt: 1, epoch: 1))
        let postWake = try await cluster.runPipelineRequest(ClusterToolRequest(requestId: "post-wake", promptTokens: [1, 2, 3], requestedToolName: "read_file"))
        #expect(postWake.obeysToolEnvelopeInvariant)
        #expect(postWake.toolCalls.count == 1)

        let freed = await cluster.shutdownAndReleaseAllWeights()
        #expect(freed == totalModelBytes)
        let snapAfter = await cluster.snapshot()
        #expect(snapAfter.reconnectCount == 1)
        let allZeroResidual = snapAfter.residentBytesByRank.values.allSatisfy { $0 == 0 }
        #expect(allZeroResidual)
    }

    @Test func optInNonNAXANERoutingCalibrationEvictionAndHeterogeneousPrefill() {
        #expect(HeterogeneousPrefillANEPlanner.detectHasNAX(architecture: "applegpu_g17g"))
        #expect(HeterogeneousPrefillANEPlanner.detectHasNAX(architecture: "apple10"))
        #expect(!HeterogeneousPrefillANEPlanner.detectHasNAX(architecture: "applegpu_g16s"))

        let defaultPolicy = ANEPrefillPolicy()
        #expect(!defaultPolicy.optInEnabled)
        let offDecision = HeterogeneousPrefillANEPlanner.routeProjection(kind: .tokenLocalZGate, policy: defaultPolicy, hasNAX: false)
        #expect(!offDecision.aneEnabled && offDecision.disableReason == .optInNotEnabled)

        let optIn = ANEPrefillPolicy(optInEnabled: true)
        let naxDecision = HeterogeneousPrefillANEPlanner.routeProjection(kind: .tokenLocalZGate, policy: optIn, hasNAX: true)
        #expect(!naxDecision.aneEnabled && naxDecision.disableReason == .naxHardwarePresent)

        let qkvDecision = HeterogeneousPrefillANEPlanner.routeProjection(kind: .recurrentQKV, policy: optIn, hasNAX: false)
        #expect(!qkvDecision.aneEnabled && qkvDecision.disableReason == .recurrentGDNQKVForbidden && qkvDecision.preserveCheckpointPrecision)

        let mmDecision = HeterogeneousPrefillANEPlanner.routeProjection(kind: .denseMLPGateUp, policy: optIn, hasNAX: false, isMultimodalPrefixHit: true)
        #expect(!mmDecision.aneEnabled && mmDecision.disableReason == .multimodalPrefixHit)

        let zGateDecision = HeterogeneousPrefillANEPlanner.routeProjection(kind: .tokenLocalZGate, policy: optIn, hasNAX: false)
        #expect(zGateDecision.aneEnabled && zGateDecision.target == .aneINT8)

        let gateUpDecision = HeterogeneousPrefillANEPlanner.routeProjection(kind: .denseMLPGateUp, policy: optIn, hasNAX: false)
        #expect(gateUpDecision.aneEnabled && gateUpDecision.target == .aneINT8 && gateUpDecision.useNativeSwiGLUMerge)

        var calBank = ANECalibrationBankState()
        #expect(calBank.beginTuningStep(stepId: 1, bankBytes: 64 * 1_048_576) == 0)
        #expect(calBank.beginTuningStep(stepId: 2, bankBytes: 64 * 1_048_576) == 64 * 1_048_576)
        #expect(calBank.peakBankBytes == 64 * 1_048_576)
        #expect(calBank.evictBetweenSteps() == 64 * 1_048_576)
        #expect(calBank.residentBankBytes == 0 && calBank.evictionCount == 2)

        let helper = HeterogeneousHelperNode(nodeId: "cuda-rtx", kind: .linuxCUDA, usableMemoryBytes: 80 * 1_073_741_824, prefillTokensPerSecond: 18_000, linkBandwidthGbps: 80)
        let longPlan = HeterogeneousPrefillANEPlanner.planHeterogeneousPrefill(
            HeterogeneousPrefillRequest(promptLength: 65_536, totalLayers: 64, localPrefillTPS: 1_800, hasPLEEngram: true),
            helper: helper
        )
        #expect(longPlan.offloadEnabled && longPlan.streamPLEEngramRows && longPlan.projectedSpeedup > 2.0)
        let shortPlan = HeterogeneousPrefillANEPlanner.planHeterogeneousPrefill(
            HeterogeneousPrefillRequest(promptLength: 512, totalLayers: 64, localPrefillTPS: 1_800, hasPLEEngram: true),
            helper: helper
        )
        #expect(!shortPlan.offloadEnabled)
    }
}
