import BasaltCore
import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

@Suite("Frontier Dec 2026 #1329 pure-CPU value core and fail-closed safety guards")
struct FrontierDec2026Methods1329CPUTests {
    @Test("DropKSTilePlanner selects Strassen-Winograd on eligible even shapes and falls back on small or odd shapes")
    func dropKSPlannerEligibilityAndPeeling() {
        let cfg = DropKSConfig(minTileDimension: 64, maxRecursionDepth: 2, peelOutlierRatio: 5.0, maxPeelFraction: 0.25)
        let plan = DropKSTilePlanner.plan(rows: 128, inner: 128, cols: 128, config: cfg)
        if case let .strassenWinograd(depth, leaf, flopRatio) = plan {
            #expect(depth == 2)
            #expect(leaf == DropKSTileGeometry(rows: 32, inner: 32, cols: 32))
            #expect(abs(flopRatio - (49.0 / 64.0)) < 1e-9)
        } else {
            Issue.record("Expected Strassen-Winograd plan for 128x128x128")
        }

        #expect(DropKSTilePlanner.plan(rows: 32, inner: 32, cols: 32, config: cfg) == .fallback(reason: .belowMinTileDimension))
        #expect(DropKSTilePlanner.plan(rows: 65, inner: 64, cols: 64, config: cfg) == .fallback(reason: .indivisibleDimensions))
        #expect(DropKSTilePlanner.plan(rows: 0, inner: 64, cols: 64, config: cfg) == .fallback(reason: .invalidDimensions))

        var maxRows = Array(repeating: Float(1.0), count: 16)
        maxRows[3] = 25.0
        maxRows[11] = 40.0
        let peel = DropKSTilePlanner.selectOutlierRows(rowMaxAbs: maxRows, config: cfg)
        #expect(peel.peeledRowIndices == [3, 11])
        #expect(peel.shouldFallbackToDense == false)

        let nanPeel = DropKSTilePlanner.selectOutlierRows(rowMaxAbs: [1.0, .nan, 1.0], config: cfg)
        #expect(nanPeel.shouldFallbackToDense == true)
    }

    @Test("MiniMeshSSRJournal tracks monotonic generation IDs, rolls back cleanly, and plans keep-warm and 3D MoE slices")
    func miniMeshSSRJournalAndPlanners() throws {
        var journal = MiniMeshSSRJournal(initialGenerationID: 10)
        let s0 = journal.recordSnapshot(tokenID: 101, byteSize: 4096)
        let s1 = journal.recordSnapshot(tokenID: 102, byteSize: 4096)
        let s2 = journal.recordSnapshot(tokenID: 103, byteSize: 4096)
        #expect(s0.generationID == 10)
        #expect(s1.generationID == 11)
        #expect(s2.generationID == 12)
        #expect(journal.totalBytes == 12_288)

        let kept = try journal.rollback(keepingAcceptedCount: 2)
        #expect(kept == s1)
        #expect(journal.snapshots.count == 2)
        #expect(journal.rollbackCount == 1)

        #expect(throws: MiniMeshSSRError.invalidAcceptedCount(requested: 5, available: 2)) {
            try journal.rollback(keepingAcceptedCount: 5)
        }

        let cfg = MiniMeshSSRConfig(keepWarmIdleThresholdMs: 5.5, keepWarmMatrixDim: 768)
        #expect(MiniMeshPlanner.planKeepWarm(isDecodePhase: false, idleMilliseconds: 10.0, config: cfg).shouldPulse == false)
        #expect(MiniMeshPlanner.planKeepWarm(isDecodePhase: true, idleMilliseconds: 2.0, config: cfg).shouldPulse == false)
        let pulse = MiniMeshPlanner.planKeepWarm(isDecodePhase: true, idleMilliseconds: 6.5, config: cfg)
        #expect(pulse.shouldPulse == true)
        #expect(pulse.matrixDim == 768)

        let slices = try MiniMeshPlanner.plan3DMoESlices(expertCount: 10, rankCount: 3, bytesPerExpert: 1024)
        #expect(slices.map(\.expertRange) == [0 ..< 4, 4 ..< 7, 7 ..< 10])
        #expect(slices[0].estimatedBytes == 4096)
    }

    @Test("CHALICEQuantizerCore enforces E2M1 round-half-to-even, coupled MSE improvement, and involutory GHA")
    func chaliceCoreDiscreteSweepAndGHA() {
        #expect(CHALICEQuantizerCore.decodeE2M1Code(CHALICEQuantizerCore.quantizeE2M1Code(0.75)) == 1.0)
        #expect(CHALICEQuantizerCore.decodeE2M1Code(CHALICEQuantizerCore.quantizeE2M1Code(1.75)) == 2.0)
        #expect(CHALICEQuantizerCore.decodeE2M1Code(CHALICEQuantizerCore.quantizeE2M1Code(3.5)) == 4.0)

        let blockValues: [Float] = [
            0.12, -0.45, 0.91, -1.33, 2.15, -0.88, 0.37, 5.90,
            -0.21, 0.64, -1.05, 0.77, -0.52, 1.44, -0.19, 0.83
        ]
        let nvBlock = CHALICEQuantizerCore.quantizeBlockCoupled(
            blockValues,
            config: CHALICEBlockConfig(format: .nvfp4E4M3, groupSize: 16)
        )
        let mxBlock = CHALICEQuantizerCore.quantizeBlockCoupled(
            blockValues,
            config: CHALICEBlockConfig(format: .mxfp4E8M0, groupSize: 16)
        )
        #expect(nvBlock.codes.count == 16)
        #expect(mxBlock.codes.count == 16)
        #expect(nvBlock.mseError <= mxBlock.mseError + 1e-6)
        #expect(nvBlock.mseError < 0.05)

        let calib: [[Float]] = [
            [8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0],
            [7.5, 7.2, 7.9, 7.4, 7.8, 7.1, 7.6, 7.3]
        ]
        let signs = CHALICEQuantizerCore.greedyHadamardSigns(calibrationRows: calib)
        #expect(signs.count == 8)
        let rawPeak = CHALICEQuantizerCore.walshHadamardTransform(calib[0]).map(abs).max() ?? 0
        let aligned = zip(calib[0], signs).map(*)
        let ghaPeak = CHALICEQuantizerCore.walshHadamardTransform(aligned).map(abs).max() ?? 0
        #expect(ghaPeak < rawPeak)

        let roundTrip = CHALICEQuantizerCore.walshHadamardTransform(
            CHALICEQuantizerCore.walshHadamardTransform(calib[1])
        )
        for (a, b) in zip(calib[1], roundTrip) {
            #expect(abs(a - b) < 1e-4)
        }
    }

    @Test("PyramidSparseAttentionPlanner falls back to exact dense at zero sparsity and compresses under sparsity")
    func psaPlannerAndSpectralOrthogonalization() {
        let densePlan = PyramidSparseAttentionPlanner.plan(
            keyLength: 128,
            blockImportanceScores: [0.1, 0.9, 0.2, 0.8, 0.3, 0.7],
            config: PyramidSparseAttentionConfig(sparsityRatio: 0.0, blockSize: 16, recentDenseTokens: 32)
        )
        #expect(densePlan.isDenseExact == true)
        #expect(densePlan.selectedFineBlocks == [0 ..< 128])
        #expect(densePlan.compressedPyramidBlocks.isEmpty)

        let sparsePlan = PyramidSparseAttentionPlanner.plan(
            keyLength: 128,
            blockImportanceScores: [0.1, 0.9, 0.2, 0.8, 0.3, 0.7],
            config: PyramidSparseAttentionConfig(sparsityRatio: 0.5, blockSize: 16, recentDenseTokens: 32, pyramidPoolFactor: 2)
        )
        #expect(sparsePlan.isDenseExact == false)
        #expect(sparsePlan.activeKVTokenBudget < 128)
        #expect(!sparsePlan.compressedPyramidBlocks.isEmpty)

        let shifts = PSASpectralCore.policyShiftWeights(
            expertLogProbs: [-0.2, -1.5, .nan],
            baseLogProbs: [-1.2, -1.5, -0.5]
        )
        #expect(abs(shifts[0] - 1.0) < 1e-9)
        #expect(shifts[1] == 0.0)
        #expect(shifts[2] == 0.0)

        let mat: [[Double]] = [
            [2.0, 0.5],
            [0.3, 1.8],
            [0.1, -0.4]
        ]
        let ortho = PSASpectralCore.polarOrthogonalize(matrix: mat, iterations: 12)
        let dot00 = ortho[0][0] * ortho[0][0] + ortho[1][0] * ortho[1][0] + ortho[2][0] * ortho[2][0]
        let dot01 = ortho[0][0] * ortho[0][1] + ortho[1][0] * ortho[1][1] + ortho[2][0] * ortho[2][1]
        #expect(abs(dot00 - 1.0) < 1e-4)
        #expect(abs(dot01) < 1e-4)
    }
}

extension FrontierDec2026Methods1329CPUTests {
    @Test("SealKVSealer preserves per-channel offsets, compresses KV blocks, and fails closed on any tamper")
    func sealKVRoundTripAndTamperRejection() throws {
        let key = Data("0123456789abcdef0123456789abcdef".utf8)
        var kv: [Float] = []
        for t in 0 ..< 16 {
            for ch in 0 ..< 8 {
                let channelBias = Float(ch + 1) * 50.0
                let variation = Float(sin(Double(t * 3 + ch))) * 0.5
                kv.append(channelBias + variation)
            }
        }
        let header4 = SealKVBlockHeader(layerIndex: 2, blockIndex: 4, tokenCount: 16, channelDim: 8, epoch: 7, mode: .trellis4Bit)
        let sealed4 = try SealKVSealer.seal(values: kv, header: header4, keyBytes: key)
        #expect(sealed4.compressionRatio > 3.5)
        let restored4 = try SealKVSealer.unseal(sealed4, keyBytes: key)
        let maxErr4 = zip(kv, restored4).map { abs($0 - $1) }.max() ?? 999
        #expect(maxErr4 < 0.08)

        let headerLossless = SealKVBlockHeader(layerIndex: 2, blockIndex: 4, tokenCount: 16, channelDim: 8, epoch: 7, mode: .losslessFP32)
        let sealedLossless = try SealKVSealer.seal(values: kv, header: headerLossless, keyBytes: key)
        let restoredLossless = try SealKVSealer.unseal(sealedLossless, keyBytes: key)
        let maxErrLossless = zip(kv, restoredLossless).map { abs($0 - $1) }.max() ?? 999
        #expect(maxErrLossless < 1e-5)

        var badPayload = sealed4.payload
        badPayload[0] ^= 0x01
        let tamperedPayload = SealKVBlock(
            header: sealed4.header,
            channelOffsets: sealed4.channelOffsets,
            channelScales: sealed4.channelScales,
            payload: badPayload,
            contentDigestSHA256: sealed4.contentDigestSHA256,
            hmacTagSHA256: sealed4.hmacTagSHA256
        )
        #expect(throws: SealKVError.tamperDetected) {
            try SealKVSealer.unseal(tamperedPayload, keyBytes: key)
        }

        let movedHeader = SealKVBlockHeader(layerIndex: 3, blockIndex: 4, tokenCount: 16, channelDim: 8, epoch: 7, mode: .trellis4Bit)
        let replayedBlock = SealKVBlock(
            header: movedHeader,
            channelOffsets: sealed4.channelOffsets,
            channelScales: sealed4.channelScales,
            payload: sealed4.payload,
            contentDigestSHA256: sealed4.contentDigestSHA256,
            hmacTagSHA256: sealed4.hmacTagSHA256
        )
        #expect(throws: SealKVError.tamperDetected) {
            try SealKVSealer.unseal(replayedBlock, keyBytes: key)
        }

        #expect(throws: SealKVError.emptyKeyMaterial) {
            try SealKVSealer.seal(values: kv, header: header4, keyBytes: Data())
        }
    }

    @Test("CARKVBlockScheduler prioritizes pinned prefixes and contended blocks, plans delta sync, and compacts states")
    func carKVPrioritizationAndCompaction() {
        let blocks: [CARKVBlockMeta] = [
            CARKVBlockMeta(
                blockID: 1,
                contentDigest: Data([1]),
                byteSize: 100,
                isPinnedSystemPrefix: true,
                telemetry: CARKVBlockTelemetry(activeSessionCount: 1, lastAccessTick: 1, recomputeCostMs: 1.0)
            ),
            CARKVBlockMeta(
                blockID: 2,
                contentDigest: Data([2]),
                byteSize: 100,
                isPinnedSystemPrefix: false,
                telemetry: CARKVBlockTelemetry(activeSessionCount: 6, lastAccessTick: 8, recomputeCostMs: 4.0)
            ),
            CARKVBlockMeta(
                blockID: 3,
                contentDigest: Data([3]),
                byteSize: 100,
                isPinnedSystemPrefix: false,
                telemetry: CARKVBlockTelemetry(activeSessionCount: 0, lastAccessTick: 2, recomputeCostMs: 0.5)
            )
        ]
        let plan = CARKVBlockScheduler.planEviction(blocks: blocks, byteBudget: 200, currentTick: 10)
        #expect(plan.retainedBlockIDs == [1, 2])
        #expect(plan.evictedBlockIDs == [3])
        #expect(plan.retainedBytes == 200)

        let missing = CARKVBlockScheduler.missingBlockDigests(
            required: [Data([1]), Data([2]), Data([2]), Data([3])],
            availableOnTarget: Set([Data([1])])
        )
        #expect(missing == [Data([2]), Data([3])])

        let basis: [[Float]] = [
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ]
        let state: [Float] = [3.5, -2.25, 0.15, -0.08]
        let compacted = CARKVBasisCompactor.compact(vector: state, orthonormalBasis: basis)
        let recon = CARKVBasisCompactor.reconstruct(compacted, orthonormalBasis: basis)
        let maxErr = zip(state, recon).map { abs($0 - $1) }.max() ?? 999
        #expect(maxErr < 0.003)
    }

    @Test("HeadStartScheduler and SpancastTreePlanner schedule prefix warm-starts and extract span trees")
    func headStartAndSpancastScheduling() {
        let cfg = HeadStartConfig(draftWidth: 4, minConfidenceToWarmStart: 0.6, intermediateLayerIndex: 6)
        let pred = HeadStartScheduler.predictWarmStart(intermediateTokenConfidences: [0.9, 0.8, 0.7, 0.3], config: cfg)
        #expect(pred.shouldWarmStart == true)
        #expect(pred.predictedAcceptedPrefix == 3)

        let hit = HeadStartScheduler.resolveVerification(prediction: pred, actualAcceptedPrefix: 3)
        #expect(hit.warmStartHit == true)
        #expect(hit.discardedSpeculativeDrafts == 0)

        let miss = HeadStartScheduler.resolveVerification(prediction: pred, actualAcceptedPrefix: 1)
        #expect(miss.warmStartHit == false)
        #expect(miss.committedAcceptedCount == 1)
        #expect(miss.discardedSpeculativeDrafts == 1)

        let nanPred = HeadStartScheduler.predictWarmStart(intermediateTokenConfidences: [0.9, .nan], config: cfg)
        #expect(nanPred.shouldWarmStart == false)

        let tokens: [Int32] = [10, 20, 30, 40, 50, 60, 10, 20, 30, 70, 80, 10, 20, 30]
        let tree = SpancastTreePlanner.planTwoLevelTree(prefixTokens: tokens, ngramLength: 3, spanLength: 2, maxBranches: 3)
        #expect(tree.branches.count == 2)
        #expect(tree.branches[0].continuationTokens == [70, 80])
        #expect(tree.branches[1].continuationTokens == [40, 50])
        #expect(tree.totalDraftTokens == 4)
    }
}

extension FrontierDec2026Methods1329CPUTests {
    @Test("SafeRouteMoEGuard overrides threats and fails closed on NaN, collapse, and DBOP cold-expert beacons")
    func safeRouteMoEFailClosed() {
        let cfg = SafeRouteMoEConfig(
            safetyExpertIndices: [0],
            threatScoreThreshold: 0.7,
            minRouterEntropy: 0.1,
            coldExpertSpikeMultiplier: 8.0,
            coldExpertBaselineMaxRate: 0.005
        )
        let nominal = SafeRouteMoEGuard.evaluate(
            routerLogits: [0.2, 1.1, 0.9, 0.3],
            topK: 2,
            spatialThreatScores: [0.1, 0.2, 0.15, 0.05],
            calibrationHitRates: [0.2, 0.3, 0.3, 0.2],
            config: cfg
        )
        if case let .routeNominal(selected, entropy) = nominal {
            #expect(selected == [1, 2])
            #expect(entropy > 0.1)
        } else {
            Issue.record("Expected nominal route for benign logits")
        }

        let threat = SafeRouteMoEGuard.evaluate(
            routerLogits: [0.1, 2.0, 1.5, 0.2],
            topK: 1,
            spatialThreatScores: [0.1, 0.85, 0.2, 0.1],
            config: cfg
        )
        #expect(threat == .overrideToSafetyExperts(safetyExperts: [0], peakThreatScore: 0.85))

        let nanDecision = SafeRouteMoEGuard.evaluate(
            routerLogits: [0.1, .nan, 0.2, 0.3],
            topK: 1,
            spatialThreatScores: [0.1],
            config: cfg
        )
        #expect(nanDecision == .failClosedBlock(reason: .emptyOrNonFiniteLogits))

        let beacon = SafeRouteMoEGuard.evaluate(
            routerLogits: [0.0, 0.0, 0.0, 3.0],
            topK: 1,
            spatialThreatScores: [0.1],
            calibrationHitRates: [0.3, 0.35, 0.35, 0.0],
            config: cfg
        )
        #expect(beacon == .failClosedBlock(reason: .coldExpertBeaconAnomaly(expertIndex: 3)))

        let collapsed = SafeRouteMoEGuard.evaluate(
            routerLogits: [0.0, 50.0, 0.0, 0.0],
            topK: 1,
            spatialThreatScores: [0.1],
            config: cfg
        )
        #expect(collapsed == .failClosedBlock(reason: .routerEntropyCollapse))
    }

    @Test("LotAGuard allows benign in-subspace calls and fails closed on outliers, drift, NaN, and policy violations")
    func lotAGuardFailClosed() {
        let ref = LotAReferenceProfile(
            mean: [0, 0, 0, 0],
            std: [1, 1, 1, 1],
            safeSubspaceBasis: [[1, 0, 0, 0], [0, 1, 0, 0]]
        )
        let cfg = LotAGuardConfig(
            maxZScore: 4.0,
            maxResidualEnergyRatio: 0.35,
            allowedCapabilities: ["fs.read", "git.status"]
        )
        let okObs = LotAToolObservation(toolName: "status", observedCapabilities: ["git.status"])

        let ok = LotAGuard.verify(activation: [1.0, -0.5, 0.1, 0.0], reference: ref, observation: okObs, config: cfg)
        if case let .allowed(peakZ, ratio) = ok {
            #expect(peakZ <= 4.0)
            #expect(ratio <= 0.35)
        } else {
            Issue.record("Expected benign in-subspace observation to be allowed")
        }

        let emptyAllowCfg = LotAGuardConfig(allowedCapabilities: [])
        #expect(LotAGuard.verify(activation: [0, 0, 0, 0], reference: ref, observation: okObs, config: emptyAllowCfg) == .rejected(reason: .emptyAllowlist))

        let badCapObs = LotAToolObservation(toolName: "exec", observedCapabilities: ["fs.read", "net.egress"])
        #expect(LotAGuard.verify(activation: [0, 0, 0, 0], reference: ref, observation: badCapObs, config: cfg) == .rejected(reason: .unauthorizedCapability(["net.egress"])))

        let outlier = LotAGuard.verify(activation: [9.0, 0, 0, 0], reference: ref, observation: okObs, config: cfg)
        #expect(outlier == .rejected(reason: .activationOutlierDetected(peakZScore: 9.0)))

        let drift = LotAGuard.verify(activation: [0.1, 0.1, 2.0, 2.0], reference: ref, observation: okObs, config: cfg)
        if case .rejected(.lowRankSubspaceDrift) = drift {
            #expect(true)
        } else {
            Issue.record("Expected lowRankSubspaceDrift rejection")
        }

        let nanAct = LotAGuard.verify(activation: [0.1, .nan, 0.0, 0.0], reference: ref, observation: okObs, config: cfg)
        #expect(nanAct == .rejected(reason: .nonFiniteOrInvalidActivation))
    }

    @Test("OADsRegularizerCore projects out anchor directions, clamps over-amplified columns, and reduces K-FAC Fisher score")
    func oadsRegularizerCoreInvariants() {
        let w0: [[Double]] = [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0]
        ]
        let w1: [[Double]] = [
            [2.0, 6.0, 1.2],
            [2.0, 6.0, 1.2]
        ]
        let anchors: [[Double]] = [[1.0, 0.0, 0.0]]
        let cfg = OADsConfig(amplificationThreshold: 2.0, retractionFactor: 0.4, anchorProjectionStrength: 1.0)
        let res = OADsRegularizerCore.regularize(pretrained: w0, fineTuned: w1, anchorDirections: anchors, config: cfg)

        #expect(res.clampedDirectionCount == 1)
        #expect(res.fisherAfter < res.fisherBefore)
        #expect(abs(res.regularizedWeights[0][0] - w0[0][0]) < 1e-9)

        let rawDelta = zip(w1, w0).map { zip($0, $1).map(-) }
        let regDelta = zip(res.regularizedWeights, w0).map { zip($0, $1).map(-) }
        let kfacBefore = OADsRegularizerCore.kfacFisherForgettingScore(
            delta: rawDelta,
            inputCovarianceDiag: [2.0, 2.0, 1.0],
            outputGradSecondMomentDiag: [1.5, 1.5]
        )
        let kfacAfter = OADsRegularizerCore.kfacFisherForgettingScore(
            delta: regDelta,
            inputCovarianceDiag: [2.0, 2.0, 1.0],
            outputGradSecondMomentDiag: [1.5, 1.5]
        )
        #expect(kfacAfter < kfacBefore)
    }
}

extension FrontierDec2026Methods1329CPUTests {
    @Test("TensorLeanMemoryPlanner verifies zero-copy views, reuses non-overlapping arena lifetimes, and audits kernel contracts")
    func tensorLeanViewsArenaAndContractAudit() throws {
        let view = try TensorViewDescriptor.contiguous(shape: [4, 8, 16], elementByteSize: 2)
        #expect(view.isContiguous == true)
        #expect(view.elementCount == 512)

        let sliced = try view.sliced(axis: 0, range: 1 ..< 3)
        #expect(sliced.byteOffset == 256)
        #expect(sliced.isContiguous == true)
        let reshaped = try sliced.zeroCopyReshaped(to: [2, 128])
        #expect(reshaped.byteOffset == 256)

        let transposed = try view.transposed(1, 2)
        #expect(transposed.isContiguous == false)
        #expect(throws: TensorLeanError.nonContiguousZeroCopyReshape) {
            try transposed.zeroCopyReshaped(to: [512])
        }

        let specs = [
            try TensorAllocationSpec(id: "a", byteSize: 1024, startStep: 0, endStep: 1),
            try TensorAllocationSpec(id: "b", byteSize: 1024, startStep: 1, endStep: 2),
            try TensorAllocationSpec(id: "c", byteSize: 1024, startStep: 2, endStep: 3)
        ]
        let arena = TensorLeanMemoryPlanner.planArena(allocations: specs, alignment: 256)
        #expect(arena.peakBytes == 2048)
        #expect(arena.naiveTotalBytes == 3072)
        #expect(arena.offsetsByID["a"] != arena.offsetsByID["b"])
        #expect(arena.offsetsByID["a"] == arena.offsetsByID["c"])

        let unsafeContract = TensorKernelContract(
            totalElements: Int64(Int32.max) + 1024,
            uses64BitByteOffsets: false,
            hasBarrierAfterSharedWrite: false,
            guardsAllNegInfSoftmaxRow: false
        )
        let violations = TensorLeanMemoryPlanner.auditKernelContract(unsafeContract)
        #expect(violations.contains(.index32BitOverflowRisk))
        #expect(violations.contains(.missingSharedMemoryBarrier))
        #expect(violations.contains(.unguardedNegInfLogSoftmax))

        let safeContract = TensorKernelContract(
            totalElements: Int64(Int32.max) + 1024,
            uses64BitByteOffsets: true,
            hasBarrierAfterSharedWrite: true,
            guardsAllNegInfSoftmaxRow: true
        )
        #expect(TensorLeanMemoryPlanner.auditKernelContract(safeContract).isEmpty)
    }
}

@Suite("Frontier Dec 2026 #1329 MLX numeric parity and TinyModel verification", .serialized)
struct FrontierDec2026Methods1329MLXTests {
    @Test("DropKSMatmul matches stock MLX.matmul across Strassen depths, outlier row peeling, and odd fallback")
    func dropKSMatmulMLXParity() {
        let keyA = MLXRandom.key(13291)
        let keyB = MLXRandom.key(13292)
        let a = MLXRandom.normal([128, 64], dtype: .float32, key: keyA)
        let b = MLXRandom.normal([64, 128], dtype: .float32, key: keyB)
        let ref = MLX.matmul(a, b)

        let cfg = DropKSConfig(minTileDimension: 32, maxRecursionDepth: 2, peelOutlierRatio: 6.0, maxPeelFraction: 0.25)
        let res = DropKSMatmul.matmulWithPlan(a, b, config: cfg)
        eval(ref, res.output)
        let diff = abs(ref - res.output).max().item(Float.self)
        if case .strassenWinograd(let depth, _, _) = res.plan {
            #expect(depth == 2)
        } else {
            Issue.record("Expected Strassen-Winograd execution on 128x64x128")
        }
        #expect(diff < 5e-4)

        var outlierRows = Array(repeating: Float(1.0), count: 128)
        outlierRows[5] = 80.0
        outlierRows[77] = 120.0
        let scaleVec = MLXArray(outlierRows, [128, 1])
        let aOutlier = a * scaleVec
        let refOutlier = MLX.matmul(aOutlier, b)
        let peeledRes = DropKSMatmul.matmulWithPlan(aOutlier, b, config: cfg)
        eval(refOutlier, peeledRes.output)
        #expect(peeledRes.peeledRowCount == 2)
        let peeledDiff = abs(refOutlier - peeledRes.output).max().item(Float.self)
        #expect(peeledDiff < 2e-2)

        let oddA = MLXRandom.normal([13, 17], dtype: .float32, key: MLXRandom.key(13293))
        let oddB = MLXRandom.normal([17, 19], dtype: .float32, key: MLXRandom.key(13294))
        let oddRef = MLX.matmul(oddA, oddB)
        let oddRes = DropKSMatmul.matmulWithPlan(oddA, oddB, config: cfg)
        eval(oddRef, oddRes.output)
        #expect(oddRes.plan == .fallback(reason: .belowMinTileDimension))
        #expect(abs(oddRef - oddRes.output).max().item(Float.self) == 0.0)
    }

    @Test("DropKSMatmul applyLinear matches stock Linear forward on TinyModel qwen3Small with non-unit scale and bias")
    func dropKSTinyModelParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let linear = try #require(model.namedModules().compactMap { $0.1 as? Linear }.first)
        let inDim = linear.weight.dim(1)
        let outDim = linear.weight.dim(0)
        let x = MLXRandom.normal([1, 64, inDim], dtype: .float32, key: MLXRandom.key(13295))
        let bias = MLXRandom.normal([outDim], dtype: .float32, key: MLXRandom.key(13296))
        let scale: Float = 0.75
        let ref = MLX.matmul(x, linear.weight.asType(.float32).T) * scale + bias
        let cfg = DropKSConfig(minTileDimension: 16, maxRecursionDepth: 2, peelOutlierRatio: 6.0)
        let got = DropKSMatmul.applyLinear(
            input: x,
            weight: linear.weight.asType(.float32),
            bias: bias,
            scale: scale,
            config: cfg
        )
        eval(ref, got)
        let maxDiff = abs(ref - got).max().item(Float.self)
        #expect(maxDiff < 1e-3)
    }

    @Test("PyramidSparseAttentionMLX matches stock SDPA exactly at sparsity 0 and compresses KV at sparsity 0.5")
    func pyramidSparseAttentionMLXParity() {
        let q = MLXRandom.normal([1, 4, 8, 16], dtype: .float32, key: MLXRandom.key(13297))
        let k = MLXRandom.normal([1, 2, 64, 16], dtype: .float32, key: MLXRandom.key(13298))
        let v = MLXRandom.normal([1, 2, 64, 16], dtype: .float32, key: MLXRandom.key(13299))
        let scale: Float = 1.0 / sqrt(16.0)

        let stockDense = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .causal)
        let psaDense = PyramidSparseAttentionMLX.forward(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            causal: true,
            config: PyramidSparseAttentionConfig(sparsityRatio: 0.0, blockSize: 8, recentDenseTokens: 16)
        )
        eval(stockDense, psaDense.output)
        #expect(psaDense.plan.isDenseExact == true)
        #expect(abs(stockDense - psaDense.output).max().item(Float.self) < 1e-5)

        let psaSparse = PyramidSparseAttentionMLX.forward(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            causal: true,
            config: PyramidSparseAttentionConfig(sparsityRatio: 0.5, blockSize: 8, recentDenseTokens: 16, pyramidPoolFactor: 2)
        )
        eval(psaSparse.output)
        #expect(psaSparse.plan.isDenseExact == false)
        #expect(psaSparse.plan.activeKVTokenBudget < 64)
        #expect(psaSparse.output.shape == q.shape)
        #expect(isFinite(psaSparse.output).all().item(Bool.self) == true)
    }

    @Test("MiniMeshSSRBuffer restores detached MLX snapshots bitwise identically on rollback")
    func miniMeshSSRMLXRollback() throws {
        var buffer = MiniMeshSSRBuffer(initialGenerationID: 1)
        let s0 = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(13301))
        let s1 = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(13302))
        let s2 = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(13303))
        eval(s0, s1, s2)
        _ = buffer.record(state: s0, tokenID: 10)
        _ = buffer.record(state: s1, tokenID: 20)
        _ = buffer.record(state: s2, tokenID: 30)

        let restored = try #require(try buffer.rollback(keepingAcceptedCount: 2))
        eval(restored)
        #expect(abs(restored - s1).max().item(Float.self) == 0.0)
        #expect(buffer.journal.rollbackCount == 1)
    }

    @Test("SealKVMLX seals and unseals KV tensors and rejects single-byte tampering")
    func sealKVMLXRoundTripAndTamper() throws {
        let key = Data("fedcba9876543210fedcba9876543210".utf8)
        let kv = MLXRandom.normal([16, 16], dtype: .float32, key: MLXRandom.key(13304)) + MLXArray(Float(25.0))
        let header = SealKVBlockHeader(layerIndex: 0, blockIndex: 1, tokenCount: 16, channelDim: 16, epoch: 1, mode: .losslessFP32)
        let block = try SealKVMLX.seal(tensor: kv, header: header, keyBytes: key)
        let unsealed = try SealKVMLX.unseal(block, keyBytes: key, dtype: .float32)
        eval(kv, unsealed)
        #expect(abs(kv - unsealed).max().item(Float.self) < 1e-5)

        var bad = block.payload
        bad[0] ^= 0x80
        let tampered = SealKVBlock(
            header: block.header,
            channelOffsets: block.channelOffsets,
            channelScales: block.channelScales,
            payload: bad,
            contentDigestSHA256: block.contentDigestSHA256,
            hmacTagSHA256: block.hmacTagSHA256
        )
        #expect(throws: SealKVError.tamperDetected) {
            try SealKVMLX.unseal(tampered, keyBytes: key)
        }
    }

    @Test("SpancastNullKeyAttentionMLX diverts unmatched attention away from position zero")
    func spancastNullKeySinkSuppression() {
        let q = MLXArray([Float(1), 0, 0, 0], [1, 1, 1, 4])
        let k = MLXArray([Float(-1), 0, 0, 0, -1, 0, 0, 0], [1, 1, 2, 4])
        let v = MLXArray([Float(10), 10, 10, 10, 5, 5, 5, 5], [1, 1, 2, 4])
        let nullKey = MLXArray([Float(6), 0, 0, 0], [1, 1, 1, 4])
        let res = SpancastNullKeyAttentionMLX.forward(queries: q, keys: k, values: v, nullKey: nullKey, scale: 1.0)
        eval(res.output, res.positionZeroWeight, res.nullKeyWeight)
        #expect(res.nullKeyWeight.item(Float.self) > 0.99)
        #expect(res.positionZeroWeight.item(Float.self) < 0.01)
    }

    @Test("CHALICEQuantizerMLX and OADsRegularizerMLX preserve bias, scale, and anchor orthogonality")
    func chaliceAndOADsMLX() {
        let weight = MLXRandom.normal([8, 16], dtype: .float32, key: MLXRandom.key(13305))
        let bias = MLXRandom.normal([8], dtype: .float32, key: MLXRandom.key(13306))
        let qRes = CHALICEQuantizerMLX.quantizeWeight(
            weight,
            bias: bias,
            scale: 1.5,
            config: CHALICEBlockConfig(format: .nvfp4E4M3, groupSize: 16)
        )
        eval(qRes.reconstructedWeight)
        #expect(qRes.blockCount == 8)
        #expect(qRes.bias != nil)
        #expect(qRes.meanMSE < 0.1)

        let signs: [Float] = [1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1, -1, -1, 1, -1, 1]
        let rotated = CHALICEQuantizerMLX.applyGreedyHadamard(weight, signs: signs)
        let restored = CHALICEQuantizerMLX.applyGreedyHadamard(
            rotated,
            signs: Array(repeating: Float(1.0), count: 16)
        ) * MLXArray(signs, [1, 16])
        eval(weight, restored)
        #expect(abs(weight - restored).max().item(Float.self) < 1e-4)

        let w0 = MLXArray.ones([4, 8], dtype: .float32)
        let w1 = w0 + MLXRandom.normal([4, 8], dtype: .float32, key: MLXRandom.key(13307))
        let anchor = MLXArray([Float(1), 0, 0, 0, 0, 0, 0, 0], [1, 8])
        let oadRes = OADsRegularizerMLX.regularize(
            pretrained: w0,
            fineTuned: w1,
            anchorDirections: anchor,
            config: OADsConfig(amplificationThreshold: 0.5, retractionFactor: 0.5, anchorProjectionStrength: 1.0)
        )
        let delta = oadRes.regularizedWeights - w0
        let proj = MLX.matmul(delta, anchor.T)
        eval(proj)
        #expect(abs(proj).max().item(Float.self) < 1e-4)
        #expect(oadRes.fisherAfter < oadRes.fisherBefore)
    }
}
