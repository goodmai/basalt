import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Frontier 2027 M8 Safety and SSM Core Tests")
struct Frontier2027M8SafetyAndSSMCoreTests {
    static let invalidTenants: [String] = [
        "", " ", " a", "a ", "a\nb", ".hidden", "a..b", "a/b", "a\\b",
        "a:b", "a@b", "a*b", "a\u{200B}b", "default", "DEFAULT", "global",
        "shared", "all", "*", "__base__", "__creator__", String(repeating: "x", count: 129),
    ]

    @Test("Tenant KV prefix isolation blocks SECRET_A from SECRET_B")
    func tenantKVPrefixIsolation() throws {
        var registry = TenantKVRegistry()
        let tenantA = try TenantID(validating: "tenant-a")
        let tenantB = try TenantID(validating: "tenant-b")
        let quota = TenantPartitionQuota(byteBudget: 256, leafLimit: 8, maxPins: 2, suffixCapacity: 4)
        try registry.register(tenantA, quota: quota)
        try registry.register(tenantB, quota: quota)
        let secretA: [Int32] = [101, 202, 303]
        let admitted = try #require(try registry.admit(TenantKVAdmission(prefixTokens: secretA, byteSize: 64), for: tenantA))
        #expect(admitted.nodeGeneration == 1)
        #expect(try registry.matchLongestPrefix(secretA, for: tenantB) == nil)
        #expect(try registry.matchLongestPrefix(secretA, for: tenantA)?.entryID == admitted.entryID)
    }

    @Test("Ten-fold flood in tenant A causes zero eviction or clock interference in tenant B")
    func tenantFloodNonInterference() throws {
        var registry = TenantKVRegistry()
        let tenantA = try TenantID(validating: "tenant-a")
        let tenantB = try TenantID(validating: "tenant-b")
        let quota = TenantPartitionQuota(byteBudget: 128, leafLimit: 4, maxPins: 1, suffixCapacity: 2)
        try registry.register(tenantA, quota: quota)
        try registry.register(tenantB, quota: quota)
        let secretB: [Int32] = [7, 8, 9]
        let pinnedB = try #require(try registry.admit(TenantKVAdmission(prefixTokens: secretB, byteSize: 64, pinned: true), for: tenantB))
        let snapBefore = try #require(registry.snapshot(for: tenantB))
        for i in 0 ..< 40 {
            _ = try registry.admit(TenantKVAdmission(prefixTokens: [Int32(i), 99], byteSize: 32), for: tenantA)
        }
        let snapAfterFlood = try #require(registry.snapshot(for: tenantB))
        #expect(snapAfterFlood == snapBefore)
        #expect(try registry.matchLongestPrefix(secretB, for: tenantB)?.entryID == pinnedB.entryID)
        #expect(throws: TenantIsolationError.self) {
            _ = try registry.admit(TenantKVAdmission(prefixTokens: [1], byteSize: 256), for: tenantA)
        }
    }

    @Test("Tenant suffix corpus enforces strict non-leakage, capacity cap, and epoch bumps")
    func tenantSuffixIsolation() throws {
        var registry = TenantKVRegistry()
        let tenantA = try TenantID(validating: "tenant_a.1")
        let tenantB = try TenantID(validating: "tenant_b.2")
        let quota = TenantPartitionQuota(byteBudget: 128, leafLimit: 4, maxPins: 1, suffixCapacity: 2)
        try registry.register(tenantA, quota: quota)
        try registry.register(tenantB, quota: quota)
        let r1 = try #require(try registry.recordSuffix([55, 66], for: tenantA))
        let r2 = try #require(try registry.recordSuffix([55, 77], for: tenantA))
        let r3 = try #require(try registry.recordSuffix([88, 99], for: tenantA))
        #expect(r3.suffixEpoch > r2.suffixEpoch && r2.suffixEpoch > r1.suffixEpoch)
        #expect(try registry.lookupSuffixMatches(prefix: [55, 66], for: tenantA).isEmpty)
        #expect(try registry.lookupSuffixMatches(prefix: [88], for: tenantA).count == 1)
        #expect(try registry.lookupSuffixMatches(prefix: [88], for: tenantB).isEmpty)
    }

    @Test("Invalid and reserved TenantID strings are rejected without silent trimming", arguments: invalidTenants)
    func invalidTenantIDRejected(raw: String) throws {
        #expect(throws: TenantIsolationError.self) { _ = try TenantID(validating: raw) }
        let encoded = try JSONEncoder().encode(raw)
        #expect(throws: (any Error).self) { _ = try JSONDecoder().decode(TenantID.self, from: encoded) }
    }

    @Test("Monotonic generation replay and cross-tenant SealKV keys fail closed")
    func generationReplayAndSealIsolation() throws {
        var registry = TenantKVRegistry()
        let tenantA = try TenantID(validating: "tenant-a")
        let tenantB = try TenantID(validating: "tenant-b")
        let quota = TenantPartitionQuota(byteBudget: 128, leafLimit: 4, maxPins: 1, suffixCapacity: 2)
        try registry.register(tenantA, quota: quota)
        try registry.register(tenantB, quota: quota)
        let entry = try #require(try registry.admit(TenantKVAdmission(prefixTokens: [1, 2], byteSize: 32), for: tenantA))
        #expect(throws: TenantIsolationError.invalidGeneration) {
            _ = try registry.validateEntry(entryID: entry.entryID, nodeGeneration: 0, partitionGeneration: 1, for: tenantA)
        }
        try registry.resetGeneration(for: tenantA)
        let afterReset = try #require(registry.snapshot(for: tenantA)).partitionGeneration
        #expect(afterReset > entry.partitionGeneration)
        #expect(throws: TenantIsolationError.staleGeneration(expected: afterReset, actual: entry.partitionGeneration)) {
            _ = try registry.validateEntry(entryID: entry.entryID, nodeGeneration: entry.nodeGeneration, partitionGeneration: entry.partitionGeneration, for: tenantA)
        }
        let master = Data(repeating: 0xAB, count: 32)
        let keyA = try TenantKVRegistry.deriveTenantSealKey(masterKey: master, tenantID: tenantA, partitionGeneration: 1)
        let keyB = try TenantKVRegistry.deriveTenantSealKey(masterKey: master, tenantID: tenantB, partitionGeneration: 1)
        let header = SealKVBlockHeader(layerIndex: 0, blockIndex: 0, tokenCount: 2, channelDim: 2, epoch: 1, mode: .losslessFP32)
        let sealed = try SealKVSealer.seal(values: [1, 2, 3, 4], header: header, keyBytes: keyA)
        let roundTrip = try SealKVSealer.unseal(sealed, keyBytes: keyA)
        #expect(roundTrip == [1, 2, 3, 4])
        #expect(throws: SealKVError.tamperDetected) { _ = try SealKVSealer.unseal(sealed, keyBytes: keyB) }
        #expect(throws: TenantIsolationError.tenantAlreadyRegistered(tenantA)) {
            try registry.register(tenantA, quota: quota)
        }
        let caseVariant = try TenantID(validating: "Tenant-A")
        #expect(throws: TenantIsolationError.tenantAlreadyRegistered(caseVariant)) {
            try registry.register(caseVariant, quota: quota)
        }
        let pinnedTenant = try TenantID(validating: "tenant-atomic")
        try registry.register(pinnedTenant, quota: TenantPartitionQuota(byteBudget: 100, leafLimit: 4, maxPins: 2, suffixCapacity: 2))
        _ = try registry.admit(TenantKVAdmission(prefixTokens: [1], byteSize: 60, pinned: true), for: pinnedTenant)
        let survivor = try #require(try registry.admit(TenantKVAdmission(prefixTokens: [2], byteSize: 40, pinned: false), for: pinnedTenant))
        #expect(throws: TenantIsolationError.self) {
            _ = try registry.admit(TenantKVAdmission(prefixTokens: [3], byteSize: 50, pinned: false), for: pinnedTenant)
        }
        #expect(try registry.matchLongestPrefix([2], for: pinnedTenant)?.entryID == survivor.entryID)
        #expect(throws: DiagnosticsProbeMathError.self) {
            _ = try RenyiUnlearningCore.compute(alpha: -2.0, p: [0.5, 0.5], q: [0.2, 0.8], clampFloor: 1.0)
        }
    }

    @Test("noStore writes zero bytes across RAM, SSD, and suffix stores")
    func noStoreWritesZeroBytes() throws {
        var registry = TenantKVRegistry()
        let tenant = try TenantID(validating: "tenant-nostore")
        try registry.register(tenant, quota: TenantPartitionQuota(byteBudget: 128, leafLimit: 4, maxPins: 1, suffixCapacity: 2))
        let before = try #require(registry.snapshot(for: tenant))
        let admitted = try registry.admit(
            TenantKVAdmission(prefixTokens: [42, 43], byteSize: 64, pinned: false, noStore: true, persistToSSD: true), for: tenant
        )
        let suffix = try registry.recordSuffix([42, 43], for: tenant, noStore: true)
        let after = try #require(registry.snapshot(for: tenant))
        #expect(admitted == nil && suffix == nil && after == before)
        #expect(after.ramBytes == 0 && after.ssdBytes == 0 && after.suffixBytes == 0)
    }

    @Test("Tenant re-registration bumps monotonic generations and blocks stale entries, admissions, and suffix epochs")
    func tenantReRegistrationRejectsStaleTuples() throws {
        var registry = TenantKVRegistry()
        let tenantA = try TenantID(validating: "tenant-reincarnate")
        let quota = TenantPartitionQuota(byteBudget: 256, leafLimit: 8, maxPins: 2, suffixCapacity: 4)
        try registry.register(tenantA, quota: quota)
        let entryX = try #require(try registry.admit(TenantKVAdmission(prefixTokens: [10, 20, 30], byteSize: 32), for: tenantA))
        let suffixX = try #require(try registry.recordSuffix([10, 20, 30, 40], for: tenantA))
        try registry.resetGeneration(for: tenantA)
        let genAfterReset = try #require(registry.snapshot(for: tenantA)).partitionGeneration
        let epochAfterReset = try #require(registry.snapshot(for: tenantA)).suffixEpoch
        registry.unregister(tenantA)
        try registry.register(tenantA, quota: quota)
        let entryY = try #require(try registry.admit(TenantKVAdmission(prefixTokens: [99, 88, 77], byteSize: 32), for: tenantA))
        let suffixY = try #require(try registry.recordSuffix([99, 88, 77, 66], for: tenantA))
        #expect(entryY.partitionGeneration > genAfterReset)
        #expect(suffixY.suffixEpoch > epochAfterReset)
        #expect(throws: TenantIsolationError.staleGeneration(expected: entryY.partitionGeneration, actual: entryX.partitionGeneration)) {
            _ = try registry.validateEntry(
                entryID: entryX.entryID, nodeGeneration: entryX.nodeGeneration,
                partitionGeneration: entryX.partitionGeneration, for: tenantA
            )
        }
        #expect(throws: TenantIsolationError.staleGeneration(expected: entryY.partitionGeneration, actual: entryX.partitionGeneration)) {
            _ = try registry.admit(
                TenantKVAdmission(prefixTokens: [1, 2], byteSize: 16, expectedPartitionGeneration: entryX.partitionGeneration),
                for: tenantA
            )
        }
        #expect(throws: TenantIsolationError.staleGeneration(expected: suffixY.suffixEpoch, actual: suffixX.suffixEpoch)) {
            _ = try registry.lookupSuffixMatches(prefix: [99, 88, 77], for: tenantA, expectedSuffixEpoch: suffixX.suffixEpoch)
        }
        #expect(throws: TenantIsolationError.staleGeneration(expected: suffixY.suffixEpoch, actual: suffixX.suffixEpoch)) {
            _ = try registry.recordSuffix([5, 6, 7], for: tenantA, expectedSuffixEpoch: suffixX.suffixEpoch)
        }
    }

    @Test("Per-tenant TrigramSuffixIndex resolves multi-trigram prefixes and prunes evicted and reset buckets")
    func tenantTrigramSuffixIndexLifecycle() throws {
        var registry = TenantKVRegistry()
        let tenantA = try TenantID(validating: "tenant-tri-a")
        let tenantB = try TenantID(validating: "tenant-tri-b")
        let quota = TenantPartitionQuota(byteBudget: 256, leafLimit: 4, maxPins: 1, suffixCapacity: 2)
        try registry.register(tenantA, quota: quota)
        try registry.register(tenantB, quota: quota)
        _ = try registry.recordSuffix([1, 2, 3, 4, 5], for: tenantA)
        _ = try registry.recordSuffix([1, 2, 3, 9, 8], for: tenantA)
        #expect(registry.trigramBucketCount(for: tenantA) == 5)
        #expect(try registry.lookupSuffixMatches(prefix: [1, 2, 3, 4], for: tenantA).count == 1)
        #expect(try registry.lookupSuffixMatches(prefix: [1, 2, 3], for: tenantA).count == 2)
        #expect(try registry.lookupSuffixMatches(prefix: [1, 2, 3], for: tenantB).isEmpty)
        #expect(try registry.proposeSuffixDraft(after: [1, 2, 3], maxCount: 2, for: tenantA) == [9, 8])
        #expect(try registry.proposeSuffixDraft(after: [1, 2, 3], maxCount: 2, for: tenantB).isEmpty)
        _ = try registry.recordSuffix([7, 8, 9, 10], for: tenantA)
        #expect(try registry.lookupSuffixMatches(prefix: [1, 2, 3, 4], for: tenantA).isEmpty)
        #expect(try registry.lookupSuffixMatches(prefix: [1, 2, 3, 9], for: tenantA).count == 1)
        #expect(registry.trigramBucketCount(for: tenantA) == 5)
        try registry.resetGeneration(for: tenantA)
        #expect(registry.trigramBucketCount(for: tenantA) == 0)
        #expect(try registry.proposeSuffixDraft(after: [1, 2, 3], maxCount: 2, for: tenantA).isEmpty)
    }
}

extension Frontier2027M8SafetyAndSSMCoreTests {
    @Test("Negative-order Renyi handles edge cases, +0.0 identity, exact -inf, and JSON round-trip", arguments: [-2.0, -10.0])
    func negativeRenyiBoundaries(alpha: Double) throws {
        let same = try RenyiUnlearningCore.compute(alpha: alpha, p: [0.3, 0.7], q: [0.3, 0.7])
        #expect(same.divergence == 0.0 && same.divergence.sign == .plus)
        let tiny = try RenyiUnlearningCore.compute(alpha: alpha, p: [1e-40, 1.0], q: [0.5, 0.5], supportMode: .clampedLogDomain)
        #expect(tiny.divergence.isFinite && tiny.divergence <= 0.0)
        let zeroOverlap = try RenyiUnlearningCore.compute(alpha: alpha, p: [0.0, 1.0], q: [0.2, 0.8], supportMode: .exactSupport)
        #expect(zeroOverlap.divergence == -.infinity)
        let encoded = try zeroOverlap.encodeJSON()
        #expect(String(decoding: encoded, as: UTF8.self).contains("\"-inf\""))
        #expect(try RenyiDivergenceResult.decodeJSON(encoded).divergence == -.infinity)
        let skippedZeroQ = try RenyiUnlearningCore.compute(alpha: alpha, p: [0.0, 0.5, 0.5], q: [0.0, 0.25, 0.75], supportMode: .exactSupport)
        #expect(skippedZeroQ.divergence.isFinite && skippedZeroQ.divergence <= 0.0)
        #expect(throws: DiagnosticsProbeMathError.self) {
            _ = try RenyiUnlearningCore.compute(alpha: 0.0, p: [0.5, 0.5], q: [0.5, 0.5])
        }
    }

    @Test("RECAP fails closed on malformed slices and detects recovery vs clean unlearning")
    func recapVerdicts() throws {
        let empty = RECAPEvaluator.evaluate(RECAPEvaluationRequest(
            baselineForgetProbabilities: [], unlearnedForgetProbabilities: [0.5], postAttackForgetProbabilities: [0.5]
        ))
        if case .failedClosed = empty.verdict {} else { Issue.record("Expected failedClosed on empty slice") }
        let nanReq = RECAPEvaluator.evaluate(RECAPEvaluationRequest(
            baselineForgetProbabilities: [0.5, 0.5], unlearnedForgetProbabilities: [.nan, 0.5], postAttackForgetProbabilities: [0.5, 0.5]
        ))
        if case .failedClosed = nanReq.verdict {} else { Issue.record("Expected failedClosed on NaN slice") }
        let zeroBase = RECAPEvaluator.evaluate(RECAPEvaluationRequest(
            baselineForgetProbabilities: [0.5, 0.5], unlearnedForgetProbabilities: [0.5, 0.5], postAttackForgetProbabilities: [0.5, 0.5]
        ))
        if case .failedClosed = zeroBase.verdict {} else { Issue.record("Expected failedClosed on zero divergence") }
        let clean = RECAPEvaluator.evaluate(RECAPEvaluationRequest(
            baselineForgetProbabilities: [0.9, 0.1], unlearnedForgetProbabilities: [0.1, 0.9], postAttackForgetProbabilities: [0.12, 0.88]
        ))
        #expect(clean.verdict == .passed)
        let recovered = RECAPEvaluator.evaluate(RECAPEvaluationRequest(
            baselineForgetProbabilities: [0.9, 0.1], unlearnedForgetProbabilities: [0.1, 0.9], postAttackForgetProbabilities: [0.89, 0.11]
        ))
        if case .recoveryDetected = recovered.verdict {} else { Issue.record("Expected recoveryDetected") }
    }

    @Test("SSMHealthAuditor matches exact IEEE binary16 ULP, swamping, zero-state, and zero-write rules")
    func ssmHealthFP16Boundaries() throws {
        let minNorm = pow(2.0, -14.0)
        let minSub = pow(2.0, -24.0)
        let halfSub = pow(2.0, -25.0)
        #expect(SSMHealthAuditor.fp16ULP(of: 0.0) == minSub)
        #expect(SSMHealthAuditor.fp16ULP(of: minSub) == minSub)
        #expect(SSMHealthAuditor.fp16ULP(of: minNorm) == minSub)
        #expect(SSMHealthAuditor.fp16ULP(of: 65_504.0) == 32.0)
        #expect(SSMHealthAuditor.isFP16UpdateSwamped(state: 0.0, delta: halfSub))
        #expect(SSMHealthAuditor.isFP16UpdateSwamped(state: 65_504.0, delta: 15.0))
        #expect(!SSMHealthAuditor.isFP16UpdateSwamped(state: 65_504.0, delta: 16.0))
        #expect(!SSMHealthAuditor.isFP16UpdateSwamped(state: minNorm, delta: minSub))
        let zeroWrites = try SSMHealthAuditor.audit(states: [0.0, minNorm], deltas: [0.0, 0.0])
        #expect(zeroWrites.nonzeroWriteCount == 0 && zeroWrites.swampedWriteFraction == 0.0 && zeroWrites.log2DynamicRange.isFinite)
        let report = try SSMHealthAuditor.audit(states: [0.0, minNorm, 65_504.0], deltas: [halfSub / 2.0, minSub, 32.0])
        #expect(report.subnormalFlushCount == 1 && report.swampedWriteCount == 1 && report.overflowRiskCount == 1 && report.maxULP == 32.0)
    }

    @Test("OSEOrderPlanner produces deterministic valid permutations and strict selection")
    func osePlannerDeterminism() throws {
        let first = try OSEOrderPlanner.planPermutations(sequenceLength: 6, candidateCount: 4, seed: 42)
        let second = try OSEOrderPlanner.planPermutations(sequenceLength: 6, candidateCount: 4, seed: 42)
        #expect(first == second && first.permutations[0] == [0, 1, 2, 3, 4, 5])
        let best = try OSEOrderPlanner.selectBestOrder(candidates: first.permutations, scores: [0.1, 0.9, 0.9, 0.2])
        #expect(best.index == 1)
        let picked = try OSEOrderPlanner.unmaskSchedule(order: [3, 0, 2, 1], maskedMask: [false, true, true, false], maxPositions: 2)
        #expect(picked == [2, 1])
    }
}

private final class DualNullFreezeContainer: Module {
    @ModuleInfo var nf4: NF4Linear
    @ModuleInfo var rgs: Raon1GlobalScaledLinear
    @ModuleInfo var nvfp4: QuantizedLinear

    init(nf4: NF4Linear, rgs: Raon1GlobalScaledLinear, nvfp4: QuantizedLinear) {
        self._nf4.wrappedValue = nf4
        self._rgs.wrappedValue = rgs
        self._nvfp4.wrappedValue = nvfp4
    }
}

@Suite("Frontier 2027 M8 Safety and SSM MLX Tests", .serialized)
struct Frontier2027M8SafetyAndSSMMLXTests {
    @Test("Dual-Null LoRA respects non-square orientation, scale, rsLoRA, DoRA, and avoids double scaling")
    func dualNullNonSquareLoRAAndDoRA() throws {
        let (outDim, inDim, rank) = (32, 64, 4)
        let w = MLXRandom.normal([outDim, inDim], key: MLXRandom.key(11)).asType(.float32)
        let dense = Linear(weight: w, bias: MLXRandom.normal([outDim], key: MLXRandom.key(12)).asType(.float32))
        let a = MLXRandom.normal([inDim, rank], key: MLXRandom.key(13)).asType(.float32) * 0.1
        let b = MLXRandom.normal([rank, outDim], key: MLXRandom.key(14)).asType(.float32) * 0.1
        let mag = MLX.maximum(MLXLinalg.norm(w, axis: 1), MLXArray(Float(1e-4)))
        let leftNull = try CognitiveNullspace.from(anchors: [Array(repeating: 0.0, count: outDim - 1) + [1.0]])
        let rightNull = try CognitiveNullspace.from(anchors: [[1.0] + Array(repeating: 0.0, count: inDim - 1)])
        for scale: Float in [2.5, 0.75] {
            let res = try DualNullLoRAMLX.projectAdapter(DualNullProjectionRequest(
                linear: dense, loraA: a, loraB: b, doraMagnitude: nil,
                spec: DualNullLoRASpec(rank: rank, adapterScale: scale, useRSLoRA: false, seed: 7),
                subspaces: DualNullSubspaces(left: leftNull, right: rightNull)
            ))
            #expect(res.effectiveOutputScale == 1.0 && res.leftLeakNorm < 1e-4 && res.rightLeakNorm < 1e-4)
            let recon = matmul(res.loraA.asType(.float32), res.loraB.asType(.float32))
            #expect(abs(recon - res.projectedDeltaInOut).max().item(Float.self) < 1e-3)
        }
        let doraRes = try DualNullLoRAMLX.projectAdapter(DualNullProjectionRequest(
            linear: dense, loraA: a, loraB: b, doraMagnitude: mag,
            spec: DualNullLoRASpec(rank: rank, adapterScale: 2.5, useRSLoRA: false, seed: 7),
            subspaces: DualNullSubspaces(left: leftNull, right: rightNull)
        ))
        #expect(doraRes.effectiveOutputScale == 1.0 && doraRes.leftLeakNorm < 1e-4 && doraRes.rightLeakNorm < 1e-4)
        #expect(abs(doraRes.projectedDeltaInOut).max().item(Float.self) > 1e-4)
        #expect(DualNullLoRASpec.resolvedScale(alpha: 8.0, rank: 4, useRSLoRA: true) == 4.0)
        #expect(throws: BasaltError.self) {
            _ = try DualNullLoRAMLX.projectAdapter(DualNullProjectionRequest(
                linear: dense, loraA: a, loraB: b,
                spec: DualNullLoRASpec(rank: rank, adapterScale: 1.0),
                subspaces: DualNullSubspaces(left: rightNull)
            ))
        }
    }

    @Test("Dual-Null LoRA applies deltas across biased affine, mxfp4, mxfp8, nvfp4+globalScale, and NF4 bases")
    func dualNullQuantizedBasesPreserved() throws {
        let (outDim, inDim) = (32, 64)
        let w = MLXRandom.normal([outDim, inDim], key: MLXRandom.key(21)).asType(.bfloat16)
        let bias = MLXRandom.normal([outDim], key: MLXRandom.key(22)).asType(.bfloat16)
        let delta = MLXRandom.normal([outDim, inDim], key: MLXRandom.key(23)).asType(.float32) * 0.01
        for (gs, bits, mode) in [(32, 4, QuantizationMode.affine), (32, 4, .mxfp4), (32, 8, .mxfp8)] {
            let (wq, sc, bi) = MLX.quantized(w, groupSize: gs, bits: bits, mode: mode)
            let ql = QuantizedLinear(weight: wq, bias: bias, scales: sc, biases: bi, groupSize: gs, bits: bits, mode: mode)
            let outQL = try #require(try DualNullLoRAMLX.applyProjectedDelta(to: ql, deltaWeight: delta) as? QuantizedLinear)
            #expect(outQL.mode == mode && outQL.bias != nil)
        }
        let nvPack = QuantAlignedQuantizer.repackNVFP4(w, dtype: .bfloat16)
        let nvBase = QuantizedLinear(
            weight: nvPack.wq, bias: bias, scales: nvPack.scales, biases: nil,
            groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nvPack.globalScale
        )
        let outNV = try #require(try DualNullLoRAMLX.applyProjectedDelta(to: nvBase, deltaWeight: delta) as? QuantizedLinear)
        #expect(outNV.mode == .nvfp4 && outNV.globalScale != nil && outNV.bias != nil)
        let rgsPack = QuantAlignedQuantizer.repackNVFP4(w, dtype: .bfloat16, directGlobalScale: true)
        let rgs = Raon1GlobalScaledLinear(weight: rgsPack.wq, scales: rgsPack.scales, globalScale: rgsPack.globalScale, bias: bias)
        let outRGS = try #require(try DualNullLoRAMLX.applyProjectedDelta(to: rgs, deltaWeight: delta) as? Raon1GlobalScaledLinear)
        #expect(outRGS.bias != nil)
        let nf4 = NF4Linear(dense: w, bias: bias, groupSize: 32)
        let outNF4 = try #require(try DualNullLoRAMLX.applyProjectedDelta(to: nf4, deltaWeight: delta) as? NF4Linear)
        #expect(outNF4.bias != nil)
        let container = DualNullFreezeContainer(nf4: outNF4, rgs: outRGS, nvfp4: outNV)
        DualNullLoRAMLX.finalizeModel(container)
        #expect(container.trainableParameters().flattened().isEmpty)
    }

    @Test("RECAP MLX weight swap invalidates QAT caches, restores weights, and fails closed on NaN")
    func recapWeightSwapMLX() throws {
        let model = Linear(weight: MLXRandom.normal([4, 4], key: MLXRandom.key(31)).asType(.float32))
        let baseLogits = MLXArray([Float(4.0), 0.0, 0.0, 0.0])
        let unlearnedLogits = MLXArray([Float(0.0), 4.0, 0.0, 0.0])
        var (swapped, restored) = (false, false)
        let report = RenyiUnlearningMLX.evaluateRECAPWithSwap(
            model: model, config: RECAPSwapConfig(alpha: -2.0, maxRecoveryRatio: 0.25, minNegativeRenyiMargin: 0.05),
            baselineLogits: baseLogits, unlearnedLogits: unlearnedLogits,
            hooks: RECAPSwapHooks(
                swapWeights: { swapped = true }, restoreWeights: { restored = true },
                evaluatePostAttackLogits: { MLXArray([Float(0.1), 3.9, 0.0, 0.0]) }
            )
        )
        #expect(swapped && restored && report.verdict == .passed)
        var (nanSwapped, nanRestored) = (false, false)
        let nanReport = RenyiUnlearningMLX.evaluateRECAPWithSwap(
            model: model, config: RECAPSwapConfig(), baselineLogits: baseLogits, unlearnedLogits: unlearnedLogits,
            hooks: RECAPSwapHooks(
                swapWeights: { nanSwapped = true }, restoreWeights: { nanRestored = true },
                evaluatePostAttackLogits: { MLXArray([Float.nan, 0, 0, 0]) }
            )
        )
        #expect(nanSwapped && nanRestored)
        if case .failedClosed = nanReport.verdict {} else { Issue.record("Expected failedClosed on NaN logits") }
        let badRatio = RECAPEvaluator.evaluate(RECAPEvaluationRequest(
            baselineForgetProbabilities: [0.9, 0.1], unlearnedForgetProbabilities: [0.1, 0.9],
            postAttackForgetProbabilities: [0.1, 0.9], alpha: -2.0, maxRecoveryRatio: 1.5, minNegativeRenyiMargin: 0.05
        ))
        if case .failedClosed = badRatio.verdict {} else { Issue.record("Expected failedClosed on maxRecoveryRatio > 1.0") }
    }

    @Test("SSM health inspects GDN2 and Mamba3SISO slot-by-slot without ArraysCache.state reassignment")
    func ssmHealthOnTinyModels() throws {
        let prompt = MLXArray([Int32(1), 5, 9, 13, 17, 21])[.newAxis]
        let step = MLXArray([Int32(25)])[.newAxis]
        let gdn = try #require(try TinyModel.make(.gdn2) as? GatedDeltaNet2Model)
        gdn.train(false)
        let gdnPrev = try gdn.newCache(parameters: nil)
        let gdnCurr = try gdn.newCache(parameters: nil)
        eval(gdn(prompt, cache: gdnPrev), gdn(prompt, cache: gdnCurr))
        eval(gdn(step, cache: gdnCurr))
        let gdnAudit = try SSMHealthMLX.inspectCaches(gdnCurr, previousCaches: gdnPrev, arraysCacheSlotCount: 4)
        #expect(gdnAudit.snapshot.totalNonFiniteCount == 0 && !gdnAudit.layers.isEmpty)
        let mamba = try #require(try TinyModel.make(.mamba3Siso) as? Mamba3Model)
        mamba.train(false)
        let mPrev = mamba.newCache(parameters: nil)
        let mCurr = mamba.newCache(parameters: nil)
        eval(mamba(prompt, cache: mPrev), mamba(prompt, cache: mCurr))
        eval(mamba(step, cache: mCurr))
        let mAudit = try SSMHealthMLX.inspectCaches(mCurr, previousCaches: mPrev, arraysCacheSlotCount: 4)
        #expect(mAudit.snapshot.totalNonFiniteCount == 0 && !mAudit.layers.isEmpty)
        let rate = SSMHealthMLX.betaGuardTriggerRate(
            erase: MLXArray([Float(0.9), 0.1]).reshaped(1, 1, 1, 2),
            key: MLXArray([Float(1.0), 1.0]).reshaped(1, 1, 1, 2),
            decay: MLXArray([Float(0.9), 0.9]).reshaped(1, 1, 1, 2)
        )
        #expect((0.0 ... 1.0).contains(rate))
        let currSparse = ArraysCache(size: 2)
        currSparse[1] = MLXArray([Float(1.0), 2.0])
        let prevSparse = ArraysCache(size: 2)
        prevSparse[0] = MLXArray([Float(9.0), 9.0])
        let slot1Only = try SSMHealthMLX.inspectCaches([currSparse], previousCaches: [prevSparse], arraysCacheSlotCount: 1)
        #expect(slot1Only.layers[0].slotAudits.isEmpty)
        let bothSlots = try SSMHealthMLX.inspectCaches([currSparse], previousCaches: [prevSparse], arraysCacheSlotCount: 4)
        #expect(bothSlots.layers[0].slotAudits.count == 1)
        #expect(bothSlots.layers[0].slotAudits[0].nonzeroWriteCount == 0)
        #expect(bothSlots.layers[0].slotAudits[0].maxStateAbs == 2.0)
        let hugeSlot = try SSMHealthMLX.inspectCaches([currSparse], previousCaches: [prevSparse], arraysCacheSlotCount: Int.max)
        #expect(hugeSlot.layers[0].slotAudits.count == 1)
    }

    @Test("OSE order-space exploration is deterministic with explicit MLXRandom.key on TinyModel LLaDA")
    func oseOnTinyLLaDA() throws {
        let llada = try #require(try TinyModel.make(.llada) as? LLaDAModel)
        llada.train(false)
        let tokens = MLXArray([Int32(5), 19, 42, 7, 88, 13, 64, 21])[.newAxis]
        let probs = softmax(llada(tokens, cache: nil).asType(.float32)[0], axis: -1).max(axis: -1)
        eval(probs)
        let planA = try OSEOrderExplorationMLX.samplePermutations(sequenceLength: 8, candidateCount: 3, seed: 99)
        let planB = try OSEOrderExplorationMLX.samplePermutations(sequenceLength: 8, candidateCount: 3, seed: 99)
        #expect(planA == planB)
        let config = BlockDiffusionConfig(blockSize: 8, confidenceThreshold: 0.5, maskTokenId: llada.maskTokenId)
        let masked = [false, true, true, true, false, true, true, false]
        let chosen = try OSEOrderExplorationMLX.selectUnmaskPositions(
            order: planA.permutations[1], confidences: probs, maskedMask: masked, config: config
        )
        #expect(!chosen.isEmpty && chosen.allSatisfy { masked[$0] })
    }
}
