import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W55 Monograph 10 35-Method Verification Matrix Core and TinyModel End-to-End Verifier (#1829)", .serialized)
struct W55Monograph10EndToEndTests {
    static let validCommitSHA = "3f02b2c5a1b2c3d4e5f60718293a4b5c6d7e8f90"
    static let referenceEpoch: Int64 = 1_780_000_000

    @Test("All 35 Monograph 10 methods are uniquely cataloged across 7 chapters and 5 categories")
    func catalogCoversAll35MethodsUniquelyAcrossChaptersAndCategories() {
        let allIDs = Monograph10MethodID.allCases
        let descriptors = Monograph10VerificationMatrixCore.descriptors
        #expect(allIDs.count == 35)
        #expect(descriptors.count == 35)
        #expect(Monograph10VerificationMatrixCore.descriptorByID.count == 35)
        #expect(Set(allIDs).count == 35)
        #expect(Set(descriptors.map { $0.sectionNumber }).count == 35)
        #expect(descriptors.map { $0.id } == allIDs)
        #expect(descriptors.allSatisfy { !$0.title.isEmpty && !$0.implementationAnchor.isEmpty && !$0.composeStageKey.isEmpty })

        for chapter in 1 ... 7 {
            let inChapter = allIDs.filter { $0.chapter == chapter }
            #expect(inChapter.count == 5)
            #expect(inChapter.allSatisfy { $0.sectionNumber.hasPrefix("\(chapter).") })
        }

        let categoryCounts = Monograph10Category.allCases.map { category in
            allIDs.filter { $0.category == category }.count
        }
        #expect(categoryCounts.allSatisfy { $0 >= 5 })
        #expect(categoryCounts.reduce(0, +) == 35)
    }

    @Test("All 35 methods preserve finite bounds and restore TinyModel weights for default and maximum seeds",
          arguments: [UInt64(55), UInt64.max])
    func endToEndVerifierPassesAll35MethodsOnTinyQwen3Small(seed: UInt64) throws {
        let model = try TinyModel.make(.qwen3Small)
        let config = Monograph10EndToEndConfig(
            commitSHA: Self.validCommitSHA,
            subjectID: "tiny:qwen3Small",
            tier: .fixture,
            verifiedAtEpochSeconds: Self.referenceEpoch,
            seed: seed
        )
        let report = try Monograph10EndToEndVerifier.verifyAll(model: model, config: config)

        #expect(report.passed)
        #expect(report.weightsRestoredBitExact)
        #expect(report.capturedLayerCount == 2)
        #expect(report.vocabSize == 256)
        #expect(report.kvCacheBytes > 0)
        #expect(!report.targetLayerPath.isEmpty)

        #expect(report.receipts.count == 35)
        #expect(report.receipts.map { $0.methodID } == Monograph10MethodID.allCases)
        #expect(report.receipts.allSatisfy { receipt in
            receipt.passed
                && receipt.failureReason == nil
                && receipt.tier == .fixture
                && receipt.commitSHA == Self.validCommitSHA
                && !receipt.invariants.isEmpty
                && receipt.invariants.allSatisfy { $0.isWithinBounds }
                && !receipt.evidence.isEmpty
        })

        #expect(report.auditSummary.policyValid)
        #expect(report.auditSummary.isGoalMet)
        #expect(report.auditSummary.totalCatalogMethods == 35)
        #expect(report.auditSummary.verifiedCount == 35)
        #expect(report.auditSummary.fixtureVerifiedCount == 35)
        #expect(report.auditSummary.realModelVerifiedCount == 0)
        #expect(report.auditSummary.unverifiedMethods.isEmpty)
        #expect(report.auditSummary.rejectedReceipts.isEmpty)
        #expect(report.auditSummary.coverageRatio == 1.0)
        #expect(report.auditSummary.categoryReadiness.allSatisfy { $0.isComplete })

        let encoded = try JSONEncoder().encode(report)
        let decoded = try JSONDecoder().decode(Monograph10EndToEndRunReport.self, from: encoded)
        #expect(decoded == report)
    }

    @Test("Single-method verification succeeds on TinyModel.make(.qwen3Small) and invalid verifier configs throw BasaltError")
    func singleMethodVerificationAndInvalidConfigRejection() throws {
        let model = try TinyModel.make(.qwen3Small)
        let validConfig = Monograph10EndToEndConfig(
            commitSHA: Self.validCommitSHA,
            subjectID: "tiny:qwen3Small",
            tier: .fixture,
            verifiedAtEpochSeconds: Self.referenceEpoch
        )
        let selfWriteReceipt = try Monograph10EndToEndVerifier.verify(method: .m1_1SelfWrite, model: model, config: validConfig)
        #expect(selfWriteReceipt.passed)
        #expect(selfWriteReceipt.methodID == .m1_1SelfWrite)
        #expect(selfWriteReceipt.invariants.allSatisfy { $0.isWithinBounds })

        let badSHA = Monograph10EndToEndConfig(commitSHA: "HEAD", subjectID: "tiny:qwen3Small", verifiedAtEpochSeconds: Self.referenceEpoch)
        #expect(throws: BasaltError.self) {
            _ = try Monograph10EndToEndVerifier.verifyAll(model: model, config: badSHA)
        }
        let emptySubject = Monograph10EndToEndConfig(commitSHA: Self.validCommitSHA, subjectID: "   ", verifiedAtEpochSeconds: Self.referenceEpoch)
        #expect(throws: BasaltError.self) {
            _ = try Monograph10EndToEndVerifier.verifyAll(model: model, config: emptySubject)
        }
        let badEpoch = Monograph10EndToEndConfig(commitSHA: Self.validCommitSHA, subjectID: "tiny:qwen3Small", verifiedAtEpochSeconds: 0)
        #expect(throws: BasaltError.self) {
            _ = try Monograph10EndToEndVerifier.verifyAll(model: model, config: badEpoch)
        }
    }
}

extension W55Monograph10EndToEndTests {
    @Test("Matrix audit fails closed on NaN, Infinity, out-of-bounds, missing, and duplicate numerical invariants")
    func matrixAuditRejectsNonFiniteAndMalformedInvariants() {
        let policy = Self.makePolicy()

        let nanReceipt = Self.makeReceipt(
            method: .m5_1SAESteering,
            invariants: [Monograph10NumericalInvariant(name: "delta_norm", observed: .nan, minAllowed: 0.0, maxAllowed: 2.0)]
        )
        let infReceipt = Self.makeReceipt(
            method: .m5_3INNSteer,
            invariants: [Monograph10NumericalInvariant(name: "err", observed: .infinity, minAllowed: 0.0, maxAllowed: 1e-4)]
        )
        let outOfBoundsReceipt = Self.makeReceipt(
            method: .m6_3CleaveCyberStealth,
            invariants: [Monograph10NumericalInvariant(name: "leakage", observed: 0.25, minAllowed: 0.0, maxAllowed: 1e-5)]
        )
        let emptyInvReceipt = Self.makeReceipt(method: .m7_1SteerDistill, invariants: [])
        let dupInvReceipt = Self.makeReceipt(
            method: .m7_4MidmaxMXFP4OPQSpec,
            invariants: [
                Monograph10NumericalInvariant(name: "rmse", observed: 0.05, minAllowed: 0.0, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "rmse", observed: 0.04, minAllowed: 0.0, maxAllowed: 1.0),
            ]
        )

        #expect(Monograph10VerificationMatrixCore.validateReceipt(nanReceipt, policy: policy).contains(.nonFiniteInvariant))
        #expect(Monograph10VerificationMatrixCore.validateReceipt(infReceipt, policy: policy).contains(.nonFiniteInvariant))
        #expect(Monograph10VerificationMatrixCore.validateReceipt(outOfBoundsReceipt, policy: policy).contains(.invariantOutOfBounds))
        #expect(Monograph10VerificationMatrixCore.validateReceipt(emptyInvReceipt, policy: policy).contains(.missingInvariants))
        #expect(Monograph10VerificationMatrixCore.validateReceipt(dupInvReceipt, policy: policy).contains(.duplicateInvariantName))

        var receipts = Self.makeCompletePassingReceipts()
        if let idx = receipts.firstIndex(where: { $0.methodID == .m5_1SAESteering }) {
            receipts[idx] = nanReceipt
        }
        let summary = Monograph10VerificationMatrixCore.audit(receipts: receipts, policy: policy)
        #expect(!summary.isGoalMet)
        #expect(summary.verifiedCount == 34)
        #expect(summary.unverifiedMethods == [.m5_1SAESteering])
        #expect(summary.rejectedReceipts.contains { $0.methodID == .m5_1SAESteering && $0.reasons.contains(.nonFiniteInvariant) })
    }

    @Test("Matrix audit fails closed on stale commits, stale or future timestamps, failed executions, duplicates, partial coverage, tier gaps, and invalid policies")
    func matrixAuditRejectsStaleDuplicateInsufficientTierAndPartialReceipts() {
        let policy = Self.makePolicy()

        let staleCommit = Self.makeReceipt(method: .m1_1SelfWrite, provenance: Self.makeProvenance(commitSHA: "deadbeef0123456789"))
        let invalidCommit = Self.makeReceipt(method: .m1_2SIA, provenance: Self.makeProvenance(commitSHA: "not-a-sha"))
        let staleTime = Self.makeReceipt(method: .m2_1FleetRSI, provenance: Self.makeProvenance(verifiedAt: Self.referenceEpoch - 700_000))
        let futureTime = Self.makeReceipt(method: .m2_2MASSReplayBuffer, provenance: Self.makeProvenance(verifiedAt: Self.referenceEpoch + 600))
        let failedExec = Self.makeReceipt(method: .m3_1RSILift, passed: false, failureReason: "divergence")
        let emptySubject = Self.makeReceipt(method: .m4_1RSIBenchHoldout, provenance: Self.makeProvenance(subjectID: " "))

        #expect(Monograph10VerificationMatrixCore.validateReceipt(staleCommit, policy: policy).contains(.staleCommitSHA))
        #expect(Monograph10VerificationMatrixCore.validateReceipt(invalidCommit, policy: policy).contains(.invalidCommitSHA))
        #expect(Monograph10VerificationMatrixCore.validateReceipt(staleTime, policy: policy).contains(.staleTimestamp))
        #expect(Monograph10VerificationMatrixCore.validateReceipt(futureTime, policy: policy).contains(.staleTimestamp))
        #expect(Monograph10VerificationMatrixCore.validateReceipt(failedExec, policy: policy).contains(.failedExecution))
        #expect(Monograph10VerificationMatrixCore.validateReceipt(emptySubject, policy: policy).contains(.emptySubjectID))

        let partial = Array(Self.makeCompletePassingReceipts().dropLast())
        let partialSummary = Monograph10VerificationMatrixCore.audit(receipts: partial, policy: policy)
        #expect(!partialSummary.isGoalMet)
        #expect(partialSummary.verifiedCount == 34)
        #expect(partialSummary.unverifiedMethods == [.m7_5AnchorKVGGUFAbliteration])

        var duplicated = Self.makeCompletePassingReceipts()
        duplicated.append(Self.makeReceipt(method: .m1_1SelfWrite))
        let dupSummary = Monograph10VerificationMatrixCore.audit(receipts: duplicated, policy: policy)
        #expect(!dupSummary.isGoalMet)
        #expect(dupSummary.verifiedCount == 34)
        #expect(dupSummary.rejectedReceipts.contains { $0.methodID == .m1_1SelfWrite && $0.reasons.contains(.duplicateMethodReceipt) })

        let realModelPolicy = Monograph10MatrixAuditPolicy(
            expectedCommitSHA: Self.validCommitSHA,
            referenceEpochSeconds: Self.referenceEpoch,
            minimumTier: .realModel
        )
        let tierSummary = Monograph10VerificationMatrixCore.audit(receipts: Self.makeCompletePassingReceipts(tier: .fixture), policy: realModelPolicy)
        #expect(!tierSummary.isGoalMet)
        #expect(tierSummary.verifiedCount == 0)
        #expect(tierSummary.rejectedReceipts.count == 35)
        #expect(tierSummary.rejectedReceipts.allSatisfy { $0.reasons.contains(.insufficientTier) })

        let realPassing = Monograph10VerificationMatrixCore.audit(receipts: Self.makeCompletePassingReceipts(tier: .realModel), policy: realModelPolicy)
        #expect(realPassing.isGoalMet)
        #expect(realPassing.realModelVerifiedCount == 35)
        #expect(realPassing.fixtureVerifiedCount == 0)

        let badPolicy = Monograph10MatrixAuditPolicy(expectedCommitSHA: "xyz", referenceEpochSeconds: Self.referenceEpoch)
        let badPolicySummary = Monograph10VerificationMatrixCore.audit(receipts: Self.makeCompletePassingReceipts(), policy: badPolicy)
        #expect(!badPolicySummary.policyValid)
        #expect(!badPolicySummary.isGoalMet)
        #expect(badPolicySummary.verifiedCount == 0)
    }

    private static func makePolicy() -> Monograph10MatrixAuditPolicy {
        Monograph10MatrixAuditPolicy(
            expectedCommitSHA: Self.validCommitSHA,
            referenceEpochSeconds: Self.referenceEpoch,
            maxReceiptAgeSeconds: 604_800,
            maxFutureSkewSeconds: 300,
            minimumTier: .fixture
        )
    }

    private static func makeProvenance(
        tier: Monograph10VerificationTier = .fixture,
        commitSHA: String = W55Monograph10EndToEndTests.validCommitSHA,
        verifiedAt: Int64 = W55Monograph10EndToEndTests.referenceEpoch,
        subjectID: String = "tiny:qwen3Small"
    ) -> Monograph10ReceiptProvenance {
        Monograph10ReceiptProvenance(tier: tier, commitSHA: commitSHA, verifiedAtEpochSeconds: verifiedAt, subjectID: subjectID)
    }

    private static func makeReceipt(
        method: Monograph10MethodID,
        provenance: Monograph10ReceiptProvenance? = nil,
        invariants: [Monograph10NumericalInvariant]? = nil,
        passed: Bool = true,
        failureReason: String? = nil
    ) -> Monograph10MethodReceipt {
        let resolvedProvenance = provenance ?? Self.makeProvenance()
        let resolvedInvariants = invariants ?? [Monograph10NumericalInvariant(name: "metric", observed: 0.5, minAllowed: 0.0, maxAllowed: 1.0)]
        return Monograph10MethodReceipt(
            methodID: method,
            passed: passed,
            provenance: resolvedProvenance,
            invariants: resolvedInvariants,
            evidence: ["verified=true"],
            failureReason: failureReason
        )
    }

    private static func makeCompletePassingReceipts(tier: Monograph10VerificationTier = .fixture) -> [Monograph10MethodReceipt] {
        let prov = Self.makeProvenance(tier: tier)
        return Monograph10MethodID.allCases.map { Self.makeReceipt(method: $0, provenance: prov) }
    }
}
