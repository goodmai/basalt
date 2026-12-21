import Foundation
import Testing
@testable import BasaltCore

private enum LeanKernelCertTestFixtures {
    static let validDigestA = String(repeating: "a", count: 64)
    static let validDigestB = String(repeating: "b", count: 64)
    static let validDigestC = String(repeating: "c", count: 64)

    static func completeClaims() -> [LeanProofTheoremClaim] {
        [
            LeanProofTheoremClaim(
                theoremKind: .dj18E8M0PreScaleNonUnderflow,
                leanModule: "BasaltProofs.Metal.DJ18E8M0",
                theoremName: "dj18_e8m0_prescale_non_underflow",
                leanToolchainVersion: "leanprover/lean4:v4.19.0",
                sourceSHA256: validDigestA,
                checkedObligations: 255
            ),
            LeanProofTheoremClaim(
                theoremKind: .e2m1RoundHalfToEvenExact,
                leanModule: "BasaltProofs.Metal.FP4E2M1",
                theoremName: "e2m1_round_half_to_even_exact",
                leanToolchainVersion: "leanprover/lean4:v4.19.0",
                sourceSHA256: validDigestB,
                checkedObligations: 58
            ),
            LeanProofTheoremClaim(
                theoremKind: .onlineSoftmaxBlockMergeAssociative,
                leanModule: "BasaltProofs.Metal.OnlineSoftmax",
                theoremName: "online_softmax_block_merge_associative",
                leanToolchainVersion: "leanprover/lean4:v4.19.0",
                sourceSHA256: validDigestC,
                checkedObligations: 12
            ),
        ]
    }
}

@Suite("Lean 4 Numerical Proof Certificates for Critical Metal Primitives (#1310 H-K2)")
struct LeanKernelProofCertificateTests {
    @Test("DJ-18 E8M0 pre-scaling keeps all 255 non-NaN exponents 0...254 normal and finite including E8M0 == 0")
    func dj18E8M0ExhaustiveNonUnderflow() {
        let check = LeanKernelProofCertificateCore.verifyDJ18E8M0NonUnderflow()
        #expect(check.passed)
        #expect(check.failures.isEmpty)
        #expect(check.verifiedRange == 0 ... 254)

        let rawZeroScale = Float(sign: .plus, exponent: -127, significand: 1.0)
        #expect(rawZeroScale.isSubnormal)

        let (prescaledZeroExp, shiftZero) = LeanKernelProofCertificateCore.dj18PreScaledExponent(forBiasedE8M0: 0)
        #expect(shiftZero == 4)
        #expect(prescaledZeroExp == -123)
        let prescaledZeroFloat = Float(sign: .plus, exponent: prescaledZeroExp, significand: 1.0)
        #expect(prescaledZeroFloat.isNormal && prescaledZeroFloat.isFinite && prescaledZeroFloat > 0)
        let prescaledZeroDiv6 = prescaledZeroFloat / Float(6.0)
        #expect(prescaledZeroDiv6.isNormal && prescaledZeroDiv6.isFinite && prescaledZeroDiv6 > 0)

        let (prescaledMaxExp, shiftMax) = LeanKernelProofCertificateCore.dj18PreScaledExponent(forBiasedE8M0: 254)
        #expect(shiftMax == 0)
        #expect(prescaledMaxExp == 127)
        let prescaledMaxFloat = Float(sign: .plus, exponent: prescaledMaxExp, significand: 1.0)
        #expect(prescaledMaxFloat.isNormal && prescaledMaxFloat.isFinite)
    }

    @Test("E2M1 exhaustive 16-code round-trip and all 14 exact midpoint ties select even mantissa LSB == 0")
    func e2m1ExhaustiveCodesAndMidpoints() {
        let check = LeanKernelProofCertificateCore.verifyE2M1RoundHalfToEvenExhaustive()
        #expect(check.passed)
        #expect(check.failures.isEmpty)
        #expect(check.checkedCases == 58)

        let midpointExpectations: [(Double, UInt8, Double)] = [
            (0.25, 0, 0.0),
            (0.75, 2, 1.0),
            (1.25, 2, 1.0),
            (1.75, 4, 2.0),
            (2.5, 4, 2.0),
            (3.5, 6, 4.0),
            (5.0, 6, 4.0),
        ]
        for (mid, expectedCode, expectedDecoded) in midpointExpectations {
            let posCode = LeanKernelProofCertificateCore.encodeE2M1RoundHalfToEven(mid)
            #expect(posCode == expectedCode)
            #expect((posCode & 1) == 0)
            #expect(LeanKernelProofCertificateCore.decodeE2M1Code(posCode) == expectedDecoded)

            let negCode = LeanKernelProofCertificateCore.encodeE2M1RoundHalfToEven(-mid)
            #expect(negCode == (expectedCode | 0x08))
            #expect((negCode & 1) == 0)
            let negDecoded = LeanKernelProofCertificateCore.decodeE2M1Code(negCode)
            #expect(negDecoded == -expectedDecoded)
            #expect(negDecoded.sign == .minus)
        }

        let allCodesRoundTrip = (UInt8(0) ... UInt8(15)).allSatisfy { code in
            LeanKernelProofCertificateCore.encodeE2M1RoundHalfToEven(
                LeanKernelProofCertificateCore.decodeE2M1Code(code)
            ) == code
        }
        #expect(allCodesRoundTrip)
    }

    @Test("Online-softmax block merge matches single-pass FP64 reference across +/-80 shifts and is associative")
    func onlineSoftmaxBlockMergeStabilityAndAssociativity() throws {
        let left = OnlineSoftmaxBlock(logits: [-4.5, -1.25, 0.5, 3.25], values: [1.2, -0.8, 2.4, -1.6])
        let right = OnlineSoftmaxBlock(logits: [-2.75, 0.25, 2.75, 4.0], values: [-0.5, 3.1, -2.2, 0.9])
        let check = try LeanKernelProofCertificateCore.verifyOnlineSoftmaxBlockMerge(
            leftBlock: left,
            rightBlock: right
        )
        #expect(check.passed)
        #expect(check.failures.isEmpty)
        #expect(check.maxBlockError < 1e-12)

        let blockA = OnlineSoftmaxBlock(logits: [79.5, 80.25], values: [1.5, -0.5])
        let blockB = OnlineSoftmaxBlock(logits: [-80.0, -79.25], values: [2.0, -3.0])
        let blockC = OnlineSoftmaxBlock(logits: [80.0, 78.75], values: [-1.0, 4.25])
        let stateA = try LeanKernelProofCertificateCore.summarizeSoftmaxBlock(blockA)
        let stateB = try LeanKernelProofCertificateCore.summarizeSoftmaxBlock(blockB)
        let stateC = try LeanKernelProofCertificateCore.summarizeSoftmaxBlock(blockC)
        let leftGrouped = try LeanKernelProofCertificateCore.mergeOnlineSoftmax(
            try LeanKernelProofCertificateCore.mergeOnlineSoftmax(stateA, stateB),
            stateC
        )
        let rightGrouped = try LeanKernelProofCertificateCore.mergeOnlineSoftmax(
            stateA,
            try LeanKernelProofCertificateCore.mergeOnlineSoftmax(stateB, stateC)
        )
        #expect(abs(leftGrouped.output - rightGrouped.output) < 1e-12)
        #expect(abs(leftGrouped.maxLogit - rightGrouped.maxLogit) == 0.0)
        #expect(leftGrouped.output.isFinite && rightGrouped.output.isFinite)

        #expect(throws: MathFrontierCoreError.self) {
            _ = try LeanKernelProofCertificateCore.verifyOnlineSoftmaxBlockMerge(
                leftBlock: OnlineSoftmaxBlock(logits: [], values: []),
                rightBlock: right
            )
        }
        #expect(throws: MathFrontierCoreError.self) {
            _ = try LeanKernelProofCertificateCore.verifyOnlineSoftmaxBlockMerge(
                leftBlock: OnlineSoftmaxBlock(logits: [.nan], values: [1.0]),
                rightBlock: right
            )
        }
    }

    @Test("Manifest sealing produces deterministic SHA-256 JSON compatible with kernel.x2m.json and verifies cleanly")
    func manifestSealingAndRoundTrip() throws {
        let manifest = try LeanKernelProofCertificateCore.makeManifest(
            kernelID: "basalt_mxfp4_e8m0_flash_v1",
            claims: LeanKernelCertTestFixtures.completeClaims().reversed()
        )
        let manifestSecond = try LeanKernelProofCertificateCore.makeManifest(
            kernelID: "basalt_mxfp4_e8m0_flash_v1",
            claims: LeanKernelCertTestFixtures.completeClaims()
        )
        #expect(manifest == manifestSecond)
        #expect(manifest.manifestDigestSHA256 == LeanKernelProofCertificateCore.computeManifestDigest(manifest))

        let encoded = try JSONEncoder().encode(manifest)
        let jsonText = String(decoding: encoded, as: UTF8.self)
        #expect(jsonText.contains("\"kernel_id\""))
        #expect(jsonText.contains("\"manifest_schema_version\""))
        #expect(jsonText.contains("\"manifest_digest_sha256\""))
        let decoded = try JSONDecoder().decode(LeanKernelProofManifest.self, from: encoded)
        #expect(decoded == manifest)

        let verdict = LeanKernelProofCertificateCore.verifyManifest(decoded)
        #expect(verdict.passed)
        #expect(verdict.failures.isEmpty)
        #expect(verdict.e8m0VerifiedExponentRange == 0 ... 254)
        #expect(verdict.e2m1ExhaustiveCodeChecks == 58)
        #expect(verdict.onlineSoftmaxMaxBlockError < 1e-12)
    }

    @Test("Manifest verifier fails closed on tampered digest, missing theorem, zero obligations, and bad SHA-256 hex")
    func manifestFailClosedRejections() throws {
        let valid = try LeanKernelProofCertificateCore.makeManifest(
            kernelID: "basalt_mxfp4_e8m0_flash_v1",
            claims: LeanKernelCertTestFixtures.completeClaims()
        )

        let tamperedDigest = LeanKernelProofManifest(
            kernelID: valid.kernelID,
            manifestSchemaVersion: valid.manifestSchemaVersion,
            claims: valid.claims,
            manifestDigestSHA256: String(repeating: "0", count: 64)
        )
        let tamperedVerdict = LeanKernelProofCertificateCore.verifyManifest(tamperedDigest)
        #expect(!tamperedVerdict.passed)
        let hasDigestMismatch = tamperedVerdict.failures.contains("manifest_digest_mismatch")
        #expect(hasDigestMismatch)

        let missingClaims = Array(valid.claims.dropLast())
        let missingDraft = LeanKernelProofManifest(
            kernelID: valid.kernelID,
            manifestSchemaVersion: valid.manifestSchemaVersion,
            claims: missingClaims,
            manifestDigestSHA256: ""
        )
        let missingSealed = LeanKernelProofManifest(
            kernelID: missingDraft.kernelID,
            manifestSchemaVersion: missingDraft.manifestSchemaVersion,
            claims: missingDraft.claims,
            manifestDigestSHA256: LeanKernelProofCertificateCore.computeManifestDigest(missingDraft)
        )
        let missingVerdict = LeanKernelProofCertificateCore.verifyManifest(missingSealed)
        #expect(!missingVerdict.passed)
        let hasMissingTheorem = missingVerdict.failures.contains { $0.hasPrefix("missing_required_theorem_") }
        #expect(hasMissingTheorem)

        var badClaimList = valid.claims
        badClaimList[0] = LeanProofTheoremClaim(
            theoremKind: badClaimList[0].theoremKind,
            leanModule: badClaimList[0].leanModule,
            theoremName: badClaimList[0].theoremName,
            leanToolchainVersion: badClaimList[0].leanToolchainVersion,
            sourceSHA256: "ZZZZ_NOT_HEX",
            checkedObligations: 0
        )
        let badManifest = LeanKernelProofManifest(
            kernelID: valid.kernelID,
            manifestSchemaVersion: valid.manifestSchemaVersion,
            claims: badClaimList,
            manifestDigestSHA256: "short_hex"
        )
        let badVerdict = LeanKernelProofCertificateCore.verifyManifest(badManifest)
        #expect(!badVerdict.passed)
        let hasBadSourceHex = badVerdict.failures.contains { $0.hasPrefix("claim_invalid_source_sha256_") }
        let hasZeroObligations = badVerdict.failures.contains { $0.hasPrefix("claim_non_positive_obligations_") }
        let hasBadManifestHex = badVerdict.failures.contains("manifest_digest_invalid_sha256_hex")
        #expect(hasBadSourceHex && hasZeroObligations && hasBadManifestHex)
    }
}
