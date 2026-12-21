import Foundation

public enum LeanNumericalTheoremKind: String, Sendable, Codable, CaseIterable, Equatable {
    case dj18E8M0PreScaleNonUnderflow = "dj18_e8m0_prescale_non_underflow"
    case e2m1RoundHalfToEvenExact = "e2m1_round_half_to_even_exact"
    case onlineSoftmaxBlockMergeAssociative = "online_softmax_block_merge_associative"
}

public struct LeanProofTheoremClaim: Sendable, Codable, Equatable {
    public let theoremKind: LeanNumericalTheoremKind
    public let leanModule: String
    public let theoremName: String
    public let leanToolchainVersion: String
    public let sourceSHA256: String
    public let checkedObligations: Int

    public init(
        theoremKind: LeanNumericalTheoremKind,
        leanModule: String,
        theoremName: String,
        leanToolchainVersion: String,
        sourceSHA256: String,
        checkedObligations: Int
    ) {
        self.theoremKind = theoremKind
        self.leanModule = leanModule
        self.theoremName = theoremName
        self.leanToolchainVersion = leanToolchainVersion
        self.sourceSHA256 = sourceSHA256
        self.checkedObligations = checkedObligations
    }

    enum CodingKeys: String, CodingKey {
        case theoremKind = "theorem_kind"
        case leanModule = "lean_module"
        case theoremName = "theorem_name"
        case leanToolchainVersion = "lean_toolchain_version"
        case sourceSHA256 = "source_sha256"
        case checkedObligations = "checked_obligations"
    }
}

public struct LeanKernelProofManifest: Sendable, Codable, Equatable {
    public static let currentSchemaVersion = 1

    public let kernelID: String
    public let manifestSchemaVersion: Int
    public let claims: [LeanProofTheoremClaim]
    public let manifestDigestSHA256: String

    public init(
        kernelID: String,
        manifestSchemaVersion: Int = LeanKernelProofManifest.currentSchemaVersion,
        claims: [LeanProofTheoremClaim],
        manifestDigestSHA256: String
    ) {
        self.kernelID = kernelID
        self.manifestSchemaVersion = manifestSchemaVersion
        self.claims = claims
        self.manifestDigestSHA256 = manifestDigestSHA256
    }

    enum CodingKeys: String, CodingKey {
        case kernelID = "kernel_id"
        case manifestSchemaVersion = "manifest_schema_version"
        case claims
        case manifestDigestSHA256 = "manifest_digest_sha256"
    }
}

public struct OnlineSoftmaxBlock: Sendable, Codable, Equatable {
    public let logits: [Double]
    public let values: [Double]

    public init(logits: [Double], values: [Double]) {
        self.logits = logits
        self.values = values
    }
}

public struct OnlineSoftmaxState: Sendable, Codable, Equatable {
    public let maxLogit: Double
    public let normalizer: Double
    public let output: Double

    public init(maxLogit: Double, normalizer: Double, output: Double) {
        self.maxLogit = maxLogit
        self.normalizer = normalizer
        self.output = output
    }
}

public struct LeanKernelVerificationResult: Sendable, Codable, Equatable {
    public let passed: Bool
    public let failures: [String]
    public let e8m0VerifiedExponentRange: ClosedRange<Int>
    public let e2m1ExhaustiveCodeChecks: Int
    public let onlineSoftmaxMaxBlockError: Double

    public init(
        passed: Bool,
        failures: [String],
        e8m0VerifiedExponentRange: ClosedRange<Int>,
        e2m1ExhaustiveCodeChecks: Int,
        onlineSoftmaxMaxBlockError: Double
    ) {
        self.passed = passed
        self.failures = failures
        self.e8m0VerifiedExponentRange = e8m0VerifiedExponentRange
        self.e2m1ExhaustiveCodeChecks = e2m1ExhaustiveCodeChecks
        self.onlineSoftmaxMaxBlockError = onlineSoftmaxMaxBlockError
    }
}

public enum LeanKernelProofCertificateCore {
    public static let e8m0Bias = 127
    public static let e8m0PreScaleShift = 4
    public static let e8m0NonNaNExponentRange: ClosedRange<Int> = 0 ... 254
    public static let e2m1Magnitudes: [Double] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    public static let e2m1Midpoints: [Double] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    public static let onlineSoftmaxTolerance = 1e-12

    public static let defaultLeftSoftmaxBlock = OnlineSoftmaxBlock(
        logits: [-3.25, -0.5, 0.75, 2.5],
        values: [-1.5, 0.25, 2.0, -0.75]
    )

    public static let defaultRightSoftmaxBlock = OnlineSoftmaxBlock(
        logits: [-2.0, 1.25, 3.0, -1.0],
        values: [0.5, -2.25, 1.75, 3.0]
    )

    public static func dj18PreScaledExponent(
        forBiasedE8M0 biasedExponent: UInt8
    ) -> (prescaledUnbiasedExponent: Int, shift: Int) {
        let unbiased = Int(biasedExponent) - e8m0Bias
        let shift = unbiased < 0 ? e8m0PreScaleShift : 0
        return (unbiased + shift, shift)
    }

    public static func verifyDJ18E8M0NonUnderflow() -> (
        passed: Bool,
        verifiedRange: ClosedRange<Int>,
        failures: [String]
    ) {
        var failures: [String] = []
        for biased in e8m0NonNaNExponentRange {
            let unbiased = biased - e8m0Bias
            let (prescaledExp, shift) = dj18PreScaledExponent(forBiasedE8M0: UInt8(biased))
            let exactScale = Double(sign: .plus, exponent: unbiased, significand: 1.0)
            let prescaledFloat = Float(sign: .plus, exponent: prescaledExp, significand: 1.0)
            let dividedByMax = prescaledFloat / Float(6.0)
            let directRatio = prescaledFloat / prescaledFloat
            let validDouble = exactScale.isNormal && exactScale.isFinite && exactScale > 0.0
            let validFloat = prescaledFloat.isNormal && prescaledFloat.isFinite && prescaledFloat > 0.0
            let validDivided = dividedByMax.isNormal && dividedByMax.isFinite && dividedByMax > 0.0
            let validRecovery = (prescaledExp - shift == unbiased) && directRatio == 1.0
            if !(validDouble && validFloat && validDivided && validRecovery) {
                failures.append("dj18_e8m0_prescale_violation_at_biased_\(biased)")
            }
        }
        return (failures.isEmpty, e8m0NonNaNExponentRange, failures)
    }

    public static func decodeE2M1Code(_ code: UInt8) -> Double {
        let magnitude = e2m1Magnitudes[Int(code & 0x07)]
        return (code & 0x08) != 0 ? -magnitude : magnitude
    }

    public static func encodeE2M1RoundHalfToEven(_ value: Double) -> UInt8 {
        guard value.isFinite else { return 0 }
        let signBit: UInt8 = value.sign == .minus ? 0x08 : 0x00
        let mag = abs(value)
        let index: UInt8
        if mag <= 0.25 {
            index = 0
        } else if mag < 0.75 {
            index = 1
        } else if mag <= 1.25 {
            index = 2
        } else if mag < 1.75 {
            index = 3
        } else if mag <= 2.5 {
            index = 4
        } else if mag < 3.5 {
            index = 5
        } else if mag <= 5.0 {
            index = 6
        } else {
            index = 7
        }
        return signBit | index
    }

    public static func verifyE2M1RoundHalfToEvenExhaustive() -> (
        passed: Bool,
        checkedCases: Int,
        failures: [String]
    ) {
        var failures: [String] = []
        var checked = 0
        for rawCode in UInt8(0) ... UInt8(15) {
            checked += 1
            let decoded = decodeE2M1Code(rawCode)
            let expectedNegative = (rawCode & 0x08) != 0
            let signMatches = (decoded.sign == .minus) == expectedNegative
            let roundTrip = encodeE2M1RoundHalfToEven(decoded)
            if !decoded.isFinite || !signMatches || roundTrip != rawCode {
                failures.append("e2m1_code_roundtrip_failed_\(rawCode)")
            }
        }
        checked += verifyE2M1Midpoints(into: &failures)
        return (failures.isEmpty, checked, failures)
    }

    public static func summarizeSoftmaxBlock(
        _ block: OnlineSoftmaxBlock
    ) throws(MathFrontierCoreError) -> OnlineSoftmaxState {
        try validateSoftmaxBlock(block, label: "block")
        let maxLogit = block.logits.reduce(-Double.infinity, max)
        var normalizer = 0.0
        var weightedSum = 0.0
        for index in block.logits.indices {
            let weight = exp(block.logits[index] - maxLogit)
            normalizer += weight
            weightedSum += weight * block.values[index]
        }
        let output = weightedSum / normalizer
        guard normalizer.isFinite, normalizer > 0.0, output.isFinite else {
            throw .nonFiniteValue("online softmax summary")
        }
        return OnlineSoftmaxState(maxLogit: maxLogit, normalizer: normalizer, output: output)
    }

    public static func mergeOnlineSoftmax(
        _ left: OnlineSoftmaxState,
        _ right: OnlineSoftmaxState
    ) throws(MathFrontierCoreError) -> OnlineSoftmaxState {
        guard left.maxLogit.isFinite, left.normalizer.isFinite, left.output.isFinite,
              right.maxLogit.isFinite, right.normalizer.isFinite, right.output.isFinite else {
            throw .nonFiniteValue("online softmax state")
        }
        guard left.normalizer > 0.0, right.normalizer > 0.0 else {
            throw .invalidParameter("online softmax normalizer must be > 0")
        }
        let mergedMax = max(left.maxLogit, right.maxLogit)
        let leftWeight = exp(left.maxLogit - mergedMax) * left.normalizer
        let rightWeight = exp(right.maxLogit - mergedMax) * right.normalizer
        let mergedNormalizer = leftWeight + rightWeight
        let mergedOutput = (leftWeight * left.output + rightWeight * right.output) / mergedNormalizer
        guard mergedNormalizer.isFinite, mergedNormalizer > 0.0, mergedOutput.isFinite else {
            throw .nonFiniteValue("online softmax merged state")
        }
        return OnlineSoftmaxState(
            maxLogit: mergedMax,
            normalizer: mergedNormalizer,
            output: mergedOutput
        )
    }

    public static func verifyOnlineSoftmaxBlockMerge(
        leftBlock: OnlineSoftmaxBlock,
        rightBlock: OnlineSoftmaxBlock,
        tolerance: Double = onlineSoftmaxTolerance
    ) throws(MathFrontierCoreError) -> (
        passed: Bool,
        maxBlockError: Double,
        failures: [String]
    ) {
        guard tolerance.isFinite, tolerance > 0.0 else {
            throw .invalidParameter("tolerance must be finite and > 0")
        }
        try validateSoftmaxBlock(leftBlock, label: "leftBlock")
        try validateSoftmaxBlock(rightBlock, label: "rightBlock")
        let baselineRef = try summarizeSoftmaxBlock(
            OnlineSoftmaxBlock(
                logits: leftBlock.logits + rightBlock.logits,
                values: leftBlock.values + rightBlock.values
            )
        )
        let shiftPairs: [(Double, Double)] = [
            (0.0, 0.0),
            (80.0, 80.0),
            (-80.0, -80.0),
            (80.0, -80.0),
            (-80.0, 80.0),
        ]
        var worstError = 0.0
        var failures: [String] = []
        for (leftShift, rightShift) in shiftPairs {
            let err = try evaluateShiftedBlockMerge(
                leftBlock: leftBlock,
                rightBlock: rightBlock,
                leftShift: leftShift,
                rightShift: rightShift,
                baselineOutput: baselineRef.output
            )
            worstError = max(worstError, err)
            if !err.isFinite || err > tolerance {
                failures.append("online_softmax_merge_error_\(leftShift)_\(rightShift)_exceeds_\(tolerance)")
            }
        }
        return (failures.isEmpty, worstError, failures)
    }
}

extension LeanKernelProofCertificateCore {
    public static func computeManifestDigest(_ manifest: LeanKernelProofManifest) -> String {
        var fields: [String] = [
            "basalt.math.lean_kernel_proof.v1",
            manifest.kernelID,
            String(manifest.manifestSchemaVersion),
            String(manifest.claims.count),
        ]
        for claim in manifest.claims {
            fields.append(contentsOf: [
                claim.theoremKind.rawValue,
                claim.leanModule,
                claim.theoremName,
                claim.leanToolchainVersion,
                claim.sourceSHA256,
                String(claim.checkedObligations),
            ])
        }
        let canonical = fields.map { "\($0.utf8.count):\($0)" }.joined(separator: "|")
        return CanonicalManifestDigest.sha256Hex(of: Data(canonical.utf8))
    }

    public static func makeManifest(
        kernelID: String,
        manifestSchemaVersion: Int = LeanKernelProofManifest.currentSchemaVersion,
        claims: [LeanProofTheoremClaim]
    ) throws(MathFrontierCoreError) -> LeanKernelProofManifest {
        let trimmedKernelID = kernelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedKernelID.isEmpty, !trimmedKernelID.contains("\0") else {
            throw .emptyInput("kernelID")
        }
        guard manifestSchemaVersion > 0 else {
            throw .invalidParameter("manifestSchemaVersion must be > 0")
        }
        let sortedClaims = claims.sorted { $0.theoremKind.rawValue < $1.theoremKind.rawValue }
        let draft = LeanKernelProofManifest(
            kernelID: trimmedKernelID,
            manifestSchemaVersion: manifestSchemaVersion,
            claims: sortedClaims,
            manifestDigestSHA256: ""
        )
        let digest = computeManifestDigest(draft)
        let sealed = LeanKernelProofManifest(
            kernelID: trimmedKernelID,
            manifestSchemaVersion: manifestSchemaVersion,
            claims: sortedClaims,
            manifestDigestSHA256: digest
        )
        let structuralFailures = validateManifestStructure(sealed)
        if let firstFailure = structuralFailures.first {
            throw .invalidParameter(firstFailure)
        }
        return sealed
    }

    public static func verifyManifest(
        _ manifest: LeanKernelProofManifest,
        leftBlock: OnlineSoftmaxBlock = defaultLeftSoftmaxBlock,
        rightBlock: OnlineSoftmaxBlock = defaultRightSoftmaxBlock
    ) -> LeanKernelVerificationResult {
        var failures = validateManifestStructure(manifest)
        let e8m0 = verifyDJ18E8M0NonUnderflow()
        let e2m1 = verifyE2M1RoundHalfToEvenExhaustive()
        failures.append(contentsOf: e8m0.failures)
        failures.append(contentsOf: e2m1.failures)
        let maxBlockError: Double
        do {
            let softmax = try verifyOnlineSoftmaxBlockMerge(leftBlock: leftBlock, rightBlock: rightBlock)
            failures.append(contentsOf: softmax.failures)
            maxBlockError = softmax.maxBlockError
        } catch {
            failures.append("online_softmax_invalid_input_\(error.description)")
            maxBlockError = Double.greatestFiniteMagnitude
        }
        return LeanKernelVerificationResult(
            passed: failures.isEmpty,
            failures: failures,
            e8m0VerifiedExponentRange: e8m0.verifiedRange,
            e2m1ExhaustiveCodeChecks: e2m1.checkedCases,
            onlineSoftmaxMaxBlockError: maxBlockError
        )
    }

    private static func validateManifestStructure(_ manifest: LeanKernelProofManifest) -> [String] {
        var failures: [String] = []
        let trimmedID = manifest.kernelID.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmedID.isEmpty || trimmedID.contains("\0") {
            failures.append("manifest_empty_kernel_id")
        }
        if manifest.manifestSchemaVersion <= 0 {
            failures.append("manifest_invalid_schema_version")
        }
        var seenKinds: Set<LeanNumericalTheoremKind> = []
        for claim in manifest.claims {
            if !seenKinds.insert(claim.theoremKind).inserted {
                failures.append("duplicate_theorem_kind_\(claim.theoremKind.rawValue)")
            }
            validateClaim(claim, into: &failures)
        }
        for required in LeanNumericalTheoremKind.allCases where !seenKinds.contains(required) {
            failures.append("missing_required_theorem_\(required.rawValue)")
        }
        if !ChallengeSolutionCheckerCore.isValidSHA256Hex(manifest.manifestDigestSHA256) {
            failures.append("manifest_digest_invalid_sha256_hex")
        } else if computeManifestDigest(manifest) != manifest.manifestDigestSHA256 {
            failures.append("manifest_digest_mismatch")
        }
        return failures
    }

    private static func validateClaim(
        _ claim: LeanProofTheoremClaim,
        into failures: inout [String]
    ) {
        let kind = claim.theoremKind.rawValue
        let moduleOK = !claim.leanModule.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !claim.leanModule.contains("\0")
        let nameOK = !claim.theoremName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !claim.theoremName.contains("\0")
        let toolchainOK = !claim.leanToolchainVersion.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !claim.leanToolchainVersion.contains("\0")
        if !moduleOK { failures.append("claim_empty_lean_module_\(kind)") }
        if !nameOK { failures.append("claim_empty_theorem_name_\(kind)") }
        if !toolchainOK { failures.append("claim_empty_lean_toolchain_\(kind)") }
        if claim.checkedObligations <= 0 {
            failures.append("claim_non_positive_obligations_\(kind)")
        }
        if !ChallengeSolutionCheckerCore.isValidSHA256Hex(claim.sourceSHA256) {
            failures.append("claim_invalid_source_sha256_\(kind)")
        }
    }
}

extension LeanKernelProofCertificateCore {
    private static func verifyE2M1Midpoints(into failures: inout [String]) -> Int {
        var checked = 0
        let eps = 1e-6
        for idx in 0 ..< e2m1Midpoints.count {
            let midpoint = 0.5 * (e2m1Magnitudes[idx] + e2m1Magnitudes[idx + 1])
            let expectedEven = UInt8((idx & 1) == 0 ? idx : idx + 1)
            for signBit: UInt8 in [0x00, 0x08] {
                let signedMid = signBit == 0 ? midpoint : -midpoint
                let encodedMid = encodeE2M1RoundHalfToEven(signedMid)
                checked += 1
                if midpoint != e2m1Midpoints[idx] || encodedMid != (signBit | expectedEven) || (encodedMid & 1) != 0 {
                    failures.append("e2m1_midpoint_tie_failed_\(idx)_sign_\(signBit)")
                }
                let below = signBit == 0 ? (midpoint - eps) : -(midpoint - eps)
                let above = signBit == 0 ? (midpoint + eps) : -(midpoint + eps)
                checked += 2
                if encodeE2M1RoundHalfToEven(below) != (signBit | UInt8(idx)) {
                    failures.append("e2m1_midpoint_below_failed_\(idx)_sign_\(signBit)")
                }
                if encodeE2M1RoundHalfToEven(above) != (signBit | UInt8(idx + 1)) {
                    failures.append("e2m1_midpoint_above_failed_\(idx)_sign_\(signBit)")
                }
            }
        }
        return checked
    }

    private static func validateSoftmaxBlock(
        _ block: OnlineSoftmaxBlock,
        label: String
    ) throws(MathFrontierCoreError) {
        guard !block.logits.isEmpty else { throw .emptyInput("\(label).logits") }
        guard block.logits.count == block.values.count else {
            throw .invalidDimension(expected: "\(block.logits.count)", actual: block.values.count)
        }
        if block.logits.contains(where: { !$0.isFinite }) {
            throw .nonFiniteValue("\(label).logits")
        }
        if block.values.contains(where: { !$0.isFinite }) {
            throw .nonFiniteValue("\(label).values")
        }
    }

    private static func evaluateShiftedBlockMerge(
        leftBlock: OnlineSoftmaxBlock,
        rightBlock: OnlineSoftmaxBlock,
        leftShift: Double,
        rightShift: Double,
        baselineOutput: Double
    ) throws(MathFrontierCoreError) -> Double {
        let shiftedLeft = OnlineSoftmaxBlock(
            logits: leftBlock.logits.map { $0 + leftShift },
            values: leftBlock.values
        )
        let shiftedRight = OnlineSoftmaxBlock(
            logits: rightBlock.logits.map { $0 + rightShift },
            values: rightBlock.values
        )
        let leftState = try summarizeSoftmaxBlock(shiftedLeft)
        let rightState = try summarizeSoftmaxBlock(shiftedRight)
        let merged = try mergeOnlineSoftmax(leftState, rightState)
        let reference = try summarizeSoftmaxBlock(
            OnlineSoftmaxBlock(
                logits: shiftedLeft.logits + shiftedRight.logits,
                values: shiftedLeft.values + shiftedRight.values
            )
        )
        let outputErr = abs(merged.output - reference.output)
        let normRelErr = abs(merged.normalizer - reference.normalizer) / max(1.0, abs(reference.normalizer))
        let maxLogitErr = abs(merged.maxLogit - reference.maxLogit)
        let shiftInvarianceErr = leftShift == rightShift ? abs(merged.output - baselineOutput) : 0.0
        return max(max(outputErr, normRelErr), max(maxLogitErr, shiftInvarianceErr))
    }
}
