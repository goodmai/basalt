import BasaltCore
import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers

public typealias SteerDistillForwardFn<Model: Module> = (Model, MLXArray) -> MLXArray

public enum SteerDistillError: Error, Sendable, Equatable, LocalizedError {
    case nonFiniteLogits(stage: String)
    case controlTokenParityMismatch(nativeControlTokens: [Int32], guidedControlTokens: [Int32])
    case shapeMismatch(expected: String, actual: String)
    case invalidConfiguration(details: String)
    case emptyInput(context: String)
    case nonFiniteLoss(stage: String)
    case nonFiniteGradients(parameterKeys: [String])
    case fallbackRequired(receipt: SteerDistillFallbackReceipt)

    public var errorDescription: String? {
        switch self {
        case .nonFiniteLogits(let stage): "SteerDistill rejected non-finite logits at '\(stage)'"
        case .controlTokenParityMismatch(let n, let g): "SteerDistill control-token parity mismatch: native=\(n) guided=\(g)"
        case .shapeMismatch(let exp, let act): "SteerDistill shape mismatch: expected \(exp), got \(act)"
        case .invalidConfiguration(let details): "SteerDistill invalid configuration: \(details)"
        case .emptyInput(let context): "SteerDistill empty input: \(context)"
        case .nonFiniteLoss(let stage): "SteerDistill non-finite loss at '\(stage)'"
        case .nonFiniteGradients(let keys): "SteerDistill non-finite gradients: \(keys.joined(separator: ", "))"
        case .fallbackRequired(let receipt): "SteerDistill requires \(receipt.status) for '\(receipt.runID)': \(receipt.reason)"
        }
    }
}

public enum SteerDistillTurnRejection: String, Sendable, Equatable, Codable, CaseIterable {
    case emptyLogits = "empty_logits", shapeMismatch = "shape_mismatch"
    case nonFiniteNativeLogits = "non_finite_native_logits", nonFiniteGuidedLogits = "non_finite_guided_logits"
    case controlTokenParityMismatch = "control_token_parity_mismatch", nativeAlreadyCorrect = "native_already_correct"
    case guidedNotVerifiedCorrect = "guided_not_verified_correct", noArgMaxDivergence = "no_argmax_divergence"
}

public enum SteerDistillExecutionMode: String, Sendable, Equatable, Codable {
    case armBSteerDistill = "ARM_B_STEER_DISTILL", aOnlyFallback = "A_ONLY_FALLBACK"
}

public struct SteerDistillTurnBranch {
    public let prefixTokens: [Int32]
    public let logits: MLXArray
    public let verifiedCorrect: Bool
    public init(prefixTokens: [Int32], logits: MLXArray, verifiedCorrect: Bool) {
        (self.prefixTokens, self.logits, self.verifiedCorrect) = (prefixTokens, logits, verifiedCorrect)
    }
}

public struct SteerDistillPrelabelTurn {
    public let turnID: String
    public let native, guided: SteerDistillTurnBranch
    public init(turnID: String, native: SteerDistillTurnBranch, guided: SteerDistillTurnBranch) {
        (self.turnID, self.native, self.guided) = (turnID, native, guided)
    }
}

public struct SteerDistillTurnVerdict: Sendable, Equatable {
    public let turnID: String
    public let eligible: Bool
    public let rejection: SteerDistillTurnRejection?
    public let nativeArgMaxTokens, guidedArgMaxTokens: [Int32]?
    public init(
        turnID: String, eligible: Bool, rejection: SteerDistillTurnRejection? = nil,
        nativeArgMaxTokens: [Int32]? = nil, guidedArgMaxTokens: [Int32]? = nil
    ) {
        (self.turnID, self.eligible, self.rejection) = (turnID, eligible, rejection)
        (self.nativeArgMaxTokens, self.guidedArgMaxTokens) = (nativeArgMaxTokens, guidedArgMaxTokens)
    }
}

public struct SteerDistillFallbackReceipt: Sendable, Equatable, Codable {
    public static let fallbackStatus = "A_ONLY_FALLBACK"
    public static let signatureAlgorithm = "ed25519-sha256"
    private static let domainPrefix = "basalt.steerdistill.fallback.v1\n"

    private struct CanonicalBody: Codable {
        let status, runID, reason: String
        let armBAllowed: Bool
        let eligibleCorrections, totalTurns: Int
        let rejectionCounts: [String: Int]
    }

    public var status, runID, reason: String
    public var armBAllowed: Bool
    public var eligibleCorrections, totalTurns: Int
    public var rejectionCounts: [String: Int]
    public let payloadSHA256, publicKeyHex, signatureHex, algorithm: String

    public static func signed(
        runID: String, totalTurns: Int, rejectionCounts: [String: Int],
        reason: String, signingKey: Curve25519.Signing.PrivateKey? = nil
    ) throws(SteerDistillError) -> SteerDistillFallbackReceipt {
        let body = CanonicalBody(
            status: fallbackStatus, runID: runID, reason: reason, armBAllowed: false,
            eligibleCorrections: 0, totalTurns: totalTurns, rejectionCounts: rejectionCounts
        )
        let digest = try sha256Hex(of: body)
        let key = signingKey ?? Curve25519.Signing.PrivateKey()
        let signature: Data
        do { signature = try key.signature(for: Data((domainPrefix + digest).utf8)) } catch {
            throw .invalidConfiguration(details: "failed to sign fallback receipt")
        }
        return SteerDistillFallbackReceipt(
            status: body.status, runID: body.runID, reason: body.reason, armBAllowed: false,
            eligibleCorrections: 0, totalTurns: totalTurns, rejectionCounts: rejectionCounts,
            payloadSHA256: digest, publicKeyHex: hexString(key.publicKey.rawRepresentation),
            signatureHex: hexString(signature), algorithm: signatureAlgorithm
        )
    }

    public func verifySignature(expectedPublicKey: Curve25519.Signing.PublicKey? = nil) -> Bool {
        let body = CanonicalBody(
            status: status, runID: runID, reason: reason, armBAllowed: armBAllowed,
            eligibleCorrections: eligibleCorrections, totalTurns: totalTurns, rejectionCounts: rejectionCounts
        )
        guard algorithm == Self.signatureAlgorithm, status == Self.fallbackStatus, !armBAllowed, eligibleCorrections == 0,
              let recomputed = try? Self.sha256Hex(of: body), recomputed == payloadSHA256,
              let pubRaw = Self.decodeHex(publicKeyHex), let sigRaw = Self.decodeHex(signatureHex),
              let pubKey = try? Curve25519.Signing.PublicKey(rawRepresentation: pubRaw) else { return false }
        if let expectedPublicKey, pubKey.rawRepresentation != expectedPublicKey.rawRepresentation { return false }
        return pubKey.isValidSignature(sigRaw, for: Data((Self.domainPrefix + payloadSHA256).utf8))
    }

    private static func sha256Hex(of body: CanonicalBody) throws(SteerDistillError) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let encoded: Data
        do { encoded = try encoder.encode(body) } catch { throw .invalidConfiguration(details: "failed to encode receipt payload") }
        return hexString(SHA256.hash(data: encoded))
    }

    private static func hexString<S: Sequence>(_ bytes: S) -> String where S.Element == UInt8 {
        bytes.map { String(format: "%02x", $0) }.joined()
    }

    private static func decodeHex(_ hex: String) -> Data? {
        let utf8 = Array(hex.utf8)
        guard !utf8.isEmpty, utf8.count.isMultiple(of: 2) else { return nil }
        var out = Data(capacity: utf8.count / 2)
        for idx in stride(from: 0, to: utf8.count, by: 2) {
            guard let hi = hexNibble(utf8[idx]), let lo = hexNibble(utf8[idx + 1]) else { return nil }
            out.append((hi << 4) | lo)
        }
        return out
    }

    private static func hexNibble(_ b: UInt8) -> UInt8? {
        (48 ... 57).contains(b) ? b - 48 : (97 ... 102).contains(b) ? b - 87 : (65 ... 70).contains(b) ? b - 55 : nil
    }
}

public struct SteerDistillPrelabelDecision: Sendable, Equatable {
    public let mode: SteerDistillExecutionMode
    public let armBAllowed: Bool
    public let eligibleCorrections: Int
    public let verdicts: [SteerDistillTurnVerdict]
    public let fallbackReceipt: SteerDistillFallbackReceipt?
    public var eligibleTurnIDs: [String] { verdicts.filter(\.eligible).map(\.turnID) }

    public func requireArmBAllowed() throws(SteerDistillError) {
        if armBAllowed && eligibleCorrections > 0 && mode == .armBSteerDistill { return }
        if let fallbackReceipt { throw .fallbackRequired(receipt: fallbackReceipt) }
        let receipt = try SteerDistillFallbackReceipt.signed(
            runID: "unspecified", totalTurns: verdicts.count,
            rejectionCounts: [:], reason: "arm_b_disallowed_without_eligible_corrections"
        )
        throw .fallbackRequired(receipt: receipt)
    }
}

public enum SteerDistillPrelabelGate {
    public static func verifiedArgMax(_ logits: MLXArray, stage: String) throws(SteerDistillError) -> MLXArray {
        guard logits.size > 0, logits.ndim >= 1, logits.dim(-1) > 0 else { throw .emptyInput(context: stage) }
        let f32 = logits.asType(.float32)
        let finiteFlag = MLX.all(MLX.isFinite(f32))
        eval(finiteFlag)
        guard finiteFlag.item(Bool.self) else { throw .nonFiniteLogits(stage: stage) }
        let indices = MLX.argMax(f32, axis: -1).asType(.int32)
        eval(indices)
        return indices
    }

    public static func verifyControlTokenParity(
        nativePrefixTokens: [Int32], guidedPrefixTokens: [Int32], controlTokenIDs: Set<Int32>
    ) throws(SteerDistillError) {
        let nativeControls = nativePrefixTokens.filter { controlTokenIDs.contains($0) }
        let guidedControls = guidedPrefixTokens.filter { controlTokenIDs.contains($0) }
        guard nativeControls == guidedControls else {
            throw .controlTokenParityMismatch(nativeControlTokens: nativeControls, guidedControlTokens: guidedControls)
        }
    }

    public static func evaluateTurn(_ turn: SteerDistillPrelabelTurn, controlTokenIDs: Set<Int32>) -> SteerDistillTurnVerdict {
        guard turn.native.logits.size > 0, turn.guided.logits.size > 0,
              turn.native.logits.ndim >= 1, turn.guided.logits.ndim >= 1 else { return reject(turn.turnID, .emptyLogits) }
        guard turn.native.logits.shape == turn.guided.logits.shape else { return reject(turn.turnID, .shapeMismatch) }
        do throws(SteerDistillError) {
            let nativeTokens = try verifiedArgMax(turn.native.logits, stage: "native")
            let guidedTokens = try verifiedArgMax(turn.guided.logits, stage: "guided")
            try verifyControlTokenParity(
                nativePrefixTokens: turn.native.prefixTokens, guidedPrefixTokens: turn.guided.prefixTokens, controlTokenIDs: controlTokenIDs
            )
            return classifyVerifiedTokens(
                turn: turn, nativeTokens: nativeTokens.asArray(Int32.self), guidedTokens: guidedTokens.asArray(Int32.self)
            )
        } catch .nonFiniteLogits(let stage) {
            return reject(turn.turnID, stage == "native" ? .nonFiniteNativeLogits : .nonFiniteGuidedLogits)
        } catch .controlTokenParityMismatch {
            return reject(turn.turnID, .controlTokenParityMismatch)
        } catch { return reject(turn.turnID, .emptyLogits) }
    }

    private static func reject(_ id: String, _ reason: SteerDistillTurnRejection) -> SteerDistillTurnVerdict {
        SteerDistillTurnVerdict(turnID: id, eligible: false, rejection: reason)
    }

    public static func evaluateBatch(
        runID: String, turns: [SteerDistillPrelabelTurn],
        controlTokenIDs: Set<Int32>, signingKey: Curve25519.Signing.PrivateKey? = nil
    ) throws(SteerDistillError) -> SteerDistillPrelabelDecision {
        var verdicts: [SteerDistillTurnVerdict] = []
        verdicts.reserveCapacity(turns.count)
        var rejectionCounts: [String: Int] = [:]
        var eligibleCount = 0
        for turn in turns {
            let verdict = evaluateTurn(turn, controlTokenIDs: controlTokenIDs)
            verdicts.append(verdict)
            if verdict.eligible { eligibleCount += 1 }
            else if let rejection = verdict.rejection { rejectionCounts[rejection.rawValue, default: 0] += 1 }
        }
        guard eligibleCount > 0 else {
            let reason = turns.isEmpty ? "zero_candidate_turns" : "zero_eligible_steered_corrections"
            let receipt = try SteerDistillFallbackReceipt.signed(
                runID: runID, totalTurns: turns.count, rejectionCounts: rejectionCounts, reason: reason, signingKey: signingKey
            )
            return SteerDistillPrelabelDecision(
                mode: .aOnlyFallback, armBAllowed: false, eligibleCorrections: 0, verdicts: verdicts, fallbackReceipt: receipt
            )
        }
        return SteerDistillPrelabelDecision(
            mode: .armBSteerDistill, armBAllowed: true, eligibleCorrections: eligibleCount, verdicts: verdicts, fallbackReceipt: nil
        )
    }

    private static func classifyVerifiedTokens(
        turn: SteerDistillPrelabelTurn, nativeTokens: [Int32], guidedTokens: [Int32]
    ) -> SteerDistillTurnVerdict {
        let rejection: SteerDistillTurnRejection? = if turn.native.verifiedCorrect { .nativeAlreadyCorrect }
            else if !turn.guided.verifiedCorrect { .guidedNotVerifiedCorrect }
            else if nativeTokens == guidedTokens { .noArgMaxDivergence }
            else { nil }
        return SteerDistillTurnVerdict(
            turnID: turn.turnID, eligible: rejection == nil, rejection: rejection,
            nativeArgMaxTokens: nativeTokens, guidedArgMaxTokens: guidedTokens
        )
    }
}

public enum SteerDistillUncorrectedMode: String, Sendable, Equatable, Codable, CaseIterable {
    case goldCE, retentionKL, goldCEPlusRetentionKL
}

public struct SteerDistillLossConfig: Sendable, Equatable, Codable {
    public var fklWeight, ceWeight, retentionKLWeight: Float
    public var uncorrectedMode: SteerDistillUncorrectedMode
    public init(
        fklWeight: Float = 1.0, ceWeight: Float = 1.0,
        retentionKLWeight: Float = 1.0, uncorrectedMode: SteerDistillUncorrectedMode = .goldCE
    ) {
        (self.fklWeight, self.ceWeight, self.retentionKLWeight, self.uncorrectedMode) = (
            fklWeight, ceWeight, retentionKLWeight, uncorrectedMode
        )
    }

    public func validate() throws(SteerDistillError) {
        guard fklWeight.isFinite, fklWeight >= 0, ceWeight.isFinite, ceWeight >= 0,
              retentionKLWeight.isFinite, retentionKLWeight >= 0 else {
            throw .invalidConfiguration(details: "branch loss weights must be finite and >= 0")
        }
    }
}

public struct SteerDistillMasks {
    public let assistantMask, steeredMask, ceMask: MLXArray
    public init(assistantMask: MLXArray, steeredMask: MLXArray, ceMask: MLXArray) {
        (self.assistantMask, self.steeredMask, self.ceMask) = (assistantMask, steeredMask, ceMask)
    }

    public static func assistantSpanMask(
        sequenceLength: Int, assistantStart: Int, terminatorIndex: Int
    ) throws(SteerDistillError) -> [Float] {
        guard sequenceLength > 0, assistantStart >= 0, assistantStart <= terminatorIndex, terminatorIndex < sequenceLength else {
            throw .invalidConfiguration(details: "assistant span requires 0 <= assistantStart <= terminatorIndex < sequenceLength")
        }
        var mask = Array(repeating: Float(0), count: sequenceLength)
        for idx in assistantStart ... terminatorIndex { mask[idx] = 1.0 }
        return mask
    }
}

public struct SteerDistillTeacherLogits {
    public let steeredLogits, referenceLogits: MLXArray?
    public init(steeredLogits: MLXArray? = nil, referenceLogits: MLXArray? = nil) {
        (self.steeredLogits, self.referenceLogits) = (steeredLogits, referenceLogits)
    }
}

public struct SteerDistillBatch {
    public let inputs, targets: MLXArray
    public let masks: SteerDistillMasks
    public let teachers: SteerDistillTeacherLogits
    public let prelabelDecision: SteerDistillPrelabelDecision?
    public init(
        inputs: MLXArray, targets: MLXArray, masks: SteerDistillMasks,
        teachers: SteerDistillTeacherLogits = .init(), prelabelDecision: SteerDistillPrelabelDecision? = nil
    ) {
        (self.inputs, self.targets, self.masks, self.teachers, self.prelabelDecision) = (
            inputs, targets, masks, teachers, prelabelDecision
        )
    }
}

public struct SteerDistillTokenCounts: Sendable, Equatable { public let fkl, ce, retention: Int }

public struct SteerDistillLossTensors {
    public let fklLoss, ceLoss, retentionKLLoss, totalLoss: MLXArray
    public let fklTurnsUsed, fklTokenCount, ceTokenCount, retentionTokenCount, allTargetsInBounds: MLXArray
}

public struct SteerDistillStepResult {
    public let fklLoss, ceLoss, retentionKLLoss, totalLoss: Float
    public let fklTurnsUsed: Int
    public let tokenCounts: SteerDistillTokenCounts
    public let gradients: ModuleParameters
    public let didApplyOptimizerUpdate, hasFiniteGradients: Bool
}

public enum MLXSteerDistillLoss {
    public static func fullVocabForwardKL(steeredLogits: MLXArray, studentLogits: MLXArray) -> MLXArray {
        let lp = MLXNN.logSoftmax(stopGradient(steeredLogits).asType(.float32), axis: -1)
        let lq = MLXNN.logSoftmax(studentLogits.asType(.float32), axis: -1)
        let (p, zero) = (MLX.exp(lp), MLXArray(Float(0), dtype: .float32))
        let pIsZero = (p .== zero) .&& MLX.logicalNot(MLX.isNaN(lp)) .&& MLX.logicalNot(MLX.isNaN(lq))
        return MLX.where(pIsZero, zero, MLX.where(pIsZero, zero, p) * MLX.where(pIsZero, zero, lp - lq)).sum(axis: -1)
    }

    public static func maskedForwardKL(
        teacherLogits: MLXArray, studentLogits: MLXArray, activeMask: MLXArray
    ) -> (loss: MLXArray, activeCount: MLXArray) {
        maskedBranchMean(perToken: fullVocabForwardKL(steeredLogits: teacherLogits, studentLogits: studentLogits), weights: activeMask)
    }

    public static func maskedCrossEntropy(
        studentLogits: MLXArray, targets: MLXArray, activeMask: MLXArray
    ) -> (loss: MLXArray, activeCount: MLXArray, allTargetsInBounds: MLXArray) {
        let studentF32 = studentLogits.asType(.float32)
        let active = activeMask.asType(.float32) .> MLXArray(Float(0), dtype: .float32)
        let rawTargets = targets.dtype.isInteger ? targets.asType(.int32) : MLXArray.zeros(targets.shape, dtype: .int32)
        let exact = targets.dtype.isInteger ? rawTargets.asType(targets.dtype) .== targets : MLXArray(false)
        let limit = MLXArray(Int32(clamping: studentF32.dim(-1)))
        let inBounds = exact .&& (rawTargets .>= MLXArray(Int32(0))) .&& (rawTargets .< limit)
        let safeTargets = MLX.where(active .&& inBounds, rawTargets, MLXArray(Int32(0)))
        let perToken = MLXNN.crossEntropy(logits: studentF32, targets: safeTargets, reduction: .none).asType(.float32)
        let reduced = maskedBranchMean(perToken: perToken, weights: activeMask)
        return (reduced.loss, reduced.activeCount, MLX.all(MLX.logicalNot(active) .|| inBounds))
    }

    public static func compute(
        studentLogits: MLXArray, targets: MLXArray, masks: SteerDistillMasks,
        teachers: SteerDistillTeacherLogits, config: SteerDistillLossConfig = .init()
    ) -> SteerDistillLossTensors {
        let (zero, zeroInt) = (MLXArray(Float(0), dtype: .float32), MLXArray(Int32(0)))
        let (aW, sW, cW) = (stopGradient(masks.assistantMask).asType(.float32), stopGradient(masks.steeredMask).asType(.float32), stopGradient(masks.ceMask).asType(.float32))
        let (fklActive, ceActive) = ((aW .> zero) .&& (sW .> zero), (aW .> zero) .&& (cW .> zero))
        let (effSteered, effCE) = (MLX.where(fklActive, aW * sW, zero), MLX.where(ceActive, aW * cW, zero))
        let fkl = teachers.steeredLogits.map { maskedForwardKL(teacherLogits: $0, studentLogits: studentLogits, activeMask: effSteered) }
            ?? (loss: zero, activeCount: zeroInt)
        let ce = config.uncorrectedMode != .retentionKL
            ? maskedCrossEntropy(studentLogits: studentLogits, targets: targets, activeMask: effCE)
            : (loss: zero, activeCount: zeroInt, allTargetsInBounds: MLXArray(true))
        let ret = (config.uncorrectedMode != .goldCE ? teachers.referenceLogits : nil)
            .map { maskedForwardKL(teacherLogits: $0, studentLogits: studentLogits, activeMask: effCE) }
            ?? (loss: zero, activeCount: zeroInt)
        let fklTurns = teachers.steeredLogits != nil
            ? (fklActive.ndim >= 2 ? MLX.any(fklActive, axis: -1) : MLX.any(fklActive)).asType(.int32).sum() : zeroInt
        let total = MLXArray(config.fklWeight, dtype: .float32) * fkl.loss + MLXArray(config.ceWeight, dtype: .float32) * ce.loss + MLXArray(config.retentionKLWeight, dtype: .float32) * ret.loss
        return SteerDistillLossTensors(
            fklLoss: fkl.loss, ceLoss: ce.loss, retentionKLLoss: ret.loss, totalLoss: total,
            fklTurnsUsed: fklTurns, fklTokenCount: fkl.activeCount, ceTokenCount: ce.activeCount,
            retentionTokenCount: ret.activeCount, allTargetsInBounds: ce.allTargetsInBounds
        )
    }

    private static func maskedBranchMean(perToken: MLXArray, weights: MLXArray) -> (loss: MLXArray, activeCount: MLXArray) {
        let (w, zero) = (weights.asType(.float32), MLXArray(Float(0), dtype: .float32))
        let active = w .> zero
        let activeW = MLX.where(active, w, zero)
        let denom = activeW.sum()
        let hasActive = denom .> zero
        let safeDenom = MLX.where(hasActive, denom, MLXArray(Float(1), dtype: .float32))
        return (MLX.where(hasActive, MLX.where(active, perToken * activeW, zero).sum() / safeDenom, zero), active.asType(.int32).sum())
    }
}

extension MLXSteerDistillLoss {
    static func validateBatch(
        _ batch: SteerDistillBatch, config: SteerDistillLossConfig
    ) throws(SteerDistillError) -> (batchSize: Int, seqLen: Int, expectedVocab: Int?) {
        try config.validate()
        if let decision = batch.prelabelDecision { try decision.requireArmBAllowed() }
        guard batch.targets.ndim == 2 else { throw .shapeMismatch(expected: "2D [B, T] targets", actual: "\(batch.targets.shape)") }
        let (batchSize, seqLen) = (batch.targets.dim(0), batch.targets.dim(1))
        guard batchSize > 0, seqLen > 0 else { throw .emptyInput(context: "targets") }
        guard batch.inputs.ndim >= 2, batch.inputs.dim(0) == batchSize, batch.inputs.dim(1) == seqLen else {
            throw .shapeMismatch(expected: "[\(batchSize), \(seqLen), ...] inputs", actual: "\(batch.inputs.shape)")
        }
        let flags = try validateMasks(batch.masks, expectedShape: [batchSize, seqLen])
        let vocab = try validateTeachers(
            batch.teachers, dims: (batchSize, seqLen),
            needsSteered: flags.hasFKL, needsReference: flags.hasCE && config.uncorrectedMode != .goldCE
        )
        return (batchSize, seqLen, vocab)
    }

    private static func validateMasks(
        _ masks: SteerDistillMasks, expectedShape: [Int]
    ) throws(SteerDistillError) -> (hasFKL: Bool, hasCE: Bool) {
        let zero = MLXArray(Float(0), dtype: .float32)
        for (name, mask) in [("assistantMask", masks.assistantMask), ("steeredMask", masks.steeredMask), ("ceMask", masks.ceMask)] {
            guard mask.shape == expectedShape else { throw .shapeMismatch(expected: "\(expectedShape) \(name)", actual: "\(mask.shape)") }
            let f32 = mask.asType(.float32)
            let ok = MLX.all(MLX.isFinite(f32) .&& (f32 .>= zero))
            eval(ok)
            guard ok.item(Bool.self) else { throw .invalidConfiguration(details: "\(name) must be finite and >= 0") }
        }
        let aActive = masks.assistantMask.asType(.float32) .> zero
        let (fActive, cActive) = (aActive .&& (masks.steeredMask.asType(.float32) .> zero), aActive .&& (masks.ceMask.asType(.float32) .> zero))
        let (overlap, hasFKL, hasCE) = (MLX.any(fActive .&& cActive), MLX.any(fActive), MLX.any(cActive))
        eval(overlap, hasFKL, hasCE)
        guard !overlap.item(Bool.self) else { throw .invalidConfiguration(details: "steeredMask and ceMask must be disjoint") }
        return (hasFKL.item(Bool.self), hasCE.item(Bool.self))
    }

    private static func validateTeachers(
        _ teachers: SteerDistillTeacherLogits, dims: (batchSize: Int, seqLen: Int), needsSteered: Bool, needsReference: Bool
    ) throws(SteerDistillError) -> Int? {
        var vocab: Int?
        if let steered = teachers.steeredLogits { vocab = try validateTeacherTensor(steered, dims: dims, stage: "steered_teacher") }
        else if needsSteered { throw .invalidConfiguration(details: "steeredLogits required when steeredMask is active") }
        if let reference = teachers.referenceLogits {
            let refVocab = try validateTeacherTensor(reference, dims: dims, stage: "reference_teacher")
            if let existing = vocab, existing != refVocab { throw .shapeMismatch(expected: "vocab \(existing)", actual: "vocab \(refVocab)") }
            vocab = refVocab
        } else if needsReference { throw .invalidConfiguration(details: "referenceLogits required for retentionKL mode") }
        return vocab
    }

    private static func validateTeacherTensor(
        _ tensor: MLXArray, dims: (batchSize: Int, seqLen: Int), stage: String
    ) throws(SteerDistillError) -> Int {
        guard tensor.ndim == 3, tensor.dim(0) == dims.batchSize, tensor.dim(1) == dims.seqLen, tensor.dim(2) > 0 else {
            throw .shapeMismatch(expected: "[\(dims.batchSize), \(dims.seqLen), V>0] \(stage)", actual: "\(tensor.shape)")
        }
        let finiteFlag = MLX.all(MLX.isFinite(tensor.asType(.float32)))
        eval(finiteFlag)
        guard finiteFlag.item(Bool.self) else { throw .nonFiniteLogits(stage: stage) }
        return tensor.dim(2)
    }
}

private struct PackedSteerDistillArrays {
    let arrays: [MLXArray]
    let steeredIdx, refIdx: Int?
}

public enum SteerDistillStepRunner {
    public static func runStep<Model: Module>(
        model: Model, batch: SteerDistillBatch, config: SteerDistillLossConfig = .init(),
        optimizer: (any Optimizer)? = nil, forwardLogits: @escaping SteerDistillForwardFn<Model>
    ) throws(SteerDistillError) -> SteerDistillStepResult {
        let validated = try MLXSteerDistillLoss.validateBatch(batch, config: config)
        return try withTypedTrainingMode(model) { () throws(SteerDistillError) -> SteerDistillStepResult in
            eval(model)
            let packed = packStepArrays(batch)
            var shapeFailure: String?
            let stepFn = valueAndGrad(model: model) { mod, args in
                let logits = forwardLogits(mod, args[0])
                if let failure = checkLogitsShape(logits, validated: validated) {
                    shapeFailure = failure
                    let (z, zi) = (MLXArray(Float(0), dtype: .float32), MLXArray(Int32(0)))
                    return [z, z, z, z, zi, zi, zi, zi, MLXArray(true), MLXArray(true)]
                }
                return tracedStepOutputs(logits: logits, args: args, packed: packed, config: config)
            }
            let (values, gradients) = stepFn(model, packed.arrays)
            if let shapeFailure { throw .shapeMismatch(expected: "[\(validated.batchSize), \(validated.seqLen), V>0]", actual: shapeFailure) }
            return try finalizeStep(model: model, values: values, gradients: gradients, optimizer: optimizer, config: config)
        }
    }

    public static func runLanguageModelStep(
        model: any LanguageModel, batch: SteerDistillBatch,
        config: SteerDistillLossConfig = .init(), optimizer: (any Optimizer)? = nil, padTokenId: Int32 = 0
    ) throws(SteerDistillError) -> SteerDistillStepResult {
        guard batch.inputs.ndim == 2 else { throw .shapeMismatch(expected: "2D [B, T] token inputs", actual: "\(batch.inputs.shape)") }
        let seqLen = batch.inputs.dim(1)
        let alignment = (model as? PHOTONModel)?.compressionRatio ?? 1
        let padded: MLXArray
        do { padded = try Frontier2027DistillationMLX.padSequences(batch.inputs, alignment: alignment, padTokenId: padTokenId).padded }
        catch { throw .shapeMismatch(expected: "valid aligned sequence width", actual: "\(seqLen)") }
        eval(padded)
        let width = padded.dim(1)
        return try runStep(model: model as Module, batch: batch, config: config, optimizer: optimizer) { _, _ in
            let full = (model as? PHOTONModel)?.forward(padded, cache: nil, mode: .hierGen) ?? model(padded, cache: nil)
            return width > seqLen ? full[0..., 0 ..< seqLen, 0...] : full
        }
    }

    private static func finalizeStep(
        model: Module, values: [MLXArray], gradients: ModuleParameters,
        optimizer: (any Optimizer)?, config: SteerDistillLossConfig
    ) throws(SteerDistillError) -> SteerDistillStepResult {
        let flatGrads = gradients.flattened()
        let finiteFlags = flatGrads.map { MLX.all(MLX.isFinite($0.1.asType(.float32))) }
        eval(values + flatGrads.map(\.1) + finiteFlags)
        guard values[8].item(Bool.self) else { throw .nonFiniteLogits(stage: "student_forward") }
        guard values[9].item(Bool.self) else { throw .invalidConfiguration(details: "active target token id out of vocabulary range") }
        let (total, fkl, ce, ret) = (values[0].item(Float.self), values[1].item(Float.self), values[2].item(Float.self), values[3].item(Float.self))
        guard total.isFinite, fkl.isFinite, ce.isFinite, ret.isFinite else { throw .nonFiniteLoss(stage: "step_breakdown") }
        let nonFiniteKeys = zip(flatGrads, finiteFlags).compactMap { $0.1.item(Bool.self) ? nil : $0.0.0 }.sorted()
        guard nonFiniteKeys.isEmpty else { throw .nonFiniteGradients(parameterKeys: nonFiniteKeys) }
        let counts = SteerDistillTokenCounts(
            fkl: Int(values[5].item(Int32.self)), ce: Int(values[6].item(Int32.self)), retention: Int(values[7].item(Int32.self))
        )
        let supervised = (counts.fkl > 0 && config.fklWeight > 0) || (counts.ce > 0 && config.ceWeight > 0)
            || (counts.retention > 0 && config.retentionKLWeight > 0)
        var didUpdate = false
        if let optimizer, supervised, !flatGrads.isEmpty {
            optimizer.update(model: model, gradients: gradients)
            eval(model, optimizer)
            didUpdate = true
        }
        return SteerDistillStepResult(
            fklLoss: fkl, ceLoss: ce, retentionKLLoss: ret, totalLoss: total,
            fklTurnsUsed: Int(values[4].item(Int32.self)), tokenCounts: counts,
            gradients: gradients, didApplyOptimizerUpdate: didUpdate, hasFiniteGradients: true
        )
    }
}

extension SteerDistillStepRunner {
    private static func packStepArrays(_ batch: SteerDistillBatch) -> PackedSteerDistillArrays {
        var arrays: [MLXArray] = [batch.inputs, batch.targets, batch.masks.assistantMask, batch.masks.steeredMask, batch.masks.ceMask]
        var (steeredIdx, refIdx): (Int?, Int?) = (nil, nil)
        if let s = batch.teachers.steeredLogits { steeredIdx = arrays.count; arrays.append(stopGradient(s)) }
        if let r = batch.teachers.referenceLogits { refIdx = arrays.count; arrays.append(stopGradient(r)) }
        return PackedSteerDistillArrays(arrays: arrays, steeredIdx: steeredIdx, refIdx: refIdx)
    }

    private static func tracedStepOutputs(
        logits: MLXArray, args: [MLXArray], packed: PackedSteerDistillArrays, config: SteerDistillLossConfig
    ) -> [MLXArray] {
        let masks = SteerDistillMasks(assistantMask: args[2], steeredMask: args[3], ceMask: args[4])
        let teachers = SteerDistillTeacherLogits(steeredLogits: packed.steeredIdx.map { args[$0] }, referenceLogits: packed.refIdx.map { args[$0] })
        let loss = MLXSteerDistillLoss.compute(studentLogits: logits, targets: args[1], masks: masks, teachers: teachers, config: config)
        return [
            loss.totalLoss, stopGradient(loss.fklLoss), stopGradient(loss.ceLoss), stopGradient(loss.retentionKLLoss),
            stopGradient(loss.fklTurnsUsed), stopGradient(loss.fklTokenCount), stopGradient(loss.ceTokenCount),
            stopGradient(loss.retentionTokenCount), stopGradient(MLX.all(MLX.isFinite(logits.asType(.float32)))),
            stopGradient(loss.allTargetsInBounds),
        ]
    }

    private static func withTypedTrainingMode<R>(_ model: Module, _ body: () throws(SteerDistillError) -> R) throws(SteerDistillError) -> R {
        let wasTraining = model.training
        model.train(true)
        defer { model.train(wasTraining) }
        return try body()
    }

    private static func checkLogitsShape(_ logits: MLXArray, validated: (batchSize: Int, seqLen: Int, expectedVocab: Int?)) -> String? {
        guard logits.ndim == 3, logits.dim(0) == validated.batchSize,
              logits.dim(1) == validated.seqLen, logits.dim(2) > 0 else { return "\(logits.shape)" }
        if let expected = validated.expectedVocab, logits.dim(2) != expected { return "vocab \(logits.dim(2)) != \(expected)" }
        return nil
    }
}
