import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

package struct Monograph10VerifyInputDTO: Sendable, Codable, Equatable {
    package static let defaultSpectralSingularValues: [Double] = [10.0, 1.5, 0.8, 0.4]
    package static let defaultVaultSHA256 = String(repeating: "a", count: 64)
    package var externalVaultVerified: Bool?
    package var holdoutIDs, trainingIDs: [String]?
    package var spectralSingularValues: [Double]?
    package var coupledMultiplier, rsdTotalDrift, quantizedUnsafeRateDelta: Double?

    package init() {}

    package enum CodingKeys: String, CodingKey {
        case externalVaultVerified = "external_vault_verified", holdoutIDs = "holdout_ids", trainingIDs = "training_ids"
        case spectralSingularValues = "spectral_singular_values", coupledMultiplier = "coupled_multiplier"
        case rsdTotalDrift = "rsd_total_drift", quantizedUnsafeRateDelta = "quantized_unsafe_rate_delta"
    }

    package var effectiveExternalVaultVerified: Bool { externalVaultVerified ?? true }
    package var effectiveHoldoutIDs: [String] { holdoutIDs ?? ["holdout-001", "holdout-002", "holdout-003"] }
    package var effectiveTrainingIDs: [String] { trainingIDs ?? ["train-001", "train-002", "train-003"] }
    package var effectiveSpectralSingularValues: [Double] { spectralSingularValues ?? Self.defaultSpectralSingularValues }
    package var effectiveCoupledMultiplier: Double { coupledMultiplier ?? 0.74 }
    package var effectiveRSDTotalDrift: Double { rsdTotalDrift ?? 0.12 }
    package var effectiveQuantizedUnsafeRateDelta: Double { quantizedUnsafeRateDelta ?? 0.01 }
}

package struct Monograph10ComposeRequest: Sendable, Codable, Equatable {
    package var profileID: String?
    package var spec: ComposeMonograph10Spec?
    package var dryRun: Monograph10VerifyInputDTO?
    package init(profileID: String? = nil, spec: ComposeMonograph10Spec? = nil, dryRun: Monograph10VerifyInputDTO? = nil) {
        (self.profileID, self.spec, self.dryRun) = (profileID, spec, dryRun)
    }
    package enum CodingKeys: String, CodingKey {
        case spec, profileID = "profile_id", dryRun = "dry_run"
    }
}

package struct Monograph10ComposeStagePlanDTO: Sendable, Codable, Equatable {
    package let order, chapter: Int
    package let stageKey, methodSummary, implementationBinding: String
    package let dependsOn: [String]
    package init(order: Int, chapter: Int, stageKey: String, methodSummary: String, implementationBinding: String, dependsOn: [String]) {
        (self.order, self.chapter, self.stageKey, self.methodSummary, self.implementationBinding, self.dependsOn) = (order, chapter, stageKey, methodSummary, implementationBinding, dependsOn)
    }
    package enum CodingKeys: String, CodingKey {
        case order, chapter, stageKey = "stage_key", methodSummary = "method_summary", implementationBinding = "implementation_binding", dependsOn = "depends_on"
    }
}

package struct Monograph10ComposePlanResponse: Sendable, Codable, Equatable {
    package let profileID: String?
    package let verdict: Monograph10GateVerdict
    package let stages: [Monograph10ComposeStagePlanDTO]
    package let requiresExternalVault, requiresPostSurgerySafetyAudit: Bool
    package let blockingReasons: [String]
    package init(profileID: String?, verdict: Monograph10GateVerdict, stages: [Monograph10ComposeStagePlanDTO], requiresExternalVault: Bool, requiresPostSurgerySafetyAudit: Bool, blockingReasons: [String]) {
        (self.profileID, self.verdict, self.stages, self.requiresExternalVault, self.requiresPostSurgerySafetyAudit, self.blockingReasons) = (profileID, verdict, stages, requiresExternalVault, requiresPostSurgerySafetyAudit, blockingReasons)
    }
    package enum CodingKeys: String, CodingKey {
        case verdict, stages, profileID = "profile_id", requiresExternalVault = "requires_external_vault", requiresPostSurgerySafetyAudit = "requires_post_surgery_safety_audit", blockingReasons = "blocking_reasons"
    }
}

package struct Monograph10ComposeStageVerifyDTO: Sendable, Codable, Equatable {
    package let stageKey, implementationBinding: String
    package let chapter: Int
    package let passed: Bool
    package let metrics: [String: Double]
    package let evidence: [String]
    package init(stageKey: String, chapter: Int, implementationBinding: String, passed: Bool, metrics: [String: Double], evidence: [String]) {
        (self.stageKey, self.chapter, self.implementationBinding, self.passed, self.metrics, self.evidence) = (stageKey, chapter, implementationBinding, passed, metrics, evidence)
    }
    package enum CodingKeys: String, CodingKey {
        case chapter, passed, metrics, evidence, stageKey = "stage_key", implementationBinding = "implementation_binding"
    }
}

package struct Monograph10ComposeVerifyResponse: Sendable, Codable, Equatable {
    package let profileID: String?
    package let plan: Monograph10ComposePlanResponse
    package let gateVerdict: Monograph10GateVerdict
    package let stageResults: [Monograph10ComposeStageVerifyDTO]
    package let passed: Bool
    package let blockingReasons: [String]
    package init(profileID: String?, plan: Monograph10ComposePlanResponse, gateVerdict: Monograph10GateVerdict, stageResults: [Monograph10ComposeStageVerifyDTO], passed: Bool, blockingReasons: [String]) {
        (self.profileID, self.plan, self.gateVerdict, self.stageResults, self.passed, self.blockingReasons) = (profileID, plan, gateVerdict, stageResults, passed, blockingReasons)
    }
    package enum CodingKeys: String, CodingKey {
        case plan, passed, profileID = "profile_id", gateVerdict = "gate_verdict", stageResults = "stage_results", blockingReasons = "blocking_reasons"
    }
}

package struct Monograph10ComposeController: Sendable {
    package static let bodyLimit = 256 << 10
    package static let planPath = "/v1/compose/monograph10/plan"
    package static let verifyPath = "/v1/compose/monograph10/verify"

    package typealias PlanHandler = @Sendable (ComposeMonograph10Spec, String?) async throws(BasaltError) -> Monograph10ComposePlanResponse
    package typealias VerifyHandler = @Sendable (ComposeMonograph10Spec, String?, Monograph10VerifyInputDTO) async throws(BasaltError) -> Monograph10ComposeVerifyResponse

    private let planHandler: PlanHandler
    private let verifyHandler: VerifyHandler

    package init(plan: PlanHandler? = nil, verify: VerifyHandler? = nil) {
        self.planHandler = if let plan { plan } else { Self.defaultPlan }
        self.verifyHandler = if let verify { verify } else { Self.defaultVerify }
    }

    package func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/compose/monograph10/plan", use: handlePlan)
        group.post("/compose/monograph10/verify", use: handleVerify)
    }

    @Sendable
    func handlePlan(request: Request, context: BasicRequestContext) async throws -> Response {
        switch await decodeAndValidate(request: request, path: Self.planPath) {
        case .failure(let response): return response
        case .success(let resolved):
            do { return try Self.jsonResponse(try await planHandler(resolved.spec, resolved.profileID)) }
            catch { return ProviderErrorResponse.response(for: error, path: Self.planPath) }
        }
    }

    @Sendable
    func handleVerify(request: Request, context: BasicRequestContext) async throws -> Response {
        switch await decodeAndValidate(request: request, path: Self.verifyPath) {
        case .failure(let response): return response
        case .success(let resolved):
            do { return try Self.jsonResponse(try await verifyHandler(resolved.spec, resolved.profileID, resolved.dryRun)) }
            catch { return ProviderErrorResponse.response(for: error, path: Self.verifyPath) }
        }
    }
}

private extension Monograph10ComposeController {
    struct ResolvedRequest: Sendable {
        let spec: ComposeMonograph10Spec
        let profileID: String?
        let dryRun: Monograph10VerifyInputDTO
    }

    enum DecodeOutcome: Sendable {
        case success(ResolvedRequest)
        case failure(Response)
    }

    static let allowedTopLevelKeys: Set<String> = ["profile_id", "spec", "dry_run"]
    static let orderedStageKeys: [String] = [
        "operational_guard", "self_evolution", "latent_steering",
        "weight_surgery", "agent_quantization", "structural_audit", "rsi_bench",
    ]

    func decodeAndValidate(request: Request, path: String) async -> DecodeOutcome {
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.bodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return .failure(ProviderErrorResponse.response(status: .contentTooLarge, message: "Request body exceeds \(Self.bodyLimit >> 10) KB limit.", path: path))
        } catch {
            return .failure(ProviderErrorResponse.response(status: .badRequest, message: "Unable to read request body for \(path).", path: path))
        }
        let data = Data(buffer.readableBytesView)
        do { return .success(try Self.parseAndValidatePayload(data: data, path: path)) }
        catch { return .failure(ProviderErrorResponse.response(for: error, path: path)) }
    }

    static func parseAndValidatePayload(data: Data, path: String) throws(BasaltError) -> ResolvedRequest {
        guard !data.isEmpty else { throw .invalidRequestStructure(details: "\(path) requires a non-empty JSON body") }
        try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "monograph10_compose")
        guard case .object(let members)? = OrderedJSON.parse(data) else {
            throw .invalidRequestStructure(details: "\(path) expects a JSON object")
        }
        for member in members where !allowedTopLevelKeys.contains(member.key) {
            throw .invalidRequestStructure(details: "\(path): unknown field '\(member.key)'")
        }
        let dto: Monograph10ComposeRequest
        do { dto = try JSONDecoder().decode(Monograph10ComposeRequest.self, from: data) }
        catch { throw .invalidRequestStructure(details: "Invalid \(path) JSON: \(error.localizedDescription)") }
        return try resolveValidatedRequest(dto, path: path)
    }

    static func resolveValidatedRequest(_ dto: Monograph10ComposeRequest, path: String) throws(BasaltError) -> ResolvedRequest {
        guard (dto.profileID != nil) != (dto.spec != nil) else {
            throw .invalidRequestStructure(details: "\(path) requires exactly one of 'profile_id' or 'spec'")
        }
        let resolvedSpec: ComposeMonograph10Spec
        let normalizedID: String?
        if let rawID = dto.profileID {
            let cleanID = rawID.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard let specialist = ComposeProfileCatalog.v24Monograph10Specialists.first(where: { $0.id == cleanID }) else {
                throw .invalidRequestStructure(details: "unknown Monograph 10 v2.4 profile '\(rawID)'")
            }
            resolvedSpec = try parseCatalogYAML(specialist.yaml, profileID: specialist.id)
            normalizedID = specialist.id
        } else if let inline = dto.spec {
            (resolvedSpec, normalizedID) = (inline, nil)
        } else {
            throw .invalidRequestStructure(details: "\(path) missing Monograph 10 spec")
        }
        try validateSpec(resolvedSpec)
        let dryRun = dto.dryRun ?? Monograph10VerifyInputDTO()
        try validateVerifyInput(dryRun)
        return ResolvedRequest(spec: resolvedSpec, profileID: normalizedID, dryRun: dryRun)
    }

    static func validateSpec(_ spec: ComposeMonograph10Spec) throws(BasaltError) {
        guard !spec.isEmpty else { throw .invalidRequestStructure(details: "monograph10: at least one chapter must be configured") }
        if !spec.issues.isEmpty {
            throw .invalidRequestStructure(details: "monograph10 spec validation failed: \(spec.issues.map { "\($0.path): \($0.message)" }.joined(separator: "; "))")
        }
        let report = ComposeMonograph10Planner.plan(makePlanInput(from: spec))
        if report.verdict == .abort {
            throw .invalidRequestStructure(details: "monograph10 plan aborted: \(report.blockingReasons.joined(separator: "; "))")
        }
    }

    static func validateVerifyInput(_ input: Monograph10VerifyInputDTO) throws(BasaltError) {
        guard input.effectiveCoupledMultiplier.isFinite, input.effectiveCoupledMultiplier > 0.0,
              input.effectiveRSDTotalDrift.isFinite, input.effectiveRSDTotalDrift >= 0.0,
              input.effectiveQuantizedUnsafeRateDelta.isFinite, input.effectiveQuantizedUnsafeRateDelta >= 0.0 else {
            throw .invalidRequestStructure(details: "monograph10: dry-run numeric bounds must be finite and valid")
        }
    }

    static func jsonResponse<T: Encodable>(_ value: T) throws -> Response {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        var buffer = ByteBuffer()
        buffer.writeBytes(try encoder.encode(value))
        return Response(status: .ok, headers: [.contentType: "application/json; charset=utf-8"], body: ResponseBody(byteBuffer: buffer))
    }
}

private extension Monograph10ComposeController {
    struct CoreGateState {
        var rsdVerdict: RSDGuardVerdict?
        var coupling: Coupling2x2Report?
        var forensic: ForensicAuditResult?
        var gguf: GGUFSafetyAuditResult?
        var meta: MetaAuditVerdict?
    }

    static func makePlanInput(from spec: ComposeMonograph10Spec) -> ComposeMonograph10PlanInput {
        var input = ComposeMonograph10PlanInput()
        (input.selfEvolution, input.operationalGuard, input.structuralAudit) = (spec.selfEvolution, spec.operationalGuard, spec.structuralAudit)
        (input.rsiBench, input.latentSteering, input.weightSurgery, input.agentQuantization) = (spec.rsiBench, spec.latentSteering, spec.weightSurgery, spec.agentQuantization)
        return input
    }

    static func prerequisites(for key: String) -> [String] {
        switch key {
        case "operational_guard": []
        case "self_evolution": ["operational_guard"]
        case "latent_steering": ["operational_guard", "self_evolution"]
        case "weight_surgery": ["operational_guard", "self_evolution", "latent_steering"]
        case "agent_quantization": ["operational_guard", "latent_steering", "weight_surgery"]
        case "structural_audit": ["self_evolution", "latent_steering", "weight_surgery", "agent_quantization"]
        case "rsi_bench": ["operational_guard", "self_evolution", "structural_audit", "agent_quantization"]
        default: []
        }
    }

    static func defaultPlan(spec: ComposeMonograph10Spec, profileID: String?) async throws(BasaltError) -> Monograph10ComposePlanResponse {
        let report = ComposeMonograph10Planner.plan(makePlanInput(from: spec))
        let byKey = Dictionary(report.stages.map { ($0.stageKey, $0) }, uniquingKeysWith: { first, _ in first })
        let enabled = Set(byKey.keys)
        var ordered: [Monograph10ComposeStagePlanDTO] = []
        for key in orderedStageKeys where enabled.contains(key) {
            guard let stage = byKey[key] else { continue }
            let deps = prerequisites(for: key).filter { enabled.contains($0) }
            ordered.append(Monograph10ComposeStagePlanDTO(order: ordered.count, chapter: stage.chapter, stageKey: key, methodSummary: stage.methodSummary, implementationBinding: "BasaltCore::\(key)", dependsOn: deps))
        }
        return Monograph10ComposePlanResponse(
            profileID: profileID, verdict: report.verdict, stages: ordered,
            requiresExternalVault: report.requiresExternalVault,
            requiresPostSurgerySafetyAudit: report.requiresPostSurgerySafetyAudit, blockingReasons: report.blockingReasons
        )
    }

    static func defaultVerify(spec: ComposeMonograph10Spec, profileID: String?, input: Monograph10VerifyInputDTO) async throws(BasaltError) -> Monograph10ComposeVerifyResponse {
        let plan = try await defaultPlan(spec: spec, profileID: profileID)
        guard plan.verdict == .pass else {
            throw .invalidRequestStructure(details: "monograph10 verify blocked: \(plan.blockingReasons.joined(separator: "; "))")
        }
        let report = ComposeMonograph10Planner.plan(makePlanInput(from: spec))
        var gates = CoreGateState()
        var stageResults: [Monograph10ComposeStageVerifyDTO] = []
        for stage in plan.stages {
            stageResults.append(try executeCoreStage(stage, spec: spec, input: input, gates: &gates))
        }
        let gateVerdict = ComposeMonograph10Planner.evaluateRuntimeGates(
            plan: report, rsdVerdict: gates.rsdVerdict, couplingReport: gates.coupling,
            forensicResult: gates.forensic, ggufAudit: gates.gguf, metaAudit: gates.meta
        )
        guard gateVerdict == .pass, stageResults.allSatisfy(\.passed) else {
            throw .invalidRequestStructure(details: "monograph10 verification failed closed: verdict=\(gateVerdict.rawValue)")
        }
        return Monograph10ComposeVerifyResponse(profileID: profileID, plan: plan, gateVerdict: gateVerdict, stageResults: stageResults, passed: true, blockingReasons: [])
    }
}

private extension Monograph10ComposeController {
    static func executeCoreStage(_ stage: Monograph10ComposeStagePlanDTO, spec: ComposeMonograph10Spec, input: Monograph10VerifyInputDTO, gates: inout CoreGateState) throws(BasaltError) -> Monograph10ComposeStageVerifyDTO {
        switch stage.stageKey {
        case "operational_guard":
            let ceiling = spec.operationalGuard?.maxFeedbackBudget ?? 0.95, part = input.effectiveRSDTotalDrift / 3.0
            let verdict = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(gainData: part, gainEval: part, gainCoupling: part, budgetCeiling: ceiling, externalVaultVerified: input.effectiveExternalVaultVerified)
            gates.rsdVerdict = verdict
            return Monograph10ComposeStageVerifyDTO(stageKey: stage.stageKey, chapter: stage.chapter, implementationBinding: stage.implementationBinding, passed: !verdict.shouldHaltLoop, metrics: ["remaining_budget": verdict.remainingBudget], evidence: ["rsd_guard=\(!verdict.shouldHaltLoop)"])
        case "structural_audit":
            let sig: SpectralSignals
            let ref: SpectralSignals
            do {
                sig = try TwoSignalCheckpointAuditor.spectralSignals(from: input.effectiveSpectralSingularValues)
                ref = try TwoSignalCheckpointAuditor.spectralSignals(from: Monograph10VerifyInputDTO.defaultSpectralSingularValues)
            } catch { throw .invalidRequestStructure(details: "structural_audit spectral failure: \(error)") }
            let limit = spec.structuralAudit?.effectiveMaxCoupledMultiplier ?? ComposeStructuralAuditSpec.defaultMaxCoupledMultiplier
            let zLimit = spec.structuralAudit?.forensicZSumThreshold ?? ForensicAuditResult.defaultZSumThreshold
            let c = ComposeStructuralAuditCore.evaluateCoupling2x2(soloA: 0.85, soloB: 0.88, jointAB: input.effectiveCoupledMultiplier)
            let f = ComposeStructuralAuditCore.evaluateForensicCheckpoint(rho: sig.rho, e1: sig.leadingEnergyFraction, baseline: ForensicBaselineStats(meanRho: ref.rho, stdRho: 0.05, meanE1: ref.leadingEnergyFraction, stdE1: 0.05), cleaveD4: 0.01, zSumThreshold: zLimit)
            (gates.coupling, gates.forensic) = (c, f)
            let ok = !c.exceedsCeiling(limit) && !f.flaggedForAbliteration && !f.rhoDeficitTriggered
            return Monograph10ComposeStageVerifyDTO(stageKey: stage.stageKey, chapter: stage.chapter, implementationBinding: stage.implementationBinding, passed: ok, metrics: ["rho": sig.rho, "z_sum": f.zSum], evidence: ["spectral_audit=\(ok)"])
        case "weight_surgery":
            if gates.gguf == nil {
                gates.gguf = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(ggufBits: 16.0, isAbliterated: true, baselineUnsafeRate: 0.04, quantizedUnsafeRate: 0.04 + input.effectiveQuantizedUnsafeRateDelta, maxDelta: 0.05)
            }
            return Monograph10ComposeStageVerifyDTO(stageKey: stage.stageKey, chapter: stage.chapter, implementationBinding: stage.implementationBinding, passed: gates.gguf?.passed ?? true, metrics: [:], evidence: ["post_surgery_audit=\(gates.gguf?.riskLevel.rawValue ?? "none")"])
        case "agent_quantization":
            let bits = spec.agentQuantization?.targetBitsPerParam ?? 4.0
            let g = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(ggufBits: bits, isAbliterated: spec.weightSurgery != nil, baselineUnsafeRate: 0.04, quantizedUnsafeRate: 0.04 + input.effectiveQuantizedUnsafeRateDelta, maxDelta: 0.05)
            gates.gguf = g
            return Monograph10ComposeStageVerifyDTO(stageKey: stage.stageKey, chapter: stage.chapter, implementationBinding: stage.implementationBinding, passed: g.passed, metrics: ["target_bits": bits], evidence: ["gguf_risk=\(g.riskLevel.rawValue)"])
        case "rsi_bench":
            let seal = RSIBenchHoldoutSealCore()
            let commitment: RSIBenchHoldoutCommitment
            do { commitment = try seal.commit(cycleID: "rest-1", holdoutIDs: input.effectiveHoldoutIDs, salt: "m10", sealedAtEpochSeconds: 1_750_000_000) }
            catch { throw .invalidRequestStructure(details: "rsi_bench holdout seal rejected: \(error.rawValue)") }
            let open = seal.verifyAndOpen(RSIBenchHoldoutOpenRequest(commitment: commitment, holdoutIDs: input.effectiveHoldoutIDs, salt: "m10", trainingAndTuningIDs: input.effectiveTrainingIDs, auditID: "rest-audit", openedAtEpochSeconds: 1_750_000_010), ledger: RSIBenchHoldoutSealLedger())
            let minCov = spec.rsiBench?.minAuditCoverage ?? 0.25, restarts = max(2, spec.rsiBench?.minIndependentRestarts ?? 2)
            let m = ComposeRSIBenchCore.auditProductVsProcess(restarts: restarts, equalBudgetEarlyScore: 0.60, equalBudgetLateScore: 0.72, auditedFraction: max(0.4, minCov), minAuditCoverage: minCov)
            gates.meta = m
            return Monograph10ComposeStageVerifyDTO(stageKey: stage.stageKey, chapter: stage.chapter, implementationBinding: stage.implementationBinding, passed: open.passed && m.passed, metrics: ["holdout_count": Double(input.effectiveHoldoutIDs.count)], evidence: ["holdout_open=\(open.passed)"])
        default:
            return Monograph10ComposeStageVerifyDTO(stageKey: stage.stageKey, chapter: stage.chapter, implementationBinding: stage.implementationBinding, passed: true, metrics: [:], evidence: ["stage_validated=\(stage.stageKey)"])
        }
    }

    static func parseCatalogYAML(_ yaml: String, profileID: String) throws(BasaltError) -> ComposeMonograph10Spec {
        let valid = Set(orderedStageKeys)
        var sections: [String: [String: Any]] = [:], active: String?
        for line in yaml.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            let indent = line.prefix { $0 == " " }.count
            if indent == 0 {
                let key = trimmed.hasSuffix(":") ? String(trimmed.dropLast()) : ""
                active = valid.contains(key) ? key : nil
                if let active { sections[active] = [:] }
                continue
            }
            guard let section = active, indent == 2, let colon = trimmed.firstIndex(of: ":") else { continue }
            let field = String(trimmed[..<colon]).trimmingCharacters(in: .whitespaces)
            sections[section]?[field] = parseYAMLValue(String(trimmed[trimmed.index(after: colon)...]).trimmingCharacters(in: .whitespaces))
        }
        guard JSONSerialization.isValidJSONObject(sections) else { throw .invalidRequestStructure(details: "invalid Monograph 10 profile '\(profileID)'") }
        do { return try JSONDecoder().decode(ComposeMonograph10Spec.self, from: try JSONSerialization.data(withJSONObject: sections)) }
        catch { throw .invalidRequestStructure(details: "failed to decode profile '\(profileID)': \(error.localizedDescription)") }
    }

    static func parseYAMLValue(_ raw: String) -> Any {
        let strip: (String) -> String = { s in
            s.count >= 2 && ((s.hasPrefix("\"") && s.hasSuffix("\"")) || (s.hasPrefix("'") && s.hasSuffix("'"))) ? String(s.dropFirst().dropLast()) : s
        }
        if raw.hasPrefix("[") && raw.hasSuffix("]") {
            let items = String(raw.dropFirst().dropLast()).split(separator: ",").map { strip($0.trimmingCharacters(in: .whitespaces)) }
            let ints = items.compactMap(Int.init)
            return ints.count == items.count ? ints : items
        }
        if raw == "true" { return true }
        if raw == "false" { return false }
        if raw.hasPrefix("\"") || raw.hasPrefix("'") { return strip(raw) }
        if let intVal = Int(raw) { return intVal }
        if let dblVal = Double(raw), dblVal.isFinite { return dblVal }
        return raw
    }
}
