import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

package enum SimReadyInspectInputMode: String, Sendable, Codable, Equatable, CaseIterable {
    case path, inline, manifest
}

package struct SimReadyInspectRequest: Sendable, Codable, Equatable {
    package var assetID: String?
    package var baseUSDAPath, physicsUSDAPath, newtonUSDAPath, metadataJSONPath: String?
    package var baseUSDA, physicsUSDA, newtonUSDA, metadataJSON: String?
    package var manifest: SimReadySceneManifest?
    package var pose: SimReadyArticulationPose?

    enum CodingKeys: String, CodingKey {
        case assetID = "asset_id", baseUSDAPath = "base_usda_path", physicsUSDAPath = "physics_usda_path"
        case newtonUSDAPath = "newton_usda_path", metadataJSONPath = "metadata_json_path"
        case baseUSDA = "base_usda", physicsUSDA = "physics_usda", newtonUSDA = "newton_usda"
        case metadataJSON = "metadata_json", manifest, pose
    }

    package init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }
}

package struct SimReadyInspectResponse: Sendable, Codable, Equatable {
    package let assetID: String
    package let inputMode: SimReadyInspectInputMode
    package let upAxis: SimReadyUpAxis
    package let metersPerUnit, scaleFactorToMM, totalMassKg: Double
    package let partCount, jointCount, scultaJSONBytes: Int
    package let scultaSource: String
    package let partToPrim: [String: String]
    package let sourceFileBytes: [String: Int]

    enum CodingKeys: String, CodingKey {
        case assetID = "asset_id", inputMode = "input_mode", upAxis = "up_axis"
        case metersPerUnit = "meters_per_unit", partCount = "part_count", jointCount = "joint_count"
        case scaleFactorToMM = "scale_factor_to_mm", totalMassKg = "total_mass_kg"
        case scultaSource = "sculta_source", scultaJSONBytes = "sculta_json_bytes"
        case partToPrim = "part_to_prim", sourceFileBytes = "source_file_bytes"
    }
}

package enum WorldJEPAActionMode: String, Sendable, Codable, Equatable, CaseIterable {
    case continuous, discrete
}

package struct WorldJEPAStepRequest: Sendable, Codable, Equatable {
    package var currentLatent: [Double]
    package var previousLatent, goalLatent, action: [Double]?
    package var candidateActions: [[Double]]?
    package var actionMode: WorldJEPAActionMode?
    package var actionBound, stepScale, cosineEnergyWeight: Double?
    package var cosineThreshold, actionSurpriseThreshold, emaMomentum, smoothL1Beta: Double?

    enum CodingKeys: String, CodingKey {
        case currentLatent = "current_latent", previousLatent = "previous_latent", goalLatent = "goal_latent"
        case action, candidateActions = "candidate_actions", actionMode = "action_mode"
        case actionBound = "action_bound", stepScale = "step_scale", cosineEnergyWeight = "cosine_energy_weight"
        case cosineThreshold = "cosine_threshold", actionSurpriseThreshold = "action_surprise_threshold"
        case emaMomentum = "ema_momentum", smoothL1Beta = "smooth_l1_beta"
    }

    package init(currentLatent: [Double], _ configure: (inout Self) -> Void = { _ in }) {
        self.currentLatent = currentLatent
        configure(&self)
    }
}

package struct WorldJEPAStepResponse: Sendable, Codable, Equatable {
    package let selectedActionIndex, latentDim, actionDim: Int
    package let projectedAction, predictedLatent, candidateEnergies: [Double]
    package let emaLatent: [Double]?
    package let selectedEnergy, smoothL1ToGoal: Double?
    package let selectiveDecoding: SelectiveDecodingDecision
    package let actionMode: WorldJEPAActionMode

    enum CodingKeys: String, CodingKey {
        case selectedActionIndex = "selected_action_index", projectedAction = "projected_action"
        case predictedLatent = "predicted_latent", emaLatent = "ema_latent"
        case candidateEnergies = "candidate_energies", selectedEnergy = "selected_energy"
        case smoothL1ToGoal = "smooth_l1_to_goal", selectiveDecoding = "selective_decoding"
        case latentDim = "latent_dim", actionDim = "action_dim", actionMode = "action_mode"
    }
}

package enum CutsceneGateDecisionKind: String, Sendable, Codable, Equatable, CaseIterable {
    case accept, retry
    case rejectExhausted = "reject_exhausted"
}

package struct CutsceneGateRequest: Sendable, Codable, Equatable {
    package var baseSeed: UInt64?
    package var policy: CutsceneMotionGatePolicy?
    package var oceanMAESamples: [Double]?
    package var frames: [[Double]]?
    package var frameWidth, frameHeight: Int?
    package var mastering: CutsceneMasteringTileConfig?

    enum CodingKeys: String, CodingKey {
        case baseSeed = "base_seed", policy, oceanMAESamples = "ocean_mae_samples"
        case frames, frameWidth = "frame_width", frameHeight = "frame_height", mastering
    }

    package init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }
}

package struct CutsceneGateResponse: Sendable, Codable, Equatable {
    package let decision: CutsceneGateDecisionKind
    package let accepted, masteringFullCoverage: Bool
    package let attempts: [CutsceneMotionLivenessAttempt]
    package let bestHealthy: CutsceneMotionLivenessAttempt?
    package let nextAttempt: Int?
    package let nextSeed: UInt64?
    package let remainingRetries: Int
    package let masteringPlan: CutsceneMasteringTilePlan?

    enum CodingKeys: String, CodingKey {
        case decision, accepted, attempts, bestHealthy = "best_healthy"
        case nextAttempt = "next_attempt", nextSeed = "next_seed", remainingRetries = "remaining_retries"
        case masteringPlan = "mastering_plan", masteringFullCoverage = "mastering_full_coverage"
    }
}

package struct WorldAndCutsceneController: Sendable {
    package static let bodyLimit = 256 << 10
    package static let simReadyInspectPath = "/v1/world/simready/inspect"
    package static let jepaStepPath = "/v1/world/jepa/step"
    package static let cutsceneGatePath = "/v1/video/cutscene/gate"

    package let allowedRoots: [URL]

    package init(allowedRoots: [URL] = VerifyPathPolicy.defaultAllowedRoots()) {
        self.allowedRoots = allowedRoots
    }

    package func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/world/simready/inspect", use: inspectSimReady)
        group.post("/world/jepa/step", use: stepJEPA)
        group.post("/video/cutscene/gate", use: gateCutscene)
    }

    @Sendable
    func inspectSimReady(request: Request, context: BasicRequestContext) async throws -> Response {
        await handle(request, as: SimReadyInspectRequest.self, path: Self.simReadyInspectPath, prefix: "simready") { dto throws(BasaltError) in
            try executeSimReadyInspect(dto)
        }
    }

    @Sendable
    func stepJEPA(request: Request, context: BasicRequestContext) async throws -> Response {
        await handle(request, as: WorldJEPAStepRequest.self, path: Self.jepaStepPath, prefix: "jepa_step") { dto throws(BasaltError) in
            try Self.executeJEPAStep(dto)
        }
    }

    @Sendable
    func gateCutscene(request: Request, context: BasicRequestContext) async throws -> Response {
        await handle(request, as: CutsceneGateRequest.self, path: Self.cutsceneGatePath, prefix: "cutscene_gate") { dto throws(BasaltError) in
            try Self.executeCutsceneGate(dto)
        }
    }
}

private extension WorldAndCutsceneController {
    func handle<Req: Decodable, Res: Encodable>(
        _ request: Request,
        as type: Req.Type,
        path: String,
        prefix: String,
        execute: (Req) throws(BasaltError) -> Res
    ) async -> Response {
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.bodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body exceeds \(Self.bodyLimit >> 10) KB limit.",
                path: path
            )
        } catch {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Unable to read request body for \(path).",
                shape: .openAI
            )
        }
        let data = Data(buffer.readableBytesView)
        do {
            try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: prefix)
            let dto = try decodeJSON(type, from: data, path: path)
            return Self.jsonResponse(try execute(dto), path: path)
        } catch {
            return ProviderErrorResponse.response(for: error, path: path)
        }
    }

    func decodeJSON<T: Decodable>(_ type: T.Type, from data: Data, path: String) throws(BasaltError) -> T {
        do { return try JSONDecoder().decode(type, from: data) }
        catch { throw .invalidRequestStructure(details: "Invalid \(path) JSON body: \(error.localizedDescription)") }
    }

    static func jsonResponse<T: Encodable>(_ value: T, path: String) -> Response {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        do {
            var buffer = ByteBuffer()
            try buffer.writeBytes(encoder.encode(value))
            return Response(status: .ok, headers: [.contentType: "application/json; charset=utf-8"], body: ResponseBody(byteBuffer: buffer))
        } catch {
            return ProviderErrorResponse.response(status: .internalServerError, message: "Failed to encode JSON response for \(path).", shape: .openAI)
        }
    }
}

private extension WorldAndCutsceneController {
    func executeSimReadyInspect(_ req: SimReadyInspectRequest) throws(BasaltError) -> SimReadyInspectResponse {
        let (manifest, mode) = try resolveSimReadyManifest(req)
        let bundle = try SimReadyScultaCompiler.compile(manifest, pose: req.pose ?? .neutral)
        let totalMass = bundle.sidecar.massesKg.values.reduce(0.0, +)
        guard totalMass.isFinite else {
            throw .invalidRequestStructure(details: "simready: aggregated mass overflowed finite bounds")
        }
        var partToPrim: [String: String] = [:]
        partToPrim.reserveCapacity(bundle.sidecar.partToPrim.count)
        for (partIndex, primPath) in bundle.sidecar.partToPrim { partToPrim[String(partIndex)] = primPath }
        return SimReadyInspectResponse(
            assetID: bundle.sidecar.assetID,
            inputMode: mode,
            upAxis: bundle.sidecar.upAxis,
            metersPerUnit: bundle.sidecar.metersPerUnit,
            scaleFactorToMM: bundle.sidecar.scaleFactorToMM,
            totalMassKg: totalMass,
            partCount: bundle.program.parts.count,
            jointCount: bundle.sidecar.joints.count,
            scultaJSONBytes: bundle.scultaJSON.count,
            scultaSource: bundle.scultaSource,
            partToPrim: partToPrim,
            sourceFileBytes: manifest.sourceFileBytes
        )
    }

    func resolveSimReadyManifest(_ req: SimReadyInspectRequest) throws(BasaltError) -> (SimReadySceneManifest, SimReadyInspectInputMode) {
        let hasPath = req.baseUSDAPath != nil || req.physicsUSDAPath != nil || req.newtonUSDAPath != nil || req.metadataJSONPath != nil
        let hasInline = req.baseUSDA != nil || req.physicsUSDA != nil || req.newtonUSDA != nil || req.metadataJSON != nil
        if let manifest = req.manifest {
            guard !hasPath, !hasInline else {
                throw .invalidRequestStructure(details: "simready: provide either manifest or USDA inputs, not both")
            }
            return (manifest, .manifest)
        }
        guard (req.baseUSDAPath != nil) != (req.baseUSDA != nil) else {
            throw .invalidRequestStructure(details: "simready: provide exactly one of manifest, base_usda_path, or base_usda")
        }
        try validateNoDualSource(path: req.physicsUSDAPath, inline: req.physicsUSDA, label: "physics_usda")
        try validateNoDualSource(path: req.newtonUSDAPath, inline: req.newtonUSDA, label: "newton_usda")
        try validateNoDualSource(path: req.metadataJSONPath, inline: req.metadataJSON, label: "metadata_json")
        guard let assetID = req.assetID?.trimmingCharacters(in: .whitespacesAndNewlines), !assetID.isEmpty else {
            throw .invalidRequestStructure(details: "simready: asset_id is required when parsing USDA inputs")
        }
        let parsed = try SimReadyUSDAParser.parse(
            assetID: assetID,
            baseUSDA: try resolveTextSource(path: req.baseUSDAPath, inline: req.baseUSDA, label: "base_usda"),
            physicsUSDA: try resolveOptionalTextSource(path: req.physicsUSDAPath, inline: req.physicsUSDA, label: "physics_usda"),
            newtonUSDA: try resolveOptionalTextSource(path: req.newtonUSDAPath, inline: req.newtonUSDA, label: "newton_usda"),
            metadataJSON: try resolveOptionalDataSource(path: req.metadataJSONPath, inline: req.metadataJSON, label: "metadata_json")
        )
        return (parsed, hasPath ? .path : .inline)
    }

    func validateNoDualSource(path: String?, inline: String?, label: String) throws(BasaltError) {
        guard !(path != nil && inline != nil) else {
            throw .invalidRequestStructure(details: "simready: provide either \(label)_path or \(label), not both")
        }
    }

    func resolveTextSource(path: String?, inline: String?, label: String) throws(BasaltError) -> String {
        if let inline { return inline }
        guard let path else { throw .invalidRequestStructure(details: "simready: missing \(label)") }
        guard let text = String(bytes: try readContainedFile(path, label: label), encoding: .utf8) else {
            throw .invalidRequestStructure(details: "simready: \(label) must be valid UTF-8")
        }
        return text
    }

    func resolveOptionalTextSource(path: String?, inline: String?, label: String) throws(BasaltError) -> String? {
        (path != nil || inline != nil) ? try resolveTextSource(path: path, inline: inline, label: label) : nil
    }

    func resolveOptionalDataSource(path: String?, inline: String?, label: String) throws(BasaltError) -> Data? {
        if let inline { return Data(inline.utf8) }
        guard let path else { return nil }
        return try readContainedFile(path, label: label)
    }

    func readContainedFile(_ rawPath: String, label: String) throws(BasaltError) -> Data {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasControl = rawPath.unicodeScalars.contains { $0.value < 0x20 || $0.value == 0x7F }
        let hasTraversal = rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..")
        guard !trimmed.isEmpty, trimmed == rawPath, !rawPath.contains("\0"), !rawPath.contains("\\"), !hasControl, !hasTraversal else {
            throw .invalidRequestStructure(details: "simready: unsafe \(label) path")
        }
        return try VerifyPathPolicy.readRegularFile(rawPath, allowedRoots: allowedRoots, maxBytes: SimReadyUSDAParser.maxInputBytes)
    }
}

private extension WorldAndCutsceneController {
    struct ValidatedJEPAParams {
        let candidates: [[Double]]
        let actionMode: WorldJEPAActionMode
        let actionBound, stepScale, cosineEnergyWeight: Double
        let cosineThreshold, actionSurpriseThreshold, smoothL1Beta: Double
    }

    static func executeJEPAStep(_ req: WorldJEPAStepRequest) throws(BasaltError) -> WorldJEPAStepResponse {
        let params = try validateJEPARequest(req)
        var projectedActions: [[Double]] = [], predictedLatents: [[Double]] = [], energies: [Double] = []
        projectedActions.reserveCapacity(params.candidates.count)
        predictedLatents.reserveCapacity(params.candidates.count)
        energies.reserveCapacity(params.candidates.count)
        for candidate in params.candidates {
            let projected = try projectAction(candidate, mode: params.actionMode, bound: params.actionBound)
            let nextLatent = try predictNextLatent(current: req.currentLatent, action: projected, stepScale: params.stepScale)
            projectedActions.append(projected)
            predictedLatents.append(nextLatent)
            if let goal = req.goalLatent {
                energies.append(try computeGoalEnergy(predicted: nextLatent, goal: goal, cosineWeight: params.cosineEnergyWeight))
            }
        }
        let bestIndex = selectBestIndex(energies: energies)
        let chosenAction = projectedActions[bestIndex]
        let chosenLatent = predictedLatents[bestIndex]
        let surprise = Foundation.sqrt(chosenAction.reduce(0.0) { $0 + $1 * $1 } / Double(chosenAction.count))
        let gate = SelectiveDecodingGate(cosineThreshold: params.cosineThreshold, actionSurpriseThreshold: params.actionSurpriseThreshold)
        let decoding = try gate.evaluate(previousLatent: req.previousLatent, currentLatent: chosenLatent, actionSurprise: surprise)
        let ema = try req.emaMomentum.map { momentum throws(BasaltError) in
            try VisionJEPAReference.emaUpdateReference(target: req.currentLatent, context: chosenLatent, momentum: momentum)
        }
        let smoothL1 = try req.goalLatent.map { goal throws(BasaltError) in
            try VisionJEPAReference.smoothL1Reference(predicted: chosenLatent, target: goal, beta: params.smoothL1Beta)
        }
        return WorldJEPAStepResponse(
            selectedActionIndex: bestIndex,
            latentDim: req.currentLatent.count,
            actionDim: chosenAction.count,
            projectedAction: chosenAction,
            predictedLatent: chosenLatent,
            candidateEnergies: energies,
            emaLatent: ema,
            selectedEnergy: energies.isEmpty ? nil : energies[bestIndex],
            smoothL1ToGoal: smoothL1,
            selectiveDecoding: decoding,
            actionMode: params.actionMode
        )
    }

    static func validateJEPARequest(_ req: WorldJEPAStepRequest) throws(BasaltError) -> ValidatedJEPAParams {
        let dim = req.currentLatent.count
        guard (1 ... 1_024).contains(dim), req.currentLatent.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "jepa_step: current_latent must have 1...1024 finite values")
        }
        if let prev = req.previousLatent, !(prev.count == dim && prev.allSatisfy(\.isFinite)) {
            throw .invalidRequestStructure(details: "jepa_step: previous_latent must match current_latent length and be finite")
        }
        if let goal = req.goalLatent, !(goal.count == dim && goal.allSatisfy(\.isFinite)) {
            throw .invalidRequestStructure(details: "jepa_step: goal_latent must match current_latent length and be finite")
        }
        let candidates = try validateJEPACandidates(action: req.action, candidates: req.candidateActions, hasGoal: req.goalLatent != nil)
        let bound = req.actionBound ?? 1.0, scale = req.stepScale ?? 0.25, cosWeight = req.cosineEnergyWeight ?? 0.25
        let cosThr = req.cosineThreshold ?? 0.15, surpThr = req.actionSurpriseThreshold ?? 0.50, beta = req.smoothL1Beta ?? 1.0
        guard bound.isFinite, bound > 0.0, bound <= 100.0, scale.isFinite, scale > 0.0, scale <= 10.0,
              cosWeight.isFinite, cosWeight >= 0.0, cosWeight <= 100.0, cosThr.isFinite, (0.0 ... 2.0).contains(cosThr),
              surpThr.isFinite, surpThr >= 0.0, beta.isFinite, beta > 0.0 else {
            throw .invalidRequestStructure(details: "jepa_step: hyperparameters must be finite and within valid bounds")
        }
        if let ema = req.emaMomentum, !(ema.isFinite && (0.0 ... 1.0).contains(ema)) {
            throw .invalidRequestStructure(details: "jepa_step: ema_momentum must be finite in [0, 1]")
        }
        return ValidatedJEPAParams(
            candidates: candidates, actionMode: req.actionMode ?? .continuous, actionBound: bound,
            stepScale: scale, cosineEnergyWeight: cosWeight, cosineThreshold: cosThr,
            actionSurpriseThreshold: surpThr, smoothL1Beta: beta
        )
    }
}

private extension WorldAndCutsceneController {
    static func validateJEPACandidates(action: [Double]?, candidates: [[Double]]?, hasGoal: Bool) throws(BasaltError) -> [[Double]] {
        guard (action != nil) != (candidates != nil) else {
            throw .invalidRequestStructure(details: "jepa_step: provide exactly one of action or candidate_actions")
        }
        let resolved: [[Double]]
        if let action {
            resolved = [action]
        } else if let candidates {
            guard (1 ... 128).contains(candidates.count) else {
                throw .invalidRequestStructure(details: "jepa_step: candidate_actions count must be in 1...128")
            }
            if candidates.count > 1, !hasGoal {
                throw .invalidRequestStructure(details: "jepa_step: goal_latent is required when ranking multiple candidate_actions")
            }
            resolved = candidates
        } else {
            throw .invalidRequestStructure(details: "jepa_step: action input is required")
        }
        guard let firstDim = resolved.first?.count, (1 ... 256).contains(firstDim) else {
            throw .invalidRequestStructure(details: "jepa_step: action dimension must be in 1...256")
        }
        for vec in resolved where !(vec.count == firstDim && vec.allSatisfy(\.isFinite)) {
            throw .invalidRequestStructure(details: "jepa_step: every action must have uniform finite width \(firstDim)")
        }
        return resolved
    }

    static func projectAction(_ raw: [Double], mode: WorldJEPAActionMode, bound: Double) throws(BasaltError) -> [Double] {
        switch mode {
        case .continuous:
            return raw.map { min(bound, max(-bound, $0)) }
        case .discrete:
            guard let maxVal = raw.max() else {
                throw .invalidRequestStructure(details: "jepa_step: action must not be empty")
            }
            var exps: [Double] = [], sum = 0.0
            exps.reserveCapacity(raw.count)
            for v in raw {
                let e = Foundation.exp(v - maxVal)
                guard e.isFinite else { throw .invalidRequestStructure(details: "jepa_step: discrete softmax overflow") }
                exps.append(e)
                sum += e
            }
            guard sum.isFinite, sum > 0.0 else {
                throw .invalidRequestStructure(details: "jepa_step: discrete softmax normalization failed")
            }
            return exps.map { $0 / sum }
        }
    }

    static func predictNextLatent(current: [Double], action: [Double], stepScale: Double) throws(BasaltError) -> [Double] {
        let invSqrt = 1.0 / Foundation.sqrt(Double(action.count))
        var next: [Double] = []
        next.reserveCapacity(current.count)
        for i in current.indices {
            var acc = 0.0
            for j in action.indices {
                acc += Foundation.cos(0.73 * Double((i + 1) * (j + 1)) + 0.31 * Double(j + 1)) * action[j]
            }
            let updated = current[i] + stepScale * Foundation.tanh(acc * invSqrt)
            guard updated.isFinite else { throw .invalidRequestStructure(details: "jepa_step: predicted latent overflow") }
            next.append(updated)
        }
        return next
    }

    static func computeGoalEnergy(predicted: [Double], goal: [Double], cosineWeight: Double) throws(BasaltError) -> Double {
        var sqSum = 0.0
        for i in predicted.indices {
            let diff = predicted[i] - goal[i]
            sqSum += diff * diff
        }
        let l2 = sqSum / Double(predicted.count)
        let cosDist = cosineWeight > 0.0 ? try SelectiveDecodingGate.cosineDistance(predicted, goal) : 0.0
        let energy = l2 + cosineWeight * cosDist
        guard energy.isFinite else { throw .invalidRequestStructure(details: "jepa_step: non-finite goal energy") }
        return energy
    }

    static func selectBestIndex(energies: [Double]) -> Int {
        guard !energies.isEmpty else { return 0 }
        var best = 0
        for idx in 1 ..< energies.count where energies[idx] < energies[best] { best = idx }
        return best
    }
}

private extension WorldAndCutsceneController {
    static func executeCutsceneGate(_ req: CutsceneGateRequest) throws(BasaltError) -> CutsceneGateResponse {
        let plannedMaster = try CutsceneMasteringTilePlanner.plan(req.mastering ?? .ultraSharp4x1080p)
        guard (req.oceanMAESamples != nil) != (req.frames != nil) else {
            throw .invalidRequestStructure(details: "cutscene_gate: provide exactly one of ocean_mae_samples or frames")
        }
        var gate = try CutsceneMotionLivenessGate(policy: req.policy ?? CutsceneMotionGatePolicy(), baseSeed: req.baseSeed ?? 42)
        let lastDecision: CutsceneMotionRetryDecision
        if let samples = req.oceanMAESamples {
            guard !samples.isEmpty else {
                throw .invalidRequestStructure(details: "cutscene_gate: ocean_mae_samples must not be empty")
            }
            var current: CutsceneMotionRetryDecision?
            for sample in samples { current = try gate.record(oceanMAE: sample) }
            guard let resolved = current else {
                throw .invalidRequestStructure(details: "cutscene_gate: ocean_mae_samples produced no decision")
            }
            lastDecision = resolved
        } else {
            guard let frames = req.frames, let width = req.frameWidth, let height = req.frameHeight else {
                throw .invalidRequestStructure(details: "cutscene_gate: frames mode requires frame_width and frame_height")
            }
            lastDecision = try gate.evaluate(frames: frames, width: width, height: height)
        }
        return buildCutsceneResponse(gate: gate, lastDecision: lastDecision, masteringPlan: plannedMaster)
    }

    static func buildCutsceneResponse(
        gate: CutsceneMotionLivenessGate,
        lastDecision: CutsceneMotionRetryDecision,
        masteringPlan: CutsceneMasteringTilePlan
    ) -> CutsceneGateResponse {
        if let best = gate.bestHealthy {
            return acceptedCutsceneResponse(gate: gate, healthy: best, masteringPlan: masteringPlan)
        }
        switch lastDecision {
        case .accept(let healthy):
            return acceptedCutsceneResponse(gate: gate, healthy: healthy, masteringPlan: masteringPlan)
        case .retry(let nextAttempt, let nextSeed, _):
            return CutsceneGateResponse(
                decision: .retry, accepted: false, masteringFullCoverage: false, attempts: gate.records,
                bestHealthy: nil, nextAttempt: nextAttempt, nextSeed: nextSeed,
                remainingRetries: gate.remainingRetries, masteringPlan: nil
            )
        case .rejectExhausted:
            return CutsceneGateResponse(
                decision: .rejectExhausted, accepted: false, masteringFullCoverage: false, attempts: gate.records,
                bestHealthy: nil, nextAttempt: nil, nextSeed: nil,
                remainingRetries: gate.remainingRetries, masteringPlan: nil
            )
        }
    }

    static func acceptedCutsceneResponse(
        gate: CutsceneMotionLivenessGate,
        healthy: CutsceneMotionLivenessAttempt,
        masteringPlan: CutsceneMasteringTilePlan
    ) -> CutsceneGateResponse {
        CutsceneGateResponse(
            decision: .accept, accepted: true,
            masteringFullCoverage: CutsceneMasteringTilePlanner.verifyFullCoverage(masteringPlan),
            attempts: gate.records, bestHealthy: healthy, nextAttempt: nil, nextSeed: nil,
            remainingRetries: gate.remainingRetries, masteringPlan: masteringPlan
        )
    }
}
