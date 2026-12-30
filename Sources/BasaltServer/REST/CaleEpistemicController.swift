import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

package struct CaleEpistemicRemovedNeuronRequest: Sendable, Codable, Equatable {
    package var probes: [RemovedNeuronLayerProbe]
    package var config: RemovedNeuronSensorConfig?
    package var useEarlyMidWeights: Bool?
    package var totalLayers: Int?

    package init(
        probes: [RemovedNeuronLayerProbe],
        config: RemovedNeuronSensorConfig? = nil,
        useEarlyMidWeights: Bool? = nil,
        totalLayers: Int? = nil
    ) {
        self.probes = probes
        self.config = config
        self.useEarlyMidWeights = useEarlyMidWeights
        self.totalLayers = totalLayers
    }

    enum CodingKeys: String, CodingKey {
        case probes
        case config
        case useEarlyMidWeights = "use_early_mid_weights"
        case totalLayers = "total_layers"
    }
}

package struct CaleEpistemicRemovedNeuronResponse: Sendable, Codable, Equatable {
    package let leakageRatio: Double
    package let earlyMidWeightedLeakage: Double
    package let epistemicConfidence: Double
    package let shouldAbstain: Bool
    package let abstentionReason: RemovedNeuronAbstentionReason
    package let layerProbes: [RemovedNeuronLayerProbe]
    package let xrayPayload: ModelXRayEpistemicPayload

    package init(
        result: RemovedNeuronConfidenceResult,
        earlyMidWeightedLeakage: Double,
        layerProbes: [RemovedNeuronLayerProbe]
    ) {
        self.leakageRatio = result.leakageScore
        self.earlyMidWeightedLeakage = earlyMidWeightedLeakage
        self.epistemicConfidence = result.epistemicConfidence
        self.shouldAbstain = result.shouldAbstain
        self.abstentionReason = result.abstentionReason
        self.layerProbes = layerProbes
        self.xrayPayload = result.xrayPayload
    }

    enum CodingKeys: String, CodingKey {
        case leakageRatio = "leakage_ratio"
        case earlyMidWeightedLeakage = "early_mid_weighted_leakage"
        case epistemicConfidence = "epistemic_confidence"
        case shouldAbstain = "should_abstain"
        case abstentionReason = "abstention_reason"
        case layerProbes = "layer_probes"
        case xrayPayload = "xray_payload"
    }
}

package struct CaleEpistemicController: Sendable {
    package static let routePath = "/xray/epistemic/removed-neuron"
    package static let fullPath = "/v1/xray/epistemic/removed-neuron"
    package static let bodyLimit = 256 << 10

    package init() {}

    package func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/xray/epistemic/removed-neuron", use: evaluateRemovedNeuron)
    }

    @Sendable
    package func evaluateRemovedNeuron(request: Request, context: BasicRequestContext) async throws -> Response {
        let data: Data
        do {
            let buffer = try await request.body.collect(upTo: Self.bodyLimit)
            data = Data(buffer.readableBytesView)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body exceeds \(Self.bodyLimit >> 10) KB limit.",
                path: Self.fullPath
            )
        } catch {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Unable to read request body for \(Self.fullPath).",
                path: Self.fullPath
            )
        }
        do {
            try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "cale_epistemic")
            let dto = try Self.decodeRequest(from: data)
            let resolved = try Self.validateAndResolve(dto)
            let primary = RemovedNeuronConfidenceCore.evaluate(probes: dto.probes, config: resolved.config)
            let earlyMid = Self.computeEarlyMidLeakage(
                probes: dto.probes,
                config: resolved.config,
                totalLayers: resolved.totalLayers,
                primary: primary
            )
            let orderedProbes = dto.probes.enumerated().sorted {
                $0.element.layerIndex != $1.element.layerIndex
                    ? $0.element.layerIndex < $1.element.layerIndex
                    : $0.offset < $1.offset
            }.map(\.element)
            let payload = CaleEpistemicRemovedNeuronResponse(
                result: primary,
                earlyMidWeightedLeakage: earlyMid,
                layerProbes: orderedProbes
            )
            return Self.jsonResponse(payload)
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.fullPath)
        }
    }

    package static func encodeJSON<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        return try encoder.encode(value)
    }

    package static func jsonResponse<T: Encodable>(_ value: T, status: HTTPResponse.Status = .ok) -> Response {
        do {
            let data = try encodeJSON(value)
            var buffer = ByteBuffer()
            buffer.writeBytes(data)
            return Response(
                status: status,
                headers: [.contentType: "application/json; charset=utf-8"],
                body: ResponseBody(byteBuffer: buffer)
            )
        } catch {
            return ProviderErrorResponse.response(
                status: .internalServerError,
                message: "Failed to encode removed-neuron epistemic response.",
                path: Self.fullPath
            )
        }
    }
}

private extension CaleEpistemicController {
    struct ResolvedEvaluationPlan {
        let config: RemovedNeuronSensorConfig
        let totalLayers: Int
    }

    static func decodeRequest(from data: Data) throws(BasaltError) -> CaleEpistemicRemovedNeuronRequest {
        do {
            return try JSONDecoder().decode(CaleEpistemicRemovedNeuronRequest.self, from: data)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .invalidRequestStructure(details: "Invalid \(Self.fullPath) body: \(error.localizedDescription)")
        }
    }

    static func validateAndResolve(_ dto: CaleEpistemicRemovedNeuronRequest) throws(BasaltError) -> ResolvedEvaluationPlan {
        let maxLayers = CaleCheckpointManifestCore.maxLayerCount
        guard !dto.probes.isEmpty, dto.probes.count <= maxLayers else {
            throw .invalidRequestStructure(details: "cale-m1f: probes count must be in 1...\(maxLayers)")
        }
        var seenLayers: Set<Int> = []
        seenLayers.reserveCapacity(dto.probes.count)
        var maxLayerIndex = -1
        for probe in dto.probes {
            guard probe.isValid, probe.layerIndex < maxLayers else {
                throw .invalidRequestStructure(details: "cale-m1f: invalid probe at layer \(probe.layerIndex)")
            }
            guard (probe.keptEnergy + probe.removedEnergy).isFinite else {
                throw .invalidRequestStructure(details: "cale-m1f: probe energy sum overflow at layer \(probe.layerIndex)")
            }
            guard seenLayers.insert(probe.layerIndex).inserted else {
                throw .invalidRequestStructure(details: "cale-m1f: duplicate probe for layer \(probe.layerIndex)")
            }
            if probe.layerIndex > maxLayerIndex { maxLayerIndex = probe.layerIndex }
        }
        let resolvedTotalLayers: Int
        if let requestedTotal = dto.totalLayers {
            guard requestedTotal >= 1, requestedTotal <= maxLayers, maxLayerIndex < requestedTotal else {
                throw .invalidRequestStructure(
                    details: "cale-m1f: total_layers must be in \(maxLayerIndex + 1)...\(maxLayers)"
                )
            }
            resolvedTotalLayers = requestedTotal
        } else {
            resolvedTotalLayers = maxLayerIndex + 1
        }
        let baseConfig = dto.config ?? .default
        if dto.useEarlyMidWeights == true {
            guard baseConfig.layerWeights.isEmpty else {
                throw .invalidRequestStructure(
                    details: "cale-m1f: cannot combine use_early_mid_weights with explicit config.layer_weights"
                )
            }
            let weights = try RemovedNeuronSensorConfig.earlyMidLayerWeights(totalLayers: resolvedTotalLayers)
            let config = try RemovedNeuronSensorConfig(
                abstentionLeakageThreshold: baseConfig.abstentionLeakageThreshold,
                minValidLayers: baseConfig.minValidLayers,
                layerWeights: weights,
                epsilon: baseConfig.epsilon
            )
            return ResolvedEvaluationPlan(config: config, totalLayers: resolvedTotalLayers)
        }
        return ResolvedEvaluationPlan(config: baseConfig, totalLayers: resolvedTotalLayers)
    }

    static func computeEarlyMidLeakage(
        probes: [RemovedNeuronLayerProbe],
        config: RemovedNeuronSensorConfig,
        totalLayers: Int,
        primary: RemovedNeuronConfidenceResult
    ) -> Double {
        let structuralFailure = primary.abstentionReason != .none
            && primary.abstentionReason != .leakageAboveThreshold
        guard !structuralFailure else { return 1.0 }
        do throws(BasaltError) {
            let weights = try RemovedNeuronSensorConfig.earlyMidLayerWeights(totalLayers: totalLayers)
            let weightedConfig = try RemovedNeuronSensorConfig(
                abstentionLeakageThreshold: config.abstentionLeakageThreshold,
                minValidLayers: config.minValidLayers,
                layerWeights: weights,
                epsilon: config.epsilon
            )
            return RemovedNeuronConfidenceCore.evaluate(probes: probes, config: weightedConfig).leakageScore
        } catch {
            return 1.0
        }
    }
}
