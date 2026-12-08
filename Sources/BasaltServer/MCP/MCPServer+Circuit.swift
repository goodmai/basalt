import BasaltCore
import Foundation

extension MCPServer {
    func circuitInfer(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        guard let args else {
            throw .invalidParams("circuit_infer requires circuit or circuitJSON")
        }
        let request: CircuitInferRequest
        if let rawJSON = try MCPArguments.string("circuitJSON", in: args) {
            let circuitData = Data(rawJSON.utf8)
            do throws(BasaltError) {
                try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: circuitData, prefix: "circuit")
            } catch {
                throw MCPFailure(error)
            }
            let spec: ProbabilisticCircuitSpec
            do {
                spec = try JSONDecoder().decode(ProbabilisticCircuitSpec.self, from: circuitData)
            } catch {
                throw .invalidParams("circuit_infer: invalid circuitJSON: \(error.localizedDescription)")
            }
            let opName = try MCPArguments.string("operation", in: args) ?? CircuitInferOperation.marginal.rawValue
            guard let operation = CircuitInferOperation(rawValue: opName) else {
                throw .invalidParams("circuit_infer: unknown operation '\(opName)'")
            }
            let evidence = try decodeAssignmentArg(args["evidence"], label: "evidence")
            let query = try decodeAssignmentArg(args["query"], label: "query")
            let interventions = try decodeAssignmentArg(args["interventions"], label: "interventions")
            request = CircuitInferRequest(
                circuit: spec, operation: operation, evidence: evidence, query: query, interventions: interventions
            )
        } else {
            let data = try serializeObjectArg(args, label: "circuit_infer")
            do {
                request = try JSONDecoder().decode(CircuitInferRequest.self, from: data)
            } catch {
                throw .invalidParams("circuit_infer: invalid arguments: \(error.localizedDescription)")
            }
        }
        do throws(BasaltError) {
            return .json(try ProbabilisticCircuitEvaluator.execute(request))
        } catch {
            throw MCPFailure(error)
        }
    }

    func klDecompose(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        guard let args else {
            throw .invalidParams("kl_decompose requires variables or prompts+concepts")
        }
        if let rawJSON = try MCPArguments.string("requestJSON", in: args) {
            let data = Data(rawJSON.utf8)
            do throws(BasaltError) {
                return .json(try AdditiveEnergyKLCore.decodeAndDecompose(from: data))
            } catch {
                throw MCPFailure(error)
            }
        }
        let data = try serializeObjectArg(args, label: "kl_decompose")
        if args["prompts"] != nil {
            let request: AdditiveEBMDistillRequest
            do {
                request = try JSONDecoder().decode(AdditiveEBMDistillRequest.self, from: data)
            } catch {
                throw .invalidParams("kl_decompose: invalid distillation request: \(error.localizedDescription)")
            }
            do throws(BasaltError) {
                try request.validate()
                return .json(try await orchestrator.research { model throws(BasaltError) in
                    try await ResearchCall.lab(model).distillAdditiveEBM(request)
                })
            } catch {
                throw MCPFailure(error)
            }
        }
        let request: AdditiveKLDecompositionRequest
        do {
            request = try JSONDecoder().decode(AdditiveKLDecompositionRequest.self, from: data)
        } catch {
            throw .invalidParams("kl_decompose: invalid request: \(error.localizedDescription)")
        }
        do throws(BasaltError) {
            return .json(try AdditiveEnergyKLCore.decompose(request))
        } catch {
            throw MCPFailure(error)
        }
    }

    private func serializeObjectArg(_ object: [String: Any], label: String) throws(MCPFailure) -> Data {
        guard JSONSerialization.isValidJSONObject(object) else {
            throw .invalidParams("\(label): arguments must be a valid JSON object")
        }
        let data: Data
        do {
            data = try JSONSerialization.data(withJSONObject: object)
        } catch {
            throw .invalidParams("\(label): failed to serialize arguments: \(error.localizedDescription)")
        }
        guard data.count <= CircuitValidationLimits.maxPayloadBytes else {
            throw .invalidParams("\(label): payload exceeds \(CircuitValidationLimits.maxPayloadBytes) bytes")
        }
        return data
    }

    private func decodeAssignmentArg(_ raw: Any?, label: String) throws(MCPFailure) -> [CircuitVariableID: CircuitValue] {
        guard let raw else { return [:] }
        guard let dict = raw as? [String: Any], JSONSerialization.isValidJSONObject(dict) else {
            throw .invalidParams("circuit_infer: \(label) must be a JSON object")
        }
        let data = try serializeObjectArg(dict, label: "circuit_infer.\(label)")
        do {
            return try JSONDecoder().decode([CircuitVariableID: CircuitValue].self, from: data)
        } catch {
            throw .invalidParams("circuit_infer: invalid \(label): \(error.localizedDescription)")
        }
    }
}
