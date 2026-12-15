import BasaltCore
import Foundation

extension MCPServer {
    func runWave14Diagnostic(_ tool: ExtraDiagnosticTool, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .explainIndices1196: try await MCPTool1196.call(name: tool.rawValue, arguments: args, orchestrator: orchestrator)
        case .explainMetagame: try await explainMetagame(args)
        case .explainFANOVA: try explainFANOVA(args)
        case .explainVerify: try explainVerify1199(args)
        case .explainCausalSHAP: try explainCausalSHAP1199(args)
        case .composeExplainGraph: try composeExplainGraph1200(args)
        case .visionConcepts: try await visionConcepts(args)
        case .explainSurvival: try await explainSurvival(args)
        case .additiveModel: try additiveModel1203(args)
        case .additiveNeural: try additiveNeural1204(args)
        case .xrayLossLandscape, .xrayTDAMapper, .xrayRMTSpectrum, .xrayTrajectory3D:
            try await runWeightVizDiagnostic(tool, args: args)
        default: throw .methodNotFound("Unknown tool: \(tool.rawValue)")
        }
    }

    func runWave13Diagnostic(_ tool: ExtraDiagnosticTool, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .conceptControl: try await conceptControl(args)
        case .decontaminateCorpus: try await decontaminateCorpus(args)
        case .researchVaultEval: try await researchVaultEval(args)
        case .dataValuation: try await dataValuation(args)
        default: throw .methodNotFound("Unknown tool: \(tool.rawValue)")
        }
    }

    private func runWeightVizDiagnostic(_ tool: ExtraDiagnosticTool, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .xrayLossLandscape: try await runWeightVizLossLandscape(args)
        case .xrayTDAMapper: try await runWeightVizTDAMapper(args)
        case .xrayRMTSpectrum: try await runWeightVizRMTSpectrum(args)
        case .xrayTrajectory3D: try await runWeightVizTrajectory3D(args)
        default: throw .methodNotFound("Unknown tool: \(tool.rawValue)")
        }
    }

    private func decodeMCPArgs<T: Decodable>(_ type: T.Type, args: [String: Any]?) throws(MCPFailure) -> T {
        let obj = args ?? [:]
        guard JSONSerialization.isValidJSONObject(obj),
              let data = try? JSONSerialization.data(withJSONObject: obj),
              let decoded = try? JSONDecoder().decode(T.self, from: data)
        else { throw .invalidParams("Invalid JSON arguments for \(T.self)") }
        return decoded
    }

    private func runWeightVizLossLandscape(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let raw = try decodeMCPArgs(LossLandscapeRequest.self, args: args)
        do throws(BasaltError) {
            let req = try raw.validated()
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runLossLandscape(req)
            })
        } catch { throw MCPFailure(error) }
    }

    private func runWeightVizTDAMapper(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let raw = try decodeMCPArgs(TDAMapperRequest.self, args: args)
        do throws(BasaltError) {
            let req = try raw.validated()
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runTDAMapper(req)
            })
        } catch { throw MCPFailure(error) }
    }

    private func runWeightVizRMTSpectrum(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let req = try decodeMCPArgs(RMTSpectrumRequest.self, args: args)
        do throws(BasaltError) {
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runRMTSpectrum(req)
            })
        } catch { throw MCPFailure(error) }
    }

    private func runWeightVizTrajectory3D(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let req = try decodeMCPArgs(Trajectory3DRequest.self, args: args)
        do throws(BasaltError) {
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runTrajectory3D(req)
            })
        } catch { throw MCPFailure(error) }
    }
}
