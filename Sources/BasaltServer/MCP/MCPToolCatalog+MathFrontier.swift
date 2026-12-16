import BasaltCore
import Foundation

package enum MathFrontierMCPTool: String, CaseIterable, Sendable {
    case surgeryCertifySubspace = "surgery_certify_subspace"
    case surgeryChallengeVerify = "surgery_challenge_verify"
    case quantCertifyE8M0 = "quant_certify_e8m0"

    var summary: String {
        switch self {
        case .surgeryCertifySubspace:
            "Certify an invariant-subspace weight perturbation bound ||(I - B B^T) * deltaW||_F <= epsilon for orthonormal basis B."
        case .surgeryChallengeVerify:
            "Verify a SHA-256 digest-bound ImmutableChallengeSpec and ImmutableSolutionSpec pair against PPL, safety, accuracy, and probe invariants."
        case .quantCertifyE8M0:
            "Certify layer quantization absMax proposals against strict DJ-18 E8M0 exponent bounds (1..254) and Int64 UMA byte budget."
        }
    }

    var inputSchema: AnyCodable {
        switch self {
        case .surgeryCertifySubspace:
            return ResearchTool.object([
                "basis": ["type": "array", "description": "Orthonormal basis matrix B [d x k] as row-major 2D array of numbers"],
                "deltaW": ["type": "array", "description": "Proposed weight perturbation deltaW [d x inputDim] as row-major 2D array of numbers"],
                "epsilon": ["type": "number", "minimum": 0, "description": "Maximum allowed off-subspace perturbation norm"],
                "inputDim": ["type": "integer", "minimum": 1, "description": "Optional input dimension check (defaults to deltaW column count)"],
                "outputDim": ["type": "integer", "minimum": 1, "description": "Optional output dimension check (defaults to basis row count)"],
                "orthogonalityTolerance": ["type": "number", "description": "Optional tolerance for ||B^T B - I||_F (default 1e-6)"],
            ], required: ["basis", "deltaW", "epsilon"])
        case .surgeryChallengeVerify:
            return ResearchTool.object([
                "challenge": ["type": "object", "description": "Signed ImmutableChallengeSpec JSON object"],
                "solution": ["type": "object", "description": "Signed ImmutableSolutionSpec JSON object"],
            ], required: ["challenge", "solution"])
        case .quantCertifyE8M0:
            return ResearchTool.object([
                "proposals": ["type": "array", "description": "Array of LayerQuantScaleProposal objects"],
                "proposal": ["type": "object", "description": "Single LayerQuantScaleProposal object"],
                "layerName": ["type": "string", "description": "Layer name when passing a single flat proposal"],
                "elementCount": ["type": "integer", "minimum": 1, "description": "Element count when passing a single flat proposal"],
                "bitsPerWeight": ["type": "integer", "minimum": 1, "maximum": 16, "description": "Bits per weight (1..16)"],
                "groupSize": ["type": "integer", "minimum": 1, "description": "Group size (> 0)"],
                "proposedAbsMaxValues": ["type": "array", "items": ["type": "number"], "description": "Proposed per-group absMax values"],
                "umaBudgetBytes": ["type": "integer", "minimum": 1, "description": "UMA byte budget (default 25769803776 = 24 GiB)"],
            ])
        }
    }
}

private struct SubspaceCertifyArgs: Decodable {
    let basis: [[Double]]
    let deltaW: [[Double]]
    let epsilon: Double
    let inputDim: Int?
    let outputDim: Int?
    let orthogonalityTolerance: Double?
}

private struct ChallengeVerifyArgs: Decodable {
    let challenge: ImmutableChallengeSpec
    let solution: ImmutableSolutionSpec
}

private struct QuantCertifyBatchArgs: Decodable {
    let proposals: [LayerQuantScaleProposal]?
    let proposal: LayerQuantScaleProposal?
    let umaBudgetBytes: Int64?
}

private struct QuantCertifyResponse: Encodable, Sendable {
    let certified: Bool
    let umaBudgetBytes: Int64
    let totalPackedBytes: Int64
    let byteCountOverflow: Bool
    let reports: [RationalE8M0CertificationReport]
    let failures: [String]
}

extension MCPToolCatalog {
    static let mathFrontierDescriptors: [MCPToolDescriptor] = MathFrontierMCPTool.allCases.map {
        MCPToolDescriptor(name: $0.rawValue, description: $0.summary, inputSchema: $0.inputSchema)
    }
}

extension MCPServer {
    func runMathFrontierTool(_ tool: MathFrontierMCPTool, args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        switch tool {
        case .surgeryCertifySubspace:
            try handleSubspaceCertify(args)
        case .surgeryChallengeVerify:
            try handleChallengeVerify(args)
        case .quantCertifyE8M0:
            try handleQuantCertifyE8M0(args)
        }
    }

    private func handleSubspaceCertify(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        let req = try decodeMathArgs(SubspaceCertifyArgs.self, args: args, toolName: "surgery_certify_subspace")
        do throws(MathFrontierCoreError) {
            let tol = req.orthogonalityTolerance ?? 1e-6
            let cert: InvariantSubspaceCertificate
            if let inDim = req.inputDim {
                let spec = try SubspaceBasisSpec(
                    basis: req.basis,
                    epsilon: req.epsilon,
                    inputDim: inDim,
                    outputDim: req.outputDim,
                    orthogonalityTolerance: tol
                )
                cert = try InvariantSubspaceCertificateCore.certify(spec: spec, deltaW: req.deltaW)
            } else {
                if let outDim = req.outputDim, outDim != req.basis.count {
                    throw MathFrontierCoreError.invalidDimension(expected: "\(req.basis.count)", actual: outDim)
                }
                cert = try InvariantSubspaceCertificateCore.certify(
                    basis: req.basis,
                    deltaW: req.deltaW,
                    epsilon: req.epsilon,
                    orthogonalityTolerance: tol
                )
            }
            return .json(cert)
        } catch {
            throw .invalidParams(error.description)
        }
    }

    private func handleChallengeVerify(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        let req = try decodeMathArgs(ChallengeVerifyArgs.self, args: args, toolName: "surgery_challenge_verify")
        let verdict = ChallengeSolutionCheckerCore.verify(challenge: req.challenge, solution: req.solution)
        return .json(verdict)
    }

    private func handleQuantCertifyE8M0(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        let batch = try decodeMathArgs(QuantCertifyBatchArgs.self, args: args, toolName: "quant_certify_e8m0")
        let proposals: [LayerQuantScaleProposal]
        if let list = batch.proposals {
            guard !list.isEmpty else { throw .invalidParams("proposals must not be empty") }
            proposals = list
        } else if let single = batch.proposal {
            proposals = [single]
        } else {
            proposals = [try decodeMathArgs(LayerQuantScaleProposal.self, args: args, toolName: "quant_certify_e8m0")]
        }
        let budget = batch.umaBudgetBytes ?? RationalE8M0ScaleCertifier.defaultUMABudgetBytes
        return try certifyQuantProposals(proposals, budget: budget)
    }

    private func certifyQuantProposals(_ proposals: [LayerQuantScaleProposal], budget: Int64) throws(MCPFailure) -> ToolResult {
        var reports: [RationalE8M0CertificationReport] = []
        var totalBytes: Int64 = 0
        var aggregateOverflow = false
        var allFailures: [String] = []
        for proposal in proposals {
            let report: RationalE8M0CertificationReport
            do throws(MathFrontierCoreError) {
                report = try RationalE8M0ScaleCertifier.certify(proposal, umaBudgetBytes: budget)
            } catch {
                throw .invalidParams(error.description)
            }
            reports.append(report)
            allFailures.append(contentsOf: report.failures.map { "\(proposal.layerName):\($0)" })
            if report.byteCountOverflow {
                aggregateOverflow = true
            } else {
                let (sum, ov) = totalBytes.addingReportingOverflow(report.totalPackedBytes)
                if ov { aggregateOverflow = true } else { totalBytes = sum }
            }
        }
        let aggregateBudgetOK = !aggregateOverflow && totalBytes <= budget
        if aggregateOverflow && !allFailures.contains(where: { $0.contains("overflow") }) {
            allFailures.append("aggregate_byte_count_overflow")
        } else if !aggregateOverflow && totalBytes > budget && proposals.count > 1 {
            allFailures.append("aggregate_uma_budget_exceeded")
        }
        let response = QuantCertifyResponse(
            certified: aggregateBudgetOK && reports.allSatisfy(\.certified),
            umaBudgetBytes: budget,
            totalPackedBytes: aggregateOverflow ? Int64.max : totalBytes,
            byteCountOverflow: aggregateOverflow,
            reports: reports,
            failures: allFailures
        )
        return .json(response)
    }

    private func decodeMathArgs<T: Decodable>(
        _ type: T.Type,
        args: [String: Any]?,
        toolName: String
    ) throws(MCPFailure) -> T {
        let obj = args ?? [:]
        guard JSONSerialization.isValidJSONObject(obj),
              let data = try? JSONSerialization.data(withJSONObject: obj),
              let decoded = try? JSONDecoder().decode(T.self, from: data) else {
            throw .invalidParams("Invalid JSON arguments for \(toolName)")
        }
        return decoded
    }
}
