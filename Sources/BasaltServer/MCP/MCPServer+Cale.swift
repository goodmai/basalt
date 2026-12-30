import BasaltCore
import Foundation

extension MCPToolCatalog {
    static let caleToolDescriptors: [MCPToolDescriptor] = [
        MCPToolDescriptor(
            name: "cale_cartridges_list",
            description: "List resident CALE specialist and Micro-Jev cartridges, active alias, generation ID, and KV cache fence key.",
            inputSchema: ResearchTool.object([:])
        ),
        MCPToolDescriptor(
            name: "cale_cartridges_swap",
            description: "Hot-swap the active CALE cartridge on the resident model with SHA-256 verification, UMA memory admission, KV/prompt cache invalidation, and automatic rollback on failure.",
            inputSchema: ResearchTool.object([
                "alias": ["type": "string", "description": "Registered cartridge alias from \(CaleCartridgeCatalog.manifestFileName)"],
                "expected_generation_id": ["type": "integer", "minimum": 0, "description": "Optional optimistic concurrency generation ID"],
                "available_uma_bytes": ["type": "integer", "minimum": 0, "description": "Optional UMA ceiling override in bytes"],
                "force_cache_clear": ["type": "boolean", "description": "Invalidate KV/prompt caches and compiled traces on swap (default true)"],
            ], required: ["alias"])
        ),
        MCPToolDescriptor(
            name: "cale_cartridges_compose",
            description: "Algebraically compose two CALE cartridges (add, subtract, average, ties, slerp, orthogonal, dare-ties) and write verified safetensors and manifest.",
            inputSchema: ResearchTool.object([
                "lhs_alias": ["type": "string", "description": "Left-hand cartridge alias"],
                "rhs_alias": ["type": "string", "description": "Right-hand cartridge alias"],
                "operation": ["type": "string", "enum": Array(CaleCartridgeComposeRESTRequest.supportedOperations).sorted()],
                "output_directory": ["type": "string", "description": "Contained output directory for composed safetensors and manifest"],
                "output_alias": ["type": "string", "description": "Optional alias for the composed cartridge"],
                "lhs_weight": ["type": "number", "description": "Optional weight on left-hand operand"],
                "rhs_weight": ["type": "number", "description": "Optional weight on right-hand operand"],
                "ties_density": ["type": "number", "description": "TIES keep density in (0, 1]"],
                "dare_drop_rate": ["type": "number", "description": "DARE drop probability in [0, 1)"],
                "slerp_t": ["type": "number", "description": "SLERP interpolation parameter in [0, 1]"],
                "scaling_lambda": ["type": "number", "description": "Optional global output scaling factor"],
                "seed": ["type": "integer", "minimum": 0, "description": "Optional deterministic PRNG seed"],
            ], required: ["lhs_alias", "rhs_alias", "operation", "output_directory"])
        ),
        MCPToolDescriptor(
            name: "surgery_carve",
            description: "Zero-SGD sub-neuron circuit carving from a Gram Vault or donor weights with zero-overlap audit, bucketed export, and reload verification (requires --research-tools or --mcp-enable surgery).",
            inputSchema: ResearchTool.object([
                "spec_path": ["type": "string", "description": "Path to CALE carve specification JSON inside allowed roots"],
                "mode": ["type": "string", "enum": ["specialist_6b", "micro_jev_0p5", "micro_jev_0p1"], "description": "Carve budget mode (default specialist_6b)"],
                "audit_only": ["type": "boolean", "description": "Run zero-overlap contamination audit only without exporting weights (default false)"],
                "out_dir": ["type": "string", "description": "Output directory inside allowed roots (required unless audit_only is true)"],
                "verify_reload": ["type": "boolean", "description": "Reload exported packed_moe bundle via CaleNativeLoader and verify parity (default true)"],
            ], required: ["spec_path"])
        ),
    ]
}

extension MCPServer {
    public func withCaleCartridges(_ control: CaleCartridgesControl?) -> MCPServer {
        var next = options
        next.caleCartridges = control
        return MCPServer(self, options: next)
    }

    public func withCaleSurgeryCarver(
        _ carver: (@Sendable (CaleSurgeryCarveRequest, [URL]) async throws(BasaltError) -> CaleSurgeryCarveResponse)?
    ) -> MCPServer {
        var next = options
        next.caleSurgeryCarver = carver
        return MCPServer(self, options: next)
    }

    func runCaleExtraDiagnostic(
        _ tool: ExtraDiagnosticTool,
        args: [String: Any]?
    ) async throws(MCPFailure) -> ToolResult? {
        switch tool {
        case .caleCartridgesList:
            return try await handleCaleCartridgesList()
        case .caleCartridgesSwap:
            return try await handleCaleCartridgesSwap(args)
        case .caleCartridgesCompose:
            return try await handleCaleCartridgesCompose(args)
        case .surgeryCarve:
            return try await handleCaleSurgeryCarve(args)
        default:
            return nil
        }
    }

    private func handleCaleCartridgesList() async throws(MCPFailure) -> ToolResult {
        guard let control = options.caleCartridges else {
            throw MCPFailure(BasaltError.modelConfigurationInvalid(
                path: "cale", reason: "CALE cartridge runtime is not configured on this server"
            ))
        }
        do throws(BasaltError) {
            return .json(try await control.list())
        } catch {
            throw MCPFailure(error)
        }
    }

    private func handleCaleCartridgesSwap(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try Self.parseCaleSwapArgs(args)
        guard let control = options.caleCartridges else {
            throw MCPFailure(BasaltError.modelConfigurationInvalid(
                path: "cale", reason: "CALE cartridge runtime is not configured on this server"
            ))
        }
        do throws(BasaltError) {
            let response = try await control.swap(request)
            await orchestrator.telemetry.recordIntervention(InterventionTelemetryEvent(kind: "cale_cartridges_swap"))
            return .json(response)
        } catch {
            throw MCPFailure(error)
        }
    }

    private func handleCaleCartridgesCompose(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try Self.parseCaleComposeArgs(args)
        guard let control = options.caleCartridges else {
            throw MCPFailure(BasaltError.modelConfigurationInvalid(
                path: "cale", reason: "CALE cartridge runtime is not configured on this server"
            ))
        }
        do throws(BasaltError) {
            let response = try await control.compose(request)
            await orchestrator.telemetry.recordIntervention(InterventionTelemetryEvent(kind: "cale_cartridges_compose"))
            return .json(response)
        } catch {
            throw MCPFailure(error)
        }
    }

    private func handleCaleSurgeryCarve(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try Self.parseCaleSurgeryCarveArgs(args)
        let allowedRoots = harnessRoots + adapterAllowedRoots
        do throws(BasaltError) {
            let response: CaleSurgeryCarveResponse
            if let carver = options.caleSurgeryCarver {
                response = try await carver(request, allowedRoots)
            } else {
                response = try await orchestrator.researchIfIdle { model throws(BasaltError) in
                    try await ResearchCall.lab(model).runCaleSurgeryCarve(request, allowedRoots: allowedRoots)
                }
            }
            if !request.auditOnly {
                await orchestrator.telemetry.recordIntervention(InterventionTelemetryEvent(kind: "surgery_carve"))
            }
            return .json(response)
        } catch {
            throw MCPFailure(error)
        }
    }
}

private extension MCPServer {
    static func parseCaleSwapArgs(_ args: [String: Any]?) throws(MCPFailure) -> CaleCartridgeSwapRESTRequest {
        let alias = try MCPArguments.required("alias", try MCPArguments.string("alias", in: args))
        let expectedGen: UInt64?
        if let explicit = try optionalUInt64("expected_generation_id", in: args) {
            expectedGen = explicit
        } else {
            expectedGen = try optionalUInt64("expected_epoch", in: args)
        }
        let umaBytes = try optionalInt64("available_uma_bytes", in: args)
        let clear = try MCPArguments.optionalBoolean("force_cache_clear", in: args) ?? true
        let request = CaleCartridgeSwapRESTRequest(
            alias: alias, expectedGenerationID: expectedGen,
            availableUMABytes: umaBytes, forceCacheClear: clear
        )
        do throws(BasaltError) { try request.validate() }
        catch { throw MCPFailure(error) }
        return request
    }

    static func parseCaleComposeArgs(_ args: [String: Any]?) throws(MCPFailure) -> CaleCartridgeComposeRESTRequest {
        let lhs = try MCPArguments.required("lhs_alias", try MCPArguments.string("lhs_alias", in: args))
        let rhs = try MCPArguments.required("rhs_alias", try MCPArguments.string("rhs_alias", in: args))
        let op = try MCPArguments.required("operation", try MCPArguments.string("operation", in: args))
        let outDir = try MCPArguments.required("output_directory", try MCPArguments.string("output_directory", in: args))
        var request = CaleCartridgeComposeRESTRequest(
            lhsAlias: lhs, rhsAlias: rhs, operation: op, outputDirectory: outDir,
            outputAlias: try MCPArguments.string("output_alias", in: args)
        )
        request.lhsWeight = try MCPArguments.number("lhs_weight", in: args)
        request.rhsWeight = try MCPArguments.number("rhs_weight", in: args)
        request.tiesDensity = try MCPArguments.number("ties_density", in: args)
        request.dareDropRate = try MCPArguments.number("dare_drop_rate", in: args)
        request.slerpT = try MCPArguments.number("slerp_t", in: args)
        request.scalingLambda = try MCPArguments.number("scaling_lambda", in: args)
        request.seed = try optionalUInt64("seed", in: args)
        do throws(BasaltError) { try request.validate() }
        catch { throw MCPFailure(error) }
        return request
    }

    static func parseCaleSurgeryCarveArgs(_ args: [String: Any]?) throws(MCPFailure) -> CaleSurgeryCarveRequest {
        let specPath = try MCPArguments.required("spec_path", try MCPArguments.string("spec_path", in: args))
        guard !specPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidParams("spec_path must not be empty")
        }
        let mode = try MCPArguments.string("mode", in: args)
        if let mode, !["specialist_6b", "micro_jev_0p5", "micro_jev_0p1"].contains(mode) {
            throw .invalidParams("mode must be specialist_6b, micro_jev_0p5, or micro_jev_0p1")
        }
        let auditOnly = try MCPArguments.optionalBoolean("audit_only", in: args) ?? false
        let outDir = try MCPArguments.string("out_dir", in: args)
        if !auditOnly {
            guard let outDir, !outDir.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidParams("out_dir is required unless audit_only is true")
            }
        }
        let verifyReload = try MCPArguments.optionalBoolean("verify_reload", in: args) ?? true
        return CaleSurgeryCarveRequest(
            specPath: specPath, mode: mode, auditOnly: auditOnly, outDir: outDir, verifyReload: verifyReload
        )
    }

    static func optionalUInt64(_ key: String, in args: [String: Any]?) throws(MCPFailure) -> UInt64? {
        guard let raw = MCPArguments.present(key, in: args) else { return nil }
        guard !MCPArguments.isJSONBoolean(raw) else { throw .invalidParams("\(key) must be a non-negative integer") }
        if let v = raw as? UInt64 { return v }
        if let v = raw as? Int, v >= 0 { return UInt64(v) }
        if let v = raw as? Int64, v >= 0 { return UInt64(v) }
        throw .invalidParams("\(key) must be a non-negative integer")
    }

    static func optionalInt64(_ key: String, in args: [String: Any]?) throws(MCPFailure) -> Int64? {
        guard let raw = MCPArguments.present(key, in: args) else { return nil }
        guard !MCPArguments.isJSONBoolean(raw) else { throw .invalidParams("\(key) must be an integer") }
        if let v = raw as? Int64 { return v }
        if let v = raw as? Int { return Int64(v) }
        throw .invalidParams("\(key) must be an integer")
    }
}
