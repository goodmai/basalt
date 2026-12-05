import BasaltCore

private struct MCPAdapterOptions {
    let adaLoRATargetRank: Int?
    let oftBlock: Int?
    let oftParamText: String?
    let oftShared: Bool?
    let phmDim: Int?
    let phmShared: Bool?
    let loraAlpha: Float?
    let useRSLoRA: Bool?
}

extension AdapterMethod {
    static func fromMCP(_ args: [String: Any]?, fallbackRank: Int) throws(MCPFailure) -> AdapterMethod? {
        let methodText = try MCPArguments.string("adapterMethod", in: args)
        let options = MCPAdapterOptions(
            adaLoRATargetRank: try MCPArguments.integer("adaloraTargetRank", in: args, Self.allowedRanks),
            oftBlock: try MCPArguments.integer("oftBlockSize", in: args, Self.allowedBlockSizes),
            oftParamText: try MCPArguments.string("oftParameterization", in: args),
            oftShared: try MCPArguments.optionalBoolean("oftBlockShared", in: args),
            phmDim: try MCPArguments.integer("phmHypercomplexDim", in: args, Self.allowedHypercomplexDims),
            phmShared: try MCPArguments.optionalBoolean("phmSharedBasis", in: args),
            loraAlpha: try MCPArguments.number("loraAlpha", in: args),
            useRSLoRA: try MCPArguments.optionalBoolean("useRSLoRA", in: args)
        )
        guard let chosen = resolvedMethodName(
            explicit: methodText,
            hasAdaLoRA: options.adaLoRATargetRank != nil,
            hasOFT: options.oftBlock != nil || options.oftParamText != nil || options.oftShared != nil,
            hasPHM: options.phmDim != nil || options.phmShared != nil,
            hasLoRAScale: options.loraAlpha != nil || options.useRSLoRA != nil
        ) else {
            return nil
        }
        let method = try buildFromMCP(chosen: chosen, fallbackRank: fallbackRank, options: options)
        do {
            try method.validate(prefix: "adapter")
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
        return method
    }

    private static func resolvedMethodName(
        explicit: String?,
        hasAdaLoRA: Bool,
        hasOFT: Bool,
        hasPHM: Bool,
        hasLoRAScale: Bool
    ) -> String? {
        if let explicit { return explicit }
        if hasAdaLoRA { return "adalora" }
        if hasOFT { return "oft" }
        if hasPHM { return "phm" }
        if hasLoRAScale { return "lora" }
        return nil
    }

    private static func buildFromMCP(
        chosen: String,
        fallbackRank: Int,
        options: MCPAdapterOptions
    ) throws(MCPFailure) -> AdapterMethod {
        let hasScaleOverride = options.loraAlpha != nil || options.useRSLoRA != nil
        switch chosen {
        case "lora":
            let scale = try resolveMCPScale(rank: fallbackRank, options: options)
            return .lora(rank: fallbackRank, scale: scale)
        case "dora":
            let scale = try resolveMCPScale(rank: fallbackRank, options: options)
            return .dora(rank: fallbackRank, scale: scale)
        case "adalora":
            let scale = try resolveMCPScale(rank: fallbackRank, options: options)
            return .adalora(
                initRank: fallbackRank,
                targetAverageRank: options.adaLoRATargetRank ?? max(1, fallbackRank / 2),
                scale: scale
            )
        case "phm":
            if hasScaleOverride {
                throw .invalidParams("loraAlpha and useRSLoRA apply to lora, dora or adalora only")
            }
            return .phm(
                hypercomplexDim: options.phmDim ?? 8,
                factorRank: fallbackRank,
                sharedBasis: options.phmShared ?? true
            )
        case "oft":
            if hasScaleOverride {
                throw .invalidParams("loraAlpha and useRSLoRA apply to lora, dora or adalora only")
            }
            let param = try parseOFTParameterization(options.oftParamText)
            return .oft(
                blockSize: options.oftBlock ?? 16,
                parameterization: param,
                blockShared: options.oftShared ?? false
            )
        default:
            throw .invalidParams("adapterMethod must be lora, dora, adalora, phm or oft")
        }
    }

    private static func resolveMCPScale(rank: Int, options: MCPAdapterOptions) throws(MCPFailure) -> Float {
        do {
            return try AdapterScalePolicy.resolveScale(
                rank: rank,
                loraAlpha: options.loraAlpha,
                useRSLoRA: options.useRSLoRA ?? false,
                prefix: "adapter"
            )
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
    }

    private static func parseOFTParameterization(_ text: String?) throws(MCPFailure) -> OrthogonalParameterization {
        guard let text else { return .cayley }
        guard let parsed = OrthogonalParameterization(rawValue: text) else {
            throw .invalidParams("oftParameterization must be cayley or matrixExp")
        }
        return parsed
    }
}

extension TrainRequest {
    static let taskCounts = 2...10_000

    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let heldOut = MCPArguments.present("heldOut", in: args)
        guard let heldOut = heldOut as? [String], ResearchCall.comparePrompts.contains(heldOut.count) else {
            throw .invalidParams("heldOut must be an array of \(ResearchCall.comparePrompts) general prompts the quality gate checks the adapter on")
        }
        var gate = GateRequest(heldOut: heldOut)
        try gate.readLimits(args)
        let count = try MCPArguments.integer("count", in: args, Self.taskCounts) ?? 200
        let seed = try MCPArguments.integer("seed", in: args, ResearchCall.nonNegative) ?? 0
        let file = try MCPArguments.string("file", in: args)
        self.init(tasks: file.map(TrainingTasks.file) ?? .arithmetic(count: count, seed: UInt64(seed)), gate: gate)
        teacher = try MCPArguments.string("teacher", in: args)
        teacherModel = try MCPArguments.string("teacherModel", in: args)
        layers = try MCPArguments.integers("layers", in: args)
        experts = try MCPArguments.integers("experts", in: args)
        rank = try MCPArguments.integer("rank", in: args, ResearchCall.nonNegative) ?? rank
        method = try AdapterMethod.fromMCP(args, fallbackRank: rank)
        iterations = try MCPArguments.integer("iterations", in: args, ResearchCall.nonNegative) ?? iterations
        learningRate = try MCPArguments.number("learningRate", in: args) ?? learningRate
        optimizer = try TrainingOptimizerKind.fromMCP(args) ?? optimizer
        optimizerOptions = try TrainingOptimizerOptions.fromMCP(args, kind: optimizer)
        output = try MCPArguments.string("output", in: args)
    }
}

extension ResearchTool {
    static var adapterMethodProperties: [String: Any] {
        [
            "adapterMethod": ["type": "string", "enum": ["lora", "dora", "adalora", "phm", "oft"], "description": "Adapter parameterization (default lora)"],
            "adaloraTargetRank": [
                "type": "integer",
                "minimum": AdapterMethod.allowedRanks.lowerBound,
                "maximum": AdapterMethod.allowedRanks.upperBound,
                "description": "adalora: target average rank after importance pruning (default rank / 2)",
            ],
            "oftBlockSize": [
                "type": "integer",
                "minimum": AdapterMethod.allowedBlockSizes.lowerBound,
                "maximum": AdapterMethod.allowedBlockSizes.upperBound,
                "description": "oft: diagonal block size dividing adapted input dimensions (default 16)",
            ],
            "oftParameterization": [
                "type": "string",
                "enum": OrthogonalParameterization.allCases.map(\.rawValue),
                "description": "oft: orthogonal map from skew-symmetric generators (default cayley)",
            ],
            "oftBlockShared": [
                "type": "boolean",
                "description": "oft: share one orthogonal block across all blocks within each projection (default false)",
            ],
            "phmHypercomplexDim": [
                "type": "integer",
                "minimum": AdapterMethod.allowedHypercomplexDims.lowerBound,
                "maximum": AdapterMethod.allowedHypercomplexDims.upperBound,
                "description": "phm: hypercomplex algebra dimension (default 8)",
            ],
            "phmSharedBasis": [
                "type": "boolean",
                "description": "phm: share hypercomplex basis across adapted projections (default true)",
            ],
            "loraAlpha": [
                "type": "number",
                "description": "lora/dora/adalora: LoRA scaling alpha (scale = alpha / r, or alpha / sqrt(r) with useRSLoRA)",
            ],
            "useRSLoRA": [
                "type": "boolean",
                "description": "lora/dora/adalora: use rank-stabilized scaling alpha / sqrt(r) (default false)",
            ],
        ]
    }
}
