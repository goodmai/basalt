import ArgumentParser
import BasaltCore
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Darwin
import Foundation
import MLX

struct SolverBTXVerifyOptions: Sendable, Equatable {
    let parityTolerance: Float
    let balanceTolerance: Double?
    let allowDeadExperts: Bool

    init(parityTolerance: Float = 1e-4, balanceTolerance: Double? = nil, allowDeadExperts: Bool = false) {
        self.parityTolerance = parityTolerance; self.balanceTolerance = balanceTolerance; self.allowDeadExperts = allowDeadExperts
    }

    func validate() throws {
        guard parityTolerance.isFinite, parityTolerance > 0 else {
            throw ValidationError("--parity-tolerance must be finite and positive")
        }
        if let balanceTolerance {
            guard balanceTolerance.isFinite, balanceTolerance > 0, balanceTolerance <= 1.0 else {
                throw ValidationError("--balance-tolerance must be finite in (0, 1]")
            }
        }
    }
}

struct SolverBTXUpcycleRequest: Sendable, Equatable {
    let basePath, outputPath: String
    let teacherPaths: [String]
    let calibrationSteps: Int
    let skipVerify: Bool
    let verifyOptions: SolverBTXVerifyOptions

    init(
        basePath: String, teacherPaths: [String], outputPath: String,
        calibrationSteps: Int = 0, skipVerify: Bool = false,
        verifyOptions: SolverBTXVerifyOptions = SolverBTXVerifyOptions()
    ) {
        self.basePath = basePath; self.teacherPaths = teacherPaths; self.outputPath = outputPath
        self.calibrationSteps = calibrationSteps; self.skipVerify = skipVerify; self.verifyOptions = verifyOptions
    }

    func validate() throws {
        try SolverBTXCLIHelpers.validatePath(basePath, flagName: "--base")
        try SolverBTXCLIHelpers.validatePath(outputPath, flagName: "--output")
        guard !teacherPaths.isEmpty else { throw ValidationError("Provide at least one --teacher directory") }
        for path in teacherPaths { try SolverBTXCLIHelpers.validatePath(path, flagName: "--teacher") }
        guard calibrationSteps >= 0 else { throw ValidationError("--calibration-steps must be non-negative") }
        try verifyOptions.validate()
    }
}

struct SolverV4VerifyRequest: Sendable, Equatable {
    let checkpointPath: String
    let basePath: String?
    let teacherPaths: [String]
    let verifyOptions: SolverBTXVerifyOptions

    init(
        checkpointPath: String, basePath: String? = nil, teacherPaths: [String] = [],
        verifyOptions: SolverBTXVerifyOptions = SolverBTXVerifyOptions()
    ) {
        self.checkpointPath = checkpointPath; self.basePath = basePath
        self.teacherPaths = teacherPaths; self.verifyOptions = verifyOptions
    }

    func validate() throws {
        try SolverBTXCLIHelpers.validatePath(checkpointPath, flagName: "--checkpoint")
        if let basePath { try SolverBTXCLIHelpers.validatePath(basePath, flagName: "--base") }
        for path in teacherPaths { try SolverBTXCLIHelpers.validatePath(path, flagName: "--teacher") }
        guard (basePath == nil) == teacherPaths.isEmpty else {
            throw ValidationError("--base and --teacher must be provided together for teacher parity verification")
        }
        try verifyOptions.validate()
    }
}

public struct SolverV4VerifyReport: Sendable, Codable, Equatable {
    public let checkpointDirectory, architecture: String
    public let schemaVersion, layerCount, routedExpertCount, tensorCount, totalDeadExperts: Int
    public let requiresExternalAdapters, forwardFinite, shapesValid, biasValid: Bool
    public let teacherParityChecked, teacherParityPassed, passed: Bool
    public let maxBiasResidual, maxBiasMagnitude: Float
    public let maxLoadBalanceViolation: Double
    public let maxTeacherParityDiff: Float?
    public let perLayerTelemetry: [TSV4RouterTelemetry]
    public let failures: [String]

    enum CodingKeys: String, CodingKey {
        case checkpointDirectory = "checkpoint_directory", schemaVersion = "schema_version", architecture
        case requiresExternalAdapters = "requires_external_adapters", layerCount = "layer_count"
        case routedExpertCount = "routed_expert_count", tensorCount = "tensor_count"
        case forwardFinite = "forward_finite", shapesValid = "shapes_valid", biasValid = "bias_valid"
        case maxBiasResidual = "max_bias_residual", maxBiasMagnitude = "max_bias_magnitude"
        case totalDeadExperts = "total_dead_experts", maxLoadBalanceViolation = "max_load_balance_violation"
        case perLayerTelemetry = "per_layer_telemetry", teacherParityChecked = "teacher_parity_checked"
        case maxTeacherParityDiff = "max_teacher_parity_diff", teacherParityPassed = "teacher_parity_passed"
        case passed, failures
    }
}

public struct SolverBTXUpcycleSummary: Sendable, Codable, Equatable {
    public let schemaVersion, teacherCount, routedExpertCount, layerCount, calibrationSteps, totalDeadExperts: Int
    public let architecture, basePath, outputDirectory, outputManifestPath, verificationStatus: String
    public let requiresExternalAdapters, verificationPassed: Bool
    public let teacherNames: [String]
    public let maxBiasResidual, maxBiasMagnitude: Float
    public let maxLoadBalanceViolation: Double
    public let maxTeacherParityDiff: Float?
    public let verification: SolverV4VerifyReport?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version", architecture, requiresExternalAdapters = "requires_external_adapters"
        case basePath = "base_path", outputDirectory = "output_directory", outputManifestPath = "output_manifest_path"
        case teacherCount = "teacher_count", teacherNames = "teacher_names"
        case routedExpertCount = "routed_expert_count", layerCount = "layer_count"
        case calibrationSteps = "calibration_steps", maxBiasResidual = "max_bias_residual"
        case maxBiasMagnitude = "max_bias_magnitude", maxLoadBalanceViolation = "max_load_balance_violation"
        case totalDeadExperts = "total_dead_experts", maxTeacherParityDiff = "max_teacher_parity_diff"
        case verificationStatus = "verification_status", verificationPassed = "verification_passed", verification
    }
}

extension SolverCommand {
    struct BTXUpcycleSubcommand: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "btx-upcycle",
            abstract: "Upcycle domain DoRA/LoRA teachers into a monolithic TS-LAJEPA-MoE-v4 checkpoint"
        )

        @Option(name: .long, help: "Path to base TS-LAJEPA-MoE-v4 checkpoint directory.") var base: String
        @Option(name: .long, parsing: .singleValue, help: "Teacher adapter directory (adapter_spec.json + adapter.safetensors).") var teacher: [String] = []
        @Option(name: .long, help: "Output directory for the upcycled TS-LAJEPA-MoE-v4 checkpoint.") var output: String
        @Option(name: .long, help: "Router 2 routerLoadBias calibration steps.") var calibrationSteps: Int = 0
        @Option(name: .long, help: "Optional maximum Router 2 load balance violation in (0, 1].") var balanceTolerance: Double?
        @Option(name: .long, help: "Maximum allowed teacher zero-forgetting parity error.") var parityTolerance: Float = 1e-4
        @Flag(name: .long, help: "Skip post-save v4-verify and zero-forgetting parity check.") var skipVerify: Bool = false
        @Flag(name: .long, help: "Allow dead experts during post-save verification.") var allowDeadExperts: Bool = false
        @Flag(name: .long, help: "Emit structured JSON summary.") var json: Bool = false

        private var request: SolverBTXUpcycleRequest {
            let opts = SolverBTXVerifyOptions(parityTolerance: parityTolerance, balanceTolerance: balanceTolerance, allowDeadExperts: allowDeadExperts)
            return SolverBTXUpcycleRequest(basePath: base, teacherPaths: teacher, outputPath: output, calibrationSteps: calibrationSteps, skipVerify: skipVerify, verifyOptions: opts)
        }

        mutating func validate() throws { try request.validate() }

        mutating func run() async throws {
            let summary = try Self.execute(request)
            if json {
                try SolverBTXCLIHelpers.printJSON(summary)
            } else {
                print(String(
                    format: "BTX_UPCYCLE schema=v%d teachers=%d experts=%d bias_res=%.2e violation=%.4f dead=%d verify=%@",
                    summary.schemaVersion, summary.teacherCount, summary.routedExpertCount,
                    summary.maxBiasResidual, summary.maxLoadBalanceViolation, summary.totalDeadExperts, summary.verificationStatus
                ))
            }
            if !summary.verificationPassed { throw ExitCode.failure }
        }

        static func execute(_ request: SolverBTXUpcycleRequest) throws -> SolverBTXUpcycleSummary {
            try request.validate()
            let base = try SolverBTXCLIHelpers.loadStrictV4Checkpoint(at: request.basePath)
            let teachers = try SolverBTXCLIHelpers.loadTeachers(paths: request.teacherPaths, config: base.config)
            let plan = try SolverBTXUpcyclingPlanner.planDefault(
                routerDims: SolverBTXRouterDims(config: base.config), adapters: teachers.map(\.spec)
            )
            let baseExperts = base.model.blocks.map { SolverBTXBaseExpertWeights(expert: $0.moe.sharedExperts[0]) }
            let adaptersByLayer = SolverBTXCLIHelpers.buildAdaptersByLayer(plan: plan, teachers: teachers, layerCount: base.config.condLayers)
            _ = try SolverBTXUpcycler.upcycle(plan: plan, model: base.model, baseExpertsByLayer: baseExperts, adaptersByLayer: adaptersByLayer)
            if request.calibrationSteps > 0 { try SolverBTXCLIHelpers.calibrateLoadBias(model: base.model, steps: request.calibrationSteps) }
            let outputURL = SolverBTXCLIHelpers.resolvedURL(for: request.outputPath)
            let familyAssignments = plan.slotAssignments.sorted { $0.slotIndex < $1.slotIndex }.map(\.macroFamily.tsv4Family)
            let saved = try SolverDualRouterV4Loader.save(model: base.model, to: outputURL, familyAssignments: familyAssignments)
            let report: SolverV4VerifyReport? = request.skipVerify ? nil : try V4VerifySubcommand.execute(SolverV4VerifyRequest(
                checkpointPath: outputURL.path, basePath: request.basePath,
                teacherPaths: request.teacherPaths, verifyOptions: request.verifyOptions
            ))
            let fallbackStats = report == nil ? try SolverBTXCLIHelpers.evaluateRouterStats(model: base.model) : nil
            return SolverBTXUpcycleSummary(
                schemaVersion: report?.schemaVersion ?? saved.schemaVersion, teacherCount: teachers.count,
                routedExpertCount: report?.routedExpertCount ?? saved.config.numRoutedExperts,
                layerCount: report?.layerCount ?? saved.config.condLayers,
                calibrationSteps: request.calibrationSteps, totalDeadExperts: report?.totalDeadExperts ?? fallbackStats?.totalDead ?? 0,
                architecture: report?.architecture ?? saved.architecture, basePath: request.basePath,
                outputDirectory: outputURL.path, outputManifestPath: outputURL.appending(path: SolverDualRouterV4Loader.manifestFilename).path,
                verificationStatus: report.map { $0.passed ? "passed" : "failed" } ?? "skipped",
                requiresExternalAdapters: report?.requiresExternalAdapters ?? saved.requiresExternalAdapters,
                verificationPassed: report?.passed ?? true, teacherNames: teachers.map(\.spec.adapterName),
                maxBiasResidual: report?.maxBiasResidual ?? fallbackStats?.bias.maxResidual ?? 0,
                maxBiasMagnitude: report?.maxBiasMagnitude ?? fallbackStats?.bias.maxMagnitude ?? 0,
                maxLoadBalanceViolation: report?.maxLoadBalanceViolation ?? fallbackStats?.maxViolation ?? 0,
                maxTeacherParityDiff: report?.maxTeacherParityDiff, verification: report
            )
        }
    }
}

extension SolverCommand {
    struct V4VerifySubcommand: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "v4-verify",
            abstract: "Verify a monolithic TS-LAJEPA-MoE-v4 checkpoint, forward sanity, Router 2 balance, and optional teacher parity"
        )

        @Option(name: .long, help: "Path to TS-LAJEPA-MoE-v4 checkpoint directory.") var checkpoint: String
        @Option(name: .long, help: "Optional base TS-LAJEPA-MoE-v4 checkpoint directory for teacher parity.") var base: String?
        @Option(name: .long, parsing: .singleValue, help: "Optional teacher adapter directory for zero-forgetting parity.") var teacher: [String] = []
        @Option(name: .long, help: "Maximum allowed teacher zero-forgetting parity error.") var parityTolerance: Float = 1e-4
        @Option(name: .long, help: "Optional maximum Router 2 load balance violation in (0, 1].") var balanceTolerance: Double?
        @Flag(name: .long, help: "Allow dead experts without failing verification.") var allowDeadExperts: Bool = false
        @Flag(name: .long, help: "Emit structured JSON report.") var json: Bool = false

        private var request: SolverV4VerifyRequest {
            let opts = SolverBTXVerifyOptions(parityTolerance: parityTolerance, balanceTolerance: balanceTolerance, allowDeadExperts: allowDeadExperts)
            return SolverV4VerifyRequest(checkpointPath: checkpoint, basePath: base, teacherPaths: teacher, verifyOptions: opts)
        }

        mutating func validate() throws { try request.validate() }

        mutating func run() async throws {
            let report = try Self.execute(request)
            if json {
                try SolverBTXCLIHelpers.printJSON(report)
            } else {
                let parity = report.maxTeacherParityDiff.map { String(format: "%.2e", $0) } ?? "n/a"
                print(String(
                    format: "V4_VERIFY schema=v%d passed=%@ dead=%d bias_res=%.2e violation=%.4f parity=%@",
                    report.schemaVersion, report.passed ? "true" : "false", report.totalDeadExperts,
                    report.maxBiasResidual, report.maxLoadBalanceViolation, parity
                ))
            }
            if !report.passed { throw ExitCode.failure }
        }

        static func execute(_ request: SolverV4VerifyRequest) throws -> SolverV4VerifyReport {
            try request.validate()
            let loaded = try SolverBTXCLIHelpers.loadStrictV4Checkpoint(at: request.checkpointPath)
            let forward = try SolverBTXCLIHelpers.checkForward(model: loaded.model)
            let bias = SolverBTXCLIHelpers.checkLoadBias(model: loaded.model)
            let totalDead = forward.telemetry.reduce(0) { $0 + $1.deadExpertCount }
            let maxViolation = forward.telemetry.reduce(0.0) { max($0, $1.loadBalanceViolation) }
            var failures = forward.failures + bias.failures
            if !request.verifyOptions.allowDeadExperts, totalDead > 0 {
                failures.append("router2 has \(totalDead) dead expert slot(s) across \(loaded.config.condLayers) layer(s)")
            }
            if let balanceTolerance = request.verifyOptions.balanceTolerance, maxViolation > balanceTolerance {
                failures.append("router2 load balance violation \(maxViolation) exceeds tolerance \(balanceTolerance)")
            }
            let parity = try request.basePath.map { basePath in
                try SolverBTXCLIHelpers.verifyTeacherParity(
                    checkpoint: loaded, basePath: basePath,
                    teacherPaths: request.teacherPaths, parityTolerance: request.verifyOptions.parityTolerance
                )
            }
            if let parity { failures.append(contentsOf: parity.failures) }
            return SolverV4VerifyReport(
                checkpointDirectory: SolverBTXCLIHelpers.resolvedURL(for: request.checkpointPath).path,
                architecture: loaded.manifest.architecture, schemaVersion: loaded.manifest.schemaVersion,
                layerCount: loaded.config.condLayers, routedExpertCount: loaded.config.numRoutedExperts,
                tensorCount: loaded.manifest.tensorCount, totalDeadExperts: totalDead,
                requiresExternalAdapters: loaded.requiresExternalAdapters, forwardFinite: forward.finite,
                shapesValid: forward.shapesValid, biasValid: bias.valid,
                teacherParityChecked: parity != nil, teacherParityPassed: parity?.passed ?? true,
                passed: failures.isEmpty, maxBiasResidual: bias.maxResidual,
                maxBiasMagnitude: bias.maxMagnitude, maxLoadBalanceViolation: maxViolation,
                maxTeacherParityDiff: parity?.maxDiff, perLayerTelemetry: forward.telemetry, failures: failures
            )
        }
    }
}

struct SolverBTXLoadedTeacher {
    let spec: SolverBTXAdapterSpec
    let layers: [SolverBTXExpertDoRAAdapter]
}

enum SolverBTXCLIHelpers {
    static let adapterSpecFilename = "adapter_spec.json"
    static let adapterWeightsFilename = "adapter.safetensors"
    static let maxSpecBytes = 1024 * 1024
    static let maxBiasMeanResidual: Float = 1e-4

    static func validatePath(_ raw: String, flagName: String) throws {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw ValidationError("\(flagName) must be a non-empty path")
        }
        guard !trimmed.split(separator: "/").contains("..") else {
            throw ValidationError("\(flagName) cannot contain '..' path traversal")
        }
    }

    static func resolvedURL(for rawPath: String) -> URL {
        URL(fileURLWithPath: (rawPath as NSString).expandingTildeInPath).standardizedFileURL
    }

    static func loadStrictV4Checkpoint(at rawPath: String) throws -> LoadedTSV4DualRouterCheckpoint {
        try validatePath(rawPath, flagName: "--checkpoint")
        let dir = resolvedURL(for: rawPath)
        let loaded = try SolverDualRouterV4Loader.load(from: dir)
        if FileManager.default.fileExists(atPath: dir.appending(path: SolverDomainAdapterMerger.configFilename).path) {
            throw TSV4CheckpointError.unexpectedExternalAdapters(schemaVersion: loaded.manifest.schemaVersion)
        }
        return loaded
    }

    static func loadTeachers(paths: [String], config: TSV4DualRouterConfig) throws -> [SolverBTXLoadedTeacher] {
        try paths.map { try loadTeacher(at: $0, layerCount: config.condLayers) }
    }

    static func loadTeacher(at rawPath: String, layerCount: Int) throws -> SolverBTXLoadedTeacher {
        try validatePath(rawPath, flagName: "--teacher")
        let dir = resolvedURL(for: rawPath)
        let specData = try readRegularFile(at: dir.appending(path: adapterSpecFilename).path, maxBytes: maxSpecBytes)
        let spec = try JSONDecoder().decode(SolverBTXAdapterSpec.self, from: specData)
        try spec.validate()
        let weightsPath = dir.appending(path: adapterWeightsFilename).path
        _ = try openRegularFile(at: weightsPath)
        let arrays = try MLX.loadArrays(url: URL(fileURLWithPath: weightsPath))
        let layers = try (0 ..< layerCount).map { i in
            let p = "blocks.\(i)"
            return SolverBTXExpertDoRAAdapter(
                spec: spec, gate: try projection(from: arrays, keyPrefix: "\(p).gate_proj", spec: spec),
                up: try projection(from: arrays, keyPrefix: "\(p).up_proj", spec: spec),
                down: try projection(from: arrays, keyPrefix: "\(p).down_proj", spec: spec)
            )
        }
        return SolverBTXLoadedTeacher(spec: spec, layers: layers)
    }

    static func buildAdaptersByLayer(
        plan: SolverBTXUpcyclingPlan, teachers: [SolverBTXLoadedTeacher], layerCount: Int
    ) -> [[Int: SolverBTXExpertDoRAAdapter]] {
        let byDomain = Dictionary(uniqueKeysWithValues: teachers.map { ($0.spec.domain, $0) })
        return (0 ..< layerCount).map { layerIdx in
            Dictionary(uniqueKeysWithValues: plan.slotAssignments.compactMap { a in
                byDomain[a.domain].map { (a.slotIndex, $0.layers[layerIdx]) }
            })
        }
    }

    static func encodeJSON<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(value)
    }

    static func printJSON<T: Encodable>(_ value: T) throws {
        print(String(decoding: try encodeJSON(value), as: UTF8.self))
    }

    private static func projection(
        from arrays: [String: MLXArray], keyPrefix: String, spec: SolverBTXAdapterSpec
    ) throws -> SolverBTXProjectionDoRA {
        guard let loraA = arrays["\(keyPrefix).lora_a"] else {
            throw SolverBTXUpcyclingError.invalidManifest("missing tensor '\(keyPrefix).lora_a' in teacher '\(spec.adapterName)'")
        }
        guard let loraB = arrays["\(keyPrefix).lora_b"] else {
            throw SolverBTXUpcyclingError.invalidManifest("missing tensor '\(keyPrefix).lora_b' in teacher '\(spec.adapterName)'")
        }
        return SolverBTXProjectionDoRA(loraA: loraA, loraB: loraB, doraMagnitude: arrays["\(keyPrefix).dora_m"])
    }

    private static func openRegularFile(at path: String) throws -> (FileHandle, Int64) {
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw TSV4CheckpointError.missingFile(path) }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        var statBuf = stat()
        guard Darwin.fstat(fd, &statBuf) == 0, (statBuf.st_mode & S_IFMT) == S_IFREG else {
            throw ValidationError("Input '\(path)' is not a regular file")
        }
        return (handle, Int64(statBuf.st_size))
    }

    private static func readRegularFile(at path: String, maxBytes: Int) throws -> Data {
        let (handle, fileSize) = try openRegularFile(at: path)
        guard fileSize <= Int64(maxBytes) else { throw ValidationError("Input '\(path)' exceeds \(maxBytes) byte limit") }
        let data = try handle.read(upToCount: maxBytes + 1) ?? Data()
        guard data.count <= maxBytes else { throw ValidationError("Input '\(path)' exceeds \(maxBytes) byte limit") }
        return data
    }
}

extension SolverBTXCLIHelpers {
    struct ForwardCheckResult { let finite, shapesValid: Bool; let telemetry: [TSV4RouterTelemetry]; let failures: [String] }
    struct BiasCheckResult { let valid: Bool; let maxResidual, maxMagnitude: Float; let failures: [String] }
    struct ParityCheckResult { let maxDiff: Float?; let passed: Bool; let failures: [String] }

    static func calibrationBatch(for config: TSV4DualRouterConfig) throws -> (tokens: MLXArray, goals: MLXArray) {
        if config.observationLength == UnifiedSolverToken.observationLength,
           config.goalLength == UnifiedSolverToken.goalLength,
           config.vocabSize == UnifiedSolverToken.vocabSize,
           config.goalVocabSize == UnifiedSolverToken.goalVocabSize {
            var rubik = try UnifiedRubikEnv(size: 3)
            _ = rubik.scramble(depth: 4, seed: 42)
            let chess = UnifiedBoardEnv(chess: Chess())
            let bg = BackgammonNardeEnv(variant: .shortBackgammon)
            let obs = [rubik.observation, chess.observation, bg.observationTokens()].flatMap { $0.map(Int32.init) }
            let goals = [rubik.goalTokens(solverToMove: true), chess.goalTokens(solverToMove: true), bg.goalTokens(solverToMove: true)].flatMap { $0.map(Int32.init) }
            return (MLXArray(obs).reshaped(3, UnifiedSolverToken.observationLength), MLXArray(goals).reshaped(3, UnifiedSolverToken.goalLength))
        }
        let obs = (0 ..< 3 * config.observationLength).map { Int32(($0 * 17 + 3) % max(1, config.vocabSize)) }
        let goals = (0 ..< 3 * config.goalLength).map { Int32(($0 * 13 + 5) % max(1, config.goalVocabSize)) }
        return (MLXArray(obs).reshaped(3, config.observationLength), MLXArray(goals).reshaped(3, config.goalLength))
    }

    static func calibrateLoadBias(model: SolverDualRouterV4Model, steps: Int) throws {
        let batch = try calibrationBatch(for: model.config)
        for _ in 0 ..< steps {
            let out = model.forwardUnmasked(tokens: batch.tokens, goalTokens: batch.goals, updateLoadBias: false)
            eval(out.layerMoEOutputs.map(\.selectedIndices))
            _ = model.updateAllLoadBiases(from: out.layerMoEOutputs)
        }
    }

    static func evaluateRouterStats(
        model: SolverDualRouterV4Model
    ) throws -> (bias: BiasCheckResult, maxViolation: Double, totalDead: Int) {
        let batch = try calibrationBatch(for: model.config)
        let out = model.forwardUnmasked(tokens: batch.tokens, goalTokens: batch.goals, updateLoadBias: false)
        eval(out.layerMoEOutputs.map(\.selectedIndices))
        let telemetry = model.perLayerTelemetry(from: out.layerMoEOutputs)
        return (checkLoadBias(model: model), telemetry.reduce(0.0) { max($0, $1.loadBalanceViolation) }, telemetry.reduce(0) { $0 + $1.deadExpertCount })
    }

    static func checkForward(model: SolverDualRouterV4Model) throws -> ForwardCheckResult {
        let batch = try calibrationBatch(for: model.config)
        let out = model.forwardUnmasked(tokens: batch.tokens, goalTokens: batch.goals, updateLoadBias: false)
        let tensors = forwardTensors(out)
        eval(tensors + out.layerMoEOutputs.map(\.selectedIndices))
        let shapesValid = forwardShapesMatch(out, config: model.config, batchSize: 3)
        let finite = tensors.allSatisfy(isFinite)
        var failures: [String] = []
        if !shapesValid { failures.append("forward output tensor shapes do not match v4 config") }
        if !finite { failures.append("forward output contains non-finite values") }
        if finite, shapesValid {
            if !MLX.sum(out.policyProbs, axis: -1).asArray(Float.self).allSatisfy({ abs($0 - 1.0) <= 1e-4 }) { failures.append("policyProbs rows do not sum to 1") }
            if !out.value.asArray(Float.self).allSatisfy({ $0 >= -1.0 - 1e-5 && $0 <= 1.0 + 1e-5 }) { failures.append("value head outputs outside [-1, 1]") }
        }
        return ForwardCheckResult(finite: finite, shapesValid: shapesValid, telemetry: model.perLayerTelemetry(from: out.layerMoEOutputs), failures: failures)
    }

    static func checkLoadBias(model: SolverDualRouterV4Model) -> BiasCheckResult {
        var maxResidual: Float = 0
        var maxMagnitude: Float = 0
        var failures: [String] = []
        for (idx, block) in model.blocks.enumerated() {
            let bias = block.moe.routerLoadBias
            guard bias.count == model.config.numRoutedExperts, bias.allSatisfy(\.isFinite) else {
                failures.append("blocks.\(idx).moe.routerLoadBias has invalid length or non-finite entries")
                continue
            }
            let absMean = Float(abs(bias.reduce(0.0) { $0 + Double($1) } / Double(bias.count)))
            let maxMag = bias.reduce(Float(0)) { max($0, abs($1)) }
            maxResidual = max(maxResidual, absMean); maxMagnitude = max(maxMagnitude, maxMag)
            if absMean > maxBiasMeanResidual { failures.append("blocks.\(idx).moe.routerLoadBias mean residual \(absMean) exceeds \(maxBiasMeanResidual)") }
            if maxMag > model.config.maxRouterLoadBias + 1e-5 { failures.append("blocks.\(idx).moe.routerLoadBias magnitude \(maxMag) exceeds \(model.config.maxRouterLoadBias)") }
        }
        return BiasCheckResult(valid: failures.isEmpty, maxResidual: maxResidual, maxMagnitude: maxMagnitude, failures: failures)
    }
}

extension SolverBTXCLIHelpers {
    static func verifyTeacherParity(
        checkpoint: LoadedTSV4DualRouterCheckpoint, basePath: String, teacherPaths: [String], parityTolerance: Float
    ) throws -> ParityCheckResult {
        let base = try loadStrictV4Checkpoint(at: basePath)
        guard base.config.condLayers == checkpoint.config.condLayers,
              base.config.latentDimensions == checkpoint.config.latentDimensions,
              base.config.moeIntermediateSize == checkpoint.config.moeIntermediateSize,
              base.config.numRoutedExperts == checkpoint.config.numRoutedExperts else {
            return ParityCheckResult(maxDiff: nil, passed: false, failures: ["base and checkpoint dimensions do not match"])
        }
        let teachers = try loadTeachers(paths: teacherPaths, config: checkpoint.config)
        let plan = try SolverBTXUpcyclingPlanner.planDefault(
            routerDims: SolverBTXRouterDims(config: checkpoint.config), adapters: teachers.map(\.spec)
        )
        let expectedFamilies = plan.slotAssignments.sorted { $0.slotIndex < $1.slotIndex }.map(\.macroFamily.tsv4Family)
        var failures = checkpoint.manifest.btxPacking
            .filter { $0.familySlotAssignments != expectedFamilies }
            .map { "btxPacking family slot assignments mismatch at \($0.layerPrefix)" }
        let byDomain = Dictionary(uniqueKeysWithValues: teachers.map { ($0.spec.domain, $0) })
        var maxDiff: Float = 0
        for layerIdx in 0 ..< checkpoint.config.condLayers {
            let layerCheck = try checkLayerParity(
                checkpoint: checkpoint.model, base: base.model, layerIdx: layerIdx,
                plan: plan, byDomain: byDomain, parityTolerance: parityTolerance
            )
            guard let layerMax = layerCheck.maxDiff else {
                return ParityCheckResult(maxDiff: nil, passed: false, failures: failures + layerCheck.failures)
            }
            maxDiff = Swift.max(maxDiff, layerMax)
            failures.append(contentsOf: layerCheck.failures)
        }
        return ParityCheckResult(maxDiff: maxDiff, passed: failures.isEmpty, failures: failures)
    }

    private static func checkLayerParity(
        checkpoint: SolverDualRouterV4Model, base: SolverDualRouterV4Model, layerIdx: Int,
        plan: SolverBTXUpcyclingPlan, byDomain: [SolverBTXDomain: SolverBTXLoadedTeacher], parityTolerance: Float
    ) throws -> ParityCheckResult {
        let baseExpert = SolverBTXBaseExpertWeights(expert: base.blocks[layerIdx].moe.sharedExperts[0])
        let x = MLXRandom.normal([4, checkpoint.config.latentDimensions], dtype: .float32, key: MLXRandom.key(UInt64(1367 + layerIdx * 97)))
        let ones = MLXArray.ones([4, 1], dtype: .float32)
        var maxDiff: Float = 0
        var failures: [String] = []
        for assignment in plan.slotAssignments {
            guard let teacher = byDomain[assignment.domain] else {
                failures.append("missing teacher for domain \(assignment.domain.rawValue)")
                continue
            }
            let folded = try SolverBTXUpcycler.foldExpert(
                base: baseExpert, adapter: teacher.layers[layerIdx],
                label: "verify.blocks.\(layerIdx).slot_\(assignment.slotIndex)"
            )
            let diff = compareSlot(
                switchMLP: checkpoint.blocks[layerIdx].moe.switchMLP,
                slot: assignment.slotIndex, folded: folded, x: x, ones: ones
            )
            guard diff.isFinite else {
                return ParityCheckResult(maxDiff: nil, passed: false, failures: ["non-finite parity diff at layer \(layerIdx) slot \(assignment.slotIndex)"])
            }
            maxDiff = Swift.max(maxDiff, diff)
            if diff > parityTolerance {
                failures.append("layer \(layerIdx) slot \(assignment.slotIndex) diff \(diff) exceeds tolerance \(parityTolerance)")
            }
        }
        return ParityCheckResult(maxDiff: maxDiff, passed: failures.isEmpty, failures: failures)
    }

    private static func compareSlot(
        switchMLP: SolverSwitchGLU, slot: Int, folded: TSV4BTXExpertWeights, x: MLXArray, ones: MLXArray
    ) -> Float {
        let gateW = switchMLP.gateProj.weight[slot].asType(.float32)
        let upW = switchMLP.upProj.weight[slot].asType(.float32)
        let downW = switchMLP.downProj.weight[slot].asType(.float32)
        let idx = MLXArray([Int32](repeating: Int32(slot), count: 4)).reshaped(4, 1)
        let actual = switchMLP(x, indices: idx, weights: ones)
        let g = matmul(x, folded.gateWeight.asType(.float32).swappedAxes(-1, -2))
        let u = matmul(x, folded.upWeight.asType(.float32).swappedAxes(-1, -2))
        let expected = matmul((g * MLX.sigmoid(g)) * u, folded.downWeight.asType(.float32).swappedAxes(-1, -2))
        eval(gateW, upW, downW, actual, expected)
        guard [gateW, upW, downW, actual, expected].allSatisfy(isFinite) else { return .nan }
        let dGate = MLX.max(MLX.abs(gateW - folded.gateWeight)).item(Float.self)
        let dUp = MLX.max(MLX.abs(upW - folded.upWeight)).item(Float.self)
        let dDown = MLX.max(MLX.abs(downW - folded.downWeight)).item(Float.self)
        let dFwd = MLX.max(MLX.abs(actual - expected)).item(Float.self)
        return Swift.max(Swift.max(dGate, dUp), Swift.max(dDown, dFwd))
    }

    private static func forwardTensors(_ out: DualRouterV4ForwardOutput) -> [MLXArray] {
        var tensors: [MLXArray] = [
            out.pooledLatent, out.operatorVector, out.policyLogits, out.policyProbs, out.value,
            out.cubelessEquityLogits, out.cubelessEquity5, out.cubelessEquityScalar, out.effectiveValue,
            out.macroOutput.familyLogits, out.macroOutput.headLogits, out.macroOutput.macroSlotBias,
        ]
        for layer in out.layerMoEOutputs { tensors.append(contentsOf: [layer.output, layer.cleanScores, layer.mixtureWeights, layer.entropy]) }
        return tensors
    }

    private static func forwardShapesMatch(_ out: DualRouterV4ForwardOutput, config: TSV4DualRouterConfig, batchSize: Int) -> Bool {
        let d = config.latentDimensions
        let b = batchSize
        let s = config.observationLength
        let expected: [(MLXArray, [Int])] = [
            (out.pooledLatent, [b, d]), (out.operatorVector, [b, config.operatorDimensions]),
            (out.policyLogits, [b, config.actionCount]), (out.policyProbs, [b, config.actionCount]),
            (out.value, [b]), (out.cubelessEquityLogits, [b, 5]), (out.cubelessEquity5, [b, 5]),
            (out.cubelessEquityScalar, [b]), (out.effectiveValue, [b]),
            (out.macroOutput.familyLogits, [b, config.macroFamilyCount]),
            (out.macroOutput.headLogits, [b, config.headFamilyCount]),
            (out.macroOutput.macroSlotBias, [b, config.numRoutedExperts]),
        ]
        guard expected.allSatisfy({ $0.0.shape == $0.1 }), out.layerMoEOutputs.count == config.condLayers else { return false }
        return out.layerMoEOutputs.allSatisfy { layer in
            layer.output.shape == [b, s, d] && layer.cleanScores.shape == [b, s, config.numRoutedExperts]
                && layer.selectedIndices.shape == [b, s, config.tokenTopK]
                && layer.mixtureWeights.shape == [b, s, config.tokenTopK] && layer.entropy.shape == [b, s]
        }
    }

    private static func isFinite(_ array: MLXArray) -> Bool {
        array.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
    }
}
