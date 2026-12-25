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
        guard (0 ... 10_000).contains(calibrationSteps) else {
            throw ValidationError("--calibration-steps must be in 0...10000")
        }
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
            let base = try SolverBTXCLIHelpers.loadStrictV4Checkpoint(at: request.basePath, flagName: "--base")
            let outputURL = SolverBTXCLIHelpers.resolvedURL(for: request.outputPath)
            let baseURL = SolverBTXCLIHelpers.resolvedURL(for: request.basePath)
            let inputURLs = [baseURL] + request.teacherPaths.map { SolverBTXCLIHelpers.resolvedURL(for: $0) }
            try SolverBTXCLIHelpers.validateOutputDirectory(outputURL: outputURL, inputURLs: inputURLs)
            let teachers = try SolverBTXCLIHelpers.loadTeachers(paths: request.teacherPaths, config: base.config)
            let plan = try SolverBTXUpcyclingPlanner.planDefault(
                routerDims: SolverBTXRouterDims(config: base.config), adapters: teachers.map(\.spec)
            )
            let baseExperts = base.model.blocks.map { SolverBTXBaseExpertWeights(expert: $0.moe.sharedExperts[0]) }
            let adaptersByLayer = SolverBTXCLIHelpers.buildAdaptersByLayer(plan: plan, teachers: teachers, layerCount: base.config.condLayers)
            _ = try SolverBTXUpcycler.upcycle(plan: plan, model: base.model, baseExpertsByLayer: baseExperts, adaptersByLayer: adaptersByLayer)
            if request.calibrationSteps > 0 { try SolverBTXCLIHelpers.calibrateLoadBias(model: base.model, steps: request.calibrationSteps) }
            let familyAssignments = plan.slotAssignments.sorted { $0.slotIndex < $1.slotIndex }.map(\.macroFamily.tsv4Family)
            let parentURL = outputURL.deletingLastPathComponent()
            try FileManager.default.createDirectory(at: parentURL, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let stagingURL = parentURL.appending(path: ".\(outputURL.lastPathComponent).stage-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: stagingURL, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
            var committed = false
            defer {
                if !committed { try? FileManager.default.removeItem(at: stagingURL) }
            }
            let saved = try SolverDualRouterV4Loader.save(model: base.model, to: stagingURL, familyAssignments: familyAssignments)
            let report: SolverV4VerifyReport? = request.skipVerify ? nil : try V4VerifySubcommand.execute(SolverV4VerifyRequest(
                checkpointPath: stagingURL.path, basePath: request.basePath,
                teacherPaths: request.teacherPaths, verifyOptions: request.verifyOptions
            ))
            if report?.passed ?? true {
                try SolverBTXCLIHelpers.promoteStagedDirectory(from: stagingURL, to: outputURL)
                committed = true
            }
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
