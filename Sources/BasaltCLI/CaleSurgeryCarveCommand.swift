import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

public struct CaleSurgeryCommand: AsyncParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "surgery",
        abstract: "Zero-SGD model surgery commands including CALE sub-neuron circuit carving",
        subcommands: [CaleSurgeryCarveCommand.self]
    )

    public init() {}
}

public struct CaleSurgeryCarveCommand: AsyncParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "carve",
        abstract: "Zero-SGD sub-neuron circuit carving for CALE cartridges (#1818)"
    )

    @Option(name: .long, help: "Path to the CALE carve specification JSON file")
    public var spec: String

    @Flag(name: .customLong("audit-only"), help: "Run zero-overlap audit only without touching weights or writing output")
    public var auditOnly: Bool = false

    @Option(name: .long, help: "Carve mode: specialist_6b, micro_jev_0p5, or micro_jev_0p1")
    public var mode: String?

    @Option(name: [.customLong("out"), .customLong("out-dir")], help: "Output directory for packed_moe safetensors and cartridge_meta.json")
    public var out: String?

    public init() {}

    public func buildSurgeryArguments() -> [String] {
        var args = ["carve", "--spec", spec]
        if let mode { args.append(contentsOf: ["--mode", mode]) }
        if auditOnly { args.append("--audit-only") }
        if let out { args.append(contentsOf: ["--out-dir", out]) }
        return args
    }

    public func execute(
        allowedRoots: [URL] = CaleCommandCore.defaultAllowedRoots()
    ) throws -> (report: CaleCarveExecutionReport, json: String) {
        let options: CaleSurgeryCarveOptions
        do {
            options = try CaleCommandCore.parseSurgery(
                buildSurgeryArguments(),
                allowedRoots: allowedRoots,
                requireExistingInputs: true
            )
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        let carveSpec = try CaleCircuitCarverMLX.loadSpec(from: options.specPath, allowedRoots: allowedRoots)
        let config = Self.buildCarveConfig(mode: options.mode, spec: carveSpec)
        let donorWeights: CaleDonorMoEWeights?
        if options.auditOnly {
            donorWeights = nil
        } else {
            _ = try CaleCircuitCarverMLX.auditOverlap(spec: carveSpec)
            donorWeights = try CaleCircuitCarverMLX.loadDonorWeights(
                from: carveSpec, specPath: options.specPath, allowedRoots: allowedRoots
            )
        }
        let outURL = options.outDir.map { URL(fileURLWithPath: $0, isDirectory: true) }
        let report = try CaleCircuitCarverMLX.carve(
            spec: carveSpec,
            donorWeights: donorWeights,
            config: config,
            auditOnly: options.auditOnly,
            outputDirectory: outURL,
            allowedRoots: allowedRoots
        )
        return (report, try Self.encodeJSON(report))
    }

    public mutating func run() async throws {
        let (_, json) = try execute()
        print(json)
    }

    public static func buildCarveConfig(
        mode: CaleSurgeryCarveMode,
        spec: CaleCarveSpec
    ) -> CaleCarveConfig {
        let (carveMode, defaultFloor): (CaleCarveMode, Int) = switch mode {
        case .specialist6B: (.specialist6B, 2)
        case .microJev0p5: (.microJev0p5, 0)
        case .microJev0p1: (.microJev0p1, 0)
        }
        return CaleCarveConfig(
            mode: carveMode,
            floorPerExpert: spec.floorPerExpert ?? defaultFloor,
            accordionFlat: spec.accordionFlat ?? true,
            bucketWidths: spec.bucketWidths ?? CaleCarveConfig.defaultBucketWidths,
            recoveryAlpha: spec.recoveryAlpha ?? CaleCarveConfig.defaultRecoveryAlpha
        )
    }

    public static func encodeJSON(_ report: CaleCarveExecutionReport) throws(BasaltError) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        let data: Data
        do {
            data = try encoder.encode(report)
        } catch {
            throw .inferenceError("cale: failed to encode carve execution report: \(error.localizedDescription)")
        }
        return String(decoding: data, as: UTF8.self)
    }
}
