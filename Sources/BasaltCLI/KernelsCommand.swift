import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

public struct KernelsCommand: AsyncParsableCommand {
    public init() {}

    public static let configuration = CommandConfiguration(
        commandName: "kernels",
        abstract: "Inspect and admit external Metal kernel bundles (#1308)",
        subcommands: [Import.self],
        defaultSubcommand: Import.self
    )

    public struct Import: AsyncParsableCommand {
        public init() {}

        public static let configuration = CommandConfiguration(
            commandName: "import",
            abstract: "Validate an external Metal kernel bundle manifest, SHA-256 digest, and #228 Metal admission"
        )

        @Argument(help: "Path to external Metal kernel bundle directory")
        public var bundle: String

        @Flag(name: .customLong("dry-run"), help: "Validate manifest and SHA-256 digest offline without Metal compilation")
        public var dryRun: Bool = false

        @Flag(name: .long, help: "Emit JSON admission receipt")
        public var json: Bool = false

        public mutating func validate() throws {
            let trimmed = bundle.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, !trimmed.contains("\0") else {
                throw ValidationError("bundle path cannot be empty")
            }
        }

        public mutating func run() async throws {
            let receipt = try Self.executeImport(bundlePath: bundle, dryRun: dryRun)
            if json {
                let data = try Self.encodeJSON(receipt)
                print(String(decoding: data, as: UTF8.self))
            } else {
                print(Self.formatSummary(receipt))
            }
            if !receipt.passed {
                throw ExitCode.failure
            }
        }

        public static func executeImport(
            bundlePath: String,
            dryRun: Bool
        ) throws(BasaltError) -> ExternalKernelAdmissionReceipt {
            let expanded = (bundlePath as NSString).expandingTildeInPath
            let bundleURL = URL(fileURLWithPath: expanded)
            let loaded = try ExternalKernelBundleLoader.load(from: bundleURL)
            if dryRun {
                let manifest = loaded.manifest
                return ExternalKernelAdmissionReceipt(
                    kernelName: manifest.kernelName,
                    sourceSHA256: loaded.digestHex,
                    passed: true,
                    dryRun: true,
                    maxAbsDiff: 0.0,
                    tolerance: manifest.tolerance
                ).withDetails(
                    outputShapes: manifest.outputSpecs.map(\.shape),
                    outputDTypes: manifest.outputSpecs.map { $0.dtype.rawValue },
                    allFinite: true,
                    deviceName: "dry-run",
                    failureReason: nil
                )
            }
            return try ExternalMetalKernelAdmission.smokeVerify(bundle: loaded)
        }

        public static func encodeJSON(_ receipt: ExternalKernelAdmissionReceipt) throws(BasaltError) -> Data {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            encoder.nonConformingFloatEncodingStrategy = .convertToString(
                positiveInfinity: "Infinity",
                negativeInfinity: "-Infinity",
                nan: "NaN"
            )
            do {
                return try encoder.encode(receipt)
            } catch {
                throw .invalidRequestStructure(
                    details: "failed to encode ExternalKernelAdmissionReceipt: \(error.localizedDescription)"
                )
            }
        }

        public static func formatSummary(_ receipt: ExternalKernelAdmissionReceipt) -> String {
            let status = receipt.passed ? "PASS" : "FAIL"
            let mode = receipt.dryRun ? "dry-run" : "metal-smoke"
            let base = "[\(status)] \(receipt.kernelName) (\(mode)) sha256=\(receipt.sourceSHA256) device=\(receipt.deviceName) finite=\(receipt.allFinite)"
            if let reason = receipt.failureReason {
                return "\(base) reason=\(reason)"
            }
            return base
        }
    }
}
