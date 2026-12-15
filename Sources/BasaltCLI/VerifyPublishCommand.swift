import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct VerifyPublishSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "verify-publish",
        abstract: "Standalone pre-publish check for shards, mixed-quant headers, tokenizer IDs, and chat template"
    )

    @Argument(help: "Cached repo id (org/name) or local checkpoint directory path")
    var source: String

    @Flag(name: .long, help: "Output in machine-readable JSON format")
    var json: Bool = false

    @Flag(name: .customLong("strict-warnings"), help: "Treat warnings (such as mixed-quant headers) as errors")
    var strictWarnings: Bool = false

    @Flag(name: .customLong("skip-tokenizer-runtime"), help: "Validate tokenizer.json schema/IDs without loading runtime tokenizer")
    var skipTokenizerRuntime: Bool = false

    @Flag(name: .customLong("skip-chat-template"), help: "Skip chat template rendering check")
    var skipChatTemplate: Bool = false

    @Option(name: .customLong("reference-chat-render"), help: "Path to expected byte-equal chat template render file")
    var referenceChatRender: String?

    mutating func run() async throws {
        let directory = try PublishSubcommand.resolveSourceDirectory(source)
        var referenceText: String? = nil
        if let referenceChatRender {
            let expanded = (referenceChatRender as NSString).expandingTildeInPath
            let data = try PosixIO.readRegularFile(path: expanded, maxBytes: 4 * 1_048_576)
            referenceText = String(decoding: data, as: UTF8.self)
        }
        let options = ArtifactPublishOptions(
            checkTokenizerRuntime: !skipTokenizerRuntime,
            checkChatTemplate: !skipChatTemplate,
            referenceChatRender: referenceText,
            strictWarnings: strictWarnings
        )
        let report = await ArtifactPublishVerifier.verify(at: directory, options: options)
        if json {
            try printJSON(report)
        } else {
            printReport(report)
        }
        if !report.passed {
            throw ExitCode.failure
        }
    }

    private func printReport(_ report: ArtifactPublishReport) {
        print("\nPublish Verification: \(report.directory)")
        print("  Shards: \(report.shards)  Tensors: \(report.tensors)")
        for check in report.checks {
            let badge = check.passed ? green("✓") : red("✗")
            print("  \(badge) \(check.name): \(check.detail)")
        }
        for warning in report.warnings {
            print(yellow("  ! \(warning)"))
        }
        for error in report.errors {
            print(red("  • \(error)"))
        }
        print()
    }
}
