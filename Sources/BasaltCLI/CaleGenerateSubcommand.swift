import ArgumentParser
import BasaltInference
import Foundation

extension InspectSubcommand {
    private struct RawReport: Encodable {
        let intact: Bool
        let layers: Int
        let vocabulary: Int
        let errors: [String]
        let format = "cale_cold_standalone_rcm_bf16_v2"
        let scope = "Cale 3B schema and ordered maps; weight hash verified at generation"
    }

    func inspectCaleRaw() throws {
        let report: RawReport
        do {
            guard quant == nil, !verify, !modelId.isEmpty else { throw ValidationError("Use --cale-raw with a local directory and no --quant or --verify") }
            let layout = try CaleNativeLoader.inspectRaw3B(at: URL(fileURLWithPath: modelId, isDirectory: true))
            report = RawReport(intact: true, layers: layout.layers.count, vocabulary: layout.compactToOriginal.count, errors: [])
        } catch {
            let message = (error as? ValidationError)?.message ?? error.localizedDescription
            report = RawReport(intact: false, layers: 0, vocabulary: 0, errors: [message])
        }
        if json { try printJSON(report) }
        else if report.intact { print("\(report.scope): \(report.layers) layers, \(report.vocabulary) compact tokens") }
        else { throw ValidationError(report.errors.joined(separator: "; ")) }
        if !report.intact { throw ExitCode.failure }
    }
}

struct CaleGenerateSubcommand: ParsableCommand {
    static let configuration = CommandConfiguration(commandName: "cale-generate", abstract: "Greedy local generation with the standalone Cale 3B BF16 raw core (revision 3a3acaf3)")

    @Argument(help: "Local Cale checkpoint directory") var directory: String
    @Option(help: "Local directory containing a regular, non-symlink Qwen4-35B-A3B-4bit tokenizer.json (8f55c017)") var tokenizer: String
    @Option(help: "Raw text including any desired Qwen4 chat markers; no implicit template or BOS") var prompt: String
    @Option(help: "Maximum generated tokens; prompt plus output must fit 2048 compact positions") var maxTokens = 64
    @Flag(help: "Include token IDs and separate prefill and decode timings") var json = false

    func run() throws {
        let result = try CaleRawGeneration.generate(at: URL(fileURLWithPath: directory, isDirectory: true),
                                                    donor: URL(fileURLWithPath: tokenizer, isDirectory: true), prompt: prompt, maxTokens: maxTokens)
        if json { try printJSON(result) } else { print(result.text) }
    }
}
