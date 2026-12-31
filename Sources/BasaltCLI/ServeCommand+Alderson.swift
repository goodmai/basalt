import ArgumentParser
import BasaltCore
import BasaltInference
import BasaltServer
import Foundation
import MLXLMCommon

struct AldersonServeOptions: ParsableArguments {
    @Option(
        name: .customLong("alderson-model"),
        help: "Alderson v3 guardrail model served on /v1/guardrails/alderson/*: local directory or cached Hugging Face repo ID"
    )
    var model: String?

    func validate() throws {
        if let model, model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("--alderson-model must be a non-empty repo ID or local path")
        }
    }
}

extension ServeCommand {
    func loadAldersonGuardrail(
        tokenizerLoader: (any TokenizerLoader)? = nil
    ) async throws -> AldersonGuardrailControl? {
        guard let raw = wave9.alderson.model else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw ValidationError("--alderson-model must be a non-empty repo ID or local path")
        }
        let path = try await resolveModelPath(for: trimmed)
        let control = try await Self.loadAldersonGuardrailControl(
            directory: URL(fileURLWithPath: path, isDirectory: true),
            tokenizerLoader: tokenizerLoader
        )
        log("Serving \(trimmed) (/v1/guardrails/alderson/*)")
        return control
    }

    static func loadAldersonGuardrailControl(
        directory: URL,
        tokenizerLoader: (any TokenizerLoader)? = nil
    ) async throws -> AldersonGuardrailControl {
        let session = try await AldersonSessionActor.load(
            from: directory,
            tokenizerLoader: tokenizerLoader,
            requireTokenizer: true
        )
        return makeAldersonGuardrailControl(session: session)
    }

    static func makeAldersonGuardrailControl(session: AldersonSessionActor) -> AldersonGuardrailControl {
        AldersonGuardrailControl { event throws(BasaltError) in
            try await session.scoreText(
                event.text,
                meta: event.meta,
                allowPrefilterBypass: event.allowPrefilterBypass
            )
        }
    }
}
