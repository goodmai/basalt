import BasaltCore
import Foundation
import MLXLMCommon

extension MLXInferenceEngine {
    static func loadedDrafterBytes(drafts: Bool, _ assistants: [URL]) -> UInt64 {
        drafts ? UInt64(max(0, drafterBytes(assistants).rawValue)) : 0
    }

    static func fitBudget(_ workingSet: ByteCount, reserving drafter: ByteCount) -> ByteCount {
        max(.zero, workingSet - drafter)
    }

    static func drafterBytes(_ assistants: [URL]) -> ByteCount {
        ByteCount(assistants.map { ModelFitAnalyzer.safetensorsShards(in: $0).reduce(Int64(0)) { total, shard in
            total + ((try? FileManager.default.attributesOfItem(atPath: shard.resolvingSymlinksInPath().path)[.size] as? Int64) ?? 0)
        } }.max() ?? 0)
    }

    func mtpAssistants(target directory: URL, modelPath: String, root: URL = ModelCache.root) -> [URL] {
        guard configuration.mtp else { return [] }
        let named = configuration.mtpModel
        guard let text = Gemma4AssistantDrafter.textConfiguration(at: directory) else {
            if let named {
                logger.warn("--mtp-model \(named) is ignored: \(modelPath) is not a Gemma 4 target (gemma4, gemma4_unified), the only models that draft with a separate assistant checkpoint")
            }
            return []
        }
        let found = Gemma4AssistantDrafter.candidates(named: named, targetPath: modelPath, root: root)
        return named == nil ? found.filter { Gemma4AssistantDrafter.fits($0, text: text) } : found
    }

    func loadMTPDrafter(
        for loaded: ModelContainer, directory: URL, modelPath: String, capabilities: ModelCapabilities?, assistants: [URL]
    ) async -> Bool {
        let logger = self.logger, speculativeLookup = configuration.speculativeLookup, draftHead = configuration.mtpDraftHead, named = configuration.mtpModel
        guard capabilities?.allows(.mtp) == true else {
            logger.warn("--mtp: \(modelPath) is not a model family with a verified MTP path; decoding stays plain")
            return false
        }
        return await useMTPDrafter(in: loaded) { context in
            do {
                guard let found = try MTPSidecar.drafter(
                    directory: directory, assistants: assistants, strict: named != nil, target: context.model, draftHead: draftHead) else {
                    logger.warn(Gemma4AssistantDrafter.drafts(for: context.model)
                        ? Gemma4AssistantDrafter.refusal(named: named, targetPath: modelPath, target: context.model)
                        : "--mtp: \(modelPath) has no MTP head this build can use (a Qwen3.5-family, Nemotron Lightning or Inkling 2 target plus mtp.safetensors or in-shard mtp.* tensors); decoding stays plain")
                    return nil
                }
                logger.info("MTP head loaded from \(found.source.path); requests without constraints, lookup or --kv-bits and prompts up to \(Self.mtpPromptLimit) tokens draft with it")
                if speculativeLookup {
                    logger.warn("--mtp with --speculative-lookup: lookup wins, so the MTP head drafts only for requests that set speculative_lookup to false")
                }
                return found.drafter
            } catch {
                logger.warn("--mtp: the MTP head of \(modelPath) did not load (\(error.localizedDescription)); decoding stays plain")
                return nil
            }
        }
    }
}
