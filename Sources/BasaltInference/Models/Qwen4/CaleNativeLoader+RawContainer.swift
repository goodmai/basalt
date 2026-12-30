import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

extension CaleNativeLoader {
    public static func isCaleCheckpointDirectory(_ directory: URL) -> Bool {
        recognizedManifest(in: directory) != nil
    }

    static func rawCoreType(at directory: URL) throws(BasaltError) -> String? {
        guard !FileManager.default.fileExists(atPath: directory.appending(component: "config.json").path),
              isCaleCheckpointDirectory(directory) else { return nil }
        let layout = try inspectLayout(at: directory)
        guard layout.format == .coldStandaloneRCMBF16v2, layout.manifest.layers.isEmpty else { return nil }
        let config = try Qwen4ExpModel.resolveCaleConfiguration(explicit: nil, directory: directory, layout: layout)
        guard Qwen4ExpModel.supportedModelTypes.contains(config.base.modelType) else {
            throw .modelConfigurationInvalid(path: layout.manifestURL.path, reason: "Cale needs a Qwen4 text backbone")
        }
        return config.base.modelType
    }

    @discardableResult
    static func checkDonorFiles(in directory: URL) throws(BasaltError) -> Set<Int> {
        var added: Set<Int> = []
        let optional = ["chat_template.jinja", "chat_template.json", "special_tokens_map.json", "added_tokens.json"]
        for name in ["tokenizer.json", "tokenizer_config.json"] + optional {
            let url = directory.appending(component: name)
            if optional.contains(name), !FileManager.default.fileExists(atPath: url.path) { continue }
            let limit = name == "tokenizer.json" ? 128 << 20 : 8 << 20
            let data = try HubPathContainment.readContainedFile(url, under: directory, maxBytes: limit)
            guard !data.isEmpty else {
                throw .modelConfigurationInvalid(path: url.path, reason: "Cale needs the matching Qwen4 donor tokenizer")
            }
            if name == "tokenizer.json" { added = try CaleCompactTokenizer.addedIDs(data, path: url.path) }
        }
        return added
    }

    static func loadRawContainer(from directory: URL) async throws -> ModelContainer? {
        guard let type = try rawCoreType(at: directory) else { return nil }
        let added = try checkDonorFiles(in: directory)
        let donor = try await DefaultTokenizerLoader().load(from: directory)
        let model = try Qwen4ExpModel.loadCale(from: directory).model
        guard model.configuration.base.modelType == type, let head = model.lmHead as? CaleCompactHead else {
            throw BasaltError.weightsCorrupted(path: directory.path, reason: "Cale raw backbone changed during load")
        }
        let kept = Set(head.originalIDs.asArray(Int32.self).map(Int.init))
        let tokens = try controlIDs(donor, ids: kept, config: model.configuration, directory: directory)
        let tokenizer = try CaleCompactTokenizer(base: donor, kept: kept, added: added, path: directory.path)
        try model.prepare()
        model.train(false)
        eval(model)
        let configuration = ModelConfiguration(
            directory: directory, eosTokenIds: tokens, toolCallFormat: model.toolCallFormat, reasoningConfig: model.reasoningConfig
        )
        let processor = try await Qwen35MoEUnfusedLoader.buildProcessor(
            directory: directory, model: model, configuration: configuration, tokenizer: tokenizer
        )
        let context = ModelContext(configuration: configuration, model: model, processor: processor, tokenizer: tokenizer)
        return ModelContainer(context: context)
    }

    private static func controlIDs(
        _ tokenizer: any Tokenizer, ids: Set<Int>, config: Qwen4ExpConfiguration, directory: URL
    ) throws(BasaltError) -> Set<Int> {
        guard let eos = tokenizer.convertTokenToId("<|endoftext|>"),
              let start = tokenizer.convertTokenToId("<|im_start|>"),
              let end = tokenizer.convertTokenToId("<|im_end|>"),
              Set([eos, start, end]).count == 3, ids.isSuperset(of: [eos, start, end]),
              config.base.eosTokenId.map({ $0 == eos || $0 == end }) ?? true else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "Cale control tokens disagree with Qwen4 donor")
        }
        return [eos, end]
    }
}
