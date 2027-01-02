import BasaltCore
import Foundation

package struct GGUFServeCheckpoint {
    private let root: URL
    package private(set) var glimmerDraftDirectory: URL?

    package var directory: URL { root.appending(component: "checkpoint") }

    package static func stageIfNeeded(_ path: String) throws -> Self? {
        guard !path.isEmpty, !path.contains("\0") else { return nil }
        let requested = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let source: URL
        if PosixIO.isDirectory(path: requested.path) {
            guard let file = try GGUFSourceResolver.servingFile(in: requested) else { return nil }
            source = file
        } else {
            guard requested.pathExtension.lowercased() == "gguf" else { return nil }
            source = requested
        }
        let parent = source.deletingLastPathComponent()
        let fm = FileManager.default
        guard fm.fileExists(atPath: source.path) else {
            throw BasaltError.modelNotFound(identifier: source.path)
        }
        guard HubPathContainment.isContainedOrHubBlob(source, under: parent),
              try source.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "expected a local GGUF file")
        }
        let root = fm.temporaryDirectory.appending(component: "basalt-gguf-\(UUID().uuidString)")
        try fm.createDirectory(at: root, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        var stage = Self(root: root)
        do {
            let template = try stage.copyTemplate(from: parent)
            try stage.importWeights(from: source, template: template)
            return stage
        } catch {
            stage.remove()
            throw error
        }
    }

    package func remove() {
        try? FileManager.default.removeItem(at: root)
    }

    private func copyTemplate(from source: URL) throws -> URL {
        let template = root.appending(component: "template")
        let fm = FileManager.default
        try fm.createDirectory(at: template, withIntermediateDirectories: false)
        let required = ["config.json", "tokenizer.json"]
        let optional = [
            "tokenizer_config.json", "generation_config.json", "special_tokens_map.json", "added_tokens.json",
            "chat_template.json", "chat_template.jinja", "merges.txt", "vocab.json",
        ]
        for name in required + optional {
            let file = source.appending(component: name)
            guard fm.fileExists(atPath: file.path) else {
                if !required.contains(name) { continue }
                throw BasaltError.modelConfigurationInvalid(
                    path: file.path, reason: "direct GGUF serving requires the matching \(name) beside the export")
            }
            let bytes = try HubPathContainment.readContainedFile(file, under: source, maxBytes: 64 << 20)
            try bytes.write(to: template.appending(component: name))
        }
        return template
    }

    private mutating func importWeights(from source: URL, template: URL) throws {
        let file = try GGUFFile(url: source)
        if file.metadata["general.architecture"] == .string("muse-glimmer") {
            try GGUFMuseGlimmerServe.stage(file: file, template: template, output: directory)
            let parent = source.deletingLastPathComponent()
            if DFlash2GlimmerLoader.discoverGGUFSidecar(in: parent) != nil { glimmerDraftDirectory = parent }
            return
        }
        let config = template.appending(component: "config.json")
        let export = try GGUFHFNameMapper.resolveArchitecture(configURL: config)
        guard file.metadata["general.architecture"] == .string(export.ggufArch),
              let architecture = GGUFGenericArchitecture(rawValue: export.ggufArch),
              file.gyroTrellisTensors.isEmpty, file.ikLlamaTensors.isEmpty else {
            throw BasaltError.modelConfigurationInvalid(path: source.path, reason: "GGUF model and export configuration differ")
        }
        let layout = GGUFGenericArchitectureLayouts.layout(for: architecture)
        var shapes: [String: [Int]] = [:]
        var targets = Set<String>()
        for tensor in file.tensors {
            guard let plan = layout.plan(tensor), targets.insert(plan.target).inserted,
                  shapes.updateValue(tensor.dims, forKey: tensor.name) == nil else {
                throw BasaltError.weightsCorrupted(path: source.path, reason: "unmapped or duplicate tensor \(tensor.name)")
            }
        }
        try GGUFHFNameMapper.validateCompleteModel(arch: export, emitted: shapes, configURL: config)
        let tokenizer = try GGUFHFNameMapper.tokenizerMetadata(sourceURL: template, embeddingRows: shapes["token_embd.weight"]?[1])
        for (key, value) in export.metadata + tokenizer where file.metadata[key] != value {
            throw BasaltError.modelConfigurationInvalid(path: source.path, reason: "GGUF metadata mismatch for \(key)")
        }
        let summary = try GGUFImporter(file: file, layout: layout).run(output: directory, template: template)
        guard summary.skipped.isEmpty, summary.tensors == file.tensors.count else {
            throw BasaltError.weightsCorrupted(path: source.path, reason: "incomplete GGUF import")
        }
    }
}
