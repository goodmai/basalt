import BasaltCore
import Darwin
import Foundation

struct SimpleComposePreset: Sendable {
    let spec: ComposeSpec
    let revision: String

    var usesAdapter: Bool {
        guard spec.adapters.isEmpty, spec.answerAdapter == nil, !spec.routes.contains(where: { $0.adapter != nil }) else {
            return true
        }
        if spec.pipelines.values.contains(where: { $0.answerAdapter != nil || $0.routes.contains { $0.adapter != nil } }) {
            return true
        }
        return spec.graphs.values.contains { graph in
            graph.steps.contains { step in step.adapter != nil || step.routes.contains { $0.adapter != nil } }
        }
    }
}

struct SimpleSelectionAvailability: Sendable {
    let source: ReadModelSource
    let usesHarness: Bool
    private let io = SimpleSelectionIO()

    init(source: ReadModelSource, usesHarness: Bool) {
        self.source = source
        self.usesHarness = usesHarness
    }

    func resolve(
        _ reference: SimpleReference, preset: SimpleComposePreset?
    ) async throws(SimpleSelectionFailure) -> (selection: SimpleSelection, epoch: Int) {
        let adapter = reference.kind == .adapter ? reference.id : nil
        guard !(reference.kind == .model && usesHarness),
              let host = source.orchestrator as? any SimpleServingSource,
              let runtime = await host.simpleIdentity(adapter: adapter), runtime.modelID == reference.modelID else {
            throw .unavailable
        }
        let compose = try await presetRevision(reference, runtime: runtime, preset: preset)
        let revision = try await io.perform { (permit) throws(SimpleSelectionFailure) -> String in
            do {
                return try SimpleSelectionWeights.revision(runtime, preset: compose, permit: permit)
            } catch let failure as SimpleSelectionFailure {
                throw failure
            } catch {
                throw permit.valid ? .unavailable : .stale
            }
        }
        guard !Task.isCancelled,
              try await presetRevision(reference, runtime: runtime, preset: preset) == compose,
              await host.simpleIdentity(adapter: adapter) == runtime, !Task.isCancelled else { throw .stale }
        let selection = SimpleSelection(
            kind: reference.kind, modelID: runtime.modelID, id: reference.id, revision: revision
        )
        return (selection, runtime.epoch)
    }

    private func presetRevision(
        _ reference: SimpleReference, runtime: SimpleServingIdentity, preset: SimpleComposePreset?
    ) async throws(SimpleSelectionFailure) -> String {
        guard reference.kind == .compose else { return "" }
        guard let preset, preset.spec.name == reference.id,
              preset.spec.models.count == 1, !preset.usesAdapter,
              let model = preset.spec.models.keys.first, let local = preset.spec.local(model),
              local == runtime.modelID || local == runtime.path,
              preset.spec.answer == model || preset.spec.graphAnswerModels.contains(model),
              let status = await source.compose?.status(), status.name == preset.spec.name,
              status.pipelines.contains(ComposeSpec.defaultPipeline),
              status.models.count == 1, let current = status.models.first,
              !current.source.hasPrefix(ComposeSpec.Source.cloudPrefix), current.name == model, current.source == local, current.state == .ready,
              current.refusal == nil else { throw .unavailable }
        return preset.revision
    }
}

private enum SimpleSelectionWeights {
    static func revision(_ runtime: SimpleServingIdentity, preset: String, permit: SelectionPermit) throws -> String {
        guard permit.valid else { throw SimpleSelectionFailure.stale }
        let directory = URL(fileURLWithPath: runtime.path)
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        guard manifest.shardURLs.contains(where: {
            ModelFitAnalyzer.isPrimarySafetensorsShardName($0.lastPathComponent)
        }) else { throw SimpleSelectionFailure.unavailable }
        guard manifest.isIndexDriven || manifest.shardNames == ["model.safetensors"] else {
            throw SimpleSelectionFailure.unavailable
        }
        var parts = [
            runtime.modelID, preset, try config("config.json", in: directory),
            try CanonicalManifestDigest.sha256Hex(of: manifest.weightMap)
        ]
        let expected = manifest.allowedKeysByShard
        for url in manifest.shardURLs {
            guard permit.valid else { throw SimpleSelectionFailure.stale }
            let name = url.lastPathComponent
            parts += [name, try shard(url, in: directory, keys: expected?[name])]
        }
        if let adapter = runtime.adapter {
            parts += [adapter.namespace, try config("adapter_config.json", in: adapter.directory)]
            parts += try adapterFiles(adapter.directory)
            let current = adapter.currentNamespace({ permit.valid })
            guard permit.valid else { throw SimpleSelectionFailure.stale }
            guard current == adapter.namespace else { throw SimpleSelectionFailure.unavailable }
        }
        return try CanonicalManifestDigest.sha256Hex(of: parts)
    }

    private static func adapterFiles(_ directory: URL) throws -> [String] {
        let options = ["adapters.safetensors", "adapter_model.safetensors", "full_rank_deltas.safetensors"]
        var parts: [String] = []
        for name in options + ["longlora_extra.safetensors"] {
            let url = directory.appending(component: name)
            var info = Darwin.stat()
            if Darwin.lstat(url.path, &info) != 0 {
                guard errno == ENOENT else { throw SimpleSelectionFailure.storage }
                continue
            }
            guard (options.contains(name) && parts.isEmpty) || (name == "longlora_extra.safetensors" && !parts.isEmpty) else {
                throw SimpleSelectionFailure.unavailable
            }
            parts += [name, try shard(url, in: directory, keys: nil)]
        }
        guard !parts.isEmpty else { throw SimpleSelectionFailure.unavailable }
        return parts
    }

    private static func config(_ name: String, in directory: URL) throws -> String {
        let bytes = try HubPathContainment.readContainedFile(directory.appending(component: name), under: directory)
        guard case .object(let fields)? = OrderedJSON.parse(bytes), !fields.isEmpty else {
            throw SimpleSelectionFailure.unavailable
        }
        return BasaltProvenance.sha256Hex(bytes)
    }

    private static func shard(_ url: URL, in directory: URL, keys: Set<String>?) throws -> String {
        guard let resolved = HubPathContainment.canonicalPath(url.path),
              HubPathContainment.isContainedOrHubBlob(url, under: directory) else {
            throw SimpleSelectionFailure.unavailable
        }
        let file = try PosixIO.openRegularReadOnly(path: resolved)
        defer { withExtendedLifetime(file) {} }
        let before = try file.stat()
        let input = FileHandle(fileDescriptor: file.rawValue, closeOnDealloc: false)
        guard let prefix = try input.read(upToCount: 8),
              let size = ModelInspector.safetensorsHeaderLength(prefix, fileSize: before.st_size),
              let data = try input.read(upToCount: size), data.count == size,
              case .success(let header) = ModelInspector.parseSafetensorsHeader(data, fileSize: before.st_size),
              keys?.isSubset(of: header.tensors.keys) != false else { throw SimpleSelectionFailure.unavailable }
        let stamp = identity(before)
        guard try identity(file.stat()) == stamp, let current = PosixIO.fileStatus(path: url.path),
              identity(current) == stamp else { throw SimpleSelectionFailure.unavailable }
        return stamp + ":" + BasaltProvenance.sha256Hex(data)
    }

    private static func identity(_ info: Darwin.stat) -> String {
        let time = info.st_ctimespec
        return "\(info.st_dev):\(info.st_ino):\(info.st_size):\(time.tv_sec):\(time.tv_nsec)"
    }
}
