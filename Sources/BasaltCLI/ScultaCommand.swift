import ArgumentParser
import BasaltCore
import BasaltInference
import Darwin
import Foundation

struct ScultaCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "sculta", abstract: "Create an editable Sculta 3D scene from a local model, numeric plan or weight matrix")

    @OptionGroup var options: ScultaOptions

    func run() async throws {
        try await options.export(spec: nil)
    }
}

extension ComposeCommand {
    struct Sculta: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "sculta", abstract: "Create a Sculta scene using a local model alias from this Compose file")

        @OptionGroup var source: Source
        @OptionGroup var options: ScultaOptions

        func run() async throws {
            try await options.export(spec: source.spec())
        }
    }
}

struct ScultaOptions: ParsableArguments {
    @Option(help: "Local cache ID or path. In Compose, a declared local model alias")
    var model: String?

    @Option(help: "Describe the parts and dimensions in millimetres")
    var prompt: String?

    @Option(help: "Local PNG or JPEG reference for a vision-language model")
    var image: String?

    @Option(help: "Read a specialist model's numeric JSON plan offline, without loading a model")
    var plan: String?

    @Option(help: "Make a weight relief from this exact model_tensors key")
    var tensor: String?

    @Option(help: "First row (default 0)")
    var row: Int?

    @Option(help: "First column (default 0)")
    var column: Int?

    @Option(help: "Maximum tiles per axis, 1...16 (default 8)")
    var grid: Int?

    @Option(help: "New .sculta file. Export all parts using sculta eval --strict --scene")
    var out: String

    func validate() throws {
        guard [plan, prompt, tensor].compactMap({ $0 }).count == 1 else {
            throw ValidationError("Choose exactly one of --plan, --prompt or --tensor")
        }
        guard (model == nil) == (plan != nil), model?.isEmpty != true, tensor?.isEmpty != true else {
            throw ValidationError("--prompt and --tensor need --model. Omit --model for --plan")
        }
        guard image == nil || prompt != nil else { throw ValidationError("--image requires --prompt") }
        if let prompt {
            guard prompt.utf8.count <= 4096, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("Use a nonempty prompt of at most 4096 bytes")
            }
        }
        guard tensor != nil || (row == nil && column == nil && grid == nil),
              (row ?? 0) >= 0, (column ?? 0) >= 0, (1...16).contains(grid ?? 8) else {
            throw ValidationError("--tensor accepts nonnegative offsets and --grid 1...16")
        }
        let name = URL(fileURLWithPath: out).lastPathComponent
        guard out.hasSuffix(".sculta"), name.count > 7, !name.hasPrefix(".") else {
            throw ValidationError("Use a new, non-hidden .sculta output path")
        }
    }

    func export(spec: ComposeSpec?) async throws {
        let output = URL(fileURLWithPath: out)
        let dir = try Self.destination(output)
        let scene: String
        if let plan {
            guard spec == nil else { throw ValidationError("Use basalt sculta --plan for offline plans") }
            scene = try ScultaScene.render(PosixIO.readRegularFile(path: plan, maxBytes: ScultaScene.planLimit))
        } else {
            let path = try modelPath(spec: spec)
            let images = try image.map { [try Self.readImage($0)] } ?? []
            scene = try await generate(path: path, images: images)
        }
        try Task.checkCancellation()
        try Self.publish(scene, in: dir, name: output.lastPathComponent)
    }

    func modelPath(
        spec: ComposeSpec?, cacheRoot: URL = ModelCache.root,
        isDirectory: (String) -> Bool = PosixIO.isDirectory(path:)
    ) throws -> String {
        guard let model else { throw ValidationError("Missing local model") }
        let source: String
        if let spec {
            guard let local = spec.local(model) else { throw ValidationError("Expected a declared local model alias") }
            source = local
        } else {
            source = model
        }
        let expanded = (source as NSString).expandingTildeInPath
        if expanded.hasPrefix("/") || expanded.hasPrefix(".") {
            if isDirectory(expanded) { return expanded }
        } else if let path = ModelCache.resolve(repoId: source, root: cacheRoot)?.path, isDirectory(path) {
            return path
        } else if spec == nil, isDirectory(expanded) {
            return "./" + expanded
        }
        throw ValidationError("Model not cached. Download it explicitly or specify a local directory")
    }

    private func generate(path: String, images: [ImageInput]) async throws -> String {
        let engine = MLXInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        defer { await withTaskCancellationShield { await orchestrator.shutdown() } }
        try await orchestrator.loadModel(path: path)
        try Task.checkCancellation()
        if let tensor {
            return try await engine.scultaRelief(
                tensor: tensor, row: row ?? 0, column: column ?? 0, grid: grid ?? 8).render()
        }
        guard let prompt else { throw ValidationError("Missing prompt") }
        let result = try await orchestrator.generate(request: ScultaGeneration.request(prompt: prompt, images: images))
        guard !result.finishReason.isTruncated else { throw ValidationError("Incomplete Sculta plan") }
        return try ScultaScene.render(Data(result.generatedText.utf8))
    }
}

extension ScultaOptions {
    static func readImage(_ path: String) throws -> ImageInput {
        let data = try PosixIO.readRegularFile(path: path, maxBytes: ImageInput.maxBytes)
        let mime: String
        if data.starts(with: [137, 80, 78, 71, 13, 10, 26, 10]) {
            mime = "image/png"
        } else if data.starts(with: [255, 216, 255]) {
            mime = "image/jpeg"
        } else {
            throw ValidationError("Use a PNG or JPEG reference")
        }
        return try ImageInput(data: data, mime: mime)
    }

    static func destination(_ url: URL) throws -> PosixFileDescriptor {
        let dir = try PosixIO.openDirectory(path: url.deletingLastPathComponent().path, allowSymlinks: true)
        var info = Darwin.stat()
        guard fstatat(dir.rawValue, url.lastPathComponent, &info, AT_SYMLINK_NOFOLLOW) == -1, errno == ENOENT,
              faccessat(dir.rawValue, ".", W_OK | X_OK, 0) == 0 else {
            throw ValidationError("Expected an unused scene name in a writable directory")
        }
        return dir
    }

    static func publish(_ scene: String, in dir: borrowing PosixFileDescriptor, name: String) throws {
        let stage = ".basalt-\(UUID().uuidString)"
        let file = try PosixIO.openAt(directory: dir, name: stage, flags: O_CREAT | O_EXCL | O_WRONLY, mode: 0o600)
        defer { _ = unlinkat(dir.rawValue, stage, 0) }
        try file.writeAll(Data(scene.utf8))
        guard fsync(file.rawValue) == 0,
              linkat(dir.rawValue, stage, dir.rawValue, name, 0) == 0 else {
            throw ValidationError("Cannot create new scene without overwriting an existing file (\(PosixIO.errnoMessage()))")
        }
    }
}
