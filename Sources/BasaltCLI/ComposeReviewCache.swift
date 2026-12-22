import BasaltCore
import BasaltInference
import Foundation

struct ComposeReviewCache: Equatable, Sendable {
    struct Stamp: Equatable, Sendable {
        let device: Int32
        let inode: UInt64
        let size: Int64
        let seconds: Int
        let nanos: Int
        let changedSeconds: Int
        let changedNanos: Int

        init(_ file: URL) throws {
            let handle = try PosixIO.openRegularReadOnly(path: file.resolvingSymlinksInPath().path)
            defer { handle.close() }
            let info = try handle.stat()
            device = info.st_dev
            inode = info.st_ino
            size = info.st_size
            seconds = info.st_mtimespec.tv_sec
            nanos = info.st_mtimespec.tv_nsec
            changedSeconds = info.st_ctimespec.tv_sec
            changedNanos = info.st_ctimespec.tv_nsec
        }
    }

    struct Entry: Equatable, Sendable {
        let path: String
        let bytes: Int64
        let neuralEngine: Bool
        var contents: [Stamp] = []

        static func local(_ source: String) -> Self? {
            guard let directory = ModelCache.resolve(repoId: source) else { return nil }
            return inspect(directory)
        }

        static func inspect(_ root: URL) -> Self? {
            let directory = root.resolvingSymlinksInPath()
            let config = directory.appending(component: "config.json")
            guard (try? SafetensorsIndexResolver.verifyContainedPath(config, under: directory)) != nil,
                  !CoreAIDecisionEngine.isBundle(directory), !JevEvaluator.isBundle(directory),
                  !MultiHeadDecisionEngine.isBundle(directory),
                  let manifest = try? SafetensorsIndexResolver.resolve(in: directory),
                  !manifest.shardURLs.isEmpty else { return nil }
            var files = [config]
            if let index = manifest.indexURL { files.append(index) }
            guard var contents = try? files.map(Stamp.init) else { return nil }
            var bytes: Int64 = 0
            for file in manifest.shardURLs.sorted(by: { $0.path < $1.path }) {
                guard let stamp = try? Stamp(file), stamp.size > 0, stamp.size <= (1 << 50) - bytes else { return nil }
                contents.append(stamp)
                bytes += stamp.size
            }
            return Self(path: directory.path, bytes: bytes, neuralEngine: false, contents: contents)
        }
    }

    private let entries: [String: Entry]

    init?(
        _ before: ComposeSpec, _ after: ComposeSpec, cached: @Sendable (String) -> Entry?
    ) {
        var local: [String: Entry] = [:]
        for spec in [before, after] {
            guard ComposeFile.editableGraph(spec) else { return nil }
            for name in spec.models.keys {
                guard let source = spec.local(name), Self.isRepository(source) else { return nil }
                if local[source] != nil { continue }
                guard let item = cached(source), item.path.hasPrefix("/"), item.bytes > 0, item.bytes <= 1 << 50 else {
                    return nil
                }
                local[source] = item
            }
        }
        entries = local
        guard before.workloads(sizes).unknown.isEmpty, after.workloads(sizes).unknown.isEmpty else { return nil }
    }

    static func isRepository(_ source: String) -> Bool {
        guard let separator = source.firstIndex(of: "/"), HuggingFaceHub.isRepoId(source) else { return false }
        let owner = source[..<separator]
        return !owner.contains(".") && owner.lowercased() != "localhost"
    }

    var sizes: ComposeSpec.Sizes {
        ComposeSpec.Sizes(
            bytes: { entries[$0]?.bytes }, onNeuralEngine: { entries[$0]?.neuralEngine ?? false }
        )
    }

    func path(_ source: String) throws(BasaltError) -> String {
        guard let path = entries[source]?.path else { throw .modelNotLoaded }
        return path
    }
}
