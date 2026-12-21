import ArgumentParser
import BasaltInference
import Foundation

struct NanoRouteSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "nano-route",
        abstract: "Read selected Mistral 5 Nano experts from a local checkpoint and report payload and cache sizes."
    )

    struct Route: ExpressibleByArgument, Sendable {
        let layer: NemoChonkExpertStream.Layer
        let ids: [Int]

        init?(argument: String) {
            let fields = argument.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
            guard fields.count == 2 else { return nil }
            if fields[0] == "mtp" {
                layer = .mtp
            } else if let index = Int(fields[0]) {
                layer = .decoder(index)
            } else {
                return nil
            }
            let values = fields[1].split(separator: ",", omittingEmptySubsequences: false)
            ids = values.compactMap { Int($0) }
            guard ids.count == values.count, (try? NemoChonkExpertStream.validate(layer, ids: ids)) != nil else {
                return nil
            }
        }
    }

    @Argument(help: "Local Nano checkpoint directory")
    var directory: String

    @Option(help: "Decoder layer or mtp and 1 to 10 expert IDs, e.g. 12:0,1,2. Repeat in decode order.")
    var route: [Route] = []

    @Option(name: .customLong("cache-mib"), help: "Maximum retained expert payload in MiB across all layers. Zero disables retention.")
    var cacheMiB = 64

    func validate() throws {
        guard !route.isEmpty else { throw ValidationError("Provide at least one --route.") }
        guard (0...(Int.max >> 20)).contains(cacheMiB) else {
            throw ValidationError("--cache-mib must be nonnegative and fit in a byte count.")
        }
    }

    func run() async throws {
        let root = URL(fileURLWithPath: (directory as NSString).expandingTildeInPath)
        var stream = try NemoChonkExpertStream(directory: root, cacheBytes: cacheMiB << 20)
        defer { stream.close() }
        for item in route {
            let start = ContinuousClock.now
            let experts = try await stream.select(item.layer, ids: item.ids)
            let elapsed = ContinuousClock.now - start
            let ids = experts.map { String($0.id) }.joined(separator: ",")
            print("\(stream.encoding) \(item.layer) ids=\(ids) read_bytes=\(stream.bytesRead) cached_bytes=\(stream.residentBytes) elapsed=\(elapsed)")
        }
    }
}
