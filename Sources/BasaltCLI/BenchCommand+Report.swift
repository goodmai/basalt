import ArgumentParser
import BasaltCore

extension BenchCommand {
    struct Report: ParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Reconcile local audit evidence without loading a model")

        @Flag(help: "Enable offline audit processing")
        var audit = false

        @Option(help: "Audit method identifier")
        var method: String

        @Option(help: "Local JSON file of reviewed evidence")
        var input: String

        @Flag(help: "Print an offline Compose suite instead of JSON metrics")
        var compose = false

        func run() throws {
            guard audit else { throw ValidationError("select --audit to process offline evidence") }
            do {
                let data = try PosixIO.readRegularFile(path: input, maxBytes: AuditRecords.maxBytes)
                print(try AuditRecords.report(method: method, data: data, compose: compose))
            } catch {
                throw ValidationError("invalid or incomplete offline evidence")
            }
        }
    }
}
