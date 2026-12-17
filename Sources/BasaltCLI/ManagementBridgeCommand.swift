import ArgumentParser
import BasaltCore
import BasaltServer
import Foundation

struct ManagementBridgeCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "manage-ipc",
        abstract: "One-shot owner-local JSON management IPC bridge (stdin -> stdout)"
    )

    @Option(
        name: .customLong("receipt-dir"),
        help: "Owner-only directory for management job receipts"
    )
    var receiptDir: String?

    func run() async throws {
        let dir = receiptDir.map { URL(fileURLWithPath: $0) }
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".basalt/management-jobs")
        let identity = ManagementOwnerIdentity(
            profileRevision: "0000000000000000",
            sourceSHA256: String(repeating: "0", count: 64),
            ownerID: String(repeating: "0", count: 32),
            instanceID: TelemetryV1Snapshot.makeBootInstanceID()
        )
        let bridge = ManagementIPCBridge(receiptDirectory: dir, identity: identity)
        let inputData = FileHandle.standardInput.readDataToEndOfFile()
        let response = await bridge.handle(requestData: inputData)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let outData = try encoder.encode(response)
        FileHandle.standardOutput.write(outData)
        FileHandle.standardOutput.write(Data("\n".utf8))
        if !response.ok {
            throw ExitCode(response.exitCode)
        }
    }
}
