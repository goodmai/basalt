import Foundation

package enum UtilityOutput {
    package static func read(_ executable: String, _ arguments: [String]) -> String? {
        let process = Process()
        process.environment = ["PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LC_ALL": "C"]
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.standardInput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        let pipe = Pipe()
        process.standardOutput = pipe
        let reader = pipe.fileHandleForReading
        defer { try? reader.close() }
        do {
            try process.run()
            let limit = 1_048_576
            var data = Data()
            while let chunk = try reader.read(upToCount: 65_536), !chunk.isEmpty {
                if data.count <= limit { data.append(chunk) }
            }
            process.waitUntilExit()
            guard process.terminationStatus == 0, data.count <= limit else { return nil }
            return String(data: data, encoding: .utf8)
        } catch {
            return nil
        }
    }
}
