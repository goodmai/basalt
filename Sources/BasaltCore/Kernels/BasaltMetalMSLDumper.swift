import Foundation
import Synchronization

public enum BasaltMetalMSLDumper {
    private struct State {
        var nextIndex: Int = 0
        var activeDir: String?
    }

    private static let state = Mutex(State())

    public static func dumpIfConfigured(
        kernelName: String,
        header: String,
        source: String,
        templateDefines: [String: String] = [:],
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) {
        guard let rawDir = environment["BASALT_MSL_DUMP_DIR"] ?? environment["STRATA_METAL_MSL_DUMP"],
              !rawDir.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return
        }
        let dirURL = URL(fileURLWithPath: rawDir)
        let body = renderMSLDocument(
            kernelName: kernelName,
            header: header,
            source: source,
            templateDefines: templateDefines
        )
        state.withLock { box in
            if box.activeDir != dirURL.path {
                box.activeDir = dirURL.path
                box.nextIndex = 0
            }
            let fileIndex = box.nextIndex
            box.nextIndex += 1
            let fileName = String(format: "%03d.msl", fileIndex)
            let fm = FileManager.default
            try? fm.createDirectory(at: dirURL, withIntermediateDirectories: true)
            let mslURL = dirURL.appendingPathComponent(fileName)
            try? Data(body.utf8).write(to: mslURL, options: .atomic)
            let indexURL = dirURL.appendingPathComponent("index.txt")
            let line = "\(fileName): \(kernelName)\n"
            if fm.fileExists(atPath: indexURL.path),
               let handle = try? FileHandle(forWritingTo: indexURL) {
                _ = try? handle.seekToEnd()
                try? handle.write(contentsOf: Data(line.utf8))
                try? handle.close()
            } else {
                try? Data(line.utf8).write(to: indexURL, options: .atomic)
            }
        }
    }

    public static func renderMSLDocument(
        kernelName: String,
        header: String,
        source: String,
        templateDefines: [String: String] = [:]
    ) -> String {
        var sections: [String] = []
        let defines = templateDefines.sorted { $0.key < $1.key }
            .map { "#define \($0.key) \($0.value)" }
            .joined(separator: "\n")
        if !defines.isEmpty {
            sections.append(defines)
        }
        let cleanHeader = BasaltMetalPrelude.deduplicateIncludes(header)
        if !cleanHeader.isEmpty {
            sections.append(cleanHeader)
        }
        sections.append("kernel void \(kernelName)_body() {\n\(source)\n}")
        return sections.joined(separator: "\n") + "\n"
    }
}
