import Foundation
import BasaltCore

public struct PromptContextBuilder: Sendable {
    /// Epic 16.12: Extract file references from prompt without reading them
    public static func extractFileReferences(from prompt: String) -> [String] {
        guard let regex = try? NSRegularExpression(pattern: "(?<!\\\\)@([\\w\\.\\-\\/]+)") else { return [] }
        let matches = regex.matches(in: prompt, range: NSRange(prompt.startIndex..., in: prompt))
        return matches.compactMap { match in
            if let range = Range(match.range(at: 1), in: prompt) {
                return String(prompt[range])
            }
            return nil
        }
    }

    public static func build(prompt: String) async throws -> String {
        var finalPrompt = prompt
        var appendedContext = ""
        
        let filesToInject = extractFileReferences(from: prompt)
        
        if !filesToInject.isEmpty {
            appendedContext += "\n\n--- Context Files ---\n"
            for filePath in filesToInject.reversed() {
                let path = URL(fileURLWithPath: filePath).path
                let data = try PosixIO.readRegularFile(path: path, maxBytes: 1_048_576, allowSymlinks: true)
                guard let content = String(data: data, encoding: .utf8) else {
                    throw BasaltError.invalidRequestStructure(details: "File is not UTF-8: \(filePath)")
                }
                appendedContext += "\nFile: \(filePath)\n```\n\(content)\n```\n"
            }
            finalPrompt += appendedContext
        }
        
        finalPrompt = finalPrompt.replacingOccurrences(of: "\\@", with: "@")
        
        return finalPrompt
    }
}

