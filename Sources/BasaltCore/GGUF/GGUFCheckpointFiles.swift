import Foundation

package enum GGUFCheckpointFiles {
    private static let sidecarPrefixes = ["dflash", "mtp", "ple-", "mmproj"]

    package static func singlePrimary(in directory: URL) throws(BasaltError) -> URL? {
        let names = fileNames(in: directory, forServing: true).filter(isPrimary)
        guard let name = names.first else { return nil }
        guard names.count == 1 else {
            throw .modelConfigurationInvalid(
                path: directory.path, reason: "multiple GGUF weights found, specify the .gguf file directly")
        }
        return directory.appending(component: name)
    }

    package static func fileNames(in directory: URL, forServing: Bool) -> [String] {
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else { return [] }
        let names = entries.filter {
            !$0.hasPrefix(".") && $0.lowercased().hasSuffix(".gguf") && HubPathContainment.isSafePathComponent($0)
        }
        guard !names.isEmpty, !hasNonGGUFWeights(in: directory, entries: entries) else { return [] }
        if forServing, entries.contains(where: isNativeCheckpoint) { return [] }
        return names.sorted()
    }

    private static func isNativeCheckpoint(_ name: String) -> Bool {
        let lower = name.lowercased()
        return lower.hasSuffix(".safetensors.index.json") || lower.hasSuffix(".weights") || lower.hasSuffix(".edge0")
    }

    package static func isPrimary(_ name: String) -> Bool {
        let lower = name.lowercased()
        return !sidecarPrefixes.contains(where: { lower.hasPrefix($0) })
    }

    private static func hasNonGGUFWeights(in directory: URL, entries: [String]) -> Bool {
        let blockingExts = [".safetensors", ".bslt", ".strata", ".tffp6"]
        for name in entries where !name.hasPrefix(".") {
            let lower = name.lowercased()
            if blockingExts.contains(where: { lower.hasSuffix($0) }) { return true }
        }
        for subName in ["transformer", "diffusion_models"] {
            let sub = directory.appending(component: subName)
            guard let subEntries = try? FileManager.default.contentsOfDirectory(atPath: sub.path) else { continue }
            if subEntries.contains(where: { !$0.hasPrefix(".") && $0.lowercased().hasSuffix(".safetensors") }) {
                return true
            }
        }
        return false
    }
}
