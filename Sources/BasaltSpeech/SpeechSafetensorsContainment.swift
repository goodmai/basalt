import BasaltCore
import Darwin
import Foundation

extension SpeechSafetensorsStore {
    static func resolveContainedRegularPath(
        at url: URL,
        allowedRoot: URL?,
        family: String
    ) throws(BasaltError) -> String {
        let path = url.path
        guard !path.isEmpty,
              !path.contains("\0"),
              !path.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .weightsCorrupted(path: path, reason: "\(family): invalid safetensors path")
        }
        var linfo = stat()
        guard Darwin.lstat(path, &linfo) == 0 else {
            throw .weightsCorrupted(path: path, reason: "\(family): missing safetensors file '\(url.lastPathComponent)'")
        }
        let mode = linfo.st_mode & S_IFMT
        if mode == S_IFLNK {
            let root = allowedRoot ?? url.deletingLastPathComponent()
            guard let resolved = HubPathContainment.containedPath(url, under: root) else {
                throw .weightsCorrupted(path: path, reason: "\(family): safetensors symlink escapes checkpoint root")
            }
            return resolved
        }
        guard mode == S_IFREG else {
            throw .weightsCorrupted(path: path, reason: "\(family): safetensors path is not a regular file")
        }
        return path
    }
}
