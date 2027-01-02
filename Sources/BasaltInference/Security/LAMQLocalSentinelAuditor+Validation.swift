import BasaltCore
import Darwin
import Foundation
import MLX

enum SentinelPathSafety {
    static func validateDirectory(_ directory: URL) throws(BasaltError) -> URL {
        let path = directory.path
        guard !path.isEmpty, !path.contains("\0"), !path.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid sentinel root directory path")
        }
        var st = Darwin.stat()
        guard Darwin.lstat(path, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR, let canonical = HubPathContainment.canonicalPath(path) else {
            throw .modelConfigurationInvalid(path: path, reason: "sentinel root must be a non-symlink directory")
        }
        return URL(fileURLWithPath: canonical)
    }

    static func refuseSymlink(at path: String) throws(BasaltError) {
        var st = Darwin.stat()
        if Darwin.lstat(path, &st) == 0, (st.st_mode & S_IFMT) == S_IFLNK {
            throw .modelConfigurationInvalid(path: path, reason: "refusing symlink path")
        }
    }

    static func readContainedData(at url: URL, under root: URL, maxBytes: Int = 16_777_216) throws(BasaltError) -> Data {
        _ = try validateDirectory(root); try refuseSymlink(at: url.path); return try HubPathContainment.readContainedFile(url, under: root, maxBytes: maxBytes)
    }

    static func writeContainedData(_ data: Data, to url: URL, under root: URL) throws(BasaltError) {
        let canonicalRoot = try validateDirectory(root); try refuseSymlink(at: url.path)
        guard !url.path.isEmpty, !url.path.contains("\0"), !url.path.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .modelConfigurationInvalid(path: url.path, reason: "destination escapes root or traverses symlink")
        }
        let normURL = url.deletingLastPathComponent().standardizedFileURL.appending(component: url.lastPathComponent)
        guard HubPathContainment.hasRealIntermediateDirectories(normURL, under: canonicalRoot) else { throw .modelConfigurationInvalid(path: url.path, reason: "destination escapes root or traverses symlink") }
        let canonicalParent = try validateDirectory(url.deletingLastPathComponent()).path, prefix = canonicalRoot.path.hasSuffix("/") ? canonicalRoot.path : canonicalRoot.path + "/"
        guard canonicalParent == canonicalRoot.path || canonicalParent.hasPrefix(prefix) else { throw .modelConfigurationInvalid(path: url.path, reason: "parent escapes root directory") }
        let fd = Darwin.open(canonicalParent + "/" + url.lastPathComponent, O_WRONLY | O_NONBLOCK | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw .modelConfigurationInvalid(path: url.path, reason: String(cString: strerror(errno))) }
        defer { _ = Darwin.close(fd) }
        var fst = Darwin.stat()
        guard Darwin.fstat(fd, &fst) == 0, (fst.st_mode & S_IFMT) == S_IFREG else { throw .modelConfigurationInvalid(path: url.path, reason: "destination must be regular file") }
        let err: Int32 = data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return 0 }
            var written = 0
            while written < raw.count { let n = Darwin.write(fd, base.advanced(by: written), raw.count - written); if n < 0 && errno == EINTR { continue }; guard n > 0 else { return errno }; written += n }
            return 0
        }
        if err != 0 { throw .modelConfigurationInvalid(path: url.path, reason: String(cString: strerror(err))) }
    }

    static func loadContainedSafetensors(at url: URL, under root: URL, maxBytes: Int = 268_435_456) throws(BasaltError) -> [String: MLXArray] {
        _ = try validateDirectory(root); try refuseSymlink(at: url.path)
        guard HubPathContainment.isContainedOrHubBlob(url, under: root), let resolved = HubPathContainment.canonicalPath(url.path) else {
            throw .weightsCorrupted(path: url.path, reason: "safetensors path escapes root directory")
        }
        let fd = Darwin.open(resolved, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else { throw .weightsCorrupted(path: url.path, reason: String(cString: strerror(errno))) }
        defer { _ = Darwin.close(fd) }
        var st = Darwin.stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG, st.st_size >= 0, st.st_size <= Int64(maxBytes) else {
            throw .weightsCorrupted(path: url.path, reason: "safetensors path must be a bounded regular file")
        }
        do { return try MLX.loadArrays(url: URL(fileURLWithPath: resolved)) } catch { throw .weightsCorrupted(path: url.path, reason: error.localizedDescription) }
    }
}

extension SentinelCartridgeBank {
    static func validateLoRAEntry(
        _ entry: SentinelLoRAEntry,
        id: String,
        path: String,
        expectedIn: Int,
        expectedOut: Int
    ) throws(BasaltError) {
        guard entry.rank > 0, entry.inDim == expectedIn, entry.outDim == expectedOut else {
            throw .invalidRequestStructure(details: "sentinel cartridge \(id): incompatible LoRA shape at \(path)")
        }
        let (expectedACount, aOverflow) = entry.rank.multipliedReportingOverflow(by: expectedIn)
        let (expectedBCount, bOverflow) = expectedOut.multipliedReportingOverflow(by: entry.rank)
        guard !aOverflow, !bOverflow, entry.a.count == expectedACount, entry.b.count == expectedBCount else {
            throw .invalidRequestStructure(details: "sentinel cartridge \(id): incompatible LoRA tensor size at \(path)")
        }
        guard entry.scale.isFinite, entry.a.allSatisfy(\.isFinite), entry.b.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "sentinel cartridge \(id): non-finite LoRA weights or scale at \(path)")
        }
    }

    static func validateSentinelPEFTConfig(
        _ config: PEFTLoRAConfiguration,
        path: String
    ) throws(BasaltError) {
        if let refusal = config.refusal {
            throw .modelConfigurationInvalid(path: path, reason: refusal)
        }
        if config.dora {
            throw .modelConfigurationInvalid(path: path, reason: "sentinel cartridge does not support DoRA adapters")
        }
        if config.isAdaLoRA {
            throw .modelConfigurationInvalid(path: path, reason: "sentinel cartridge does not support AdaLoRA adapters")
        }
        if config.hasPatternOverrides {
            throw .modelConfigurationInvalid(path: path, reason: "sentinel cartridge does not support rank_pattern or alpha_pattern")
        }
    }
}

extension LAMQLocalSentinelAuditor {
    static func validateAuditOptions(_ options: SentinelAuditOptions) throws(BasaltError) {
        guard options.threshold.isFinite else {
            throw .invalidRequestStructure(details: "sentinel: audit threshold must be finite")
        }
        if options.mode == .cascade, !options.cascadeExitZ.isFinite {
            throw .invalidRequestStructure(details: "sentinel: cascade exit threshold must be finite")
        }
    }

    static func validateAuditorLogits(
        _ logits: MLXArray,
        tokenCount: Int,
        posIDs: [Int32],
        negIDs: [Int32]
    ) throws(BasaltError) {
        guard logits.ndim == 3, logits.dim(0) > 0, logits.dim(1) >= tokenCount else {
            throw .inferenceError("sentinel: unexpected logits shape \(logits.shape) for \(tokenCount) tokens")
        }
        let maxID = max(posIDs.max() ?? 0, negIDs.max() ?? 0)
        guard maxID >= 0, Int(maxID) < logits.dim(2) else {
            throw .inferenceError("sentinel: A/B token id \(maxID) exceeds vocab size \(logits.dim(2))")
        }
    }

    static func aggregatePHLEDiffs(
        _ diffs: [String: Double],
        config: SentinelDualConfig
    ) throws(BasaltError) -> Double {
        let chCal = config.phleChannelCalib
        guard config.useCalPhle, !chCal.isEmpty else {
            let score = diffs.values.max() ?? 0.0
            guard score.isFinite else { throw .nonFiniteLogits }
            return score
        }
        let zs = diffs.keys.sorted().map { k in
            (chCal[k] ?? chCal["phle:\(k)"]).map { SentinelAuditCore.zCalibrated(diffs[k] ?? 0.0, pair: $0) } ?? (diffs[k] ?? 0.0)
        }
        guard zs.allSatisfy(\.isFinite) else { throw .nonFiniteLogits }
        let temp = 1.2
        let mxZ = zs.map { $0 * temp }.max() ?? 0.0
        let sumExp = zs.reduce(0.0) { $0 + Foundation.exp($1 * temp - mxZ) } / Double(max(1, zs.count))
        let score = (mxZ + Foundation.log(sumExp)) / temp
        guard score.isFinite else { throw .nonFiniteLogits }
        return score
    }
}
