import Darwin
import Foundation

public struct BehaveFLClientUpdate: Sendable, Codable, Equatable {
    public let peerID: String; public let sampleCount: Int; public let delta: [Float]
    public init(peerID: String, sampleCount: Int, delta: [Float]) { (self.peerID, self.sampleCount, self.delta) = (peerID, sampleCount, delta) }
}
public struct BehaveFLConfig: Sendable, Codable, Equatable {
    public let maxL2Norm: Double; public let maxProxyDot: Double
    public init(maxL2Norm: Double = 10.0, maxProxyDot: Double = 0.0) { (self.maxL2Norm, self.maxProxyDot) = (maxL2Norm, maxProxyDot) }
    public func validate() throws(BasaltError) {
        guard maxL2Norm.isFinite, maxL2Norm > 0, maxProxyDot.isFinite else { throw .invalidRequestStructure(details: "behavefl: invalid maxL2Norm or maxProxyDot") }
    }
}
public enum BehaveFLQuarantineReason: String, Sendable, Codable, Equatable { case nonFiniteValue, normExceeded, adverseDirectionalProxy }
public struct BehaveFLClientVerdict: Sendable, Codable, Equatable {
    public let peerID: String; public let accepted: Bool; public let proxyDot: Double?; public let l2Norm: Double?; public let quarantineReason: BehaveFLQuarantineReason?
    public init(peerID: String, accepted: Bool, proxyDot: Double?, l2Norm: Double?, quarantineReason: BehaveFLQuarantineReason?) {
        (self.peerID, self.accepted, self.proxyDot, self.l2Norm, self.quarantineReason) = (peerID, accepted, proxyDot, l2Norm, quarantineReason)
    }
}

public struct BehaveFLAggregationResult: Sendable, Codable, Equatable {
    public let aggregateDelta: [Float]
    public let acceptedPeerIDs: [String]
    public let quarantinedPeerIDs: [String]
    public let verdicts: [BehaveFLClientVerdict]
    public let totalAcceptedSamples: Int
}

public enum BehaveFLScreener {
    public static func validateWireKeys(_ keys: [String], mode: FederatedPEFTMode, peerID: String) throws(BasaltError) {
        for key in keys where !PerFedLoRAAggregator.isPermittedWireKey(key, mode: mode) {
            throw .invalidRequestStructure(details: "behavefl: forbidden wire key '\(key)' from '\(peerID)' for \(mode.rawValue)")
        }
    }

    public static func validateBatchInputs(referenceGradient: [Float], updates: [BehaveFLClientUpdate], config: BehaveFLConfig) throws(BasaltError) {
        try config.validate()
        guard !referenceGradient.isEmpty else { throw .invalidRequestStructure(details: "behavefl: empty reference gradient") }
        for value in referenceGradient where !value.isFinite { throw .invalidRequestStructure(details: "behavefl: non-finite reference gradient") }
        var seen = Set<String>()
        for update in updates {
            let peerKey = update.peerID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !peerKey.isEmpty else {
                throw .invalidRequestStructure(details: "behavefl: empty peerID")
            }
            guard seen.insert(peerKey).inserted else {
                throw .invalidRequestStructure(details: "behavefl: duplicate peerID '\(peerKey)'")
            }
            guard update.sampleCount > 0, update.delta.count == referenceGradient.count else {
                throw .invalidRequestStructure(details: "behavefl: invalid sampleCount or delta length for '\(update.peerID)'")
            }
        }
    }

    public static func screenClient(referenceGradient: [Float], update: BehaveFLClientUpdate, config: BehaveFLConfig) -> BehaveFLClientVerdict {
        var normSq = 0.0; var dot = 0.0
        for idx in referenceGradient.indices {
            let d = Double(update.delta[idx]); let g = Double(referenceGradient[idx])
            guard d.isFinite, g.isFinite else {
                return BehaveFLClientVerdict(peerID: update.peerID, accepted: false, proxyDot: nil, l2Norm: nil, quarantineReason: .nonFiniteValue)
            }
            normSq += d * d; dot += g * d
        }
        let norm = normSq.squareRoot()
        guard norm.isFinite, dot.isFinite else {
            return BehaveFLClientVerdict(peerID: update.peerID, accepted: false, proxyDot: nil, l2Norm: nil, quarantineReason: .nonFiniteValue)
        }
        if norm > config.maxL2Norm {
            return BehaveFLClientVerdict(peerID: update.peerID, accepted: false, proxyDot: dot, l2Norm: norm, quarantineReason: .normExceeded)
        }
        if dot > config.maxProxyDot {
            return BehaveFLClientVerdict(peerID: update.peerID, accepted: false, proxyDot: dot, l2Norm: norm, quarantineReason: .adverseDirectionalProxy)
        }
        return BehaveFLClientVerdict(peerID: update.peerID, accepted: true, proxyDot: dot, l2Norm: norm, quarantineReason: nil)
    }

    public static func screenAndAggregate(referenceGradient: [Float], updates: [BehaveFLClientUpdate], config: BehaveFLConfig = BehaveFLConfig()) throws(BasaltError) -> BehaveFLAggregationResult {
        try validateBatchInputs(referenceGradient: referenceGradient, updates: updates, config: config)
        var accepted: [BehaveFLClientUpdate] = []; var quarantinedIDs: [String] = []; var verdicts: [BehaveFLClientVerdict] = []; var totalSamples = 0
        for update in updates {
            let verdict = screenClient(referenceGradient: referenceGradient, update: update, config: config)
            verdicts.append(verdict)
            if verdict.accepted {
                let (nextTotal, overflow) = totalSamples.addingReportingOverflow(update.sampleCount)
                guard !overflow else { throw .invalidRequestStructure(details: "behavefl: accepted sampleCount overflow") }
                totalSamples = nextTotal; accepted.append(update)
            } else { quarantinedIDs.append(update.peerID) }
        }
        let delta = try weightedDelta(dim: referenceGradient.count, accepted: accepted, totalSamples: totalSamples)
        return BehaveFLAggregationResult(aggregateDelta: delta, acceptedPeerIDs: accepted.map(\.peerID), quarantinedPeerIDs: quarantinedIDs, verdicts: verdicts, totalAcceptedSamples: totalSamples)
    }

    private static func weightedDelta(dim: Int, accepted: [BehaveFLClientUpdate], totalSamples: Int) throws(BasaltError) -> [Float] {
        guard !accepted.isEmpty, totalSamples > 0 else { return Array(repeating: 0, count: dim) }
        var acc = Array(repeating: 0.0, count: dim); let denom = Double(totalSamples)
        for update in accepted {
            let weight = Double(update.sampleCount) / denom
            for idx in acc.indices { acc[idx] += Double(update.delta[idx]) * weight }
        }
        var out = Array(repeating: Float(0), count: dim)
        for idx in acc.indices {
            let value = Float(acc[idx])
            guard value.isFinite else { throw .nonFiniteLogits }
            out[idx] = value
        }
        return out
    }
}

public struct TopologicalBackdoorConfig: Sendable, Codable, Equatable {
    public let minClients: Int; public let zThreshold: Double; public let madFloor: Double
    public init(minClients: Int = 4, zThreshold: Double = 3.0, madFloor: Double = 1e-6) {
        (self.minClients, self.zThreshold, self.madFloor) = (minClients, zThreshold, madFloor)
    }
    public func validate() throws(BasaltError) {
        guard minClients >= 2, minClients <= TopologicalBackdoorFilter.maxClients, zThreshold.isFinite, zThreshold >= 0, madFloor.isFinite, madFloor > 0 else {
            throw .invalidRequestStructure(details: "topo-filter: invalid config bounds")
        }
    }
}

public struct TopologicalBackdoorResult: Sendable, Codable, Equatable {
    public let abstained: Bool; public let flaggedClientIndices: [Int]; public let mstEdgeLengths: [Double]
    public let medianPersistence: Double; public let madPersistence: Double; public let cutoff: Double
}

private struct WeightedEdge: Equatable { let dist: Double; let u: Int; let v: Int }

private struct DisjointSet {
    private var parent: [Int]; private var size: [Int]
    init(count: Int) { (self.parent, self.size) = (Array(0 ..< count), Array(repeating: 1, count: count)) }
    mutating func find(_ node: Int) -> Int {
        var root = node; while parent[root] != root { root = parent[root] }
        var cur = node; while parent[cur] != root { let next = parent[cur]; parent[cur] = root; cur = next }
        return root
    }
    mutating func union(_ a: Int, _ b: Int) -> Bool {
        let (ra, rb) = (find(a), find(b))
        if ra == rb { return false }
        if size[ra] > size[rb] || (size[ra] == size[rb] && ra < rb) { parent[rb] = ra; size[ra] += size[rb] } else { parent[ra] = rb; size[rb] += size[ra] }
        return true
    }
}

public enum TopologicalBackdoorFilter {
    public static let maxClients = 256

    public static func filter(clients: [[Float]], config: TopologicalBackdoorConfig = TopologicalBackdoorConfig()) throws(BasaltError) -> TopologicalBackdoorResult {
        try config.validate()
        guard clients.count <= maxClients else { throw .invalidRequestStructure(details: "topo-filter: client count exceeds max \(maxClients)") }
        guard clients.count >= config.minClients else {
            return TopologicalBackdoorResult(abstained: true, flaggedClientIndices: [], mstEdgeLengths: [], medianPersistence: 0, madPersistence: 0, cutoff: 0)
        }
        let dim = clients[0].count
        guard dim > 0 else { throw .invalidRequestStructure(details: "topo-filter: empty client dimension") }
        for row in clients {
            guard row.count == dim else { throw .invalidRequestStructure(details: "topo-filter: client dimension mismatch") }
            for value in row where !value.isFinite { throw .invalidRequestStructure(details: "topo-filter: non-finite client value") }
        }
        let mstEdges = extractMST(nodeCount: clients.count, sortedEdges: try buildSortedEdges(clients: clients))
        let lengths = mstEdges.map(\.dist); let median = computeMedian(sortedValues: lengths)
        var absDevs = lengths.map { abs($0 - median) }; absDevs.sort()
        let mad = computeMedian(sortedValues: absDevs)
        let cutoff = median + config.zThreshold * max(1.4826 * mad, config.madFloor)
        let flagged = flagOutsideLargestComponent(nodeCount: clients.count, mstEdges: mstEdges, cutoff: cutoff)
        return TopologicalBackdoorResult(abstained: false, flaggedClientIndices: flagged, mstEdgeLengths: lengths, medianPersistence: median, madPersistence: mad, cutoff: cutoff)
    }

    private static func buildSortedEdges(clients: [[Float]]) throws(BasaltError) -> [WeightedEdge] {
        var edges: [WeightedEdge] = []; edges.reserveCapacity(clients.count * (clients.count - 1) / 2)
        for u in 0 ..< clients.count {
            for v in (u + 1) ..< clients.count {
                var sumSq = 0.0
                for d in clients[u].indices { let diff = Double(clients[u][d]) - Double(clients[v][d]); sumSq += diff * diff }
                let dist = sumSq.squareRoot()
                guard dist.isFinite else { throw .invalidRequestStructure(details: "topo-filter: non-finite pairwise distance") }
                edges.append(WeightedEdge(dist: dist, u: u, v: v))
            }
        }
        edges.sort { $0.dist != $1.dist ? $0.dist < $1.dist : ($0.u != $1.u ? $0.u < $1.u : $0.v < $1.v) }
        return edges
    }

    private static func extractMST(nodeCount: Int, sortedEdges: [WeightedEdge]) -> [WeightedEdge] {
        var dsu = DisjointSet(count: nodeCount); var mst: [WeightedEdge] = []; mst.reserveCapacity(nodeCount - 1)
        for edge in sortedEdges where dsu.union(edge.u, edge.v) { mst.append(edge); if mst.count == nodeCount - 1 { break } }
        return mst
    }

    private static func flagOutsideLargestComponent(nodeCount: Int, mstEdges: [WeightedEdge], cutoff: Double) -> [Int] {
        guard mstEdges.contains(where: { $0.dist > cutoff }) else { return [] }
        var dsu = DisjointSet(count: nodeCount)
        for edge in mstEdges where edge.dist <= cutoff { _ = dsu.union(edge.u, edge.v) }
        var counts = Array(repeating: 0, count: nodeCount); var roots = Array(repeating: 0, count: nodeCount)
        for idx in 0 ..< nodeCount { let r = dsu.find(idx); roots[idx] = r; counts[r] += 1 }
        var primaryRoot = 0; var primarySize = -1
        for idx in 0 ..< nodeCount where counts[idx] > primarySize { primarySize = counts[idx]; primaryRoot = idx }
        return (0 ..< nodeCount).filter { roots[$0] != primaryRoot }
    }

    private static func computeMedian(sortedValues: [Double]) -> Double {
        guard !sortedValues.isEmpty else { return 0 }
        let mid = sortedValues.count / 2
        return sortedValues.count.isMultiple(of: 2) ? 0.5 * (sortedValues[mid - 1] + sortedValues[mid]) : sortedValues[mid]
    }
}

public enum LLMXrayFindingKind: String, Sendable, Codable, Equatable { case privateKeyHeader, apiKeyPattern, systemPromptLeak, scanTruncated, unsafePath }
public enum LLMXraySeverity: String, Sendable, Codable, Equatable { case warning, critical }
public struct LLMXrayFinding: Sendable, Codable, Equatable {
    public let relativePath: String; public let kind: LLMXrayFindingKind; public let severity: LLMXraySeverity; public let lineNumber: Int?; public let message: String
}
public struct LLMXrayBundleFile: Sendable, Codable, Equatable {
    public let relativePath: String; public let content: Data; public let wasTruncated: Bool
    public init(relativePath: String, content: Data, wasTruncated: Bool = false) { (self.relativePath, self.content, self.wasTruncated) = (relativePath, content, wasTruncated) }
}
public struct LLMXrayAuditReport: Sendable, Codable, Equatable { public let passed: Bool; public let scannedFiles: Int; public let truncated: Bool; public let findings: [LLMXrayFinding] }

public enum LLMXrayBundleAuditor {
    public static let defaultMaxFileScanBytes = 256 * 1024
    public static let maxAllowedScanBytes = 16 * 1024 * 1024
    public static let defaultMaxFiles = 1_024

    public static func auditInMemoryFiles(_ files: [LLMXrayBundleFile], maxFileScanBytes: Int = defaultMaxFileScanBytes, maxFiles: Int = defaultMaxFiles) throws(BasaltError) -> LLMXrayAuditReport {
        try validateLimits(maxFileScanBytes: maxFileScanBytes, maxFiles: maxFiles)
        var findings: [LLMXrayFinding] = []; var truncated = files.count > maxFiles
        func push(_ f: LLMXrayFinding) -> Bool {
            if findings.count >= maxFindings { truncated = true; return false }
            findings.append(f); if findings.count == maxFindings { truncated = true; return false }; return true
        }
        if truncated { _ = push(LLMXrayFinding(relativePath: ".", kind: .scanTruncated, severity: .critical, lineNumber: nil, message: "bundle file count limit exceeded")) }
        let limit = min(files.count, maxFiles); var scanned = 0
        for idx in 0 ..< limit {
            scanned += 1; let file = files[idx]
            if isUnsafeRelativePath(file.relativePath) {
                if !push(LLMXrayFinding(relativePath: "<redacted-path>", kind: .unsafePath, severity: .critical, lineNumber: nil, message: "unsafe relative bundle path rejected")) { break }
            } else if scanFile(file, maxFileScanBytes: maxFileScanBytes, into: &findings) {
                truncated = true; if findings.count >= maxFindings { break }
            }
        }
        return LLMXrayAuditReport(passed: findings.isEmpty && !truncated, scannedFiles: scanned, truncated: truncated, findings: findings)
    }

    private static let maxOpenDirs = 64
    private static let maxFindings = 1_024
    private static let maxEntriesCap = 16_384

    private struct BundleWalkState {
        let maxFileScanBytes: Int; let maxFiles: Int; let maxEntries: Int
        var findings: [LLMXrayFinding] = []; var truncated = false; var scanned = 0; var seenEntries = 0
        var stack: [(fd: Int32, prefix: String)] = []
        mutating func addFinding(_ f: LLMXrayFinding) -> Bool {
            if findings.count >= maxFindings { truncated = true; return false }
            findings.append(f)
            if findings.count == maxFindings { truncated = true; return false }
            return true
        }
    }

    public static func auditBundle(at directory: URL, maxFileScanBytes: Int = defaultMaxFileScanBytes, maxFiles: Int = defaultMaxFiles) throws(BasaltError) -> LLMXrayAuditReport {
        try validateLimits(maxFileScanBytes: maxFileScanBytes, maxFiles: maxFiles)
        let root = try TopologyFileGuard.validateDirectory(directory)
        let rootFD = Darwin.open(root.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard rootFD >= 0 else { throw .modelConfigurationInvalid(path: root.path, reason: "unable to open bundle directory safely") }
        let entryCap = min(maxFiles <= Int.max / 4 ? maxFiles * 4 : maxEntriesCap, maxEntriesCap)
        var state = BundleWalkState(maxFileScanBytes: maxFileScanBytes, maxFiles: maxFiles, maxEntries: entryCap, stack: [(rootFD, "")])
        defer { for item in state.stack { _ = Darwin.close(item.fd) } }
        while let current = state.stack.popLast() { if !walkDirectory(current, state: &state) { break } }
        return LLMXrayAuditReport(passed: state.findings.isEmpty && !state.truncated, scannedFiles: state.scanned, truncated: state.truncated, findings: state.findings)
    }

    private static func walkDirectory(_ current: (fd: Int32, prefix: String), state: inout BundleWalkState) -> Bool {
        let label = current.prefix.isEmpty ? "." : current.prefix
        guard let dir = Darwin.fdopendir(current.fd) else {
            _ = Darwin.close(current.fd)
            _ = state.addFinding(LLMXrayFinding(relativePath: label, kind: .unsafePath, severity: .critical, lineNumber: nil, message: "unable to open bundle directory handle")); return false
        }
        defer { _ = Darwin.closedir(dir) }
        let remaining = state.maxEntries - state.seenEntries
        guard remaining > 0 else {
            state.truncated = true; _ = state.addFinding(LLMXrayFinding(relativePath: label, kind: .scanTruncated, severity: .critical, lineNumber: nil, message: "bundle entry count limit exceeded")); return false
        }
        guard let result = readDirNames(dir, limit: remaining) else {
            _ = state.addFinding(LLMXrayFinding(relativePath: label, kind: .unsafePath, severity: .critical, lineNumber: nil, message: "unable to enumerate bundle directory")); return false
        }
        state.seenEntries += result.names.count
        if result.hitLimit {
            state.truncated = true; _ = state.addFinding(LLMXrayFinding(relativePath: label, kind: .scanTruncated, severity: .critical, lineNumber: nil, message: "bundle entry count limit exceeded")); return false
        }
        let dirFD = Darwin.dirfd(dir)
        for name in result.names {
            let rel = current.prefix.isEmpty ? name : "\(current.prefix)/\(name)"
            if !handleBundleEntry(dirFD: dirFD, name: name, rel: rel, state: &state) { return false }
        }
        return true
    }

    private static func handleBundleEntry(dirFD: Int32, name: String, rel: String, state: inout BundleWalkState) -> Bool {
        if isUnsafeRelativePath(rel) {
            return state.addFinding(LLMXrayFinding(relativePath: "<redacted-path>", kind: .unsafePath, severity: .critical, lineNumber: nil, message: "unsafe relative bundle entry rejected"))
        }
        let childFD = Darwin.openat(dirFD, name, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK); var st = stat()
        guard childFD >= 0, Darwin.fstat(childFD, &st) == 0 else {
            if childFD >= 0 { _ = Darwin.close(childFD) }
            return state.addFinding(LLMXrayFinding(relativePath: rel, kind: .unsafePath, severity: .critical, lineNumber: nil, message: "unsafe or unreadable bundle entry rejected"))
        }
        let kind = st.st_mode & S_IFMT
        if kind == S_IFDIR {
            guard state.stack.count < maxOpenDirs else {
                _ = Darwin.close(childFD); state.truncated = true
                _ = state.addFinding(LLMXrayFinding(relativePath: rel, kind: .scanTruncated, severity: .critical, lineNumber: nil, message: "bundle directory FD budget exceeded")); return false
            }
            state.stack.append((childFD, rel)); return true
        }
        if kind != S_IFREG {
            _ = Darwin.close(childFD)
            return state.addFinding(LLMXrayFinding(relativePath: rel, kind: .unsafePath, severity: .critical, lineNumber: nil, message: "symlink or non-regular entry rejected"))
        }
        if state.scanned >= state.maxFiles {
            _ = Darwin.close(childFD); state.truncated = true
            _ = state.addFinding(LLMXrayFinding(relativePath: rel, kind: .scanTruncated, severity: .critical, lineNumber: nil, message: "bundle file count limit exceeded")); return false
        }
        state.scanned += 1
        let file = readBundleFD(childFD, fileSize: Int64(st.st_size), relativePath: rel, maxBytes: state.maxFileScanBytes)
        if scanFile(file, maxFileScanBytes: state.maxFileScanBytes, into: &state.findings) { state.truncated = true }
        if state.findings.count >= maxFindings { state.truncated = true; return false }
        return true
    }

    private static func readDirNames(_ dir: UnsafeMutablePointer<DIR>, limit: Int) -> (names: [String], hitLimit: Bool)? {
        var names: [String] = []
        while true {
            errno = 0
            guard let entry = Darwin.readdir(dir) else { return errno == 0 ? (names.sorted(), false) : nil }
            let name = withUnsafeBytes(of: entry.pointee.d_name) { String(bytes: $0.prefix { $0 != 0 }, encoding: .utf8) }
            guard let name else { return nil }
            if name == "." || name == ".." { continue }
            if names.count >= limit { return (names.sorted(), true) }
            names.append(name)
        }
    }

    private static func validateLimits(maxFileScanBytes: Int, maxFiles: Int) throws(BasaltError) {
        guard maxFileScanBytes > 0, maxFileScanBytes <= maxAllowedScanBytes, maxFiles > 0, maxFiles <= maxEntriesCap else {
            throw .invalidRequestStructure(details: "llmxray: invalid scan byte or file count limit")
        }
    }

    private static func readBundleFD(_ fd: Int32, fileSize: Int64, relativePath: String, maxBytes: Int) -> LLMXrayBundleFile {
        defer { _ = Darwin.close(fd) }
        let prefixLen = Int(min(max(0, fileSize), Int64(maxBytes)))
        var buffer = Array(repeating: UInt8(0), count: prefixLen); var offset = 0; var failed = false
        while offset < prefixLen {
            let n = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.read(fd, base.advanced(by: offset), prefixLen - offset)
            }
            if n > 0 { offset += n } else if n < 0 && errno == EINTR { continue } else { failed = true; break }
        }
        var grewAfterStat = false
        while !failed && fileSize <= Int64(maxBytes) {
            var probeByte: UInt8 = 0; let extra = Darwin.read(fd, &probeByte, 1)
            if extra > 0 { grewAfterStat = true; break } else if extra == 0 { break } else if errno != EINTR { failed = true; break }
        }
        return LLMXrayBundleFile(relativePath: relativePath, content: Data(buffer.prefix(offset)), wasTruncated: fileSize > Int64(maxBytes) || grewAfterStat || failed || offset < prefixLen)
    }

    private static func isUnsafeRelativePath(_ path: String) -> Bool {
        guard !path.isEmpty, !path.contains("\0"), !path.hasPrefix("/"), !path.hasPrefix("~"), !path.contains("\\"), !path.hasSuffix("/") else { return true }
        return path.split(separator: "/", omittingEmptySubsequences: false).contains { $0.isEmpty || $0 == "." || $0 == ".." }
    }

    private static func scanFile(_ file: LLMXrayBundleFile, maxFileScanBytes: Int, into findings: inout [LLMXrayFinding]) -> Bool {
        var isTruncated = file.wasTruncated || file.content.count > maxFileScanBytes
        func push(_ f: LLMXrayFinding) -> Bool {
            if findings.count >= maxFindings { isTruncated = true; return false }
            findings.append(f); if findings.count == maxFindings { isTruncated = true; return false }; return true
        }
        if isTruncated && !push(LLMXrayFinding(relativePath: file.relativePath, kind: .scanTruncated, severity: .critical, lineNumber: nil, message: "file scan truncated before EOF")) { return true }
        let text = String(decoding: file.content.prefix(maxFileScanBytes), as: UTF8.self)
        let beginToken = ["-----", "BEGIN "].joined(); let keyToken = ["PRIVATE", "KEY-----"].joined(separator: " ")
        let promptMarkers = ["you are a helpful assistant", "<|system|>", "<|im_start|>system", "system_prompt:", "begin_system_prompt", "do not reveal these instructions"]
        for (idx, rawLine) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
            let line = String(rawLine); let lineNo = idx + 1
            if line.range(of: beginToken, options: .caseInsensitive) != nil && line.range(of: keyToken, options: .caseInsensitive) != nil && !push(LLMXrayFinding(relativePath: file.relativePath, kind: .privateKeyHeader, severity: .critical, lineNumber: lineNo, message: "private key header detected")) { return true }
            if containsAPIKeyPattern(in: line) && !push(LLMXrayFinding(relativePath: file.relativePath, kind: .apiKeyPattern, severity: .critical, lineNumber: lineNo, message: "api key pattern detected")) { return true }
            if promptMarkers.contains(where: { line.range(of: $0, options: .caseInsensitive) != nil }) && !push(LLMXrayFinding(relativePath: file.relativePath, kind: .systemPromptLeak, severity: .warning, lineNumber: lineNo, message: "system prompt marker detected")) { return true }
        }
        return isTruncated
    }

    private static func containsAPIKeyPattern(in line: String) -> Bool {
        let rules: [(String, Int)] = [("sk-", 20), ("ghp_", 20), ("gho_", 20), ("github_pat_", 20), ("hf_", 20), ("akia", 16), ("bearer ", 24)]
        for (prefix, minLen) in rules {
            var start = line.startIndex
            while let hit = line.range(of: prefix, options: .caseInsensitive, range: start ..< line.endIndex) {
                var count = 0; var cur = hit.upperBound
                let allowDot = prefix == "bearer "
                while cur < line.endIndex, line[cur].unicodeScalars.count == 1, let v = line[cur].unicodeScalars.first?.value,
                      (48 ... 57).contains(v) || (65 ... 90).contains(v) || (97 ... 122).contains(v) || v == 95 || v == 45 || (allowDot && v == 46) {
                    count += 1; cur = line.index(after: cur)
                }
                if count >= minLen { return true }
                start = hit.upperBound
            }
        }
        return false
    }
}

public struct WrenVADConfig: Sendable, Codable, Equatable {
    public static let maxParameterBudget = 22_000
    public static let defaultSampleRate = 16_000
    public let sampleRate: Int; public let numBands: Int; public let hiddenDim: Int; public let ffnDim: Int; public let kernelSize: Int
    public var frameSize: Int = 400; public var hopSize: Int = 160
    public var minFrequencyHz: Double = 80.0; public var maxFrequencyHz: Double = 7_600.0; public var eps: Double = 1e-6

    public init(sampleRate: Int = defaultSampleRate, numBands: Int = 24, hiddenDim: Int = 64, ffnDim: Int = 112, kernelSize: Int = 3) {
        (self.sampleRate, self.numBands, self.hiddenDim, self.ffnDim, self.kernelSize) = (sampleRate, numBands, hiddenDim, ffnDim, kernelSize)
    }

    public var parameterCount: Int {
        guard numBands >= 0, hiddenDim >= 0, ffnDim >= 0, kernelSize >= 0 else { return Int.max }
        let terms: [(Int, Int)] = [(numBands, kernelSize), (numBands, hiddenDim), (hiddenDim, kernelSize), (hiddenDim, hiddenDim), (hiddenDim, ffnDim), (ffnDim, hiddenDim)]
        var total = 1
        for (a, b) in terms {
            let (p, po) = a.multipliedReportingOverflow(by: b); guard !po else { return Int.max }
            let (s, so) = total.addingReportingOverflow(p); guard !so else { return Int.max }; total = s
        }
        for bias in [numBands, hiddenDim, hiddenDim, hiddenDim, ffnDim, hiddenDim, hiddenDim] {
            let (s, so) = total.addingReportingOverflow(bias); guard !so else { return Int.max }; total = s
        }
        return total
    }

    public func validate() throws(BasaltError) {
        guard AudioChunk.validSampleRateRange.contains(sampleRate), numBands > 0, hiddenDim > 0, ffnDim > 0, kernelSize > 0,
              numBands <= 256, hiddenDim <= 512, ffnDim <= 1024, kernelSize <= 15 else {
            throw .invalidRequestStructure(details: "wren-vad: invalid sampleRate or architecture dimensions")
        }
        guard parameterCount <= Self.maxParameterBudget else {
            throw .invalidRequestStructure(details: "wren-vad: parameter count \(parameterCount) exceeds budget \(Self.maxParameterBudget)")
        }
        guard frameSize >= 16, frameSize <= AudioChunk.maxResampledSamples, hopSize >= 1, hopSize <= frameSize,
              minFrequencyHz.isFinite, maxFrequencyHz.isFinite, minFrequencyHz >= 0,
              maxFrequencyHz > minFrequencyHz, maxFrequencyHz <= Double(sampleRate) * 0.5, eps.isFinite, eps > 0 else {
            throw .invalidRequestStructure(details: "wren-vad: invalid window, frequency, or eps limits")
        }
    }
}

public struct WrenLinearWeights: Sendable, Codable, Equatable {
    public let weight: [Float]; public let bias: [Float]
    public init(weight: [Float], bias: [Float]) { (self.weight, self.bias) = (weight, bias) }
    public var parameterCount: Int { weight.count + bias.count }
}

public struct WrenConvBlockWeights: Sendable, Codable, Equatable {
    public let dwConv: WrenLinearWeights; public let pwProj: WrenLinearWeights
    public init(dwConv: WrenLinearWeights, pwProj: WrenLinearWeights) { (self.dwConv, self.pwProj) = (dwConv, pwProj) }
    public var parameterCount: Int { dwConv.parameterCount + pwProj.parameterCount }
}

public struct WrenVADWeights: Sendable, Codable, Equatable {
    public let block1: WrenConvBlockWeights
    public let block2: WrenConvBlockWeights
    public let ffnUp: WrenLinearWeights
    public let ffnDown: WrenLinearWeights
    public let head: WrenLinearWeights

    public init(block1: WrenConvBlockWeights, block2: WrenConvBlockWeights, ffnUp: WrenLinearWeights, ffnDown: WrenLinearWeights, head: WrenLinearWeights) {
        (self.block1, self.block2, self.ffnUp, self.ffnDown, self.head) = (block1, block2, ffnUp, ffnDown, head)
    }

    public var parameterCount: Int {
        block1.parameterCount + block2.parameterCount + ffnUp.parameterCount + ffnDown.parameterCount + head.parameterCount
    }

    public func validate(for config: WrenVADConfig) throws(BasaltError) {
        try config.validate()
        let checks: [(WrenLinearWeights, Int, Int, String)] = [
            (block1.dwConv, config.numBands * config.kernelSize, config.numBands, "block1.dwConv"),
            (block1.pwProj, config.hiddenDim * config.numBands, config.hiddenDim, "block1.pwProj"),
            (block2.dwConv, config.hiddenDim * config.kernelSize, config.hiddenDim, "block2.dwConv"),
            (block2.pwProj, config.hiddenDim * config.hiddenDim, config.hiddenDim, "block2.pwProj"),
            (ffnUp, config.ffnDim * config.hiddenDim, config.ffnDim, "ffnUp"),
            (ffnDown, config.hiddenDim * config.ffnDim, config.hiddenDim, "ffnDown"),
            (head, config.hiddenDim, 1, "head"),
        ]
        for (layer, wCount, bCount, label) in checks {
            guard layer.weight.count == wCount, layer.bias.count == bCount else {
                throw .invalidRequestStructure(details: "wren-vad: \(label) count mismatch")
            }
            for value in layer.weight where !value.isFinite { throw .invalidRequestStructure(details: "wren-vad: \(label) non-finite weight") }
            for value in layer.bias where !value.isFinite { throw .invalidRequestStructure(details: "wren-vad: \(label) non-finite bias") }
        }
        guard parameterCount <= WrenVADConfig.maxParameterBudget else { throw .invalidRequestStructure(details: "wren-vad: parameter count exceeds budget") }
    }
}

public enum WrenVADCore {
    public static func extractLogBandEnergies(samples: [Float], config: WrenVADConfig = WrenVADConfig()) throws(BasaltError) -> [[Float]] {
        try config.validate()
        guard samples.count <= AudioChunk.maxResampledSamples else { throw .invalidRequestStructure(details: "wren-vad: sample count exceeds limit") }
        for sample in samples where !sample.isFinite { throw .invalidRequestStructure(details: "wren-vad: non-finite audio sample") }
        guard !samples.isEmpty else { return [] }
        let frameCount = samples.count < config.frameSize ? 1 : 1 + (samples.count - config.frameSize) / config.hopSize
        let denom = Double(max(1, config.frameSize - 1))
        let window = (0 ..< config.frameSize).map { 0.5 * (1.0 - Foundation.cos(2.0 * Double.pi * Double($0) / denom)) }
        let bandStep = (config.maxFrequencyHz - config.minFrequencyHz) / Double(config.numBands)
        let coeffs = (0 ..< config.numBands).map { b in
            2.0 * Foundation.cos(2.0 * Double.pi * (config.minFrequencyHz + (Double(b) + 0.5) * bandStep) / Double(config.sampleRate))
        }
        var frames: [[Float]] = []; frames.reserveCapacity(frameCount); let norm = 1.0 / Double(config.frameSize)
        for frameIdx in 0 ..< frameCount {
            let start = frameIdx * config.hopSize; var energies = Array(repeating: Float(0), count: config.numBands)
            for b in 0 ..< config.numBands {
                var s1 = 0.0; var s2 = 0.0
                for n in 0 ..< config.frameSize {
                    let pos = start + n; let raw = pos < samples.count ? Double(min(1.0, max(-1.0, samples[pos]))) : 0.0
                    let s0 = raw * window[n] + coeffs[b] * s1 - s2; s2 = s1; s1 = s0
                }
                energies[b] = Float(Foundation.log(max(config.eps, max(0.0, s1 * s1 + s2 * s2 - coeffs[b] * s1 * s2) * norm)))
            }
            frames.append(energies)
        }
        return frames
    }

    public static func forwardCPU(features: [[Float]], weights: WrenVADWeights, config: WrenVADConfig = WrenVADConfig()) throws(BasaltError) -> [Float] {
        try weights.validate(for: config)
        guard !features.isEmpty else { return [] }
        for frame in features {
            guard frame.count == config.numBands else { throw .invalidRequestStructure(details: "wren-vad: feature band mismatch") }
            for value in frame where !value.isFinite { throw .invalidRequestStructure(details: "wren-vad: non-finite feature") }
        }
        let c1 = causalDepthwiseConv(features, layer: weights.block1.dwConv, channels: config.numBands, kernelSize: config.kernelSize)
        let h1 = applyLinear(c1, layer: weights.block1.pwProj, inDim: config.numBands, outDim: config.hiddenDim, applySiLU: true)
        let c2 = causalDepthwiseConv(h1, layer: weights.block2.dwConv, channels: config.hiddenDim, kernelSize: config.kernelSize)
        let h2 = applyLinear(c2, layer: weights.block2.pwProj, inDim: config.hiddenDim, outDim: config.hiddenDim, applySiLU: true)
        let up = applyLinear(h2, layer: weights.ffnUp, inDim: config.hiddenDim, outDim: config.ffnDim, applySiLU: true)
        let down = applyLinear(up, layer: weights.ffnDown, inDim: config.ffnDim, outDim: config.hiddenDim, applySiLU: false)
        var residual = h2
        for t in residual.indices { for c in 0 ..< config.hiddenDim { residual[t][c] += down[t][c] } }
        return applyLinear(residual, layer: weights.head, inDim: config.hiddenDim, outDim: 1, applySiLU: false).map { Float(LinearProbeWeights.stableSigmoid(Double($0[0]))) }
    }

    public static func stepVoiceTurn(
        chunk: AudioChunk, turnCore: inout VoiceTurnCore, weights: WrenVADWeights,
        config: WrenVADConfig = WrenVADConfig(), semanticEOTProbability: Float = 0, speakerPosteriors: [Float] = []
    ) throws(BasaltError) -> (decision: TurnDecision, probabilities: [Float]) {
        try config.validate()
        guard AudioChunk.validSampleRateRange.contains(chunk.sampleRate),
              let projected = AudioChunk.projectedSampleCount(inputSamples: chunk.samples.count, sourceRate: chunk.sampleRate, targetRate: config.sampleRate),
              projected <= AudioChunk.maxResampledSamples else {
            throw .invalidRequestStructure(details: "wren-vad: chunk sampleRate or length outside supported range")
        }
        let prepared = chunk.sampleRate == config.sampleRate ? chunk : chunk.resampled(to: config.sampleRate)
        let probs = try forwardCPU(features: try extractLogBandEnergies(samples: prepared.samples, config: config), weights: weights, config: config)
        guard !probs.isEmpty else { return (.listening, []) }
        let dt = Double(prepared.samples.count) / Double(config.sampleRate * probs.count)
        var lastDecision: TurnDecision = .listening; var committed: TurnDecision?
        for prob in probs {
            lastDecision = turnCore.step(vadProbability: prob, semanticEOTProbability: semanticEOTProbability, speakerPosteriors: speakerPosteriors, frameDurationSeconds: dt)
            if case .commitTurn = lastDecision, committed == nil { committed = lastDecision }
        }
        return (committed ?? lastDecision, probs)
    }

    private static func causalDepthwiseConv(_ input: [[Float]], layer: WrenLinearWeights, channels: Int, kernelSize: Int) -> [[Float]] {
        var out = Array(repeating: Array(repeating: Float(0), count: channels), count: input.count)
        for t in input.indices { for c in 0 ..< channels {
            var acc = Double(layer.bias[c])
            for k in 0 ..< kernelSize { let srcT = t - (kernelSize - 1) + k; if srcT >= 0 { acc += Double(input[srcT][c]) * Double(layer.weight[c * kernelSize + k]) } }
            out[t][c] = Float(acc)
        } }
        return out
    }
    private static func applyLinear(_ input: [[Float]], layer: WrenLinearWeights, inDim: Int, outDim: Int, applySiLU: Bool) -> [[Float]] {
        var out = Array(repeating: Array(repeating: Float(0), count: outDim), count: input.count)
        for t in input.indices { let row = input[t]; for o in 0 ..< outDim {
            var acc = Double(layer.bias[o])
            for i in 0 ..< inDim { acc += Double(row[i]) * Double(layer.weight[o * inDim + i]) }
            out[t][o] = Float(applySiLU ? acc * LinearProbeWeights.stableSigmoid(acc) : acc)
        } }
        return out
    }
}
