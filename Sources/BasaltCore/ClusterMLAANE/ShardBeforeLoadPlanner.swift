import Darwin
import Foundation

public enum ShardPlanError: Error, Sendable, Equatable, LocalizedError {
    case emptyCluster
    case invalidLayerCount(Int)
    case invalidStreamBuffer(UInt64)
    case insufficientMemory(required: UInt64, available: UInt64)
    case invalidSafetensorsHeader(String)
    case unsafePath(String)
    case meshUnreachable(from: String, to: String)
    case oddFusedGateUpRows(tensor: String, rows: Int)

    public var errorDescription: String? {
        switch self {
        case .emptyCluster:
            "Cluster shard plan requires at least one node."
        case .invalidLayerCount(let count):
            "Layer count must be positive, got \(count)."
        case .invalidStreamBuffer(let bytes):
            "Stream buffer bytes must be positive, got \(bytes)."
        case .insufficientMemory(let required, let available):
            "Cluster usable memory \(available) bytes is below required \(required) bytes."
        case .invalidSafetensorsHeader(let detail):
            "Invalid safetensors header: \(detail)."
        case .unsafePath(let path):
            "Refusing uncontained or non-regular safetensors path '\(path)'."
        case .meshUnreachable(let from, let to):
            "Cluster mesh reachability failed between '\(from)' and '\(to)'."
        case .oddFusedGateUpRows(let tensor, let rows):
            "Fused gate_up_proj '\(tensor)' has non-even row count \(rows)."
        }
    }
}

public struct SafetensorsByteSpan: Sendable, Equatable, Codable {
    public let shardFile: String
    public let dataOffset: UInt64
    public let byteLength: UInt64

    public init(shardFile: String, dataOffset: UInt64, byteLength: UInt64) {
        self.shardFile = shardFile
        self.dataOffset = dataOffset
        self.byteLength = byteLength
    }
}

public struct SafetensorsTensorSlice: Sendable, Equatable, Codable {
    public let name: String
    public let layerIndex: Int?
    public let span: SafetensorsByteSpan
    public let shape: [Int]
    public let dtype: String

    public var dataOffset: UInt64 { span.dataOffset }
    public var byteLength: UInt64 { span.byteLength }
    public var shardFile: String { span.shardFile }

    public init(
        name: String,
        layerIndex: Int?,
        span: SafetensorsByteSpan,
        shape: [Int],
        dtype: String
    ) {
        self.name = name
        self.layerIndex = layerIndex
        self.span = span
        self.shape = shape
        self.dtype = dtype
    }
}

public struct ClusterRankNodeSpec: Sendable, Equatable, Codable {
    public let rank: Int
    public let peerId: String
    public let host: String
    public let usableMemoryBytes: UInt64
    public let computeWeight: Double
    public let linkBandwidthGbps: Double

    public var isCoordinator: Bool { rank == 0 }

    public init(
        rank: Int,
        peerId: String,
        host: String,
        usableMemoryBytes: UInt64,
        computeWeight: Double = 1.0,
        linkBandwidthGbps: Double = 80.0
    ) {
        self.rank = rank
        self.peerId = peerId
        self.host = host
        self.usableMemoryBytes = usableMemoryBytes
        self.computeWeight = computeWeight
        self.linkBandwidthGbps = linkBandwidthGbps
    }

    public var effectiveScore: Double {
        let memGB = Double(usableMemoryBytes) / 1_073_741_824.0
        let linkFactor = min(1.5, max(0.25, linkBandwidthGbps / 80.0))
        return max(0.01, memGB * max(0.1, computeWeight) * linkFactor)
    }
}

public struct FusedGateUpShardSplit: Sendable, Equatable, Codable {
    public let tensorName: String
    public let totalIntermediateRows: Int
    public let gateRowRange: Range<Int>
    public let upRowRange: Range<Int>

    public init(
        tensorName: String,
        totalIntermediateRows: Int,
        gateRowRange: Range<Int>,
        upRowRange: Range<Int>
    ) {
        self.tensorName = tensorName
        self.totalIntermediateRows = totalIntermediateRows
        self.gateRowRange = gateRowRange
        self.upRowRange = upRowRange
    }

    public var isSymmetric: Bool {
        gateRowRange.count == upRowRange.count
            && upRowRange.lowerBound == totalIntermediateRows + gateRowRange.lowerBound
    }
}

public struct RankShardAssignment: Sendable, Equatable, Codable {
    public let rank: Int
    public let peerId: String
    public let layerRange: Range<Int>
    public let assignedTensors: [SafetensorsTensorSlice]
    public let totalAssignedBytes: UInt64
    public let gateUpSplits: [FusedGateUpShardSplit]

    public init(
        rank: Int,
        peerId: String,
        layerRange: Range<Int>,
        assignedTensors: [SafetensorsTensorSlice],
        totalAssignedBytes: UInt64,
        gateUpSplits: [FusedGateUpShardSplit]
    ) {
        self.rank = rank
        self.peerId = peerId
        self.layerRange = layerRange
        self.assignedTensors = assignedTensors
        self.totalAssignedBytes = totalAssignedBytes
        self.gateUpSplits = gateUpSplits
    }
}

public struct StreamingShardPlan: Sendable, Equatable, Codable {
    public let modelTotalBytes: UInt64
    public let streamBufferBytes: UInt64
    public let assignments: [RankShardAssignment]
    public let node0ProjectedPeakBytes: UInt64
    public let sshLaunchCommands: [String]

    public init(
        modelTotalBytes: UInt64,
        streamBufferBytes: UInt64,
        assignments: [RankShardAssignment],
        node0ProjectedPeakBytes: UInt64,
        sshLaunchCommands: [String]
    ) {
        self.modelTotalBytes = modelTotalBytes
        self.streamBufferBytes = streamBufferBytes
        self.assignments = assignments
        self.node0ProjectedPeakBytes = node0ProjectedPeakBytes
        self.sshLaunchCommands = sshLaunchCommands
    }
}

public struct StreamingDistributionMetrics: Sendable, Equatable, Codable {
    public let node0PeakResidentBytes: UInt64
    public let node0AssignedBytes: UInt64
    public let totalStreamedBytes: UInt64
    public let chunksTransferred: Int
    public let bytesByRank: [Int: UInt64]

    public init(
        node0PeakResidentBytes: UInt64,
        node0AssignedBytes: UInt64,
        totalStreamedBytes: UInt64,
        chunksTransferred: Int,
        bytesByRank: [Int: UInt64]
    ) {
        self.node0PeakResidentBytes = node0PeakResidentBytes
        self.node0AssignedBytes = node0AssignedBytes
        self.totalStreamedBytes = totalStreamedBytes
        self.chunksTransferred = chunksTransferred
        self.bytesByRank = bytesByRank
    }
}

public struct StreamChunkRequest: Sendable, Equatable {
    public let rank: Int
    public let tensor: SafetensorsTensorSlice
    public let chunkOffset: UInt64
    public let chunkLength: UInt64

    public init(rank: Int, tensor: SafetensorsTensorSlice, chunkOffset: UInt64, chunkLength: UInt64) {
        self.rank = rank
        self.tensor = tensor
        self.chunkOffset = chunkOffset
        self.chunkLength = chunkLength
    }
}

public enum ShardBeforeLoadPlanner {
    public static let maxHeaderBytes: UInt64 = 64 * 1_048_576

    public static func parseSafetensorsHeader(
        at fileURL: URL,
        under allowedRoot: URL
    ) throws(ShardPlanError) -> [SafetensorsTensorSlice] {
        let rootPath = allowedRoot.standardizedFileURL.resolvingSymlinksInPath().path
        let filePath = fileURL.standardizedFileURL.resolvingSymlinksInPath().path
        guard filePath == rootPath || filePath.hasPrefix(rootPath + "/") else {
            throw .unsafePath(fileURL.path)
        }
        let fd = open(filePath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw .unsafePath(fileURL.path) }
        defer { close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG, st.st_size >= 8 else {
            throw .invalidSafetensorsHeader("non-regular or truncated file")
        }
        let fileSize = UInt64(st.st_size)
        let lenBytes = try readExact(fd: fd, count: 8, offset: 0)
        let headerLen = loadLittleEndianUInt64(lenBytes)
        guard headerLen > 0, headerLen <= maxHeaderBytes, headerLen <= fileSize - 8 else {
            throw .invalidSafetensorsHeader("header length \(headerLen) out of bounds")
        }
        let headerData = try readExact(fd: fd, count: Int(headerLen), offset: 8)
        return try parseSafetensorsHeaderBytes(
            headerData,
            shardFile: fileURL.lastPathComponent,
            fileSize: fileSize
        )
    }

    public static func parseSafetensorsHeaderBytes(
        _ headerData: Data,
        shardFile: String,
        fileSize: UInt64
    ) throws(ShardPlanError) -> [SafetensorsTensorSlice] {
        let headerBytes = UInt64(headerData.count)
        guard let rawObject = try? JSONSerialization.jsonObject(with: headerData),
              let dict = rawObject as? [String: Any]
        else {
            throw .invalidSafetensorsHeader("header is not a JSON object")
        }
        var slices: [SafetensorsTensorSlice] = []
        slices.reserveCapacity(dict.count)
        for name in dict.keys.sorted() {
            if name == "__metadata__" { continue }
            guard let entry = dict[name] as? [String: Any],
                  let dtype = entry["dtype"] as? String,
                  let shapeNums = entry["shape"] as? [NSNumber],
                  let range = CheckedOffset64.parseDataOffsets(
                    from: entry, headerBytes: headerBytes, fileSize: fileSize
                  )
            else {
                throw .invalidSafetensorsHeader("malformed tensor entry '\(name)'")
            }
            let shape = shapeNums.map(\.intValue)
            guard shape.allSatisfy({ $0 >= 0 }) else {
                throw .invalidSafetensorsHeader("negative dimension in '\(name)'")
            }
            slices.append(
                SafetensorsTensorSlice(
                    name: name,
                    layerIndex: extractLayerIndex(from: name),
                    span: SafetensorsByteSpan(
                        shardFile: shardFile,
                        dataOffset: range.offset,
                        byteLength: range.length
                    ),
                    shape: shape,
                    dtype: dtype
                )
            )
        }
        return slices
    }
}

extension ShardBeforeLoadPlanner {
    public static func plan(
        tensors: [SafetensorsTensorSlice],
        totalLayers: Int,
        nodes: [ClusterRankNodeSpec],
        streamBufferBytes: UInt64 = 16 * 1_048_576
    ) throws(ShardPlanError) -> StreamingShardPlan {
        guard !nodes.isEmpty else { throw .emptyCluster }
        guard totalLayers > 0 else { throw .invalidLayerCount(totalLayers) }
        guard streamBufferBytes > 0 else { throw .invalidStreamBuffer(streamBufferBytes) }
        let ordered = nodes.sorted { $0.rank < $1.rank }
        let modelTotalBytes = tensors.reduce(UInt64(0)) { $0 &+ $1.byteLength }
        let clusterMemory = ordered.reduce(UInt64(0)) { $0 &+ $1.usableMemoryBytes }
        guard clusterMemory >= modelTotalBytes else {
            throw .insufficientMemory(required: modelTotalBytes, available: clusterMemory)
        }
        let ranges = allocateLayerRanges(totalLayers: totalLayers, nodes: ordered)
        var assignments: [RankShardAssignment] = []
        assignments.reserveCapacity(ordered.count)
        for (idx, node) in ordered.enumerated() {
            let layerRange = ranges[idx]
            let rankTensors = tensorsForRank(
                tensors: tensors,
                rankIndex: idx,
                totalRanks: ordered.count,
                layerRange: layerRange
            )
            let splits = try computeGateUpSplits(
                tensors: rankTensors,
                rankIndex: idx,
                worldSize: ordered.count
            )
            let bytes = rankTensors.reduce(UInt64(0)) { $0 &+ $1.byteLength }
            assignments.append(
                RankShardAssignment(
                    rank: node.rank,
                    peerId: node.peerId,
                    layerRange: layerRange,
                    assignedTensors: rankTensors,
                    totalAssignedBytes: bytes,
                    gateUpSplits: splits
                )
            )
        }
        let rank0Bytes = assignments.first?.totalAssignedBytes ?? 0
        let peakBytes = ordered.count > 1 ? (rank0Bytes &+ streamBufferBytes) : rank0Bytes
        let commands = buildSSHLaunchCommands(nodes: ordered)
        return StreamingShardPlan(
            modelTotalBytes: modelTotalBytes,
            streamBufferBytes: streamBufferBytes,
            assignments: assignments,
            node0ProjectedPeakBytes: peakBytes,
            sshLaunchCommands: commands
        )
    }

    public static func verifyMeshReachability(
        nodes: [ClusterRankNodeSpec],
        reachablePairs: Set<String>
    ) throws(ShardPlanError) {
        let ordered = nodes.sorted { $0.rank < $1.rank }
        for i in 0 ..< ordered.count {
            for j in (i + 1) ..< ordered.count {
                let a = ordered[i].peerId
                let b = ordered[j].peerId
                let forward = "\(a)->\(b)"
                let reverse = "\(b)->\(a)"
                guard reachablePairs.contains(forward) && reachablePairs.contains(reverse) else {
                    throw .meshUnreachable(from: a, to: b)
                }
            }
        }
    }

    public static func streamDistribute(
        plan: StreamingShardPlan,
        readSlice: (StreamChunkRequest) throws -> Data,
        deliverChunk: (StreamChunkRequest, Data) throws -> Void
    ) throws -> StreamingDistributionMetrics {
        let chunkCap = max(UInt64(1), plan.streamBufferBytes)
        var rank0Resident: UInt64 = 0
        var peakNode0: UInt64 = 0
        var totalStreamed: UInt64 = 0
        var chunkCount = 0
        var bytesByRank: [Int: UInt64] = [:]
        for assignment in plan.assignments {
            for tensor in assignment.assignedTensors {
                var remaining = tensor.byteLength
                var cursor: UInt64 = 0
                while remaining > 0 {
                    let take = min(remaining, chunkCap)
                    let req = StreamChunkRequest(
                        rank: assignment.rank,
                        tensor: tensor,
                        chunkOffset: cursor,
                        chunkLength: take
                    )
                    let chunk = try readSlice(req)
                    let liveBytes = UInt64(chunk.count)
                    if assignment.rank == 0 {
                        rank0Resident &+= liveBytes
                        peakNode0 = max(peakNode0, rank0Resident)
                    } else {
                        peakNode0 = max(peakNode0, rank0Resident &+ liveBytes)
                    }
                    try deliverChunk(req, chunk)
                    bytesByRank[assignment.rank, default: 0] &+= liveBytes
                    totalStreamed &+= liveBytes
                    chunkCount += 1
                    cursor &+= take
                    remaining &-= take
                }
            }
        }
        return StreamingDistributionMetrics(
            node0PeakResidentBytes: peakNode0,
            node0AssignedBytes: rank0Resident,
            totalStreamedBytes: totalStreamed,
            chunksTransferred: chunkCount,
            bytesByRank: bytesByRank
        )
    }

    public static func extractLayerIndex(from tensorName: String) -> Int? {
        let parts = tensorName.split(separator: ".")
        for idx in 0 ..< parts.count {
            if (parts[idx] == "layers" || parts[idx] == "h" || parts[idx] == "blocks"),
               idx + 1 < parts.count,
               let layer = Int(parts[idx + 1]),
               layer >= 0 {
                return layer
            }
        }
        return nil
    }
}

extension ShardBeforeLoadPlanner {
    private static func allocateLayerRanges(
        totalLayers: Int,
        nodes: [ClusterRankNodeSpec]
    ) -> [Range<Int>] {
        let scores = nodes.map(\.effectiveScore)
        let totalScore = max(1e-9, scores.reduce(0, +))
        var counts = [Int](repeating: 0, count: nodes.count)
        var assigned = 0
        for idx in 0 ..< nodes.count {
            let share = Int((Double(totalLayers) * scores[idx] / totalScore).rounded(.down))
            counts[idx] = max(idx < totalLayers ? 1 : 0, share)
            assigned += counts[idx]
        }
        rebalanceLayerCounts(&counts, totalLayers: totalLayers, assigned: assigned, scores: scores)
        var cursor = 0
        var ranges: [Range<Int>] = []
        ranges.reserveCapacity(nodes.count)
        for count in counts {
            let end = min(totalLayers, cursor + count)
            ranges.append(cursor ..< end)
            cursor = end
        }
        return ranges
    }

    private static func rebalanceLayerCounts(
        _ counts: inout [Int],
        totalLayers: Int,
        assigned: Int,
        scores: [Double]
    ) {
        var current = assigned
        let byScoreDesc = scores.indices.sorted { scores[$0] > scores[$1] }
        let byScoreAsc = scores.indices.sorted { scores[$0] < scores[$1] }
        var step = 0
        while current < totalLayers {
            counts[byScoreDesc[step % byScoreDesc.count]] += 1
            current += 1
            step += 1
        }
        step = 0
        while current > totalLayers {
            let candidate = byScoreAsc[step % byScoreAsc.count]
            if counts[candidate] > 0 {
                counts[candidate] -= 1
                current -= 1
            }
            step += 1
            if step > counts.count * totalLayers + counts.count { break }
        }
    }

    private static func tensorsForRank(
        tensors: [SafetensorsTensorSlice],
        rankIndex: Int,
        totalRanks: Int,
        layerRange: Range<Int>
    ) -> [SafetensorsTensorSlice] {
        tensors.filter { slice in
            if let layer = slice.layerIndex {
                return layerRange.contains(layer)
            }
            let isOutputHead = slice.name.contains("lm_head") || slice.name.hasSuffix("norm.weight")
            if isOutputHead {
                return rankIndex == totalRanks - 1
            }
            return rankIndex == 0
        }
    }

    private static func computeGateUpSplits(
        tensors: [SafetensorsTensorSlice],
        rankIndex: Int,
        worldSize: Int
    ) throws(ShardPlanError) -> [FusedGateUpShardSplit] {
        var splits: [FusedGateUpShardSplit] = []
        for tensor in tensors where tensor.name.contains("gate_up_proj") {
            let rows = tensor.shape.first ?? 0
            guard rows > 0, rows.isMultiple(of: 2) else {
                throw .oddFusedGateUpRows(tensor: tensor.name, rows: rows)
            }
            let half = rows / 2
            let start = (half * rankIndex) / max(1, worldSize)
            let end = (half * (rankIndex + 1)) / max(1, worldSize)
            let gateRange = start ..< end
            let upRange = (half + start) ..< (half + end)
            splits.append(
                FusedGateUpShardSplit(
                    tensorName: tensor.name,
                    totalIntermediateRows: half,
                    gateRowRange: gateRange,
                    upRowRange: upRange
                )
            )
        }
        return splits
    }

    private static func buildSSHLaunchCommands(nodes: [ClusterRankNodeSpec]) -> [String] {
        let worldSize = nodes.count
        return nodes.map { node in
            "ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes \(node.host) "
                + "'basalt cluster-worker --rank \(node.rank) --world-size \(worldSize) --peer-id \(node.peerId)'"
        }
    }

    private static func readExact(fd: Int32, count: Int, offset: off_t) throws(ShardPlanError) -> Data {
        var buffer = Data(count: count)
        var totalRead = 0
        while totalRead < count {
            let remaining = count - totalRead
            let n = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return pread(fd, base.advanced(by: totalRead), remaining, offset + off_t(totalRead))
            }
            guard n > 0 else {
                throw .invalidSafetensorsHeader("unexpected EOF at offset \(offset + off_t(totalRead))")
            }
            totalRead += n
        }
        return buffer
    }

    private static func loadLittleEndianUInt64(_ data: Data) -> UInt64 {
        let raw = data.bytes
        return UInt64(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: 0, as: UInt64.self))
    }
}
