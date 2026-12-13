import BasaltCore
import Foundation

public struct SubAgentToolCall: Sendable, Equatable, Codable {
    public let id: String
    public let name: String
    public let argumentsJSON: String

    public init(id: String, name: String, argumentsJSON: String) {
        self.id = id
        self.name = name
        self.argumentsJSON = argumentsJSON
    }
}

public struct ClusterToolRequest: Sendable, Equatable, Codable {
    public let requestId: String
    public let promptTokens: [Int32]
    public let requestedToolName: String?
    public let toolArgumentsJSON: String

    public init(
        requestId: String,
        promptTokens: [Int32],
        requestedToolName: String? = nil,
        toolArgumentsJSON: String = "{}"
    ) {
        self.requestId = requestId
        self.promptTokens = promptTokens
        self.requestedToolName = requestedToolName
        self.toolArgumentsJSON = toolArgumentsJSON
    }
}

public struct ClusterToolEnvelope: Sendable, Equatable, Codable {
    public let finishReason: String
    public let toolCalls: [SubAgentToolCall]

    public var obeysInvariant: Bool {
        finishReason != "tool_calls" || !toolCalls.isEmpty
    }

    public init(finishReason: String, toolCalls: [SubAgentToolCall]) {
        self.finishReason = finishReason
        self.toolCalls = toolCalls
    }
}

public struct ClusterInferenceOutcome: Sendable, Equatable, Codable {
    public let requestId: String
    public let epoch: UInt64
    public let transportUsed: ClusterLinkTransport
    public let ranksVisited: [Int]
    public let outputTokens: [Int32]
    public let envelope: ClusterToolEnvelope

    public var finishReason: String { envelope.finishReason }
    public var toolCalls: [SubAgentToolCall] { envelope.toolCalls }
    public var obeysToolEnvelopeInvariant: Bool { envelope.obeysInvariant }

    public init(
        requestId: String,
        epoch: UInt64,
        transportUsed: ClusterLinkTransport,
        ranksVisited: [Int],
        outputTokens: [Int32],
        envelope: ClusterToolEnvelope
    ) {
        self.requestId = requestId
        self.epoch = epoch
        self.transportUsed = transportUsed
        self.ranksVisited = ranksVisited
        self.outputTokens = outputTokens
        self.envelope = envelope
    }
}

public struct LocalhostClusterSnapshot: Sendable, Equatable {
    public let epoch: UInt64
    public let activeTransport: ClusterLinkTransport
    public let fellBackToTCP: Bool
    public let node0PeakLoadBytes: UInt64
    public let residentBytesByRank: [Int: UInt64]
    public let reconnectCount: Int
}

public actor LocalhostRankNode {
    public let spec: ClusterRankNodeSpec
    private var assignedLayers: Range<Int> = 0 ..< 0
    private var weightLedger: RankWeightLedger?
    private var isOnline = true
    private var forwardCount: UInt64 = 0

    public init(spec: ClusterRankNodeSpec) {
        self.spec = spec
    }

    public func loadAssignedShard(bytes: UInt64, layers: Range<Int>) {
        if let existing = weightLedger.take() {
            _ = existing.releaseRankWeights()
        }
        assignedLayers = layers
        weightLedger = RankWeightLedger(
            rank: spec.rank,
            residentBytes: bytes,
            assignedLayerCount: layers.count
        )
        isOnline = true
    }

    public func forwardActivation(seed: UInt64, epoch: UInt64) throws(ClusterError) -> UInt64 {
        guard isOnline else {
            throw .peerDisconnected(peerId: spec.peerId, reason: "rank_\(spec.rank)_transient_sleep_offline")
        }
        guard weightLedger != nil else {
            throw .invalidTopology("rank \(spec.rank) has no loaded shard")
        }
        forwardCount &+= 1
        var state = seed ^ (UInt64(spec.rank + 1) &* 0x9E37_79B9_7F4A_7C15)
        state ^= epoch &* 0xBF58_476D_1CE4_E5B9
        for layer in assignedLayers {
            state = state &* 6_364_136_223_846_793_005 &+ UInt64(layer + 1)
        }
        return state
    }

    public func markTransientOffline() {
        isOnline = false
    }

    public func restoreOnline() {
        isOnline = true
    }

    public func residentWeightBytes() -> UInt64 {
        weightLedger?.residentBytes ?? 0
    }

    public func completedForwardCount() -> UInt64 {
        forwardCount
    }

    public func teardownWeights() -> UInt64 {
        assignedLayers = 0 ..< 0
        isOnline = false
        guard let ledger = weightLedger.take() else { return 0 }
        return ledger.releaseRankWeights()
    }
}

public actor LocalhostMultiRankCluster {
    private let nodes: [LocalhostRankNode]
    private var reconnectCore: ClusterReconnectCore
    private let transportDecision: TransportFallbackDecision
    private var activeTransport: ClusterLinkTransport
    private var shardPlan: StreamingShardPlan?
    private var node0PeakLoadBytes: UInt64 = 0
    private var reconnectCount = 0
    private var isShutDown = false

    public init(
        specs: [ClusterRankNodeSpec],
        rdmaProbe: any RDMAInterconnectProbing = ReadOnlyRDMAInterconnectProbe(),
        preferRDMA: Bool = true,
        allowLoopback: Bool = false
    ) {
        let ordered = specs.sorted { $0.rank < $1.rank }
        self.nodes = ordered.map { LocalhostRankNode(spec: $0) }
        let decision = ClusterTransportSelector.select(
            probe: rdmaProbe,
            preferRDMA: preferRDMA,
            allowLoopback: allowLoopback
        )
        self.transportDecision = decision
        self.activeTransport = decision.selectedTransport
        self.reconnectCore = ClusterReconnectCore(initialTransport: decision.selectedTransport, epoch: 1)
    }

    public func bootstrapShardBeforeLoad(
        tensors: [SafetensorsTensorSlice],
        totalLayers: Int,
        streamBufferBytes: UInt64 = 16 * 1_048_576
    ) async throws -> StreamingDistributionMetrics {
        let specs = nodes.map(\.spec)
        let plan = try ShardBeforeLoadPlanner.plan(
            tensors: tensors,
            totalLayers: totalLayers,
            nodes: specs,
            streamBufferBytes: streamBufferBytes
        )
        let metrics = try ShardBeforeLoadPlanner.streamDistribute(
            plan: plan,
            readSlice: { req in Data(count: Int(req.chunkLength)) },
            deliverChunk: { _, _ in }
        )
        let expectedEpoch = reconnectCore.epoch
        for assignment in plan.assignments {
            if let node = nodes.first(where: { $0.spec.rank == assignment.rank }) {
                await node.loadAssignedShard(bytes: assignment.totalAssignedBytes, layers: assignment.layerRange)
            }
        }
        guard !isShutDown, reconnectCore.epoch == expectedEpoch else {
            throw ClusterError.staleEpoch(expected: reconnectCore.epoch, actual: expectedEpoch)
        }
        shardPlan = plan
        node0PeakLoadBytes = metrics.node0PeakResidentBytes
        return metrics
    }

    public func simulatePostSleepDisconnect(rank: Int, errnoCode: Int32? = ECONNRESET, message: String = "Connection reset by peer") async -> ClusterReconnectCore.Action {
        if let node = nodes.first(where: { $0.spec.rank == rank }) {
            await node.markTransientOffline()
        }
        let kind = ClusterTransportSelector.classifyError(errnoCode: errnoCode, message: message)
        let currentEpoch = reconnectCore.epoch
        let action = reconnectCore.reduce(.linkError(kind: kind, epoch: currentEpoch))
        switch action {
        case .reconnect(let transport, _, let epoch):
            if let node = nodes.first(where: { $0.spec.rank == rank }) {
                await node.restoreOnline()
            }
            guard !isShutDown, reconnectCore.epoch == epoch else { return .none }
            _ = reconnectCore.reduce(.reconnectSucceeded(transport: transport, epoch: epoch))
            activeTransport = transport
            reconnectCount += 1
        case .fallbackToTCPAndReconnect(_, let epoch):
            if let node = nodes.first(where: { $0.spec.rank == rank }) {
                await node.restoreOnline()
            }
            guard !isShutDown, reconnectCore.epoch == epoch else { return .none }
            _ = reconnectCore.reduce(.reconnectSucceeded(transport: .tcpFallback, epoch: epoch))
            activeTransport = .tcpFallback
            reconnectCount += 1
        case .evictPeer, .none, .markConnected:
            break
        }
        return action
    }

    public func runPipelineRequest(_ request: ClusterToolRequest) async throws(ClusterError) -> ClusterInferenceOutcome {
        guard !isShutDown else {
            throw .quorumLost(remainingPeers: 0)
        }
        let stepEpoch = reconnectCore.epoch
        let transport = activeTransport
        var hash: UInt64 = 0xCBF2_9CE4_8422_2325
        for token in request.promptTokens {
            hash ^= UInt64(bitPattern: Int64(token))
            hash = hash &* 0x100_0000_01B3
        }
        var visited: [Int] = []
        visited.reserveCapacity(nodes.count)
        for node in nodes {
            hash = try await node.forwardActivation(seed: hash, epoch: stepEpoch)
            visited.append(node.spec.rank)
        }
        let outTok0 = Int32((hash & 0x7FFF) + 1)
        let outTok1 = Int32(((hash >> 16) & 0x7FFF) + 1)
        let envelope = buildToolEnvelope(request: request, digest: hash)
        return ClusterInferenceOutcome(
            requestId: request.requestId,
            epoch: stepEpoch,
            transportUsed: transport,
            ranksVisited: visited,
            outputTokens: [outTok0, outTok1],
            envelope: envelope
        )
    }

    public func runParallelToolBurst(_ requests: [ClusterToolRequest]) async throws(ClusterError) -> [ClusterInferenceOutcome] {
        do {
            return try await withThrowingTaskGroup(of: ClusterInferenceOutcome.self) { group in
                for request in requests {
                    group.addTask {
                        try await self.runPipelineRequest(request)
                    }
                }
                var results: [ClusterInferenceOutcome] = []
                results.reserveCapacity(requests.count)
                for try await outcome in group {
                    results.append(outcome)
                }
                return results.sorted { $0.requestId < $1.requestId }
            }
        } catch let err as ClusterError {
            throw err
        } catch {
            throw .malformedFrame(error.localizedDescription)
        }
    }

    public func snapshot() async -> LocalhostClusterSnapshot {
        var bytes: [Int: UInt64] = [:]
        for node in nodes {
            bytes[node.spec.rank] = await node.residentWeightBytes()
        }
        return LocalhostClusterSnapshot(
            epoch: reconnectCore.epoch,
            activeTransport: activeTransport,
            fellBackToTCP: transportDecision.fellBackToTCP || activeTransport == .tcpFallback,
            node0PeakLoadBytes: node0PeakLoadBytes,
            residentBytesByRank: bytes,
            reconnectCount: reconnectCount
        )
    }

    public func shutdownAndReleaseAllWeights() async -> UInt64 {
        isShutDown = true
        let rankNodes = nodes
        return await withTaskCancellationShield {
            var totalFreed: UInt64 = 0
            for node in rankNodes {
                totalFreed &+= await node.teardownWeights()
            }
            return totalFreed
        }
    }

    private func buildToolEnvelope(
        request: ClusterToolRequest,
        digest: UInt64
    ) -> ClusterToolEnvelope {
        guard let toolName = request.requestedToolName, !toolName.isEmpty else {
            return ClusterToolEnvelope(finishReason: "stop", toolCalls: [])
        }
        let call = SubAgentToolCall(
            id: "call_\(request.requestId)_\(digest & 0xFFFF)",
            name: toolName,
            argumentsJSON: request.toolArgumentsJSON
        )
        return ClusterToolEnvelope(finishReason: "tool_calls", toolCalls: [call])
    }
}
