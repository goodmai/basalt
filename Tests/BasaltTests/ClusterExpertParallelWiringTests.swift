import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum ExpertParallelTestSupport {
    static let clusterSecret = "basalt-issue-816-expert-parallel-cluster-psk-2026"

    static func makeDeterministicTokens(count: Int, hiddenDim: Int) -> [[Float]] {
        var tokens: [[Float]] = []
        tokens.reserveCapacity(count)
        for t in 0 ..< count {
            var row = [Float](repeating: 0, count: hiddenDim)
            for d in 0 ..< hiddenDim {
                row[d] = Float(((t * 17 + d * 13) % 23) - 11) * 0.05
            }
            tokens.append(row)
        }
        return tokens
    }

    static func saveBaseMoEWeights() throws -> (model: any LanguageModel, url: URL) {
        let base = try TinyModel.make(.qwen3Moe)
        eval(base as Module)
        let syncURL = FileManager.default.temporaryDirectory
            .appending(path: "ep-moe-sync-\(UUID().uuidString).safetensors")
        let baseWeights = Dictionary(uniqueKeysWithValues: (base as Module).parameters().flattened())
        try MLX.save(arrays: baseWeights, url: syncURL)
        return (base, syncURL)
    }

    static func makeClusterCoordinator(
        peerIDs: [String],
        weightsPath: String
    ) async throws -> ClusterCoordinatorActor {
        let gate = LoopbackComputeGate()
        var nodes: [LoopbackPeerNodeActor] = []
        for peerID in peerIDs {
            try await gate.registerRank(peerId: peerID) {
                let fresh = try TinyModel.make(.qwen3Moe)
                let weights = try MLX.loadArrays(url: URL(fileURLWithPath: weightsPath))
                (fresh as Module).update(parameters: ModuleParameters.unflattened(weights))
                eval(fresh as Module)
                return fresh
            }
            nodes.append(try LoopbackPeerNodeActor(
                identity: .generate(peerId: peerID), secret: clusterSecret, computeGate: gate
            ))
        }
        let caps = peerIDs.map {
            PeerCapability(peerId: $0, chipName: "Apple Silicon", unifiedMemoryBytes: 24 * 1_073_741_824, measuredTFLOPS: 20.0)
        }
        let topology = try ClusterTopology(runId: "ep-rpc-\(peerIDs.count)", coordinatorId: "coord", peers: caps)
        let coordinator = try ClusterCoordinatorActor(
            topology: topology,
            identity: .generate(peerId: "coord"),
            secret: clusterSecret,
            transport: LoopbackClusterTransport(nodes: nodes)
        )
        try await coordinator.connectAllPeers()
        return coordinator
    }

    static func makeAuthenticatedWorker(
        weightsPath: String
    ) async throws -> (worker: ClusterWorkerNodeActor, sessionKey: Data) {
        let workerIdentity = try ClusterFrameAuth.NodeIdentity.generate(peerId: "w0")
        let coordIdentity = try ClusterFrameAuth.NodeIdentity.generate(peerId: "coord")
        let worker = try await ClusterWorkerNodeActor(
            identity: workerIdentity,
            secret: clusterSecret,
            expectedRunId: "ep-worker-test",
            buildModel: {
                let m = try TinyModel.make(.qwen3Moe)
                let weights = try MLX.loadArrays(url: URL(fileURLWithPath: weightsPath))
                (m as Module).update(parameters: ModuleParameters.unflattened(weights))
                eval(m as Module)
                return m
            }
        )
        let challenge = try ClusterFrameAuth.makeChallenge(
            runId: "ep-worker-test", challenger: coordIdentity, secret: clusterSecret
        )
        let accept = try await worker.handleHandshake(challenge)
        let sessionKey = try ClusterFrameAuth.finalizeHandshake(
            challenge: challenge, accept: accept, secret: clusterSecret
        )
        return (worker, sessionKey)
    }

    static func resolveLayer0SwitchGLU(in model: any LanguageModel) throws -> SwitchGLU {
        let match = model.namedModules().first { $0.0 == "model.layers.0.mlp.switch_mlp" }?.1 as? SwitchGLU
        return try #require(match)
    }

    static func sendSealedWorkerRequest(
        _ request: ClusterWorkRequest,
        to worker: ClusterWorkerNodeActor,
        sessionKey: Data,
        sequence: UInt64
    ) async throws -> ClusterWorkResponse {
        let payload = try JSONEncoder().encode(request)
        let sealed = try ClusterFrameAuth.sealFrame(
            kind: .tensor, epoch: 1, sequence: sequence, payload: payload, sessionKey: sessionKey
        )
        let reply = try await worker.handleFrame(sealed)
        var replay = ClusterFrameAuth.ReplayWindow()
        let opened = try ClusterFrameAuth.openFrame(reply.bytes, sessionKey: sessionKey, replayWindow: &replay)
        return try JSONDecoder().decode(ClusterWorkResponse.self, from: opened.payload)
    }

    static func invalidWorkerDispatchRequests(token: [Float], flatTwo: [Float]) -> [ClusterWorkRequest] {
        [
            .expertParallelDispatch(
                layerIndex: 0, expertIDs: [1], tokenIndices: [0],
                hiddenStates: SerializedTensor.fromFloats(token, shape: [64])
            ),
            .expertParallelDispatch(
                layerIndex: 0, expertIDs: [1], tokenIndices: [0],
                hiddenStates: SerializedTensor.fromFloats(flatTwo, shape: [2, 64])
            ),
            .expertParallelDispatch(
                layerIndex: 0, expertIDs: [1], tokenIndices: [0],
                hiddenStates: SerializedTensor.fromFloats(Array(token.prefix(32)), shape: [1, 32])
            ),
            .expertParallelDispatch(
                layerIndex: 0, expertIDs: [99], tokenIndices: [0],
                hiddenStates: SerializedTensor.fromFloats(token, shape: [1, 64])
            ),
            .expertParallelDispatch(
                layerIndex: 99, expertIDs: [0], tokenIndices: [0],
                hiddenStates: SerializedTensor.fromFloats(token, shape: [1, 64])
            ),
        ]
    }
}

@Suite("Cluster Expert Parallelism Wiring & GShard Dispatch (#816)", .serialized)
struct ClusterExpertParallelWiringTests {
    @Test("ExpertParallelTopology rejects zero experts, empty or duplicate peers, and invalid capacity factors")
    func topologyValidationRejectsInvalidConfigs() throws {
        let badCases: [ExpertParallelTopology] = [
            ExpertParallelTopology(numExperts: 0, peerIDs: ["w0"], capacityFactor: 1.5),
            ExpertParallelTopology(numExperts: -2, peerIDs: ["w0"], capacityFactor: 1.5),
            ExpertParallelTopology(numExperts: 8, peerIDs: [], capacityFactor: 1.5),
            ExpertParallelTopology(numExperts: 8, peerIDs: ["w0", "w0"], capacityFactor: 1.5),
            ExpertParallelTopology(numExperts: 8, peerIDs: ["w0", "   "], capacityFactor: 1.5),
            ExpertParallelTopology(numExperts: 8, peerIDs: ["w0", "w1"], capacityFactor: 0.99),
            ExpertParallelTopology(numExperts: 8, peerIDs: ["w0", "w1"], capacityFactor: .nan),
            ExpertParallelTopology(numExperts: 8, peerIDs: ["w0", "w1"], capacityFactor: .infinity),
        ]
        for candidate in badCases {
            #expect(throws: BasaltError.self) {
                try candidate.validated()
            }
        }
        let valid = ExpertParallelTopology(numExperts: 8, peerIDs: ["w0", "w1"], capacityFactor: 1.0)
        #expect(try valid.validated() == valid)
    }

    @Test("ExpertShardAssignment shards contiguously and syncOwnershipRegistry mirrors shards across all layers")
    func shardAssignmentAndOwnershipRegistrySync() throws {
        let peers = ["w0", "w1", "w2", "w3"]
        let topology = ExpertParallelTopology(numExperts: 8, peerIDs: peers, capacityFactor: 2.0)
        let assignment = try ExpertShardAssignment(topology: topology)
        let stock = ExpertParallelMoEDispatcher(numExperts: 8, worldSize: peers.count)
        for expert in 0 ..< 8 {
            #expect(assignment.ownerIndex(forExpert: expert) == stock.ownerRank(forExpert: expert))
            #expect(assignment.ownerPeerID(forExpert: expert) == peers[stock.ownerRank(forExpert: expert)])
        }
        #expect(assignment.experts(forPeerID: "w0") == [0, 1])
        #expect(assignment.experts(forPeerID: "w1") == [2, 3])
        #expect(assignment.experts(forPeerID: "w2") == [4, 5])
        #expect(assignment.experts(forPeerID: "w3") == [6, 7])

        let remoteRegistry = PeerExpertOwnershipRegistry()
        try ClusterExpertParallelExecutor.syncOwnershipRegistry(
            remoteRegistry, topology: topology, layers: 0 ..< 4, localPeerID: "w0"
        )
        for layer in 0 ..< 4 {
            for expert in 0 ..< 8 {
                let expectedRemote = assignment.ownerPeerID(forExpert: expert) != "w0"
                #expect(remoteRegistry.holds(layer: layer, expert: expert) == expectedRemote)
            }
        }
        #expect(!remoteRegistry.holds(layer: 4, expert: 3))

        let clusterRegistry = PeerExpertOwnershipRegistry()
        try ClusterExpertParallelExecutor.syncOwnershipRegistry(clusterRegistry, topology: topology, layers: 0 ..< 3)
        for layer in 0 ..< 3 {
            for expert in 0 ..< 8 {
                #expect(clusterRegistry.holds(layer: layer, expert: expert))
            }
        }
    }

    @Test("ExpertParallelDispatchPlan applies GShard capacity cap, drops overflow cleanly, and reports exact load imbalance")
    func gshardCapacityCapAndLoadImbalance() throws {
        let topology = ExpertParallelTopology(numExperts: 8, peerIDs: ["w0", "w1"], capacityFactor: 1.0)
        let weights: [[Float]] = Array(repeating: [0.6, 0.4], count: 4)
        let skewedPlan = try ExpertParallelDispatchPlan.build(
            topology: topology, topKIndices: [[0, 1], [0, 1], [0, 1], [0, 1]], topKWeights: weights
        )
        #expect(skewedPlan.expertCapacity == 1)
        #expect(skewedPlan.droppedOverflowCount == 6)
        #expect(skewedPlan.perPeerLoad["w0"] == 2)
        #expect(skewedPlan.perPeerLoad["w1"] == 0)
        #expect(abs(skewedPlan.loadImbalanceRatio - 2.0) < 1e-9)

        let balancedPlan = try ExpertParallelDispatchPlan.build(
            topology: topology, topKIndices: [[0, 4], [1, 5], [2, 6], [3, 7]], topKWeights: weights
        )
        #expect(balancedPlan.droppedOverflowCount == 0)
        #expect(balancedPlan.perPeerLoad["w0"] == 4)
        #expect(balancedPlan.perPeerLoad["w1"] == 4)
        #expect(abs(balancedPlan.loadImbalanceRatio - 1.0) < 1e-9)

        let badToken = ExpertParallelPeerContribution(
            peerID: "w0",
            entries: [ExpertParallelRouteEntry(tokenIndex: 9, slotIndex: 0, expert: 0, weight: 1.0)],
            outputs: [[1.0, 2.0]]
        )
        #expect(throws: BasaltError.self) {
            _ = try ExpertParallelDispatchPlan.combineRemoteOutputs(tokenCount: 2, hiddenDim: 2, contributions: [badToken])
        }
        let badDim = ExpertParallelPeerContribution(
            peerID: "w0",
            entries: [ExpertParallelRouteEntry(tokenIndex: 0, slotIndex: 0, expert: 0, weight: 1.0)],
            outputs: [[1.0]]
        )
        #expect(throws: BasaltError.self) {
            _ = try ExpertParallelDispatchPlan.combineRemoteOutputs(tokenCount: 2, hiddenDim: 2, contributions: [badDim])
        }
    }
}

extension ClusterExpertParallelWiringTests {
    @Test("In-process ClusterExpertParallelExecutor matches ExpertParallelMoEDispatcher bit-for-bit for 2 and 4 peers")
    func inProcessAllToAllParityTwoAndFourPeers() async throws {
        let tokens = ExpertParallelTestSupport.makeDeterministicTokens(count: 6, hiddenDim: 8)
        let topKIndices = [[0, 5], [1, 6], [2, 7], [3, 4], [0, 3], [4, 7]]
        let topKWeights: [[Float]] = [
            [0.7, 0.3], [0.6, 0.4], [0.55, 0.45], [0.8, 0.2], [0.65, 0.35], [0.5, 0.5],
        ]
        let expertTransform: @Sendable (Int, [Float]) -> [Float] = { expert, vec in
            let scale = Float(expert + 1) * 0.125
            let bias = Float(expert) * 0.01
            return vec.enumerated().map { idx, value in value * scale + bias * Float(idx + 1) }
        }

        for peerIDs in [["w0", "w1"], ["w0", "w1", "w2", "w3"]] {
            let topology = ExpertParallelTopology(numExperts: 8, peerIDs: peerIDs, capacityFactor: 4.0)
            let executor = try ClusterExpertParallelExecutor(
                topology: topology, syncLayers: 0 ..< 4, localPeerID: peerIDs[0]
            )
            var handlers: [String: @Sendable (ExpertParallelWirePacket) async throws -> ExpertParallelWireResult] = [:]
            for peerID in peerIDs {
                handlers[peerID] = ClusterExpertParallelExecutor.makeLocalPeerHandler(
                    peerId: peerID, expertForward: expertTransform
                )
            }
            let report = try await executor.executeInProcess(
                layerIndex: 0, tokens: tokens, topKIndices: topKIndices, topKWeights: topKWeights, peerHandlers: handlers
            )
            let ref = ExpertParallelMoEDispatcher(numExperts: 8, worldSize: peerIDs.count).executeAllToAll(
                tokens: tokens, topKIndices: topKIndices, topKWeights: topKWeights, expertLinear: expertTransform
            )
            #expect(report.plan.droppedOverflowCount == 0)
            #expect(report.outputs.count == ref.count)
            for t in ref.indices {
                for d in ref[t].indices {
                    #expect(abs(report.outputs[t][d] - ref[t][d]) == 0)
                }
            }
        }
    }

    @Test("ClusterCoordinatorActor RPC expert-parallel dispatch matches local SwitchGLU within 1e-5 for 2 and 4 peers")
    func clusterRPCEndToEndParityTwoAndFourPeers() async throws {
        let tokens = ExpertParallelTestSupport.makeDeterministicTokens(count: 4, hiddenDim: 64)
        let topKIndices = [[0, 5], [1, 6], [2, 7], [3, 4]]
        let topKWeights: [[Float]] = [[0.7, 0.3], [0.6, 0.4], [0.55, 0.45], [0.8, 0.2]]
        let (baseModel, syncURL) = try ExpertParallelTestSupport.saveBaseMoEWeights()
        defer { try? FileManager.default.removeItem(at: syncURL) }
        let refSwitchGLU = try ExpertParallelTestSupport.resolveLayer0SwitchGLU(in: baseModel)

        for peerIDs in [["w0", "w1"], ["w0", "w1", "w2", "w3"]] {
            let refOut = ExpertParallelMoEDispatcher(numExperts: 8, worldSize: peerIDs.count).executeAllToAll(
                tokens: tokens, topKIndices: topKIndices, topKWeights: topKWeights
            ) { expert, vec in
                let y = refSwitchGLU(MLXArray(vec, [1, vec.count]), MLXArray([Int32(expert)], [1, 1]))
                    .reshaped([vec.count]).asType(.float32)
                eval(y)
                return y.asArray(Float.self)
            }
            let coordinator = try await ExpertParallelTestSupport.makeClusterCoordinator(
                peerIDs: peerIDs, weightsPath: syncURL.path
            )
            defer { await coordinator.shutdown() }
            let executor = try ClusterExpertParallelExecutor(
                topology: ExpertParallelTopology(numExperts: 8, peerIDs: peerIDs, capacityFactor: 4.0),
                syncLayers: 0 ..< 4,
                localPeerID: peerIDs[0]
            )
            let report = try await executor.executeClusterLayer(
                coordinator: coordinator, layerIndex: 0, tokens: tokens, topKIndices: topKIndices, topKWeights: topKWeights
            )
            #expect(report.completedEpoch == 0)
            #expect(report.plan.droppedOverflowCount == 0)
            #expect(report.peerResults.count == peerIDs.count)
            var maxDiff: Float = 0
            for t in refOut.indices {
                for d in refOut[t].indices {
                    maxDiff = max(maxDiff, abs(report.outputs[t][d] - refOut[t][d]))
                }
            }
            #expect(maxDiff < 1e-5)
        }
    }
}

extension ClusterExpertParallelWiringTests {
    @Test("ClusterWorkRequest, ClusterWorkResponse, and wire packets round-trip through Codable")
    func expertParallelWireCodableRoundTrip() throws {
        let tensor = SerializedTensor.fromFloats([1.5, -2.25, 0.5, 4.0], shape: [2, 2])
        let request = ClusterWorkRequest.expertParallelDispatch(
            layerIndex: 2, expertIDs: [1, 5], tokenIndices: [0, 3], hiddenStates: tensor
        )
        #expect(try JSONDecoder().decode(ClusterWorkRequest.self, from: JSONEncoder().encode(request)) == request)

        let response = ClusterWorkResponse.expertParallelDispatch(outputs: tensor, peerId: "w1")
        #expect(try JSONDecoder().decode(ClusterWorkResponse.self, from: JSONEncoder().encode(response)) == response)

        let packet = ExpertParallelWirePacket(
            layerIndex: 1,
            assignments: [
                ExpertParallelRouteEntry(tokenIndex: 0, slotIndex: 0, expert: 2, weight: 0.7),
                ExpertParallelRouteEntry(tokenIndex: 1, slotIndex: 1, expert: 3, weight: 0.3),
            ],
            hiddenStates: tensor
        )
        #expect(try JSONDecoder().decode(ExpertParallelWirePacket.self, from: JSONEncoder().encode(packet)) == packet)

        let wireResult = ExpertParallelWireResult(outputs: tensor, peerId: "w1", executedExperts: [2, 3])
        #expect(try JSONDecoder().decode(ExpertParallelWireResult.self, from: JSONEncoder().encode(wireResult)) == wireResult)
    }

    @Test("ClusterWorkerNodeActor executes expertParallelDispatch and rejects invalid shapes or bounds")
    func workerComputeHandlerExecutionAndShapeRejection() async throws {
        let (baseModel, syncURL) = try ExpertParallelTestSupport.saveBaseMoEWeights()
        defer { try? FileManager.default.removeItem(at: syncURL) }
        let refSwitchGLU = try ExpertParallelTestSupport.resolveLayer0SwitchGLU(in: baseModel)
        let (worker, sessionKey) = try await ExpertParallelTestSupport.makeAuthenticatedWorker(weightsPath: syncURL.path)

        let tokens = ExpertParallelTestSupport.makeDeterministicTokens(count: 2, hiddenDim: 64)
        let flat = tokens.flatMap { $0 }
        let validRequest = ClusterWorkRequest.expertParallelDispatch(
            layerIndex: 0,
            expertIDs: [1, 4],
            tokenIndices: [0, 1],
            hiddenStates: SerializedTensor.fromFloats(flat, shape: [2, 64])
        )
        let response = try await ExpertParallelTestSupport.sendSealedWorkerRequest(
            validRequest, to: worker, sessionKey: sessionKey, sequence: 1
        )
        guard case .expertParallelDispatch(let outTensor, let peerId) = response else {
            Issue.record("expected expertParallelDispatch response")
            return
        }
        #expect(peerId == "w0")
        #expect(outTensor.shape == [2, 64])
        let gotFloats = try outTensor.decodeFloats()
        let refArr = refSwitchGLU(MLXArray(flat, [2, 64]), MLXArray([Int32(1), Int32(4)], [2, 1]))
            .reshaped([2, 64]).asType(.float32)
        eval(refArr)
        let maxDiff = zip(gotFloats, refArr.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1.0
        #expect(maxDiff < 1e-5)

        var seq: UInt64 = 2
        for bad in ExpertParallelTestSupport.invalidWorkerDispatchRequests(token: tokens[0], flatTwo: flat) {
            await #expect(throws: ClusterError.self) {
                _ = try await ExpertParallelTestSupport.sendSealedWorkerRequest(
                    bad, to: worker, sessionKey: sessionKey, sequence: seq
                )
            }
            seq += 1
        }
    }
}

extension ClusterExpertParallelWiringTests {
    @Test("expertCapacity safely bounds extreme/non-finite capacityFactor and worker rejects expertID > Int32.max")
    func expertCapacityOverflowAndExpertIDInt32Bounds() async throws {
        #expect(ExpertParallelDispatchPlan.expertCapacity(numExperts: 4, tokenCount: 8, topK: 2, capacityFactor: .nan) == 0)
        #expect(ExpertParallelDispatchPlan.expertCapacity(numExperts: 4, tokenCount: 8, topK: 2, capacityFactor: .infinity) == 0)
        #expect(ExpertParallelDispatchPlan.expertCapacity(numExperts: 4, tokenCount: 8, topK: 2, capacityFactor: 1e20) == 16)

        let model = try TinyModel.make(.qwen3Moe)
        eval(model)
        let tensor = SerializedTensor.fromFloats([Float](repeating: 0.1, count: 16), shape: [1, 16])
        let badInput = ExpertParallelDispatchInput(
            layerIndex: 0,
            expertIDs: [Int(Int32.max) + 1],
            tokenIndices: [0],
            hiddenStates: tensor
        )
        let context = ClusterWorkerExecutionContext(peerId: "peer-0", params: [:], shapes: [:], fallbackBatches: [])
        #expect(throws: ClusterError.self) {
            _ = try ClusterWorkerExpertParallelMath.runDispatch(model: model, input: badInput, context: context)
        }
    }

    @Test("ExpertParallel guards Int.max owner/capacity overflow, non-finite peer outputs, and peer/expert identity mismatches")
    func extremeOwnerCapacityNonFiniteAndIdentityGuards() async throws {
        let hugeTop = try ExpertParallelTopology(numExperts: Int.max, peerIDs: ["p0", "p1"], capacityFactor: 1.0).validated()
        let assign = try ExpertShardAssignment(topology: hugeTop)
        #expect((0 ..< 2).contains(assign.ownerIndex(forExpert: Int.max - 1)))
        #expect(ExpertParallelDispatchPlan.expertCapacity(numExperts: 1, tokenCount: Int.max, topK: 1, capacityFactor: 1.0) > 0)

        let nanContribution = ExpertParallelPeerContribution(
            peerID: "p0",
            entries: [ExpertParallelRouteEntry(tokenIndex: 0, slotIndex: 0, expert: 0, weight: 1.0)],
            outputs: [[Float.nan, 1.0]]
        )
        #expect(throws: BasaltError.self) {
            _ = try ExpertParallelDispatchPlan.combineRemoteOutputs(
                tokenCount: 1, hiddenDim: 2, contributions: [nanContribution]
            )
        }

        let smallTop = ExpertParallelTopology(numExperts: 4, peerIDs: ["p0", "p1"], capacityFactor: 2.0)
        let executor = try ClusterExpertParallelExecutor(topology: smallTop)
        let badPeerHandler: @Sendable (ExpertParallelWirePacket) async throws -> ExpertParallelWireResult = { packet in
            let rows = packet.assignments.count
            return ExpertParallelWireResult(
                outputs: SerializedTensor.fromFloats([Float](repeating: 1.0, count: rows * 2), shape: [rows, 2]),
                peerId: "wrong-peer",
                executedExperts: packet.assignments.map(\.expert)
            )
        }
        await #expect(throws: BasaltError.self) {
            _ = try await executor.executeInProcess(
                layerIndex: 0,
                tokens: [[1.0, 2.0]],
                topKIndices: [[0]],
                topKWeights: [[1.0]],
                peerHandlers: ["p0": badPeerHandler, "p1": badPeerHandler]
            )
        }
    }
}
