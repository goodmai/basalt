import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct ExpertParallelWirePacket: Sendable, Equatable, Codable {
    package let layerIndex: Int
    package let assignments: [ExpertParallelRouteEntry]
    package let hiddenStates: SerializedTensor

    package init(
        layerIndex: Int,
        assignments: [ExpertParallelRouteEntry],
        hiddenStates: SerializedTensor
    ) {
        self.layerIndex = layerIndex
        self.assignments = assignments
        self.hiddenStates = hiddenStates
    }

    package func toWorkRequest() -> ClusterWorkRequest {
        .expertParallelDispatch(
            layerIndex: layerIndex,
            expertIDs: assignments.map(\.expert),
            tokenIndices: assignments.map(\.tokenIndex),
            hiddenStates: hiddenStates
        )
    }
}

package struct ExpertParallelWireResult: Sendable, Equatable, Codable {
    package let outputs: SerializedTensor
    package let peerId: String
    package let executedExperts: [Int]?

    package init(outputs: SerializedTensor, peerId: String, executedExperts: [Int]? = nil) {
        self.outputs = outputs
        self.peerId = peerId
        self.executedExperts = executedExperts
    }
}

package struct ExpertParallelExecutionReport: Sendable, Equatable {
    package let outputs: [[Float]]
    package let plan: ExpertParallelDispatchPlan
    package let completedEpoch: UInt64?
    package let peerResults: [String: ExpertParallelWireResult]

    package init(
        outputs: [[Float]],
        plan: ExpertParallelDispatchPlan,
        completedEpoch: UInt64?,
        peerResults: [String: ExpertParallelWireResult]
    ) {
        self.outputs = outputs
        self.plan = plan
        self.completedEpoch = completedEpoch
        self.peerResults = peerResults
    }
}

package struct ExpertParallelDispatchInput: Sendable {
    package let layerIndex: Int
    package let expertIDs: [Int]
    package let tokenIndices: [Int]
    package let hiddenStates: SerializedTensor

    package init(
        layerIndex: Int,
        expertIDs: [Int],
        tokenIndices: [Int],
        hiddenStates: SerializedTensor
    ) {
        self.layerIndex = layerIndex
        self.expertIDs = expertIDs
        self.tokenIndices = tokenIndices
        self.hiddenStates = hiddenStates
    }
}

package enum ClusterWorkerExpertParallelMath {
    package static func runDispatch(
        model: any LanguageModel,
        input: ExpertParallelDispatchInput,
        context: ClusterWorkerExecutionContext
    ) throws(ClusterError) -> (ClusterWorkResponse, [String: [Float]]) {
        let validated = try validateInputs(input)
        if validated.rowCount == 0 {
            let empty = SerializedTensor(shape: [0, validated.hiddenDim], floatBytes: Data())
            return (.expertParallelDispatch(outputs: empty, peerId: context.peerId), context.params)
        }
        guard let switchGLU = resolveSwitchGLU(layerIndex: input.layerIndex, in: model) else {
            throw .malformedFrame("expertParallelDispatch layer \(input.layerIndex) has no SwitchGLU module on '\(context.peerId)'")
        }
        try validateExpertRange(
            switchGLU: switchGLU,
            expertIDs: input.expertIDs,
            hiddenDim: validated.hiddenDim,
            layerIndex: input.layerIndex
        )
        let x = MLXArray(validated.floats, [validated.rowCount, validated.hiddenDim])
        let indices = MLXArray(input.expertIDs.map(Int32.init), [validated.rowCount, 1])
        let output = switchGLU(x, indices).reshaped([validated.rowCount, validated.hiddenDim]).asType(.float32)
        eval(output)
        let encoded = SerializedTensor.encode(output)
        return (.expertParallelDispatch(outputs: encoded, peerId: context.peerId), context.params)
    }

    private static func validateInputs(
        _ input: ExpertParallelDispatchInput
    ) throws(ClusterError) -> (rowCount: Int, hiddenDim: Int, floats: [Float]) {
        guard input.layerIndex >= 0 else {
            throw .malformedFrame("expertParallelDispatch negative layerIndex \(input.layerIndex)")
        }
        guard input.expertIDs.count == input.tokenIndices.count else {
            throw .malformedFrame(
                "expertParallelDispatch expertIDs count \(input.expertIDs.count) != tokenIndices count \(input.tokenIndices.count)"
            )
        }
        guard input.hiddenStates.shape.count == 2 else {
            throw .malformedFrame("expertParallelDispatch requires 2D hiddenStates, got shape \(input.hiddenStates.shape)")
        }
        let rowCount = input.hiddenStates.shape[0]
        let hiddenDim = input.hiddenStates.shape[1]
        guard rowCount == input.expertIDs.count else {
            throw .malformedFrame("expertParallelDispatch rowCount \(rowCount) != expertIDs count \(input.expertIDs.count)")
        }
        guard hiddenDim > 0 else {
            throw .malformedFrame("expertParallelDispatch hiddenDim must be positive, got \(hiddenDim)")
        }
        guard input.tokenIndices.allSatisfy({ $0 >= 0 }) else {
            throw .malformedFrame("expertParallelDispatch contains negative token index")
        }
        guard input.expertIDs.allSatisfy({ $0 >= 0 && $0 <= Int(Int32.max) }) else {
            throw .malformedFrame("expertParallelDispatch contains out-of-range expert index")
        }
        let floats = try input.hiddenStates.decodeFloats()
        return (rowCount, hiddenDim, floats)
    }

    private static func resolveSwitchGLU(layerIndex: Int, in model: any LanguageModel) -> SwitchGLU? {
        let named = model.namedModules()
        let exactPaths = [
            "model.layers.\(layerIndex).mlp.switch_mlp",
            "model.layers.\(layerIndex).block_sparse_moe.switch_mlp",
            "model.layers.\(layerIndex).feed_forward.switch_mlp",
            "layers.\(layerIndex).mlp.switch_mlp",
        ]
        for target in exactPaths {
            if let match = named.first(where: { $0.0 == target })?.1 as? SwitchGLU {
                return match
            }
        }
        let marker = ".layers.\(layerIndex)."
        let prefix = "layers.\(layerIndex)."
        for (path, mod) in named where path.contains(marker) || path.hasPrefix(prefix) {
            if let glu = mod as? SwitchGLU {
                return glu
            }
        }
        return nil
    }

    private static func validateExpertRange(
        switchGLU: SwitchGLU,
        expertIDs: [Int],
        hiddenDim: Int,
        layerIndex: Int
    ) throws(ClusterError) {
        guard let readers = GroupLatentFactorizer.extractReaders(from: switchGLU) else {
            throw .malformedFrame("expertParallelDispatch unable to verify SwitchGLU bounds at layer \(layerIndex)")
        }
        guard readers.gate.inputDims == hiddenDim else {
            throw .malformedFrame(
                "expertParallelDispatch hiddenDim \(hiddenDim) != layer \(layerIndex) inputDims \(readers.gate.inputDims)"
            )
        }
        for expert in expertIDs where expert < 0 || expert >= readers.gate.numExperts {
            throw .malformedFrame(
                "expertParallelDispatch expert \(expert) out of range 0..<\(readers.gate.numExperts) at layer \(layerIndex)"
            )
        }
    }
}

extension ClusterCoordinatorActor {
    package func dispatchExpertParallelLayer(
        packetsByPeer: [String: ExpertParallelWirePacket]
    ) async throws(ClusterError) -> (epoch: UInt64, results: [String: ExpertParallelWireResult]) {
        guard !packetsByPeer.isEmpty else {
            return (currentTopology().stepEpoch, [:])
        }
        var workByPeer: [String: ClusterWorkRequest] = [:]
        workByPeer.reserveCapacity(packetsByPeer.count)
        for (peerId, packet) in packetsByPeer {
            workByPeer[peerId] = packet.toWorkRequest()
        }
        let (epoch, responses) = try await executeEpoch(workByPeer: workByPeer)
        var results: [String: ExpertParallelWireResult] = [:]
        results.reserveCapacity(packetsByPeer.count)
        for peerId in packetsByPeer.keys.sorted() {
            guard let response = responses[peerId],
                  case .expertParallelDispatch(let outputs, let responderId) = response else {
                throw .malformedFrame("expected expertParallelDispatch response from '\(peerId)'")
            }
            guard responderId == peerId else {
                throw .unauthenticatedPeer(peerId: responderId)
            }
            results[peerId] = ExpertParallelWireResult(
                outputs: outputs,
                peerId: responderId,
                executedExperts: nil
            )
        }
        return (epoch, results)
    }
}

package struct ClusterExpertParallelExecutor: Sendable {
    package let topology: ExpertParallelTopology
    package let ownershipRegistry: PeerExpertOwnershipRegistry

    package init(
        topology: ExpertParallelTopology,
        ownershipRegistry: PeerExpertOwnershipRegistry = PeerExpertOwnershipRegistry(),
        syncLayers: Range<Int> = 0 ..< 0,
        localPeerID: String? = nil
    ) throws(BasaltError) {
        let valid = try topology.validated()
        self.topology = valid
        self.ownershipRegistry = ownershipRegistry
        if !syncLayers.isEmpty {
            try Self.syncOwnershipRegistry(
                ownershipRegistry,
                topology: valid,
                layers: syncLayers,
                localPeerID: localPeerID
            )
        }
    }

    package static func syncOwnershipRegistry(
        _ registry: PeerExpertOwnershipRegistry,
        topology: ExpertParallelTopology,
        layers: Range<Int>,
        localPeerID: String? = nil
    ) throws(BasaltError) {
        let assignment = try ExpertShardAssignment(topology: topology)
        let allExperts = Set(0 ..< assignment.topology.numExperts)
        let residentSet: Set<Int>
        if let localPeerID {
            residentSet = allExperts.subtracting(assignment.experts(forPeerID: localPeerID))
        } else {
            residentSet = allExperts
        }
        for layer in layers {
            registry.setResidents(residentSet, forLayer: layer)
        }
    }

    package static func makeLocalPeerHandler(
        peerId: String,
        expertForward: @escaping @Sendable (Int, [Float]) -> [Float]
    ) -> @Sendable (ExpertParallelWirePacket) async throws -> ExpertParallelWireResult {
        { packet in
            guard packet.hiddenStates.shape.count == 2 else {
                throw BasaltError.invalidRequestStructure(details: "wire packet requires 2D hiddenStates")
            }
            let rows = packet.hiddenStates.shape[0]
            let dim = packet.hiddenStates.shape[1]
            guard rows == packet.assignments.count else {
                throw BasaltError.invalidRequestStructure(details: "wire packet row count mismatch")
            }
            let floats = try packet.hiddenStates.decodeFloats()
            var outFloats: [Float] = []
            outFloats.reserveCapacity(rows * dim)
            for idx in 0 ..< rows {
                let start = idx * dim
                let slice = Array(floats[start ..< (start + dim)])
                let projected = expertForward(packet.assignments[idx].expert, slice)
                guard projected.count == dim else {
                    throw BasaltError.invalidRequestStructure(
                        details: "expert output dim \(projected.count) != expected \(dim)"
                    )
                }
                outFloats.append(contentsOf: projected)
            }
            return ExpertParallelWireResult(
                outputs: SerializedTensor.fromFloats(outFloats, shape: [rows, dim]),
                peerId: peerId,
                executedExperts: packet.assignments.map(\.expert)
            )
        }
    }

    package func executeInProcess(
        layerIndex: Int,
        tokens: [[Float]],
        topKIndices: [[Int]],
        topKWeights: [[Float]],
        peerHandlers: [String: @Sendable (ExpertParallelWirePacket) async throws -> ExpertParallelWireResult]
    ) async throws -> ExpertParallelExecutionReport {
        let plan = try ExpertParallelDispatchPlan.build(
            topology: topology, topKIndices: topKIndices, topKWeights: topKWeights
        )
        if tokens.isEmpty {
            return ExpertParallelExecutionReport(outputs: [], plan: plan, completedEpoch: nil, peerResults: [:])
        }
        let packets = try buildWirePackets(layerIndex: layerIndex, tokens: tokens, plan: plan)
        for peerID in packets.keys.sorted() where peerHandlers[peerID] == nil {
            throw BasaltError.invalidRequestStructure(details: "missing in-process peer handler for '\(peerID)'")
        }
        let peerResults = try await withThrowingTaskGroup(of: (String, ExpertParallelWireResult).self) { group in
            for peerID in packets.keys.sorted() {
                guard let packet = packets[peerID], let handler = peerHandlers[peerID] else { continue }
                group.addTask {
                    let result = try await handler(packet)
                    return (peerID, result)
                }
            }
            var collected: [String: ExpertParallelWireResult] = [:]
            collected.reserveCapacity(packets.count)
            for try await (peerID, result) in group {
                collected[peerID] = result
            }
            return collected
        }
        let hiddenDim = tokens[0].count
        let contributions = try assembleContributions(plan: plan, results: peerResults, hiddenDim: hiddenDim)
        let combined = try ExpertParallelDispatchPlan.combineRemoteOutputs(
            tokenCount: tokens.count, hiddenDim: hiddenDim, contributions: contributions
        )
        return ExpertParallelExecutionReport(
            outputs: combined, plan: plan, completedEpoch: nil, peerResults: peerResults
        )
    }

    package func executeClusterLayer(
        coordinator: ClusterCoordinatorActor,
        layerIndex: Int,
        tokens: [[Float]],
        topKIndices: [[Int]],
        topKWeights: [[Float]]
    ) async throws -> ExpertParallelExecutionReport {
        let plan = try ExpertParallelDispatchPlan.build(
            topology: topology, topKIndices: topKIndices, topKWeights: topKWeights
        )
        if tokens.isEmpty {
            return ExpertParallelExecutionReport(outputs: [], plan: plan, completedEpoch: nil, peerResults: [:])
        }
        let packets = try buildWirePackets(layerIndex: layerIndex, tokens: tokens, plan: plan)
        let (epoch, peerResults) = try await coordinator.dispatchExpertParallelLayer(packetsByPeer: packets)
        let hiddenDim = tokens[0].count
        let contributions = try assembleContributions(plan: plan, results: peerResults, hiddenDim: hiddenDim)
        let combined = try ExpertParallelDispatchPlan.combineRemoteOutputs(
            tokenCount: tokens.count, hiddenDim: hiddenDim, contributions: contributions
        )
        return ExpertParallelExecutionReport(
            outputs: combined, plan: plan, completedEpoch: epoch, peerResults: peerResults
        )
    }
}

extension ClusterExpertParallelExecutor {
    package func buildWirePackets(
        layerIndex: Int,
        tokens: [[Float]],
        plan: ExpertParallelDispatchPlan
    ) throws(BasaltError) -> [String: ExpertParallelWirePacket] {
        guard layerIndex >= 0 else {
            throw .invalidRequestStructure(details: "layerIndex must be non-negative")
        }
        guard tokens.count == plan.tokenCount else {
            throw .invalidRequestStructure(details: "token count \(tokens.count) != plan tokenCount \(plan.tokenCount)")
        }
        guard !tokens.isEmpty else { return [:] }
        let hiddenDim = tokens[0].count
        guard hiddenDim > 0 else {
            throw .invalidRequestStructure(details: "token hiddenDim must be positive")
        }
        for tokenIdx in tokens.indices where tokens[tokenIdx].count != hiddenDim {
            throw .invalidRequestStructure(details: "inconsistent token hiddenDim at index \(tokenIdx)")
        }
        var packets: [String: ExpertParallelWirePacket] = [:]
        for batch in plan.peerBatches where !batch.entries.isEmpty {
            var flat: [Float] = []
            flat.reserveCapacity(batch.entries.count * hiddenDim)
            for entry in batch.entries {
                flat.append(contentsOf: tokens[entry.tokenIndex])
            }
            let tensor = SerializedTensor.fromFloats(flat, shape: [batch.entries.count, hiddenDim])
            packets[batch.peerID] = ExpertParallelWirePacket(
                layerIndex: layerIndex,
                assignments: batch.entries,
                hiddenStates: tensor
            )
        }
        return packets
    }

    private func assembleContributions(
        plan: ExpertParallelDispatchPlan,
        results: [String: ExpertParallelWireResult],
        hiddenDim: Int
    ) throws(BasaltError) -> [ExpertParallelPeerContribution] {
        var contributions: [ExpertParallelPeerContribution] = []
        contributions.reserveCapacity(plan.peerBatches.count)
        for batch in plan.peerBatches where !batch.entries.isEmpty {
            guard let result = results[batch.peerID] else {
                throw .invalidRequestStructure(details: "missing expert-parallel result from peer '\(batch.peerID)'")
            }
            guard result.peerId == batch.peerID else {
                throw .invalidRequestStructure(
                    details: "expert-parallel peer mismatch: expected '\(batch.peerID)', got '\(result.peerId)'"
                )
            }
            if let executed = result.executedExperts, executed != batch.entries.map(\.expert) {
                throw .invalidRequestStructure(
                    details: "peer '\(batch.peerID)' executed experts \(executed) != requested \(batch.entries.map(\.expert))"
                )
            }
            let rows = try decodeOutputRows(
                result.outputs, expectedRows: batch.entries.count, hiddenDim: hiddenDim, peerID: batch.peerID
            )
            contributions.append(
                ExpertParallelPeerContribution(peerID: batch.peerID, entries: batch.entries, outputs: rows)
            )
        }
        return contributions
    }

    private func decodeOutputRows(
        _ tensor: SerializedTensor,
        expectedRows: Int,
        hiddenDim: Int,
        peerID: String
    ) throws(BasaltError) -> [[Float]] {
        guard tensor.shape == [expectedRows, hiddenDim] else {
            throw .invalidRequestStructure(
                details: "peer '\(peerID)' returned shape \(tensor.shape), expected [\(expectedRows), \(hiddenDim)]"
            )
        }
        let flat: [Float]
        do {
            flat = try tensor.decodeFloats()
        } catch {
            let reason = error.errorDescription ?? "\(error)"
            throw .invalidRequestStructure(details: "peer '\(peerID)' invalid output tensor: \(reason)")
        }
        var rows: [[Float]] = []
        rows.reserveCapacity(expectedRows)
        for idx in 0 ..< expectedRows {
            let start = idx * hiddenDim
            rows.append(Array(flat[start ..< (start + hiddenDim)]))
        }
        return rows
    }
}
