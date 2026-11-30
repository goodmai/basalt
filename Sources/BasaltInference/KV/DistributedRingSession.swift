import BasaltCore
import Darwin
import Foundation
import MLX
import Synchronization

final class RingFailureAlarm: Sendable {
    private let message = Mutex<String?>(nil)

    var reason: String? { message.withLock { $0 } }
    var isTripped: Bool { reason != nil }

    func trip(_ detail: String) {
        let logged = message.withLock { current -> Bool in
            guard current == nil else { return false }
            current = detail
            return true
        }
        if logged {
            BasaltLogger(module: "DistributedRingSession").error("Ring Attention peer failed: \(detail)")
        }
    }
}

final class DistributedRingSession {
    private static let connectedInProcess = Mutex<Bool>(false)

    let group: MLXDistributed.Group
    let rank: Int
    let worldSize: Int
    let fingerprint: RingModelFingerprint
    private(set) var lastCompletedStep: Int32 = 0
    private(set) var activeStep: Int32 = 0
    private var nextLayerIndex: Int32 = 0
    private(set) var poisonedReason: String?

    var isPoisoned: Bool { poisonedReason != nil }
    var transport: DistributedRingTransport { DistributedRingTransport(session: self) }

    init(
        hostfile: String,
        rank: Int,
        expectedShards: Int,
        fingerprint: RingModelFingerprint = .zero,
        connectAttempts: Int = 1
    ) throws(BasaltError) {
        _ = Darwin.signal(SIGPIPE, SIG_IGN)
        let parsed: RingHostfile
        do {
            parsed = try RingHostfile.load(path: hostfile)
        } catch {
            throw .invalidRequestStructure(details: error.localizedDescription)
        }
        guard parsed.worldSize == expectedShards else {
            throw .invalidRequestStructure(
                details: "ring hostfile \(hostfile) defines \(parsed.worldSize) ranks, but --experimental-ring-attention asked for \(expectedShards)"
            )
        }
        guard (0 ..< expectedShards).contains(rank) else {
            throw .invalidRequestStructure(details: "ring rank \(rank) is out of range 0..<\(expectedShards)")
        }
        let firstConnection = Self.connectedInProcess.withLock { connected -> Bool in
            guard !connected else { return false }
            connected = true
            return true
        }
        guard firstConnection else {
            throw .inferenceHardwareFailure(
                reason: "Ring Attention cannot reconnect or reload models in the same process because MLX caches its ring socket group; restart all ranks to change the model"
            )
        }
        let expanded = (hostfile as NSString).expandingTildeInPath
        setenv("MLX_HOSTFILE", expanded, 1)
        setenv("MLX_RANK", String(rank), 1)
        let group = try Self.connectGroup(attempts: max(1, connectAttempts), hostfile: expanded, rank: rank)
        let (actualRank, actualSize): (Int, Int)
        do {
            actualRank = try group.rank
            actualSize = try group.size
        } catch {
            throw .inferenceHardwareFailure(reason: "Ring Attention could not query group metadata: \(error.localizedDescription)")
        }
        guard actualRank == rank, actualSize == expectedShards else {
            throw .inferenceHardwareFailure(
                reason: "Ring Attention initialized rank \(actualRank)/\(actualSize), expected \(rank)/\(expectedShards)"
            )
        }
        self.group = group
        self.rank = actualRank
        self.worldSize = actualSize
        self.fingerprint = fingerprint
        try verifyHandshake()
    }

    private static func connectGroup(attempts: Int, hostfile: String, rank: Int) throws(BasaltError) -> MLXDistributed.Group {
        var lastError: String = "unknown error"
        for attempt in 1 ... attempts {
            if attempt > 1 { try? MLXDistributed.clearBackends() }
            do {
                return try MLXDistributed.initialize(backend: .ring, strict: true)
            } catch {
                lastError = error.localizedDescription
            }
        }
        throw .inferenceHardwareFailure(
            reason: "Ring Attention rank \(rank) failed to connect using hostfile \(hostfile): \(lastError)"
        )
    }

    private func verifyHandshake() throws(BasaltError) {
        if rank == 0 {
            let step = try sendCommand(.hello)
            markStepCompleted(step)
        } else {
            let (command, _) = try receiveCommand()
            guard command.op == .hello else {
                let detail = "rank \(rank) expected hello handshake, received op \(command.op.rawValue)"
                poison(detail)
                throw .inferenceHardwareFailure(reason: "Ring Attention peer failed: \(detail)")
            }
            let peerFingerprint = RingModelFingerprint(lo: command.count, hi: command.arg)
            guard peerFingerprint == fingerprint else {
                let detail = "rank \(rank) model fingerprint \(fingerprint.hexString) does not match rank 0 \(peerFingerprint.hexString)"
                poison(detail)
                throw .inferenceHardwareFailure(reason: "Ring Attention peer failed: \(detail)")
            }
            markStepCompleted(command.step)
        }
    }

    func poison(_ detail: String) {
        if poisonedReason == nil { poisonedReason = detail }
    }

    func beginForwardStep(_ step: Int32) {
        activeStep = step
        nextLayerIndex = 0
    }

    func nextPartialTag() -> (step: Int32, layer: Int32) {
        let layer = nextLayerIndex
        nextLayerIndex += 1
        return (activeStep, layer)
    }

    func markStepCompleted(_ step: Int32) {
        lastCompletedStep = step
    }
}

extension DistributedRingSession {
    func sendCommand(_ op: RingControlOp, tokens: [Int32] = []) throws(BasaltError) -> Int32 {
        precondition(rank == 0, "only rank 0 broadcasts ring control commands")
        if let reason = poisonedReason {
            throw .inferenceHardwareFailure(reason: "Ring Attention peer failed: \(reason)")
        }
        let nextStep = lastCompletedStep + 1
        let (count, arg): (Int32, Int32) = switch op {
        case .hello: (fingerprint.lo, fingerprint.hi)
        case .decode: (Int32(tokens.count), tokens.first ?? 0)
        case .prefill: (Int32(tokens.count), tokens.count == 1 ? tokens[0] : 0)
        case .reset, .stop: (0, 0)
        }
        let header = MLXArray(RingControlMessage(op: op, step: nextStep, count: count, arg: arg).words).reshaped(1, RingControlMessage.headerWords)
        let gatheredHeader = try allGatherChecked(header)
        if let mismatch = RingControlMessage.validateWorkers(
            gatheredHeader.asArray(Int32.self), worldSize: worldSize, expectedLastStep: lastCompletedStep, expectedFingerprint: fingerprint
        ) {
            poison(mismatch)
            throw .inferenceHardwareFailure(reason: "Ring Attention peer failed: \(mismatch)")
        }
        if op == .prefill, tokens.count > 1 {
            let payload = MLXArray(tokens).reshaped(1, tokens.count)
            _ = try allGatherChecked(payload)
        }
        return nextStep
    }

    func receiveCommand() throws(BasaltError) -> (command: RingControlMessage, tokens: [Int32]) {
        precondition(rank > 0, "only worker ranks receive ring control commands")
        if let reason = poisonedReason {
            throw .inferenceHardwareFailure(reason: "Ring Attention peer failed: \(reason)")
        }
        let ack = MLXArray(
            RingControlMessage.workerWords(status: .ok, lastStep: lastCompletedStep, fingerprint: fingerprint)
        ).reshaped(1, RingControlMessage.headerWords)
        let gatheredHeader = try allGatherChecked(ack)
        let words = gatheredHeader.asArray(Int32.self)
        guard let command = RingControlMessage.decode(Array(words.prefix(RingControlMessage.headerWords))) else {
            let detail = "malformed ring control header from rank 0"
            poison(detail)
            throw .inferenceHardwareFailure(reason: "Ring Attention peer failed: \(detail)")
        }
        guard command.step == lastCompletedStep + 1 else {
            let detail = "rank \(rank) received step \(command.step), expected \(lastCompletedStep + 1)"
            poison(detail)
            throw .inferenceHardwareFailure(reason: "Ring Attention peer failed: \(detail)")
        }
        if command.op == .prefill, command.count > 1 {
            let zeros = MLXArray.zeros([1, Int(command.count)], dtype: .int32)
            let gatheredTokens = try allGatherChecked(zeros)
            return (command, gatheredTokens[0].asArray(Int32.self))
        }
        if command.op == .decode || (command.op == .prefill && command.count == 1) {
            return (command, [command.arg])
        }
        return (command, [])
    }

    func shutdown() {
        guard rank == 0, !isPoisoned else { return }
        _ = try? sendCommand(.stop)
    }

    private func allGatherChecked(_ local: MLXArray) throws(BasaltError) -> MLXArray {
        do {
            return try withError {
                let gathered = MLXDistributed.allGather(local, group: group, stream: .cpu)
                try checkedEval(gathered)
                return gathered
            }
        } catch {
            let detail = error.localizedDescription
            poison(detail)
            throw .inferenceHardwareFailure(reason: "Ring Attention peer failed: \(detail)")
        }
    }
}

struct DistributedRingTransport: RingPartialTransport {
    let session: DistributedRingSession

    func reportFailure(_ reason: String) {
        session.poison(reason)
    }

    func gathered(_ local: [RingAttentionCore.Partial]) -> [RingAttentionCore.Partial] {
        guard !session.isPoisoned, let own = local.first else { return local }
        let dtype = own.output.dtype
        let tag = session.nextPartialTag()
        let tagShape = Array(own.logMass.shape.dropLast()) + [1]
        let stepLane = MLXArray.full(tagShape, values: MLXArray(Float(tag.step)))
        let layerLane = MLXArray.full(tagShape, values: MLXArray(Float(tag.layer)))
        let packed = concatenated([stepLane, layerLane, own.logMass.asType(.float32), own.output.asType(.float32)], axis: -1).expandedDimensions(axis: 0)
        do {
            let gathered = try withError {
                let all = MLXDistributed.allGather(packed, group: session.group, stream: .cpu)
                try checkedEval(all)
                return all
            }
            let tags = gathered[0..., 0, 0, 0, 0 ..< 2].asArray(Float.self)
            for rank in 0 ..< session.worldSize {
                let (gotStep, gotLayer) = (tags[rank * 2], tags[rank * 2 + 1])
                if gotStep != Float(tag.step) || gotLayer != Float(tag.layer) {
                    session.poison("rank \(rank) partial tag mismatch (\(Int(gotStep)), \(Int(gotLayer))) != (\(tag.step), \(tag.layer))")
                    return local
                }
            }
            return (0 ..< session.worldSize).map { rank in
                let row = gathered[rank]
                return RingAttentionCore.Partial(
                    logMass: row[.ellipsis, 2 ..< 3],
                    output: row[.ellipsis, 3...].asType(dtype))
            }
        } catch {
            session.poison(error.localizedDescription)
            return local
        }
    }
}
