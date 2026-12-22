import BasaltCore
import Foundation
import Observation

public struct ProObservabilityPanelState: Sendable, Equatable {
    public var sessionID: String
    public var snapshot: ProObservabilitySnapshot?
    public var routingReducer: TokenRoutingRibbonReducer
    public var activeStreamEpoch: UInt64
    public var activePlan: SurgeryPlanToken?
    public var lastSurgeryStatus: SurgeryReconciledStatus?
    public var draft: SurgeryDraft
    public var gateThresholdKL: Double
    public var isConnected: Bool
    public var isBusy: Bool
    public var permissionDenied: Bool
    public var errorKey: String?
    public var errorDetail: String?
    public var statusKey: String?
    public var requestGeneration: UInt64

    public init(sessionID: String = UUID().uuidString) {
        self.sessionID = sessionID
        self.snapshot = nil
        self.routingReducer = TokenRoutingRibbonReducer()
        self.activeStreamEpoch = 0
        self.activePlan = nil
        self.lastSurgeryStatus = nil
        self.draft = SurgeryDraft()
        self.gateThresholdKL = 0.05
        self.isConnected = false
        self.isBusy = false
        self.permissionDenied = false
        self.errorKey = nil
        self.errorDetail = nil
        self.statusKey = nil
        self.requestGeneration = 0
    }

    public var routingFeed: TokenRoutingRibbonFeed { routingReducer.feed() }

    @discardableResult
    public mutating func beginStreamSubscription() -> UInt64 {
        activeStreamEpoch &+= 1
        if let partition = routingReducer.activePartition {
            _ = routingReducer.activate(partition: partition)
        }
        return activeStreamEpoch
    }

    public mutating func applySnapshot(_ next: ProObservabilitySnapshot) {
        let nextPartition = next.partitionKey
        if routingReducer.activePartition != nextPartition {
            _ = routingReducer.activate(partition: nextPartition)
            activePlan = nil
            lastSurgeryStatus = nil
        }
        snapshot = next
        permissionDenied = false
        errorKey = nil
        errorDetail = nil
        _ = routingReducer.applyFeed(
            next.routingFeed,
            principalID: next.routingFeed.principalID.isEmpty ? next.principalID : next.routingFeed.principalID,
            subscriptionEpoch: routingReducer.activeSubscriptionEpoch
        )
    }

    public mutating func applyStreamEvent(_ event: ProObservabilityStreamEvent, streamEpoch: UInt64) {
        guard streamEpoch == activeStreamEpoch else { return }
        switch event {
        case .snapshot(let snap):
            applySnapshot(snap)
        case .routing(let feed):
            guard routingReducer.activePartition != nil else { return }
            _ = routingReducer.applyFeed(
                feed,
                principalID: feed.principalID,
                subscriptionEpoch: routingReducer.activeSubscriptionEpoch
            )
        case .surgeryStatus(let status):
            lastSurgeryStatus = status
            if activePlan?.planID == status.planID,
               status.state != .planned && status.state != .applying {
                activePlan = nil
            }
        }
    }

    public mutating func clearOnPermissionLoss(detail: String? = nil) {
        requestGeneration &+= 1
        activeStreamEpoch &+= 1
        snapshot = nil
        routingReducer = TokenRoutingRibbonReducer()
        activePlan = nil
        lastSurgeryStatus = nil
        isConnected = false
        isBusy = false
        permissionDenied = true
        errorKey = "pro.observability.error.permission_denied"
        errorDetail = detail
        statusKey = nil
    }

    public mutating func applyFailure(_ failure: ProObservabilityClientError) {
        isBusy = false
        if failure.isPermissionLoss {
            clearOnPermissionLoss(detail: failureDetail(failure))
            return
        }
        if case .researchToolsDisabled = failure {
            activePlan = nil
        }
        errorKey = failure.errorKey
        errorDetail = failureDetail(failure)
    }

    private func failureDetail(_ failure: ProObservabilityClientError) -> String? {
        switch failure {
        case .forbidden(let code), .conflict(let code), .invalidRequest(let code), .notFound(let code), .transport(let code):
            code
        case .unauthorized: "unauthorized"
        case .researchToolsDisabled: "research_tools_disabled"
        case .hostUnavailable: "host_unavailable"
        case .malformed: "malformed"
        case .cancelled: nil
        }
    }
}

@Observable @MainActor
public final class ProObservabilityViewModel {
    public private(set) var state: ProObservabilityPanelState
    private let client: ProObservabilityClient
    private var streamTask: Task<Void, Never>?

    public init(client: ProObservabilityClient, sessionID: String = UUID().uuidString) {
        self.client = client
        self.state = ProObservabilityPanelState(sessionID: sessionID)
    }

    public func updateDraft(_ draft: SurgeryDraft) {
        state.draft = draft
    }

    public func updateGateThreshold(_ threshold: Double) {
        state.gateThresholdKL = threshold
    }

    public func refreshSnapshot() async {
        let gen = beginRequest()
        do throws(ProObservabilityClientError) {
            let snap = try await client.read.fetchSnapshot(state.sessionID)
            guard state.requestGeneration == gen else { return }
            state.isBusy = false
            state.applySnapshot(snap)
            state.statusKey = "pro.observability.status.refreshed"
        } catch let failure {
            guard state.requestGeneration == gen else { return }
            state.applyFailure(failure)
        }
    }

    public func connectStream() {
        disconnectStream()
        let streamEpoch = state.beginStreamSubscription()
        state.isConnected = true
        state.errorKey = nil
        state.errorDetail = nil
        let stream = client.read.streamEvents(state.sessionID)
        streamTask = Task { @MainActor [weak self] in
            do {
                for try await event in stream {
                    guard let self, !Task.isCancelled, self.state.activeStreamEpoch == streamEpoch else { break }
                    self.state.applyStreamEvent(event, streamEpoch: streamEpoch)
                }
                if let self, self.state.activeStreamEpoch == streamEpoch {
                    self.state.isConnected = false
                }
            } catch let failure as ProObservabilityClientError {
                guard let self, self.state.activeStreamEpoch == streamEpoch else { return }
                self.state.isConnected = false
                if failure != .cancelled {
                    self.state.applyFailure(failure)
                }
            } catch {
                guard let self, self.state.activeStreamEpoch == streamEpoch else { return }
                self.state.isConnected = false
                self.state.applyFailure(.transport(error.localizedDescription))
            }
        }
    }

    public func disconnectStream() {
        state.activeStreamEpoch &+= 1
        streamTask?.cancel()
        streamTask = nil
        state.isConnected = false
    }

    public func planSurgery() async {
        guard SurgeryOverlayLedger.validate(state.draft) == nil else { return }
        let gen = beginRequest()
        let req = SurgeryPlanRequest(
            sessionID: state.sessionID,
            kind: state.draft.kind,
            target: state.draft.target,
            scale: state.draft.scale,
            note: state.draft.note
        )
        do throws(ProObservabilityClientError) {
            let token = try await client.surgery.planSurgery(req)
            guard state.requestGeneration == gen else { return }
            state.isBusy = false
            state.activePlan = token
            state.errorKey = nil
            state.statusKey = "pro.observability.status.planned"
        } catch let failure {
            guard state.requestGeneration == gen else { return }
            state.applyFailure(failure)
        }
    }

    public func confirmApplyActivePlan() async {
        guard let plan = state.activePlan else { return }
        let gen = beginRequest()
        let req = SurgeryApplyRequest(
            planID: plan.planID,
            sessionID: plan.sessionID,
            canonicalOperationDigest: plan.canonicalOperationDigest,
            confirmApply: true
        )
        do throws(ProObservabilityClientError) {
            let status = try await client.surgery.applySurgery(req)
            guard state.requestGeneration == gen else { return }
            state.isBusy = false
            state.activePlan = nil
            state.lastSurgeryStatus = status
            state.errorKey = nil
            state.statusKey = "pro.observability.status.applied"
        } catch let failure {
            guard state.requestGeneration == gen else { return }
            state.applyFailure(failure)
        }
    }

    public func runGateCheck() async {
        guard let current = state.lastSurgeryStatus, let overlayID = current.appliedOverlayID else { return }
        let gen = beginRequest()
        let req = SurgeryGateRequest(
            planID: current.planID,
            sessionID: current.sessionID,
            overlayID: overlayID,
            maxKLThreshold: state.gateThresholdKL
        )
        do throws(ProObservabilityClientError) {
            let status = try await client.surgery.gateSurgery(req)
            guard state.requestGeneration == gen else { return }
            state.isBusy = false
            state.lastSurgeryStatus = status
            state.errorKey = nil
            state.statusKey = status.state == .gatePassed
                ? "pro.observability.status.gate_passed"
                : "pro.observability.status.gate_failed_reversible"
        } catch let failure {
            guard state.requestGeneration == gen else { return }
            state.applyFailure(failure)
        }
    }

    public func undoCurrentOverlay() async {
        guard let overlayID = state.lastSurgeryStatus?.liveCurrentOverlayID ?? state.snapshot?.currentOverlayID,
              let generation = state.lastSurgeryStatus?.liveModelGeneration ?? state.snapshot?.modelGeneration,
              let revision = state.lastSurgeryStatus?.liveBaseWeightRevision ?? state.snapshot?.baseWeightRevision else {
            return
        }
        let gen = beginRequest()
        let req = SurgeryUndoRequest(
            sessionID: state.sessionID,
            overlayID: overlayID,
            expectedModelGeneration: generation,
            expectedBaseWeightRevision: revision
        )
        do throws(ProObservabilityClientError) {
            let status = try await client.surgery.undoSurgery(req)
            guard state.requestGeneration == gen else { return }
            state.isBusy = false
            state.lastSurgeryStatus = status
            state.errorKey = nil
            state.statusKey = "pro.observability.status.undone"
        } catch let failure {
            guard state.requestGeneration == gen else { return }
            state.applyFailure(failure)
        }
    }

    public func reconcilePlanStatus(planID: String) async {
        let gen = beginRequest()
        do throws(ProObservabilityClientError) {
            let status = try await client.surgery.surgeryStatus(planID, state.sessionID)
            guard state.requestGeneration == gen else { return }
            state.isBusy = false
            state.lastSurgeryStatus = status
            if status.state != .planned && state.activePlan?.planID == planID {
                state.activePlan = nil
            }
            state.errorKey = nil
            state.statusKey = "pro.observability.status.reconciled"
        } catch let failure {
            guard state.requestGeneration == gen else { return }
            state.applyFailure(failure)
        }
    }

    private func beginRequest() -> UInt64 {
        state.requestGeneration &+= 1
        state.isBusy = true
        state.errorKey = nil
        state.errorDetail = nil
        return state.requestGeneration
    }
}
