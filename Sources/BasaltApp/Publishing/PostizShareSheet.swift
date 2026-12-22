import BasaltAppCore
import BasaltCore
import Foundation
import Observation
import SwiftUI

@Observable @MainActor
public final class PostizShareViewModel {
    public var state: PostizShareState
    public private(set) var requiresReconnect = false
    private let client: any PostizPublishingClientProtocol
    private var requestEpoch: UInt64 = 0

    public init(text: String, client: any PostizPublishingClientProtocol) {
        self.state = PostizShareState(text: text)
        self.client = client
    }

    public func loadIntegrations() async {
        guard !state.isBusy else { return }
        let epoch = beginRequest()
        defer { endRequest(epoch: epoch) }
        do {
            let channels = try await client.integrations()
            guard epoch == requestEpoch, !Task.isCancelled else { return }
            state.integrations = channels
            requiresReconnect = false
        } catch {
            guard epoch == requestEpoch, !Task.isCancelled else { return }
            applyFailure(error)
        }
    }

    public func submit(dryRun: Bool) async {
        guard !state.isBusy, !requiresReconnect else { return }
        guard let plan = PostizShareReducer.planSubmit(state: &state, dryRun: dryRun) else { return }
        if case .sendNow(let request) = plan {
            await executePublish(request)
        }
    }

    public func confirmPending() async {
        guard !state.isBusy, !requiresReconnect else { return }
        guard let request = PostizShareReducer.buildConfirmedRequest(state: &state) else { return }
        await executePublish(request)
    }

    public func cancelConfirmation() {
        state.pendingConfirmation = nil
    }

    public func reconcile(reservationID: String) async {
        guard !state.isBusy, !requiresReconnect else { return }
        let epoch = beginRequest()
        defer { endRequest(epoch: epoch) }
        do {
            let updated = try await client.reconcile(reservationID: reservationID)
            guard epoch == requestEpoch, !Task.isCancelled else { return }
            state.lastResult = PostizPublishResult(dryRun: false, replayed: false, reservation: updated, preview: nil)
        } catch {
            guard epoch == requestEpoch, !Task.isCancelled else { return }
            applyFailure(error)
        }
    }

    private func executePublish(_ request: PostizPublishRequest) async {
        guard !state.isBusy, !requiresReconnect else { return }
        let epoch = beginRequest()
        defer { endRequest(epoch: epoch) }
        do {
            let result = try await client.publish(request)
            guard epoch == requestEpoch, !Task.isCancelled else { return }
            state.lastResult = result
        } catch {
            guard epoch == requestEpoch, !Task.isCancelled else { return }
            applyFailure(error)
        }
    }

    private func beginRequest() -> UInt64 {
        requestEpoch &+= 1
        state.isBusy = true
        state.errorMessage = nil
        return requestEpoch
    }

    private func endRequest(epoch: UInt64) {
        if requestEpoch == epoch {
            state.isBusy = false
        }
    }

    private func applyFailure(_ error: any Error) {
        if Self.isAuthError(error) {
            requestEpoch &+= 1
            requiresReconnect = true
            state.integrations = []
            state.selectedIntegrationIDs = []
            state.providerSettings = [:]
            state.lastResult = nil
            state.pendingConfirmation = nil
            state.isBusy = false
        }
        state.errorMessage = Self.errorText(error)
    }

    private static func isAuthError(_ error: any Error) -> Bool {
        guard let clientError = error as? PostizClientError,
              case .http(let status, _) = clientError else { return false }
        return status == 401 || status == 403
    }

    private static func errorText(_ error: any Error) -> String {
        if let clientError = error as? PostizClientError {
            switch clientError {
            case .http(let status, let code): return "HTTP \(status): \(code)"
            case .invalidResponse: return "invalid_response"
            case .cancelled: return "cancelled"
            case .transport(let detail): return detail
            }
        }
        return "request_failed"
    }
}

public struct PostizShareSheet: View {
    @Bindable var viewModel: PostizShareViewModel
    @Environment(\.dismiss) private var dismiss

    public init(viewModel: PostizShareViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    channelsSection
                    modeSection
                    contentSection
                    resultSection
                }
            }
            if let error = viewModel.state.errorMessage {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.red)
                    .font(.callout)
            }
            Divider()
            footer
        }
        .padding(20)
        .frame(minWidth: 460, idealWidth: 520, minHeight: 460, idealHeight: 560)
        .task { await viewModel.loadIntegrations() }
        .sheet(
            isPresented: Binding(
                get: { viewModel.state.pendingConfirmation != nil },
                set: { if !$0 { viewModel.cancelConfirmation() } }
            )
        ) {
            if let confirmation = viewModel.state.pendingConfirmation {
                PostizConfirmationModal(
                    confirmation: confirmation,
                    onConfirm: { Task { await viewModel.confirmPending() } },
                    onCancel: { viewModel.cancelConfirmation() }
                )
            }
        }
    }

    private var header: some View {
        HStack {
            Label("postiz.share.title", systemImage: "paperplane.fill")
                .font(.headline)
            Spacer()
            if viewModel.state.isBusy {
                ProgressView().controlSize(.small)
            }
        }
    }

    private var channelsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("postiz.share.channels").font(.subheadline.weight(.semibold))
            if viewModel.state.integrations.isEmpty {
                Text("postiz.share.noChannels").foregroundStyle(.secondary).font(.callout)
            } else {
                ForEach(viewModel.state.integrations) { channel in
                    Toggle(
                        isOn: Binding(
                            get: { viewModel.state.selectedIntegrationIDs.contains(channel.id) },
                            set: { selected in
                                if selected {
                                    viewModel.state.selectedIntegrationIDs.insert(channel.id)
                                } else {
                                    viewModel.state.selectedIntegrationIDs.remove(channel.id)
                                }
                            }
                        )
                    ) {
                        HStack {
                            Text(verbatim: channel.name)
                            Text(verbatim: channel.identifier).foregroundStyle(.secondary).font(.caption)
                        }
                    }
                    .disabled(channel.disabled)
                }
            }
        }
    }

    private var modeSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("postiz.share.mode").font(.subheadline.weight(.semibold))
            Picker("postiz.share.mode", selection: $viewModel.state.modeChoice) {
                Text("postiz.mode.draft").tag(PostizShareModeChoice.draft)
                Text("postiz.mode.schedule").tag(PostizShareModeChoice.schedule)
                Text("postiz.mode.now").tag(PostizShareModeChoice.now)
            }
            .pickerStyle(.segmented)
            if viewModel.state.modeChoice == .schedule {
                TextField(text: $viewModel.state.scheduledAtISO8601, prompt: Text(verbatim: "2026-12-24T12:00:00Z")) { EmptyView() }
                    .textFieldStyle(.roundedBorder)
            }
            HStack(spacing: 16) {
                Toggle("postiz.share.stripReasoning", isOn: $viewModel.state.stripReasoning)
                Toggle("postiz.share.splitThread", isOn: $viewModel.state.splitThread)
            }
        }
    }

    private var contentSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("postiz.share.content").font(.subheadline.weight(.semibold))
            TextEditor(text: $viewModel.state.text)
                .font(.body)
                .frame(minHeight: 110)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(.quaternary))
        }
    }

    @ViewBuilder
    private var resultSection: some View {
        if let result = viewModel.state.lastResult {
            if let preview = result.preview {
                VStack(alignment: .leading, spacing: 4) {
                    Text("postiz.share.dryRunPreview").font(.subheadline.weight(.semibold))
                    Text(verbatim: preview.redactedHost).font(.caption).foregroundStyle(.secondary)
                    Text(verbatim: String(preview.canonicalPayloadSHA256.prefix(16)))
                        .font(.caption.monospaced())
                }
            } else if let reservation = result.reservation {
                PostizReceiptListView(reservation: reservation) {
                    Task { await viewModel.reconcile(reservationID: reservation.reservationID) }
                }
            }
        }
    }

    private var footer: some View {
        HStack {
            Button("postiz.share.cancel") { dismiss() }
            Spacer()
            Button("postiz.share.dryRun") { Task { await viewModel.submit(dryRun: true) } }
                .disabled(viewModel.state.isBusy || viewModel.requiresReconnect)
            Button("postiz.share.submit") { Task { await viewModel.submit(dryRun: false) } }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.state.isBusy || viewModel.requiresReconnect || viewModel.state.selectedIntegrationIDs.isEmpty)
        }
    }
}

private struct PostizConfirmationModal: View {
    let confirmation: PostizShareConfirmation
    let onConfirm: () -> Void
    let onCancel: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(confirmation.mode == .now ? "postiz.confirm.nowTitle" : "postiz.confirm.scheduleTitle")
                .font(.headline)
            LabeledContent("postiz.share.channels") {
                Text(verbatim: confirmation.integrationIDs.joined(separator: ", "))
            }
            if let scheduled = confirmation.mode.scheduledAtISO8601 {
                LabeledContent("postiz.confirm.scheduledAt") {
                    Text(verbatim: scheduled).font(.callout.monospaced())
                }
            }
            LabeledContent("postiz.confirm.digest") {
                Text(verbatim: String(confirmation.authorizationDigest.prefix(16)))
                    .font(.callout.monospaced())
            }
            HStack {
                Button("postiz.share.cancel", action: onCancel)
                Spacer()
                Button("postiz.confirm.authorize", action: onConfirm)
                    .buttonStyle(.borderedProminent)
            }
        }
        .padding(20)
        .frame(width: 400)
    }
}

private struct PostizReceiptListView: View {
    let reservation: PostizReservationRecord
    let onReconcile: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("postiz.receipt.title").font(.subheadline.weight(.semibold))
                Spacer()
                if reservation.blocksAutomaticReplay {
                    Button("postiz.receipt.reconcile", action: onReconcile)
                        .buttonStyle(.bordered)
                }
            }
            ForEach(reservation.receipts, id: \.integrationID) { receipt in
                HStack {
                    Text(verbatim: receipt.integrationID).font(.callout.monospaced())
                    Spacer()
                    statusBadge(receipt.status)
                }
            }
        }
    }

    @ViewBuilder
    private func statusBadge(_ status: PostizIntegrationReceiptStatus) -> some View {
        switch status {
        case .reserved:
            Text("postiz.status.reserved").foregroundStyle(.secondary)
        case .sent(let postID):
            Text(verbatim: postID).foregroundStyle(.green).font(.caption.monospaced())
        case .failed(let code):
            Text(verbatim: code).foregroundStyle(.red).font(.caption)
        case .unresolved:
            Text("postiz.status.unresolved").foregroundStyle(.orange)
        }
    }
}
