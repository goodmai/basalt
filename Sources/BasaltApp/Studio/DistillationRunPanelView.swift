import BasaltAppCore
import BasaltCore
import SwiftUI

public struct DistillationRunPanelView: View {
    @Bindable private var model: DistillationRunViewModel
    @State private var activeDialog: DialogIntent?

    public init(model: DistillationRunViewModel) {
        self.model = model
    }

    private enum DialogIntent {
        case launch(DistillationValidationPreview)
        case pull(runID: String, token: String, byteCount: Int64, sha256: String)
        case publish(token: String, receipt: VerifiedStagedCheckpointReceipt)

        var titleKey: LocalizedStringKey {
            switch self {
            case .launch: "studio.distill.confirm.launch.title"
            case .pull: "studio.distill.confirm.pull.title"
            case .publish: "studio.distill.confirm.publish.title"
            }
        }
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            headerSection
            if let error = model.lastError {
                Label(LocalizedStringKey(error.localizationKey), systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
            connectorsSection
            actionBar
            if let preview = model.preview {
                previewSection(preview)
            }
            if let run = model.activeRun {
                runStatusSection(run)
            }
        }
        .font(.callout)
        .monospacedDigit()
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
        .confirmationDialog(
            activeDialog?.titleKey ?? "studio.distill.confirm.launch.title",
            isPresented: Binding(get: { activeDialog != nil }, set: { if !$0 { activeDialog = nil } }),
            titleVisibility: .visible
        ) {
            dialogButtons
            Button("Cancel", role: .cancel) { activeDialog = nil }
        } message: {
            dialogMessage
        }
    }

    private var headerSection: some View {
        HStack {
            Label("studio.distill.runs.title", systemImage: "arrow.triangle.branch")
                .font(.title2.bold())
                .accessibilityAddTraits(.isHeader)
            Spacer()
            Button("studio.distill.action.refreshConnectors") {
                Task { await model.loadConnectors() }
            }
            .disabled(model.isWorking)
            .buttonStyle(WorkspaceActionStyle())
        }
    }

    private var connectorsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("studio.distill.connectors.title")
                .font(.headline)
                .accessibilityAddTraits(.isHeader)
            if model.connectors.isEmpty {
                Text("studio.distill.connectors.empty")
                    .foregroundStyle(.secondary)
            } else {
                ForEach(model.connectors) { connector in
                    connectorRow(connector)
                }
            }
        }
    }

    private var actionBar: some View {
        HStack(spacing: 8) {
            Button("studio.distill.action.validate") {
                Task { await model.validate() }
            }
            .disabled(model.isWorking)
            .buttonStyle(WorkspaceActionStyle(prominent: model.preview == nil))

            if let preview = model.preview {
                Button("studio.distill.action.launch") {
                    activeDialog = .launch(preview)
                }
                .disabled(!model.canLaunch)
                .buttonStyle(WorkspaceActionStyle(prominent: true))
                .keyboardShortcut(.return, modifiers: .command)
            }

            if model.isWorking {
                ProgressView()
                    .controlSize(.small)
                    .accessibilityLabel("studio.distill.status.working")
            }
        }
    }

    @ViewBuilder
    private var dialogButtons: some View {
        switch activeDialog {
        case .launch(let preview):
            Button("studio.distill.confirm.launch.button") {
                activeDialog = nil
                Task { await model.confirmAndLaunch(confirmLaunch: true, expectedDigest: preview.launchConfirmDigest) }
            }
        case .pull(_, let token, let bytes, let sha):
            Button("studio.distill.confirm.pull.button") {
                activeDialog = nil
                Task { await model.confirmAndPull(token: token, expectedByteCount: bytes, expectedSHA256: sha) }
            }
        case .publish(let token, let receipt):
            Button("studio.distill.confirm.publish.button") {
                activeDialog = nil
                Task { await model.confirmAndPublish(token: token, verifiedReceipt: receipt) }
            }
        case nil:
            EmptyView()
        }
    }

    @ViewBuilder
    private var dialogMessage: some View {
        switch activeDialog {
        case .launch(let preview):
            Text(verbatim: Self.launchSummary(preview))
        case .pull(let runID, _, let bytes, let sha):
            Text(verbatim: "Run \(runID) · \(Self.formatBinaryBytes(bytes)) · SHA-256 \(sha.prefix(16))")
        case .publish(_, let receipt):
            Text(verbatim: "Run \(receipt.runID) · SHA-256 \(receipt.stagedSHA256.prefix(16)) · localLoadPassed=\(receipt.localLoadPassed)")
        case nil:
            EmptyView()
        }
    }
}

private extension DistillationRunPanelView {
    func connectorRow(_ connector: DistillationConnectorStatus) -> some View {
        HStack(spacing: 8) {
            Image(systemName: connector.available ? "checkmark.circle.fill" : "xmark.circle")
                .foregroundStyle(connector.available ? .green : .secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: "\(connector.connectorID) (\(connector.kind.rawValue))")
                    .fontWeight(.medium)
                if let endpoint = connector.redactedEndpoint, !endpoint.isEmpty {
                    Text(verbatim: endpoint)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                if !connector.available, let reason = connector.unavailableReason {
                    Text(verbatim: reason)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            Spacer()
            Text(connector.available ? "studio.distill.connector.available" : "studio.distill.connector.unavailable")
                .font(.caption)
                .foregroundStyle(connector.available ? .primary : .secondary)
        }
        .accessibilityElement(children: .combine)
    }

    func previewSection(_ preview: DistillationValidationPreview) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Divider()
            Text("studio.distill.preview.title")
                .font(.headline)
                .accessibilityAddTraits(.isHeader)
            metricRow("studio.distill.field.teacher", "\(preview.spec.teacherID)@\(preview.spec.teacherRevision)")
            metricRow("studio.distill.field.student", "\(preview.spec.studentID)@\(preview.spec.studentRevision)")
            metricRow("studio.distill.field.tokenizer", String(preview.spec.tokenizerCompatibilityDigest.prefix(16)))
            metricRow("studio.distill.field.corpusMix", "\(preview.spec.corpusMixID) · \(preview.spec.corpusMixManifestSHA256.prefix(12))")
            metricRow("studio.distill.field.destination", preview.redactedDestination)
            metricRow("studio.distill.field.transferSize", Self.formatBinaryBytes(preview.estimatedTransferBytes))
            metricRow("studio.distill.field.launchDigest", String(preview.launchConfirmDigest.prefix(16)))
            ForEach(preview.executionSteps) { step in
                HStack(spacing: 6) {
                    Text(verbatim: "[\(step.location.rawValue)]")
                        .font(.caption.bold())
                    Text(verbatim: "\(step.name): \(step.detail)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }

    func runStatusSection(_ run: DistillationRunReceipt) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Divider()
            Text(LocalizedStringKey("studio.distill.phase." + run.phase.rawValue))
                .font(.headline)
                .accessibilityAddTraits(.isHeader)
            metricRow("studio.distill.field.runID", run.runID)
            if run.progress.totalSteps > 0 {
                ProgressView(value: Double(run.progress.step), total: Double(run.progress.totalSteps))
                LabeledContent("studio.finetune.hp.steps", value: "\(run.progress.step) / \(run.progress.totalSteps)")
            }
            if let message = run.progress.redactedMessage, !message.isEmpty {
                Text(verbatim: message).foregroundStyle(.secondary)
            }
            if let prior = run.priorCheckpointSHA256 {
                metricRow("studio.distill.field.priorCheckpoint", String(prior.prefix(16)))
            }
            if let staged = run.stagedArtifact {
                metricRow("studio.distill.field.stagedCheckpoint", "\(staged.sha256.prefix(16)) · \(Self.formatBinaryBytes(staged.byteCount))")
            }
            if let published = run.publishedCheckpointSHA256 {
                metricRow("studio.distill.field.publishedCheckpoint", String(published.prefix(16)))
            }
            runActionRow(run)
        }
    }
}

private extension DistillationRunPanelView {
    func runActionRow(_ run: DistillationRunReceipt) -> some View {
        HStack(spacing: 8) {
            if !run.isTerminalForPolling {
                Button("studio.distill.action.reconnect") {
                    Task { await model.reconnect() }
                }
                .disabled(!model.canReconnect)
                .buttonStyle(WorkspaceActionStyle())
            }
            if !run.phase.isTerminal {
                Button("studio.finetune.action.cancel", role: .destructive) {
                    Task { await model.cancelActiveRun() }
                }
                .disabled(!model.canCancel)
                .buttonStyle(WorkspaceActionStyle())
                .keyboardShortcut(".", modifiers: .command)
            }
            if model.canPull,
               let pullToken = run.pullConfirmToken,
               let bytes = run.expectedByteCount,
               let sha = run.expectedSHA256 {
                Button("studio.distill.action.pull") {
                    activeDialog = .pull(runID: run.runID, token: pullToken, byteCount: bytes, sha256: sha)
                }
                .buttonStyle(WorkspaceActionStyle(prominent: true))
            }
            if model.canPublish, let staged = run.stagedArtifact {
                Button("studio.distill.action.publish") {
                    activeDialog = .publish(
                        token: staged.publishConfirmToken,
                        receipt: staged.verifiedReceipt
                    )
                }
                .buttonStyle(WorkspaceActionStyle(prominent: true))
            }
        }
    }

    func metricRow(_ key: LocalizedStringKey, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(key).foregroundStyle(.secondary)
            Text(verbatim: value).fontWeight(.medium).textSelection(.enabled)
        }
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityElement(children: .combine)
    }

    static func launchSummary(_ preview: DistillationValidationPreview) -> String {
        let teacher = "\(preview.spec.teacherID)@\(preview.spec.teacherRevision)"
        let student = "\(preview.spec.studentID)@\(preview.spec.studentRevision)"
        let bytes = formatBinaryBytes(preview.estimatedTransferBytes)
        return "\(teacher) -> \(student) · mix \(preview.spec.corpusMixID) · \(bytes) · \(preview.redactedDestination)"
    }

    static func formatBinaryBytes(_ bytes: Int64) -> String {
        let value = Double(max(0, bytes))
        let gib = 1024.0 * 1024.0 * 1024.0
        let mib = 1024.0 * 1024.0
        if value >= gib {
            return String(format: "%.2f GiB", value / gib)
        }
        if value >= mib {
            return String(format: "%.1f MiB", value / mib)
        }
        if value >= 1024.0 {
            return String(format: "%.1f KiB", value / 1024.0)
        }
        return "\(max(0, bytes)) B"
    }
}
