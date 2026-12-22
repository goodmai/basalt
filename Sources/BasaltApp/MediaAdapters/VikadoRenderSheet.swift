import BasaltAppCore
import BasaltCore
import Foundation
import Observation
import SwiftUI
#if canImport(AppKit)
import AppKit
#endif

@MainActor
@Observable
public final class VikadoRenderViewModel {
    public var state: VikadoRenderSheetState
    private let client: VikadoRESTClient?
    private let projectID: String
    private let projectName: String
    private let assets: [VikadoAssetRef]
    private let uploads: [VikadoAppUploadAsset]
    public var trustedManifest: VikadoTrustedManifest?
    private let onPostizHandoff: ((VikadoToPostizConsent) -> Void)?
    private var sseTask: Task<Void, Never>?
    private var operationGeneration: UInt64 = 0
    var onObserverFinished: ((String) -> Void)?

    public init(
        client: VikadoRESTClient?,
        projectID: String,
        projectName: String,
        assets: [VikadoAssetRef],
        uploads: [VikadoAppUploadAsset] = [],
        onPostizHandoff: ((VikadoToPostizConsent) -> Void)? = nil
    ) {
        self.state = VikadoRenderSheetState()
        self.client = client
        self.projectID = projectID
        self.projectName = projectName
        self.assets = assets
        self.uploads = uploads
        self.trustedManifest = nil
        self.onPostizHandoff = onPostizHandoff
    }

    public func refreshStatus() async {
        guard let client else {
            state.errorMessage = VikadoAppError.unauthorized.localizedDescription
            return
        }
        let generation = operationGeneration
        do {
            let fetched = try await client.status()
            guard operationGeneration == generation else { return }
            state.status = fetched
            state.errorMessage = nil
        } catch {
            guard operationGeneration == generation else { return }
            applyOperationError(error)
        }
    }

    public var canShareToPostiz: Bool { onPostizHandoff != nil }

    public func exportProjectLocally() {
        exportProjectLocally(
            pickDestination: Self.defaultPickExportDestination,
            writeAndRead: Self.defaultWriteAndReadExport
        )
    }

    func exportProjectLocally(
        pickDestination: (String) -> URL?,
        writeAndRead: (Data, URL) throws -> Data
    ) {
        do {
            let data = try state.prepareLocalExport(projectID: projectID, projectName: projectName, assets: assets)
            guard let targetURL = pickDestination("\(projectID).vikado.json") else { return }
            let written = try writeAndRead(data, targetURL)
            _ = state.commitVerifiedLocalExport(data: data, written: written)
        } catch {
            state.errorMessage = error.localizedDescription
        }
    }

    public func triggerRender() async {
        guard let client else {
            state.errorMessage = VikadoAppError.unauthorized.localizedDescription
            return
        }
        let generation = nextGeneration()
        sseTask?.cancel()
        sseTask = nil
        state.isSubmitting = true
        defer {
            if operationGeneration == generation { state.isSubmitting = false }
        }
        do {
            let doc = try VikadoProjectBuilder.buildProject(
                id: projectID,
                name: projectName,
                preset: state.preset,
                quality: state.quality,
                assets: assets
            )
            let req = VikadoAppRenderRequest(project: doc, assets: uploads, requestID: UUID().uuidString)
            let snapshot = try await client.submitRender(req)
            guard operationGeneration == generation else { return }
            state.activeJob = snapshot
            state.errorMessage = nil
            observeJob(id: snapshot.jobID, generation: generation)
        } catch {
            guard operationGeneration == generation else { return }
            applyOperationError(error)
        }
    }

    public func cancelActiveRender() async {
        guard let client, let jobID = state.activeJob?.jobID else { return }
        let generation = operationGeneration
        do {
            let updated = try await client.cancelJob(id: jobID)
            guard operationGeneration == generation, state.activeJob?.jobID == jobID else { return }
            state.activeJob = updated
            if updated.phase.isTerminal {
                sseTask?.cancel()
                sseTask = nil
            }
        } catch {
            guard operationGeneration == generation, state.activeJob?.jobID == jobID else { return }
            applyOperationError(error)
        }
    }

    public func confirmPostizTransfer() {
        do {
            let nowMs = Int64(Date().timeIntervalSince1970 * 1000)
            let consent = try state.buildValidatedPostizConsent(nowMs: nowMs)
            state.postizSheetPresented = false
            onPostizHandoff?(consent)
        } catch {
            state.errorMessage = error.localizedDescription
        }
    }

    public func detachObserver() {
        _ = nextGeneration()
        sseTask?.cancel()
        sseTask = nil
    }
}

private extension VikadoRenderViewModel {
    func nextGeneration() -> UInt64 {
        operationGeneration &+= 1
        return operationGeneration
    }

    func applyOperationError(_ error: any Error) {
        if let vikadoError = error as? VikadoAppError,
           case .unauthorized = vikadoError {
            clearOnAuthLoss(error)
        } else if let vikadoError = error as? VikadoAppError,
                  case .forbidden = vikadoError {
            clearOnAuthLoss(error)
        } else {
            state.errorMessage = error.localizedDescription
        }
    }

    func clearOnAuthLoss(_ error: any Error) {
        _ = nextGeneration()
        sseTask?.cancel()
        sseTask = nil
        state.isSubmitting = false
        state.status = nil
        state.activeJob = nil
        state.postizSheetPresented = false
        state.postizConfirmedByUser = false
        state.confirmedPostizConsent = nil
        state.errorMessage = error.localizedDescription
    }

    static func defaultPickExportDestination(_ suggestedName: String) -> URL? {
        #if canImport(AppKit)
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedName
        panel.allowedContentTypes = [.json]
        guard panel.runModal() == .OK else { return nil }
        return panel.url
        #else
        _ = suggestedName
        return nil
        #endif
    }

    static func defaultWriteAndReadExport(_ data: Data, to targetURL: URL) throws -> Data {
        try PosixIO.writeAtomic(data: data, to: targetURL)
        return try PosixIO.readRegularFile(path: targetURL.path, maxBytes: max(1, data.count))
    }

    func observeJob(id: String, generation: UInt64) {
        sseTask?.cancel()
        guard let client else { return }
        sseTask = Task { [weak self] in
            defer { self?.onObserverFinished?(id) }
            do {
                for try await event in client.events(id: id) {
                    guard let self, !Task.isCancelled, self.operationGeneration == generation else { break }
                    guard let existing = self.state.activeJob, existing.jobID == id, event.jobID == id else { continue }
                    self.applyEventSnapshot(existing: existing, event: event)
                    if event.phase == .verifiedDownload, existing.localDownloadReceipt == nil {
                        await self.downloadCompletedOutput(for: existing, client: client, generation: generation)
                        break
                    }
                    if event.phase.isTerminal { break }
                }
            } catch {
                guard let self, !Task.isCancelled,
                      self.operationGeneration == generation,
                      self.state.activeJob?.jobID == id else { return }
                self.applyOperationError(error)
            }
        }
    }

    func applyEventSnapshot(existing: VikadoAppJobSnapshot, event: VikadoAppProgressEvent) {
        let clamped = max(VikadoRenderSheet.safeProgress(existing.progress), VikadoRenderSheet.safeProgress(event.progress))
        state.activeJob = VikadoAppJobSnapshot(
            jobID: existing.jobID,
            owner: VikadoJobOwner(accountID: existing.accountID, sessionID: existing.sessionID, requestID: ""),
            phase: event.phase,
            progress: clamped,
            artifacts: VikadoJobArtifacts(
                uploadedArtifacts: existing.uploadedArtifacts,
                localDownloadReceipt: existing.localDownloadReceipt
            ),
            diagnostics: VikadoJobDiagnostics(
                remoteCancelSent: existing.remoteCancelSent,
                activeObserverCount: existing.activeObserverCount,
                errorCode: existing.errorCode,
                errorMessage: event.message ?? existing.errorMessage
            )
        )
    }

    func downloadCompletedOutput(
        for existing: VikadoAppJobSnapshot,
        client: VikadoRESTClient,
        generation: UInt64
    ) async {
        do {
            let downloaded = try await client.download(id: existing.jobID, trustedManifest: trustedManifest)
            guard operationGeneration == generation, state.activeJob?.jobID == existing.jobID else { return }
            guard downloaded.mp4HeaderVerified, VikadoMP4Inspector.hasValidMP4Structure(downloaded.data) else {
                throw VikadoAppError.integrityMismatch("Downloaded MP4 failed header verification.")
            }
            let actualSHA = CanonicalManifestDigest.sha256Hex(of: downloaded.data)
            guard actualSHA == downloaded.localSHA256.lowercased() else {
                throw VikadoAppError.integrityMismatch("Downloaded MP4 SHA-256 mismatch.")
            }
            let receipt = VikadoLocalDownloadReceipt(
                jobID: existing.jobID,
                byteCount: Int64(downloaded.data.count),
                localSHA256: actualSHA,
                mp4HeaderVerified: downloaded.mp4HeaderVerified,
                manifestVerification: downloaded.manifestVerification
            )
            state.activeJob = VikadoAppJobSnapshot(
                jobID: existing.jobID,
                owner: VikadoJobOwner(accountID: existing.accountID, sessionID: existing.sessionID, requestID: ""),
                phase: .completed,
                progress: 1.0,
                artifacts: VikadoJobArtifacts(
                    uploadedArtifacts: existing.uploadedArtifacts,
                    localDownloadReceipt: receipt
                ),
                diagnostics: VikadoJobDiagnostics(
                    remoteCancelSent: existing.remoteCancelSent,
                    activeObserverCount: existing.activeObserverCount,
                    errorCode: nil,
                    errorMessage: nil
                )
            )
        } catch {
            guard operationGeneration == generation, state.activeJob?.jobID == existing.jobID else { return }
            applyOperationError(error)
        }
    }
}

public struct VikadoRenderSheet: View {
    @Bindable private var viewModel: VikadoRenderViewModel
    @Environment(\.dismiss) private var dismiss

    public init(viewModel: VikadoRenderViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerSection
            statusBanner
            configurationSection
            actionRow
            progressSection
            localExportSection
            if let error = viewModel.state.errorMessage {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.red)
                    .font(.callout)
            }
        }
        .padding(20)
        .frame(minWidth: 420, idealWidth: 480)
        .task { await viewModel.refreshStatus() }
        .onDisappear { viewModel.detachObserver() }
        .sheet(isPresented: $viewModel.state.postizSheetPresented) {
            VikadoPostizHandoffModal(viewModel: viewModel)
        }
    }

    private var headerSection: some View {
        HStack {
            Text("Edit & Render in Vikado")
                .font(.title2.bold())
            Spacer()
            Button("Close") { dismiss() }
        }
    }

    @ViewBuilder
    private var statusBanner: some View {
        if let status = viewModel.state.status {
            HStack(spacing: 8) {
                Image(systemName: status.compatible ? "checkmark.seal.fill" : "exclamationmark.octagon.fill")
                    .foregroundStyle(status.compatible ? .green : .orange)
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: status.redactedHost)
                        .font(.callout.monospaced())
                    Text(status.compatible ? "Compatible (v0.1.0 / schema v1)" : (status.incompatibleReason ?? "Unavailable"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        } else {
            ProgressView("Checking Vikado server…")
                .controlSize(.small)
        }
    }

    private var configurationSection: some View {
        Form {
            Picker("Preset", selection: $viewModel.state.preset) {
                ForEach(VikadoRenderPreset.allCases, id: \.self) { preset in
                    Text(verbatim: preset.rawValue).tag(preset)
                }
            }
            Picker("Quality", selection: $viewModel.state.quality) {
                ForEach(VikadoRenderQuality.allCases, id: \.self) { quality in
                    Text(verbatim: quality.rawValue).tag(quality)
                }
            }
        }
        .formStyle(.grouped)
    }

    private var actionRow: some View {
        HStack(spacing: 12) {
            Button("Export .vikado.json Locally") {
                viewModel.exportProjectLocally()
            }
            .buttonStyle(.bordered)

            Button("Render in Vikado") {
                Task { await viewModel.triggerRender() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(viewModel.state.isSubmitting || viewModel.state.status?.compatible != true)

            if let job = viewModel.state.activeJob, !job.phase.isTerminal {
                Button("Cancel Render", role: .destructive) {
                    Task { await viewModel.cancelActiveRender() }
                }
            }
        }
    }

    @ViewBuilder
    private var progressSection: some View {
        if let job = viewModel.state.activeJob {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(verbatim: "Job \(job.jobID) · \(job.phase.rawValue)")
                        .font(.callout.monospaced())
                    Spacer()
                    Text(verbatim: "\(Self.safePercent(job.progress))%")
                        .font(.callout.monospacedDigit())
                }
                ProgressView(value: Self.safeProgress(job.progress))
                if let receipt = job.localDownloadReceipt {
                    Label(
                        receipt.isReferenceVerified
                            ? "MP4 verified against trusted manifest"
                            : "Local MP4 verified (server manifest not provided)",
                        systemImage: receipt.isReferenceVerified ? "checkmark.shield.fill" : "checkmark.circle"
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    if viewModel.canShareToPostiz {
                        Button("Share to Postiz…") {
                            viewModel.state.postizConfirmedByUser = false
                            viewModel.state.postizSheetPresented = true
                        }
                        .buttonStyle(.bordered)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var localExportSection: some View {
        if let sha = viewModel.state.localExportSHA256 {
            LabeledContent("Local Export SHA-256") {
                Text(verbatim: String(sha.prefix(16)))
                    .font(.caption.monospaced())
            }
        }
    }

    nonisolated static func safeProgress(_ raw: Double) -> Double {
        raw.isFinite ? min(max(raw, 0.0), 1.0) : 0.0
    }

    nonisolated static func safePercent(_ raw: Double) -> Int {
        Int((safeProgress(raw) * 100.0).rounded())
    }
}

private struct VikadoPostizHandoffModal: View {
    @Bindable var viewModel: VikadoRenderViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Confirm Postiz Transfer")
                .font(.title3.bold())
            if let receipt = viewModel.state.activeJob?.localDownloadReceipt {
                LabeledContent("Vikado Job") { Text(verbatim: receipt.jobID).font(.callout.monospaced()) }
                LabeledContent("Artifact SHA-256") { Text(verbatim: String(receipt.localSHA256.prefix(24))).font(.caption.monospaced()) }
            }
            TextField("Postiz Integration IDs (comma-separated)", text: $viewModel.state.postizIntegrationsText)
                .textFieldStyle(.roundedBorder)
            Picker("Publish Mode", selection: $viewModel.state.postizMode) {
                ForEach(VikadoPostizMode.allCases, id: \.self) { mode in
                    Text(verbatim: mode.rawValue).tag(mode)
                }
            }
            Toggle("I explicitly authorize transferring this verified MP4 to Postiz", isOn: $viewModel.state.postizConfirmedByUser)
            HStack {
                Button("Cancel") { viewModel.state.postizSheetPresented = false }
                Spacer()
                Button("Confirm Handoff") {
                    viewModel.confirmPostizTransfer()
                }
                .buttonStyle(.borderedProminent)
                .disabled(!viewModel.state.postizConfirmedByUser || viewModel.state.postizIntegrationsText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(20)
        .frame(minWidth: 380)
    }
}
