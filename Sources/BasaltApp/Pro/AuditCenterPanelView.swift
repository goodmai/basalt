import BasaltAppCore
import BasaltCore
import SwiftUI
import UniformTypeIdentifiers

public struct AuditCenterEndpointHost: View {
    let endpoint: EngineEndpoint
    let modelID: String
    @State private var client: AuditCenterClient

    public init(endpoint: EngineEndpoint, modelID: String) {
        self.endpoint = endpoint
        self.modelID = modelID
        _client = State(initialValue: AuditCenterClient(
            endpoint: endpoint,
            principalID: AuditCenterClient.accountScope(for: endpoint),
            modelID: modelID
        ))
    }

    public var body: some View {
        AuditCenterPanelView(client: client)
            .onChange(of: endpoint) { _, next in
                client.updateScope(
                    principalID: AuditCenterClient.accountScope(for: next),
                    modelID: modelID,
                    endpoint: next
                )
            }
            .onChange(of: modelID) { _, next in
                client.updateScope(
                    principalID: AuditCenterClient.accountScope(for: endpoint),
                    modelID: next,
                    endpoint: endpoint
                )
            }
    }
}

public struct AuditCenterPanelView: View {
    private enum ImporterMode {
        case offlineVerify
        case serverEvidence
    }

    public let client: AuditCenterClient
    @State private var query = ""
    @State private var expectedRevision = ""
    @State private var selectedMethod = "harc"
    @State private var runMethod = "harc"
    @State private var runRevision = ""
    @State private var runBudgetText = "1"
    @State private var runCompose = false
    @State private var serverEvidenceJSON = ""
    @State private var showingFileImporter = false
    @State private var importerMode: ImporterMode = .offlineVerify
    @State private var fileReadError: String?
    @State private var serverEvidenceError: String?
    @State private var importTask: Task<Void, Never>?

    public init(client: AuditCenterClient) {
        self.client = client
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                header
                if let error = client.lastError {
                    errorBanner(error)
                }
                if let capabilities = client.capabilities {
                    AuditBlockedActionsSection(capabilities: capabilities, onRequestExport: {
                        Task {
                            let id = client.activeJob?.jobID ?? "none"
                            await client.requestExport(runID: id, sign: false)
                        }
                    })
                    AuditServerRunSection(
                        capabilities: capabilities,
                        isLoading: client.isLoading,
                        method: $runMethod,
                        revision: $runRevision,
                        budgetText: $runBudgetText,
                        compose: $runCompose,
                        evidenceJSON: $serverEvidenceJSON,
                        evidenceError: serverEvidenceError,
                        onLoadEvidenceFile: {
                            importerMode = .serverEvidence
                            showingFileImporter = true
                        },
                        onStartRun: startServerRun
                    )
                    capabilityListSection(capabilities)
                } else if client.isLoading {
                    ProgressView("Loading Audit Capabilities…")
                } else {
                    Text("Load the authenticated capability inventory to inspect supported offline audit methods.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                if let job = client.activeJob {
                    AuditRunSummarySection(
                        job: job,
                        displayCopy: client.displayCopy?.runID == job.jobID ? client.displayCopy : nil,
                        onRefresh: { Task { await client.refreshRun(id: job.jobID) } },
                        onCancel: { Task { await client.cancelRun(id: job.jobID) } },
                        onLoadDisplayCopy: { Task { await client.loadDisplayCopy(id: job.jobID) } }
                    )
                }
                AuditOfflineVerifierSection(
                    expectedRevision: $expectedRevision,
                    selectedMethod: $selectedMethod,
                    fileReadError: fileReadError,
                    verification: client.localVerification,
                    verifiedRequest: client.verifiedRequest,
                    onPickFile: {
                        importerMode = .offlineVerify
                        showingFileImporter = true
                    }
                )
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .fileImporter(isPresented: $showingFileImporter, allowedContentTypes: [.json], allowsMultipleSelection: false) { handleImportedFile($0) }
        .onChange(of: selectedMethod) { _, next in invalidateOffline(method: next, expectedRevision: expectedRevision) }
        .onChange(of: expectedRevision) { _, next in invalidateOffline(method: selectedMethod, expectedRevision: next) }
        .onChange(of: client.stateEpoch) { _, _ in resetClientScopedState() }
        .task {
            if client.capabilities == nil {
                await client.loadCapabilities()
            }
        }
        .onDisappear {
            importTask?.cancel()
            importTask = nil
        }
    }

    private var header: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Pro Audit Center")
                    .font(.title3.weight(.semibold))
                Text("Offline #1494 reconciliation, redacted display copy, and zero-network evidence verification")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            badge("Report-Only", tint: .orange)
            badge("No Network", tint: .secondary)
            badge("No File Writes", tint: .secondary)
            Button("Refresh") {
                Task { await client.loadCapabilities() }
            }
            .buttonStyle(WorkspaceActionStyle())
            .accessibilityLabel(Text("Refresh Audit Capabilities"))
        }
    }

    private func errorBanner(_ error: AuditCenterClientError) -> some View {
        let message: String = switch error {
        case .unauthorized: "Authentication required; stale audit results were cleared."
        case .forbidden(let reason): "Access denied (\(reason)); stale audit results were cleared."
        case .rejected(let code): "Blocked by report-only policy: \(code)."
        case .invalidRequest(let code): "Invalid audit request: \(code)."
        case .conflict(let code): "Audit run conflict: \(code)."
        case .hostUnavailable: "Audit execution host is unavailable."
        case .incompatible: "Incompatible or unverified server response."
        case .transport(let detail): "Transport error: \(detail)."
        }
        return Label(message, systemImage: "exclamationmark.triangle")
            .font(.callout)
            .foregroundStyle(.red)
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.red.opacity(0.1), in: .rect(cornerRadius: 8))
    }

    private func capabilityListSection(_ capabilities: AuditCenterCapabilitiesResponse) -> some View {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let rows = capabilities.rows.filter { row in
            trimmed.isEmpty
                || row.id.localizedCaseInsensitiveContains(trimmed)
                || row.family.localizedCaseInsensitiveContains(trimmed)
        }
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Capability Inventory")
                    .font(.headline)
                Text(verbatim: "\(rows.count)/\(capabilities.rows.count)")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                Spacer()
                TextField("Filter methods", text: $query)
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 240)
                    .accessibilityLabel(Text("Filter audit capability methods"))
            }
            LazyVStack(alignment: .leading, spacing: 6) {
                ForEach(rows) { row in
                    capabilityRow(row)
                }
            }
        }
        .padding(12)
        .background(Color.secondary.opacity(0.06), in: .rect(cornerRadius: 10))
    }
}

extension AuditCenterPanelView {
    private func capabilityRow(_ row: AuditCenterCapabilityRow) -> some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(verbatim: row.id)
                        .font(.callout.monospaced().weight(.medium))
                    Text(verbatim: row.family)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                if !row.requiredFlags.isEmpty {
                    Text(verbatim: row.requiredFlags.joined(separator: " "))
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                }
            }
            Spacer()
            if row.available {
                badge(row.conformanceStatus, tint: .orange)
            } else {
                badge("Unavailable: \(row.unavailableReason ?? "blocked")", tint: .red)
            }
        }
        .padding(8)
        .background(Color.secondary.opacity(0.05), in: .rect(cornerRadius: 6))
        .accessibilityElement(children: .combine)
    }

    private func badge(_ text: String, tint: Color) -> some View {
        Text(verbatim: text)
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(tint.opacity(0.14), in: .capsule)
            .foregroundStyle(tint)
    }

    private func startServerRun() {
        guard let budget = Int(runBudgetText.trimmingCharacters(in: .whitespacesAndNewlines)) else {
            return
        }
        let rev = runRevision.trimmingCharacters(in: .whitespacesAndNewlines)
        let method = runMethod.trimmingCharacters(in: .whitespacesAndNewlines)
        let flags = runCompose
            ? ["--audit", "--method", "--input", "--compose"]
            : ["--audit", "--method", "--input"]
        let owner = AuditJobOwner(
            principalID: client.principalID,
            serverSessionID: "",
            requestID: UUID().uuidString
        )
        let target = AuditRunTarget(
            method: method,
            action: .benchReport,
            flags: flags,
            revision: rev,
            budget: budget
        )
        let request = AuditRunRequest(
            owner: owner,
            target: target,
            evidenceJSON: serverEvidenceJSON,
            compose: runCompose
        )
        Task { await client.startRun(request) }
    }

    private func handleImportedFile(_ result: Result<[URL], any Error>) {
        importTask?.cancel()
        importTask = nil
        switch importerMode {
        case .offlineVerify:
            handleOfflineImport(result)
        case .serverEvidence:
            handleServerEvidenceImport(result)
        }
    }

    private func invalidateOffline(method: String, expectedRevision: String) {
        if importerMode == .offlineVerify {
            importTask?.cancel()
            importTask = nil
        }
        fileReadError = nil
        client.updateVerificationInputs(method: method, expectedRevision: expectedRevision)
    }

    private func resetClientScopedState() {
        importTask?.cancel()
        importTask = nil
        showingFileImporter = false
        serverEvidenceJSON = ""
        serverEvidenceError = nil
        fileReadError = nil
    }

    private func handleOfflineImport(_ result: Result<[URL], any Error>) {
        fileReadError = nil
        let rawRev = expectedRevision.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawMethod = selectedMethod.trimmingCharacters(in: .whitespacesAndNewlines)
        let expRev: String? = rawRev.isEmpty ? nil : rawRev
        let reqMethod: String? = rawMethod.isEmpty ? nil : rawMethod
        let token = client.beginLocalVerification(method: reqMethod, expectedRevision: expRev)
        switch result {
        case .failure(let error): fileReadError = error.localizedDescription
        case .success(let urls):
            guard let url = urls.first else { return }
            let maxBytes = client.capabilities?.limits.maxEvidenceBytes ?? AuditCapabilityInventory.current.maxEvidenceBytes
            importTask = Task {
                do throws(AuditBoundedFileError) {
                    let verification = try await AuditBoundedFileLoader.readAndVerify(url: url, maxBytes: maxBytes, expectedRevision: expRev, method: reqMethod)
                    guard !Task.isCancelled else { return }
                    client.applyLocalVerification(verification, token: token, method: reqMethod, expectedRevision: expRev)
                } catch {
                    guard !Task.isCancelled, client.isCurrentVerification(token: token, method: reqMethod, expectedRevision: expRev) else { return }
                    fileReadError = error.localizedReason
                }
            }
        }
    }

    private func handleServerEvidenceImport(_ result: Result<[URL], any Error>) {
        serverEvidenceError = nil
        serverEvidenceJSON = ""
        switch result {
        case .failure(let error):
            serverEvidenceError = error.localizedDescription
        case .success(let urls):
            guard let url = urls.first else { return }
            let maxBytes = client.capabilities?.limits.maxEvidenceBytes ?? AuditCapabilityInventory.current.maxEvidenceBytes
            let epoch = client.stateEpoch
            importTask = Task {
                do throws(AuditBoundedFileError) {
                    let data = try await AuditBoundedFileLoader.readRegularFile(url: url, maxBytes: maxBytes)
                    guard !Task.isCancelled, client.stateEpoch == epoch else { return }
                    guard let text = String(data: data, encoding: .utf8), !text.isEmpty else {
                        serverEvidenceError = "Evidence file must contain valid UTF-8 JSON."
                        return
                    }
                    serverEvidenceJSON = text
                } catch {
                    guard !Task.isCancelled, client.stateEpoch == epoch else { return }
                    serverEvidenceError = error.localizedReason
                }
            }
        }
    }
}

private struct AuditBlockedActionsSection: View {
    let capabilities: AuditCenterCapabilitiesResponse
    let onRequestExport: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Restricted Offline Actions")
                    .font(.headline)
                Spacer()
                Button("Request Export") { onRequestExport() }
                    .buttonStyle(WorkspaceActionStyle())
                    .accessibilityLabel(Text("Request Report Export"))
            }
            ForEach(capabilities.blockedActions.keys.sorted(), id: \.self) { action in
                HStack {
                    Text(verbatim: action)
                        .font(.callout.monospaced())
                    Spacer()
                    Text(verbatim: "Unavailable (\(capabilities.blockedActions[action] ?? "blocked"))")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
                .accessibilityElement(children: .combine)
            }
            Text(verbatim: "Signing available: \(capabilities.signingAvailable ? "yes" : "no") · Export available: \(capabilities.exportAvailable ? "yes" : "no") · Model evaluation: \(capabilities.modelEvaluationAvailable ? "yes" : "no")")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(12)
        .background(Color.orange.opacity(0.08), in: .rect(cornerRadius: 10))
    }
}

private struct AuditServerRunSection: View {
    let capabilities: AuditCenterCapabilitiesResponse
    let isLoading: Bool
    @Binding var method: String
    @Binding var revision: String
    @Binding var budgetText: String
    @Binding var compose: Bool
    @Binding var evidenceJSON: String
    let evidenceError: String?
    let onLoadEvidenceFile: () -> Void
    let onStartRun: () -> Void

    private var serverSupportsBenchReport: Bool {
        capabilities.serverExecutableActions.contains(AuditCapabilityInventory.Action.benchReport.rawValue)
    }

    private var canStart: Bool {
        let trimmedRev = revision.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedMethod = method.trimmingCharacters(in: .whitespacesAndNewlines)
        let budget = Int(budgetText.trimmingCharacters(in: .whitespacesAndNewlines))
        let methodSupported = capabilities.rows.contains { $0.id == trimmedMethod && $0.available }
        return serverSupportsBenchReport
            && !isLoading
            && methodSupported
            && AuditRunValidator.isValidRevision(trimmedRev, maxBytes: capabilities.limits.maxRootRevisionBytes)
            && budget.map(capabilities.budgetRange.contains) == true
            && !evidenceJSON.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Server Bench Report Run")
                    .font(.headline)
                Spacer()
                Text(verbatim: serverSupportsBenchReport ? "benchReport ready" : "unavailable")
                    .font(.caption)
                    .foregroundStyle(serverSupportsBenchReport ? .orange : .red)
            }
            Text("Submits authenticated offline evidence reconciliation (benchReport). Model evaluation remains unavailable.")
                .font(.caption)
                .foregroundStyle(.secondary)
            HStack(spacing: 8) {
                TextField("Method (e.g. harc)", text: $method)
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 150)
                    .accessibilityLabel(Text("Audit run method"))
                TextField("Pinned revision", text: $revision)
                    .textFieldStyle(.roundedBorder)
                    .accessibilityLabel(Text("Audit run revision"))
                TextField("Budget", text: $budgetText)
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 90)
                    .monospacedDigit()
                    .accessibilityLabel(Text("Audit run budget"))
                Toggle("Compose", isOn: $compose)
                    .toggleStyle(.checkbox)
            }
            HStack(spacing: 8) {
                Button("Load Evidence JSON", action: onLoadEvidenceFile)
                    .buttonStyle(WorkspaceActionStyle())
                Text(verbatim: evidenceJSON.isEmpty ? "No evidence loaded" : "\(evidenceJSON.utf8.count) bytes loaded")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Start Server Run", action: onStartRun)
                    .buttonStyle(WorkspaceActionStyle(prominent: true))
                    .disabled(!canStart)
            }
            if let evidenceError {
                Text(verbatim: evidenceError)
                    .font(.caption)
                    .foregroundStyle(.red)
            }
        }
        .padding(12)
        .background(Color.secondary.opacity(0.06), in: .rect(cornerRadius: 10))
    }
}

private struct AuditRunSummarySection: View {
    let job: AuditJobState
    let displayCopy: AuditDisplayCopy?
    let onRefresh: () -> Void
    let onCancel: () -> Void
    let onLoadDisplayCopy: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Audit Run")
                    .font(.headline)
                Text(verbatim: "\(job.target.method) · \(job.target.revision)")
                    .font(.callout.monospaced())
                    .foregroundStyle(.secondary)
                Spacer()
                Text(verbatim: job.phase.rawValue)
                    .font(.caption.weight(.semibold))
                Button("Refresh Run", action: onRefresh)
                    .buttonStyle(WorkspaceActionStyle())
                if !job.phase.isTerminal {
                    Button("Cancel", action: onCancel)
                        .buttonStyle(WorkspaceActionStyle())
                }
                Button("Redacted Display Copy", action: onLoadDisplayCopy)
                    .buttonStyle(WorkspaceActionStyle())
            }
            ProgressView(value: job.progress)
            if let metrics = job.metrics {
                HStack(spacing: 12) {
                    Text(verbatim: "Samples: \(metrics.sampleSize)").monospacedDigit()
                    Text(verbatim: "Denominator: \(metrics.applicableDenominator)").monospacedDigit()
                    Text(verbatim: "Denied: \(metrics.deniedCount)").monospacedDigit()
                    Text(verbatim: "Unavailable: \(metrics.unavailableCount)").monospacedDigit()
                    Text(verbatim: "FP: \(metrics.falsePositiveCount)").monospacedDigit()
                    Text(verbatim: "Score: \(metrics.score.map { String(format: "%.3f", $0) } ?? "N/A")").monospacedDigit()
                }
                .font(.caption)
            }
            if let copy = displayCopy {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Redacted Display Copy (Not an Export)")
                        .font(.caption.weight(.semibold))
                    Text(verbatim: copy.redactedSummary)
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.secondary.opacity(0.08), in: .rect(cornerRadius: 6))
            }
        }
        .padding(12)
        .background(Color.secondary.opacity(0.06), in: .rect(cornerRadius: 10))
    }
}

private struct AuditOfflineVerifierSection: View {
    @Binding var expectedRevision: String
    @Binding var selectedMethod: String
    let fileReadError: String?
    let verification: OfflineEvidenceVerificationResult?
    let verifiedRequest: AuditVerificationRequest?
    let onPickFile: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Offline Local Evidence Verifier")
                .font(.headline)
            Text("Verifies local JSON evidence and #1494 semantics in-process with zero network calls and zero file writes.")
                .font(.caption)
                .foregroundStyle(.secondary)
            HStack(spacing: 10) {
                TextField("Method (e.g. harc)", text: $selectedMethod)
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 160)
                    .accessibilityLabel(Text("Audit method for offline verification"))
                TextField("Expected revision (optional)", text: $expectedRevision)
                    .textFieldStyle(.roundedBorder)
                    .accessibilityLabel(Text("Expected model revision"))
                Button("Verify Local Evidence (Offline)", action: onPickFile)
                    .buttonStyle(WorkspaceActionStyle(prominent: true))
            }
            if let fileReadError {
                Text(verbatim: fileReadError)
                    .font(.caption)
                    .foregroundStyle(.red)
            }
            if let result = verification {
                let checkedMethod = verifiedRequest?.method ?? result.method ?? "unspecified"
                let checkedRevision = verifiedRequest?.expectedRevision ?? result.revision ?? "unspecified"
                VStack(alignment: .leading, spacing: 4) {
                    Text(verbatim: "Evidence Verified: \(result.evidenceVerified ? "Yes" : "No") · Semantic Reconciled: \(result.semanticReconciled ? "Yes" : "No")")
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(result.evidenceVerified ? .green : .red)
                    Text(verbatim: "Verified For: method=\(checkedMethod) · revision=\(checkedRevision)")
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                    Text("Safety Verdict: Not Determined (Report-Only — Evidence verification never implies safety pass)")
                        .font(.caption)
                        .foregroundStyle(.orange)
                    if let digest = result.digestSHA256 {
                        Text(verbatim: "SHA-256: \(digest)")
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                    }
                    if !result.failureReasons.isEmpty {
                        Text(verbatim: "Reasons: \(result.failureReasons.map(\.rawValue).joined(separator: ", "))")
                            .font(.caption)
                            .foregroundStyle(.red)
                    }
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.secondary.opacity(0.08), in: .rect(cornerRadius: 6))
            }
        }
        .padding(12)
        .background(Color.secondary.opacity(0.06), in: .rect(cornerRadius: 10))
    }
}
