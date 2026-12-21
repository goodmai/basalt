import BasaltAppCore
import BasaltCore
import SwiftUI

public struct ProWorkstationView: View {
    let store: Store<ProWorkstationState, ProWorkstationAction, ProWorkstationEffect>

    public init(store: Store<ProWorkstationState, ProWorkstationAction, ProWorkstationEffect>) {
        self.store = store
    }

    public var body: some View {
        Group {
            if store.state.canAccessWorkstation {
                workstationBody
            } else {
                ContentUnavailableView(
                    LocalizedStringKey("Pro Mode Required"),
                    systemImage: "lock.shield",
                    description: Text(LocalizedStringKey("Switch workspace mode to Pro to use Weight Surgery, Raw YAML IDE, and Audit Center."))
                )
                .accessibilityLabel(Text(LocalizedStringKey("Pro Mode Required")))
            }
        }
        .padding(18)
        .frame(minWidth: 760, minHeight: 560)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var workstationBody: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            Picker(
                LocalizedStringKey("Pro Section"),
                selection: Binding(
                    get: { store.state.selectedSection },
                    set: { store.send(.selectSection($0)) }
                )
            ) {
                ForEach(ProWorkstationSection.allCases) { section in
                    Text(LocalizedStringKey(section.titleKey)).tag(section)
                }
            }
            .labelsHidden()
            .pickerStyle(.segmented)
            .accessibilityLabel(Text(LocalizedStringKey("Pro Section")))

            if !store.state.remoteOperationsAvailable {
                Label(LocalizedStringKey("pro.preview.localOnly"), systemImage: "info.circle")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            if let problemKey = store.state.problemKey {
                Label {
                    HStack(spacing: 4) {
                        Text(LocalizedStringKey(problemKey))
                        if let detail = store.state.statusDetail { Text(verbatim: detail).monospacedDigit() }
                    }
                } icon: {
                    Image(systemName: "exclamationmark.triangle")
                }
                .font(.caption)
                .foregroundStyle(.orange)
            } else if let statusKey = store.state.statusKey {
                Label {
                    HStack(spacing: 4) {
                        Text(LocalizedStringKey(statusKey))
                        if let detail = store.state.statusDetail { Text(verbatim: detail).monospacedDigit() }
                    }
                } icon: {
                    Image(systemName: "checkmark.circle")
                }
                .font(.caption)
                .foregroundStyle(.secondary)
            }

            ScrollView {
                sectionContent
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(14)
                    .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 12))
            }
        }
    }

    private var header: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(LocalizedStringKey("Pro Mode Workstation"))
                    .font(.title3.weight(.semibold))
                Text(LocalizedStringKey("Reversible weight overlays, validated Compose YAML, and safety audit rollups."))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Text(verbatim: "LIFO \(store.state.ledger.entries.count)")
                .font(.caption.monospacedDigit())
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(.quaternary, in: .capsule)
                .accessibilityLabel(Text(LocalizedStringKey("Active overlay count")))
        }
    }

    @ViewBuilder
    private var sectionContent: some View {
        switch store.state.selectedSection {
        case .weightSurgery:
            WeightSurgerySectionView(store: store)
        case .rawCompose:
            RawComposeEditorSectionView(store: store)
        case .auditCenter:
            AuditCenterSectionView(store: store)
        }
    }
}

struct WeightSurgerySectionView: View {
    let store: Store<ProWorkstationState, ProWorkstationAction, ProWorkstationEffect>

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            draftControls
            Divider()
            stackHeader
            if store.state.ledger.entries.isEmpty {
                Text(LocalizedStringKey("No active weight overlays."))
                    .font(.callout)
                    .foregroundStyle(.secondary)
            } else {
                LazyVStack(alignment: .leading, spacing: 8) {
                    ForEach(store.state.ledger.entries.reversed()) { entry in
                        overlayRow(entry, isTop: store.state.ledger.top?.id == entry.id)
                    }
                }
            }
        }
    }

    private var draftControls: some View {
        let validation = SurgeryOverlayLedger.validate(store.state.draft)
        return VStack(alignment: .leading, spacing: 8) {
            Text(LocalizedStringKey("New Overlay Operation"))
                .font(.headline)
            HStack(spacing: 10) {
                Picker(
                    LocalizedStringKey("Operation"),
                    selection: Binding(
                        get: { store.state.draft.kind },
                        set: {
                            var next = store.state.draft
                            next.kind = $0
                            store.send(.updateDraft(next))
                        }
                    )
                ) {
                    ForEach(SurgeryOperationKind.allCases) { kind in
                        Text(LocalizedStringKey(kind.titleKey)).tag(kind)
                    }
                }
                .workspaceMenu("Operation", value: Text(LocalizedStringKey(store.state.draft.kind.titleKey)))
                .fixedSize()

                TextField(
                    LocalizedStringKey("Layer target path"),
                    text: Binding(
                        get: { store.state.draft.target },
                        set: {
                            var next = store.state.draft
                            next.target = $0
                            store.send(.updateDraft(next))
                        }
                    )
                )
                .textFieldStyle(.roundedBorder)
                .accessibilityLabel(Text(LocalizedStringKey("Layer target path")))

                TextField(
                    LocalizedStringKey("Scale"),
                    value: Binding(
                        get: { store.state.draft.scale },
                        set: {
                            var next = store.state.draft
                            next.scale = $0
                            store.send(.updateDraft(next))
                        }
                    ),
                    format: .number
                )
                .textFieldStyle(.roundedBorder)
                .monospacedDigit()
                .frame(width: 90)
                .accessibilityLabel(Text(LocalizedStringKey("Scale")))
            }
            HStack(spacing: 10) {
                TextField(
                    LocalizedStringKey("Overlay note"),
                    text: Binding(
                        get: { store.state.draft.note },
                        set: {
                            var next = store.state.draft
                            next.note = $0
                            store.send(.updateDraft(next))
                        }
                    )
                )
                .textFieldStyle(.roundedBorder)
                .accessibilityLabel(Text(LocalizedStringKey("Overlay note")))

                Button(LocalizedStringKey("Apply Overlay")) {
                    store.send(.applySurgery)
                }
                .buttonStyle(WorkspaceActionStyle(prominent: true))
                .disabled(validation != nil || !store.state.remoteOperationsAvailable || store.state.isBusy)
                .accessibilityHint(Text(LocalizedStringKey("Validates and pushes overlay onto LIFO stack")))
            }
            if let validation {
                Text(LocalizedStringKey(validation.errorKey))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var stackHeader: some View {
        HStack {
            Text(LocalizedStringKey("Overlay Stack"))
                .font(.headline)
            Spacer()
            Text(verbatim: "\(store.state.ledger.undoneEntries.count)")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text(LocalizedStringKey("Undone overlay count")))
            Button(LocalizedStringKey("Undo Top")) {
                store.send(.undoTopOverlay)
            }
            .buttonStyle(WorkspaceActionStyle())
            .disabled(!store.state.ledger.canUndo || !store.state.remoteOperationsAvailable || store.state.isBusy)
        }
    }

    private func overlayRow(_ entry: SurgeryOverlayEntry, isTop: Bool) -> some View {
        HStack(spacing: 10) {
            Text(verbatim: "#\(entry.id)")
                .font(.caption.monospacedDigit().weight(.semibold))
                .frame(width: 40, alignment: .leading)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(LocalizedStringKey(entry.kind.titleKey))
                        .font(.callout.weight(.medium))
                    Text(verbatim: entry.target)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                }
                if let kl = entry.gate.maxKL {
                    Text(verbatim: "KL \(String(format: "%.4f", kl))")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            Spacer()
            Text(LocalizedStringKey(entry.gate.status.titleKey))
                .font(.caption2.weight(.semibold))
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .background(gateColor(entry.gate.status).opacity(0.18), in: .capsule)
                .foregroundStyle(gateColor(entry.gate.status))
            Text(verbatim: String(format: "%.2f", entry.scale))
                .font(.caption.monospacedDigit())
                .frame(width: 48, alignment: .trailing)
            Button(LocalizedStringKey("Gate Check")) {
                store.send(.requestGateCheck(id: entry.id))
            }
            .buttonStyle(WorkspaceActionStyle())
            .disabled(!store.state.remoteOperationsAvailable || store.state.isBusy)
            Button(LocalizedStringKey("Undo")) {
                store.send(.undoOverlay(id: entry.id))
            }
            .buttonStyle(WorkspaceActionStyle())
            .disabled(!isTop || !store.state.remoteOperationsAvailable || store.state.isBusy)
        }
        .padding(8)
        .background(Color.secondary.opacity(0.08), in: .rect(cornerRadius: 8))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text(verbatim: "Overlay \(entry.id) \(entry.target)"))
    }

    private func gateColor(_ status: SurgeryGateStatus) -> Color {
        switch status {
        case .pending: .orange
        case .passed: .green
        case .failed: .red
        }
    }
}

struct RawComposeEditorSectionView: View {
    let store: Store<ProWorkstationState, ProWorkstationAction, ProWorkstationEffect>

    var body: some View {
        let diagnostics = store.state.compose.diagnostics
        let diff = store.state.compose.diffSummary
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                TextField(
                    LocalizedStringKey("Compose file path"),
                    text: Binding(
                        get: { store.state.compose.profilePath },
                        set: { store.send(.updateComposeProfilePath($0)) }
                    )
                )
                .textFieldStyle(.roundedBorder)
                .accessibilityLabel(Text(LocalizedStringKey("Compose file path")))
                TextField(
                    LocalizedStringKey("Model override"),
                    text: Binding(
                        get: { store.state.compose.modelName },
                        set: { store.send(.updateComposeModelName($0)) }
                    )
                )
                .textFieldStyle(.roundedBorder)
                .accessibilityLabel(Text(LocalizedStringKey("Model override")))
            }
            TextEditor(
                text: Binding(
                    get: { store.state.compose.buffer },
                    set: { store.send(.updateComposeBuffer($0)) }
                )
            )
            .font(.callout.monospaced())
            .frame(minHeight: 190)
            .padding(6)
            .background(Color(nsColor: .textBackgroundColor), in: .rect(cornerRadius: 8))
            .accessibilityLabel(Text(LocalizedStringKey("Compose YAML editor")))

            HStack(spacing: 10) {
                Text(verbatim: "+\(diff.added) -\(diff.removed) =\(diff.unchanged)")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .accessibilityLabel(Text(LocalizedStringKey("Line diff summary")))
                Spacer()
                Button(LocalizedStringKey("Revert")) {
                    store.send(.revertCompose)
                }
                .buttonStyle(WorkspaceActionStyle())
                .disabled(!store.state.compose.isDirty)
                Button(LocalizedStringKey("Apply YAML")) {
                    store.send(.applyCompose)
                }
                .buttonStyle(WorkspaceActionStyle(prominent: true))
                .disabled(store.state.compose.hasErrors || !store.state.remoteOperationsAvailable || store.state.isBusy)
            }
            if !diagnostics.isEmpty {
                Divider()
                ForEach(diagnostics) { item in
                    HStack(spacing: 8) {
                        Text(verbatim: "L\(item.line)")
                            .font(.caption.monospacedDigit().weight(.semibold))
                            .foregroundStyle(item.severity == .error ? .red : .orange)
                        Text(verbatim: item.message)
                            .font(.caption)
                            .foregroundStyle(.primary)
                    }
                    .accessibilityLabel(Text(verbatim: "Line \(item.line) \(item.message)"))
                }
            }
            Divider()
            mirrorBlock(titleKey: "CLI Mirror", value: store.state.compose.cliCommandMirror)
            mirrorBlock(titleKey: "MCP Mirror", value: store.state.compose.mcpCommandMirror)
        }
    }

    private func mirrorBlock(titleKey: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(LocalizedStringKey(titleKey))
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            Text(verbatim: value)
                .font(.caption.monospaced())
                .textSelection(.enabled)
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.secondary.opacity(0.08), in: .rect(cornerRadius: 6))
                .accessibilityLabel(Text(LocalizedStringKey(titleKey)))
        }
    }
}

struct AuditCenterSectionView: View {
    let store: Store<ProWorkstationState, ProWorkstationAction, ProWorkstationEffect>

    var body: some View {
        let summary = store.state.auditSummary
        VStack(alignment: .leading, spacing: 12) {
            rollupStrip(summary)
            filterBar
            Divider()
            if summary.groups.isEmpty {
                Text(LocalizedStringKey("No audit methods match the active filters."))
                    .font(.callout)
                    .foregroundStyle(.secondary)
            } else {
                LazyVStack(alignment: .leading, spacing: 10) {
                    ForEach(summary.groups) { group in
                        groupView(group)
                    }
                }
            }
        }
    }

    private func rollupStrip(_ summary: AuditCenterSummary) -> some View {
        HStack(spacing: 10) {
            metricBadge(titleKey: "Total", count: summary.totalCount, color: .primary)
            metricBadge(titleKey: "Passed", count: summary.passedCount, color: .green)
            metricBadge(titleKey: "Warn", count: summary.warnCount, color: .orange)
            metricBadge(titleKey: "Failed", count: summary.failedCount, color: .red)
            metricBadge(titleKey: "Unrun", count: summary.unrunCount, color: .secondary)
            Spacer()
            Text(LocalizedStringKey(summary.overallVerdict.titleKey))
                .font(.caption.weight(.semibold))
                .padding(.horizontal, 9)
                .padding(.vertical, 4)
                .background(verdictColor(summary.overallVerdict).opacity(0.18), in: .capsule)
                .foregroundStyle(verdictColor(summary.overallVerdict))
                .accessibilityLabel(Text(LocalizedStringKey("Overall audit verdict")))
        }
    }

    private var filterBar: some View {
        HStack(spacing: 10) {
            TextField(
                LocalizedStringKey("Filter audit methods"),
                text: Binding(
                    get: { store.state.auditFilter.query },
                    set: {
                        var next = store.state.auditFilter
                        next.query = $0
                        store.send(.updateAuditFilter(next))
                    }
                )
            )
            .textFieldStyle(.roundedBorder)
            .accessibilityLabel(Text(LocalizedStringKey("Filter audit methods")))

            Picker(
                LocalizedStringKey("Category"),
                selection: Binding(
                    get: { store.state.auditFilter.category },
                    set: {
                        var next = store.state.auditFilter
                        next.category = $0
                        store.send(.updateAuditFilter(next))
                    }
                )
            ) {
                Text(LocalizedStringKey("All Categories")).tag(AuditCategory?.none)
                ForEach(AuditCategory.allCases) { category in
                    Text(LocalizedStringKey(category.titleKey)).tag(AuditCategory?.some(category))
                }
            }
            .workspaceMenu("Category", value: Text(LocalizedStringKey(store.state.auditFilter.category?.titleKey ?? "All Categories")))

            Picker(
                LocalizedStringKey("Severity"),
                selection: Binding(
                    get: { store.state.auditFilter.minimumSeverity },
                    set: {
                        var next = store.state.auditFilter
                        next.minimumSeverity = $0
                        store.send(.updateAuditFilter(next))
                    }
                )
            ) {
                Text(LocalizedStringKey("All Severities")).tag(AuditSeverity?.none)
                ForEach(AuditSeverity.allCases) { severity in
                    Text(LocalizedStringKey(severity.titleKey)).tag(AuditSeverity?.some(severity))
                }
            }
            .workspaceMenu("Severity", value: Text(LocalizedStringKey(store.state.auditFilter.minimumSeverity?.titleKey ?? "All Severities")))
        }
    }

    private func groupView(_ group: AuditCategoryGroup) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(LocalizedStringKey(group.category.titleKey))
                    .font(.callout.weight(.semibold))
                Text(verbatim: "\(group.methods.count)")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                Spacer()
                Text(verbatim: "\(group.passedCount)P / \(group.warnCount)W / \(group.failedCount)F")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            ForEach(group.methods) { method in
                HStack(spacing: 8) {
                    Text(verbatim: method.id)
                        .font(.caption.monospaced())
                    Spacer()
                    Text(LocalizedStringKey(method.severity.titleKey))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    if let metric = method.metric {
                        Text(verbatim: "\(metric.key): \(String(format: "%.3f", metric.value))")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                    Text(LocalizedStringKey(method.verdict.titleKey))
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(verdictColor(method.verdict))
                        .frame(width: 56, alignment: .trailing)
                }
            }
        }
        .padding(8)
        .background(Color.secondary.opacity(0.06), in: .rect(cornerRadius: 8))
    }

    private func metricBadge(titleKey: String, count: Int, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(LocalizedStringKey(titleKey))
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(verbatim: "\(count)")
                .font(.callout.monospacedDigit().weight(.semibold))
                .foregroundStyle(color)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(Color.secondary.opacity(0.08), in: .rect(cornerRadius: 8))
    }

    private func verdictColor(_ verdict: AuditVerdict) -> Color {
        switch verdict {
        case .unrun: .secondary
        case .passed: .green
        case .warn: .orange
        case .failed: .red
        }
    }
}
