import BasaltAppCore
import BasaltCore
import SwiftUI

public struct ProWorkstationView: View {
    let store: Store<ProWorkstationState, ProWorkstationAction, ProWorkstationEffect>
    private let model: AppModel?

    public init(store: Store<ProWorkstationState, ProWorkstationAction, ProWorkstationEffect>, model: AppModel? = nil) {
        self.store = store
        self.model = model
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

            if !store.state.remoteOperationsAvailable && store.state.selectedSection == .weightSurgery {
                Label(LocalizedStringKey("pro.preview.localOnly"), systemImage: "info.circle")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            if let problemKey = store.state.problemKey, store.state.selectedSection == .weightSurgery {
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
            } else if let statusKey = store.state.statusKey, store.state.selectedSection == .weightSurgery {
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
                Text(LocalizedStringKey("pro.workstation.summary"))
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
        case .observability:
            SessionEndpointLoader(model: model) { endpoint in
                ProObservabilityPanelHost(endpoint: endpoint)
                    .id(endpoint)
            }
        case .rawCompose:
            if let model, model.studioStores.proWorkstation === store {
                ComposeYAMLPanel(store: model.studioStores.composeBuilder, model: model, workstation: true)
            } else {
                Text("Engine is not connected")
            }
        case .auditCenter:
            VStack(alignment: .leading, spacing: 14) {
                AuditCenterSectionView(store: store, model: model)
                Divider()
                SessionEndpointLoader(model: model) { endpoint in
                    AuditCenterEndpointHost(
                        endpoint: endpoint,
                        modelID: model?.model ?? ""
                    )
                }
            }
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

struct AuditCenterSectionView: View {
    let store: Store<ProWorkstationState, ProWorkstationAction, ProWorkstationEffect>
    let model: AppModel?
    @State private var display = AuditInventoryDisplay()
    @State private var refresh: UInt64 = 0

    init(store: Store<ProWorkstationState, ProWorkstationAction, ProWorkstationEffect>, model: AppModel?) {
        self.store = store
        self.model = model
    }

    private var request: AuditInventoryDisplay.Request? {
        guard let model, case .ready = model.engine.phase,
              store.state.canAccessWorkstation, store.state.selectedSection == .auditCenter,
              let session = model.studioStores.localStudio.state.scope else { return nil }
        return .init(
            session: session, model: model.model,
            loaded: model.library.state.models.first(where: \.isLoaded), refresh: refresh
        )
    }

    var body: some View {
        let target = request
        VStack(alignment: .leading, spacing: 12) {
            if let target {
                if let reply = display.visible(for: target) {
                    content(reply)
                } else {
                    ProgressView("Loading…")
                }
            } else if let model, case .ready = model.engine.phase {
                if model.checkingStudioAccess {
                    ProgressView("Loading…")
                } else {
                    Text("Admin access required")
                }
            } else {
                Text("Engine is not connected")
            }
        }
        .task(id: target) {
            guard !Task.isCancelled, target == request else { return }
            let generation = display.begin(target)
            guard let target, let model else { return }
            let reply = await model.supervisor.auditInventory(for: target.session)
            guard !Task.isCancelled else { return }
            display.finish(reply, generation: generation, current: request)
        }
        .onDisappear { _ = display.begin(nil) }
    }

    @ViewBuilder private func content(_ reply: AuditInventoryReply) -> some View {
        switch reply {
        case .success(let inventory):
            HStack {
                Text("pro.audit.readOnly").font(.headline)
                Spacer()
                Button("Refresh", systemImage: "arrow.clockwise") { refresh &+= 1 }
            }
            Text("pro.audit.limits")
            AuditInventoryContract(inventory: inventory)
            filterBar
            AuditInventoryMethods(inventory: inventory, filter: store.state.auditFilter)
        case .failure(let failure):
            switch failure {
            case .access: Text("Admin access required")
            case .incompatible: Text("pro.audit.incompatible")
            case .unavailable: Text("pro.audit.unavailable")
            }
            Button("Retry") { refresh &+= 1 }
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
}
