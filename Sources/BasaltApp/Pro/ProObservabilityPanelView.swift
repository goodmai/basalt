import AppKit
import BasaltAppCore
import BasaltCore
import SwiftUI

public struct RedactedRoutingRibbonView: View {
    let feed: TokenRoutingRibbonFeed
    @State private var selectedSampleID: String?

    public init(feed: TokenRoutingRibbonFeed) {
        self.feed = feed
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            header
            if !feed.available {
                Label {
                    Text(LocalizedStringKey("pro.observability.ribbon.unavailable"))
                } icon: {
                    Image(systemName: "waveform.path.ecg.rectangle")
                }
                .font(.caption)
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text(LocalizedStringKey("pro.observability.ribbon.unavailable")))
            } else if feed.samples.isEmpty {
                Text(LocalizedStringKey("pro.observability.ribbon.empty"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                sampleStrip
                if let picked = selectedSample {
                    sampleDetail(picked)
                }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text(LocalizedStringKey("pro.observability.ribbon.title")))
    }

    private var header: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) {
                titleRow
                Spacer()
                metadataBadges
            }
            VStack(alignment: .leading, spacing: 4) {
                titleRow
                metadataBadges
            }
        }
    }

    private var titleRow: some View {
        Text(LocalizedStringKey("pro.observability.ribbon.title"))
            .font(.headline)
    }

    private var metadataBadges: some View {
        HStack(spacing: 6) {
            Text(verbatim: "gen \(feed.modelGeneration) · int \(feed.intervalID)")
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
            if feed.droppedOverflowCount > 0 {
                Text(verbatim: "-\(feed.droppedOverflowCount)")
                    .font(.caption2.monospacedDigit())
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(.orange.opacity(0.18), in: .capsule)
                    .accessibilityLabel(Text(LocalizedStringKey("pro.observability.ribbon.overflow")))
                    .accessibilityValue(Text(verbatim: "\(feed.droppedOverflowCount)"))
            }
        }
    }

    private var sampleStrip: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(feed.samples) { sample in
                    let isSelected = selectedSample?.id == sample.id
                    let primaryExpert = sample.activeExpertIDs.first ?? 0
                    Button {
                        selectedSampleID = sample.id
                    } label: {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(verbatim: "S\(sample.step)·L\(sample.layer)")
                                .font(.caption2.monospacedDigit().weight(.semibold))
                            Text(verbatim: "E\(primaryExpert)")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(
                            ObservatoryProjection.expertColor(primaryExpert).opacity(0.22),
                            in: .rect(cornerRadius: 6)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 6)
                                .stroke(isSelected ? Color.primary : Color.clear, lineWidth: 1.5)
                        )
                    }
                    .buttonStyle(.plain)
                    .focusable()
                    .accessibilityLabel(Text(verbatim: "Step \(sample.step), Layer \(sample.layer)"))
                    .accessibilityValue(Text(verbatim: "Experts \(sample.activeExpertIDs.map(String.init).joined(separator: ", "))"))
                    .accessibilityAddTraits(isSelected ? .isSelected : [])
                }
            }
            .padding(.vertical, 2)
        }
        .onKeyPress(.leftArrow) {
            moveSelection(delta: -1)
            return .handled
        }
        .onKeyPress(.rightArrow) {
            moveSelection(delta: 1)
            return .handled
        }
    }

    private func sampleDetail(_ sample: RedactedRoutingSample) -> some View {
        let experts = sample.activeExpertIDs.map { "#\($0)" }.joined(separator: ", ")
        let buckets = (sample.expertLoadBuckets ?? []).map { String(format: "%.1f", $0) }.joined(separator: ", ")
        return VStack(alignment: .leading, spacing: 4) {
            Text(verbatim: "L\(sample.layer) · S\(sample.step) · [\(experts)]")
                .font(.caption.monospacedDigit())
            if !buckets.isEmpty {
                Text(verbatim: "buckets [\(buckets)]")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
    }

    private var selectedSample: RedactedRoutingSample? {
        feed.samples.first { $0.id == selectedSampleID } ?? feed.samples.last
    }

    private func moveSelection(delta: Int) {
        guard !feed.samples.isEmpty else { return }
        let currentIndex = feed.samples.firstIndex { $0.id == selectedSample?.id } ?? 0
        let nextIndex = min(max(currentIndex + delta, 0), feed.samples.count - 1)
        selectedSampleID = feed.samples[nextIndex].id
    }
}

public struct ProObservabilityPanelHost: View {
    @State private var viewModel: ProObservabilityViewModel

    public init(endpoint: EngineEndpoint) {
        _viewModel = State(initialValue: ProObservabilityViewModel(client: .http(endpoint)))
    }

    public var body: some View {
        ProObservabilityPanelView(viewModel: viewModel)
            .task {
                if viewModel.state.snapshot == nil && !viewModel.state.isBusy {
                    await viewModel.refreshSnapshot()
                }
            }
    }
}

public struct ProObservabilityPanelView: View {
    let viewModel: ProObservabilityViewModel

    public init(viewModel: ProObservabilityViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        Group {
            if viewModel.state.permissionDenied {
                ContentUnavailableView(
                    LocalizedStringKey("pro.observability.permission_denied.title"),
                    systemImage: "lock.shield",
                    description: Text(LocalizedStringKey("pro.observability.permission_denied.description"))
                )
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        headerSection
                        statusBanner
                        countersSection
                        RedactedRoutingRibbonView(feed: viewModel.state.routingFeed)
                            .padding(12)
                            .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 10))
                        ProObservabilitySurgerySectionView(viewModel: viewModel)
                        cliMirrorSection
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
        .padding(14)
        .background(Color(nsColor: .windowBackgroundColor))
        .onDisappear { viewModel.disconnectStream() }
    }

    private var headerSection: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                modelIdentityBlock
                Spacer()
                streamControls
            }
            VStack(alignment: .leading, spacing: 8) {
                modelIdentityBlock
                streamControls
            }
        }
    }

    private var modelIdentityBlock: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(LocalizedStringKey("pro.observability.title"))
                .font(.title3.weight(.semibold))
            if let snap = viewModel.state.snapshot {
                Text(verbatim: "\(snap.modelID) · gen \(snap.modelGeneration) · int \(snap.intervalID)")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            } else {
                Text(LocalizedStringKey("pro.observability.disconnected"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var streamControls: some View {
        HStack(spacing: 8) {
            Button(LocalizedStringKey("pro.observability.refresh")) {
                Task { await viewModel.refreshSnapshot() }
            }
            .buttonStyle(WorkspaceActionStyle())
            .disabled(viewModel.state.isBusy)

            Button(LocalizedStringKey(viewModel.state.isConnected ? "pro.observability.disconnect" : "pro.observability.connect")) {
                if viewModel.state.isConnected {
                    viewModel.disconnectStream()
                } else {
                    viewModel.connectStream()
                }
            }
            .buttonStyle(WorkspaceActionStyle(prominent: !viewModel.state.isConnected))
        }
    }

    @ViewBuilder
    private var statusBanner: some View {
        if let errorKey = viewModel.state.errorKey {
            Label {
                HStack(spacing: 6) {
                    Text(LocalizedStringKey(errorKey))
                    if let detail = viewModel.state.errorDetail {
                        Text(verbatim: detail).monospacedDigit()
                    }
                }
            } icon: {
                Image(systemName: "exclamationmark.triangle")
            }
            .font(.caption)
            .foregroundStyle(.orange)
        } else if let statusKey = viewModel.state.statusKey {
            Label(LocalizedStringKey(statusKey), systemImage: "checkmark.circle")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    private var countersSection: some View {
        let counters = viewModel.state.snapshot?.counters ?? []
        return VStack(alignment: .leading, spacing: 8) {
            Text(LocalizedStringKey("pro.observability.counters.title"))
                .font(.headline)
            if counters.isEmpty {
                Text(LocalizedStringKey("pro.observability.counters.empty"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 150), spacing: 8)], spacing: 8) {
                    ForEach(counters) { counter in
                        counterCard(counter)
                    }
                }
            }
        }
    }

    private func counterCard(_ counter: ObservabilityCounter) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(LocalizedStringKey(counter.labelKey))
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(2)
            if counter.available, let value = counter.value {
                HStack(alignment: .firstTextBaseline, spacing: 4) {
                    Text(verbatim: String(format: "%.2f", value))
                        .font(.body.weight(.semibold).monospacedDigit())
                    Text(verbatim: counter.unit)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            } else {
                Text(LocalizedStringKey("pro.observability.counter.unavailable"))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 8))
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder
    private var cliMirrorSection: some View {
        if let mirror = viewModel.state.snapshot?.redactedCLIMirror, !mirror.isEmpty {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text(LocalizedStringKey("pro.observability.cli_mirror.title"))
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Copy", systemImage: "doc.on.doc") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(mirror, forType: .string)
                    }
                    .controlSize(.small)
                    .buttonStyle(WorkspaceActionStyle())
                }
                Text(verbatim: mirror)
                    .font(.caption.monospaced())
                    .textSelection(.enabled)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 8))
        }
    }
}

private struct ProObservabilitySurgerySectionView: View {
    let viewModel: ProObservabilityViewModel
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let validation = SurgeryOverlayLedger.validate(viewModel.state.draft)
        VStack(alignment: .leading, spacing: 10) {
            Text(LocalizedStringKey("pro.observability.surgery.title"))
                .font(.headline)
            draftFields
            if let validation {
                Label(LocalizedStringKey(validation.errorKey), systemImage: "exclamationmark.triangle")
                    .font(.caption)
                    .foregroundStyle(WorkspaceActionStyle.warning(colorScheme))
            }
            actionRow(validation: validation)
            if let plan = viewModel.state.activePlan {
                Text(verbatim: "plan \(plan.planID.prefix(8)) · gen \(plan.modelGeneration) · sha \(plan.canonicalOperationDigest.prefix(12))")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            if let status = viewModel.state.lastSurgeryStatus {
                Text(verbatim: "\(status.state.rawValue) · overlay \(status.liveCurrentOverlayID.map(String.init) ?? "none") · reversible \(status.reversible)")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 10))
    }

    private var draftFields: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) {
                targetField
                scaleField
            }
            VStack(alignment: .leading, spacing: 8) {
                targetField
                scaleField
            }
        }
    }

    private var targetField: some View {
        TextField(
            LocalizedStringKey("Layer target path"),
            text: Binding(
                get: { viewModel.state.draft.target },
                set: {
                    var next = viewModel.state.draft
                    next.target = $0
                    viewModel.updateDraft(next)
                }
            )
        )
        .textFieldStyle(.roundedBorder)
        .accessibilityLabel(Text(LocalizedStringKey("Layer target path")))
    }

    private var scaleField: some View {
        TextField(
            LocalizedStringKey("Scale"),
            value: Binding(
                get: { viewModel.state.draft.scale },
                set: {
                    var next = viewModel.state.draft
                    next.scale = $0
                    viewModel.updateDraft(next)
                }
            ),
            format: .number
        )
        .textFieldStyle(.roundedBorder)
        .monospacedDigit()
        .frame(minWidth: 72, maxWidth: 100)
        .accessibilityLabel(Text(LocalizedStringKey("Scale")))
    }

    private func actionRow(validation: SurgeryValidationError?) -> some View {
        HStack(spacing: 8) {
            Button(LocalizedStringKey("pro.observability.surgery.plan")) {
                Task { await viewModel.planSurgery() }
            }
            .buttonStyle(WorkspaceActionStyle())
            .disabled(validation != nil || viewModel.state.isBusy)

            Button(LocalizedStringKey("pro.observability.surgery.apply")) {
                Task { await viewModel.confirmApplyActivePlan() }
            }
            .buttonStyle(WorkspaceActionStyle(prominent: true))
            .disabled(viewModel.state.activePlan == nil || viewModel.state.isBusy)

            Button(LocalizedStringKey("pro.observability.surgery.gate")) {
                Task { await viewModel.runGateCheck() }
            }
            .buttonStyle(WorkspaceActionStyle())
            .disabled(viewModel.state.lastSurgeryStatus?.appliedOverlayID == nil || viewModel.state.isBusy)

            Button(LocalizedStringKey("pro.observability.surgery.undo")) {
                Task { await viewModel.undoCurrentOverlay() }
            }
            .buttonStyle(WorkspaceActionStyle())
            .disabled(
                (viewModel.state.lastSurgeryStatus?.liveCurrentOverlayID ?? viewModel.state.snapshot?.currentOverlayID) == nil
                    || viewModel.state.isBusy
            )
        }
    }
}
