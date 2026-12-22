import BasaltAppCore
import BasaltCore
import SwiftUI

public typealias LabsQuestStore = Store<LabsQuestState, LabsQuestAction, LabsQuestEffect>

public struct LabsInteractiveView: View {
    let store: LabsQuestStore
    let onGraduate: @MainActor (LabsGraduationPayload) -> Void
    let model: AppModel?
    @State private var showingCampaignBoards = false
    @State private var journalVault = LabsCampaignJournalVault()

    public init(
        store: LabsQuestStore,
        model: AppModel? = nil,
        onGraduate: @escaping @MainActor (LabsGraduationPayload) -> Void = { _ in }
    ) {
        self.store = store
        self.model = model
        self.onGraduate = onGraduate
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                LabsHeaderView(store: store)
                Picker("Labs Section", selection: $showingCampaignBoards) {
                    Text("Quests").tag(false)
                    Text("Campaign Boards & Arena").tag(true)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                if showingCampaignBoards {
                    SessionEndpointLoader(model: model) { endpoint in
                        LabsCampaignEndpointHostView(endpoint: endpoint, model: model, journalVault: journalVault)
                    }
                } else {
                    if let problemKey = store.state.problemKey {
                        Label(LocalizedStringKey(problemKey), systemImage: "exclamationmark.triangle.fill")
                            .font(.callout)
                            .foregroundStyle(.red)
                            .padding(12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 12))
                    }
                    LabsCampaignRailView(store: store)
                    LabsQuestStepperView(store: store)
                    if let spec = store.state.selectedQuest {
                        LabsActiveQuestCardView(store: store, spec: spec, model: model)
                        if !spec.routingPreview.isEmpty {
                            LabsRoutingRibbonView(samples: spec.routingPreview)
                        }
                    }
                }
            }
            .frame(maxWidth: 760, alignment: .leading)
            .padding(24)
            .frame(maxWidth: .infinity)
        }
        .accessibilityElement(children: .contain)
        .onChange(of: store.state.graduatedPayload) { _, payload in
            if let payload { onGraduate(payload) }
        }
    }
}

private struct LabsCampaignEndpointHostView: View {
    @State private var store: LabsCampaignBoardStore
    let model: AppModel?

    init(endpoint: EngineEndpoint, model: AppModel?, journalVault: LabsCampaignJournalVault) {
        _store = State(initialValue: LabsCampaignBoardStore(client: LabsCampaignClient(endpoint: endpoint), journalVault: journalVault))
        self.model = model
    }

    var body: some View {
        LabsCampaignBoardView(store: store, model: model)
    }
}

private struct LabsHeaderView: View {
    let store: LabsQuestStore

    var body: some View {
        let engine = store.state.engine
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center, spacing: 12) {
                Label("Labs", systemImage: "flask")
                    .font(.largeTitle.bold())
                Text(LocalizedStringKey("labs.preview.sandboxBadge"))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(.quaternary, in: .capsule)
                Spacer()
                xpPill(xp: engine.totalXP, level: engine.level)
            }
            snapshotControls(snapshots: engine.snapshots)
            if !engine.earnedBadges.isEmpty {
                badgeStrip(engine.earnedBadges)
            }
        }
    }

    private func xpPill(xp: UInt64, level: UInt64) -> some View {
        HStack(spacing: 8) {
            Label {
                Text(verbatim: "\(xp) XP").monospacedDigit().font(.callout.weight(.semibold))
            } icon: {
                Image(systemName: "bolt.fill").symbolRenderingMode(.monochrome)
            }
            Text(verbatim: "L\(level)")
                .monospacedDigit()
                .font(.caption.bold())
                .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .adaptiveGlass(.chromeRegular, in: .capsule)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("labs.a11y.xp"))
        .accessibilityValue(Text(verbatim: "\(xp) XP, L\(level)"))
    }

    private func snapshotControls(snapshots: [LabsSandboxSnapshot]) -> some View {
        HStack(spacing: 8) {
            Button("labs.action.snapshot", systemImage: "camera") {
                let nextIndex = snapshots.count + 1
                store.send(.createSnapshot(id: "snap-\(nextIndex)", label: "labs.snapshot.checkpoint"))
            }
            .buttonStyle(WorkspaceActionStyle())
            if let latest = snapshots.last {
                HStack(spacing: 4) {
                    Text(LocalizedStringKey(latest.label))
                    Text(verbatim: "#\(snapshots.count)").monospacedDigit()
                }
                .font(.caption.weight(.medium))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(.quaternary, in: .capsule)
                Button("labs.action.rollback", systemImage: "arrow.uturn.backward") {
                    store.send(.rollback(snapshotID: latest.id))
                }
                .buttonStyle(WorkspaceActionStyle())
            }
        }
    }

    private func badgeStrip(_ badges: Set<LabsBadge>) -> some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(LabsBadge.allCases.filter { badges.contains($0) }) { badge in
                    Label(LocalizedStringKey(badge.titleKey), systemImage: badge.symbolName)
                        .font(.caption.weight(.medium))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .adaptiveGlass(.subtleClear, in: .capsule)
                }
            }
        }
    }
}

private struct LabsCampaignRailView: View {
    let store: LabsQuestStore

    var body: some View {
        let engine = store.state.engine
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 210), spacing: 12)], spacing: 12) {
            ForEach(LabsCampaignID.allCases) { campaign in
                let unlocked = engine.isCampaignUnlocked(campaign)
                let selected = engine.activeCampaign == campaign
                let done = engine.completedCount(in: campaign)
                let total = LabsQuestCatalog.quests(in: campaign).count
                Button {
                    store.send(.selectCampaign(campaign))
                } label: {
                    campaignCard(campaign, unlocked: unlocked, selected: selected, progress: (done, total))
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selected ? .isSelected : [])
                .accessibilityHint(Text(unlocked ? "labs.a11y.selectCampaign" : "labs.error.campaignLocked"))
            }
        }
    }

    private func campaignCard(
        _ campaign: LabsCampaignID,
        unlocked: Bool,
        selected: Bool,
        progress: (done: Int, total: Int)
    ) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Image(systemName: unlocked ? campaign.symbolName : "lock.fill")
                    .symbolRenderingMode(.monochrome)
                Spacer()
                Text(verbatim: "\(progress.done)/\(progress.total)")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Text(LocalizedStringKey(campaign.titleKey)).font(.headline).lineLimit(1)
            Text(LocalizedStringKey(campaign.summaryKey))
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .adaptiveGlass(selected ? .chromeInteractive : .chromeRegular, in: .rect(cornerRadius: 16))
        .overlay {
            if selected {
                RoundedRectangle(cornerRadius: 16)
                    .strokeBorder(Color.accentColor.opacity(0.65), lineWidth: 1.5)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

private struct LabsQuestStepperView: View {
    let store: LabsQuestStore

    var body: some View {
        let quests = store.state.activeQuests
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 210), spacing: 10)], spacing: 10) {
            ForEach(Array(quests.enumerated()), id: \.element.id) { index, spec in
                let phase = store.state.engine.phase(for: spec.id)
                let selected = spec.id == store.state.selectedQuestID
                Button {
                    store.send(.selectQuest(spec.id))
                } label: {
                    stepChip(number: index + 1, spec: spec, phase: phase, selected: selected)
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selected ? .isSelected : [])
            }
        }
    }

    private func stepChip(number: Int, spec: LabsQuestSpec, phase: LabsQuestPhase, selected: Bool) -> some View {
        HStack(spacing: 6) {
            Image(systemName: symbol(for: phase))
                .symbolRenderingMode(.monochrome)
            Text(verbatim: "\(number).")
                .monospacedDigit()
                .font(.caption.weight(.semibold))
            Text(LocalizedStringKey(spec.copy.titleKey))
                .font(.caption.weight(.medium))
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .adaptiveGlass(selected ? .chromeInteractive : .subtleClear, in: .capsule)
        .overlay {
            if selected {
                Capsule().strokeBorder(Color.accentColor.opacity(0.7), lineWidth: 1.25)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityValue(Text(LocalizedStringKey("labs.phase.\(phase.rawValue)")))
    }

    private func symbol(for phase: LabsQuestPhase) -> String {
        switch phase {
        case .locked: "lock.fill"
        case .hypothesis: "lightbulb"
        case .run: "play.circle"
        case .takeaway: "note.text"
        case .completed: "checkmark.circle.fill"
        }
    }
}

private struct LabsActiveQuestCardView: View {
    let store: LabsQuestStore
    let spec: LabsQuestSpec
    let model: AppModel?

    var body: some View {
        let progress = store.state.engine.progress(for: spec.id)
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text(LocalizedStringKey(spec.copy.titleKey)).font(.title3.bold())
                    Text(LocalizedStringKey(spec.copy.promptKey))
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                Text(verbatim: "+\(spec.reward.xp) XP")
                    .font(.caption.bold().monospacedDigit())
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4)
                    .background(Color.accentColor.opacity(0.16), in: .capsule)
            }
            phaseControls(progress: progress)
            if let model, store.state.isLabsEnabled, let payload = store.state.engine.graduationPayload() {
                Divider()
                HStack {
                    Label("labs.graduation.ready", systemImage: "crown.fill")
                        .foregroundStyle(.primary)
                        .font(.callout.weight(.semibold))
                    Spacer()
                    SimplePromotionButton(model: model, source: .labs(payload))
                        .buttonStyle(WorkspaceActionStyle(prominent: true))
                }
            }
        }
        .padding(18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
    }

    @ViewBuilder
    private func phaseControls(progress: LabsQuestProgress) -> some View {
        switch progress.phase {
        case .locked:
            Label("labs.error.prerequisiteNotMet", systemImage: "lock.fill")
                .foregroundStyle(.secondary)
        case .hypothesis:
            TextField(
                LocalizedStringKey("labs.field.hypothesis"),
                text: Binding(
                    get: { store.state.hypothesisDraft },
                    set: { store.send(.updateHypothesisDraft($0)) }
                )
            )
            .textFieldStyle(.roundedBorder)
            Button("labs.action.lockHypothesis") {
                store.send(.lockHypothesis)
            }
            .buttonStyle(WorkspaceActionStyle(prominent: true))
        case .run:
            Text(verbatim: progress.hypothesis).font(.callout).foregroundStyle(.secondary)
            Button("labs.action.recordSandboxRun", systemImage: "play.fill") {
                store.send(.completeRun(summary: spec.copy.defaultRunSummary))
            }
            .buttonStyle(WorkspaceActionStyle(prominent: true))
        case .takeaway:
            Text(LocalizedStringKey(progress.runSummary)).font(.callout).foregroundStyle(.secondary)
            TextField(
                LocalizedStringKey(spec.copy.takeawayHintKey),
                text: Binding(
                    get: { store.state.takeawayDraft },
                    set: { store.send(.updateTakeawayDraft($0)) }
                )
            )
            .textFieldStyle(.roundedBorder)
            Button("labs.action.recordTakeaway") {
                store.send(.recordTakeaway)
            }
            .buttonStyle(WorkspaceActionStyle(prominent: true))
        case .completed:
            Label(LocalizedStringKey("labs.phase.completed"), systemImage: "checkmark.seal.fill")
                .foregroundStyle(.primary)
                .font(.callout.weight(.semibold))
            Text(verbatim: progress.takeaway).font(.callout).foregroundStyle(.secondary)
        }
    }
}

struct LabsRoutingRibbonView: View {
    let samples: [LabsRoutingSample]
    private let palette: [Color] = [.indigo, .teal, .orange, .purple, .mint, .cyan]

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("labs.routing.title", systemImage: "point.3.connected.trianglepath.dotted")
                .font(.headline)
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(samples) { sample in
                        tokenCard(sample)
                    }
                }
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
    }

    private func tokenCard(_ sample: LabsRoutingSample) -> some View {
        let tint = palette[Int(sample.expertSlot.magnitude % UInt(palette.count))]
        let percent = Int((sample.weight * 100).rounded())
        return VStack(alignment: .leading, spacing: 6) {
            Text(verbatim: sample.token)
                .font(.callout.monospaced().weight(.semibold))
            Capsule()
                .fill(tint.opacity(0.24))
                .frame(width: 84, height: 6)
                .overlay(alignment: .leading) {
                    Capsule()
                        .fill(tint)
                        .frame(width: max(8, 84 * sample.weight), height: 6)
                }
            HStack(spacing: 4) {
                Text(LocalizedStringKey(sample.expertLabelKey))
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Text(verbatim: "\(percent)%")
                    .font(.caption2.monospacedDigit())
            }
        }
        .padding(10)
        .background(tint.opacity(0.08), in: .rect(cornerRadius: 10))
        .accessibilityElement(children: .combine)
        .accessibilityValue(Text(verbatim: "\(sample.token) \(percent)%"))
    }
}
