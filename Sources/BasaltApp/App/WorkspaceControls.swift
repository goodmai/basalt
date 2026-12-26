import BasaltAppCore
import SwiftUI

extension UIExperienceMode {
    var title: LocalizedStringKey {
        switch self {
        case .simple: "Simple"
        case .advanced: "Advanced"
        case .pro: "Pro"
        case .labs: "Labs"
        }
    }

    var shortcut: KeyEquivalent {
        switch self {
        case .simple: "1"
        case .advanced: "2"
        case .pro: "3"
        case .labs: "4"
        }
    }
}

private struct WorkspaceFocus: FocusedValueKey {
    typealias Value = Binding<UIExperienceMode>
}

extension FocusedValues {
    var workspaceMode: Binding<UIExperienceMode>? {
        get { self[WorkspaceFocus.self] }
        set { self[WorkspaceFocus.self] = newValue }
    }
}

public struct WorkspaceCommands: Commands {
    @FocusedBinding(\.workspaceMode) private var mode

    public init() {}

    public var body: some Commands {
        CommandMenu("Workspace") {
            ForEach(UIExperienceMode.allCases, id: \.self) { choice in
                Button(choice.title) { mode = choice }
                    .keyboardShortcut(choice.shortcut)
                    .disabled(mode == nil)
            }
        }
    }
}

struct WorkspaceControls: View {
    @Binding var mode: UIExperienceMode
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Workspace").font(.headline)
            ForEach(UIExperienceMode.allCases, id: \.self) { choice in
                Button {
                    mode = choice
                } label: {
                    HStack {
                        Text(choice.title).lineLimit(1)
                        Spacer()
                        Text(verbatim: "⌘\(choice.shortcut.character)").monospacedDigit()
                            .accessibilityHidden(true)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(.selection.opacity(mode == choice ? 0.3 : 0), in: .rect(cornerRadius: 8))
                    .contentShape(.rect)
                }
                .accessibilityAddTraits(mode == choice ? .isSelected : [])
            }
            if mode.policy.allows(.launcher) {
                Divider()
                Button("Models", systemImage: "square.stack.3d.up") { openWindow(id: "library") }
                Button("Compose Profiles", systemImage: "square.grid.2x2") { openWindow(id: "compose") }
            }
            if mode.policy.allows(.monitor) {
                Button("Benchmark History", systemImage: "chart.bar.xaxis") { openWindow(id: "benchmark-history") }
                Button("Monitor", systemImage: "gauge.with.dots.needle.33percent") { openWindow(id: "monitor") }
            }
            if mode.policy.allows(.studio) {
                Button("Fine-Tuning Studio", systemImage: "slider.horizontal.3") { openWindow(id: "finetune-studio") }
                Button("Distillation & Compose", systemImage: "point.3.connected.trianglepath.dotted") { openWindow(id: "distill-studio") }
                Button("Distillation Runs", systemImage: "bolt.horizontal.circle") { openWindow(id: "distill-runs") }
                Button("Corpus Mix Selector", systemImage: "books.vertical") { openWindow(id: "corpus-selector") }
            }
            if mode.policy.allows(.observatory) {
                Button("Weight Observatory", systemImage: "waveform.path.ecg") { openWindow(id: "observatory") }
            }
            if mode.policy.allows(.rawCompose) {
                Button("Pro Workstation", systemImage: "wrench.and.screwdriver") { openWindow(id: "pro-workstation") }
            }
            if mode.policy.allows(.labsPreview) {
                Divider()
                Button("Arena", systemImage: "checkerboard.rectangle") { openWindow(id: "arena") }
            }
        }
        .buttonStyle(.plain)
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }
}

public struct LabsPreview: View {
    public init() {}

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Label("Labs", systemImage: "flask").font(.largeTitle.bold())
                Text("Coming soon").font(.headline)
                quest("checkerboard.rectangle", "Grandmaster’s Forge", "Train chess and draughts adapters, combine them and test them in the arena.")
                quest("square.3.layers.3d", "Compression Alchemy", "Compare size and quality at 8, 4, 3 and 2 bits.")
                quest("shield", "Surgeon and Shield", "Inspect an attention head and check the effect of a repair.")
            }
            .frame(maxWidth: 560, alignment: .leading)
            .padding(24)
            .frame(maxWidth: .infinity)
        }
    }

    private func quest(_ image: String, _ title: LocalizedStringKey, _ detail: LocalizedStringKey) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Label(title, systemImage: image).font(.headline)
            Text(detail).foregroundStyle(.primary).fixedSize(horizontal: false, vertical: true)
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
        .accessibilityElement(children: .combine)
    }
}
