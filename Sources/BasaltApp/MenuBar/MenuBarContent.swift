import BasaltAppCore
import SwiftUI

public struct MenuBarContent: View {
    @AppStorage(AppSettings.workspaceKey) private var mode: UIExperienceMode = .simple
    let model: AppModel
    let quickAsk: () -> Void
    @Environment(\.openWindow) private var openWindow

    public init(model: AppModel, quickAsk: @escaping () -> Void) {
        (self.model, self.quickAsk) = (model, quickAsk)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            statusHeader
            if let update = model.update {
                updateCard(update)
            }
            Divider()
            if mode.policy.allows(.chat) {
                menuRow("New Conversation", systemImage: "square.and.pencil") { show { model.newConversation(mode: mode) } }
                menuRow("Quick Ask  ⌥Space", systemImage: "sparkles", action: quickAsk)
                if !model.summaries.isEmpty {
                    Divider()
                    ForEach(model.summaries.prefix(5)) { summary in
                        Button(summary.title.isEmpty ? "New conversation" : summary.title) {
                            show { model.selection = summary.id }
                        }
                        .buttonStyle(.plain)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    }
                }
                Divider()
            }
            if mode.policy.allows(.launcher) {
                menuRow("Models", systemImage: "square.stack.3d.up") { openWindow(id: "library") }
            }
            if mode.policy.allows(.monitor) {
                menuRow("Monitor", systemImage: "gauge.with.dots.needle.33percent") { openWindow(id: "monitor") }
            }
            SettingsLink { Label("Settings…", systemImage: "gearshape") }
                .buttonStyle(.plain)
            menuRow("Quit Basalt", systemImage: "power") { NSApplication.shared.terminate(nil) }
        }
        .padding(14)
        .frame(width: 280, alignment: .leading)
    }

    private var statusHeader: some View {
        GlassEffectContainer(spacing: 8) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Image(systemName: Self.ready(model.engine.phase) ? "circle.fill" : "circle.dotted")
                        .font(.caption)
                        .foregroundStyle(Self.ready(model.engine.phase) ? .green : .secondary)
                    Text(Self.status(model.engine.phase))
                        .font(.callout.weight(.semibold))
                    Spacer()
                }
                Text(model.model)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                HStack(spacing: 6) {
                    engineButtons
                }
            }
            .padding(10)
            .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 14))
        }
    }

    @ViewBuilder
    private var engineButtons: some View {
        if model.engine.isIdle {
            Button("Start Engine") { Task { await model.start() } }
                .controlSize(.small)
                .adaptiveGlassButton(prominent: true)
        } else {
            Button("Restart Engine") { Task { await model.restart() } }
                .controlSize(.small)
                .adaptiveGlassButton()
            Button("Stop Engine") { Task { await model.stop() } }
                .controlSize(.small)
                .adaptiveGlassButton()
        }
    }

    private func updateCard(_ update: AvailableUpdate) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            updateCardHeader(update)
            if case .downloading(let progress) = model.selfUpdatePhase {
                ProgressView(value: progress)
                    .progressViewStyle(.linear)
            }
            HStack(spacing: 8) {
                if case .readyToRestart = model.selfUpdatePhase {
                    Button {
                        Task { await model.installAndRestart() }
                    } label: {
                        Text("Install & Restart")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(Color.white)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(Color.accentColor, in: .capsule)
                    }
                    .buttonStyle(.plain)
                    Button {
                        show { model.showingReleaseNotes = true }
                    } label: {
                        Text("What's New…")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.primary)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(.quaternary, in: .capsule)
                    }
                    .buttonStyle(.plain)
                } else {
                    Button {
                        show { model.showingReleaseNotes = true }
                    } label: {
                        Text("What's New…")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(Color.white)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(Color.accentColor, in: .capsule)
                    }
                    .buttonStyle(.plain)
                    Link(destination: update.url) {
                        Text("Download")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.primary)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(.quaternary, in: .capsule)
                    }
                    .buttonStyle(.plain)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(Color.accentColor.opacity(0.08), in: .rect(cornerRadius: 10))
    }

    @ViewBuilder
    private func updateCardHeader(_ update: AvailableUpdate) -> some View {
        switch model.selfUpdatePhase {
        case .readyToRestart(let version, _):
            Label("Update ready: v\(version)", systemImage: "checkmark.circle.fill")
                .font(.callout.weight(.semibold))
                .foregroundStyle(Color.green)
        case .downloading(let progress):
            Label("Downloading update… \(Int((progress * 100).rounded()))%", systemImage: "arrow.down.circle.fill")
                .font(.callout.weight(.semibold))
                .foregroundStyle(Color.accentColor)
        case .verifying:
            Label("Verifying update…", systemImage: "checkmark.shield")
                .font(.callout.weight(.semibold))
                .foregroundStyle(Color.accentColor)
        case .failed(let message):
            Label("Update failed: \(message)", systemImage: "exclamationmark.triangle.fill")
                .font(.caption.weight(.semibold))
                .foregroundStyle(Color.orange)
                .lineLimit(2)
        default:
            Label("Update available: \(update.version)", systemImage: "arrow.down.circle.fill")
                .font(.callout.weight(.semibold))
                .foregroundStyle(Color.accentColor)
        }
    }

    private func menuRow(_ title: LocalizedStringKey, systemImage: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: systemImage)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .buttonStyle(.plain)
    }

    func show(_ change: () -> Void) {
        change()
        openWindow(id: "main")
        NSApplication.shared.activate()
    }

    static func ready(_ phase: EngineState.Phase) -> Bool {
        if case .ready = phase { true } else { false }
    }

    static func status(_ phase: EngineState.Phase) -> String {
        switch phase {
        case .stopped: String(localized: "Engine stopped")
        case .spawning: String(localized: "Starting the engine")
        case .loading: String(localized: "Loading the model")
        case .ready: String(localized: "Ready")
        case .backingOff(let attempt): String(localized: "Restarting (attempt \(attempt))")
        case .failed: String(localized: "The engine keeps failing")
        }
    }
}
