import BasaltAppCore
import BasaltCore
import SwiftUI
import UniformTypeIdentifiers

public struct ComposePickerMenu: View {
    let model: AppModel
    let mode: UIExperienceMode
    @Environment(\.openWindow) private var openWindow
    @State private var choosingCompose = false

    public init(model: AppModel, mode: UIExperienceMode = .simple) {
        self.mode = mode
        self.model = model
    }

    public var body: some View {
        Menu {
            if mode.policy.allows(.studio) {
                studioMenu
            } else {
                Button("Models") { openWindow(id: "library") }
                Button("Compose Profiles") { openWindow(id: "compose") }
            }
        } label: {
            Label(model.monitor.state.compose?.name ?? model.model, systemImage: "square.stack.3d.up")
        }
        .fileImporter(isPresented: $choosingCompose, allowedContentTypes: [.yaml, .data]) { result in
            guard mode.policy.allows(.rawCompose), let url = try? result.get() else { return }
            Task { _ = try? await model.applyComposeFile(url) }
        }
    }

    @ViewBuilder
    private var studioMenu: some View {
        Group {
            if let compose = model.monitor.state.compose {
                Section("Compose system \(compose.name)") {
                    ForEach(compose.models, id: \.name) { entry in
                        Text(verbatim: "\(entry.name) · \(entry.state)")
                    }
                }
            }
            if !model.library.state.models.isEmpty {
                Section("Models") {
                    ForEach(model.library.state.models) { item in
                        Button {
                            Task { try? await model.hotSwitchModel(item.id) }
                        } label: {
                            if item.id == model.model {
                                Label(item.id, systemImage: "checkmark")
                            } else {
                                Text(verbatim: item.id)
                            }
                        }
                    }
                }
            }
            Section("Pipelines") {
                ForEach(PipelinePreset.allCases, id: \.rawValue) { preset in
                    Button(preset.rawValue) {
                        Task { await model.switchEngine(["serve", "--model", model.configuredModel, "--pipeline-preset", preset.rawValue]) }
                    }
                }
                if mode.policy.allows(.rawCompose) {
                    Button("Choose Compose File…") { choosingCompose = true }
                }
            }
        }
    }
}
