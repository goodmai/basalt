import BasaltAppCore
import BasaltCore
import SwiftUI
import UniformTypeIdentifiers

struct ScultaTab: View {
    let store: ChatStore
    @Binding var inStudio: Bool
    @Binding var selected: MessageID?
    @State private var comparison = false
    @State private var reference: MessageID?
    @State private var details = false
    @State private var exportFailed = false

    var body: some View {
        let versions = store.state.conversation.messages.compactMap(ScultaArtifact.init)
        VStack(spacing: 16) {
            if let current = versions.first(where: { $0.id == selected }) ?? versions.last {
                let older = Array(versions.prefix(while: { $0.id != current.id }))
                let before = older.first(where: { $0.id == reference }) ?? older.last
                let base = comparison ? before : nil
                header(current, compare: base, available: before != nil)
                ScultaStage(current: current, before: base)
                footer(current, versions: versions, older: older, before: base)
            } else {
                ContentUnavailableView {
                    Label("Sculta", systemImage: "cube.transparent")
                } description: {
                    Text("Describe a 3D assembly in chat. Include dimensions in millimetres.")
                } actions: {
                    Button("Create in Chat") { draft(nil) }
                        .buttonStyle(.borderedProminent)
                        .disabled(!store.state.canDraftSculta)
                }
            }
            if !store.state.canDraftSculta {
                Text("Finish your chat draft or active reply first.").font(.caption).foregroundStyle(.secondary)
            }
        }
        .padding(18)
        .navigationTitle("Sculta")
        .alert("Could not save Sculta source", isPresented: $exportFailed) { Button("OK") {} }
    }

    private func header(_ current: ScultaArtifact, compare: ScultaArtifact?, available: Bool) -> some View {
        HStack {
            Picker("Sculta view", selection: Binding(
                get: { comparison && available }, set: { comparison = $0 }
            )) {
                Text("Model").tag(false)
                Text("Before / After").tag(true).disabled(!available)
            }
            .pickerStyle(.segmented).labelsHidden().fixedSize()
            Spacer()
            Button("Details", systemImage: "chevron.down.circle") { details.toggle() }
                .popover(isPresented: $details) {
                    ScultaDetails(current: current, before: compare)
                }
            Button("Save Sculta source", systemImage: "square.and.arrow.up") { save(current.plan) }
                .labelStyle(.iconOnly).help("Save Sculta source")
        }
    }

    private func footer(
        _ current: ScultaArtifact, versions: [ScultaArtifact], older: [ScultaArtifact], before: ScultaArtifact?
    ) -> some View {
        HStack {
            if let before {
                versionMenu("Before", items: older, choice: before) { reference = $0 }
            }
            versionMenu(before == nil ? "Version" : "After", items: versions, choice: current) {
                selected = $0
                reference = nil
            }
            Spacer()
            Button("Edit in Chat", systemImage: "bubble.left.and.text.bubble.right") { draft(current) }
                .buttonStyle(.borderedProminent).disabled(!store.state.canDraftSculta)
        }
    }

    private func versionMenu(
        _ title: LocalizedStringKey, items: [ScultaArtifact], choice: ScultaArtifact,
        select: @escaping (MessageID) -> Void
    ) -> some View {
        let index = items.firstIndex { $0.id == choice.id } ?? 0
        return Menu {
            ForEach(Array(items.enumerated()), id: \.element.id) { offset, item in
                Button("Version \(offset + 1)") { select(item.id) }
            }
        } label: {
            HStack {
                Text(title)
                Text(verbatim: "\(index + 1)")
            }
        }
        .fixedSize()
    }

    private func draft(_ artifact: ScultaArtifact?) {
        guard let text = store.state.scultaDraft(editing: artifact) else { return }
        store.send(.draftChanged(text))
        selected = nil
        inStudio = false
    }

    private func save(_ plan: ScultaPlan) {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "sculta") ?? .plainText]
        panel.nameFieldStringValue = "scene.sculta"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try Data(plan.render().utf8).write(to: url, options: .atomic)
        } catch {
            exportFailed = true
        }
    }
}

struct ScultaDetails: View {
    let current: ScultaArtifact
    let before: ScultaArtifact?

    var body: some View {
        HStack(alignment: .top, spacing: 22) {
            if let before {
                column("Before", before)
                Divider()
            }
            column(before == nil ? "Model" : "After", current)
        }
        .fixedSize(horizontal: false, vertical: true)
        .padding()
    }

    private func column(_ title: LocalizedStringKey, _ item: ScultaArtifact) -> some View {
        let receipt = item.receipt
        let triangles = ScultaMesh.triangleCount(for: item.plan)
        return VStack(alignment: .leading, spacing: 9) {
            Text(title).font(.headline)
            LabeledContent("Preset", value: "Sculta v1")
            LabeledContent(LocalizedStringKey(receipt.observedModel == nil ? "Requested model" : "Model")) {
                Text(verbatim: receipt.observedModel ?? receipt.model ?? "—")
                    .multilineTextAlignment(.trailing).textSelection(.enabled)
            }
            LabeledContent("Generation time") {
                if let elapsed = receipt.elapsedSeconds, elapsed.isFinite, elapsed >= 0 {
                    Text(Duration.seconds(elapsed).formatted(.units(allowed: [.minutes, .seconds], fractionalPart: .show(length: 2))))
                } else {
                    Text(verbatim: "—")
                }
            }
            LabeledContent("Parts", value: item.plan.parts.count.formatted())
            LabeledContent("Preview triangles", value: triangles.formatted())
            LabeledContent("Output tokens", value: receipt.completionTokens > 0 ? receipt.completionTokens.formatted() : "—")
        }
        .font(.callout)
        .frame(idealWidth: 250, maxWidth: 280)
    }
}
