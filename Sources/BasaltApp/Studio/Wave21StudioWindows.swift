import BasaltAppCore
import BasaltCore
import SwiftUI

public struct DistillationRunsWindowContent: View {
    let model: AppModel

    public init(model: AppModel) { self.model = model }

    public var body: some View {
        SessionEndpointLoader(model: model) { endpoint in
            DistillationRunEndpointHost(
                spec: Self.defaultSpec(modelID: model.model),
                endpoint: endpoint
            )
            .id(endpoint)
        }
    }

    static func defaultSpec(modelID: String) -> DistillationRunSpec {
        let zeroDigest = String(repeating: "0", count: 64)
        return DistillationRunSpec(
            models: DistillationModelBinding(
                teacherID: modelID,
                teacherRevision: "main",
                studentID: modelID,
                studentRevision: "main",
                tokenizerCompatibilityDigest: zeroDigest
            ),
            schedule: DistillationSchedule(),
            corpus: DistillationCorpusBinding(
                corpusMixID: "default-mix",
                corpusMixManifestSHA256: zeroDigest,
                selectedRowsFingerprintSHA256: zeroDigest
            ),
            resourceEnvelope: DistillationResourceEnvelope(),
            handoff: DistillationHandoffBinding(
                connectorID: "local-studio",
                connectorKind: .local,
                transferManifestDigest: zeroDigest,
                destinationEndpoint: "local"
            )
        )
    }
}

private struct DistillationRunEndpointHost: View {
    @State private var viewModel: DistillationRunViewModel

    init(spec: DistillationRunSpec, endpoint: EngineEndpoint) {
        _viewModel = State(
            initialValue: DistillationRunViewModel(
                spec: spec,
                transport: HTTPDistillationRunTransport(endpoint: endpoint)
            )
        )
    }

    var body: some View {
        DistillationRunPanelView(model: viewModel)
            .task {
                if viewModel.connectors.isEmpty && !viewModel.isWorking {
                    await viewModel.loadConnectors()
                }
            }
    }
}

public struct CorpusSelectorWindowContent: View {
    let model: AppModel

    public init(model: AppModel) { self.model = model }

    public var body: some View {
        SessionEndpointLoader(model: model) { endpoint in
            CorpusSelectorEndpointHost(endpoint: endpoint)
                .id(endpoint)
        }
    }
}

private struct CorpusSelectorEndpointHost: View {
    @State private var selectorModel: CorpusSelectorModel

    init(endpoint: EngineEndpoint) {
        _selectorModel = State(
            initialValue: CorpusSelectorModel(client: CorpusSelectorRESTClient(endpoint: endpoint))
        )
    }

    var body: some View {
        CorpusSelectorView(model: selectorModel)
    }
}
