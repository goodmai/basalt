import BasaltAppCore
import BasaltCore
import SwiftUI

public struct DistillationRunsWindowContent: View {
    let model: AppModel

    public init(model: AppModel) { self.model = model }

    public var body: some View {
        SessionEndpointLoader(model: model) { endpoint in
            DistillationRunPanelView(
                model: DistillationRunViewModel(
                    spec: Self.defaultSpec(modelID: model.model),
                    transport: HTTPDistillationRunTransport(endpoint: endpoint)
                )
            )
        }
    }

    private static func defaultSpec(modelID: String) -> DistillationRunSpec {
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
                connectorID: "local",
                connectorKind: .local,
                transferManifestDigest: zeroDigest,
                destinationEndpoint: "local"
            )
        )
    }
}

public struct CorpusSelectorWindowContent: View {
    let model: AppModel

    public init(model: AppModel) { self.model = model }

    public var body: some View {
        SessionEndpointLoader(model: model) { endpoint in
            CorpusSelectorView(
                model: CorpusSelectorModel(client: CorpusSelectorRESTClient(endpoint: endpoint))
            )
        }
    }
}
