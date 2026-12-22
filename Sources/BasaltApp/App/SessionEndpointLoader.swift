import BasaltAppCore
import Foundation
import SwiftUI

struct SessionEndpointLoader<Content: View>: View {
    let model: AppModel?
    let content: (EngineEndpoint) -> Content

    @State private var resolved: EngineEndpoint?
    @State private var resolvedEpoch: Int?

    init(
        model: AppModel?,
        @ViewBuilder content: @escaping (EngineEndpoint) -> Content
    ) {
        self.model = model
        self.content = content
    }

    private var taskKey: String {
        Self.taskKey(engine: model?.engine, model: model?.model ?? "")
    }

    package static func taskKey(engine: EngineState?, model: String) -> String {
        guard let engine else { return "none" }
        let ready = if case .ready = engine.phase { "ready" } else { "not-ready" }
        return "\(engine.epoch):\(ready):\(engine.port ?? 0):\(model)"
    }

    var body: some View {
        Group {
            if let model,
               case .ready = model.engine.phase,
               let endpoint = resolved,
               resolvedEpoch == model.engine.epoch {
                content(endpoint)
                    .id("\(model.engine.epoch):\(endpoint.base.absoluteString):\(model.model)")
            } else {
                Text("Engine is not connected")
                    .foregroundStyle(.secondary)
            }
        }
        .task(id: taskKey) {
            resolved = nil
            resolvedEpoch = nil
            guard let model, case .ready = model.engine.phase else { return }
            let targetEpoch = model.engine.epoch
            let endpoint = await model.supervisor.endpoint
            guard !Task.isCancelled,
                  model.engine.epoch == targetEpoch,
                  case .ready = model.engine.phase else { return }
            resolved = endpoint
            resolvedEpoch = targetEpoch
        }
    }
}
