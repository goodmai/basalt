import Foundation
import BasaltCore
import BasaltHarness

package struct ReadModelSource: Sendable {
    package let orchestrator: any ModelOrchestrating
    package let defaultModelId: String
    package let pipelines: PipelineRegistry?
    package let compose: ComposeControl?
    package let harnessLibrary: HarnessExperienceLibrary?

    package init(
        orchestrator: any ModelOrchestrating,
        defaultModelId: String = "",
        pipelines: PipelineRegistry? = nil,
        compose: ComposeControl? = nil,
        harnessLibrary: HarnessExperienceLibrary? = nil
    ) {
        self.orchestrator = orchestrator
        self.defaultModelId = defaultModelId
        self.pipelines = pipelines
        self.compose = compose
        self.harnessLibrary = harnessLibrary
    }

    package func snapshot() async -> BasaltReadModel {
        let telemetry = await orchestrator.telemetrySnapshot()
        let loaded = await orchestrator.isLoaded
        let currentId = await orchestrator.currentModelId
        let core = await orchestrator.telemetry.coreState
        let systems = await pipelines?.allSystems() ?? [:]
        let composeStatus = await compose?.status()

        let facts = ModelFacts(
            id: currentId,
            loaded: loaded,
            ramMB: telemetry.modelRAMMB,
            chip: telemetry.chipModel,
            totalRAMGB: telemetry.totalRAMGB
        )
        let graphs = Self.collectGraphs(from: systems)
        let runs = core.runReceipts
        let persistedSearches = (try? await harnessLibrary?.recentSearchRuns(limit: TelemetryCore.maxRunReceipts))?
            .reversed()
            .map(ComposeSearchRun.init) ?? []
        let searches = Self.mergeSearchRuns(persisted: persistedSearches, live: core.searchRuns)
        let composeModel: ComposeReadModel?
        if composeStatus != nil || !graphs.isEmpty || !runs.isEmpty || !searches.isEmpty {
            let status = composeStatus ?? ComposeStatus(
                name: ComposeSpec.defaultPipeline,
                pipelines: graphs.map(\.name),
                models: [],
                spentToday: 0
            )
            composeModel = ComposeReadModel(
                status: status,
                graphs: graphs,
                runs: runs,
                searches: searches
            )
        } else {
            composeModel = nil
        }
        return BasaltReadModel(telemetry: telemetry, model: facts, compose: composeModel)
    }

    private static func mergeSearchRuns(
        persisted: [ComposeSearchRun],
        live: [ComposeSearchRun]
    ) -> [ComposeSearchRun] {
        guard !persisted.isEmpty else { return live }
        var merged = persisted
        var seen = Set(persisted.map(\.id))
        for run in live where seen.insert(run.id).inserted {
            merged.append(run)
        }
        if merged.count > TelemetryCore.maxRunReceipts {
            merged = Array(merged.suffix(TelemetryCore.maxRunReceipts))
        }
        return merged
    }

    private static func collectGraphs(from systems: [String: PipelineSystem]) -> [ComposeGraphSummary] {
        var byName: [String: ComposeGraphSpec] = [:]
        for name in systems.keys.sorted() {
            guard let graph = systems[name]?.graph else { continue }
            for (subName, subSpec) in graph.allGraphs {
                byName[subName] = subSpec
            }
            byName[graph.name] = graph.spec
        }
        return byName.keys.sorted().compactMap { name in
            byName[name].map { ComposeGraphSummary(name: name, spec: $0) }
        }
    }
}
