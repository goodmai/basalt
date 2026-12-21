import BasaltAppCore
import BasaltCore
import Foundation
import Observation

@MainActor @Observable
final class BenchmarkHistoryModel {
    enum Failure {
        case access, offline
    }

    private(set) var selection = HistorySelection()
    private(set) var runs: [BenchmarkHistory.Run] = []
    private(set) var comparison: BenchmarkHistory.Comparison?
    private(set) var failure: Failure?
    private(set) var refreshing = false
    private var generation = 0

    func clear() {
        generation += 1
        selection = HistorySelection()
        runs = []
        comparison = nil
        failure = nil
        refreshing = false
    }

    func choose(_ slot: WritableKeyPath<HistorySelection, BenchmarkHistory.Run?>, id: String) {
        generation += 1
        refreshing = false
        selection[keyPath: slot] = runs.first { $0.id == id }
        comparison = nil
    }

    func refresh(using load: (HistorySelection) async throws -> BenchmarkHistory) async {
        generation += 1
        let current = generation
        refreshing = true
        failure = nil
        comparison = nil
        defer { if current == generation { refreshing = false } }
        do {
            let history = try await load(selection)
            guard current == generation, !Task.isCancelled else { return }
            selection.reconcile(history)
            runs = history.runs
            comparison = selection.isPair ? history.comparison : nil
        } catch {
            guard current == generation, !Task.isCancelled else { return }
            clear()
            failure = (error as? URLError)?.code == .userAuthenticationRequired ? .access : .offline
        }
    }
}

extension AppModel {
    func refreshBenchmarkHistory() async {
        await benchmarkHistory.refresh { selection in
            guard let endpoint = await supervisor.endpoint else { throw URLError(.notConnectedToInternet) }
            let history = try await selection.fetch(endpoint)
            guard await supervisor.endpoint == endpoint else { throw URLError(.networkConnectionLost) }
            return history
        }
    }
}
