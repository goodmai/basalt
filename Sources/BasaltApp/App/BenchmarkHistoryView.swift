import BasaltAppCore
import BasaltCore
import SwiftUI

public struct BenchmarkHistoryView: View {
    private let model: AppModel
    @State private var refreshID = 0

    public init(model: AppModel) { self.model = model }

    public var body: some View {
        BenchmarkHistoryPanel(history: model.benchmarkHistory) { refreshID += 1 }
            .toolbar { SimplePromotionButton(model: model, source: .studio) }
            .task(id: refreshID) { await model.refreshBenchmarkHistory() }
            .onChange(of: model.engine.phase) { _, _ in refreshID += 1 }
    }
}

struct BenchmarkHistoryPanel: View {
    let history: BenchmarkHistoryModel
    let refresh: @MainActor () -> Void

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                HStack {
                    Text("Benchmark History").font(.title2.bold())
                    Spacer()
                    if history.refreshing { ProgressView().controlSize(.small) }
                    Button("Refresh", systemImage: "arrow.clockwise", action: refresh)
                        .disabled(history.refreshing)
                }
                content
            }
            .padding(24)
        }
        .frame(minWidth: 620, minHeight: 420)
    }

    @ViewBuilder private var content: some View {
        if let failure = history.failure {
            Text(failure == .access ? "Admin access required" : "Benchmark history unavailable")
        } else if history.runs.isEmpty {
            if !history.refreshing { Text("No runs in this session") }
        } else {
            HStack(alignment: .top, spacing: 14) {
                selector("Baseline", slot: \.baseline)
                selector("Candidate", slot: \.candidate)
            }
            if let comparison = history.comparison {
                BenchmarkMetricsView(comparison: comparison)
                if let points = comparison.frontier, !points.isEmpty {
                    BenchmarkFrontierList(points: points, runs: history.runs)
                }
            } else if !history.refreshing {
                Text("Choose two different runs").foregroundStyle(.secondary)
            }
        }
    }

    private func selector(_ title: LocalizedStringKey, slot: WritableKeyPath<HistorySelection, BenchmarkHistory.Run?>) -> some View {
        let run = history.selection[keyPath: slot]
        let selection = Binding(get: { run?.id ?? "" }, set: { id in
            history.choose(slot, id: id)
            if history.selection.isPair { refresh() }
        })
        return VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.headline)
            Picker(title, selection: selection) {
                Text("Choose a run").tag("")
                ForEach(history.runs) { item in
                    Text(verbatim: "\(item.id) · \(item.suite) · \(item.execution?.runtimeModel ?? "—")").tag(item.id)
                }
            }
            .workspaceMenu(title, value: run.map { Text(verbatim: "\($0.id) · \($0.suite)") } ?? Text("Choose a run"), showsTitle: false)
            if let run {
                if let name = run.execution?.runtimeModel {
                    Text(verbatim: name).fontWeight(.medium)
                } else {
                    Text("Model unconfirmed")
                }
                Text(Date(timeIntervalSince1970: run.timestamp), format: .dateTime.month().day().hour().minute().second())
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
    }
}

struct BenchmarkMetricsView: View {
    let comparison: BenchmarkHistory.Comparison

    var body: some View {
        if let reason = comparison.reason {
            switch reason {
            case .identity: Text("Execution details unavailable")
            case .workload: Text("Different benchmark settings")
            case .invalid: Text("Invalid measurements")
            }
        }
        if !comparison.metrics.isEmpty {
            Grid(alignment: .trailing, horizontalSpacing: 18, verticalSpacing: 12) {
                GridRow {
                    Text("Metric").gridColumnAlignment(.leading)
                    Text("Baseline")
                    Text("Candidate")
                    Text("Change")
                }
                .font(.headline)
                ForEach(comparison.metrics, id: \.kind) { metric in
                    GridRow {
                        Text(label(metric.kind))
                        number(metric.baseline)
                        number(metric.candidate)
                        number(metric.delta, signed: true)
                    }
                }
            }
            .monospacedDigit()
            .textSelection(.enabled)
            Text("Input uses time to first token. Output includes this wait and uses at least 1 ms per response, rounded to 0.01 tok/s. Percentage changes use percentage points.")
                .font(.callout)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func number(_ value: Double?, signed: Bool = false) -> Text {
        guard let value else { return Text(verbatim: "—") }
        let prefix = signed && value > 0 ? "+" : ""
        return Text(verbatim: prefix + value.formatted(.number.precision(.significantDigits(1...5))))
    }

    private func label(_ kind: BenchmarkHistory.Metric.Kind) -> LocalizedStringKey {
        switch kind {
        case .prefill: "Input (tok/s)"
        case .decode: "Output (tok/s)"
        case .latency: "First token (ms)"
        case .cache: "Cache hit rate (%)"
        case .nonempty: "Nonempty responses (%)"
        }
    }
}

private struct BenchmarkFrontierList: View {
    let points: [BenchmarkFrontier.Point]
    let runs: [BenchmarkHistory.Run]

    var body: some View {
        Text("history.frontier.title").font(.headline)
        ForEach(points) { point in
            let evidence = runs.first { $0.id == point.id }?.measurement
            VStack(alignment: .leading, spacing: 5) {
                Text(verbatim: point.id).fontWeight(.semibold)
                if let provenance = evidence?.historyProvenance, !provenance.isEmpty {
                    Text(verbatim: provenance)
                }
                LabeledContent("history.frontier.quality", value: score(point, evidence))
                LabeledContent("history.frontier.rate", value: point.tokensPerSecond.map {
                    $0.formatted(.number.precision(.significantDigits(1...5)))
                } ?? "—")
                LabeledContent("history.frontier.peak", value: point.peakBytes?.formatted() ?? "—")
                if point.status == .dominated {
                    LabeledContent("history.frontier.dominated", value: point.dominatedBy.joined(separator: ", "))
                } else {
                    Text(LocalizedStringKey("history.frontier." + point.status.rawValue))
                }
                if let reason = point.reason { Text(LocalizedStringKey("history.frontier." + reason.rawValue)) }
                if !point.tiedWith.isEmpty {
                    LabeledContent("history.frontier.tied", value: point.tiedWith.joined(separator: ", "))
                }
            }
            .fixedSize(horizontal: false, vertical: true)
            .monospacedDigit()
            .textSelection(.enabled)
            .accessibilityElement(children: .combine)
        }
    }

    private func score(_ point: BenchmarkFrontier.Point, _ evidence: BenchmarkEvidence?) -> String {
        guard let quality = point.quality, let evidence, let correct = evidence.correct,
              evidence.total > 0, (0...evidence.total).contains(correct),
              quality == Double(correct) / Double(evidence.total) else { return "—" }
        return "\(correct)/\(evidence.total)"
    }
}

extension BenchmarkEvidence {
    var historyProvenance: String {
        [checkpoint.map { $0.parent + "@" + $0.modelRevision }, checkpoint?.variant, adapter]
            .compactMap { $0 }.joined(separator: " · ")
    }
}
