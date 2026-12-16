import AppKit
import BasaltAppCore
import BasaltCore
import Observation
import SwiftUI

@Observable @MainActor
public final class AntiJitterMenuBarModel {
    public private(set) var sample: AntiJitterTelemetrySample
    public private(set) var gate: TelemetryPollGate
    public private(set) var lastError: String?
    public private(set) var copiedFixCommand = false
    public var activeModelID: String
    public var wiredLimitMB: Int?

    @ObservationIgnored private var debouncer: TelemetryDebouncer
    @ObservationIgnored private let statsProvider: @Sendable () async throws -> ServerTelemetrySnapshot
    @ObservationIgnored private let nowProvider: @Sendable () -> Date
    @ObservationIgnored private var pollTask: Task<Void, Never>?
    @ObservationIgnored private var pollEpoch: UInt64 = 0

    public init(
        activeModelID: String = AppModel.defaultModel,
        initialSample: AntiJitterTelemetrySample = AntiJitterTelemetrySample(),
        hasAuthenticatedEndpoint: Bool = true,
        debouncer: TelemetryDebouncer = TelemetryDebouncer(),
        nowProvider: @escaping @Sendable () -> Date = { Date() },
        statsProvider: @escaping @Sendable () async throws -> ServerTelemetrySnapshot = { ServerTelemetrySnapshot() }
    ) {
        self.activeModelID = activeModelID
        self.sample = initialSample
        self.gate = TelemetryPollGate(isPopoverVisible: false, hasAuthenticatedEndpoint: hasAuthenticatedEndpoint)
        self.debouncer = debouncer
        self.nowProvider = nowProvider
        self.statsProvider = statsProvider
    }

    isolated deinit {
        pollTask?.cancel()
    }

    public func setPopoverVisible(_ visible: Bool) {
        gate.isPopoverVisible = visible
        syncPolling()
    }

    public func setAuthenticated(_ authenticated: Bool) {
        gate.hasAuthenticatedEndpoint = authenticated
        syncPolling()
    }

    public func ingest(_ snapshot: ServerTelemetrySnapshot, prefillProgress: [PrefillRequestProgress] = []) {
        let raw = AntiJitterTelemetrySample.from(
            snapshot: snapshot,
            wiredLimitMB: wiredLimitMB,
            prefillProgress: prefillProgress
        )
        sample = debouncer.ingest(raw, at: nowProvider())
        lastError = nil
    }

    public func refreshOnce() async {
        guard gate.hasAuthenticatedEndpoint else { return }
        let epoch = pollEpoch
        do {
            let snapshot = try await statsProvider()
            guard epoch == pollEpoch else { return }
            ingest(snapshot)
        } catch {
            guard epoch == pollEpoch else { return }
            lastError = error.localizedDescription
        }
    }

    public func copyWiredLimitFix() {
        guard let command = sample.diagnostic?.sysctlCommand else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(command, forType: .string)
        copiedFixCommand = true
    }

    private func syncPolling() {
        pollEpoch &+= 1
        pollTask?.cancel()
        pollTask = nil
        guard gate.shouldPoll else { return }
        let epoch = pollEpoch
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self, self.pollEpoch == epoch else { return }
                await self.refreshOnce()
                try? await Task.sleep(for: .milliseconds(750))
            }
        }
    }
}

public struct AntiJitterMenuBarLabel: View {
    let sample: AntiJitterTelemetrySample

    public init(sample: AntiJitterTelemetrySample) {
        self.sample = sample
    }

    public var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "cube.transparent")
                .font(.caption.weight(.semibold))
            Text(verbatim: sample.formattedTokensPerSecond)
                .font(.caption.monospacedDigit().weight(.medium))
                .frame(width: 68, alignment: .trailing)
            Text(verbatim: sample.formattedGPUPercent)
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .frame(width: 34, alignment: .trailing)
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Basalt \(sample.formattedTokensPerSecond) GPU \(sample.formattedGPUPercent)")
    }
}

public struct AntiJitterMenuBarPopoverView: View {
    let model: AntiJitterMenuBarModel
    let onOpenAskAI: () -> Void
    let onOpenThemeStudio: () -> Void
    let onOpenSettingsSearch: () -> Void
    let onOpenWelcomeWizard: () -> Void

    public init(
        model: AntiJitterMenuBarModel,
        onOpenAskAI: @escaping () -> Void = {},
        onOpenThemeStudio: @escaping () -> Void = {},
        onOpenSettingsSearch: @escaping () -> Void = {},
        onOpenWelcomeWizard: @escaping () -> Void = {}
    ) {
        self.model = model
        self.onOpenAskAI = onOpenAskAI
        self.onOpenThemeStudio = onOpenThemeStudio
        self.onOpenSettingsSearch = onOpenSettingsSearch
        self.onOpenWelcomeWizard = onOpenWelcomeWizard
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            headerCard
            telemetryGrid
            if !model.sample.prefillProgress.isEmpty {
                prefillSection
            }
            if let notice = model.sample.diagnostic {
                wiredLimitWarning(notice)
            }
            Divider()
            quickActionRows
        }
        .padding(14)
        .frame(width: 320, alignment: .leading)
        .onAppear { model.setPopoverVisible(true) }
        .onDisappear { model.setPopoverVisible(false) }
    }

    private var headerCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Label("Basalt Engine", systemImage: "bolt.horizontal.circle.fill")
                    .font(.callout.weight(.semibold))
                Spacer()
                Text(verbatim: model.sample.badgeSummary)
                    .font(.caption.monospacedDigit().weight(.medium))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Color.accentColor.opacity(0.14), in: .capsule)
                    .frame(minWidth: 92, alignment: .center)
            }
            Text(verbatim: model.activeModelID)
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .padding(10)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 14))
    }

    private var telemetryGrid: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                metricCell(title: "Throughput", value: model.sample.formattedTokensPerSecond)
                metricCell(title: "GPU Load", value: model.sample.formattedGPUPercent)
                metricCell(title: "CPU Load", value: model.sample.formattedCPUPercent)
            }
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("Unified Memory")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text(verbatim: BinaryUnitFormatter.memoryRatio(
                        usedBytes: model.sample.gpuActiveBytes,
                        ceilingBytes: model.sample.umaCeilingBytes
                    ))
                    .font(.caption.monospacedDigit().weight(.semibold))
                }
                ProgressView(value: model.sample.memoryFraction)
                    .tint(model.sample.memoryFraction > 0.85 ? .orange : .accentColor)
            }
        }
    }

    private func metricCell(title: LocalizedStringKey, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(verbatim: value)
                .font(.callout.monospacedDigit().weight(.semibold))
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary.opacity(0.5), in: .rect(cornerRadius: 10))
    }

    private var prefillSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Active Prefill")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            ForEach(model.sample.prefillProgress) { item in
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        Text(verbatim: item.id)
                            .font(.caption2.monospaced())
                            .lineLimit(1)
                        Spacer()
                        Text(verbatim: "\(item.percentText) · \(item.processedTokens)/\(item.promptTokens) tok · \(item.etaText)")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                    ProgressView(value: item.fraction)
                        .controlSize(.small)
                }
            }
        }
    }

    private func wiredLimitWarning(_ notice: HardwareDiagnosticNotice) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Label("Wired GPU Limit Capped", systemImage: "exclamationmark.triangle.fill")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.orange)
            Text(verbatim: notice.sysctlCommand)
                .font(.caption2.monospaced())
                .lineLimit(2)
                .textSelection(.enabled)
            Button(model.copiedFixCommand ? "Copied sysctl Command" : "Copy sysctl Fix") {
                model.copyWiredLimitFix()
            }
            .controlSize(.small)
            .buttonStyle(.bordered)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.orange.opacity(0.12), in: .rect(cornerRadius: 10))
    }

    private var quickActionRows: some View {
        VStack(alignment: .leading, spacing: 6) {
            actionRow("AskAI / TalkAI Overlay", systemImage: "sparkles", action: onOpenAskAI)
            actionRow("Settings Search", systemImage: "magnifyingglass", action: onOpenSettingsSearch)
            actionRow("OKLCH Theme Studio", systemImage: "paintpalette", action: onOpenThemeStudio)
            actionRow("Welcome Wizard", systemImage: "wand.and.stars", action: onOpenWelcomeWizard)
        }
    }

    private func actionRow(
        _ title: LocalizedStringKey,
        systemImage: String,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Label(title, systemImage: systemImage)
                .font(.callout)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .buttonStyle(.plain)
    }
}
