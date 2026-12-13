import BasaltAppCore
import BasaltCore
import Observation
import SwiftUI

@Observable @MainActor
public final class WelcomeWizardModel {
    public private(set) var state: WelcomeWizardState

    @ObservationIgnored private let engineProvider: @Sendable () async -> EngineClient?
    @ObservationIgnored private let libraryProvider: @Sendable () async -> LibraryClient?
    @ObservationIgnored private let occupiedPortsProvider: @Sendable () async -> Set<Int>
    @ObservationIgnored private var epoch: UInt64 = 0

    public init(
        availableRAMBytes: Int64 = 24 * 1_073_741_824,
        engineProvider: @escaping @Sendable () async -> EngineClient? = { nil },
        libraryProvider: @escaping @Sendable () async -> LibraryClient? = { nil },
        occupiedPortsProvider: @escaping @Sendable () async -> Set<Int> = { [] }
    ) {
        self.state = WelcomeWizardState(availableRAMBytes: availableRAMBytes)
        self.engineProvider = engineProvider
        self.libraryProvider = libraryProvider
        self.occupiedPortsProvider = occupiedPortsProvider
    }

    public func send(_ action: WelcomeWizardAction) {
        WelcomeWizardReducer.reduce(&state, action)
    }

    public func checkServer() async {
        epoch &+= 1
        let token = epoch
        send(.serverChecking)
        let occupied = await occupiedPortsProvider()
        guard epoch == token else { return }
        if occupied.contains(state.preferredPort) {
            send(.serverPortConflict(port: state.preferredPort, occupied: occupied))
            return
        }
        guard let client = await engineProvider() else {
            guard epoch == token else { return }
            send(.serverUnreachable(String(localized: "Engine endpoint is not configured")))
            return
        }
        let healthy = await client.health()
        guard epoch == token else { return }
        if healthy {
            send(.serverHealthy(version: HealthResponse.version, port: state.preferredPort))
        } else {
            send(.serverUnreachable(String(localized: "Server did not respond on port \(state.preferredPort)")))
        }
    }

    public func refreshModels() async {
        epoch &+= 1
        let token = epoch
        guard let library = await libraryProvider() else { return }
        if let models = try? await library.models(), epoch == token {
            send(.modelsSynced(models.map(\.id)))
        }
    }

    public func downloadSelectedModel() async {
        let modelID = state.selectedModelID
        epoch &+= 1
        let token = epoch
        send(.downloadStarted(modelID))
        guard let library = await libraryProvider() else {
            send(.downloadFailed(modelID, String(localized: "Library client is unavailable")))
            return
        }
        do {
            try await library.download(modelID) { [weak self] done, total in
                let fraction = total > 0 ? Double(done) / Double(total) : 0
                Task { @MainActor [weak self] in
                    guard let self, self.epoch == token else { return }
                    self.send(.downloadProgressed(modelID, fraction))
                }
            }
            guard epoch == token else { return }
            send(.downloadFinished(modelID))
        } catch {
            guard epoch == token else { return }
            send(.downloadFailed(modelID, error.localizedDescription))
        }
    }

    public func runQuickTest() async {
        let prompt = state.testPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }
        epoch &+= 1
        let token = epoch
        send(.quickTestStarted)
        guard let client = await engineProvider() else {
            send(.quickTestFailed(String(localized: "Engine is not connected")))
            return
        }
        let started = ContinuousClock.now
        var reply = ""
        var chunks = 0
        var snapshot = ConversationSnapshot(id: ConversationID(), model: state.selectedModelID)
        snapshot.messages = [MessageSnapshot(id: MessageID(), role: .user, parts: [.text(prompt)])]
        let request = ChatRequest(snapshot)
        do {
            for try await delta in client.chat(request) {
                guard epoch == token else { return }
                if case .text(let chunk) = delta {
                    reply.append(chunk)
                    chunks += 1
                }
            }
            guard epoch == token else { return }
            let elapsed = ContinuousClock.now - started
            let seconds = max(0.05, Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18)
            let approxTokens = max(chunks, reply.split(whereSeparator: \.isWhitespace).count)
            send(.quickTestSucceeded(reply: reply, tokensPerSecond: Double(approxTokens) / seconds))
        } catch {
            guard epoch == token else { return }
            send(.quickTestFailed(error.localizedDescription))
        }
    }
}

public struct WelcomeWizardView: View {
    let model: WelcomeWizardModel
    let onFinish: () -> Void
    @Environment(\.colorScheme) private var colorScheme

    public init(
        model: WelcomeWizardModel,
        onFinish: @escaping () -> Void = {}
    ) {
        self.model = model
        self.onFinish = onFinish
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerSection
            stepProgressBar
            Divider()
            stepBody
                .frame(maxWidth: .infinity, minHeight: 210, alignment: .topLeading)
            Divider()
            navigationFooter
        }
        .padding(20)
        .frame(width: 600)
    }

    private var headerSection: some View {
        HStack(spacing: 12) {
            Image(systemName: "cube.transparent.fill")
                .font(.title)
                .foregroundStyle(Color.accentColor)
            VStack(alignment: .leading, spacing: 2) {
                Text("Welcome to Basalt")
                    .font(.title2.weight(.bold))
                Text("Verify your local MLX server, pick a model that fits your Mac, and run a test prompt.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var stepProgressBar: some View {
        HStack(spacing: 8) {
            ForEach(WelcomeWizardStep.allCases) { step in
                let isCurrent = model.state.step == step
                let isPast = step.rawValue < model.state.step.rawValue
                Button {
                    model.send(.selectStep(step))
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: isPast ? "checkmark.circle.fill" : step.systemImage)
                            .foregroundStyle(isCurrent || isPast ? Color.accentColor : Color.secondary)
                        Text(LocalizedStringKey(step.titleKey))
                            .font(.caption.weight(isCurrent ? .semibold : .regular))
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .frame(maxWidth: .infinity)
                    .background(
                        isCurrent ? Color.accentColor.opacity(0.16) : Color.secondary.opacity(0.08),
                        in: .rect(cornerRadius: 10)
                    )
                }
                .buttonStyle(.plain)
            }
        }
    }

    @ViewBuilder
    private var stepBody: some View {
        switch model.state.step {
        case .serverCheck:
            serverCheckStep
        case .modelSetup:
            modelSetupStep
        case .quickTest:
            quickTestStep
        }
    }
}

extension WelcomeWizardView {
    private var serverCheckStep: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Step 1 · Local REST Server Health")
                .font(.headline)
            HStack {
                Text("Loopback Port")
                    .font(.callout)
                Spacer()
                Text(verbatim: "http://127.0.0.1:\(model.state.preferredPort)")
                    .font(.callout.monospaced())
                    .foregroundStyle(.secondary)
            }
            serverStatusCard
            Button {
                Task { await model.checkServer() }
            } label: {
                Label("Check Server Now", systemImage: "arrow.clockwise")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(Color.white)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 7)
                    .background(Color.accentColor, in: .capsule)
            }
            .buttonStyle(.plain)
        }
    }

    @ViewBuilder
    private var serverStatusCard: some View {
        switch model.state.serverStatus {
        case .idle:
            Label("Ready to verify Basalt REST API health.", systemImage: "info.circle")
                .font(.callout)
                .foregroundStyle(.secondary)
        case .checking:
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text("Checking /api/v1/health…")
                    .font(.callout)
            }
        case .healthy(let version, let port):
            Label("Connected to Basalt v\(version) on port \(port)", systemImage: "checkmark.seal.fill")
                .font(.callout.weight(.medium))
                .foregroundStyle(.green)
        case .portConflict(let port, let suggested):
            VStack(alignment: .leading, spacing: 8) {
                Label("Port \(port) is already in use.", systemImage: "exclamationmark.triangle.fill")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(.orange)
                Button("Switch to Port \(suggested)") {
                    model.send(.applySuggestedPort(suggested))
                }
                .controlSize(.small)
                .buttonStyle(.borderedProminent)
            }
        case .unreachable(let message):
            Label(message, systemImage: "xmark.octagon.fill")
                .font(.callout)
                .foregroundStyle(.red)
        }
    }

    private var modelSetupStep: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Step 2 · Choose & Prepare Model")
                .font(.headline)
            ForEach(model.state.candidates) { candidate in
                let isSelected = model.state.selectedModelID == candidate.id
                HStack(spacing: 10) {
                    Image(systemName: isSelected ? "largecircle.fill.circle" : "circle")
                        .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(verbatim: candidate.displayName)
                            .font(.callout.weight(.semibold))
                        Text(verbatim: "\(candidate.id) · \(candidate.sizeLabel)")
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    Spacer()
                    candidateBadge(candidate)
                }
                .padding(10)
                .background(
                    isSelected ? Color.accentColor.opacity(0.12) :
                        (colorScheme == .dark ? Color.white.opacity(0.05) : Color.black.opacity(0.03)),
                    in: .rect(cornerRadius: 10)
                )
                .onTapGesture { model.send(.selectModel(candidate.id)) }
            }
            let isReady = model.state.selectedCandidate?.downloadState == .ready
            Button {
                Task { await model.downloadSelectedModel() }
            } label: {
                Label("Download Selected Model", systemImage: "arrow.down.circle")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(isReady ? Color.secondary : Color.white)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(
                        isReady ? Color.secondary.opacity(0.18) : Color.accentColor,
                        in: .capsule
                    )
            }
            .buttonStyle(.plain)
            .disabled(isReady)
        }
    }

    @ViewBuilder
    private func candidateBadge(_ candidate: WizardModelCandidate) -> some View {
        switch candidate.downloadState {
        case .notDownloaded:
            Text(candidate.fitsThisMac ? "Fits Mac" : "Large")
                .font(.caption2.weight(.semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background((candidate.fitsThisMac ? Color.green : Color.orange).opacity(0.16), in: .capsule)
        case .downloading(let progress):
            Text(verbatim: String(format: "%.0f%%", progress * 100))
                .font(.caption2.monospacedDigit().weight(.semibold))
        case .ready:
            Label("Downloaded", systemImage: "checkmark.circle.fill")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.green)
        case .failed:
            Text("Retry")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.red)
        }
    }
}

extension WelcomeWizardView {
    private var quickTestStep: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Step 3 · Run Quick Prompt Test")
                .font(.headline)
            TextField(
                "Prompt",
                text: Binding(
                    get: { model.state.testPrompt },
                    set: { model.send(.testPromptChanged($0)) }
                )
            )
            .textFieldStyle(.roundedBorder)
            Button {
                Task { await model.runQuickTest() }
            } label: {
                Label("Run Quick Test", systemImage: "play.fill")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(Color.white)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 7)
                    .background(Color.accentColor, in: .capsule)
            }
            .buttonStyle(.plain)
            quickTestResultView
        }
    }

    @ViewBuilder
    private var quickTestResultView: some View {
        switch model.state.quickTestStatus {
        case .idle:
            Text("Sends a single streaming request to /v1/chat/completions.")
                .font(.caption)
                .foregroundStyle(.secondary)
        case .running:
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text("Generating response…")
                    .font(.callout)
            }
        case .succeeded(let reply, let tps):
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Label("Verified", systemImage: "checkmark.seal.fill")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.green)
                    Spacer()
                    Text(verbatim: String(format: "%.1f tok/s", tps))
                        .font(.caption.monospacedDigit().weight(.semibold))
                }
                Text(reply)
                    .font(.callout)
                    .lineLimit(4)
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.green.opacity(0.10), in: .rect(cornerRadius: 10))
        case .failed(let message):
            Label(message, systemImage: "exclamationmark.triangle.fill")
                .font(.callout)
                .foregroundStyle(.red)
        }
    }

    private var navigationFooter: some View {
        let canProceed = model.state.canAdvance
        return HStack {
            if model.state.step != .serverCheck {
                Button("Back") { model.send(.previousStep) }
                    .buttonStyle(.bordered)
            }
            Spacer()
            if model.state.step == .quickTest {
                Button {
                    model.send(.complete)
                    onFinish()
                } label: {
                    Text("Finish Setup")
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(canProceed ? Color.white : Color.secondary)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 7)
                        .background(canProceed ? Color.accentColor : Color.secondary.opacity(0.22), in: .capsule)
                }
                .buttonStyle(.plain)
                .disabled(!canProceed)
            } else {
                Button {
                    model.send(.nextStep)
                } label: {
                    Text("Continue")
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(canProceed ? Color.white : Color.secondary)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 7)
                        .background(canProceed ? Color.accentColor : Color.secondary.opacity(0.22), in: .capsule)
                }
                .buttonStyle(.plain)
                .disabled(!canProceed)
            }
        }
    }
}
