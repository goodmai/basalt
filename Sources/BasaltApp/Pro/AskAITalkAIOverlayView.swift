import AppKit
import BasaltAppCore
import BasaltCore
import Observation
import SwiftUI

@Observable @MainActor
public final class AskAITalkAIViewModel {
    public var lifecycle: OverlayLifecycleState = .open(.askAI)
    public var hotKey: HotKeyBinding = .defaultAskAI
    public var isRecordingHotKey = false
    public var draft = ""
    public var reply = ""
    public var errorMessage: String?
    public var isStreaming = false
    public var isListening = false
    public var handsFree = false
    public var screenCaptureBytes: Data?
    public var placeholderContext: PromptPlaceholderContext
    public var modelID: String

    @ObservationIgnored private let engineProvider: @Sendable () async -> EngineClient?
    @ObservationIgnored private let captureScreenAction: @Sendable () async -> Data?
    @ObservationIgnored private var streamTask: Task<Void, Never>?
    @ObservationIgnored private var requestEpoch: UInt64 = 0

    public init(
        modelID: String = AppModel.defaultModel,
        placeholderContext: PromptPlaceholderContext = PromptPlaceholderContext(),
        engineProvider: @escaping @Sendable () async -> EngineClient? = { nil },
        captureScreen: @escaping @Sendable () async -> Data? = { nil }
    ) {
        self.modelID = modelID
        self.placeholderContext = placeholderContext
        self.engineProvider = engineProvider
        self.captureScreenAction = captureScreen
    }

    isolated deinit {
        streamTask?.cancel()
    }

    public var mode: OverlayMode {
        lifecycle.activeMode ?? .askAI
    }

    public var resolvedPrompt: String {
        PromptPlaceholderResolver.resolve(draft, context: placeholderContext)
    }

    public func open(mode: OverlayMode = .askAI) {
        lifecycle = .open(mode)
        errorMessage = nil
    }

    public func switchMode(_ newMode: OverlayMode) {
        cancelInFlight()
        lifecycle = .open(newMode)
        isListening = false
        errorMessage = nil
    }

    private static func makeSubmitSnapshot(prompt: String, modelID: String, capture: Data?) -> ConversationSnapshot {
        var parts: [MessagePart] = [.text(prompt)]
        if let capture, !capture.isEmpty {
            parts.append(
                .attachment(
                    AttachmentPart(
                        name: "screen-capture.png",
                        kind: "image/png",
                        perceived: "Screen capture PNG (\(capture.count) bytes) attached."
                    )
                )
            )
        }
        var snapshot = ConversationSnapshot(id: ConversationID(), model: modelID)
        snapshot.messages = [MessageSnapshot(id: MessageID(), role: .user, parts: parts)]
        return snapshot
    }

    public func handleEscape() {
        close()
    }

    public func close() {
        cancelInFlight()
        isListening = false
        isRecordingHotKey = false
        lifecycle = .closed
    }

    public func applyQuickCommand(_ command: OverlayQuickCommand) {
        draft = PromptPlaceholderResolver.resolve(command.promptTemplate, context: placeholderContext)
    }

    public func insertPlaceholder(_ placeholder: PromptPlaceholder) {
        if draft.isEmpty || draft.hasSuffix(" ") {
            draft.append(placeholder.rawValue)
        } else {
            draft.append(" \(placeholder.rawValue)")
        }
    }

    public func updateHotKey(_ binding: HotKeyBinding) {
        guard binding.isValid else { return }
        hotKey = binding
        isRecordingHotKey = false
    }

    public func captureScreen() async {
        let epoch = requestEpoch
        let data = await captureScreenAction()
        guard epoch == requestEpoch else { return }
        screenCaptureBytes = data
    }

    public func toggleVoiceListening() {
        isListening.toggle()
        if !isListening {
            errorMessage = nil
        }
    }

    public func submit() {
        let prompt = resolvedPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }
        cancelInFlight()
        requestEpoch &+= 1
        let epoch = requestEpoch
        isStreaming = true
        reply = ""
        errorMessage = nil
        let targetModel = modelID
        let provider = engineProvider
        let snapshot = Self.makeSubmitSnapshot(prompt: prompt, modelID: targetModel, capture: screenCaptureBytes)
        streamTask = Task { [weak self] in
            guard let client = await provider() else {
                await MainActor.run {
                    guard let self, self.requestEpoch == epoch else { return }
                    self.isStreaming = false
                    self.errorMessage = String(localized: "Engine is not connected")
                }
                return
            }
            let request = ChatRequest(snapshot)
            do {
                for try await delta in client.chat(request) {
                    if Task.isCancelled { break }
                    await MainActor.run {
                        guard let self, self.requestEpoch == epoch else { return }
                        if case .text(let chunk) = delta {
                            self.reply.append(chunk)
                        }
                    }
                }
                await MainActor.run {
                    guard let self, self.requestEpoch == epoch else { return }
                    self.isStreaming = false
                }
            } catch {
                await MainActor.run {
                    guard let self, self.requestEpoch == epoch else { return }
                    self.isStreaming = false
                    if !Task.isCancelled {
                        self.errorMessage = error.localizedDescription
                    }
                }
            }
        }
    }

    public func cancelInFlight() {
        requestEpoch &+= 1
        streamTask?.cancel()
        streamTask = nil
        isStreaming = false
    }
}

public struct AskAITalkAIOverlayView: View {
    @Bindable var viewModel: AskAITalkAIViewModel
    let onPromote: () -> Void
    let onClose: () -> Void
    @Environment(\.colorScheme) private var colorScheme

    public init(
        viewModel: AskAITalkAIViewModel,
        onPromote: @escaping () -> Void = {},
        onClose: @escaping () -> Void = {}
    ) {
        self.viewModel = viewModel
        self.onPromote = onPromote
        self.onClose = onClose
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            headerRow
            if viewModel.mode == .askAI {
                askInputBar
                commandAndPlaceholderStrip
            } else {
                talkAIPanel
            }
            if !viewModel.reply.isEmpty || viewModel.isStreaming {
                responseCard
            }
            if let errorMessage = viewModel.errorMessage {
                Label(errorMessage, systemImage: "exclamationmark.triangle.fill")
                    .font(.callout)
                    .foregroundStyle(.red)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.red.opacity(0.10), in: .rect(cornerRadius: 12))
            }
            footerRow
        }
        .padding(16)
        .frame(width: 640)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 22))
        .onExitCommand {
            viewModel.handleEscape()
            onClose()
        }
    }

    private var headerRow: some View {
        HStack(spacing: 10) {
            Picker("Mode", selection: Binding(
                get: { viewModel.mode },
                set: { viewModel.switchMode($0) }
            )) {
                Text("AskAI").tag(OverlayMode.askAI)
                Text("TalkAI").tag(OverlayMode.talkAI)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 170)

            Spacer()

            Button {
                Task { await viewModel.captureScreen() }
            } label: {
                Label(
                    viewModel.screenCaptureBytes == nil ? "Capture Screen" : "Screen Attached",
                    systemImage: viewModel.screenCaptureBytes == nil ? "camera.viewfinder" : "checkmark.circle.fill"
                )
                .font(.caption.weight(.medium))
                .foregroundStyle(.primary)
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(
                    colorScheme == .dark ? Color.white.opacity(0.12) : Color.black.opacity(0.07),
                    in: .capsule
                )
            }
            .buttonStyle(.plain)

            Text(verbatim: viewModel.hotKey.displayLabel)
                .font(.caption.monospaced().weight(.semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(.quaternary, in: .capsule)

            Button {
                viewModel.handleEscape()
                onClose()
            } label: {
                Image(systemName: "xmark")
                    .font(.caption.weight(.bold))
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Close Overlay")
        }
    }
}

extension AskAITalkAIOverlayView {
    private var askInputBar: some View {
        HStack(spacing: 10) {
            Image(systemName: "sparkles")
                .font(.title3)
                .foregroundStyle(.tint)
            TextField("Ask anything or type {{clipboard}}…", text: $viewModel.draft)
                .textFieldStyle(.plain)
                .font(.body)
                .onSubmit { viewModel.submit() }
            if viewModel.isStreaming {
                Button {
                    viewModel.cancelInFlight()
                } label: {
                    Image(systemName: "stop.fill")
                        .font(.caption.weight(.bold))
                        .foregroundStyle(Color.white)
                        .frame(width: 28, height: 28)
                        .background(Color.red, in: .circle)
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Stop")
            } else {
                let canSubmit = !viewModel.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                Button {
                    viewModel.submit()
                } label: {
                    Image(systemName: "arrow.up")
                        .font(.caption.weight(.bold))
                        .foregroundStyle(Color.white)
                        .frame(width: 28, height: 28)
                        .background(canSubmit ? Color.accentColor : Color.secondary.opacity(0.45), in: .circle)
                }
                .buttonStyle(.plain)
                .disabled(!canSubmit)
                .accessibilityLabel("Send")
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(
            colorScheme == .dark ? Color.white.opacity(0.07) : Color.black.opacity(0.05),
            in: .rect(cornerRadius: 14)
        )
    }

    private var commandAndPlaceholderStrip: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                ForEach(OverlayQuickCommand.defaults) { cmd in
                    Button {
                        viewModel.applyQuickCommand(cmd)
                    } label: {
                        Label(LocalizedStringKey(cmd.titleKey), systemImage: cmd.systemImage)
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.primary)
                            .lineLimit(1)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(
                                colorScheme == .dark ? Color.white.opacity(0.11) : Color.black.opacity(0.06),
                                in: .capsule
                            )
                    }
                    .buttonStyle(.plain)
                }
            }
            let firstRow = Array(PromptPlaceholder.allCases.prefix(5))
            let secondRow = Array(PromptPlaceholder.allCases.dropFirst(5))
            VStack(alignment: .leading, spacing: 5) {
                placeholderRow(firstRow)
                placeholderRow(secondRow)
            }
        }
    }

    private func placeholderRow(_ tokens: [PromptPlaceholder]) -> some View {
        HStack(spacing: 6) {
            ForEach(tokens) { token in
                Button {
                    viewModel.insertPlaceholder(token)
                } label: {
                    Text(verbatim: token.rawValue)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.primary)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(
                            colorScheme == .dark ? Color.white.opacity(0.10) : Color.black.opacity(0.06),
                            in: .capsule
                        )
                }
                .buttonStyle(.plain)
            }
        }
    }
}

extension AskAITalkAIOverlayView {
    private var talkAIPanel: some View {
        HStack(spacing: 14) {
            Button {
                viewModel.toggleVoiceListening()
            } label: {
                ZStack {
                    Circle()
                        .fill(viewModel.isListening ? Color.red.opacity(0.18) : Color.accentColor.opacity(0.16))
                        .frame(width: 52, height: 52)
                    Image(systemName: viewModel.isListening ? "waveform.circle.fill" : "mic.fill")
                        .font(.title2)
                        .foregroundStyle(viewModel.isListening ? Color.red : Color.accentColor)
                }
            }
            .buttonStyle(.plain)
            .accessibilityLabel(viewModel.isListening ? "Stop Listening" : "Start Listening")

            VStack(alignment: .leading, spacing: 4) {
                Text(viewModel.isListening ? "Listening for speech…" : "Realtime Voice Ready")
                    .font(.headline)
                Text("Press Space or click the microphone to speak with \(viewModel.modelID)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer()
            Toggle("Hands-Free", isOn: $viewModel.handsFree)
                .toggleStyle(.switch)
                .controlSize(.small)
        }
        .padding(14)
        .background(
            colorScheme == .dark ? Color.white.opacity(0.06) : Color.black.opacity(0.04),
            in: .rect(cornerRadius: 14)
        )
    }

    private var responseCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Response")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if viewModel.isStreaming {
                    ProgressView().controlSize(.mini)
                }
            }
            Text(viewModel.reply.isEmpty ? "…" : viewModel.reply)
                .font(.body)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(12)
        .background(
            colorScheme == .dark ? Color.white.opacity(0.05) : Color.black.opacity(0.03),
            in: .rect(cornerRadius: 14)
        )
    }

    private var footerRow: some View {
        HStack(spacing: 10) {
            Text(verbatim: viewModel.modelID)
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer()
            Text("Esc close")
                .font(.caption)
                .foregroundStyle(.secondary)
            Button(action: onPromote) {
                Text("Open in Chat")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.white)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 5)
                    .background(Color.accentColor, in: .capsule)
            }
            .buttonStyle(.plain)
        }
    }
}
