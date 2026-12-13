import Foundation

public enum WelcomeWizardStep: Int, CaseIterable, Sendable, Equatable, Identifiable {
    case serverCheck = 0
    case modelSetup = 1
    case quickTest = 2

    public var id: Int { rawValue }

    public var titleKey: String {
        switch self {
        case .serverCheck: "Server Check"
        case .modelSetup: "Model Setup"
        case .quickTest: "Quick Test"
        }
    }

    public var systemImage: String {
        switch self {
        case .serverCheck: "server.rack"
        case .modelSetup: "square.stack.3d.up"
        case .quickTest: "sparkles"
        }
    }
}

public enum ServerCheckStatus: Sendable, Equatable {
    case idle
    case checking
    case healthy(version: String, port: Int)
    case portConflict(port: Int, suggestedPort: Int)
    case unreachable(String)

    public var isHealthy: Bool {
        if case .healthy = self { true } else { false }
    }
}

public enum WizardModelDownloadState: Sendable, Equatable {
    case notDownloaded
    case downloading(progress: Double)
    case ready
    case failed(String)
}

public struct WizardModelCandidate: Identifiable, Sendable, Equatable {
    public let id: String
    public let displayName: String
    public let requiredBytes: Int64
    public let fitsThisMac: Bool
    public var downloadState: WizardModelDownloadState

    public init(
        id: String,
        displayName: String,
        requiredBytes: Int64,
        fitsThisMac: Bool,
        downloadState: WizardModelDownloadState = .notDownloaded
    ) {
        self.id = id
        self.displayName = displayName
        self.requiredBytes = requiredBytes
        self.fitsThisMac = fitsThisMac
        self.downloadState = downloadState
    }

    public var sizeLabel: String {
        BinaryUnitFormatter.gibibytes(requiredBytes)
    }

    public static func recommended(availableBytes: Int64) -> [WizardModelCandidate] {
        let items: [(String, String, Int64)] = [
            ("mlx-community/gemma-4-12B-it-qat-4bit", "Gemma 4 12B QAT 4-bit", 7_516_192_768),
            ("LiquidAI/LFM2.5-8B-A1B-MLX-4bit", "LFM 2.5 8B-A1B 4-bit", 4_831_838_208),
            ("mlx-community/Qwen3-4B-4bit", "Qwen 3 4B 4-bit", 2_684_354_560),
        ]
        return items.map { id, name, bytes in
            WizardModelCandidate(
                id: id,
                displayName: name,
                requiredBytes: bytes,
                fitsThisMac: bytes <= availableBytes,
                downloadState: .notDownloaded
            )
        }
    }
}

public enum QuickTestStatus: Sendable, Equatable {
    case idle
    case running
    case succeeded(reply: String, tokensPerSecond: Double)
    case failed(String)

    public var isSucceeded: Bool {
        if case .succeeded = self { true } else { false }
    }
}

public struct WelcomeWizardState: Sendable, Equatable {
    public var step: WelcomeWizardStep = .serverCheck
    public var preferredPort: Int = 8_080
    public var serverStatus: ServerCheckStatus = .idle
    public var candidates: [WizardModelCandidate]
    public var selectedModelID: String
    public var testPrompt: String = "Explain Apple Silicon unified memory in one sentence."
    public var quickTestStatus: QuickTestStatus = .idle
    public var isCompleted: Bool = false

    public init(availableRAMBytes: Int64 = 16 * 1_073_741_824) {
        let list = WizardModelCandidate.recommended(availableBytes: availableRAMBytes)
        self.candidates = list
        self.selectedModelID = list.first(where: \.fitsThisMac)?.id ?? list[0].id
    }

    public var selectedCandidate: WizardModelCandidate? {
        candidates.first { $0.id == selectedModelID }
    }

    public var canAdvance: Bool {
        switch step {
        case .serverCheck:
            serverStatus.isHealthy
        case .modelSetup:
            selectedCandidate?.downloadState == .ready
        case .quickTest:
            quickTestStatus.isSucceeded
        }
    }
}

public enum WelcomeWizardAction: Sendable, Equatable {
    case selectStep(WelcomeWizardStep)
    case nextStep
    case previousStep
    case serverChecking
    case serverHealthy(version: String, port: Int)
    case serverPortConflict(port: Int, occupied: Set<Int>)
    case serverUnreachable(String)
    case applySuggestedPort(Int)
    case modelsSynced([String])
    case selectModel(String)
    case downloadStarted(String)
    case downloadProgressed(String, Double)
    case downloadFinished(String)
    case downloadFailed(String, String)
    case testPromptChanged(String)
    case quickTestStarted
    case quickTestSucceeded(reply: String, tokensPerSecond: Double)
    case quickTestFailed(String)
    case complete
}

public enum WelcomeWizardReducer {
    public static func reduce(_ state: inout WelcomeWizardState, _ action: WelcomeWizardAction) {
        switch action {
        case .selectStep(let step):
            state.step = step
        case .nextStep:
            if let next = WelcomeWizardStep(rawValue: state.step.rawValue + 1), state.canAdvance {
                state.step = next
            }
        case .previousStep:
            if let prev = WelcomeWizardStep(rawValue: state.step.rawValue - 1) {
                state.step = prev
            }
        case .serverChecking, .serverHealthy, .serverPortConflict, .serverUnreachable, .applySuggestedPort:
            reduceServer(&state, action)
        case .modelsSynced, .selectModel, .downloadStarted, .downloadProgressed, .downloadFinished, .downloadFailed:
            reduceModels(&state, action)
        case .testPromptChanged(let prompt):
            state.testPrompt = prompt
        case .quickTestStarted:
            state.quickTestStatus = .running
        case .quickTestSucceeded(let reply, let tps):
            state.quickTestStatus = .succeeded(reply: reply, tokensPerSecond: max(0, tps))
        case .quickTestFailed(let message):
            state.quickTestStatus = .failed(message)
        case .complete:
            state.isCompleted = true
        }
    }

    private static func reduceServer(_ state: inout WelcomeWizardState, _ action: WelcomeWizardAction) {
        switch action {
        case .serverChecking:
            state.serverStatus = .checking
        case .serverHealthy(let version, let port):
            state.preferredPort = port
            state.serverStatus = .healthy(version: version, port: port)
        case .serverPortConflict(let port, let occupied):
            let suggested = PortConflictResolver.resolve(preferred: port + 1, occupied: occupied) ?? (port + 1)
            state.serverStatus = .portConflict(port: port, suggestedPort: suggested)
        case .serverUnreachable(let message):
            state.serverStatus = .unreachable(message)
        case .applySuggestedPort(let port):
            state.preferredPort = port
            state.serverStatus = .idle
        default:
            break
        }
    }

    private static func reduceModels(_ state: inout WelcomeWizardState, _ action: WelcomeWizardAction) {
        switch action {
        case .modelsSynced(let installedIDs):
            let installed = Set(installedIDs)
            for idx in state.candidates.indices where installed.contains(state.candidates[idx].id) {
                state.candidates[idx].downloadState = .ready
            }
        case .selectModel(let id):
            state.selectedModelID = id
        case .downloadStarted(let id):
            updateCandidate(&state, id: id, downloadState: .downloading(progress: 0))
        case .downloadProgressed(let id, let progress):
            updateCandidate(&state, id: id, downloadState: .downloading(progress: min(max(0, progress), 1)))
        case .downloadFinished(let id):
            updateCandidate(&state, id: id, downloadState: .ready)
        case .downloadFailed(let id, let message):
            updateCandidate(&state, id: id, downloadState: .failed(message))
        default:
            break
        }
    }

    private static func updateCandidate(
        _ state: inout WelcomeWizardState,
        id: String,
        downloadState: WizardModelDownloadState
    ) {
        guard let idx = state.candidates.firstIndex(where: { $0.id == id }) else { return }
        state.candidates[idx].downloadState = downloadState
    }
}
