import BasaltCore
import Darwin
import Foundation
import Metal
import MLX
import MLXLMCommon

public enum ResidencyRefreshSuppressionReason: String, Sendable, Codable, Equatable, CaseIterable {
    case bulkWeightLoading = "bulk_weight_loading"
    case approachingWiredLimit = "approaching_wired_limit"
    case wiredLimitDisabled = "wired_limit_disabled"
    case invalidMemoryBudget = "invalid_memory_budget"
}

public enum ResidencyRefreshLoadDecision: Sendable, Codable, Equatable {
    case preserveUserOverride(value: String)
    case suppress(reason: ResidencyRefreshSuppressionReason)
    case enableRefresh(intervalMS: Int)

    public var shouldEnableRefresh: Bool {
        if case .enableRefresh = self { return true }
        return false
    }

    public var shouldSuppress: Bool {
        if case .suppress = self { return true }
        return false
    }

    public var shouldModifyEnvironment: Bool {
        if case .preserveUserOverride = self { return false }
        return true
    }

    public var environmentValue: String {
        switch self {
        case .preserveUserOverride(let value): value
        case .suppress: ResidencyRefreshLoadPolicy.disabledValue
        case .enableRefresh(let intervalMS): "\(intervalMS)"
        }
    }
}

public struct ResidencyRefreshLoadThresholds: Sendable, Codable, Equatable {
    public static let defaultMaxWiredFraction: Double = 0.85
    public static let defaultMinHeadroomBytes: Int64 = 1_536 * 1_048_576
    public static let defaultRefreshIntervalMS: Int = 1_000
    public static let standard = ResidencyRefreshLoadThresholds()

    public let maxWiredFraction: Double
    public let minHeadroomBytes: Int64
    public let refreshIntervalMS: Int

    public init(
        maxWiredFraction: Double = defaultMaxWiredFraction,
        minHeadroomBytes: Int64 = defaultMinHeadroomBytes,
        refreshIntervalMS: Int = defaultRefreshIntervalMS
    ) {
        self.maxWiredFraction = maxWiredFraction
        self.minHeadroomBytes = minHeadroomBytes
        self.refreshIntervalMS = refreshIntervalMS
    }
}

public struct ResidencyRefreshLoadRequest: Sendable, Codable, Equatable {
    public let estimatedModelBytes: Int64
    public let estimatedDrafterBytes: Int64
    public let wiredLimitBytes: Int64
    public let isBulkLoading: Bool
    public let wiresWorkingSet: Bool

    public init(
        estimatedModelBytes: Int64,
        estimatedDrafterBytes: Int64 = 0,
        wiredLimitBytes: Int64,
        isBulkLoading: Bool,
        wiresWorkingSet: Bool = true
    ) {
        self.estimatedModelBytes = estimatedModelBytes
        self.estimatedDrafterBytes = estimatedDrafterBytes
        self.wiredLimitBytes = wiredLimitBytes
        self.isBulkLoading = isBulkLoading
        self.wiresWorkingSet = wiresWorkingSet
    }

    public var estimatedFootprintBytes: Int64? {
        guard estimatedModelBytes >= 0, estimatedDrafterBytes >= 0 else { return nil }
        let (total, overflow) = estimatedModelBytes.addingReportingOverflow(estimatedDrafterBytes)
        return overflow ? nil : total
    }
}

public enum ResidencyRefreshLoadPolicy {
    public static let environmentKey = "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS"
    public static let disabledValue = "0"

    public static func evaluate(
        _ request: ResidencyRefreshLoadRequest,
        userOverride: String? = nil,
        thresholds: ResidencyRefreshLoadThresholds = .standard
    ) -> ResidencyRefreshLoadDecision {
        if let userOverride {
            return .preserveUserOverride(value: userOverride)
        }
        guard request.wiresWorkingSet else {
            return .suppress(reason: .wiredLimitDisabled)
        }
        guard request.wiredLimitBytes > 0,
              thresholds.refreshIntervalMS > 0,
              thresholds.minHeadroomBytes >= 0,
              thresholds.maxWiredFraction.isFinite,
              thresholds.maxWiredFraction > 0,
              thresholds.maxWiredFraction <= 1.0,
              let totalFootprint = request.estimatedFootprintBytes
        else {
            return .suppress(reason: .invalidMemoryBudget)
        }
        let headroom = Int128(request.wiredLimitBytes) - Int128(totalFootprint)
        let fractionLimit = wiredFractionLimit(
            wiredLimitBytes: request.wiredLimitBytes,
            maxWiredFraction: thresholds.maxWiredFraction
        )
        if totalFootprint >= fractionLimit || headroom < Int128(thresholds.minHeadroomBytes) {
            return .suppress(reason: .approachingWiredLimit)
        }
        if request.isBulkLoading {
            return .suppress(reason: .bulkWeightLoading)
        }
        return .enableRefresh(intervalMS: thresholds.refreshIntervalMS)
    }

    private static func wiredFractionLimit(wiredLimitBytes: Int64, maxWiredFraction: Double) -> Int64 {
        if maxWiredFraction >= 1.0 {
            return wiredLimitBytes
        }
        let scaled = (Double(wiredLimitBytes) * maxWiredFraction).rounded(.down)
        if !scaled.isFinite || scaled >= Double(Int64.max) {
            return wiredLimitBytes
        }
        if scaled <= 0 {
            return 0
        }
        return min(wiredLimitBytes, Int64(scaled))
    }
}

struct ResidencyLoadGuard: Sendable {
    let directory: URL
    let estimatedModelBytes: Int64
    let wiredLimitBytes: Int64
    let epoch: ModelEpoch
    let pausedKeepAlive: MetalResidencyKeepAlive?
}

struct ResidencyGuardedLoadResult: Sendable {
    let source: URL
    let ropeStatus: ModelRoPEStatus
    let assistantPlan: MTPAssistantPlan
    let loaded: ModelContainer
    let computedActiveBytes: UInt64
    let specialClosers: Set<String>
    let capabilities: ModelCapabilities?
    let drafts: Bool
}

extension MLXInferenceEngine {
    static func resolveTurnToken(in tokenizer: any MLXLMCommon::Tokenizer) -> Int? {
        for piece in ["<|im_start|>", "<|start_header_id|>", "<start_of_turn>", "<|turn>", "<turn|>", "<s>"] {
            if let id = tokenizer.convertTokenToId(piece) {
                return id
            }
        }
        return nil
    }

    static func validateLoadedModel(_ model: any LanguageModel, modelPath: String) throws(BasaltError) {
        let family: String
        switch model {
        case is GigaChat35OmniModel: family = "gigachat3_5"
        case is GigaChat4Model: family = "gigachat4"
        case is GigaChatAudioModel: family = "gigachat_audio"
        case is KimiK2Model: family = "kimi_k2"
        case is BailingHybridModel: family = "bailing_hybrid"
        case is any LatentMLACacheModel: family = "deepseek_v3"
        default: return
        }
        do {
            try model.prepare()
        } catch {
            throw .modelConfigurationInvalid(path: modelPath, reason: "\(family) MLA projection validation failed: \(error.localizedDescription)")
        }
    }

    func startResidencyKeepAliveIfNeeded() async {
        let limit = wiredLimitBytes.map(Int64.init) ?? Self.metalWorkingSetLimitBytes()
        let request = ResidencyRefreshLoadRequest(
            estimatedModelBytes: Int64(clamping: loadedWeightBytes.active),
            estimatedDrafterBytes: Int64(clamping: loadedWeightBytes.drafter),
            wiredLimitBytes: limit,
            isBulkLoading: false,
            wiresWorkingSet: configuration.wiresWorkingSet
        )
        guard ResidencyRefreshLoadPolicy.evaluate(request).shouldEnableRefresh else {
            await stopResidencyKeepAlive()
            return
        }
        await attachResidencyKeepAlive(using: nil)
    }

    func attachResidencyKeepAlive(using customKeepAlive: MetalResidencyKeepAlive?) async {
        let epoch = modelEpoch
        let keys: [String]
        if let container {
            keys = await Self.selectRepresentativeResidentTensorKeys(in: container)
        } else {
            keys = []
        }
        guard epoch == modelEpoch else { return }
        let (keepAlive, shouldStart) = await resolveResidencyKeepAlive(customKeepAlive, epoch: epoch)
        guard let keepAlive, epoch == modelEpoch else { return }
        if !keys.isEmpty {
            await keepAlive.attachResidentTouch(trackedCount: keys.count) { [weak self] in
                await self?.touchResidentParametersIfIdle(epoch: epoch, keys: keys) ?? 0
            }
        } else {
            await keepAlive.clearResidentTouch()
        }
        guard epoch == modelEpoch else {
            await withTaskCancellationShield { await keepAlive.stop() }
            return
        }
        if shouldStart {
            await keepAlive.start()
        } else {
            await keepAlive.recordActivity()
        }
    }

    private func resolveResidencyKeepAlive(
        _ customKeepAlive: MetalResidencyKeepAlive?,
        epoch: ModelEpoch
    ) async -> (MetalResidencyKeepAlive?, Bool) {
        if let customKeepAlive {
            let previous = residencyKeepAlive
            if previous !== customKeepAlive {
                residencyKeepAlive = nil
                await withTaskCancellationShield { await previous?.stop() }
            }
            guard epoch == modelEpoch else { return (nil, false) }
            residencyKeepAlive = customKeepAlive
            return (customKeepAlive, true)
        }
        if let existing = residencyKeepAlive {
            return (existing, false)
        }
        let created = MetalResidencyKeepAlive()
        residencyKeepAlive = created
        return (created, true)
    }

    func noteResidencyKeepAliveActivity() async {
        await residencyKeepAlive?.recordActivity()
    }

    func stopResidencyKeepAlive() async {
        let keepAlive = residencyKeepAlive
        residencyKeepAlive = nil
        await withTaskCancellationShield {
            await keepAlive?.stop()
        }
    }

    public func residencyKeepAliveTelemetry() async -> MetalKeepAliveTelemetry? {
        await residencyKeepAlive?.telemetry()
    }
}

extension MLXInferenceEngine {
    static let maxKeepAliveResidentTensors = 32
    static let minKeepAliveTensorBytes = 4096
    static let fallbackKeepAliveTensorBytes = 64

    package static let residencyRefreshEnvironment: [(name: String, value: String)] = [
        (ResidencyRefreshLoadPolicy.environmentKey, ResidencyRefreshLoadPolicy.disabledValue),
    ]

    package static func applyEnvironmentDefaults(
        _ entries: [(name: String, value: String)],
        setValue: (String, String, Int32) -> Int32 = { setenv($0, $1, $2) }
    ) {
        for entry in entries {
            _ = setValue(entry.name, entry.value, 0)
        }
    }

    static func selectRepresentativeResidentTensorKeys(in container: ModelContainer) async -> [String] {
        await container.perform { context in
            let flattened = context.model.parameters().flattened()
            var candidates = flattened.compactMap { (key, array) -> String? in
                array.size > 0 && array.nbytes >= minKeepAliveTensorBytes ? key : nil
            }
            if candidates.isEmpty {
                candidates = flattened.compactMap { (key, array) -> String? in
                    array.size > 0 && array.nbytes >= fallbackKeepAliveTensorBytes ? key : nil
                }
            }
            candidates.sort()
            guard candidates.count > maxKeepAliveResidentTensors else { return candidates }
            let limit = maxKeepAliveResidentTensors
            var selected: [String] = []
            selected.reserveCapacity(limit)
            for idx in 0 ..< limit {
                let sourceIndex = (idx * (candidates.count - 1)) / (limit - 1)
                selected.append(candidates[sourceIndex])
            }
            return selected
        }
    }

    func touchResidentParametersIfIdle(epoch: ModelEpoch, keys: [String]) async -> Int {
        guard epoch == modelEpoch, launches.isEmpty, let container, !keys.isEmpty else {
            return 0
        }
        return await container.perform { context in
            context.model.evaluating {
                let params = Dictionary(
                    context.model.parameters().flattened(),
                    uniquingKeysWith: { first, _ in first }
                )
                var touched = 0
                var acc = MLXArray(Float(0))
                for key in keys {
                    guard let tensor = params[key], tensor.size > 0 else { continue }
                    acc = acc + tensor.reshaped(-1)[0].asType(.float32)
                    touched += 1
                }
                if touched > 0 {
                    eval(acc)
                }
                return touched
            }
        }
    }
}

extension MLXInferenceEngine {
    package static func metalWorkingSetLimitBytes() -> Int64 {
        if let device = MTLCreateSystemDefaultDevice() {
            let recommended = Int64(clamping: device.recommendedMaxWorkingSetSize)
            if recommended > 0 { return recommended }
        }
        return Int64(clamping: ProcessInfo.processInfo.physicalMemory / 4 * 3)
    }

    package static func estimatedCheckpointWeightBytes(
        in directory: URL,
        hasExplicitDrafter: Bool = false
    ) -> Int64 {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        let safetensors = names.filter { $0.hasSuffix(".safetensors") }
        if !safetensors.isEmpty {
            return sumResolvedFileSizes(safetensors, in: directory)
        }
        let packed = names.filter {
            $0.hasSuffix(".tffp6") || $0.hasSuffix(".edge0")
                || $0.hasSuffix(".weights") || $0.hasSuffix(".bslt") || $0.hasSuffix(".strata")
        }
        if !packed.isEmpty {
            return sumResolvedFileSizes(packed, in: directory)
        }
        let ggufs = names.filter { name in
            guard name.hasSuffix(".gguf") else { return false }
            if !hasExplicitDrafter { return true }
            let lower = name.lowercased()
            return !lower.contains("draft") && !lower.contains("dflash")
        }
        return sumResolvedFileSizes(ggufs, in: directory)
    }

    private static func sumResolvedFileSizes(_ names: [String], in directory: URL) -> Int64 {
        var total: Int64 = 0
        for name in names {
            let resolved = directory.appending(component: name).resolvingSymlinksInPath().path
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved)[.size] as? Int64) ?? 0
            guard size > 0 else { continue }
            let (next, overflow) = total.addingReportingOverflow(size)
            total = overflow ? Int64.max : next
        }
        return total
    }
}

extension MLXInferenceEngine {
    func beginResidencyLoadGuard(
        directory: URL,
        estimatedDrafterBytes: Int64 = 0,
        epoch: ModelEpoch? = nil,
        wiredLimitBytes: Int64? = nil
    ) async -> ResidencyLoadGuard {
        let paused = residencyKeepAlive
        if let paused {
            residencyKeepAlive = nil
            await withTaskCancellationShield { await paused.stop() }
        }
        let limit = wiredLimitBytes ?? Self.metalWorkingSetLimitBytes()
        let modelBytes = Self.estimatedCheckpointWeightBytes(
            in: directory,
            hasExplicitDrafter: estimatedDrafterBytes > 0
        )
        return ResidencyLoadGuard(
            directory: directory,
            estimatedModelBytes: modelBytes,
            wiredLimitBytes: limit,
            epoch: epoch ?? modelEpoch,
            pausedKeepAlive: paused
        )
    }

    func endResidencyLoadGuard(
        _ token: ResidencyLoadGuard,
        activeBytes: UInt64 = 0,
        drafterBytes: UInt64 = 0,
        succeeded: Bool
    ) async -> ResidencyRefreshLoadDecision {
        await withTaskCancellationShield {
            let modelBytes = max(token.estimatedModelBytes, Int64(clamping: activeBytes))
            let request = ResidencyRefreshLoadRequest(
                estimatedModelBytes: modelBytes,
                estimatedDrafterBytes: Int64(clamping: drafterBytes),
                wiredLimitBytes: token.wiredLimitBytes,
                isBulkLoading: !succeeded,
                wiresWorkingSet: configuration.wiresWorkingSet
            )
            let decision = ResidencyRefreshLoadPolicy.evaluate(request)
            if succeeded, decision.shouldEnableRefresh, token.epoch == modelEpoch,
               let paused = token.pausedKeepAlive, container != nil,
               residencyKeepAlive == nil || residencyKeepAlive === paused {
                await attachResidencyKeepAlive(using: paused)
            }
            return decision
        }
    }

    func withResidencyLoadGuard<T: Sendable>(
        directory: URL,
        estimatedDrafterBytes: Int64 = 0,
        wiredLimitBytes: Int64? = nil,
        body: @Sendable () async throws -> T
    ) async rethrows -> T {
        let token = await beginResidencyLoadGuard(
            directory: directory,
            estimatedDrafterBytes: estimatedDrafterBytes,
            epoch: modelEpoch,
            wiredLimitBytes: wiredLimitBytes
        )
        var succeeded = false
        defer {
            _ = await endResidencyLoadGuard(
                token,
                drafterBytes: UInt64(max(0, estimatedDrafterBytes)),
                succeeded: succeeded
            )
        }
        let result = try await body()
        succeeded = true
        return result
    }

    func loadModelAndDrafterWithResidencyGuard(
        directory: URL,
        modelType: String?,
        modelPath: String,
        epoch: ModelEpoch
    ) async throws -> ResidencyGuardedLoadResult? {
        let token = await beginResidencyLoadGuard(directory: directory, epoch: epoch)
        var finalActiveBytes: UInt64 = 0
        var finalDrafterBytes: UInt64 = 0
        var succeeded = false
        defer {
            _ = await endResidencyLoadGuard(
                token,
                activeBytes: finalActiveBytes,
                drafterBytes: finalDrafterBytes,
                succeeded: succeeded
            )
        }
        guard epoch == modelEpoch else { return nil }
        if let gpuCacheLimit = configuration.gpuCacheLimit {
            Memory.cacheLimit = gpuCacheLimit
            appliedCacheLimit = gpuCacheLimit
        }
        let rope = ropeSourceWithStatus(directory, modelType: modelType, modelPath: modelPath)
        let (source, assistantPlan) = (rope.url, mtpAssistantPlan(target: directory, source: rope.url, modelPath: modelPath))
        let loaded = try await loadContainer(from: source, reserving: assistantPlan.reserveBytes)
        guard epoch == modelEpoch else { return nil }
        let modelConfig = ModelCache.config(at: directory)
        let computedActiveBytes = try await prepareLoadedModel(loaded, config: modelConfig, modelPath: modelPath, directory: source)
        guard epoch == modelEpoch else { return nil }
        try await probe(loaded, directory: source, modelPath: modelPath)
        guard epoch == modelEpoch else { return nil }
        let (supportsBatch, specialClosers) = await loaded.perform {
            (BatchedTokenIterator.supportsBatchedDecode($0.model), Self.specialThinkingClosers($0.tokenizer))
        }
        guard epoch == modelEpoch else { return nil }
        let capabilities = ModelCapabilities.of(modelType: modelType)?.resolving(supportsBatchedDecode: supportsBatch)
        let drafts = await loadMTPDrafterIfEnabled(for: loaded, directory: source, modelPath: modelPath, capabilities: capabilities, plan: assistantPlan)
        guard epoch == modelEpoch else { return nil }
        finalActiveBytes = computedActiveBytes
        finalDrafterBytes = Self.loadedDrafterBytes(drafts: drafts, assistantPlan)
        succeeded = true
        return ResidencyGuardedLoadResult(
            source: source, ropeStatus: rope.status, assistantPlan: assistantPlan,
            loaded: loaded, computedActiveBytes: computedActiveBytes,
            specialClosers: specialClosers, capabilities: capabilities, drafts: drafts
        )
    }
}
