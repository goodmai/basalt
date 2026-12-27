import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLMCommon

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
        ("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000"),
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
