import BasaltCore
import MLX
import MLXLMCommon

final class PHOTONRepeatGuardProcessor: LogitProcessor {
    private(set) var state: PHOTONRepeatGuardState

    init(state: PHOTONRepeatGuardState) {
        self.state = state
    }

    func copy() -> PHOTONRepeatGuardProcessor {
        PHOTONRepeatGuardProcessor(state: state)
    }

    func prompt(_ prompt: MLXArray) {
        state.reset()
    }

    func process(logits: MLXArray) -> MLXArray {
        PHOTONRepeatGuardRuntime.apply(logits: logits, state: &state, recordSelectedToken: false).logits
    }

    func didSample(token: MLXArray) {
        guard token.size == 1 else { return }
        state.recordEmitted(token.item(Int.self))
    }
}

extension LaunchOptions {
    func applyingPHOTONRepeatGuard(to model: any LanguageModel) -> Self {
        guard let photon = model as? PHOTONModel, let config = photon.configuration.repeatGuard,
              config.isActive(scbVisibilityMode: photon.scbKeyVisibilityMode),
              params.temperature == 0, !mtp, !lookup.requested, ringShards == nil else { return self }
        let state = PHOTONRepeatGuardState(
            config: config.forTurn(withTools: tools?.isEmpty == false),
            scbVisibilityMode: photon.scbKeyVisibilityMode
        )
        var options = self
        options.batch = nil
        options.components = components.appendingBasaltProcessor { PHOTONRepeatGuardProcessor(state: state) }
        return options
    }
}
