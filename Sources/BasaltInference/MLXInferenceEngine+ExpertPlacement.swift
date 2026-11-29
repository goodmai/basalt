import Foundation
import MLXLMCommon
import BasaltCore

extension MLXInferenceEngine {
    func startExpertPlacement(_ container: ModelContainer, directory: URL, epoch: ModelEpoch) async {
        guard let settings = configuration.expertPlacement else { return }
        let key = ExpertProfileKey(modelDirectory: directory, config: ModelCache.config(at: directory))
        let url = settings.profileURL(modelDirectory: directory, key: key)
        let profile = loadExpertProfile(url, key: key)
        let started = ContinuousClock.now
        let warmed = await container.performEvaluating(nonSendable: ()) { context, _ in
            ExpertStreamingLoader.store(in: context.model)?.enablePlacement(
                decay: settings.decay, swapsPerStep: settings.swapsPerStep, profile: profile)
        }
        guard epoch == modelEpoch else { return }
        guard let warmed else {
            logger.info("--expert-profile: \(directory.lastPathComponent) loads resident, so there is no expert cache to place")
            return
        }
        if profile != nil {
            logger.info(String(
                format: "--expert-profile: pre-warmed %d expert slots in hot order from %@ in %.2f s",
                warmed, url.path, (ContinuousClock.now - started).inSeconds))
        }
        let keeper = ExpertProfileKeeper(url: url, interval: settings.saveInterval) { [container] in
            await container.performEvaluating(nonSendable: ()) { context, _ in
                ExpertStreamingLoader.store(in: context.model)?.placementProfile(key: key)
            }
        }
        expertProfiles = keeper
        await keeper.start()
    }

    public func persistExpertProfile() async {
        guard let keeper = expertProfiles else { return }
        expertProfiles = nil
        guard await keeper.finish() else { return }
        logger.info("--expert-profile: saved the routing profile to \(keeper.url.path)")
    }

    private func loadExpertProfile(_ url: URL, key: ExpertProfileKey) -> ExpertRoutingProfile? {
        switch ExpertProfileFile.load(url, key: key) {
        case .missing:
            logger.info("--expert-profile: no profile at \(url.path) yet; the expert cache starts cold and the profile is written on drain")
            return nil
        case .refused(let reason):
            logger.warn("--expert-profile: ignoring \(url.path): \(reason)")
            return nil
        case .loaded(let profile):
            return profile
        }
    }
}
