import Hummingbird

extension RESTServer {
    func addWave49Routes(to oai: RouterGroup<BasicRequestContext>) {
        CaleCartridgesController(control: caleCartridges, allowedOrigins: config.allowedOrigins, listener: listener).add(to: oai)
        MicroJevController(control: microJev ?? Self.defaultMicroJevControl(orchestrator: orchestrator)).add(to: oai)
        CaleEpistemicController().add(to: oai)
        Monograph10ComposeController().add(to: oai)
        WorldAndCutsceneController().add(to: oai)
        QwenAudioDecisionAndAlignController(alignmentControl: nil, decisionControl: nil).add(to: oai)
        QwenAudio4LiveController(control: nil).add(to: oai)
    }
}
