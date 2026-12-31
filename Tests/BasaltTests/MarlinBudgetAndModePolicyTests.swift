import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("MarlinBudgetAndModePolicyTests", .serialized)
struct MarlinBudgetAndModePolicyTests {
    @Test("CLI serve and chat default marlin boundedThinkingBudget to 512 and honor custom --marlin-thinking-budget")
    func cliDefaultAndCustomThinkingBudget() async throws {
        let defaultServe = try ServeCommand.parse(["--marlin-loops", "4"])
        let defaultServeCfg = try #require(try defaultServe.marlin.resolvedConfig())
        #expect(defaultServeCfg.boundedThinkingBudget == 512)

        let defaultChat = try ChatCommand.parse(["--marlin-loops", "4"])
        let defaultChatCfg = try #require(try defaultChat.marlin.resolvedConfig())
        #expect(defaultChatCfg.boundedThinkingBudget == 512)

        let customChat = try ChatCommand.parse(["--marlin-loops", "2", "--marlin-thinking-budget", "256"])
        let customChatCfg = try #require(try customChat.marlin.resolvedConfig())
        #expect(customChatCfg.boundedThinkingBudget == 256)

        let engine = try defaultServe.makeEngine()
        let cliReq = ChatCommand.request("Explain recursion", history: [], maxTokens: 4096, sessionId: "s1")
        let preparedDefault = await engine.prepareGenerationRequest(cliReq)
        #expect(preparedDefault.thinkingBudget == 512)
        #expect(preparedDefault.effectiveThinkingBudget == 512)

        var customEngineCfg = EngineConfiguration.standard
        try customChat.marlin.configure(&customEngineCfg)
        let customEngine = MLXInferenceEngine(customEngineCfg)
        let preparedCustom = await customEngine.prepareGenerationRequest(cliReq)
        #expect(preparedCustom.thinkingBudget == 256)
        #expect(preparedCustom.effectiveThinkingBudget == 256)
    }

    @Test("Server-level marlin defaults apply boundedThinkingBudget to normal requests without request-level marlin_memory and clamp to answer reserve")
    func serverDefaultAppliesToNormalRequestAndClampsToReserve() async throws {
        let serve = try ServeCommand.parse(["--marlin-loops", "4", "--marlin-thinking-budget", "384"])
        let engine = try serve.makeEngine()

        let normalReq = GenerationRequest(prompt: "Compute 17 * 23", maxTokens: 2048)
            .withOrigin(RequestOrigin(source: RequestOrigin.openAIChat, endpoint: "/v1/chat/completions", stream: false))
        let preparedNormal = await engine.prepareGenerationRequest(normalReq)
        #expect(preparedNormal.marlinMemory?.loops == 4)
        #expect(preparedNormal.thinkingBudget == 384)
        #expect(preparedNormal.effectiveThinkingBudget == 384)

        let tightReq = GenerationRequest(prompt: "Short answer", maxTokens: 320)
            .withOrigin(RequestOrigin(source: RequestOrigin.openAIChat, endpoint: "/v1/chat/completions", stream: false))
        let preparedTight = await engine.prepareGenerationRequest(tightReq)
        let expectedClamped = 320 - GenerationRequest.thinkingAnswerReserve(maxTokens: 320) - GenerationRequest.thinkingTransitionHeadroom
        #expect(preparedTight.thinkingBudget == expectedClamped)
        #expect(try preparedTight.validated().thinkingBudget == expectedClamped)

        let tinyReq = GenerationRequest(prompt: "Tiny", maxTokens: 48)
            .withOrigin(RequestOrigin(source: RequestOrigin.openAIChat, endpoint: "/v1/chat/completions", stream: false))
        let preparedTiny = await engine.prepareGenerationRequest(tinyReq)
        #expect(preparedTiny.thinkingBudget == nil)
        _ = try preparedTiny.validated()
    }

    @Test("Explicit request thinkingBudget override and disabled thinking settings are always respected")
    func explicitOverrideAndDisabledThinkingRespected() async {
        var config = EngineConfiguration.standard
        config.marlinMemory = MarlinLoopedMemoryConfig(loops: 4)
        let engine = MLXInferenceEngine(config)

        var explicitLow = GenerationRequest(prompt: "Solve x", maxTokens: 2048)
        explicitLow.thinkingBudget = 128
        let preparedLow = await engine.prepareGenerationRequest(explicitLow)
        #expect(preparedLow.thinkingBudget == 128)

        var explicitZero = GenerationRequest(prompt: "Solve x", maxTokens: 2048)
        explicitZero.thinkingBudget = 0
        let preparedZero = await engine.prepareGenerationRequest(explicitZero)
        #expect(preparedZero.thinkingBudget == 0)

        var disabledFlag = GenerationRequest(prompt: "Solve x", maxTokens: 2048)
        disabledFlag.enableThinking = false
        let preparedDisabledFlag = await engine.prepareGenerationRequest(disabledFlag)
        #expect(preparedDisabledFlag.thinkingBudget == nil)

        var disabledEffort = GenerationRequest(prompt: "Solve x", maxTokens: 2048)
        disabledEffort.reasoningEffort = "none"
        let preparedDisabledEffort = await engine.prepareGenerationRequest(disabledEffort)
        #expect(preparedDisabledEffort.thinkingBudget == nil)

        var serverDisabledCfg = config
        serverDisabledCfg.reasoningEffort = "none"
        let disabledEngine = MLXInferenceEngine(serverDisabledCfg)
        let preparedServerDisabled = await disabledEngine.prepareGenerationRequest(
            GenerationRequest(prompt: "Solve x", maxTokens: 2048)
        )
        #expect(preparedServerDisabled.thinkingBudget == nil)
    }

    @Test("Drop-in k=1 Marlin mode applies boundedThinkingBudget across CLI, REST policy, and engine without enabling looped prefill")
    func kOneAppliesBoundedThinkingBudgetWithoutLooping() async throws {
        let chat = try ChatCommand.parse(["--marlin-thinking-budget", "320"])
        let chatCfg = try #require(try chat.marlin.resolvedConfig())
        #expect(chatCfg.loops == 1)
        #expect(!chatCfg.isActive)
        #expect(chatCfg.boundedThinkingBudget == 320)

        var engineCfg = EngineConfiguration.served
        engineCfg.marlinMemory = MarlinLoopedMemoryConfig(loops: 1).withBoundedThinkingBudget(320)
        #expect(engineCfg.allowsAutoSpeculative)
        #expect(engineCfg.allowsAutoMTP)
        let engine = MLXInferenceEngine(engineCfg)
        let prepared = await engine.prepareGenerationRequest(GenerationRequest(prompt: "Hi", maxTokens: 2048))
        #expect(prepared.marlinMemory?.isActive == false)
        #expect(prepared.thinkingBudget == 320)

        var restRequest = GenerationRequest(prompt: "Hi", maxTokens: 2048)
        let restInput = ChatPipeline.Input(
            chat: [ChatMessageInput(role: .user, text: "Hi")],
            maxTokens: 2048,
            sampling: ChatPipeline.Sampling(),
            reasoningEffort: nil,
            tools: OpenAIController.RequestedTools(tools: nil, choice: nil),
            thinkingBudget: nil,
            responseFormat: nil,
            model: nil,
            stream: false,
            marlinMemory: MarlinLoopedMemoryConfig(loops: 1).withBoundedThinkingBudget(512)
        )
        let noHarness = HarnessRouteDecision(
            adapterName: nil,
            detectedHarness: nil,
            defaultThinkingOff: false,
            promptCacheNamespace: ""
        )
        ChatPipeline.applyThinkingPolicy(input: restInput, decision: noHarness, to: &restRequest)
        #expect(restRequest.thinkingBudget == 512)
    }
}

extension MarlinBudgetAndModePolicyTests {
    @Test("Active Marlin loops > 1 disables auto-drafting, batching, and prompt-cache claim cleanly while k=1 keeps standard paths intact")
    func activeMarlinDisablesAutoDraftingAndKOnePreservesStandardPaths() async throws {
        var served = EngineConfiguration.served
        served.marlinMemory = MarlinLoopedMemoryConfig(loops: 4)
        #expect(!served.allowsAutoSpeculative)
        #expect(!served.allowsAutoMTP)
        #expect(!served.mtpRequested)

        let autoServer = MLXInferenceEngine(EngineConfiguration.served)
        await autoServer.attach(try TinyModel.container(.qwen35))

        var loopedReq = GenerationRequest(prompt: "Think carefully", maxTokens: 1024)
        loopedReq.cacheKey = "session-a"
        loopedReq.marlinMemory = MarlinLoopedMemoryConfig(loops: 4)
        let loopedSettings = await autoServer.resolvedPlanSettings(for: loopedReq)
        #expect(loopedSettings.usesMarlinLoopedMemory)
        #expect(!loopedSettings.autoSpeculative)
        let loopedFacts = GenerationPlan.Facts(
            namespace: "session-a",
            promptTokens: 32,
            hasMTPDrafter: true,
            drafterKeepsState: true,
            blendAvailable: true,
            modelIsHybrid: false,
            modelHasRecurrentState: true
        )
        let loopedPlan = GenerationPlan.make(loopedReq, loopedSettings, loopedFacts)
        #expect(!loopedPlan.drafts)
        #expect(!loopedPlan.speculativeLookup)
        #expect(!loopedPlan.batchable)
        #expect(!loopedPlan.blends)
        #expect(!loopedPlan.findsAnchors)
        #expect(GenerationPlan.cacheNamespace(loopedReq, loopedSettings, cacheEnabled: true, media: .text, sameEpoch: true) == nil)

        var k1Req = GenerationRequest(prompt: "Fast pass", maxTokens: 1024)
        k1Req.cacheKey = "session-a"
        k1Req.marlinMemory = MarlinLoopedMemoryConfig(loops: 1)
        let k1Settings = await autoServer.resolvedPlanSettings(for: k1Req)
        #expect(!k1Settings.usesMarlinLoopedMemory)
        #expect(k1Settings.autoSpeculative)
        let k1Plan = GenerationPlan.make(k1Req, k1Settings, loopedFacts)
        #expect(k1Plan.drafts)
        #expect(GenerationPlan.cacheNamespace(k1Req, k1Settings, cacheEnabled: true, media: .text, sameEpoch: true) != nil)
    }

    @Test("K=1 overrides a looped server for one request and respects its speculative policy", arguments: [SpeculativePolicy.auto, .off])
    func marlinKOneOverridesLoopedServer(policy: SpeculativePolicy) async throws {
        var served = EngineConfiguration.served
        served.speculativePolicy = policy
        served.marlinMemory = MarlinLoopedMemoryConfig(loops: 4)
        let engine = MLXInferenceEngine(served)
        await engine.attach(try TinyModel.container(.qwen35))
        var request = GenerationRequest(prompt: "One pass", maxTokens: 1024)
        request.cacheKey = "session-a"
        request.marlinMemory = MarlinLoopedMemoryConfig(loops: 1)
        let single = await engine.resolvedPlanSettings(for: request)
        #expect(!single.usesMarlinLoopedMemory)
        #expect(single.autoSpeculative == (policy == .auto))
        #expect(GenerationPlan.cacheNamespace(request, single, cacheEnabled: true, media: .text, sameEpoch: true) != nil)

        request.marlinMemory = nil
        let inherited = await engine.resolvedPlanSettings(for: request)
        #expect(inherited.usesMarlinLoopedMemory)
        #expect(!inherited.autoSpeculative)
        #expect(GenerationPlan.cacheNamespace(request, inherited, cacheEnabled: true, media: .text, sameEpoch: true) == nil)
    }

    @Test("Active Marlin loops > 1 fails closed on explicit FWEM, MTP, DFlash, batched decode, and speculative lookup in value core and engine")
    func activeMarlinFailsClosedOnExplicitIncompatibleModes() async throws {
        let active = MarlinLoopedMemoryConfig(loops: 4)
        let inactive = MarlinLoopedMemoryConfig(loops: 1)

        var fwemState = MarlinExecutionModeState()
        fwemState.fwemEnabled = true
        #expect(throws: BasaltError.self) { try fwemState.validate(marlin: active) }
        #expect(throws: Never.self) { try fwemState.validate(marlin: inactive) }

        var mtpState = MarlinExecutionModeState()
        mtpState.explicitMTP = true
        #expect(throws: BasaltError.self) { try mtpState.validate(marlin: active) }
        #expect(throws: Never.self) { try mtpState.validate(marlin: inactive) }

        var batchState = MarlinExecutionModeState()
        batchState.explicitBatchSlots = 2
        #expect(throws: BasaltError.self) { try batchState.validate(marlin: active) }
        #expect(throws: Never.self) { try batchState.validate(marlin: inactive) }

        var lookupState = MarlinExecutionModeState()
        lookupState.explicitSpeculativeLookup = true
        #expect(throws: BasaltError.self) { try lookupState.validate(marlin: active) }
        #expect(throws: Never.self) { try lookupState.validate(marlin: inactive) }

        var mtpEngineCfg = EngineConfiguration.standard
        mtpEngineCfg.mtp = true
        let mtpEngine = MLXInferenceEngine(mtpEngineCfg)
        await mtpEngine.attach(try TinyModel.container(.qwen35))
        var activeReq = GenerationRequest(prompt: "hi", maxTokens: 8, temperature: 0)
        activeReq.marlinMemory = active
        await #expect(throws: BasaltError.self) {
            _ = try await mtpEngine.generate(request: activeReq)
        }

        var fwemEngineCfg = EngineConfiguration.standard
        fwemEngineCfg.fwem = FWEMRuntimeOptions(adapterPath: "/tmp/nonexistent-fwem")
        let fwemEngine = MLXInferenceEngine(fwemEngineCfg)
        await fwemEngine.attach(try TinyModel.container(.qwen35))
        await #expect(throws: BasaltError.self) {
            _ = try await fwemEngine.generate(request: activeReq)
        }

        let autoEngine = MLXInferenceEngine(EngineConfiguration.served)
        await autoEngine.attach(try TinyModel.container(.qwen35))
        let explicitLookupReq = activeReq.withSpeculativeLookup(true)
        await #expect(throws: BasaltError.self) {
            _ = try await autoEngine.generate(request: explicitLookupReq)
        }
    }

    @Test("CLI serve and chat fail closed when --marlin-loops > 1 is combined with explicit incompatible flags and allow --marlin-loops 1")
    func cliModeConflictValidation() throws {
        let invalidServeArgs: [[String]] = [
            ["--marlin-loops", "4", "--mtp"],
            ["--marlin-loops", "4", "--speculative", "always"],
            ["--marlin-loops", "4", "--speculative-lookup"],
            ["--marlin-loops", "4", "--experimental-dflash"],
            ["--marlin-loops", "4", "--fwem-adapter", "/tmp/fwem"],
            ["--marlin-loops", "4", "--max-concurrent", "2", "--batch-slots", "2"],
            ["--marlin-loops", "4", "--experimental-dllm"],
            ["--marlin-loops", "4", "--experimental-ring-attention", "2"],
            ["--marlin-loops", "4", "--experimental-paged-kv"],
            ["--marlin-loops", "4", "--lastkv-retention-budget", "1024"],
        ]
        for args in invalidServeArgs {
            #expect(throws: (any Error).self) { _ = try ServeCommand.parse(args) }
        }
        #expect(throws: (any Error).self) { _ = try ChatCommand.parse(["--marlin-loops", "4", "--mtp"]) }
        #expect(throws: (any Error).self) { _ = try ChatCommand.parse(["--marlin-loops", "4", "--speculative-lookup"]) }

        #expect(throws: Never.self) { _ = try ServeCommand.parse(["--marlin-loops", "4"]) }
        #expect(throws: Never.self) { _ = try ServeCommand.parse(["--marlin-loops", "1", "--marlin-thinking-budget", "512", "--mtp"]) }
        #expect(throws: Never.self) { _ = try ChatCommand.parse(["--marlin-loops", "1", "--marlin-thinking-budget", "256", "--mtp"]) }
    }
}
