import Foundation
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Diffusion block-emitting decode TPS (#1601)")
struct DiffusionDecodeTPSTests {
    @Test("Non-block-emitting models preserve reported tokensPerSecond verbatim")
    func nonBlockEmittingPreservesReportedTPS() {
        let resolved = GenerationRelay.resolveTokensPerSecond(
            completionTokens: 96,
            reportedTokensPerSecond: 142.5,
            generationTime: 5.617,
            prefillSeconds: 0.4,
            isBlockEmitting: false
        )
        #expect(resolved == 142.5)
    }

    @Test("Block-emitting diffusion burst computes wall-time TPS instead of drain-inflated rate")
    func blockEmittingBurstUsesWallTimeTPS() {
        let resolved = GenerationRelay.resolveTokensPerSecond(
            completionTokens: 96,
            reportedTokensPerSecond: 136_297.56,
            generationTime: 5.617,
            prefillSeconds: 0.0,
            isBlockEmitting: true
        )
        let expected = 96.0 / 5.617
        #expect(abs(resolved - expected) < 1e-9)
        #expect(resolved < 20.0)
    }

    @Test("Block-emitting diffusion subtracts non-zero prefillSeconds cleanly")
    func blockEmittingSubtractsPrefillSeconds() {
        let resolved = GenerationRelay.resolveTokensPerSecond(
            completionTokens: 96,
            reportedTokensPerSecond: 136_297.56,
            generationTime: 5.617,
            prefillSeconds: 0.617,
            isBlockEmitting: true
        )
        #expect(abs(resolved - 19.2) < 1e-9)
    }

    struct ZeroCase: Sendable {
        let tokens: Int
        let generationTime: Double
        let prefillSeconds: Double
    }

    @Test(
        "Block-emitting TPS returns zero for non-positive tokens or invalid generationTime",
        arguments: [
            ZeroCase(tokens: 0, generationTime: 5.617, prefillSeconds: 0.0),
            ZeroCase(tokens: -4, generationTime: 5.617, prefillSeconds: 0.0),
            ZeroCase(tokens: 96, generationTime: 0.0, prefillSeconds: 0.0),
            ZeroCase(tokens: 96, generationTime: -1.0, prefillSeconds: -5.0),
            ZeroCase(tokens: 96, generationTime: .infinity, prefillSeconds: 0.0),
            ZeroCase(tokens: 96, generationTime: .nan, prefillSeconds: 0.0),
        ]
    )
    func blockEmittingZeroCases(_ sample: ZeroCase) {
        let resolved = GenerationRelay.resolveTokensPerSecond(
            completionTokens: sample.tokens,
            reportedTokensPerSecond: 136_297.56,
            generationTime: sample.generationTime,
            prefillSeconds: sample.prefillSeconds,
            isBlockEmitting: true
        )
        #expect(resolved == 0)
    }

    @Test(
        "Block-emitting TPS falls back to generationTime when prefillSeconds meets or exceeds it",
        arguments: [6.0, 5.617, -1.0, Double.infinity, Double.nan]
    )
    func blockEmittingPrefillFallback(prefillSeconds: Double) {
        let resolved = GenerationRelay.resolveTokensPerSecond(
            completionTokens: 96,
            reportedTokensPerSecond: 136_297.56,
            generationTime: 5.617,
            prefillSeconds: prefillSeconds,
            isBlockEmitting: true
        )
        #expect(abs(resolved - (96.0 / 5.617)) < 1e-9)
    }

    @Test("GenerationRelay response applies wall-time decode TPS only when Setup marks block emission")
    func generationRelayResponseUsesBlockEmittingFlag() {
        let burstInfo = GenerateCompletionInfo(
            promptTokenCount: 12,
            generationTokenCount: 96,
            promptTime: 5.616,
            generationTime: 0.00070434
        )
        let memory = GenerationResponse.MemoryUsage(peakBytes: 0, activeBytes: 0, cacheBytes: 0)

        var diffusionRelay = GenerationRelay(GenerationRelay.Setup(
            request: GenerationRequest(prompt: "hi"),
            promptTokens: 12,
            prefillSeconds: 0.617,
            isBlockEmitting: true
        ))
        _ = diffusionRelay.step(.info(burstInfo))
        let diffusionResponse = diffusionRelay.response(
            generationTime: 5.617,
            timeToFirstToken: 5.616,
            memory: memory,
            reasoningTokens: nil,
            forcedTokens: nil,
            modelModified: false
        )
        #expect(diffusionResponse.completionTokens == 96)
        #expect(abs(diffusionResponse.tokensPerSecond - 19.2) < 1e-6)

        var autoregressiveRelay = GenerationRelay(GenerationRelay.Setup(
            request: GenerationRequest(prompt: "hi"),
            promptTokens: 12,
            prefillSeconds: 0.617,
            isBlockEmitting: false
        ))
        _ = autoregressiveRelay.step(.info(burstInfo))
        let autoregressiveResponse = autoregressiveRelay.response(
            generationTime: 5.617,
            timeToFirstToken: 5.616,
            memory: memory,
            reasoningTokens: nil,
            forcedTokens: nil,
            modelModified: false
        )
        #expect(autoregressiveResponse.tokensPerSecond == burstInfo.tokensPerSecond)
    }
}
