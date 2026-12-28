@testable import BasaltInference
import BasaltWSC
import MLXLMCommon
import Testing

private struct LifecycleArchive: WSCArchiveLookup {
    let minOrder = 2
    let maxOrder = 4
    let closing: @Sendable () async -> Void

    func tryLookupSync(contextTokens: [UInt32]) -> WSCContextEntry? { nil }
    func prefetch(contextTokens: [UInt32], epoch: UInt64) {}
    func close() async { await closing() }
}

@Suite("Model retirement while another model attaches", .serialized, .timeLimit(.minutes(1)))
struct W39ModelLifecycleTests {
    @Test
    func archiveCloseCannotStopReplacement() async throws {
        let entered = AsyncStream<Void>.makeStream()
        let resume = AsyncStream<Void>.makeStream()
        let archive = LifecycleArchive {
            entered.continuation.yield(())
            for await _ in resume.stream { break }
        }
        let engine = MLXInferenceEngine(EngineConfiguration(wscArchiveLookup: archive))
        let replacement = try TinyModel.container(.qwen3Small)
        await engine.attach(try TinyModel.container(.qwen3Small))
        let monitor = MetalResidencyKeepAlive()
        defer { await withTaskCancellationShield { await monitor.stop() } }
        async let retired: Void = engine.unload()
        for await _ in entered.stream { break }
        let archiveDetached = await engine.wscRuntime.archive == nil
        await engine.attach(replacement, modelDescription: "replacement")
        await engine.attachResidencyKeepAlive(using: monitor)
        resume.continuation.finish()
        await retired
        #expect(archiveDetached)
        let attached = await engine.container
        #expect(attached === replacement)
        let telemetry = try #require(await engine.residencyKeepAliveTelemetry())
        #expect(telemetry.isRunning)
        await engine.unload()
        #expect(await engine.residencyKeepAliveTelemetry() == nil)
    }

    @Test
    func keepAliveStopCannotEvictReplacement() async throws {
        let sleeping = AsyncStream<Void>.makeStream()
        let cancelled = AsyncStream<Void>.makeStream()
        let engine = MLXInferenceEngine()
        let replacement = try TinyModel.container(.qwen3Small)
        let monitor = MetalResidencyKeepAlive(sleep: { [weak engine] _ in
            sleeping.continuation.yield(())
            for await _ in cancelled.stream { break }
            guard Task.isCancelled, let engine else { return }
            await withTaskCancellationShield {
                await engine.attach(replacement, modelDescription: "replacement")
            }
        })
        await engine.attach(try TinyModel.container(.qwen3Small))
        await engine.attachResidencyKeepAlive(using: monitor)
        for await _ in sleeping.stream { break }
        await engine.unload()
        let attached = await engine.container
        #expect(attached === replacement)
        #expect(await engine.modelDescription == "replacement")
        await engine.unload()
        #expect(await engine.container == nil)
    }
}
