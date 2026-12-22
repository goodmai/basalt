import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private extension MLXInferenceEngine {
    func registerIncompatibleAdapter(_ directory: URL) throws {
        let adapter = try LoRAContainer.from(directory: directory)
        let bad = LoRAContainer(
            configuration: adapter.configuration,
            parameters: ModuleParameters.unflattened([("missing.lora_a", MLXArray.ones([64, 2]))]))
        let item = ServedAdapter(
            weights: bad, namespace: "bad", directory: directory,
            sharedALoRA: nil, usesCoDesignRuntime: false)
        record(.learned(modelEpoch) { $0.adapters["bad"] = item })
    }
}

@Suite("Direct adapter registration and switching share an engine reservation (#1664)", .serialized, TrainingScratch())
struct AdapterTransitionTests {
    @Test("The plain model stays reserved until the register or switch has returned", arguments: [false, true])
    func overlappingRegistration(_ register: Bool) async throws {
        let (engine, _, directories) = try await AdapterServingTests.served()
        let container = try #require(await engine.container)
        let pending = await container.perform { _ in
            let change = Task {
                if register { try await engine.loadAdapters(directories) }
                else { try await engine.useAdapter("a") }
            }
            let reserved = await AdapterServingTests.until { await engine.modelFacts.switchingAdapter }
            #expect(reserved)
            if reserved {
                await #expect(throws: BasaltError.self) { try await engine.loadAdapters([:]) }
                await #expect(throws: BasaltError.self) { try await engine.useAdapter(nil) }
                await #expect(throws: BasaltError.self) { try await engine.checkAdapter(nil) }
                #expect(await engine.adapterNames == ["a", "b"])
            }
            return change
        }
        try await pending.value
        #expect(await !engine.modelFacts.switchingAdapter)
        #expect(await engine.adapterNames == ["a", "b"])
        #expect(await engine.activeAdapter == (register ? nil : "a"))
        #expect(await (engine.adapterNamespace != nil) == !register)
        try await engine.useAdapter(nil)
        #expect(await LabGateTests.loraLayers(container) == 0)
    }

    @Test("A failed validation does not replace a known-good registry and a failed swap returns to base")
    func failureCleanup() async throws {
        let (engine, _, directories) = try await AdapterServingTests.served()
        let container = try #require(await engine.container)
        let directory = try #require(directories["a"])
        let base = try await WeightDeltaTests.logits(container)
        let invalid = try LabGateTests.adapterDirectory(rank: 2, storedRank: 3)
        await #expect(throws: BasaltError.self) { try await engine.loadAdapters(["c": directory, "d": invalid]) }
        #expect(await engine.adapterNames == ["a", "b"])
        #expect(await !engine.modelFacts.switchingAdapter)
        try await engine.registerIncompatibleAdapter(directory)
        try await engine.useAdapter("a")
        await #expect(throws: BasaltError.self) { try await engine.useAdapter("bad") }
        #expect(await !engine.modelFacts.switchingAdapter)
        #expect(await engine.activeAdapter == nil)
        #expect(await engine.adapterNamespace == nil)
        #expect(await LabGateTests.loraLayers(container) == 0)
        #expect(try await WeightDeltaTests.logits(container) == base)
        try await engine.useAdapter("b")
    }

    @Test("A queued change cannot report success or clear the reservation on a replacement model", arguments: [true, false])
    func replacedModel(_ register: Bool) async throws {
        let (engine, _, directories) = try await AdapterServingTests.served()
        let container = try #require(await engine.container)
        let fresh = try TinyModel.container(.qwen3)
        let directory = try #require(directories["b"])
        let pending = try await container.perform { _ in
            let change = Task {
                if register { try await engine.loadAdapters(directories) }
                else { try await engine.useAdapter("a") }
            }
            #expect(await AdapterServingTests.until { await engine.modelFacts.switchingAdapter })
            await engine.attach(fresh)
            try await engine.loadAdapters(["fresh": directory])
            await engine.markAdapterSwitchInFlight()
            return change
        }
        await #expect(throws: BasaltError.self) { try await pending.value }
        #expect(await engine.modelFacts.switchingAdapter)
        #expect(await engine.adapterNames == ["fresh"])
        #expect(await engine.activeAdapter == nil)
        #expect(await LabGateTests.loraLayers(fresh) == 0)
    }

    @Test("Cancellation while queued preserves the active weights and cache namespace", arguments: [true, false])
    func cancellation(_ register: Bool) async throws {
        let (engine, _, directories) = try await AdapterServingTests.served()
        let container = try #require(await engine.container)
        if !register { try await engine.useAdapter("a") }
        let namespace = await engine.adapterNamespace
        let revision = await engine.modelFacts.weightRevision
        let fence = await engine.modelFacts.cacheFence
        let before = try await WeightDeltaTests.logits(container)
        let pending = await container.perform { _ in
            let change = Task {
                if register { try await engine.loadAdapters(["new": try #require(directories["a"])]) }
                else { try await engine.useAdapter("b") }
            }
            #expect(await AdapterServingTests.until { await engine.modelFacts.switchingAdapter })
            change.cancel()
            return change
        }
        await #expect(throws: BasaltError.self) { try await pending.value }
        #expect(await !engine.modelFacts.switchingAdapter)
        #expect(await engine.adapterNames == ["a", "b"])
        #expect(await engine.adapterNamespace == namespace)
        #expect(await engine.modelFacts.weightRevision == revision)
        #expect(await engine.modelFacts.cacheFence == fence)
        #expect(await engine.activeAdapter == (register ? nil : "a"))
        #expect(try await WeightDeltaTests.logits(container) == before)
    }

    @Test("Only the plain model admits overlays and training", arguments: [false, true])
    func overlayBoundaries(_ active: Bool) async throws {
        let (engine, _, _) = try await AdapterServingTests.served()
        if active {
            try await engine.useAdapter("a")
            #expect(await engine.activeAdapter == "a")
            #expect(await !engine.modelFacts.switchingAdapter)
        } else {
            await engine.markAdapterSwitchInFlight()
        }
        let delta = WeightDelta(tensor: "model.norm.weight", values: [0.5])
        let pack = PackRequest(tensor: "model.layers.0.self_attn.q_proj.weight", format: .float16)
        let commit = SteeringCommit(layer: 0, direction: [1], scale: 1, gate: GateRequest(heldOut: LabGateTests.heldOut))
        await refused { _ = try await engine.applyDelta(delta) }
        await refused { _ = try await engine.applyAdapter(LabGateTests.rankOne(scale: 0), gate: nil) }
        await refused { _ = try await engine.pack(pack) }
        await refused { _ = try await engine.commitSwiGLUNeuron(commit, spec: SwiGLUNeuronSpec()) }
        let row = QualitySuiteMetricsTests.row("adapter")
        if active {
            let measured = try await engine.qualityPositions(row)
            #expect(measured.count == row.continuationTokens.count)
            #expect(await engine.activeAdapter == "a")
        } else {
            await refused { _ = try await engine.qualityPositions(row) }
        }
        await refused { _ = try await engine.adapterSteps(layers: nil, rank: 2, lease: nil, what: "test") }
        await refused { _ = try await engine.trainingBase() }
        #expect(await !engine.modelModified)
    }

    @Test("An overlapping undo cannot consume the public registry entry while the weights are being restored")
    func doubleUndo() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let base = try await WeightDeltaTests.logits(container)
        let change = try await engine.applyDelta(WeightDelta(tensor: WeightDeltaTests.norm, values: [0.25]))
        let pending = await container.perform { _ in
            let first = Task { try await engine.undo(change.id) }
            let started = await AdapterServingTests.until {
                await engine.modelFacts.deltas.values.contains { $0.restoring == change.id }
            }
            #expect(started)
            if started {
                await #expect(throws: BasaltError.self) { try await engine.undo(change.id) }
                #expect(await engine.overlays().contains { $0.id == change.id })
                #expect(await engine.modelModified)
            }
            return first
        }
        try await pending.value
        #expect(await engine.overlays().isEmpty)
        #expect(await !engine.modelModified)
        #expect(try await WeightDeltaTests.logits(container) == base)
    }

    private func refused(_ body: () async throws -> Void) async {
        let error = await #expect(throws: BasaltError.self) { try await body() }
        #expect(error?.localizedDescription.contains("adapter") == true)
    }
}

private actor CancelledAdapterProbe {
    private(set) var finished = false
    func finish() { finished = true }
}

extension AdapterTransitionTests {
    @Test("Pre-cancelled callers never reserve the model or wait for its container", arguments: [false, true])
    func preCancelled(_ register: Bool) async throws {
        let (engine, _, directories) = try await AdapterServingTests.served()
        let container = try #require(await engine.container)
        let revision = await engine.modelFacts.weightRevision
        let probe = CancelledAdapterProbe()
        let pending = await container.perform { _ in
            let change = Task {
                withUnsafeCurrentTask { $0?.cancel() }
                defer { await probe.finish() }
                if register { try await engine.loadAdapters(directories) }
                else { try await engine.useAdapter("a") }
            }
            let ready = await AdapterServingTests.until {
                if await probe.finished { return true }
                return await engine.modelFacts.switchingAdapter
            }
            #expect(ready)
            #expect(await probe.finished)
            #expect(await !engine.modelFacts.switchingAdapter)
            return change
        }
        let failure = await #expect(throws: BasaltError.self) { try await pending.value }
        #expect(failure?.localizedDescription == BasaltError.cancelled.localizedDescription)
        #expect(await engine.activeAdapter == nil)
        #expect(await engine.modelFacts.weightRevision == revision)
        try await engine.useAdapter("a")
        #expect(await engine.activeAdapter == "a")
    }
}

extension AdapterTransitionTests {
    @Test("An outstanding generation lease excludes direct adapter writes even without a cached prefix")
    func activeLease() async throws {
        let (engine, _, directories) = try await AdapterServingTests.served()
        let revision = await engine.modelFacts.weightRevision
        let epoch = await engine.modelEpoch
        let lease = await engine.hold(nil)
        try await engine.useAdapter(nil)
        let write = await #expect(throws: BasaltError.self) { try await engine.useAdapter("a") }
        let register = await #expect(throws: BasaltError.self) { try await engine.loadAdapters(directories) }
        let busy = BasaltError.serverBusy(retryAfterSeconds: 1)
        #expect(write?.localizedDescription == busy.localizedDescription)
        #expect(register?.localizedDescription == busy.localizedDescription)
        #expect(await engine.activeAdapter == nil)
        #expect(await engine.modelFacts.weightRevision == revision)
        await engine.keep(tokens: [], namespace: nil, releasing: lease, epoch: epoch)
        try await engine.useAdapter("a")
        #expect(await engine.activeAdapter == "a")
    }

    @Test("Invalid dropout is rejected by the adapter decoder before constructing MLX layers")
    func malformedDropout() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let initial = try await WeightDeltaTests.logits(container)
        for value: Float in [1, -0.1, .nan] {
            let directory = try LabGateTests.adapterDirectory(rank: 2, storedRank: 2, seed: 1, dropout: value)
            #expect(throws: DecodingError.self) { try LoRAContainer.from(directory: directory) }
            await #expect(throws: BasaltError.self) { try await engine.loadAdapters(["bad": directory]) }
            #expect(await engine.adapterNames.isEmpty)
            #expect(await LabGateTests.loraLayers(container) == 0)
            #expect(try await WeightDeltaTests.logits(container) == initial)
        }
    }

    @Test("Adapter dimensions are rejected before creating or replacing projection modules")
    func invalidConfiguration() async throws {
        let directory = try LabGateTests.adapterDirectory(rank: 2, storedRank: 2, seed: 1)
        let path = directory.appending(path: "adapter_config.json")
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let initial = try await WeightDeltaTests.logits(container)
        let good = try Data(contentsOf: path)
        let bad = String(decoding: good, as: UTF8.self).replacingOccurrences(of: #""num_layers": 4"#, with: #""num_layers": -1"#)
        try Data(bad.utf8).write(to: path)
        let error = await #expect(throws: BasaltError.self) { try await engine.loadAdapters(["bad": directory]) }
        #expect(error?.localizedDescription.contains("layer count") == true)
        #expect(await engine.adapterNames.isEmpty)
        #expect(await LabGateTests.loraLayers(container) == 0)
        #expect(try await WeightDeltaTests.logits(container) == initial)
        for rank in [0, -1, Int.max] {
            let config = LoRAConfiguration(loraParameters: .init(rank: rank))
            #expect(throws: BasaltError.self) { try MLXInferenceEngine.validateAdapterDimensions(config) }
        }
        try good.write(to: path)
        try await engine.loadAdapters(["ok": directory])
        #expect(await engine.adapterNames == ["ok"])
    }
}
