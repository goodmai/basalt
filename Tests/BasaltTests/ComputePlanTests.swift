import Foundation
import IOKit.ps
import Testing
@testable import BasaltCore
@testable import BasaltCLI

@Suite("Compute plan: placement by the #273 rule, one memory budget, power-degraded mode (#399)")
struct ComputePlanTests {
    static let chat = Workload(name: "qwen3.8-27b", role: "chat", unit: .gpu, kind: .decode, residentBytes: 14_000_000_000)
    static let embed = Workload(name: "embeddinggemma", role: "embed", unit: .ane, kind: .encoder, residentBytes: 300_000_000)
    static let jev = Workload(name: "openjev-0.6b", role: "decide", unit: .gpu, kind: .encoder, residentBytes: 2_400_000_000)

    @Test("ANE encoders run beside decode, GPU encoders are gated, bandwidth-bound work is paced, training is exclusive")
    func placements() {
        let verdict = ComputePlan.admit([Self.chat, Self.embed, Self.jev], budgetBytes: 18_000_000_000)
        #expect(verdict.refusal == nil && !verdict.degraded)
        let byRole = Dictionary(uniqueKeysWithValues: verdict.placements.map { ($0.workload.role, $0) })
        #expect(byRole["embed"]?.concurrentWithDecode == true && byRole["embed"]?.expectedDecodeDrop == 0.0...0.07)
        #expect(byRole["decide"]?.concurrentWithDecode == false && byRole["decide"]?.expectedDecodeDrop == 0.27...0.32)
        let stream = ComputePlan.place(Workload(name: "w", role: "r", unit: .ane, kind: .bandwidthStreaming, residentBytes: 0), degraded: false)
        #expect(stream.maxDuty == 0.1 && !stream.concurrentWithDecode)
        #expect(!ComputePlan.place(Workload(name: "t", role: "trainer", unit: .gpu, kind: .training, residentBytes: 0), degraded: false).concurrentWithDecode)
    }

    @Test("With expert streaming the chat model counts its resident weights plus the expert cache, so a Streaming-tier MoE is admitted; dense counts all its weights")
    func streamingResidentBytes() {
        let weights = ByteCount(35_000_000_000)
        let streaming = ExpertStreaming(cacheBytes: ByteCount(2_000_000_000))
        let resident = streaming.residentBytes(weights: weights, modelId: "mlx-community/Qwen3.5-35B-A3B-8bit")
        #expect(resident == ByteCount(5_000_000_000))
        #expect(ExpertStreaming().residentBytes(weights: weights, modelId: "org/Big-35B-A3B") == ByteCount(3_000_000_000 + 8_000_000_000))
        #expect(streaming.residentBytes(weights: weights, modelId: "org/Dense-35B") == weights)
        let chat = Workload(name: "qwen3.5-35b-a3b", role: "chat", unit: .gpu, kind: .decode, residentBytes: resident.rawValue)
        #expect(ComputePlan.admit([chat, Self.embed], budgetBytes: 18_000_000_000).refusal == nil)
        #expect(ComputePlan.admit([Workload(name: "resident", role: "chat", unit: .gpu, kind: .decode, residentBytes: weights.rawValue)], budgetBytes: 18_000_000_000).refusal != nil)
    }

    @Test("A set past the working set is refused with each model's share in the message")
    func memoryRefusal() {
        let verdict = ComputePlan.admit([Self.chat, Self.jev, Workload(name: "glm-ocr", role: "ocr", unit: .gpu, kind: .encoder, residentBytes: 2_000_000_000)], budgetBytes: 18_000_000_000)
        #expect(verdict.refusal?.contains("18.4 GB resident against a 18.0 GB working set") == true)
        #expect(verdict.refusal?.contains("openjev-0.6b 2.4 GB") == true)
    }

    @Test(arguments: [PipelineMemory.resident, .sequential, .auto])
    func invalidMemoryCannotCancelAnExistingReservation(_ mode: PipelineMemory) {
        var invalid = Self.chat
        invalid.residentBytes = .min
        let undercount = ComputePlan.admit([Self.embed, invalid], budgetBytes: 1, memory: mode)
        #expect(undercount.refusal != nil)
        #expect(ComputePlan.admit([Self.embed], budgetBytes: -1, memory: mode).refusal != nil)
        #expect(ComputePlan.admit([Self.embed], budgetBytes: 0, memory: mode).refusal == nil)
    }

    @Test
    func residentAndSequentialSumsAreCheckedBeforeNarrowing() {
        var huge = Self.chat
        huge.residentBytes = .max
        #expect(ComputePlan.admit([huge], budgetBytes: .max).refusal == nil)
        #expect(ComputePlan.admit([huge, Self.embed], budgetBytes: .max).refusal != nil)
        #expect(ComputePlan.admit([huge, huge], budgetBytes: 0).refusal != nil)
        huge.keep = .sequential
        #expect(ComputePlan.admit([huge], budgetBytes: .max).refusal != nil)
        #expect(ComputePlan.admit([huge, Self.embed], budgetBytes: .max).refusal != nil)
        huge.residentBytes -= ComputePlan.swapReserveBytes
        #expect(ComputePlan.admit([huge], budgetBytes: .max).refusal == nil)
        #expect(ComputePlan.admit([huge, huge], budgetBytes: .max).refusal != nil)
    }

    @Test
    func autoAccountsForReserveAndDoesNotOverflowWhileChoosingStages() {
        var stage = Self.embed
        stage.role = Workload.perceiveRole
        stage.keep = .sequential
        let pinned = ComputePlan.admit([Self.chat, stage], budgetBytes: 16_000_000_000, memory: .auto)
        #expect(pinned.refusal == nil)
        #expect(pinned.keep(ofKind: .decode) == .sequential)
        #expect(pinned.residentBytes == Self.chat.residentBytes)
        #expect(pinned.swapBytesPerRequest == Self.chat.residentBytes + stage.residentBytes)
        stage.keep = .resident
        stage.residentBytes = .max
        let tooLarge = ComputePlan.admit([Self.chat, stage], budgetBytes: .max, memory: .auto)
        #expect(tooLarge.refusal != nil)
    }

    @Test("On battery, or on a small adapter that is not charging a low battery, sidecars stop running beside decode")
    func powerDegraded() {
        #expect(PowerState(onAC: false, charging: false, batteryPercent: 80, adapterWatts: nil).degraded)
        #expect(PowerState(onAC: true, charging: false, batteryPercent: 6, adapterWatts: 20).degraded)
        #expect(!PowerState(onAC: true, charging: true, batteryPercent: 10, adapterWatts: 68).degraded)
        #expect(!PowerState.desktop.degraded)
        let verdict = ComputePlan.admit([Self.chat, Self.embed], budgetBytes: 0, power: PowerState(onAC: false, charging: false, batteryPercent: 50, adapterWatts: nil))
        #expect(verdict.degraded && verdict.placements.allSatisfy { !$0.concurrentWithDecode })
    }

    @Test("Power sources parse from the IOKit dictionaries")
    func powerParsing() {
        let state = PowerSource.state(
            battery: [kIOPSPowerSourceStateKey: kIOPSACPowerValue, kIOPSIsChargingKey: true, kIOPSCurrentCapacityKey: 41],
            adapter: [kIOPSPowerAdapterWattsKey: 68])
        #expect(state == PowerState(onAC: true, charging: true, batteryPercent: 41, adapterWatts: 68))
    }

    @Test("Weight bytes follow Hub links and count TFQ6 dense and expert shards alongside residual weights")
    func weightBytes() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "plan-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let blobs = root.appending(path: "blobs"), snapshot = root.appending(path: "snapshot")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        try Data(count: 1000).write(to: blobs.appending(path: "a"))
        try Data(count: 50).write(to: snapshot.appending(path: "config.json"))
        try FileManager.default.createSymbolicLink(at: snapshot.appending(path: "model.safetensors"), withDestinationURL: blobs.appending(path: "a"))
        #expect(ServeCommand.weightBytes(snapshot.path) == 1000)
        try Data(count: 650).write(to: blobs.appending(path: "b"))
        try FileManager.default.createSymbolicLink(at: snapshot.appending(path: "moe_L01.tffp6"), withDestinationURL: blobs.appending(path: "b"))
        try Data(count: 350).write(to: snapshot.appending(path: "tfq6-00001.tffp6"))
        try Data(count: 77).write(to: snapshot.appending(path: "tfq6-00002.tffp6.tmp"))
        #expect(ServeCommand.weightBytes(snapshot.path) == 2000)
        let asset = snapshot.appending(path: "decision.aimodel")
        try FileManager.default.createDirectory(at: asset, withIntermediateDirectories: true)
        try Data(count: 300).write(to: asset.appending(path: "main.mlirb"))
        #expect(ServeCommand.weightBytes(asset.path) == 300)
    }
}
