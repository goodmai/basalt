import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Clustered output head on a real model with an MTP head: the output projection's share of a draft step and top-1 / top-k recall on real hidden states (#937 kill criterion)", .serialized)
struct ClusteredOutputHeadRealModelTests {
    static var modelPath: String? {
        let env = ProcessInfo.processInfo.environment
        guard env["BASALT_E2E"] == "1", let path = env["BASALT_E2E_CLUSTERED_HEAD_MODEL_PATH"], !path.isEmpty else { return nil }
        return path
    }

    static let clusterCounts = [1024, 2048, 4096]
    static let probeCounts = [8, 16, 32, 64]
    static let topK = 8
    static let rounds = 32
    static let promptTokens = 1024

    struct TargetStates {
        let tokens: MLXArray
        let hidden: MLXArray
        let bonus: MLXArray
    }

    static func medianMicros(_ body: () -> Void) -> Double {
        body()
        var samples: [Double] = []
        for _ in 0 ..< rounds {
            let start = ContinuousClock.now
            body()
            samples.append((ContinuousClock.now - start) / .microseconds(1))
        }
        return samples.sorted()[samples.count / 2]
    }

    static func outputHead(_ model: any LanguageModel) -> (project: (MLXArray) -> MLXArray, weight: ClusteredHeadWeight?, typeName: String)? {
        let modules = (model as Module).namedModules()
        let headModule = modules.first { $0.0.split(separator: ".").last.map(String.init) == "lm_head" }?.1
        guard let table = modules.first(where: { $0.0.split(separator: ".").last.map(String.init) == "embed_tokens" })?.1 as? Embedding
        else { return nil }
        let head = headModule as? Linear
        let typeName = headModule.map { String(describing: type(of: $0)) } ?? "tied \(type(of: table))"
        let weight = headModule == nil || head != nil ? ClusteredHeadWeight(head: head, embedding: table) : nil
        return ({ hidden in head.map { $0(hidden) } ?? table.asLinear(hidden) }, weight, typeName)
    }

    static func targetStates(_ model: any LanguageModel, ids: [Int]) throws -> TargetStates {
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let tokens = MLXArray(ids.map(Int32.init))[.newAxis]
        let output = model(LMInput.Text(tokens: tokens), cache: try model.newCache(parameters: nil), state: state)
        let hidden = try #require(output.state?[mtpLastHiddenStatesKey], "the target emits no MTP hidden states")
        let bonus = output.logits[0..., -1, 0...].argMax(axis: -1).asType(.int32)
        eval(hidden, bonus)
        return TargetStates(tokens: tokens, hidden: hidden, bonus: bonus)
    }

    static func draftStepMicros(_ drafter: any StatefulMTPDrafterModel, model: any LanguageModel, prompt: TargetStates) -> Double {
        let sampler = ArgMaxSampler()
        var state = drafter.makeState(parameters: nil)
        drafter.prepareDrafterState(
            target: model, input: MTPPrefillInput(promptTokens: prompt.tokens, targetHidden: prompt.hidden, firstBonus: prompt.bonus),
            state: &state, sampler: sampler)
        let lastHidden = prompt.hidden[0..., (-1)..., 0...]
        var token = prompt.bonus
        return medianMicros {
            let input = MTPDraftInput(lastToken: token.reshaped(-1), lastHidden: lastHidden, sharedKV: [:], queryOffset: state.nextPosition, blockSize: 2)
            token = drafter.draftBlock(target: model, input: input, state: &state, sampler: sampler)
            eval(token)
        }
    }

    static func exactTop(_ project: (MLXArray) -> MLXArray, hidden: MLXArray) -> [[Int32]] {
        (0 ..< hidden.dim(1)).map { row in
            let logits = project(hidden[0..., row ..< (row + 1), 0...]).reshaped(-1).asType(.float32)
            let top = argPartition(-logits, kth: topK - 1, axis: -1)[..<topK]
            let ranked = top.take(argSort(-logits.take(top, axis: 0), axis: -1), axis: 0)
            return ranked.asType(.int32).asArray(Int32.self)
        }
    }

    static func recall(_ head: ClusteredOutputHead, hidden: MLXArray, exact: [[Int32]]) -> (top1: Double, topK: Double, wholeClusters: Double) {
        var (first, all, whole) = (0, 0, 0)
        for (row, top) in exact.enumerated() {
            let state = hidden[0..., row ..< (row + 1), 0...]
            let members = Set(head.candidates(state).tokens.asArray(Int32.self))
            first += members.contains(top[0]) ? 1 : 0
            all += top.filter { members.contains($0) }.count
            whole += head.probedSlots(state).wholeClusters.item(Int.self)
        }
        let rows = Double(max(1, exact.count))
        return (Double(first) / rows, Double(all) / Double(max(1, exact.count * topK)), Double(whole) / rows)
    }

    static func sweep(
        _ weight: ClusteredHeadWeight,
        clusters: Int,
        reduction: ClusteredHeadReduction,
        hidden: MLXArray,
        exact: [[Int32]],
        log: ModelRunLog
    ) throws {
        Memory.clearCache()
        let start = ContinuousClock.now
        var head = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: clusters, reduction: reduction))
        let seconds = (ContinuousClock.now - start) / .seconds(1)
        let sizes = (0 ..< clusters).map { head.layout.offsets[$0 + 1] - head.layout.offsets[$0] }
        log.record("build", String(
            format: "clusters %d reduction %@ %.1f s | slots %d width %d | largest cluster %d empty %d",
            clusters, reduction.rawValue, seconds, head.slotCount, head.layout.slotWidth, sizes.max() ?? 0, sizes.filter { $0 == 0 }.count))
        let probe = hidden[0..., (-1)..., 0...]
        for probes in probeCounts {
            head.probes = probes
            let micros = medianMicros { eval(head.argMax(probe)) }
            let (top1, topK, whole) = recall(head, hidden: hidden, exact: exact)
            log.record("recall", String(
                format: "clusters %d reduction %@ slot budget %d candidates %d whole clusters %.1f | clustered head %.1f us | top-1 %.4f top-%d %.4f over %d rows",
                clusters, reduction.rawValue, probes, probes * head.layout.slotWidth, whole, micros, top1, Self.topK, topK, exact.count))
        }
    }

    static func measure(_ context: ModelContext, directory: URL, prompts: [String], log: ModelRunLog) throws {
        let model = context.model
        let found = try #require(outputHead(model), "no lm_head or embed_tokens the clustered head can read")
        guard let weight = found.weight else {
            log.record("skip", "unsupported head type \(found.typeName): its forward is not a plain matmul over its stored rows")
            return
        }
        let loaded = try MTPSidecar.load(directory: directory, target: model)
        guard let drafter = loaded as? any StatefulMTPDrafterModel else {
            let name = loaded.map { String(describing: type(of: $0)) } ?? "none"
            log.record("skip", "drafter \(name) is not a stateful MTP head; the kill criterion needs one")
            return
        }
        let states = try prompts.map { try targetStates(model, ids: Array(context.tokenizer.encode(text: $0).prefix(promptTokens))) }
        let hidden = concatenated(states.map(\.hidden), axis: 1)
        eval(hidden)
        let projection = medianMicros { eval(found.project(hidden[0..., (-1)..., 0...])) }
        let draftStep = draftStepMicros(drafter, model: model, prompt: states[0])
        log.record("share", String(
            format: "vocabulary %d x %d | output projection %.1f us | MTP draft step at M = 1 %.1f us | projection share %.1f%% (NO-GO below 15%%)",
            weight.rows, weight.dimensions, projection, draftStep, 100 * projection / draftStep))
        let exact = exactTop(found.project, hidden: hidden)
        for clusters in clusterCounts {
            for reduction in ClusteredHeadReduction.allCases {
                try sweep(weight, clusters: clusters, reduction: reduction, hidden: hidden, exact: exact, log: log)
            }
        }
        #expect(projection > 0 && draftStep > 0)
    }

    @Test("Output projection against a full MTP draft step at M = 1, then top-1 and top-8 recall of the clustered head over the speculative-lookup prompts for 1024, 2048 and 4096 clusters, 8 to 64 probes and each row reduction",
          .enabled(if: modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_CLUSTERED_HEAD_MODEL_PATH=<model directory with an MTP head>"))
    func killCriterion() async throws {
        let path = try #require(Self.modelPath)
        let log = try await ModelRunLog("clustered-head", modelPath: path)
        defer { log.releaseGPU() }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let prompts = try ["code", "prose", "reasoning"].map {
            try String(contentsOf: root.appending(path: "benchmarks/speculative-lookup/\($0).txt"), encoding: .utf8)
        }
        await MLXInferenceEngine.registerAliases()
        let directory = URL(fileURLWithPath: path)
        let container = try await log.step("load") { try await loadModelContainer(from: directory, using: DefaultTokenizerLoader()) }
        try await log.step("measure") {
            try await container.perform { context in
                try Self.measure(context, directory: directory, prompts: prompts, log: log)
            }
        }
        Memory.clearCache()
    }
}
