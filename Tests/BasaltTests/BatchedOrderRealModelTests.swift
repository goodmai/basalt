import Foundation
import Testing
import MLX
import MLXLMCommon
import MLXNN
@testable import BasaltCore
@testable import BasaltInference

enum BatchProbe {
    struct WidthDelta: CustomStringConvertible {
        var maxAbs: Float
        var kl: Float
        var top1Matches: Bool
        var referenceMargin: Float

        var description: String {
            "maxAbs=\(maxAbs) kl=\(kl) top1=\(top1Matches ? "same" : "flip") margin=\(referenceMargin)"
        }
    }

    struct Report: CustomStringConvertible {
        var oneRow: Float = 0
        var sameWidthCompanions: [String: Float] = [:]
        var widthTransitions: [String: WidthDelta] = [:]
        var batchedVsSolo: Float = 0
        var batchedVsSoloKL: Float = 0
        var paddedVsUnpadded: Float = 0

        var description: String {
            let same = sameWidthCompanions.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: ", ")
            let widths = widthTransitions.sorted { $0.key < $1.key }.map { "\($0.key)(\($0.value))" }.joined(separator: ", ")
            return "oneRow=\(oneRow); sameWidth: \(same); widths: \(widths); batchedVsSolo=\(batchedVsSolo) (KL=\(batchedVsSoloKL)); paddedVsUnpadded=\(paddedVsUnpadded)"
        }
    }

    static func prefilled(_ model: any LanguageModel, _ tokens: MLXArray) throws -> [KVCache] {
        let layers = try model.newCache(parameters: nil)
        eval([model(tokens[.newAxis], cache: layers)] + layers.flatMap { $0.innerState() })
        return layers
    }

    static func joined(_ rows: [[KVCache]]) -> [KVCache] {
        let layers = rows[0].map(BatchCore.batchLayer)
        for (index, layer) in layers.enumerated() { BatchCore.join(rows.map { $0[index] }, into: layer) }
        return layers
    }

    static func row(_ model: any LanguageModel, _ inputs: [MLXArray], target: Int) throws -> MLXArray {
        let layers = joined(try inputs.map { try prefilled(model, $0) })
        let tokens = MLXArray(Array(repeating: Int32(9), count: inputs.count)).reshaped(-1, 1)
        let logits = model(tokens, cache: layers)[target, -1].asType(.float32)
        eval(logits)
        return logits
    }

    static func solo(_ model: any LanguageModel, _ tokens: MLXArray) throws -> MLXArray {
        let layers = try prefilled(model, tokens)
        let logits = model(MLXArray([Int32(9)]).reshaped(1, 1), cache: layers)[0, -1].asType(.float32)
        eval(logits)
        return logits
    }

    static func maxAbs(_ a: MLXArray, _ b: MLXArray) -> Float { abs(a - b).max().item(Float.self) }

    static func kl(_ p: MLXArray, _ q: MLXArray) -> Float {
        let lp = p - logSumExp(p, axis: -1, keepDims: true)
        let lq = q - logSumExp(q, axis: -1, keepDims: true)
        return (exp(lp) * (lp - lq)).sum().item(Float.self)
    }

    static func topTwoMargin(_ logits: MLXArray) -> (top1: Int, margin: Float) {
        let sorted = MLX.sorted(logits, axis: -1)
        let n = sorted.dim(-1)
        let top1 = argMax(logits, axis: -1).item(Int.self)
        let margin = n >= 2 ? (sorted[n - 1] - sorted[n - 2]).item(Float.self) : 0
        return (top1, margin)
    }

    static func widthDelta(_ candidate: MLXArray, reference: MLXArray) -> WidthDelta {
        let refTop = topTwoMargin(reference)
        let candTop = argMax(candidate, axis: -1).item(Int.self)
        return WidthDelta(
            maxAbs: maxAbs(candidate, reference),
            kl: kl(reference, candidate),
            top1Matches: refTop.top1 == candTop,
            referenceMargin: refTop.margin
        )
    }

    static func run(_ model: any LanguageModel, _ inputs: [MLXArray]) throws -> Report {
        let ordered = inputs.sorted { $0.dim(0) > $1.dim(0) }
        let (a, b, c, d) = (ordered[0], ordered[1], ordered[2], ordered[ordered.count - 1])
        let alone = try solo(model, a)
        let ref2 = try row(model, [a, a], target: 0)
        let ref3 = try row(model, [a, a, a], target: 0)
        let ref4 = try row(model, [a, a, a, a], target: 0)
        var report = Report()
        report.oneRow = maxAbs(try row(model, [a], target: 0), alone)
        report.sameWidthCompanions = [
            "w2:[A,B]": maxAbs(try row(model, [a, b], target: 0), ref2),
            "w2:[B,A]": maxAbs(try row(model, [b, a], target: 1), ref2),
            "w3:[C,B,A]": maxAbs(try row(model, [c, b, a], target: 2), ref3),
            "w4:[A,B,C,D]": maxAbs(try row(model, [a, b, c, d], target: 0), ref4),
            "w4:[D,C,B,A]": maxAbs(try row(model, [d, c, b, a], target: 3), ref4),
        ]
        report.widthTransitions = [
            "1->2": widthDelta(ref2, reference: alone),
            "2->3": widthDelta(ref3, reference: ref2),
            "2->4": widthDelta(ref4, reference: ref2),
            "1->4": widthDelta(ref4, reference: alone),
        ]
        report.batchedVsSolo = report.widthTransitions["1->2"]?.maxAbs ?? 0
        report.batchedVsSoloKL = report.widthTransitions["1->2"]?.kl ?? 0
        report.paddedVsUnpadded = maxAbs(try row(model, [a, d], target: 1), try row(model, [d, d], target: 0))
        return report
    }
}

@Suite("Batched decode keeps a row's logits independent of companions that add no padding (#319, #255, #1589)", .serialized)
struct BatchedOrderTests {
    @Test("Tiny qwen35, lfm2, gemma4 and gemma4Moe: one row through the batched path equals solo, and unpadded companions of any order leave the row bit for bit",
          arguments: [TinyModel.Family.qwen35, .lfm2, .gemma4, .gemma4Moe])
    func tiny(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let report = try BatchProbe.run(model, BatchFixture.prompts.map { MLXArray($0.map(Int32.init)) })
        #expect(report.oneRow == 0, "\(report)")
        #expect(report.sameWidthCompanions.values.allSatisfy { $0 == 0 }, "\(report)")
        #expect(report.widthTransitions["2->3"]?.maxAbs == 0, "\(report)")
        #expect(report.widthTransitions["2->4"]?.maxAbs == 0, "\(report)")
        #expect(report.batchedVsSolo < 1e-4 && report.paddedVsUnpadded < 1e-4, "\(report)")
    }

    @Test("Isolated 4-bit QuantizedLinear at realistic K=1024 N=1024 preserves bit-exact fixed-width row independence across forward and reversed slots (#1589)")
    func quantizedLinearFixedWidthIndependence() {
        let key = MLXRandom.key(1589)
        let keys = MLXRandom.split(key: key, into: 5)
        let dense = (MLXRandom.normal([1024, 1024], key: keys[0]) * Float(0.05)).asType(.bfloat16)
        let (qWeight, scales, biases) = MLX.quantized(dense, groupSize: 64, bits: 4, mode: .affine)
        let layer = QuantizedLinear(weight: qWeight, bias: nil, scales: scales, biases: biases, groupSize: 64, bits: 4, mode: .affine)
        let rows = (1 ... 4).map { MLXRandom.normal([1, 1024], key: keys[$0]).asType(.bfloat16) }
        let a = rows[0]
        let ref4 = layer(concatenated([a, a, a, a], axis: 0))[0].asType(.float32)
        let fwd4 = layer(concatenated(rows, axis: 0))[0].asType(.float32)
        let rev4 = layer(concatenated(rows.reversed(), axis: 0))[3].asType(.float32)
        let ref2 = layer(concatenated([a, a], axis: 0))[0].asType(.float32)
        let ref3 = layer(concatenated([rows[2], rows[1], a], axis: 0))[2].asType(.float32)
        eval(ref4, fwd4, rev4, ref2, ref3)
        #expect(BatchProbe.maxAbs(fwd4, ref4) == 0)
        #expect(BatchProbe.maxAbs(rev4, ref4) == 0)
        #expect(BatchProbe.maxAbs(ref3, ref2) == 0)
        #expect(BatchProbe.maxAbs(ref4, ref2) < 0.05)
    }
}

@Suite("Batched greedy decode on real hybrid and sliding-window models: fixed-width exactness and width-transition bounds (#319, #255, #1589)", .serialized)
struct BatchedOrderRealModelTests {
    static var modelPaths: [String] {
        let env = ProcessInfo.processInfo.environment
        guard env["BASALT_E2E"] == "1" else { return [] }
        return (env["BASALT_E2E_BATCH_MODELS"] ?? "").split(separator: ",").map(String.init)
    }

    static let prompts = [
        "Write a short story about a lighthouse keeper during a storm.",
        "List three facts about Mars.",
        "Explain in two sentences why the sky is blue, and then give one everyday example that shows the same effect at work.",
        "Name a prime number above 100.",
    ]

    @Test("One row equals solo, fixed-width companions and position swaps leave a row bit for bit, and cross-width kernel transitions stay within tight KL bounds",
          .enabled(if: !modelPaths.isEmpty, "set BASALT_E2E=1 and BASALT_E2E_BATCH_MODELS"), arguments: modelPaths)
    func realModel(path: String) async throws {
        let engine = MLXInferenceEngine()
        try await engine.load(modelPath: path)
        let container = try #require(await engine.container)
        var inputs: [MLXArray] = []
        for prompt in Self.prompts { inputs.append(try await container.prepare(input: UserInput(chat: [.user(prompt)])).text.tokens.reshaped(-1)) }
        let report = try await container.perform(nonSendable: inputs) { context, inputs -> BatchProbe.Report? in
            guard BatchedTokenIterator.batchableLayers(try context.model.newCache(parameters: nil)) != nil else { return nil }
            return try withError { try BatchProbe.run(context.model, inputs) }
        }
        print("[#1589] \(path): \(report.map(String.init(describing:)) ?? "not batchable")")
        guard let report else { return }
        #expect(report.oneRow == 0, "\(report)")
        #expect(report.sameWidthCompanions.values.allSatisfy { $0 == 0 }, "\(report)")
        #expect(report.widthTransitions.values.allSatisfy { $0.kl < 0.02 }, "\(report)")
    }
}
