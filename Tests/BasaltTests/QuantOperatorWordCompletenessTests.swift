import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Quant operator-word algebraic completeness & code-agreement regression harness (#1407, #546)", .serialized)
struct QuantOperatorWordCompletenessTests {
    @Test("Operator-word pipeline matches stock reference across all completeness methods", arguments: QuantMethodKind.allCases)
    func matrixCompletenessAcrossAllMethods(method: QuantMethodKind) {
        let w = MatrixF64.from(MLXRandom.normal([64, 128], key: MLXRandom.key(140701)).asType(.float32) * Float(0.25))
        let x = MatrixF64.from(MLXRandom.normal([96, 128], key: MLXRandom.key(140702)).asType(.float32) * Float(0.5))

        let (report, _, _) = QuantOperatorWordCompleteness.compareMatrix(
            weight: w,
            hessian: x.covariance(),
            activations: x,
            method: method,
            groupSize: 64
        )
        #expect(report.integerCodeAgreement == 1.0)
        #expect(report.maxRelFrobeniusDiff <= (method.hasDiscreteChoices ? 1e-6 : 1e-5))
        #expect(report.maxLogitGap < 1e-4)
        if let awq = report.awqDetails {
            #expect(awq.scaleAlphaAgreement == 1.0)
            #expect(awq.clipAgreement == 1.0)
            #expect(awq.finalCodeAgreement == 1.0)
        }
    }

    @Test("Negative control: GPTQ w3 g64 with mismatched official blocksize 128 != 64 drops agreement below 1.0")
    func negativeControlGPTQBlocksizeMismatch() {
        let w = MatrixF64.from(MLXRandom.normal([64, 256], key: MLXRandom.key(140703)).asType(.float32) * Float(0.25))
        let x = MatrixF64.from(MLXRandom.normal([128, 256], key: MLXRandom.key(140704)).asType(.float32) * Float(0.5))
        let h = x.covariance()

        let (mismatch, _, _) = QuantOperatorWordCompleteness.compareMatrix(
            weight: w, hessian: h, activations: x, method: .gptqW3G64, groupSize: 64, referenceBlockSize: 128
        )
        #expect(mismatch.integerCodeAgreement < 1.0)
        #expect(mismatch.maxRelFrobeniusDiff > 1e-3)
        #expect(mismatch.maxLogitGap > 1e-3)

        let (matched, _, _) = QuantOperatorWordCompleteness.compareMatrix(
            weight: w, hessian: h, activations: x, method: .gptqW3G64, groupSize: 64, referenceBlockSize: 64
        )
        #expect(matched.integerCodeAgreement == 1.0)
        #expect(matched.maxRelFrobeniusDiff <= 1e-6)
    }

    @Test("AWQ search rules and operator-word algebraic invariants hold exactly")
    func awqRulesAndOperatorWordInvariants() {
        let w = MatrixF64.from(MLXRandom.normal([32, 64], key: MLXRandom.key(140705)).asType(.float32) * Float(0.2))
        let x = MatrixF64.from(MLXRandom.normal([48, 64], key: MLXRandom.key(140706)).asType(.float32) * Float(0.6))
        let blockOut: AWQBlockOutput = { ws in x.matmul(ws[0].transposed()) }
        let cand = QuantOperatorWordCompleteness.wordAWQScaleCandidate(bits: 4, groupSize: 64)
        let (scales, alpha) = QuantOperatorWordCompleteness.awqSearchScale(inputs: x, blockOutput: blockOut, weights: [w], quantizer: cand, gridSize: 20)
        #expect(scales.count == 64)
        #expect(alpha >= 0.0 && alpha < 1.0)
        let scaleBalance = ((scales.max() ?? 1.0) * (scales.min() ?? 1.0)).squareRoot()
        #expect(abs(scaleBalance - 1.0) < 1e-6)

        let clipCand = QuantOperatorWordCompleteness.wordAWQClipCandidate(bits: 4, groupSize: 64)
        let clipBounds = QuantOperatorWordCompleteness.awqSearchClip(
            weight: w.scaledColumns(scales), inputs: x.scaledColumns(scales, divide: true),
            quantizer: clipCand, groupSize: 64, gridSize: 20, maxShrink: 0.5
        )
        #expect(clipBounds.count == 32)
        #expect(clipBounds.allSatisfy { $0 > 0.0 })

        let fullRankWord = QuantOperatorWord(name: "svd.exact", operators: [
            .gaugeWhitening(.init(hessian: x.covariance())),
            .truncateSVD(.init(keepRatio: 1.0, explicitRank: 32)),
            .contractFactor(.init(target: .whiteningInverse)),
        ])
        let recon = QuantOperatorWordCompleteness.evaluateWord(fullRankWord, initialState: OperatorWordState(weight: w, groupSize: 64)).reconstructedWeight()
        #expect(recon.relativeFrobeniusDiff(to: w) < 1e-10)
    }

    @Test("TinyModel Qwen3Small layer-by-layer operator-word vs reference achieves weight, greedy, and logit parity (#228)", arguments: QuantMethodKind.allCases)
    func tinyModelQwen3SmallLayerByLayerParity(method: QuantMethodKind) throws {
        let refModel = try TinyModel.make(.qwen3Small)
        let wordModel = try TinyModel.make(.qwen3Small)
        refModel.train(false)
        wordModel.train(false)
        let calibTokens = MLXArray([Int32(2), 5, 7, 11, 13, 3, 17, 19, 23, 29, 31, 37]).reshaped([1, 12])
        let evalTokens = MLXArray([Int32(1), 5, 12, 7, 5, 9, 14, 21]).reshaped([1, 8])

        let outcome = try Qwen3CompletenessHarness.run(
            refModel: refModel,
            wordModel: wordModel,
            method: method,
            calibTokens: calibTokens,
            evalTokens: evalTokens
        )
        #expect(outcome.report.layerCount == 2)
        #expect(outcome.report.matrixCount == 14)
        #expect(outcome.report.integerCodeAgreement == 1.0)
        #expect(outcome.report.maxRelFrobeniusDiff <= (method.hasDiscreteChoices ? 1e-6 : 1e-5))
        #expect(outcome.report.maxLogitGap < 1e-4)
        #expect(outcome.greedyMatch)
    }
}

private enum Qwen3Bond: String, CaseIterable { case attnIn, oIn, mlpIn, downIn }

private final class CaptureBox {
    var input: MatrixF64?
    var output: MatrixF64?
}

private final class LinearCaptureTap: Linear {
    let wrapped: Linear
    let box: CaptureBox

    init(wrapping linear: Linear, box: CaptureBox) {
        self.wrapped = linear
        self.box = box
        super.init(weight: MLXArray.zeros([1, 1], dtype: .float32), bias: nil)
        freeze()
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let out = wrapped(x)
        box.input = MatrixF64.from(x)
        box.output = MatrixF64.from(out)
        return out
    }
}

private struct AWQLayerContext {
    let prefix: String
    let inputs: [Qwen3Bond: MatrixF64]
    let calibTokens: MLXArray
    let bits: Int
    let gs: Int
}

private struct AWQLayerSnapshot {
    let weights: [String: MatrixF64]
    let alphas: [Double]
    let clips: [Double]
}

private enum Qwen3CompletenessHarness {
    static let linearEntries: [(subpath: String, bond: Qwen3Bond)] = [
        ("self_attn.q_proj", .attnIn), ("self_attn.k_proj", .attnIn), ("self_attn.v_proj", .attnIn),
        ("self_attn.o_proj", .oIn),
        ("mlp.gate_proj", .mlpIn), ("mlp.up_proj", .mlpIn), ("mlp.down_proj", .downIn),
    ]

    static func run(
        refModel: any LanguageModel,
        wordModel: any LanguageModel,
        method: QuantMethodKind,
        calibTokens: MLXArray,
        evalTokens: MLXArray
    ) throws -> (report: QuantCompletenessReport, greedyMatch: Bool) {
        let prefixes = layerPrefixes(in: refModel)
        var (agreed, totalChoices, maxDiff, matrices) = (0, 0, 0.0, 0)
        var (awqAlphaMatches, awqClipMatches) = ([Double](), [Double]())

        for prefix in prefixes {
            let refInputs = try captureInputs(model: refModel, prefix: prefix, tokens: calibTokens)
            let wordInputs = try captureInputs(model: wordModel, prefix: prefix, tokens: calibTokens)
            if method == .awqW4G64 || method == .awqW3G64 {
                let refCtx = AWQLayerContext(prefix: prefix, inputs: refInputs, calibTokens: calibTokens, bits: method.bits, gs: 64)
                let wordCtx = AWQLayerContext(prefix: prefix, inputs: wordInputs, calibTokens: calibTokens, bits: method.bits, gs: 64)
                let stats = try runAWQLayer(refModel: refModel, wordModel: wordModel, refCtx: refCtx, wordCtx: wordCtx)
                maxDiff = max(maxDiff, stats.maxRelDiff)
                awqAlphaMatches.append(stats.alphaAgreement)
                awqClipMatches.append(stats.clipAgreement)
            } else {
                let stats = runLinearLayer(refModel: refModel, wordModel: wordModel, prefix: prefix, refInputs: refInputs, wordInputs: wordInputs, method: method)
                maxDiff = max(maxDiff, stats.maxRelDiff)
                agreed += stats.agreed
                totalChoices += stats.total
            }
            matrices += linearEntries.count
        }
        var finalDetails: AWQAgreementDetails?
        if method == .awqW4G64 || method == .awqW3G64 {
            let fin = finalizeAWQ(refModel: refModel, wordModel: wordModel, prefixes: prefixes, bits: method.bits)
            maxDiff = max(maxDiff, fin.maxRelDiff)
            let (alphaMin, clipMin) = (awqAlphaMatches.min() ?? 1.0, awqClipMatches.min() ?? 1.0)
            finalDetails = AWQAgreementDetails(scaleAlphaAgreement: alphaMin, clipAgreement: clipMin, finalCodeAgreement: fin.codeAgreement)
            (agreed, totalChoices) = (Int((min(alphaMin, min(clipMin, fin.codeAgreement)) * 1000.0).rounded()), 1000)
        }
        let (gap, greedyMatch) = QuantOperatorWordCompleteness.compareLogits(refModel(evalTokens, cache: nil), wordModel(evalTokens, cache: nil))
        let agreement = method.hasDiscreteChoices ? Double(agreed) / Double(max(1, totalChoices)) : 1.0
        let report = QuantCompletenessReport(
            methodName: method.rawValue, integerCodeAgreement: agreement, maxRelFrobeniusDiff: maxDiff,
            maxLogitGap: gap, counts: QuantCompletenessCounts(layers: prefixes.count, matrices: matrices, hasDiscreteChoices: method.hasDiscreteChoices),
            awqDetails: finalDetails
        )
        return (report, greedyMatch)
    }

    private static func layerPrefixes(in model: any LanguageModel) -> [String] {
        let suffix = ".self_attn.q_proj"
        let found = model.namedModules().compactMap { path, _ -> String? in
            path.hasSuffix(suffix) ? String(path.dropLast(suffix.count)) : nil
        }
        return found.sorted { (Int($0.split(separator: ".").last ?? "") ?? 0) < (Int($1.split(separator: ".").last ?? "") ?? 0) }
    }

    private static func captureInputs(model: any LanguageModel, prefix: String, tokens: MLXArray) throws -> [Qwen3Bond: MatrixF64] {
        let map: [(String, Qwen3Bond)] = [
            ("\(prefix).self_attn.q_proj", .attnIn), ("\(prefix).self_attn.o_proj", .oIn),
            ("\(prefix).mlp.gate_proj", .mlpIn), ("\(prefix).mlp.down_proj", .downIn),
        ]
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var (originals, taps, boxes): ([(String, Module)], [(String, Module)], [(Qwen3Bond, CaptureBox)]) = ([], [], [])
        for (path, bond) in map {
            guard let lin = modules[path] as? Linear else { continue }
            let box = CaptureBox()
            originals.append((path, lin))
            taps.append((path, LinearCaptureTap(wrapping: lin, box: box)))
            boxes.append((bond, box))
        }
        try FlintModel.applyLeafModuleUpdatesChecked(taps, in: model)
        model.invalidateCompiledTraces()
        defer {
            try? FlintModel.applyLeafModuleUpdatesChecked(originals, in: model)
            model.invalidateCompiledTraces()
        }
        let out = model(tokens, cache: nil)
        eval(out)
        var result: [Qwen3Bond: MatrixF64] = [:]
        for (bond, box) in boxes { if let inp = box.input { result[bond] = inp } }
        return result
    }

    private static func runLinearLayer(
        refModel: any LanguageModel, wordModel: any LanguageModel, prefix: String,
        refInputs: [Qwen3Bond: MatrixF64], wordInputs: [Qwen3Bond: MatrixF64], method: QuantMethodKind
    ) -> (maxRelDiff: Double, agreed: Int, total: Int) {
        let refParams = Dictionary(uniqueKeysWithValues: refModel.parameters().flattened())
        let wordParams = Dictionary(uniqueKeysWithValues: wordModel.parameters().flattened())
        var (refUpdates, wordUpdates): ([(String, MLXArray)], [(String, MLXArray)]) = ([], [])
        var (maxDiff, agreed, total) = (0.0, 0, 0)
        for (subpath, bond) in linearEntries {
            let key = "\(prefix).\(subpath).weight"
            guard let rw = refParams[key], let ww = wordParams[key] else { continue }
            let refIn = refInputs[bond]
            let res = QuantOperatorWordCompleteness.compareMatrix(
                weight: MatrixF64.from(rw), hessian: refIn?.covariance(), activations: refIn, method: method, groupSize: 64
            )
            maxDiff = max(maxDiff, res.report.maxRelFrobeniusDiff)
            let count = res.refWeight.data.count
            agreed += Int((res.report.integerCodeAgreement * Double(count)).rounded())
            total += count
            refUpdates.append((key, res.refWeight.toMLXArray(dtype: rw.dtype)))

            let wordIn = wordInputs[bond]
            let wordH = wordIn?.covariance()
            let wordState = QuantOperatorWordCompleteness.evaluateWord(
                QuantOperatorWordCompleteness.buildWord(for: method, groupSize: 64, hessian: wordH),
                initialState: OperatorWordState(weight: MatrixF64.from(ww), hessian: wordH, activations: wordIn, groupSize: 64)
            )
            wordUpdates.append((key, wordState.reconstructedWeight().toMLXArray(dtype: ww.dtype)))
        }
        refModel.update(parameters: ModuleParameters.unflattened(refUpdates))
        wordModel.update(parameters: ModuleParameters.unflattened(wordUpdates))
        return (maxDiff, agreed, total)
    }
}

extension Qwen3CompletenessHarness {
    private static func runAWQLayer(
        refModel: any LanguageModel, wordModel: any LanguageModel, refCtx: AWQLayerContext, wordCtx: AWQLayerContext
    ) throws -> (maxRelDiff: Double, alphaAgreement: Double, clipAgreement: Double) {
        let probeModel = try TinyModel.make(.qwen3Small)
        probeModel.train(false)
        try probeModel.update(parameters: ModuleParameters.unflattened(refModel.parameters().flattened()), verify: .all)
        let refSnap = try applyAWQCore(model: refModel, ctx: refCtx, useWord: false)
        let probeSnap = try applyAWQCore(model: probeModel, ctx: refCtx, useWord: true)

        var maxDiff = 0.0
        for key in refSnap.weights.keys {
            if let rw = refSnap.weights[key], let ww = probeSnap.weights[key] {
                maxDiff = max(maxDiff, ww.relativeFrobeniusDiff(to: rw))
            }
        }
        let alphaAg = QuantOperatorWordCompleteness.fractionEqual(refSnap.alphas, probeSnap.alphas)
        let clipAg = QuantOperatorWordCompleteness.fractionEqual(refSnap.clips, probeSnap.clips)
        _ = try applyAWQCore(model: wordModel, ctx: wordCtx, useWord: true)
        return (maxDiff, alphaAg, clipAg)
    }

    private static func applyAWQCore(model: any LanguageModel, ctx: AWQLayerContext, useWord: Bool) throws -> AWQLayerSnapshot {
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
        var (wMap, dtypes): ([String: MatrixF64], [String: DType]) = ([:], [:])
        for n in names { let arr = params["\(ctx.prefix).\(n).weight"]!; wMap[n] = MatrixF64.from(arr); dtypes[n] = arr.dtype }
        var attnGain = MatrixF64.from(params["\(ctx.prefix).input_layernorm.weight"]!).data
        var mlpGain = MatrixF64.from(params["\(ctx.prefix).post_attention_layernorm.weight"]!).data

        let sCand = useWord ? QuantOperatorWordCompleteness.wordAWQScaleCandidate(bits: ctx.bits, groupSize: ctx.gs) : QuantOperatorWordCompleteness.refAWQScaleCandidate(bits: ctx.bits, groupSize: ctx.gs)
        let cCand = useWord ? QuantOperatorWordCompleteness.wordAWQClipCandidate(bits: ctx.bits, groupSize: ctx.gs) : QuantOperatorWordCompleteness.refAWQClipCandidate(bits: ctx.bits, groupSize: ctx.gs)

        let (sAttn, aAttn) = try searchAttnAWQScale(model: model, ctx: ctx, weights: [wMap["self_attn.q_proj"]!, wMap["self_attn.k_proj"]!, wMap["self_attn.v_proj"]!], dtypes: [dtypes["self_attn.q_proj"]!, dtypes["self_attn.k_proj"]!, dtypes["self_attn.v_proj"]!], quantizer: sCand)
        let (sMlp, aMlp) = QuantOperatorWordCompleteness.awqSearchScale(inputs: ctx.inputs[.mlpIn]!, blockOutput: { swiGLUMLP($0[0], $0[1], wMap["mlp.down_proj"]!, x: ctx.inputs[.mlpIn]!) }, weights: [wMap["mlp.gate_proj"]!, wMap["mlp.up_proj"]!], quantizer: sCand)
        let (sDown, aDown) = QuantOperatorWordCompleteness.awqSearchScale(inputs: ctx.inputs[.downIn]!, blockOutput: { ctx.inputs[.downIn]!.matmul($0[0].transposed()) }, weights: [wMap["mlp.down_proj"]!], quantizer: sCand)

        for c in attnGain.indices { attnGain[c] /= sAttn[c] }
        for c in mlpGain.indices { mlpGain[c] /= sMlp[c] }
        for n in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"] { wMap[n] = wMap[n]!.scaledColumns(sAttn) }
        for n in ["mlp.gate_proj", "mlp.up_proj"] { wMap[n] = wMap[n]!.scaledColumns(sMlp) }
        wMap["mlp.up_proj"] = divideRows(wMap["mlp.up_proj"]!, scales: sDown)
        wMap["mlp.down_proj"] = wMap["mlp.down_proj"]!.scaledColumns(sDown)

        let scaledInputs: [Qwen3Bond: MatrixF64] = [
            .attnIn: ctx.inputs[.attnIn]!.scaledColumns(sAttn, divide: true), .oIn: ctx.inputs[.oIn]!,
            .mlpIn: ctx.inputs[.mlpIn]!.scaledColumns(sMlp, divide: true), .downIn: ctx.inputs[.downIn]!.scaledColumns(sDown, divide: true),
        ]
        var clips: [Double] = []
        for (n, bond) in [("self_attn.v_proj", Qwen3Bond.attnIn), ("self_attn.o_proj", .oIn), ("mlp.gate_proj", .mlpIn), ("mlp.up_proj", .mlpIn), ("mlp.down_proj", .downIn)] {
            let mv = QuantOperatorWordCompleteness.awqSearchClip(weight: wMap[n]!, inputs: scaledInputs[bond]!, quantizer: cCand, groupSize: ctx.gs)
            wMap[n] = QuantOperatorWordCompleteness.clampMatrix(wMap[n]!, maxVal: mv, groupSize: ctx.gs)
            clips.append(contentsOf: mv)
        }
        var updates = names.map { ("\(ctx.prefix).\($0).weight", wMap[$0]!.toMLXArray(dtype: dtypes[$0]!)) }
        let attnNormArr = MatrixF64(rows: 1, cols: attnGain.count, data: attnGain)
        let mlpNormArr = MatrixF64(rows: 1, cols: mlpGain.count, data: mlpGain)
        updates.append(("\(ctx.prefix).input_layernorm.weight", attnNormArr.toMLXArray(dtype: params["\(ctx.prefix).input_layernorm.weight"]!.dtype).reshaped([attnGain.count])))
        updates.append(("\(ctx.prefix).post_attention_layernorm.weight", mlpNormArr.toMLXArray(dtype: params["\(ctx.prefix).post_attention_layernorm.weight"]!.dtype).reshaped([mlpGain.count])))
        model.update(parameters: ModuleParameters.unflattened(updates))
        wMap["input_layernorm"] = attnNormArr
        wMap["post_attention_layernorm"] = mlpNormArr
        return AWQLayerSnapshot(weights: wMap, alphas: [aAttn, aMlp, aDown], clips: clips)
    }

    private static func searchAttnAWQScale(
        model: any LanguageModel, ctx: AWQLayerContext, weights: [MatrixF64], dtypes: [DType], quantizer: AWQScaleQuantizer
    ) throws -> (scales: [Double], alpha: Double) {
        let input = ctx.inputs[.attnIn]!
        let oPath = "\(ctx.prefix).self_attn.o_proj"
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        guard let oLin = named[oPath] as? Linear else { return ([Double](repeating: 1.0, count: input.cols), 0.0) }
        let box = CaptureBox()
        try FlintModel.applyLeafModuleUpdatesChecked([(oPath, LinearCaptureTap(wrapping: oLin, box: box))], in: model)
        model.invalidateCompiledTraces()
        let keys = ["\(ctx.prefix).self_attn.q_proj.weight", "\(ctx.prefix).self_attn.k_proj.weight", "\(ctx.prefix).self_attn.v_proj.weight"]
        defer {
            let restore = zip(keys, zip(weights, dtypes)).map { ($0.0, $0.1.0.toMLXArray(dtype: $0.1.1)) }
            model.update(parameters: ModuleParameters.unflattened(restore))
            try? FlintModel.applyLeafModuleUpdatesChecked([(oPath, oLin)], in: model)
            model.invalidateCompiledTraces()
        }
        let blockOut: AWQBlockOutput = { ws in
            let upd = zip(keys, zip(ws, dtypes)).map { ($0.0, $0.1.0.toMLXArray(dtype: $0.1.1)) }
            model.update(parameters: ModuleParameters.unflattened(upd))
            let y = model(ctx.calibTokens, cache: nil)
            eval(y)
            return box.output ?? MatrixF64.zeros(rows: input.rows, cols: input.cols)
        }
        return QuantOperatorWordCompleteness.awqSearchScale(inputs: input, blockOutput: blockOut, weights: weights, quantizer: quantizer)
    }

    private static func swiGLUMLP(_ gate: MatrixF64, _ up: MatrixF64, _ down: MatrixF64, x: MatrixF64) -> MatrixF64 {
        let (g, u) = (x.matmul(gate.transposed()), x.matmul(up.transposed()))
        var hidden = [Double](repeating: 0, count: g.data.count)
        for i in g.data.indices { let v = g.data[i]; hidden[i] = (v / (1.0 + Foundation.exp(-v))) * u.data[i] }
        return MatrixF64(rows: g.rows, cols: g.cols, data: hidden).matmul(down.transposed())
    }

    private static func divideRows(_ w: MatrixF64, scales: [Double]) -> MatrixF64 {
        var out = w.data
        for r in 0 ..< w.rows { for c in 0 ..< w.cols { out[r * w.cols + c] /= scales[r] } }
        return MatrixF64(rows: w.rows, cols: w.cols, data: out)
    }

    private static func finalizeAWQ(refModel: any LanguageModel, wordModel: any LanguageModel, prefixes: [String], bits: Int) -> (maxRelDiff: Double, codeAgreement: Double) {
        let refParams = Dictionary(uniqueKeysWithValues: refModel.parameters().flattened())
        let wordParams = Dictionary(uniqueKeysWithValues: wordModel.parameters().flattened())
        let method: QuantMethodKind = bits == 4 ? .awqW4G64 : .awqW3G64
        var (refUpd, wordUpd): ([(String, MLXArray)], [(String, MLXArray)]) = ([], [])
        var (maxDiff, matched, total) = (0.0, 0, 0)
        for prefix in prefixes {
            for (subpath, _) in linearEntries {
                let key = "\(prefix).\(subpath).weight"
                guard let rw = refParams[key], let ww = wordParams[key] else { continue }
                let rRes = QuantOperatorWordCompleteness.referenceAWQPseudoQuantize(weight: MatrixF64.from(rw), bits: bits, groupSize: 64)
                let wState = QuantOperatorWordCompleteness.evaluateWord(QuantOperatorWordCompleteness.buildWord(for: method, groupSize: 64), initialState: OperatorWordState(weight: MatrixF64.from(ww), groupSize: 64))
                let wRecon = wState.reconstructedWeight()
                maxDiff = max(maxDiff, wRecon.relativeFrobeniusDiff(to: rRes.weight))
                let eq = QuantOperatorWordCompleteness.fractionEqual(rRes.codes, wState.codes ?? [])
                matched += Int((eq * Double(rRes.codes.count)).rounded())
                total += rRes.codes.count
                refUpd.append((key, rRes.weight.toMLXArray(dtype: rw.dtype)))
                wordUpd.append((key, wRecon.toMLXArray(dtype: ww.dtype)))
            }
        }
        refModel.update(parameters: ModuleParameters.unflattened(refUpd))
        wordModel.update(parameters: ModuleParameters.unflattened(wordUpd))
        return (maxDiff, Double(matched) / Double(max(1, total)))
    }
}
