import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

struct W55INT4SpecCase: Sendable, CustomTestStringConvertible {
    let label: String
    let spec: HYV4FlashINT4PackingSpec
    let useZeroPoints: Bool

    var testDescription: String { label }
}

private enum W55HYV4FlashINT4TestSupport {
    static let parityCases: [W55INT4SpecCase] = [
        W55INT4SpecCase(label: "symmetric-offset8", spec: HYV4FlashINT4PackingSpec(groupSize: 32, symmetric: true), useZeroPoints: false),
        W55INT4SpecCase(label: "asymmetric-unsigned-zp", spec: HYV4FlashINT4PackingSpec(groupSize: 32, symmetric: false), useZeroPoints: true),
        W55INT4SpecCase(label: "asymmetric-signed-zp", spec: HYV4FlashINT4PackingSpec(groupSize: 32, symmetric: false, zeroPointSigned: true), useZeroPoints: true),
        W55INT4SpecCase(label: "signed-twos-complement-nibbles", spec: HYV4FlashINT4PackingSpec(groupSize: 32, symmetric: true, signedNibbles: true), useZeroPoints: false),
    ]

    static func makeTinyHYV4Flash() throws -> HYV4FlashModel {
        let model = try TinyModel.make(.hyV4Flash)
        model.train(false)
        return try #require(model as? HYV4FlashModel)
    }

    static func makeLiveConfig(hasOwnLMHead: Bool = true) -> HYV4FlashConfiguration {
        HYV4FlashConfiguration { cfg in
            cfg.dflyConfig = HYV4FlashDFlyConfig { $0.hasOwnLMHead = hasOwnLMHead }
        }
    }

    static func packNibblesRowMajor(rows: Int, inDim: Int, seed: Int) throws -> [UInt32] {
        let packedIn = try HFMultiBitUnpackCore.packedLength(logicalLength: inDim, bits: 4)
        var words: [UInt32] = []
        words.reserveCapacity(rows * packedIn)
        for row in 0 ..< rows {
            for wordIdx in 0 ..< packedIn {
                let nibbles = (0 ..< 8).map { UInt8((row * 11 + (wordIdx * 8 + $0) * 5 + seed) & 0x0F) }
                words.append(try HFMultiBitUnpackCore.packBlock(nibbles, bits: 4, order: .sequential)[0])
            }
        }
        return words
    }

    static func makeScales(rows: Int, numGroups: Int, seed: Int, step: Float = 0.03125) -> [Float] {
        (0 ..< (rows * numGroups)).map { Float((($0 * 7 + seed) % 9) + 1) * step }
    }

    static func makeZeroPoints(rows: Int, numGroups: Int, signed: Bool, seed: Int) -> [Int32] {
        (0 ..< (rows * numGroups)).map { idx in
            let raw = (idx * 3 + seed) & 0x0F
            return signed ? Int32(raw >= 8 ? raw : ((raw + 9) & 0x0F)) : Int32(4 + (raw % 9))
        }
    }

    static func makeStackedTensors(
        geometry: HYV4FlashStackedINT4Geometry, spec: HYV4FlashINT4PackingSpec,
        useZeroPoints: Bool, scaleDType: DType = .bfloat16, seed: Int
    ) throws -> (tensors: HYV4FlashStackedExpertTensors, words: [UInt32], scales: [Float], zeroPoints: [Int32]?) {
        let totalRows = geometry.numExperts * geometry.outDim
        let words = try packNibblesRowMajor(rows: totalRows, inDim: geometry.inDim, seed: seed)
        let packedI32 = MLXArray(words, geometry.packedShape).view(dtype: .int32)
        let scaleArr = MLXArray(makeScales(rows: totalRows, numGroups: geometry.numGroups, seed: seed + 13), geometry.scaleShape).asType(scaleDType)
        eval(packedI32, scaleArr)
        let zpInts: [Int32]? = useZeroPoints
            ? makeZeroPoints(rows: totalRows, numGroups: geometry.numGroups, signed: spec.zeroPointSigned, seed: seed + 29)
            : nil
        let zpArr = zpInts.map { MLXArray($0, geometry.scaleShape) }
        return (HYV4FlashStackedExpertTensors(packed: packedI32, scales: scaleArr, zeroPoints: zpArr), words, scaleArr.asType(.float32).asArray(Float.self), zpInts)
    }

    static func makeDFlyTensors(
        geometry: HYV4FlashDFlyINT4Geometry, spec: HYV4FlashINT4PackingSpec,
        useZeroPoints: Bool = false, scaleDType: DType = .bfloat16, scaleStep: Float = 0.03125, seed: Int
    ) throws -> (tensors: HYV4FlashDFlyINT4Tensors, words: [UInt32], scales: [Float], zeroPoints: [Int32]?) {
        let words = try packNibblesRowMajor(rows: geometry.outDim, inDim: geometry.inDim, seed: seed)
        let packedI32 = MLXArray(words, geometry.packedShape).view(dtype: .int32)
        let scaleArr = MLXArray(makeScales(rows: geometry.outDim, numGroups: geometry.numGroups, seed: seed + 5, step: scaleStep), geometry.scaleShape).asType(scaleDType)
        let shapeArr = MLXArray(geometry.expectedWeightShapeValues.map(Int64.init), [2])
        eval(packedI32, scaleArr, shapeArr)
        let zpInts: [Int32]? = useZeroPoints
            ? makeZeroPoints(rows: geometry.outDim, numGroups: geometry.numGroups, signed: spec.zeroPointSigned, seed: seed + 19)
            : nil
        let tensors = HYV4FlashDFlyINT4Tensors(
            packed: packedI32, scales: scaleArr, shapeTensor: shapeArr, zeroPoints: zpInts.map { MLXArray($0, geometry.scaleShape) }
        )
        return (tensors, words, scaleArr.asType(.float32).asArray(Float.self), zpInts)
    }

    static func buildMoERawWeights(config: HYV4FlashConfiguration, spec: HYV4FlashINT4PackingSpec) throws -> [String: MLXArray] {
        let gateUpGeom = try HYV4FlashINT4LayoutCore.stackedExpertGeometry(config: config, role: .gateUp, groupSize: spec.groupSize)
        let downGeom = try HYV4FlashINT4LayoutCore.stackedExpertGeometry(config: config, role: .down, groupSize: spec.groupSize)
        var raw: [String: MLXArray] = [:]
        for layerIdx in 0 ..< config.numHiddenLayers where config.isMoELayer(layerIdx) {
            let gu = try makeStackedTensors(geometry: gateUpGeom, spec: spec, useZeroPoints: false, scaleDType: .bfloat16, seed: 300 + layerIdx * 17)
            let dn = try makeStackedTensors(geometry: downGeom, spec: spec, useZeroPoints: false, scaleDType: .bfloat16, seed: 500 + layerIdx * 23)
            let prefix = "model.layers.\(layerIdx).mlp"
            raw["\(prefix).experts.gate_up_proj_packed"] = gu.tensors.packed
            raw["\(prefix).experts.gate_up_proj_scale"] = gu.tensors.scales
            raw["\(prefix).experts.down_proj_packed"] = dn.tensors.packed
            raw["\(prefix).experts.down_proj_scale"] = dn.tensors.scales
        }
        return raw
    }

    static func buildDFlyRawWeights(
        config: HYV4FlashConfiguration, spec: HYV4FlashINT4PackingSpec, useZeroPoints: Bool, scaleDType: DType,
        scaleStep: Float = 0.03125, verifyCPU: Bool
    ) throws -> [String: MLXArray] {
        var raw: [String: MLXArray] = [:]
        for (idx, role) in HYV4FlashDFlyLogitCorrectionRole.allCases.enumerated() {
            let geom = try HYV4FlashINT4LayoutCore.dflyLogitCorrectionGeometry(config: config, role: role, groupSize: spec.groupSize)
            let built = try makeDFlyTensors(
                geometry: geom, spec: spec, useZeroPoints: useZeroPoints, scaleDType: scaleDType, scaleStep: scaleStep, seed: 800 + idx * 31
            )
            if verifyCPU {
                let cpuRef = try HYV4FlashINT4LayoutCore.dequantizeMatrixReference(
                    packedWords: built.words, scales: built.scales, zeroPoints: built.zeroPoints, geometry: geom, spec: spec
                )
                let dense = try HYV4FlashINT4Loader.buildDFlyLogitCorrectionModule(
                    built.tensors, geometry: geom, spec: spec, mode: .denseDecompressed, denseDType: .float32
                )
                eval(dense.module.weight)
                #expect(maxAbsDiff(dense.module.weight.reshaped(-1).asArray(Float.self), cpuRef) < 1e-5)
            }
            let stem = "model.dfly_layers.logit_correction.\(role.rawValue)"
            raw[stem + ".weight_packed"] = built.tensors.packed
            raw[stem + ".weight_scale"] = built.tensors.scales
            raw[stem + ".weight_shape"] = built.tensors.shapeTensor
            if let zp = built.tensors.zeroPoints { raw[stem + ".weight_zero_point"] = zp }
        }
        return raw
    }

    static func cpuExpertMatmul(input: [Float], weights: [Float], indices: [Int32], outDim: Int, inDim: Int) -> [Float] {
        let expertStride = outDim * inDim
        var out = [Float](repeating: 0, count: indices.count * outDim)
        for token in 0 ..< indices.count {
            let (wBase, xBase, yBase) = (Int(indices[token]) * expertStride, token * inDim, token * outDim)
            for row in 0 ..< outDim {
                var sum: Float = 0
                for col in 0 ..< inDim { sum += input[xBase + col] * weights[wBase + row * inDim + col] }
                out[yBase + row] = sum
            }
        }
        return out
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        zip(lhs, rhs).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
    }

    static func relativeL2(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let delta = lhs.asType(.float32) - rhs.asType(.float32)
        let rel = sqrt(sum(delta * delta)) / (sqrt(sum(rhs.asType(.float32) * rhs.asType(.float32))) + Float(1e-6))
        eval(rel)
        return rel.item(Float.self)
    }

    static func greedyTokens(_ logits: MLXArray) -> [Int32] {
        let ids = argMax(logits, axis: -1).asType(.int32).reshaped(-1)
        eval(ids)
        return ids.asArray(Int32.self)
    }
}

@Suite("W55HYV4FlashINT4Tests", .serialized)
struct W55HYV4FlashINT4Tests {
    @Test("Live Hy4.1-flash-INT4 stacked expert geometry ([512,3072,192]/[512,1536,192] + 12 BF16 scales) and DFly 2.1 draft contract validate cleanly")
    func liveHy41FlashINT4GeometryAndDraftContract() throws {
        let cfg = W55HYV4FlashINT4TestSupport.makeLiveConfig(hasOwnLMHead: true)
        let gateUp = try HYV4FlashINT4LayoutCore.stackedExpertGeometry(config: cfg, role: .gateUp, groupSize: 128)
        let down = try HYV4FlashINT4LayoutCore.stackedExpertGeometry(config: cfg, role: .down, groupSize: 128)
        #expect(gateUp.packedShape == [512, 3072, 192] && gateUp.scaleShape == [512, 3072, 12] && gateUp.supportsNativeMLXAffine)
        #expect(gateUp.splitPackedShape == [512, 1536, 192] && gateUp.splitScaleShape == [512, 1536, 12])
        #expect(down.packedShape == [512, 1536, 192] && down.scaleShape == [512, 1536, 12] && down.supportsNativeMLXAffine)

        let pHdr = HYV4FlashTensorHeaderSpec(name: "gate_up_proj_packed", dtype: "I32", shape: [512, 3072, 192], byteSize: 512 * 3072 * 192 * 4)
        let sHdr = HYV4FlashTensorHeaderSpec(name: "gate_up_proj_scale", dtype: "BF16", shape: [512, 3072, 12], byteSize: 512 * 3072 * 12 * 2)
        try HYV4FlashINT4LayoutCore.validateStackedExpertContract(packed: HYV4FlashTensorDescriptor(header: pHdr), scale: HYV4FlashTensorDescriptor(header: sHdr), expected: gateUp)
        try HYV4FlashINT4LayoutCore.validateStackedExpertContract(
            packed: HYV4FlashTensorDescriptor(name: "down_proj_packed", shape: [512, 1536, 192], dtype: "I32"),
            scale: HYV4FlashTensorDescriptor(name: "down_proj_scale", shape: [512, 1536, 12], dtype: "BF16"),
            zeroPoint: HYV4FlashTensorDescriptor(name: "down_proj_zero_point", shape: [512, 1536, 12], dtype: "I32"),
            expected: down, spec: HYV4FlashINT4PackingSpec(groupSize: 128, symmetric: false, zeroPointSigned: true)
        )

        let expectedDFly: [(HYV4FlashDFlyLogitCorrectionRole, [Int], [Int], [Int])] = [
            (.gateProj, [3072, 768], [3072, 48], [3072, 6144]),
            (.upProj, [3072, 768], [3072, 48], [3072, 6144]),
            (.downProj, [128, 384], [128, 24], [128, 3072]),
            (.outProj, [120832, 16], [120832, 1], [120832, 128]),
        ]
        for (role, pShape, sShape, wShape) in expectedDFly {
            let geom = try HYV4FlashINT4LayoutCore.dflyLogitCorrectionGeometry(config: cfg, role: role, groupSize: 128)
            #expect(geom.packedShape == pShape && geom.scaleShape == sShape && geom.expectedWeightShapeValues == wShape && geom.supportsNativeMLXAffine)
            try HYV4FlashINT4LayoutCore.validateDFlyLogitCorrectionContract(HYV4FlashDFlyINT4Descriptors(
                packed: HYV4FlashTensorDescriptor(name: "\(role.rawValue).weight_packed", shape: pShape, dtype: "I32"),
                scale: HYV4FlashTensorDescriptor(name: "\(role.rawValue).weight_scale", shape: sShape, dtype: "BF16"),
                shapeTensor: HYV4FlashTensorDescriptor(name: "\(role.rawValue).weight_shape", shape: [2], dtype: "I64"),
                shapeValues: wShape
            ), expected: geom)
        }
        let headGeom = try HYV4FlashINT4LayoutCore.dflyPrivateHeadGeometry(config: cfg)
        #expect(headGeom.weightShape == [120832, 3072] && headGeom.fp8ScaleShape == [944, 24])
        try HYV4FlashINT4LayoutCore.validateDFlyPrivateHeadContract(
            weight: HYV4FlashTensorDescriptor(name: "dfly.lm_head.weight", shape: [120832, 3072], dtype: "F8_E4M3"),
            scale: HYV4FlashTensorDescriptor(name: "dfly.lm_head.weight_scale", shape: [944, 24], dtype: "BF16"),
            expected: headGeom
        )
    }

    @Test(
        "Stacked INT4 expert QuantizedSwitchLinear matches CPU reference dequant and matmul across symmetric, asymmetric, signed-zp, and signed-nibble layouts (#228)",
        arguments: W55HYV4FlashINT4TestSupport.parityCases
    )
    func stackedExpertCPUReferenceAndMatmulParity(_ modeCase: W55INT4SpecCase) throws {
        let hyV4 = try W55HYV4FlashINT4TestSupport.makeTinyHYV4Flash()
        let geometry = try HYV4FlashINT4LayoutCore.stackedExpertGeometry(config: hyV4.config, role: .gateUp, groupSize: modeCase.spec.groupSize)
        let built = try W55HYV4FlashINT4TestSupport.makeStackedTensors(
            geometry: geometry, spec: modeCase.spec, useZeroPoints: modeCase.useZeroPoints, scaleDType: .float32, seed: 1821
        )
        let cpuWeights = try HYV4FlashINT4LayoutCore.dequantizeStackedReference(
            packedWords: built.words, scales: built.scales, zeroPoints: built.zeroPoints, geometry: geometry, spec: modeCase.spec
        )
        let deqStack = try HYV4FlashINT4Loader.dequantizeStackedExperts(built.tensors, geometry: geometry, spec: modeCase.spec, dtype: .float32)
        eval(deqStack)
        #expect(W55HYV4FlashINT4TestSupport.maxAbsDiff(deqStack.reshaped(-1).asArray(Float.self), cpuWeights) < 1e-5)

        let quant = try HYV4FlashINT4Loader.buildStackedExpertModules(built.tensors, geometry: geometry, spec: modeCase.spec, mode: .quantizedPreferred, denseDType: .float32)
        let dense = try HYV4FlashINT4Loader.buildStackedExpertModules(built.tensors, geometry: geometry, spec: modeCase.spec, mode: .denseDecompressed, denseDType: .float32)
        #expect(quant.denseBytes == 0 && dense.denseBytes > 0)
        try #require(quant.modules.count == 2 && dense.modules.count == 2)
        let (gateQ, upQ) = (try #require(quant.modules[0].module as? QuantizedSwitchLinear), try #require(quant.modules[1].module as? QuantizedSwitchLinear))
        let x = MLXRandom.normal([3, 1, 1, geometry.inDim], key: MLXRandom.key(18211)).asType(.float32)
        let indices = MLXArray([Int32(0), Int32(3), Int32(1)], [3, 1])
        eval(x, indices)

        let fullCPU = MLXArray(cpuWeights, [geometry.numExperts, geometry.outDim, geometry.inDim])
        let mid = geometry.splitOutDim
        let slices: [(QuantizedSwitchLinear, SwitchLinear, MLXArray)] = [
            (gateQ, dense.modules[0].module, fullCPU[0..., ..<mid, 0...]),
            (upQ, dense.modules[1].module, fullCPU[0..., mid..., 0...]),
        ]
        for (qMod, dMod, cpuW) in slices {
            let qOut = qMod(x, indices).reshaped(3, mid)
            let dOut = dMod(x, indices).reshaped(3, mid)
            eval(qOut, dOut)
            #expect(W55HYV4FlashINT4TestSupport.maxAbsDiff(qOut, dOut) < 1e-4)
            let ref = W55HYV4FlashINT4TestSupport.cpuExpertMatmul(
                input: x.reshaped(-1).asArray(Float.self), weights: cpuW.reshaped(-1).asArray(Float.self),
                indices: [0, 3, 1], outDim: mid, inDim: geometry.inDim
            )
            #expect(W55HYV4FlashINT4TestSupport.maxAbsDiff(qOut.reshaped(-1).asArray(Float.self), ref) < 1e-4)
        }
    }

    @Test("TinyModel.make(.hyV4Flash) binds all MoE layers as zero-dense QuantizedSwitchLinear and matches dense #1852 forward and cached decode (#228)")
    func tinyModelStackedExpertBindingAndDecodeParity() throws {
        let quantModel = try W55HYV4FlashINT4TestSupport.makeTinyHYV4Flash()
        let refModel = try W55HYV4FlashINT4TestSupport.makeTinyHYV4Flash()

        let spec = HYV4FlashINT4PackingSpec(groupSize: 32, symmetric: true)
        let raw = try W55HYV4FlashINT4TestSupport.buildMoERawWeights(config: quantModel.config, spec: spec)
        let qReport = try HYV4FlashINT4Loader.applyINT4Weights(raw, to: quantModel, spec: spec, mode: .quantizedPreferred, denseDType: .float32)
        let dReport = try HYV4FlashINT4Loader.applyINT4Weights(raw, to: refModel, spec: spec, mode: .denseDecompressed, denseDType: .float32)

        #expect(qReport.quantizedSwitchModulesBound == 9 && qReport.denseSwitchModulesBound == 0 && qReport.peakDenseMaterializationBytes == 0)
        #expect(dReport.quantizedSwitchModulesBound == 0 && dReport.denseSwitchModulesBound == 9)
        #expect(quantModel.model.layers[0].mlp is HYV4FlashDenseMLP)
        for layerIdx in 1 ..< quantModel.config.numHiddenLayers {
            let moe = try #require(quantModel.model.layers[layerIdx].mlp as? HYV4FlashLatentMoE)
            for mod in [moe.expertsGateProj, moe.expertsUpProj, moe.expertsDownProj] {
                let qsw = try #require(mod as? QuantizedSwitchLinear)
                #expect(qsw.bits == 4 && qsw.groupSize == 32 && qsw.mode == .affine)
            }
        }

        let tokens = MLXArray([Int32(3), 17, 42, 9, 61, 25], [1, 6])
        let (qFull, dFull) = (quantModel(tokens, cache: nil), refModel(tokens, cache: nil))
        eval(qFull, dFull)
        #expect(all(isFinite(qFull)).item(Bool.self))
        #expect(W55HYV4FlashINT4TestSupport.greedyTokens(qFull) == W55HYV4FlashINT4TestSupport.greedyTokens(dFull))
        #expect(W55HYV4FlashINT4TestSupport.relativeL2(qFull, dFull) <= 2e-2 && W55HYV4FlashINT4TestSupport.maxAbsDiff(qFull, dFull) <= 5e-2)

        let (qCache, dCache) = (quantModel.newCache(parameters: nil), refModel.newCache(parameters: nil))
        for idx in 0 ..< 6 {
            let (qStep, dStep) = (quantModel(tokens[0..., idx ..< (idx + 1)], cache: qCache), refModel(tokens[0..., idx ..< (idx + 1)], cache: dCache))
            eval(qStep, dStep)
            #expect(W55HYV4FlashINT4TestSupport.greedyTokens(qStep) == W55HYV4FlashINT4TestSupport.greedyTokens(dStep))
            #expect(W55HYV4FlashINT4TestSupport.maxAbsDiff(qStep, dStep) <= 5e-2)
        }
    }
}

extension W55HYV4FlashINT4Tests {
    @Test("DFly 2.1 INT4 logit-correction loader binds QuantizedLinear and matches CPU and dense #1852 draft logits across all 7 slots (#228)")
    func dfly21DraftLogitCorrectionParity() throws {
        let quantModel = try W55HYV4FlashINT4TestSupport.makeTinyHYV4Flash()
        let refModel = try W55HYV4FlashINT4TestSupport.makeTinyHYV4Flash()

        let spec = HYV4FlashINT4PackingSpec(groupSize: 64, symmetric: false, zeroPointSigned: true)
        let raw = try W55HYV4FlashINT4TestSupport.buildDFlyRawWeights(
            config: quantModel.config, spec: spec, useZeroPoints: true, scaleDType: .float32, scaleStep: 0.001953125, verifyCPU: true
        )
        let qReport = try HYV4FlashINT4Loader.applyINT4Weights(raw, to: quantModel, spec: spec, mode: .quantizedPreferred, denseDType: .float32)
        let dReport = try HYV4FlashINT4Loader.applyINT4Weights(raw, to: refModel, spec: spec, mode: .denseDecompressed, denseDType: .float32)
        #expect(qReport.quantizedDFlyModulesBound == 3 && qReport.denseDFlyModulesBound == 1)
        #expect(dReport.quantizedDFlyModulesBound == 0 && dReport.denseDFlyModulesBound == 4)

        let (qDFly, dDFly) = (try #require(quantModel.dfly), try #require(refModel.dfly))
        let qLC = try #require(qDFly.logitCorrection)
        let dLC = try #require(dDFly.logitCorrection)
        #expect(qLC.gateProj is QuantizedLinear && qLC.upProj is QuantizedLinear && qLC.downProj is QuantizedLinear)
        #expect(!(qLC.outProj is QuantizedLinear))
        let probeIn = MLXRandom.normal([1, 4, quantModel.config.hiddenSize * 2], key: MLXRandom.key(18219)).asType(.float32)
        #expect(W55HYV4FlashINT4TestSupport.maxAbsDiff(qLC.gateProj(probeIn), dLC.gateProj(probeIn)) < 1e-4)
        #expect(W55HYV4FlashINT4TestSupport.maxAbsDiff(qLC.upProj(probeIn), dLC.upProj(probeIn)) < 1e-4)

        let hidden = MLXRandom.normal([1, 4, quantModel.config.hiddenSize], key: MLXRandom.key(18212)).asType(.float32)
        let embeds = MLXRandom.normal([1, 4, quantModel.config.hiddenSize], key: MLXRandom.key(18213)).asType(.float32)
        let baseLogits = quantModel.projectLogits(hidden)
        let qHidden = qDFly.draftHidden(hiddenStates: hidden, tokenEmbeddings: embeds, targetCaches: [], draftCaches: qDFly.makeDraftCaches())
        let dHidden = dDFly.draftHidden(hiddenStates: hidden, tokenEmbeddings: embeds, targetCaches: [], draftCaches: dDFly.makeDraftCaches())

        for slot in 0 ..< 7 {
            let qPred = qDFly.predict(baseLogits: baseLogits, hidden: qHidden, previous: embeds, slot: slot)
            let dPred = dDFly.predict(baseLogits: baseLogits, hidden: dHidden, previous: embeds, slot: slot)
            eval(qPred.logits, qPred.confidence, dPred.logits, dPred.confidence)
            #expect(all(isFinite(qPred.logits)).item(Bool.self))
            #expect(W55HYV4FlashINT4TestSupport.greedyTokens(qPred.logits) == W55HYV4FlashINT4TestSupport.greedyTokens(dPred.logits))
            #expect(W55HYV4FlashINT4TestSupport.maxAbsDiff(qPred.logits, dPred.logits) < 1e-3)
            #expect(W55HYV4FlashINT4TestSupport.maxAbsDiff(qPred.confidence, dPred.confidence) < 1e-4)
        }
    }

    @Test("DFly 2.1 private FP8 block-128 head and rank-32 INT4 projections bind cleanly with zero dense INT4 materialization")
    func dfly21PrivateFP8HeadAndAllQuantizedCorrectionParity() throws {
        var cfg = try W55HYV4FlashINT4TestSupport.makeTinyHYV4Flash().config
        cfg.dflyConfig?.hasOwnLMHead = true
        cfg.dflyConfig?.logitCorrectionRank = 32
        let quantModel = withRandomState(MLXRandom.RandomState(seed: 18215)) { HYV4FlashModel(cfg) }
        let refModel = withRandomState(MLXRandom.RandomState(seed: 18215)) { HYV4FlashModel(cfg) }
        quantModel.train(false)
        refModel.train(false)
        eval(quantModel, refModel)

        let spec = HYV4FlashINT4PackingSpec(groupSize: 32, symmetric: true)
        var raw = try W55HYV4FlashINT4TestSupport.buildDFlyRawWeights(
            config: cfg, spec: spec, useZeroPoints: false, scaleDType: .bfloat16, verifyCPU: false
        )
        let headGeom = try HYV4FlashINT4LayoutCore.dflyPrivateHeadGeometry(config: cfg)
        let fp8Head = MLX.toFP8(MLXRandom.normal(headGeom.weightShape, key: MLXRandom.key(18216)).asType(.float32) * Float(0.25))
        let fp8Scale = MLXArray.full(headGeom.fp8ScaleShape, values: MLXArray(Float(0.5)), dtype: .bfloat16)
        raw["model.dfly_layers.lm_head.weight"] = fp8Head
        raw["model.dfly_layers.lm_head.weight_scale"] = fp8Scale

        let qReport = try HYV4FlashINT4Loader.applyINT4Weights(raw, to: quantModel, spec: spec, mode: .quantizedPreferred, denseDType: .bfloat16)
        let dReport = try HYV4FlashINT4Loader.applyINT4Weights(raw, to: refModel, spec: spec, mode: .denseDecompressed, denseDType: .bfloat16)
        #expect(qReport.quantizedDFlyModulesBound == 4 && qReport.denseDFlyModulesBound == 1 && dReport.denseDFlyModulesBound == 5)

        let (qDFly, dDFly) = (try #require(quantModel.dfly), try #require(refModel.dfly))
        let expectedHead = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
            fp8Head, scaleInv: fp8Scale, blockSize: HFWeightBlockSize(rows: 128, cols: 128), fmt: "e4m3", dtype: .bfloat16
        )
        let qHead = try #require(qDFly.lmHead)
        #expect(W55HYV4FlashINT4TestSupport.maxAbsDiff(qHead.weight, expectedHead) < 1e-6)

        let hidden = MLXRandom.normal([1, 3, cfg.hiddenSize], key: MLXRandom.key(18217)).asType(.bfloat16)
        let previous = MLXRandom.normal([1, 3, cfg.hiddenSize], key: MLXRandom.key(18218)).asType(.bfloat16)
        let qPred = qDFly.predict(baseLogits: qDFly.projectBaseLogits(hidden) { quantModel.projectLogits($0) }, hidden: hidden, previous: previous, slot: 2)
        let dPred = dDFly.predict(baseLogits: dDFly.projectBaseLogits(hidden) { refModel.projectLogits($0) }, hidden: hidden, previous: previous, slot: 2)
        eval(qPred.logits, dPred.logits)
        #expect(W55HYV4FlashINT4TestSupport.greedyTokens(qPred.logits) == W55HYV4FlashINT4TestSupport.greedyTokens(dPred.logits))
        #expect(W55HYV4FlashINT4TestSupport.relativeL2(qPred.logits, dPred.logits) < 1e-2)
        #expect(W55HYV4FlashINT4TestSupport.maxAbsDiff(qPred.logits, dPred.logits) < 5e-2)
    }
}

extension W55HYV4FlashINT4Tests {
    @Test("Value core rejects truncated axes, wrong ranks, FP64/C64/non-float scales, overflow dims, and bad DFly weight_shape")
    func valueCoreRejectsMalformedShapesAndDTypes() throws {
        let live = W55HYV4FlashINT4TestSupport.makeLiveConfig(hasOwnLMHead: true)
        let gateUp = try HYV4FlashINT4LayoutCore.stackedExpertGeometry(config: live, role: .gateUp, groupSize: 128)
        let validPacked = HYV4FlashTensorDescriptor(name: "p", shape: [512, 3072, 192], dtype: "I32")
        let validScale = HYV4FlashTensorDescriptor(name: "s", shape: [512, 3072, 12], dtype: "BF16")

        for packed in [
            HYV4FlashTensorDescriptor(name: "rank2", shape: [3072, 192], dtype: "I32"),
            HYV4FlashTensorDescriptor(name: "truncE", shape: [511, 3072, 192], dtype: "I32"),
            HYV4FlashTensorDescriptor(name: "truncO", shape: [512, 3070, 192], dtype: "I32"),
            HYV4FlashTensorDescriptor(name: "truncK", shape: [512, 3072, 191], dtype: "I32"),
            HYV4FlashTensorDescriptor(name: "badDType", shape: [512, 3072, 192], dtype: "F32"),
        ] {
            #expect(throws: BasaltError.self) {
                try HYV4FlashINT4LayoutCore.validateStackedExpertContract(packed: packed, scale: validScale, expected: gateUp)
            }
        }
        for scale in [
            HYV4FlashTensorDescriptor(name: "truncG", shape: [512, 3072, 11], dtype: "BF16"),
            HYV4FlashTensorDescriptor(name: "rank2", shape: [3072, 12], dtype: "BF16"),
            HYV4FlashTensorDescriptor(name: "fp64", shape: [512, 3072, 12], dtype: "F64"),
            HYV4FlashTensorDescriptor(name: "c64", shape: [512, 3072, 12], dtype: "C64"),
            HYV4FlashTensorDescriptor(name: "intScale", shape: [512, 3072, 12], dtype: "I32"),
        ] {
            #expect(throws: BasaltError.self) {
                try HYV4FlashINT4LayoutCore.validateStackedExpertContract(packed: validPacked, scale: scale, expected: gateUp)
            }
        }
        let asymSpec = HYV4FlashINT4PackingSpec(groupSize: 128, symmetric: false)
        #expect(throws: BasaltError.self) {
            try HYV4FlashINT4LayoutCore.validateStackedExpertContract(packed: validPacked, scale: validScale, zeroPoint: nil, expected: gateUp, spec: asymSpec)
        }
        #expect(throws: BasaltError.self) {
            try HYV4FlashINT4LayoutCore.validateStackedExpertContract(
                packed: validPacked, scale: validScale, zeroPoint: HYV4FlashTensorDescriptor(name: "zp", shape: [512, 3072, 7], dtype: "I32"), expected: gateUp, spec: asymSpec
            )
        }
        var overflowCfg = live
        overflowCfg.moeIntermediateSize = Int.max / 2 + 1
        #expect(throws: BasaltError.self) { _ = try HYV4FlashINT4LayoutCore.stackedExpertGeometry(config: overflowCfg, role: .gateUp, groupSize: 128) }
        #expect(throws: BasaltError.self) { _ = try HYV4FlashINT4LayoutCore.stackedExpertGeometry(config: live, role: .gateUp, groupSize: 100) }
        let lcGeom = try HYV4FlashINT4LayoutCore.dflyLogitCorrectionGeometry(config: live, role: .outProj, groupSize: 128)
        #expect(throws: BasaltError.self) {
            try HYV4FlashINT4LayoutCore.validateDFlyLogitCorrectionContract(HYV4FlashDFlyINT4Descriptors(
                packed: HYV4FlashTensorDescriptor(name: "out_proj.weight_packed", shape: [120832, 16], dtype: "I32"),
                scale: HYV4FlashTensorDescriptor(name: "out_proj.weight_scale", shape: [120832, 1], dtype: "BF16"),
                shapeTensor: HYV4FlashTensorDescriptor(name: "out_proj.weight_shape", shape: [2], dtype: "I64"),
                shapeValues: [120832, 64]
            ), expected: lcGeom)
        }
        let headGeom = try HYV4FlashINT4LayoutCore.dflyPrivateHeadGeometry(config: live)
        #expect(throws: BasaltError.self) {
            try HYV4FlashINT4LayoutCore.validateDFlyPrivateHeadContract(
                weight: HYV4FlashTensorDescriptor(name: "dfly.lm_head.weight", shape: [120832, 3072], dtype: "F8_E4M3"),
                scale: HYV4FlashTensorDescriptor(name: "dfly.lm_head.weight_scale", shape: [944, 23], dtype: "BF16"),
                expected: headGeom
            )
        }
    }

    @Test("Runtime loader fails closed on non-finite scales, orphans, dense-layer targets, FP64/C64 scales, and preserves model state atomically (DJ-24)")
    func runtimeLoaderRejectsMalformedInputsAtomically() throws {
        let model = try W55HYV4FlashINT4TestSupport.makeTinyHYV4Flash()
        let tokens = MLXArray([Int32(2), 14, 33, 7], [1, 4])
        let baselineLogits = model(tokens, cache: nil)
        eval(baselineLogits)

        let spec = HYV4FlashINT4PackingSpec(groupSize: 32, symmetric: true)
        let gateUpGeom = try HYV4FlashINT4LayoutCore.stackedExpertGeometry(config: model.config, role: .gateUp, groupSize: 32)
        let valid = try W55HYV4FlashINT4TestSupport.makeStackedTensors(geometry: gateUpGeom, spec: spec, useZeroPoints: false, scaleDType: .bfloat16, seed: 42)
        var nanVals = valid.scales
        nanVals[0] = Float.nan
        let (p, s) = (valid.tensors.packed, valid.tensors.scales)

        let invalidPayloads: [[String: MLXArray]] = [
            ["model.layers.1.mlp.experts.gate_up_proj_packed": p, "model.layers.1.mlp.experts.gate_up_proj_scale": MLXArray(nanVals, gateUpGeom.scaleShape).asType(.float32)],
            ["model.layers.1.mlp.experts.gate_up_proj_packed": p],
            ["model.layers.0.mlp.experts.gate_up_proj_packed": p, "model.layers.0.mlp.experts.gate_up_proj_scale": s],
            ["model.layers.99.mlp.experts.gate_up_proj_packed": p, "model.layers.99.mlp.experts.gate_up_proj_scale": s],
            ["model.layers.1.mlp.experts.gate_up_proj_packed": p, "model.layers.1.mlp.experts.gate_up_proj_scale": s,
             "model.layers.2.mlp.experts.gate_up_proj_packed": p, "model.layers.2.mlp.experts.gate_up_proj_scale": MLXArray.ones([4, 128, 1], dtype: .bfloat16)],
            ["model.layers.1.mlp.experts.gate_up_proj_packed": p, "model.layers.1.mlp.experts.gate_up_proj_scale": s.asType(.float64, stream: .cpu)],
            ["model.layers.1.mlp.experts.gate_up_proj_packed": p, "model.layers.1.mlp.experts.gate_up_proj_scale": s.asType(.complex64, stream: .cpu)],
            ["model.dfly_layers.lm_head.weight": MLXArray.zeros([256, 128], dtype: .bfloat16)],
            ["model.dfly_layers.logit_correction.gate_proj.weight_packed": MLXArray.zeros([64, 32], dtype: .int32),
             "model.dfly_layers.logit_correction.gate_proj.weight_scale": MLXArray.ones([64, 4], dtype: .bfloat16),
             "model.dfly_layers.logit_correction.gate_proj.weight_shape": MLXArray([Int64(64), Int64(128)], [2])],
        ]
        for payload in invalidPayloads {
            #expect(throws: BasaltError.self) { _ = try HYV4FlashINT4Loader.applyINT4Weights(payload, to: model, spec: spec) }
        }
        let moe1 = try #require(model.model.layers[1].mlp as? HYV4FlashLatentMoE)
        #expect(!(moe1.expertsGateProj is QuantizedSwitchLinear))
        let afterLogits = model(tokens, cache: nil)
        eval(afterLogits)
        #expect(W55HYV4FlashINT4TestSupport.maxAbsDiff(afterLogits, baselineLogits) == 0)
    }
}
