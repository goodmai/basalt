import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum PHOTONEngramTestSupport {
    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func parameterBits(_ model: Module) -> [String: [UInt32]] {
        let flat = model.parameters().flattened()
        eval(flat.map(\.1))
        var bits: [String: [UInt32]] = [:]
        for (key, value) in flat {
            bits[key] = value.dtype == .uint32
                ? value.asArray(UInt32.self)
                : value.asType(.float32).asArray(Float.self).map(\.bitPattern)
        }
        return bits
    }

    static func makeTinyBridgeAdapter(
        frozenAtOneX: Bool = true,
        attachToEncoder: Bool = true,
        attachToLocalDecoder: Bool = true,
        encoderDim: Int = 8,
        hiddenDim: Int = 16,
        seed: UInt64 = 2026
    ) -> PHOTONQwen4BridgeAdapter {
        var engramSpec = PHOTONEngramSpec(
            ngramOrders: [2, 3],
            hashHeadCount: 2,
            tableSlots: 32,
            subDim: 4,
            frozenAtOneX: frozenAtOneX
        )
        engramSpec.attachToEncoder = attachToEncoder
        engramSpec.attachToLocalDecoder = attachToLocalDecoder
        var bridgeSpec = PHOTONQwen4MoEBridgeSpec(
            sourceNumLayers: 4,
            gdnToQsaRatio: 3,
            hcStreamCount: 4,
            sourceHiddenDim: 8
        )
        bridgeSpec.numRoutedExperts = 4
        bridgeSpec.numExpertsPerToken = 2
        let moeSpec = PHOTONSparseMoELevelSpec(
            numExperts: 4,
            numExpertsPerToken: 2,
            moeIntermediateDim: 16,
            sharedExpertIntermediateDim: 8
        )
        return withRandomState(MLXRandom.RandomState(seed: seed)) {
            let mod = PHOTONQwen4BridgeAdapter(
                engramSpec: engramSpec,
                bridgeSpec: bridgeSpec,
                photonEncoderDim: encoderDim,
                photonHiddenDim: hiddenDim,
                trunkMoESpec: moeSpec
            )
            eval(mod)
            return mod
        }
    }

    static func maxEngramEmbeddingGradient(frozenAtOneX: Bool, tokens: MLXArray) throws -> Float? {
        let spec = PHOTONEngramSpec(
            ngramOrders: [2, 3],
            hashHeadCount: 2,
            tableSlots: 32,
            subDim: 4,
            frozenAtOneX: frozenAtOneX
        )
        let table = PHOTONTokenEngramTable(spec)
        table.unfreeze()
        eval(table)
        let beforeBits = parameterBits(table)
        let (_, grads) = valueAndGrad(model: table) { (mod: PHOTONTokenEngramTable, arr: [MLXArray]) -> [MLXArray] in
            [mean(square(mod(arr[0])))]
        }(table, [tokens])
        let opt = AdamW(learningRate: 1e-2, weightDecay: 0.0)
        opt.update(model: table, gradients: grads)
        eval(table, opt)
        if frozenAtOneX {
            #expect(parameterBits(table) == beforeBits)
        }
        guard let embGrad = grads.flattened().first(where: { $0.0 == "embedding" })?.1 else {
            return nil
        }
        eval(embGrad)
        return abs(embGrad).max().item(Float.self)
    }
}

@Suite("PHOTON Qwen4-35B-A3B 1x Engram PLE bridge (#1352)", .serialized)
struct PHOTONQwen4EngramTests {
    @Test("Decodes and round-trips PHOTONConfiguration with engram_spec and engram alias")
    func configurationDecodesEngramSpec() throws {
        #expect(PHOTONConfiguration().engramSpec == nil)
        let json = """
        {
            "model_type": "photon", "vocab_size": 128, "levels": 2,
            "chunk_factors": [4, 4], "conditioning_lengths": [2, 2],
            "hidden_dim": 64, "intermediate_dim": 128, "num_layers": 2,
            "num_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "engram_spec": {
                "ngram_orders": [2, 3], "hash_head_count": 4, "table_slots": 128,
                "sub_dim": 8, "frozen_at_one_x": true,
                "attach_to_encoder": true, "attach_to_local_decoder": true
            }
        }
        """
        let decoded = try JSONDecoder.json5().decode(PHOTONConfiguration.self, from: Data(json.utf8)).validated()
        let spec = try #require(decoded.engramSpec)
        #expect(spec.ngramOrders == [2, 3])
        #expect(spec.tableCount == 8)
        #expect(spec.totalEmbeddingDim == 64)
        #expect(spec.maxOrder == 3)
        let encoded = try JSONEncoder().encode(decoded)
        #expect(try JSONDecoder().decode(PHOTONConfiguration.self, from: encoded).validated().engramSpec == spec)

        let aliasJSON = """
        {"model_type": "photon", "engram": {"ngram_orders": [2], "hash_head_count": 2, "table_slots": 32, "sub_dim": 4, "frozen_at_1x": false, "attach_to_encoder": false}}
        """
        let alias = try #require(try JSONDecoder.json5().decode(PHOTONConfiguration.self, from: Data(aliasJSON.utf8)).validated().engramSpec)
        #expect(alias.frozenAtOneX == false)
        #expect(alias.attachToEncoder == false)
        #expect(alias.attachToLocalDecoder == true)
    }

    @Test("Validates engram_spec bounds and Qwen4 MoE 3:1 GDN/QSA + 4-stream HC bridge spec")
    func configurationAndBridgeValidation() throws {
        var cfg = PHOTONConfiguration()
        cfg.engramSpec = PHOTONEngramSpec(ngramOrders: [2, 3], hashHeadCount: 4, tableSlots: 64, subDim: 8)
        for badOrders in [[], [0], [2, 2], [17]] {
            var bad = cfg
            bad.engramSpec?.ngramOrders = badOrders
            #expect(throws: BasaltError.self) { _ = try bad.validated() }
        }
        for mutate: (inout PHOTONEngramSpec) -> Void in [
            { $0.hashHeadCount = 0 },
            { $0.tableSlots = 0 },
            { $0.subDim = 0 },
        ] {
            var bad = cfg
            var s = try #require(bad.engramSpec)
            mutate(&s)
            bad.engramSpec = s
            #expect(throws: BasaltError.self) { _ = try bad.validated() }
        }
        let bridge = PHOTONQwen4MoEBridgeSpec()
        try bridge.validate()
        let layerTypes = bridge.sourceLayerTypes()
        #expect(layerTypes.filter { $0 == "linear_attention" }.count == 30)
        #expect(layerTypes.filter { $0 == "indexed_attention" }.count == 10)
        #expect(bridge.hcStreamCount == 4)
        #expect(bridge.photonCompressionFactor == 16)
        let roundTripped = try JSONDecoder().decode(PHOTONQwen4MoEBridgeSpec.self, from: try JSONEncoder().encode(bridge))
        #expect(roundTripped == bridge)
        var badBridge = bridge
        badBridge.photonChunkFactors = [2, 4]
        #expect(throws: BasaltError.self) { try badBridge.validate() }
    }

    @Test("Full-sequence 1x Engram PLE lookup matches step-by-step and chunked cached decoding", arguments: [1, 5, 9, 17])
    func oneXEngramFullVsCachedIncrementalParity(promptLength: Int) throws {
        let spec = PHOTONEngramSpec(ngramOrders: [2, 3], hashHeadCount: 4, tableSlots: 64, subDim: 8, frozenAtOneX: true)
        try spec.validate()
        let table = withRandomState(MLXRandom.RandomState(seed: 1352)) {
            let mod = PHOTONTokenEngramTable(spec)
            eval(mod)
            return mod
        }
        let batch = 2
        let ids = (0 ..< (batch * promptLength)).map { Int32(($0 * 7 + 3) % 128) }
        let tokens = MLXArray(ids).reshaped(batch, promptLength)
        let full = table(tokens, cache: nil)
        eval(full)
        #expect(full.shape == [batch, promptLength, spec.totalEmbeddingDim])
        #expect(PHOTONEngramTestSupport.maxAbsDiff(full[0..., 0 ..< 1, 0...], MLXArray.zeros([batch, 1, spec.totalEmbeddingDim])) == 0)

        let stepCache = PHOTONEngramStepCache(maxOrder: spec.maxOrder)
        let stepped = (0 ..< promptLength).map { idx -> MLXArray in
            let out = table(tokens[0..., idx ..< (idx + 1)], cache: stepCache)
            #expect(stepCache.offset == idx + 1)
            #expect((stepCache.trailingTokens?.dim(1) ?? 0) <= spec.maxOrder - 1)
            return out
        }
        let streamed = concatenated(stepped, axis: 1)
        eval(streamed)
        #expect(PHOTONEngramTestSupport.maxAbsDiff(full, streamed) == 0)

        if promptLength > 2 {
            let mixedCache = PHOTONEngramStepCache(maxOrder: spec.maxOrder)
            var parts = [table(tokens[0..., ..<2], cache: mixedCache)]
            for idx in 2 ..< promptLength {
                parts.append(table(tokens[0..., idx ..< (idx + 1)], cache: mixedCache))
            }
            let mixed = concatenated(parts, axis: 1)
            eval(mixed)
            #expect(PHOTONEngramTestSupport.maxAbsDiff(full, mixed) == 0)
        }
    }

    @Test("frozenAtOneX leaves Engram table and routed experts immutable while trainable projections update")
    func frozenAtOneXKeepsEngramImmutableWhileProjectionsTrain() throws {
        let adapter = PHOTONEngramTestSupport.makeTinyBridgeAdapter()
        let trainable = Set(adapter.trainableParameterKeys)
        #expect(!trainable.contains("engram_table.embedding"))
        #expect(!trainable.contains(where: { $0.contains("switch_mlp.") }))
        #expect(trainable.contains("encoder_engram_proj.weight"))
        #expect(trainable.contains("decoder_engram_proj.weight"))
        #expect(trainable.contains("hc_trunk_proj.weight"))
        #expect(trainable.contains("trunk_moe.gate.weight"))
        #expect(trainable.contains("trunk_moe.shared_expert.gate_proj.weight"))

        let beforeBits = PHOTONEngramTestSupport.parameterBits(adapter)
        let tokens = MLXArray([Int32(3), 5, 9, 11, 14, 17, 21, 25]).reshaped(1, 8)
        let trunkIn = withRandomState(MLXRandom.RandomState(seed: 91)) { MLXRandom.normal([1, 1, 4, 8]) * 0.25 }
        let optimizer = AdamW(learningRate: 1e-2)
        var losses: [Float] = []
        for _ in 0 ..< 4 {
            let vg = valueAndGrad(model: adapter) { (mod: PHOTONQwen4BridgeAdapter, arrays: [MLXArray]) -> [MLXArray] in
                let out = mod(tokenIds: arrays[0], qwen4TrunkStates: arrays[1])
                let encLoss = mean(square((out.encoderStates ?? MLXArray.zeros([1])) - Float(0.5)))
                let decLoss = mean(square((out.decoderStates ?? MLXArray.zeros([1])) - Float(-0.25)))
                let trunkLoss = mean(square(out.trunkStates - Float(0.4)))
                return [encLoss + decLoss + trunkLoss]
            }
            let (vals, grads) = vg(adapter, [tokens, trunkIn])
            #expect(Set(grads.flattened().map(\.0)) == trainable)
            optimizer.update(model: adapter, gradients: grads)
            eval(vals[0], adapter, optimizer)
            losses.append(vals[0].item(Float.self))
        }
        let firstLoss = try #require(losses.first)
        let lastLoss = try #require(losses.last)
        #expect(lastLoss < firstLoss)
        let afterBits = PHOTONEngramTestSupport.parameterBits(adapter)
        #expect(afterBits["engram_table.embedding"] == beforeBits["engram_table.embedding"])
        for (key, bitsBefore) in beforeBits where key.contains("switch_mlp.") {
            #expect(afterBits[key] == bitsBefore)
        }
        #expect(afterBits["encoder_engram_proj.weight"] != beforeBits["encoder_engram_proj.weight"])
        #expect(afterBits["decoder_engram_proj.weight"] != beforeBits["decoder_engram_proj.weight"])
        #expect(afterBits["hc_trunk_proj.weight"] != beforeBits["hc_trunk_proj.weight"])
    }

    @Test("stopGradient zeros Engram table gradient when frozenAtOneX is true and allows gradients when false")
    func stopGradientControlsEngramTableGradientFlow() throws {
        let tokens = MLXArray([Int32(3), 5, 9, 11, 14, 17, 21, 25]).reshaped(1, 8)
        if let frozenGradMax = try PHOTONEngramTestSupport.maxEngramEmbeddingGradient(frozenAtOneX: true, tokens: tokens) {
            #expect(frozenGradMax == 0)
        }
        let trainableGradMax = try #require(
            try PHOTONEngramTestSupport.maxEngramEmbeddingGradient(frozenAtOneX: false, tokens: tokens)
        )
        #expect(trainableGradMax > 0)
    }

    @Test("PHOTONQwen4BridgeAdapter produces finite shapes for 1x Engram and 16x qwen4_moe 4-stream HC trunk states")
    func bridgeAdapterForwardShapesAndFiniteness() throws {
        let adapter = PHOTONEngramTestSupport.makeTinyBridgeAdapter(encoderDim: 12, hiddenDim: 24, seed: 777)
        let batch = 2
        let oneXSeqLen = 16
        let tokenIds = MLXArray((0 ..< (batch * oneXSeqLen)).map { Int32(($0 * 5 + 1) % 64) }).reshaped(batch, oneXSeqLen)
        let hcTrunk4D = withRandomState(MLXRandom.RandomState(seed: 888)) { MLXRandom.normal([batch, 1, 4, 8]) * 0.1 }

        let out4D = adapter(tokenIds: tokenIds, qwen4TrunkStates: hcTrunk4D)
        let outFlat = adapter(tokenIds: tokenIds, qwen4TrunkStates: hcTrunk4D.reshaped(batch, 1, 32))
        let encOut = try #require(out4D.encoderStates)
        let decOut = try #require(out4D.decoderStates)
        eval(out4D.oneXEngramFeatures, out4D.trunkStates, outFlat.trunkStates, encOut, decOut)

        #expect(out4D.oneXEngramFeatures.shape == [batch, oneXSeqLen, adapter.engramSpec.totalEmbeddingDim])
        #expect(encOut.shape == [batch, oneXSeqLen, 12])
        #expect(decOut.shape == [batch, oneXSeqLen, 24])
        #expect(out4D.trunkStates.shape == [batch, 1, 24])
        #expect(PHOTONEngramTestSupport.maxAbsDiff(out4D.trunkStates, outFlat.trunkStates) == 0)
        #expect(isFinite(out4D.oneXEngramFeatures).all().item(Bool.self))
        #expect(isFinite(encOut).all().item(Bool.self))
        #expect(isFinite(decOut).all().item(Bool.self))
        #expect(isFinite(out4D.trunkStates).all().item(Bool.self))

        let encRes = try #require(adapter.projectEncoderEngram(out4D.oneXEngramFeatures, encoderHidden: MLXArray.zeros([batch, oneXSeqLen, 12])))
        let decRes = try #require(adapter.projectLocalDecoderEngram(out4D.oneXEngramFeatures, decoderHidden: MLXArray.zeros([batch, oneXSeqLen, 24])))
        #expect(PHOTONEngramTestSupport.maxAbsDiff(encRes, encOut) < 1e-6)
        #expect(PHOTONEngramTestSupport.maxAbsDiff(decRes, decOut) < 1e-6)

        let decoderOnly = PHOTONEngramTestSupport.makeTinyBridgeAdapter(attachToEncoder: false, attachToLocalDecoder: true, encoderDim: 12, hiddenDim: 24)
        let decOnlyOut = decoderOnly(tokenIds: tokenIds, qwen4TrunkStates: hcTrunk4D)
        #expect(decOnlyOut.encoderStates == nil)
        #expect(decOnlyOut.decoderStates?.shape == [batch, oneXSeqLen, 24])
    }
}
