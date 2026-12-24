import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum PHOTONModelEngramRuntimeSupport {
    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyTokens(_ logits: MLXArray) -> [Int32] {
        let ids = argMax(logits, axis: -1).asType(.int32)
        eval(ids)
        return ids.asArray(Int32.self)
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

    static func makeSpec(frozenAtOneX: Bool = true) -> PHOTONEngramSpec {
        PHOTONEngramSpec(
            ngramOrders: [2, 3],
            hashHeadCount: 2,
            tableSlots: 64,
            subDim: 4,
            frozenAtOneX: frozenAtOneX
        )
    }

    static func makeBaseConfig() throws -> PHOTONConfiguration {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        return base.configuration
    }

    static func makeModel(
        withEngram: Bool,
        frozenAtOneX: Bool = true,
        seed: UInt64 = 1352
    ) throws -> PHOTONModel {
        var config = try makeBaseConfig()
        config.engramSpec = withEngram ? makeSpec(frozenAtOneX: frozenAtOneX) : nil
        return withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = PHOTONModel(config)
            eval(model)
            return model
        }
    }

    static func makeTokens(batch: Int = 1, length: Int) -> MLXArray {
        let ids = (0 ..< (batch * length)).map { Int32(($0 * 7 + 3) % 128) }
        return MLXArray(ids).reshaped(batch, length)
    }

    static func maxEngramEmbeddingGradient(frozenAtOneX: Bool) throws -> Float? {
        let model = try makeModel(withEngram: true, frozenAtOneX: frozenAtOneX, seed: 2026)
        model.unfreeze(recursive: true)
        eval(model)
        let beforeBits = parameterBits(model)
        let tokens = makeTokens(length: 5)
        let (_, grads) = valueAndGrad(model: model) { (mod: PHOTONModel, arr: [MLXArray]) -> [MLXArray] in
            [mean(square(mod(arr[0], cache: nil)))]
        }(model, [tokens])
        let opt = AdamW(learningRate: 1e-2, weightDecay: 0.0)
        opt.update(model: model, gradients: grads)
        eval(model, opt)
        if frozenAtOneX {
            let afterBits = parameterBits(model)
            #expect(afterBits["engram_bridge.engram_table.embedding"] == beforeBits["engram_bridge.engram_table.embedding"])
        }
        guard let embGrad = grads.flattened().first(where: { $0.0 == "engram_bridge.engram_table.embedding" })?.1 else {
            return nil
        }
        eval(embGrad)
        return abs(embGrad).max().item(Float.self)
    }

    static func verifyEngramSerializationRoundTrip(source: PHOTONLevelCache, config: PHOTONConfiguration) throws {
        let savedState = source.state
        let savedMeta = source.metaState
        let sourceEC = try #require(source.engramStepCache)
        let sourceTrailing = try #require(sourceEC.trailingTokens)

        let metaFirst = PHOTONLevelCache(configuration: config, levelIndex: 0)
        metaFirst.metaState = savedMeta
        metaFirst.state = savedState
        let metaFirstEC = try #require(metaFirst.engramStepCache)
        #expect(metaFirstEC.offset == sourceEC.offset)
        #expect(metaFirstEC.historyCapacity == sourceEC.historyCapacity)
        let metaFirstTrailing = try #require(metaFirstEC.trailingTokens)
        #expect(maxAbsDiff(sourceTrailing, metaFirstTrailing) == 0)

        let stateFirst = PHOTONLevelCache(configuration: config, levelIndex: 0)
        stateFirst.state = savedState
        stateFirst.metaState = savedMeta
        let stateFirstEC = try #require(stateFirst.engramStepCache)
        #expect(stateFirstEC.offset == sourceEC.offset)
        #expect(stateFirstEC.historyCapacity == sourceEC.historyCapacity)
        #expect(stateFirst.innerState().count == source.innerState().count)
        let stateFirstTrailing = try #require(stateFirstEC.trailingTokens)
        #expect(maxAbsDiff(sourceTrailing, stateFirstTrailing) == 0)

        try verifyEngramSerializationEdgeCases(config: config)
    }

    static func verifyEngramSerializationEdgeCases(config: PHOTONConfiguration) throws {
        let fullSource = PHOTONLevelCache(configuration: config, levelIndex: 0)
        for idx in 0 ..< fullSource.slots.count {
            fullSource[idx] = MLXArray([Float(idx + 1)])
        }
        fullSource.offset = 5
        let fullEC = PHOTONEngramStepCache(maxOrder: 3, historyCapacity: 5)
        fullEC.state = [MLXArray([Int32(10), Int32(20)]).reshaped(1, 2)]
        fullEC.metaState = ["5"]
        fullSource.engramStepCache = fullEC
        let fullState = fullSource.state
        let fullMeta = fullSource.metaState
        let restoredFull = PHOTONLevelCache(configuration: config, levelIndex: 0)
        restoredFull.state = fullState
        restoredFull.metaState = fullMeta
        #expect(restoredFull.innerState().count == fullSource.slots.count)
        let restoredFullEC = try #require(restoredFull.engramStepCache)
        let restoredFullTrailing = try #require(restoredFullEC.trailingTokens)
        #expect(maxAbsDiff(restoredFullTrailing, MLXArray([Int32(10), Int32(20)]).reshaped(1, 2)) == 0)

        let excessState = fullState + [MLXArray([Float(99)])]
        let rejectedExcess = PHOTONLevelCache(configuration: config, levelIndex: 0)
        rejectedExcess.state = excessState
        rejectedExcess.metaState = fullMeta
        #expect(rejectedExcess.offset == 0)
        #expect(!rejectedExcess.encoderReleased)
        #expect(rejectedExcess.innerState().isEmpty)
        #expect(rejectedExcess.engramStepCache == nil)

        for badEngram in [
            "\(Int.max):5:1:5",
            "3:\(Int.max):1:5",
            "3:5:1:\(Int.max)",
            "3:abc:1:5",
            "3::1:5",
            "3:6:1:5",
            "3:5:0:5",
        ] {
            let badMeta = ["5", "0", "0", badEngram]
            let mFirst = PHOTONLevelCache(configuration: config, levelIndex: 0)
            mFirst.metaState = badMeta
            mFirst.state = [MLXArray([Float(1)]), MLXArray([Int32(7), Int32(8)]).reshaped(1, 2)]
            #expect(mFirst.offset == 0)
            #expect(mFirst.engramStepCache == nil)
            #expect(mFirst.innerState().isEmpty)

            let sFirst = PHOTONLevelCache(configuration: config, levelIndex: 0)
            sFirst.state = [MLXArray([Float(1)]), MLXArray([Int32(7), Int32(8)]).reshaped(1, 2)]
            sFirst.metaState = badMeta
            #expect(sFirst.offset == 0)
            #expect(sFirst.engramStepCache == nil)
            #expect(sFirst.innerState().isEmpty)
        }

        try PHOTONModelEngramEdgeCaseSupport.verifyInvalidTrailingAndOverflow(config: config)
        try PHOTONModelEngramEdgeCaseSupport.verifyPopulatedAtomicityOnInvalidRestore(config: config)
        try PHOTONModelEngramEdgeCaseSupport.verifyStalePendingUnigramAndArrayRestore(config: config)
        PHOTONModelEngramEdgeCaseSupport.verifyInvalidSnapshotRestore(from: fullSource, config: config)
    }
}

private enum PHOTONModelEngramEdgeCaseSupport {
    static func verifyInvalidTrailingAndOverflow(config: PHOTONConfiguration) throws {
        let cap = PHOTONEngramStepCache.maxSupportedOffset
        let edgeOne = PHOTONEngramStepCache(maxOrder: 3, historyCapacity: 5)
        edgeOne.metaState = [String(cap)]
        let table = PHOTONTokenEngramTable(PHOTONModelEngramRuntimeSupport.makeSpec())
        let outOne = table(MLXArray([Int32(4)]).reshaped(1, 1), cache: edgeOne)
        eval(outOne)
        #expect(edgeOne.isInvalidated)
        #expect(edgeOne.offset == 0)
        #expect(edgeOne.trailingTokens == nil)
        #expect(!edgeOne.canRewind(to: 1))
        #expect(isFinite(outOne).all().item(Bool.self))

        let edgeTwo = PHOTONEngramStepCache(maxOrder: 3, historyCapacity: 5)
        edgeTwo.metaState = [String(cap - 1)]
        let outTwo = table(MLXArray([Int32(4), Int32(5)]).reshaped(1, 2), cache: edgeTwo)
        eval(outTwo)
        #expect(edgeTwo.isInvalidated)
        #expect(edgeTwo.offset == 0)
        #expect(edgeTwo.trailingTokens == nil)
        #expect(isFinite(outTwo).all().item(Bool.self))

        let badTrails: [MLXArray] = [
            MLXArray([Int32(1)]).reshaped(1, 1),
            MLXArray([Int32(1), Int32(2)]),
            MLXArray([Float(1), Float(2)]).reshaped(1, 2),
        ]
        for trail in badTrails {
            let meta = ["5", "0", "0", "3:5:1:5"]
            let vals = [MLXArray([Float(1)]), trail]
            let mFirst = PHOTONLevelCache(configuration: config, levelIndex: 0)
            mFirst.metaState = meta
            mFirst.state = vals
            #expect(mFirst.offset == 0)
            #expect(mFirst.engramStepCache == nil)

            let sFirst = PHOTONLevelCache(configuration: config, levelIndex: 0)
            sFirst.state = vals
            sFirst.metaState = meta
            #expect(sFirst.offset == 0)
            #expect(sFirst.engramStepCache == nil)

            var slots = Array<MLXArray?>(repeating: nil, count: mFirst.slots.count)
            slots[0] = MLXArray([Float(1)])
            let snap = PHOTONLevelCacheSnapshot(
                encoderLayers: mFirst.encoderLayers, decoderLayers: mFirst.decoderLayers,
                chunkFactor: mFirst.chunkFactor, maxDecoderSpan: mFirst.maxDecoderSpan,
                offset: 5, encoderReleased: false, slots: slots,
                engramMaxOrder: 3, engramHistoryCapacity: 5, engramOffset: 5,
                engramTrailingTokens: trail
            )
            let target = PHOTONLevelCache(configuration: config, levelIndex: 0)
            target.offset = 2
            target.restore(from: snap)
            #expect(target.offset == 2)
            #expect(target.engramStepCache == nil)
        }
    }

    static func verifyPopulatedAtomicityOnInvalidRestore(config: PHOTONConfiguration) throws {
        var cfg = config
        cfg.engramSpec = PHOTONModelEngramRuntimeSupport.makeSpec()
        let model = withRandomState(MLXRandom.RandomState(seed: 1352)) {
            let m = PHOTONModel(cfg)
            eval(m)
            return m
        }
        let tokens = PHOTONModelEngramRuntimeSupport.makeTokens(length: 8)
        let refCache = try model.newCache(parameters: nil)
        _ = model(tokens[0..., ..<6], cache: refCache)
        let targetCache = try model.newCache(parameters: nil)
        _ = model(tokens[0..., ..<6], cache: targetCache)
        let lvl = try #require(targetCache.first as? PHOTONLevelCache)
        let beforeOffset = lvl.offset
        let beforeReleased = lvl.encoderReleased
        let beforeEC = try #require(lvl.engramStepCache)
        let beforeTrail = try #require(beforeEC.trailingTokens)

        let badCases: [([String], [MLXArray])] = [
            (["5", "0", "0", "3:abc:1:5"], [MLXArray([Float(1)])]),
            (["5", "1", "0", "3:5:1:5"], [MLXArray([Float(1)]), MLXArray([Int32(1)]).reshaped(1, 1)]),
            (lvl.metaState, lvl.state + [MLXArray([Float(99)])]),
        ]
        for (badMeta, badState) in badCases {
            lvl.metaState = badMeta
            lvl.state = badState
            #expect(lvl.offset == beforeOffset)
            #expect(lvl.encoderReleased == beforeReleased)
            lvl.state = badState
            lvl.metaState = badMeta
            #expect(lvl.offset == beforeOffset)
            #expect(lvl.encoderReleased == beforeReleased)
        }
        let afterTrail = try #require(lvl.engramStepCache?.trailingTokens)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(afterTrail, beforeTrail) == 0)
        let expectedNext = model(tokens[0..., 6..<8], cache: refCache)
        let actualNext = model(tokens[0..., 6..<8], cache: targetCache)
        eval(expectedNext, actualNext)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(actualNext, expectedNext) == 0)
    }

    static func verifyInvalidSnapshotRestore(from source: PHOTONLevelCache, config: PHOTONConfiguration) {
        let badSnap = PHOTONLevelCacheSnapshot(
            encoderLayers: source.encoderLayers,
            decoderLayers: source.decoderLayers,
            chunkFactor: source.chunkFactor,
            maxDecoderSpan: source.maxDecoderSpan,
            offset: 5,
            encoderReleased: false,
            slots: source.slots,
            engramMaxOrder: Int.max,
            engramHistoryCapacity: 5,
            engramOffset: 5,
            engramTrailingTokens: nil
        )
        let snapTarget = PHOTONLevelCache(configuration: config, levelIndex: 0)
        snapTarget.offset = 2
        snapTarget.restore(from: badSnap)
        #expect(snapTarget.offset == 2)
        #expect(snapTarget.engramStepCache == nil)
    }

    static func verifyStalePendingUnigramAndArrayRestore(config: PHOTONConfiguration) throws {
        var cfg = config
        cfg.engramSpec = PHOTONModelEngramRuntimeSupport.makeSpec()
        let model = withRandomState(MLXRandom.RandomState(seed: 1352)) {
            let m = PHOTONModel(cfg)
            eval(m)
            return m
        }
        let tokensA = PHOTONModelEngramRuntimeSupport.makeTokens(length: 8)
        let tokensB = (tokensA + Int32(3)) % Int32(128)
        let cacheA = try model.newCache(parameters: nil)
        let cacheB = try model.newCache(parameters: nil)
        _ = model(tokensA[0..., ..<6], cache: cacheA)
        _ = model(tokensB[0..., ..<6], cache: cacheB)
        let lvlA = try #require(cacheA.first as? PHOTONLevelCache)
        let lvlB = try #require(cacheB.first as? PHOTONLevelCache)
        let stateB = lvlB.state
        let metaB = lvlB.metaState

        let target = PHOTONLevelCache(configuration: config, levelIndex: 0)
        target.metaState = ["6", "0", "0", "3:abc:1:5"]
        target.state = lvlA.state
        target.metaState = metaB
        target.state = stateB
        let targetTrail = try #require(target.engramStepCache?.trailingTokens)
        let bTrail = try #require(lvlB.engramStepCache?.trailingTokens)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(targetTrail, bTrail) == 0)
        let levelsB = try #require(cacheB as? [PHOTONLevelCache])
        let fullB = levelsB.captureSnapshot()
        var verifyTarget = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        verifyTarget[0] = target
        verifyTarget[1].metaState = levelsB[1].metaState
        verifyTarget[1].state = levelsB[1].state
        let nextFromTarget = model(tokensB[0..., 6..<8], cache: verifyTarget)
        let nextFromB = model(tokensB[0..., 6..<8], cache: cacheB)
        eval(nextFromTarget, nextFromB)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(nextFromTarget, nextFromB) == 0)

        let targetSF = PHOTONLevelCache(configuration: config, levelIndex: 0)
        targetSF.state = lvlA.state
        targetSF.metaState = ["6", "0", "0", "3:abc:1:5"]
        targetSF.state = stateB
        targetSF.metaState = metaB
        let sfTrail = try #require(targetSF.engramStepCache?.trailingTokens)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(sfTrail, bTrail) == 0)

        try PHOTONModelEngramR5Support.verifyArrayAndUnigramRestore(model: model, fullB: fullB, tokens: tokensA, config: config)
    }
}

private enum PHOTONModelEngramR5Support {
    static func verifyArrayAndUnigramRestore(
        model: PHOTONModel,
        fullB: PHOTONCacheSnapshot,
        tokens: MLXArray,
        config: PHOTONConfiguration
    ) throws {
        let targetArr = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        targetArr[0].offset = 1
        targetArr[1].offset = 1
        let badLevel1 = PHOTONLevelCacheSnapshot(
            encoderLayers: fullB.levels[1].encoderLayers, decoderLayers: fullB.levels[1].decoderLayers,
            chunkFactor: fullB.levels[1].chunkFactor, maxDecoderSpan: fullB.levels[1].maxDecoderSpan,
            offset: 6, encoderReleased: false, slots: fullB.levels[1].slots,
            engramMaxOrder: Int.max, engramHistoryCapacity: 5, engramOffset: 6, engramTrailingTokens: nil
        )
        let rejectedRight = targetArr.restore(from: PHOTONCacheSnapshot(levels: [fullB.levels[0], badLevel1]))
        #expect(!rejectedRight)
        #expect(targetArr[0].offset == 1 && targetArr[1].offset == 1)
        let badLevel0 = PHOTONLevelCacheSnapshot(
            encoderLayers: fullB.levels[0].encoderLayers, decoderLayers: fullB.levels[0].decoderLayers,
            chunkFactor: fullB.levels[0].chunkFactor, maxDecoderSpan: fullB.levels[0].maxDecoderSpan,
            offset: 6, encoderReleased: false, slots: fullB.levels[0].slots,
            engramMaxOrder: Int.max, engramHistoryCapacity: 5, engramOffset: 6, engramTrailingTokens: nil
        )
        let rejectedLeft = targetArr.restore(from: PHOTONCacheSnapshot(levels: [badLevel0, fullB.levels[1]]))
        #expect(!rejectedLeft)
        #expect(targetArr[0].offset == 1 && targetArr[1].offset == 1)
        try PHOTONModelEngramR5Support.verify(model: model, fullB: fullB, tokens: tokens, config: config)

        var uniCfg = config
        uniCfg.engramSpec = PHOTONEngramSpec(ngramOrders: [1], hashHeadCount: 2, tableSlots: 64, subDim: 4, frozenAtOneX: true)
        let uniModel = withRandomState(MLXRandom.RandomState(seed: 1352)) { let m = PHOTONModel(uniCfg); eval(m); return m }
        let uniCache = try uniModel.newCache(parameters: nil)
        _ = uniModel(tokens[0..., ..<5], cache: uniCache)
        let uniSrc = try #require(uniCache.first as? PHOTONLevelCache)
        let uMetaFirst = PHOTONLevelCache(configuration: uniCfg, levelIndex: 0)
        uMetaFirst.metaState = uniSrc.metaState
        uMetaFirst.state = uniSrc.state
        let uStateFirst = PHOTONLevelCache(configuration: uniCfg, levelIndex: 0)
        uStateFirst.state = uniSrc.state
        uStateFirst.metaState = uniSrc.metaState
        #expect(uMetaFirst.engramStepCache?.offset == 5)
        #expect(uStateFirst.engramStepCache?.offset == 5)
    }

    static func verify(
        model: PHOTONModel,
        fullB: PHOTONCacheSnapshot,
        tokens: MLXArray,
        config: PHOTONConfiguration
    ) throws {
        let cacheAt4 = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        _ = model(tokens[0..., ..<4], cache: cacheAt4)
        let snap4 = cacheAt4.captureSnapshot()
        let targetArr = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        targetArr[0].offset = 1
        targetArr[1].offset = 1
        let mixedSnap = PHOTONCacheSnapshot(levels: [fullB.levels[0], snap4.levels[1]])
        #expect(!targetArr.restore(from: mixedSnap))
        #expect(targetArr[0].offset == 1 && targetArr[1].offset == 1)

        let drafter = try PHOTONSpeculativeDrafter(drafter: model, target: model)
        let liveCache = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        #expect(liveCache.restore(from: fullB))
        let badAt2 = PHOTONLevelCacheSnapshot(
            encoderLayers: fullB.levels[0].encoderLayers, decoderLayers: fullB.levels[0].decoderLayers,
            chunkFactor: fullB.levels[0].chunkFactor, maxDecoderSpan: fullB.levels[0].maxDecoderSpan,
            offset: 2, encoderReleased: false, slots: fullB.levels[0].slots,
            engramMaxOrder: Int.max, engramHistoryCapacity: 5, engramOffset: 2, engramTrailingTokens: nil
        )
        let badSnap2 = PHOTONCacheSnapshot(levels: [badAt2, snap4.levels[1]])
        #expect(throws: BasaltError.self) {
            try drafter.rollbackDrafterCaches(
                liveCache, toOffset: 2, snapshots: [2: badSnap2], acceptedTokenIfFull: nil, mode: .hierGen
            )
        }
        #expect(liveCache.allSatisfy { $0.offset == 6 })

        let tokensB = (tokens + Int32(3)) % Int32(128)
        let cacheA = try model.newCache(parameters: nil)
        let cacheB = try model.newCache(parameters: nil)
        _ = model(tokens[0..., ..<6], cache: cacheA)
        _ = model(tokensB[0..., ..<6], cache: cacheB)
        let lvlA = try #require(cacheA.first as? PHOTONLevelCache)
        let lvlB = try #require(cacheB.first as? PHOTONLevelCache)
        let bTrail = try #require(lvlB.engramStepCache?.trailingTokens)

        let sfTarget = PHOTONLevelCache(configuration: config, levelIndex: 0)
        sfTarget.state = lvlA.state
        #expect(sfTarget.trim(toTokenOffset: 0))
        sfTarget.metaState = lvlB.metaState
        sfTarget.state = lvlB.state
        let sfTrail = try #require(sfTarget.engramStepCache?.trailingTokens)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(sfTrail, bTrail) == 0)

        let mfTarget = PHOTONLevelCache(configuration: config, levelIndex: 0)
        mfTarget.metaState = lvlA.metaState
        #expect(mfTarget.trim(toTokenOffset: 0))
        mfTarget.state = lvlB.state
        mfTarget.metaState = lvlB.metaState
        let mfTrail = try #require(mfTarget.engramStepCache?.trailingTokens)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(mfTrail, bTrail) == 0)
        try PHOTONModelEngramR6Support.verify(model: model, tokens: tokens)
    }
}

private enum PHOTONModelEngramR6Support {
    static func verify(model: PHOTONModel, tokens: MLXArray) throws {
        let draftCaches = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let streamCaches = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        _ = model.forward(tokens[0..., ..<3], cache: draftCaches, mode: .hierGen)
        _ = model.forward(tokens[0..., ..<3], cache: streamCaches, mode: .hierGen)
        var captured: PHOTONCacheSnapshot?
        for pos in 3 ..< 6 {
            let tok = tokens[0..., pos ..< (pos + 1)]
            let draftLogits = model.projectLogits(model.forwardSingleStepHidden(tokenArray: tok, caches: draftCaches, mode: .hierGen))
            let streamLogits = model.forward(tok, cache: streamCaches, mode: .hierGen)
            eval(draftLogits, streamLogits)
            #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(draftLogits, streamLogits) < 1e-4)
            #expect(PHOTONModelEngramRuntimeSupport.greedyTokens(draftLogits) == PHOTONModelEngramRuntimeSupport.greedyTokens(streamLogits))
            #expect(draftCaches[0].engramStepCache?.offset == draftCaches[0].offset)
            if pos == 4 {
                captured = draftCaches.captureSnapshot()
            }
        }
        let postStepSnap = try #require(captured)
        #expect(draftCaches.restore(from: postStepSnap))
        #expect(draftCaches.allSatisfy { $0.offset == 5 })
        #expect(draftCaches[0].engramStepCache?.offset == 5)

        let drafter = try PHOTONSpeculativeDrafter(drafter: model, target: model)
        let promptLen = model.compressionRatio + 1
        let fullPrompt = PHOTONModelEngramRuntimeSupport.makeTokens(length: promptLen + 1)
        let promptIds = fullPrompt[0, ..<promptLen].asArray(Int32.self).map(Int.init)
        let specCaches = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let refCaches = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        try drafter.prefillDrafter(promptTokens: promptIds, caches: specCaches, mode: .hierGen)
        _ = model.forward(fullPrompt[0..., ..<promptLen], cache: refCaches, mode: .hierGen)
        #expect(specCaches[0].engramStepCache?.offset == promptLen)
        let tail = fullPrompt[0..., promptLen ..< (promptLen + 1)]
        let specTail = model.projectLogits(model.forwardSingleStepHidden(tokenArray: tail, caches: specCaches, mode: .hierGen))
        let refTail = model.forward(tail, cache: refCaches, mode: .hierGen)
        eval(specTail, refTail)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(specTail, refTail) < 1e-4)

        #expect(throws: BasaltError.self) {
            try drafter.rollbackDrafterCaches([], toOffset: 0, snapshots: [:], acceptedTokenIfFull: nil, mode: .hierGen)
        }
        let mixedCaches = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        mixedCaches[0].offset = 6
        mixedCaches[1].offset = 4
        #expect(throws: BasaltError.self) {
            try drafter.rollbackDrafterCaches(mixedCaches, toOffset: 7, snapshots: [:], acceptedTokenIfFull: 1, mode: .hierGen)
        }
        #expect(mixedCaches[0].offset == 6 && mixedCaches[1].offset == 4)
        try PHOTONModelEngramR7Support.verify(model: model)
    }
}

private enum PHOTONModelEngramR7Support {
    static func verify(model: PHOTONModel) throws {
        let evaluator = try PHOTONUltraFastEvaluator(model: model)
        let promptLen = model.compressionRatio + 1
        let fullPrompt = PHOTONModelEngramRuntimeSupport.makeTokens(length: promptLen + 1)
        let evalCaches = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let refCaches = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let prep = try evaluator.prefill(text: LMInput.Text(tokens: fullPrompt[0, ..<promptLen]), caches: evalCaches, mode: .hierGen)
        guard case .logits(let evalOut) = prep else {
            Issue.record("Expected .logits from evaluator.prefill")
            return
        }
        let refLogits = model.forward(fullPrompt[0..., ..<promptLen], cache: refCaches, mode: .hierGen)
        let refLast = refLogits[0..., (promptLen - 1)..., 0...]
        eval(evalOut.logits, refLast)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(evalOut.logits, refLast) < 1e-4)
        #expect(evalCaches[0].engramStepCache?.offset == promptLen)
        #expect(!evalCaches[0].encoderReleased)

        let dflashCaches = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let preDFlash = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        _ = model.forward(fullPrompt[0..., ..<2], cache: dflashCaches, mode: .hierGen)
        _ = model.forward(fullPrompt[0..., ..<2], cache: preDFlash, mode: .hierGen)
        let stepRes = evaluator.stepDFlash4Chunk(anchorToken: 7, caches: dflashCaches, mode: .hierGen)
        #expect(dflashCaches[0].engramStepCache?.offset == dflashCaches[0].offset)
        let dflashSnap = dflashCaches.captureSnapshot()
        #expect(dflashCaches.restore(from: dflashSnap))
        let refHidden = model.forwardSingleStepHidden(token: 7, caches: preDFlash, mode: .hierGen)
        let refFirstTok = Int(PHOTONModelEngramRuntimeSupport.greedyTokens(model.projectLogits(refHidden))[0])
        #expect((stepRes.emittedTokens.first ?? stepRes.nextPendingToken) == refFirstTok)

        let directDFlash = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        _ = model.forward(fullPrompt[0..., ..<2], cache: directDFlash, mode: .hierGen)
        let directRes = model.verifyDFlash4Chunk(anchorToken: 7, draftTokens: [1, 2], caches: directDFlash, mode: .hierGen)
        #expect(directDFlash[0].engramStepCache?.offset == directDFlash[0].offset)
        #expect(directDFlash.restore(from: directDFlash.captureSnapshot()))
        #expect((directRes.emittedTokens.first ?? directRes.nextPendingToken) == refFirstTok)

        let parNoVer = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let parVer = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let r1 = model.decodeParallelL0ChunkDirect(token0: 5, caches: parNoVer, mode: .hierGen, useShortlist: false)
        let r2 = model.decodeParallelL0ChunkVerify(token0: 5, caches: parVer, mode: .hierGen, useShortlist: false)
        #expect(r1.emitted == r2.emitted && r1.nextPendingToken == r2.nextPendingToken)
        #expect(parNoVer[0].engramStepCache?.offset == parNoVer[0].offset)
        #expect(parVer[0].engramStepCache?.offset == parVer[0].offset)
        #expect(parVer.restore(from: parVer.captureSnapshot()))

        let weaverCaches = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        _ = model.forward(fullPrompt[0..., ..<2], cache: weaverCaches, mode: .hierGen)
        let tree = try DynamicTreeTopology.compile(parentOf: [-1, 0], tokens: [1, 2])
        #expect(throws: BasaltError.self) {
            _ = try model.verifyWeaverTree(topology: tree, caches: weaverCaches, mode: .hierGen)
        }
        #expect(weaverCaches.allSatisfy { $0.offset == 2 })
        #expect(weaverCaches[0].engramStepCache?.offset == 2)
        try verifyPositiveTempRejection(model: model, prefix: fullPrompt[0..., ..<1])
    }

    static func verifyPositiveTempRejection(model: PHOTONModel, prefix: MLXArray) throws {
        let vocab = model.vocabularySize
        var row0 = Array<Float>(repeating: -4.0, count: vocab)
        var row1 = Array<Float>(repeating: -4.0, count: vocab)
        row0[3] = 8.0
        row1[9] = 8.0
        let draft2D = MLXArray(row0 + row1).reshaped(2, vocab)
        let draft3D = draft2D.reshaped(1, 2, vocab)

        let reject2D = PHOTONDFlash4Sampling.rejection(
            temperature: 1.0, draftLogits: draft2D, acceptanceUniforms: [0.0, 1.0], resampleUniforms: [0.1, 0.25, 0.7]
        )
        let reject3D = PHOTONDFlash4Sampling.rejection(
            temperature: 1.0, draftLogits: draft3D, acceptanceUniforms: [0.0, 1.0], resampleUniforms: [0.1, 0.25, 0.7]
        )
        let c2 = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let c3 = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        _ = model.forward(prefix, cache: c2, mode: .hierGen)
        _ = model.forward(prefix, cache: c3, mode: .hierGen)
        let r2 = model.verifyDFlash4Chunk(anchorToken: 7, draftTokens: [3, 9], caches: c2, mode: .hierGen, sampling: reject2D, completeBoundary: true)
        let r3 = model.verifyDFlash4Chunk(anchorToken: 7, draftTokens: [3, 9], caches: c3, mode: .hierGen, sampling: reject3D, completeBoundary: true)
        #expect(r2 == r3 && r2.acceptedDraftCount == 1 && r2.emittedTokens.count == 2 && !r2.chunkCompleted)
        #expect(c2[0].engramStepCache?.offset == c2[0].offset && c2.restore(from: c2.captureSnapshot()))

        let allAcc2D = PHOTONDFlash4Sampling.rejection(
            temperature: 1.0, draftLogits: draft2D, acceptanceUniforms: [0.0, 0.0], resampleUniforms: [0.1, 0.2, 0.7]
        )
        let allAcc3D = PHOTONDFlash4Sampling.rejection(
            temperature: 1.0, draftLogits: draft3D, acceptanceUniforms: [0.0, 0.0], resampleUniforms: [0.1, 0.2, 0.7]
        )
        let b2 = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let b3 = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        _ = model.forward(prefix, cache: b2, mode: .hierGen)
        _ = model.forward(prefix, cache: b3, mode: .hierGen)
        let a2 = model.verifyDFlash4Chunk(anchorToken: 7, draftTokens: [3, 9], caches: b2, mode: .hierGen, sampling: allAcc2D, completeBoundary: true)
        let a3 = model.verifyDFlash4Chunk(anchorToken: 7, draftTokens: [3, 9], caches: b3, mode: .hierGen, sampling: allAcc3D, completeBoundary: true)
        #expect(a2 == a3 && a2.acceptedDraftCount == 2 && a2.chunkCompleted && a2.nextPendingToken != nil)
        #expect(b2[0].engramStepCache?.offset == b2[0].offset && b2.restore(from: b2.captureSnapshot()))

        let unanch = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let streamRef = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let preLogits = model.forward(prefix, cache: unanch, mode: .hierGen)
        _ = model.forward(prefix, cache: streamRef, mode: .hierGen)
        var curTok = PHOTONModelEngramRuntimeSupport.greedyTokens(preLogits)[0]
        var refEmitted: [Int] = []
        for _ in 0 ..< 3 {
            refEmitted.append(Int(curTok))
            let stepLogits = model.forward(MLXArray([curTok]).reshaped(1, 1), cache: streamRef, mode: .hierGen)
            curTok = PHOTONModelEngramRuntimeSupport.greedyTokens(stepLogits)[0]
        }
        let uRes = model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: refEmitted, caches: unanch, mode: .hierGen, completeBoundary: true)
        #expect(uRes.acceptedDraftCount == 3 && uRes.emittedTokens == refEmitted && uRes.nextPendingToken == Int(curTok) && uRes.chunkCompleted)
        #expect(unanch[0].engramStepCache?.offset == unanch[0].offset && unanch.restore(from: unanch.captureSnapshot()))
    }
}

@Suite("PHOTONModel 1x Engram PLE runtime wiring (#1352)", .serialized)
struct PHOTONModelEngramRuntime1352Tests {
    @Test("PHOTONModel keeps zero Engram overhead and identical outputs when engramSpec is nil")
    func nilEngramSpecLeavesBaselineUnchanged() throws {
        let baseline = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        eval(baseline)
        let configured = try PHOTONModelEngramRuntimeSupport.makeModel(withEngram: false, seed: 1229)
        #expect(configured.engramBridge == nil)
        #expect(!configured.parameters().flattened().contains(where: { $0.0.hasPrefix("engram_bridge.") }))
        let tokens = PHOTONModelEngramRuntimeSupport.makeTokens(length: 8)
        let refLogits = baseline(tokens, cache: nil)
        let gotLogits = configured(tokens, cache: nil)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(refLogits, gotLogits) == 0)
        #expect(PHOTONModelEngramRuntimeSupport.greedyTokens(refLogits) == PHOTONModelEngramRuntimeSupport.greedyTokens(gotLogits))
    }

    @Test("PHOTONModel prefill matches step-by-step and chunked decode with 1x Engram", arguments: [1, 4, 5, 9, 17])
    func prefillMatchesStepByStepDecodeAcrossLengths(length: Int) throws {
        let model = try PHOTONModelEngramRuntimeSupport.makeModel(withEngram: true, seed: 1352)
        let bridge = try #require(model.engramBridge)
        let tokens = PHOTONModelEngramRuntimeSupport.makeTokens(length: length)

        let prefillCache = try model.newCache(parameters: nil)
        let prefillLogits = model(tokens, cache: prefillCache)
        eval(prefillLogits)
        #expect(prefillLogits.shape == [1, length, model.vocabularySize])

        let stepCache = try model.newCache(parameters: nil)
        let stepLogitsList = (0 ..< length).map { idx in
            model(tokens[0..., idx ..< (idx + 1)], cache: stepCache)
        }
        let stepLogits = concatenated(stepLogitsList, axis: 1)
        eval(stepLogits)

        #expect(PHOTONModelEngramRuntimeSupport.greedyTokens(prefillLogits) == PHOTONModelEngramRuntimeSupport.greedyTokens(stepLogits))
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(prefillLogits, stepLogits) < 1e-4)

        let prefillLevel0 = try #require(prefillCache.first as? PHOTONLevelCache)
        let stepLevel0 = try #require(stepCache.first as? PHOTONLevelCache)
        let prefillEngramCache = try #require(model.engramStepCache(for: prefillLevel0))
        let stepEngramCache = try #require(model.engramStepCache(for: stepLevel0))
        #expect(prefillEngramCache.offset == length)
        #expect(stepEngramCache.offset == length)
        let expectedCap = Swift.max(bridge.engramSpec.maxOrder - 1, stepLevel0.chunkFactor + bridge.engramSpec.maxOrder - 2)
        #expect(stepEngramCache.historyCapacity == expectedCap)
        #expect((stepEngramCache.trailingTokens?.dim(1) ?? 0) <= expectedCap)
        if let pTrail = prefillEngramCache.trailingTokens, let sTrail = stepEngramCache.trailingTokens {
            #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(pTrail, sTrail) == 0)
        }

        if length == 4 {
            let uncached = model(tokens, cache: nil)
            #expect(PHOTONModelEngramRuntimeSupport.greedyTokens(uncached) == PHOTONModelEngramRuntimeSupport.greedyTokens(prefillLogits))
            #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(uncached, prefillLogits) < 1e-4)
        }

        if length > 2 {
            let chunkCache = try model.newCache(parameters: nil)
            var parts = [model(tokens[0..., ..<2], cache: chunkCache)]
            for idx in 2 ..< length {
                parts.append(model(tokens[0..., idx ..< (idx + 1)], cache: chunkCache))
            }
            let chunkLogits = concatenated(parts, axis: 1)
            #expect(PHOTONModelEngramRuntimeSupport.greedyTokens(chunkLogits) == PHOTONModelEngramRuntimeSupport.greedyTokens(prefillLogits))
            #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(chunkLogits, prefillLogits) < 1e-4)
        }
    }

    @Test("Engram bridge actively contributes to PHOTONModel logits and resets on trim to zero")
    func engramChangesLogitsAndResetsOnTrimZero() throws {
        let modelNoEngram = try PHOTONModelEngramRuntimeSupport.makeModel(withEngram: false, seed: 42)
        let modelWithEngram = try PHOTONModelEngramRuntimeSupport.makeModel(withEngram: true, seed: 42)
        let baseWeights = modelNoEngram.parameters().flattened()
        modelWithEngram.update(parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: baseWeights)))
        eval(modelWithEngram)

        let tokens = PHOTONModelEngramRuntimeSupport.makeTokens(length: 6)
        let logitsOff = modelNoEngram(tokens, cache: nil)
        let logitsOn = modelWithEngram(tokens, cache: nil)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(logitsOff, logitsOn) > 1e-5)

        let cache = try modelWithEngram.newCache(parameters: nil)
        let firstPass = modelWithEngram(tokens, cache: cache)
        #expect(cache.trimPHOTONCaches(toTokenOffset: 0))
        let secondPass = modelWithEngram(tokens, cache: cache)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(firstPass, secondPass) == 0)

        let prefixCache = try modelWithEngram.newCache(parameters: nil)
        _ = modelWithEngram(tokens[0..., ..<3], cache: prefixCache)
        let forkedCache = prefixCache.map { $0.copy() }
        let origTail = modelWithEngram(tokens[0..., 3...], cache: prefixCache)
        let forkedTail = modelWithEngram(tokens[0..., 3...], cache: forkedCache)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(origTail, forkedTail) == 0)
    }

    @Test("Same-chunk trim to nonzero offset preserves trigram history and fails closed without mutating any level")
    func sameChunkEngramTrimPreservesTrigramContextAndAtomicity() throws {
        var cfg = try PHOTONModelEngramRuntimeSupport.makeBaseConfig()
        cfg.chunkFactors = [4, 2]
        cfg.engramSpec = PHOTONModelEngramRuntimeSupport.makeSpec()
        let model = withRandomState(MLXRandom.RandomState(seed: 1352)) {
            let m = PHOTONModel(cfg)
            eval(m)
            return m
        }
        let tokens = PHOTONModelEngramRuntimeSupport.makeTokens(length: 8)
        let trimmedCache = try model.newCache(parameters: nil)
        guard let levels = trimmedCache as? [PHOTONLevelCache] else {
            Issue.record("Expected PHOTONLevelCache array")
            return
        }
        _ = model(tokens[0..., ..<7], cache: trimmedCache)
        #expect(levels.captureSnapshot().canTrimExact(toTokenOffset: 6))
        try PHOTONModelEngramRuntimeSupport.verifyEngramSerializationRoundTrip(source: levels[0], config: cfg)
        #expect(levels.trim(toTokenOffset: 6))
        let replayed = model(tokens[0..., 6..<8], cache: trimmedCache)
        let freshCache = try model.newCache(parameters: nil)
        _ = model(tokens[0..., ..<6], cache: freshCache)
        let expected = model(tokens[0..., 6..<8], cache: freshCache)
        eval(replayed, expected)
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(replayed, expected) < 1e-4)
        #expect(PHOTONModelEngramRuntimeSupport.greedyTokens(replayed) == PHOTONModelEngramRuntimeSupport.greedyTokens(expected))

        let shortCache = PHOTONEngramStepCache(maxOrder: 3, historyCapacity: 2)
        _ = shortCache.appendTokens(tokens[0..., ..<7])
        #expect(!shortCache.canRewind(to: 6))
        #expect(!shortCache.rewind(to: 6))
        #expect(shortCache.offset == 7)

        let atomicCache = try model.newCache(parameters: nil)
        guard let atomicLevels = atomicCache as? [PHOTONLevelCache] else {
            Issue.record("Expected PHOTONLevelCache array")
            return
        }
        _ = model(tokens[0..., ..<7], cache: atomicCache)
        atomicLevels[0].engramStepCache = shortCache
        let level1Before = atomicLevels[1].offset
        #expect(!atomicLevels.captureSnapshot().canTrimExact(toTokenOffset: 6))
        #expect(!atomicLevels.trim(toTokenOffset: 6))
        #expect(atomicLevels[0].offset == 7)
        #expect(atomicLevels[1].offset == level1Before)
        #expect(atomicLevels[0].engramStepCache?.offset == 7)
    }

    @Test("recGen prepare bypasses vectorized Engram-unaware prefill and matches streaming logits")
    func recGenPrepareMatchesStreamingWithEngram() throws {
        let model = try PHOTONModelEngramRuntimeSupport.makeModel(withEngram: true, seed: 1352)
        let tokens = PHOTONModelEngramRuntimeSupport.makeTokens(length: 6)
        let streamCache = try model.newCache(parameters: nil)
        let streamLogits = model.forward(tokens, cache: streamCache, mode: .hierGen)
        let expectedLast = streamLogits[0..., (streamLogits.dim(1) - 1)..., 0...]

        let prepareCache = try model.newCache(parameters: nil)
        var state = LMOutput.State()
        state[PHOTONModel.decodingModeStateKey] = .recGen
        let result = try model.prepare(
            LMInput(tokens: tokens),
            cache: prepareCache,
            state: state,
            prefill: PrefillParameters(stepSize: 4)
        )
        guard case .logits(let output) = result else {
            Issue.record("Expected .logits prepare result for recGen")
            return
        }
        #expect(PHOTONModelEngramRuntimeSupport.greedyTokens(output.logits) == PHOTONModelEngramRuntimeSupport.greedyTokens(expectedLast))
        #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(output.logits, expectedLast) < 1e-4)
    }

    @Test("PHOTONModel enforces stopGradient immutability on frozen 1x Engram weights while projections train")
    func frozenEngramTableStaysImmutableInsidePHOTONModel() throws {
        let tokens = PHOTONModelEngramRuntimeSupport.makeTokens(length: 5)
        let model = try PHOTONModelEngramRuntimeSupport.makeModel(withEngram: true, frozenAtOneX: true, seed: 2026)
        let beforeBits = PHOTONModelEngramRuntimeSupport.parameterBits(model)
        let (_, grads) = valueAndGrad(model: model) { (mod: PHOTONModel, arr: [MLXArray]) -> [MLXArray] in
            [mean(square(mod(arr[0], cache: nil)))]
        }(model, [tokens])
        let gradKeys = Set(grads.flattened().map(\.0))
        #expect(!gradKeys.contains("engram_bridge.engram_table.embedding"))
        #expect(gradKeys.contains("engram_bridge.encoder_engram_proj.weight"))
        #expect(gradKeys.contains("engram_bridge.encoder_engram_gate"))
        #expect(gradKeys.contains("engram_bridge.decoder_engram_proj.weight"))
        #expect(gradKeys.contains("engram_bridge.decoder_engram_gate"))
        let opt = AdamW(learningRate: 1e-2)
        opt.update(model: model, gradients: grads)
        eval(model, opt)
        let afterBits = PHOTONModelEngramRuntimeSupport.parameterBits(model)
        #expect(afterBits["engram_bridge.engram_table.embedding"] == beforeBits["engram_bridge.engram_table.embedding"])
        #expect(afterBits["engram_bridge.encoder_engram_proj.weight"] != beforeBits["engram_bridge.encoder_engram_proj.weight"])
        #expect(afterBits["engram_bridge.decoder_engram_proj.weight"] != beforeBits["engram_bridge.decoder_engram_proj.weight"])

        if let frozenGrad = try PHOTONModelEngramRuntimeSupport.maxEngramEmbeddingGradient(frozenAtOneX: true) {
            #expect(frozenGrad == 0)
        }
        let trainableGrad = try #require(
            try PHOTONModelEngramRuntimeSupport.maxEngramEmbeddingGradient(frozenAtOneX: false)
        )
        #expect(trainableGrad > 0)
    }
}

private enum PHOTONModelEngramR9Support {
    static func makeChunk4EngramModel() throws -> (PHOTONModel, PHOTONConfiguration) {
        var cfg = try PHOTONModelEngramRuntimeSupport.makeBaseConfig()
        cfg.chunkFactors = [4, 2]
        cfg.engramSpec = PHOTONModelEngramRuntimeSupport.makeSpec()
        let model = withRandomState(MLXRandom.RandomState(seed: 1352)) {
            let m = PHOTONModel(cfg)
            eval(m)
            return m
        }
        return (model, cfg)
    }

    static func greedyContinuation(model: PHOTONModel, prefix: MLXArray, count: Int) throws -> (emitted: [Int], nextPending: Int) {
        let caches = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let logits = model.forward(prefix, cache: caches, mode: .hierGen)
        let last = logits[0..., (logits.dim(1) - 1)..., 0...]
        var cur = PHOTONModelEngramRuntimeSupport.greedyTokens(last)[0]
        var emitted: [Int] = []
        for _ in 0 ..< count {
            emitted.append(Int(cur))
            let step = model.forward(MLXArray([cur]).reshaped(1, 1), cache: caches, mode: .hierGen)
            cur = PHOTONModelEngramRuntimeSupport.greedyTokens(step)[0]
        }
        return (emitted, Int(cur))
    }

    static func verifyNonPositiveAndNaNRejectionMatchesGreedy() throws {
        let (model, _) = try makeChunk4EngramModel()
        let vocab = model.vocabularySize
        let prefix = PHOTONModelEngramRuntimeSupport.makeTokens(length: 2)
        let draftLogits = MLXArray(Array<Float>(repeating: 0.0, count: vocab)).reshaped(1, vocab)
        for temp in [Float(0), Float(-1.0), Float.nan] {
            let rejection = PHOTONDFlash4Sampling.rejection(
                temperature: temp, draftLogits: draftLogits, acceptanceUniforms: [], resampleUniforms: []
            )
            for anchor in [Optional(7), nil] {
                let cRej = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
                let cGrd = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
                _ = model.forward(prefix, cache: cRej, mode: .hierGen)
                _ = model.forward(prefix, cache: cGrd, mode: .hierGen)
                let rRej = model.verifyDFlash4Chunk(anchorToken: anchor, draftTokens: [3], caches: cRej, mode: .hierGen, sampling: rejection, completeBoundary: true)
                let rGrd = model.verifyDFlash4Chunk(anchorToken: anchor, draftTokens: [3], caches: cGrd, mode: .hierGen, sampling: .greedy, completeBoundary: true)
                #expect(rRej == rGrd)
            }
        }
    }

    static func verifyTrimRewindsProjectedHiddenForUnanchoredVerify() throws {
        let (model, _) = try makeChunk4EngramModel()
        let tokens = PHOTONModelEngramRuntimeSupport.makeTokens(length: 8)
        let expected6 = try greedyContinuation(model: model, prefix: tokens[0..., ..<6], count: 2)
        let trimmed6 = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let fresh6 = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        _ = model.forward(tokens[0..., ..<7], cache: trimmed6, mode: .hierGen)
        _ = model.forward(tokens[0..., ..<6], cache: fresh6, mode: .hierGen)
        #expect(trimmed6.trim(toTokenOffset: 6))
        let rTrim6 = model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: expected6.emitted, caches: trimmed6, mode: .hierGen, completeBoundary: true)
        let rFresh6 = model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: expected6.emitted, caches: fresh6, mode: .hierGen, completeBoundary: true)
        #expect(rTrim6 == rFresh6 && rTrim6.acceptedDraftCount == 2 && rTrim6.nextPendingToken == expected6.nextPending && rTrim6.chunkCompleted)
        #expect(trimmed6.restore(from: trimmed6.captureSnapshot()))

        let expected4 = try greedyContinuation(model: model, prefix: tokens[0..., ..<4], count: 4)
        let trimmed4 = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let fresh4 = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        _ = model.forward(tokens[0..., ..<7], cache: trimmed4, mode: .hierGen)
        _ = model.forward(tokens[0..., ..<4], cache: fresh4, mode: .hierGen)
        #expect(trimmed4.trim(toTokenOffset: 4))
        let rTrim4 = model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: expected4.emitted, caches: trimmed4, mode: .hierGen, completeBoundary: true)
        let rFresh4 = model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: expected4.emitted, caches: fresh4, mode: .hierGen, completeBoundary: true)
        #expect(rTrim4 == rFresh4 && rTrim4.acceptedDraftCount == 4 && rTrim4.nextPendingToken == expected4.nextPending && rTrim4.chunkCompleted)
    }

    static func stripProjectedSlot(from level: PHOTONLevelCache) -> (state: [MLXArray], meta: [String]) {
        let projSlot = level.extraBase + PHOTONLevelCache.ExtraSlot.projectedHiddenBuffer
        let rawMeta = level.metaState
        let rawState = level.state
        let indices = rawMeta[2].split(separator: ",").compactMap { Int($0) }
        guard let pos = indices.firstIndex(of: projSlot) else { return (rawState, rawMeta) }
        var newState = rawState
        newState.remove(at: pos)
        var newIndices = indices
        newIndices.remove(at: pos)
        var newMeta = rawMeta
        newMeta[2] = newIndices.map(String.init).joined(separator: ",")
        return (newState, newMeta)
    }

    static func importLevels(
        into target: [PHOTONLevelCache],
        states: [[MLXArray]],
        metas: [[String]],
        metaFirst: Bool
    ) {
        for idx in 0 ..< target.count {
            if metaFirst {
                target[idx].metaState = metas[idx]
                target[idx].state = states[idx]
            } else {
                target[idx].state = states[idx]
                target[idx].metaState = metas[idx]
            }
        }
    }

    static func verifyImportReplacesProjectedHiddenAndDeclinesStripped() throws {
        let (model, _) = try makeChunk4EngramModel()
        let tokensA = PHOTONModelEngramRuntimeSupport.makeTokens(length: 6)
        let tokensB = (tokensA + Int32(19)) % Int32(128)
        let cacheA = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let cacheB = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let refA = model.forward(tokensA, cache: cacheA, mode: .hierGen)
        let refB = model.forward(tokensB, cache: cacheB, mode: .hierGen)
        let lastA = PHOTONModelEngramRuntimeSupport.greedyTokens(refA[0..., 5..., 0...])[0]
        let lastB = PHOTONModelEngramRuntimeSupport.greedyTokens(refB[0..., 5..., 0...])[0]
        let expectedB = try greedyContinuation(model: model, prefix: tokensB, count: 2)
        #expect(lastA != lastB)
        let statesA = cacheA.map(\.state), metasA = cacheA.map(\.metaState)
        let statesB = cacheB.map(\.state), metasB = cacheB.map(\.metaState)
        let stripped0 = stripProjectedSlot(from: cacheB[0])
        let strippedStates = [stripped0.state, statesB[1]]
        let strippedMetas = [stripped0.meta, metasB[1]]
        let empty = PHOTONDFlash4VerificationResult(draftedCount: 0, acceptedDraftCount: 0, emittedTokens: [], nextPendingToken: nil, trimmedKVPositions: 0, chunkCompleted: false)

        for metaFirst in [true, false] {
            let popTarget = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
            importLevels(into: popTarget, states: statesA, metas: metasA, metaFirst: metaFirst)
            importLevels(into: popTarget, states: statesB, metas: metasB, metaFirst: metaFirst)
            let rPop = model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: expectedB.emitted, caches: popTarget, mode: .hierGen, completeBoundary: true)
            #expect(rPop.acceptedDraftCount == 2 && rPop.emittedTokens == expectedB.emitted && rPop.nextPendingToken == expectedB.nextPending && rPop.chunkCompleted)

            let freshTarget = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
            importLevels(into: freshTarget, states: statesB, metas: metasB, metaFirst: metaFirst)
            let rFresh = model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: expectedB.emitted, caches: freshTarget, mode: .hierGen, completeBoundary: true)
            #expect(rFresh == rPop)

            let popStripped = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
            importLevels(into: popStripped, states: statesA, metas: metasA, metaFirst: metaFirst)
            importLevels(into: popStripped, states: strippedStates, metas: strippedMetas, metaFirst: metaFirst)
            let rPopDeclined = model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: expectedB.emitted, caches: popStripped, mode: .hierGen, completeBoundary: true)
            #expect(rPopDeclined == empty && popStripped.allSatisfy { $0.offset == 6 })

            let freshStripped = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
            importLevels(into: freshStripped, states: strippedStates, metas: strippedMetas, metaFirst: metaFirst)
            let rFreshDeclined = model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: expectedB.emitted, caches: freshStripped, mode: .hierGen, completeBoundary: true)
            #expect(rFreshDeclined == empty && freshStripped.allSatisfy { $0.offset == 6 })
        }
    }
}

private enum PHOTONModelEngramR10Support {
    static func replaceProjectedSlot(in level: PHOTONLevelCache, with replacement: MLXArray) -> (state: [MLXArray], meta: [String])? {
        let projSlot = level.extraBase + PHOTONLevelCache.ExtraSlot.projectedHiddenBuffer
        let rawMeta = level.metaState
        var newState = level.state
        let indices = rawMeta[2].split(separator: ",").compactMap { Int($0) }
        guard let pos = indices.firstIndex(of: projSlot), pos < newState.count else { return nil }
        newState[pos] = replacement
        return (newState, rawMeta)
    }

    static func verifyMalformedProjectedBufferImportsStaySafe() throws {
        let (model, _) = try PHOTONModelEngramR9Support.makeChunk4EngramModel()
        let h = model.configuration.hiddenDim
        let tokens = PHOTONModelEngramRuntimeSupport.makeTokens(length: 6)
        let prefix5 = tokens[0..., ..<5]
        let tok5 = tokens[0..., 5..<6]
        let tok5ID = Int(tok5[0, 0].item(Int32.self))
        let baseCache = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        let refCache = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        _ = model.forward(prefix5, cache: baseCache, mode: .hierGen)
        _ = model.forward(prefix5, cache: refCache, mode: .hierGen)
        let refLogits = model.forward(tok5, cache: refCache, mode: .hierGen)
        eval(refLogits)
        let baseStates = baseCache.map(\.state)
        let baseMetas = baseCache.map(\.metaState)
        let empty = PHOTONDFlash4VerificationResult(draftedCount: 0, acceptedDraftCount: 0, emittedTokens: [], nextPendingToken: nil, trimmedKVPositions: 0, chunkCompleted: false)
        let malformed: [MLXArray] = [
            MLXArray.zeros([1, 2, h + 1], dtype: .float32),
            MLXArray.zeros([2, 2, h], dtype: .float32),
            MLXArray.zeros([1, 2, h], dtype: .int32),
            MLXArray.zeros([1, 2], dtype: .float32),
            MLXArray(Float(0)),
        ]
        for bad in malformed {
            let tampered0 = try #require(replaceProjectedSlot(in: baseCache[0], with: bad))
            let states = [tampered0.state, baseStates[1]]
            let metas = [tampered0.meta, baseMetas[1]]
            for metaFirst in [true, false] {
                let unanch = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
                PHOTONModelEngramR9Support.importLevels(into: unanch, states: states, metas: metas, metaFirst: metaFirst)
                #expect(model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: [3], caches: unanch, mode: .hierGen, completeBoundary: true) == empty)
                #expect(unanch.allSatisfy { $0.offset == 5 })

                let anchored = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
                PHOTONModelEngramR9Support.importLevels(into: anchored, states: states, metas: metas, metaFirst: metaFirst)
                let aLogits = model.projectLogits(model.forwardSingleStepHidden(token: tok5ID, caches: anchored, mode: .hierGen))
                eval(aLogits)
                #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(aLogits, refLogits) == 0)
                #expect(anchored[0].validatedLastProjectedHidden(hiddenDim: h) == nil)
                #expect(model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: [3], caches: anchored, mode: .hierGen, completeBoundary: true) == empty)

                let stream = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
                PHOTONModelEngramR9Support.importLevels(into: stream, states: states, metas: metas, metaFirst: metaFirst)
                let sLogits = model.forward(tok5, cache: stream, mode: .hierGen)
                eval(sLogits)
                #expect(PHOTONModelEngramRuntimeSupport.maxAbsDiff(sLogits, refLogits) == 0)
                #expect(stream[0].validatedLastProjectedHidden(hiddenDim: h) == nil)
                #expect(model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: [3], caches: stream, mode: .hierGen, completeBoundary: true) == empty)
                try verifyMalformedTrimClearsSlot(model: model, states: states, metas: metas, metaFirst: metaFirst, empty: empty)
            }
        }
    }

    static func verifyMalformedTrimClearsSlot(
        model: PHOTONModel,
        states: [[MLXArray]],
        metas: [[String]],
        metaFirst: Bool,
        empty: PHOTONDFlash4VerificationResult
    ) throws {
        let trimTarget = try #require(try model.newCache(parameters: nil) as? [PHOTONLevelCache])
        PHOTONModelEngramR9Support.importLevels(into: trimTarget, states: states, metas: metas, metaFirst: metaFirst)
        #expect(try #require(trimTarget[0].lastDecoderOutput).ndim == 3)
        #expect(trimTarget.trim(toTokenOffset: 4))
        #expect(trimTarget[0][trimTarget[0].extraBase + PHOTONLevelCache.ExtraSlot.projectedHiddenBuffer] == nil)
        #expect(trimTarget.allSatisfy { $0.offset == 4 })
        #expect(model.verifyDFlash4Chunk(anchorToken: nil, draftTokens: [3], caches: trimTarget, mode: .hierGen, completeBoundary: true) == empty)
    }
}

extension PHOTONModelEngramRuntime1352Tests {
    @Test("DFlash4 Engram handles nonpositive/NaN temperatures, nonzero trim rewind, and import projected-hidden integrity")
    func dflash4EngramR9RegressionGuards() throws {
        try PHOTONModelEngramR9Support.verifyNonPositiveAndNaNRejectionMatchesGreedy()
        try PHOTONModelEngramR9Support.verifyTrimRewindsProjectedHiddenForUnanchoredVerify()
        try PHOTONModelEngramR9Support.verifyImportReplacesProjectedHiddenAndDeclinesStripped()
        try PHOTONModelEngramR10Support.verifyMalformedProjectedBufferImportsStaySafe()
    }
}
