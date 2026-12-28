import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Neutrino-2 FEAG3M01 EAGLE-3 v2 draft head, lossless rejection sampling, and 4-bit Fermion-KV cache (#1783)", .serialized)
struct NeutrinoEagle3AndFermionKVTests {
    static func makeSmallHeader(
        vocabSize: Int = 64,
        hiddenSize: Int = 32,
        numLayers: Int = 2,
        maxDraftTokens: Int = 16,
        contextCutoff: Int = 128,
        shortlistSize: Int? = nil
    ) -> NeutrinoEagle3Header {
        NeutrinoEagle3Header(
            identity: NeutrinoEagle3Identity(version: 2),
            shape: NeutrinoEagle3ModelShape(
                vocabSize: vocabSize,
                hiddenSize: hiddenSize,
                intermediateSize: hiddenSize * 2,
                numLayers: numLayers,
                shortlistSize: shortlistSize
            ),
            attention: NeutrinoEagle3AttentionConfig(
                numAttentionHeads: 2,
                numKeyValueHeads: 1,
                headDim: 16,
                layerWindows: Array(repeating: 64, count: numLayers),
                targetLayerIds: NeutrinoEagle3AttentionConfig.defaultTargetLayerIds,
                finalLogitSoftcapping: 30.0
            ),
            limits: NeutrinoEagle3DraftLimits(
                maxDraftTokens: maxDraftTokens,
                contextCutoff: contextCutoff,
                nf4GroupSize: 128
            )
        )
    }

    static func makeRawFrame(magic: String = NeutrinoEagle3Header.magic, declaredLength: UInt64, payload: Data) -> Data {
        var out = Data()
        out.append(contentsOf: magic.utf8)
        for shift in stride(from: 0, to: 64, by: 8) {
            out.append(UInt8(truncatingIfNeeded: declaredLength >> shift))
        }
        out.append(payload)
        return out
    }
}

extension NeutrinoEagle3AndFermionKVTests {
    @Test("FEAG3M01 binary header round-trips Neutrino-2-Draft metadata and tensor entries cleanly")
    func binaryHeaderRoundTrip() throws {
        let tensorA = NeutrinoEagle3TensorEntry(name: "layers.0.q_proj.pay", offset: 0, nbytes: 1024, dtype: "u8", shape: [3072, 2304])
        let tensorB = NeutrinoEagle3TensorEntry(name: "layers.0.q_proj.sc", offset: 1024, nbytes: 256, dtype: "f16", shape: [3072, 18])
        let original = NeutrinoEagle3Header(
            identity: NeutrinoEagle3Header.neutrino2Default.identity,
            shape: NeutrinoEagle3Header.neutrino2Default.shape,
            attention: NeutrinoEagle3Header.neutrino2Default.attention,
            limits: NeutrinoEagle3Header.neutrino2Default.limits,
            tensors: [tensorA, tensorB]
        )
        let encoded = try original.encodeHeader()
        let decoded = try NeutrinoEagle3Header.parse(encoded, fileSize: UInt64(encoded.count) + 1280)
        #expect(decoded.version == 2)
        #expect(decoded.format == NeutrinoEagle3Header.defaultFormat)
        #expect(decoded.arch == NeutrinoEagle3Header.defaultArch)
        #expect(decoded.vocabSize == 201_024 && decoded.shortlistSize == 32_826)
        #expect(decoded.hiddenSize == 2304 && decoded.intermediateSize == 9216 && decoded.numLayers == 3)
        #expect(decoded.maxDraftTokens == 16 && decoded.contextCutoff == 32_768)
        #expect(decoded.attention.targetLayerIds == [17, 29, 41, 48])
        #expect(decoded.attention.layerWindows == [1024, 8192, 1024])
        #expect(decoded.tensors == [tensorA, tensorB])
        #expect(decoded.payloadOffset == UInt64(encoded.count))
        #expect(decoded.isDraftActive(contextLength: 32_768) && !decoded.isDraftActive(contextLength: 32_769))
        #expect(decoded.effectiveDraftSteps(requested: 24, contextLength: 1024) == 16)
        #expect(decoded.effectiveDraftSteps(requested: 8, contextLength: 32_769) == 0)
    }

    @Test("FEAG3M01 parser rejects truncated frames, bad magic, out-of-bounds lengths, and malformed JSON")
    func binaryHeaderFramingRejection() throws {
        #expect(throws: NeutrinoEagle3Error.truncatedHeader(actualBytes: 7, minimumBytes: 16)) {
            _ = try NeutrinoEagle3Header.parse(Data("FEAG3M0".utf8))
        }
        let badMagic = Self.makeRawFrame(magic: "FV51MAC1", declaredLength: 2, payload: Data("{}".utf8))
        #expect(throws: NeutrinoEagle3Error.invalidMagic(expected: "FEAG3M01", actual: "FV51MAC1")) {
            _ = try NeutrinoEagle3Header.parse(badMagic)
        }
        let zeroLen = Self.makeRawFrame(declaredLength: 0, payload: Data())
        #expect(throws: NeutrinoEagle3Error.headerLengthOutOfBounds(length: 0, limit: NeutrinoEagle3Header.maxHeaderBytes)) {
            _ = try NeutrinoEagle3Header.parse(zeroLen)
        }
        let hugeLen = Self.makeRawFrame(declaredLength: NeutrinoEagle3Header.maxHeaderBytes + 1, payload: Data())
        #expect(throws: NeutrinoEagle3Error.headerLengthOutOfBounds(length: NeutrinoEagle3Header.maxHeaderBytes + 1, limit: NeutrinoEagle3Header.maxHeaderBytes)) {
            _ = try NeutrinoEagle3Header.parse(hugeLen)
        }
        let truncatedBody = Self.makeRawFrame(declaredLength: 64, payload: Data("{\"vocab_size\":64}".utf8))
        #expect(throws: NeutrinoEagle3Error.truncatedHeader(actualBytes: 33, minimumBytes: 80)) {
            _ = try NeutrinoEagle3Header.parse(truncatedBody)
        }
        let badJSON = Self.makeRawFrame(declaredLength: 5, payload: Data("{bad!".utf8))
        #expect(throws: NeutrinoEagle3Error.self) {
            _ = try NeutrinoEagle3Header.parse(badJSON)
        }
    }

    @Test("FEAG3M01 parser rejects excessive draft length > 16, zero draft length, unsupported versions, invalid cutoff, and OOB tensors")
    func binaryHeaderValidationRejection() throws {
        let excessiveJSON = Data(#"{"version":2,"vocab_size":201024,"hidden_size":2304,"max_draft_tokens":17,"context_cutoff":32768}"#.utf8)
        #expect(throws: NeutrinoEagle3Error.excessiveDraftTokens(requested: 17, maxAllowed: 16)) {
            _ = try NeutrinoEagle3Header.parse(Self.makeRawFrame(declaredLength: UInt64(excessiveJSON.count), payload: excessiveJSON))
        }
        let zeroDraftJSON = Data(#"{"version":2,"vocab_size":201024,"hidden_size":2304,"max_draft_tokens":0,"context_cutoff":32768}"#.utf8)
        #expect(throws: NeutrinoEagle3Error.excessiveDraftTokens(requested: 0, maxAllowed: 16)) {
            _ = try NeutrinoEagle3Header.parse(Self.makeRawFrame(declaredLength: UInt64(zeroDraftJSON.count), payload: zeroDraftJSON))
        }
        let badVersionJSON = Data(#"{"version":9,"vocab_size":201024,"hidden_size":2304,"max_draft_tokens":8,"context_cutoff":32768}"#.utf8)
        #expect(throws: NeutrinoEagle3Error.unsupportedVersion(9)) {
            _ = try NeutrinoEagle3Header.parse(Self.makeRawFrame(declaredLength: UInt64(badVersionJSON.count), payload: badVersionJSON))
        }
        let badCutoffJSON = Data(#"{"version":2,"vocab_size":201024,"hidden_size":2304,"max_draft_tokens":8,"context_cutoff":0}"#.utf8)
        #expect(throws: NeutrinoEagle3Error.invalidContextCutoff(0)) {
            _ = try NeutrinoEagle3Header.parse(Self.makeRawFrame(declaredLength: UInt64(badCutoffJSON.count), payload: badCutoffJSON))
        }
        let oobTensor = NeutrinoEagle3TensorEntry(name: "w", offset: 100, nbytes: 500, dtype: "u8", shape: [500])
        let oobHeader = NeutrinoEagle3Header(vocabSize: 64, hiddenSize: 32, maxDraftTokens: 8, contextCutoff: 128, tensors: [oobTensor])
        let oobEncoded = try oobHeader.encodeHeader()
        let tooSmallFile = UInt64(oobEncoded.count) + 599
        #expect(throws: NeutrinoEagle3Error.tensorOutOfBounds(name: "w", end: UInt64(oobEncoded.count) + 600, limit: tooSmallFile)) {
            _ = try NeutrinoEagle3Header.parse(oobEncoded, fileSize: tooSmallFile)
        }
    }
}

extension NeutrinoEagle3AndFermionKVTests {
    @Test("NeutrinoRejectionSampler greedy verification matches exact target tokens across full accept, partial reject, and immediate reject")
    func rejectionSamplerGreedyExactMatch() throws {
        let targetLogits: [[Float]] = [
            [0.1, 2.5, -0.3, 0.4],
            [3.0, 0.2, 1.1, -0.5],
            [-1.0, 0.0, 0.5, 4.2],
            [0.2, 0.3, 2.8, 0.1],
        ]
        let dummyDraft: [[Float]] = Array(repeating: [0, 0, 0, 0], count: 3)

        let allMatch = try NeutrinoRejectionSampler.verify(draftTokens: [1, 0, 3], draftLogits: dummyDraft, targetLogits: targetLogits, temperature: 0)
        #expect(allMatch.acceptedCount == 3 && allMatch.kvRollbackCount == 0 && allMatch.allAccepted)
        #expect(allMatch.emittedTokens == [1, 0, 3, 2])

        let partial = try NeutrinoRejectionSampler.verify(draftTokens: [1, 2, 3], draftLogits: dummyDraft, targetLogits: targetLogits, temperature: 0)
        #expect(partial.acceptedCount == 1 && partial.rejectedCount == 2 && partial.kvRollbackCount == 2 && !partial.allAccepted)
        #expect(partial.emittedTokens == [1, 0])

        let zeroAccept = try NeutrinoRejectionSampler.verify(draftTokens: [3, 0, 3], draftLogits: dummyDraft, targetLogits: targetLogits, temperature: 0)
        #expect(zeroAccept.acceptedCount == 0 && zeroAccept.kvRollbackCount == 3 && zeroAccept.emittedTokens == [1])

        let emptyDraft = try NeutrinoRejectionSampler.verify(draftTokens: [], draftLogits: [], targetLogits: [targetLogits[0]], temperature: 0)
        #expect(emptyDraft.acceptedCount == 0 && emptyDraft.emittedTokens == [1])

        #expect(throws: NeutrinoEagle3Error.nonFiniteLogits(position: 0)) {
            _ = try NeutrinoRejectionSampler.verify(
                draftTokens: [1],
                draftLogits: [[0, 0, 0, 0]],
                targetLogits: [[Float.nan, 1, 0, 0], [0, 1, 0, 0]],
                temperature: 0
            )
        }
    }

    @Test("NeutrinoRejectionSampler stochastic verification preserves exact target distribution and residual probability law")
    func rejectionSamplerStochasticDistributionInvariance() throws {
        let targetLogits: [Float] = [1.6, 0.8, -0.3, 0.4, -1.2, 1.1, -0.6, 0.2]
        let draftLogits: [Float] = [0.4, 1.5, 0.7, -0.4, -0.7, 0.3, 0.5, -0.2]
        let temp: Float = 0.85
        let targetProbs = try NeutrinoRejectionSampler.probabilities(fromLogits: targetLogits, temperature: temp)
        let draftProbs = try NeutrinoRejectionSampler.probabilities(fromLogits: draftLogits, temperature: temp)
        let expectedAcceptance = zip(targetProbs, draftProbs).reduce(0.0) { $0 + min($1.0, $1.1) }

        let trials = 40_000
        var counts = [Int](repeating: 0, count: targetProbs.count)
        var accepted = 0
        var draftRng = SplitMix64(seed: 1783_0001)
        var verifyRng = SplitMix64(seed: 1783_0002)
        for _ in 0 ..< trials {
            let drafted = NeutrinoRejectionSampler.sampleIndex(from: draftProbs, rng: &draftRng)
            let result = try NeutrinoRejectionSampler.verify(
                draftTokens: [drafted],
                draftLogits: [draftLogits],
                targetLogits: [targetLogits, targetLogits],
                temperature: temp,
                rng: &verifyRng
            )
            counts[result.emittedTokens[0]] += 1
            accepted += result.acceptedCount
        }
        var tv = 0.0
        for idx in 0 ..< targetProbs.count { tv += 0.5 * abs(Double(counts[idx]) / Double(trials) - targetProbs[idx]) }
        #expect(tv < 0.012)
        #expect(abs(Double(accepted) / Double(trials) - expectedAcceptance) < 0.015)

        let detA = try NeutrinoRejectionSampler.verify(draftTokens: [2, 1], draftLogits: [draftLogits, draftLogits], targetLogits: [targetLogits, targetLogits, targetLogits], temperature: temp, seed: 987_654)
        let detB = try NeutrinoRejectionSampler.verify(draftTokens: [2, 1], draftLogits: [draftLogits, draftLogits], targetLogits: [targetLogits, targetLogits, targetLogits], temperature: temp, seed: 987_654)
        #expect(detA == detB)
    }

    @Test("NeutrinoRejectionSampler residual correction samples strictly from normalized max(0, p - q)")
    func rejectionSamplerResidualSupport() throws {
        let p: [Double] = [0.0, 0.25, 0.75, 0.0]
        let q: [Double] = [1.0, 0.0, 0.0, 0.0]
        var rng = SplitMix64(seed: 1783_0099)
        var counts = [0, 0, 0, 0]
        let trials = 12_000
        for _ in 0 ..< trials {
            let out = try NeutrinoRejectionSampler.verifyProbabilities(draftTokens: [0], draftProbs: [q], targetProbs: [p, p], rng: &rng)
            #expect(out.acceptedCount == 0 && out.kvRollbackCount == 1)
            counts[out.emittedTokens[0]] += 1
        }
        #expect(counts[0] == 0 && counts[3] == 0)
        #expect(abs(Double(counts[1]) / Double(trials) - 0.25) < 0.02)
        #expect(abs(Double(counts[2]) / Double(trials) - 0.75) < 0.02)
    }
}

extension NeutrinoEagle3AndFermionKVTests {
    @Test("NeutrinoEagle3DraftHead proposes up to 16 tokens, enforces context cutoff, fuses 4 taps, and verifies target logits")
    func draftHeadRolloutCutoffAndVerification() throws {
        let header = Self.makeSmallHeader(vocabSize: 64, hiddenSize: 32, numLayers: 2, maxDraftTokens: 16, contextCutoff: 128)
        let rng = MLXRandom.RandomState(seed: 17830)
        let head = try withRandomState(rng) { try NeutrinoEagle3DraftHead(header: header) }
        let taps = (0 ..< 4).map { _ in MLXRandom.normal([1, 3, 32], dtype: .float32, key: rng) }
        let fused = try head.fuseTargetTaps(taps)
        let embeds = MLXRandom.normal([1, 3, 32], dtype: .float32, key: rng)

        let proposal = try head.proposeDrafts(
            hiddenStates: fused,
            tokenEmbeddings: embeds,
            contextLength: 64,
            options: NeutrinoDraftRolloutOptions(maxSteps: 24, temperature: 0, seed: 42)
        )
        #expect(!proposal.disabledByContextCutoff && proposal.count == 16)
        #expect(proposal.draftLogits.count == 16 && proposal.confidences.count == 16)
        #expect(proposal.tokens.allSatisfy { $0 >= 0 && $0 < 64 })
        #expect(proposal.confidences.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1 })

        let disabled = try head.proposeDrafts(
            hiddenStates: fused,
            tokenEmbeddings: embeds,
            contextLength: 129,
            options: NeutrinoDraftRolloutOptions(maxSteps: 16, temperature: 0, seed: 42)
        )
        #expect(disabled.disabledByContextCutoff && disabled.isEmpty)

        var targetRows = proposal.draftLogits
        var bonusRow = [Float](repeating: -1.0, count: 64)
        bonusRow[7] = 5.0
        targetRows.append(bonusRow)
        let targetTensor = MLXArray(targetRows.flatMap { $0 }).reshaped(1, 17, 64)
        let verified = try head.verify(proposal: proposal, targetLogits: targetTensor, temperature: 0)
        #expect(verified.acceptedCount == 16 && verified.kvRollbackCount == 0 && verified.emittedTokens.last == 7)
    }

    @Test("NeutrinoEagle3DraftHead shortlist maps local draft predictions to full target vocabulary space")
    func draftHeadShortlistMapping() throws {
        let shortlistIds = Array(stride(from: 0, to: 64, by: 2))
        let header = Self.makeSmallHeader(vocabSize: 64, hiddenSize: 32, numLayers: 1, maxDraftTokens: 4, contextCutoff: 128, shortlistSize: shortlistIds.count)
        let rng = MLXRandom.RandomState(seed: 17835)
        let head = try withRandomState(rng) { try NeutrinoEagle3DraftHead(header: header, shortlistVocabIds: shortlistIds) }
        let hidden = MLXRandom.normal([1, 2, 32], dtype: .float32, key: rng)
        let embeds = MLXRandom.normal([1, 2, 32], dtype: .float32, key: rng)

        let proposal = try head.proposeDrafts(
            hiddenStates: hidden,
            tokenEmbeddings: embeds,
            contextLength: 16,
            options: NeutrinoDraftRolloutOptions(maxSteps: 4, temperature: 0.7, seed: 99)
        )
        #expect(proposal.count == 4)
        #expect(proposal.tokens.allSatisfy { shortlistIds.contains($0) })
        #expect(proposal.draftLogits.allSatisfy { $0.count == 64 })
        let targetLogits = MLXRandom.normal([5, 64], dtype: .float32, key: rng)
        let verified = try head.verify(proposal: proposal, targetLogits: targetLogits, temperature: 0.7, seed: 123)
        #expect(verified.emittedTokens.count == verified.acceptedCount + 1)
    }
}

extension NeutrinoEagle3AndFermionKVTests {
    @Test("Inkling2Fermion4BitKVCache quantizes and dequantizes K/V accurately across group sizes and dtypes",
          arguments: [(32, DType.float16), (64, DType.float16), (128, DType.float16), (64, DType.bfloat16), (64, DType.float32)])
    func fermion4BitQuantizationAccuracy(groupSize: Int, dtype: DType) throws {
        let rng = MLXRandom.RandomState(seed: 17831 + UInt64(groupSize))
        let keys = MLXRandom.normal([1, 8, 24, 128], dtype: .float32, key: rng).asType(dtype)
        let values = MLXRandom.normal([1, 8, 24, 128], dtype: .float32, key: rng).asType(dtype)
        let cache = Inkling2Fermion4BitKVCache(groupSize: groupSize)
        let (deqK, deqV) = cache.update(keys: keys, values: values)
        eval(deqK, deqV)
        #expect(cache.offset == 24 && cache.bits == 4 && cache.groupSize == groupSize)
        #expect(deqK.shape == keys.shape && deqV.shape == values.shape)
        #expect(deqK.dtype == dtype && deqV.dtype == dtype)
        #expect(!isNaN(deqK).any().item(Bool.self) && !isNaN(deqV).any().item(Bool.self))

        let kErr = abs(deqK.asType(.float32) - keys.asType(.float32)).mean().item(Float.self)
        let vErr = abs(deqV.asType(.float32) - values.asType(.float32)).mean().item(Float.self)
        #expect(kErr < 0.12 && vErr < 0.12)

        let kFlat = keys.asType(.float32).reshaped(-1)
        let kHatFlat = deqK.asType(.float32).reshaped(-1)
        let cosSim = ((kFlat * kHatFlat).sum() / (sqrt((kFlat * kFlat).sum()) * sqrt((kHatFlat * kHatFlat).sum()))).item(Float.self)
        #expect(cosSim > 0.99)

        let budget = Inkling2FermionKVMemoryBudget(kvHeads: 8, headDim: 128, groupSize: groupSize)
        #expect(cache.activeByteCount == 24 * budget.bytesPerTokenPerLayer)
    }

    @Test("Inkling2Fermion4BitKVCache trim and rollback discard rejected speculative tokens without corrupting prefix or forks")
    func fermion4BitTrimRollbackAndIsolation() throws {
        let rng = MLXRandom.RandomState(seed: 17832)
        let cache = Inkling2Fermion4BitKVCache(groupSize: 64)
        _ = cache.update(
            keys: MLXRandom.normal([1, 8, 12, 128], dtype: .float16, key: rng),
            values: MLXRandom.normal([1, 8, 12, 128], dtype: .float16, key: rng)
        )
        let (baselineK, baselineV) = try #require(cache.dequantizedState())
        eval(baselineK, baselineV)

        _ = cache.update(
            keys: MLXRandom.normal([1, 8, 6, 128], dtype: .float16, key: rng),
            values: MLXRandom.normal([1, 8, 6, 128], dtype: .float16, key: rng)
        )
        let (withDraftsK, withDraftsV) = try #require(cache.dequantizedState())
        eval(withDraftsK, withDraftsV)

        let forked = try #require(cache.copy() as? Inkling2Fermion4BitKVCache)
        let verification = NeutrinoVerificationResult(acceptedCount: 2, emittedTokens: [10, 11, 99], draftedCount: 6)
        #expect(NeutrinoEagle3DraftHead.rollbackCaches([cache], verification: verification) == 4)
        #expect(cache.offset == 14 && forked.offset == 18)

        let (keptK, keptV) = try #require(cache.dequantizedState())
        eval(keptK, keptV)
        #expect(keptK.shape == [1, 8, 14, 128])
        #expect(abs(keptK[0..., 0..., ..<12, 0...].asType(.float32) - baselineK.asType(.float32)).max().item(Float.self) == 0)
        #expect(abs(keptV[0..., 0..., ..<12, 0...].asType(.float32) - baselineV.asType(.float32)).max().item(Float.self) == 0)
        #expect(abs(keptK.asType(.float32) - withDraftsK[0..., 0..., ..<14, 0...].asType(.float32)).max().item(Float.self) == 0)

        let (afterCorrK, _) = cache.update(
            keys: MLXRandom.normal([1, 8, 1, 128], dtype: .float16, key: rng),
            values: MLXRandom.normal([1, 8, 1, 128], dtype: .float16, key: rng)
        )
        eval(afterCorrK)
        #expect(cache.offset == 15)
        #expect(abs(afterCorrK[0..., 0..., ..<14, 0...].asType(.float32) - keptK.asType(.float32)).max().item(Float.self) == 0)
        #expect(cache.rollback(toOffset: 12) == 3 && cache.offset == 12)
        #expect(cache.trim(12) == 12 && cache.offset == 0 && cache.innerState().isEmpty)
    }

    @Test("Inkling2Fermion4BitKVCache restores state/metaState in either order and rejects malformed state safely")
    func fermion4BitTransactionalStateRestore() throws {
        let rng = MLXRandom.RandomState(seed: 17833)
        let source = Inkling2Fermion4BitKVCache(groupSize: 64)
        let (emptyK, emptyV) = source.update(keys: MLXArray.zeros([1, 8, 0, 128], dtype: .float16), values: MLXArray.zeros([1, 8, 0, 128], dtype: .float16))
        #expect(emptyK.shape == [1, 8, 0, 128] && emptyV.shape == [1, 8, 0, 128] && source.offset == 0)

        let (srcK, _) = source.update(
            keys: MLXRandom.normal([1, 8, 10, 128], dtype: .float32, key: rng),
            values: MLXRandom.normal([1, 8, 10, 128], dtype: .float32, key: rng)
        )
        eval(srcK)
        let savedState = source.state
        let savedMeta = source.metaState

        let orderA = Inkling2Fermion4BitKVCache(groupSize: 128)
        orderA.state = savedState
        orderA.metaState = savedMeta
        let (kA, _) = try #require(orderA.dequantizedState())
        eval(kA)
        #expect(orderA.offset == 10 && orderA.groupSize == 64 && kA.dtype == .float32)
        #expect(abs(kA - srcK).max().item(Float.self) == 0)

        let orderB = Inkling2Fermion4BitKVCache(groupSize: 128)
        orderB.metaState = savedMeta
        orderB.state = savedState
        let (kB, _) = try #require(orderB.dequantizedState())
        eval(kB)
        #expect(orderB.offset == 10 && orderB.groupSize == 64 && kB.dtype == .float32)
        #expect(abs(kB - srcK).max().item(Float.self) == 0)

        orderA.state = [MLXArray.zeros([1, 2, 3])]
        #expect(orderA.offset == 0 && orderA.state.isEmpty)
    }

    @Test("Inkling2FermionKVMemoryBudget verifies 131K Neutrino-2 context fits within 6.3 GB RAM while FP8/FP16 global caches exceed budget")
    func fermion4BitMemoryBudget131K() {
        let budget64 = Inkling2FermionKVMemoryBudget.neutrino2Default
        let budget128 = Inkling2FermionKVMemoryBudget(groupSize: 128)
        let ctx131k = Inkling2FermionKVMemoryBudget.targetContextTokens

        #expect(budget64.bytesPerTokenPerLayer == 1152 && budget128.bytesPerTokenPerLayer == 1088)
        #expect(budget64.fp16BytesPerTokenPerLayer == 4096)
        #expect(budget64.compressionRatioVsFP16 > 3.5 && budget128.compressionRatioVsFP16 > 3.7)

        let total4Bit = budget64.totalRAMBytes(contextTokens: ctx131k, globalBits: 4, localBits: 4)
        let total4BitLocalFP8 = budget64.totalRAMBytes(contextTokens: ctx131k, globalBits: 4, localBits: 8)
        let totalFP8Global = budget64.totalRAMBytes(contextTokens: ctx131k, globalBits: 8, localBits: 8)
        let totalFP16Global = budget64.totalRAMBytes(contextTokens: ctx131k, globalBits: 16, localBits: 16)

        #expect(total4Bit == 6_097_066_368)
        #expect(budget64.fitsWithinBudget(contextTokens: ctx131k, globalBits: 4, localBits: 4))
        #expect(budget64.fitsWithinBudget(contextTokens: ctx131k, globalBits: 4, localBits: 8))
        #expect(total4BitLocalFP8 <= Inkling2FermionKVMemoryBudget.targetRAMBudgetBytes)
        #expect(!budget64.fitsWithinBudget(contextTokens: ctx131k, globalBits: 8, localBits: 8))
        #expect(!budget64.fitsWithinBudget(contextTokens: ctx131k, globalBits: 16, localBits: 16))
        #expect(totalFP8Global > Inkling2FermionKVMemoryBudget.targetRAMBudgetBytes && totalFP16Global > totalFP8Global)
        #expect(budget64.maxContextTokens(globalBits: 4, localBits: 4) >= ctx131k)
        #expect(budget128.maxContextTokens(globalBits: 4, localBits: 4) > budget64.maxContextTokens(globalBits: 4, localBits: 4))
    }
}
