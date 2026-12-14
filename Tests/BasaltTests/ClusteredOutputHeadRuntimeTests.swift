import ArgumentParser
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private enum RuntimeFixture {
    static func normal(_ rng: inout SplitMix64) -> Float {
        let scale = 1.0 / Double(1 << 53)
        let u1 = max(1e-12, Double(rng.next() >> 11) * scale)
        let u2 = Double(rng.next() >> 11) * scale
        return Float(sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2))
    }

    static func unit(_ values: [Float]) -> [Float] {
        let norm = max(1e-12, values.reduce(0) { $0 + $1 * $1 }.squareRoot())
        return values.map { $0 / norm }
    }

    static func clusteredWeights(
        clusters: Int,
        perCluster: Int,
        dimensions: Int,
        seed: UInt64
    ) -> (weights: MLXArray, queries: MLXArray) {
        var rng = SplitMix64(seed: seed)
        var centers: [[Float]] = []
        for _ in 0 ..< clusters {
            centers.append(unit((0 ..< dimensions).map { _ in normal(&rng) }))
        }
        let spread = 0.25 / Float(dimensions).squareRoot()
        var rows: [Float] = []
        rows.reserveCapacity(clusters * perCluster * dimensions)
        for center in centers {
            for _ in 0 ..< perCluster {
                let perturbed = center.map { $0 + spread * normal(&rng) }
                rows.append(contentsOf: unit(perturbed).map { $0 * 2.0 })
            }
        }
        var queryValues: [Float] = []
        let queryCount = min(clusters, 8)
        queryValues.reserveCapacity(queryCount * dimensions)
        for index in 0 ..< queryCount {
            let center = centers[index]
            queryValues.append(contentsOf: center.map { 3.0 * $0 + spread * normal(&rng) })
        }
        return (
            MLXArray(rows, [clusters * perCluster, dimensions]),
            MLXArray(queryValues, [queryCount, dimensions])
        )
    }
}

@Suite("Clustered output head runtime spec, CLI options, and dense logit/top-k parity", .serialized)
struct ClusteredOutputHeadRuntimeTests {
    @Test("ClusteredHeadRuntimeSpec encodes, decodes, canonicalizes reductions, and validates cluster/probe bounds")
    func specSerializationAndValidation() throws {
        let spec = ClusteredHeadRuntimeSpec(
            enabled: true,
            clusters: 64,
            probes: 8,
            reduction: "ipa",
            vocabThreshold: 16_384
        )
        let data = try JSONEncoder().encode(spec)
        let decoded = try JSONDecoder().decode(ClusteredHeadRuntimeSpec.self, from: data)
        #expect(decoded == spec)
        #expect(decoded.hashValue == spec.hashValue)
        #expect(ClusteredHeadRuntimeSpec.disabled.enabled == false)
        #expect(ClusteredHeadRuntimeSpec.disabled.summaryDescription == "disabled")

        let partial = try JSONDecoder().decode(ClusteredHeadRuntimeSpec.self, from: Data("{\"enabled\":true}".utf8))
        #expect(partial == ClusteredHeadRuntimeSpec(enabled: true))

        for (raw, expected) in [
            ("raw", "raw"), ("rawRows", "raw"),
            ("normalized", "normalized"), ("normalizedRows", "normalized"),
            ("IPA", "ipa"), ("innerProductAugmented", "ipa"),
        ] {
            let validated = try ClusteredHeadRuntimeSpec(enabled: true, clusters: 16, probes: 4, reduction: raw).validated()
            #expect(validated.reduction == expected)
        }

        for invalid in [
            ClusteredHeadRuntimeSpec(enabled: true, clusters: 0, probes: 1),
            ClusteredHeadRuntimeSpec(enabled: true, clusters: -4, probes: 1),
            ClusteredHeadRuntimeSpec(enabled: true, clusters: 8, probes: 0),
            ClusteredHeadRuntimeSpec(enabled: true, clusters: 8, probes: 9),
            ClusteredHeadRuntimeSpec(enabled: true, clusters: 8, probes: 4, vocabThreshold: -1),
            ClusteredHeadRuntimeSpec(enabled: true, clusters: 8, probes: 4, reduction: "cosine"),
        ] {
            #expect(throws: BasaltError.self) {
                _ = try invalid.validated()
            }
        }
    }

    @Test("ClusteredHeadOptions and ServeCommand parse flags, configure EngineConfiguration, emit banner, and keep --help intact")
    func cliOptionsParsingValidationAndConfiguration() async throws {
        let help = ServeCommand.helpMessage()
        #expect(help.contains("--clustered-head-clusters"))
        #expect(help.contains("--clustered-head-probes"))
        #expect(help.contains("--clustered-head-reduction"))

        let plain = try ServeCommand.parse([])
        #expect(plain.clusteredHead.isEnabled == false)
        #expect(plain.clusteredHead.runtimeSpec() == .disabled)
        #expect(plain.clusteredHead.startupBanner == nil)
        #expect(try await plain.makeEngine().configuration.clusteredHead == .disabled)

        let configured = try ServeCommand.parse([
            "--clustered-head-clusters", "64",
            "--clustered-head-probes", "8",
            "--clustered-head-reduction", "ipa",
            "--clustered-head-vocab-threshold", "1024",
        ])
        let expected = ClusteredHeadRuntimeSpec(enabled: true, clusters: 64, probes: 8, reduction: "ipa", vocabThreshold: 1024)
        #expect(configured.clusteredHead.isEnabled)
        #expect(configured.clusteredHead.runtimeSpec() == expected)
        #expect(configured.clusteredHead.startupBanner == "Clustered output head: clusters=64, probes=8, reduction=ipa, vocabThreshold=1024")
        #expect(try await configured.makeEngine().configuration.clusteredHead == expected)

        let autoClampedProbes = try ClusteredHeadOptions.parse(["--clustered-head-clusters", "12"])
        #expect(autoClampedProbes.runtimeSpec().probes == 12)

        for badArguments in [
            ["--clustered-head-clusters", "0"],
            ["--clustered-head-clusters", "-2"],
            ["--clustered-head-clusters", "8", "--clustered-head-probes", "9"],
            ["--clustered-head-probes", "0"],
            ["--clustered-head-reduction", "cosine"],
            ["--clustered-head-vocab-threshold", "-1"],
        ] {
            #expect(throws: (any Error).self) {
                _ = try ClusteredHeadOptions.parse(badArguments)
            }
            #expect(throws: (any Error).self) {
                _ = try ServeCommand.parse(badArguments)
            }
        }
    }

    @Test("ClusteredOutputHeadRuntime builds over dense, 4-bit quantized, and tied embedding weights with exact argmax/top-k/log-prob parity", arguments: ["raw", "normalized", "ipa"])
    func runtimeBuildAndFullSlotParity(reduction: String) throws {
        let (weights, queries) = RuntimeFixture.clusteredWeights(clusters: 8, perCluster: 16, dimensions: 32, seed: 42)
        let spec = ClusteredHeadRuntimeSpec(enabled: true, clusters: 8, probes: 8, reduction: reduction, vocabThreshold: 16)

        var denseRuntime = try ClusteredOutputHeadRuntime.build(spec: spec, weight: weights, seed: 7)
        denseRuntime.probes = denseRuntime.slotCount
        #expect(denseRuntime.report.attached)
        #expect(denseRuntime.report.vocabSize == 128)
        #expect(denseRuntime.report.hiddenDimensions == 32)
        #expect(denseRuntime.report.clusters == 8)
        #expect(denseRuntime.report.reduction == reduction)
        #expect(denseRuntime.report.quantized == false)

        let denseLogits = matmul(queries, weights.T)
        let denseConsistency = try denseRuntime.validateConsistency(hiddenStates: queries, denseLogits: denseLogits, topK: 8)
        #expect(denseConsistency.allArgMaxMatched)
        #expect(denseConsistency.allTopKMatched)
        #expect(denseConsistency.top1Recall == 1.0)
        #expect(denseConsistency.topKRecall == 1.0)
        #expect(denseConsistency.maxCandidateLogitDelta < 1e-4)
        #expect(denseConsistency.maxCandidateLogProbDelta < 1e-4)
        #expect(denseConsistency.maxFullLogProbDelta < 1e-4)

        let firstRow = queries[0 ..< 1]
        let topK = denseRuntime.topK(firstRow, k: 4)
        #expect(topK.tokens.count == 4)
        #expect(topK.tokens[0] == denseRuntime.argMax(firstRow).item(Int32.self))
        let sparseLogProbs = denseRuntime.sparseLogProbs(queries)
        let denseLogProbs = MLXNN.logSoftmax(denseLogits.asType(.float32), axis: -1)
        #expect(sparseLogProbs.allClose(denseLogProbs, rtol: 1e-4, atol: 1e-4).item(Bool.self))

        let quantizedLinear = QuantizedLinear(weight: weights, bias: nil, groupSize: 32, bits: 4)
        var quantizedRuntime = try ClusteredOutputHeadRuntime.build(spec: spec, head: quantizedLinear, headPath: "lm_head", seed: 7)
        quantizedRuntime.probes = quantizedRuntime.slotCount
        #expect(quantizedRuntime.report.quantized)
        #expect(quantizedRuntime.report.headPath == "lm_head")
        let quantizedConsistency = try quantizedRuntime.validateConsistency(hiddenStates: queries, denseHead: quantizedLinear, topK: 8)
        #expect(quantizedConsistency.allArgMaxMatched)
        #expect(quantizedConsistency.topKRecall == 1.0)
        #expect(quantizedConsistency.maxCandidateLogitDelta < 1e-3)
        #expect(quantizedConsistency.maxCandidateLogProbDelta < 1e-3)

        let tiedEmbedding = Embedding(weight: weights)
        var tiedRuntime = try ClusteredOutputHeadRuntime.build(spec: spec, head: nil, embedding: tiedEmbedding, headPath: "model.embed_tokens", seed: 7)
        tiedRuntime.probes = tiedRuntime.slotCount
        let tiedConsistency = try tiedRuntime.validateConsistency(hiddenStates: queries, embedding: tiedEmbedding, topK: 8)
        #expect(tiedConsistency.allArgMaxMatched)
        #expect(tiedConsistency.allTopKMatched)
        #expect(tiedConsistency.maxCandidateLogProbDelta < 1e-4)
    }

    @Test("Partial probing preserves exact candidate logit/log-prob consistency and high top-k recall")
    func partialProbingConsistencyAndRecall() throws {
        let (weights, queries) = RuntimeFixture.clusteredWeights(clusters: 16, perCluster: 16, dimensions: 32, seed: 99)
        let spec = ClusteredHeadRuntimeSpec(enabled: true, clusters: 16, probes: 4, reduction: "raw", vocabThreshold: 16)
        let runtime = try ClusteredOutputHeadRuntime.build(spec: spec, weight: weights, seed: 11)
        let denseLogits = matmul(queries, weights.T)
        let consistency = try runtime.validateConsistency(hiddenStates: queries, denseLogits: denseLogits, topK: 8)
        #expect(consistency.rowsEvaluated == queries.dim(0))
        #expect(consistency.top1Recall >= 0.9)
        #expect(consistency.topKRecall >= 0.85)
        #expect(consistency.maxCandidateLogitDelta < 1e-4)
        #expect(consistency.maxCandidateLogProbDelta < 1e-4)
    }

    @Test("ClusteredOutputHeadRuntime.attach enforces disabled/threshold/cluster guards and wraps tiny MTP drafter losslessly")
    func runtimeAttachmentGuardsAndLosslessDrafting() throws {
        let target = try TinyModel.make(.qwen35)
        let configuration = try JSONDecoder.json5().decode(Qwen35TextConfiguration.self, from: Data(TinyModel.Family.qwen35.config.utf8))
        let baseDrafter = withRandomState(MLXRandom.RandomState(seed: 7)) { Qwen35MTPDraftModel(configuration) }
        eval(baseDrafter)
        let greedy = GreedyDraftingMTPDrafter(baseDrafter)
        let resolved = try #require(ResolvedOutputHead.resolve(in: target as Module))
        let vocab = try #require(resolved.weight).rows

        let disabled = ClusteredOutputHeadRuntime.attach(to: greedy, target: target, spec: .disabled)
        #expect(disabled.report.attached == false)
        #expect(disabled.report.reason?.contains("disabled") == true)

        let belowThreshold = ClusteredOutputHeadRuntime.attach(
            to: greedy,
            target: target,
            spec: ClusteredHeadRuntimeSpec(enabled: true, clusters: 8, probes: 2, vocabThreshold: vocab + 1)
        )
        #expect(belowThreshold.report.attached == false)
        #expect(belowThreshold.report.reason?.contains("vocabThreshold") == true)

        let tooManyClusters = ClusteredOutputHeadRuntime.attach(
            to: greedy,
            target: target,
            spec: ClusteredHeadRuntimeSpec(enabled: true, clusters: vocab + 1, probes: 2, vocabThreshold: 1)
        )
        #expect(tooManyClusters.report.attached == false)
        #expect(tooManyClusters.report.reason?.contains("exceeds vocabulary size") == true)

        let attached = ClusteredOutputHeadRuntime.attach(
            to: greedy,
            target: target,
            spec: ClusteredHeadRuntimeSpec(enabled: true, clusters: 16, probes: 2, reduction: "raw", vocabThreshold: 1),
            seed: 3
        )
        #expect(attached.report.attached)
        #expect(attached.report.vocabSize == vocab)
        #expect(attached.report.clusters == 16)
        #expect(attached.report.probes == 2)
        #expect(attached.report.slotCount >= 16)

        let prompt = LMInput(tokens: MLXArray([5, 9, 5, 9, 5, 9, 5].map(Int32.init)))
        let parameters = GenerateParameters(maxTokens: 12, temperature: 0, seed: 19)
        let plain = Array(IteratorSequence(try TokenIterator(input: prompt, model: target, parameters: parameters)))
        var iterator = try MTPSpeculativeTokenIterator(
            input: prompt, mainModel: target, drafter: attached.drafter, parameters: parameters, blockSize: 4)
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        expectTokenSequence(tokens, plain)
        #expect(iterator.proposedCount > 0)
    }
}
