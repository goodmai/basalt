import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum ClusteredHeadFixture {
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

    static func topics(_ count: Int, dimensions: Int, rng: inout SplitMix64) -> [[Float]] {
        var topics: [[Float]] = []
        for _ in 0 ..< count {
            var center: [Float] = []
            for _ in 0 ..< dimensions { center.append(normal(&rng)) }
            topics.append(unit(center))
        }
        return topics
    }

    static func vocabulary(topics: [[Float]], perTopic: Int, normSpread: Float, rng: inout SplitMix64) -> MLXArray {
        let dimensions = topics[0].count
        let spread = 0.5 / Float(dimensions).squareRoot()
        var values: [Float] = []
        values.reserveCapacity(topics.count * perTopic * dimensions)
        for center in topics {
            for _ in 0 ..< perTopic {
                var direction: [Float] = []
                for value in center { direction.append(value + spread * normal(&rng)) }
                let norm = Float(exp(Double(normSpread) * Double(normal(&rng))))
                values.append(contentsOf: unit(direction).map { $0 * norm })
            }
        }
        return MLXArray(values, [topics.count * perTopic, dimensions])
    }

    static func queries(topics: [[Float]], count: Int, rng: inout SplitMix64) -> [MLXArray] {
        var queries: [MLXArray] = []
        for index in 0 ..< count {
            let center = topics[index % topics.count]
            let spread = 1 / Float(center.count).squareRoot()
            var values: [Float] = []
            for value in center { values.append(4 * value + spread * normal(&rng)) }
            queries.append(MLXArray(values, [1, center.count]))
        }
        return queries
    }

    static func assignments(_ layout: ClusteredVocabularyLayout) -> [Int32] {
        var result = [Int32](repeating: -1, count: layout.order.count)
        for cluster in 0 ..< layout.clusters {
            for token in layout.order[layout.offsets[cluster] ..< layout.offsets[cluster + 1]] { result[Int(token)] = Int32(cluster) }
        }
        return result
    }
}

@Suite("Clustered output head for draft tokens: e-means clusters of the output rows, exact logits only inside the top slots (#937)", .serialized)
struct ClusteredOutputHeadTests {
    enum HeadKind: String, CaseIterable, Sendable {
        case dense
        case affine4Bit
        case nvfp4GlobalScale
        case tiedDense
        case tiedAffine4Bit
    }

    static func head(_ kind: HeadKind, rows: MLXArray) -> (project: (MLXArray) -> MLXArray, weight: ClusteredHeadWeight?) {
        let filler = Embedding(embeddingCount: 2, dimensions: rows.dim(1))
        let linear: Linear
        switch kind {
        case .dense:
            linear = Linear(weight: rows, bias: nil)
        case .affine4Bit:
            linear = QuantizedLinear(weight: rows, bias: nil, groupSize: 64, bits: 4)
        case .nvfp4GlobalScale:
            let globalScale = MLXArray(Float(448 * 6) / rows.abs().max().item(Float.self))
            linear = QuantizedLinear(weight: rows, bias: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: globalScale)
        case .tiedDense, .tiedAffine4Bit:
            let table: Embedding = kind == .tiedDense ? Embedding(weight: rows) : QuantizedEmbedding(weight: rows, groupSize: 64, bits: 4)
            return ({ table.asLinear($0) }, ClusteredHeadWeight(head: nil, embedding: table))
        }
        return ({ linear($0) }, ClusteredHeadWeight(head: linear, embedding: filler))
    }

    @Test("The layout groups token ids by cluster in ascending order, and a cluster wider than the mean size spans several slots padded with -1")
    func layoutGroupsTokensIntoPaddedSlots() {
        let layout = ClusteredVocabularyLayout(assignments: [2, 0, 2, 1, 0, 2, 2], clusters: 4)
        #expect(layout.order == [1, 4, 3, 0, 2, 5, 6])
        #expect(layout.offsets == [0, 2, 3, 7, 7])
        #expect(layout.slotWidth == 2)
        let slots = layout.slots()
        #expect(slots.cluster == [0, 1, 2, 2])
        #expect(slots.tokens == [1, 4, 3, -1, 0, 2, 5, 6])
        #expect(slots.within == [0, 0, 0, 1])
        #expect(slots.perCluster == [1, 1, 2, 0])
        #expect(ClusteredHeadFixture.assignments(layout) == [2, 0, 2, 1, 0, 2, 2])
    }

    @Test("Probing every slot scores every token exactly once and reproduces the module's own forward logits and argmax, for a plain, 4-bit affine and nvfp4 head and a tied plain and 4-bit embedding", arguments: HeadKind.allCases)
    func allSlotsReproduceTheFullHead(kind: HeadKind) throws {
        var rng = SplitMix64(seed: 11)
        let topics = ClusteredHeadFixture.topics(8, dimensions: 128, rng: &rng)
        let rows = ClusteredHeadFixture.vocabulary(topics: topics, perTopic: 60, normSpread: 0.25, rng: &rng)
        let output = Self.head(kind, rows: rows)
        let weight = try #require(output.weight)
        #expect((weight.scales == nil) == (kind == .dense || kind == .tiedDense))
        #expect((weight.globalScale == nil) == (kind != .nvfp4GlobalScale))
        var head = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16))
        head.probes = head.slotCount
        for query in ClusteredHeadFixture.queries(topics: topics, count: 4, rng: &rng) {
            let full = output.project(query).reshaped(-1).asType(.float32)
            let (tokens, logits) = head.candidates(query)
            let ids = tokens.asArray(Int32.self)
            let values = logits.asArray(Float.self)
            let reference = full.asArray(Float.self)
            let scale = reference.map { abs($0) }.max() ?? 1
            let valid = ids.indices.filter { ids[$0] >= 0 }
            #expect(valid.map { ids[$0] }.sorted() == Array(0 ..< Int32(rows.dim(0))))
            #expect(ids.indices.filter { ids[$0] < 0 }.allSatisfy { values[$0] == -Float.infinity })
            #expect(valid.allSatisfy { abs(values[$0] - reference[Int(ids[$0])]) <= 1e-4 * scale })
            #expect(head.argMax(query).item(Int32.self) == Int32(full.argMax().item(UInt32.self)))
        }
    }

    @Test("A cluster nearly three slots wide is probed whole: a budget of its slot count scores every member, a smaller budget takes its first slots in order, and whole clusters counts only clusters fully inside the budget")
    func probesTakeWholeClustersInSlotOrder() {
        let assignments = (0 ..< 40).map { Int32($0 % 10 < 7 ? 0 : $0 % 10 - 6) }
        let layout = ClusteredVocabularyLayout(assignments: assignments, clusters: 4)
        #expect(layout.slotWidth == 10)
        let rows = MLXArray((0 ..< 160).map { Float(($0 * 37) % 23) / 23 - 0.5 }, [40, 4])
        let centroids = MLXArray([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] as [Float], [4, 4])
        var head = ClusteredOutputHead(weight: ClusteredHeadWeight(dense: rows), centroids: centroids, layout: layout, probes: 3)
        #expect(head.slotCount == 6)
        let query = MLXArray([4, 3, 2, 1] as [Float], [1, 4])
        let reference = matmul(query, rows.T).reshaped(-1).asArray(Float.self)
        for (probes, members, whole) in [(2, 20, 0), (3, 28, 1), (4, 32, 2), (6, 40, 4)] {
            head.probes = probes
            let (tokens, logits) = head.candidates(query)
            let ids = tokens.asArray(Int32.self)
            let values = logits.asArray(Float.self)
            let valid = ids.indices.filter { ids[$0] >= 0 }
            #expect(valid.map { ids[$0] }.sorted() == layout.order[0 ..< members].sorted(), "probes \(probes)")
            #expect(valid.allSatisfy { abs(values[$0] - reference[Int(ids[$0])]) <= 1e-5 })
            #expect(head.probedSlots(query).wholeClusters.item(Int.self) == whole, "probes \(probes)")
        }
    }

    @Test("Heads whose forward transforms the input before the matmul are refused, and the small-M kernel head, whose forward is the stock matmul, is accepted")
    func onlyStockForwardHeadsAreAccepted() throws {
        let values: [Float] = (0 ..< 1024).map { (index: Int) -> Float in Float((index * 37) % 23) / 23 - 0.5 }
        let rows = MLXArray(values, [16, 64])
        let filler = Embedding(embeddingCount: 2, dimensions: 64)
        let rotation = try #require(SignedBlockHadamard(blockSize: 32, width: 64))
        let quantization = PrismHadamardManifest.Quantization(groupSize: 32, bits: 4, mode: nil)
        let hadamard = HadamardQuantizedLinear(replacing: Linear(weight: rows, bias: nil), quantization: quantization, rotation: rotation)
        let hadamardTable = HadamardQuantizedEmbedding(replacing: Embedding(weight: rows), quantization: quantization, rotation: rotation)
        let smallM = SmallMQuantizedLinear(replacing: QuantizedLinear(weight: rows, bias: nil, groupSize: 32, bits: 4))
        #expect(ClusteredHeadWeight(head: hadamard, embedding: filler) == nil)
        #expect(ClusteredHeadWeight(head: nil, embedding: hadamardTable) == nil)
        #expect(ClusteredHeadWeight(head: Linear(weight: rows, bias: MLXArray.zeros([16])), embedding: filler) == nil)
        #expect(ClusteredHeadWeight(head: smallM, embedding: filler) != nil)
    }

    @Test("With the default 32 probes over 512 clusters (1024 of 16384 tokens scored), the clustered argmax equals the exact argmax for at least 95% of topic queries")
    func defaultSettingsRecallTheExactArgmax() throws {
        var rng = SplitMix64(seed: 23)
        let topics = ClusteredHeadFixture.topics(64, dimensions: 64, rng: &rng)
        let rows = ClusteredHeadFixture.vocabulary(topics: topics, perTopic: 256, normSpread: 0.25, rng: &rng)
        let head = try ClusteredOutputHead.build(ClusteredHeadWeight(dense: rows), config: ClusteredHeadConfig(clusters: 512))
        #expect(head.layout.slotWidth == 32)
        let queries = ClusteredHeadFixture.queries(topics: topics, count: 128, rng: &rng)
        let hits = queries.filter { query in
            head.argMax(query).item(Int32.self) == Int32(matmul(query, rows.T).argMax().item(UInt32.self))
        }.count
        #expect(Double(hits) / Double(queries.count) >= 0.95, "recall \(hits) of \(queries.count)")
    }

    @Test("Dequantizing and assigning a 4-bit head in chunks of 7 rows gives the same token order and centroids as one chunk, for every reduction", arguments: ClusteredHeadReduction.allCases)
    func chunkedBuildMatchesOneChunk(reduction: ClusteredHeadReduction) throws {
        var rng = SplitMix64(seed: 5)
        let topics = ClusteredHeadFixture.topics(6, dimensions: 32, rng: &rng)
        let rows = ClusteredHeadFixture.vocabulary(topics: topics, perTopic: 50, normSpread: 0.25, rng: &rng)
        let linear = QuantizedLinear(weight: rows, bias: nil, groupSize: 32, bits: 4)
        let weight = try #require(ClusteredHeadWeight(head: linear, embedding: Embedding(embeddingCount: 2, dimensions: 32)))
        let chunked = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 12, reduction: reduction, chunkRows: 7))
        let whole = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 12, reduction: reduction, chunkRows: rows.dim(0)))
        #expect(chunked.layout == whole.layout)
        #expect(chunked.centroids.allClose(whole.centroids, rtol: 1e-5, atol: 1e-5).item(Bool.self))
    }

    @Test("Clustering raw rows estimates each token's logit by its cluster score with a lower mean squared error over random queries than clustering normalized rows, when row norms spread")
    func rawRowsEstimateLogitsBetterThanNormalizedRows() throws {
        var rng = SplitMix64(seed: 31)
        let topics = ClusteredHeadFixture.topics(32, dimensions: 32, rng: &rng)
        let rows = ClusteredHeadFixture.vocabulary(topics: topics, perTopic: 128, normSpread: 0.6, rng: &rng)
        var values: [Float] = []
        for _ in 0 ..< 64 * 32 { values.append(ClusteredHeadFixture.normal(&rng)) }
        let queries = MLXArray(values, [64, 32])
        var errors: [Float] = []
        for reduction in [ClusteredHeadReduction.rawRows, .normalizedRows] {
            let head = try ClusteredOutputHead.build(ClusteredHeadWeight(dense: rows), config: ClusteredHeadConfig(clusters: 128, reduction: reduction))
            let members = head.centroids.take(MLXArray(ClusteredHeadFixture.assignments(head.layout)), axis: 0)
            errors.append((matmul(queries, rows.T) - matmul(queries, members.T)).square().mean().item(Float.self))
        }
        #expect(errors[0] < errors[1], "raw \(errors[0]) normalized \(errors[1])")
    }
}
