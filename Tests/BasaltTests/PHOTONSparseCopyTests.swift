import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("PHOTON sparse copy checkpoint parity")
struct PHOTONSparseCopyTests {
    private static let extra = """
        "sparse_copy_bypass":{"enabled":true,"num_q_heads":4,"num_kv_heads":2,"head_dim":4,
        "conv_kernel":3,"block_size":2,"top_k_blocks":1,"local_window":2,"min_copy_distance":3,
        "use_rope":false,"has_sink":true,"per_head_gate":true,"train_dense_prob":0.5},
        """

    private static func makeModel(rotated: Bool = false) throws -> PHOTONModel {
        let config = rotated
            ? extra.replacingOccurrences(of: "\"use_rope\":false,\"has_sink\":true,\"per_head_gate\":true", with: "\"use_rope\":true")
            : extra
        let tiny = try TinyModel.make(.photon, adding: config)
        let model = try #require(tiny as? PHOTONModel)
        let bypass = try #require(model.sparseCopyBypass)
        try install(bypass)
        return model
    }

    private static func expectParity(_ actual: MLXArray, _ reference: MLXArray) throws {
        try #require(actual.shape == reference.shape)
        #expect(abs(actual - reference).max().item(Float.self) < 1e-4)
        #expect((actual.argMax(axis: -1) .== reference.argMax(axis: -1)).all().item(Bool.self))
    }

    @Test("Scalar gate, split-half RoPE and per-head sinks match v3 step_forward", arguments: [false, true])
    func referenceSteps(rotated: Bool) throws {
        let model = try Self.makeModel(rotated: rotated)
        let layer = try #require(model.sparseCopyBypass)
        let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened().filter { $0.0.hasPrefix("sparse_copy_bypass.") })
        try #require(weights.count == (rotated ? 9 : 10))
        #expect(weights["sparse_copy_bypass.gate_alpha"]?.shape == (rotated ? [] : [4]))
        #expect(weights["sparse_copy_bypass.k_conv.weight"]?.shape == [8, 3, 1])
        let hidden = Self.field([1, 13, 64], 6)
        let tokens = Self.field([1, 13, 64], 7)
        let all = layer.appending(tokens, to: nil)
        let result = layer(hidden, history: all)
        let expected = rotated ? Self.rotatedReference : Self.sinkReference
        let observed = result[0, 2..., ..<2]
        #expect(abs(observed - MLXArray(expected).reshaped(11, 2)).max().item(Float.self) < 1e-5)
        let prefix = result[0, ..<2, 0...]
        #expect((prefix .== hidden[0, ..<2, 0...]).all().item(Bool.self))
        var history: MLXArray?
        var outputs = [MLXArray]()
        for index in 0 ..< 13 {
            let span = index ..< (index + 1)
            let current = layer.appending(tokens[0..., span, 0...], to: history)
            outputs.append(layer(hidden[0..., span, 0...], history: current))
            history = current
        }
        try Self.expectParity(concatenated(outputs, axis: 1), result)
    }

    @Test("Streaming, cached level zero, single-step and vectorized logits agree")
    func endToEnd() throws {
        let model = try Self.makeModel()
        let tokens = (0 ..< 20).map { Int32(1 + $0 * 7) }
        let ids = MLXArray(tokens).reshaped(1, -1)
        let uncached = model.forward(ids, cache: nil, mode: .hierGen)
        let streaming = try model.newCache(parameters: nil)
        let grouped = model.forward(ids, cache: streaming, mode: .hierGen)
        try Self.expectParity(grouped, uncached)
        let levels = model.resolveLevelCaches(try model.newCache(parameters: nil))
        let rows = tokens.map { token in
            model.projectLogits(model.forwardSingleStepHidden(token: Int(token), caches: levels, mode: .hierGen))
        }
        try Self.expectParity(concatenated(rows, axis: 1), grouped)
        #expect(levels[0].sparseCopyHistory?.shape == [1, 20, 3, 8])
        #expect(levels[1].sparseCopyHistory == nil)
        let vector = try model.newCache(parameters: nil)
        var state = LMOutput.State()
        state[PHOTONModel.decodingModeStateKey] = .recGen
        let prep = try model.prepare(.init(text: .init(tokens: ids)), cache: vector, state: state, prefill: .init(stepSize: 4))
        guard case .logits(let last) = prep else {
            Issue.record("Missing PHOTON vectorized logits")
            return
        }
        try Self.expectParity(last.logits, grouped[0..., 19..., 0...])
        let layer = try #require(model.sparseCopyBypass)
        layer.update(parameters: ModuleParameters.unflattened([("gate_alpha", MLXArray.zeros([4]))]))
        let disabled = model.forward(ids, cache: nil, mode: .hierGen)
        #expect(abs(grouped - disabled).max().item(Float.self) > 1e-5)
    }

    @Test("Cache copy, rollback and import retain convolution history and reject invalid state")
    func historyLifecycle() throws {
        let model = try Self.makeModel()
        let levels = model.resolveLevelCaches(try model.newCache(parameters: nil))
        let first = levels[0]
        let ids = MLXArray((1 ... 9).map(Int32.init)).reshaped(1, 9)
        _ = model.forward(ids, cache: levels, mode: .hierGen)
        let snap = levels.captureSnapshot()
        let valid = try #require(first.sparseCopyHistory)
        let newCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        for (src, dst) in zip(levels, newCaches) {
            dst.metaState = src.metaState
            dst.state = src.state
        }
        let copy = try #require(first.copy() as? PHOTONLevelCache)
        try #require(copy.sparseCopyHistory?.shape == valid.shape)
        let tail = MLXArray([Int32(50), 8]).reshaped(1, 2)
        let expected = model.forward(tail, cache: levels, mode: .hierGen)
        try Self.expectParity(model.forward(tail, cache: newCaches, mode: .hierGen), expected)
        #expect(copy.sparseCopyHistory?.dim(1) == 9)
        try #require(levels.restore(from: snap))
        try #require(levels.trim(toTokenOffset: 8))
        #expect(first.sparseCopyHistory?.dim(1) == 8)
        let replay = model.forward(ids[0..., 8...], cache: levels, mode: .hierGen)
        #expect(replay.dim(1) == 1)
        try Self.expectParity(model.forward(tail, cache: levels, mode: .hierGen), expected)
        var bad = first.state
        try #require(!bad.isEmpty)
        bad[bad.count - 1] = valid
        copy.state = bad
        copy.metaState = first.metaState
        #expect(copy.offset == 9)
        #expect(copy.sparseCopyHistory?.dim(1) == 9)
        try #require(first.offset == 11)
        let shapes = [[1, 11, 3, 7], [1, 11, 2, 8], [2, 11, 3, 8], [1, 11, 24]]
        for shape in shapes {
            bad[bad.count - 1] = MLXArray.zeros(shape)
            copy.metaState = first.metaState
            copy.state = bad
            #expect(copy.offset == 9)
        }
        bad[bad.count - 1] = MLXArray.zeros([1, 11, 3, 8], dtype: .int32)
        copy.state = bad
        copy.metaState = first.metaState
        #expect(copy.offset == 9)
        try #require(levels.trim(toTokenOffset: 0))
        #expect(first.sparseCopyHistory == nil)
    }

    @Test("DFlash verifies the enriched hidden state and Weaver rejects branching before mutation")
    func verification() throws {
        let model = try Self.makeModel()
        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        let ids = MLXArray((1 ... 8).map(Int32.init)).reshaped(1, 8)
        let logits = model.forward(ids, cache: caches, mode: .hierGen)
        let top = logits[0, -1, 0...].argMax().item(Int.self)
        let tree = try DynamicTreeTopology.compile(parentOf: [-1], tokens: [top])
        #expect(throws: BasaltError.self) {
            _ = try model.verifyWeaverTree(topology: tree, caches: caches)
        }
        #expect(caches[0].offset == 8)
        let result = model.verifyDFlash4Chunk(draftTokens: [top], caches: caches, mode: .hierGen)
        #expect(result.acceptedDraftCount == 1)
        #expect(caches[0].offset == 9)
        #expect(caches[0].sparseCopyHistory?.dim(1) == 9)
    }

    @Test("Optional checkpoint spec round trips without affecting older models")
    func configuration() throws {
        let original = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        #expect(original.sparseCopyBypass == nil)
        let model = try Self.makeModel()
        let encoded = try JSONEncoder().encode(model.configuration)
        let decoded = try JSONDecoder().decode(PHOTONConfiguration.self, from: encoded)
        #expect(decoded.sparseCopyBypass == model.configuration.sparseCopyBypass)
        let config = try #require(decoded.sparseCopyBypass)
        #expect(config.trainDenseProbability == 0.5)
        #expect(config.minimumDistance == 3)
        let previous = PHOTONLevelCache(configuration: original.configuration, levelIndex: 0)
        let active = PHOTONLevelCache(configuration: decoded, levelIndex: 0)
        #expect(previous.slots.count + 1 == active.slots.count)
        #expect(!active.canRestore(from: previous.captureSnapshot()))
    }

    @Test("Invalid checkpoints are rejected before creating MLX weights", arguments: [
        "\"num_kv_heads\":0", "\"num_kv_heads\":3", "\"conv_kernel\":0",
        "\"head_dim\":3", "\"block_size\":0", "\"min_copy_distance\":-1", "\"local_window\":-1",
        "\"top_k_blocks\":9223372036854775807",
    ])
    func invalidConfiguration(field: String) {
        let body = "{\"enabled\":true,\(field)}"
        #expect(throws: BasaltError.self) {
            _ = try JSONDecoder().decode(PHOTONSparseCopySpec.self, from: Data(body.utf8))
        }
    }
}

extension PHOTONSparseCopyTests {
    private static let sinkReference: [Float] = [
        -0.40213877, 0.12383854, -0.01205785, 0.28956276, -0.15928471, -0.05406419,
        0.26090303, -0.22380662, -0.27790856, -0.20152763, -0.11517147, -0.12742853,
        0.17126448, -0.27878639, 0.27286634, 0.39867109, -0.37260100, 0.21331394,
        0.25030529, -0.05245664, 0.19959018, 0.14454019,
    ]

    private static let rotatedReference: [Float] = [
        -0.37477928, -0.01626022, 0.00855599, 0.25423792, -0.02520892, -0.04768511,
        0.36396146, -0.06916658, -0.48325771, -0.23334341, -0.14931265, -0.14011276,
        0.26347992, -0.20352957, 0.34051669, 0.32369700, -0.41493675, 0.19415005,
        0.20014866, -0.03814387, 0.22323160, 0.05937470,
    ]

    @Test("BF16 rounds each convolution product before scoring closed blocks")
    func roundedProducts() throws {
        let config = """
            "sparse_copy_bypass":{"enabled":true,"num_q_heads":4,"num_kv_heads":2,"head_dim":64,
            "conv_kernel":4,"block_size":8,"top_k_blocks":16,"local_window":32,"min_copy_distance":4,
            "use_rope":false,"has_sink":true,"per_head_gate":true},
            """
        let model = try #require(try TinyModel.make(.photon, adding: config) as? PHOTONModel)
        let layer = try #require(model.sparseCopyBypass)
        try Self.install(layer, dtype: .bfloat16)
        let hidden = Self.field([2, 161, 64], 6).asType(.bfloat16)
        let tokens = Self.field([2, 161, 64], 7).asType(.bfloat16)
        let history = layer.appending(tokens, to: nil)
        let result = layer(hidden, history: history)
        let expected: [Int32] = [
            12, 3, 21, 14, 3, 61, 9, 38, 25, 9, 53, 21, 3, 61, 53, 14,
            9, 20, 38, 32, 62, 23, 3, 3, 14, 5, 14, 39, 14, 28, 28, 16,
        ]
        let reference: [Float] = [
            0.07714844, 0.10839844, -0.03173828, 0.22753906, -0.359375, 0.078125, -0.1796875, 0.310546875,
        ]
        let tied = result[0, 11].asType(.float32).asArray(Float.self)
        try #require(tied.count == 64)
        #expect(tied[9] == 0.6171875 && tied[61] == 0.6171875)
        #expect(result[0, 11].argMax().item(Int.self) == 9)
        #expect(result[0, 129...].argMax(axis: -1).asArray(Int32.self) == expected)
        let selected = result[0, 158, ..<8].asType(.float32)
        #expect(abs(selected - MLXArray(reference)).max().item(Float.self) < 0.004)
        let previous = layer.appending(tokens[0..., ..<158], to: nil)
        let prefix = layer.appending(tokens[0..., 158 ..< 159], to: previous)
        let single = layer(hidden[0..., 158 ..< 159], history: prefix)
        #expect((single.argMax(axis: -1) .== result[0..., 158 ..< 159].argMax(axis: -1)).all().item(Bool.self))
    }

    private static func field(_ shape: [Int], _ seed: Int) -> MLXArray {
        var values = [Float]()
        for i in 0 ..< shape.reduce(1, *) {
            let code = i * 13 + (i / 5) * 7 + seed * 23 + (i * i) % 97
            values.append(Float(code % 43 - 21) / 64)
        }
        return MLXArray(values).reshaped(shape)
    }

    private static func install(_ module: PHOTONSparseCopyBypass, dtype: DType = .float32) throws {
        let weights = ["q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "k_conv.weight"]
        let parameters = module.parameters().flattened().map { key, initial -> (String, MLXArray) in
            if let seed = weights.firstIndex(of: key) {
                return (key, field(initial.shape, seed + 1).asType(dtype))
            }
            if key == "gate_alpha" {
                let gate = MLXArray([Float(0.875), -0.5, 0.25, 0.375])
                return (key, module.spec.perHeadGate ? gate : MLXArray(Float(0.5)))
            }
            if key == "sink_logit" { return (key, MLXArray([Float(1), -0.25, 2, 0.5])) }
            return (key, MLXArray.ones(initial.shape, dtype: dtype))
        }
        try module.update(parameters: ModuleParameters.unflattened(parameters), verify: .all)
    }
}
