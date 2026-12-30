import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Nano real routed expert reads", .serialized)
struct NemoChonkModelTests {
    private static let environment = ProcessInfo.processInfo.environment
    private static var path: String? {
        environment["BASALT_E2E"] == "1" ? environment["BASALT_E2E_NANO_STREAM_MODEL_PATH"] : nil
    }

    private typealias Stream = NemoChonkExpertStream

    @Test(.enabled(if: path != nil && environment["BASALT_E2E_NANO_STACKED_PATH"] != nil,
                   "Requires original and stacked Nano checkpoints"))
    func stackedRoutes() async throws {
        let original = try #require(Self.path)
        let stacked = try #require(Self.environment["BASALT_E2E_NANO_STACKED_PATH"])
        let log = try await ModelRunLog("nano-stacked", modelPath: stacked)
        defer { log.releaseGPU() }
        let reference = try LazyWeightStore(directory: URL(fileURLWithPath: original), maxTensorBytes: 1_610_612_736)
        defer { await withTaskCancellationShield { await reference.close() } }
        var stream = try Stream(directory: URL(fileURLWithPath: stacked), cacheBytes: 13 << 20)
        defer { stream.close() }
        let ids = [0, 31, 32, 511, 31]
        for group in NemoChonkExpertLayout.groups.sorted() {
            let index = try #require(Int(group.split(separator: ".")[1]))
            let layer: Stream.Layer = group == "mtp_layers.0" ? .mtp : .decoder(index)
            let selected = try await stream.select(layer, ids: ids)
            try #require(selected.map(\.id) == ids)
            try #require(selected.allSatisfy { $0.tensors.count == 4 })
            #expect(stream.bytesRead == 13_369_344)
            try await compare(selected, layer: layer, with: reference)
            let hits = try await stream.select(layer, ids: ids.reversed())
            #expect(hits.elementsEqual(selected.reversed()))
            #expect(stream.bytesRead == 0)
        }
        log.record("routes", "\(NemoChonkExpertLayout.groups.count) groups, original MXFP4 slice equality and cache reuse")
    }

    @Test(.enabled(if: path != nil, "Requires BASALT_E2E=1 and BASALT_E2E_NANO_STREAM_MODEL_PATH"))
    func expertRoutes() async throws {
        let path = try #require(Self.path)
        let log = try await ModelRunLog("nano-experts", modelPath: path, allowNanoExperts: true)
        defer { log.releaseGPU() }
        let directory = URL(fileURLWithPath: path)
        let source = try NemoChonkExpertSource(directory: directory)
        let bytes = source.layout == .pvMACaQ3 ? 2_762_240 : 3_342_336
        try await checkRoutes(directory, source: source, bytes: bytes, log: log)
        try await checkLayers(directory, bytes: bytes, log: log)
        if let sample = Self.environment["BASALT_E2E_NANO_MXFP4_SAMPLE"] {
            let raw = URL(fileURLWithPath: sample)
            let rawSource = try NemoChonkExpertSource(directory: raw, sample: .mxFP4)
            try await checkRoutes(raw, source: rawSource, bytes: 3_342_336, log: log)
            if source.layout == .pvMACaQ3 {
                try await checkProjections(source, original: rawSource, log: log)
            }
        }
    }

    private func checkRoutes(
        _ directory: URL, source: NemoChonkExpertSource, bytes: Int, log: ModelRunLog
    ) async throws {
        let reference = try LazyWeightStore(directory: directory, maxTensorBytes: 1_610_612_736)
        defer { await withTaskCancellationShield { await reference.close() } }
        var fresh = Stream(source: source, cacheBytes: 0)
        var window = Stream(source: source, cacheBytes: 10 * bytes)
        defer {
            fresh.close()
            window.close()
        }
        var fullTimes: [Duration] = []
        var hitTimes: [Duration] = []
        for step in 0..<32 {
            let ids = (0..<10).map { (2 * step + $0) % 12 }
            let start = ContinuousClock.now
            let selected = try await window.select(.decoder(12), ids: ids)
            let mid = ContinuousClock.now
            let baseline = try await fresh.select(.decoder(12), ids: ids)
            let end = ContinuousClock.now
            if step > 0 {
                hitTimes.append(mid - start)
                fullTimes.append(end - mid)
            }
            #expect(window.bytesRead == (step == 0 ? 10 : 2) * bytes)
            #expect(window.residentBytes == 10 * bytes)
            #expect(fresh.residentBytes == 0)
            #expect(fresh.bytesRead == 10 * bytes)
            try #require(selected.map(\.id) == ids)
            try #require(selected.elementsEqual(baseline))
            try await compare(selected, layer: .decoder(12), with: reference)
        }
        let median = hitTimes.count / 2
        log.record("routes", "\(window.encoding) 32 matches, 10 IDs, 8 shared, warm medians uncached \(fullTimes.sorted()[median]) \(fresh.bytesRead) bytes, cached \(hitTimes.sorted()[median]) \(window.bytesRead) bytes")
    }

    private func checkLayers(_ directory: URL, bytes: Int, log: ModelRunLog) async throws {
        let reference = try LazyWeightStore(directory: directory, maxTensorBytes: 1_610_612_736)
        defer { await withTaskCancellationShield { await reference.close() } }
        var stream = try Stream(directory: directory, cacheBytes: 3 * bytes)
        let ids = [31, 32, 511]
        for layer in [Stream.Layer.decoder(12), .mtp, .decoder(66), .decoder(12)] {
            let selected = try await stream.select(layer, ids: ids)
            try #require(selected.map(\.id) == ids)
            #expect(stream.bytesRead == bytes * 3)
            #expect(stream.residentBytes == bytes * 3)
            try await compare(selected, layer: layer, with: reference)
        }
        stream.close()
        #expect(stream.residentBytes == 0)
        log.record("layers", "12, MTP, 66, 12, ids 31 32 511, matches and eviction checked")
    }

    private func compare(
        _ experts: [Stream.Expert], layer: Stream.Layer, with reference: LazyWeightStore
    ) async throws {
        for expert in experts {
            for tensor in expert.tensors {
                try #require(tensor.name.hasPrefix("\(layer.path).experts.\(expert.id)."))
                let other = try await reference.loadSlice(tensor.name)
                try #require(tensor.name == other.name && tensor.dtype == other.dtype && tensor.shape == other.shape)
                let matches = tensor.data == other.data
                try #require(matches)
            }
        }
    }

    private func checkProjections(
        _ source: NemoChonkExpertSource, original: NemoChonkExpertSource, log: ModelRunLog
    ) async throws {
        var packed = Stream(source: source, cacheBytes: 0)
        var raw = Stream(source: original, cacheBytes: 0)
        defer {
            packed.close()
            raw.close()
        }
        for id in 0..<12 {
            let current = try await packed.select(.decoder(12), ids: [id])
            let reference = try await raw.select(.decoder(12), ids: [id])
            let pv = try #require(current.first)
            let mx = try #require(reference.first)
            try #require(pv.id == id && mx.id == id && pv.tensors.count == 8 && mx.tensors.count == 4)
            for projection in 0..<2 {
                try Self.compareProjection(pv, mx, index: projection, log: log)
            }
        }
    }

    private static func compareProjection(
        _ pv: Stream.Expert, _ mx: Stream.Expert, index: Int, log: ModelRunLog
    ) throws {
        let w = mx.tensors[2 * index]
        let scale = mx.tensors[2 * index + 1]
        let prefix = "layers.12.experts.\(pv.id).w\(index + 1)."
        try #require(w.name == prefix + "weight" && scale.name == prefix + "weight_scale")
        let raw = MLXArray(w.data, w.shape, dtype: w.dtype).view(dtype: .uint32)
        let scales = MLXArray(scale.data, scale.shape, dtype: scale.dtype)
        let original = dequantized(raw, scales: scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4, dtype: .float32)
        let tensors = pv.tensors[(4 * index)..<(4 * index + 4)]
        let names = ["weight", "scales", "biases", "pre_scale"].map { prefix + $0 }
        try #require(tensors.map(\.name) == names)
        let parts = tensors.map { MLXArray($0.data, $0.shape, dtype: $0.dtype) }
        let linear = MACaQQuantizedLinear(
            packed: .init(weight: parts[0], scales: parts[1], biases: parts[2]), bias: nil,
            preScale: parts[3], spec: .init(bits: 3, groupSize: 64, mode: .affine, hadamardBlock: 64))
        linear.train(false)
        let dense = linear.unrotatedDenseWeight()
        try #require(dense.shape == original.shape)
        let weightError = ModelOptConverterWiringTests.relativeRMSE(dense, original)
        try #require(weightError.isFinite && weightError > 0)
        let sqnr = -20 * log10(weightError)
        let single = try forwardError(linear, dense: dense, rows: 1)
        let batched = try forwardError(linear, dense: dense, rows: 8)
        log.record("projection", "\(prefix) weight_sqnr_db=\(sqnr) forward_nrmse_1=\(single) forward_nrmse_8=\(batched)")
        #expect(sqnr > 14)
        #expect(single < 0.02 && batched < 0.02)
    }

    private static func forwardError(
        _ linear: MACaQQuantizedLinear, dense: MLXArray, rows: Int
    ) throws -> Float {
        let columns = dense.dim(1)
        let values = (0..<(rows * columns)).map { Float(($0 * 37 + 13) % 257 - 128) / 128 }
        let x = MLXArray(values, [rows, columns]).asType(.bfloat16)
        let reference = matmul(x.asType(.float32), dense.T)
        let actual = linear(x)
        try #require(actual.shape == reference.shape)
        try #require(mean(square(reference)).item(Float.self) > 0)
        let error = ModelOptConverterWiringTests.relativeRMSE(actual, reference)
        try #require(error.isFinite)
        return error
    }
}
