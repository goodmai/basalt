import BasaltCore
import Foundation
import Testing

@Suite("Alderson Stage 1 prefilter validation")
struct AldersonPrefilterValidationTests {
    private func binary(weight: Float16 = -2, threshold: Float = 0.5) -> Data {
        var data = Data("ALPF".utf8)
        for word in [UInt32(1), Float(1).bitPattern, threshold.bitPattern] {
            var value = word.littleEndian
            data.append(Data(bytes: &value, count: 4))
        }
        var bits = weight.bitPattern.littleEndian
        data.append(Data(bytes: &bits, count: 2))
        return data
    }

    @Test(arguments: [Float.nan, .infinity, -.infinity])
    func nonfiniteInputs(value: Float) throws {
        #expect(throws: BasaltError.self) {
            _ = try AldersonStage1PrefilterCore(dim: 2, bias: 0, safeThreshold: 0, weights: [1, value])
        }
        #expect(throws: BasaltError.self) {
            _ = try AldersonStage1PrefilterCore.parse(binary(weight: Float16(value)))
        }
        #expect(throws: BasaltError.self) {
            _ = try AldersonStage1PrefilterCore.parse(binary(threshold: value), overrideSafeThreshold: 0)
        }
        #expect(throws: BasaltError.self) {
            _ = try AldersonStage1PrefilterCore.parse(binary(), overrideSafeThreshold: value)
        }
        #expect(throws: BasaltError.self) {
            _ = try AldersonStage1PrefilterCore(dim: 1, bias: value, safeThreshold: 0, weights: [1])
        }
        let filter = try AldersonStage1PrefilterCore.parse(binary())
        #expect(!filter.isSafeBypass(value))
    }

    @Test
    func slicedBinary() throws {
        let data = Data([0, 0, 0]) + binary()
        let slice = data.dropFirst(3)
        try #require(slice.startIndex == 3)
        let filter = try AldersonStage1PrefilterCore.parse(slice, overrideSafeThreshold: 0.25)
        let expected = try AldersonStage1PrefilterCore(dim: 1, bias: 1, safeThreshold: 0.25, weights: [-2])
        #expect(filter == expected)
        #expect(filter.isSafeBypass(0.25))
        #expect(!filter.isSafeBypass(Float(0.25).nextUp))
        #expect(throws: BasaltError.self) { _ = try AldersonStage1PrefilterCore.parse(slice.dropLast()) }
        #expect(throws: BasaltError.self) { _ = try AldersonStage1PrefilterCore.parse(data.dropFirst(2)) }
    }

    @Test
    func boundedFile() throws {
        let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        try binary().write(to: url)
        let filter = try AldersonStage1PrefilterCore.load(from: url)
        #expect(filter.weights == [-2])
        let handle = try FileHandle(forWritingTo: url)
        defer { try? handle.close() }
        try handle.truncate(atOffset: 16 + (1 << 25) + 1)
        do {
            _ = try AldersonStage1PrefilterCore.load(from: url)
            Issue.record("Oversized ALPF file accepted")
        } catch BasaltError.modelConfigurationInvalid(_, let reason) {
            #expect(reason.contains("byte limit"))
        }
    }
}
