import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum StrataWave8PLETestHelper {
    private static func appendU32(_ data: inout Data, _ v: UInt32) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendU64(_ data: inout Data, _ v: UInt64) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendString(_ data: inout Data, _ s: String) {
        let utf8 = Array(s.utf8)
        appendU64(&data, UInt64(utf8.count))
        data.append(contentsOf: utf8)
    }

    static func writeSyntheticPLEGGUF(
        to url: URL,
        format: PLEGGUFFormat,
        rows: Int = 4,
        embedDim: Int = 32,
        truncateBytes: Int = 0
    ) throws -> (expected: [[Float]], scale: Float) {
        let info = PLEFormatInfo.info(for: format)
        let scale: Float = info.needsScale ? 0.5 : 1.0
        var file = buildPLEGGUFHeader(format: format, info: info, rows: rows, embedDim: embedDim, scale: scale)
        let rowBytes = info.rowBytes(embedDim: embedDim)
        var payload = Data(repeating: 0, count: rows * rowBytes)
        for r in 0 ..< rows {
            for b in 0 ..< rowBytes {
                payload[r * rowBytes + b] = UInt8((r * 17 + b * 3 + 1) & 0x7F)
            }
            if format == .q4_0 || format == .q5_0 || format == .q5_1 || format == .q8_0 || format == .iq4NL {
                let scaleHalf = Float16(0.25).bitPattern
                payload[r * rowBytes] = UInt8(scaleHalf & 0xFF)
                payload[r * rowBytes + 1] = UInt8(scaleHalf >> 8)
            }
        }
        if truncateBytes > 0 && payload.count > truncateBytes {
            payload.removeLast(truncateBytes)
            file.append(payload)
            try file.write(to: url)
            return ([], scale)
        }
        file.append(payload)
        try file.write(to: url)
        let expected = PLEQ4Dequant.decodeRows(
            scratch: Array(payload),
            weightBytes: payload.count,
            uniqueCount: rows,
            embedDim: embedDim,
            spec: PLEDecodeSpec(format: format, scale: scale),
            outputDType: .bfloat16
        ).asType(.float32)
        eval(expected)
        let floats = (0 ..< rows).map { r in expected[r].asArray(Float.self) }
        return (floats, scale)
    }

    private static func buildPLEGGUFHeader(
        format: PLEGGUFFormat,
        info: PLEFormatInfo,
        rows: Int,
        embedDim: Int,
        scale: Float
    ) -> Data {
        var kvData = Data()
        var kvCount: UInt64 = 1
        appendString(&kvData, "strata.ple.format")
        appendU32(&kvData, 8)
        appendString(&kvData, format.rawValue)
        if info.needsScale {
            kvCount += 1
            appendString(&kvData, "strata.ple.scale")
            appendU32(&kvData, 6)
            appendU32(&kvData, scale.bitPattern)
        }
        let dim0: UInt64 = format == .nvfp4 ? UInt64((embedDim * 9) / 16) : UInt64(embedDim)
        var tensorInfo = Data()
        appendString(&tensorInfo, "blk.0.engram.table.weight")
        appendU32(&tensorInfo, 2)
        appendU64(&tensorInfo, dim0)
        appendU64(&tensorInfo, UInt64(rows))
        appendU32(&tensorInfo, info.ggufRawType)
        appendU64(&tensorInfo, 0)
        var file = Data()
        appendU32(&file, 0x4655_4747)
        appendU32(&file, 3)
        appendU64(&file, 1)
        appendU64(&file, kvCount)
        file.append(kvData)
        file.append(tensorInfo)
        while file.count % 32 != 0 { file.append(0) }
        return file
    }
}

@Suite("StrataWave8PLEAndSpecTests")
struct StrataWave8PLEAndSpecTests {
    @Test("F77: NGramRowStore loads and dequantizes all 8 PLE GGUF formats and rejects truncated tables")
    func pleQ4AllEightFormatsAndEOFAudit() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "sw8-ple-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        for fmt in PLEGGUFFormat.allCases {
            let url = dir.appending(path: "ple_\(fmt.rawValue).gguf")
            let (expected, _) = try StrataWave8PLETestHelper.writeSyntheticPLEGGUF(to: url, format: fmt)
            #expect(try NGramRowStore.isPLETableOnlyGGUF(url: url))
            #expect(try NGramRowStore.auditPLETable(url: url, sampleRows: [0, 3]))
            let store = try NGramRowStore(pleQ4GGUF: url)
            defer { store.close() }
            let out = try store.lookup([2, 0]).asType(.float32)
            eval(out)
            #expect(out.shape == [2, 32])
            #expect(out[0].asArray(Float.self) == expected[2])
            #expect(out[1].asArray(Float.self) == expected[0])
        }

        let truncUrl = dir.appending(path: "ple_trunc.gguf")
        _ = try StrataWave8PLETestHelper.writeSyntheticPLEGGUF(to: truncUrl, format: .q8_0, truncateBytes: 8)
        #expect(throws: BasaltError.self) { _ = try NGramRowStore(pleQ4GGUF: truncUrl) }
    }

    @Test("F78: Multi-token ple_conv_add Metal kernel and PLE_ROWS batch-slot mode match reference")
    func pleConvAddWindowAndSlotStrideParity() throws {
        let (batch, seqT, channels, ks, dilation) = (1, 4, 32, 3, 1)
        let prior = MLXRandom.normal([batch, ks - 1, channels], scale: 0.3, key: MLXRandom.key(9201)).asType(.float32)
        let convIn = MLXRandom.normal([batch, seqT, channels], scale: 0.3, key: MLXRandom.key(9202)).asType(.float32)
        let gated = MLXRandom.normal([batch, seqT, channels], scale: 0.3, key: MLXRandom.key(9203)).asType(.float32)
        let residual = MLXRandom.normal([batch, seqT, channels], scale: 0.2, key: MLXRandom.key(9204)).asType(.float32)
        let weight = MLXRandom.normal([channels, ks, 1], scale: 0.2, key: MLXRandom.key(9205)).asType(.float32)

        let gpuRes = try #require(Qwen4PLEConvAddKernel.pleConvSiluAddWindowGPU(
            .init(
                prior: prior, convIn: convIn, gated: gated, weight: weight,
                kernelSize: ks, dilation: dilation
            ),
            slotIds: nil,
            residual: residual
        ))
        let combined = concatenated([prior, convIn], axis: 1)
        var refPieces: [MLXArray] = []
        for t in 0 ..< seqT {
            var acc = MLXArray.zeros([batch, 1, channels], dtype: .float32)
            for k in 0 ..< ks {
                acc = acc + combined[0..., (t + k) ..< (t + k + 1), 0...] * weight[0..., k, 0].reshaped(1, 1, channels)
            }
            refPieces.append(residual[0..., t ..< (t + 1), 0...] + gated[0..., t ..< (t + 1), 0...] + silu(acc))
        }
        let ref = concatenated(refPieces, axis: 1)
        eval(gpuRes.out, gpuRes.nextState, ref)
        #expect(GGUFKernelTests.relativeError(gpuRes.out, ref) < 1e-4)
        #expect(GGUFKernelTests.relativeError(gpuRes.nextState, combined[0..., seqT ..< (seqT + ks - 1), 0...]) < 1e-5)

        let slotPrior = MLXRandom.normal([2, ks - 1, channels], scale: 0.3, key: MLXRandom.key(9206)).asType(.float32)
        let slotConvIn = MLXRandom.normal([2, 1, channels], scale: 0.3, key: MLXRandom.key(9207)).asType(.float32)
        let slotGated = MLXRandom.normal([2, 1, channels], scale: 0.3, key: MLXRandom.key(9208)).asType(.float32)
        let slotIds = MLXArray([Int32(1), Int32(0)])
        let slotGPU = try #require(Qwen4PLEConvAddKernel.pleConvSiluAddWindowGPU(
            .init(
                prior: slotPrior, convIn: slotConvIn, gated: slotGated, weight: weight,
                kernelSize: ks, dilation: 1
            ),
            slotIds: slotIds,
            residual: nil
        ))
        var slotRef: [MLXArray] = []
        for r in 0 ..< 2 {
            let s = r == 0 ? 1 : 0
            var acc = slotConvIn[r ..< (r + 1), 0 ..< 1, 0...] * weight[0..., ks - 1, 0].reshaped(1, 1, channels)
            for k in 0 ..< (ks - 1) {
                acc = acc + slotPrior[s ..< (s + 1), k ..< (k + 1), 0...] * weight[0..., k, 0].reshaped(1, 1, channels)
            }
            slotRef.append(slotGated[r ..< (r + 1), 0 ..< 1, 0...] + silu(acc))
        }
        let slotExpected = concatenated(slotRef, axis: 0)
        eval(slotGPU.out, slotExpected)
        #expect(GGUFKernelTests.relativeError(slotGPU.out, slotExpected) < 1e-4)
    }

    @Test("F80: MTPLookupChainSession chains trigram suffix onto neural draft and persists costs")
    func mtpLookupChainSessionAndGenerationPlan() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "sw8-chain-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let costsURL = dir.appending(path: "costs.txt")

        var session = MTPLookupChainSession(
            margin: 0.03,
            costsPath: costsURL.path,
            seedTokens: [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7]
        )
        let chained = session.proposeChainedSuffix(after: [1, 2, 3], mtpJointProb: 0.95, contextPosition: 21)
        #expect(!chained.chained.isEmpty)
        for idx in 0 ..< 4 {
            session.observeRound(
                mtpWidth: 2,
                suffixCount: chained.chained.count,
                accepted: 1 + chained.chained.count,
                matchLength: chained.matchLength,
                roundMs: 4.5 + Double(idx) * 0.05,
                contextPosition: 25
            )
        }
        #expect(FileManager.default.fileExists(atPath: costsURL.path))

        var settings = GenerationPlan.Settings()
        settings.autoSpeculative = true
        settings.lookupChain = true
        let facts = GenerationPlan.Facts(promptTokens: 32, hasMTPDrafter: true, modelIsHybrid: false, modelHasRecurrentState: false)
        let plan = GenerationPlan.make(GenerationRequest(prompt: "test"), settings, facts)
        #expect(plan.drafts)
        #expect(plan.speculativeLookup)
    }
}
