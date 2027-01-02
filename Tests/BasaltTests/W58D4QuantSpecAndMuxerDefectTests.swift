import BasaltCore
import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltInference

private final class W58D4QuantLinearFixture: Module {
    @ModuleInfo var proj: Linear

    init(width: Int) {
        self._proj.wrappedValue = Linear(width, width, bias: false)
        super.init()
    }
}

@Suite("W58D4QuantSpecAndMuxerDefectTests", .serialized)
struct W58D4QuantSpecAndMuxerDefectTests {
    @Test("ImageStrictWeightLoader and LTX25CheckpointSanitizer validate MLX quantization tuples strictly, accept legal FP defaults and 1-bit affine, and preserve absent dense path")
    func checkedQuantSpecValidationAndDefaults() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("w58-d4-qspec-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        let denseDir = root.appendingPathComponent("dense")
        try FileManager.default.createDirectory(at: denseDir, withIntermediateDirectories: true)
        #expect(try ImageStrictWeightLoader.readQuantizationSpec(in: [denseDir]) == nil)

        let legalCases: [(String, [String: Any], QuantizationMode, Int, Int)] = [
            ("affine1", ["mode": "affine", "bits": 1, "group_size": 32], .affine, 1, 32),
            ("mxfp4_def", ["mode": "mxfp4"], .mxfp4, 4, 32),
            ("mxfp8_def", ["mode": "mxfp8"], .mxfp8, 8, 32),
            ("nvfp4_def", ["mode": "nvfp4"], .nvfp4, 4, 16),
        ]
        for (name, quantObj, wantMode, wantBits, wantGS) in legalCases {
            let dir = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let data = try JSONSerialization.data(withJSONObject: ["quantization": quantObj])
            try data.write(to: dir.appendingPathComponent("config.json"))
            let spec = try #require(try ImageStrictWeightLoader.readQuantizationSpec(in: [dir]))
            #expect(spec.mode == wantMode && spec.bits == wantBits && spec.groupSize == wantGS)
        }

        let affine1Dir = root.appendingPathComponent("affine1")
        let imgMod = W58D4QuantLinearFixture(width: 32)
        try ImageStrictWeightLoader.installQuantizationIfPresent(
            directory: affine1Dir, into: imgMod, vaeModule: nil, externalDecoderDirectory: nil, scaleModulePaths: ["proj"]
        )
        let imgQ = try #require(imgMod.proj as? QuantizedLinear)
        #expect(imgQ.mode == .affine && imgQ.bits == 1 && imgQ.groupSize == 32)

        let badCases: [(String, [String: Any])] = [
            ("affine_bits7", ["mode": "affine", "bits": 7, "group_size": 64]),
            ("affine_gs16", ["mode": "affine", "bits": 4, "group_size": 16]),
            ("mxfp4_bits8", ["mode": "mxfp4", "bits": 8, "group_size": 32]),
            ("mxfp4_gs16", ["mode": "mxfp4", "bits": 4, "group_size": 16]),
            ("mxfp8_bits4", ["mode": "mxfp8", "bits": 4, "group_size": 32]),
            ("nvfp4_gs32", ["mode": "nvfp4", "bits": 4, "group_size": 32]),
            ("bad_mode", ["mode": "bogus", "bits": 4, "group_size": 32]),
            ("bool_bits", ["mode": "affine", "bits": true, "group_size": 64]),
        ]
        for (name, quantObj) in badCases {
            let dir = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: ["quantization": quantObj])
                .write(to: dir.appendingPathComponent("config.json"))
            let badImg = W58D4QuantLinearFixture(width: 64)
            #expect(throws: BasaltError.self) {
                try ImageStrictWeightLoader.installQuantizationIfPresent(
                    directory: dir, into: badImg, vaeModule: nil, externalDecoderDirectory: nil, scaleModulePaths: ["proj"]
                )
            }
            let badVid = W58D4QuantLinearFixture(width: 64)
            #expect(throws: BasaltError.self) {
                try LTX25CheckpointSanitizer.installStandardQuantizedIfPresent(in: [dir], module: badVid)
            }
        }
    }

    @Test("AVAssetWriterMP4Muxer rejects preexisting sentinel files and directories on valid-sized requests including cancellation")
    func muxerPreservesPreexistingFileAndDirectoryOnValidRequestAndCancellation() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("w58-d4-mux-keep-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        let frame = try AVVideoFrameBuffer(width: 16, height: 16, bgraBytes: Data(repeating: 64, count: 16 * 16 * 4))
        let validSpec = AVMuxingSpec(dimensions: VideoDimensions(width: 16, height: 16), fps: 24)

        let existingFile = root.appendingPathComponent("keep.mp4")
        let sentinel = Data("do-not-delete-me".utf8)
        try sentinel.write(to: existingFile)
        await #expect(throws: BasaltError.self) {
            try await AVAssetWriterMP4Muxer.muxToFile(frames: [frame], audio: nil, spec: validSpec, outputURL: existingFile)
        }
        #expect(try Data(contentsOf: existingFile) == sentinel)

        let existingDir = root.appendingPathComponent("keep_dir")
        let nestedSentinel = existingDir.appendingPathComponent("nested.txt")
        try FileManager.default.createDirectory(at: existingDir, withIntermediateDirectories: true)
        try sentinel.write(to: nestedSentinel)
        await #expect(throws: BasaltError.self) {
            try await AVAssetWriterMP4Muxer.muxToFile(frames: [frame], audio: nil, spec: validSpec, outputURL: existingDir)
        }
        #expect(try Data(contentsOf: nestedSentinel) == sentinel)

        let cancelledTask = Task {
            try await AVAssetWriterMP4Muxer.muxToFile(frames: [frame], audio: nil, spec: validSpec, outputURL: existingFile)
        }
        cancelledTask.cancel()
        await #expect(throws: BasaltError.self) {
            try await cancelledTask.value
        }
        #expect(try Data(contentsOf: existingFile) == sentinel)
    }
}
