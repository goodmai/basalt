@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import Testing

@Suite("Strata Wave 10 F96 Gyro Trellis Parity", .serialized)
struct StrataWave10F96Tests {
    @Test("GGUFFile parses all 6 Gyro Hadamard trellis types and validates bounds")
    func parseGyroTrellisGGUF() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "w10-f96-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let types: [GGUFGyroTrellisType] = [.tq2T, .tqk6, .tqk7, .tqp5, .tqp6, .tqp7]
        let ggufData = buildSyntheticGyroGGUF(types: types, rows: 4, cols: 128)
        let url = dir.appending(component: "gyro.gguf")
        try ggufData.write(to: url)

        let file = try GGUFFile(url: url)
        #expect(file.gyroTrellisTensors.count == types.count)
        for t in types {
            let name = "blk.0.gyro_\(t.name).weight"
            let tensor = try #require(file.gyroTrellisTensor(name))
            #expect(tensor.type == t)
            let floats = file.gyroFloats(tensor)
            #expect(floats.count == 4 * 128)
            #expect(floats.allSatisfy { $0.isFinite })
        }
    }

    @Test("Gyro 4KB threadgroup Int8 Metal matmul and FP16 dequant match CPU reference")
    func gyroMetalParityAcrossAllSixTypes() throws {
        let rows = 8
        let cols = 128
        let types: [GGUFGyroTrellisType] = [.tq2T, .tqk6, .tqk7, .tqp5, .tqp6, .tqp7]
        let xVals = (0 ..< cols).map { Float(sin(Double($0) * 0.13) * 0.5) }
        let x = MLXArray(xVals, [1, cols])
        let signsVals = (0 ..< cols).map { $0 % 3 == 0 ? Float(-1.0) : Float(1.0) }
        let signs = MLXArray(signsVals, [cols])

        for t in types {
            let rawBytes = buildDeterministicGyroBytes(type: t, rows: rows, cols: cols)
            let wArr = MLXArray(rawBytes, [rawBytes.count])

            let metalDeq = TrellisSRAMMetalKernels.gyroDequantize(weights: wArr, type: t, rows: rows, columns: cols, dtype: .float32, useMetal: true)
            let cpuDeq = TrellisSRAMMetalKernels.gyroDequantize(weights: wArr, type: t, rows: rows, columns: cols, dtype: .float32, useMetal: false)
            eval(metalDeq, cpuDeq)
            let mDeq = metalDeq.asArray(Float.self)
            let cDeq = cpuDeq.asArray(Float.self)
            let maxDeqDiff = zip(mDeq, cDeq).map { abs($0 - $1) }.max() ?? 0
            #expect(maxDeqDiff < 1e-4)

            let metalY = TrellisSRAMMetalKernels.gyroMatmul(
                x, weights: wArr, type: t, rows: rows, columns: cols,
                options: .init(signs: signs, applyHadamard: true, useMetal: true)
            ).asType(.float32)
            let cpuY = TrellisSRAMMetalKernels.gyroMatmul(
                x, weights: wArr, type: t, rows: rows, columns: cols,
                options: .init(signs: signs, applyHadamard: true, useMetal: false)
            ).asType(.float32)
            eval(metalY, cpuY)
            let mOut = metalY.asArray(Float.self)
            let cOut = cpuY.asArray(Float.self)
            let maxMatDiff = zip(mOut, cOut).map { abs($0 - $1) }.max() ?? 0
            #expect(maxMatDiff < 0.08)
        }
    }

    private func buildDeterministicGyroBytes(type: GGUFGyroTrellisType, rows: Int, cols: Int) -> [UInt8] {
        let blocksPerRow = cols / 128
        let blockBytes = type.block.bytes
        var bytes = [UInt8](repeating: 0, count: rows * blocksPerRow * blockBytes)
        let dBits = Float16(0.5).bitPattern
        for r in 0 ..< rows {
            for b in 0 ..< blocksPerRow {
                let off = (r * blocksPerRow + b) * blockBytes
                bytes[off] = UInt8(dBits & 0xFF)
                bytes[off + 1] = UInt8(dBits >> 8)
                for j in 2 ..< blockBytes {
                    bytes[off + j] = UInt8((r * 37 + b * 13 + j * 29) & 0xFF)
                }
            }
        }
        return bytes
    }

    private func buildSyntheticGyroGGUF(types: [GGUFGyroTrellisType], rows: Int, cols: Int) -> Data {
        var out = Data()
        out.append(contentsOf: [0x47, 0x47, 0x55, 0x46])
        appendLE(UInt32(3), to: &out)
        appendLE(UInt64(types.count), to: &out)
        appendLE(UInt64(0), to: &out)

        var offset: UInt64 = 0
        var payloads = Data()
        for t in types {
            let name = "blk.0.gyro_\(t.name).weight"
            let nameBytes = Array(name.utf8)
            appendLE(UInt64(nameBytes.count), to: &out)
            out.append(contentsOf: nameBytes)
            appendLE(UInt32(2), to: &out)
            appendLE(UInt64(cols), to: &out)
            appendLE(UInt64(rows), to: &out)
            appendLE(t.rawValue, to: &out)
            appendLE(offset, to: &out)
            let bytes = buildDeterministicGyroBytes(type: t, rows: rows, cols: cols)
            payloads.append(contentsOf: bytes)
            offset += UInt64(bytes.count)
        }
        let align = 32
        let rem = out.count % align
        if rem != 0 { out.append(contentsOf: [UInt8](repeating: 0, count: align - rem)) }
        out.append(payloads)
        return out
    }

    private func appendLE<T: FixedWidthInteger>(_ v: T, to data: inout Data) {
        for i in 0 ..< MemoryLayout<T>.size {
            data.append(UInt8((v >> (i * 8)) & 0xFF))
        }
    }
}

@Suite("Strata Wave 10 F97 ModelOpt CSF & PLE Parity", .serialized)
struct StrataWave10F97Tests {
    @Test("CSF fixed + exception scale codec round-trips exactly and resolves ModelOpt stems")
    func csfScaleRoundTripAndDetection() throws {
        let rows = 16
        let cols = 4
        var raw = [UInt8](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                raw[r * cols + c] = (r == 5 && c == 2) ? UInt8(220) : UInt8(100 + (r + c) % 12)
            }
        }
        let scales = MLXArray(raw, [rows, cols])
        let (fixed, exceptions) = try ModelOptImporter.encodeCSFScales(scales)
        let decoded = try ModelOptImporter.decodeCSFScales(fixed: fixed, exceptions: exceptions)
        eval(decoded)
        #expect(decoded.asArray(UInt8.self) == raw)

        let weight = MLXArray([UInt8](repeating: 0x22, count: rows * (cols * 16 / 2)), [rows, cols * 16 / 2])
        let scale2 = MLXArray(Float(0.25))
        let map: [String: MLXArray] = [
            "model.layers.0.mlp.gate_proj.weight": weight,
            "model.layers.0.mlp.gate_proj.weight_scale.nvfp4_csf_fixed": fixed,
            "model.layers.0.mlp.gate_proj.weight_scale.nvfp4_csf_exceptions": exceptions,
            "model.layers.0.mlp.gate_proj.weight_scale_2": scale2,
        ]
        #expect(ModelOptImporter.hasCSFScale(stem: "model.layers.0.mlp.gate_proj", in: map))
        #expect(ModelOptImporter.kind(stem: "model.layers.0.mlp.gate_proj", in: map) == .nvfp4)
        let resolved = try #require(try ModelOptImporter.resolveNVFP4Scale(stem: "model.layers.0.mlp.gate_proj", in: map))
        eval(resolved)
        #expect(resolved.asArray(UInt8.self) == raw)
        let dense = try ModelOptImporter.dequantizeNVFP4Dense(stem: "model.layers.0.mlp.gate_proj", arrays: map, groupSize: 16, dtype: .float32)
        eval(dense)
        #expect(dense.shape == [rows, cols * 16])
        #expect(dense.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    @Test("FP16 subnormal scale-fold guard, STRATA_PREFILL_NVFP4 precision, and nvfp4x16 PLE codec")
    func subnormalGuardAndPLECodec() throws {
        #expect(!ModelOptImporter.canSafelyFoldGlobalScale(1e-4))
        #expect(ModelOptImporter.canSafelyFoldGlobalScale(0.05))
        #expect(throws: ModelOptImporter.Refused.self) {
            try ModelOptImporter.guardCrossProjectionScaleFold(gateScale: 0.02, upScale: 5e-4, downScale: 0.1)
        }
        #expect(NVFP4PrefillPrecision.parse("w4a4") == .w4a4)
        #expect(NVFP4PrefillPrecision.parse("fp16") == .fp16)
        #expect(NVFP4PrefillPrecision.parse(nil) == .w4a8)

        let gateOut = MLXArray([Float](repeating: 1.0, count: 4), [1, 4])
        let upOut = MLXArray([Float](repeating: 2.0, count: 4), [1, 4])
        let res = ModelOptImporter.applyPerProjectionSwiGLU(
            gateOut: gateOut, upOut: upOut, downProj: { $0 * 0.5 },
            gateScale: 0.01, upScale: 0.01, downScale: 0.02
        )
        eval(res)
        #expect(res.asArray(Float.self).allSatisfy { $0.isFinite && $0 > 0 })

        let rowCount = 2
        let codes = [UInt8](repeating: 0x31, count: rowCount * NVFP4PLETableCodec.codeBytesPerRow)
        let scales = [UInt8](repeating: 0x38, count: rowCount * NVFP4PLETableCodec.scaleBytesPerRow)
        let interleaved = NVFP4PLETableCodec.interleaveRows(codes: codes, scales: scales, rows: rowCount)
        #expect(interleaved.count == rowCount * NVFP4PLETableCodec.rowBytes)
        let decoded = NVFP4PLETableCodec.dequantizeRows(interleaved.span.bytes, rowCount: rowCount, globalScale: 0.5)
        #expect(decoded.count == rowCount * NVFP4PLETableCodec.rowValues)
        #expect(decoded.allSatisfy { $0.isFinite && abs($0) > 0 })
    }
}

@Suite("Strata Wave 10 F98 .strata S_K Container & Metal Kernels", .serialized)
struct StrataWave10F98Tests {
    @Test(".strata v1.1 container read/write validates SHA-256 and unrotates FWHT-128 trunk tensors")
    func strataContainerRoundTrip() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "w10-f98-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let rows = 4
        let cols = 256
        let orig = (0 ..< (rows * cols)).map { Float(cos(Double($0) * 0.09) * 0.4) }
        let rotated = StrataSKMetalKernels.fwht128(MLXArray(orig, [rows, cols]), useMetal: false)
        eval(rotated)
        let skCode = StrataSKContainerFile.selectSKCode(forBPW: 8.0)
        let encodedBytes = Data(SKSuperblockCodec.encodeMatrix(rotated.asArray(Float.self), rows: rows, cols: cols, code: skCode))

        let desc = StrataSKTrunkTensorDescriptor(
            name: "model.layers.0.self_attn.q_proj.weight",
            format: StrataSKContainerFile.formatName(for: skCode),
            shape: [rows, cols],
            offset: 0,
            bytes: encodedBytes.count,
            rotated: true
        )
        let manifest = StrataSKManifest(targetBPW: 8.0, hasSxd: true, denseRot: true, trunkTensors: [desc])
        let url = dir.appending(component: "test.strata")
        let codes = StrataSKContainerFile.selectPerExpertCodes(expertCount: 4, targetBPW: 3.0)
        #expect(codes.count == 4)

        let dirEntries = [StrataSKExpertEntry(expertID: 0, guCode: UInt8(SKCode.s2K.rawValue), dnCode: UInt8(SKCode.s4K.rawValue), bodyOffset: 0, bodyBytes: 128, dnOffset: 64)]
        try StrataSKContainerFile.write(manifest: manifest, trunkData: encodedBytes, to: url, options: .init(expertDirectory: dirEntries))

        let loaded = try StrataSKContainerFile.read(from: url)
        #expect(loaded.expertDirectory == dirEntries)
        let recoveredMetal = try loaded.decodeTrunkFloats(named: desc.name, useMetal: true)
        let recoveredCPU = try loaded.decodeTrunkFloats(named: desc.name, useMetal: false)
        let metalCPUDiff = zip(recoveredMetal, recoveredCPU).map { abs($0 - $1) }.max() ?? 0
        #expect(metalCPUDiff < 1e-4)
        let maxErr = zip(orig, recoveredMetal).map { abs($0 - $1) }.max() ?? 0
        #expect(maxErr < 0.05)

        var corrupted = try Data(contentsOf: url)
        corrupted[StrataSKContainerFile.headerFrameBytes + 1] ^= 0xFF
        let badURL = dir.appending(component: "corrupt.strata")
        try corrupted.write(to: badURL)
        #expect(throws: BasaltError.self) {
            _ = try StrataSKContainerFile.read(from: badURL)
        }
    }

    @Test("In-register FWHT-128, S_xd smoothing, rotated dense matvec, and MoE kernels match CPU reference across S1.5..S8_K")
    func strataSKMetalParity() throws {
        let hidden = 256
        let modelDim = 256
        let gate = MLXArray((0 ..< hidden).map { Float(sin(Double($0) * 0.07)) }, [1, hidden])
        let up = MLXArray((0 ..< hidden).map { Float(cos(Double($0) * 0.05)) }, [1, hidden])
        let sxd = MLXArray((0 ..< hidden).map { Float(0.8 + Double($0 % 5) * 0.1) }, [1, hidden])
        let eids = MLXArray([Int32(0)], [1])

        let gpuAct = StrataSKMetalKernels.applySwiGLUSxdFWHT(gate: gate, up: up, sxd: sxd, expertIDs: eids, applyFWHT: true, useMetal: true)
        let cpuAct = StrataSKMetalKernels.applySwiGLUSxdFWHT(gate: gate, up: up, sxd: sxd, expertIDs: eids, applyFWHT: true, useMetal: false)
        eval(gpuAct, cpuAct)
        let actDiff = zip(gpuAct.asArray(Float.self), cpuAct.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 0
        #expect(actDiff < 1e-4)

        let rows = 8
        let xVals = (0 ..< modelDim).map { Float(sin(Double($0) * 0.11) * 0.5) }
        let x = MLXArray(xVals, [1, modelDim])
        for code in SKCode.allCases {
            let weights = (0 ..< (rows * modelDim)).map { Float(cos(Double($0) * 0.03) * 0.3) }
            let raw = SKSuperblockCodec.encodeMatrix(weights, rows: rows, cols: modelDim, code: code)
            let wArr = MLXArray(raw, [raw.count])
            let mOut = StrataSKMetalKernels.rotatedDenseMatvec(weightsBytes: wArr, code: code, rows: rows, cols: modelDim, x: x, options: .init(useMetal: true)).asType(.float32)
            let cOut = StrataSKMetalKernels.rotatedDenseMatvec(weightsBytes: wArr, code: code, rows: rows, cols: modelDim, x: x, options: .init(useMetal: false)).asType(.float32)
            eval(mOut, cOut)
            let diff = zip(mOut.asArray(Float.self), cOut.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 0
            #expect(diff < 1e-3)
        }
    }
}
