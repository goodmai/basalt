import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension MTPSidecar {
    static func loadQwen4ExpGGUFArrays(url: URL) throws -> [String: MLXArray] {
        let gguf = try GGUFFile(url: url)
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(gguf.tensors.count * 2)
        for tensor in gguf.tensors {
            let key = mapPublishedQwen4MTPKey(tensor.name)
            if tensor.dims.count >= 2, tensor.rowLength.isMultiple(of: 32) {
                if tensor.type == .q8_0 {
                    let packed = try packGGUFQ8_0ToMLX(gguf.payload(tensor), dims: tensor.dims)
                    let base = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
                    out["\(base).weight"] = packed.weight
                    out["\(base).scales"] = packed.scales
                    out["\(base).biases"] = packed.biases
                    continue
                }
                if tensor.type == .q4_0, tensor.dims.count == 2 {
                    let repacked = try GGUFQ4Repacker.repack(gguf.payload(tensor), rows: tensor.dims[1], columns: tensor.dims[0])
                    let base = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
                    out["\(base).weight"] = MLXArray(repacked.weights, [repacked.rows, repacked.columns / 8])
                    out["\(base).scales"] = MLXArray(repacked.scales, [repacked.rows, repacked.columns / 32])
                    out["\(base).biases"] = MLXArray(repacked.biases, [repacked.rows, repacked.columns / 32])
                    continue
                }
            }
            let shape = tensor.dims.count == 1 ? [tensor.count] : Array(tensor.dims.reversed())
            out[key] = MLXArray(gguf.floats(tensor), shape).asType(.bfloat16)
        }
        return out
    }

    static func packGGUFQ8_0ToMLX(
        _ data: Data,
        dims: [Int]
    ) throws(BasaltError) -> (weight: MLXArray, scales: MLXArray, biases: MLXArray) {
        let cols = dims[0]
        let outerShape = Array(dims.dropFirst().reversed())
        let rows = outerShape.reduce(1, *)
        guard rows > 0, cols > 0, cols.isMultiple(of: 32) else {
            throw .invalidRequestStructure(details: "Q8_0 pack requires positive rows and columns multiple of 32")
        }
        let blocksPerRow = cols / 32
        let totalBlocks = rows * blocksPerRow
        let expectedBytes = totalBlocks * 34
        guard data.count == expectedBytes else {
            throw .invalidRequestStructure(details: "Q8_0 byte count mismatch: got \(data.count), expected \(expectedBytes)")
        }
        var weights = [UInt32](repeating: 0, count: totalBlocks * 8)
        var scales = [Float](repeating: 0, count: totalBlocks)
        var biases = [Float](repeating: 0, count: totalBlocks)
        let raw = data.bytes
        for b in 0 ..< totalBlocks {
            let off = b * 34
            let d = Float(Float16(bitPattern: UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: off, as: UInt16.self))))
            scales[b] = d
            biases[b] = d == 0 ? 0 : -128.0 * d
            for w in 0 ..< 8 {
                let p = off + 2 + w * 4
                let b0 = UInt32(raw[p] ^ 0x80)
                let b1 = UInt32(raw[p + 1] ^ 0x80) << 8
                let b2 = UInt32(raw[p + 2] ^ 0x80) << 16
                let b3 = UInt32(raw[p + 3] ^ 0x80) << 24
                weights[b * 8 + w] = b0 | b1 | b2 | b3
            }
        }
        return (
            MLXArray(weights, outerShape + [cols / 4]),
            MLXArray(scales, outerShape + [blocksPerRow]).asType(.bfloat16),
            MLXArray(biases, outerShape + [blocksPerRow]).asType(.bfloat16)
        )
    }

    static func mapPublishedQwen4MTPKey(_ raw: String) -> String {
        if let norm = normalizedMTPKey(raw) { return norm }
        if raw.hasPrefix("nextn.") { return "mtp.\(raw)" }
        if raw.hasPrefix("blk.") {
            let parts = raw.split(separator: ".", maxSplits: 2).map(String.init)
            if parts.count == 3 {
                return "mtp.layers.0.\(parts[2])"
            }
        }
        return raw.hasPrefix("mtp.") ? raw : "mtp.\(raw)"
    }

    static func loadDraftShortlistForQwen4Exp(
        target: Qwen4ExpModel,
        vocabURL: URL?
    ) -> DraftShortlistVocabulary? {
        guard let vocabURL, FileManager.default.fileExists(atPath: vocabURL.path) else { return nil }
        let mask: DraftShortlistMask
        do {
            mask = try DraftShortlistMask.loadBinaryUInt32(url: vocabURL, vocabSize: target.vocabularySize)
        } catch {
            return nil
        }
        if let head = target.lmHead {
            guard let shortlist = try? DraftShortlistVocabulary(head: head, mask: mask, sourcePath: vocabURL.path) else {
                return nil
            }
            return (try? shortlist.requantizedHead(bits: 8, groupSize: 32)) ?? shortlist
        }
        guard let shortlist = try? DraftShortlistVocabulary(embedding: target.model.embedTokens, mask: mask, sourcePath: vocabURL.path) else {
            return nil
        }
        return (try? shortlist.requantizedHead(bits: 8, groupSize: 32)) ?? shortlist
    }
}
