import BasaltCore
import Foundation
import MLX

public struct GDNLayerCheckpoint {
    public let layerIndex: Int
    public let state: MLXArray
    public let conv1dHistory: MLXArray
    public let usesFloat32Fallback: Bool

    public init(layerIndex: Int, state: MLXArray, conv1dHistory: MLXArray, usesFloat32Fallback: Bool) {
        self.layerIndex = layerIndex
        self.state = state
        self.conv1dHistory = conv1dHistory
        self.usesFloat32Fallback = usesFloat32Fallback
    }
}

public enum GDNCheckpointCodec {
    public static let magicBytes: [UInt8] = Array("GDNC".utf8)
    public static let version: UInt32 = 1
    public static let fp16SafeMax: Float = 65_504.0

    public static func requiresFloat32Fallback(_ state: MLXArray) -> Bool {
        let f32 = state.asType(.float32)
        eval(f32)
        for v in f32.asArray(Float.self) {
            if !v.isFinite || abs(v) > fp16SafeMax {
                return true
            }
        }
        return false
    }

    public static func packState(_ state: MLXArray) -> (packed: MLXArray, usesFloat32Fallback: Bool) {
        let fallback = requiresFloat32Fallback(state)
        let packed = fallback ? state.asType(.float32) : state.asType(.float16)
        eval(packed)
        return (packed, fallback)
    }

    public static func unpackState(_ packed: MLXArray, usesFloat32Fallback: Bool) -> MLXArray {
        let out = usesFloat32Fallback ? packed.asType(.float32) : packed.asType(.float32)
        eval(out)
        return out
    }

    public static func packCheckpoint(layerIndex: Int, state: MLXArray, conv1dHistory: MLXArray) -> GDNLayerCheckpoint {
        let (packedS, fallback) = packState(state)
        let conv32 = conv1dHistory.asType(.float32)
        eval(conv32)
        return GDNLayerCheckpoint(
            layerIndex: layerIndex,
            state: packedS,
            conv1dHistory: conv32,
            usesFloat32Fallback: fallback
        )
    }

    public static func serializeBinary(_ checkpoints: [GDNLayerCheckpoint]) -> Data {
        var out = Data()
        out.append(contentsOf: magicBytes)
        appendLE32(version, to: &out)
        appendLE32(UInt32(checkpoints.count), to: &out)
        for cp in checkpoints {
            appendLE32(UInt32(cp.layerIndex), to: &out)
            out.append(cp.usesFloat32Fallback ? 1 : 0)
            encodeTensor(cp.state, asFloat16: !cp.usesFloat32Fallback, to: &out)
            encodeTensor(cp.conv1dHistory, asFloat16: false, to: &out)
        }
        return out
    }

    public static func deserializeBinary(_ data: Data) throws(BasaltError) -> [GDNLayerCheckpoint] {
        guard data.count >= 12, Array(data.prefix(4)) == magicBytes else {
            throw .weightsCorrupted(path: "gdn_checkpoint", reason: "Invalid GDNC checkpoint header")
        }
        let ver = readLE32(data, at: 4)
        guard ver == version else {
            throw .weightsCorrupted(path: "gdn_checkpoint", reason: "Unsupported GDNC version \(ver)")
        }
        let count = Int(readLE32(data, at: 8))
        var cursor = 12
        var result: [GDNLayerCheckpoint] = []
        result.reserveCapacity(count)
        for _ in 0 ..< count {
            guard cursor + 5 <= data.count else {
                throw .weightsCorrupted(path: "gdn_checkpoint", reason: "Truncated GDNC entry header")
            }
            let layerIndex = Int(readLE32(data, at: cursor))
            let fallback = data[cursor + 4] != 0
            cursor += 5
            let state = try decodeTensor(from: data, cursor: &cursor, asFloat16: !fallback)
            let conv = try decodeTensor(from: data, cursor: &cursor, asFloat16: false)
            result.append(GDNLayerCheckpoint(
                layerIndex: layerIndex,
                state: state,
                conv1dHistory: conv,
                usesFloat32Fallback: fallback
            ))
        }
        return result
    }

    private static func encodeTensor(_ arr: MLXArray, asFloat16: Bool, to data: inout Data) {
        let shape = arr.shape
        appendLE32(UInt32(shape.count), to: &data)
        for d in shape { appendLE32(UInt32(d), to: &data) }
        let f32 = arr.asType(.float32)
        eval(f32)
        let floats = f32.asArray(Float.self)
        if asFloat16 {
            for v in floats {
                let bits = Float16(v).bitPattern
                data.append(UInt8(bits & 0xFF))
                data.append(UInt8(bits >> 8))
            }
        } else {
            for v in floats { appendLE32(v.bitPattern, to: &data) }
        }
    }

    private static func decodeTensor(from data: Data, cursor: inout Int, asFloat16: Bool) throws(BasaltError) -> MLXArray {
        guard cursor + 4 <= data.count else { throw .weightsCorrupted(path: "gdn_checkpoint", reason: "Truncated GDNC tensor rank") }
        let rank = Int(readLE32(data, at: cursor))
        cursor += 4
        guard rank >= 0, rank <= 8, cursor + rank * 4 <= data.count else {
            throw .weightsCorrupted(path: "gdn_checkpoint", reason: "Invalid GDNC tensor rank \(rank)")
        }
        var shape: [Int] = []
        shape.reserveCapacity(rank)
        for _ in 0 ..< rank {
            shape.append(Int(readLE32(data, at: cursor)))
            cursor += 4
        }
        let count = shape.reduce(1, *)
        let elemBytes = asFloat16 ? 2 : 4
        guard cursor + count * elemBytes <= data.count else {
            throw .weightsCorrupted(path: "gdn_checkpoint", reason: "Truncated GDNC tensor payload")
        }
        if asFloat16 {
            var vals: [Float] = []
            vals.reserveCapacity(count)
            for _ in 0 ..< count {
                let bits = UInt16(data[cursor]) | (UInt16(data[cursor + 1]) << 8)
                cursor += 2
                vals.append(Float(Float16(bitPattern: bits)))
            }
            return MLXArray(vals, shape).asType(.float16)
        }
        var vals: [Float] = []
        vals.reserveCapacity(count)
        for _ in 0 ..< count {
            vals.append(Float(bitPattern: readLE32(data, at: cursor)))
            cursor += 4
        }
        return MLXArray(vals, shape).asType(.float32)
    }

    private static func appendLE32(_ value: UInt32, to data: inout Data) {
        data.append(UInt8(value & 0xFF))
        data.append(UInt8((value >> 8) & 0xFF))
        data.append(UInt8((value >> 16) & 0xFF))
        data.append(UInt8((value >> 24) & 0xFF))
    }

    private static func readLE32(_ data: Data, at offset: Int) -> UInt32 {
        UInt32(data[offset])
            | (UInt32(data[offset + 1]) << 8)
            | (UInt32(data[offset + 2]) << 16)
            | (UInt32(data[offset + 3]) << 24)
    }
}
