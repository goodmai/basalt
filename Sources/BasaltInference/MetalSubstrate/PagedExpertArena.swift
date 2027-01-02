import BasaltCore
import Foundation
import Metal
import MLX

public struct PagedExpertArenaTable: Sendable, Equatable {
    public static let maxChunks = 4
    public static let pageSizeBytes = 16_384
    public static let unmappedSlot: UInt32 = UInt32.max

    public let expertCount: Int
    public let pagesPerChunk: Int
    public let chunkCount: Int
    public private(set) var smap: [UInt32]

    public init(expertCount: Int, pagesPerChunk: Int, chunkCount: Int = maxChunks) {
        self.expertCount = max(0, expertCount)
        self.pagesPerChunk = max(1, pagesPerChunk)
        self.chunkCount = min(Self.maxChunks, max(1, chunkCount))
        self.smap = [UInt32](repeating: Self.unmappedSlot, count: max(0, expertCount))
    }

    public static func encodeSlot(chunk: Int, page16k: Int) -> UInt32 {
        precondition(chunk >= 0 && chunk < maxChunks)
        precondition(page16k >= 0 && page16k <= 0x0FFF_FFFF)
        return (UInt32(chunk) << 28) | UInt32(page16k)
    }

    public static func decodeSlot(_ encoded: UInt32) -> (chunk: Int, page16k: Int) {
        (Int(encoded >> 28), Int(encoded & 0x0FFF_FFFF))
    }

    public mutating func assign(expert: Int, chunk: Int, page16k: Int) {
        guard expert >= 0, expert < expertCount, chunk >= 0, chunk < chunkCount, page16k >= 0, page16k < pagesPerChunk else { return }
        smap[expert] = Self.encodeSlot(chunk: chunk, page16k: page16k)
    }

    public mutating func evict(expert: Int) {
        guard expert >= 0, expert < expertCount else { return }
        smap[expert] = Self.unmappedSlot
    }

    public func slot(for expert: Int) -> (chunk: Int, page16k: Int)? {
        guard expert >= 0, expert < expertCount else { return nil }
        let raw = smap[expert]
        guard raw != Self.unmappedSlot else { return nil }
        return Self.decodeSlot(raw)
    }
}

public enum PagedExpertArenaMSL {
    public static let header = """
        inline device const uchar* arena_slot(
            uint v,
            device const uchar* w0,
            device const uchar* w1,
            device const uchar* w2,
            device const uchar* w3
        ) {
            const uint c = v >> 28u;
            device const uchar* b = (c == 0u) ? w0 : ((c == 1u) ? w1 : ((c == 2u) ? w2 : w3));
            return b + ulong(v & 0x0FFFFFFFu) * 16384ul;
        }

        template <typename Ptr0, typename Ptr1, typename Ptr2, typename Ptr3>
        inline Ptr0 arena_slot_t(uint v, Ptr0 w0, Ptr1 w1, Ptr2 w2, Ptr3 w3) {
            const uint c = v >> 28u;
            Ptr0 b = (c == 0u) ? w0 : ((c == 1u) ? (Ptr0)w1 : ((c == 2u) ? (Ptr0)w2 : (Ptr0)w3));
            return b + ulong(v & 0x0FFFFFFFu) * 4096ul;
        }
        """
}

public final class PagedExpertArena {
    public let chunkBuffers: [MTLBuffer]
    public var table: PagedExpertArenaTable

    public init(
        device: MTLDevice,
        expertCount: Int,
        pagesPerChunk: Int,
        chunkCount: Int = PagedExpertArenaTable.maxChunks
    ) throws(BasaltError) {
        let count = min(PagedExpertArenaTable.maxChunks, max(1, chunkCount))
        let chunkBytes = max(1, pagesPerChunk) * PagedExpertArenaTable.pageSizeBytes
        var bufs: [MTLBuffer] = []
        bufs.reserveCapacity(count)
        for idx in 0 ..< count {
            guard let buf = device.makeBuffer(length: chunkBytes, options: .storageModeShared) else {
                throw .inferenceHardwareFailure(reason: "failed to allocate 16 KiB-aligned PagedExpertArena chunk \(idx)")
            }
            memset(buf.contents(), 0, chunkBytes)
            bufs.append(buf)
        }
        self.chunkBuffers = bufs
        self.table = PagedExpertArenaTable(expertCount: expertCount, pagesPerChunk: pagesPerChunk, chunkCount: count)
    }

    public func writeExpertBytes(expert: Int, chunk: Int, page16k: Int, bytes: [UInt8]) {
        guard expert >= 0, expert < table.expertCount,
              chunk >= 0, chunk < chunkBuffers.count,
              page16k >= 0, page16k < table.pagesPerChunk
        else { return }
        let dstOffset = page16k * PagedExpertArenaTable.pageSizeBytes
        let buf = chunkBuffers[chunk]
        guard dstOffset + bytes.count <= buf.length else { return }
        bytes.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                memcpy(buf.contents().advanced(by: dstOffset), base, bytes.count)
            }
        }
        table.assign(expert: expert, chunk: chunk, page16k: page16k)
    }

    public func chunkMLXArrays() -> [MLXArray] {
        var out: [MLXArray] = []
        for idx in 0 ..< PagedExpertArenaTable.maxChunks {
            if idx < chunkBuffers.count {
                let buf = chunkBuffers[idx]
                let words = buf.length / 4
                let ptr = buf.contents().bindMemory(to: UInt32.self, capacity: words)
                let arr = MLXArray(UnsafeBufferPointer(start: ptr, count: words))
                out.append(arr)
            } else {
                out.append(MLXArray.zeros([8], dtype: .uint32))
            }
        }
        return out
    }

    public func smapMLXArray() -> MLXArray {
        table.smap.count < 8
            ? MLXArray(table.smap + [UInt32](repeating: PagedExpertArenaTable.unmappedSlot, count: 8 - table.smap.count))
            : MLXArray(table.smap)
    }
}
