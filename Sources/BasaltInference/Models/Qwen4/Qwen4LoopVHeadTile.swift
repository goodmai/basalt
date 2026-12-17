import Foundation
import MLX

public enum Qwen4LoopVHeadTile {
    public struct Geometry: Sendable, Equatable {
        public let keyHeads: Int
        public let valueHeads: Int
        public let headDim: Int

        public init(keyHeads: Int, valueHeads: Int, headDim: Int) {
            self.keyHeads = keyHeads
            self.valueHeads = valueHeads
            self.headDim = headDim
        }
    }

    public static func slot(v: Int, keyHeads hk: Int, valueHeads hv: Int) -> Int {
        let ratio = hv / hk
        return (v % ratio) * hk + v / ratio
    }

    private struct CopyContext {
        let rows: Int
        let cols: Int
        let byRows: Bool
        let row0: Int
        let headDim: Int
    }

    public static func tile(
        _ matrix: inout [Float],
        rows: Int,
        cols: Int,
        byRows: Bool,
        row0: Int,
        geometry: Geometry
    ) -> Bool {
        let (hk, hv, dv) = (geometry.keyHeads, geometry.valueHeads, geometry.headDim)
        guard hk > 0, hv > 0, hv % hk == 0, dv > 0, row0 >= 0, rows > 0, cols > 0 else { return false }
        guard matrix.count == rows * cols else { return false }
        guard byRows ? (rows - row0 == hv * dv) : (cols == hv * dv) else { return false }
        let src = matrix
        let ctx = CopyContext(rows: rows, cols: cols, byRows: byRows, row0: row0, headDim: dv)
        for v in 0 ..< hv {
            let dstSlot = slot(v: v, keyHeads: hk, valueHeads: hv)
            copyTiledHead(src: src, dst: &matrix, ctx: ctx, srcHead: v, dstSlot: dstSlot)
        }
        return true
    }

    private static func copyTiledHead(
        src: [Float],
        dst: inout [Float],
        ctx: CopyContext,
        srcHead: Int,
        dstSlot: Int
    ) {
        if ctx.byRows {
            for d in 0 ..< ctx.headDim {
                let srcOff = (ctx.row0 + srcHead * ctx.headDim + d) * ctx.cols
                let dstOff = (ctx.row0 + dstSlot * ctx.headDim + d) * ctx.cols
                for c in 0 ..< ctx.cols {
                    dst[dstOff + c] = src[srcOff + c]
                }
            }
            return
        }
        for r in 0 ..< ctx.rows {
            let srcOff = r * ctx.cols + srcHead * ctx.headDim
            let dstOff = r * ctx.cols + dstSlot * ctx.headDim
            for d in 0 ..< ctx.headDim {
                dst[dstOff + d] = src[srcOff + d]
            }
        }
    }

    public static func tileArray(
        _ array: MLXArray,
        byRows: Bool,
        row0: Int,
        geometry: Geometry
    ) -> MLXArray? {
        let (hk, hv, dv) = (geometry.keyHeads, geometry.valueHeads, geometry.headDim)
        guard array.ndim == 2, hk > 0, hv > 0, hv % hk == 0, dv > 0, row0 >= 0 else { return nil }
        let (rows, cols) = (array.dim(0), array.dim(1))
        guard byRows ? (rows - row0 == hv * dv) : (cols == hv * dv) else { return nil }
        var perm = Array(0 ..< (byRows ? rows : cols))
        for v in 0 ..< hv {
            let dstSlot = slot(v: v, keyHeads: hk, valueHeads: hv)
            for d in 0 ..< dv {
                perm[(byRows ? row0 : 0) + dstSlot * dv + d] = (byRows ? row0 : 0) + v * dv + d
            }
        }
        let idx = MLXArray(perm.map(Int32.init))
        return array.take(idx, axis: byRows ? 0 : 1)
    }
}
