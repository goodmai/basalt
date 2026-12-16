import Foundation
import MLX

package enum UzuKVLayout: UInt32, Sendable, CaseIterable {
    case rowMajor = 0
    case mxuTiled = 1
}

package struct UzuKVLayoutShape: Sendable, Equatable {
    package static let tileKeys = 32
    package static let tileDims = 16
    package static let sliceDims = 64
    package static let groupRows = 8
    package static let laneCols = 4
    package static let laneKeys = tileKeys / groupRows
    package static let laneBytes = laneKeys * laneCols
    package static let vCodeBias = 128

    package static let rotationSignBits: [UInt32] = [
        2_654_435_769, 2_246_822_507, 3_266_489_909, 668_265_263,
        374_761_393, 3_210_233_709, 2_496_678_331, 3_605_593_784,
    ]

    package let headDim: Int
    package let numKVHeads: Int
    package let layout: UzuKVLayout

    package init(headDim: Int, numKVHeads: Int, layout: UzuKVLayout = .rowMajor) {
        self.headDim = headDim
        self.numKVHeads = numKVHeads
        self.layout = layout
    }

    package static func blockCount(forTokens tokenCount: Int) -> Int {
        max(1, (tokenCount + tileKeys - 1) / tileKeys)
    }

    package static func rotationSign(channel: Int) -> Float {
        let word = rotationSignBits[(channel / 32) % 8]
        let bit = channel % 32
        return ((word >> bit) & 1) != 0 ? -1.0 : 1.0
    }

    package func codesShape(tokenCapacity: Int) -> [Int] {
        [Self.blockCount(forTokens: tokenCapacity), numKVHeads, Self.tileKeys, headDim]
    }

    package func scalesShape(tokenCapacity: Int) -> [Int] {
        [Self.blockCount(forTokens: tokenCapacity), numKVHeads, Self.tileKeys]
    }

    package func blockRegion(block: Int, kvHead: Int) -> Int {
        (block * numKVHeads + kvHead) * (Self.tileKeys * headDim)
    }

    package func scaleIndex(key: Int, kvHead: Int) -> Int {
        let blk = (key / Self.tileKeys * numKVHeads + kvHead) * Self.tileKeys
        if layout == .mxuTiled {
            return blk + Self.groupRows * (key % Self.laneKeys) + (key % Self.tileKeys) / Self.laneKeys
        }
        return blk + (key % Self.tileKeys)
    }

    package func kCodeIndex(key: Int, kvHead: Int, channel: Int) -> Int {
        if layout == .rowMajor {
            return scaleIndex(key: key, kvHead: kvHead) * headDim + channel
        }
        let row = key % Self.tileKeys
        let blockFragBytes = (Self.tileDims / Self.laneCols) * Self.laneBytes
        return blockRegion(block: key / Self.tileKeys, kvHead: kvHead)
            + (row / Self.laneKeys) * (Self.laneKeys * headDim)
            + (channel / Self.tileDims) * blockFragBytes
            + ((channel % Self.tileDims) / Self.laneCols) * Self.laneBytes
            + (row % Self.laneKeys) * Self.laneCols
            + (channel % Self.laneCols)
    }

    package func vCodeIndex(key: Int, kvHead: Int, channel: Int) -> Int {
        if layout == .rowMajor {
            return kCodeIndex(key: key, kvHead: kvHead, channel: channel)
        }
        let row = key % Self.tileKeys
        let sliceChannel = channel % Self.sliceDims
        let tile = sliceChannel / Self.tileDims
        let keyInBlock = row % Self.laneKeys
        let panelTiles = 2
        let pairKeys = 2
        let slicePanels = max(1, min(Self.sliceDims, headDim) / (panelTiles * Self.tileDims))
        let blockFragBytes = (Self.tileDims / Self.laneCols) * Self.laneBytes
        let tileLaneBytes = Self.laneBytes / panelTiles
        return blockRegion(block: key / Self.tileKeys, kvHead: kvHead)
            + (row / Self.laneKeys) * (Self.laneKeys * headDim)
            + (channel / Self.sliceDims) * (Self.laneKeys * Self.sliceDims)
            + ((keyInBlock / pairKeys) * slicePanels + tile / panelTiles) * blockFragBytes
            + ((sliceChannel % Self.tileDims) / Self.laneCols) * Self.laneBytes
            + (tile % panelTiles) * tileLaneBytes
            + (keyInBlock % pairKeys) * Self.laneCols
            + (channel % Self.laneCols)
    }
}

package enum UzuQKVL2Op: UInt32, Sendable, CaseIterable {
    case none = 0
    case rmsNorm = 1
    case clip = 2
}

package struct UzuQKVNormSpec: Sendable, Equatable {
    package var op: UzuQKVL2Op
    package var fullLayer: Bool
    package var epsilon: Float
    package var scaleOffset: Float
    package var clipThreshold: Float

    package init(
        op: UzuQKVL2Op = .none,
        fullLayer: Bool = true,
        epsilon: Float = 1e-6,
        scaleOffset: Float = 0.0,
        clipThreshold: Float = 1.0
    ) {
        self.op = op
        self.fullLayer = fullLayer
        self.epsilon = epsilon
        self.scaleOffset = scaleOffset
        self.clipThreshold = clipThreshold
    }
}

package enum UzuRoPEKind: UInt32, Sendable, CaseIterable {
    case none = 0
    case sequential = 1
    case contiguousGrid = 2
    case interleavedGrid = 3
}

package struct UzuRoPEGridParams: Sendable, Equatable {
    package var firstCell: Int
    package var gridWidth: Int
    package var gridHeight: Int
    package var heightPairs: Int
    package var widthPairs: Int
    package var mergeSize: Int

    package init(
        firstCell: Int = 0,
        gridWidth: Int = 1,
        gridHeight: Int = 1,
        heightPairs: Int = 0,
        widthPairs: Int = 0,
        mergeSize: Int = 1
    ) {
        self.firstCell = firstCell
        self.gridWidth = gridWidth
        self.gridHeight = gridHeight
        self.heightPairs = heightPairs
        self.widthPairs = widthPairs
        self.mergeSize = mergeSize
    }
}

package struct UzuRoPEConfig: Sendable, Equatable {
    package var kind: UzuRoPEKind
    package var ropeDim: Int
    package var scale: Float
    package var positionOffset: Int
    package var grid: UzuRoPEGridParams?

    package init(
        kind: UzuRoPEKind = .none,
        ropeDim: Int = 0,
        scale: Float = 1.0,
        positionOffset: Int = 0,
        grid: UzuRoPEGridParams? = nil
    ) {
        self.kind = kind
        self.ropeDim = ropeDim
        self.scale = scale
        self.positionOffset = positionOffset
        self.grid = grid
    }
}
