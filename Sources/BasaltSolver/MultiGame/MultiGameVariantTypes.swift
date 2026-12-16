import Foundation

public enum MultiGameEcosystem: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case fairyStockfish = "fairy_stockfish"
    case crazyAra = "crazyara"
    case polygames = "polygames"
    case ludii = "ludii"
}

public struct BoardGeometry: Sendable, Codable, Equatable, Hashable {
    public let width: Int
    public let height: Int
    public let pocketPieceTypes: Int

    public var squareCount: Int { width * height }

    public init(width: Int, height: Int, pocketPieceTypes: Int = 0) {
        self.width = max(1, width)
        self.height = max(1, height)
        self.pocketPieceTypes = max(0, pocketPieceTypes)
    }

    public static let chess = BoardGeometry(width: 8, height: 8, pocketPieceTypes: 0)
    public static let crazyhouse = BoardGeometry(width: 8, height: 8, pocketPieceTypes: 5)
    public static let shogi = BoardGeometry(width: 9, height: 9, pocketPieceTypes: 7)
    public static let xiangqi = BoardGeometry(width: 9, height: 10, pocketPieceTypes: 0)
    public static let capablanca = BoardGeometry(width: 10, height: 8, pocketPieceTypes: 0)

    public static func hex(size: Int = 9) -> BoardGeometry {
        BoardGeometry(width: size, height: size, pocketPieceTypes: 0)
    }
}

public struct VariantNNUEStackDims: Sendable, Codable, Equatable {
    public let l1Dim: Int
    public let l2Dim: Int
    public let l3Dim: Int

    public init(l1Dim: Int = 256, l2Dim: Int = 16, l3Dim: Int = 32) {
        self.l1Dim = max(8, l1Dim)
        self.l2Dim = max(8, l2Dim)
        self.l3Dim = max(8, l3Dim)
    }
}

public struct VariantNNUEFeatureOptions: Sendable, Codable, Equatable {
    public let kingBucketCount: Int
    public let pieceTypeCount: Int
    public let maxPocketCount: Int
    public let mirrorHorizontal: Bool

    public init(
        kingBucketCount: Int = 16,
        pieceTypeCount: Int = 12,
        maxPocketCount: Int = 16,
        mirrorHorizontal: Bool = true
    ) {
        self.kingBucketCount = max(1, kingBucketCount)
        self.pieceTypeCount = max(1, pieceTypeCount)
        self.maxPocketCount = max(1, maxPocketCount)
        self.mirrorHorizontal = mirrorHorizontal
    }
}

public struct VariantNNUESpec: Sendable, Codable, Equatable {
    public let boardWidth: Int
    public let boardHeight: Int
    public let pocketPieceTypes: Int
    public let halfKADim: Int
    public let kingBucketCount: Int
    public let l1Dim: Int
    public let l2Dim: Int
    public let l3Dim: Int
    public let pieceTypeCount: Int
    public let maxPocketCount: Int
    public let mirrorHorizontal: Bool

    public var geometry: BoardGeometry {
        BoardGeometry(width: boardWidth, height: boardHeight, pocketPieceTypes: pocketPieceTypes)
    }

    public var boardPlanesPerBucket: Int { pieceTypeCount * 2 }
    public var pocketFeaturesPerBucket: Int { pocketPieceTypes * 2 * maxPocketCount }
    public var featuresPerBucket: Int {
        boardPlanesPerBucket * geometry.squareCount + pocketFeaturesPerBucket
    }
    public var totalFeatureCount: Int { kingBucketCount * featuresPerBucket }

    public init(
        geometry: BoardGeometry,
        halfKADim: Int = 128,
        stack: VariantNNUEStackDims = VariantNNUEStackDims(),
        options: VariantNNUEFeatureOptions = VariantNNUEFeatureOptions()
    ) {
        self.boardWidth = geometry.width
        self.boardHeight = geometry.height
        self.pocketPieceTypes = geometry.pocketPieceTypes
        self.halfKADim = max(8, halfKADim)
        self.kingBucketCount = options.kingBucketCount
        self.l1Dim = stack.l1Dim
        self.l2Dim = stack.l2Dim
        self.l3Dim = stack.l3Dim
        self.pieceTypeCount = options.pieceTypeCount
        self.maxPocketCount = options.maxPocketCount
        self.mirrorHorizontal = options.mirrorHorizontal
    }

    public static func crazyhouse(
        halfKADim: Int = 128,
        kingBucketCount: Int = 16,
        l2Dim: Int = 16,
        l3Dim: Int = 32
    ) -> VariantNNUESpec {
        VariantNNUESpec(
            geometry: .crazyhouse,
            halfKADim: halfKADim,
            stack: VariantNNUEStackDims(l1Dim: halfKADim * 2, l2Dim: l2Dim, l3Dim: l3Dim),
            options: VariantNNUEFeatureOptions(
                kingBucketCount: kingBucketCount, pieceTypeCount: 6, maxPocketCount: 16, mirrorHorizontal: true
            )
        )
    }

    public static func shogi(
        halfKADim: Int = 128,
        kingBucketCount: Int = 18,
        l2Dim: Int = 16,
        l3Dim: Int = 32
    ) -> VariantNNUESpec {
        VariantNNUESpec(
            geometry: .shogi,
            halfKADim: halfKADim,
            stack: VariantNNUEStackDims(l1Dim: halfKADim * 2, l2Dim: l2Dim, l3Dim: l3Dim),
            options: VariantNNUEFeatureOptions(
                kingBucketCount: kingBucketCount, pieceTypeCount: 14, maxPocketCount: 18, mirrorHorizontal: false
            )
        )
    }

    public static func xiangqi(
        halfKADim: Int = 128,
        kingBucketCount: Int = 9,
        l2Dim: Int = 16,
        l3Dim: Int = 32
    ) -> VariantNNUESpec {
        VariantNNUESpec(
            geometry: .xiangqi,
            halfKADim: halfKADim,
            stack: VariantNNUEStackDims(l1Dim: halfKADim * 2, l2Dim: l2Dim, l3Dim: l3Dim),
            options: VariantNNUEFeatureOptions(
                kingBucketCount: kingBucketCount, pieceTypeCount: 7, maxPocketCount: 1, mirrorHorizontal: true
            )
        )
    }

    public static func capablanca(
        halfKADim: Int = 128,
        kingBucketCount: Int = 16,
        l2Dim: Int = 16,
        l3Dim: Int = 32
    ) -> VariantNNUESpec {
        VariantNNUESpec(
            geometry: .capablanca,
            halfKADim: halfKADim,
            stack: VariantNNUEStackDims(l1Dim: halfKADim * 2, l2Dim: l2Dim, l3Dim: l3Dim),
            options: VariantNNUEFeatureOptions(
                kingBucketCount: kingBucketCount, pieceTypeCount: 8, maxPocketCount: 1, mirrorHorizontal: true
            )
        )
    }
}

public struct MultiGameWDL: Sendable, Codable, Equatable {
    public let win: Float
    public let draw: Float
    public let loss: Float

    public var expectedScore: Float { win + 0.5 * draw }

    public init(win: Float, draw: Float, loss: Float) {
        self.win = win
        self.draw = draw
        self.loss = loss
    }
}

public struct MultiGameEvaluation: Sendable, Codable, Equatable {
    public let ecosystem: MultiGameEcosystem?
    public let policyLogits: [Float]
    public let value: Float
    public let wdl: MultiGameWDL?
    public let movesLeft: Float?

    public init(
        policyLogits: [Float],
        value: Float,
        wdl: MultiGameWDL? = nil,
        movesLeft: Float? = nil,
        ecosystem: MultiGameEcosystem? = nil
    ) {
        self.ecosystem = ecosystem
        self.policyLogits = policyLogits
        self.value = value
        self.wdl = wdl
        self.movesLeft = movesLeft
    }
}

public enum MultiGameModelError: Error, Sendable, Equatable {
    case invalidSpecification(String)
    case invalidTensorShape(String)
    case unknownManifest(String)
    case mismatchedInput(ecosystem: MultiGameEcosystem, reason: String)
}

public enum VariantSide: Int, Sendable, Codable, Equatable, Hashable {
    case first = 0
    case second = 1

    public var opponent: VariantSide { self == .first ? .second : .first }
}

public struct VariantBoardPiece: Sendable, Codable, Equatable, Hashable {
    public let side: VariantSide
    public let kind: Int

    public init(side: VariantSide, kind: Int) {
        self.side = side
        self.kind = kind
    }
}

public struct VariantBoardChange: Sendable, Codable, Equatable {
    public let square: Int
    public let before: VariantBoardPiece?
    public let after: VariantBoardPiece?

    public init(square: Int, before: VariantBoardPiece?, after: VariantBoardPiece?) {
        self.square = square
        self.before = before
        self.after = after
    }
}

public struct VariantPocketChange: Sendable, Codable, Equatable {
    public let side: VariantSide
    public let pieceType: Int
    public let beforeCount: Int
    public let afterCount: Int

    public init(side: VariantSide, pieceType: Int, beforeCount: Int, afterCount: Int) {
        self.side = side
        self.pieceType = pieceType
        self.beforeCount = beforeCount
        self.afterCount = afterCount
    }
}

public struct VariantMoveDelta: Sendable, Codable, Equatable {
    public let boardChanges: [VariantBoardChange]
    public let pocketChanges: [VariantPocketChange]
    public let nextSideToMove: VariantSide
    public let nextKingSquares: [Int]?

    public init(
        boardChanges: [VariantBoardChange] = [],
        pocketChanges: [VariantPocketChange] = [],
        nextSideToMove: VariantSide,
        nextKingSquares: [Int]? = nil
    ) {
        self.boardChanges = boardChanges
        self.pocketChanges = pocketChanges
        self.nextSideToMove = nextSideToMove
        self.nextKingSquares = nextKingSquares
    }
}

public struct VariantPositionUndo: Sendable, Equatable {
    public let delta: VariantMoveDelta
    public let previousSideToMove: VariantSide
    public let previousKingSquares: [Int]
}
