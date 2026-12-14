import BasaltEnvs
import Foundation

extension PlayStrategyBackgammonCodec {
    public static func formatFEN(_ env: BackgammonNardeEnv) -> String {
        let whitePerspective = env.sideToMove == .white ? env : env.flippedPerspective()
        let top = encodeFENHalf(
            whitePoints: whitePerspective.ownPoints,
            blackPoints: whitePerspective.oppPoints,
            indices: Array(12 ..< 24)
        )
        let bottom = encodeFENHalf(
            whitePoints: whitePerspective.ownPoints,
            blackPoints: whitePerspective.oppPoints,
            indices: Array((0 ..< 12).reversed())
        )
        var pocket = ""
        if whitePerspective.ownBar > 0 { pocket += "\(whitePerspective.ownBar)S" }
        if whitePerspective.oppBar > 0 { pocket += "\(whitePerspective.oppBar)s" }
        let side = env.sideToMove == .white ? "w" : "b"
        return "\(top)/\(bottom)[\(pocket)] \(side) - \(env.doublingCube)"
    }

    static func parseFEN(_ fen: String) throws(PlayStrategyBotError) -> BackgammonNardeEnv {
        let fields = fen.split(whereSeparator: \.isWhitespace).map(String.init)
        guard !fields.isEmpty else {
            throw .invalidPosition("Empty Backgammon FEN")
        }
        let (boardField, pocketField) = splitBoardAndPocket(fields[0])
        let rows = boardField.split(separator: "/", omittingEmptySubsequences: false)
        guard rows.count == 2 else {
            throw .invalidPosition("Backgammon FEN must have 2 rows separated by '/': '\(fen)'")
        }
        var whitePts = [UInt8](repeating: 0, count: 24)
        var blackPts = [UInt8](repeating: 0, count: 24)
        try parseFENHalf(String(rows[0]), indices: Array(12 ..< 24), white: &whitePts, black: &blackPts)
        try parseFENHalf(String(rows[1]), indices: Array((0 ..< 12).reversed()), white: &whitePts, black: &blackPts)
        let (whiteBar, blackBar) = try parseFENPocket(pocketField)
        let whiteBoard = whitePts.reduce(0) { $0 + Int($1) } + Int(whiteBar)
        let blackBoard = blackPts.reduce(0) { $0 + Int($1) } + Int(blackBar)
        guard whiteBoard <= 15 && blackBoard <= 15 else {
            throw .invalidPosition("Backgammon FEN exceeds 15 checkers per side")
        }
        let sideToken = fields.dropFirst().first { let token = $0.lowercased(); return token == "w" || token == "b" }?.lowercased()
        let side: BackgammonPlayer = (sideToken == "b") ? .black : .white
        let cube = fields.count >= 4 ? (Int(fields[3]) ?? 1) : 1
        let counts = BackgammonBoardCounts(
            ownBar: whiteBar, oppBar: blackBar,
            ownBorneOff: UInt8(15 - whiteBoard), oppBorneOff: UInt8(15 - blackBoard)
        )
        let snap = BackgammonBoardSnapshot(
            variant: .shortBackgammon, ownPoints: whitePts, oppPoints: blackPts,
            counts: counts, meta: BackgammonBoardMeta(sideToMove: .white, ply: 0, doublingCube: cube)
        )
        do {
            let env = try BackgammonNardeEnv(snapshot: snap)
            return side == .white ? env : env.flippedPerspective()
        } catch {
            throw .invalidPosition("Invalid Backgammon FEN '\(fen)': \(error)")
        }
    }

    private static func splitBoardAndPocket(_ field: String) -> (board: String, pocket: String) {
        guard let open = field.firstIndex(of: "["), let close = field.lastIndex(of: "]"), open < close else {
            return (field, "")
        }
        let board = String(field[..<open])
        let pocket = String(field[field.index(after: open) ..< close])
        return (board, pocket)
    }

    private static func parseFENHalf(
        _ text: String,
        indices: [Int],
        white: inout [UInt8],
        black: inout [UInt8]
    ) throws(PlayStrategyBotError) {
        var cursor = 0
        for token in text.split(separator: ",") {
            if token.hasSuffix("S"), let count = UInt8(token.dropLast()), cursor < indices.count {
                white[indices[cursor]] = count
                cursor += 1
            } else if token.hasSuffix("s"), let count = UInt8(token.dropLast()), cursor < indices.count {
                black[indices[cursor]] = count
                cursor += 1
            } else if let empty = Int(token), empty > 0 {
                cursor += empty
            } else {
                throw .invalidPosition("Invalid Backgammon FEN token '\(token)'")
            }
        }
        guard cursor == 12 else {
            throw .invalidPosition("Backgammon FEN row has \(cursor) points instead of 12")
        }
    }

    private static func parseFENPocket(_ pocket: String) throws(PlayStrategyBotError) -> (whiteBar: UInt8, blackBar: UInt8) {
        guard !pocket.isEmpty else { return (0, 0) }
        var whiteBar: UInt8 = 0
        var blackBar: UInt8 = 0
        var digits = ""
        for ch in pocket {
            if ch.isNumber {
                digits.append(ch)
            } else if ch == "S" {
                whiteBar &+= UInt8(digits) ?? 1
                digits = ""
            } else if ch == "s" {
                blackBar &+= UInt8(digits) ?? 1
                digits = ""
            } else {
                throw .invalidPosition("Invalid Backgammon pocket character '\(ch)'")
            }
        }
        return (whiteBar, blackBar)
    }

    private static func encodeFENHalf(
        whitePoints: borrowing InlineArray<24, UInt8>,
        blackPoints: borrowing InlineArray<24, UInt8>,
        indices: [Int]
    ) -> String {
        var parts: [String] = []
        var emptyRun = 0
        for idx in indices {
            if whitePoints[idx] > 0 {
                if emptyRun > 0 { parts.append("\(emptyRun)"); emptyRun = 0 }
                parts.append("\(whitePoints[idx])S")
            } else if blackPoints[idx] > 0 {
                if emptyRun > 0 { parts.append("\(emptyRun)"); emptyRun = 0 }
                parts.append("\(blackPoints[idx])s")
            } else {
                emptyRun += 1
            }
        }
        if emptyRun > 0 { parts.append("\(emptyRun)") }
        return parts.joined(separator: ",")
    }
}
